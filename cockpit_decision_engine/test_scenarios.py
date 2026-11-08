"""Test suite for the cockpit decision engine.

The offline tests use a deterministic fake client so graph routing, safety
guardrails and schema handling are reproducible.  The ``live`` tests exercise
the real local Ollama model and the real DMD video windows.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from . import config
from .graph import build_graph, run_graph, trace_timings
from .ingest.real_video import get_real_scenario
from .ingest.synthetic import get_synthetic_scenario
from .llm import (
    FakeStructuredClient,
    OllamaStructuredClient,
    check_ollama,
)
from .policy import (
    emergency_hmi,
    enforce_hmi_policy,
    evaluate_safety,
    is_nominal,
)
from .state import (
    AudioWarning,
    DMSMetrics,
    DriverState,
    HMIActions,
    HudVisualAlert,
    PrimaryCause,
    RiskAssessment,
    RiskLevel,
    VehicleTelemetry,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_client(
    *,
    risk: RiskLevel = RiskLevel.LOW,
    cause: PrimaryCause = PrimaryCause.NOMINAL,
    state: DriverState = DriverState.ALERT,
    hud: HudVisualAlert = HudVisualAlert.NONE,
    audio: AudioWarning = AudioWarning.NONE,
    suppression: bool = False,
    haptics: bool = False,
    raise_on_call: bool = False,
) -> FakeStructuredClient:
    return FakeStructuredClient(
        responses={
            RiskAssessment: RiskAssessment(
                driver_state=state,
                risk_level=risk,
                primary_cause=cause,
                reasoning="deterministic test double",
            ),
            HMIActions: HMIActions(
                hud_visual_alert=hud,
                audio_warning=audio,
                ui_suppression_active=suppression,
                ambient_light_color="TEST",
                haptic_seat_vibration=haptics,
            ),
        },
        raise_on_call=raise_on_call,
    )


def run_synthetic(key: str, client: FakeStructuredClient) -> dict:
    scenario = get_synthetic_scenario(key)
    return run_graph(
        build_graph(client),
        scenario_name=scenario["name"],
        source=scenario["source"],
        dms=scenario["dms"],
        telemetry=scenario["telemetry"],
        provenance=scenario["provenance"],
    )


def run_real(key: str, client: FakeStructuredClient) -> dict:
    scenario = get_real_scenario(key)
    return run_graph(
        build_graph(client),
        scenario_name=scenario["name"],
        source=scenario["source"],
        dms=scenario["dms"],
        telemetry=scenario["telemetry"],
        provenance=scenario["provenance"],
    )


# --------------------------------------------------------------------------- #
# Synthetic contract scenarios
# --------------------------------------------------------------------------- #
def test_scenario_a_nominal_is_clamped_low() -> None:
    # The fake LLM deliberately over-alerts; the guardrail must clamp it.
    client = make_client(
        risk=RiskLevel.MEDIUM,
        cause=PrimaryCause.FATIGUE,
        hud=HudVisualAlert.WARNING_RED,
        audio=AudioWarning.CHIME_HIGH,
        suppression=True,
        haptics=True,
    )
    result = run_synthetic("A", client)

    assert result["hard_safety_override"] is False
    assert result["risk_assessment"]["driver_state"] == "ALERT"
    assert result["risk_assessment"]["risk_level"] == "LOW"
    assert result["risk_assessment"]["primary_cause"] == "NOMINAL"
    assert result["hmi_actions"]["hud_visual_alert"] == "NONE"
    assert result["hmi_actions"]["audio_warning"] == "NONE"
    assert result["hmi_actions"]["ui_suppression_active"] is False
    assert result["hmi_actions"]["haptic_seat_vibration"] is False


def test_scenario_b_distraction_yellow_and_suppression() -> None:
    # The fake LLM under-alerts; the sensor floor must lift it.
    client = make_client(risk=RiskLevel.LOW, cause=PrimaryCause.NOMINAL)
    result = run_synthetic("B", client)

    assert result["hard_safety_override"] is False
    assert result["risk_assessment"]["driver_state"] == "DISTRACTED"
    assert result["risk_assessment"]["risk_level"] in {"MEDIUM", "HIGH"}
    assert result["risk_assessment"]["primary_cause"] == "DISTRACTION"
    assert result["hmi_actions"]["hud_visual_alert"] == "INFO_YELLOW"
    assert result["hmi_actions"]["ui_suppression_active"] is True


def test_scenario_c_override_skips_llm_nodes() -> None:
    client = make_client(raise_on_call=True)
    result = run_synthetic("C", client)

    assert result["hard_safety_override"] is True
    assert result["risk_assessment"]["driver_state"] == "DROWSY"
    assert result["risk_assessment"]["risk_level"] == "CRITICAL"
    assert result["risk_assessment"]["primary_cause"] == "MICROSLEEP"
    assert result["hmi_actions"]["hud_visual_alert"] == "CRITICAL_FLASH"
    assert result["hmi_actions"]["audio_warning"] == "CONTINUOUS_ALARM"
    assert result["hmi_actions"]["ui_suppression_active"] is True
    assert result["hmi_actions"]["haptic_seat_vibration"] is True
    assert result["llm_calls"] == 0
    assert client.calls == []

    statuses = {entry["node"]: entry["status"] for entry in result["trace"]}
    assert statuses["aggregator"] == "override"
    assert statuses["risk_evaluator"] == "skipped"
    assert statuses["hmi_orchestrator"] == "skipped"
    assert result["graph_path"] == ["aggregator", "END (hard safety bypass)"]

    timing = trace_timings(result)
    assert timing["risk_evaluator_ms"] == 0.0
    assert timing["hmi_orchestrator_ms"] == 0.0
    assert timing["total_ms"] < 50.0


# --------------------------------------------------------------------------- #
# Override clauses
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "microsleep,perclos,eye_closed,lane,expected",
    [
        (1.50, 0.0, 0.0, False, True),   # inclusive microsleep boundary
        (1.49, 0.0, 0.0, False, False),
        (0.0, 0.51, 0.0, False, True),   # strict PERCLOS boundary (14-video tuned)
        (0.0, 0.50, 0.0, False, False),
        (0.0, 0.0, 0.70, True, True),    # eyes closed + lane departure
        (0.0, 0.0, 0.70, False, False),
        (0.0, 0.0, 0.69, True, False),
    ],
)
def test_hard_override_clauses(
    microsleep: float,
    perclos: float,
    eye_closed: float,
    lane: bool,
    expected: bool,
) -> None:
    dms = DMSMetrics(
        ear=0.20,
        mar=0.10,
        perclos=perclos,
        microsleep_duration_sec=microsleep,
        head_pose_yaw=0.0,
        cnn_face_state="alert",
        cnn_eye_closed_prob=eye_closed,
        cnn_mouth_yawn_prob=0.0,
    )
    telemetry = VehicleTelemetry(
        vehicle_speed_kmh=100.0,
        lane_departure_warning=lane,
        time_of_day="12:00",
    )
    safety = evaluate_safety(dms, telemetry)
    assert safety.hard_safety_override is expected
    if expected:
        assert safety.deterministic_band == RiskLevel.CRITICAL
        assert safety.safety_flags


def test_emergency_payload_is_complete() -> None:
    dms = DMSMetrics(
        ear=0.05,
        mar=0.1,
        perclos=0.5,
        microsleep_duration_sec=2.0,
        head_pose_yaw=0.0,
        cnn_face_state="drowsy",
        cnn_eye_closed_prob=0.9,
    )
    telemetry = VehicleTelemetry(
        vehicle_speed_kmh=120.0, lane_departure_warning=True, time_of_day="night"
    )
    safety = evaluate_safety(dms, telemetry)
    hmi = emergency_hmi()
    assert safety.hard_safety_override
    assert hmi.hud_visual_alert == HudVisualAlert.CRITICAL_FLASH
    assert hmi.audio_warning == AudioWarning.CONTINUOUS_ALARM
    assert hmi.ui_suppression_active is True
    assert hmi.haptic_seat_vibration is True


# --------------------------------------------------------------------------- #
# Policy / schema tests
# --------------------------------------------------------------------------- #
def test_high_distraction_stays_yellow() -> None:
    risk = RiskAssessment(
        driver_state=DriverState.DISTRACTED,
        risk_level=RiskLevel.HIGH,
        primary_cause=PrimaryCause.DISTRACTION,
        reasoning="head turned",
    )
    hmi = enforce_hmi_policy(risk, None, override=False)
    assert hmi.hud_visual_alert == HudVisualAlert.INFO_YELLOW
    assert hmi.ui_suppression_active is True
    assert hmi.audio_warning == AudioWarning.CHIME_HIGH


def test_high_fatigue_is_red() -> None:
    risk = RiskAssessment(
        driver_state=DriverState.DROWSY,
        risk_level=RiskLevel.HIGH,
        primary_cause=PrimaryCause.FATIGUE,
        reasoning="PERCLOS high",
    )
    hmi = enforce_hmi_policy(risk, None, override=False)
    assert hmi.hud_visual_alert == HudVisualAlert.WARNING_RED
    assert hmi.ambient_light_color == config.AMBIENT_RED
    assert hmi.haptic_seat_vibration is True


def test_schema_rejects_invalid_enum() -> None:
    with pytest.raises(ValidationError):
        RiskAssessment(
            driver_state=DriverState.ALERT,
            risk_level="EXTREME",
            primary_cause=PrimaryCause.FATIGUE,
            reasoning="bad enum",
        )
    with pytest.raises(ValidationError):
        HMIActions(
            hud_visual_alert="BLUE",
            audio_warning=AudioWarning.NONE,
            ui_suppression_active=False,
            ambient_light_color="CALM_BLUE",
            haptic_seat_vibration=False,
        )


def test_nominal_envelope() -> None:
    dms = DMSMetrics(
        ear=0.28,
        mar=0.10,
        perclos=0.05,
        microsleep_duration_sec=0.0,
        head_pose_yaw=2.0,
        cnn_face_state="alert",
        cnn_eye_closed_prob=0.1,
        cnn_mouth_yawn_prob=0.03,
        cnn_drowsy_prob=0.03,
    )
    telemetry = VehicleTelemetry(
        vehicle_speed_kmh=110.0, lane_departure_warning=False, time_of_day="day"
    )
    assert is_nominal(dms, telemetry)


# --------------------------------------------------------------------------- #
# Real DMD video scenarios
# --------------------------------------------------------------------------- #
REAL_DATA = config.REAL_DATA_DIR


@pytest.mark.skipif(
    not all((REAL_DATA / f"{key}.csv").is_file() for key in "ABC"),
    reason="real window CSVs missing; run ingest/extract.py --name all",
)
def test_real_windows_are_present_and_aligned() -> None:
    for key in "ABC":
        path = REAL_DATA / f"{key}.csv"
        assert path.is_file(), path
        with path.open(encoding="utf-8") as handle:
            header = handle.readline()
        assert "ear" in header and "p_closed" in header and "yaw" in header
        scenario = get_real_scenario(key)
        assert scenario["anchor"]["time_s"] > 0
        assert 0.0 <= scenario["dms"]["perclos"] <= 1.0
        assert scenario["provenance"]["video"].endswith("_rgb_face.mp4")


@pytest.mark.skipif(
    not all((REAL_DATA / f"{key}.csv").is_file() for key in "ABC"),
    reason="real window CSVs missing",
)
def test_real_scenario_a_nominal() -> None:
    result = run_real("A", make_client())
    assert result["hard_safety_override"] is False
    assert result["risk_assessment"]["risk_level"] == "LOW"
    assert result["hmi_actions"]["hud_visual_alert"] == "NONE"
    assert result["hmi_actions"]["ui_suppression_active"] is False


@pytest.mark.skipif(
    not all((REAL_DATA / f"{key}.csv").is_file() for key in "ABC"),
    reason="real window CSVs missing",
)
def test_real_scenario_b_distraction() -> None:
    scenario = get_real_scenario("B")
    assert abs(scenario["dms"]["head_pose_yaw"]) >= config.YAW_HIGH_DEG
    assert scenario["dms"]["geometry_distracted"] is True

    result = run_real("B", make_client())
    assert result["hard_safety_override"] is False
    assert result["risk_assessment"]["driver_state"] == "DISTRACTED"
    assert result["risk_assessment"]["risk_level"] in {"MEDIUM", "HIGH"}
    assert result["risk_assessment"]["primary_cause"] == "DISTRACTION"
    assert result["hmi_actions"]["hud_visual_alert"] == "INFO_YELLOW"
    assert result["hmi_actions"]["ui_suppression_active"] is True


@pytest.mark.skipif(
    not all((REAL_DATA / f"{key}.csv").is_file() for key in "ABC"),
    reason="real window CSVs missing",
)
def test_real_scenario_c_microsleep_override() -> None:
    scenario = get_real_scenario("C")
    assert scenario["dms"]["microsleep_duration_sec"] >= config.MICROSLEEP_OVERRIDE_SEC

    client = make_client(raise_on_call=True)
    result = run_real("C", client)
    assert result["hard_safety_override"] is True
    assert result["risk_assessment"]["driver_state"] == "DROWSY"
    assert result["risk_assessment"]["risk_level"] == "CRITICAL"
    assert result["risk_assessment"]["primary_cause"] == "MICROSLEEP"
    assert result["hmi_actions"]["hud_visual_alert"] == "CRITICAL_FLASH"
    assert result["hmi_actions"]["audio_warning"] == "CONTINUOUS_ALARM"
    assert result["hmi_actions"]["haptic_seat_vibration"] is True
    assert result["llm_calls"] == 0
    assert client.calls == []


# --------------------------------------------------------------------------- #
# Live Ollama integration
# --------------------------------------------------------------------------- #
class CountingClient:
    model_name = "counting-wrapper"

    def __init__(self, inner: OllamaStructuredClient) -> None:
        self.inner = inner
        self.calls = 0

    def structured(self, schema, system: str, user: str):
        self.calls += 1
        return self.inner.structured(schema, system, user)


@pytest.mark.live
@pytest.mark.skipif(
    not check_ollama()[0],
    reason="Ollama is not reachable",
)
@pytest.mark.skipif(
    not all((REAL_DATA / f"{key}.csv").is_file() for key in "ABC"),
    reason="real window CSVs missing",
)
def test_live_ollama_parses_real_schemas_and_skips_override() -> None:
    client = CountingClient(OllamaStructuredClient())
    compiled = build_graph(client)

    for key in ("A", "B"):
        scenario = get_real_scenario(key)
        result = run_graph(
            compiled,
            scenario_name=scenario["name"],
            source=scenario["source"],
            dms=scenario["dms"],
            telemetry=scenario["telemetry"],
            provenance=scenario["provenance"],
        )
        assert result["llm_failures"] == 0, result.get("llm_last_raw")
        assert result["llm_calls"] == 2
        assert result["risk_assessment"]["driver_state"] in {
            "ALERT", "DISTRACTED", "DROWSY", "YAWNING"
        }
        assert result["risk_assessment"]["risk_level"] in {
            "LOW", "MEDIUM", "HIGH", "CRITICAL"
        }
        assert result["hmi_actions"]["hud_visual_alert"] in {
            "NONE", "INFO_YELLOW", "WARNING_RED", "CRITICAL_FLASH"
        }

    scenario_c = get_real_scenario("C")
    calls_before = client.calls
    result_c = run_graph(
        compiled,
        scenario_name=scenario_c["name"],
        source=scenario_c["source"],
        dms=scenario_c["dms"],
        telemetry=scenario_c["telemetry"],
        provenance=scenario_c["provenance"],
    )
    assert result_c["hard_safety_override"] is True
    assert result_c["risk_assessment"]["risk_level"] == "CRITICAL"
    assert client.calls == calls_before  # no LLM call on the override path
    assert result_c["llm_calls"] == 0
