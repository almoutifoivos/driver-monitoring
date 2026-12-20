"""Reliability-gated hybrid (RGH) inference math shared by replay and live code.

The module is dependency-free (standard library only) so the rule-based and
deep-learning environments run the exact same calibration, rule expert,
reliability gate, log-odds fusion and causal temporal decoder.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from .features import (
    CnnFeatureTracker,
    GateHistoryTracker,
    assemble_gate_features,
    binary_entropy,
    gate_feature_names,
    logit,
    sigmoid,
)

FEATURE_CLIP = 8.0
STATE_CLASSES = ("alert", "drowsy", "yawning")
HEADS = ("drowsy", "yawning", "distracted")


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def standardized_value(
    value: object, mean: float, scale: float, clip: float = FEATURE_CLIP
) -> float:
    if not _finite(value):
        return 0.0
    spread = float(scale)
    if not math.isfinite(spread) or abs(spread) < 1e-9:
        spread = 1.0
    z = (float(value) - float(mean)) / spread
    if z > clip:
        return clip
    if z < -clip:
        return -clip
    return z


def standardized_vector(
    features: Mapping[str, float] | Sequence[float],
    names: Sequence[str],
    mean: Sequence[float],
    scale: Sequence[float],
) -> list[float]:
    if isinstance(features, Mapping):
        values = [features.get(name, float("nan")) for name in names]
    else:
        values = list(features)
    return [
        standardized_value(value, mu, sigma)
        for value, mu, sigma in zip(values, mean, scale)
    ]


def _dot(weights: Sequence[float], values: Sequence[float], bias: float) -> float:
    total = float(bias)
    for weight, value in zip(weights, values):
        total += float(weight) * float(value)
    return total


@dataclass(frozen=True)
class RuleExpertModel:
    features: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    platt_a: float = 1.0
    platt_b: float = 0.0

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> "RuleExpertModel":
        return cls(
            features=tuple(str(name) for name in document["features"]),
            mean=tuple(float(value) for value in document["mean"]),
            scale=tuple(float(value) for value in document["scale"]),
            weights=tuple(float(value) for value in document["weights"]),
            bias=float(document["bias"]),
            platt_a=float(document.get("platt_a", 1.0)),
            platt_b=float(document.get("platt_b", 0.0)),
        )

    def to_dict(self) -> dict:
        return {
            "features": list(self.features),
            "mean": list(self.mean),
            "scale": list(self.scale),
            "weights": list(self.weights),
            "bias": self.bias,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
        }

    def raw_logit(self, values: Mapping[str, float] | Sequence[float]) -> float:
        x = standardized_vector(values, self.features, self.mean, self.scale)
        return _dot(self.weights, x, self.bias)

    def predict(self, values: Mapping[str, float] | Sequence[float]) -> tuple[float, float]:
        raw = self.raw_logit(values)
        calibrated_logit = self.platt_a * raw + self.platt_b
        return sigmoid(calibrated_logit), calibrated_logit


@dataclass(frozen=True)
class CnnCalibration:
    transform: str = "z"  # "z": identity on score, "logit": logit(probability)
    a: float = 1.0
    b: float = 0.0

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> "CnnCalibration":
        return cls(
            transform=str(document.get("transform", "z")),
            a=float(document.get("a", 1.0)),
            b=float(document.get("b", 0.0)),
        )

    def to_dict(self) -> dict:
        return {"transform": self.transform, "a": self.a, "b": self.b}

    def probability(self, score: float) -> float:
        if not _finite(score):
            return 0.5
        if self.transform == "logit":
            x = logit(float(score))
        elif self.transform == "prob":
            x = float(score)
        else:
            x = float(score)
        return sigmoid(self.a * x + self.b)


@dataclass(frozen=True)
class ReliabilityGateModel:
    features: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    b_final: float = 0.0
    force_cnn_on_invalid: bool = True
    final_a: float = 1.0
    final_b: float = 0.0

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> "ReliabilityGateModel":
        return cls(
            features=tuple(str(name) for name in document["features"]),
            mean=tuple(float(value) for value in document["mean"]),
            scale=tuple(float(value) for value in document["scale"]),
            weights=tuple(float(value) for value in document["weights"]),
            bias=float(document["bias"]),
            b_final=float(document.get("b_final", 0.0)),
            force_cnn_on_invalid=bool(document.get("force_cnn_on_invalid", True)),
            final_a=float(document.get("final_a", 1.0)),
            final_b=float(document.get("final_b", 0.0)),
        )

    def to_dict(self) -> dict:
        return {
            "features": list(self.features),
            "mean": list(self.mean),
            "scale": list(self.scale),
            "weights": list(self.weights),
            "bias": self.bias,
            "b_final": self.b_final,
            "force_cnn_on_invalid": self.force_cnn_on_invalid,
            "final_a": self.final_a,
            "final_b": self.final_b,
        }

    def gate_value(
        self,
        gate_features: Mapping[str, float] | Sequence[float],
        rule_valid: bool,
    ) -> float:
        if not rule_valid and self.force_cnn_on_invalid:
            return 1.0
        x = standardized_vector(gate_features, self.features, self.mean, self.scale)
        eta = _dot(self.weights, x, self.bias)
        return sigmoid(eta)

    def fuse_with_gate(
        self,
        gate_features: Mapping[str, float] | Sequence[float],
        *,
        p_cnn: float,
        p_rule: float,
        rule_valid: bool,
    ) -> tuple[float, float, float]:
        """Return (gate, fused_logit, p_final)."""
        gate = self.gate_value(gate_features, rule_valid)
        fused_logit, p_final = self.combine(gate, p_cnn=p_cnn, p_rule=p_rule)
        return gate, fused_logit, p_final

    def combine(
        self, gate: float, *, p_cnn: float, p_rule: float
    ) -> tuple[float, float]:
        """Return (fused_logit, p_final) for a given CNN weight ``gate``."""
        a = logit(p_cnn)
        c = logit(p_rule)
        fused_logit = gate * a + (1.0 - gate) * c + self.b_final
        p_final = sigmoid(self.final_a * fused_logit + self.final_b)
        return fused_logit, p_final


@dataclass(frozen=True)
class DecoderParams:
    window: int = 2
    min_run: int = 1
    tau_on: float = 0.5
    tau_off: float | None = None

    def __post_init__(self) -> None:
        if int(self.window) < 1:
            raise ValueError("decoder window must be >= 1")
        if int(self.min_run) < 1:
            raise ValueError("decoder min_run must be >= 1")
        if self.tau_off is None:
            object.__setattr__(self, "tau_off", float(self.tau_on))
        if not (0.0 <= float(self.tau_off) <= float(self.tau_on) <= 1.0):
            raise ValueError("decoder requires 0 <= tau_off <= tau_on <= 1")

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> "DecoderParams":
        return cls(
            window=int(document.get("window", 2)),
            min_run=int(document.get("min_run", 1)),
            tau_on=float(document.get("tau_on", 0.5)),
            tau_off=(
                None if document.get("tau_off") is None
                else float(document.get("tau_off"))
            ),
        )

    def to_dict(self) -> dict:
        return {
            "window": int(self.window),
            "min_run": int(self.min_run),
            "tau_on": float(self.tau_on),
            "tau_off": float(self.tau_off),
        }


class BinaryDecoder:
    """Causal trailing smoothing + hysteresis + minimum sustained run."""

    def __init__(self, params: DecoderParams) -> None:
        self.params = params
        self._history: deque[float] = deque(maxlen=max(1, int(params.window)))
        self.alarm = False
        self._onset_count = 0
        self.last_smoothed = float("nan")
        self.last_p_final = float("nan")

    def reset(self) -> None:
        self._history.clear()
        self.alarm = False
        self._onset_count = 0
        self.last_smoothed = float("nan")
        self.last_p_final = float("nan")

    def update(self, p_final: float) -> tuple[bool, float, float]:
        value = float(p_final) if _finite(p_final) else 0.5
        value = min(max(value, 0.0), 1.0)
        self._history.append(value)
        smoothed = sum(self._history) / len(self._history)
        self.last_p_final = value
        self.last_smoothed = smoothed
        if self.alarm:
            if smoothed < float(self.params.tau_off):
                self.alarm = False
                self._onset_count = 0
        else:
            if smoothed >= float(self.params.tau_on):
                self._onset_count += 1
                if self._onset_count >= int(self.params.min_run):
                    self.alarm = True
                    self._onset_count = 0
            else:
                self._onset_count = 0
        return self.alarm, smoothed, value


def apply_decoder_offline(
    p_values: Sequence[float] | Mapping[int, float],
    session_keys: Sequence[str],
    frame_indices: Sequence[int],
    params: DecoderParams | Mapping[str, object],
) -> list[int]:
    """Apply the streaming decoder per session, preserving input row order."""
    if not isinstance(params, DecoderParams):
        params = DecoderParams.from_dict(params)
    n = len(session_keys)
    if isinstance(p_values, Mapping):
        mapping = p_values
    else:
        mapping = {index: p_values[index] for index in range(n)}
    groups: dict[str, list[int]] = {}
    for index in range(n):
        groups.setdefault(str(session_keys[index]), []).append(index)
    output = [0] * n
    for indices in groups.values():
        indices.sort(key=lambda i: int(frame_indices[i]))
        decoder = BinaryDecoder(params)
        for index in indices:
            alarm, _, _ = decoder.update(mapping[index])
            output[index] = int(alarm)
    return output


def drowsiness_state_from_alarms(drowsy_alarm: bool, yawning_alarm: bool) -> str:
    if yawning_alarm:
        return "yawning"
    if drowsy_alarm:
        return "drowsy"
    return "alert"


@dataclass(frozen=True)
class RGHHeadConfig:
    head: str
    rule_expert: RuleExpertModel
    cnn_calibration: CnnCalibration
    gate: ReliabilityGateModel
    decoder: DecoderParams
    rule_validity_feature: str
    # A single-expert branch uses the frozen CNN current-protocol threshold
    # instead of the reliability-gated fusion (only in archived configs, where
    # yawning ignored the rules).
    cnn_single_expert: bool = False

    @classmethod
    def from_dict(cls, head: str, document: Mapping[str, object]) -> "RGHHeadConfig":
        return cls(
            head=head,
            rule_expert=RuleExpertModel.from_dict(document["rule_expert"]),
            cnn_calibration=CnnCalibration.from_dict(document["cnn_calibration"]),
            gate=ReliabilityGateModel.from_dict(document["gate"]),
            decoder=DecoderParams.from_dict(document["decoder"]),
            rule_validity_feature=str(
                document.get(
                    "rule_validity_feature",
                    "ear_valid" if head == "drowsy" else (
                        "mar_valid" if head == "yawning" else "pose_valid"
                    ),
                )
            ),
            cnn_single_expert=bool(
                document.get(
                    "cnn_single_expert",
                    document.get("cnn_threshold_fallback", False),
                )
            ),
        )

    def to_dict(self) -> dict:
        document = {
            "rule_expert": self.rule_expert.to_dict(),
            "cnn_calibration": self.cnn_calibration.to_dict(),
            "gate": self.gate.to_dict(),
            "decoder": self.decoder.to_dict(),
            "rule_validity_feature": self.rule_validity_feature,
        }
        if self.cnn_single_expert:
            document["cnn_single_expert"] = True
        return document


def rule_valid_from_features(
    head: str, rule_features: Mapping[str, float], validity_feature: str | None = None
) -> bool:
    name = validity_feature or {
        "drowsy": "ear_valid",
        "yawning": "mar_valid",
        "distracted": "pose_valid",
    }.get(head, "ear_valid")
    value = rule_features.get(name, 0.0)
    return bool(_finite(value) and float(value) >= 0.5)


@dataclass
class RGHHeadRunner:
    """Stateful per-head runner for live or replay inference."""

    config: RGHHeadConfig
    gate_features: tuple[str, ...] = field(init=False)
    cnn_tracker: CnnFeatureTracker = field(init=False)
    history_tracker: GateHistoryTracker = field(init=False)
    decoder: BinaryDecoder = field(init=False)

    def __post_init__(self) -> None:
        self.gate_features = tuple(self.config.gate.features)
        self.cnn_tracker = CnnFeatureTracker(self.config.head)
        self.history_tracker = GateHistoryTracker()
        self.decoder = BinaryDecoder(self.config.decoder)

    def reset(self) -> None:
        self.cnn_tracker = CnnFeatureTracker(self.config.head)
        self.history_tracker = GateHistoryTracker()
        self.decoder.reset()

    def step(
        self,
        time_s: float,
        *,
        raw_prob: float,
        smooth_prob: float,
        score: float,
        threshold: float,
        rule_features: Mapping[str, float],
        has_eye: bool,
        has_mouth: bool,
        has_face: bool,
        view_gates: Sequence[float] | None = None,
        rule_valid: bool | None = None,
        cnn_available: bool = True,
    ) -> dict[str, float | bool | str]:
        head = self.config.head
        if rule_valid is None:
            rule_valid = rule_valid_from_features(
                head, rule_features, self.config.rule_validity_feature
            )
        if not cnn_available:
            return self._step_without_cnn(rule_features, bool(rule_valid))
        p_cnn = self.config.cnn_calibration.probability(score)
        p_rule, rule_logit = self.config.rule_expert.predict(rule_features)
        cnn_base = self.cnn_tracker.update(
            time_s,
            raw_prob=raw_prob,
            smooth_prob=smooth_prob,
            score=score,
            threshold=threshold,
            has_eye=has_eye,
            has_mouth=has_mouth,
            has_face=has_face,
            view_gates=view_gates,
        )
        history = self.history_tracker.update(
            time_s, p_cnn=p_cnn, p_rule=p_rule, rule_valid=bool(rule_valid)
        )
        gate_values = assemble_gate_features(
            head,
            cnn_base,
            history,
            p_cnn=p_cnn,
            p_rule=p_rule,
            rule_valid=bool(rule_valid),
        )
        gate, fused_logit, p_final = self.config.gate.fuse_with_gate(
            gate_values, p_cnn=p_cnn, p_rule=p_rule, rule_valid=bool(rule_valid)
        )
        alarm, smoothed, p_final_value = self.decoder.update(p_final)
        if self.config.cnn_single_expert:
            # Single-expert branch: use the frozen CNN current decision.
            alarm = bool(
                _finite(score) and _finite(threshold)
                and float(score) >= float(threshold)
            )
        return {
            "head": head,
            "p_cnn": float(p_cnn),
            "p_rule": float(p_rule),
            "rule_logit": float(rule_logit),
            "gate": float(gate),
            "fused_logit": float(fused_logit),
            "p_final": float(p_final_value),
            "p_final_smoothed": float(smoothed),
            "rule_valid": bool(rule_valid),
            "alarm": bool(alarm),
            "gate_features": gate_values,
        }

    def _step_without_cnn(
        self, rule_features: Mapping[str, float], rule_valid: bool
    ) -> dict[str, float | bool | str]:
        """Rules alone (CNN weight 0), or no evidence at all.

        The CNN and gate histories are left untouched.  Without any evidence
        the decoder receives 0, so an earlier alarm ends instead of sticking.
        """
        p_rule, rule_logit = self.config.rule_expert.predict(rule_features)
        if rule_valid:
            gate = 0.0
            fused_logit, p_final = self.config.gate.combine(
                gate, p_cnn=0.5, p_rule=p_rule
            )
        else:
            gate = fused_logit = float("nan")
            p_final = 0.0
        alarm, smoothed, p_final_value = self.decoder.update(p_final)
        return {
            "head": self.config.head,
            "p_cnn": float("nan"),
            "p_rule": float(p_rule),
            "rule_logit": float(rule_logit),
            "gate": float(gate),
            "fused_logit": float(fused_logit),
            "p_final": float(p_final_value),
            "p_final_smoothed": float(smoothed),
            "rule_valid": bool(rule_valid),
            "alarm": bool(alarm),
            "gate_features": {},
        }


@dataclass(frozen=True)
class RGHFoldConfig:
    fold: int
    heads: Mapping[str, RGHHeadConfig]

    @classmethod
    def from_dict(cls, fold: int, document: Mapping[str, object]) -> "RGHFoldConfig":
        heads_doc = document.get("heads", document)
        heads = {
            head: RGHHeadConfig.from_dict(head, heads_doc[head])
            for head in HEADS
            if head in heads_doc
        }
        return cls(fold=int(fold), heads=heads)

    def new_runner(self, head: str) -> RGHHeadRunner:
        return RGHHeadRunner(self.heads[head])


def make_empty_head_config(
    head: str,
    feature_names: Sequence[str] | None = None,
    rule_features: Sequence[str] | None = None,
) -> RGHHeadConfig:
    """Identity/CNN-only placeholder used for tests and smoke configs."""
    gate_names = tuple(feature_names or gate_feature_names(head))
    rule_names = tuple(rule_features or ())
    identity = tuple(1.0 for _ in rule_names)
    rule = RuleExpertModel(
        features=rule_names,
        mean=tuple(0.0 for _ in rule_names),
        scale=identity,
        weights=tuple(0.0 for _ in rule_names),
        bias=0.0,
        platt_a=1.0,
        platt_b=0.0,
    )
    gate = ReliabilityGateModel(
        features=gate_names,
        mean=tuple(0.0 for _ in gate_names),
        scale=tuple(1.0 for _ in gate_names),
        weights=tuple(0.0 for _ in gate_names),
        bias=20.0,
        b_final=0.0,
        force_cnn_on_invalid=True,
        final_a=1.0,
        final_b=0.0,
    )
    return RGHHeadConfig(
        head=head,
        rule_expert=rule,
        cnn_calibration=CnnCalibration(transform="z", a=1.0, b=0.0),
        gate=gate,
        decoder=DecoderParams(window=1, min_run=1, tau_on=0.5),
        rule_validity_feature={
            "drowsy": "ear_valid",
            "yawning": "mar_valid",
            "distracted": "pose_valid",
        }.get(head, "ear_valid"),
    )


__all__ = [
    "BinaryDecoder",
    "CnnCalibration",
    "DecoderParams",
    "FEATURE_CLIP",
    "HEADS",
    "RGHFoldConfig",
    "RGHHeadConfig",
    "RGHHeadRunner",
    "ReliabilityGateModel",
    "RuleExpertModel",
    "STATE_CLASSES",
    "apply_decoder_offline",
    "drowsiness_state_from_alarms",
    "make_empty_head_config",
    "rule_valid_from_features",
    "standardized_value",
    "standardized_vector",
]
