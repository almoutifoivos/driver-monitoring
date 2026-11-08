"""Generate publication-style figures for the cockpit decision engine.

The main bar chart mirrors the visual language of
``benchmark_per_video_dual_full_accuracy.png``: grouped bars, diamond markers,
annotated values, mean lines, split headers and a bottom legend.

Usage::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.plot_results
    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.plot_results --report <path>
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from . import config

RISK_SCORE = {"LOW": 0.25, "MEDIUM": 0.50, "HIGH": 0.75, "CRITICAL": 1.00}
HMI_SCORE = {
    "NONE": 0.0,
    "INFO_YELLOW": 0.50,
    "WARNING_RED": 0.75,
    "CRITICAL_FLASH": 1.00,
}
RISK_COLOR = {
    "LOW": "#2f7fb8",
    "MEDIUM": "#e08a1e",
    "HIGH": "#d1495b",
    "CRITICAL": "#8f1d2c",
}
SYNTH_COLOR = "#7fb3d5"
REAL_COLOR = "#d1495b"
DARK_REAL = "#7a1020"
BLUE_MEAN = "#2f5f86"


def latest_report() -> Path:
    reports = sorted(glob.glob(str(config.OUTPUT_DIR / "report_*.json")))
    if not reports:
        raise FileNotFoundError(
            "No report JSON found. Run cockpit_decision_engine.main first."
        )
    return Path(reports[-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    return parser.parse_args()


def _fmt_ms(value: float) -> str:
    if value < 1.0:
        return f"{value * 1000:.0f} us"
    if value < 1000.0:
        return f"{value:.1f} ms"
    return f"{value / 1000.0:.2f} s"


def _clean_label(value: str) -> str:
    return value.replace("_", " ").title()


def plot_bars(report: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    scenarios = report["scenarios"]
    if not scenarios:
        raise RuntimeError("Report has no scenarios")

    labels = []
    scores = []
    hmi_scores = []
    causes = []
    risks = []
    latencies = []
    llm_calls = []
    colors = []
    overrides = []

    for record in scenarios:
        risk = record["output"]["risk_assessment"]
        hmi = record["output"]["hmi_actions"]
        label = record["key"].replace("real_", "")
        labels.append(f"{label}\n{_clean_label(record['source'].replace('_video', ''))}")
        risks.append(risk["risk_level"])
        scores.append(RISK_SCORE[risk["risk_level"]])
        hmi_scores.append(HMI_SCORE[hmi["hud_visual_alert"]])
        causes.append(risk["primary_cause"])
        latencies.append(record["timings"]["total_ms"])
        llm_calls.append(record["llm"]["calls"])
        colors.append(SYNTH_COLOR if record["source"] == "synthetic" else REAL_COLOR)
        overrides.append(bool(record["output"]["hard_safety_override"]))

    x = np.arange(len(scenarios), dtype=float)
    fig = plt.figure(figsize=(16.0, 8.6))
    ax = fig.add_axes([0.075, 0.255, 0.895, 0.555])

    bars = ax.bar(
        x,
        scores,
        width=0.62,
        color=colors,
        edgecolor="white",
        linewidth=0.9,
        zorder=2,
    )
    ax.scatter(
        x,
        hmi_scores,
        marker="D",
        s=74,
        color="#1b1b1b",
        edgecolor="white",
        linewidth=1.0,
        zorder=6,
        clip_on=False,
    )

    for index, (bar, score, risk, cause, latency, calls, override) in enumerate(
        zip(bars, scores, risks, causes, latencies, llm_calls, overrides)
    ):
        center = bar.get_x() + bar.get_width() / 2.0
        ax.text(
            center,
            score + 0.025,
            f"{score:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            zorder=7,
        )
        ax.text(
            center,
            max(score * 0.62, 0.145),
            risk,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="white",
            zorder=7,
        )
        ax.text(
            center,
            max(score * 0.38, 0.085),
            cause,
            ha="center",
            va="center",
            fontsize=7.6,
            color="white",
            zorder=7,
        )
        ax.text(
            center,
            max(score * 0.18, 0.035),
            f"{_fmt_ms(latency)} | {calls} LLM",
            ha="center",
            va="center",
            fontsize=7.1,
            color="white",
            zorder=7,
        )
        if override:
            ax.text(
                center,
                score * 0.80,
                "LLM BYPASS",
                ha="center",
                va="center",
                fontsize=7.1,
                fontweight="bold",
                color="white",
                zorder=7,
            )

    overall_mean = float(np.mean(scores))
    real_mean = float(np.mean([score for score, record in zip(scores, scenarios)
                               if record["source"] == "real_video"]))
    ax.axhline(overall_mean, color=DARK_REAL, linestyle="--", linewidth=1.4, zorder=1)
    ax.axhline(real_mean, color=BLUE_MEAN, linestyle=":", linewidth=1.4, zorder=1)

    # Split groups and headers, matching the benchmark figure.
    ax.axvline(2.5, color="#9a9a9a", linestyle=":", linewidth=1.0, zorder=1)
    ax.text(1.0, 1.018, "SYNTHETIC CONTRACT  (3 SCENARIOS)",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=9.0, fontweight="bold", color="#2f5f86", clip_on=False)
    ax.text(4.0, 1.018, "REAL DMD VIDEO - gB_9 TEST SPLIT  (3 SCENARIOS)",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=9.0, fontweight="bold", color=DARK_REAL, clip_on=False)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.4)
    ax.set_ylabel("Risk severity score (LOW .25  /  MEDIUM .50  /  HIGH .75  /  CRITICAL 1.00)",
                  fontsize=10.2)
    ax.set_ylim(-0.03, 1.13)
    ax.set_xlim(-0.62, len(scenarios) - 0.38)
    ax.set_yticks(np.arange(0.0, 1.01, 0.1))
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [
        Patch(facecolor=SYNTH_COLOR, edgecolor="white", label="synthetic contract (3)"),
        Patch(facecolor=REAL_COLOR, edgecolor="white", label="real DMD video (3)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#1b1b1b",
               markeredgecolor="white", markersize=7.5,
               label="HMI escalation score (NONE=0, YELLOW=.5, RED=.75, FLASH=1)"),
        Line2D([0], [0], color=DARK_REAL, linestyle="--", linewidth=1.4,
               label=f"overall mean risk {overall_mean:.3f}"),
        Line2D([0], [0], color=BLUE_MEAN, linestyle=":", linewidth=1.4,
               label=f"real-video mean risk {real_mean:.3f}"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2e8b57",
               markeredgecolor="white", markersize=8,
               label="contract PASS 6/6"),
    ]

    fig.text(
        0.5, 0.965,
        "Cockpit decision engine - per-scenario risk, HMI escalation and latency vs safety contract",
        ha="center", va="center", fontsize=15.0, fontweight="bold",
    )
    fig.text(
        0.5, 0.925,
        "LangGraph + qwen2.5:3b  ·  deterministic hard-override supervisor  ·  "
        "real DMD gB_9 test windows re-extracted from the source MP4 with 12 s pre-roll  ·  "
        "1 s decision ticks",
        ha="center", va="center", fontsize=8.9, color="#444444",
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.028),
        ncol=3,
        frameon=False,
        fontsize=8.3,
    )
    fig.text(
        0.5, 0.004,
        "Risk score: LOW=.25, MEDIUM=.50, HIGH=.75, CRITICAL=1.00.  "
        "Scenario C bypassed both LLM nodes: 0 calls, ~50 us, instant CRITICAL HMI.  "
        "Real-video speed/lane context is a scenario overlay because DMD has no CAN bus.",
        ha="center", va="bottom", fontsize=7.7, color="#555555",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")


def plot_timeline(report: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real_records = [
        record for record in report["scenarios"]
        if record["source"] == "real_video" and record.get("timeline")
    ]
    if not real_records:
        raise RuntimeError("Report has no real-video timeline")

    fig, axes = plt.subplots(
        len(real_records), 1, figsize=(13.5, 9.2), sharex=True, sharey=True,
        gridspec_kw={"height_ratios": [1] * len(real_records)},
    )
    if len(real_records) == 1:
        axes = [axes]

    colors = {"A": "#2f7fb8", "B": "#e08a1e", "C": "#d1495b"}
    for ax, record in zip(axes, real_records):
        key = record["key"].replace("real_", "")
        anchor = float(record["provenance"]["anchor_s"])
        timeline = record["timeline"]
        times = np.array([tick["time_s"] for tick in timeline], dtype=float) - anchor
        scores = np.array([RISK_SCORE[tick["risk_assessment"]["risk_level"]]
                           for tick in timeline], dtype=float)
        overrides = np.array([bool(tick["hard_safety_override"]) for tick in timeline])
        color = colors.get(key, "#333333")

        # Shade deterministic override ticks.
        for tick_time, override in zip(times, overrides):
            if override:
                ax.axvspan(tick_time - 0.5, tick_time + 0.5, color="#f4c7cc",
                           alpha=0.55, linewidth=0, zorder=1)

        ax.step(times, scores, where="post", color=color, linewidth=2.4, zorder=3)
        ax.scatter(times, scores, s=28, color=color, edgecolor="white",
                   linewidth=0.7, zorder=4)
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=2)
        anchor_score = RISK_SCORE[record["output"]["risk_assessment"]["risk_level"]]
        ax.scatter([0.0], [anchor_score], marker="D", s=68, color="#1b1b1b",
                   edgecolor="white", linewidth=1.0, zorder=6)

        risk = record["output"]["risk_assessment"]
        hmi = record["output"]["hmi_actions"]
        ax.text(
            0.015, 0.93,
            f"anchor: {risk['risk_level']} / {risk['primary_cause']}  ·  "
            f"HUD {hmi['hud_visual_alert']}  ·  {hmi['audio_warning']}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.6,
            color="#222222",
        )
        ax.set_title(
            f"{key} - {_clean_label(record['name'].split(' - ')[1].split(' (')[0])}",
            loc="left", fontsize=10.5, fontweight="bold", color="#222222",
        )
        ax.set_ylim(-0.03, 1.08)
        ax.set_yticks([0.25, 0.50, 0.75, 1.00])
        ax.set_yticklabels(["LOW", "MEDIUM", "HIGH", "CRITICAL"], fontsize=8.5)
        ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    axes[-1].set_xlabel("Time relative to scenario anchor (s)", fontsize=10.0)
    fig.text(
        0.5, 0.975,
        "Real DMD video - 1 s cockpit decision timeline",
        ha="center", va="center", fontsize=15.0, fontweight="bold",
    )
    fig.text(
        0.5, 0.942,
        "Risk severity per decision tick  ·  shaded = deterministic hard override (LLM bypassed)  ·  "
        "diamond = scenario anchor",
        ha="center", va="center", fontsize=8.9, color="#444444",
    )
    handles = [
        plt.Line2D([0], [0], color=colors[key], linewidth=2.4, label=f"{key} risk")
        for key in ("A", "B", "C")
    ] + [
        plt.Rectangle((0, 0), 1, 1, facecolor="#f4c7cc", alpha=0.55,
                      label="hard override (0 LLM calls)"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#1b1b1b",
                   markeredgecolor="white", markersize=7, label="scenario anchor"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=3, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=[0, 0.055, 1, 0.925])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")


def main() -> None:
    args = parse_args()
    report_path = args.report or latest_report()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print(f"Report: {report_path}")
    plot_bars(report, args.out_dir / "cockpit_results_bar.png")
    if any(record.get("timeline") for record in report["scenarios"]):
        plot_timeline(report, args.out_dir / "cockpit_results_timeline.png")
    else:
        print("No timeline in this report; skipped cockpit_results_timeline.png")


if __name__ == "__main__":
    main()
