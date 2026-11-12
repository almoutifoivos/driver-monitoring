from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from . import config
D1_PRIMARY = (
    ("CNN-V2", "-", "#2f7fb8"),
    ("EAR/MAR", "-", "#e08a1e"),
    ("LLM 3B", "semantics", "#2e8b57"),
    ("LLM 7B", "semantics", "#6a4c93"),
)
D2_PRIMARY = (
    ("CNN-V2", "-", "#2f7fb8"),
    ("EAR/MAR", "-", "#e08a1e"),
    ("LLM 3B", "binary", "#2e8b57"),
    ("LLM 7B", "binary", "#6a4c93"),
)
EVENTS_PRIMARY = (
    ("LLM 3B", "semantics", "#2e8b57"),
    ("LLM 7B", "semantics", "#6a4c93"),
)
D1_SERIES = (
    ("CNN-V2", "-", "#2f7fb8"),
    ("EAR/MAR", "-", "#e08a1e"),
    ("LLM 3B", "semantics", "#2e8b57"),
    ("LLM 3B", "minimal", "#8fd19e"),
    ("LLM 7B", "semantics", "#6a4c93"),
    ("LLM 7B", "minimal", "#b8a1d1"),
)
D2_SERIES = (
    ("CNN-V2", "-", "#2f7fb8"),
    ("EAR/MAR", "-", "#e08a1e"),
    ("LLM 3B", "binary", "#2e8b57"),
    ("LLM 3B", "four-class", "#8fd19e"),
    ("LLM 7B", "binary", "#6a4c93"),
    ("LLM 7B", "four-class", "#b8a1d1"),
)
LLM_EVENTS = (
    ("LLM 3B", "semantics", "#2e8b57"),
    ("LLM 3B", "minimal", "#8fd19e"),
    ("LLM 7B", "semantics", "#6a4c93"),
    ("LLM 7B", "minimal", "#b8a1d1"),
)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--primary-only", action="store_true",
                        help="Plot only CNN, EAR/MAR and the two fair models (3B/7B).")
    return parser.parse_args()
def _rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["rows"]
def _find(rows: list[dict], model: str, prompt: str, task: str | None = None) -> dict | None:
    for row in rows:
        if task is not None and row.get("task") != task:
            continue
        if row.get("model") != model:
            continue
        if prompt is not None and row.get("prompt") != prompt:
            continue
        return row
    return None
def _style(ax, title: str, ylabel: str, ylim=(0.0, 1.08)) -> None:
    ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left")
    ax.set_ylabel(ylabel, fontsize=9.2)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
def _labels(ax, bars, fmt="{:.3f}", fontsize=6.0) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.012,
                fmt.format(value), ha="center", va="bottom", fontsize=fontsize,
                rotation=90, zorder=5)
def plot_d1(rows: list[dict], out_path: Path, series=D1_SERIES,
            title: str | None = None, subtitle: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [
        ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
        ("alert_recall", "Alert\nrecall"),
        ("drowsy_recall", "Drowsy\nrecall"), ("drowsy_f1", "Drowsy\nF1"),
        ("yawning_recall", "Yawning\nrecall"), ("yawning_f1", "Yawning\nF1"),
    ]
    x = np.arange(len(metrics))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(14.2, 6.8))
    for index, (model, prompt, color) in enumerate(series):
        row = _find(rows, model, prompt, task="D1")
        if row is None:
            continue
        values = [row[metric] or 0.0 for metric, _ in metrics]
        bars = ax.bar(x + (index - 2.5) * width, values, width=width,
                      color=color, edgecolor="white", linewidth=0.7,
                      label=f"{model} / {prompt}" if prompt != "-" else model,
                      zorder=2)
        _labels(ax, bars, fontsize=5.6)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=8.6)
    _style(ax, "Driver state across models and prompts", "Score", (0.0, 1.14))
    ax.legend(loc="upper right", frameon=False, fontsize=7.6, ncol=3)
    fig.suptitle(title or "D1  Fair LLM comparison: 3B vs 7B, semantics vs minimal prompt",
                 fontsize=14.5, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        subtitle or "271 one-second samples, same frames and DMD labels. The LLM sees a threshold-free "
        "10 s window and no rule thresholds; the minimal prompt removes the signal semantics.",
        ha="center", va="top", fontsize=8.2, color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_d2(rows: list[dict], out_path: Path, series=D2_SERIES,
            title: str | None = None, subtitle: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [
        ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
        ("alert_recall", "Alert\nrecall"), ("distracted_recall", "Distracted\nrecall"),
        ("false_alarm_rate", "False alarm\nrate (FPR)"),
    ]
    x = np.arange(len(metrics))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(14.2, 6.8))
    for index, (model, prompt, color) in enumerate(series):
        row = _find(rows, model, prompt, task="D2")
        if row is None:
            continue
        values = [row[metric] or 0.0 for metric, _ in metrics]
        bars = ax.bar(x + (index - 2.5) * width, values, width=width,
                      color=color, edgecolor="white", linewidth=0.7,
                      label=f"{model} / {prompt}" if prompt != "-" else model,
                      zorder=2)
        _labels(ax, bars, fontsize=5.6)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=8.6)
    _style(ax, "Distraction across models and task framings", "Score", (0.0, 1.14))
    ax.legend(loc="upper right", frameon=False, fontsize=7.6, ncol=3)
    fig.suptitle(title or "D2  Fair LLM comparison: 3B vs 7B, binary vs four-class prompt",
                 fontsize=14.5, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        subtitle or "328 sampled frames, same DMD labels. Binary prompt answers ALERT/DISTRACTED; "
        "four-class is the D1 prompt applied to the same samples. DISTRACTED is the positive class.",
        ha="center", va="top", fontsize=8.2, color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_events(rows: list[dict], out_path: Path, series=LLM_EVENTS) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 6.0))
    ax_cov, ax_rec, ax_lat = axes
    x = np.arange(3)
    width = 0.8 / len(series)
    coverage = [
        ("drowsy_before_end", 22, "Drowsy\nbefore end"),
        ("drowsy_within_1s", 22, "Drowsy\nwithin 1 s"),
        ("yawn_detected", 8, "Yawns\ndetected"),
    ]
    for index, (model, prompt, color) in enumerate(series):
        row = _find(rows, model, prompt)
        if row is None:
            continue
        values = [
            100.0 * row[key] / total if row[key] is not None else 0.0
            for key, total, _ in coverage
        ]
        bars = ax_cov.bar(x + (index - 1.5) * width, values, width=width,
                          color=color, edgecolor="white", linewidth=0.7,
                          label=f"{model} / {prompt}", zorder=2)
        for bar, value in zip(bars, values):
            ax_cov.text(bar.get_x() + bar.get_width() / 2.0, value + 1.2,
                        f"{value:.0f}%", ha="center", va="bottom", fontsize=6.2,
                        rotation=90)
    ax_cov.set_xticks(x)
    ax_cov.set_xticklabels([label for _, _, label in coverage], fontsize=8.4)
    ax_cov.set_ylim(0, 112)
    _style(ax_cov, "D3  Event coverage", "Events (%)", (0, 112))
    ax_cov.legend(loc="upper right", frameon=False, fontsize=6.8)
    recovery = [
        ("drowsy_recovery_rate", "Drowsy\nrecovery"),
        ("yawn_recovery_rate", "Yawn\nrecovery"),
    ]
    xr = np.arange(len(recovery))
    for index, (model, prompt, color) in enumerate(series):
        row = _find(rows, model, prompt)
        if row is None:
            continue
        values = [100.0 * (row[key] or 0.0) for key, _ in recovery]
        bars = ax_rec.bar(xr + (index - 1.5) * width, values, width=width,
                          color=color, edgecolor="white", linewidth=0.7, zorder=2)
        for bar, value in zip(bars, values):
            ax_rec.text(bar.get_x() + bar.get_width() / 2.0, value + 1.2,
                        f"{value:.0f}%", ha="center", va="bottom", fontsize=6.4)
    ax_rec.set_xticks(xr)
    ax_rec.set_xticklabels([label for _, label in recovery], fontsize=8.4)
    _style(ax_rec, "D4  Recovery within 10 s", "Recovered (%)", (0, 112))
    xl = np.arange(len(series))
    latencies = []
    throughputs = []
    for model, prompt, _ in series:
        row = _find(rows, model, prompt)
        latencies.append(row["latency_s"] if row else 0.0)
        throughputs.append(row["throughput_per_s"] if row else 0.0)
    bars = ax_lat.bar(xl, latencies, color=[c for _, _, c in series],
                      edgecolor="white", linewidth=0.7, zorder=2)
    for bar, value in zip(bars, latencies):
        ax_lat.text(bar.get_x() + bar.get_width() / 2.0, value + 0.05,
                    f"{value:.2f} s", ha="center", va="bottom", fontsize=7.2)
    ax_lat.set_xticks(xl)
    ax_lat.set_xticklabels([f"{m}\n{p}" for m, p, _ in series], fontsize=7.0)
    ax_lat.set_ylim(0, max(latencies) * 1.22 if latencies else 1)
    _style(ax_lat, "D5  State-call latency", "Seconds", ax_lat.get_ylim())
    fig.suptitle("D3/D4/D5  Event-level behaviour of the fair LLM",
                 fontsize=14.5, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        "Drowsy events: 22; yawns: 8. A method that never emits YAWNING has 0% yawn coverage. "
        "Recovery is the first sustained ALERT within 10 s after the event end.",
        ha="center", va="top", fontsize=8.2, color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = _rows(config.OUTPUT_DIR / "cross_model_results.json")
    events = _rows(config.OUTPUT_DIR / "cross_model_events.json")
    if args.primary_only:
        plot_d1(
            results, args.out_dir / "final_results_d1.png", D1_PRIMARY,
            title="D1  Fair LLM comparison: 3B vs 7B (semantics prompt)",
            subtitle="271 one-second samples; CNN, EAR/MAR and the two fair measurement-only LLMs. "
                     "Drowsy F1 is the fair comparison: recall alone rewards over-prediction.",
        )
        plot_d2(
            results, args.out_dir / "final_results_d2.png", D2_PRIMARY,
            title="D2  Fair LLM comparison: 3B vs 7B (binary prompt)",
            subtitle="328 sampled frames; CNN, EAR/MAR and the two fair LLMs with the binary "
                     "ALERT/DISTRACTED prompt. No deployment-prompt or ceiling controls.",
        )
        plot_events(events, args.out_dir / "final_results_events.png", EVENTS_PRIMARY)
    else:
        plot_d1(results, args.out_dir / "cross_model_d1.png")
        plot_d2(results, args.out_dir / "cross_model_d2.png")
        plot_events(events, args.out_dir / "cross_model_events.png")
if __name__ == "__main__":
    main()
