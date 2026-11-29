"""Regenerate the five chapter-4 figures in single-column (portrait) layout.

The figures are rebuilt from the frozen payload in outputs/chapter4/ch4_metrics.json;
no model is re-run.  Each figure is 6.5 in wide (the text width of a Letter page
with 1-inch margins) and at most 9 in tall, so it can be inserted into a Google
Doc as a full-width column figure instead of a landscape/inline figure.

Usage:
    .\\venv-dl\\Scripts\\python.exe -m cockpit_decision_engine.plot_chapter4_column
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "chapter4"
BACKUP_DIR = OUT_DIR / "inline_landscape_backup"
METRICS_PATH = OUT_DIR / "ch4_metrics.json"

# Single-column geometry: 6.5 in is the usable width of a Letter page.
COL_W = 6.5
DPI = 300

COLORS = {
    "ear_mar": "#e08a1e",
    "ear_mar_opt": "#f2bd68",
    "cnn": "#2f7fb8",
    "llm": "#2e8b57",
    "llm_7b": "#6a4c93",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.6,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def load_payload() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def style_axis(ax: plt.Axes, title: str, ylabel: str = "", grid_axis: str = "y") -> None:
    ax.set_title(title, fontweight="bold", loc="left", pad=6)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis=grid_axis, color="#dddddd", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def value_label(ax: plt.Axes, bars, values, fontsize: float = 5.6, rotation: int = 90) -> None:
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.012,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=rotation,
            zorder=5,
        )


def figure_header(fig: plt.Figure, title: str, subtitle: str, top: float = 0.935) -> None:
    fig.suptitle(title, fontsize=12.2, fontweight="bold", y=0.988, linespacing=1.15)
    fig.text(
        0.5,
        top,
        subtitle,
        ha="center",
        va="top",
        fontsize=7.1,
        color="#444444",
        linespacing=1.3,
    )


def series_legend(fig: plt.Figure, series, y: float, ncol: int = 3) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white", label=l) for _, l, c in series]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=7.2,
        handlelength=1.2,
        columnspacing=1.1,
    )


def save_booktabs_table(
    headers,
    rows,
    out_path: Path,
    col_widths=None,
    *,
    font_size: float = 9.5,
    fig_width: float = 8.2,
    left_cols=(0,),
    highlight_rows=(),
    best_cells=(),
) -> None:
    """Render one polished, thesis-style table as a 300 dpi PNG."""
    n_rows, n_cols = len(rows), len(headers)
    fig, ax = plt.subplots(
        figsize=(fig_width, 0.36 * (n_rows + 1.5)),
        dpi=300,
    )
    fig.patch.set_facecolor("white")
    ax.axis("off")

    header_bg = "#DCE6F1"
    header_fg = "#1F3A5F"
    rule_color = "#1F3A5F"
    stripe_bg = "#F7FAFC"
    highlight_bg = "#EAF3FB"
    grid_color = "#DCE6F1"

    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1.0, 1.42)

    for (r, c), cell in tbl.get_celld().items():
        cell.PAD = 0.055
        cell.set_edgecolor(grid_color)
        cell.set_linewidth(0.55)
        cell.visible_edges = "B"
        cell.get_text().set_ha("left" if c in left_cols else "center")
        cell.get_text().set_va("center")

        if r == 0:
            cell.set_facecolor(header_bg)
            cell.get_text().set_weight("bold")
            cell.get_text().set_color(header_fg)
            cell.get_text().set_fontsize(font_size + 0.4)
            cell.visible_edges = "TB"
            cell.set_edgecolor(rule_color)
            cell.set_linewidth(1.15)
        else:
            row_index = r - 1
            cell.set_facecolor(stripe_bg if row_index % 2 == 1 else "white")
            if row_index in highlight_rows:
                cell.set_facecolor(highlight_bg)
            if (row_index, c) in best_cells:
                cell.set_facecolor("#DFF0D8")
                cell.get_text().set_weight("bold")
                cell.get_text().set_color("#1B4332")
            if r == n_rows:
                cell.visible_edges = "B"
                cell.set_edgecolor(rule_color)
                cell.set_linewidth(1.15)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)
    print(f"Table: {out_path}")


def _fmt(value, digits: int = 3) -> str:
    if value in (None, ""):
        return "—"
    return f"{float(value):.{digits}f}"


def _parse_number(text: str):
    """Parse a formatted table cell for best-value highlighting."""
    if text in (None, "", "—"):
        return None
    text = str(text).strip()
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        try:
            return float(numerator) / max(float(denominator), 1.0)
        except ValueError:
            pass
    if "–" in text:
        left, right = text.split("–", 1)
        try:
            return float(right) - float(left)
        except ValueError:
            pass
    cleaned = (
        text.replace(",", "")
        .replace("ms", "")
        .replace("MB", "")
        .replace("/s", "")
        .strip()
    )
    try:
        return float(cleaned)
    except ValueError:
        return None


def _best_cells(rows, higher=(), lower=(), group_col=None):
    """Return (row, column) cells that hold the best value in a column.

    When ``group_col`` is set, best values are computed separately inside each
    group (e.g. Drowsy vs Yawning) instead of across the whole table.
    """
    cells = set()
    if group_col is None:
        groups = [list(range(len(rows)))]
    else:
        grouped = {}
        for index, row in enumerate(rows):
            grouped.setdefault(row[group_col], []).append(index)
        groups = list(grouped.values())

    for columns, better in ((higher, max), (lower, min)):
        for column in columns:
            for group in groups:
                values = [
                    (row_index, _parse_number(rows[row_index][column]))
                    for row_index in group
                ]
                values = [(index, value) for index, value in values if value is not None]
                if not values:
                    continue
                target = better(value for _, value in values)
                for index, value in values:
                    if abs(value - target) < 1e-9:
                        cells.add((index, column))
    return cells


def _d1_table(payload: dict, out_dir: Path) -> None:
    d1 = payload["d1_drowsiness"]
    per_video = payload["d1_per_video"]
    series = [
        ("ear_mar", "EAR/MAR global"),
        ("ear_mar_opt", "EAR/MAR per-driver"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    rows = []
    for key, label in series:
        m = d1[key]
        pc = m["per_class"]
        rows.append([
            label,
            _fmt(m["accuracy"]),
            _fmt(m["macro_f1"]),
            _fmt(m["balanced_accuracy"]),
            _fmt(m["alert_false_alarm_rate"]),
            _fmt(pc["drowsy"]["precision"]),
            _fmt(pc["drowsy"]["recall"]),
            _fmt(pc["yawning"]["precision"]),
            _fmt(pc["yawning"]["recall"]),
            _fmt(pc["drowsy"]["fpr"]),
            _fmt(pc["yawning"]["fpr"]),
            _fmt(per_video["gB9"][key]["accuracy"]),
            _fmt(per_video["gB9"][key]["macro_f1"]),
            _fmt(per_video["gE29"][key]["accuracy"]),
            _fmt(per_video["gE29"][key]["macro_f1"]),
        ])
    save_booktabs_table(
        ["Method", "Acc", "Macro-F1", "Bal. Acc", "Alert FAR", "Drowsy P",
         "Drowsy R", "Yawn P", "Yawn R", "Drowsy FPR", "Yawn FPR",
         "gB_9 Acc", "gB_9 F1", "gE_29 Acc", "gE_29 F1"],
        rows,
        out_dir / "ch4_d1_drowsiness_classification_table.png",
        col_widths=[0.145, 0.055, 0.07, 0.06, 0.07, 0.06, 0.06, 0.055, 0.055, 0.075, 0.065, 0.06, 0.055, 0.06, 0.055],
        font_size=6.9,
        fig_width=13.5,
        highlight_rows=(2,),
    )


def _d2_table(payload: dict, out_dir: Path) -> None:
    d2 = payload["d2_distraction"]
    series = [
        ("ear_mar", "EAR/MAR"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    session_order = [
        "gB_9-s1", "gB_9-s2", "gB_9-s3", "gB_9-s6",
        "gE_29-s1", "gE_29-s2", "gE_29-s3", "gE_29-s6",
    ]
    session_acc = {}
    for key, row in payload["d2_per_session"].items():
        label = row.get("label")
        if not label:
            parts = key.split("/")
            label = f"{row['participant']}-{parts[3]}" if len(parts) > 3 else row["participant"]
        session_acc[label] = row["accuracy"]

    rows = []
    for key, label in series:
        m = d2[key]
        pc = m["per_class"]
        rows.append([
            label,
            _fmt(m["accuracy"]),
            _fmt(m["macro_f1"]),
            _fmt(m["balanced_accuracy"]),
            _fmt(pc["alert"]["precision"]),
            _fmt(pc["alert"]["recall"]),
            _fmt(pc["distracted"]["precision"]),
            _fmt(pc["distracted"]["recall"]),
            _fmt(m["false_alarm_rate"]),
            *[_fmt(session_acc[s][key]) for s in session_order],
        ])
    save_booktabs_table(
        ["Method", "Acc", "Macro-F1", "Bal. Acc", "Alert P", "Alert R",
         "Dist. P", "Dist. R", "FPR", *session_order],
        rows,
        out_dir / "ch4_d2_distraction_classification_table.png",
        col_widths=[0.12, 0.055, 0.075, 0.06, 0.06, 0.06, 0.055, 0.055, 0.05] + [0.05] * 8,
        font_size=6.9,
        fig_width=14.0,
        highlight_rows=(1,),
    )


def _d3_table(payload: dict, out_dir: Path) -> None:
    data = payload["d3_trigger_lag"]
    series = [
        ("ear_mar", "EAR/MAR global"),
        ("ear_mar_opt", "EAR/MAR per-driver"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    rows = []
    for event, event_label in (("DROWSY", "Drowsy"), ("YAWNING", "Yawning")):
        for key, label in series:
            m = data[event][key]
            median = _fmt(m["median_s"], 3)
            iqr = (
                f"{_fmt(m['q1_s'], 3)}–{_fmt(m['q3_s'], 3)}"
                if m.get("q1_s") is not None and m.get("q3_s") is not None
                else "—"
            )
            rows.append([
                event_label,
                label,
                str(m.get("events", "")),
                f"{m.get('detected', 0)}/{m.get('events', 0)}",
                f"{m.get('effective_before_end', 0)}/{m.get('events', 0)}",
                f"{m.get('within_deadline', 0)}/{m.get('events', 0)}",
                median,
                iqr,
                _fmt(m["p90_s"], 3),
            ])
    save_booktabs_table(
        ["Event", "Method", "n", "Detected", "Before end", "Within 1 s",
         "Median (s)", "IQR (s)", "P90 (s)"],
        rows,
        out_dir / "ch4_d3_alert_trigger_lag_table.png",
        col_widths=[0.09, 0.235, 0.055, 0.10, 0.105, 0.10, 0.10, 0.13, 0.09],
        font_size=7.8,
        fig_width=10.5,
        left_cols=(0, 1),
        highlight_rows=(2, 7),
    )


def _d4_table(payload: dict, out_dir: Path) -> None:
    data = payload["d4_recovery"]["summary"]
    series = [
        ("ear_mar", "EAR/MAR global"),
        ("ear_mar_opt", "EAR/MAR per-driver"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    rows = []
    for event, event_label in (("DROWSY", "Drowsy"), ("YAWNING", "Yawning")):
        for key, label in series:
            m = data[event][key]
            rows.append([
                event_label,
                label,
                str(m.get("detected", 0)),
                str(m.get("active_at_end", 0)),
                str(m.get("already_alert_at_end", 0)),
                str(m.get("recovered", 0)),
                _fmt(m.get("recovery_rate")),
                _fmt(m.get("median_s"), 3),
                _fmt(m.get("p90_s"), 3),
                str(m.get("censored", 0)),
            ])
    save_booktabs_table(
        ["Event", "Method", "Detected", "Active end", "Already alert",
         "Recovered", "Rate", "Median (s)", "P90 (s)", "Censored"],
        rows,
        out_dir / "ch4_d4_recovery_latency_table.png",
        col_widths=[0.08, 0.17] + [0.09375] * 8,
        font_size=7.6,
        fig_width=11.5,
        left_cols=(0, 1),
        highlight_rows=(2, 7),
    )


def _d5_table(payload: dict, out_dir: Path) -> None:
    data = payload["d5_resources"]["methods"]
    series = [
        ("ear_mar", "EAR/MAR"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    rows = []
    for key, label in series:
        m = data[key]
        rows.append([
            label,
            f"{float(m['latency_ms']):,.1f} ms",
            f"{float(m['throughput_per_s']):.3f}/s",
            f"{float(m['peak_memory_mb']):,.0f} MB",
            f"{float(m['artifact_mb']):,.1f} MB",
            "—" if m.get("cpu_ms_per_frame") is None else f"{float(m['cpu_ms_per_frame']):,.1f} ms",
            "—" if m.get("setup_ms") is None else f"{float(m['setup_ms']):,.1f} ms",
        ])
    save_booktabs_table(
        ["Method", "Latency", "Throughput", "Peak memory", "Artifact",
         "CPU ms/frame", "Setup"],
        rows,
        out_dir / "ch4_d5_edge_resources_table.png",
        col_widths=[0.15, 0.14, 0.13, 0.15, 0.13, 0.15, 0.15],
        font_size=8.5,
        fig_width=9.0,
        highlight_rows=(1,),
    )


def _d1_split_tables(payload: dict, out_dir: Path) -> None:
    d1 = payload["d1_drowsiness"]
    per_video = payload["d1_per_video"]
    series = [
        ("ear_mar", "EAR/MAR global"),
        ("ear_mar_opt", "EAR/MAR per-driver"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]

    overall_rows = []
    precision_rows = []
    per_video_rows = []
    for key, label in series:
        m = d1[key]
        pc = m["per_class"]
        overall_rows.append([
            label,
            _fmt(m["accuracy"]),
            _fmt(m["macro_f1"]),
            _fmt(m["balanced_accuracy"]),
            _fmt(m["alert_false_alarm_rate"]),
            _fmt(pc["drowsy"]["recall"]),
            _fmt(pc["yawning"]["recall"]),
        ])
        precision_rows.append([
            label,
            _fmt(pc["drowsy"]["precision"]),
            _fmt(pc["yawning"]["precision"]),
            _fmt(pc["drowsy"]["fpr"]),
            _fmt(pc["yawning"]["fpr"]),
        ])
        per_video_rows.append([
            label,
            _fmt(per_video["gB9"][key]["accuracy"]),
            _fmt(per_video["gB9"][key]["macro_f1"]),
            _fmt(per_video["gE29"][key]["accuracy"]),
            _fmt(per_video["gE29"][key]["macro_f1"]),
        ])

    save_booktabs_table(
        ["Method", "Acc", "Macro-F1", "Bal. Acc", "Alert FAR", "Drowsy R", "Yawn R"],
        overall_rows,
        out_dir / "ch4_d1_overall_table.png",
        col_widths=[0.28, 0.12, 0.13, 0.12, 0.13, 0.12, 0.12],
        font_size=7.4,
        fig_width=6.8,
        highlight_rows=(2,),
        best_cells=_best_cells(overall_rows, higher=(1, 2, 3, 5, 6), lower=(4,)),
    )
    save_booktabs_table(
        ["Method", "Drowsy P", "Yawn P", "Drowsy FPR", "Yawn FPR"],
        precision_rows,
        out_dir / "ch4_d1_precision_fpr_table.png",
        col_widths=[0.36, 0.16, 0.16, 0.16, 0.16],
        font_size=7.6,
        fig_width=6.8,
        highlight_rows=(2,),
        best_cells=_best_cells(precision_rows, higher=(1, 2), lower=(3, 4)),
    )
    save_booktabs_table(
        ["Method", "gB_9 Acc", "gB_9 F1", "gE_29 Acc", "gE_29 F1"],
        per_video_rows,
        out_dir / "ch4_d1_per_video_table.png",
        col_widths=[0.36, 0.16, 0.16, 0.16, 0.16],
        font_size=7.6,
        fig_width=6.8,
        highlight_rows=(2,),
        best_cells=_best_cells(per_video_rows, higher=(1, 2, 3, 4)),
    )


def _d2_split_tables(payload: dict, out_dir: Path) -> None:
    d2 = payload["d2_distraction"]
    series = [
        ("ear_mar", "EAR/MAR"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    session_order = [
        "gB_9-s1", "gB_9-s2", "gB_9-s3", "gB_9-s6",
        "gE_29-s1", "gE_29-s2", "gE_29-s3", "gE_29-s6",
    ]
    session_acc = {}
    for key, row in payload["d2_per_session"].items():
        label = row.get("label")
        if not label:
            parts = key.split("/")
            label = f"{row['participant']}-{parts[3]}" if len(parts) > 3 else row["participant"]
        session_acc[label] = row["accuracy"]

    overall_rows = []
    session_rows = []
    for key, label in series:
        m = d2[key]
        pc = m["per_class"]
        overall_rows.append([
            label,
            _fmt(m["accuracy"]),
            _fmt(m["macro_f1"]),
            _fmt(m["balanced_accuracy"]),
            _fmt(pc["alert"]["precision"]),
            _fmt(pc["alert"]["recall"]),
            _fmt(pc["distracted"]["precision"]),
            _fmt(pc["distracted"]["recall"]),
            _fmt(m["false_alarm_rate"]),
        ])
        session_rows.append([
            label,
            *[_fmt(session_acc[s][key]) for s in session_order],
        ])

    save_booktabs_table(
        ["Method", "Acc", "Macro-F1", "Bal. Acc", "Alert P", "Alert R",
         "Dist. P", "Dist. R", "FPR"],
        overall_rows,
        out_dir / "ch4_d2_overall_table.png",
        col_widths=[0.20, 0.095, 0.115, 0.10, 0.095, 0.095, 0.095, 0.095, 0.09],
        font_size=6.6,
        fig_width=6.8,
        highlight_rows=(1,),
        best_cells=_best_cells(overall_rows, higher=(1, 2, 3, 4, 5, 6, 7), lower=(8,)),
    )
    for prefix, sessions in (
        ("gB9", session_order[:4]),
        ("gE29", session_order[4:]),
    ):
        indices = [session_order.index(s) for s in sessions]
        rows = [[row[0], *[row[i + 1] for i in indices]] for row in session_rows]
        save_booktabs_table(
            ["Method", *sessions],
            rows,
            out_dir / f"ch4_d2_sessions_{prefix}_table.png",
            col_widths=[0.34, 0.165, 0.165, 0.165, 0.165],
            font_size=7.4,
            fig_width=6.8,
            highlight_rows=(1,),
            best_cells=_best_cells(rows, higher=(1, 2, 3, 4)),
        )


def _d3_split_tables(payload: dict, out_dir: Path) -> None:
    data = payload["d3_trigger_lag"]
    series = [
        ("ear_mar", "EAR/MAR global"),
        ("ear_mar_opt", "EAR/MAR per-driver"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    coverage_rows = []
    timing_rows = []
    for event, event_label in (("DROWSY", "Drowsy"), ("YAWNING", "Yawning")):
        for key, label in series:
            m = data[event][key]
            coverage_rows.append([
                event_label,
                label,
                str(m.get("events", "")),
                f"{m.get('detected', 0)}/{m.get('events', 0)}",
                f"{m.get('effective_before_end', 0)}/{m.get('events', 0)}",
                f"{m.get('within_deadline', 0)}/{m.get('events', 0)}",
            ])
            timing_rows.append([
                event_label,
                label,
                _fmt(m["median_s"], 3),
                (
                    f"{_fmt(m['q1_s'], 3)}–{_fmt(m['q3_s'], 3)}"
                    if m.get("q1_s") is not None and m.get("q3_s") is not None
                    else "—"
                ),
                _fmt(m["p90_s"], 3),
            ])

    save_booktabs_table(
        ["Event", "Method", "n", "Detected", "Before end", "Within 1 s"],
        coverage_rows,
        out_dir / "ch4_d3_coverage_table.png",
        col_widths=[0.12, 0.30, 0.08, 0.16, 0.18, 0.16],
        font_size=7.6,
        fig_width=6.8,
        left_cols=(0, 1),
        highlight_rows=(2, 7),
        best_cells=_best_cells(coverage_rows, higher=(3, 4, 5), group_col=0),
    )
    save_booktabs_table(
        ["Event", "Method", "Median (s)", "IQR (s)", "P90 (s)"],
        timing_rows,
        out_dir / "ch4_d3_timing_table.png",
        col_widths=[0.12, 0.30, 0.19, 0.22, 0.17],
        font_size=7.6,
        fig_width=6.8,
        left_cols=(0, 1),
        highlight_rows=(2, 7),
        best_cells=_best_cells(timing_rows, lower=(2, 3, 4), group_col=0),
    )


def _d4_split_tables(payload: dict, out_dir: Path) -> None:
    data = payload["d4_recovery"]["summary"]
    series = [
        ("ear_mar", "EAR/MAR global"),
        ("ear_mar_opt", "EAR/MAR per-driver"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    active_rows = []
    outcome_rows = []
    for event, event_label in (("DROWSY", "Drowsy"), ("YAWNING", "Yawning")):
        for key, label in series:
            m = data[event][key]
            active_rows.append([
                event_label,
                label,
                str(m.get("detected", 0)),
                str(m.get("active_at_end", 0)),
                str(m.get("already_alert_at_end", 0)),
            ])
            outcome_rows.append([
                event_label,
                label,
                str(m.get("recovered", 0)),
                _fmt(m.get("recovery_rate")),
                _fmt(m.get("median_s"), 3),
                _fmt(m.get("p90_s"), 3),
                str(m.get("censored", 0)),
            ])

    save_booktabs_table(
        ["Event", "Method", "Detected", "Active end", "Already alert"],
        active_rows,
        out_dir / "ch4_d4_active_table.png",
        col_widths=[0.12, 0.28, 0.18, 0.20, 0.22],
        font_size=7.4,
        fig_width=6.8,
        left_cols=(0, 1),
        highlight_rows=(2, 7),
        best_cells=_best_cells(active_rows, higher=(2, 3), group_col=0),
    )
    save_booktabs_table(
        ["Event", "Method", "Recovered", "Rate", "Median (s)", "P90 (s)", "Censored"],
        outcome_rows,
        out_dir / "ch4_d4_outcome_table.png",
        col_widths=[0.10, 0.24, 0.11, 0.09, 0.16, 0.15, 0.15],
        font_size=7.0,
        fig_width=6.8,
        left_cols=(0, 1),
        highlight_rows=(2, 7),
        best_cells=_best_cells(outcome_rows, higher=(2, 3), lower=(4, 5, 6), group_col=0),
    )


def _d5_split_table(payload: dict, out_dir: Path) -> None:
    data = payload["d5_resources"]["methods"]
    series = [
        ("ear_mar", "EAR/MAR"),
        ("cnn", "CNN"),
        ("llm", "LLM 3B"),
        ("llm_7b", "LLM 7B"),
    ]
    latency_rows = []
    memory_rows = []
    for key, label in series:
        m = data[key]
        latency_rows.append([
            label,
            f"{float(m['latency_ms']):,.1f} ms",
            f"{float(m['throughput_per_s']):.3f}/s",
            "—" if m.get("setup_ms") is None else f"{float(m['setup_ms']):,.1f} ms",
        ])
        memory_rows.append([
            label,
            f"{float(m['peak_memory_mb']):,.0f} MB",
            f"{float(m['artifact_mb']):,.1f} MB",
            "—" if m.get("cpu_ms_per_frame") is None else f"{float(m['cpu_ms_per_frame']):,.1f} ms",
        ])
    save_booktabs_table(
        ["Method", "Latency", "Throughput", "Setup"],
        latency_rows,
        out_dir / "ch4_d5_latency_table.png",
        col_widths=[0.28, 0.24, 0.24, 0.24],
        font_size=8.0,
        fig_width=6.8,
        highlight_rows=(1,),
        best_cells=_best_cells(latency_rows, lower=(1, 3), higher=(2,)),
    )
    save_booktabs_table(
        ["Method", "Peak memory", "Artifact", "CPU ms/frame"],
        memory_rows,
        out_dir / "ch4_d5_memory_table.png",
        col_widths=[0.28, 0.24, 0.22, 0.26],
        font_size=7.8,
        fig_width=6.8,
        highlight_rows=(1,),
        best_cells=_best_cells(memory_rows, lower=(1, 2, 3)),
    )


def save_all_tables(payload: dict, out_dir: Path) -> None:
    _d1_split_tables(payload, out_dir)
    _d2_split_tables(payload, out_dir)
    _d3_split_tables(payload, out_dir)
    _d4_split_tables(payload, out_dir)
    _d5_split_table(payload, out_dir)


# ---------------------------------------------------------------- D1
D1_SERIES = [
    ("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
    ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
    ("cnn", "CNN", COLORS["cnn"]),
    ("llm", "LLM 3B", COLORS["llm"]),
    ("llm_7b", "LLM 7B", COLORS["llm_7b"]),
]


def plot_d1(d1: dict, per_video: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(COL_W, 8.5),
        gridspec_kw={"height_ratios": [1.12, 1.12, 0.82, 0.82], "hspace": 0.58},
    )
    ax_a, ax_b, ax_c, ax_d = axes
    width = 0.8 / len(D1_SERIES)

    groups_a = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-\nF1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_recall", "Alert\nrecall"),
        ("drowsy_recall", "Drowsy\nrecall"),
        ("yawning_recall", "Yawning\nrecall"),
    ]
    x = np.arange(len(groups_a))
    for index, (key, _, color) in enumerate(D1_SERIES):
        values = [
            d1[key]["per_class"][metric.replace("_recall", "")]["recall"]
            if metric.endswith("_recall")
            else d1[key][metric]
            for metric, _ in groups_a
        ]
        bars = ax_a.bar(
            x + (index - (len(D1_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            label=key,
            zorder=2,
        )
        value_label(ax_a, bars, values, fontsize=5.3)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups_a], fontsize=6.8)
    ax_a.set_ylim(0, 1.14)
    ax_a.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_a, "D1a  Overall accuracy and class recall (higher is better)", "Score")

    groups_b = [
        ("alert_precision", "Alert\nprecision"),
        ("drowsy_precision", "Drowsy\nprecision"),
        ("yawning_precision", "Yawning\nprecision"),
        ("alert_far", "Alert false\nalarm rate"),
        ("drowsy_fpr", "Drowsy\nFPR"),
        ("yawning_fpr", "Yawning\nFPR"),
    ]
    for index, (key, _, color) in enumerate(D1_SERIES):
        values = []
        for metric, _ in groups_b:
            if metric == "alert_far":
                values.append(d1[key]["alert_false_alarm_rate"])
            elif metric.endswith("_precision"):
                values.append(d1[key]["per_class"][metric.replace("_precision", "")]["precision"])
            else:
                values.append(d1[key]["per_class"][metric.replace("_fpr", "")]["fpr"])
        bars = ax_b.bar(
            x + (index - (len(D1_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        value_label(ax_b, bars, values, fontsize=5.3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([label for _, label in groups_b], fontsize=6.6)
    ax_b.set_ylim(0, 1.14)
    ax_b.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_b, "D1b  Precision (higher) vs FAR/FPR (lower)", "Score")

    targets = list(per_video.keys())
    xv = np.arange(len(targets))
    for ax, metric_key, title in (
        (ax_c, "macro_f1", "D1c  Per-video macro-F1"),
        (ax_d, "accuracy", "D1d  Per-video accuracy"),
    ):
        for index, (key, _, color) in enumerate(D1_SERIES):
            values = [per_video[target][key][metric_key] for target in targets]
            bars = ax.bar(
                xv + (index - (len(D1_SERIES) - 1) / 2.0) * width,
                values,
                width=width,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )
            value_label(ax, bars, values, fontsize=5.6)
        ax.set_xticks(xv)
        ax.set_xticklabels(
            [{"gB9": "gB_9 (no glasses)", "gE29": "gE_29 (glasses)"}.get(t, t) for t in targets],
            fontsize=7.2,
        )
        ax.set_ylim(0, 1.10)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        style_axis(ax, title, "Score")

    figure_header(
        fig,
        "D1  Drowsiness classification on the held-out\ngB_9 + gE_29 samples",
        "271 one-second samples; identical frames and DMD OpenLABEL labels for every method.\n"
        "Alert FAR = P(non-alert | true alert); FPR is one-vs-rest. EAR/MAR per-driver is an oracle\n"
        "per-video calibration (upper bound). LLM arms receive a threshold-free 10 s window.",
        top=0.938,
    )
    series_legend(fig, D1_SERIES, y=0.014, ncol=5)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.858, bottom=0.078)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Figure: {out_path}")


# ---------------------------------------------------------------- D2
D2_SERIES = [
    ("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
    ("cnn", "CNN", COLORS["cnn"]),
    ("llm", "LLM 3B", COLORS["llm"]),
    ("llm_7b", "LLM 7B", COLORS["llm_7b"]),
]


def plot_d2(d2: dict, per_session: dict, payload: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(COL_W, 8.3),
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.34},
    )
    ax_a, ax_b = axes
    width = 0.8 / len(D2_SERIES)

    groups = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-\nF1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_precision", "Alert\nprecision"),
        ("alert_recall", "Alert\nrecall"),
        ("distracted_precision", "Distracted\nprecision"),
        ("distracted_recall", "Distracted\nrecall"),
        ("false_alarm_rate", "False alarm\nrate (FPR)"),
    ]
    x = np.arange(len(groups))
    for index, (key, _, color) in enumerate(D2_SERIES):
        values = []
        for metric, _ in groups:
            if metric.endswith("_precision") or metric.endswith("_recall"):
                cls, stat = metric.split("_", 1)
                values.append(d2[key]["per_class"][cls][stat])
            else:
                values.append(d2[key][metric])
        bars = ax_a.bar(
            x + (index - (len(D2_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        value_label(ax_a, bars, values, fontsize=5.5)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups], fontsize=6.5)
    ax_a.set_ylim(0, 1.14)
    ax_a.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_a, "D2a  Distraction classification (DISTRACTED is the positive class)", "Score")

    sessions = sorted(per_session.items(), key=lambda item: (item[1]["participant"], item[1]["label"]))
    xs = np.arange(len(sessions))
    for index, (key, _, color) in enumerate(D2_SERIES):
        values = [row["accuracy"][key] for _, row in sessions]
        bars = ax_b.bar(
            xs + (index - (len(D2_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        value_label(ax_b, bars, values, fontsize=5.2)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([row["label"] for _, row in sessions], rotation=38, ha="right", fontsize=6.4)
    ax_b.set_ylim(0, 1.14)
    ax_b.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_b, "D2b  Per-session accuracy (8 sessions, sorted by participant)", "Accuracy")

    figure_header(
        fig,
        "D2  Distraction detection with LLM 3B and LLM 7B",
        f"{payload['samples']} sampled frames and DMD labels for all methods "
        f"({payload['class_counts']['alert']} alert / {payload['class_counts']['distracted']} distracted).\n"
        "Both LLMs use the same threshold-free 10 s window; the yaw baseline is a preprocessing\n"
        "constant, not a prompt input.",
        top=0.934,
    )
    series_legend(fig, D2_SERIES, y=0.012, ncol=4)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.862, bottom=0.155)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Figure: {out_path}")


# ---------------------------------------------------------------- D3
EVENT_KEYS = ["DROWSY", "YAWNING"]
EVENT_LABEL = {"DROWSY": "Drowsy", "YAWNING": "Yawn"}
D3_SERIES = [
    ("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
    ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
    ("cnn", "CNN", COLORS["cnn"]),
    ("llm", "LLM 3B", COLORS["llm"]),
    ("llm_7b", "LLM 7B", COLORS["llm_7b"]),
]


def plot_d3(d3: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(COL_W, 8.4),
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.34},
    )
    ax_a, ax_b = axes

    rows = []
    for event in EVENT_KEYS:
        for key, label, color in D3_SERIES:
            entry = d3[event][key]
            rows.append((event, key, label, color, entry))
    ys = np.arange(len(rows))[::-1]
    for y, (_, _, _, color, entry) in zip(ys, rows):
        median = entry["median_s"]
        if median is None:
            ax_a.text(0.05, y, "n/a (0 detections)", va="center", ha="left", fontsize=6.2, color="#666666")
            ax_a.plot([0], [y], marker="|", color=color, markersize=7, zorder=3)
            continue
        q1 = entry["q1_s"] if entry["q1_s"] is not None else median
        q3 = entry["q3_s"] if entry["q3_s"] is not None else median
        ax_a.barh([y], [median], height=0.64, color=color, edgecolor="white", linewidth=0.5, zorder=2)
        ax_a.errorbar(
            [median],
            [y],
            xerr=[[max(0.0, median - q1)], [max(0.0, q3 - median)]],
            fmt="none",
            ecolor="#333333",
            elinewidth=0.9,
            capsize=2.5,
            zorder=4,
        )
        ax_a.text(
            max(q3, median) + 0.06,
            y,
            f"{median:.2f} s  (n={entry['n']})",
            va="center",
            ha="left",
            fontsize=5.9,
            zorder=5,
        )
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([f"{EVENT_LABEL[e]} · {label}" for e, _, label, _, _ in rows], fontsize=6.7)
    ax_a.set_xlim(0, 6.4)
    ax_a.set_xlabel("Δt_alert: event onset → verified non-alert state (s)")
    style_axis(
        ax_a,
        "D3a  Alert trigger lag (median, IQR)",
        grid_axis="x",
    )
    ax_a.axhline(4.5, color="#cccccc", linewidth=0.7, zorder=1)

    rates = [
        ("detection_rate", "Detected\nany"),
        ("effective_rate", "Before\nevent end"),
        ("within_deadline_rate", "Within\n1 s"),
    ]
    xr = np.arange(len(rates))
    width = 0.8 / len(D3_SERIES)
    totals = {key: sum(d3[e][key]["events"] for e in EVENT_KEYS) for key, _, _ in D3_SERIES}
    for index, (key, _, color) in enumerate(D3_SERIES):
        values = []
        for metric, _ in rates:
            hits = sum(
                d3[e][key]["detected"]
                if metric == "detection_rate"
                else d3[e][key]["effective_before_end"]
                if metric == "effective_rate"
                else d3[e][key]["within_deadline"]
                for e in EVENT_KEYS
            )
            values.append(100.0 * hits / max(totals[key], 1))
        bars = ax_b.bar(
            xr + (index - (len(D3_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        for bar, value in zip(bars, values):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.5,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=5.9,
                rotation=90,
            )
    ax_b.set_xticks(xr)
    ax_b.set_xticklabels([label for _, label in rates], fontsize=7.4)
    ax_b.set_ylim(0, 118)
    ax_b.set_yticks(np.arange(0, 101, 20))
    ax_b.set_ylabel("Events (%)")
    style_axis(ax_b, "D3b  Coverage and deadline performance")

    figure_header(
        fig,
        "D3  Alert trigger lag on independent DMD events\n(gB_9 + gE_29)",
        "Δt_alert includes each method's inference latency (12.3 ms rule, 66.4 ms four-head\n"
        "CNN, 2.83 s / 3.51 s LLM) and is measured from the event onset. Misses are counted in D3b;\n"
        "the median uses detected events only, so it must always be read with n.",
        top=0.934,
    )
    series_legend(fig, D3_SERIES, y=0.010, ncol=5)
    fig.subplots_adjust(left=0.30, right=0.98, top=0.855, bottom=0.115)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Figure: {out_path}")


# ---------------------------------------------------------------- D4
def plot_d4(summary: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(COL_W, 8.5),
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.34},
    )
    ax_a, ax_b = axes

    rows = []
    for event in EVENT_KEYS:
        for key, label, color in D3_SERIES:
            entry = summary[event][key]
            rows.append((event, key, label, color, entry))
    ys = np.arange(len(rows))[::-1]

    for y, (_, _, _, color, entry) in zip(ys, rows):
        median = entry["median_s"]
        if median is None:
            ax_a.text(0.04, y, "n/a (no recovery)", va="center", ha="left", fontsize=6.2, color="#666666")
            ax_a.plot([0], [y], marker="|", color=color, markersize=7, zorder=3)
            continue
        q1 = entry["q1_s"] if entry["q1_s"] is not None else median
        q3 = entry["q3_s"] if entry["q3_s"] is not None else median
        ax_a.barh([y], [median], height=0.64, color=color, edgecolor="white", linewidth=0.5, zorder=2)
        ax_a.errorbar(
            [median],
            [y],
            xerr=[[max(0.0, median - q1)], [max(0.0, q3 - median)]],
            fmt="none",
            ecolor="#333333",
            elinewidth=0.9,
            capsize=2.5,
            zorder=4,
        )
        ax_a.text(
            max(q3, median) + 0.1,
            y,
            f"{median:.3f} s  (n={entry['n']})",
            va="center",
            ha="left",
            fontsize=5.9,
            zorder=5,
        )
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([f"{EVENT_LABEL[e]} · {label}" for e, _, label, _, _ in rows], fontsize=6.7)
    ax_a.set_xlim(0, 8.0)
    ax_a.set_xlabel("Δt_recovery: event end → first sustained ALERT (s)")
    ax_a.axhline(4.5, color="#cccccc", linewidth=0.7, zorder=1)
    style_axis(
        ax_a,
        "D4a  Recovery latency (median, IQR)",
        grid_axis="x",
    )

    cats = []
    vals = []
    colors = []
    for event in EVENT_KEYS:
        for key, label, color in D3_SERIES:
            entry = summary[event][key]
            cats.append(f"{EVENT_LABEL[event]} · {label}  ({entry['recovered']}/{entry['active_at_end']})")
            vals.append(100.0 * entry["recovery_rate"])
            colors.append(color)
    ys2 = np.arange(len(cats))[::-1]
    bars = ax_b.barh(ys2, vals, height=0.64, color=colors, edgecolor="white", linewidth=0.5, zorder=2)
    for bar, value in zip(bars, vals):
        ax_b.text(value + 1.4, bar.get_y() + bar.get_height() / 2.0, f"{value:.0f}%", va="center",
                  ha="left", fontsize=6.0)
    ax_b.set_yticks(ys2)
    ax_b.set_yticklabels(cats, fontsize=6.5)
    ax_b.set_xlim(0, 112)
    ax_b.set_xlabel("Recovered within 10 s (%)")
    style_axis(
        ax_b,
        "D4b  Recovery rate (active near event end)",
        grid_axis="x",
    )

    figure_header(
        fig,
        "D4  Recovery latency with LLM 3B and LLM 7B",
        "Recovery = first sustained ALERT after the ground-truth event end; 0.5 s sustain for\n"
        "CNN / EAR-MAR, 1.0 s for the 1 Hz LLM streams. Scored only when the method was active\n"
        "near the end, so a method that missed the event cannot earn a free 0 s.",
        top=0.934,
    )
    series_legend(fig, D3_SERIES, y=0.010, ncol=5)
    fig.subplots_adjust(left=0.30, right=0.98, top=0.855, bottom=0.115)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Figure: {out_path}")


# ---------------------------------------------------------------- D5
def plot_d5(resources: dict, out_path: Path) -> None:
    methods = resources["methods"]
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(COL_W, 8.5),
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.0, 1.0], "hspace": 0.58},
    )
    ax_lat, ax_thr, ax_mem, ax_art = axes

    order = [
        ("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
        ("cnn", "CNN", COLORS["cnn"]),
        ("llm", "LLM 3B", COLORS["llm"]),
        ("llm_7b", "LLM 7B", COLORS["llm_7b"]),
    ]

    def panel(ax, values, labels, colors, title, ylabel, fmt, log_scale=True):
        positions = np.arange(len(values))
        numeric = [float(v) for v in values if v is not None]
        top = max(numeric) if numeric else 1.0
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(min(numeric) / 2.0, top * 5.0)
        else:
            ax.set_ylim(0, top * 1.28)
        for position, value, color in zip(positions, values, colors):
            if value is None:
                ax.text(position, top * 0.5, "n/a", ha="center", va="center", fontsize=6.0, color="#666666")
                continue
            ax.bar([position], [value], color=color, edgecolor="white", linewidth=0.5, zorder=2)
            text_y = value * 1.14 if log_scale else value + top * 0.025
            ax.text(position, text_y, fmt(value), ha="center", va="bottom", fontsize=6.0)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=6.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        style_axis(ax, title, ylabel)

    def latency_fmt(v: float) -> str:
        return f"{v:.3f} ms" if v < 1 else f"{v:.1f} ms" if v < 100 else f"{v:,.0f} ms"

    def throughput_fmt(v: float) -> str:
        return f"{v:.3f}/s" if v < 1 else f"{v:.1f}/s" if v < 100 else f"{v:,.0f}/s"

    labels = [label for _, label, _ in order]
    colors = [color for _, _, color in order]
    panel(ax_lat, [methods[k]["latency_ms"] for k, _, _ in order], labels, colors,
          "D5a  End-to-end latency (log scale)", "Milliseconds", latency_fmt)
    panel(ax_thr, [methods[k]["throughput_per_s"] for k, _, _ in order], labels, colors,
          "D5b  Throughput (log scale)", "Updates per second", throughput_fmt)

    mem_order = [
        ("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
        ("cnn", "CNN", COLORS["cnn"]),
        ("llm", "LLM 3B\n(GPU)", COLORS["llm"]),
        ("llm_7b", "LLM 7B\n(GPU)", COLORS["llm_7b"]),
    ]
    panel(ax_mem, [methods[k]["peak_memory_mb"] for k, _, _ in mem_order],
          [l for _, l, _ in mem_order], [c for _, _, c in mem_order],
          "D5c  Peak memory (four-head eye+mouth pipeline for CNN)", "Megabytes",
          lambda v: f"{v:,.0f} MB", log_scale=False)

    art_order = [
        ("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
        ("cnn", "CNN", COLORS["cnn"]),
        ("llm", "qwen2.5:3b", COLORS["llm"]),
        ("llm_7b", "qwen2.5:7b", COLORS["llm_7b"]),
    ]
    panel(ax_art, [methods[k]["artifact_mb"] for k, _, _ in art_order],
          [l for _, l, _ in art_order], [c for _, _, c in art_order],
          "D5d  Model artifact size", "Megabytes",
          lambda v: f"{v:,.1f} MB", log_scale=False)

    figure_header(
        fig,
        "D5  Hardware and edge resources with the LLMs (3B vs 7B)",
        f"{methods['llm']['latency_ms'] / 1000.0:.2f} s (3B) and "
        f"{methods['llm_7b']['latency_ms'] / 1000.0:.2f} s (7B) are one measurement-only state call.\n"
        "CNN memory is the four-head peak RSS (648 MB); video decode is included in its\n"
        "wall-clock throughput. LLM memory is Ollama VRAM (3B 2.2 GB / 7B 4.8 GB).",
        top=0.936,
    )
    fig.subplots_adjust(left=0.115, right=0.985, top=0.855, bottom=0.055)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Figure: {out_path}")


def backup_existing(paths: list[Path]) -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for path in paths:
        destination = BACKUP_DIR / path.name
        if path.exists() and not destination.exists():
            shutil.copy2(path, destination)
    print(f"Backup of the previous landscape figures: {BACKUP_DIR}")


def main() -> None:
    payload = load_payload()
    targets = {
        "d1": OUT_DIR / "ch4_d1_drowsiness_classification.png",
        "d2": OUT_DIR / "ch4_d2_distraction_classification.png",
        "d3": OUT_DIR / "ch4_d3_alert_trigger_lag.png",
        "d4": OUT_DIR / "ch4_d4_recovery_latency.png",
        "d5": OUT_DIR / "ch4_d5_edge_resources.png",
    }
    backup_existing(list(targets.values()))

    plot_d1(payload["d1_drowsiness"], payload["d1_per_video"], targets["d1"])
    plot_d2(
        payload["d2_distraction"],
        payload["d2_per_session"],
        {"samples": 328, "class_counts": {"alert": 136, "distracted": 192}},
        targets["d2"],
    )
    plot_d3(payload["d3_trigger_lag"], targets["d3"])
    plot_d4(payload["d4_recovery"]["summary"], targets["d4"])
    plot_d5(payload["d5_resources"], targets["d5"])

    save_all_tables(payload, OUT_DIR)


if __name__ == "__main__":
    main()
