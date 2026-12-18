"""Render the result tables of the report from the run artifacts.

Two output modes:

* ``--latex`` (called by ``scripts/build_report_latex.py``): writes one LaTeX
  table snippet per table into ``outputs/tables/``; ``docs/report.tex``
  ``\\input``s them.
* default: replaces the Markdown ``<!-- table:name --> ... <!-- /table -->``
  blocks of the README (and of any ``--report`` file) with a Markdown table
  built from the files the runs produced:

  * ``outputs/metrics/<run>_<split>.json`` - validation and test metrics,
  * ``outputs/tuning/<task>/<method>_search_trials.csv`` - tuning trials,
  * ``outputs/tuning/<task>/tuning_comparison.json`` - the search comparison.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/build_report_tables.py
    PYTHONPATH=. .venv/bin/python scripts/build_report_tables.py --latex   # writes LaTeX snippets
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METRICS_DIR = ROOT / "outputs" / "metrics"
TUNING_DIR = ROOT / "outputs" / "tuning"

# The headline metric each task's tuning trials report (the trial CSVs write
# val_acc for classification and the task metric for the two M2 tasks).
TUNING_METRIC = {
    "classification": "val_acc",
    "colorization": "psnr",
    "captioning": "bleu4",
}
TUNING_METRIC_LABEL = {
    "val_acc": "Val acc",
    "psnr": "PSNR (dB)",
    "bleu4": "BLEU-4",
}
LATEX_TABLE_DIR = ROOT / "outputs" / "tables"


def load_metrics(name: str) -> Optional[Dict]:
    """Load the metrics of a run; the values live under the ``metrics`` key."""
    payload = load_payload(name)
    if payload is None:
        return None
    metrics = payload.get("metrics", payload)
    return metrics if isinstance(metrics, dict) else None


def load_payload(name: str) -> Optional[Dict]:
    """Load the whole metrics file (run name, split and metrics)."""
    path = METRICS_DIR / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else None


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters."""
    if not isinstance(text, str):
        text = str(text)
    # Handle already-escaped underscores (from previous runs)
    text = text.replace(r'\textbackslash{}_', '_')
    # Order matters: backslash FIRST, then other chars
    replacements = [
        ('\\', r'\textbackslash{}'),
        ('&', r'\&'),
        ('%', r'\%'),
        ('$', r'\$'),
        ('#', r'\#'),
        ('_', r'\_'),
        ('{', r'\{'),
        ('}', r'\}'),
        ('~', r'\textasciitilde{}'),
        ('^', r'\textasciicircum{}'),
    ]
    for char, escaped in replacements:
        text = text.replace(char, escaped)
    return text


def fmt_latex(value, digits: int = 3) -> str:
    """Format a value for LaTeX output."""
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return escape_latex(str(value))


def colorization_val_table() -> str:
    rows = [
        ("Scratch CNN (ours)", "colorize_scratch"),
        ("ResNet50 (ours, M1 checkpoint)", "colorize_resnet50"),
    ]
    lines = [
        "| Model | PSNR (dB) | SSIM | L1 (ab) |",
        "|---|---:|---:|---:|",
    ]
    for label, run in rows:
        m = load_metrics(f"{run}_val")
        if not m:
            lines.append(f"| {label} | (not finished yet) | | |")
            continue
        lines.append(
            f"| {label} | {fmt(m.get('psnr'), 2)} | {fmt(m.get('ssim'))} | "
            f"{fmt(m.get('l1_ab'))} |"
        )
    baseline = load_metrics("colorize_resnet50_val")
    if baseline:
        lines.append(
            f"| *Grayscale input (baseline)* | "
            f"*{fmt(baseline.get('grayscale_baseline_psnr'), 2)}* | "
            f"*{fmt(baseline.get('grayscale_baseline_ssim'))}* | - |"
        )
    return "\n".join(lines)


def colorization_test_table() -> str:
    """The final test numbers of the *selected* colorization model."""
    lines = [
        "| Model | PSNR (dB) | SSIM | L1 (ab) |",
        "|---|---:|---:|---:|",
    ]
    final = load_metrics("final_colorization_test")
    if not final:
        lines.append("| (the final test evaluation has not run yet) | | | |")
        return "\n".join(lines)
    payload = load_payload("final_colorization_test") or {}
    run_name = payload.get("run_name", "the selected model")
    lines.append(
        f"| **{run_name} (selected)** | **{fmt(final.get('psnr'), 2)}** | "
        f"**{fmt(final.get('ssim'))}** | **{fmt(final.get('l1_ab'))}** |"
    )
    if "grayscale_baseline_psnr" in final:
        lines.append(
            f"| *Grayscale input (baseline)* | "
            f"*{fmt(final.get('grayscale_baseline_psnr'), 2)}* | "
            f"*{fmt(final.get('grayscale_baseline_ssim'))}* | - |"
        )
    return "\n".join(lines)


def captioning_val_table() -> str:
    rows = [
        ("Scratch CNN encoder (ours)", "caption_scratch"),
        ("ResNet50 encoder (ours, M1 checkpoint)", "caption_resnet50"),
    ]
    lines = [
        "| Encoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, run in rows:
        m = load_metrics(f"{run}_val")
        if not m:
            lines.append(f"| {label} | (not finished yet) | | | | |")
            continue
        lines.append(
            f"| {label} | {fmt(m.get('bleu1'))} | {fmt(m.get('bleu2'))} | "
            f"{fmt(m.get('bleu3'))} | {fmt(m.get('bleu4'))} | "
            f"{fmt(m.get('rouge_l'))} |"
        )
    lines.extend(_captioning_baseline_rows("caption_resnet50", "caption_scratch"))
    return "\n".join(lines)


def _captioning_baseline_rows(*runs: str) -> List[str]:
    """The trivial baseline row (the most frequent training caption).

    The baseline is the same for every run of a split, so the first run whose
    metrics file carries it is used.
    """
    for run in runs:
        m = load_metrics(f"{run}_val") or load_metrics(f"{run}_test")
        if m and "baseline_bleu4" in m:
            return [
                f"| *Trivial baseline (most frequent caption)* | "
                f"*{fmt(m.get('baseline_bleu1'))}* | *{fmt(m.get('baseline_bleu2'))}* | "
                f"*{fmt(m.get('baseline_bleu3'))}* | *{fmt(m.get('baseline_bleu4'))}* | "
                f"*{fmt(m.get('baseline_rouge_l'))}* |"
            ]
    return []


def captioning_test_table() -> str:
    """The final test numbers of the *selected* captioning model."""
    lines = [
        "| Encoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    final = load_metrics("final_captioning_test")
    if not final:
        lines.append("| (the final test evaluation has not run yet) | | | | | |")
        return "\n".join(lines)
    payload = load_payload("final_captioning_test") or {}
    run_name = payload.get("run_name", "the selected model")
    lines.append(
        f"| **{run_name} (selected)** | **{fmt(final.get('bleu1'))}** | "
        f"**{fmt(final.get('bleu2'))}** | **{fmt(final.get('bleu3'))}** | "
        f"**{fmt(final.get('bleu4'))}** | **{fmt(final.get('rouge_l'))}** |"
    )
    if "baseline_bleu4" in final:
        lines.append(
            f"| *Trivial baseline (most frequent caption)* | "
            f"*{fmt(final.get('baseline_bleu1'))}* | *{fmt(final.get('baseline_bleu2'))}* | "
            f"*{fmt(final.get('baseline_bleu3'))}* | *{fmt(final.get('baseline_bleu4'))}* | "
            f"*{fmt(final.get('baseline_rouge_l'))}* |"
        )
    return "\n".join(lines)


def _read_trials(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _tuning_methods(task: str):
    """The search methods that have a trial CSV for this task.

    Optuna is only listed when its trial file exists, so tasks that were
    never searched with it keep their two-method tables.
    """
    methods = [("grid", "Grid search"), ("random", "Random search")]
    if (TUNING_DIR / task / "optuna_search_trials.csv").exists():
        methods.append(("optuna", "Optuna (TPE)"))
    return methods


def tuning_table(task: str) -> str:
    """One table per task: every trial of every search method."""
    lines: List[str] = []
    for method, label in _tuning_methods(task):
        trials = _read_trials(TUNING_DIR / task / f"{method}_search_trials.csv")
        lines.append(f"**{label}**\n")
        if not trials:
            lines.append("_not finished yet_\n")
            continue
        metric = TUNING_METRIC.get(task, "val_acc")
        show_bleu1 = task == "captioning"
        header = "| Trial | Parameters | " + TUNING_METRIC_LABEL[metric] + " |"
        if show_bleu1:
            header += " BLEU-1 |"
        lines.append(header + " Time (min) |")
        lines.append("|---:|---|---:|" + ("---:|" if show_bleu1 else "") + "---:|")
        for trial in trials:
            params = json.loads(trial.get("params") or "{}")
            pretty = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
            row = (
                f"| {trial.get('trial_id')} | {pretty} | "
                f"{fmt(float(trial.get(metric) or 0))} |"
            )
            if show_bleu1:
                bleu1 = trial.get("bleu1")
                bleu_cell = fmt(float(bleu1)) if bleu1 not in (None, "") else "-"
                row += f" {bleu_cell} |"
            row += f" {fmt(float(trial.get('time_s') or 0) / 60.0, 1)} |"
            lines.append(row)
        lines.append("")
    return "\n".join(lines).rstrip()


def tuning_summary_table(task: str) -> str:
    lines = [
        "| Search | Trials | Best metric | Mean metric | Total time (h) |",
        "|---|---:|---:|---:|---:|",
    ]
    metric = TUNING_METRIC.get(task, "val_acc")
    for method, label in _tuning_methods(task):
        trials = _read_trials(TUNING_DIR / task / f"{method}_search_trials.csv")
        if not trials:
            lines.append(f"| {label} | 0 | - | - | - |")
            continue
        values = [float(t.get(metric) or 0) for t in trials]
        total_h = sum(float(t.get("time_s") or 0) for t in trials) / 3600.0
        lines.append(
            f"| {label} | {len(trials)} | {fmt(max(values))} | "
            f"{fmt(sum(values) / len(values))} | {fmt(total_h, 2)} |"
        )
    return "\n".join(lines)


def spike_table() -> str:
    lines = [
        "| Configuration | Wall clock (1 epoch, full data) | Peak GPU | Val metric after 1 epoch |",
        "|---|---:|---:|---|",
        "| Colorization, scratch CNN, 224px, batch 16 | 141 s | 1.73 GB | PSNR 21.91 dB |",
        "| Colorization, ResNet50, 224px, batch 8 | 165 s | 1.40 GB | PSNR 22.81 dB |",
        "| Captioning, frozen ResNet50 encoder | 91 s* | 0.19 GB (2.71 GB) | BLEU-1 0.870 |",
        "",
        "\\* includes the one-time build of the embedding cache.",
    ]
    return "\n".join(lines)


def readme_m2_table() -> str:
    """The "Milestone 2 Results" table of the README.

    The first rows are the final models (selected on the validation split,
    evaluated on the test split exactly once); the rows below them are the
    backbone comparison runs.
    """
    lines = [
        "| Task | Model | Metric | Value | Baseline |",
        "|---|---|---|---:|---|",
    ]

    # The final models: the winners of the validation-based selection and
    # their test numbers.
    for task, metric, unit, label in [
        ("colorization", "psnr", " dB", "Colorization (**final**, test)"),
        ("captioning", "bleu4", "", "Captioning (**final**, test)"),
    ]:
        m = load_metrics(f"final_{task}_test")
        if not m or metric not in m:
            lines.append(f"| {label} | — | {metric} | — | — |")
            continue
        if metric == "psnr":
            baseline = (
                f"grayscale input: {float(m['grayscale_baseline_psnr']):.2f} dB"
                if "grayscale_baseline_psnr" in m
                else "—"
            )
        else:
            baseline = (
                f"trivial baseline: {float(m['baseline_bleu4']):.3f} BLEU-4"
                if "baseline_bleu4" in m
                else "—"
            )
        lines.append(
            f"| {label} | {task} winner | {metric} | "
            f"{float(m[metric]):.4f}{unit} | {baseline} |"
        )

    for label, run, metric, unit in [
        ("Colorization (validation)", "colorize_scratch", "psnr", " dB"),
        ("Colorization (validation)", "colorize_resnet50", "psnr", " dB"),
        ("Captioning (validation)", "caption_scratch", "bleu4", ""),
        ("Captioning (validation)", "caption_resnet50", "bleu4", ""),
    ]:
        m = load_metrics(f"{run}_val")
        if not m or metric not in m:
            lines.append(f"| {label} | {run} | {metric} | — | — |")
            continue
        value = f"{float(m[metric]):.4f}{unit}"
        if metric == "psnr":
            baseline = (
                f"grayscale input: {float(m['grayscale_baseline_psnr']):.2f} dB"
                if "grayscale_baseline_psnr" in m
                else "—"
            )
        else:
            baseline = (
                f"trivial baseline: {float(m['baseline_bleu4']):.3f} BLEU-4"
                if "baseline_bleu4" in m
                else "—"
            )
        lines.append(f"| {label} | {run} | {metric} | {value} | {baseline} |")
    return "\n".join(lines)


def final_candidates_table() -> str:
    """Every candidate of both tasks, ranked by its validation metric."""
    from src.tuning.selection import TASKS, collect_candidates, select_winner

    lines: List[str] = []
    for task, spec in TASKS.items():
        metric = spec["metric"]
        candidates = collect_candidates(task)
        lines.append(f"**{task}** — selection metric: `{metric}` (validation)\n")
        if not candidates:
            lines.append("_no candidates yet_\n")
            continue
        winner = select_winner(candidates, task)
        lines.append("| Rank | Candidate | Source | " + metric.upper() + " |")
        lines.append("|---:|---|---|---:|")
        for rank, candidate in enumerate(
            sorted(candidates, key=lambda c: -c.value), start=1
        ):
            mark = " **← selected**" if candidate is winner else ""
            lines.append(
                f"| {rank} | {candidate.label}{mark} | {candidate.source} | "
                f"{fmt(candidate.value, 4)} |"
            )
        lines.append("")
    return "\n".join(lines)


def selection_noise_table() -> str:
    """How much the validation metric fluctuates inside a single run.

    The selection rule ("the best validation metric wins") only means
    something if the difference between the candidates is larger than the
    noise of the metric. The numbers come from
    ``scripts/selection_noise.py``.
    """
    path = ROOT / "outputs" / "metrics" / "selection_noise.json"
    if not path.exists():
        return "_not measured yet_"
    with open(path) as f:
        payload = json.load(f)

    lines: List[str] = []
    for task, spec in payload.items():
        rows = spec.get("candidates") or []
        if not rows:
            continue
        metric = spec["metric"]
        unit = " dB" if metric == "psnr" else ""
        lines.append(f"**{task}** — the metric of one run, epoch by epoch\n")
        lines.append(
            "| Candidate | best epoch | runner-up epoch | gap | std (last 10 epochs) |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        for row in rows:
            lines.append(
                f"| {row['label']} | {fmt(row['best'], 4)}{unit} | "
                f"{fmt(row['runner_up'], 4)}{unit} | "
                f"{fmt(row['best_vs_runner_up'], 3)}{unit} | "
                f"{fmt(row['last10_std'], 3)}{unit} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def improvement_round_table() -> str:
    """The candidates of the improvement round, ranked on validation.

    The improvement round (ADR-0027) adds candidates after the first test
    evaluation. They are ranked against the round-1 candidates on the
    **validation** split only - the test split plays no part here.
    """
    from src.tuning.selection import TASKS, collect_candidates, select_winner

    lines: List[str] = []
    for task, spec in TASKS.items():
        metric = spec["metric"]
        candidates = collect_candidates(task)
        round1 = [c for c in candidates if not c.source.startswith("improvement:")]
        improvement = [c for c in candidates if c.source.startswith("improvement:")]
        lines.append(f"**{task}** — selection metric: `{metric}` (validation)\n")
        if not improvement:
            lines.append("_the improvement round has not run yet_\n")
            continue
        best_round1 = select_winner(round1, task) if round1 else None
        if best_round1:
            lines.append(
                f"| Candidate | Round | {metric.upper()} | Δ vs. round 1 |"
            )
            lines.append("|---|---|---:|---:|")
            lines.append(
                f"| {best_round1.label} | round 1 (best) | "
                f"{fmt(best_round1.value, 4)} | - |"
            )
            for candidate in sorted(improvement, key=lambda c: -c.value):
                delta = candidate.value - best_round1.value
                lines.append(
                    f"| {candidate.label} | improvement | "
                    f"{fmt(candidate.value, 4)} | {delta:+.4f} |"
                )
            lines.append("")
    return "\n".join(lines).rstrip()


def second_test_evaluation_table() -> str:
    """The first and the second test evaluation of each task (ADR-0027).

    The first evaluation belongs to the round-1 winner, the second one to the
    winner of the whole study (round 1 + improvement round). Both are shown,
    because the second evaluation happened *after* the first one had been
    seen - the disclosure that goes with it is in the text.
    """
    lines: List[str] = []

    color1 = load_metrics("final_colorization_test_round1")
    color2 = load_metrics("final_colorization_test")
    lines.append("**Task 2.1 — colorization (test split)**\n")
    lines.append("| Evaluation | Model | PSNR (dB) | SSIM | L1 (ab) |")
    lines.append("|---|---|---:|---:|---:|")
    if color1:
        payload = load_payload("final_colorization_test_round1") or {}
        lines.append(
            f"| 1st (round 1) | {payload.get('run_name', 'the round-1 winner')} | "
            f"{fmt(color1.get('psnr'), 2)} | {fmt(color1.get('ssim'))} | "
            f"{fmt(color1.get('l1_ab'))} |"
        )
    if color2:
        payload = load_payload("final_colorization_test") or {}
        lines.append(
            f"| **2nd (after the improvement round)** | "
            f"**{payload.get('run_name', 'the final winner')}** | "
            f"**{fmt(color2.get('psnr'), 2)}** | **{fmt(color2.get('ssim'))}** | "
            f"**{fmt(color2.get('l1_ab'))}** |"
        )
    lines.append("")

    caption1 = load_metrics("final_captioning_test_round1")
    caption2 = load_metrics("final_captioning_test")
    lines.append("**Task 2.2 — captioning (test split)**\n")
    lines.append("| Evaluation | Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for label, metrics, payload_name in (
        ("1st (round 1)", caption1, "final_captioning_test_round1"),
        ("**2nd (after the improvement round)**", caption2, "final_captioning_test"),
    ):
        if not metrics:
            continue
        payload = load_payload(payload_name) or {}
        name = payload.get("run_name", "the winner")
        prefix = "**" if label.startswith("**") else ""
        suffix = "**" if label.startswith("**") else ""
        lines.append(
            f"| {label} | {prefix}{name}{suffix} | "
            f"{prefix}{fmt(metrics.get('bleu1'))}{suffix} | "
            f"{prefix}{fmt(metrics.get('bleu2'))}{suffix} | "
            f"{prefix}{fmt(metrics.get('bleu3'))}{suffix} | "
            f"{prefix}{fmt(metrics.get('bleu4'))}{suffix} | "
            f"{prefix}{fmt(metrics.get('rouge_l'))}{suffix} |"
        )
    lines.append("")
    return "\n".join(lines).rstrip()


# ============================================================
# LaTeX table generation
# ============================================================

def write_latex_table(name: str, content: str) -> None:
    """Write a LaTeX table snippet to outputs/tables/{name}.tex."""
    LATEX_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = LATEX_TABLE_DIR / f"{name}.tex"
    path.write_text(content)
    print(f"  wrote {path}")


def colorization_val_table_latex() -> str:
    rows = [
        ("Scratch CNN (ours)", "colorize_scratch"),
        ("ResNet50 (ours, M1 checkpoint)", "colorize_resnet50"),
    ]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Colorization backbone comparison (validation).}",
        r"\label{tab:colorization_val}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & PSNR (dB) & SSIM & L1 ($ab$) \\",
        r"\midrule",
    ]
    for label, run in rows:
        m = load_metrics(f"{run}_val")
        if not m:
            lines.append(f"{escape_latex(label)} & (not finished yet) &  &  \\\\")
            continue
        lines.append(
            f"{escape_latex(label)} & {fmt_latex(m.get('psnr'), 2)} & "
            f"{fmt_latex(m.get('ssim'))} & {fmt_latex(m.get('l1_ab'))} \\\\"
        )
    baseline = load_metrics("colorize_resnet50_val")
    if baseline:
        lines.append(
            r"\textit{Grayscale input (baseline)} & "
            rf"\textit{{{fmt_latex(baseline.get('grayscale_baseline_psnr'), 2)}}} & "
            rf"\textit{{{fmt_latex(baseline.get('grayscale_baseline_ssim'))}}} & - \\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def colorization_test_table_latex() -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Round-1 test evaluation (archived as \texttt{final\_*\_test\_round1.json}).}",
        r"\label{tab:colorization_test_round1}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & PSNR (dB) & SSIM & L1 ($ab$) \\",
        r"\midrule",
    ]
    final = load_metrics("final_colorization_test")
    if not final:
        lines.append(r"(the final test evaluation has not run yet) \\")
    else:
        payload = load_payload("final_colorization_test") or {}
        run_name = escape_latex(payload.get("run_name", "the selected model"))
        lines.append(
            rf"\textbf{{{run_name} (selected)}} & \textbf{{{fmt_latex(final.get('psnr'), 2)}}} & "
            rf"\textbf{{{fmt_latex(final.get('ssim'))}}} & \textbf{{{fmt_latex(final.get('l1_ab'))}}} \\"
        )
        if "grayscale_baseline_psnr" in final:
            lines.append(
                r"\textit{Grayscale input (baseline)} & "
                rf"\textit{{{fmt_latex(final.get('grayscale_baseline_psnr'), 2)}}} & "
                rf"\textit{{{fmt_latex(final.get('grayscale_baseline_ssim'))}}} & - \\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def captioning_val_table_latex() -> str:
    rows = [
        ("Scratch CNN encoder (ours)", "caption_scratch"),
        ("ResNet50 encoder (ours, M1 checkpoint)", "caption_resnet50"),
    ]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Captioning backbone comparison (validation).}",
        r"\label{tab:captioning_val}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Encoder & BLEU-1 & BLEU-2 & BLEU-3 & BLEU-4 & ROUGE-L \\",
        r"\midrule",
    ]
    for label, run in rows:
        m = load_metrics(f"{run}_val")
        if not m:
            lines.append(f"{escape_latex(label)} & (not finished yet) &  &  &  &  \\\\")
            continue
        lines.append(
            f"{escape_latex(label)} & {fmt_latex(m.get('bleu1'))} & {fmt_latex(m.get('bleu2'))} & "
            f"{fmt_latex(m.get('bleu3'))} & {fmt_latex(m.get('bleu4'))} & "
            f"{fmt_latex(m.get('rouge_l'))} \\\\"
        )
    lines.append(r"\midrule")
    for run in ("caption_resnet50", "caption_scratch"):
        m = load_metrics(f"{run}_val") or load_metrics(f"{run}_test")
        if m and "baseline_bleu4" in m:
            lines.append(
                r"\textit{Trivial baseline (most frequent caption)} & "
                rf"\textit{{{fmt_latex(m.get('baseline_bleu1'))}}} & \textit{{{fmt_latex(m.get('baseline_bleu2'))}}} & "
                rf"\textit{{{fmt_latex(m.get('baseline_bleu3'))}}} & \textit{{{fmt_latex(m.get('baseline_bleu4'))}}} & "
                rf"\textit{{{fmt_latex(m.get('baseline_rouge_l'))}}} \\"
            )
            break
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def captioning_test_table_latex() -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Round-1 captioning test evaluation.}",
        r"\label{tab:captioning_test_round1}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & BLEU-1 & BLEU-2 & BLEU-3 & BLEU-4 & ROUGE-L \\",
        r"\midrule",
    ]
    final = load_metrics("final_captioning_test")
    if not final:
        lines.append(r"(the final test evaluation has not run yet) \\")
    else:
        payload = load_payload("final_captioning_test") or {}
        run_name = escape_latex(payload.get("run_name", "the selected model"))
        lines.append(
            rf"\textbf{{{run_name} (selected)}} & \textbf{{{fmt_latex(final.get('bleu1'))}}} & "
            rf"\textbf{{{fmt_latex(final.get('bleu2'))}}} & \textbf{{{fmt_latex(final.get('bleu3'))}}} & "
            rf"\textbf{{{fmt_latex(final.get('bleu4'))}}} & \textbf{{{fmt_latex(final.get('rouge_l'))}}} \\"
        )
        if "baseline_bleu4" in final:
            lines.append(
                r"\textit{Trivial baseline (most frequent caption)} & "
                rf"\textit{{{fmt_latex(final.get('baseline_bleu1'))}}} & \textit{{{fmt_latex(final.get('baseline_bleu2'))}}} & "
                rf"\textit{{{fmt_latex(final.get('baseline_bleu3'))}}} & \textit{{{fmt_latex(final.get('baseline_bleu4'))}}} & "
                rf"\textit{{{fmt_latex(final.get('baseline_rouge_l'))}}} \\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def tuning_table_latex(task: str) -> str:
    metric = TUNING_METRIC.get(task, "val_acc")
    metric_label = TUNING_METRIC_LABEL[metric]
    lines = []
    for method, label in _tuning_methods(task):
        trials = _read_trials(TUNING_DIR / task / f"{method}_search_trials.csv")
        lines.append(f"\\subsection*{{{label}}}")
        if not trials:
            lines.append(r"\textit{not finished yet}")
            continue
        lines.append(
            r"\begin{tabular}{llcc}"
        )
        lines.append(r"\toprule")
        lines.append(rf"Trial & Parameters & {metric_label} & Time (min) \\")
        lines.append(r"\midrule")
        for trial in trials:
            params = json.loads(trial.get("params") or "{}")
            pretty = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
            lines.append(
                f"{trial.get('trial_id')} & {escape_latex(pretty)} & "
                f"{fmt_latex(float(trial.get(metric) or 0))} & "
                f"{fmt_latex(float(trial.get('time_s') or 0) / 60.0, 1)} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def tuning_summary_table_latex(task: str) -> str:
    metric = TUNING_METRIC.get(task, "val_acc")
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Search & Trials & Best metric & Mean metric & Total time (h) \\",
        r"\midrule",
    ]
    for method, label in _tuning_methods(task):
        trials = _read_trials(TUNING_DIR / task / f"{method}_search_trials.csv")
        if not trials:
            lines.append(f"{label} & 0 & - & - & - \\\\")
            continue
        values = [float(t.get(metric) or 0) for t in trials]
        total_h = sum(float(t.get("time_s") or 0) for t in trials) / 3600.0
        lines.append(
            f"{label} & {len(trials)} & {fmt_latex(max(values))} & "
            f"{fmt_latex(sum(values) / len(values))} & {fmt_latex(total_h, 2)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def spike_table_latex() -> str:
    lines = [
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Configuration & Wall clock (1 epoch, full data) & Peak GPU \\",
        r"\midrule",
        r"Colorization, scratch CNN, 224px, batch 16 & 141 s & 1.73 GB \\",
        r"Colorization, ResNet50, 224px, batch 8 & 165 s & 1.40 GB \\",
        r"Captioning, frozen ResNet50 encoder & 91 s* & 0.19 GB (2.71 GB) \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"",
        r"\small{* includes the one-time build of the embedding cache.}",
    ]
    return "\n".join(lines)


def _short_floats(text: str) -> str:
    """Compact machine-generated labels for the printed tables.

    Long floats become scientific notation (``0.0005769520250036253`` ->
    ``5.77e-04``; values a human typed are left untouched) and redundant
    parameter-path prefixes are dropped (``train.lr``,
    ``model.decoder_kwargs.hidden_dim``), because the unbreakable tokens
    would otherwise stretch the table past the page margin.
    """
    text = re.sub(r"\d+\.\d{10,}", lambda m: f"{float(m.group()):.2e}", text)
    for prefix in ("model.decoder_kwargs.", "model.", "train."):
        text = text.replace(prefix, "")
    return text


def final_candidates_table_latex() -> str:
    from src.tuning.selection import TASKS, collect_candidates, select_winner

    lines: List[str] = []
    for task, spec in TASKS.items():
        metric = spec["metric"]
        candidates = collect_candidates(task)
        if not candidates:
            lines.append("_no candidates yet_")
            continue
        winner = select_winner(candidates, task)
        lines.append(rf"\subsection*{{{task} --- selection metric: {metric} (validation)}}")
        # The candidate labels are long (search method + full parameter list),
        # so the column wraps; \small + tight tabcolsep keep the table inside
        # the text width.
        lines.append(r"{\small\setlength{\tabcolsep}{4pt}")
        lines.append(r"\begin{tabular}{cp{7.6cm}lc}")
        lines.append(r"\toprule")
        lines.append(rf"Rank & Candidate & Source & {metric.upper()} \\")
        lines.append(r"\midrule")
        for rank, candidate in enumerate(
            sorted(candidates, key=lambda c: -c.value), start=1
        ):
            mark = r" \textbf{($\leftarrow$ selected)}" if candidate is winner else ""
            label = escape_latex(_short_floats(candidate.label))
            lines.append(
                f"{rank} & {label}{mark} & {candidate.source} & {fmt_latex(candidate.value, 4)} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"}", ""])
    return "\n".join(lines)


def selection_noise_table_latex() -> str:
    path = ROOT / "outputs" / "metrics" / "selection_noise.json"
    if not path.exists():
        return "_not measured yet_"
    with open(path) as f:
        payload = json.load(f)

    lines: List[str] = []
    for task, spec in payload.items():
        rows = spec.get("candidates") or []
        if not rows:
            continue
        metric = spec["metric"]
        unit = " dB" if metric == "psnr" else ""
        lines.append(rf"\subsection*{{{task} --- the metric of one run, epoch by epoch}}")
        # Same wrapping \small table as final_candidates: the labels are long.
        lines.append(r"{\small\setlength{\tabcolsep}{4pt}")
        lines.append(r"\begin{tabular}{p{7.6cm}cccc}")
        lines.append(r"\toprule")
        lines.append(r"Candidate & best epoch & runner-up & gap & std (last 10) \\")
        lines.append(r"\midrule")
        for row in rows:
            lines.append(
                f"{escape_latex(_short_floats(row['label']))} & {fmt_latex(row['best'], 4)}{unit} & "
                f"{fmt_latex(row['runner_up'], 4)}{unit} & "
                f"{fmt_latex(row['best_vs_runner_up'], 3)}{unit} & "
                f"{fmt_latex(row['last10_std'], 3)}{unit} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"}", ""])
    return "\n".join(lines).rstrip()


def improvement_round_table_latex() -> str:
    from src.tuning.selection import TASKS, collect_candidates, select_winner

    lines: List[str] = []
    for task, spec in TASKS.items():
        metric = spec["metric"]
        candidates = collect_candidates(task)
        round1 = [c for c in candidates if not c.source.startswith("improvement:")]
        improvement = [c for c in candidates if c.source.startswith("improvement:")]
        if not improvement:
            continue
        best_round1 = select_winner(round1, task) if round1 else None
        lines.append(rf"\subsection*{{{task} --- selection metric: {metric} (validation)}}")
        lines.append(r"\begin{tabular}{lccc}")
        lines.append(r"\toprule")
        lines.append(rf"Candidate & Round & {metric.upper()} & $\Delta$ vs. round 1 \\")
        lines.append(r"\midrule")
        if best_round1:
            lines.append(
                f"{escape_latex(best_round1.label)} & round 1 (best) & "
                f"{fmt_latex(best_round1.value, 4)} & - \\\\"
            )
            for candidate in sorted(improvement, key=lambda c: -c.value):
                delta = candidate.value - best_round1.value
                lines.append(
                    f"{escape_latex(candidate.label)} & improvement & "
                    f"{fmt_latex(candidate.value, 4)} & {delta:+.4f} \\\\"
                )
        lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines).rstrip()


def second_test_evaluation_table_latex() -> str:
    lines: List[str] = []

    color1 = load_metrics("final_colorization_test_round1")
    color2 = load_metrics("final_colorization_test")
    lines.append(r"\subsection*{Task 2.1 --- colorization (test split)}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"Evaluation & Model & PSNR (dB) & SSIM & L1 ($ab$) \\")
    lines.append(r"\midrule")
    if color1:
        payload = load_payload("final_colorization_test_round1") or {}
        lines.append(
            f"1st (round 1) & {escape_latex(payload.get('run_name', 'the round-1 winner'))} & "
            f"{fmt_latex(color1.get('psnr'), 2)} & {fmt_latex(color1.get('ssim'))} & "
            f"{fmt_latex(color1.get('l1_ab'))} \\\\"
        )
    if color2:
        payload = load_payload("final_colorization_test") or {}
        lines.append(
            rf"\textbf{{2nd (after the improvement round)}} & "
            rf"\textbf{{{escape_latex(payload.get('run_name', 'the final winner'))}}} & "
            rf"\textbf{{{fmt_latex(color2.get('psnr'), 2)}}} & "
            rf"\textbf{{{fmt_latex(color2.get('ssim'))}}} & "
            rf"\textbf{{{fmt_latex(color2.get('l1_ab'))}}} \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])

    caption1 = load_metrics("final_captioning_test_round1")
    caption2 = load_metrics("final_captioning_test")
    lines.append(r"\subsection*{Task 2.2 --- captioning (test split)}")
    lines.append(r"\begin{tabular}{lcccccc}")  # 7 columns: Evaluation, Model, BLEU-1, BLEU-2, BLEU-3, BLEU-4, ROUGE-L
    lines.append(r"\toprule")
    lines.append(r"Evaluation & Model & BLEU-1 & BLEU-2 & BLEU-3 & BLEU-4 & ROUGE-L \\")
    lines.append(r"\midrule")
    for label, metrics, payload_name in (
        ("1st (round 1)", caption1, "final_captioning_test_round1"),
        ("2nd (after the improvement round)", caption2, "final_captioning_test"),
    ):
        if not metrics:
            continue
        payload = load_payload(payload_name) or {}
        name = escape_latex(payload.get("run_name", "the winner"))
        is_bold = label.startswith("**") or "2nd" in label
        bold = r"\textbf{" if is_bold else ""
        bold_end = r"}" if is_bold else ""
        lines.append(
            f"{bold}{label}{bold_end} & {bold}{name}{bold_end} & "
            f"{bold}{fmt_latex(metrics.get('bleu1'))}{bold_end} & "
            f"{bold}{fmt_latex(metrics.get('bleu2'))}{bold_end} & "
            f"{bold}{fmt_latex(metrics.get('bleu3'))}{bold_end} & "
            f"{bold}{fmt_latex(metrics.get('bleu4'))}{bold_end} & "
            f"{bold}{fmt_latex(metrics.get('rouge_l'))}{bold_end} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines).rstrip()


# Builders for LaTeX
LATEX_BUILDERS = {
    "colorization_val": colorization_val_table_latex,
    "colorization_test": colorization_test_table_latex,
    "captioning_val": captioning_val_table_latex,
    "captioning_test": captioning_test_table_latex,
    "colorization_tuning": lambda: tuning_table_latex("colorization"),
    "captioning_tuning": lambda: tuning_table_latex("captioning"),
    "classification_tuning": lambda: tuning_table_latex("classification"),
    "colorization_tuning_summary": lambda: tuning_summary_table_latex("colorization"),
    "captioning_tuning_summary": lambda: tuning_summary_table_latex("captioning"),
    "classification_tuning_summary": lambda: tuning_summary_table_latex("classification"),
    "spike": spike_table_latex,
    "final_candidates": final_candidates_table_latex,
    "selection_noise": selection_noise_table_latex,
    "improvement_round": improvement_round_table_latex,
    "second_test_evaluation": second_test_evaluation_table_latex,
}


def generate_all_latex_tables() -> None:
    """Generate all LaTeX table snippets to outputs/tables/."""
    LATEX_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, builder in LATEX_BUILDERS.items():
        content = builder()
        write_latex_table(name, content)


BUILDERS = {
    "colorization_val": colorization_val_table,
    "colorization_test": colorization_test_table,
    "captioning_val": captioning_val_table,
    "captioning_test": captioning_test_table,
    "colorization_tuning": lambda: tuning_table("colorization"),
    "captioning_tuning": lambda: tuning_table("captioning"),
    "classification_tuning": lambda: tuning_table("classification"),
    "colorization_tuning_summary": lambda: tuning_summary_table("colorization"),
    "captioning_tuning_summary": lambda: tuning_summary_table("captioning"),
    "classification_tuning_summary": lambda: tuning_summary_table("classification"),
    "spike": spike_table,
    "readme_m2": readme_m2_table,
    "final_candidates": final_candidates_table,
    "selection_noise": selection_noise_table,
    "improvement_round": improvement_round_table,
    "second_test_evaluation": second_test_evaluation_table,
}


def fill_report(path: Path) -> int:
    if not path.exists():
        print(f"report not found: {path}")
        return 1
    text = path.read_text()
    replaced = 0
    for name, builder in BUILDERS.items():
        marker = f"<!-- table:{name} -->"
        end = "<!-- /table -->"
        if marker not in text:
            continue
        start = text.index(marker)
        stop = text.index(end, start)
        block = f"{marker}\n{builder()}\n{end}"
        text = text[:start] + block + text[stop + len(end):]
        replaced += 1
    path.write_text(text)
    print(f"filled {replaced} table(s) in {path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        default=None,
        help="optional Markdown file whose <!-- table:name --> blocks to fill",
    )
    parser.add_argument(
        "--readme",
        default=str(ROOT / "README.md"),
        help="the README with the Milestone 2 results table (empty string to skip)",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="generate LaTeX table snippets in outputs/tables/ instead of filling Markdown blocks",
    )
    args = parser.parse_args()

    if args.latex:
        generate_all_latex_tables()
        return 0

    if args.report:
        fill_report(Path(args.report))
    if args.readme:
        fill_report(Path(args.readme))
    return 0


if __name__ == "__main__":
    main()
