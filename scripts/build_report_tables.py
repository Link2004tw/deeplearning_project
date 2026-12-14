"""Fill the result tables of the report from the run artifacts.

The report (``docs/report.md``) contains empty blocks::

    <!-- table:colorization_val -->
    <!-- /table -->

Running this script replaces the content of every block with a markdown table
built from the files the runs produced:

* ``outputs/metrics/<run>_<split>.json`` - validation and test metrics,
* ``outputs/tuning/<task>/<method>_search_trials.csv`` - tuning trials,
* ``outputs/tuning/<task>/tuning_comparison.json`` - the search comparison.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/build_report_tables.py
    PYTHONPATH=. .venv/bin/python scripts/build_report_tables.py --report docs/report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METRICS_DIR = ROOT / "outputs" / "metrics"
TUNING_DIR = ROOT / "outputs" / "tuning"
REPORT = ROOT / "docs" / "report.md"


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


def tuning_table(task: str) -> str:
    """One table per task: every trial of both search methods."""
    lines: List[str] = []
    for method, label in (("grid", "Grid search"), ("random", "Random search")):
        trials = _read_trials(TUNING_DIR / task / f"{method}_search_trials.csv")
        lines.append(f"**{label}**\n")
        if not trials:
            lines.append("_not finished yet_\n")
            continue
        metric = "psnr" if task == "colorization" else "bleu4"
        lines.append("| Trial | Parameters | " + metric.upper() + " | BLEU-1 | Time (min) |")
        lines.append("|---:|---|---:|---:|---:|")
        for trial in trials:
            params = json.loads(trial.get("params") or "{}")
            pretty = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
            bleu1 = trial.get("bleu1")
            bleu_cell = fmt(float(bleu1)) if bleu1 not in (None, "") else "-"
            lines.append(
                f"| {trial.get('trial_id')} | {pretty} | "
                f"{fmt(float(trial.get(metric) or 0))} | {bleu_cell} | "
                f"{fmt(float(trial.get('time_s') or 0) / 60.0, 1)} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def tuning_summary_table(task: str) -> str:
    lines = [
        "| Search | Trials | Best metric | Mean metric | Total time (h) |",
        "|---|---:|---:|---:|---:|",
    ]
    metric = "psnr" if task == "colorization" else "bleu4"
    for method, label in (("grid", "Grid search"), ("random", "Random search")):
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


BUILDERS = {
    "colorization_val": colorization_val_table,
    "colorization_test": colorization_test_table,
    "captioning_val": captioning_val_table,
    "captioning_test": captioning_test_table,
    "colorization_tuning": lambda: tuning_table("colorization"),
    "captioning_tuning": lambda: tuning_table("captioning"),
    "colorization_tuning_summary": lambda: tuning_summary_table("colorization"),
    "captioning_tuning_summary": lambda: tuning_summary_table("captioning"),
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
    parser.add_argument("--report", default=str(REPORT))
    parser.add_argument(
        "--readme",
        default=str(ROOT / "README.md"),
        help="the README with the Milestone 2 results table (empty string to skip)",
    )
    args = parser.parse_args()
    fill_report(Path(args.report))
    if args.readme:
        fill_report(Path(args.readme))
    return 0


if __name__ == "__main__":
    main()
