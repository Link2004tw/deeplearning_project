"""Select the final model per task from the validation results.

Everything here reads the **validation** numbers only (ADR-0011): the backbone
comparison runs and the tuning trials. The winner is the configuration with the
best validation metric; the test split is touched afterwards, once, by
``scripts/run_final_evaluation.sh``.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/select_final_models.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"
TUNING = ROOT / "outputs" / "tuning"
CHECKPOINTS = ROOT / "outputs" / "checkpoints"

TASKS = {
    "colorization": {
        "metric": "psnr",
        "higher_is_better": True,
        "base_run": "colorize_resnet50",
        "backbones": [
            ("Scratch CNN", "colorize_scratch"),
            ("ResNet50 (M1 checkpoint)", "colorize_resnet50"),
        ],
    },
    "captioning": {
        "metric": "bleu4",
        "higher_is_better": True,
        "base_run": "caption_resnet50",
        "backbones": [
            ("Scratch CNN encoder", "caption_scratch"),
            ("ResNet50 encoder (M1 checkpoint)", "caption_resnet50"),
        ],
    },
}


def load_metrics(name: str) -> Optional[Dict]:
    path = METRICS / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        payload = json.load(f)
    return payload.get("metrics", payload)


def tuning_trials(task: str) -> List[Tuple[str, Dict[str, str]]]:
    trials: List[Tuple[str, Dict[str, str]]] = []
    for method in ("grid", "random"):
        path = TUNING / task / f"{method}_search_trials.csv"
        if not path.exists():
            continue
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                trials.append((method, row))
    return trials


def main() -> int:
    winners = {}
    for task, spec in TASKS.items():
        metric = spec["metric"]
        candidates: List[Tuple[float, str, str]] = []

        print(f"\n=== {task} (selection metric: {metric}, validation only) ===")
        for label, run in spec["backbones"]:
            metrics = load_metrics(f"{run}_val")
            if not metrics or metric not in metrics:
                print(f"  {label:38s} (no validation metrics yet)")
                continue
            value = float(metrics[metric])
            print(f"  {label:38s} {metric}={value:.4f}  ({run})")
            candidates.append((value, f"backbone: {label}", f"outputs/checkpoints/{run}/best.pt"))

        for method, row in tuning_trials(task):
            if metric not in row:
                continue
            value = float(row[metric])
            params = row.get("params", "")
            try:
                pretty = ", ".join(
                    f"{k}={v}" for k, v in sorted(json.loads(params).items())
                )
            except Exception:
                pretty = params
            print(f"  tuning/{method:7s} {pretty:38s} {metric}={value:.4f}")
            # The CLI names a trial's run "<base run>_<method>_t<trial id>".
            trial_id = row.get("trial_id", "0")
            checkpoint = f"outputs/checkpoints/{spec['base_run']}_{method}_t{trial_id}/best.pt"
            candidates.append((value, f"tuning/{method}: {pretty}", checkpoint))

        if not candidates:
            print("  (nothing to select from yet)")
            continue

        best_value, best_label, best_checkpoint = max(candidates, key=lambda c: c[0])
        print(f"\n  WINNER: {best_label} -> {metric}={best_value:.4f}")
        if best_checkpoint:
            print(f"  checkpoint: {best_checkpoint}")
        winners[task] = {
            "metric": metric,
            "value": best_value,
            "label": best_label,
            "checkpoint": best_checkpoint,
        }

    print("\n=== summary ===")
    for task, winner in winners.items():
        print(
            f"{task}: {winner['label']} ({winner['metric']}={winner['value']:.4f}) "
            f"-> {winner['checkpoint']}"
        )

    # The winners are written to a file, so the packaging script and the
    # final evaluation always use the same ones.
    selection_path = ROOT / "outputs" / "metrics" / "final_selection.json"
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    with open(selection_path, "w") as f:
        json.dump(winners, f, indent=2)
    print(f"\nwritten: {selection_path}")

    print(
        "\nNext step (the test split is touched once per task):\n"
        "  bash scripts/run_final_evaluation.sh \\\n"
        "      --colorization <colorization checkpoint> \\\n"
        "      --captioning   <captioning checkpoint>"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
