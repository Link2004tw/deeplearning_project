"""Select the final model per task from the validation results.

Everything here reads the **validation** numbers only (ADR-0011): the backbone
comparison runs and the tuning trials. The winner is the configuration with the
best validation metric; the test split is touched afterwards, once, by
``scripts/run_final_evaluation.sh``.

The candidates are collected by ``src.tuning.selection`` - the same module
that fills the candidate table of the report, so the table and the selected
checkpoint cannot disagree.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/select_final_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tuning.selection import TASKS, collect_candidates, select_winner  # noqa: E402

SELECTION_PATH = ROOT / "outputs" / "metrics" / "final_selection.json"


def main() -> int:
    winners = {}
    for task in TASKS:
        metric = TASKS[task]["metric"]
        candidates = collect_candidates(task)

        print(f"\n=== {task} (selection metric: {metric}, validation only) ===")
        if not candidates:
            print("  (nothing to select from yet)")
            continue
        for candidate in sorted(candidates, key=lambda c: -c.value):
            print(f"  {candidate.value:.4f}  {candidate.label}")

        winner = select_winner(candidates, task)
        print(f"\n  WINNER: {winner.label} -> {metric}={winner.value:.4f}")
        print(f"  checkpoint: {winner.checkpoint}")
        winners[task] = {
            "metric": winner.metric,
            "value": winner.value,
            "label": winner.label,
            "checkpoint": winner.checkpoint,
            "source": winner.source,
            "candidates": [c.as_dict() for c in candidates],
        }

    if winners:
        SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SELECTION_PATH, "w") as f:
            json.dump(winners, f, indent=2)
        print(f"\nwritten: {SELECTION_PATH}")

    print(
        "\nNext step (the test split is touched once per task):\n"
        "  bash scripts/run_final_evaluation.sh \\\n"
        "      --colorization <colorization checkpoint> \\\n"
        "      --captioning   <captioning checkpoint>"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
