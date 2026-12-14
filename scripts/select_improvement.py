"""Rank the candidates of the improvement round on the validation split.

The improvement round (ADR-0027) adds candidates *after* the first test
evaluation. This script compares them with the round-1 candidates on the
**validation** split only - the test split plays no part here - and writes
the comparison to ``outputs/metrics/improvement_round.json``.

The final selection (all candidates, validation only) is done by
``scripts/select_final_models.py``; this script is the round-level summary
that the report quotes.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/select_improvement.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tuning.selection import (  # noqa: E402
    IMPROVEMENT_ROUNDS,
    TASKS,
    collect_candidates,
    select_winner,
)

OUTPUT_PATH = ROOT / "outputs" / "metrics" / "improvement_round.json"


def main() -> int:
    summary = {}
    for task in TASKS:
        metric = TASKS[task]["metric"]
        candidates = collect_candidates(task)
        round1 = [c for c in candidates if not c.source.startswith("improvement:")]
        improvement = [c for c in candidates if c.source.startswith("improvement:")]

        print(f"\n=== {task} (selection metric: {metric}, validation only) ===")
        best_round1 = select_winner(round1, task) if round1 else None
        if best_round1:
            print(f"  round 1 best:  {best_round1.value:.4f}  {best_round1.label}")
        if not improvement:
            print("  (no improvement-round candidates yet)")
            continue
        for candidate in sorted(improvement, key=lambda c: -c.value):
            print(f"  {candidate.value:.4f}  {candidate.label}")
        best_improvement = select_winner(improvement, task)
        print(
            f"\n  improvement best: {best_improvement.value:.4f}  "
            f"{best_improvement.label}"
        )
        if best_round1:
            delta = best_improvement.value - best_round1.value
            print(f"  difference to the round-1 best: {delta:+.4f} {metric}")
        summary[task] = {
            "metric": metric,
            "round1_best": best_round1.as_dict() if best_round1 else None,
            "improvement_best": best_improvement.as_dict(),
            "improvement_candidates": [c.as_dict() for c in improvement],
            "delta_vs_round1": (
                best_improvement.value - best_round1.value if best_round1 else None
            ),
        }

    if summary:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(OUTPUT_PATH, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nwritten: {OUTPUT_PATH}")
        print(
            "The rounds that were searched: "
            + ", ".join(
                f"{task} ({', '.join(r['name'] for r in rounds)})"
                for task, rounds in IMPROVEMENT_ROUNDS.items()
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
