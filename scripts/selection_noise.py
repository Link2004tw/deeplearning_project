from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  

from src.tuning.selection import TASKS, collect_candidates  

OUTPUT = ROOT / "outputs" / "metrics" / "selection_noise.json"


def epoch_history(checkpoint: Path, metric: str) -> List[float]:
    if not checkpoint.exists():
        return []
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    history = (state.get("metadata") or {}).get("history") or {}
    values = history.get(metric) or []
    return [float(v) for v in values if isinstance(v, (int, float))]


def analyse(values: List[float], metric: str) -> Dict:
    if not values:
        return {}
    ordered = sorted(values, reverse=True)
    best = ordered[0]
    runner_up = ordered[1] if len(ordered) > 1 else ordered[0]
    tail = values[-10:]
    return {
        "metric": metric,
        "epochs": len(values),
        "best": best,
        "runner_up": runner_up,
        "best_vs_runner_up": best - runner_up,
        "last10_mean": statistics.fmean(tail),
        "last10_std": statistics.pstdev(tail) if len(tail) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    report: Dict[str, Dict] = {}
    for task in TASKS:
        metric = TASKS[task]["metric"]
        rows = []
        for candidate in collect_candidates(task):
            checkpoint = ROOT / candidate.checkpoint
            values = epoch_history(checkpoint, metric)
            stats = analyse(values, metric)
            if not stats:
                continue
            rows.append(
                {
                    "label": candidate.label,
                    "source": candidate.source,
                    "checkpoint": candidate.checkpoint,
                    "selected_value": candidate.value,
                    **stats,
                }
            )
        rows.sort(key=lambda r: -r["selected_value"])
        report[task] = {"metric": metric, "candidates": rows}
        print(f"\n=== {task} ({metric}) ===")
        for row in rows:
            print(
                f"  {row['selected_value']:.4f}  best-vs-runner-up "
                f"{row['best_vs_runner_up']:.4f}  "
                f"std(last 10 epochs) {row['last10_std']:.4f}  {row['label']}"
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwritten: {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
