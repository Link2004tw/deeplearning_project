"""Collect the validation candidates of a task and pick the winner (ADR-0011).

The **candidates** of a task are

* the two backbone runs (scratch vs. pretrained) and
* every trial of the grid and the random search,

and they are ranked by their **validation** metric only. The test split is
not part of this module: it is touched once per task, after the winner is
known.

Both the selection script (``scripts/select_final_models.py``) and the report
table builder (``scripts/build_report_tables.py``) use this module, so the
table in the report and the selected checkpoint cannot disagree.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]  # the project root (src/tuning/..)
METRICS_DIR = ROOT / "outputs" / "metrics"
TUNING_DIR = ROOT / "outputs" / "tuning"
CHECKPOINTS = ROOT / "outputs" / "checkpoints"

# The metric and the candidates of each task.
TASKS: Dict[str, Dict] = {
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


@dataclass
class Candidate:
    """One model that can be selected (validation numbers only)."""

    task: str
    label: str
    metric: str
    value: float
    checkpoint: str
    source: str  # "backbone" | "grid" | "random"
    params: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return asdict(self)


def load_metrics(name: str, metrics_dir: Path = METRICS_DIR) -> Optional[Dict]:
    """Load the metrics of a run; the values live under the ``metrics`` key."""
    path = Path(metrics_dir) / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        payload = json.load(f)
    metrics = payload.get("metrics", payload)
    return metrics if isinstance(metrics, dict) else None


def _read_trials(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def collect_candidates(
    task: str,
    metrics_dir: Path = METRICS_DIR,
    tuning_dir: Path = TUNING_DIR,
) -> List[Candidate]:
    """All candidates of a task with their validation metric."""
    spec = TASKS[task]
    metric = spec["metric"]
    candidates: List[Candidate] = []

    for label, run in spec["backbones"]:
        metrics = load_metrics(f"{run}_val", metrics_dir)
        if not metrics or metric not in metrics:
            continue
        candidates.append(
            Candidate(
                task=task,
                label=label,
                metric=metric,
                value=float(metrics[metric]),
                checkpoint=f"outputs/checkpoints/{run}/best.pt",
                source="backbone",
            )
        )

    for method in ("grid", "random"):
        path = Path(tuning_dir) / task / f"{method}_search_trials.csv"
        for row in _read_trials(path):
            if metric not in row or row[metric] in ("", None):
                continue
            try:
                params = json.loads(row.get("params") or "{}")
            except json.JSONDecodeError:
                params = {"params": row.get("params", "")}
            pretty = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
            trial_id = row.get("trial_id", "0")
            candidates.append(
                Candidate(
                    task=task,
                    label=f"tuning/{method}: {pretty}" if pretty else f"tuning/{method}",
                    metric=metric,
                    value=float(row[metric]),
                    checkpoint=(
                        f"outputs/checkpoints/{spec['base_run']}_{method}_t{trial_id}/best.pt"
                    ),
                    source=method,
                    params=params,
                )
            )
    return candidates


def select_winner(candidates: List[Candidate], task: str) -> Optional[Candidate]:
    """The candidate with the best validation metric."""
    if not candidates:
        return None
    higher_is_better = TASKS[task]["higher_is_better"]
    key = (lambda c: c.value) if higher_is_better else (lambda c: -c.value)
    return max(candidates, key=key)
