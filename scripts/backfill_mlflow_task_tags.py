"""Tag the Milestone 1 classification runs with ``task=classification``.

The M1 runs were tracked before the task tag existed, so the
``cub200-classification`` experiment has runs without it. The M2 runs all
carry their tag. This script adds the missing tag (idempotent).

Usage:
    PYTHONPATH=. .venv/bin/python scripts/backfill_mlflow_task_tags.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "cub200-classification"
TAG = "task"
VALUE = "classification"


def main() -> int:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        print(f"experiment '{EXPERIMENT}' not found in {TRACKING_URI}")
        return 1

    runs = client.search_runs(
        [experiment.experiment_id], max_results=10000, order_by=["attributes.start_time ASC"]
    )
    tagged = 0
    already = 0
    for run in runs:
        if TAG in run.data.tags:
            already += 1
            continue
        client.set_tag(run.info.run_id, TAG, VALUE)
        tagged += 1
    print(
        f"{EXPERIMENT}: {len(runs)} runs, {already} already tagged, {tagged} newly tagged "
        f"with {TAG}={VALUE}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
