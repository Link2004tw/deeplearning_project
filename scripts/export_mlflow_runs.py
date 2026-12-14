"""Export the MLflow runs of the three experiments (report section 6).

The requirement asks for "screenshots/exports" of the experiment tracking. A
screenshot is a picture of a UI, an export is better: it is diffable, it
survives a new MLflow version and it can be regenerated in one command.

It writes

* ``docs/mlflow_runs.csv`` — one row per run of the three experiments
  (experiment, run id, name, task tag, the headline metrics, the duration),
* ``docs/mlflow_runs.md`` — the same content as a Markdown table per
  experiment, which the report can link to.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/export_mlflow_runs.py
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENTS = ["cub200-classification", "cub200-colorization", "cub200-captioning"]
CSV_PATH = ROOT / "docs" / "mlflow_runs.csv"
MD_PATH = ROOT / "docs" / "mlflow_runs.md"

# The metric that identifies a run per experiment.
HEADLINE = {
    "cub200-classification": "val_acc",
    "cub200-colorization": "psnr",
    "cub200-captioning": "bleu4",
}


def main() -> int:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    rows: List[Dict[str, str]] = []
    for experiment_name in EXPERIMENTS:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            print(f"experiment '{experiment_name}' not found")
            continue
        runs = client.search_runs(
            [experiment.experiment_id],
            max_results=10000,
            order_by=["attributes.start_time ASC"],
        )
        for run in runs:
            metrics = dict(run.data.metrics)
            params = dict(run.data.params)
            tags = run.data.tags
            headline = HEADLINE.get(experiment_name, "")
            value = metrics.get(headline)
            rows.append(
                {
                    "experiment": experiment_name,
                    "run_id": run.info.run_id,
                    "run_name": run.info.run_name,
                    "task": tags.get("task", ""),
                    "status": run.info.status,
                    "start_time": datetime.fromtimestamp(
                        run.info.start_time / 1000
                    ).isoformat(timespec="seconds"),
                    "duration_min": (
                        f"{(run.info.end_time - run.info.start_time) / 60000:.1f}"
                        if run.info.end_time
                        else ""
                    ),
                    "headline_metric": headline,
                    "headline_value": f"{value:.4f}" if value is not None else "",
                    # The searcher logs the search method and the trial id as
                    # parameters; older runs carry them as tags.
                    "search": tags.get("search") or params.get("search", ""),
                    "trial_id": tags.get("trial_id") or params.get("trial_id", ""),
                }
            )

    if not rows:
        print("no runs found")
        return 1

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines: List[str] = [
        "# MLflow run export",
        "",
        f"Tracking store: `{TRACKING_URI}` · exported with",
        "`scripts/export_mlflow_runs.py`.",
        "",
        f"**{len(rows)} runs** across {len(EXPERIMENTS)} experiments.",
        "",
    ]
    for experiment_name in EXPERIMENTS:
        subset = [r for r in rows if r["experiment"] == experiment_name]
        if not subset:
            continue
        lines.append(f"## {experiment_name} ({len(subset)} runs)")
        lines.append("")
        lines.append(
            "| run | task | status | started | duration (min) | "
            f"{subset[0]['headline_metric'] or 'metric'} | search | trial |"
        )
        lines.append("|---|---|---|---|---:|---:|---|---|")
        for row in subset:
            lines.append(
                f"| `{row['run_name']}` | {row['task']} | {row['status']} | "
                f"{row['start_time']} | {row['duration_min']} | "
                f"{row['headline_value']} | {row['search']} | {row['trial_id']} |"
            )
        lines.append("")
    MD_PATH.write_text("\n".join(lines))

    print(f"{len(rows)} runs -> {CSV_PATH} and {MD_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
