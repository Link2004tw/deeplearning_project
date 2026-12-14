"""Add the full config to the checkpoints that were written before it.

The M2 checkpoints carry the configuration they were trained with, so that an
evaluation rebuilds exactly the model that was trained (a tuning trial can
change the architecture). The first M2 runs predate that change: they stored
only the *train* section, which does not describe the model. Without the
model section, a checkpoint of the scratch backbone cannot be evaluated with
the config file of the ResNet50 backbone - the weights would not fit the
model.

This script fills the missing information into the existing checkpoints. It
does **not** touch the weights: only the ``config`` entry of the payload is
written, and it is written from the same files the runs were started with
(the base config of the run + the parameters of the trial).

Usage:
    PYTHONPATH=. .venv/bin/python scripts/backfill_checkpoint_configs.py [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.cli import load_config  # noqa: E402
from src.tuning.search_space import SearchSpace  # noqa: E402

CHECKPOINTS = ROOT / "outputs" / "checkpoints"
TUNING = ROOT / "outputs" / "tuning"

# The config file of every base run.
BASE_CONFIGS = {
    "colorize_scratch": "configs/colorization_scratch.yaml",
    "colorize_resnet50": "configs/colorization_resnet50.yaml",
    "caption_scratch": "configs/captioning_scratch.yaml",
    "caption_resnet50": "configs/captioning_resnet50.yaml",
}


def _trial_params(task: str, method: str) -> Dict[str, Dict[str, Dict]]:
    """The parameters of every recorded trial, keyed by the trial id."""
    path = TUNING / task / f"{method}_search_trials.csv"
    if not path.exists():
        return {}
    params: Dict[str, Dict[str, Dict]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                params[row["trial_id"]] = json.loads(row.get("params") or "{}")
            except json.JSONDecodeError:
                params[row["trial_id"]] = {}
    return params


def config_for_run(run_name: str) -> Optional[Dict]:
    """The config a run was trained with (base config + the trial parameters).

    The name of a tuning trial is ``<base run>_<method>_t<id>``; the base run
    decides the config file, the method and the id decide the parameters of
    the trial.
    """
    base_run = run_name
    trial_params: Dict[str, Dict] = {}

    for method in ("grid", "random"):
        marker = f"_{method}_t"
        if marker not in run_name:
            continue
        base_run, trial_id = run_name.split(marker, 1)
        task = "captioning" if base_run.startswith("caption") else "colorization"
        trial_params = _trial_params(task, method).get(trial_id, {})
        break

    config_path = BASE_CONFIGS.get(base_run)
    if config_path is None:
        return None

    cfg = load_config(str(ROOT / config_path))
    if trial_params:
        cfg = SearchSpace.apply_params(cfg, trial_params)
    cfg["run_name"] = run_name
    cfg.setdefault("train", {})["output_dir"] = f"outputs/checkpoints/{run_name}"
    return cfg


def needs_backfill(state: Dict) -> bool:
    """Does the payload lack the model section of its config?"""
    stored = state.get("config")
    if not isinstance(stored, dict):
        return True
    return "model" not in stored or stored.get("model") is None


def backfill_file(path: Path, cfg: Dict, dry_run: bool = False) -> bool:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not needs_backfill(state):
        return False
    if dry_run:
        return True
    state["config"] = cfg
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--min-age-minutes",
        type=float,
        default=10.0,
        help=(
            "skip checkpoints that were written less than this many minutes "
            "ago: a running job would be writing them right now"
        ),
    )
    args = parser.parse_args()

    if not CHECKPOINTS.exists():
        print("no checkpoints yet")
        return 0

    import time

    now = time.time()
    changed: List[str] = []
    skipped: List[str] = []
    for run_dir in sorted(CHECKPOINTS.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg = config_for_run(run_dir.name)
        if cfg is None:
            skipped.append(run_dir.name)
            continue
        for name in ("best.pt", "last.pt"):
            path = run_dir / name
            if not path.exists():
                continue
            age_minutes = (now - path.stat().st_mtime) / 60.0
            if age_minutes < args.min_age_minutes:
                print(f"  skipped (written {age_minutes:.1f} min ago): {path.relative_to(ROOT)}")
                continue
            if backfill_file(path, cfg, dry_run=args.dry_run):
                changed.append(str(path.relative_to(ROOT)))
                print(f"  {'would update' if args.dry_run else 'updated'} {path.relative_to(ROOT)}")

    print(f"\n{len(changed)} checkpoint file(s) {'would be ' if args.dry_run else ''}updated")
    if skipped:
        print(f"skipped (no config known): {', '.join(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
