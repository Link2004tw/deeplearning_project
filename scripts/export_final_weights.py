"""Export the final winners as slim (weights-only) checkpoints.

The checkpoints of the runs carry the optimizer and the scheduler state, so
they are 2-3 times larger than the model itself (the colorization ResNet50 is
393 MB). For the submission archive only the **weights** are needed: the
optimizer state has no value once the run is over.

The script reads ``outputs/metrics/final_selection.json`` (written by
``scripts/select_final_models.py``) and writes one slim checkpoint per task.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/export_final_weights.py [output_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "outputs" / "metrics" / "final_selection.json"


def main(argv: list[str]) -> int:
    out_dir = Path(argv[0]) if argv else ROOT / "outputs" / "final_weights"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not SELECTION.exists():
        print(f"selection file missing: {SELECTION}")
        print("run scripts/select_final_models.py first")
        return 1
    with open(SELECTION) as f:
        selection = json.load(f)

    for task, winner in selection.items():
        checkpoint_path = ROOT / winner["checkpoint"]
        if not checkpoint_path.exists():
            print(f"{task}: checkpoint missing ({checkpoint_path})")
            continue
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        slim = {
            "model_state_dict": state["model_state_dict"],
            "config": state.get("config"),
            "epoch": state.get("epoch"),
            "metadata": state.get("metadata"),
            "selection": {
                "metric": winner["metric"],
                "value": winner["value"],
                "label": winner["label"],
                "source_checkpoint": str(checkpoint_path),
            },
        }
        target = out_dir / f"{task}_final_weights.pt"
        torch.save(slim, target)
        size_mb = target.stat().st_size / 1e6
        print(
            f"{task}: {winner['label']} ({winner['metric']}={winner['value']:.4f}) "
            f"-> {target} ({size_mb:.1f} MB, was "
            f"{checkpoint_path.stat().st_size / 1e6:.1f} MB)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
