"""Prepare the folder that goes to Google Drive.

The deliverable asks for a Drive link with *all* trained models. The
checkpoint directory holds 17 GB: every run has a `best.pt` (the model) and a
`last.pt` (the resume point of the training, which has no value once the run
is over). This script copies the **model** of every run - and, with
``--slim``, only its weights without the optimizer state - so the upload is
as small as possible.

It also copies the report, the README and the metrics next to the models.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/prepare_drive_upload.py [--slim]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHECKPOINTS = ROOT / "outputs" / "checkpoints"
TARGET = ROOT / "outputs" / "drive"


def slim_checkpoint(source: Path, target: Path) -> None:
    """Save the weights of a checkpoint without the optimizer state."""
    import torch

    state = torch.load(source, map_location="cpu", weights_only=False)
    torch.save(
        {
            "model_state_dict": state.get("model_state_dict"),
            "config": state.get("config"),
            "epoch": state.get("epoch"),
            "metadata": state.get("metadata"),
        },
        target,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slim",
        action="store_true",
        help="strip the optimizer state (about half the size)",
    )
    args = parser.parse_args()

    if TARGET.exists():
        shutil.rmtree(TARGET)
    models = TARGET / "models"
    models.mkdir(parents=True)

    copied = 0
    total = 0
    for run_dir in sorted(CHECKPOINTS.iterdir()):
        if not run_dir.is_dir():
            continue
        best = run_dir / "best.pt"
        if not best.exists():
            continue
        target = models / f"{run_dir.name}.pt"
        if args.slim:
            slim_checkpoint(best, target)
        else:
            shutil.copy2(best, target)
        copied += 1
        total += target.stat().st_size

    for name in ("report.pdf",):
        source = ROOT / "docs" / name
        if source.exists():
            shutil.copy2(source, TARGET / name)
    shutil.copy2(ROOT / "README.md", TARGET / "README.md")

    metrics = TARGET / "metrics"
    metrics.mkdir(exist_ok=True)
    for path in sorted((ROOT / "outputs" / "metrics").glob("*.json")):
        shutil.copy2(path, metrics / path.name)

    print(f"{copied} model(s) -> {models}")
    print(f"size: {total / 1e9:.2f} GB (models) + the report and the metrics")
    print(f"folder: {TARGET}")
    print()
    print("Upload this folder to Google Drive, share the folder, and paste the")
    print("link into docs/report.md and into the LINKED_URLS.txt of the archive.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
