"""Rebuild the training-curve figures of a finished run from its checkpoint.

The pipelines write ``<run>_curves.png`` during training, but the runs that
were finished before the curve feature existed have no such file (the
per-epoch history is stored in the checkpoint metadata, so the figures can
always be rebuilt).

Usage:
    PYTHONPATH=. .venv/bin/python scripts/rebuild_curves.py [run ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization.plots import plot_task_curves  # noqa: E402

# run name -> (checkpoint, metric key, metric label)
RUNS = {
    "colorize_scratch": (
        "outputs/checkpoints/colorize_scratch/best.pt",
        "psnr",
        "PSNR (dB)",
    ),
    "colorize_resnet50": (
        "outputs/checkpoints/colorize_resnet50/best.pt",
        "psnr",
        "PSNR (dB)",
    ),
    "caption_scratch": (
        "outputs/checkpoints/caption_scratch/best.pt",
        "bleu4",
        "BLEU-4",
    ),
    "caption_resnet50": (
        "outputs/checkpoints/caption_resnet50/best.pt",
        "bleu4",
        "BLEU-4",
    ),
}


def main(argv: list[str]) -> int:
    names = argv or list(RUNS)
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name not in RUNS:
            print(f"unknown run: {name}")
            continue
        checkpoint_path, metric_key, metric_label = RUNS[name]
        path = ROOT / checkpoint_path
        if not path.exists():
            print(f"{name}: checkpoint missing ({checkpoint_path})")
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        history = (checkpoint.get("metadata") or {}).get("history")
        if not history:
            print(f"{name}: no history in {checkpoint_path}")
            continue
        target = out_dir / f"{name}_curves.png"
        plot_task_curves(
            history,
            metric_key=metric_key,
            metric_label=metric_label,
            title=f"{name} - training curves",
            save_path=str(target),
        )
        print(f"{name}: {len(history.get('train_loss', []))} epochs -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
