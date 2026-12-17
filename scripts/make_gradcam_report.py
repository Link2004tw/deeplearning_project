"""Grad-CAM report for the Milestone 1 encoders (report section 8).

It produces, for every encoder:

* a grid with the **correct** predictions (the most confident ones) and the
  **wrong** ones (the most confident mistakes), with the heat map of the
  predicted class and the true label next to them;
* a **side-by-side comparison** of the two encoders on the same images, so the
  difference in where they look can be read directly.

The figures are built on the **validation** split: the test split is reserved
for the final numbers.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/make_gradcam_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_dataloaders  # noqa: E402
from src.cli import build_model, load_config  # noqa: E402
from src.visualization.gradcam_report import (  # noqa: E402
    compare_models_gradcam,
    generate_gradcam_grid,
)

ENCODERS = [
    ("scratch_cnn", "configs/cls_scratch.yaml", "outputs/checkpoints/scratch_cnn/best.pt"),
    (
        "resnet50_reg",
        "configs/cls_resnet50_reg.yaml",
        "outputs/checkpoints/resnet50_reg/best.pt",
    ),
]


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    models: Dict[str, tuple] = {}
    labels: List[str] = []
    for name, config_path, checkpoint_path in ENCODERS:
        if not Path(checkpoint_path).exists():
            print(f"checkpoint missing: {checkpoint_path} - skipped")
            continue
        cfg = load_config(config_path)
        _, val_loader, _, meta = build_dataloaders(cfg["data"])
        model = build_model(cfg, meta["num_classes"], device)
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state))
        target_layer = model.encoder.cam_target_layer()
        models[name] = (model, target_layer)
        labels.append(name)
        if not labels[:-1]:
            # The loaders are identical for both configs (same split, seed).
            class_names = meta["class_names"]
            first_val_loader = val_loader

    if not models:
        print("no M1 checkpoints found - nothing to do")
        return 1

    class_names = meta["class_names"]
    for name, (model, target_layer) in models.items():
        path = out_dir / f"gradcam_{name}.png"
        generate_gradcam_grid(
            model,
            first_val_loader,
            device,
            class_names,
            target_layer,
            n_correct=4,
            n_wrong=4,
            save_path=str(path),
            # The report includes the two halves separately: the full 8-row
            # strip is taller than a printed page.
            save_correct_path=str(out_dir / f"gradcam_{name}_correct.png"),
            save_wrong_path=str(out_dir / f"gradcam_{name}_wrong.png"),
        )
        print(f"Grad-CAM grid ({name}): {path}")

    if len(models) > 1:
        path = out_dir / "gradcam_comparison.png"
        compare_models_gradcam(
            models,
            first_val_loader,
            device,
            class_names,
            n_samples=4,
            save_path=str(path),
        )
        print(f"Grad-CAM comparison: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
