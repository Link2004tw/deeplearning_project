#!/usr/bin/env python
"""Verify that upstream-integration changes preserve published contracts.

This is a local compatibility check, not a replacement for the pytest suite.
It loads a classification checkpoint strictly into the default residual
ScratchCNN, then checks that a configurable variant still exposes the four
feature-map stages used by colorization and attention captioning.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import build_colorization_model, ImageClassifier
from src.models.captioning import build_captioning_model
from src.models.scratch_cnn import ScratchCNN


DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "UPSTREAM_INTEGRATION_CHECKPOINT",
        "outputs/checkpoints/scratch_cnn/best.pt",
    )
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to a classification best.pt checkpoint",
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--caption-checkpoint",
        type=Path,
        default=None,
        help="Optional captioning best.pt to load strictly",
    )
    parser.add_argument(
        "--colorize-checkpoint",
        type=Path,
        default=None,
        help="Optional colorization best.pt to load strictly",
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Pass --checkpoint or set "
            "UPSTREAM_INTEGRATION_CHECKPOINT."
        )

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ImageClassifier(ScratchCNN(feature_dim=512), num_classes=200)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()

    images = torch.zeros(1, 3, args.image_size, args.image_size)
    with torch.no_grad():
        logits = model(images)
        maps = model.encoder.feature_maps(images)
    if logits.shape != (1, 200):
        raise AssertionError(f"Unexpected logits shape: {tuple(logits.shape)}")
    if len(maps) != 4 or any(feature.dim() != 4 for feature in maps):
        raise AssertionError("Default encoder no longer exposes four 4D feature maps")

    variant = ScratchCNN(
        feature_dim=32,
        stage_widths=[16, 32, 64, 64],
        blocks_per_stage=1,
        kernel_size=3,
        activation="gelu",
        batch_norm=False,
    )
    variant_maps = variant.feature_maps(images)
    if len(variant_maps) != 4:
        raise AssertionError("Configurable encoder no longer exposes four feature maps")

    # If the sibling M2 checkpoints exist next to the classification
    # checkpoint, verify they also load strictly into their stored configs.
    checkpoint_root = args.checkpoint.parent.parent
    caption_path = args.caption_checkpoint or checkpoint_root / "caption_scratch" / "best.pt"
    colorize_path = args.colorize_checkpoint or checkpoint_root / "colorize_scratch" / "best.pt"
    checked = [str(args.checkpoint)]
    if caption_path.exists():
        caption_state = torch.load(caption_path, map_location="cpu", weights_only=False)
        caption_cfg = caption_state["config"]
        caption_meta = caption_state.get("metadata", {})
        model_cfg = caption_cfg["model"]
        vocab = caption_meta.get("vocab")
        if not isinstance(vocab, list):
            raise AssertionError("Captioning checkpoint metadata is missing its vocabulary")
        caption_model = build_captioning_model(
            vocab_size=len(vocab),
            encoder_name=model_cfg.get("encoder", "resnet50"),
            encoder_feature_dim=caption_meta.get("embedding_dim", 2048),
            encoder_kwargs=model_cfg.get("encoder_kwargs"),
            decoder_kwargs=model_cfg.get("decoder_kwargs"),
            decoder_type=str(model_cfg.get("decoder", "lstm")),
            feature_shape=caption_meta.get("feature_shape"),
            verbose=False,
        )
        caption_model.load_state_dict(caption_state["model_state_dict"], strict=True)
        checked.append(str(caption_path))
    if colorize_path.exists():
        colorize_state = torch.load(colorize_path, map_location="cpu", weights_only=False)
        colorize_cfg = colorize_state["config"]
        model_cfg = colorize_cfg["model"]
        colorize_model = build_colorization_model(
            encoder_name=model_cfg.get("encoder", "resnet50"),
            decoder=model_cfg.get("decoder", "unet"),
            in_channels=int(model_cfg.get("in_channels", 1)),
            encoder_kwargs=model_cfg.get("encoder_kwargs"),
            decoder_kwargs=model_cfg.get("decoder_kwargs"),
            verbose=False,
        )
        colorize_model.load_state_dict(colorize_state["model_state_dict"], strict=True)
        colorize_model.eval()
        with torch.no_grad():
            prediction = colorize_model(torch.zeros(1, 1, 64, 64))
        if prediction.shape != (1, 2, 64, 64):
            raise AssertionError(
                f"Colorization contract changed: {tuple(prediction.shape)}"
            )
        checked.append(str(colorize_path))

    print(
        "checkpoint compatibility verified: "
        f"{checked} load strictly; default logits={tuple(logits.shape)}, "
        f"feature maps={[tuple(feature.shape) for feature in maps]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
