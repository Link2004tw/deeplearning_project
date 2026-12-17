"""Colorization pipeline: train / evaluate / predict.

Thin orchestration layer used by the CLI. It contains no model logic - that
lives in ``src/models``, ``src/data``, ``src/training`` and
``src/evaluation`` - only the wiring between them (ADR-0021).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from PIL import Image

from src.data.colorization import (
    build_colorization_dataloaders,
    get_colorization_eval_transform,
    rgb_to_lab,
    scaled_ab_to_rgb,
    split_lab,
)
from src.evaluation.colorization import (
    evaluate_colorization,
    grayscale_baseline_metrics,
)
from src.models import build_colorization_model
from src.training.colorization_trainer import ColorizationTrainer
from src.training.tracking import build_tracker_from_config
from src.utils.checkpoint_config import load_state_dict, merge_checkpoint_config
from src.utils.seed import seed_everything
from src.visualization.colorization import plot_colorization_grid
from src.visualization.plots import plot_task_curves

TASK = "colorization"


def _device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model_from_config(cfg: Dict[str, Any], verbose: bool = True):
    model_cfg = cfg.get("model", {}) or {}
    return build_colorization_model(
        encoder_name=model_cfg.get("encoder", "resnet50"),
        decoder=model_cfg.get("decoder", "unet"),
        in_channels=int(model_cfg.get("in_channels", 1)),
        encoder_kwargs=model_cfg.get("encoder_kwargs"),
        decoder_kwargs=model_cfg.get("decoder_kwargs"),
        checkpoint=model_cfg.get("checkpoint"),
        verbose=verbose,
    )


def _save_json(payload: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def train(
    cfg: Dict[str, Any],
    device: Optional[str] = None,
    tracker: Optional[Any] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train a colorization model and evaluate it on the validation split.

    Args:
        cfg: the run config.
        device: torch device string.
        tracker: optional tracker (built from the config when omitted).
        resume: continue from ``<output_dir>/last.pt`` when it exists.
    """
    dev = _device(device)
    data_cfg = dict(cfg.get("data", {}) or {})
    data_cfg.setdefault("seed", cfg.get("seed", 42))
    train_cfg = dict(cfg.get("train", {}) or {})

    # Honour the config's seed so two runs of the same config match.
    seed_everything(cfg.get("seed", 42))

    train_loader, val_loader, test_loader, meta = build_colorization_dataloaders(data_cfg)
    print(
        f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | "
        f"Test batches: {len(test_loader)} | image size: {meta['image_size']}"
    )

    model = _model_from_config(cfg).to(dev)

    if tracker is None:
        tracker = build_tracker_from_config(cfg, task=TASK)
    if tracker is not None:
        tracker.log_params(cfg)

    sample_batch = next(iter(val_loader))
    trainer = ColorizationTrainer(
        model,
        train_loader,
        val_loader,
        train_cfg,
        tracker=tracker,
        metadata={
            "image_size": meta["image_size"],
            "rebalance_bins": meta["rebalance_bins"],
            "ab_histogram": meta["ab_histogram"],
            "task": TASK,
        },
        ab_weights=meta["ab_weights"],
        rebalance_bins=meta["rebalance_bins"],
        sample_batch=sample_batch,
        full_config=cfg,
    )
    history = trainer.fit(
        resume_from=str(trainer.output_dir / "last.pt") if resume else None
    )

    # Evaluate the *selected* model: the best checkpoint (max validation PSNR,
    # ADR-0014), not the weights of the last epoch.
    metrics: Dict[str, Any] = {}
    best_path = Path(trainer.output_dir) / "best.pt"
    if best_path.exists():
        state = torch.load(best_path, map_location=dev, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        metrics["best_epoch"] = float(state.get("epoch", 0))
    else:
        metrics["best_epoch"] = 0.0

    metrics.update(
        evaluate_colorization(
            model,
            val_loader,
            dev,
            ab_weights=meta["ab_weights"],
            bins=meta["rebalance_bins"],
        )
    )
    baseline = grayscale_baseline_metrics(val_loader, dev)
    metrics["grayscale_baseline_psnr"] = baseline["psnr"]
    metrics["grayscale_baseline_ssim"] = baseline["ssim"]

    run_name = cfg.get("run_name", train_cfg.get("run_name", "colorize_run"))
    metrics_path = _save_json(
        {"split": "val", "run_name": run_name, "metrics": metrics},
        Path("outputs/metrics") / f"{run_name}_val.json",
    )

    model.eval()
    with torch.no_grad():
        lightness, ab_gt = sample_batch
        ab_pred = model(lightness.to(dev)).float()
    grid_path = Path("outputs/figures") / f"{run_name}_grid.png"
    plot_colorization_grid(
        lightness,
        ab_pred.cpu(),
        ab_gt,
        n=min(8, lightness.shape[0]),
        save_path=str(grid_path),
        title=f"{run_name} - validation samples",
    )

    # Training curves (requirement: train vs. validation curves for every task).
    curves_path = Path("outputs/figures") / f"{run_name}_curves.png"
    plot_task_curves(
        history,
        metric_key="psnr",
        metric_label="PSNR (dB)",
        title=f"{run_name} - training curves",
        save_path=str(curves_path),
    )

    if tracker is not None:
        tracker.log_metrics(
            {k: v for k, v in metrics.items() if k != "n_samples"}, step=trainer.best_epoch
        )
        tracker.log_artifact(str(grid_path))
        tracker.log_artifact(str(curves_path))
        tracker.finish()

    print(
        f"Validation PSNR: {metrics['psnr']:.2f} dB "
        f"(grayscale baseline {metrics['grayscale_baseline_psnr']:.2f} dB) | "
        f"SSIM: {metrics['ssim']:.4f} | L1(ab): {metrics['l1_ab']:.4f}"
    )
    print(f"Metrics: {metrics_path} | Figure: {grid_path} | Curves: {curves_path}")

    return {
        "history": history,
        "metrics": metrics,
        "metrics_path": str(metrics_path),
        "figure_path": str(grid_path),
        "curves_path": str(curves_path),
        "checkpoint": str(trainer.output_dir / "best.pt"),
    }


def evaluate(
    cfg: Dict[str, Any],
    checkpoint: str,
    split: str = "test",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a trained colorization checkpoint on a split."""
    dev = _device(device)
    # The checkpoint knows the model it was trained with (a tuning trial can
    # change the backbone); the stored config wins over the command-line one.
    state = torch.load(checkpoint, map_location=dev, weights_only=False)
    cfg = merge_checkpoint_config(cfg, state.get("config"))
    data_cfg = dict(cfg.get("data", {}) or {})
    data_cfg.setdefault("seed", cfg.get("seed", 42))
    train_loader, val_loader, test_loader, meta = build_colorization_dataloaders(data_cfg)
    loaders = {"val": val_loader, "test": test_loader, "train": train_loader}
    if split not in loaders:
        raise ValueError(f"Unknown split '{split}'. Use one of: {sorted(loaders)}")
    loader = loaders[split]

    model = _model_from_config(cfg, verbose=False).to(dev)
    load_state_dict(model, state, checkpoint)

    metrics = evaluate_colorization(
        model,
        loader,
        dev,
        ab_weights=meta["ab_weights"],
        bins=meta["rebalance_bins"],
    )
    baseline = grayscale_baseline_metrics(loader, dev)
    metrics["grayscale_baseline_psnr"] = baseline["psnr"]
    metrics["grayscale_baseline_ssim"] = baseline["ssim"]

    run_name = cfg.get("run_name", (cfg.get("train", {}) or {}).get("run_name", "colorize_run"))
    metrics_path = _save_json(
        {"split": split, "run_name": run_name, "metrics": metrics},
        Path("outputs/metrics") / f"{run_name}_{split}.json",
    )

    model.eval()
    batch = next(iter(loader))
    lightness, ab_gt = batch
    with torch.no_grad():
        ab_pred = model(lightness.to(dev)).float()
    grid_path = Path("outputs/figures") / f"{run_name}_{split}_grid.png"
    plot_colorization_grid(
        lightness,
        ab_pred.cpu(),
        ab_gt,
        n=min(8, lightness.shape[0]),
        save_path=str(grid_path),
        title=f"{run_name} - {split} samples",
    )

    print(f"=== {split} evaluation ===")
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
    print(f"Metrics: {metrics_path} | Figure: {grid_path}")

    return {"metrics": metrics, "metrics_path": str(metrics_path), "figure_path": str(grid_path)}


def predict(
    cfg: Dict[str, Any],
    checkpoint: str,
    image_path: str,
    output_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Colorize a single image with a trained checkpoint."""
    dev = _device(device)
    # The checkpoint stores the model/data config it was trained with (a
    # tuning trial may change the decoder width or backbone); rebuild from it
    # so predicting with a tuning-trial checkpoint works with the base YAML.
    state = torch.load(checkpoint, map_location=dev, weights_only=False)
    cfg = merge_checkpoint_config(cfg, state.get("config"))
    data_cfg = dict(cfg.get("data", {}) or {})
    image_size = int(data_cfg.get("image_size", 224))

    model = _model_from_config(cfg, verbose=False).to(dev)
    load_state_dict(model, state, checkpoint)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    transform = get_colorization_eval_transform(image_size)
    rgb = transform(image).unsqueeze(0).to(dev)
    lab = rgb_to_lab(rgb)
    lightness, _ = split_lab(lab)

    with torch.no_grad():
        ab_pred = model(lightness).float()
    rgb_pred = scaled_ab_to_rgb(lightness, ab_pred)

    out_path = Path(output_path) if output_path else Path(image_path).with_name(
        Path(image_path).stem + "_colorized.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb_pred[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")).save(
        out_path
    )

    gray_path = out_path.with_name(out_path.stem + "_input.png")
    Image.fromarray((lightness[0, 0].cpu().numpy() * 255).astype("uint8")).save(gray_path)

    print(f"Colorized image: {out_path}")
    print(f"Grayscale input: {gray_path}")
    return {"output_path": str(out_path), "input_path": str(gray_path)}
