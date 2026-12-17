"""Captioning pipeline: train / evaluate / predict.

Thin orchestration layer used by the CLI (ADR-0021).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from PIL import Image

from src.data.captioning import build_captioning_dataloaders
from src.data.transform import get_test_transform
from src.evaluation.captioning import (
    _decode_ids,
    evaluate_captioning,
    evaluate_trivial_baseline,
    most_frequent_caption,
)
from src.models.captioning import build_captioning_model
from src.training.caption_trainer import CaptionTrainer
from src.training.tracking import build_tracker_from_config
from src.utils.checkpoint_config import load_state_dict, merge_checkpoint_config
from src.utils.seed import seed_everything
from src.visualization.captioning import plot_caption_samples
from src.visualization.plots import plot_task_curves

TASK = "captioning"


def _device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model_from_config(cfg: Dict[str, Any], meta: Dict[str, Any], verbose: bool = True):
    model_cfg = cfg.get("model", {}) or {}
    return build_captioning_model(
        vocab_size=meta["vocab_size"],
        encoder_name=model_cfg.get("encoder", "resnet50"),
        encoder_feature_dim=meta.get("embedding_dim", 2048),
        encoder_kwargs=model_cfg.get("encoder_kwargs"),
        checkpoint=model_cfg.get("encoder_checkpoint"),
        decoder_kwargs=model_cfg.get("decoder_kwargs"),
        decoder_type=str(model_cfg.get("decoder", "lstm")),
        feature_shape=meta.get("feature_shape"),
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
    """Train the caption decoder and evaluate it on the validation split.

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
    # The decoding settings are a top-level section, but the trainer only
    # sees the train section - merge them in (ADR-0026).
    gen_cfg = dict(cfg.get("generation", {}) or {})
    train_cfg.setdefault("beam_size", int(gen_cfg.get("beam_size", 1)))
    train_cfg.setdefault(
        "length_norm_alpha", float(gen_cfg.get("length_norm_alpha", 1.0))
    )

    # Honour the config's seed so two runs of the same config match.
    seed_everything(cfg.get("seed", 42))

    train_loader, val_loader, test_loader, meta = build_captioning_dataloaders(data_cfg)
    print(
        f"Train sequences: {len(train_loader.dataset)} | Val sequences: "
        f"{len(val_loader.dataset)} | Test sequences: {len(test_loader.dataset)} | "
        f"vocab: {meta['vocab_size']} | embedding dim: {meta['embedding_dim']}"
    )

    model = _model_from_config(cfg, meta).to(dev)

    if tracker is None:
        tracker = build_tracker_from_config(cfg, task=TASK)
    if tracker is not None:
        tracker.log_params(cfg)

    model_cfg = cfg.get("model", {}) or {}
    trainer = CaptionTrainer(
        model,
        train_loader,
        val_loader,
        train_cfg,
        tracker=tracker,
        metadata={
            "image_size": meta["image_size"],
            "encoder": meta["encoder"],
            "encoder_checkpoint": meta["encoder_checkpoint"],
            "encoder_kwargs": model_cfg.get("encoder_kwargs"),
            "decoder_kwargs": model_cfg.get("decoder_kwargs"),
            # The decoder type and the feature shape travel with the
            # checkpoint, so a later evaluation rebuilds the same model
            # (the attention decoder needs the map, ADR-0027).
            "decoder": str(model_cfg.get("decoder", "lstm")),
            "feature_kind": meta.get("feature_kind", "pooled"),
            "feature_shape": list(meta.get("feature_shape") or ()),
            "embedding_dim": meta["embedding_dim"],
            "task": TASK,
        },
        vocab=meta["vocab"],
        image_loader=meta["image_loaders"]["val"],
        references_per_image=meta["references"]["val"],
        full_config=cfg,
    )
    history = trainer.fit(
        resume_from=str(trainer.output_dir / "last.pt") if resume else None
    )

    # Evaluate the *selected* model: the best checkpoint (best validation
    # BLEU-4, ADR-0025), not the weights of the last epoch.
    best_path = Path(trainer.output_dir) / "best.pt"
    if best_path.exists():
        state = torch.load(best_path, map_location=dev, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        metrics_best_epoch = float(state.get("epoch", 0))
    else:
        metrics_best_epoch = 0.0

    metrics = evaluate_captioning(
        model,
        meta["image_loaders"]["val"],
        meta["references"]["val"],
        vocab=meta["vocab"],
        device=dev,
        max_len=meta["max_len"],
        beam_size=int(train_cfg.get("beam_size", 1)),
        length_norm_alpha=float(train_cfg.get("length_norm_alpha", 1.0)),
    )
    metrics["best_epoch"] = metrics_best_epoch
    metrics["beam_size"] = int(train_cfg.get("beam_size", 1))

    # Trivial baseline ("most frequent training caption") next to the model.
    baseline_caption = most_frequent_caption(meta.get("train_references", []))
    if baseline_caption:
        baseline = evaluate_trivial_baseline(meta["references"]["val"], baseline_caption)
        for key, value in baseline.items():
            if key != "n_samples":
                metrics[f"baseline_{key}"] = value

    run_name = cfg.get("run_name", train_cfg.get("run_name", "caption_run"))
    metrics_path = _save_json(
        {"split": "val", "run_name": run_name, "metrics": metrics},
        Path("outputs/metrics") / f"{run_name}_val.json",
    )

    samples = _sample_figure(
        model,
        meta,
        dev,
        run_name,
        beam_size=int(train_cfg.get("beam_size", 1)),
        length_norm_alpha=float(train_cfg.get("length_norm_alpha", 1.0)),
    )

    # Training curves (requirement: train vs. validation curves for every task).
    curves_path = Path("outputs/figures") / f"{run_name}_curves.png"
    plot_task_curves(
        history,
        metric_key="bleu4",
        metric_label="BLEU-4",
        title=f"{run_name} - training curves",
        save_path=str(curves_path),
    )

    if tracker is not None:
        tracker.log_metrics(
            {k: v for k, v in metrics.items() if k != "n_samples"}, step=trainer.best_epoch
        )
        if samples:
            tracker.log_artifact(samples)
        tracker.log_artifact(str(curves_path))
        tracker.finish()

    print(
        f"Validation BLEU-1: {metrics['bleu1']:.4f} | BLEU-4: {metrics['bleu4']:.4f} "
        f"| ROUGE-L: {metrics['rouge_l']:.4f}"
    )
    if "baseline_bleu4" in metrics:
        print(
            f"Trivial baseline (most frequent caption): "
            f"BLEU-4 {metrics['baseline_bleu4']:.4f} | "
            f"ROUGE-L {metrics['baseline_rouge_l']:.4f}"
        )
    print(f"Metrics: {metrics_path} | Curves: {curves_path}")

    return {
        "history": history,
        "metrics": metrics,
        "metrics_path": str(metrics_path),
        "figure_path": samples,
        "curves_path": str(curves_path),
        "checkpoint": str(trainer.output_dir / "best.pt"),
    }


def _sample_figure(
    model,
    meta,
    device,
    run_name: str,
    n: int = 4,
    beam_size: int = 1,
    length_norm_alpha: float = 1.0,
) -> Optional[str]:
    """Save a figure with generated captions next to their references."""
    model.eval()
    samples = []
    image_loader = meta["image_loaders"]["val"]
    for embeddings, positions in image_loader:
        embeddings = embeddings[:n].to(device).float()
        token_ids = model.generate(
            embeddings,
            max_len=meta["max_len"],
            beam_size=beam_size,
            length_norm_alpha=length_norm_alpha,
        )
        for row, position in zip(token_ids.cpu().tolist(), positions[:n].tolist()):
            samples.append(
                {
                    "generated": _decode_ids(row, meta["vocab"]),
                    "references": list(meta["references"]["val"][position]),
                }
            )
        break
    if not samples:
        return None
    path = Path("outputs/figures") / f"{run_name}_samples.png"
    plot_caption_samples(samples, save_path=str(path), title=f"{run_name} - generated captions")
    return str(path)


def evaluate(
    cfg: Dict[str, Any],
    checkpoint: str,
    split: str = "test",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a trained captioning checkpoint on a split."""
    dev = _device(device)
    # The checkpoint knows the model it was trained with (the tuning grid
    # changes the decoder width) and the decoder settings it was validated
    # with (beam size); the stored config wins over the command-line one.
    state = torch.load(checkpoint, map_location=dev, weights_only=False)
    cfg = merge_checkpoint_config(cfg, state.get("config"))
    data_cfg = dict(cfg.get("data", {}) or {})
    data_cfg.setdefault("seed", cfg.get("seed", 42))

    train_loader, val_loader, test_loader, meta = build_captioning_dataloaders(data_cfg)
    if split not in {"val", "test"}:
        raise ValueError(f"Unknown split '{split}'. Use 'val' or 'test'.")
    image_loader = meta["image_loaders"][split]
    references = meta["references"][split]

    model = _model_from_config(cfg, meta, verbose=False).to(dev)
    load_state_dict(model, state, checkpoint)

    gen_cfg = dict(cfg.get("generation", {}) or {})
    beam_size = int(gen_cfg.get("beam_size", 1))
    length_norm_alpha = float(gen_cfg.get("length_norm_alpha", 1.0))

    metrics = evaluate_captioning(
        model,
        image_loader,
        references,
        vocab=meta["vocab"],
        device=dev,
        max_len=meta["max_len"],
        beam_size=beam_size,
        length_norm_alpha=length_norm_alpha,
    )
    metrics["beam_size"] = beam_size

    # The trivial baseline ("most frequent training caption") anchors the BLEU
    # numbers: a model that does not beat it has not learned to look at the
    # image.
    baseline_caption = most_frequent_caption(meta.get("train_references", []))
    if baseline_caption:
        baseline = evaluate_trivial_baseline(references, baseline_caption)
        for key, value in baseline.items():
            if key != "n_samples":
                metrics[f"baseline_{key}"] = value
        metrics["baseline_caption"] = baseline_caption

    run_name = cfg.get("run_name", (cfg.get("train", {}) or {}).get("run_name", "caption_run"))
    metrics_path = _save_json(
        {"split": split, "run_name": run_name, "metrics": metrics},
        Path("outputs/metrics") / f"{run_name}_{split}.json",
    )

    print(f"=== {split} evaluation ===")
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
    print(f"Metrics: {metrics_path}")

    return {"metrics": metrics, "metrics_path": str(metrics_path)}


def predict(
    cfg: Dict[str, Any],
    checkpoint: str,
    image_path: str,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a caption for a single image.

    The model is rebuilt from the checkpoint itself (vocabulary, encoder and
    decoder configuration travel in the checkpoint metadata), so inference
    needs neither the dataset nor a matching config file.
    """
    dev = _device(device)
    state = torch.load(checkpoint, map_location=dev, weights_only=False)
    # The checkpoint owns the data/model config (image size, encoder, decoder);
    # the command-line config only supplies the generation settings if the
    # checkpoint did not store them.
    cfg = merge_checkpoint_config(cfg, state.get("config"))
    data_cfg = dict(cfg.get("data", {}) or {})
    image_size = int(data_cfg.get("image_size", 224))
    metadata = state.get("metadata", {}) or {}

    from src.data.captions import Vocabulary
    from src.models.captioning import build_captioning_model

    vocab_itos = metadata.get("vocab")
    vocab = Vocabulary.from_itos(vocab_itos) if vocab_itos else Vocabulary()

    model_cfg = cfg.get("model", {}) or {}
    encoder_name = metadata.get("encoder") or model_cfg.get("encoder", "resnet50")
    encoder_kwargs = dict(metadata.get("encoder_kwargs") or model_cfg.get("encoder_kwargs") or {})
    encoder_checkpoint = metadata.get("encoder_checkpoint") or model_cfg.get("encoder_checkpoint")
    decoder_kwargs = dict(metadata.get("decoder_kwargs") or model_cfg.get("decoder_kwargs") or {})
    feature_shape = metadata.get("feature_shape") or None
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name=encoder_name,
        encoder_feature_dim=int(metadata.get("embedding_dim", 0)) or 2048,
        encoder_kwargs=encoder_kwargs,
        checkpoint=encoder_checkpoint,
        decoder_kwargs=decoder_kwargs,
        # The attention decoder (ADR-0027) reads the encoder's feature map
        # instead of its pooled vector; the checkpoint says which one it is.
        decoder_type=str(metadata.get("decoder") or model_cfg.get("decoder", "lstm")),
        feature_shape=feature_shape,
        verbose=False,
    ).to(dev)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    image = Image.open(image_path).convert("RGB")
    transform = get_test_transform(image_size)
    rgb = transform(image).unsqueeze(0).to(dev)
    gen_cfg = dict(cfg.get("generation", {}) or {})
    with torch.no_grad():
        feature = model.encode_image(rgb)
        token_ids = model.generate(
            feature,
            max_len=int(data_cfg.get("max_len", 30)),
            beam_size=int(gen_cfg.get("beam_size", 1)),
            length_norm_alpha=float(gen_cfg.get("length_norm_alpha", 1.0)),
        )

    caption = _decode_ids(token_ids[0].cpu().tolist(), vocab)
    print(f"Image: {image_path}")
    print(f"Generated caption: {caption}")
    return {"caption": caption}
