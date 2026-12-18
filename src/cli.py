import argparse
import copy
import sys
import torch 
import yaml 
from pathlib import Path 
import numpy as np

from src.data import build_dataloaders
from src.data.dataloader import reset_loader_seed
from src.models import build_encoder, ImageClassifier
from src.training import Trainer
from src.training.tracking import MLflowTracker
from src.evaluation import evaluate_model, predict_all
from src.visualization import (
    plot_confusion_matrix,
    plot_training_curves,
    plot_model_comparison,
)
from src.visualization.gradcam import GradCAM
from src.visualization.gradcam_report import generate_gradcam_grid, compare_models_gradcam
from src.tuning import SearchSpace, GridSearcher, RandomSearcher, OptunaSearcher, compare_searchers
from src.utils.checkpoint_config import load_state_dict, merge_checkpoint_config
from src.utils.seed import seed_everything



def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def build_model(config: dict, num_classes: int, device: torch.device):
    model_cfg = config["model"]
    encoder_name = model_cfg.get("encoder") or model_cfg.get("name")
    if not encoder_name:
        raise ValueError("config model section must define 'encoder'")
    encoder = build_encoder(encoder_name, **model_cfg.get("encoder_kwargs", {}))
    dropout = float(model_cfg.get("dropout", 0.0))
    model = ImageClassifier(encoder, num_classes=num_classes, dropout=dropout)
    return model.to(device)

def get_tracker(cfg: dict, task: str = "classification"):
    """Build the tracker for a run config (see `build_tracker_from_config`)."""
    from src.training.tracking import build_tracker_from_config

    return build_tracker_from_config(cfg, task=task)

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base; override wins on conflicts."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _train_phase(cfg, train_loader, val_loader, test_loader, meta, device,
                 phase_idx, total_phases, prev_checkpoint, resume=False):
    """Run a single training phase; returns path to its best checkpoint."""
    phase_name = cfg.get("name", f"phase_{phase_idx + 1}")
    print(f"\n=== Phase {phase_idx + 1}/{total_phases}: {phase_name} ===")

    num_classes = meta["num_classes"]
    class_names = meta["class_names"]

    model = build_model(cfg, num_classes, device)

    if prev_checkpoint:
        prev_path = Path(prev_checkpoint)
        if not prev_path.exists():
            raise FileNotFoundError(
                f"Checkpoint to initialize from was not found: {prev_checkpoint}"
            )
        ckpt = torch.load(prev_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  loaded checkpoint: {prev_checkpoint}")

    tracker = get_tracker(cfg)
    if tracker:
        tracker.log_params(cfg)
        run_id = getattr(tracker, "run_id", None)
        if run_id:
            print(f"MLflow run_id: {run_id}")

    metadata = {}
    architecture_summary = getattr(model.encoder, "architecture_summary", None)
    if callable(architecture_summary):
        metadata["architecture_summary"] = architecture_summary()
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        cfg["train"],
        tracker,
        metadata=metadata,
        full_config=cfg,
    )
    if resume:
        run_name = cfg.get("run_name", cfg["train"].get("run_name", "train"))
        phase_out = Path(cfg["train"].get("output_dir", Path("outputs/checkpoints") / run_name))
        history = trainer.fit(resume_from=str(phase_out / "last.pt"))
    else:
        history = trainer.fit()
    # Close the MLflow run once every epoch/metric/artifact was logged; a
    # tracker that is not finished stays the active run and would swallow (or
    # block) the next phase / run.
    if tracker:
        tracker.finish()

    run_name = cfg.get("run_name", cfg["train"].get("run_name", "train"))
    output_dir = Path(
        cfg["train"].get("output_dir", Path("outputs/checkpoints") / run_name)
    )
    checkpoint_path = str(output_dir / "best.pt")
    print(f"  phase checkpoint: {checkpoint_path}")

    return checkpoint_path


def cmd_train(args):
    cfg = load_config(args.config)
    _apply_overrides(cfg, args)
    seed_everything(cfg.get("seed", 42))
    device = torch.device(args.device) if getattr(args, "device", None) else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    encoder_name = cfg["model"].get("encoder") or cfg["model"].get("name", "unknown")

    print(f"Config: {args.config}")
    print(f"Device: {device}")
    print(f"Encoder: {encoder_name}")

    data_cfg = dict(cfg["data"])
    data_cfg.setdefault("seed", cfg.get("seed", 42))
    train_loader, val_loader, test_loader, meta = build_dataloaders(data_cfg)
    num_classes = meta["num_classes"]
    class_names = meta["class_names"]
    print(
        f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | "
        f"Test batches: {len(test_loader)} | Classes: {num_classes}"
    )

    phases = cfg.get("phases")
    init_checkpoint = (
        cfg.get("init_checkpoint")
        or (cfg.get("train") or {}).get("init_checkpoint")
    )
    resume = bool(getattr(args, "resume", False))
    # For multi-phase runs the first phase warm-starts from init_checkpoint,
    # then each phase warm-starts from the previous phase's best checkpoint.
    checkpoint_path = init_checkpoint if phases else None

    if phases:
        for i, phase in enumerate(phases):
            phase_cfg = _deep_merge(cfg, phase)
            checkpoint_path = _train_phase(
                phase_cfg, train_loader, val_loader, test_loader, meta,
                device, i, len(phases), checkpoint_path, resume=resume
            )
    else:
        checkpoint_path = _train_phase(
            cfg, train_loader, val_loader, test_loader, meta,
            device, 0, 1, init_checkpoint, resume=resume
        )

    # Final evaluation using the last checkpoint
    model = build_model(cfg, num_classes, device)
    if checkpoint_path and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded final checkpoint: {checkpoint_path}")

    results = evaluate_model(model, val_loader, device, class_names,
                             tta=bool(cfg.get("tta", False)))

    print(f"Validation Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"Validation Macro F1: {results['metrics']['macro_f1']:.4f}")

    train_cfg = cfg.get("train", {})
    run_name = cfg.get("run_name", train_cfg.get("run_name", "train"))
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        results["y_true"], results["y_pred"], class_names,
        save_path=str(out_dir / f"{run_name}_confusion.png")
    )
    print(f"Validation confusion matrix: {out_dir / f'{run_name}_confusion.png'}")


def _resolve_device(args) -> torch.device:
    if getattr(args, "device", None):
        return torch.device(args.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _data_config_with_seed(cfg: dict) -> dict:
    """The data section with the top-level config seed filled in.

    ``build_dataloaders`` reads its split/loader seed from the data section;
    the run configs keep it at the top level, so copy it down explicitly.
    """
    data_cfg = dict(cfg.get("data", {}) or {})
    data_cfg.setdefault("seed", cfg.get("seed", 42))
    return data_cfg


def cmd_evaluate(args):
    cfg = load_config(args.config)
    device = _resolve_device(args)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = merge_checkpoint_config(cfg, checkpoint.get("config"))
    encoder_name = cfg["model"].get("encoder") or cfg["model"].get("name", "unknown")

    print(f"Config: {args.config}")
    print(f"Device: {device}")
    print(f"Encoder: {encoder_name}")
    print(f"Checkpoint: {args.checkpoint}")

    split = getattr(args, "split", "test") or "test"
    if split not in {"val", "test"}:
        raise ValueError("split must be one of: 'val', 'test'")
    train_loader, val_loader, test_loader, meta = build_dataloaders(
        _data_config_with_seed(cfg)
    )
    loader = val_loader if split == "val" else test_loader
    class_names = meta["class_names"]
    num_classes = meta["num_classes"]
    print(
        f"{split.capitalize()} batches: {len(loader)} | "
        f"{split.capitalize()} samples: {len(loader.dataset)} | Classes: {num_classes}"
    )

    model = build_model(cfg, num_classes, device)
    load_state_dict(model, checkpoint, args.checkpoint)

    results = evaluate_model(model, loader, device, class_names,
                             tta=bool(cfg.get("tta", False)))
    metrics = results["metrics"]

    print(f"\n=== {split.capitalize()} Set Evaluation ===")
    for k, v in metrics.items():
        if v is not None:
            print(f"  {k}: {v:.4f}")

    print("\n=== Per-Class Report (Top/Bottom 10) ===")
    from src.evaluation.metrics import per_class_report, get_best_worst_classes
    per_class = per_class_report(results["y_true"], results["y_pred"], class_names)
    best, worst = get_best_worst_classes(per_class, n=10)
    print("Best 10:")
    print(best[["class", "f1", "support"]].to_string(index=False))
    print("\nWorst 10:")
    print(worst[["class", "f1", "support"]].to_string(index=False))

    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        results["y_true"], results["y_pred"], class_names,
        save_path=str(out_dir / f"{split}_confusion.png")
    )
    print(f"{split.capitalize()} confusion matrix: {out_dir / f'{split}_confusion.png'}")

    if args.gradcam:
        target_layer = model.encoder.cam_target_layer()
        generate_gradcam_grid(
            model, loader, device, class_names, target_layer,
            save_path=str(out_dir / "gradcam_grid.png")
        )
        print(f"Grad-CAM grid saved to {out_dir / 'gradcam_grid.png'}")

def cmd_predict(args):
    cfg = load_config(args.config)
    device = _resolve_device(args)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = merge_checkpoint_config(cfg, checkpoint.get("config"))

    _, _, _, meta = build_dataloaders(_data_config_with_seed(cfg))
    class_names = meta["class_names"]
    num_classes = meta["num_classes"]

    model = build_model(cfg, num_classes, device)
    load_state_dict(model, checkpoint, args.checkpoint)

    # Load and preprocess image — same pipeline the model was evaluated with.
    from PIL import Image

    from src.data.transform import get_test_transform, denormalize

    image_size = int(cfg.get("data", {}).get("image_size", 224))
    transform = get_test_transform(image_size)

    image = Image.open(args.image).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top5 = probs.topk(5)

    print(f"\nTop-5 Predictions for {args.image}:")
    for i, (prob, idx) in enumerate(zip(top5.values, top5.indices)):
        print(f"  {i+1}. {class_names[idx]}: {prob.item():.4f}")

    if args.gradcam:
        target_layer = model.encoder.cam_target_layer()
        gradcam = GradCAM(model, target_layer)
        heatmap = gradcam(img_tensor, class_idx=top5.indices[0].item())

        from src.visualization.gradcam import overlay_heatmap

        # Denormalize the tensor the model actually saw, then go CHW -> HWC
        # so OpenCV gets an image of the same size as the heatmap.
        img_np = denormalize(img_tensor[0].cpu()).permute(1, 2, 0).numpy()
        overlay = overlay_heatmap(img_np, heatmap)

        out_path = Path(args.image).with_suffix(".gradcam.png")
        import cv2
        cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"Grad-CAM overlay saved to {out_path}")    

def _load_search_space(path: str) -> SearchSpace:
    """Load a search space from a tuning config.

    The tuning YAML may hold the space under ``search_space:``; a file that
    only contains the space itself is also accepted.
    """
    cfg = load_config(path)
    space_cfg = cfg.get("search_space")
    if space_cfg is None:
        reserved = {"base_config", "budget", "search", "search_space"}
        space_cfg = {k: v for k, v in cfg.items() if k not in reserved}
    return SearchSpace.from_dict(space_cfg)


def _tuning_base_config(tuning_cfg: dict) -> dict:
    """Load the base run config of a tuning config and apply its budget."""
    base_cfg = load_config(tuning_cfg["base_config"])
    budget = tuning_cfg.get("budget") or {}
    if budget.get("epochs"):
        base_cfg.setdefault("train", {})["epochs"] = int(budget["epochs"])
    if budget.get("subset"):
        base_cfg.setdefault("data", {})["subset"] = int(budget["subset"])
    return base_cfg


def best_epoch_metrics(history: dict, monitor: str = "val_acc") -> dict:
    """The trial score: the metrics of the *best* validation epoch.

    A trial is scored the way the project selects a checkpoint (ADR-0011):
    by its best validation epoch, not its last one. With early stopping the
    last epoch lies up to ``patience`` epochs after the best one, so scoring
    it would penalise exactly the trials that stopped early. ``val_f1`` is
    taken from the same epoch, so the two numbers describe one checkpoint.
    """
    values = history.get(monitor) or []
    if not values:
        return {"val_acc": 0.0, "val_f1": 0.0, "best_epoch": 0}
    best = max(range(len(values)), key=lambda i: values[i])
    f1_values = history.get("val_f1") or []
    return {
        "val_acc": float(history["val_acc"][best]) if history.get("val_acc") else 0.0,
        "val_f1": float(f1_values[best]) if best < len(f1_values) else 0.0,
        "best_epoch": best + 1,
    }


def cmd_tune(args):
    """Hyperparameter tuning for classification."""
    cfg = load_config(args.config)
    base_cfg = _tuning_base_config(cfg)
    seed_everything(base_cfg.get("seed", 42))
    device = _resolve_device(args)

    data_cfg = _data_config_with_seed(base_cfg)
    base_train_loader, base_val_loader, _, meta = build_dataloaders(data_cfg)
    num_classes = meta["num_classes"]

    search_space = _load_search_space(args.config)

    def build_and_train(trial_cfg, trial_id=0):
        trial_cfg = copy.deepcopy(trial_cfg)
        # Every trial gets its own run name, checkpoint directory and tracked
        # run, so the trials cannot overwrite each other. The id is the
        # position of the trial in the search (not the number of trials that
        # were run), so a restarted search keeps the directories stable.
        trial_cfg["run_name"] = (
            f"{base_cfg.get('run_name', 'cls')}_{method}_t{trial_id}"
        )
        trial_cfg.setdefault("train", {})["output_dir"] = (
            Path("outputs/checkpoints") / trial_cfg["run_name"]
        )
        trial_cfg.setdefault("tracking", {})["run_name"] = trial_cfg["run_name"]
        # Every trial starts from the same documented RNG state and the same
        # training order, so the search compares hyper-parameters rather than
        # different random streams.
        seed = int(trial_cfg.get("seed", base_cfg.get("seed", 42)))
        seed_everything(seed)
        # Rebuild the loaders when the search space touches the data section:
        # the batch size is a DataLoader property, so changing only the config
        # dict would silently keep the base loader's batch size.
        trial_data = _data_config_with_seed(trial_cfg)
        if trial_data != data_cfg:
            train_loader, val_loader, _, _ = build_dataloaders(trial_data)
        else:
            train_loader, val_loader = base_train_loader, base_val_loader
            reset_loader_seed(train_loader, seed)
        model = build_model(trial_cfg, num_classes, device)
        trial_tracker = get_tracker(trial_cfg, task="classification")
        try:
            if trial_tracker:
                trial_tracker.log_params(
                    {**trial_cfg, "search": method, "trial_id": trial_id}
                )
            trainer = Trainer(
                model,
                train_loader,
                val_loader,
                trial_cfg["train"],
                trial_tracker,
                full_config=trial_cfg,
            )
            # A trial that was interrupted continues from its last checkpoint
            # (the searcher already skips trials that have a CSV row); a trial
            # that never ran starts from scratch.
            last_ckpt = Path(trial_cfg["train"]["output_dir"]) / "last.pt"
            history = trainer.fit(
                resume_from=str(last_ckpt) if last_ckpt.exists() else None
            )
            metrics = best_epoch_metrics(history)
            if trial_tracker:
                trial_tracker.log_metrics(
                    {
                        "best_val_acc": metrics["val_acc"],
                        "best_val_f1": metrics["val_f1"],
                        "best_epoch": metrics["best_epoch"],
                    },
                    step=int(metrics.get("best_epoch", 0)),
                )
            return metrics
        finally:
            if trial_tracker:
                trial_tracker.finish()

    search_cfg = cfg.get("search") or {}
    method = search_cfg.get("method", "grid")
    output_dir = search_cfg.get("output_dir", "outputs/tuning")
    if method == "grid":
        searcher = GridSearcher(search_space)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials=search_cfg.get("n_trials"),
            output_dir=output_dir,
            metric_names=["val_acc", "val_f1"],
        )
    elif method == "optuna":
        searcher = OptunaSearcher(search_space, seed=search_cfg.get("seed", 42))
        n_trials = search_cfg.get("n_trials", 20)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials,
            output_dir=output_dir,
            metric_names=["val_acc", "val_f1"],
        )
    else:
        searcher = RandomSearcher(search_space, seed=search_cfg.get("seed", 42))
        n_trials = search_cfg.get("n_trials", 20)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials,
            output_dir=output_dir,
            metric_names=["val_acc", "val_f1"],
        )

    _write_tuning_comparison(output_dir, metric="val_acc")
    return results


def cmd_tune_colorization(args):
    """Hyperparameter tuning for colorization (Task 2.1)."""
    from src.pipelines import colorization as pipeline

    cfg = load_config(args.config)
    base_cfg = _tuning_base_config(cfg)
    search_space = _load_search_space(args.config)
    tracker = get_tracker(base_cfg, task="colorization")
    device = _resolve_device(args)

    def build_and_train(trial_cfg, trial_id=0):
        trial_cfg = copy.deepcopy(trial_cfg)
        # Every trial gets its own run name, checkpoint directory and tracked
        # run, so the trials cannot overwrite each other. The id is the
        # position of the trial in the search (not the number of trials that
        # were run), so a restarted search keeps the directories stable.
        trial_cfg["run_name"] = (
            f"{base_cfg.get('run_name', 'colorize')}_{method}_t{trial_id}"
        )
        trial_cfg.setdefault("train", {})["output_dir"] = (
            Path("outputs/checkpoints") / trial_cfg["run_name"]
        )
        trial_cfg.setdefault("tracking", {})["run_name"] = trial_cfg["run_name"]
        # A trial that was interrupted continues from its last checkpoint; a
        # trial that never ran starts from scratch.
        result = pipeline.train(trial_cfg, device=str(device), resume=True)
        metrics = result["metrics"]
        val_loss = (result["history"].get("val_loss") or [0.0])[-1]
        return {
            "psnr": metrics["psnr"],
            "val_loss": metrics.get("weighted_loss", metrics.get("l1_ab", val_loss)),
            "ssim": metrics["ssim"],
        }

    search_cfg = cfg.get("search") or {}
    method = search_cfg.get("method", "grid")
    output_dir = search_cfg.get("output_dir", "outputs/tuning/colorization")
    if method == "grid":
        searcher = GridSearcher(search_space, tracker)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials=search_cfg.get("n_trials"),
            output_dir=output_dir,
            metric_names=["psnr", "val_loss", "ssim"],
        )
    elif method == "optuna":
        searcher = OptunaSearcher(search_space, tracker, seed=search_cfg.get("seed", 42))
        n_trials = search_cfg.get("n_trials", 6)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials,
            output_dir=output_dir,
            metric_names=["psnr", "val_loss", "ssim"],
        )
    else:
        searcher = RandomSearcher(search_space, tracker, seed=search_cfg.get("seed", 42))
        n_trials = search_cfg.get("n_trials", 6)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials,
            output_dir=output_dir,
            metric_names=["psnr", "val_loss", "ssim"],
        )

    _write_tuning_comparison(output_dir, metric="psnr")
    return results


def cmd_tune_captioning(args):
    """Hyperparameter tuning for captioning (Task 2.2)."""
    from src.pipelines import captioning as pipeline

    cfg = load_config(args.config)
    base_cfg = _tuning_base_config(cfg)
    search_space = _load_search_space(args.config)
    tracker = get_tracker(base_cfg, task="captioning")
    device = _resolve_device(args)

    def build_and_train(trial_cfg, trial_id=0):
        trial_cfg = copy.deepcopy(trial_cfg)
        # Every trial gets its own run name, checkpoint directory and tracked
        # run, so the trials cannot overwrite each other. The id is the
        # position of the trial in the search (not the number of trials that
        # were run), so a restarted search keeps the directories stable.
        trial_cfg["run_name"] = (
            f"{base_cfg.get('run_name', 'caption')}_{method}_t{trial_id}"
        )
        trial_cfg.setdefault("train", {})["output_dir"] = (
            Path("outputs/checkpoints") / trial_cfg["run_name"]
        )
        trial_cfg.setdefault("tracking", {})["run_name"] = trial_cfg["run_name"]
        # A trial that was interrupted continues from its last checkpoint; a
        # trial that never ran starts from scratch.
        result = pipeline.train(trial_cfg, device=str(device), resume=True)
        metrics = result["metrics"]
        val_loss = (result["history"].get("val_loss") or [0.0])[-1]
        return {
            "bleu4": metrics["bleu4"],
            "bleu1": metrics["bleu1"],
            "val_loss": val_loss,
        }

    search_cfg = cfg.get("search") or {}
    method = search_cfg.get("method", "grid")
    output_dir = search_cfg.get("output_dir", "outputs/tuning/captioning")
    if method == "grid":
        searcher = GridSearcher(search_space, tracker)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials=search_cfg.get("n_trials"),
            output_dir=output_dir,
            metric_names=["bleu4", "bleu1", "val_loss"],
        )
    elif method == "optuna":
        searcher = OptunaSearcher(search_space, tracker, seed=search_cfg.get("seed", 42))
        n_trials = search_cfg.get("n_trials", 6)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials,
            output_dir=output_dir,
            metric_names=["bleu4", "bleu1", "val_loss"],
        )
    else:
        searcher = RandomSearcher(search_space, tracker, seed=search_cfg.get("seed", 42))
        n_trials = search_cfg.get("n_trials", 6)
        results = searcher.run(
            base_cfg,
            build_and_train,
            n_trials,
            output_dir=output_dir,
            metric_names=["bleu4", "bleu1", "val_loss"],
        )

    _write_tuning_comparison(output_dir, metric="bleu4")
    return results


def _write_tuning_comparison(output_dir: str, metric: str) -> None:
    """Produce the grid-vs-random comparison when both CSVs exist."""
    from src.tuning.compare import load_trials

    grid_path = Path(output_dir) / "grid_search_trials.csv"
    random_path = Path(output_dir) / "random_search_trials.csv"
    if grid_path.exists() and random_path.exists():
        grid_results = load_trials(str(grid_path))
        random_results = load_trials(str(random_path))
        compare_searchers(
            grid_results, random_results, output_dir=str(output_dir), metric=metric
        )
        print(f"Tuning comparison saved to {output_dir}/")


def cmd_train_colorization(args):
    """Train a colorization model (Task 2.1)."""
    from src.pipelines import colorization as pipeline

    cfg = load_config(args.config)
    _apply_overrides(cfg, args)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Config: {args.config}")
    print(f"Task: colorization | Device: {device}")
    pipeline.train(cfg, device=str(device), resume=bool(getattr(args, "resume", False)))


def cmd_evaluate_colorization(args):
    """Evaluate a colorization checkpoint (Task 2.1)."""
    from src.pipelines import colorization as pipeline

    cfg = load_config(args.config)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Config: {args.config}")
    print(f"Task: colorization | Split: {args.split} | Device: {device}")
    pipeline.evaluate(cfg, args.checkpoint, split=args.split, device=str(device))


def cmd_predict_colorization(args):
    """Colorize a single image (Task 2.1)."""
    from src.pipelines import colorization as pipeline

    cfg = load_config(args.config)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    pipeline.predict(
        cfg,
        args.checkpoint,
        args.image,
        output_path=args.output,
        device=str(device),
    )


def cmd_train_captioning(args):
    """Train the captioning model (Task 2.2)."""
    from src.pipelines import captioning as pipeline

    cfg = load_config(args.config)
    _apply_overrides(cfg, args)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Config: {args.config}")
    print(f"Task: captioning | Device: {device}")
    pipeline.train(cfg, device=str(device), resume=bool(getattr(args, "resume", False)))


def cmd_evaluate_captioning(args):
    """Evaluate a captioning checkpoint (Task 2.2)."""
    from src.pipelines import captioning as pipeline

    cfg = load_config(args.config)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Config: {args.config}")
    print(f"Task: captioning | Split: {args.split} | Device: {device}")
    pipeline.evaluate(cfg, args.checkpoint, split=args.split, device=str(device))


def cmd_predict_captioning(args):
    """Generate a caption for a single image (Task 2.2)."""
    from src.pipelines import captioning as pipeline

    cfg = load_config(args.config)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    pipeline.predict(cfg, args.checkpoint, args.image, device=str(device))


# ---------------------------------------------------------------------------
# Task registry (ADR-0021)
# ---------------------------------------------------------------------------

TASK_HANDLERS = {
    "classification": {
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "predict": cmd_predict,
        "tune": cmd_tune,
    },
    "colorization": {
        "train": cmd_train_colorization,
        "evaluate": cmd_evaluate_colorization,
        "predict": cmd_predict_colorization,
        "tune": cmd_tune_colorization,
    },
    "captioning": {
        "train": cmd_train_captioning,
        "evaluate": cmd_evaluate_captioning,
        "predict": cmd_predict_captioning,
        "tune": cmd_tune_captioning,
    },
}


def _apply_overrides(cfg: dict, args) -> None:
    """Apply optional CLI overrides (used for smoke runs)."""
    train_cfg = cfg.setdefault("train", {})
    data_cfg = cfg.setdefault("data", {})
    if getattr(args, "epochs", None):
        train_cfg["epochs"] = int(args.epochs)
        # Multi-phase runs inherit the override too; otherwise the phase's own
        # epoch count would win in _deep_merge and --epochs would do nothing.
        for phase in cfg.get("phases") or []:
            if isinstance(phase, dict):
                phase.setdefault("train", {})["epochs"] = int(args.epochs)
    if getattr(args, "subset", None):
        data_cfg["subset"] = int(args.subset)
    if getattr(args, "run_name", None):
        train_cfg["run_name"] = args.run_name
        cfg["run_name"] = args.run_name
        if "tracking" in cfg:
            cfg.setdefault("tracking", {})["run_name"] = args.run_name
        # A new run name means a new output directory, otherwise the run would
        # overwrite the checkpoints of the config's original run.
        train_cfg["output_dir"] = Path("outputs/checkpoints") / args.run_name


def main():
    parser = argparse.ArgumentParser(
        description="CUB-200 pipeline: classification, colorization and captioning"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tasks = ["classification", "colorization", "captioning"]

    def add_task_arg(sub):
        sub.add_argument(
            "--task",
            choices=tasks,
            default="classification",
            help="Which task to run (default: classification)",
        )

    def add_common(sub):
        sub.add_argument("--config", required=True, help="Path to YAML config")
        sub.add_argument("--device", default=None, help="Device override (cuda, cpu)")
        sub.add_argument("--epochs", type=int, default=None, help="Override the epoch count")
        sub.add_argument("--subset", type=int, default=None, help="Override the training subset size")
        sub.add_argument("--run-name", default=None, help="Override the run name")
        sub.add_argument(
            "--resume",
            action="store_true",
            help="Continue from <output_dir>/last.pt when it exists",
        )

    # Train
    p_train = subparsers.add_parser("train", help="Train a model")
    add_task_arg(p_train)
    add_common(p_train)
    p_train.set_defaults(func=cmd_train)

    # Evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate a trained model")
    add_task_arg(p_eval)
    add_common(p_eval)
    p_eval.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    p_eval.add_argument("--split", default="test", help="Which split to evaluate (val/test)")
    p_eval.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM grid")
    p_eval.set_defaults(func=cmd_evaluate)

    # Predict
    p_pred = subparsers.add_parser("predict", help="Predict on a single image")
    add_task_arg(p_pred)
    add_common(p_pred)
    p_pred.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    p_pred.add_argument("--image", required=True, help="Path to input image")
    p_pred.add_argument("--output", default=None, help="Where to write the result image")
    p_pred.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM overlay")
    p_pred.set_defaults(func=cmd_predict)

    # Tune
    p_tune = subparsers.add_parser("tune", help="Run hyperparameter tuning")
    add_task_arg(p_tune)
    add_common(p_tune)
    p_tune.set_defaults(func=cmd_tune)

    args = parser.parse_args()

    handlers = TASK_HANDLERS.get(args.task)
    if handlers is None:
        parser.error(f"Unknown task '{args.task}'. Choose from: {', '.join(tasks)}")
    handler = handlers.get(args.command)
    if handler is None:
        parser.error(f"Task '{args.task}' does not support '{args.command}'")

    try:
        handler(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except (FileNotFoundError, ValueError, KeyError) as error:
        # Readable errors instead of a traceback.
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as error:
        message = str(error)
        if "CUDA out of memory" in message:
            print(
                "Error: CUDA out of memory. Lower data.batch_size or "
                "data.image_size in the config, then retry.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Error: {message}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()