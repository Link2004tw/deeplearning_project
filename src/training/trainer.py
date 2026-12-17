"""Trainer: fit() -> history, saves best checkpoint."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.training.scheduler_utils import restore_scheduler_progress


class _LinearWarmupScheduler:
    """Linearly warm up each param group's lr from 0 to base_lr over N epochs.

    `step(epoch)` must be called *before* the epoch it applies to, so epoch 1
    runs at `base_lr / warmup_epochs` instead of the full base lr. Calling it
    after the epoch (the previous behaviour) meant the very first epoch trained
    at full LR, then dipped and jumped back up — the opposite of a warmup.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, base_lrs: List[float], warmup_epochs: int):
        self.optimizer = optimizer
        self.base_lrs = list(base_lrs)
        self.warmup_epochs = max(1, int(warmup_epochs))

    def step(self, epoch: int) -> None:
        factor = min(1.0, max(1, int(epoch)) / self.warmup_epochs)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor


# Normalization layers whose running statistics are updated while `.train()` is on.
_NORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


def _set_frozen_norms_eval(model: nn.Module, freeze_bn: bool = False) -> None:
    """Put normalization layers in eval mode when their weights don't train.

    BatchNorm updates its running mean/variance in train mode even when every
    parameter has `requires_grad=False`. With a small batch (4) that overwrites
    the pretrained statistics of a frozen backbone within a few steps, which is
    exactly what phase 1 of a staged fine-tune must not do. Norms with no
    trainable parameters therefore stay in eval mode; `freeze_bn=True` additionally
    freezes the statistics of *every* norm layer, including ones whose weights are
    still training. That combination is dangerous: with nothing renormalizing the
    activations, drift compounds through the network, gradients collapse, and
    Adam's scale-invariant steps keep updating the weights at full magnitude —
    driving the model into a permanent dead state where features are exactly 0
    and the loss pins at ln(num_classes). Only use `freeze_bn` when the backbone
    itself is frozen (the Trainer prints a warning for the risky case).
    """
    for module in model.modules():
        if not isinstance(module, _NORM_TYPES):
            continue
        has_trainable_params = any(p.requires_grad for p in module.parameters())
        if freeze_bn or not has_trainable_params:
            module.eval()


def _mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """Return mixed inputs, pairs of targets, and lambda."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def _cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """Return cutmixed inputs, pairs of targets, and lambda."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    batch_size, _, h, w = x.size()
    index = torch.randperm(batch_size, device=x.device)
    cut_ratio = (1.0 - lam) ** 0.5
    cut_h, cut_w = int(h * cut_ratio), int(w * cut_ratio)
    cx = torch.randint(w, (1,), device=x.device).item()
    cy = torch.randint(h, (1,), device=x.device).item()
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, w)
    y2 = min(cy + cut_h // 2, h)
    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index][:, :, y1:y2, x1:x2]
    lam = 1.0 - ((x2 - x1) * (y2 - y1) / (h * w))
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def _mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class Trainer:
    """Training loop with validation, scheduling, early stopping, and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Dict[str, Any],
        tracker: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        full_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = dict(cfg)
        self.tracker = tracker
        self.metadata = dict(metadata or {})
        # ``full_config`` is the entire run configuration (model + data +
        # train). Checkpoints use it when available so a configurable encoder
        # can be rebuilt exactly during evaluation. The train-only ``cfg``
        # remains the fallback for older callers and checkpoints.
        self.full_config = dict(full_config) if full_config is not None else None

        self.device = next(self.model.parameters()).device
        self.model.to(self.device)

        self.epochs = int(self.cfg.get("epochs", 10))
        self.run_name = str(self.cfg.get("run_name", "run"))
        self.output_dir = Path(
            self.cfg.get("output_dir", Path("outputs/checkpoints") / self.run_name)
        )

        es_cfg = self.cfg.get("early_stopping") or {}
        self.monitor = str(es_cfg.get("monitor", self.cfg.get("monitor", "val_acc")))
        self.monitor_mode = "min" if self.monitor in {"val_loss", "loss"} else "max"
        self.patience = int(es_cfg.get("patience", self.cfg.get("patience", 5)))
        self.min_delta = float(es_cfg.get("min_delta", 0.0))
        self.min_epochs = int(es_cfg.get("min_epochs", 0))

        label_smoothing = float(self.cfg.get("label_smoothing", 0.0))
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        self.discriminative_lr = bool(self.cfg.get("discriminative_lr", False))
        self.backbone_lr_mult = float(self.cfg.get("backbone_lr_mult", 0.1))

        self.warmup_epochs = int(self.cfg.get("warmup_epochs", 0))
        self.freeze_bn = bool(self.cfg.get("freeze_bn", False))
        if self.freeze_bn and any(
            isinstance(m, _NORM_TYPES) and any(p.requires_grad for p in m.parameters())
            for m in self.model.modules()
        ):
            print(
                "WARNING: freeze_bn=true while normalization weights are still "
                "trainable. This collapses the backbone within a few hundred steps "
                "(features decay to 0, loss pinned at ln(num_classes), accuracy "
                "stays at chance). Set freeze_bn=false unless the backbone is "
                "frozen and only the head is training."
            )
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self._warmup_scheduler = None
        if self.warmup_epochs > 0:
            base_lrs = [g["lr"] for g in self.optimizer.param_groups]
            self._warmup_scheduler = _LinearWarmupScheduler(
                self.optimizer, base_lrs, self.warmup_epochs
            )
            # Start from zero so no epoch trains at the full base lr before
            # the warmup has had a chance to ramp up.
            for group in self.optimizer.param_groups:
                group["lr"] = 0.0

        self.use_amp = bool(self.cfg.get("amp", False)) and self.device.type == "cuda"
        self.show_progress = bool(self.cfg.get("progress", True))
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True) if self.use_amp else None
        )

        self.grad_clip = float(self.cfg.get("grad_clip", 0.0))
        self.grad_accum_steps = int(self.cfg.get("gradient_accumulation_steps", 1))

        self.best_metric = -math.inf if self.monitor_mode == "max" else math.inf
        self.best_epoch = 0
        self.last_metrics: Dict[str, float] = {}
        self.history: Dict[str, List[float]] = {}

    def _build_optimizer(self) -> torch.optim.Optimizer:
        name = str(self.cfg.get("optimizer", "adam")).lower()
        lr = float(self.cfg.get("lr", 1e-3))
        weight_decay = float(self.cfg.get("weight_decay", 0.0))

        if self.discriminative_lr:
            backbone_params = []
            head_params = []
            for module_name, module in self.model.named_modules():
                for param_name, param in module.named_parameters(recurse=False):
                    if not param.requires_grad:
                        continue
                    full_name = f"{module_name}.{param_name}" if module_name else param_name
                    if full_name.startswith("encoder.backbone"):
                        backbone_params.append(param)
                    else:
                        head_params.append(param)

            param_groups = [
                {"params": head_params, "lr": lr, "weight_decay": weight_decay},
                {
                    "params": backbone_params,
                    "lr": lr * self.backbone_lr_mult,
                    "weight_decay": weight_decay,
                },
            ]
        else:
            param_groups = self.model.parameters()

        if name == "adam":
            return torch.optim.Adam(param_groups, lr=lr, weight_decay=weight_decay)
        if name == "adamw":
            return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
        if name == "sgd":
            return torch.optim.SGD(
                param_groups,
                lr=lr,
                weight_decay=weight_decay,
                momentum=float(self.cfg.get("momentum", 0.9)),
                nesterov=bool(self.cfg.get("nesterov", False)),
            )
        raise ValueError(f"Unknown optimizer: {name}")

    def _build_scheduler(self):
        name = str(self.cfg.get("scheduler", "none")).lower()
        if name in {"", "none", "null"}:
            return None
        if name == "cosine":
            # After a warmup the main scheduler only gets to step once per
            # post-warmup epoch, so shrink T_max accordingly — otherwise the
            # decay would never reach min_lr before training ends.
            default_t_max = max(1, self.epochs - self.warmup_epochs)
            t_max = max(1, int(self.cfg.get("t_max", default_t_max)))
            return CosineAnnealingLR(
                self.optimizer, T_max=t_max, eta_min=float(self.cfg.get("min_lr", 0.0))
            )
        if name == "step":
            return StepLR(
                self.optimizer,
                step_size=max(1, int(self.cfg.get("lr_step_size", 10))),
                gamma=float(self.cfg.get("lr_gamma", 0.1)),
            )
        if name == "plateau":
            return ReduceLROnPlateau(
                self.optimizer,
                mode=self.monitor_mode,
                factor=float(self.cfg.get("lr_factor", 0.1)),
                patience=int(self.cfg.get("lr_patience", 2)),
                min_lr=float(self.cfg.get("min_lr", 0.0)),
            )
        raise ValueError(f"Unknown scheduler: {name}")

    def _is_improvement(self, value: float) -> bool:
        if self.monitor_mode == "max":
            return value > self.best_metric + self.min_delta
        return value < self.best_metric - self.min_delta

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        # `train()` on the whole module re-enables BatchNorm statistics updates;
        # undo that for any norm layer whose weights are frozen (or all of them
        # when `freeze_bn` is set).
        _set_frozen_norms_eval(self.model, freeze_bn=self.freeze_bn)
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        mixup_alpha = float(self.cfg.get("mixup_alpha", 0.0))
        cutmix_alpha = float(self.cfg.get("cutmix_alpha", 0.0))

        progress = tqdm(
            self.train_loader,
            desc=f"Train {epoch:02d}",
            leave=False,
            disable=not self.show_progress,
        )

        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, (images, labels) in enumerate(progress):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True).long().reshape(-1)

            use_mixup = mixup_alpha > 0
            use_cutmix = cutmix_alpha > 0
            if use_mixup or use_cutmix:
                if use_cutmix:
                    images, y_a, y_b, lam = _cutmix_data(images, labels, cutmix_alpha)
                else:
                    images, y_a, y_b, lam = _mixup_data(images, labels, mixup_alpha)
            else:
                y_a = y_b = labels
                lam = 1.0

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(images)
                if lam == 1.0:
                    loss = self.criterion(logits, labels)
                else:
                    loss = _mixup_criterion(self.criterion, logits, y_a, y_b, lam)
                # Scale loss for gradient accumulation
                loss = loss / self.grad_accum_steps

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Step optimizer only after accumulating enough gradients
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                if self.scaler is not None:
                    if self.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            batch_size = labels.size(0)
            total_loss += loss.item() * self.grad_accum_steps * batch_size
            if lam == 1.0:
                total_correct += (logits.argmax(dim=1) == labels).sum().item()
            else:
                correct_a = (logits.argmax(dim=1) == y_a).sum().item()
                correct_b = (logits.argmax(dim=1) == y_b).sum().item()
                total_correct += lam * correct_a + (1 - lam) * correct_b
            total_samples += batch_size
            progress.set_postfix(
                loss=f"{total_loss / max(total_samples, 1):.4f}",
                acc=f"{total_correct / max(total_samples, 1):.4f}",
            )

        total_samples = max(total_samples, 1)

        # Flush any remaining accumulated gradients if batch count isn't
        # divisible by grad_accum_steps (so no updates are silently dropped).
        if (len(self.train_loader)) % self.grad_accum_steps != 0:
            if self.scaler is not None:
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        return {
            "loss": total_loss / total_samples,
            "acc": total_correct / total_samples,
        }

    def _validate_epoch(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_targets: List[torch.Tensor] = []
        all_preds: List[torch.Tensor] = []

        progress = tqdm(
            self.val_loader,
            desc="Val",
            leave=False,
            disable=not self.show_progress,
        )
        with torch.no_grad():
            for images, labels in progress:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True).long().reshape(-1)

                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (logits.argmax(dim=1) == labels).sum().item()
                total_samples += batch_size
                all_targets.append(labels.cpu())
                all_preds.append(logits.argmax(dim=1).cpu())
                progress.set_postfix(
                    loss=f"{total_loss / max(total_samples, 1):.4f}",
                    acc=f"{total_correct / max(total_samples, 1):.4f}",
                )

        total_samples = max(total_samples, 1)
        y_true = torch.cat(all_targets).numpy()
        y_pred = torch.cat(all_preds).numpy()
        macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )

        return {
            "loss": total_loss / total_samples,
            "acc": total_correct / total_samples,
            "f1": float(macro_f1),
            "precision": float(macro_prec),
            "recall": float(macro_rec),
            "weighted_precision": float(weighted_prec),
            "weighted_recall": float(weighted_rec),
            "weighted_f1": float(weighted_f1),
        }

    @staticmethod
    def _read_best_val_acc(path: Path) -> Optional[float]:
        """Read val_acc from an existing best.pt, or None if it doesn't exist."""
        if not path.exists():
            return None
        try:
            checkpoint = torch.load(path, map_location="cpu")
            return float(checkpoint.get("val_acc", float("-inf")))
        except Exception:
            return None

    def _save_checkpoint(self, epoch: int, val_acc: float, is_best: bool = False):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_metadata = dict(self.metadata)
        if self.history:
            checkpoint_metadata["history"] = self.history
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "epoch": epoch,
            "val_acc": val_acc,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "monitor": self.monitor,
            "config": self.full_config if self.full_config is not None else self.cfg,
            "metadata": checkpoint_metadata,
        }

        torch.save(payload, self.output_dir / "last.pt")

        best_path = self.output_dir / "best.pt"
        existing_best_acc = self._read_best_val_acc(best_path)

        # Only overwrite best.pt if the new model is strictly better than what
        # is already on disk. This guarantees a worse model can never replace
        # the best checkpoint, even if the in-memory logic is bypassed.
        if is_best and (existing_best_acc is None or val_acc > existing_best_acc):
            torch.save(payload, best_path)
            print(f"  saved best checkpoint (val_acc={val_acc:.4f}) -> {best_path}")
            if self.tracker is not None:
                self.tracker.log_artifact(str(best_path))
        elif is_best and existing_best_acc is not None and val_acc <= existing_best_acc:
            print(
                f"  skipped saving best.pt: current val_acc={val_acc:.4f} "
                f"is not better than existing best={existing_best_acc:.4f}"
            )

    @staticmethod
    def load_best_checkpoint(
        model: nn.Module, checkpoint_path: Path, device: Optional[torch.device] = None
    ) -> Dict[str, Any]:
        """Load a model from a best.pt checkpoint and return the checkpoint payload."""
        device = device or torch.device("cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return checkpoint

    def fit(self, resume_from: Optional[str] = None) -> Dict[str, List[float]]:
        """Train for ``epochs`` epochs; returns the history dict.

        Args:
            resume_from: optional path to a ``last.pt`` checkpoint. The model,
                optimizer and scheduler progress are restored and training
                continues with the next epoch instead of restarting.
        """
        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1": [],
            "val_precision": [],
            "val_recall": [],
            "val_weighted_precision": [],
            "val_weighted_recall": [],
            "val_weighted_f1": [],
            "lr": [],
        }
        self.history = history
        start_epoch = 1

        if resume_from:
            checkpoint_path = Path(resume_from)
            if checkpoint_path.exists():
                checkpoint = torch.load(
                    checkpoint_path, map_location=self.device, weights_only=False
                )
                self.model.load_state_dict(checkpoint["model_state_dict"])
                if checkpoint.get("optimizer_state_dict"):
                    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                if self.scheduler is not None and checkpoint.get("scheduler_state_dict"):
                    restore_scheduler_progress(
                        self.scheduler, checkpoint["scheduler_state_dict"]
                    )
                self.best_metric = checkpoint.get("best_metric", self.best_metric)
                self.best_epoch = checkpoint.get("best_epoch", 0)
                saved_history = (checkpoint.get("metadata") or {}).get("history")
                if saved_history:
                    for key, values in saved_history.items():
                        if key in history:
                            history[key] = list(values)
                start_epoch = int(checkpoint.get("epoch", 0)) + 1
                print(
                    f"Resumed from {checkpoint_path} - continuing at epoch "
                    f"{start_epoch}/{self.epochs} (best {self.monitor}="
                    f"{self.best_metric:.4f} @ epoch {self.best_epoch})"
                )
            else:
                print(f"Resume checkpoint not found ({checkpoint_path}), starting fresh.")

        epochs_without_improvement = 0

        print(
            f"Training {self.run_name} on {self.device} for {self.epochs} epoch(s) | "
            f"AMP={self.use_amp} | output={self.output_dir}"
        )

        for epoch in range(start_epoch, self.epochs + 1):
            # Warmup runs *before* the epoch so epoch 1 never trains at full LR.
            in_warmup = self._warmup_scheduler is not None and epoch <= self.warmup_epochs
            if in_warmup:
                self._warmup_scheduler.step(epoch)
            learning_rate = float(self.optimizer.param_groups[0]["lr"])

            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate_epoch()

            monitor_value = (
                val_metrics["loss"]
                if self.monitor_mode == "min"
                else val_metrics["acc"]
            )

            if not in_warmup:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(monitor_value)
                elif self.scheduler is not None:
                    self.scheduler.step()

            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["acc"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["acc"])
            history["val_f1"].append(val_metrics["f1"])
            history["val_precision"].append(val_metrics["precision"])
            history["val_recall"].append(val_metrics["recall"])
            history["val_weighted_precision"].append(val_metrics["weighted_precision"])
            history["val_weighted_recall"].append(val_metrics["weighted_recall"])
            history["val_weighted_f1"].append(val_metrics["weighted_f1"])
            history["lr"].append(learning_rate)

            improved = self._is_improvement(monitor_value)
            if improved:
                self.best_metric = monitor_value
                self.best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            self.last_metrics = {
                "epoch": float(epoch),
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["acc"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["acc"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_weighted_precision": val_metrics["weighted_precision"],
                "val_weighted_recall": val_metrics["weighted_recall"],
                "val_weighted_f1": val_metrics["weighted_f1"],
                "lr": learning_rate,
            }

            self._save_checkpoint(epoch, val_metrics["acc"], is_best=improved)

            if self.tracker is not None:
                self.tracker.log_metrics(self.last_metrics, step=epoch)

            print(
                f"Epoch {epoch:03d}/{self.epochs} | "
                f"train loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.4f} | "
                f"val loss {val_metrics['loss']:.4f} acc {val_metrics['acc']:.4f} "
                f"f1 {val_metrics['f1']:.4f} | lr {learning_rate:.2e}"
            )

            if (
                self.patience > 0
                and epoch >= self.min_epochs
                and epochs_without_improvement >= self.patience
            ):
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best {self.monitor}={self.best_metric:.4f} at epoch {self.best_epoch})"
                )
                break

        return history
