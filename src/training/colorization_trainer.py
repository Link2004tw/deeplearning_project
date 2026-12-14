"""ColorizationTrainer: standalone training loop for colorization (ADR-0012).

Deliberately does **not** reuse or edit the M1 ``Trainer`` (which is
classification-hardcoded: ``CrossEntropyLoss``, accuracy/F1). It copies the
machinery colorization needs - discriminative learning rates, warmup + cosine
schedule, AMP, gradient accumulation, early stopping, checkpointing and
tracking - and swaps in the colorization loss and metrics.

Loss: class-rebalanced L1 on scaled ``ab`` (ADR-0013).
Checkpoint selection: max validation PSNR (ADR-0014).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.colorization import rebalanced_l1_loss, scaled_ab_to_rgb
from src.evaluation.colorization import l1_ab, psnr, ssim
from src.training.norm_utils import set_frozen_norms_eval
from src.training.scheduler_utils import restore_scheduler_progress


class _LinearWarmupScheduler:
    """Linearly warm up each param group's lr from 0 to base_lr."""

    def __init__(self, optimizer: torch.optim.Optimizer, base_lrs: List[float], warmup_epochs: int):
        self.optimizer = optimizer
        self.base_lrs = list(base_lrs)
        self.warmup_epochs = max(1, int(warmup_epochs))
        self.last_epoch = -1

    def step(self, epoch: int) -> None:
        self.last_epoch = epoch
        factor = min(1.0, max(1, int(epoch)) / float(self.warmup_epochs))
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor

    def get_last_lr(self) -> List[float]:
        return [group["lr"] for group in self.optimizer.param_groups]


class ColorizationTrainer:
    """Training loop with validation, scheduling, early stopping, checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Dict[str, Any],
        tracker: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ab_weights: Optional[torch.Tensor] = None,
        rebalance_bins: int = 10,
        sample_batch: Optional[tuple] = None,
        full_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = dict(cfg)
        # The *full* config (model, data) is stored in the checkpoint: it is
        # the authoritative description of the model.
        self.full_config = dict(full_config) if full_config else None
        self.tracker = tracker
        self.metadata = dict(metadata or {})
        self.ab_weights = ab_weights
        self.rebalance_bins = int(rebalance_bins)
        self.sample_batch = sample_batch

        self.device = next(self.model.parameters()).device
        self.model.to(self.device)

        self.epochs = int(self.cfg.get("epochs", 10))
        self.run_name = str(self.cfg.get("run_name", "colorize_run"))
        self.output_dir = Path(
            self.cfg.get("output_dir", Path("outputs/checkpoints") / self.run_name)
        )

        es_cfg = self.cfg.get("early_stopping") or {}
        self.monitor = str(es_cfg.get("monitor", "psnr"))
        mode = str(es_cfg.get("mode", "max" if self.monitor == "psnr" else "min"))
        self.monitor_mode = "min" if mode == "min" else "max"
        self.patience = int(es_cfg.get("patience", self.cfg.get("patience", 5)))
        self.min_delta = float(es_cfg.get("min_delta", 0.0))
        self.min_epochs = int(es_cfg.get("min_epochs", 0))

        self.discriminative_lr = bool(self.cfg.get("discriminative_lr", True))
        self.backbone_lr_mult = float(self.cfg.get("backbone_lr_mult", 0.1))

        self.warmup_epochs = int(self.cfg.get("warmup_epochs", 0))
        self.use_amp = bool(self.cfg.get("amp", False)) and self.device.type == "cuda"
        self.show_progress = bool(self.cfg.get("progress", True))
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True) if self.use_amp else None
        )

        self.grad_clip = float(self.cfg.get("grad_clip", 0.0))
        self.grad_accum_steps = int(self.cfg.get("gradient_accumulation_steps", 1))
        self.artifact_every = int(self.cfg.get("artifact_every", 0))
        self.compute_ssim = bool(self.cfg.get("compute_ssim", True))
        # Frozen norms keep their pretrained statistics (see norm_utils.py).
        # `freeze_bn: true` additionally freezes the statistics of every norm
        # layer - only safe when the backbone itself is frozen.
        self.freeze_bn = bool(self.cfg.get("freeze_bn", False))

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self._warmup_scheduler = None
        if self.warmup_epochs > 0:
            base_lrs = [group["lr"] for group in self.optimizer.param_groups]
            self._warmup_scheduler = _LinearWarmupScheduler(
                self.optimizer, base_lrs, self.warmup_epochs
            )
            for group in self.optimizer.param_groups:
                group["lr"] = 0.0

        self.best_metric = -math.inf if self.monitor_mode == "max" else math.inf
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "psnr": [],
            "ssim": [],
            "l1_ab": [],
            "lr": [],
        }

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def _build_optimizer(self) -> torch.optim.Optimizer:
        name = str(self.cfg.get("optimizer", "adamw")).lower()
        lr = float(self.cfg.get("lr", 1e-3))
        weight_decay = float(self.cfg.get("weight_decay", 0.0))

        if self.discriminative_lr:
            backbone_params = []
            decoder_params = []
            for module_name, module in self.model.named_modules():
                for param_name, param in module.named_parameters(recurse=False):
                    if not param.requires_grad:
                        continue
                    full_name = f"{module_name}.{param_name}" if module_name else param_name
                    if full_name.startswith("encoder"):
                        backbone_params.append(param)
                    else:
                        decoder_params.append(param)
            param_groups = [
                {"params": decoder_params, "lr": lr, "weight_decay": weight_decay},
                {
                    "params": backbone_params,
                    "lr": lr * self.backbone_lr_mult,
                    "weight_decay": weight_decay,
                },
            ]
        else:
            param_groups = list(self.model.parameters())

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
        name = str(self.cfg.get("scheduler", "cosine")).lower()
        if name in {"", "none", "null"}:
            return None
        if name == "cosine":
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

    # ------------------------------------------------------------------
    # Epochs
    # ------------------------------------------------------------------

    def _criterion(self, pred_ab: torch.Tensor, target_ab: torch.Tensor) -> torch.Tensor:
        if self.ab_weights is not None:
            return rebalanced_l1_loss(
                pred_ab, target_ab, self.ab_weights, bins=self.rebalance_bins
            )
        return (pred_ab - target_ab).abs().mean()

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        # Frozen norms keep their pretrained statistics: our encoder consumes a
        # single lightness channel, so letting a frozen backbone's BatchNorm
        # adapt to that distribution destroys the pretrained features (measured:
        # PSNR 19.54 -> 11.27 dB over one epoch, see src/training/norm_utils.py).
        set_frozen_norms_eval(self.model, freeze_bn=self.freeze_bn)

        total_loss = 0.0
        total_samples = 0

        progress = tqdm(
            self.train_loader,
            desc=f"Train {epoch:02d}",
            leave=False,
            disable=not self.show_progress,
        )
        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, (lightness, ab) in enumerate(progress):
            lightness = lightness.to(self.device, non_blocking=True)
            ab = ab.to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                pred_ab = self.model(lightness)
                loss = self._criterion(pred_ab, ab)
                # Scale for gradient accumulation (same convention as M1).
                loss = loss / self.grad_accum_steps

            loss_value = float(loss.detach().item()) * self.grad_accum_steps
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    if self.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
            else:
                loss.backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip
                        )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

            batch_size = lightness.shape[0]
            total_loss += loss_value * batch_size
            total_samples += batch_size
            progress.set_postfix(loss=f"{total_loss/max(total_samples,1):.4f}")

        # Flush a partial accumulation window so no accumulated gradient is
        # silently dropped (mirrors the M1 trainer).
        if self.grad_accum_steps > 1 and total_samples > 0:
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

        total_samples = max(total_samples, 1)
        return {"loss": total_loss / total_samples}

    @torch.no_grad()
    def _validate_epoch(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        psnr_sum = 0.0
        ssim_sum = 0.0
        l1_sum = 0.0

        progress = tqdm(
            self.val_loader,
            desc="Val  ",
            leave=False,
            disable=not self.show_progress,
        )
        for lightness, ab in progress:
            lightness = lightness.to(self.device, non_blocking=True)
            ab = ab.to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                pred_ab = self.model(lightness)

            pred_ab = pred_ab.float()
            rgb_pred = scaled_ab_to_rgb(lightness, pred_ab)
            rgb_gt = scaled_ab_to_rgb(lightness, ab)

            batch_size = lightness.shape[0]
            total_loss += float((pred_ab - ab).abs().mean().item()) * batch_size
            l1_sum += l1_ab(pred_ab, ab) * batch_size
            psnr_sum += psnr(rgb_pred, rgb_gt) * batch_size
            if self.compute_ssim:
                ssim_sum += ssim(rgb_pred, rgb_gt) * batch_size
            total_samples += batch_size

        total_samples = max(total_samples, 1)
        return {
            "loss": total_loss / total_samples,
            "psnr": psnr_sum / total_samples,
            "ssim": (ssim_sum / total_samples) if self.compute_ssim else float("nan"),
            "l1_ab": l1_sum / total_samples,
        }

    # ------------------------------------------------------------------
    # Checkpoints / artifacts
    # ------------------------------------------------------------------

    def _checkpoint_payload(self, epoch: int, val_metrics: Dict[str, float]) -> Dict[str, Any]:
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "epoch": epoch,
            "val_loss": val_metrics.get("loss"),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "monitor": self.monitor,
            "config": self.full_config or self.cfg,
            "metadata": {
                **self.metadata,
                "ab_weights": (
                    self.ab_weights.cpu() if self.ab_weights is not None else None
                ),
                "rebalance_bins": self.rebalance_bins,
                "psnr": val_metrics.get("psnr"),
                "ssim": val_metrics.get("ssim"),
                "l1_ab": val_metrics.get("l1_ab"),
                "history": self.history,
            },
        }

    def _save_checkpoint(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def _log_sample_grid(self, epoch: int) -> Optional[Path]:
        if self.artifact_every <= 0 or epoch % self.artifact_every != 0:
            return None
        if self.sample_batch is None:
            return None
        from src.visualization.colorization import plot_colorization_grid

        lightness, ab_gt = self.sample_batch
        lightness = lightness[:8].to(self.device)
        ab_gt = ab_gt[:8].to(self.device)
        self.model.eval()
        with torch.no_grad():
            ab_pred = self.model(lightness).float()

        figures_dir = Path(self.cfg.get("figures_dir", "outputs/figures"))
        path = figures_dir / f"{self.run_name}_epoch{epoch:03d}.png"
        plot_colorization_grid(
            lightness.cpu(),
            ab_pred.cpu(),
            ab_gt.cpu(),
            n=lightness.shape[0],
            save_path=str(path),
            title=f"{self.run_name} - epoch {epoch}",
        )
        if self.tracker:
            self.tracker.log_artifact(str(path))
        return path

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, resume_from: Optional[str] = None) -> Dict[str, List[float]]:
        """Train for ``epochs`` epochs; returns the history dict.

        Args:
            resume_from: optional path to a ``last.pt`` checkpoint. The model,
                optimizer and scheduler state are restored and training
                continues with the next epoch. This keeps a long run alive
                across interruptions instead of restarting from scratch.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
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
                    # Only the progress is restored: the shape of the schedule
                    # (T_max, eta_min, ...) stays under the control of this
                    # run's config (see src/training/scheduler_utils.py).
                    restore_scheduler_progress(
                        self.scheduler, checkpoint["scheduler_state_dict"]
                    )
                self.best_metric = checkpoint.get("best_metric", self.best_metric)
                self.best_epoch = checkpoint.get("best_epoch", 0)
                saved_history = (checkpoint.get("metadata") or {}).get("history")
                if saved_history:
                    for key, values in saved_history.items():
                        if key in self.history:
                            self.history[key] = list(values)
                start_epoch = int(checkpoint.get("epoch", 0)) + 1
                print(
                    f"Resumed from {checkpoint_path} - continuing at epoch "
                    f"{start_epoch}/{self.epochs} (best {self.monitor}="
                    f"{self.best_metric:.4f} @ epoch {self.best_epoch})"
                )
            else:
                print(f"Resume checkpoint not found ({checkpoint_path}), starting fresh.")

        for epoch in range(start_epoch, self.epochs + 1):
            # Warmup runs *before* the epoch it applies to, so epoch 1 trains
            # at base_lr / warmup_epochs instead of at zero (mirrors M1).
            in_warmup = (
                self._warmup_scheduler is not None and epoch <= self.warmup_epochs
            )
            if in_warmup:
                self._warmup_scheduler.step(epoch)
            learning_rate = float(self.optimizer.param_groups[0]["lr"])

            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate_epoch()

            if not in_warmup:
                if self.scheduler is not None:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        self.scheduler.step(
                            val_metrics.get(self.monitor, val_metrics["loss"])
                        )
                    else:
                        self.scheduler.step()
                learning_rate = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["psnr"].append(val_metrics["psnr"])
            self.history["ssim"].append(val_metrics["ssim"])
            self.history["l1_ab"].append(val_metrics["l1_ab"])
            self.history["lr"].append(learning_rate)

            monitor_value = val_metrics.get(self.monitor, val_metrics["loss"])
            improved = self._is_improvement(monitor_value)
            if improved:
                self.best_metric = monitor_value
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                self._save_checkpoint(
                    self.output_dir / "best.pt",
                    self._checkpoint_payload(epoch, val_metrics),
                )
            else:
                self.epochs_without_improvement += 1

            self._save_checkpoint(
                self.output_dir / "last.pt",
                self._checkpoint_payload(epoch, val_metrics),
            )

            if self.tracker:
                self.tracker.log_metrics(
                    {
                        "train_loss": train_metrics["loss"],
                        "val_loss": val_metrics["loss"],
                        "psnr": val_metrics["psnr"],
                        "ssim": val_metrics["ssim"],
                        "l1_ab": val_metrics["l1_ab"],
                        "lr": learning_rate,
                    },
                    step=epoch,
                )

            self._log_sample_grid(epoch)

            memory = ""
            if self.device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                memory = f" | peak gpu {peak_gb:.2f} GB"
            print(
                f"Epoch {epoch:03d}/{self.epochs} | train loss {train_metrics['loss']:.4f} "
                f"| val loss {val_metrics['loss']:.4f} | psnr {val_metrics['psnr']:.2f} "
                f"| ssim {val_metrics['ssim']:.4f} | lr {learning_rate:.2e}{memory}"
            )

            if (
                epoch >= self.min_epochs
                and self.epochs_without_improvement >= self.patience
            ):
                print(
                    f"Early stopping at epoch {epoch}: no improvement in "
                    f"{self.monitor} for {self.patience} epochs."
                )
                break

        return self.history
