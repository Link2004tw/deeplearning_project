"""CaptionTrainer: standalone training loop for captioning (ADR-0012, ADR-0025).

Like the colorization trainer this does not touch the M1 ``Trainer``; it
copies only the machinery captioning needs.

Two different metrics play two different roles (ADR-0025):

* the **early stopping** watches the validation cross-entropy - it is smooth
  and a reliable overfitting signal;
* the **checkpoint that is kept** (``best.pt``) follows the metric we report,
  the validation BLEU-4 (``train.select_metric``). The two disagree by up to
  0.12 BLEU-4 within one run, and a checkpoint selected by the cross-entropy
  can score *below* the trivial "most frequent caption" baseline.

BLEU-1..4, ROUGE-L and the length statistics are computed on the validation
set every epoch (generation is cheap because the image embeddings are cached).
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

from src.data.captions import EOS, EOS_IDX, PAD, PAD_IDX, SOS
from src.evaluation.captioning import corpus_bleu_scores, rouge_l_multi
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


class CaptionTrainer:
    """Training loop with validation, scheduling, early stopping, checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Dict[str, Any],
        tracker: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        vocab=None,
        image_loader: Optional[DataLoader] = None,
        references_per_image: Optional[List[List[str]]] = None,
        full_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = dict(cfg)
        # The *full* config (model, data, generation) is stored in the
        # checkpoint: it is the authoritative description of the model, and a
        # tuning trial can change the architecture (the decoder width).
        self.full_config = dict(full_config) if full_config else None
        self.tracker = tracker
        self.metadata = dict(metadata or {})
        self.vocab = vocab
        self.image_loader = image_loader
        self.references_per_image = references_per_image

        self.device = next(self.model.parameters()).device
        self.model.to(self.device)

        self.epochs = int(self.cfg.get("epochs", 10))
        self.run_name = str(self.cfg.get("run_name", "caption_run"))
        self.output_dir = Path(
            self.cfg.get("output_dir", Path("outputs/checkpoints") / self.run_name)
        )

        es_cfg = self.cfg.get("early_stopping") or {}
        self.monitor = str(es_cfg.get("monitor", "val_loss"))
        mode = str(es_cfg.get("mode", "min"))
        self.monitor_mode = "min" if mode == "min" else "max"
        self.patience = int(es_cfg.get("patience", self.cfg.get("patience", 5)))
        self.min_delta = float(es_cfg.get("min_delta", 0.0))
        self.min_epochs = int(es_cfg.get("min_epochs", 0))

        self.pad_idx = int(self.cfg.get("pad_idx", PAD_IDX))
        # Label smoothing is **off by default**: the round-1 runs stay
        # bit-for-bit reproducible (ADR-0027). The improvement round switches
        # it on with ``train.label_smoothing``.
        self.label_smoothing = float(self.cfg.get("label_smoothing", 0.0))
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=self.pad_idx, label_smoothing=self.label_smoothing
        )

        self.warmup_epochs = int(self.cfg.get("warmup_epochs", 0))
        self.use_amp = bool(self.cfg.get("amp", False)) and self.device.type == "cuda"
        self.show_progress = bool(self.cfg.get("progress", True))
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True) if self.use_amp else None
        )

        self.grad_clip = float(self.cfg.get("grad_clip", 0.0))
        self.grad_accum_steps = int(self.cfg.get("gradient_accumulation_steps", 1))
        self.artifact_every = int(self.cfg.get("artifact_every", 0))
        self.max_len = int(self.cfg.get("max_len", 30))
        # Decoding: greedy (beam_size = 1) or beam search (ADR-0026).
        self.beam_size = int(self.cfg.get("beam_size", 1))
        self.length_norm_alpha = float(self.cfg.get("length_norm_alpha", 1.0))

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

        # The checkpoint that is kept as ``best.pt`` can be selected by a
        # different metric than the one that stops the training (ADR-0025):
        # the early stopping watches the (smooth) cross-entropy, while the
        # checkpoint that gets reported should be the best one of the metric
        # we report (BLEU-4).
        select_cfg = self.cfg.get("select_metric") or {}
        if isinstance(select_cfg, str):
            select_cfg = {"name": select_cfg}
        self.select_name = str(select_cfg.get("name", self.monitor))
        self.select_mode = str(select_cfg.get("mode", self.monitor_mode))
        self.select_metric_value = (
            -math.inf if self.select_mode == "max" else math.inf
        )
        self.select_best_epoch = 0
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "bleu1": [],
            "bleu4": [],
            "rouge_l": [],
            "lr": [],
        }

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def _build_optimizer(self) -> torch.optim.Optimizer:
        name = str(self.cfg.get("optimizer", "adamw")).lower()
        lr = float(self.cfg.get("lr", 1e-3))
        weight_decay = float(self.cfg.get("weight_decay", 0.0))
        params = [p for p in self.model.decoder.parameters() if p.requires_grad]

        if name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        if name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        if name == "sgd":
            return torch.optim.SGD(
                params,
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
    # Batches
    # ------------------------------------------------------------------

    def _prepare_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Teacher forcing inputs/labels: ``[sos] + tokens`` -> next token."""
        from src.data.captions import EOS_IDX, SOS_IDX

        sos_idx = self.vocab.stoi[SOS] if self.vocab else SOS_IDX
        eos_idx = self.vocab.stoi[EOS] if self.vocab else EOS_IDX
        sos = torch.full(
            (token_ids.shape[0], 1),
            sos_idx,
            dtype=torch.long,
            device=token_ids.device,
        )
        eos = torch.full(
            (token_ids.shape[0], 1),
            eos_idx,
            dtype=torch.long,
            device=token_ids.device,
        )
        inputs = torch.cat([sos, token_ids], dim=1)
        labels = torch.cat([token_ids, eos], dim=1)
        return inputs, labels

    # ------------------------------------------------------------------
    # Epochs
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        self.model.decoder.train()
        # The visual encoder is frozen (ADR-0015): it must stay in eval mode so
        # its BatchNorm statistics never drift. It is not run during training
        # (the embeddings are cached), but `model.train()` would still flip it.
        if hasattr(self.model, "encoder"):
            self.model.encoder.eval()
        total_loss = 0.0
        total_tokens = 0

        progress = tqdm(
            self.train_loader,
            desc=f"Train {epoch:02d}",
            leave=False,
            disable=not self.show_progress,
        )
        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, (embeddings, token_ids) in enumerate(progress):
            embeddings = embeddings.to(self.device, non_blocking=True).float()
            token_ids = token_ids.to(self.device, non_blocking=True).long()
            inputs, labels = self._prepare_tokens(token_ids)

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(embeddings, inputs)
                loss = self.criterion(
                    logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
                )
                loss = loss / self.grad_accum_steps

            loss_value = float(loss.detach().item()) * self.grad_accum_steps
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    if self.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.decoder.parameters(), self.grad_clip
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
            else:
                loss.backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.decoder.parameters(), self.grad_clip
                        )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss_value * token_ids.numel()
            total_tokens += token_ids.numel()
            progress.set_postfix(loss=f"{total_loss/max(total_tokens,1):.4f}")

        if self.grad_accum_steps > 1 and total_tokens > 0:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        total_tokens = max(total_tokens, 1)
        return {"loss": total_loss / total_tokens}

    @torch.no_grad()
    def _validate_epoch(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        progress = tqdm(
            self.val_loader,
            desc="Val  ",
            leave=False,
            disable=not self.show_progress,
        )
        for embeddings, token_ids in progress:
            embeddings = embeddings.to(self.device, non_blocking=True).float()
            token_ids = token_ids.to(self.device, non_blocking=True).long()
            inputs, labels = self._prepare_tokens(token_ids)

            logits = self.model(embeddings, inputs).float()
            loss = self.criterion(
                logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
            )
            total_loss += float(loss.item()) * token_ids.numel()
            total_tokens += token_ids.numel()

        total_tokens = max(total_tokens, 1)
        metrics = {"loss": total_loss / total_tokens}

        # Generation metrics on the validation set (one caption per image).
        if self.image_loader is not None and self.references_per_image is not None:
            metrics.update(self._generation_metrics())
        return metrics

    @torch.no_grad()
    def _generation_metrics(self) -> Dict[str, float]:
        from src.evaluation.captioning import _decode_ids

        self.model.eval()
        generated: List[str] = []
        for embeddings, _ in self.image_loader:
            embeddings = embeddings.to(self.device, non_blocking=True).float()
            token_ids = self.model.generate(
                embeddings,
                max_len=self.max_len,
                beam_size=self.beam_size,
                length_norm_alpha=self.length_norm_alpha,
            )
            for row in token_ids.cpu().tolist():
                generated.append(_decode_ids(row, self.vocab))

        references = [list(refs) for refs in self.references_per_image]
        scores = corpus_bleu_scores(references, generated)
        rouge_scores = [
            rouge_l_multi(refs, hypothesis)
            for refs, hypothesis in zip(references, generated)
        ]
        scores["rouge_l"] = (
            float(sum(rouge_scores) / len(rouge_scores)) if rouge_scores else 0.0
        )
        return scores

    # ------------------------------------------------------------------
    # Checkpoints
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
            "select_metric": self.select_name,
            "select_metric_value": self.select_metric_value,
            "select_best_epoch": self.select_best_epoch,
            "config": self.full_config or self.cfg,
            "metadata": {
                **self.metadata,
                "vocab": self.vocab.itos if self.vocab is not None else None,
                "bleu1": val_metrics.get("bleu1"),
                "bleu4": val_metrics.get("bleu4"),
                "rouge_l": val_metrics.get("rouge_l"),
                "mean_generated_length": val_metrics.get("mean_generated_length"),
                "brevity_penalty": val_metrics.get("brevity_penalty"),
                "history": self.history,
            },
        }

    def _save_checkpoint(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def _log_caption_samples(self, epoch: int) -> Optional[Path]:
        if self.artifact_every <= 0 or epoch % self.artifact_every != 0:
            return None
        if self.image_loader is None or self.references_per_image is None:
            return None

        from src.evaluation.captioning import _decode_ids
        from src.visualization.captioning import plot_caption_samples

        self.model.eval()
        samples = []
        for embeddings, positions in self.image_loader:
            embeddings = embeddings[:4].to(self.device).float()
            token_ids = self.model.generate(
                embeddings,
                max_len=self.max_len,
                beam_size=self.beam_size,
                length_norm_alpha=self.length_norm_alpha,
            )
            for row, position in zip(token_ids.cpu().tolist(), positions[:4].tolist()):
                samples.append(
                    {
                        "generated": _decode_ids(row, self.vocab),
                        "references": list(self.references_per_image[position]),
                    }
                )
            break

        figures_dir = Path(self.cfg.get("figures_dir", "outputs/figures"))
        path = figures_dir / f"{self.run_name}_epoch{epoch:03d}.png"
        plot_caption_samples(samples, save_path=str(path), title=f"{self.run_name} - epoch {epoch}")
        if self.tracker:
            self.tracker.log_artifact(str(path))
        return path

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, resume_from: Optional[str] = None) -> Dict[str, List[float]]:
        """Train for ``epochs`` epochs; returns the history dict.

        Args:
            resume_from: optional path to a ``last.pt`` checkpoint; training
                continues with the next epoch instead of restarting.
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
                self.select_metric_value = checkpoint.get(
                    "select_metric_value", self.select_metric_value
                )
                self.select_best_epoch = checkpoint.get("select_best_epoch", 0)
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
            # Warmup runs *before* the epoch it applies to (mirrors M1).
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
            self.history["bleu1"].append(val_metrics.get("bleu1", float("nan")))
            self.history["bleu4"].append(val_metrics.get("bleu4", float("nan")))
            self.history["rouge_l"].append(val_metrics.get("rouge_l", float("nan")))
            self.history["lr"].append(learning_rate)

            monitor_value = val_metrics.get(self.monitor, val_metrics["loss"])
            previous_best = self.best_metric
            if self._is_improvement(monitor_value):
                self.best_metric = monitor_value
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

            # "best.pt" follows the *selection* metric, which may differ from
            # the early-stopping monitor (ADR-0025). When the selection metric
            # is not available (no image loader -> no BLEU), the monitor is
            # used instead.
            select_value = val_metrics.get(self.select_name)
            select_fallback = select_value is None or (
                isinstance(select_value, float) and math.isnan(select_value)
            )
            if select_fallback:
                select_value = monitor_value
                select_mode = self.monitor_mode
                reference = previous_best
            else:
                select_mode = self.select_mode
                reference = self.select_metric_value
            if select_mode == "max":
                select_improved = select_value > reference
            else:
                select_improved = select_value < reference
            if select_improved:
                self.select_metric_value = select_value
                self.select_best_epoch = epoch
                self._save_checkpoint(
                    self.output_dir / "best.pt",
                    self._checkpoint_payload(epoch, val_metrics),
                )

            self._save_checkpoint(
                self.output_dir / "last.pt",
                self._checkpoint_payload(epoch, val_metrics),
            )

            if self.tracker:
                self.tracker.log_metrics(
                    {
                        "train_loss": train_metrics["loss"],
                        "val_loss": val_metrics["loss"],
                        "bleu1": val_metrics.get("bleu1", 0.0),
                        "bleu4": val_metrics.get("bleu4", 0.0),
                        "rouge_l": val_metrics.get("rouge_l", 0.0),
                        "lr": learning_rate,
                    },
                    step=epoch,
                )

            self._log_caption_samples(epoch)

            memory = ""
            if self.device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                memory = f" | peak gpu {peak_gb:.2f} GB"
            print(
                f"Epoch {epoch:03d}/{self.epochs} | train loss {train_metrics['loss']:.4f} "
                f"| val loss {val_metrics['loss']:.4f} "
                f"| bleu1 {val_metrics.get('bleu1', float('nan')):.4f} "
                f"| bleu4 {val_metrics.get('bleu4', float('nan')):.4f} "
                f"| rouge-l {val_metrics.get('rouge_l', float('nan')):.4f} "
                f"| lr {learning_rate:.2e}{memory}"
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
