# Milestone 2 Plan: Colorization (Person B → Colorization owner)

Course: CSE 485 / 488 Deep Learning, _From Pixels to Language_
Owner: **You** (colorization) | Reviewer: pick one teammate per task
Reuses: Milestone 1 encoder, data module, Trainer pattern, Tracker (MLflow), CLI, registry

---

## 1. Goal

By the phase-2 deadline we have a clean, modular, reproducible colorization pipeline that:

1. Loads CUB-200-2011 images, converts RGB → Lab, and produces train/val/test loaders yielding `(L, ab)` pairs.
2. Trains a U-Net-style encoder–decoder colorization model **from scratch** (scratch CNN backbone) and with a **pretrained** encoder backbone (e.g. ResNet18).
3. Uses a reconstruction loss (L1 on `ab`, optionally + perceptual) and evaluates with PSNR / SSIM / L1.
4. Tracks every run via MLflow and saves best checkpoints to `outputs/checkpoints/<run_name>/best.pt`.
5. Exposes `train`, `evaluate`, and `predict` for colorization through the CLI.

Colorization reuses the M1 encoder and data module, so interface quality matters more than speed.

---

## 2. Ownership

| Person | Area | Tasks |
|---|---|---|
| You | Colorization | Data (Lab pipeline), U-Net model + decoder, trainer, loss/metrics, visualization, CLI, tracking |

Everyone reviews at least one other person's PR (discussion grades each of us on the whole project).

---

## 3. Shared contracts (freeze these FIRST)

Freeze in a short PR on day 1. Changing them later breaks integration.

### Data (`src/data/colorization.py`)

```python
build_colorization_dataloaders(cfg) -> (train_loader, val_loader, test_loader, meta)
```

- Each batch for colorization: `(L: FloatTensor[B,1,H,W], ab: FloatTensor[B,2,H,W])`
- `L` is the lightness channel in [0, 1] (or normalized to model input range); `ab` are the two color channels.
- `meta` contains at least `image_size: int` and `num_classes`/`class_names` for CLI compatibility (can reuse M1 meta shape where sensible).
- Color-space conversion lives in one place (`rgb_to_lab`, `lab_to_rgb`, `ab` un-normalization) so train and predict use identical preprocessing.

### Models (`src/models/colorization.py`, `src/models/unet_decoder.py`)

```python
class ColorizationModel(nn.Module):
    def forward(self, L: FloatTensor[B,1,H,W]) -> FloatTensor[B,2,H,W]  # predicted ab

build_colorization_model(encoder_name: str, decoder: str = "unet", **kwargs) -> ColorizationModel
```

- Backbone = an M1 `BaseEncoder` (`scratch_cnn`, `resnet18`, `resnet50`, `efficientnet_b0`) via `build_encoder`.
- Decoder = U-Net style upsampling path with skip connections producing 2-channel `ab` output, upsampled back to input resolution.

**Encoder feature-map decision (freeze this):**
- **Option A (recommended):** add backward-compatible `feature_maps(x) -> list[Tensor]` to `BaseEncoder` (default returns `[forward(x)]` so existing encoders still work). The decoder uses all but the last feature map as skip connections.
- **Option B:** the `ColorizationModel` owns its own down-path initialized from M1 encoder weights; skips are internal.

### Training (`src/training/colorization_trainer.py`)

```python
ColorizationTrainer(model, train_loader, val_loader, cfg, tracker).fit() -> history
```

- `history` is a dict of lists: `train_loss`, `val_loss` (plus `psnr`, `ssim` if tracked).
- Best checkpoint saved to `outputs/checkpoints/<run_name>/best.pt` with payload:
  `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `val_loss`, `best_metric`, `best_epoch`, `monitor`, `config`, `metadata`.
- Checkpoint selection: best = min `val_loss`.
- AMP supported on CUDA. Early stopping monitors `val_loss` (mode `min`).

> Do **not** edit M1 `Trainer` (it is hardcoded to `CrossEntropyLoss` + accuracy/F1). Keep M1 intact and add a focused `ColorizationTrainer` reusing the same checkpoint/tracking/early-stopping pattern.

### Evaluation (`src/evaluation/colorization.py`)

```python
evaluate_colorization(model, loader, device) -> {"psnr":..., "ssim":..., "l1_ab":...}
```

- PSNR and SSIM on reconstructed RGB (or on `ab`), plus L1 on `ab`.
- Works on CPU and CUDA, no hard-coded image size.

### Visualization (`src/visualization/colorization.py`)

```python
plot_colorization_grid(L, ab_pred, ab_gt, n=8) -> matplotlib Figure
```

- Grid figure: grayscale input | predicted color | ground-truth color.
- Save to `outputs/figures/`.

### Tracking (`src/training/tracking.py`)

- Reuse M1 `Tracker` interface / `MLflowTracker` as-is.
- Log hyperparams (config) at start; log `train_loss`, `val_loss`, `psnr`, `ssim` per epoch; log a sample colorization grid every N epochs as an artifact.
- Tag runs `task=colorization`, experiment name e.g. `cub200-colorization`.

### Config: one YAML per run in `configs/`

`configs/colorization_scratch.yaml`, `configs/colorization_resnet.yaml`
Keys: `seed`, `data`, `model`, `train`, `tracking` (same top-level shape as M1).

---

## 4. Repo layout (additions)

```
project/
|-- README.md
|-- requirements.txt
|-- plan.md            # Milestone 1 (existing)
|-- plan_2.md          # Milestone 2 colorization (this file)
|-- configs/
|   |-- cls_scratch.yaml, cls_resnet.yaml, tuning_grid.yaml, tuning_random.yaml
|   |-- colorization_scratch.yaml
|   |-- colorization_resnet.yaml
|-- notebooks/         # experiments only
|-- src/
|   |-- data/
|   |   |-- load_data.py, dataset.py, dataloader.py, splits.py, transform.py, transforms.py, captions.py, eda.py
|   |   |-- colorization.py          # NEW: Lab pipeline + build_colorization_dataloaders
|   |-- models/
|   |   |-- encoder.py, classifier.py, registry.py, scratch_cnn.py, resnet.py, efficientnet.py
|   |   |-- colorization.py          # NEW: ColorizationModel + build_colorization_model
|   |   |-- unet_decoder.py          # NEW: U-Net decoder blocks
|   |-- training/
|   |   |-- trainer.py, tracking.py, __init__.py
|   |   |-- colorization_trainer.py  # NEW
|   |-- evaluation/
|   |   |-- predict.py, metrics.py, __init__.py
|   |   |-- colorization.py          # NEW: psnr, ssim, l1, evaluate_colorization
|   |-- visualization/
|   |   |-- plots.py, gradcam.py, gradcam_report.py, __init__.py
|   |   |-- colorization.py          # NEW: lab_to_rgb, plot_colorization_grid
|   |-- cli.py                       # EDIT: add colorization commands
|-- tests/
|   |-- fakes.py, conftest.py
|   |-- test_colorization.py         # NEW
|-- outputs/            # figures, checkpoints, logs, tuning results (no large files committed)
|-- handoff/            # Milestone 1 handoff bundle
```

---

## 5. New / changed files (your area)

### Create

| File | Purpose |
|---|---|
| `src/data/colorization.py` | `rgb_to_lab`, `lab_to_rgb`, `ab` normalization/unnormalization, `ColorizationDataset`, `build_colorization_dataloaders(cfg)` |
| `src/models/colorization.py` | `ColorizationModel(encoder, decoder)`, `build_colorization_model` factory |
| `src/models/unet_decoder.py` | U-Net decoder blocks (upsampling + skip concat), final 2-channel conv + upsample to input size |
| `src/training/colorization_trainer.py` | `ColorizationTrainer`: fit → history, best/last checkpoint, early stopping on `val_loss`, AMP |
| `src/evaluation/colorization.py` | `psnr`, `ssim`, `l1_ab`, `evaluate_colorization` |
| `src/visualization/colorization.py` | `plot_colorization_grid`, RGB conversion helpers for plotting |
| `tests/test_colorization.py` | Unit tests: model output shape `[B,2,H,W]`, L1 of identical = 0, PSNR of identical = high/inf, Lab round-trip |

### Edit

| File | Change |
|---|---|
| `src/models/encoder.py` | Add backward-compatible `feature_maps(x) -> list[Tensor]` (Option A) — default returns `[forward(x)]` |
| `src/cli.py` | Add colorization `train`/`evaluate`/`predict` commands (see CLI section below) |
| `README.md` | Add colorization setup/training/evaluation/prediction commands and results table |

---

## 6. CLI design

Decision needed (recorded in §12): either

- **Option 1 (subcommands, minimal change to M1):** add `colorize-train`, `colorize-evaluate`, `colorize-predict` subcommands; classification commands untouched.
- **Option 2 (`--task` registry, matches tasks.md intent):** refactor `cli.py` so `train`/`evaluate`/`predict` take `--task classification|colorization|caption`; unsupported tasks print "coming in Milestone 2"; classification handlers stay untouched, colorization handlers are new registry entries.

Example commands (Option 1):

```bash
python -m src.cli colorize-train    --config configs/colorization_resnet.yaml
python -m src.cli colorize-evaluate --config configs/colorization_resnet.yaml --checkpoint outputs/checkpoints/colorize_resnet/best.pt --split test
python -m src.cli colorize-predict  --config configs/colorization_resnet.yaml --checkpoint .../best.pt --image path/to/bird.jpg --output out.png
```

Each command: loads YAML, builds data/model/trainer/tracker via factories, runs fit/eval/predict, saves metrics JSON + figures under `outputs/`. Invalid arguments give readable errors, not stack traces. No business logic in `cli.py` — it only parses arguments and calls modules.

---

## 7. Config keys

`data:` section (colorization): `image_size`, `batch_size`, `num_workers`, `val_split`, `seed`, `subset`

`model:` section: `encoder` (`scratch_cnn` / `resnet18` / `resnet50` / `efficientnet_b0`), `decoder` (`unet`), `feature_dim`, `decoder_kwargs`

`train:` section: `epochs`, `lr`, `optimizer` (adam/adamw/sgd), `weight_decay`, `loss` (`l1` | `mse` | `l1+perceptual`), `scheduler`, `amp`, `early_stopping` (monitor `val_loss`, mode `min`, patience), `run_name`, `output_dir`

`tracking:` section: `backend` (`mlflow`), `experiment` (`cub200-colorization`), `run_name`

---

## 8. Loss & metrics (your call to confirm)

- **Primary loss:** L1 on `ab` (standard for colorization; less blurring than MSE). Optional perceptual loss on reconstructed RGB.
- **Validation metrics:** PSNR, SSIM (on reconstructed RGB or `ab`), plus `l1_ab`.
- **Checkpoint selection:** best = min `val_loss`.

---

## 9. Tracking

- Log hyperparams (flattened config) at run start via `Tracker.log_params`.
- Log `train_loss`, `val_loss`, `psnr`, `ssim` per epoch via `Tracker.log_metrics(step=epoch)`.
- Log a sample colorization grid (gray | predicted | ground truth) every N epochs via `Tracker.log_artifact`.
- Tag runs `task=colorization`; experiment `cub200-colorization`.
- Save `best.pt` and `last.pt` to `outputs/checkpoints/<run_name>/`.

---

## 10. Timeline (relative; firm up with a deadline)

| Week | Work |
|---|---|
| Week 1 | Freeze contracts (§3). Stubs so the caption person isn't blocked. Add `feature_maps` to `BaseEncoder`. |
| Week 2 | Lab data pipeline (`src/data/colorization.py`) + `ColorizationModel` + `ColorizationTrainer`. Smoke test on fake/small data. |
| Week 3 | Training runs: scratch encoder vs. pretrained ResNet18 backbone. Small hyperparameter search (lr, loss). |
| Week 4 | Evaluation metrics (PSNR/SSIM), visualization grid, CLI `train`/`evaluate`/`predict` end-to-end. |
| Week 5 | Report figures (colorization grid, loss curves), cross-review, README commands tested from a clean clone. |

---

## 11. Acceptance criteria (per task)

- [ ] Model runs on CPU and CUDA; no hard-coded class count or image size (config-driven).
- [ ] `forward(L)` output shape is `[B, 2, H, W]`; `lab_to_rgb` round-trips correctly.
- [ ] Loss decreases over epochs; PSNR/SSIM improve over a grayscale (input = output) baseline on val/test.
- [ ] Best checkpoint saved; `load_best_checkpoint` works for inference (state dict + config + metadata).
- [ ] CLI `colorize-train` / `colorize-evaluate` / `colorize-predict` run from a clean clone using only README commands.
- [ ] Invalid CLI arguments give readable errors, not stack traces.
- [ ] No business logic in `cli.py`; it only parses args and calls modules.
- [ ] Unit tests with known values (L1 of identical = 0; PSNR of identical = high/inf; model output shape) pass; results match reference implementations (skimage/PIL where applicable).
- [ ] Figures saved to `outputs/figures/`; `outputs/checkpoints/<run>/best.pt` exists after training.
- [ ] Cross-reviewed PR; author can explain every line and every design choice.

---

## 12. Open questions / decisions needed

1. **Encoder skip connections:** Option A (add `feature_maps` to `BaseEncoder`, backward compatible) or Option B (U-Net owns its down-path initialized from M1 encoder weights)? → Recommend A.
2. **CLI:** Option 1 (new `colorize-*` subcommands) or Option 2 (refactor to `--task` registry)? → Recommend Option 1 for minimal M1 churn, unless the team wants the registry now.
3. **Trainer:** inject `criterion`/metrics into M1 `Trainer`, or new `ColorizationTrainer`? → Recommend new file to protect M1 classification.
4. **Loss:** L1 on `ab` as primary, or add perceptual loss too? → Recommend L1 primary, perceptual optional.
5. **Target deadline** for phase 2, to firm up the week-by-week plan.

---

## 13. Dependencies & risks

- **From M1:** `build_dataloaders` split logic and `meta` structure to mirror; `BaseEncoder` is stable. `build_encoder` registry already covers `scratch_cnn`, `resnet18`, `resnet50`, `efficientnet_b0`.
- **Risk:** ResNet backbone produces features at a fixed spatial size; decoder must upsample back to original resolution (handle with interpolation / transposed convs).
- **Risk:** M1 `Trainer` is classification-hardcoded (`CrossEntropyLoss`, accuracy/F1). Avoid editing it directly; use a separate `ColorizationTrainer` so M1 isn't broken.
- **Risk:** Lab color-space conversion and `ab` bounds/clipping — centralize in `src/data/colorization.py` so train and predict use identical preprocessing.
- **Risk:** GPU time — keep image size moderate (128–224), use AMP, small search spaces, subset runs for tuning.
