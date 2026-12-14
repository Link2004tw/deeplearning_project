# Phase 2 spike report (Day 0, 2026-12-14)

Hardware: NVIDIA GeForce RTX 3060 Laptop GPU, **5.69 GB**, 16 CPU cores,
15 GB RAM. PyTorch 2.14.1+cu130, CUDA 13.0.

All numbers below are measured on the **full** training split (5,394 train
images after the M1 split, 600 validation images), never on a subset.

## Cost per epoch (1 epoch, full data)

| Configuration | Wall clock (1 epoch incl. validation) | Peak GPU | Val metric after 1 epoch |
|---|---:|---:|---|
| Colorization, `scratch_cnn`, 224px, batch 16 | 141 s | 1.73 GB | PSNR 21.91 dB |
| Colorization, `resnet50`, 224px, batch 8 | 165 s | 1.40 GB | PSNR 22.81 dB |
| Captioning, frozen `resnet50` encoder, 224px | 91 s* | 0.19 GB (2.71 GB while the cache is built) | BLEU-1 0.870, BLEU-4 0.407, ROUGE-L 0.556 |

\* includes building the embedding cache for the train split (one-time).

Grayscale-input baseline on the same validation split: **PSNR 21.18 dB**,
SSIM 0.921. The baseline SSIM is high because the grayscale copy preserves the
luminance structure exactly - PSNR is the metric the model has to beat.

No configuration came close to the memory limit: the largest run (ResNet50 +
U-Net) peaked at 1.40 GB, so the 6 GB constraint never binds and the
ResNet18 fallback of ADR-0004 is **not** needed.

## Defects the spike found

Both were found because the spike ran a *longer* run, not just a longer one:

1. **BatchNorm drift in the frozen backbone** (ADR-0024). A 1-epoch run on 64
   images scored 19.54 dB PSNR; the same run on 512 images scored 11.27 dB -
   more data made the model worse, because BatchNorm overwrote the pretrained
   statistics of the frozen layers with statistics of the single-lightness
   input. Fix: normalization layers without trainable parameters stay in eval
   mode (`src/training/norm_utils.py`).
2. **Warmup ran after the epoch it applies to.** Epoch 1 trained at learning
   rate 0, so the first epoch was spent only updating normalization
   statistics. Fix: both M2 trainers step the warmup *before* the epoch, like
   the corrected M1 trainer. After both fixes the same 512-image run scores
   **22.04 dB** instead of 11.27 dB.

Two more defects were found by the end-to-end smoke test: the captioning
collate could not stack variable-length captions (fixed with a padding
collate), and the caption sample figure required an image the pipeline does
not have (fixed by making the image panel optional).

## Trial budget (ADR-0002)

A trial must use the **full** epoch budget and the **full** data; only the
number of trials may shrink. At the measured cost:

| Task | Cost of one full-budget trial (30 epochs) | Trials planned | GPU-hours |
|---|---:|---:|---:|
| Colorization (resnet50) | ~80 min | 6 grid + 6 random | ~16 h |
| Captioning (resnet50) | ~45 min | 6 grid + 6 random | ~9 h |

The plan's "minimum viable" was >= 6 grid + >= 6 random **per task**; that is
what the committed tuning configs contain (6 cells each, see
`configs/tuning_*_grid.yaml`). Two jobs run concurrently, so the matrix needs
roughly 13-15 hours of wall clock. No epoch budget was reduced anywhere.

### What the matrix actually cost

The estimates above were conservative, and the concurrency assumption was
wrong (two CUDA processes on one GPU are ~8x slower than one, see report
section 11.4 - the matrix therefore ran **one job at a time**).

| Task | Estimate | Measured (median / range per trial) | Trials |
|---|---:|---:|---:|
| Colorization (resnet50) | ~80 min | 36 min (9.8–40.4 min; one trial 6.2 h because of the tmpfs incident of report section 11.6) | 12 |
| Captioning (resnet50) | ~45 min | ~10 min | 12 |
| Backbone comparison | — | 33 min (colorization), ~6 min (captioning) | 4 |

The colorization trials are much cheaper than estimated because the early
stopping (patience 8) ends most runs after 16–20 of the 30 epochs, and the
captioning trials are cheap because the encoder is frozen and its embeddings
are cached: only the LSTM decoder is trained.

## Consequence for the runs matrix

| Task | Backbone runs | Tuning | Final test eval |
|---|---|---|---|
| Colorization | `scratch_cnn` vs `resnet50` (our M1 checkpoint) | grid + random on the resnet50 backbone (lr x backbone-lr-multiplier) | once, winner only |
| Captioning | frozen `scratch_cnn` vs frozen `resnet50` encoder | grid + random on decoder dimensions (lr x hidden width) | once, winner only |

The test split is not touched by the matrix; it is evaluated once per task
after the winners are known (ADR-0011).
