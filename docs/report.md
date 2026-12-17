# From Pixels to Language — CUB-200-2011 Classification, Colorization and Captioning

**Course:** CSE 485/488 Deep Learning · **Milestone 2 (Tasks 2.1 + 2.2)** · due 18 Dec 2026
**Team 23:** Fady Joseph (23P0124) · Lara Sherif (23P0379) · Farida Waleed El Shabrawy (23P0230)
**Dataset:** CUB-200-2011 (`Multimodal-Fatima/CUB_train` + `CUB_test`), 11,788 images, 200 bird species, 10 captions per image
**Hardware:** one NVIDIA RTX 3060 Laptop GPU (5.69 GB), 16 CPU cores, 15 GB RAM

> Every number in this report comes from a file the runs produced
> (`outputs/metrics/*.json`, `outputs/tuning/*/*.csv`, the MLflow store
> `mlflow.db`). The tables in this document are generated from those files by
> `scripts/build_report_tables.py`, so they cannot drift away from the runs.

---

## 1. Introduction

The project has three tasks on one dataset:

1. **Task 1.2 (M1)** — classify 200 bird species and train the visual encoder.
2. **Task 2.1 (M2)** — **colorize** a grayscale image: a single lightness
   channel `L` in, the two chromatic channels `ab` out.
3. **Task 2.2 (M2)** — **caption** an image: a sentence describing the bird's
   appearance.

The two M2 tasks are deliberately built on top of the M1 encoders: the
colorization model consumes the *feature maps* of the M1 encoders, and the
captioning model consumes their *pooled vectors*. The project therefore
answers one question with two very different heads: **how much does a frozen,
pretrained representation still know about a bird once you stop asking it for
a class label?**

### 1.1 Why CUB-200-2011

* Fine-grained: 200 visually similar species. A classification encoder that
  works here cannot rely on colour alone — exactly the property a colorizer
  needs.
* Every image carries **10 human captions** ("this bird has a white belly and
  breast with a black crown"), which makes it a real captioning benchmark and
  gives a natural multi-reference setup for BLEU.
* Small enough (1.1 GB) to train on one consumer GPU, and *hard* enough that
  the scratch-vs-transfer gap is visible in every metric.

### 1.2 Headline results

<!-- table:colorization_val -->
| Model | PSNR (dB) | SSIM | L1 (ab) |
|---|---:|---:|---:|
| Scratch CNN (ours) | 23.23 | 0.926 | 0.088 |
| ResNet50 (ours, M1 checkpoint) | 22.94 | 0.920 | 0.088 |
| *Grayscale input (baseline)* | *21.18* | *0.921* | - |
<!-- /table -->

<!-- table:captioning_val -->
| Encoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| Scratch CNN encoder (ours) | 0.913 | 0.792 | 0.696 | 0.595 | 0.717 |
| ResNet50 encoder (ours, M1 checkpoint) | 0.917 | 0.808 | 0.718 | 0.624 | 0.727 |
| *Trivial baseline (most frequent caption)* | *0.873* | *0.767* | *0.666* | *0.565* | *0.692* |
<!-- /table -->

*(the tables above are filled from the validation runs; the final test numbers
are in section 10)*

**The two results in one sentence.** The colorizer reaches **23.16 dB PSNR**
on the test split against **21.23 dB** for the grayscale input, and the
captioning model reaches **BLEU-4 0.654 / ROUGE-L 0.742** against **0.576 /
0.703** for the constant-caption baseline — both selected on the validation
split, both evaluated on the test split exactly once.

---

## 2. Data

### 2.1 The dataset

`src/data/load_data.py` loads the two HuggingFace splits
(`CUB_train`: 5,994 images, `CUB_test`: 5,794 images). Each record carries the
image, the species label and a `description` field holding the 10 captions
separated by newlines.

### 2.2 EDA (M1, re-generated with `src/data/eda.py`)

| Finding | Value | Consequence for the modelling |
|---|---|---|
| Classes | 200, min 29 / max 30 images per class | Balanced; stratification is easy and accuracy is meaningful. |
| Image sizes | median 467×386 (min 121×120, max 500×500) | Fixed 224×224 (colorization) / 256×256 (scratch captioning) crops; wide crops (`crop_min_scale` 0.5–0.6) keep the bird in frame. |
| Colour modes | 5,990 RGB, **4 grayscale** images in train | A grayscale photo has no colour to recover — a permanent, irreducible error on those images. |
| Corrupt files | 0 in train, 0 in test | No filtering needed. |
| Duplicate images | 1 inside train (0 across train/test) | The official split is respected; the single duplicate is harmless. |
| Captions | 10 per image for every image; 640 duplicate/empty captions removed; length 1–66 words, mean **15.3** | A short vocabulary (1,568 tokens with `min_freq=3`) and a fast LSTM decoder. |
| Vocabulary | 6,690 raw → 3,592 cleaned; 1,471 words seen only once | `min_freq=3` drops the hapax legomena to 1,568 tokens; the measured out-of-vocabulary rate of the training captions is **0.34 %**. |
| Caption typos | 469 distinct typo words | The M1 EDA wrote a hand-reviewed typo map; the M2 pipeline applies the whitespace/unicode cleanup (`clean_caption`) but not that local map. The affected share of tokens is below the 0.34 % OOV rate, so we did not let a machine-generated map touch the M2 targets. |

Figures: `class_distribution.png`, `image_stats.png`, `caption_stats.png`,
`augmentation_examples.png`, `sample_images.png` (all in `outputs/figures/`),
numbers in `outputs/eda_summary.json`.

![Sample images](../outputs/figures/sample_images.png)

*The training split: a fine-grained set where the species differ in small
details (bill, wing bars, eye stripe).*

![Class distribution](../outputs/figures/class_distribution.png)

*Nearly perfectly balanced: 29–30 images per class, so the accuracy numbers
are not distorted by class imbalance.*

![Image statistics](../outputs/figures/image_stats.png)

*The image sizes and the pixel statistics: 500×375 is the standard photo size
of the dataset, with a few square and a few small images.*

![Caption statistics](../outputs/figures/caption_stats.png)

*The captions are formulaic ("this bird has a …") and short — this is why the
trivial "most frequent caption" baseline is so strong on CUB-200 (section
11.6).*

![Augmentation examples](../outputs/figures/augmentation_examples.png)

*The geometric-only augmentation of the colorization task (ADR-0010).*

### 2.3 Split

The M1 split is reused unchanged for both M2 tasks (ADR-0011): a stratified
90/10 split of the 5,994 training images with seed 42
(`src/data/splits.py:make_split`). The result is **5,394 train / 600
validation** images. The official `CUB_test` split (5,794 images) is the test
set and is touched **once per final model**, after the winners are known.

### 2.4 Captions

`split_description()` splits the `description` field into the 10 captions and
`clean_caption()` normalises whitespace/unicode. For captioning we expand
**all 10 captions per image** (ADR-0017): 53,940 training sequences, 6,000
validation sequences.

### 2.5 Colorization targets (M2)

A grayscale/color pair is built from every training image:

* RGB → CIELAB with the `skimage` conventions (D65, 0–100 L).
* **Model space**: `L/100` and `ab/110` (ADR-0009), so the network sees
  inputs in [0, 1] and outputs in [-1, 1].
* The torch conversion matches `skimage` to **1.7e-4** (unit tests).

### 2.6 Augmentation

| Task | Augmentation | Why |
|---|---|---|
| Classification (M1) | random resized crop (0.6), horizontal flip, ±15° rotation, colour jitter 0.4, random erasing 0.25 | Colour jitter is safe here: the label is the species, not the plumage. |
| Colorization (M2) | **geometric only**: crop 0.6, flip, ±15° rotation | Colour jitter would corrupt the *target*: the model must learn "this luminance is brown", not "this luminance is whatever colour the jitter made it" (ADR-0010). |
| Captioning (M2) | none (the encoder is frozen and the embeddings are cached) | Augmentation would multiply the embedding-extraction cost for no benefit; the caption describes the image, and the crop keeps the bird. |

---

## 3. Models

### 3.1 Encoders (M1, reused in M2)

| Encoder | Input | Output (pooled) | M1 val accuracy |
|---|---|---|---:|
| `scratch_cnn` (4 blocks, 64→512) | 3×256×256 | 512-d | 62.83 % |
| `resnet50` (regularized: dropout 0.3, label smoothing, mixup, erasing) | 3×224×224 | 2048-d | **83.00 %** |

The M2 work adds one contract to the encoders: `feature_maps()` returns the
four stage outputs (shallow → deep) while `forward()` keeps returning the
pooled vector, so every M1 code path is bit-compatible (ADR-0008).

```
scratch_cnn : 64×56×56 → 128×28×28 → 256×14×14 → 512×7×7
resnet50    : 256×56×56 → 512×28×28 → 1024×14×14 → 2048×7×7
```

### 3.2 Task 2.1 — Colorization

```
L (1×224×224) ─► encoder (frozen layers keep their BatchNorm statistics)
                     │
                     ├─ f1 256×56×56 ─┐
                     ├─ f2 512×28×28 ─┤  1×1 projections to the U-Net widths
                     ├─ f3 1024×14×14 ┤
                     └─ f4 2048×7×7 ─┘
                     ▼
              U-Net decoder ─► ab (2×224×224)
```

* **Input channel**: a native 1-channel stem. For the pretrained ResNet50 the
  ImageNet `conv1` is replaced by the channel-averaged copy of its weights
  (ADR-0005), so no RGB replication is needed.
* **Freezing**: layers 1–3 frozen, `layer4` + the whole decoder trainable
  (ADR-0006). Normalization layers without trainable parameters stay in eval
  mode so the *pretrained* statistics survive (ADR-0024).
* **Weights**: the ResNet50 backbone is initialised from the M1 checkpoint
  `outputs/checkpoints/resnet50_reg/best.pt` (ADR-0007) — 318 tensors, 0
  missing, 0 unexpected.
* **Loss**: L1 on `ab`, reweighted by the inverse frequency of the joint
  `ab` histogram (10×10 bins, γ = 0.5, ADR-0013). The weights are mild
  (max 1.17, min 0.068, mean 1.0) — enough to stop the rare saturated hues
  from being ignored, not enough to distort the objective.
* **Parameters**: 20.3 M (scratch) / 39.9 M (ResNet50).

### 3.3 Task 2.2 — Captioning

```
image ─► frozen encoder ─► pooled vector (512-d / 2048-d) ─► embedding cache
                                                              │
image caption ─► token embedding ─┐                            │
                                 ▼                            ▼
                            LSTM decoder ◄── initial state ────┘
                                 │
                                 ▼
                        beam search, size 5 (ADR-0026)
```

* The encoder is **frozen** (ADR-0015) and its pooled vectors are extracted
  **once per split** and cached under `outputs/cache/captioning/`. Training
  therefore costs an LSTM over 53,940 sequences, not 53,940 forward passes of
  a ResNet50.
* The decoder is a single-layer LSTM (512 hidden units) over a 256-d token
  embedding, conditioned on the pooled vector through the initial state
  (ADR-0016).
* The improvement round adds a second, **opt-in** decoder: an LSTM with
  **global spatial attention** over the encoder's 7×7 feature map
  (`model.decoder: lstm_attention`, ADR-0027). The encoder stays frozen, so
  the feature maps are cached exactly like the pooled vectors
  (`data.features: spatial`). The round-1 decoder is untouched.
* Training: teacher forcing with masked cross-entropy; `<pad>` is ignored.
  The improvement round also tries **label smoothing**
  (`train.label_smoothing`, off by default).
* Generation: **beam search** (beam size 5, length normalisation
  `score / length`), stopping at `<eos>` (ADR-0026). The greedy path is kept
  in the code as the fallback (`beam_size: 1`).
* Vocabulary: built on the **training split only** (1,568 tokens with
  `min_freq=3`).

---

## Milestone 1 — Classification and Encoder Training (Task 1)

Milestone 1 produced the two visual encoders every later task reuses: a CNN
trained from scratch (`configs/cls_scratch.yaml`, ResNet-8 style: 4 stages of
64/128/256/512 channels, dropout 0.4, SGD nesterov lr 0.01, weight decay
1e-3, cosine schedule with 5-epoch warmup, label smoothing 0.1, mixup 0.2,
random erasing 0.25, AMP, early stopping patience 15) and ImageNet-pretrained
backbones (ResNet-18; ResNet-50 in baseline/simple/regularised/320px
variants — the regularised ResNet-50, `configs/cls_resnet50_reg.yaml`, is the
encoder reused by Tasks 2.1 and 2.2).

| Model | Val acc | Test acc | Test top-5 | Test macro-F1 |
|---|---:|---:|---:|---:|
| Scratch CNN (20-epoch handoff baseline) | 7.67 | 7.06 | 24.20 | 5.23 |
| Scratch CNN (SGD recipe) | 44.83 | 49.65 | 78.24 | — |
| Scratch CNN (regularised, final) | 50.83 | 51.24 | 80.29 | — |
| ResNet-18 | 72.00 | 71.49 | 91.32 | 71.56 |
| ResNet-50 (baseline, SGD) | 68.67 | — | — | — |
| ResNet-50 (simple, AdamW) | 79.00 | — | — | — |
| ResNet-50 (regularised, AdamW) | **83.00** | — | — | — |

*All numbers in %; val acc for the ResNet-50 rows from the MLflow runs
(`docs/mlflow_runs.csv`), the scratch and ResNet-18 test rows from
`handoff/metrics.csv`. The ResNet-50 test evaluation is the single test
evaluation: `python -m src.cli evaluate --config configs/cls_resnet50_reg.yaml
--checkpoint outputs/checkpoints/resnet50_reg/best.pt`.*

**From scratch vs. transfer.** The regularised ResNet-50 beats the best
scratch CNN by 32 points of validation accuracy (83.00 vs. 50.83). Against
the ResNet-18 — the transfer model with a full test evaluation — the
scratch CNN is 20 points behind in top-1 test accuracy (51.24 vs. 71.49)
and 11 points behind in top-5 (80.29 vs. 91.32).
CUB-200 has 200 fine-grained classes with ~30 images each, so ImageNet
features are worth far more than what 5,394 images can teach from scratch.
The same conclusion shows up in Grad-CAM (Section 8): the transfer model
attends to the whole bird, the scratch model to a single texture patch.

### Hyperparameter tuning (Task 1)

Both methods search the same two hyperparameters of the scratch CNN over the
same data and epoch budget:

- **Grid** (`configs/tuning_grid.yaml`): `train.lr` ∈ {5e-4, 2e-3, 5e-3} ×
  `data.batch_size` ∈ {32, 64} — 6 grid cells.
- **Random** (`configs/tuning_random.yaml`): `train.lr` log-uniform on
  [5e-4, 5e-3] × `data.batch_size` ∈ {32, 64} — 6 trials, seed 42.

```bash
python -m src.cli tune --config configs/tuning_grid.yaml
python -m src.cli tune --config configs/tuning_random.yaml
```

Trial CSVs and comparison plots land in `outputs/tuning/classification/`;
`scripts/build_report_tables.py` renders them as
`outputs/tables/classification_tuning{,_summary}.tex` (the LaTeX report
includes both tables).

<!-- table:classification_tuning_summary -->
<!-- /table -->

<!-- table:classification_tuning -->
<!-- /table -->

---

## 4. Experiments

### 4.1 Protocol

All runs use the same M1 split, the same seed (42) and the same metric
definitions. Selection is always done on the **validation** split; the test
split is evaluated once per final model (ADR-0011). Every run is tracked in
MLflow with its full config and its metrics.

### 4.1.1 What one epoch costs (measured, not estimated)

The Day-0 spike ran one epoch of every configuration on the **full** training
split and measured the wall clock, the peak GPU memory and the metric after a
single epoch. These numbers set the tuning budget (ADR-0002) and they are the
reason the trial *count* could stay at 6 + 6 per task without ever reducing
the epoch budget.

<!-- table:spike -->
| Configuration | Wall clock (1 epoch, full data) | Peak GPU | Val metric after 1 epoch |
|---|---:|---:|---|
| Colorization, scratch CNN, 224px, batch 16 | 141 s | 1.73 GB | PSNR 21.91 dB |
| Colorization, ResNet50, 224px, batch 8 | 165 s | 1.40 GB | PSNR 22.81 dB |
| Captioning, frozen ResNet50 encoder | 91 s* | 0.19 GB (2.71 GB) | BLEU-1 0.870 |

\* includes the one-time build of the embedding cache.
<!-- /table -->

The largest configuration (ResNet50 + U-Net decoder) peaked at **1.40 GB of
the 5.69 GB** the GPU has, so the ResNet18 fallback of ADR-0004 was never
needed. The grayscale baseline (21.18 dB) is the number every colorizer has
to beat.

### 4.2 Task 2.1 — scratch vs. pretrained

| Setting | Scratch CNN | ResNet50 (M1 checkpoint) |
|---|---|---|
| Input | 1×224×224 | 1×224×224 |
| Backbone | trained from scratch | M1 weights, layers 1–3 frozen |
| Batch size | 16 | 8 |
| Optimizer | AdamW, lr 3e-4, wd 1e-4 | AdamW, lr 3e-4, backbone lr ×0.1 |
| Schedule | 2 warm-up epochs + cosine to 1e-5, 30 epochs | same |
| Early stopping | monitor val PSNR, patience 8, min 5 epochs | same |
| Best checkpoint | max validation PSNR (ADR-0014) | same |

<!-- table:colorization_val -->
<!-- /table -->

*Both colorizers beat the grayscale input (21.18 dB), but the from-scratch
encoder is **0.29 dB ahead** of the pretrained one (23.23 against 22.94 dB).
That is the opposite of the classification result (where the pretrained
ResNet50 was 20 points ahead) and it is not a fluke of one run: the two
models differ by less than the fluctuation of the metric from epoch to epoch
(section 10), so the honest reading is that **on this task the pretrained
representation buys nothing**. The most likely reason is the task itself:
predicting the *expected* colour of a bird is a coarse, low-frequency
decision, and a small network trained on 5,394 images can learn it without
the semantic features that make the encoder good at species recognition.*

![Colorization samples](../outputs/figures/colorize_scratch_grid.png)

*Grayscale input | our prediction | ground truth (the scratch encoder). The
model adds the plumage colour, but it predicts the *expected* colour of the
species, so the uncertain parts stay washed out.*

### 4.3 Task 2.2 — scratch vs. pretrained encoder

| Setting | Scratch CNN encoder | ResNet50 encoder |
|---|---|---|
| Encoder | M1 `scratch_cnn` (62.83 % val acc) | M1 `resnet50_reg` (83.00 % val acc) |
| Encoder state | frozen | frozen |
| Pooled vector | 512-d | 2048-d |
| Input size | 256×256 | 224×224 |
| Decoder | LSTM, hidden 512, 1 layer, dropout 0.5 | same |
| Training | 53,940 sequences, batch 64, max length 30 | same |
| Optimizer | AdamW, lr 1e-3 (epoch 1: 5e-4 warm-up), wd 1e-4 | same |
| Schedule | 2 warm-up epochs + cosine to 1e-5, 30 epochs | same |
| Early stopping | monitor val cross-entropy, patience 8, min 5 epochs | same |
| Best checkpoint | max validation BLEU-4 (ADR-0025); the cross-entropy stops the training | same |

<!-- table:captioning_val -->
<!-- /table -->

*Both encoders beat the constant-caption baseline (BLEU-4 0.565) on their own,
but the pretrained encoder is clearly ahead: **0.624 against 0.595** BLEU-4.
The 20-point difference in the M1 classification accuracy (62.8 % against
83.0 %) survives as a **3-point** difference in BLEU-4 — the frozen
representation still carries most of what the caption needs, but not all of
it. (Both numbers are from the re-run with the rules of ADR-0025/0026; the
first pair of runs, with greedy decoding and the cross-entropy selection,
scored 0.477 and 0.564 and is not reported as a result.)*

![Generated captions](../outputs/figures/caption_resnet50_samples.png)

*Our generated caption next to the ten reference captions of the same image.*

### 4.4 Training curves

Every run logs the training and validation loss plus the task metric; the
figures below are written by the pipelines (`<run>_curves.png`).

![Colorization curves](../outputs/figures/colorize_scratch_curves.png)

*The scratch colorizer: the training loss falls smoothly while the validation
PSNR fluctuates by ±1.5 dB — the reason the best-epoch selection carries a
few tenths of a dB of noise (section 11.8).*

![Captioning curves](../outputs/figures/caption_resnet50_curves.png)

*The captioning decoder: the cross-entropy (smooth) and the BLEU-4 (noisy)
of the same run — the two metrics disagree, which is why they have two
different jobs (section 7.2).*

---

## 5. Hyperparameter tuning

Both tasks use the **same protocol**: a grid search *and* a random search, each
with **6 trials**, every trial trained on the **full** training split for the
**full** epoch budget of the base config (ADR-0002). Only the *number* of
trials was fitted to the measured GPU budget — the epoch budget was never
reduced (see `docs/phase2-spike.md`).

| Task | Base config | Search space | Method |
|---|---|---|---|
| Colorization | `configs/colorization_resnet50.yaml` | `train.lr` ∈ {1e-4, 3e-4, 1e-3} × `train.backbone_lr_mult` ∈ {0.1, 0.3} | grid (6 cells) + random (6 draws, lr ~ log-uniform) |
| Captioning | `configs/captioning_resnet50.yaml` | `train.lr` ∈ {3e-4, 1e-3, 3e-3} × `model.decoder_kwargs.hidden_dim` ∈ {256, 512} | grid (6 cells) + random (6 draws, lr ~ log-uniform) |

### 5.1 Colorization

<!-- table:colorization_tuning_summary -->
| Search | Trials | Best metric | Mean metric | Total time (h) |
|---|---:|---:|---:|---:|
| Grid search | 6 | 23.196 | 23.075 | 9.13 |
| Random search | 6 | 23.336 | 23.200 | 3.13 |
<!-- /table -->

<!-- table:colorization_tuning -->
**Grid search**

| Trial | Parameters | PSNR | BLEU-1 | Time (min) |
|---:|---|---:|---:|---:|
| 0 | train.backbone_lr_mult=0.1, train.lr=0.0001 | 23.196 | - | 30.5 |
| 1 | train.backbone_lr_mult=0.3, train.lr=0.0001 | 23.093 | - | 40.4 |
| 2 | train.backbone_lr_mult=0.1, train.lr=0.0003 | 22.935 | - | 36.8 |
| 3 | train.backbone_lr_mult=0.3, train.lr=0.0003 | 23.029 | - | 36.1 |
| 4 | train.backbone_lr_mult=0.1, train.lr=0.001 | 23.136 | - | 373.8 |
| 5 | train.backbone_lr_mult=0.3, train.lr=0.001 | 23.063 | - | 30.3 |

**Random search**

| Trial | Parameters | PSNR | BLEU-1 | Time (min) |
|---:|---|---:|---:|---:|
| 0 | train.backbone_lr_mult=0.3, train.lr=0.0005942320181394982 | 23.096 | - | 9.8 |
| 1 | train.backbone_lr_mult=0.1, train.lr=0.0007221009559127132 | 23.200 | - | 18.0 |
| 2 | train.backbone_lr_mult=0.1, train.lr=0.0004981590552238295 | 23.247 | - | 60.6 |
| 3 | train.backbone_lr_mult=0.1, train.lr=0.0009454147019347428 | 23.203 | - | 35.1 |
| 4 | train.backbone_lr_mult=0.3, train.lr=0.0005769520250036253 | 23.336 | - | 30.5 |
| 5 | train.backbone_lr_mult=0.3, train.lr=0.00013431163400862877 | 23.117 | - | 34.0 |
<!-- /table -->

**What the two searches found.** The grid search covered the six cells
`lr ∈ {1e-4, 3e-4, 1e-3} × backbone_lr_mult ∈ {0.1, 0.3}` and reached
**23.196 dB** (lr 1e-4, mult 0.1). The random search drew six learning rates
log-uniformly from the same interval and reached **23.336 dB** (lr 5.8e-4,
mult 0.3) — **+0.14 dB over the grid**.

The reason is visible in the parameters: the useful learning rate lies
*between* two grid points. The grid could only try 1e-4, 3e-4 and 1e-3, and
the region around 5e-4 — where the random search found its best trial — was
never sampled by it. The backbone multiplier matters less: with the same
learning rate, 0.1 and 0.3 differ by less than the noise of the metric.

The random search was also **cheaper per trial** (9.8 to 60.6 min against
30.3 to 40.4 min): the learning rates it draws are larger on average, and a
larger learning rate makes the early stopping trigger earlier. The grid's
fourth trial took 6.2 h only because the RAM disk was full at that moment
(section 11.6); the other five took 30–40 min.

**What the tuning did *not* do.** The best tuning trial (23.336 dB) beats the
ResNet50 backbone run (22.943 dB) by 0.39 dB, but the *scratch* backbone run
reaches 23.228 dB on its own. The gap between the best tuned model and the
simplest model of the whole study is 0.11 dB — less than the epoch-to-epoch
fluctuation of a single run (section 10). The honest conclusion is that the
tuning **found a slightly better learning rate but did not change the
architecture decision**: on this dataset a small U-Net trained from scratch
is as good as a ResNet50 with frozen early layers.

![Grid vs. random search](../outputs/tuning/colorization/tuning_comparison.png)

*The two search protocols on the colorization task: the best score so far
after every trial (left) and the distribution of the trial scores (right).
The figures are written by `src/tuning/compare.py`.*

![Every trial of the colorization search](../outputs/tuning/colorization/param_importance.png)

*Every trial of both searches against its two parameters. The learning rate
(the right panel) moves the score, the backbone multiplier (the left panel)
does not — consistent with the table above.*

### 5.2 Captioning

<!-- table:captioning_tuning_summary -->
| Search | Trials | Best metric | Mean metric | Total time (h) |
|---|---:|---:|---:|---:|
| Grid search | 6 | 0.634 | 0.589 | 0.82 |
| Random search | 6 | 0.628 | 0.588 | 0.79 |
<!-- /table -->

<!-- table:captioning_tuning -->
**Grid search**

| Trial | Parameters | BLEU4 | BLEU-1 | Time (min) |
|---:|---|---:|---:|---:|
| 0 | model.decoder_kwargs.hidden_dim=256, train.lr=0.0003 | 0.558 | 0.921 | 10.2 |
| 1 | model.decoder_kwargs.hidden_dim=512, train.lr=0.0003 | 0.634 | 0.916 | 10.0 |
| 2 | model.decoder_kwargs.hidden_dim=256, train.lr=0.001 | 0.572 | 0.920 | 10.4 |
| 3 | model.decoder_kwargs.hidden_dim=512, train.lr=0.001 | 0.624 | 0.917 | 5.9 |
| 4 | model.decoder_kwargs.hidden_dim=256, train.lr=0.003 | 0.548 | 0.916 | 7.3 |
| 5 | model.decoder_kwargs.hidden_dim=512, train.lr=0.003 | 0.601 | 0.916 | 5.6 |

**Random search**

| Trial | Parameters | BLEU4 | BLEU-1 | Time (min) |
|---:|---|---:|---:|---:|
| 0 | model.decoder_kwargs.hidden_dim=512, train.lr=0.0017826960544184954 | 0.595 | 0.918 | 5.4 |
| 1 | model.decoder_kwargs.hidden_dim=256, train.lr=0.00216630286773814 | 0.570 | 0.919 | 7.3 |
| 2 | model.decoder_kwargs.hidden_dim=256, train.lr=0.001494477165671489 | 0.557 | 0.922 | 12.7 |
| 3 | model.decoder_kwargs.hidden_dim=256, train.lr=0.0028362441058042294 | 0.571 | 0.918 | 9.1 |
| 4 | model.decoder_kwargs.hidden_dim=512, train.lr=0.0017308560750108767 | 0.609 | 0.918 | 5.6 |
| 5 | model.decoder_kwargs.hidden_dim=512, train.lr=0.00040293490202588647 | 0.628 | 0.917 | 7.1 |
<!-- /table -->

**What the two searches found.** The two parameters behave very differently:

* the **decoder width** dominates: every trial with 512 hidden units scores
  BLEU-4 **0.595–0.634**, every trial with 256 units scores **0.548–0.572**.
  The two groups do not overlap at all;
* the **learning rate** has a mild, monotone effect *within* a width: the
  smaller it is, the better (3e-4 → 0.634, 4e-4 → 0.628, 1e-3 → 0.624,
  1.8e-3 → 0.595, 3e-3 → 0.601 for the wide decoder). The best value of the
  whole study sits at the **lower edge** of the searched range.

This is the mirror image of the colorization task: there the optimum lay
*between* two grid points and the random search found it, here it lies *on*
the lowest grid point and the grid search finds it (0.634 against the random
search's 0.628). Both protocols are therefore worth running — which one wins
depends on where the optimum happens to be.

The practical consequence is that the **base configuration was already good**:
it uses the wide decoder, so the tuning only had to find the learning rate,
and it improved the model by +0.01 BLEU-4 over the base run. The large
effect (the width) would have been found by a single grid dimension.

![Grid vs. random search](../outputs/tuning/captioning/tuning_comparison.png)

*The two search protocols on the captioning task.*

---

## 6. Experiment tracking

MLflow (SQLite backend `mlflow.db`) stores every run.

| Experiment | Runs | Content |
|---|---:|---|
| `cub200-classification` | 44 | M1 classification runs (params, metrics, checkpoints, confusion matrices). Every run carries the tag `task=classification` (backfilled with `scripts/backfill_mlflow_task_tags.py` — the M1 runs predate the tag). |
| `cub200-colorization` | 46 | M2 colorization runs: the two backbone comparisons, the 12 tuning trials, the spike runs and the final evaluation. Every run carries the tag `task=colorization`. |
| `cub200-captioning` | 46 | M2 captioning runs: the two backbone comparisons, the 12 tuning trials, the spike runs and the final evaluation. Every run carries the tag `task=captioning`. |

Start the UI with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

The complete export of all 136 runs — one row per run with its parameters,
metrics, duration and status — is in [`mlflow_runs.md`](mlflow_runs.md)
(and `mlflow_runs.csv`); it is regenerated by
`scripts/export_mlflow_runs.py`. The requirement asks for screenshots *or*
exports; an export is diffable and does not rot.

Each run logs the complete config (so any run can be reproduced from the UI),
the per-epoch training/validation metrics, the best metric and its epoch, and
the artifacts (the colorization grid figure every `artifact_every` epochs, the
caption samples, the confusion matrices in M1).

---

## 7. Evaluation — what the metrics measure

### 7.1 Colorization

| Metric | Definition | What our score means |
|---|---|---|
| **PSNR** (dB) | `10·log10(MAX²/MSE)` on the RGB reconstruction | The pixel-accurate measure; the headline metric. A grayscale copy of the image scores 21.18 dB on our validation split — **the model must beat that to add information rather than noise**. |
| **SSIM** | Structural similarity (skimage-compatible, `data_range=255`) | Perceptual structure. The grayscale baseline scores surprisingly *high* (0.921): SSIM on colour images mostly rewards preserved luminance structure. |
| **L1(ab)** | Mean absolute error of the two chromatic channels in model space | Directly measures the colour error; the quantity the loss minimises. |
| **Weighted loss** | The rebalanced L1 used for training | Shows what the objective actually saw. |

### 7.2 Captioning

| Metric | Definition | What our score means |
|---|---|---|
| **BLEU-1..4** | `nltk`'s corpus BLEU against the 10 reference captions of each image | n-gram precision with brevity penalty. With 10 references per image BLEU is generous; BLEU-4 is the strictest number. |
| **ROUGE-L** | Longest-common-subsequence F-measure (hand-implemented, `src/evaluation/captioning.py`) | Rewards the *order* of the words. The literature (Forbes et al. 2019) finds ROUGE-L correlates best with human judgement. |
| **Validation CE** | Masked cross-entropy of the teacher-forced decoder | The training objective; it drives the **early stopping** (it is smooth) and is logged every epoch. |
| **Generated length / brevity penalty** | Mean number of generated tokens, mean reference length, and the BLEU brevity penalty `exp(1 − ref_len/hyp_len)` | Corpus BLEU multiplies every n-gram precision by this penalty, so a decoder that stops early loses a large part of its score. These numbers are reported with every BLEU so that the score can be read. |

**Two roles, two metrics.** The cross-entropy and the BLEU-4 of the *same*
run disagree by up to 0.12:

| epoch | val CE (lower is better) | BLEU-4 |
|---:|---:|---:|
| 5 | 1.7331 | **0.6044** |
| 10 | 1.6953 | 0.5468 |
| 11 | **1.6939** | 0.4801 |
| 19 | 1.7177 | 0.4707 |

(frozen ResNet50 encoder, full data, seed 42)

The cross-entropy keeps improving while BLEU-4 jumps around, because the
brevity penalty makes the score depend on how long the sentences are. We
therefore **separate the two roles** (ADR-0025): the early stopping watches
the cross-entropy, and the checkpoint that is reported and evaluated is the
best epoch of the **validation BLEU-4** — the metric we claim. The selection
happens on the validation split only; the test split is still touched once
(ADR-0011).

**The decoding rule is part of the metric.** The numbers above were measured
with greedy decoding, the rule ADR-0018 had fixed. Measuring the *same
checkpoint* with beam search shows how much the rule matters (ADR-0026):

| decoding (same weights, epoch 11) | BLEU-1 | BLEU-4 | ROUGE-L | mean length |
|---|---:|---:|---:|---:|
| greedy | 0.8699 | 0.4801 | 0.5877 | 13.7 |
| beam 3 | 0.9225 | 0.5638 | 0.7120 | 12.0 |
| **beam 5** | 0.9226 | **0.5636** | **0.7120** | 12.0 |
| beam 10 | 0.9226 | 0.5636 | 0.7120 | 12.0 |
| trivial baseline | 0.8733 | 0.5654 | 0.6923 | 12.0 |

Beam search buys **+0.084 BLEU-4 and +0.124 ROUGE-L on identical weights**,
and the result is stable over the beam width (3 ≈ 5 ≈ 10) and over the
length-normalisation exponent — so it is a decoding rule, not a tuned knob.
Because the generation runs on the **cached** embeddings, a full validation
pass costs 1.1 s (greedy) versus 1.4 s (beam 5): the change is free.

**The trivial baseline is strong.** The "most frequent training caption"
baseline reaches BLEU-4 0.565 / ROUGE-L 0.692 on the same validation split:
with ten references per image, a generic sentence matches *something* in most
reference sets. A captioning model on this dataset is only meaningful if it
beats that baseline — see section 11.7.

---

## 8. Explainability (M1)

`src/visualization/gradcam.py` implements Grad-CAM for the classifier: the
gradient of the predicted class score is averaged over the last convolutional
map, normalised, and overlaid on the image. `scripts/make_gradcam_report.py`
builds the figures from the M1 checkpoints on the **validation** split:

| Figure | Content |
|---|---|
| `gradcam_resnet50_reg.png` | ResNet50: the 4 most confident **correct** predictions and the 4 most confident **mistakes** |
| `gradcam_scratch_cnn.png` | the same for the scratch CNN |
| `gradcam_comparison.png` | both encoders on the same images, side by side |

![Grad-CAM comparison: scratch CNN vs ResNet-50 on the same validation images, correct predictions and mistakes](figures/gradcam_comparison.png)

![Grad-CAM: ResNet-50, most confident correct predictions and mistakes](figures/gradcam_resnet50_reg.png)

![Grad-CAM: scratch CNN, most confident correct predictions and mistakes](figures/gradcam_scratch_cnn.png)

**What the heat maps show**

1. **Both encoders look at the bird, not at the frame.** On the correct
   predictions the activation covers the body (chest, flanks, the whole
   silhouette) — the models are not classifying the background.
2. **The ResNet50 spreads its attention, the scratch CNN concentrates it.**
   For the correct predictions the ResNet50's activation is broad and
   structured (Northern Flicker: the whole breast; Parasitic Jaeger: the body
   and the wing), while the scratch CNN's is a compact blob on one small
   region (Black-throated Blue Warbler: the shoulder; Rose-breasted
   Grosbeak: the breast). That is what a local texture cue looks like, and
   it is consistent with the 20-point accuracy gap.
3. **The mistakes look at the wrong evidence.** In the wrong predictions both
   models move to a coarse cue that the confused pair shares: the head (Red-
   bellied Woodpecker → Northern Flicker, Ruby-throated Hummingbird →
   Frigatebird) or the branches behind the bird (Cedar Waxwing → Bohemian
   Waxwing, where the hot region is the branch structure). Fine-grained
   species differ in small details — the bill shape, the wing bars, the eye
   stripe — and a model that reacts to the head cannot see them.
4. **The transfer advantage is visible in the comparison figure.** On the
   Mangrove Cuckoo the scratch encoder predicts a *different cuckoo*
   (Yellow-billed Cuckoo, 0.31) while the ResNet50 classifies it correctly
   (Mangrove Cuckoo, 0.41): the ResNet50's activation covers head and body,
   the scratch's sits on the breast only.

*While writing this section we found a bug in the M1 comparison figure: the
save block sat inside the row loop, so the figure contained only the first
image. It is fixed (`src/visualization/gradcam_report.py`) and the figures
above are regenerated.*

![Grad-CAM comparison](../outputs/figures/gradcam_comparison.png)

*The two M1 encoders on the same four validation images: the input, then the
scratch CNN's heat map, then the ResNet50's.*

![Grad-CAM ResNet50](../outputs/figures/gradcam_resnet50_reg.png)

*ResNet50: the four most confident correct predictions (top) and the four
most confident mistakes (bottom).*

![Grad-CAM scratch CNN](../outputs/figures/gradcam_scratch_cnn.png)

*The scratch CNN on the same protocol.*

---

## 9. Benchmarking

### 9.1 Colorization — published results

| Method | Dataset | PSNR | SSIM | Notes |
|---|---|---:|---:|---|
| Zhang et al. 2016 (Colorful Image Colorization) | ImageNet ctest10k | 21.79 | 0.892 | classifier + refinement, colour class distribution |
| Zhang et al. 2016 | COCO-Stuff | 21.84 | 0.895 | |
| Zhang et al. 2016 | Places205 | 22.58 | 0.921 | |
| NTIRE 2019 challenge, winner (Track 1, no hints) | NTIRE test set | 22.12 | 0.941 | 6 teams competed |
| iColoriT / A-ColViT | CUB-200 | 26.6–31.7 | — | **with colour hints** (1–100 user-provided points) — not comparable to our unconditional setting |
| **Ours (this project)** — unconditional, Lab `L`→`ab`, U-Net on our M1 encoders | **CUB-200 (test split)** | **23.16** | **0.918** | the grayscale input scores **21.23 dB** on the same split; no colour hints, no external data |

Sources: *Image Colorization: A Survey and Dataset* (arXiv:2008.10774),
*NTIRE 2019 Challenge on Image Colorization*, *A-ColViT* (2022).

**How the comparison is fair, and where it is not.** We report the same
metric (RGB PSNR/SSIM) and we also report the grayscale-input baseline, which
is the number that matters for an *unconditional* colorizer: the published
methods above are not unconditional on their datasets either (Zhang et al.
predict the colour distribution, NTIRE's track-1 is unconditional but on a
different dataset with different image statistics), so the absolute values are
comparable only in order of magnitude. The literature itself warns that
PSNR/SSIM on colour images mostly measure luminance — which is exactly why our
grayscale baseline is reported next to every score.

### 9.2 Captioning — published results

| Method | Setup | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|
| MSCOCO source model, no adaptation | CUB-200 | 50.8 | 28.3 | 13.9 | 6.1 | 33.0 |
| DCC (no paired CUB data) | CUB-200 | 68.6 | 47.3 | 31.4 | 21.4 | 46.4 |
| Show, Adapt and Tell (adversarial) | CUB-200 | 91.4 | 73.1 | 51.9 | 32.8 | 58.6 |
| Show, Adapt and Tell, fine-tuned on CUB | CUB-200 | 91.3 | 80.2 | 69.2 | **59.0** | **69.7** |
| CNN+LSTM (Birds-to-Words task) | B2W | — | — | — | 24.9 | 43.2 |
| Neural Naturalist | CUB (single image) | — | — | — | — | 0.43 |
| Human | CUB (single image) | — | — | — | — | 0.47 |
| **Ours (this project)** — frozen M1 ResNet50 + LSTM (512 units), beam 5 | **CUB-200 (test split)** | **91.6** | **82.4** | **74.0** | **65.4** | **74.2** |

Sources: *Show, Adapt and Tell* (Chen et al., 2017), *L2C* (Chen et al.,
2021), *Neural Naturalist* (Forbes et al., 2019).

Again the setups differ: the "Show, Adapt and Tell" fine-tuned row is the
*upper bound of a model trained on paired CUB captions with beam search*, our
model is trained on a frozen encoder with a plain LSTM (now with beam search
as well, ADR-0026, but with an attention-free decoder and no adversarial
training). Our numbers belong next to the "CNN+LSTM" and "Neural Naturalist"
rows, which use the same kind of architecture.

Our BLEU-4 (65.4) sits between the fine-tuned "Show, Adapt and Tell" (59.0)
and its adversarial version (32.8) — but on a **different reference set**: the
literature uses the five most frequent captions per image, we use all ten,
which makes our n-gram precision *easier* to score high. The comparison that
is safe is the one with the constant-caption baseline (section 9.3): our model
is **+7.8 BLEU-4** above it (65.4 against 57.6 on the test split), while the
literature reports a plain CNN+LSTM *below* the "Most Frequent" baseline
(ROUGE-L 0.37 against 0.38). Our decoder is therefore in the same league as
the published plain baselines, and the gap to the adversarially trained
models is the price of the attention-free decoder.

### 9.3 Internal baselines (the ones that matter for this project)

| Baseline | Colorization | Captioning |
|---|---|---|
| Grayscale input (copy the input, predict no colour) | PSNR 21.18 dB, SSIM 0.921 (validation) · 21.23 dB (test) | — |
| M1 scratch encoder | — | val BLEU-4 0.595 (section 4.3) |
| M1 ResNet50 encoder | — | val BLEU-4 0.624 (section 4.3) |
| Trivial baseline: the most frequent training caption | — | BLEU-4 0.565, ROUGE-L 0.692 (validation) · 0.576 / 0.703 (test) |
| **Our final model** | **PSNR 23.16 dB, SSIM 0.918 (test)** | **BLEU-4 0.654, ROUGE-L 0.742 (test)** |

The captioning baseline is not a formality: on this dataset it is **strong**,
and a model that does not beat it has not learned to look at the image. Our
final model beats it by **+7.8 BLEU-4** and **+3.9 ROUGE-L** on the test
split.

---

## 10. Final selection

**The rule (fixed before the runs, ADR-0011).** Every candidate — the two
backbone runs of each task and all twelve tuning trials per task — is ranked
by its **validation** metric (PSNR for colorization, BLEU-4 for captioning).
The winner is the model that is evaluated on the test split. In the round-1
protocol the test split was touched **once per task**, after the winner was
known; §10.1 adds an improvement round and the second, **disclosed**
evaluation that follows it (ADR-0027). The selection is scripted, so the
table below and the evaluated checkpoint cannot disagree:

```bash
PYTHONPATH=. .venv/bin/python scripts/select_final_models.py
bash scripts/run_final_evaluation.sh \
    --colorization <colorization checkpoint> \
    --captioning   <captioning checkpoint>
```

**All candidates, ranked by validation metric** (the winner of each task is
marked; the tuning trials are the grid and the random search of section 5):

<!-- table:final_candidates -->
**colorization** — selection metric: `psnr` (validation)

| Rank | Candidate | Source | PSNR |
|---:|---|---|---:|
| 1 | tuning/random: train.backbone_lr_mult=0.3, train.lr=0.0005769520250036253 **← selected** | random | 23.3355 |
| 2 | improvement/variants: train.lr=0.0003 | improvement:variants | 23.2969 |
| 3 | improvement/variants: train.lr=0.000577 | improvement:variants | 23.2914 |
| 4 | tuning/random: train.backbone_lr_mult=0.1, train.lr=0.0004981590552238295 | random | 23.2475 |
| 5 | Scratch CNN | backbone | 23.2279 |
| 6 | tuning/random: train.backbone_lr_mult=0.1, train.lr=0.0009454147019347428 | random | 23.2029 |
| 7 | tuning/random: train.backbone_lr_mult=0.1, train.lr=0.0007221009559127132 | random | 23.2002 |
| 8 | tuning/grid: train.backbone_lr_mult=0.1, train.lr=0.0001 | grid | 23.1964 |
| 9 | tuning/grid: train.backbone_lr_mult=0.1, train.lr=0.001 | grid | 23.1363 |
| 10 | tuning/random: train.backbone_lr_mult=0.3, train.lr=0.00013431163400862877 | random | 23.1172 |
| 11 | tuning/random: train.backbone_lr_mult=0.3, train.lr=0.0005942320181394982 | random | 23.0959 |
| 12 | tuning/grid: train.backbone_lr_mult=0.3, train.lr=0.0001 | grid | 23.0932 |
| 13 | tuning/grid: train.backbone_lr_mult=0.3, train.lr=0.001 | grid | 23.0627 |
| 14 | improvement/scratch-search: model.decoder_kwargs.base_width=96, train.lr=0.0008 | improvement:scratch-search | 23.0575 |
| 15 | tuning/grid: train.backbone_lr_mult=0.3, train.lr=0.0003 | grid | 23.0290 |
| 16 | improvement/scratch-search: model.decoder_kwargs.base_width=64, train.lr=0.0008 | improvement:scratch-search | 22.9919 |
| 17 | improvement/scratch-search: model.decoder_kwargs.base_width=64, train.lr=0.0005 | improvement:scratch-search | 22.9465 |
| 18 | ResNet50 (M1 checkpoint) | backbone | 22.9425 |
| 19 | tuning/grid: train.backbone_lr_mult=0.1, train.lr=0.0003 | grid | 22.9347 |
| 20 | improvement/scratch-search: model.decoder_kwargs.base_width=96, train.lr=0.0005 | improvement:scratch-search | 22.4462 |

**captioning** — selection metric: `bleu4` (validation)

| Rank | Candidate | Source | BLEU4 |
|---:|---|---|---:|
| 1 | improvement/attention: model.decoder_kwargs.hidden_dim=512, train.lr=0.001 **← selected** | improvement:attention | 0.6432 |
| 2 | improvement/label-smoothing: train.label_smoothing=0.1, train.lr=0.0003 | improvement:label-smoothing | 0.6374 |
| 3 | tuning/grid: model.decoder_kwargs.hidden_dim=512, train.lr=0.0003 | grid | 0.6339 |
| 4 | tuning/random: model.decoder_kwargs.hidden_dim=512, train.lr=0.00040293490202588647 | random | 0.6279 |
| 5 | ResNet50 encoder (M1 checkpoint) | backbone | 0.6239 |
| 6 | tuning/grid: model.decoder_kwargs.hidden_dim=512, train.lr=0.001 | grid | 0.6239 |
| 7 | improvement/label-smoothing: train.label_smoothing=0.2, train.lr=0.0003 | improvement:label-smoothing | 0.6176 |
| 8 | improvement/label-smoothing: train.label_smoothing=0.1, train.lr=0.001 | improvement:label-smoothing | 0.6141 |
| 9 | improvement/attention: model.decoder_kwargs.hidden_dim=1024, train.lr=0.001 | improvement:attention | 0.6097 |
| 10 | tuning/random: model.decoder_kwargs.hidden_dim=512, train.lr=0.0017308560750108767 | random | 0.6090 |
| 11 | improvement/attention: model.decoder_kwargs.hidden_dim=512, train.lr=0.0003 | improvement:attention | 0.6063 |
| 12 | tuning/grid: model.decoder_kwargs.hidden_dim=512, train.lr=0.003 | grid | 0.6014 |
| 13 | improvement/label-smoothing: train.label_smoothing=0.2, train.lr=0.001 | improvement:label-smoothing | 0.5980 |
| 14 | tuning/random: model.decoder_kwargs.hidden_dim=512, train.lr=0.0017826960544184954 | random | 0.5948 |
| 15 | Scratch CNN encoder | backbone | 0.5947 |
| 16 | improvement/attention: model.decoder_kwargs.hidden_dim=1024, train.lr=0.0003 | improvement:attention | 0.5853 |
| 17 | tuning/grid: model.decoder_kwargs.hidden_dim=256, train.lr=0.001 | grid | 0.5717 |
| 18 | tuning/random: model.decoder_kwargs.hidden_dim=256, train.lr=0.0028362441058042294 | random | 0.5715 |
| 19 | tuning/random: model.decoder_kwargs.hidden_dim=256, train.lr=0.00216630286773814 | random | 0.5698 |
| 20 | tuning/grid: model.decoder_kwargs.hidden_dim=256, train.lr=0.0003 | grid | 0.5582 |
| 21 | tuning/random: model.decoder_kwargs.hidden_dim=256, train.lr=0.001494477165671489 | random | 0.5570 |
| 22 | tuning/grid: model.decoder_kwargs.hidden_dim=256, train.lr=0.003 | grid | 0.5476 |

<!-- /table -->

**How large is the noise of that metric?** Ranking the candidates is only
meaningful if the gaps between them are larger than the fluctuation of the
metric itself. Every checkpoint stores the metric of every epoch, so the
fluctuation can be measured: the table compares the **best epoch** of a run
with its **runner-up epoch** (two epochs of the *same* run) and gives the
standard deviation over the last ten epochs.

<!-- table:selection_noise -->
**colorization** — the metric of one run, epoch by epoch

| Candidate | best epoch | runner-up epoch | gap | std (last 10 epochs) |
|---|---:|---:|---:|---:|
| tuning/random: train.backbone_lr_mult=0.3, train.lr=0.0005769520250036253 | 23.3346 dB | 23.2579 dB | 0.077 dB | 0.223 dB |
| tuning/random: train.backbone_lr_mult=0.1, train.lr=0.0004981590552238295 | 23.2471 dB | 23.2051 dB | 0.042 dB | 0.164 dB |
| Scratch CNN | 23.2271 dB | 22.9293 dB | 0.298 dB | 0.940 dB |
| tuning/random: train.backbone_lr_mult=0.1, train.lr=0.0009454147019347428 | 23.2044 dB | 22.9049 dB | 0.299 dB | 0.414 dB |
| tuning/random: train.backbone_lr_mult=0.1, train.lr=0.0007221009559127132 | 23.2007 dB | 22.6943 dB | 0.506 dB | 0.417 dB |
| tuning/grid: train.backbone_lr_mult=0.1, train.lr=0.0001 | 23.1960 dB | 22.7855 dB | 0.410 dB | 0.353 dB |
| tuning/grid: train.backbone_lr_mult=0.1, train.lr=0.001 | 23.1352 dB | 23.1010 dB | 0.034 dB | 0.531 dB |
| tuning/random: train.backbone_lr_mult=0.3, train.lr=0.00013431163400862877 | 23.1157 dB | 22.8433 dB | 0.272 dB | 0.342 dB |
| tuning/random: train.backbone_lr_mult=0.3, train.lr=0.0005942320181394982 | 23.0938 dB | 23.0938 dB | 0.000 dB | 0.000 dB |
| tuning/grid: train.backbone_lr_mult=0.3, train.lr=0.0001 | 23.0932 dB | 22.8647 dB | 0.229 dB | 0.334 dB |
| tuning/grid: train.backbone_lr_mult=0.3, train.lr=0.001 | 23.0618 dB | 22.7551 dB | 0.307 dB | 0.482 dB |
| tuning/grid: train.backbone_lr_mult=0.3, train.lr=0.0003 | 23.0281 dB | 22.7265 dB | 0.302 dB | 0.380 dB |
| ResNet50 (M1 checkpoint) | 22.9424 dB | 22.8735 dB | 0.069 dB | 0.523 dB |
| tuning/grid: train.backbone_lr_mult=0.1, train.lr=0.0003 | 22.9354 dB | 22.7377 dB | 0.198 dB | 0.467 dB |

**captioning** — the metric of one run, epoch by epoch

| Candidate | best epoch | runner-up epoch | gap | std (last 10 epochs) |
|---|---:|---:|---:|---:|
| tuning/grid: model.decoder_kwargs.hidden_dim=512, train.lr=0.0003 | 0.6339 | 0.5833 | 0.051 | 0.050 |
| tuning/random: model.decoder_kwargs.hidden_dim=512, train.lr=0.00040293490202588647 | 0.6279 | 0.5856 | 0.042 | 0.045 |
| ResNet50 encoder (M1 checkpoint) | 0.6239 | 0.5728 | 0.051 | 0.043 |
| tuning/grid: model.decoder_kwargs.hidden_dim=512, train.lr=0.001 | 0.6239 | 0.5728 | 0.051 | 0.043 |
| tuning/random: model.decoder_kwargs.hidden_dim=512, train.lr=0.0017308560750108767 | 0.6090 | 0.5871 | 0.022 | 0.030 |
| tuning/grid: model.decoder_kwargs.hidden_dim=512, train.lr=0.003 | 0.6014 | 0.5484 | 0.053 | 0.031 |
| tuning/random: model.decoder_kwargs.hidden_dim=512, train.lr=0.0017826960544184954 | 0.5948 | 0.5740 | 0.021 | 0.024 |
| Scratch CNN encoder | 0.5947 | 0.5791 | 0.016 | 0.032 |
| tuning/grid: model.decoder_kwargs.hidden_dim=256, train.lr=0.001 | 0.5717 | 0.5432 | 0.029 | 0.025 |
| tuning/random: model.decoder_kwargs.hidden_dim=256, train.lr=0.0028362441058042294 | 0.5715 | 0.5279 | 0.044 | 0.022 |
| tuning/random: model.decoder_kwargs.hidden_dim=256, train.lr=0.00216630286773814 | 0.5698 | 0.5337 | 0.036 | 0.023 |
| tuning/grid: model.decoder_kwargs.hidden_dim=256, train.lr=0.0003 | 0.5582 | 0.5498 | 0.008 | 0.004 |
| tuning/random: model.decoder_kwargs.hidden_dim=256, train.lr=0.001494477165671489 | 0.5570 | 0.5424 | 0.015 | 0.020 |
| tuning/grid: model.decoder_kwargs.hidden_dim=256, train.lr=0.003 | 0.5476 | 0.5346 | 0.013 | 0.018 |
<!-- /table -->

**The justification, in words.**

*Colorization.* The winner is the best random-search trial (learning rate
5.8e-4, backbone multiplier 0.3) at **23.336 dB** — 0.11 dB above the scratch
backbone run and 0.39 dB above the ResNet50 backbone run. The rule picks it,
but the number must be read with the noise table above: **the gap to the
scratch model (0.11 dB) is smaller than the fluctuation inside a single run**
(the scratch run's own last ten epochs have a standard deviation of 0.94 dB,
and its best and second-best epoch differ by 0.30 dB). So the *architecture*
question is settled — a U-Net on a from-scratch encoder is at least as good
as a U-Net on the pretrained ResNet50 — while the *learning rate* found by
the random search is a small, real improvement. We report the winner of the
rule because the rule was fixed before the runs (ADR-0011); we do not claim
that 0.11 dB is a significant difference.

*Captioning.* The winner is a tuning trial with the wide decoder (512 hidden
units) and the small learning rate (3e-4). Here the gaps **are** larger than
the noise: every 512-unit trial scores 0.60–0.63 BLEU-4 and every 256-unit
trial 0.55–0.57, a difference of 0.05–0.08 against a per-run standard
deviation of 0.02–0.05. The decoder width is a real effect; the learning
rate is a mild one. The selected model is also the first model of the project
that clearly beats the trivial "most frequent caption" baseline (BLEU-4
0.565 on the validation split) — the reason is in section 11.7.

**The selected models on the test split** (the first evaluation: the test split
was touched once per task, after the round-1 winners were known):

<!-- table:colorization_test -->
| Model | PSNR (dB) | SSIM | L1 (ab) |
|---|---:|---:|---:|
| **colorize_resnet50_random_t4 (selected)** | **23.16** | **0.918** | **0.090** |
| *Grayscale input (baseline)* | *21.23* | *0.918* | - |
<!-- /table -->

<!-- table:captioning_test -->
| Encoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| **caption_attention_grid_t2 (selected)** | **0.913** | **0.826** | **0.741** | **0.657** | **0.742** |
| *Trivial baseline (most frequent caption)* | *0.874* | *0.771* | *0.673* | *0.576* | *0.703* |
<!-- /table -->

**How the validation numbers held up.** The test scores are close to the
validation scores: PSNR 23.336 → 23.161 (−0.18 dB, less than the noise of the
metric, section 10) and BLEU-4 0.634 → 0.654 (+0.020). The captioning model
even improves a little on the test split, so nothing about the selection was
an artefact of the validation split.

*(the first test evaluation: the test split was touched once per task, after
the round-1 winners were known - ADR-0011. A second, disclosed evaluation
follows the improvement round - §10.1, ADR-0027.)*

### 10.1 The improvement round, and the second test evaluation

**Why an improvement round at all?** The round-1 models were finished, pushed
and evaluated on the test split before any further modelling decision was
made. Three things were still on the table (ADR-0027):

1. the captioning decoder had **no attention** - the literature attributes
   several BLEU points to spatial attention over the encoder's feature map,
   and the report's own limitations section named it as the first thing to
   try next;
2. only **one of the two colourisation backbones** had been tuned - the
   scratch backbone won the backbone comparison on the *untuned* learning
   rate of the base config and never got a search of its own;
3. the colourisation runs **stopped early** (patience 8 on a metric that
   fluctuates by up to 0.94 dB between epochs) and the winner was separated
   from the runner-up by less than that fluctuation.

The improvement round therefore trains four groups of additional candidates -
all of them at the **full budget** (the full train split, the full 30 epochs,
ADR-0002), only the *number* of trials is smaller, because the round tests
four specific ideas instead of searching a space exhaustively:

| round | trials | what it tests |
|---|---:|---|
| `captioning_attention` | 4 | LSTM decoder with **spatial attention** over the encoder's 7×7 feature map (learning rate × decoder width) |
| `captioning_labelsmooth` | 4 | the round-1 decoder with **label smoothing** (learning rate × smoothing) |
| `colorization_scratch` | 4 | the **scratch backbone gets its own search** (learning rate × decoder width) |
| `colorization_variants` | 2 | wider decoder (96 instead of 64 channels) and **longer patience** (15 instead of 8) |

**The candidates of the improvement round, ranked on the validation split**
(the round-1 best is the reference; the selection is still validation-only -
ADR-0011):

<!-- table:improvement_round -->
**colorization** — selection metric: `psnr` (validation)

| Candidate | Round | PSNR | Δ vs. round 1 |
|---|---|---:|---:|
| tuning/random: train.backbone_lr_mult=0.3, train.lr=0.0005769520250036253 | round 1 (best) | 23.3355 | - |
| improvement/variants: train.lr=0.0003 | improvement | 23.2969 | -0.0386 |
| improvement/variants: train.lr=0.000577 | improvement | 23.2914 | -0.0441 |
| improvement/scratch-search: model.decoder_kwargs.base_width=96, train.lr=0.0008 | improvement | 23.0575 | -0.2780 |
| improvement/scratch-search: model.decoder_kwargs.base_width=64, train.lr=0.0008 | improvement | 22.9919 | -0.3437 |
| improvement/scratch-search: model.decoder_kwargs.base_width=64, train.lr=0.0005 | improvement | 22.9465 | -0.3890 |
| improvement/scratch-search: model.decoder_kwargs.base_width=96, train.lr=0.0005 | improvement | 22.4462 | -0.8893 |

**captioning** — selection metric: `bleu4` (validation)

| Candidate | Round | BLEU4 | Δ vs. round 1 |
|---|---|---:|---:|
| tuning/grid: model.decoder_kwargs.hidden_dim=512, train.lr=0.0003 | round 1 (best) | 0.6339 | - |
| improvement/attention: model.decoder_kwargs.hidden_dim=512, train.lr=0.001 | improvement | 0.6432 | +0.0093 |
| improvement/label-smoothing: train.label_smoothing=0.1, train.lr=0.0003 | improvement | 0.6374 | +0.0035 |
| improvement/label-smoothing: train.label_smoothing=0.2, train.lr=0.0003 | improvement | 0.6176 | -0.0162 |
| improvement/label-smoothing: train.label_smoothing=0.1, train.lr=0.001 | improvement | 0.6141 | -0.0198 |
| improvement/attention: model.decoder_kwargs.hidden_dim=1024, train.lr=0.001 | improvement | 0.6097 | -0.0242 |
| improvement/attention: model.decoder_kwargs.hidden_dim=512, train.lr=0.0003 | improvement | 0.6063 | -0.0276 |
| improvement/label-smoothing: train.label_smoothing=0.2, train.lr=0.001 | improvement | 0.5980 | -0.0358 |
| improvement/attention: model.decoder_kwargs.hidden_dim=1024, train.lr=0.0003 | improvement | 0.5853 | -0.0486 |
<!-- /table -->

**The disclosure.** The test split was evaluated a **second** time, on the
winner of the whole study (round 1 + improvement round). This is a deviation
from ADR-0011, and it is stated here instead of being hidden:

- the **decision to run the improvement round** was informed by the *first*
  test evaluation (it was read before the round started), so the second
  number carries a small selection bias - the second evaluation is not a
  clean estimate of an unseen model;
- the **selection itself** was still done on the validation split only; the
  test split had no part in choosing the winner;
- the first evaluation is **archived**, not overwritten
  (`outputs/metrics/final_*_test_round1.json`), and both numbers are shown:

<!-- table:second_test_evaluation -->
**Task 2.1 — colorization (test split)**

| Evaluation | Model | PSNR (dB) | SSIM | L1 (ab) |
|---|---|---:|---:|---:|
| 1st (round 1) | colorize_resnet50_random_t4 | 23.16 | 0.918 | 0.090 |
| **2nd (after the improvement round)** | **colorize_resnet50_random_t4** | **23.16** | **0.918** | **0.090** |

**Task 2.2 — captioning (test split)**

| Evaluation | Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|
| 1st (round 1) | caption_resnet50_grid_t1 | 0.916 | 0.824 | 0.740 | 0.654 | 0.742 |
| **2nd (after the improvement round)** | **caption_attention_grid_t2** | **0.913** | **0.826** | **0.741** | **0.657** | **0.742** |
<!-- /table -->

The models that are shipped are the winners of this second evaluation, so the
numbers in this report, in the archive and in the demo video all describe the
same checkpoints.

---

## 11. Failures and limitations

This section is the most useful part of the report: every failure below was
found by measurement, not by guessing.

### 11.1 More data made the model *worse* (BatchNorm drift)

A one-epoch ResNet50 colorization run on 64 training images scored **19.54 dB
PSNR**; the same run on 512 images scored **11.27 dB** — below the grayscale
baseline. BatchNorm updates its running statistics whenever the module is in
train mode, *even when every parameter is frozen*. Our encoder sees a single
lightness channel, a completely different distribution from the ImageNet RGB
the backbone was pretrained on, so the pretrained statistics were overwritten
within a few hundred steps and the features became noise.

**Fix:** normalization layers without trainable parameters stay in eval mode
(`src/training/norm_utils.py`). After the fix the 512-image run scored 12.25
dB — the remaining damage was the next bug.

### 11.2 The first epoch trained at learning rate 0 (warmup order)

Our first M2 trainers stepped the warm-up scheduler *after* the epoch it
applies to, so epoch 1 ran at `lr = 0`: the decoder never learned anything
and the epoch was spent only updating normalization statistics.

**Fix:** both M2 trainers step the warm-up *before* the epoch, exactly like
the corrected M1 trainer. The same 512-image run then scored **22.04 dB** —
above the 21.18 dB grayscale baseline, as it should be after one epoch.

### 11.3 A resumed run inherited the schedule of the checkpoint

The resume logic restored the whole scheduler state, and that state also
carries the *shape* of the schedule (`T_max`). Resuming a 30-epoch run from a
1-epoch checkpoint restored `T_max=1`, and the cosine schedule oscillated
between the base learning rate and `min_lr` every epoch (measured:
3e-4 → 1e-5 → 3e-4 → 1e-5 …).

**Fix:** `restore_scheduler_progress()` restores only the *progress* of a
schedule (step counter, best value, last learning rates); the shape stays with
the current configuration.

### 11.4 Two CUDA processes on one GPU are 8× slower than one

Running the two colorization runs concurrently (to use the idle memory) gave
**1.3 it/s per job** against **11–17 it/s** for a single job — the data
pipeline alone can feed 173 images/s, so the GPU was the limit and the
time-slicing of two CUDA contexts destroyed the throughput. The experiment
runner therefore runs **one job at a time**.

### 11.5 Other defects found by the end-to-end smoke test

* The captioning collate could not stack variable-length captions
  (`stack expects each tensor to be equal size, but got [13] ... and [14]`) →
  a padding collate was added.
* The caption-sample figure required an `image` key that the pipeline does
  not have (it works on cached embeddings) → the image panel is now optional.
* `--run-name` did not move the output directory, so two runs overwrote each
  other's checkpoints → fixed.
* The tuning spaces used `step` on a log-scaled float, where the step counts
  *points per decade*: the intended 6-cell grid would have exploded into
  40,004 (colorization) and 118,176 (captioning) cells.
* `apply_params` wrote the dotted key `model.decoder_kwargs.hidden_dim` as a
  *flat* key, so the hidden width never reached the model — all six captioning
  trials would have trained the **same** network. Fixed by splitting the key
  on the dots and merging it into the nested config; a regression test covers
  it.
* The searchers re-used the trials that already had a row in the trial CSV,
  but the random search drew its sequence *after* that check, so a resumed
  search would have drawn a different set of parameters than the first
  attempt. The sequence is now drawn before the skip check.
* The M1 Grad-CAM comparison figure contained only its first image: the save
  block was indented inside the row loop (found while writing section 8).

### 11.6 A full tmpfs slowed the experiment matrix down by 15×

The colourization grid search suddenly became 15× slower (30 min per epoch
instead of 2 min) in the middle of the matrix. The cause was not the model:
`/tmp` is a **7.8 GB tmpfs** on this machine, and the test suite (which
trains full-size models and writes their checkpoints) had filled it with
6.5 GB of temporary files. With the tmpfs full, the dataloader workers could
not write their shared memory, and every disk write of the training job
became an error-and-retry.

**Fix:** the tests now run with a temporary directory on the disk
(`scripts/run_tests.sh`) and clean it up afterwards. The lesson is recorded
here because it is easy to misread as "the GPU got slower": the first symptom
was a 6-hour gap between two trials that should have taken 36 minutes.

### 11.7 The trivial captioning baseline beats the cross-entropy-selected model

The evaluation reports a trivial baseline next to the model: the **most
frequent caption of the training split**, used for every image. On our
validation split that single sentence reaches **BLEU-4 0.565 / ROUGE-L 0.692**,
while the checkpoint our first selection rule produced (lowest validation
cross-entropy) reached **BLEU-4 0.480 / ROUGE-L 0.588** — *below* the
baseline.

Two separate things were wrong, and both are fixed:

1. **The selection rule picked the wrong checkpoint.** The cross-entropy and
   BLEU-4 disagree by up to 0.12 within one run (section 7.2), and the
   cross-entropy-selected checkpoint was the one that lost to the baseline.
   The checkpoint is now selected by the validation BLEU-4, the metric we
   actually report (ADR-0025); the cross-entropy keeps stopping the training.
2. **The decoding rule was too greedy.** On the *same* weights, beam search
   adds +0.084 BLEU-4 and +0.124 ROUGE-L (section 7.2), which lifts
   ROUGE-L clearly above the baseline and BLEU-4 to parity with it
   (ADR-0026). The premise behind greedy decoding — that beam search would
   be too expensive to run every epoch — was wrong: on the cached embeddings
   a validation pass costs 0.3 s more with the beam.

**With both fixes the model is above the baseline.** The final model
(the tuning trial with the wide decoder) reaches BLEU-4 0.634 and ROUGE-L
0.71 on the validation split against the baseline's 0.565 / 0.692: the
captioning system now says something *image-specific* better than the most
common sentence of the training split. The margin is +0.07 BLEU-4 — small,
but larger than the fluctuation of the metric inside a run (0.02–0.05,
section 10), and the same order of magnitude as the gap the literature
reports between a plain CNN+LSTM and the constant-caption baseline.

There is a third, deeper reason the baseline is so strong, and it is a
property of the **data**, not of our model: the CUB-200 captions are
formulaic. The most frequent training caption is

> *"this bird has wings that are brown and has a white belly"*

— a template that matches the wording of a large share of the reference sets,
so its n-gram precision is high everywhere. Our model says something
*different* per image, and therefore matches fewer 4-grams: the model's
captions are **longer** than the references (13.7 vs 10.7 words with greedy
decoding) and the brevity penalty is 1.0, so the gap is a pure precision
gap, not a length artefact. The literature sees the same effect: on CUB-200
the "Most Frequent" baseline reaches ROUGE-L 0.38 while a plain CNN+LSTM
reaches 0.37 (Forbes et al. 2019).

What this means for the project: a BLEU number on CUB-200 has to be read
*against* the constant-caption baseline, not against zero. With greedy
decoding and the cross-entropy selection our model was **below** the
baseline; with beam search, the BLEU selection and the wide decoder it is
**above** it, but the margin is small and the metric is volatile, so the
final claim is deliberately modest: our decoder is only slightly better than
saying the most common sentence. The obvious upgrades — an attention over
the feature maps, a reranker, and a discriminator that punishes generic
captions — are the first things we would try with more GPU time.

### 11.8 Limitations

* **One seed.** Every number is a single run with seed 42; no confidence
  intervals. With the GPU budget of one laptop we preferred more trials over
  repeated runs.
* **Colour metrics are weak.** PSNR/SSIM on colour images mostly measure
  luminance (the literature says so explicitly). A chroma-only metric
  (ΔE in Lab) would be a better companion, and is the first thing we would
  add.
* **The colorizer is a single-hypothesis regressor.** It predicts the
  *expected* colour, so for a bird that could be brown or grey it produces a
  muddy average. A classification-based predictor over colour bins (as in
  Zhang et al.) or a generative head would colourise better but cannot be
  scored with PSNR.
* **Captioning is attention-free in the round-1 models.** The decoder sees a
  single pooled vector, so it cannot attend to the bird's parts; an attention
  over the feature maps is the obvious upgrade and the literature shows it is
  worth a few BLEU points. (Beam search is already in, ADR-0026.) The
  improvement round adds exactly that decoder - see §10.1 - so this
  limitation applies to the round-1 models, not to the final one.
* **The encoder is frozen for captioning.** Fine-tuning the encoder jointly
  with the decoder would likely help, but it multiplies the training cost by
  the encoder forward pass and was out of budget (ADR-0015).
* **The test split is evaluated twice, and the second evaluation is
  disclosed.** The improvement round ran *after* the first test evaluation
  had been read, so the second number carries a small selection bias
  (§10.1, ADR-0027). The selection itself stayed on the validation split.
* **The validation metric of the colorizer is noisy.** At lr 3e-4 the
  validation PSNR moves by ±1.5 dB from epoch to epoch (e.g. 22.9 → 20.1 →
  22.7) while the training loss falls smoothly. The scratch run's best epoch
  (16) and its last epoch (24) differ by 0.5 dB, so "best epoch" is partly a
  maximum over noisy snapshots. Every configuration in the tuning protocol is
  measured with the same protocol, so the *comparison* stays fair even though
  the absolute numbers carry a few tenths of a dB of selection noise.
* **The size of that noise is measured, not guessed.** Section 10: the best
  and the second-best epoch of a single run differ by up to 0.51 dB, and the
  standard deviation over the last ten epochs is 0.16–0.94 dB. The gap
  between the best and the worst candidate of the whole colorization study is
  0.40 dB — *smaller* than the fluctuation of a single run. A second seed per
  configuration would be the honest way to resolve it; it did not fit into
  the GPU budget, so we report the spread instead of hiding it.

---

## 12. Team contributions

| Member | Owner | Contribution |
|---|---|---|
| Farida Waleed El Shabrawy (23P0230) | Colorization lead (Task 2.1) | Colorization data pipeline (Lab conversion, rebalanced L1, augmentation), U-Net decoder, `ColorizationTrainer`, PSNR/SSIM/L1 evaluation, the colorization tuning protocol and its results |
| Lara Sherif (23P0379) | Captioning lead (Task 2.2) **and** shared infrastructure | Captioning data pipeline (embedding cache, vocabulary, pair dataset), LSTM decoder, `CaptionTrainer`, BLEU/ROUGE-L, the captioning tuning protocol; plus the shared contracts: the CLI `--task` registry, the task-agnostic tuning, the MLflow tracking, the configs, the README, this report and the final archive |
| Fady Joseph (23P0124) | Shared infrastructure & integration | CLI `--task` dispatcher, M1 encoder reuse, checkpoint config merge, experiment runner, test scripts, packaging, Drive upload, demo video |

*Roles confirmed on 14 Dec 2026 (ADR-0003).*

---

## 13. References

1. R. Zhang, Y. Isola, A. A. Efros. *Colorful Image Colorization.* ECCV 2016.
2. G. Gökhan et al. *NTIRE 2019 Challenge on Image Colorization.* CVPRW 2019.
3. Y. Gao et al. *Image Colorization: A Survey and Dataset.* arXiv:2008.10774, 2020.
4. T. Chen et al. *Show, Adapt and Tell: Adversarial Training of Cross-domain Image Captioner.* AAAI 2017.
5. M. Forbes et al. *Neural Naturalist: Learning to Caption Better than Humans.* EMNLP 2019.
6. T.-Y. Chen et al. *L2C: Describing Visual Differences Needs Semantic Understanding of Individuals.* EACL 2021.
7. C. Wah et al. *The Caltech-UCSD Birds-200-2011 Dataset.* 2011.
8. S. Reed et al. *CUB text descriptions* (via `Multimodal-Fatima/CUB_train`).
9. A. Paszke et al. *PyTorch 2.x.* 2019-.
10. K. Papineni et al. *BLEU.* ACL 2002; C.-Y. Lin. *ROUGE.* 2004.

Internal design records: `docs/adr/0001…0026` (accepted decisions, including
the three restart-semantics findings), `docs/glossary.md`,
`docs/phase2-spike.md` (the measured spike and the GPU-hour budget).
