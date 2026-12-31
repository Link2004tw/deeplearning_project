# From Pixels to Language: CUB-200-2011 Classification, Colorization and Captioning

**Live interactive demo:** [link2004tw.github.io/projects/deeplearning-vision-pipeline/](https://link2004tw.github.io/projects/deeplearning-vision-pipeline/) — results explorer: metric charts, colorization before/after, caption and Grad-CAM samples.

Course project for CSE 485 / 488 Deep Learning.

**Status:** all three tasks complete — classification (M1), colorization and captioning (M2). The report is the LaTeX document [`docs/report.tex`](docs/report.tex) (built to `docs/report.pdf`); Milestone 1 handoff results and lightweight weights are in [`handoff/`](handoff/README.md).

## Result highlights

All numbers are held-out test split (5,794 images); models were selected on the
validation split only.

| Task | Headline result |
|---|---|
| Classification (regularised ResNet-50) | **83.81% top-1** · 95.74% top-5 · 83.69% macro-F1 — +32.57 pp over the best scratch CNN |
| Colorization (U-Net on the M1 encoder) | **23.16 dB PSNR** · 0.9184 SSIM — +1.93 dB over the grayscale floor |
| Captioning (spatial-attention LSTM) | **0.6575 BLEU-4** · 0.7416 ROUGE-L — +0.08 BLEU-4 over the trivial baseline |

**Generated captions** — spatial-attention decoder on held-out test samples:

![Captions generated on test samples](docs/figures/caption_attention_test_samples.png)

**Colorization results** — U-Net + frozen ResNet-50 encoder, random test grid:

![Colorization test grid](docs/figures/colorize_resnet50_random_t4_test_grid.png)

**Explainability** — Grad-CAM, scratch CNN vs regularised ResNet-50 on the same images:

![Grad-CAM comparison](docs/figures/gradcam_comparison.png)

---

## Setup

```powershell
python -m venv .venv
& ".venv\Scripts\Activate.ps1"
pip install -r requirements.txt
```

Linux/macOS activation: `source .venv/bin/activate`.

The first CUB run downloads about 1.1 GB:

```powershell
python -c "from src.data.load_data import load_data; tr, te = load_data('data/cub'); print(len(tr), len(te))"
```

Expected: `5994 5794`.

## Training

```powershell
python -m src.cli train --config configs/cls_scratch.yaml
python -m src.cli train --config configs/cls_resnet.yaml
python -m src.cli train --config configs/cls_resnet50.yaml
python -m src.cli train --config configs/cls_resnet50_simple.yaml
python -m src.cli train --config configs/cls_resnet50_reg.yaml
python -m src.cli train --config configs/cls_resnet50_finetune.yaml
```

Windows note: all configs use `num_workers: 0` to avoid worker-spawn memory errors. ResNet50 configs use `batch_size: 4` + `gradient_accumulation_steps: 4` (effective batch 16), `image_size: 224`, and `amp: true` — tuned for a 6 GB GPU. Checkpoints are written to `outputs/checkpoints/<run_name>/best.pt` and `last.pt`.

**Reproducibility and configurable ScratchCNN.** All task loaders are built
through `src/data/dataloader.py`, which seeds the shuffle sampler and Python/NumPy
worker RNGs from the config `seed`. Classification training seeds before model
creation and resets both the global seed and loader stream for every tuning
trial. The residual `scratch_cnn` encoder is configurable through
`model.encoder_kwargs` (`stage_widths`, `blocks_per_stage`, `kernel_size`,
`activation`, `batch_norm`); the defaults in `configs/cls_scratch.yaml` match
the published checkpoint layout, while `configs/cls_scratch_wide.yaml` is a
ready-to-run wider example. Classification checkpoints store the full run
config, and evaluate/predict merge it back so architectural variants rebuild
correctly. EDA now reports exact and perceptual near-duplicate pairs (requires
`imagehash`) and caption diagnostics include `unique_caption_ratio` and
`empty_caption_ratio`.

**Important:** Do not set `freeze_bn: true` for ResNet50 — keeping BatchNorm statistics frozen while the backbone trains collapses activations to 0 (loss pins at `ln(200)`). BN must stay in train mode. This is already handled correctly in all `cls_resnet50*.yaml` configs.

## Evaluation

```powershell
python -m src.cli evaluate --config configs/cls_scratch.yaml --checkpoint outputs/checkpoints/scratch_cnn/best.pt
python -m src.cli evaluate --config configs/cls_resnet50_reg.yaml --checkpoint outputs/checkpoints/resnet50_reg/best.pt
```

Evaluation uses the test split and prints accuracy, top-5 accuracy, macro-F1, and per-class results. It writes `outputs/figures/test_confusion.png`.

## Prediction

```powershell
python -m src.cli predict --config configs/cls_resnet50_reg.yaml --checkpoint outputs/checkpoints/resnet50_reg/best.pt --image path/to/image.jpg
```

Add `--gradcam` to generate a Grad-CAM overlay.

## MLflow

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://127.0.0.1:5000`, then use **Experiments** -> `cub200-classification` (Milestone 1), `cub200-colorization` or `cub200-captioning` (Milestone 2). Every run is tagged with its task (`task=classification|colorization|captioning`). The **Traces** tab is for LLM tracing and will be empty for training runs. `mlflow.db` and `mlruns/` are local and not committed.

---

# Milestone 2: Colorization and Captioning

Both tasks reuse the Milestone 1 data split, the trained encoders and the
tracking setup. Every command takes `--task`; the default is `classification`,
so all Milestone 1 commands above keep working unchanged.

## Task 2.1 - Colorization

**How it works.** The image is converted to CIE Lab: the network receives the
lightness channel `L` and predicts the two opponent channels `ab`. The
encoder is the Milestone 1 backbone (1-channel stem, created by averaging the
pretrained 3-channel weights), its stage feature maps feed a U-Net decoder
with skip connections, and the output is the reconstructed RGB image.

| Piece | Choice |
|---|---|
| Color space | Lab, `L/100` in `[0,1]`, `ab/110` in `[-1,1]` (skimage-compatible) |
| Loss | class-rebalanced L1 on `ab` (inverse-frequency weights per colour bin) |
| Backbones | `scratch_cnn` (from scratch) vs `resnet50` (our Milestone 1 checkpoint, layer4 + decoder trainable) |
| Metrics | PSNR, SSIM, L1 on `ab` - plus the grayscale-input baseline to beat |
| Best checkpoint | highest validation PSNR |

**Training**

```powershell
python -m src.cli train --task colorization --config configs/colorization_scratch.yaml
python -m src.cli train --task colorization --config configs/colorization_resnet50.yaml
```

The ResNet50 config expects the Milestone 1 checkpoint
`outputs/checkpoints/resnet50_reg/best.pt` (it is the backbone initializer);
the scratch config trains its backbone from random init.

**Evaluation** (writes `outputs/metrics/<run>_<split>.json` and a
grayscale | prediction | ground-truth figure)

```powershell
python -m src.cli evaluate --task colorization --config configs/colorization_resnet50.yaml --checkpoint outputs/checkpoints/colorize_resnet50/best.pt --split test
```

**Prediction** (single image; writes `<name>_colorized.png` and `<name>_input.png`)

```powershell
python -m src.cli predict --task colorization --config configs/colorization_resnet50.yaml --checkpoint outputs/checkpoints/colorize_resnet50/best.pt --image path/to/bird.jpg
```

## Task 2.2 - Captioning

**How it works.** The Milestone 1 encoder is **frozen**; its pooled image
vector is precomputed once per split and cached, so only the LSTM decoder is
trained. Training uses all 10 captions per image, inference uses **beam
search**, and the model is selected by the validation BLEU-4 while the
cross-entropy, ROUGE-L and the length statistics are logged every epoch.

| Piece | Choice |
|---|---|
| Visual features | frozen encoder pooled vector (512-d scratch / 2048-d ResNet50), cached |
| Decoder | LSTM, image vector projected to the initial hidden state |
| Captions | all 10 per image; vocabulary built from train captions only |
| Decoding | beam search, size 5, length normalisation `score / length` |
| Metrics | BLEU-1..4 (nltk, multi-reference), ROUGE-L (own implementation), plus the trivial "most frequent caption" baseline and the generated-length statistics |
| Best checkpoint | highest validation BLEU-4 (the reported metric); the cross-entropy stops the training |

**Training** (the first run builds the embedding cache in `outputs/cache/captioning/`)

```powershell
python -m src.cli train --task captioning --config configs/captioning_scratch.yaml
python -m src.cli train --task captioning --config configs/captioning_resnet50.yaml
```

Like the colorization ResNet50 config, the captioning ResNet50 config starts
from the Milestone 1 checkpoint `outputs/checkpoints/resnet50_reg/best.pt`
(the scratch config uses `outputs/checkpoints/scratch_cnn/best.pt`). Both
have to exist before the captioning run - they are produced by the Milestone 1
commands above.

**Evaluation**

```powershell
python -m src.cli evaluate --task captioning --config configs/captioning_resnet50.yaml --checkpoint outputs/checkpoints/caption_resnet50/best.pt --split test
```

**Prediction**

```powershell
python -m src.cli predict --task captioning --config configs/captioning_resnet50.yaml --checkpoint outputs/checkpoints/caption_resnet50/best.pt --image path/to/bird.jpg
```

## Hyperparameter tuning (both tasks)

Grid and random search share the same budget so the comparison is fair.

```powershell
python -m src.cli tune --task colorization --config configs/tuning_colorization_grid.yaml
python -m src.cli tune --task colorization --config configs/tuning_colorization_random.yaml
python -m src.cli tune --task captioning --config configs/tuning_captioning_grid.yaml
python -m src.cli tune --task captioning --config configs/tuning_captioning_random.yaml
```

Trial results land in `outputs/tuning/<task>/` (`*_trials.csv` with one row
per trial, plus the grid-vs-random comparison table and plots).

A trial that already has a row in the trial CSV is not repeated, so an
interrupted search continues where it stopped.

## Reproducing the whole Milestone 2 matrix

```bash
# backbones first, then the two tuning protocols (one job at a time)
bash scripts/run_phase2_experiments.sh all

# the final test evaluation: the test split is touched once per task,
# after the winners are known
bash scripts/run_final_evaluation.sh \
    --colorization outputs/checkpoints/colorize_resnet50/best.pt \
    --captioning   outputs/checkpoints/caption_resnet50/best.pt

# refresh the result tables of the report from the run artifacts
PYTHONPATH=. .venv/bin/python scripts/build_report_tables.py
```

The runner resumes an interrupted run from `last.pt` and skips the jobs that
already finished, so it can be started again after a crash.

## The improvement round (ADR-0027)

After the round-1 models had been selected and evaluated, four groups of
additional candidates were trained: a captioning decoder with **spatial
attention**, captioning with **label smoothing**, a colourisation search for
the **scratch backbone**, and colourisation with a **wider decoder** and a
longer early-stopping patience. Every trial uses the full budget (the full
train split, the full 30 epochs).

```bash
# one stage at a time (or "all"); the runner resumes and skips finished jobs
bash scripts/run_improvement_round.sh captioning_attention
bash scripts/run_improvement_round.sh captioning_labelsmooth
bash scripts/run_improvement_round.sh colorization_scratch
bash scripts/run_improvement_round.sh colorization_variants

# rank the new candidates against the round-1 ones - validation only
PYTHONPATH=. .venv/bin/python scripts/select_improvement.py

# re-select (all candidates, validation only) and evaluate the new winners
# on the test split a second time - the first evaluation is archived, not
# overwritten
PYTHONPATH=. .venv/bin/python scripts/select_final_models.py
bash scripts/run_final_evaluation.sh \
    --colorization outputs/checkpoints/<new colorization winner>/best.pt \
    --captioning   outputs/checkpoints/<new captioning winner>/best.pt

PYTHONPATH=. .venv/bin/python scripts/build_report_latex.py
```

The second test evaluation is **disclosed** in the report (§10.1): the
selection stays on the validation split, but the decision to run the
improvement round was informed by the first test evaluation, so the second
number carries a small selection bias. Both numbers are reported.

## Milestone 2 Results

<!-- table:readme_m2 -->
| Task | Model | Metric | Value | Baseline |
|---|---|---|---:|---|
| Colorization (**final**, test) | colorization winner | psnr | 23.1605 dB | grayscale input: 21.23 dB |
| Captioning (**final**, test) | captioning winner | bleu4 | 0.6575 | trivial baseline: 0.576 BLEU-4 |
| Colorization (validation) | colorize_scratch | psnr | 23.2279 dB | grayscale input: 21.18 dB |
| Colorization (validation) | colorize_resnet50 | psnr | 22.9425 dB | grayscale input: 21.18 dB |
| Captioning (validation) | caption_scratch | bleu4 | 0.5947 | trivial baseline: 0.565 BLEU-4 |
| Captioning (validation) | caption_resnet50 | bleu4 | 0.6239 | trivial baseline: 0.565 BLEU-4 |
<!-- /table -->

*(The table above is generated from the run artifacts by
`scripts/build_report_tables.py`, like the tables in the LaTeX report
[`docs/report.tex`](docs/report.tex); every row is reproduced by the commands in
this file.)*

**The final models** (selected on the validation split only, then evaluated on
the test split — once for the round-1 winners and, after the improvement
round, a second time for the final winners; both evaluations are reported —
ADR-0011, ADR-0027):

| Task | Winner | Configuration |
|---|---|---|
| Colorization | `outputs/checkpoints/colorize_resnet50_random_t4/best.pt` | U-Net on the M1 ResNet50, lr 5.8e-4, backbone lr ×0.3 (the random search) |
| Captioning | `outputs/checkpoints/caption_resnet50_grid_t1/best.pt` | frozen M1 ResNet50 encoder + LSTM (512 hidden units), lr 3e-4 (the grid search) |

Both winners were chosen from 14 candidates per task (two backbone runs plus
twelve tuning trials) by their validation metric; the selection is scripted
(`scripts/select_final_models.py`), so the table above and the evaluated
checkpoint cannot disagree. Section 10 of the report also reports **how
large the noise of the metric is** — for the colorization the gap between the
winner and the simplest model is smaller than the fluctuation inside a single
run, for the captioning the decoder width is a real effect.

The full report — including the literature comparison, the failure analysis
and the final model selection — is [`docs/report.pdf`](docs/report.pdf)
(source: [`docs/report.tex`](docs/report.tex)).

---

## Milestone 1 Results

| Model | Best epoch | Val acc | Test acc | Test top-5 | Notes |
|---|---:|---:|---:|---:|---|
| Scratch CNN (handoff, 20 ep) | 19 | 7.67% | 7.06% | 24.20% | Handoff baseline |
| Scratch CNN (SGD recipe, Nov 17) | 94 | 44.83% | 49.65% | 78.24% | |
| Scratch CNN (regularized, current) | 90 | 50.83% | 51.24% | 80.29% | |
| ResNet18 | 13 | 72.00% | 71.49% | 91.32% | |
| ResNet50 (baseline, SGD) | — | 68.67% | — | — | `cls_resnet50.yaml`, best run `bb506374` |
| ResNet50 (simple, AdamW) | — | 79.00% | — | — | `cls_resnet50_simple.yaml`, best run `5ebced6d` |
| ResNet50 (regularized, AdamW) | — | **83.00%** | — | — | `cls_resnet50_reg.yaml`, best run `e4f81fbf`, epoch 33 |

The current scratch recipe adds random erasing (0.25), label smoothing (0.1), mixup (0.2), weight decay 1e-3, dropout 0.4, 5-epoch warmup, and milder augmentation (rotation 15°, crop scale 0.6). It cut the train/val gap from 26.8 to 6.9 points (57.7% train vs 50.8% val at the best epoch).

See [`handoff/README.md`](handoff/README.md) for run IDs, test metrics, configs, logs, figures, and inference-only weights (Scratch CNN and ResNet18 handoff bundle).

**ResNet50 note:** Validation metrics above come from MLflow runs in `mlflow.db` and checkpoint metadata in `outputs/checkpoints/resnet50_*/best.pt`. No test-split evaluation has been run/logged for ResNet50 yet — there are no ResNet50 entries in `handoff/logs/` or `outputs/logs/`. To get test numbers, run:

```powershell
python -m src.cli evaluate --config configs/cls_resnet50_reg.yaml --checkpoint outputs/checkpoints/resnet50_reg/best.pt
```

### Classification tuning (Task 1)

Grid and random search over `train.lr` and `data.batch_size` of the scratch
CNN, same budget for both (6 trials each):

```powershell
python -m src.cli tune --config configs/tuning_grid.yaml
python -m src.cli tune --config configs/tuning_random.yaml
```

Trials, plots and the comparison land in `outputs/tuning/classification/`;
`scripts/build_report_tables.py` turns them into the
`classification_tuning{,_summary}.tex` tables the report includes.

## Layout

```
configs/            run configs (classification + colorization + captioning + tuning)
docs/               design ADRs, glossary, spike report and the project report
handoff/            Milestone 1 handoff bundle (metrics, weights, figures, logs)
notebooks/          experiments only, no library code
scripts/            experiment matrix, final evaluation, report tables, benchmarks
src/data/           dataset, transforms, EDA, Lab pipeline, captioning pipeline
src/models/         BaseEncoder, ImageClassifier, encoder registry, U-Net, caption decoder
src/training/       Trainer, ColorizationTrainer, CaptionTrainer, experiment tracking
src/evaluation/     prediction and metrics (classification, colorization, captioning)
src/pipelines/      train/evaluate/predict orchestration per task
src/tuning/         grid and random search
src/visualization/  plots, Grad-CAM, colorization grid, caption samples
src/cli.py          CLI entry point (--task registry)
tests/              fakes and unit tests
outputs/            figures, checkpoints, logs, tuning results (not committed)
```

## Documentation helpers

These are **not** needed to train or evaluate the models; they build the
deliverables of the report.

```bash
# the test suite (the temporary directory is kept off the RAM disk - a full
# /tmp slows the experiment matrix down by 15x)
bash scripts/run_tests.sh
# (re)draw the two architecture diagrams referenced by docs/report.tex
# (committed; only needed if the architecture changes)
PYTHONPATH=. .venv/bin/python scripts/make_architecture_figures.py
# refresh the Markdown results table in this README from the run artifacts
PYTHONPATH=. .venv/bin/python scripts/build_report_tables.py
# build the LaTeX report PDF (needs pdflatex + bibtex): regenerates the LaTeX
# tables, mirrors them into docs/outputs/tables/, then compiles report.tex.
# The figure PNGs in docs/figures/ and the generated EDA plots in
# outputs/figures/ must exist first.
PYTHONPATH=. .venv/bin/python scripts/build_report_latex.py

# export the MLflow runs (the "screenshots/exports" of the tracking section)
PYTHONPATH=. .venv/bin/python scripts/export_mlflow_runs.py

# rebuild the training-curve figures of a finished run from its checkpoint
PYTHONPATH=. .venv/bin/python scripts/rebuild_curves.py

# how much the validation metric fluctuates inside a single run (the noise
# of the final selection)
PYTHONPATH=. .venv/bin/python scripts/selection_noise.py

# Grad-CAM figures of the two Milestone 1 encoders
PYTHONPATH=. .venv/bin/python scripts/make_gradcam_report.py

# the submission archive (the team number decides the name: TeamXX.zip)
bash scripts/package_submission.sh <team_number>
```
