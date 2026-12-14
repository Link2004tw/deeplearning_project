# Glossary (Phase 2 domain terms — sharpened as decisions land)

Terms whose plain meaning collides across tasks; canonical meaning recorded here.

- **Encoder** — ⚠️ overloaded, now split by method (ADR-0008): `forward(x)` =
  pooled vector (M1 classifier, Grad-CAM, captioning input); `feature_maps(x)`
  = stage maps shallow→deep (colorization uses them). Same module, two
  contracts.
- **Stage / feature map** — one ladder rung of an encoder (e.g. ResNet50
  layer1..layer4). `feature_maps` returns post-activation stage outputs.
- **Decoder** — ⚠️ overloaded. Colorization: U-Net upsampling path → `ab`
  image. Captioning: autoregressive sequence model → caption tokens. Never use
  bare "decoder" in specs; say `UnetDecoder` / `CaptionDecoder`.
- **Backbone** — the M1 encoder reused inside an M2 model ("using our trained
  encoder as backbone"). Distinct from a fresh
  down-path.
- **Best checkpoint (`best.pt`)** — the epoch that gets *reported* and
  *evaluated*. Colorization: the best validation **PSNR** (ADR-0014).
  Captioning: the best validation **BLEU-4** (ADR-0025); the cross-entropy
  stops the training but does not choose the checkpoint.
- **Monitor vs. selection metric** — the *monitor* is the metric the early
  stopping watches (`early_stopping.monitor`, colourization: PSNR, captioning:
  cross-entropy). The *selection metric* (`train.select_metric`) chooses the
  checkpoint that is kept. They are the same by default and can differ.
- **Trivial captioning baseline** — the most frequent training caption,
  predicted for every image. The standard "does the model look at the image?"
  test (Forbes et al. 2019). On our validation split it reaches BLEU-4 0.565 /
  ROUGE-L 0.692 — a captioning result below it is not a result.
- **Brevity penalty** — the factor `exp(1 − ref_len/hyp_len)` (≤ 1) that
  corpus BLEU multiplies its n-gram precisions with when the generated
  captions are shorter than the references. Reported with every captioning
  evaluation (`mean_generated_length`, `brevity_penalty`).
- **Grayscale baseline** — the PSNR/SSIM of the *uncolourized* input. The
  number a colorizer must beat (21.18 dB / 0.921 SSIM on our validation
  split).
- **Grayscale/color pair** — one training image: the input is its lightness
  channel `L`, the target is its chromatic channels `ab` (ADR-0009 units:
  `L/100`, `ab/110`).
- **Full-budget trial** — a tuning trial trained on the full training split
  for the full epoch budget of its base config (ADR-0002). Only the *number*
  of trials was reduced, never the epochs.
- **Validation-only selection** — every decision (checkpoint, backbone,
  hyper-parameters) is made on the validation split; the test split is
  evaluated once per final model (ADR-0011).
- **Restart semantics** — what a resumed run inherits: the model, the
  optimiser and the *progress* of the schedule, never the schedule's shape
  (ADR-0024).
