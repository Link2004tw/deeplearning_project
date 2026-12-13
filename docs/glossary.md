# Glossary (Phase 2 domain terms — sharpened as decisions land)

Terms whose plain meaning collides across tasks; canonical meaning recorded here.

- **Encoder** — ⚠️ overloaded, now split by method (ADR-0008): `forward(x)` =
  pooled vector (M1 classifier, Grad-CAM, captioning input); `feature_maps(x)`
  = stage maps shallow→deep (colorization skips). Same module, two contracts.
- **Stage / feature map** — one ladder rung of an encoder (e.g. ResNet50
  layer1..layer4). `feature_maps` returns post-activation stage outputs.
- **Decoder** — ⚠️ overloaded. Colorization: U-Net upsampling path → `ab` image.
  Captioning: autoregressive sequence model → caption tokens. Never use bare
  "decoder" in specs; say `UnetDecoder` / `CaptionDecoder`.
- **Backbone** — the M1 encoder reused inside an M2 model ("using our trained
  encoder as backbone"). Distinct from a fresh down-path.
- **Best checkpoint** — TBD (ADR-0005): selection metric per task
  (`min val_loss` proposed for colorization).
