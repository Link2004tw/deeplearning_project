#!/usr/bin/env bash
# End-to-end demo of the Milestone 2 system (the script for the demo video).
#
# It runs the three commands a viewer should see:
#   1. train      - a short training run of both tasks,
#   2. evaluate  - the validation metrics of the real (full-budget) models,
#   3. predict   - a colorized image and a generated caption for one photo.
#
# Usage: bash scripts/run_demo.sh [image_path]
#
# The demo trains two *short* runs (3 epochs) so the recording stays short;
# the reported metrics come from the full-budget runs in `outputs/checkpoints`.

set -eu
cd "$(dirname "$0")/.."

PY=.venv/bin/python
IMAGE="${1:-}"
DEMO_EPOCHS="${DEMO_EPOCHS:-3}"

banner() {
  echo
  echo "=============================================================="
  echo "$1"
  echo "=============================================================="
}

banner "Task 2.1 - Colorization: training (${DEMO_EPOCHS} epochs, demo run)"
$PY -m src.cli train --task colorization \
    --config configs/colorization_resnet50.yaml \
    --epochs "$DEMO_EPOCHS" --subset 512 --run-name demo_colorize

banner "Task 2.1 - Colorization: evaluation of the full-budget model"
$PY -m src.cli evaluate --task colorization \
    --config configs/colorization_resnet50.yaml \
    --checkpoint outputs/checkpoints/colorize_resnet50/best.pt \
    --split val

banner "Task 2.2 - Captioning: training (${DEMO_EPOCHS} epochs, demo run)"
$PY -m src.cli train --task captioning \
    --config configs/captioning_resnet50.yaml \
    --epochs "$DEMO_EPOCHS" --subset 512 --run-name demo_caption

banner "Task 2.2 - Captioning: evaluation of the full-budget model"
$PY -m src.cli evaluate --task captioning \
    --config configs/captioning_resnet50.yaml \
    --checkpoint outputs/checkpoints/caption_resnet50/best.pt \
    --split val

if [ -n "$IMAGE" ]; then
  banner "Task 2.1 - Colorization: prediction on $IMAGE"
  $PY -m src.cli predict --task colorization \
      --config configs/colorization_resnet50.yaml \
      --checkpoint outputs/checkpoints/colorize_resnet50/best.pt \
      --image "$IMAGE"

  banner "Task 2.2 - Captioning: prediction on $IMAGE"
  $PY -m src.cli predict --task captioning \
      --config configs/captioning_resnet50.yaml \
      --checkpoint outputs/checkpoints/caption_resnet50/best.pt \
      --image "$IMAGE"
fi

banner "Demo done - the artifacts are in outputs/figures and outputs/metrics"
