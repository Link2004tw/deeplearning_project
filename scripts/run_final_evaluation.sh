#!/usr/bin/env bash
# Final evaluation of the two M2 tasks.
#
# The test split is touched **once per task**, after the winners are known
# (ADR-0011). The script evaluates the two winning checkpoints and writes the
# metrics JSON + the comparison figures.
#
# The checkpoint carries the configuration it was trained with, so the config
# file that is passed here only has to exist - the model is always rebuilt the
# way the winner was trained (a tuning trial can change the backbone or the
# decoder width).
#
# Usage:
#   bash scripts/run_final_evaluation.sh \
#       --colorization outputs/checkpoints/colorize_resnet50/best.pt \
#       --captioning   outputs/checkpoints/caption_resnet50/best.pt
#
# With no arguments it falls back to the default run names of the two
# backbones (the winners are usually one of them).

set -eu
cd "$(dirname "$0")/.."

PY=.venv/bin/python
COLORIZATION_CHECKPOINT="outputs/checkpoints/colorize_resnet50/best.pt"
CAPTIONING_CHECKPOINT="outputs/checkpoints/caption_resnet50/best.pt"

while [ $# -gt 0 ]; do
  case "$1" in
    --colorization)
      COLORIZATION_CHECKPOINT="$2"
      shift 2
      ;;
    --captioning)
      CAPTIONING_CHECKPOINT="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

for checkpoint in "$COLORIZATION_CHECKPOINT" "$CAPTIONING_CHECKPOINT"; do
  if [ ! -f "$checkpoint" ]; then
    echo "Checkpoint not found: $checkpoint" >&2
    exit 1
  fi
done

echo "=== Task 2.1: colorization - final test evaluation ==="
$PY -m src.cli evaluate --task colorization \
    --config configs/colorization_resnet50.yaml \
    --checkpoint "$COLORIZATION_CHECKPOINT" \
    --split test

echo
echo "=== Task 2.2: captioning - final test evaluation ==="
$PY -m src.cli evaluate --task captioning \
    --config configs/captioning_resnet50.yaml \
    --checkpoint "$CAPTIONING_CHECKPOINT" \
    --split test

# The metrics of the winners also get a canonical name, so the report tables
# do not depend on which run won.
copy_if_present() {
  if [ -f "$1" ]; then
    cp "$1" "$2"
    echo "  $1 -> $2"
  fi
}

# The improvement round (ADR-0027) evaluates the test split a second time.
# The first evaluation is archived before it is overwritten, so the report can
# show both numbers.
archive_round1() {
  if [ -f "$1" ] && [ ! -f "$2" ]; then
    cp "$1" "$2"
    echo "  $1 -> $2 (archived first test evaluation)"
  fi
}

archive_round1 "outputs/metrics/final_colorization_test.json" \
               "outputs/metrics/final_colorization_test_round1.json"
archive_round1 "outputs/metrics/final_captioning_test.json" \
               "outputs/metrics/final_captioning_test_round1.json"

COLORIZATION_METRICS="outputs/metrics/$(basename "$(dirname "$COLORIZATION_CHECKPOINT")")_test.json"
CAPTIONING_METRICS="outputs/metrics/$(basename "$(dirname "$CAPTIONING_CHECKPOINT")")_test.json"
copy_if_present "$COLORIZATION_METRICS" "outputs/metrics/final_colorization_test.json"
copy_if_present "$CAPTIONING_METRICS" "outputs/metrics/final_captioning_test.json"

echo
echo "=== Report tables ==="
PYTHONPATH=. $PY scripts/build_report_tables.py
