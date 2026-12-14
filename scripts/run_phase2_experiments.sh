#!/usr/bin/env bash
# Phase 2 experiment matrix (Milestone 2).
#
# Order matters:
#   1. the two backbone comparison runs per task (scratch vs pretrained),
#   2. the grid and random tuning protocols,
#   3. the final test evaluation is NOT here - the test split is touched
#      once, after the winners are known (ADR-0011).
#
# Robustness: the matrix runs for many hours, and the environment it runs in
# can be interrupted. Every job therefore
#   * continues from <output_dir>/last.pt when it already exists (--resume),
#   * is skipped when its log shows a finished run,
#   * logs to outputs/logs/phase2/<job>.log.
#
# Concurrency: two jobs at a time. The colorization runs need 1.4-1.8 GB of
# GPU memory each and the captioning runs 0.2 GB (plus up to 2.7 GB while the
# embedding cache is built), so two jobs fit in the 5.69 GB of the RTX 3060.
#
# Usage: bash scripts/run_phase2_experiments.sh [stage]
#        stage in {backbones, colorization-tuning, captioning-tuning, all}

set -u
cd "$(dirname "$0")/.."

PY=.venv/bin/python
LOGDIR=outputs/logs/phase2
MAXJOBS=2
STAGE="${1:-all}"

# Each process gets a few threads instead of one per core: two concurrent
# jobs with 16 threads each oversubscribe the 16 cores badly (load average 53
# during the first attempt) and the data pipeline becomes the bottleneck.
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

mkdir -p "$LOGDIR"

log() { echo "[$(date -Is)] $*" | tee -a "$LOGDIR/runner.log"; }

run_job() {
  # run_job <name> <command...>
  local name="$1"; shift
  local logfile="$LOGDIR/$name.log"

  if grep -q "EXIT_CODE=" "$logfile" 2>/dev/null; then
    log "SKIP  $name (already finished in a previous attempt)"
    return 0
  fi

  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 15; done
  log "START $name"
  (
    "$@" >> "$logfile" 2>&1
    local code=$?
    echo "EXIT_CODE=$code" >> "$logfile"
    log "DONE  $name (exit $code)"
  ) &
}

wait_all() {
  while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep 15; done
}

stage_backbones() {
  log "=== Stage 1: backbone comparison runs (full data, full epochs) ==="
  run_job colorize_scratch $PY -m src.cli train --task colorization \
      --config configs/colorization_scratch.yaml --resume
  run_job colorize_resnet50 $PY -m src.cli train --task colorization \
      --config configs/colorization_resnet50.yaml --resume
  wait_all

  run_job caption_scratch $PY -m src.cli train --task captioning \
      --config configs/captioning_scratch.yaml --resume
  run_job caption_resnet50 $PY -m src.cli train --task captioning \
      --config configs/captioning_resnet50.yaml --resume
  wait_all
}

stage_colorization_tuning() {
  log "=== Stage 2: colorization tuning (grid + random, full budget) ==="
  run_job tune_colorization_grid $PY -m src.cli tune --task colorization \
      --config configs/tuning_colorization_grid.yaml
  run_job tune_colorization_random $PY -m src.cli tune --task colorization \
      --config configs/tuning_colorization_random.yaml
  wait_all
}

stage_captioning_tuning() {
  log "=== Stage 3: captioning tuning (grid + random, full budget) ==="
  run_job tune_captioning_grid $PY -m src.cli tune --task captioning \
      --config configs/tuning_captioning_grid.yaml
  run_job tune_captioning_random $PY -m src.cli tune --task captioning \
      --config configs/tuning_captioning_random.yaml
  wait_all
}

case "$STAGE" in
  backbones) stage_backbones ;;
  colorization-tuning) stage_colorization_tuning ;;
  captioning-tuning) stage_captioning_tuning ;;
  all)
    stage_backbones
    stage_colorization_tuning
    stage_captioning_tuning
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2
    ;;
esac

log "PHASE 2 MATRIX COMPLETE (stage=$STAGE)"
