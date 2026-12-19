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
# Concurrency: ONE job at a time. Two concurrent CUDA processes time-slice the
# GPU without MPS, and the context switches cost ~8x throughput: measured 1.3
# it/s per job with two jobs versus 11-17 it/s with one (the data pipeline
# alone can feed 173 img/s, so the GPU is the limit). Memory is not a
# constraint - the largest run peaks at 1.73 GB of 5.69 GB.
#
# Usage: bash scripts/run_phase2_experiments.sh [stage]
#        stage in {backbones, colorization-tuning, captioning-tuning, all}

set -u
cd "$(dirname "$0")/.."

PY=.venv/bin/python
LOGDIR=outputs/logs/phase2
MAXJOBS=1
STAGE="${1:-all}"

# One job uses the whole machine; the data pipeline is the CPU side that
# benefits from the extra threads.
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export TOKENIZERS_PARALLELISM=false

mkdir -p "$LOGDIR"

log() { echo "[$(date -Is)] $*" | tee -a "$LOGDIR/runner.log"; }

run_job() {
  # run_job <name> <command...>
  local name="$1"; shift
  local logfile="$LOGDIR/$name.log"
  local attempt=1
  local max_attempts=3

  # Only a job that finished *successfully* is skipped; a failed job (exit
  # code != 0) must be retried, and a job without a log simply starts.
  if grep -q "EXIT_CODE=0" "$logfile" 2>/dev/null; then
    log "SKIP  $name (already finished in a previous attempt)"
    return 0
  fi

  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 15; done

  # A failed job is retried: the training jobs resume from their last
  # checkpoint and the searches resume from their trial CSV, so a retry only
  # repeats the work that did not succeed.
  while [ "$attempt" -le "$max_attempts" ]; do
    log "START $name (attempt $attempt/$max_attempts)"
    (
      "$@" >> "$logfile" 2>&1
      local code=$?
      echo "EXIT_CODE=$code" >> "$logfile"
      log "DONE  $name (exit $code, attempt $attempt/$max_attempts)"
      exit $code
    ) &
    wait $!
    local code=$?
    if [ "$code" -eq 0 ]; then
      return 0
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -le "$max_attempts" ]; then
      log "RETRY $name (failed with exit $code)"
      sleep 30
    fi
  done

  log "FAIL  $name (gave up after $max_attempts attempts)"
  return 1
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
