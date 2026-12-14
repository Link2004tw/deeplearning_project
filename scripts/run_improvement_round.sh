#!/usr/bin/env bash
# Improvement round of Milestone 2 (ADR-0027).
#
# The round-1 models are already trained, selected and evaluated on the test
# split. This script trains the **additional** candidates of the improvement
# round; they are ranked against the round-1 candidates on the **validation**
# split only (scripts/select_final_models.py), and the winner of that ranking
# is the one that gets the second, disclosed test evaluation.
#
# Stages:
#   captioning_attention  - captioning with the spatial attention decoder
#   captioning_labelsmooth- captioning with label smoothing
#   colorization_scratch  - colorization with the scratch backbone (own search)
#   colorization_variants - colorization with a wider decoder + longer patience
#
# Robustness: like the phase-2 matrix runner, every job
#   * continues from <output_dir>/last.pt when it already exists,
#   * is skipped when its log shows a finished run,
#   * logs to outputs/logs/improvement/<job>.log,
#   * is retried up to three times (a search resumes from its trial CSV, so a
#     retry only repeats the trial that did not succeed).
#
# Concurrency: ONE job at a time (two CUDA processes time-slice the GPU
# without MPS and cost ~8x throughput).
#
# Usage: bash scripts/run_improvement_round.sh [stage]
#        stage in {captioning_attention, captioning_labelsmooth,
#                  colorization_scratch, colorization_variants, all}

set -u
cd "$(dirname "$0")/.."

PY=.venv/bin/python
LOGDIR=outputs/logs/improvement
MAXJOBS=1
STAGE="${1:-all}"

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

  if grep -q "EXIT_CODE=0" "$logfile" 2>/dev/null; then
    log "SKIP  $name (already finished in a previous attempt)"
    return 0
  fi

  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 15; done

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

stage_captioning_attention() {
  log "=== Improvement round: captioning with the attention decoder ==="
  run_job tune_captioning_attention $PY -m src.cli tune --task captioning \
      --config configs/tuning_captioning_attention_grid.yaml
  wait_all
}

stage_captioning_labelsmooth() {
  log "=== Improvement round: captioning with label smoothing ==="
  run_job tune_captioning_labelsmooth $PY -m src.cli tune --task captioning \
      --config configs/tuning_captioning_labelsmooth_grid.yaml
  wait_all
}

stage_colorization_scratch() {
  log "=== Improvement round: colorization with the scratch backbone ==="
  run_job tune_colorization_scratch $PY -m src.cli tune --task colorization \
      --config configs/tuning_colorization_scratch_grid.yaml
  wait_all
}

stage_colorization_variants() {
  log "=== Improvement round: colorization variants (wider decoder, patience) ==="
  run_job tune_colorization_variants $PY -m src.cli tune --task colorization \
      --config configs/tuning_colorization_variants_grid.yaml
  wait_all
}

case "$STAGE" in
  captioning_attention) stage_captioning_attention ;;
  captioning_labelsmooth) stage_captioning_labelsmooth ;;
  colorization_scratch) stage_colorization_scratch ;;
  colorization_variants) stage_colorization_variants ;;
  all)
    stage_captioning_attention
    stage_captioning_labelsmooth
    stage_colorization_scratch
    stage_colorization_variants
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2
    ;;
esac

log "IMPROVEMENT ROUND COMPLETE (stage=$STAGE)"
