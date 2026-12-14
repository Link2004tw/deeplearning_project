#!/usr/bin/env bash
# The last steps of Milestone 2, in the order they have to happen.
#
#   1. the two captioning backbone runs are re-run with the rules of
#      ADR-0025 (the checkpoint follows the validation BLEU-4) and ADR-0026
#      (beam search) - the first pair was trained with the old rules;
#   2. the final model of each task is selected on the **validation** split;
#   3. the test split is touched **once per task**, for the winners only;
#   4. the tables, the figures and the PDF of the report are rebuilt.
#
# Usage: bash scripts/finish_phase2.sh
#
# The script is safe to run again: the re-run of the captioning backbones is
# skipped when the log says the job finished, and the selection is rebuilt
# from the artifacts every time.
#
# NOTE: this script belongs to the **round-1** pipeline and it *deletes and
# retrains* the two captioning backbone runs (step 1). The improvement round
# (ADR-0027) has its own script - `scripts/run_improvement_round.sh` - and it
# must not be started with this one.

set -eu
cd "$(dirname "$0")/.."

PY=.venv/bin/python
LOGDIR=outputs/logs/phase2

echo "=== 1. re-run the captioning backbone runs (new decoding + selection rules) ==="
rm -f "$LOGDIR/caption_scratch.log" "$LOGDIR/caption_resnet50.log"
rm -rf outputs/checkpoints/caption_scratch outputs/checkpoints/caption_resnet50
bash scripts/run_phase2_experiments.sh backbones

echo
echo "=== 2. select the final models (validation only) ==="
PYTHONPATH=. $PY scripts/select_final_models.py

echo
echo "=== 3. final test evaluation (once per task) ==="
COLORIZATION=$(PYTHONPATH=. $PY -c "
import json
data = json.load(open('outputs/metrics/final_selection.json'))
print(data['colorization']['checkpoint'])
")
CAPTIONING=$(PYTHONPATH=. $PY -c "
import json
data = json.load(open('outputs/metrics/final_selection.json'))
print(data['captioning']['checkpoint'])
")
bash scripts/run_final_evaluation.sh \
    --colorization "$COLORIZATION" \
    --captioning "$CAPTIONING"

echo
echo "=== 4. rebuild the deliverables ==="
PYTHONPATH=. $PY scripts/selection_noise.py
PYTHONPATH=. $PY scripts/build_report_tables.py
PYTHONPATH=. $PY scripts/export_mlflow_runs.py
PYTHONPATH=. $PY scripts/export_report_pdf.py

echo
echo "Done. The final numbers are in outputs/metrics/final_*_test.json."
