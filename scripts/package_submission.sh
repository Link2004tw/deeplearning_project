#!/usr/bin/env bash
# Assemble the final submission archive (the "TeamXX.zip" deliverable).
#
# The archive contains everything the LMS upload needs:
#   README.md, requirements.txt, the report, the trained checkpoints,
#   the key figures, the metrics and the tuning results.
#
# Usage: bash scripts/package_submission.sh <team_number> [output_dir]
#        bash scripts/package_submission.sh 07
#
# The Google Drive link and the GitHub link are printed at the end: upload the
# checkpoints to Drive separately (they are too large for the archive) and put
# the share link into the report and into LINKED_URLS.txt.

set -eu
cd "$(dirname "$0")/.."

PY=.venv/bin/python
TEAM="${1:-}"
OUTDIR="${2:-outputs/submission}"

if [ -z "$TEAM" ]; then
  echo "Usage: bash scripts/package_submission.sh <team_number> [output_dir]" >&2
  exit 2
fi

STAGE="$OUTDIR/Team$TEAM"
rm -rf "$STAGE"
mkdir -p "$STAGE"/{docs,figures,metrics,tuning,checkpoints}

# --- code and documentation -------------------------------------------------
cp README.md requirements.txt "$STAGE/"
cp docs/report.md "$STAGE/docs/"
cp docs/report.pdf "$STAGE/docs/" 2>/dev/null || true
cp docs/glossary.md docs/phase2-spike.md "$STAGE/docs/" 2>/dev/null || true
cp docs/mlflow_runs.md docs/mlflow_runs.csv "$STAGE/docs/" 2>/dev/null || true
cp configs/*.yaml "$STAGE/" 2>/dev/null || true

# --- the trained models ------------------------------------------------------
# The archive gets the **slim** (weights-only) copies of the two final
# winners: the full training checkpoints carry the optimizer state and are
# 2-3 times larger - they go to the Google Drive link instead.
# Every checkpoint keeps its run name: they are all called "best.pt".
copy_checkpoint() {
  checkpoint="$1"
  [ -f "$checkpoint" ] || return 0
  run="$(basename "$(dirname "$checkpoint")")"
  cp "$checkpoint" "$STAGE/checkpoints/${run}_best.pt"
}

# The winners of the tuning protocols (if they are not one of the backbones).
# Only the *selected* winners are copied - the other trials stay local.
if [ -f outputs/metrics/final_selection.json ]; then
  for checkpoint in $(grep -o '"checkpoint": "[^"]*"' outputs/metrics/final_selection.json \
      | sed -E 's/.*"([^"]*)"/\1/'); do
    copy_checkpoint "$checkpoint"
  done
fi

# Slim (weights-only) copies of the two final winners.
if ! PYTHONPATH=. $PY scripts/export_final_weights.py "$STAGE/checkpoints"; then
  echo "  (no selection yet - run scripts/select_final_models.py first)" >&2
fi

# --- the figures that the report references --------------------------------
# The list comes from the report itself, so the archive always contains
# exactly the figures the report shows.
grep -oE '!\[[^]]*\]\([^)]+\)' docs/report.md \
  | sed -E 's/.*\(([^)]+)\)/\1/' \
  | while read -r figure; do
      if [ -f "docs/$figure" ]; then
        cp "docs/$figure" "$STAGE/figures/"
      elif [ -f "$figure" ]; then
        cp "$figure" "$STAGE/figures/"
      fi
    done

# --- the metrics and the tuning results ------------------------------------
cp outputs/metrics/*.json "$STAGE/metrics/" 2>/dev/null || true
if [ -d outputs/tuning ]; then
  cp -r outputs/tuning/. "$STAGE/tuning/" 2>/dev/null || true
fi

cat > "$STAGE/LINKED_URLS.txt" <<'EOF'
Google Drive (all trained models): <paste the share link here>
GitHub repository:                  <paste the repository link here>
Project report (PDF):              <paste the Drive link of the PDF here>
EOF

ARCHIVE="$OUTDIR/Team$TEAM.zip"
(cd "$OUTDIR" && zip -qr "Team$TEAM.zip" "Team$TEAM")

echo "Archive: $ARCHIVE"
echo "Size:    $(du -h "$ARCHIVE" | cut -f1)"
echo
echo "Still to do by hand:"
echo "  1. upload the FULL training checkpoints (outputs/checkpoints/) to"
echo "     Google Drive and paste the share link into $STAGE/LINKED_URLS.txt"
echo "     and into the report;"
echo "  2. record the demo video (scripts/run_demo.sh)."
if [ ! -f "$STAGE/docs/report.pdf" ]; then
  echo "  3. export the report PDF (scripts/export_report_pdf.py) and add it"
fi
