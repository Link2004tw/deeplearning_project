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
cp docs/glossary.md docs/phase2-spike.md "$STAGE/docs/" 2>/dev/null || true
cp configs/*.yaml "$STAGE/" 2>/dev/null || true

# --- the trained models (the final ones; the tuning trials stay local) -----
for checkpoint in \
  outputs/checkpoints/colorize_scratch/best.pt \
  outputs/checkpoints/colorize_resnet50/best.pt \
  outputs/checkpoints/caption_scratch/best.pt \
  outputs/checkpoints/caption_resnet50/best.pt; do
  if [ -f "$checkpoint" ]; then
    cp "$checkpoint" "$STAGE/checkpoints/"
  fi
done

# --- the figures that the report references --------------------------------
for figure in \
  outputs/figures/class_distribution.png \
  outputs/figures/image_stats.png \
  outputs/figures/caption_stats.png \
  outputs/figures/augmentation_examples.png \
  outputs/figures/sample_images.png \
  outputs/figures/colorize_scratch_grid.png \
  outputs/figures/colorize_resnet50_grid.png \
  outputs/figures/caption_scratch_samples.png \
  outputs/figures/caption_resnet50_samples.png; do
  if [ -f "$figure" ]; then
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
echo "  1. upload the checkpoints in $STAGE/checkpoints to Google Drive and"
echo "     paste the share link into $STAGE/LINKED_URLS.txt and the report;"
echo "  2. export docs/report.md to PDF and add it to the archive;"
echo "  3. record the demo video (scripts/run_demo.sh)."
