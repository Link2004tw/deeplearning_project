#!/usr/bin/env bash
# Run the test suite without filling the RAM disk.
#
# The M2 tests train real (full-size) models and write their checkpoints, so
# a test run leaves ~2.4 GB of temporary files behind. On this machine /tmp is
# a 7.8 GB tmpfs: when it is full, the *experiment matrix* slows down by a
# factor of 15 (the dataloader workers cannot write their shared memory) and
# every test that touches the disk fails with ENOSPC.
#
# This script therefore runs pytest with a temporary directory on the disk
# (not on the tmpfs) and removes it afterwards.
#
# Usage: bash scripts/run_tests.sh [pytest arguments]

set -eu
cd "$(dirname "$0")/.."

BASE_TEMP="${PYTEST_BASE_TEMP:-$HOME/.cache/pytest}"
mkdir -p "$BASE_TEMP"

cleanup() {
  rm -rf "$BASE_TEMP"
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  .venv/bin/python -m pytest -q --basetemp="$BASE_TEMP" "$@"
