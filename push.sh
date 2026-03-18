#!/usr/bin/env bash
set -euo pipefail

# ========= CONFIG =========
REMOTE_USER="cbetancu"
REMOTE_HOST="129.100.118.49"
REMOTE_PORT="22027"
REMOTE_BASE="/imaging/cbetancur/reconfree-diffusion-ad"

# Put the things you want to sync here (relative to where you run the script).
# Add/remove entries as you like.
INCLUDE_ITEMS=(
  "src/"
  "config.yaml"
  "experiments"
  "create_calibration_dataset.py"
  "mvtec_splits"
)

EXCLUDES=(
  ".git/"
  ".DS_Store"
  "__pycache__/"
  "*.pyc"
  ".venv/"
  "venv/"
  "build/"
  "dist/"
  ".idea/"
  ".vscode/"
  "dataset"
  "study_notes"
  ".gitignore"
  "README.md"
  "proposal"
)

# ========= SCRIPT =========
ROOT_DIR="$(pwd)"

# Build rsync --exclude args
EXCLUDE_ARGS=()
for e in "${EXCLUDES[@]}"; do
  EXCLUDE_ARGS+=( "--exclude=$e" )
done

# Validate include items exist (fail fast if you typo one)
for item in "${INCLUDE_ITEMS[@]}"; do
  if [[ ! -e "$ROOT_DIR/$item" ]]; then
    echo "ERROR: Include item not found: $item"
    echo "Fix INCLUDE_ITEMS in this script or create the path."
    exit 2
  fi
done

REMOTE="${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_BASE}/"

echo "Syncing from: $ROOT_DIR"
echo "Syncing to  : $REMOTE"
echo "Includes    : ${INCLUDE_ITEMS[*]}"
echo "Excludes    : ${EXCLUDES[*]}"
echo

rsync -av \
  -e "ssh -p ${REMOTE_PORT}" \
  "${EXCLUDE_ARGS[@]}" \
  "${INCLUDE_ITEMS[@]}" \
  "$REMOTE"
