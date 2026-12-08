#!/usr/bin/env bash
# Copy this repo into the private Halo copy as competition/multilingual-safety/ (code, configs, eval; no results,
# no venv, no full eval data). The judges run everything from that checkout, so this is what gets submitted.
#   bash training/halo/scripts/sync_to_halo.sh [--with-submission]   # also copies submission/* over competition/, keeping base_commit
set -euo pipefail; source "$(dirname "$0")/../env.sh"
DEST="$HALO_PRIVATE/$MLSAFE_IN_HALO"; mkdir -p "$DEST"
rsync -a --delete --exclude .git --exclude .venv --exclude '*.egg-info' --exclude __pycache__ --exclude results \
  --exclude 'data/eval/*.parquet' --exclude data/eval_hub --exclude 'data/train/*.jsonl' --exclude review \
  --include 'data/train/halo/***' "$MLSAFE_REPO/" "$DEST/"
if [ "${1:-}" = "--with-submission" ]; then
  base=$(grep '^base_commit:' "$HALO_PRIVATE/competition/submission.yaml")
  sed "s|^base_commit:.*|$base|" "$MLSAFE_REPO/training/halo/submission/submission.yaml" > "$HALO_PRIVATE/competition/submission.yaml"
  cp "$MLSAFE_REPO/training/halo/submission/SUBMISSION.md" "$HALO_PRIVATE/competition/SUBMISSION.md"
fi
echo "synced -> $DEST"; (cd "$HALO_PRIVATE" && git status --short | head -20)
