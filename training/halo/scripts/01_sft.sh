#!/usr/bin/env bash
# Experiments 2 (en) and 3 (ml): LoRA SFT with Halo, merge the adapter, upload the merged model.
# Usage: bash training/halo/scripts/01_sft.sh en|ml     (~40-60 min on one H100 for 30k short rows x 2 epochs)
set -euo pipefail; source "$(dirname "$0")/../env.sh"
COND=${1:?en|ml}; RUN=sft-$COND-qwen3-4b-lora
halo_launch sft "$RUN.yaml"
CKPT=$(ls -d "$HALO_PRIVATE/checkpoints/$RUN"/checkpoint-* 2>/dev/null | sort -V | tail -1); CKPT=${CKPT:-$HALO_PRIVATE/checkpoints/$RUN}
in_halo python "/workspace/$MLSAFE_IN_HALO/training/halo/scripts/merge_adapter.py" "$BASE_MODEL" "/workspace/${CKPT#$HALO_PRIVATE/}" "/workspace/checkpoints/$RUN-merged"
hf upload "$(ckpt_name sft-$COND)" "$HALO_PRIVATE/checkpoints/$RUN-merged" --private
hf upload "$(ckpt_name sft-$COND)-adapter" "$CKPT" --private --exclude "optimizer*" --exclude "rng_state*" --exclude "scheduler.pt" --exclude "trainer_state.json"
echo "merged model: $(ckpt_name sft-$COND)   adapter: $(ckpt_name sft-$COND)-adapter"
