#!/usr/bin/env bash
# Optional control: KTO on the unpaired pool (no sampling). Data comes from 00_data.sh.
set -euo pipefail; source "$(dirname "$0")/../env.sh"
RUN=kto-ml-qwen3-4b-lora
halo_launch kto "$RUN.yaml"
CKPT=$(ls -d "$HALO_PRIVATE/checkpoints/$RUN"/checkpoint-* 2>/dev/null | sort -V | tail -1); CKPT=${CKPT:-$HALO_PRIVATE/checkpoints/$RUN}
in_halo python "/workspace/$MLSAFE_IN_HALO/training/halo/scripts/merge_adapter.py" "$(ckpt_name sft-ml)" "/workspace/${CKPT#$HALO_PRIVATE/}" "/workspace/checkpoints/$RUN-merged"
hf upload "$(ckpt_name kto-ml)" "$HALO_PRIVATE/checkpoints/$RUN-merged" --private
