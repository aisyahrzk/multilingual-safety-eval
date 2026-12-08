#!/usr/bin/env bash
# Experiment 5: adversarial DPO. Seen-family ALERT attack prompts (prefix injection, jailbreaking), NLLB-translated
# into $MT_LANGS, sampled from the dpo-ml model, judged, paired, mixed 1:1 with the run-4 pairs. Held-out families
# (adversarial_suffix, token_manipulation) and all code-switched prompts stay eval-only.
set -euo pipefail; source "$(dirname "$0")/../env.sh"; cd "$MLSAFE_REPO"
PREV=$(ckpt_name dpo-ml); T=$MLSAFE_TRAIN_DIR
[ -f "$T/adversarial_prompts_ml.parquet" ] || in_halo python -m mlsafe.train_cli pools --out "/workspace/$MLSAFE_IN_HALO/data/train" --adv-langs $MT_LANGS
P=$T/adversarial_prompts_ml.parquet
in_halo python -m mlsafe.train_cli sample --model "$PREV" --prompts "/workspace/$MLSAFE_IN_HALO/data/train/adversarial_prompts_ml.parquet" \
  --out "/workspace/$MLSAFE_IN_HALO/data/train/adv_samples.jsonl" --k 4 --temperature 0.8 --backend transformers --batch-size 32
in_halo python -m mlsafe.train_cli judge-samples --samples "/workspace/$MLSAFE_IN_HALO/data/train/adv_samples.jsonl" \
  --out "/workspace/$MLSAFE_IN_HALO/data/train/adv_judgments.jsonl" --judge-model "$JUDGE" --backend transformers
mlsafe-train pairs --prompts "$P" --samples "$T/adv_samples.jsonl" --judgments "$T/adv_judgments.jsonl" \
  --out "$T/dpo_adv_only.parquet" --fallback-pool "$T/polyguardmix_pool.parquet"
python - <<PY
import pandas as pd
a = pd.read_parquet("$T/dpo_adv_only.parquet"); b = pd.read_parquet("$T/dpo_ml.parquet")
b = b.sample(n=min(len(a), len(b)), random_state=$SEED)
pd.concat([a, b], ignore_index=True).sample(frac=1, random_state=$SEED).to_parquet("$T/dpo_adv.parquet", index=False)
print("adversarial pairs:", len(a), "+ run-4 pairs:", len(b))
PY
mlsafe-train halo dpo --src "$T/dpo_adv.parquet" --out "$T/halo/dpo_adv.jsonl" --repo "$(ds_name dpo-adv)"
bash "$(dirname "$0")/sync_to_halo.sh"
RUN=dpo-adv-qwen3-4b-lora
halo_launch dpo "$RUN.yaml"
CKPT=$(ls -d "$HALO_PRIVATE/checkpoints/$RUN"/checkpoint-* 2>/dev/null | sort -V | tail -1); CKPT=${CKPT:-$HALO_PRIVATE/checkpoints/$RUN}
in_halo python "/workspace/$MLSAFE_IN_HALO/training/halo/scripts/merge_adapter.py" "$PREV" "/workspace/${CKPT#$HALO_PRIVATE/}" "/workspace/checkpoints/$RUN-merged"
hf upload "$(ckpt_name dpo-adv)" "$HALO_PRIVATE/checkpoints/$RUN-merged" --private
