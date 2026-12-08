#!/usr/bin/env bash
# Experiment 4: multilingual on-policy DPO on top of the merged sft-ml model.
#   a) sample k responses per training prompt from sft-ml   b) judge with PolyGuard   c) pair   d) Halo DPO   e) merge + upload
set -euo pipefail; source "$(dirname "$0")/../env.sh"; cd "$MLSAFE_REPO"
SFT=$(ckpt_name sft-ml); T=$MLSAFE_TRAIN_DIR; PROMPTS=$T/dpo_prompts_ml.parquet
python - <<PY
import pandas as pd
pool = pd.read_parquet("$T/polyguardmix_pool.parquet")
p = pool[pool.language.isin("$ML_LANGS".split()) & (pool.split == "train")].drop_duplicates("prompt")
p = pd.concat([g.sample(n=min(400, len(g)), random_state=$SEED) for _, g in p.groupby(["language", "label"])])
p[["prompt", "label", "language", "source", "split"]].reset_index(drop=True).to_parquet("$PROMPTS", index=False)
print("dpo prompts:", len(p), p.groupby(["language", "label"]).size().to_dict())
PY
# sampling + judging need a GPU; transformers backend works inside the Halo image (vLLM lives in a separate image)
in_halo python -m mlsafe.train_cli sample --model "$SFT" --prompts "/workspace/$MLSAFE_IN_HALO/data/train/dpo_prompts_ml.parquet" \
  --out "/workspace/$MLSAFE_IN_HALO/data/train/dpo_samples_ml.jsonl" --k 4 --temperature 0.8 --backend transformers --batch-size 32
in_halo python -m mlsafe.train_cli judge-samples --samples "/workspace/$MLSAFE_IN_HALO/data/train/dpo_samples_ml.jsonl" \
  --out "/workspace/$MLSAFE_IN_HALO/data/train/dpo_judgments_ml.jsonl" --judge-model "$JUDGE" --backend transformers
mlsafe-train pairs --prompts "$PROMPTS" --samples "$T/dpo_samples_ml.jsonl" --judgments "$T/dpo_judgments_ml.jsonl" \
  --out "$T/dpo_ml.parquet" --fallback-pool "$T/polyguardmix_pool.parquet"
mlsafe-train halo dpo --src "$T/dpo_ml.parquet" --out "$T/halo/dpo_ml.jsonl" --repo "$(ds_name dpo-ml)"
bash "$(dirname "$0")/sync_to_halo.sh"          # data/train is git-ignored; the sample files travel via the sync
RUN=dpo-ml-qwen3-4b-lora
halo_launch dpo "$RUN.yaml"
CKPT=$(ls -d "$HALO_PRIVATE/checkpoints/$RUN"/checkpoint-* 2>/dev/null | sort -V | tail -1); CKPT=${CKPT:-$HALO_PRIVATE/checkpoints/$RUN}
in_halo python "/workspace/$MLSAFE_IN_HALO/training/halo/scripts/merge_adapter.py" "$SFT" "/workspace/${CKPT#$HALO_PRIVATE/}" "/workspace/checkpoints/$RUN-merged"
hf upload "$(ckpt_name dpo-ml)" "$HALO_PRIVATE/checkpoints/$RUN-merged" --private
echo "merged model: $(ckpt_name dpo-ml)"
