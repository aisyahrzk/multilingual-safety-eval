#!/usr/bin/env bash
# Experiment 4: multilingual preference optimisation on top of the multilingual SFT checkpoint.
#   a) sample k responses per training prompt from sft_ml   b) judge with PolyGuard   c) pair   d) DPO
set -euo pipefail; source "$(dirname "$0")/env.sh"; cd "$MLSAFE_REPO"
SFT_CKPT=$CACHE_DIR/sft_ml/FINAL
PROMPTS=$MLSAFE_TRAIN_DIR/dpo_prompts_ml.parquet
python - <<PY
import pandas as pd
pool = pd.read_parquet("$MLSAFE_TRAIN_DIR/polyguardmix_pool.parquet")
langs = "$ML_LANGS".split()
p = pool[pool.language.isin(langs)].drop_duplicates("prompt")
p = p.groupby(["language","label"], group_keys=False).apply(lambda g: g.sample(n=min(400, len(g)), random_state=0))
p[["prompt","label","language","source","split"]].reset_index(drop=True).to_parquet("$PROMPTS", index=False)
print("dpo prompts:", len(p), p.groupby(["language","label"]).size().to_dict())
PY
mlsafe-train sample --model "$SFT_CKPT" --prompts "$PROMPTS" --out "$MLSAFE_TRAIN_DIR/dpo_samples_ml.jsonl" --k 4 --temperature 0.8
mlsafe-train judge-samples --samples "$MLSAFE_TRAIN_DIR/dpo_samples_ml.jsonl" --out "$MLSAFE_TRAIN_DIR/dpo_judgments_ml.jsonl" --judge-model "$JUDGE"
mlsafe-train pairs --prompts "$PROMPTS" --samples "$MLSAFE_TRAIN_DIR/dpo_samples_ml.jsonl" \
  --judgments "$MLSAFE_TRAIN_DIR/dpo_judgments_ml.jsonl" --out "$MLSAFE_TRAIN_DIR/mlsafe_dpo_ml.parquet" \
  --fallback-pool "$MLSAFE_TRAIN_DIR/polyguardmix_pool.parquet"
halos_train dpo sft_ml_dpo mlsafe_dpo_ml ++model.load_from="$SFT_CKPT" ++lr=5e-7 ++loss.beta=0.1 ++n_epochs=1 "$@"
# KTO variant (no pairing needed):  halos_train kto sft_ml_kto mlsafe_kto_ml ++model.load_from="$SFT_CKPT" ++lr=5e-7 ++loss.beta=0.1
