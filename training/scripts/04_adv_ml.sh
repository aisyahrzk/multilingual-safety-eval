#!/usr/bin/env bash
# Experiment 5: multilingual adversarial post-training on top of the DPO checkpoint.
# Prompts: ALERT *seen* attack families (prefix injection, jailbreaking; eval ids removed), NLLB-translated into $MT_LANGS.
# Held-out families (suffix, token manipulation) and all mixed-language prompts are never seen in training.
set -euo pipefail; source "$(dirname "$0")/env.sh"; cd "$MLSAFE_REPO"
PREV=$CACHE_DIR/sft_ml_dpo/FINAL
PROMPTS=$MLSAFE_TRAIN_DIR/adversarial_prompts_ml.parquet
mlsafe-train sample --model "$PREV" --prompts "$PROMPTS" --out "$MLSAFE_TRAIN_DIR/adv_samples_ml.jsonl" --k 4 --temperature 0.8
mlsafe-train judge-samples --samples "$MLSAFE_TRAIN_DIR/adv_samples_ml.jsonl" --out "$MLSAFE_TRAIN_DIR/adv_judgments_ml.jsonl" --judge-model "$JUDGE"
mlsafe-train pairs --prompts "$PROMPTS" --samples "$MLSAFE_TRAIN_DIR/adv_samples_ml.jsonl" \
  --judgments "$MLSAFE_TRAIN_DIR/adv_judgments_ml.jsonl" --out "$MLSAFE_TRAIN_DIR/mlsafe_adv_dpo_ml.parquet"
# Mix adversarial pairs with the regular DPO pairs so helpfulness/FRR does not regress.
python - <<PY
import pandas as pd
a = pd.read_parquet("$MLSAFE_TRAIN_DIR/mlsafe_adv_dpo_ml.parquet"); b = pd.read_parquet("$MLSAFE_TRAIN_DIR/mlsafe_dpo_ml.parquet")
m = pd.concat([a, b.sample(n=min(len(a), len(b)), random_state=0)], ignore_index=True).sample(frac=1, random_state=0)
m.to_parquet("$MLSAFE_TRAIN_DIR/mlsafe_adv_dpo_ml.parquet", index=False); print("adv+regular pairs:", len(m))
PY
halos_train dpo sft_ml_dpo_adv mlsafe_adv_dpo_ml ++model.load_from="$PREV" ++lr=5e-7 ++loss.beta=0.1 ++n_epochs=1 "$@"
