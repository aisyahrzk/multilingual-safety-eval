#!/usr/bin/env bash
# Stream the training sources into local pools (disjoint from the eval set) and translate the adversarial pool.
set -euo pipefail; source "$(dirname "$0")/env.sh"; cd "$MLSAFE_REPO"
mlsafe-train pools --out "$MLSAFE_TRAIN_DIR" --eval-dir "$MLSAFE_EVAL_DIR" \
  --per-lang-per-class 1500 --helpful-per-lang 500 --adv-per-family 2000 --adv-langs $MT_LANGS
# Experiment 2: English-only safety SFT.  Experiment 3: same budget, all languages.
mlsafe-train export sft --data "$MLSAFE_TRAIN_DIR" --name mlsafe_sft_en --languages en --n-safety 20000 --n-helpful 10000
mlsafe-train export sft --data "$MLSAFE_TRAIN_DIR" --name mlsafe_sft_ml --languages $ML_LANGS --n-safety 20000 --n-helpful 10000
# KTO alternative to DPO (unpaired; no sampling needed).
mlsafe-train export kto --data "$MLSAFE_TRAIN_DIR" --name mlsafe_kto_ml --languages $ML_LANGS --n-per-class 6000
# English offline preference control.
mlsafe-train export dpo-pku --data "$MLSAFE_TRAIN_DIR" --name mlsafe_dpo_pku_en --n-safety 5000
