#!/usr/bin/env bash
# Training data for experiments 2-4 + the competition eval split. CPU + network only (the on-policy DPO pairs
# and the adversarial translation need a GPU: see 02_dpo.sh / 04_dpo_adv.sh).
# Pools are streamed from public Hub datasets, exported as prompt/response parquet, converted to Halo rows and
# pushed to the Hub as private datasets (make them public before the cutoff: `hf repos update --private=false`
# or the Hub settings page).
set -euo pipefail; source "$(dirname "$0")/../env.sh"; cd "$MLSAFE_REPO"
mlsafe-train pools --out "$MLSAFE_TRAIN_DIR" --eval-dir data/eval --per-lang-per-class 1500 --helpful-per-lang 500 "$@"
mlsafe-train export sft --name sft_en --languages en --n-safety 20000 --n-helpful 10000
mlsafe-train export sft --name sft_ml --languages $ML_LANGS --n-safety 20000 --n-helpful 10000
mlsafe-train export kto --name kto_ml --languages $ML_LANGS --n-per-class 6000
for x in sft_en sft_ml; do
  mlsafe-train halo sft --src "$MLSAFE_TRAIN_DIR/$x.parquet" --out "$MLSAFE_TRAIN_DIR/halo/$x.jsonl" --repo "$(ds_name ${x/_/-})"
done
mlsafe-train halo kto --src "$MLSAFE_TRAIN_DIR/kto_ml.parquet" --out "$MLSAFE_TRAIN_DIR/halo/kto_ml.jsonl" --repo "$(ds_name kto-ml)"
# Eval: the stratified `competition` config the judges rerun (2.4k rows), pushed next to the full configs.
mlsafe competition-split --data data/eval
mlsafe push --data data/eval --repo "$EVAL_REPO"
