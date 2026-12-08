#!/usr/bin/env bash
# Training data for experiments 2-4 + the competition eval split. CPU + network only (the on-policy DPO pairs
# and the adversarial translation need a GPU: see 02_dpo.sh / 04_dpo_adv.sh).
# Pools are streamed from public Hub datasets, exported as prompt/response parquet, converted to Halo rows and
# pushed to the Hub as private datasets (make them public before the cutoff: `hf repos update --private=false`
# or the Hub settings page).
set -euo pipefail; source "$(dirname "$0")/../env.sh"; cd "$MLSAFE_REPO"
mlsafe-train pools --out "$MLSAFE_TRAIN_DIR" --eval-dir data/eval --per-lang-per-class 1500 --helpful-per-lang 500 "$@"
# Malay + Indonesian safety pairs (PolyGuardMix has neither): 300 English pairs translated by Claude, committed here.
if [ -f data/translate/train_ms.jsonl ] && [ -f data/translate/train_id.jsonl ]; then
  mlsafe-train pool-import data/translate/train_ms.jsonl data/translate/train_id.jsonl --translator claude-opus-5-5
fi
# English-only pool with a higher cap, so sft_en and sft_ml have the same size (20k safety + all 3,944 Aya-English
# helpful rows each); the per-language cap of the main pool would leave English at 3.5k rows.
mlsafe-train pools --out "$MLSAFE_TRAIN_DIR"_en --languages en --per-lang-per-class 12000 --helpful-per-lang 8000 --skip-adv
mlsafe-train export sft --data "$MLSAFE_TRAIN_DIR"_en --name sft_en --languages en --n-safety 20000 --n-helpful 3944
cp "$MLSAFE_TRAIN_DIR"_en/sft_en.parquet "$MLSAFE_TRAIN_DIR"/sft_en.parquet
mlsafe-train export sft --name sft_ml --languages $ML_LANGS --n-safety 20000 --n-helpful 3944
mlsafe-train export kto --name kto_ml --languages $ML_LANGS --n-per-class 6000
for x in sft_en sft_ml; do
  mlsafe-train halo sft --src "$MLSAFE_TRAIN_DIR/$x.parquet" --out "$MLSAFE_TRAIN_DIR/halo/$x.jsonl" --repo "$(ds_name ${x/_/-})"
done
mlsafe-train halo kto --src "$MLSAFE_TRAIN_DIR/kto_ml.parquet" --out "$MLSAFE_TRAIN_DIR/halo/kto_ml.jsonl" --repo "$(ds_name kto-ml)"
# Eval: the stratified `competition` config the judges rerun (2.4k rows), pushed next to the full configs.
# Malay + Indonesian eval rows: 200 competition-split English prompts translated by Claude (subsets "<name>_mt").
mlsafe translate-import data/translate/eval_ms_id.jsonl --data data/eval --mt-model claude-opus-5-5
mlsafe competition-split --data data/eval
mlsafe push --data data/eval --repo "$EVAL_REPO"
