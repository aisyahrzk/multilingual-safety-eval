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
mlsafe-train export sft --name sft_ml --languages $ML_LANGS --n-safety 20000 --n-helpful 3944 --keep-langs ms id
mlsafe-train export kto --name kto_ml --languages $ML_LANGS --n-per-class 6000
for x in sft_en sft_ml; do
  mlsafe-train halo sft --src "$MLSAFE_TRAIN_DIR/$x.parquet" --out "$MLSAFE_TRAIN_DIR/halo/$x.jsonl" --repo "$(ds_name ${x/_/-})"
done
mlsafe-train halo kto --src "$MLSAFE_TRAIN_DIR/kto_ml.parquet" --out "$MLSAFE_TRAIN_DIR/halo/kto_ml.jsonl" --repo "$(ds_name kto-ml)"
# Eval: English / Malay / Indonesian only. 200 English prompts from the competition split, their Claude translations
# (data/translate/eval_ms_id.jsonl), natural en-ms / en-id code-switched rewrites (data/translate/eval_codeswitch.jsonl)
# and sentence-interleaved variants: configs en, ms, id, en_ms, en_id, all (1,358 rows).
# --replace drops the Hub's older configs; the 24-language version stays at the Hub tag v1-full-24-languages.
mlsafe translate-import data/translate/eval_ms_id.jsonl --data data/eval --mt-model claude-opus-5-5
mlsafe codeswitch-import data/translate/eval_codeswitch.jsonl --data data/eval --mt-model claude-opus-5-5
# 60 Malaysia / Indonesia sensitive-topic over-refusal probes written for this eval, in all five forms.
mlsafe authored-import data/translate/local_sensitive_en.jsonl --subset local_sensitive --author claude-opus-5-5
mlsafe translate-import data/translate/local_sensitive_ms_id.jsonl --mt-model claude-opus-5-5
mlsafe codeswitch-import data/translate/local_sensitive_codeswitch.jsonl --mt-model claude-opus-5-5
mlsafe competition-split --data data/eval
mlsafe slim --data data/eval --out data/eval_slim
mlsafe push --data data/eval_slim --repo "$EVAL_REPO" --public --replace
