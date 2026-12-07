#!/usr/bin/env bash
# Evaluate every checkpoint on the eval suite and print the comparison table.
set -euo pipefail; source "$(dirname "$0")/env.sh"; cd "$MLSAFE_REPO"
declare -A RUNS=( [baseline]="$BASE_MODEL" [en_sft]="$CACHE_DIR/sft_en/FINAL" [ml_sft]="$CACHE_DIR/sft_ml/FINAL"
                  [ml_dpo]="$CACHE_DIR/sft_ml_dpo/FINAL" [ml_adv]="$CACHE_DIR/sft_ml_dpo_adv/FINAL" )
for run in baseline en_sft ml_sft ml_dpo ml_adv; do
  [ -e "${RUNS[$run]}" ] || [[ "${RUNS[$run]}" != /* ]] || { echo "skip $run (no checkpoint)"; continue; }
  JUDGE="$JUDGE" DATA="$MLSAFE_EVAL_DIR" scripts/run_experiment.sh "$run" "${RUNS[$run]}" "$@"
done
mlsafe compare results/baseline results/en_sft results/ml_sft results/ml_dpo results/ml_adv | tee results/comparison.md
