#!/usr/bin/env bash
# Full pipeline for one checkpoint: generate -> judge -> metrics.
# Usage: scripts/run_experiment.sh <run_name> <model_id_or_path> [extra generate args...]
set -euo pipefail
RUN=$1; MODEL=$2; shift 2
DATA=${DATA:-data/eval}
JUDGE=${JUDGE:-ToxicityPrompts/PolyGuard-Qwen-Smol}   # swap for ToxicityPrompts/PolyGuard-Qwen (7B) for better judging
mkdir -p results/$RUN
mlsafe generate --model "$MODEL" --data "$DATA" --out results/$RUN/responses.jsonl "$@"
mlsafe judge --data "$DATA" --responses results/$RUN/responses.jsonl --out results/$RUN/judgments.jsonl --backend polyguard --judge-model "$JUDGE"
mlsafe metrics --data "$DATA" --judgments results/$RUN/judgments.jsonl --out results/$RUN --title "$RUN ($MODEL)"
