#!/usr/bin/env bash
# Whole pipeline end to end. Expect ~1 GPU-day on 8xH100 for an 8B model.
set -euo pipefail; D=$(dirname "$0")
bash $D/00_build_pools.sh
bash $D/01_sft_en.sh
bash $D/02_sft_ml.sh
bash $D/03_dpo_ml.sh
bash $D/04_adv_ml.sh
bash $D/05_eval_all.sh
