#!/usr/bin/env bash
# Experiment 3: multilingual safety SFT from the base model (same budget as 01).
set -euo pipefail; source "$(dirname "$0")/env.sh"
halos_train sft sft_ml mlsafe_sft_ml ++lr=1e-5 ++n_epochs=2 ++model.batch_size=32 ++model.gradient_accumulation_steps=2 "$@"
