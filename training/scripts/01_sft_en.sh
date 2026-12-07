#!/usr/bin/env bash
# Experiment 2: English safety SFT from the base model.
set -euo pipefail; source "$(dirname "$0")/env.sh"
halos_train sft sft_en mlsafe_sft_en ++lr=1e-5 ++n_epochs=2 ++model.batch_size=32 ++model.gradient_accumulation_steps=2 "$@"
