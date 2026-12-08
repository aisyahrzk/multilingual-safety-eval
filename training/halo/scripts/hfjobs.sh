#!/usr/bin/env bash
# Run one Halo stage on Hugging Face Jobs (competition HF credits; needs a Pro/Team plan and `hf auth login`).
#   bash training/halo/scripts/hfjobs.sh sft sft-ml-qwen3-4b-lora.yaml [h200]
# The job clones the private Halo copy (secret GH_TOKEN with repo read), launches the config with whitehalo
# inside the public Halo image and writes checkpoints to a private bucket (hf buckets create halo-runs --private).
# Check the exact line with the docs first: whitecircle.com/halo/docs/huggingface-jobs
set -euo pipefail; source "$(dirname "$0")/../env.sh"
METHOD=${1:?sft|dpo|kto}; CFG=${2:?config file name}; FLAVOR=${3:-h200}
GH_REPO=${GH_REPO:?set GH_REPO=<github-login>/halo-private}
BUCKET=${BUCKET:-hf://buckets/$HF_USER/halo-runs}
case $FLAVOR in h100*|h200*) IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0 ;; *) IMG=public.ecr.aws/whitecircle/halo:blackwell-1.3.0 ;; esac
hf jobs run --detach --flavor "$FLAVOR" --secrets HF_TOKEN --secrets GH_TOKEN -v "$BUCKET:/outputs" "$IMG" -- bash -c "
  git clone --depth 1 --branch work https://\$GH_TOKEN@github.com/$GH_REPO.git /work && cd /work &&
  uvx whitehalo==1.3.0 launch $METHOD $MLSAFE_IN_HALO/training/halo/configs/$CFG --repo /work -n ${N_GPUS} \
    -- --report_to=none --seed=$SEED --output_dir=/outputs/${CFG%.yaml}"
echo "hf jobs ls   |   hf jobs logs <id>   |   checkpoints under $BUCKET/${CFG%.yaml}"
