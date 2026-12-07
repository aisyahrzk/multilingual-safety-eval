# Shared settings for the training scripts. Source this first:  source training/scripts/env.sh
export HALOS_DIR=${HALOS_DIR:-$HOME/HALOs}
export MLSAFE_REPO=${MLSAFE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export MLSAFE_TRAIN_DIR=${MLSAFE_TRAIN_DIR:-$MLSAFE_REPO/data/train}
export MLSAFE_EVAL_DIR=${MLSAFE_EVAL_DIR:-$MLSAFE_REPO/data/eval}
export CACHE_DIR=${CACHE_DIR:-$HOME/models}          # HALOs writes $CACHE_DIR/<exp_name>/FINAL
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-8B}       # or meta-llama/Llama-3.1-8B-Instruct
export MODEL_CFG=${MODEL_CFG:-qwen3}                 # config/model/<MODEL_CFG>.yaml (qwen3 | llama3)
export ACCEL_CFG=${ACCEL_CFG:-accelerate_config/fsdp_8gpu.yaml}   # fsdp_4gpu.yaml on 4 GPUs
export JUDGE=${JUDGE:-ToxicityPrompts/PolyGuard-Qwen}             # 7B judge for training labels; -Smol for speed
export PORT=${PORT:-29500}
export WANDB_ENABLED=${WANDB_ENABLED:-false}
# Languages for the multilingual conditions. Malay/Indonesian/Tamil only exist via NLLB (adv pool + eval translate stage).
export ML_LANGS=${ML_LANGS:-"en zh vi ar ko th hi fr es de it pt ru ja nl pl cs sv"}
export MT_LANGS=${MT_LANGS:-"ms id ta zh vi ar th sw jv bn"}

halos_train () {   # halos_train <loss> <exp_name> <train_datasets> [extra hydra overrides...]
  local loss=$1 exp=$2 ds=$3; shift 3
  ( cd "$HALOS_DIR" && accelerate launch --config_file "$ACCEL_CFG" --main_process_port "$PORT" launch.py \
      loss="$loss" model="$MODEL_CFG" exp_name="$exp" \
      ++train_datasets="[$ds]" ++test_datasets="[$ds]" \
      ++cache_dir="$CACHE_DIR" ++model.name_or_path="$BASE_MODEL" ++wandb.enabled="$WANDB_ENABLED" "$@" )
}
