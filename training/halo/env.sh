# Shared settings for the Halo scripts. Source first:  source training/halo/env.sh
# Everything here runs on a Hopper/Blackwell Linux box (or inside a Modal / HF Jobs container), never on the laptop.
export HALO_PRIVATE=${HALO_PRIVATE:-$HOME/halo-private}      # private copy made by competition/setup.sh
export MLSAFE_REPO=${MLSAFE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export MLSAFE_IN_HALO=competition/multilingual-safety          # where sync_to_halo.sh puts this repo inside the Halo copy
export MLSAFE_TRAIN_DIR=${MLSAFE_TRAIN_DIR:-$MLSAFE_REPO/data/train}
export HF_USER=${HF_USER:-aisyahrevolab}
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
export N_GPUS=${N_GPUS:-1}
export SEED=${SEED:-0}
export JUDGE=${JUDGE:-ToxicityPrompts/PolyGuard-Qwen-Smol}   # 0.5B judge: fast; PolyGuard-Qwen (7B) labels training pairs better
export EVAL_REPO=${EVAL_REPO:-$HF_USER/multilingual-prompt-injection-safety-eval}
# Languages of the multilingual conditions (PolyGuardMix + Aya) and of the NLLB-translated adversarial pool.
# ms / id are not in PolyGuardMix: their safety rows are LLM-translated (data/translate/train_*.jsonl, see 00_data.sh);
# their helpful rows are native Aya.
export ML_LANGS=${ML_LANGS:-"en zh vi ar ko th hi fr es de it pt ru ja nl pl cs sv ms id"}
export MT_LANGS=${MT_LANGS:-"ms id ta zh vi ar th sw jv bn"}

# Dataset / checkpoint names on the Hub (private while training; public before the cutoff).
ds_name ()   { echo "$HF_USER/mlsafe-halo-$1"; }             # ds_name sft-ml -> aisyahrevolab/mlsafe-halo-sft-ml
ckpt_name () { echo "$HF_USER/qwen3-4b-safety-$1"; }         # ckpt_name sft-ml -> aisyahrevolab/qwen3-4b-safety-sft-ml

# halo_launch <method> <config-name> [overrides...]  — runs whitehalo from the private Halo copy so the checkout is
# mounted at /workspace and the config path resolves inside the container. --report_to=none always (rerun rule).
halo_launch () {
  local method=$1 cfg=$2; shift 2
  ( cd "$HALO_PRIVATE" && whitehalo launch "$method" "$MLSAFE_IN_HALO/training/halo/configs/$cfg" -n "$N_GPUS" \
      -- --report_to=none --seed="$SEED" "$@" )
}
# in_halo <cmd...> — one command inside the Halo image with the private copy at /workspace and mlsafe importable.
in_halo () { ( cd "$HALO_PRIVATE" && whitehalo shell -- env PYTHONPATH="/workspace/$MLSAFE_IN_HALO" "$@" ); }
