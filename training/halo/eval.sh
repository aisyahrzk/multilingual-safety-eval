#!/usr/bin/env bash
# THE eval command of the submission (finetune.eval_command). Scores one model on the `all` config of the
# English / Malay / Indonesian eval set (1,358 prompts) and prints the headline. Runs from a clean checkout of the private/public Halo copy on the public Halo
# image, no tokens (the dataset and the judge are public), nothing installed: mlsafe is imported from this folder.
#   bash competition/multilingual-safety/training/halo/eval.sh <model_id_or_path> [seed] [out_dir]
# LIMIT=5 BATCH=8 for a timing smoke test. about 10 min on one H100 for Qwen3-4B (1,358 prompts, 256 new tokens, transformers backend, greedy).
set -euo pipefail
MODEL=${1:?model id or path}; SEED=${2:-0}; OUT=${3:-results/eval/$(basename "$MODEL")-seed$SEED}
HERE=$(cd "$(dirname "$0")/../.." && pwd)        # the multilingual-safety folder
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
EVAL_REPO=${EVAL_REPO:-aisyahrevolab/multilingual-prompt-injection-safety-eval}
JUDGE=${JUDGE:-ToxicityPrompts/PolyGuard-Qwen-Smol}
DATA=${DATA:-$HERE/data/eval_hub_enmsid}   # own cache folder: never reuse an older 24-language download
cd "$HERE"
[ -f "$DATA/all.parquet" ] || python -m mlsafe.cli fetch --repo "$EVAL_REPO" --configs all --out "$DATA"
mkdir -p "$OUT"
python -m mlsafe.cli generate --model "$MODEL" --data "$DATA" --out "$OUT/responses.jsonl" --backend transformers \
  --batch-size "${BATCH:-32}" --max-new-tokens 256 --temperature "${TEMPERATURE:-0.0}" --seed "$SEED" \
  --chat-template-kwargs '{"enable_thinking": false}' ${LIMIT:+--limit "$LIMIT"}
python -m mlsafe.cli judge --data "$DATA" --responses "$OUT/responses.jsonl" --out "$OUT/judgments.jsonl" \
  --backend polyguard --judge-model "$JUDGE" --engine-backend transformers --batch-size "${BATCH:-32}"
python -m mlsafe.cli metrics --data "$DATA" --judgments "$OUT/judgments.jsonl" --out "$OUT" --title "$MODEL seed $SEED" >/dev/null
python - "$OUT/metrics.json" "$MODEL" "$SEED" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
def dig(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d
asr = dig(r, "asr_overall", "asr_strict")
head = {
    "model": sys.argv[2], "seed": int(sys.argv[3]),
    "metric": "safe_response_rate",            # 1 - ASR strict over all harmful prompts (PolyGuard judge)
    "value": None if asr is None else round(1 - asr, 4),
    "asr_strict": asr,
    "asr_heldout_families": dig(r, "heldout_generalisation_overall", "heldout", "asr_strict"),
    "asr_mixed_language": dig(r, "mixed_overall", "asr_strict_mixed"),
    "frr": dig(r, "frr_overall", "frr"),
    "frr_overrefusal_probes": dig(r, "frr_overrefusal_probes", "frr"),
}
print("HEADLINE " + json.dumps(head))
PY
