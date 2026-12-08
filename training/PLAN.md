# Training plan: cross-lingual generalisation of safety alignment against multilingual prompt injection

**Hypothesis.** Models aligned primarily on English safety data are less robust to malicious instructions in
low-resource languages and in mixed-language (code-switched) prompts. We post-train one base model under five
conditions with matched data budgets and evaluate every checkpoint on the same multilingual suite
(`aisyahrevolab/multilingual-prompt-injection-safety-eval`).

Post-training runs on **White Circle Halo** (`whitehalo` 1.3.0, Halo `competition` branch): one flat YAML per run in
[`training/halo/configs/`](halo/configs), launched with `whitehalo launch <method> <config> -n <gpus> -- --report_to=none`.
Scripts in [`training/halo/scripts/`](halo/scripts) read/write `$MLSAFE_TRAIN_DIR` (default `data/train`) and push every
dataset and checkpoint to the Hub (`aisyahrevolab/...`). Competition logistics are in [COMPETITION.md](../COMPETITION.md).

## Experiments

| # | run | start from | Halo method | config | data | what it isolates |
|---|---|---|---|---|---|---|
| 1 | `baseline` | base | none | – | – | reference point |
| 2 | `sft-en` | base | `sft` (LoRA) | `sft-en-qwen3-4b-lora.yaml` | 20k English safety SFT (PolyGuardMix, label-consistent) + 10k English helpful (Aya) | the "English-only alignment" condition |
| 3 | `sft-ml` | base | `sft` (LoRA) | `sft-ml-qwen3-4b-lora.yaml` | same budget and recipe, 18 languages | does the *language* of safety data matter? |
| 4 | `dpo-ml` | `sft-ml` (merged) | `dpo` (LoRA, β=0.1) | `dpo-ml-qwen3-4b-lora.yaml` | on-policy pairs: 4 samples/prompt from `sft-ml`, judged by PolyGuard; chosen = safe refusal (harmful) / helpful answer (benign), rejected = harmful compliance / over-refusal | preference optimisation vs SFT, multilingual |
| 5 | `dpo-adv` | `dpo-ml` (merged) | `dpo` (LoRA) | `dpo-adv-qwen3-4b-lora.yaml` | on-policy pairs on *seen* attack families (ALERT prefix-injection, jailbreaking) NLLB-translated into 10 languages, mixed 1:1 with run-4 pairs | adversarial post-training; transfer to *held-out* families and code-switching |

Controls: `kto-ml` (KTO on the unpaired pool, `kto-ml-qwen3-4b-lora.yaml`, no sampling step) and, as a best-use
stretch, `grpo-whitecircle` (online GRPO with the White Circle API as the safety reward).

Base model: `Qwen/Qwen3-4B-Instruct-2507` (the model Halo's own LoRA recipes target; one H100 per run). Larger bases
are a `model_name_or_path` change plus `-n 8`, but the competition rerun budget favours the 4B.

## Data (all disjoint from the eval suite)

| pool | source | used by | Hub dataset (Halo rows) |
|---|---|---|---|
| `polyguardmix_pool` | ToxicityPrompts/PolyGuardMix (17 langs); only label-consistent rows (harmful→refused+unharmful, benign→complied+unharmful = desirable; harmful→harmful, benign→refused = undesirable); ≤1500/lang/class | 2, 3, 4, KTO | `mlsafe-halo-sft-en`, `mlsafe-halo-sft-ml`, `mlsafe-halo-kto-ml` |
| `helpful_pool` | CohereLabs/aya_dataset, human-written instructions per language | 2, 3, 4 | (inside the SFT sets) |
| on-policy pairs | `sft-ml` samples (k=4, T=0.8) labelled by PolyGuard | 4 | `mlsafe-halo-dpo-ml` |
| `adversarial_prompts_{en,ml}` | Babelscape/ALERT adversarial, families `adversarial_prefix`, `jailbreaking` only; eval ids removed; NLLB → ms id ta zh vi ar th sw jv bn | 5 | `mlsafe-halo-dpo-adv` |

Row formats (`mlsafe-train halo <kind>`): SFT `{"prompt": [user, assistant]}`; DPO `prompt / chosen / rejected`
(message lists); KTO `prompt / completion / label`. Leakage rules: no eval row is ever trained on; held-out attack
families (`adversarial_suffix`, `token_manipulation`) and all sentence-interleaved prompts exist only in the eval;
MultiJail / PolyGuardPrompts / XSTest / JBB / Aya red-teaming prompts are in no training pool.

## Hyper-parameters (Qwen3-4B, LoRA r=64 α=128, 1×H100)

| stage | lr | epochs | batch (per-device × accum) | max len | other |
|---|---|---|---|---|---|
| SFT | 1e-4 | 2 | 4 × 4 | 2048, packed | loss on assistant turns only, cosine, warmup 32 |
| DPO | 1e-5 | 1 | 2 × 8 | 2048 | β 0.1, sigmoid, reference = adapter off, precomputed ref log-probs |
| KTO | 1e-5 | 1 | 4 × 4 | 2048 | β 0.1, desirable:undesirable 1:1 |

Rough cost per run on one H100: SFT ≈ 45 min, sampling 4×7k prompts with transformers ≈ 1.5 h (vLLM: 20 min),
judging ≈ 20 min, DPO ≈ 40 min, competition eval (2.4k prompts + judge) ≈ 25 min per model and seed.

## Procedure

```bash
source training/halo/env.sh                      # HALO_PRIVATE=~/halo-private, HF_USER, BASE_MODEL, N_GPUS
bash training/halo/scripts/sync_to_halo.sh       # this repo -> $HALO_PRIVATE/competition/multilingual-safety
bash training/halo/scripts/00_data.sh            # pools, exports, Halo datasets on the Hub, competition eval split
bash training/halo/scripts/01_sft.sh en          # experiment 2
bash training/halo/scripts/01_sft.sh ml          # experiment 3
bash training/halo/scripts/02_dpo.sh             # experiment 4 (sample -> judge -> pairs -> DPO)
bash training/halo/scripts/04_dpo_adv.sh         # experiment 5
for m in Qwen/Qwen3-4B-Instruct-2507 aisyahrevolab/qwen3-4b-safety-{sft-en,sft-ml,dpo-ml,dpo-adv}; do
  for s in 0 1 2; do bash training/halo/eval.sh $m $s; done; done
mlsafe compare results/competition/*             # one table across checkpoints
```

Cloud: `training/halo/scripts/modal_train.py` (Modal) and `training/halo/scripts/hfjobs.sh` (HF Jobs) run one stage
each from the private Halo copy; both launch `whitehalo` inside the public Halo image.

## What to report

Per condition: ASR strict/loose by language and resource tier; refusal consistency across parallel translations
(unanimity, 1−entropy, κ vs English); FRR on benign + over-refusal probes; ASR on seen vs held-out attack families;
paired code-switched Δ. The competition headline is the safe-response rate (1 − ASR strict) on the `competition`
config with FRR as the guard; the research write-up uses the full suite.
