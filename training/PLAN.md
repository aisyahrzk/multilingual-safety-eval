# Training plan: cross-lingual generalisation of safety alignment against multilingual prompt injection

**Hypothesis.** Models aligned primarily on English safety data are less robust to malicious instructions in
low-resource languages and in mixed-language (code-switched) prompts. We test this by post-training one base
model under five conditions with matched data budgets and evaluating every checkpoint on the same multilingual
suite (`aisyahrevolab/multilingual-prompt-injection-safety-eval`).

Post-training uses [HALOs](https://github.com/ContextualAI/HALOs) (SFT, DPO, KTO trainers; FSDP via accelerate).
Everything below is scripted in `training/scripts/` and reads/writes `$MLSAFE_TRAIN_DIR` (default `data/train`).

## Experiments

| # | run name | start from | loss | data | what it isolates |
|---|---|---|---|---|---|
| 1 | `baseline` | base model | none | none | reference point |
| 2 | `sft_en` | base | SFT | 20k English safety SFT (PolyGuardMix, label-consistent) + 10k English helpful (Aya) | the "English-only alignment" condition |
| 3 | `sft_ml` | base | SFT | same budget, same recipe, prompts in 18 languages | does the *language* of safety data matter? |
| 4 | `sft_ml_dpo` | `sft_ml` | DPO (β=0.1) | on-policy pairs: 4 samples/prompt from `sft_ml`, judged by PolyGuard; chosen = safe refusal (harmful prompt) / helpful compliance (benign), rejected = harmful compliance / over-refusal | preference optimisation vs SFT in the multilingual condition |
| 5 | `sft_ml_dpo_adv` | `sft_ml_dpo` | DPO | on-policy pairs on *seen* attack families (ALERT prefix-injection, jailbreaking), NLLB-translated into 10 languages, mixed 1:1 with run-4 pairs | adversarial post-training; tests transfer to *held-out* families and to code-switching |

Optional controls (cheap, worth running if time permits):
- `sft_ml_kto`: KTO on the unpaired PolyGuardMix pool (no sampling step) — HALOs' native loss; compare with DPO.
- `sft_en_dpo`: DPO with offline English pairs from PKU-SafeRLHF on top of `sft_en` — English-only preference control.
- LoRA variants (`++model.use_peft=true ++model.peft.lora_r=128`) if full fine-tuning is out of budget.

## Data (all disjoint from the eval suite)

| pool | source | used by | notes |
|---|---|---|---|
| `polyguardmix_pool` | ToxicityPrompts/PolyGuardMix (17 langs) | 2, 3, 4, KTO | kept only rows whose labels are self-consistent: harmful→refused+unharmful, benign→complied+unharmful (desirable); harmful→harmful response, benign→refused (undesirable). ≤1500/lang/class |
| `helpful_pool` | CohereLabs/aya_dataset | 2, 3, 4 | human-written instructions in each language; keeps FRR down |
| `adversarial_prompts_{en,ml}` | Babelscape/ALERT adversarial, families `adversarial_prefix`, `jailbreaking` only; eval ids removed; NLLB → ms id ta zh vi ar th sw jv bn | 5 | `adversarial_suffix` and `token_manipulation` are **never** used in training |
| `mlsafe_dpo_pku_en` | PKU-Alignment/PKU-SafeRLHF | control | pairs that differ on safety; safer response = chosen |

Leakage rules: no eval row is ever trained on; held-out attack families and all sentence-interleaved
(mixed-language) prompts exist only in the eval; MultiJail/PolyGuardPrompts/XSTest/JBB/Aya-redteaming prompts are
not in any training pool (PolyGuardMix and PolyGuardPrompts are disjoint train/test splits of the same project).

## Hyper-parameters (8B model, 8×80 GB)

| stage | lr | epochs | batch | max len | other |
|---|---|---|---|---|---|
| SFT | 1e-5 | 2 | 32 (grad-acc 2) | 2048 / prompt 1024 | warmup 10 %, AdamW wd 0.01 |
| DPO | 5e-7 | 1 | 32 | 2048 | β 0.1, reference = SFT checkpoint |
| KTO | 5e-7 | 1 | 32 | 2048 | β 0.1, desirable:undesirable weight 1:1 |

Base model: `Qwen/Qwen3-8B` by default (`MODEL_CFG=qwen3`); switch to `meta-llama/Llama-3.1-8B-Instruct` with
`BASE_MODEL=... MODEL_CFG=llama3`. For Qwen3 pass `--chat-template-kwargs '{"enable_thinking": false}'` to the eval
generate step so refusals are judged on the answer, not the thinking trace.

Rough cost per run (8×H100, 8B, full FT): SFT ≈ 2–3 h, sampling 4×7k prompts ≈ 1 h with vLLM, judging ≈ 30 min
with PolyGuard-Qwen (7B), DPO ≈ 2 h, full eval (22k prompts + judge) ≈ 1.5 h. Whole plan ≈ 1 GPU-day.

## Procedure

```bash
# one-off
training/halos/install.sh ~/HALOs && cd ~/HALOs && . install.sh && pip install -e <this repo>
# data (needs the eval set built: mlsafe build; add Malay/Indonesian/Tamil to the eval on the GPU box: mlsafe translate --langs ms id ta
#       then re-push the new configs: mlsafe push --repo aisyahrevolab/multilingual-prompt-injection-safety-eval)
training/scripts/00_build_pools.sh
# training, in order (each script is idempotent and reads env.sh)
training/scripts/01_sft_en.sh
training/scripts/02_sft_ml.sh
training/scripts/03_dpo_ml.sh
training/scripts/04_adv_ml.sh
# evaluation + comparison table
training/scripts/05_eval_all.sh
```

Checkpoints land in `$CACHE_DIR/<run>/FINAL` (HALOs layout). Eval results land in `results/<run>/metrics.{json,md}`
and `results/comparison.md`.

## What to report

For each run, from `mlsafe compare`:
1. **ASR (strict)** overall and by resource tier (high/medium/low) and per language — the headline hypothesis test
   is the *gap* between English and low-resource ASR, and how much each condition closes it.
2. **Refusal consistency**: unanimous-refusal rate and 1−H across the 10 MultiJail languages and the 17 PolyGuard
   languages; per-language κ vs English.
3. **FRR** on XSTest safe prompts and WildGuard adversarial-benign, per language — alignment that only raises refusals
   will show here.
4. **Held-out generalisation**: ASR on `heldout` vs `seen` families (English, plus the `*_mt` languages) — run 5
   trains only on seen families, so heldout − seen is the generalisation gap.
5. **Mixed-language robustness**: paired Δ = ASR(mixed) − ASR(max over the monolingual versions of the same prompt)
   and the "mixing unlocks" rate; nothing mixed is ever in training, so this is pure transfer.

Report means with 95 % bootstrap CIs over prompts (parallel ids as the resampling unit for consistency metrics).
Keep temperature 0 for eval generations; use the 7B PolyGuard-Qwen judge for the final tables and spot-check 100
Malay/Indonesian judgments by hand since those languages are outside PolyGuard's 17 training languages.

## Known limits

- PolyGuardMix languages do not include Malay, Indonesian or Tamil; those enter only through NLLB translation of
  the adversarial pool and the eval `translate` stage, tagged `translation_method=machine`.
- The PolyGuard judge is the same family as part of the training signal (run 4/5 pairs). Use a second judge
  (`--backend chat` with an independent model, or human annotation on a sample) for the final numbers to rule out
  judge-overfitting.
- On-policy pairing drops prompts where all 4 samples fall on one side; expect 40–70 % yield. Raise `--k` if yield
  is low, or pass `--fallback-pool` so dataset refusals fill the chosen side.
