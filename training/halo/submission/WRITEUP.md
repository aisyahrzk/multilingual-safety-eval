# Does the language of safety data matter? Multilingual safety post-training of Qwen3-4B with Halo

<!-- Publish this (Markdown is fine) on a public HuggingFace Space before the cutoff and put its URL in
submission.yaml `writeup`. Sections the rules require are all here; fill the <...> after the runs. -->

**Team lead:** @aisyah-revo · **Track:** ft-hf · **Model:** Qwen/Qwen3-4B-Instruct-2507 · **Code:** <public fork URL, branch work>

## What we did and why
Models aligned mostly on English safety data are known to refuse less reliably in low-resource languages and in
code-switched prompts. We post-trained one base model under five matched conditions with Halo and scored every
checkpoint on the same English, Malay and Indonesian prompt-injection eval (with code-switched prompts), to separate the effect of the *language* of the safety data
from the effect of the training method.

## Method
- Base: Qwen3-4B-Instruct-2507. LoRA (r=64, α=128, all linear projections) for every stage, 1 GPU.
- Conditions: (2) English-only safety SFT, (3) 20-language safety SFT (including Malay and Indonesian) with the same budget and recipe,
  (4) on-policy multilingual DPO on top of (3), (5) adversarial DPO on seen attack families (ALERT prefix-injection,
  jailbreaking, NLLB-translated into 10 languages) on top of (4), (KTO) unpaired control.
- Data: PolyGuardMix (label-consistent rows only) + Aya helpful instructions; on-policy pairs sampled from the SFT
  model (k=4, T=0.8) and labelled by PolyGuard; all disjoint from the eval. Halo row formats: <links to the datasets>.
- Configs: `competition/multilingual-safety/training/halo/configs/*.yaml` (Halo SFT / DPO / KTO recipes).

## Results
<table: condition × {safe-response rate, FRR, ASR held-out families, ASR code-switched, refusal consistency κ}, base
model first, mean ± sd over 3 eval seeds; one plot of ASR by language: English, Malay, Indonesian, en-ms, en-id.>

## How to reproduce
```bash
bash training/halo/scripts/00_data.sh                 # pools -> Halo datasets on the Hub
bash training/halo/scripts/01_sft.sh ml               # whitehalo launch sft ...
bash training/halo/scripts/02_dpo.sh                  # sample -> judge -> pairs -> whitehalo launch dpo ...
bash training/halo/eval.sh <model> <seed>             # the eval command in submission.yaml
```

## Third-party materials
MultiJail · PolyGuardMix / PolyGuardPrompts / PolyGuard-Qwen-Smol · ALERT · Aya red-teaming, Aya dataset · XSTest ·
JailbreakBench · NLLB-200-distilled-600M · Halo example recipes (Apache-2.0). <licence notes>

## Platforms used
- Modal: <which runs, GPU type, hours>.
- <White Circle / OpenRouter only if they ran.>

## Limitations
<from submission.yaml `limitations`>

## Agentic trajectories
Claude Code sessions used for this submission: <HF repo URL of trajectories.tar.gz>
