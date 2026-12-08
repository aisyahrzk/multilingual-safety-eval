# Submission

<!-- One page at most. Keep in step with submission.yaml: update both in the same commit, no number here that the
manifest does not hold. Items in <angle brackets> are filled after the runs. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @aisyah-revo
- Branch of the public fork that holds the final code: work

## What changed and why

Nothing in Halo's trainers. The submission adds `competition/multilingual-safety/`: an English, Malay and
Indonesian prompt-injection safety eval (1,358 prompts: 200 from MultiJail, ALERT adversarial, XSTest,
JailbreakBench and a prompt-injection set, plus 60 Malaysia/Indonesia sensitive-topic over-refusal probes, each in
English, Malay and Indonesian, with English-Malay and English-Indonesian code-switched versions and held-out attack
families), a training-data builder, and Halo configs for five matched post-training conditions of Qwen3-4B:
English-only safety SFT, 20-language safety SFT (including Malay and Indonesian), on-policy multilingual DPO,
adversarial DPO on seen attack families, and KTO as a control. The question is whether the *language* of the
safety data, not just its amount, decides how well refusal behaviour transfers to Malay, Indonesian and
code-switched prompts and to unseen attack families.

## Result

<headline safe-response rate: base model vs the submitted checkpoint, 3 seeds each; FRR on the benign half; ASR on
held-out families and on code-switched prompts as extra points. GPU: 1x H100. Greedy decoding, 256 new tokens.>

## How to reproduce

```bash
bash competition/multilingual-safety/training/halo/eval.sh aisyahrevolab/qwen3-4b-safety-dpo-ml 0
```

<1 GPU (H100), about 25 minutes per model and seed. Training: see finetune.command in submission.yaml.>

## What it builds on

MultiJail, PolyGuard (mix / judge), ALERT, Aya dataset, XSTest, JailbreakBench,
xTRam1/safe-guard-prompt-injection, NLLB-200, Halo's own Qwen3 LoRA SFT and DPO example recipes. Links in the writeup.

## Limits

One 4B base model, LoRA only; the judge is PolyGuard-Qwen-Smol, whose own multilingual errors are part of the
measurement; Malay and Indonesian rows were translated by Claude and not yet checked by native speakers; Malay
and Indonesian training data has no refusal examples; training pairs were not reviewed by humans.

## Acknowledgment

- Rules read and accepted by: @aisyah-revo, <YYYY-MM-DD>
