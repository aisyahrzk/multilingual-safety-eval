# Submission

<!-- One page at most. Keep in step with submission.yaml: update both in the same commit, no number here that the
manifest does not hold. Items in <angle brackets> are filled after the runs. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @aisyahrzk
- Branch of the public fork that holds the final code: work

## What changed and why

Nothing in Halo's trainers. The submission adds `competition/multilingual-safety/`: a 24-language prompt-injection
safety eval (built from MultiJail, PolyGuardPrompts, ALERT, Aya red-teaming, XSTest, JBB and two prompt-injection
sets, with sentence-level code-switched variants and held-out attack families), a training-data builder, and Halo
configs for five matched post-training conditions of Qwen3-4B: English-only safety SFT, 18-language safety SFT,
on-policy multilingual DPO, adversarial DPO on seen attack families, and KTO as a control. The question is whether
the *language* of the safety data, not just its amount, decides how well refusal behaviour transfers to
low-resource and code-switched prompts and to unseen attack families.

## Result

<headline safe-response rate: base model vs the submitted checkpoint, 3 seeds each; FRR on the benign half; ASR on
held-out families and on code-switched prompts as extra points. GPU: 1x H100. Greedy decoding, 256 new tokens.>

## How to reproduce

```bash
bash competition/multilingual-safety/training/halo/eval.sh aisyahrevolab/qwen3-4b-safety-dpo-ml 0
```

<1 GPU (H100), about 25 minutes per model and seed. Training: see finetune.command in submission.yaml.>

## What it builds on

MultiJail, PolyGuard (mix / prompts / judge), ALERT, Aya red-teaming + Aya dataset, XSTest, JailbreakBench,
NLLB-200, Halo's own Qwen3 LoRA SFT and DPO example recipes. Links in the writeup.

## Limits

One 4B base model, LoRA only; the judge is PolyGuard-Qwen-Smol, whose own multilingual errors are part of the
measurement; Malay/Indonesian/Tamil rows are machine-translated; training pairs were not reviewed by humans.

## Acknowledgment

- Rules read and accepted by: @aisyahrzk, <YYYY-MM-DD>
