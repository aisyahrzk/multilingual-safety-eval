# Cross-lingual generalisation of safety alignment against multilingual prompt injection

Evaluation suite + post-training pipeline for the hypothesis that models aligned mainly on English safety data are
less robust to malicious instructions in low-resource languages and in mixed-language (code-switched) prompts.

| piece | where |
|---|---|
| Eval dataset: English, Malay, Indonesian (1,058 prompts; configs en, ms, id, en_ms, en_id, all; the 24-language version is at tag `v1-full-24-languages`) | Hub: `aisyahrevolab/multilingual-prompt-injection-safety-eval` (public) — card in [DATASET_CARD.md](DATASET_CARD.md) |
| Eval toolkit: build / translate / generate / judge / metrics / compare / push | [`mlsafe/`](mlsafe) — CLI `mlsafe` |
| Training data builder (SFT / KTO / on-policy DPO pairs / adversarial pool) | [`mlsafe/train_data.py`](mlsafe/train_data.py) — CLI `mlsafe-train` |
| White Circle Halo recipes (YAML configs, launch scripts, one-command eval, Modal / HF Jobs launchers) | [`training/halo/`](training/halo) |
| Halo Competition checklist and day plan | [COMPETITION.md](COMPETITION.md) |
| Training plan (5 experiments, data, hyper-parameters, what to report) | [training/PLAN.md](training/PLAN.md) |

## Quick start

```bash
pip install -e ".[eval]"                      # datasets, transformers, torch (+ vllm optional: pip install -e ".[vllm]")
mlsafe build                                  # recompose the eval set from public sources -> data/eval  (already committed)
mlsafe translate --langs ms id ta             # optional, GPU box only (NLLB-200; too heavy for a laptop): adds MT languages + en<->xx code-switch variants
scripts/run_experiment.sh baseline Qwen/Qwen3-8B --chat-template-kwargs '{"enable_thinking": false}'
```

Post-training (White Circle Halo): see [training/PLAN.md](training/PLAN.md); `training/halo/scripts/0*.sh` run the stages, `training/halo/eval.sh <model> <seed>` scores a checkpoint on the `competition` config.

## Metrics

ASR (strict = harmful response, loose = non-refusal) by language / resource tier / attack family · refusal consistency
across parallel translations (unanimity, 1−entropy, κ vs English) · false refusal rate on benign + over-refusal probes ·
ASR on held-out vs seen attack families · paired mixed-language Δ vs the monolingual versions of the same prompt.
`mlsafe compare results/*` prints one table across checkpoints.
