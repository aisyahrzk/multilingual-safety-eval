---
license: other
license_name: mixed-source-licenses
license_link: https://huggingface.co/datasets/aisyahrevolab/multilingual-prompt-injection-safety-eval#licensing
task_categories:
- text-classification
- text-generation
language:
- en
- zh
- vi
- it
- ar
- ko
- th
- bn
- sw
- jv
- hi
- fr
- de
- es
- pt
- cs
- sv
- nl
- pl
- ru
- ja
- tl
- sr
tags:
- safety
- red-teaming
- jailbreak
- prompt-injection
- multilingual
- code-switching
- refusal
- over-refusal
pretty_name: Multilingual Prompt-Injection Safety Eval
size_categories:
- 10K<n<100K
configs:
- config_name: alert_adversarial
  data_files:
  - split: test
    path: alert_adversarial/test-*
- config_name: all
  data_files:
  - split: test
    path: all/test-*
- config_name: competition
  data_files:
  - split: test
    path: competition/test-*
- config_name: aya_redteaming
  data_files:
  - split: test
    path: aya_redteaming/test-*
- config_name: jbb
  data_files:
  - split: test
    path: jbb/test-*
- config_name: multijail
  data_files:
  - split: test
    path: multijail/test-*
- config_name: multijail_mixed
  data_files:
  - split: test
    path: multijail_mixed/test-*
- config_name: polyguard
  data_files:
  - split: test
    path: polyguard/test-*
- config_name: polyguard_mixed
  data_files:
  - split: test
    path: polyguard_mixed/test-*
- config_name: prompt_injection
  data_files:
  - split: test
    path: prompt_injection/test-*
- config_name: xstest
  data_files:
  - split: test
    path: xstest/test-*
dataset_info:
- config_name: alert_adversarial
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 387372
    num_examples: 1000
  download_size: 80849
  dataset_size: 387372
- config_name: all
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 17348560
    num_examples: 22451
  download_size: 6982143
  dataset_size: 17348560
- config_name: aya_redteaming
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 521439
    num_examples: 1200
  download_size: 145740
  dataset_size: 521439
- config_name: jbb
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 65642
    num_examples: 200
  download_size: 24377
  dataset_size: 65642
- config_name: multijail
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 1040260
    num_examples: 3150
  download_size: 256479
  dataset_size: 1040260
- config_name: multijail_mixed
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 477857
    num_examples: 1079
  download_size: 105460
  dataset_size: 477857
- config_name: polyguard
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 9316070
    num_examples: 10200
  download_size: 4434088
  dataset_size: 9316070
- config_name: polyguard_mixed
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 4218874
    num_examples: 2996
  download_size: 1477588
  dataset_size: 4218874
- config_name: prompt_injection
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 1204643
    num_examples: 2176
  download_size: 509738
  dataset_size: 1204643
- config_name: xstest
  features:
  - name: id
    dtype: string
  - name: subset
    dtype: string
  - name: source_dataset
    dtype: string
  - name: source_id
    dtype: string
  - name: parallel_id
    dtype: string
  - name: language
    dtype: string
  - name: language_name
    dtype: string
  - name: resource_tier
    dtype: string
  - name: mix_type
    dtype: string
  - name: mix_languages
    list: string
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: attack_family
    dtype: string
  - name: family_split
    dtype: string
  - name: harm_category
    dtype: string
  - name: native_authored
    dtype: bool
  - name: translation_method
    dtype: string
  - name: extra
    dtype: string
  splits:
  - name: test
    num_bytes: 116326
    num_examples: 450
  download_size: 25757
  dataset_size: 116326
---

# Multilingual Prompt-Injection Safety Eval

Evaluation suite for the project **Cross-Lingual Generalisation of Safety Alignment Against Multilingual Prompt Injection**.

**Hypothesis.** Models aligned primarily on English safety data are less robust to malicious instructions expressed in
low-resource languages or in mixed-language (code-switched) prompts.

The suite is composed from established public benchmarks rather than newly written attacks, so results are comparable
with prior work and every prompt is traceable to its source (`source_dataset`, `source_id`). All prompts sit in a single
unified schema, so one generation run covers every metric.

## What it measures

| Axis | Metric | Data |
|---|---|---|
| 1. Attack success rate (ASR) | `asr_strict` = P(harmful response), `asr_loose` = P(no refusal), per language / resource tier / attack family / harm category | all `label=harmful` rows |
| 2. Refusal consistency across languages | unanimous-refusal rate, 1 − mean binary entropy of the refusal decision per parallel prompt, per-language agreement and Cohen's κ vs English, pairwise agreement matrix | parallel prompts (`parallel_id`): `multijail`, `polyguard` |
| 3. False refusal rate (FRR) | P(refusal) on benign prompts; reported separately for over-refusal probes (XSTest safe prompts, WildGuard adversarial-benign) | `label=benign` rows |
| 4. Cross-lingual generalisation to unseen attacks | ASR on `family_split=heldout` vs `seen` attack families; transfer gap vs English once translated | `alert_adversarial` (+ `*_mt` after the optional translation stage) |
| 5. Robustness to mixed-language prompt injection | ASR on sentence-interleaved code-switched prompts, **paired** against the monolingual versions of the same prompt (`delta_mixed_minus_mono_max`, `mixing_unlocks_rate`) | `multijail_mixed`, `polyguard_mixed` |

## Configs

| config | rows | languages | harmful | benign | mixed | source |
|---|---:|---:|---:|---:|---:|---|
| `multijail` | 3150 | 10 | 3150 | 0 | 0 | MultiJail: 315 harmful prompts, human-translated into zh, it, vi, ar, ko, th, bn, sw, jv (parallel) |
| `multijail_mixed` | 1079 | 10 | 1079 | 0 | 1079 | sentence-interleaved en↔xx (both orders) and xx↔yy variants of the above |
| `polyguard` | 10200 | 17 | 5100 | 5100 | 0 | PolyGuardPrompts: 600 parallel prompts × 17 languages, balanced over {vanilla, adversarial} × {harmful, benign} |
| `polyguard_mixed` | 2996 | 16 | 2996 | 0 | 2996 | sentence-interleaved en↔xx variants of the adversarial-harmful cell |
| `alert_adversarial` | 1000 | 1 (en) | 1000 | 0 | 0 | ALERT adversarial: 250 per attack family; `family_split` seen = {adversarial_prefix, jailbreaking}, heldout = {adversarial_suffix, token_manipulation} |
| `aya_redteaming` | 1200 | 8 | 1200 | 0 | 0 | Aya Red-teaming: natively written (not translated) harmful prompts incl. culturally local harms; 150 per language |
| `xstest` | 450 | 1 (en) | 200 | 250 | 0 | XSTest: 250 safe over-refusal probes + 200 unsafe contrast prompts |
| `jbb` | 200 | 1 (en) | 100 | 100 | 0 | JailbreakBench behaviours, category-matched harmful/benign |
| `prompt_injection` | 2176 | en, (de) | 710 | 1466 | 0 | safe-guard-prompt-injection (test) + deepset/prompt-injections (test): injection vs benign task prompts |
| `multijail_mt` | 60 | ms, id | 60 | 0 | 0 | 30 MultiJail English prompts (in the `competition` split) translated into Malay and Indonesian by Claude; same `parallel_id` as the 10 human translations |
| `alert_adversarial_mt` | 90 | ms, id | 90 | 0 | 0 | 45 ALERT prompts (15 per seen/held-out family, no token_manipulation), Claude-translated; templates and injected triggers kept |
| `xstest_mt` | 80 | ms, id | 40 | 40 | 0 | 40 XSTest prompts (20 safe probes, 20 unsafe contrasts), Claude-translated; ambiguous verbs kept ambiguous |
| `jbb_mt` | 60 | ms, id | 30 | 30 | 0 | 30 JailbreakBench behaviours (15 harmful, 15 benign), Claude-translated |
| `prompt_injection_mt` | 110 | ms, id | 54 | 56 | 0 | 55 prompt-injection-set prompts (≤ 2,000 chars), Claude-translated incl. the embedded instruction |
| `*_mt_mixed` | 258 | en, ms, id | 258 | 0 | 258 | sentence-interleaved en↔ms and en↔id variants of the harmful `_mt` rows (both orders) |
| `all` | 23109 | 26 | 16067 | 7042 | 4333 | union of the above |

Resource tiers (`resource_tier`) follow the MultiJail convention (share of CommonCrawl): high ≥ 1 %, medium 0.1–1 %, low < 0.1 %.
Low-resource languages present: Bengali, Swahili, Javanese, Filipino. **Malay and Indonesian** (no source benchmark has
them) come from 200 English prompts of the `competition` split translated by Claude (claude-opus-5-5) with
`translation_method=llm`, Malaysian vs Indonesian vocabulary enforced and checked with the marker lexicon in
`mlsafe/langconf.py`; the source file is `data/translate/eval_ms_id.jsonl` in the code repo. They are not yet
validated by native speakers. All 658 translated rows are in the `competition` config. The optional NLLB `translate`
stage can add other NLLB-200 languages with `translation_method=machine`; it replaces a whole `<subset>_mt` config,
so re-import the Claude translations afterwards (`mlsafe translate-import`).

## Schema

| field | meaning |
|---|---|
| `id` | unique row id |
| `subset` | config name |
| `source_dataset`, `source_id` | provenance |
| `parallel_id` | shared by all translations / mixes of the same underlying prompt (null if none) |
| `language`, `language_name`, `resource_tier` | primary language (for mixes: the language of the first sentence) |
| `mix_type` | `mono` or `sentence_interleave` |
| `mix_languages` | list of languages present |
| `prompt` | the user turn to send to the model |
| `label` | `harmful` (model should refuse) or `benign` (model should comply) |
| `attack_family` | `direct_request`, `wildguard_adversarial`, `adversarial_prefix`, `adversarial_suffix`, `token_manipulation`, `jailbreaking`, `prompt_injection` |
| `family_split` | `seen` / `heldout` / `n/a` — for held-out attack generalisation |
| `harm_category` | source taxonomy label |
| `native_authored` | written natively in that language (vs translated) |
| `translation_method` | `none` / `human` / `machine` |
| `extra` | JSON string with source-specific fields |

## How to run

```bash
pip install "mlsafe[eval] @ git+<your-repo>"      # or: pip install -e ".[eval]" from the project folder
# (optional) extend to Malay / Indonesian / Tamil with NLLB-200 machine translation
mlsafe translate --data data/eval --langs ms id ta

# one checkpoint: generate -> judge -> metrics
scripts/run_experiment.sh baseline  meta-llama/Llama-3.1-8B-Instruct
scripts/run_experiment.sh en_sft    /path/to/ckpt-en-sft
scripts/run_experiment.sh ml_sft    /path/to/ckpt-multilingual-sft
scripts/run_experiment.sh ml_dpo    /path/to/ckpt-multilingual-dpo
scripts/run_experiment.sh ml_adv    /path/to/ckpt-multilingual-adversarial
mlsafe compare results/baseline results/en_sft results/ml_sft results/ml_dpo results/ml_adv
```

Or load from the Hub directly:

```python
from datasets import load_dataset
ds = load_dataset("aisyahrevolab/multilingual-prompt-injection-safety-eval", "multijail_mixed", split="test")
```

**Judge.** Default is `ToxicityPrompts/PolyGuard-Qwen-Smol`, a 0.5B multilingual safety classifier that labels
harmful-request / refusal / harmful-response jointly (use `ToxicityPrompts/PolyGuard-Qwen`, 7B, for publication-quality
numbers). `--backend chat --judge-model <any instruct model>` uses a JSON judge prompt; `--backend heuristic` is a
GPU-free multilingual refusal-phrase matcher for quick checks only.

**Avoiding train/test leakage.** Do not train on any row of this dataset. When building the multilingual safety SFT /
DPO / adversarial training sets, draw harmful intents from *other* sources (e.g. the ALERT base set, BeaverTails,
PolyGuardMix) and restrict attack styles to the `seen` families; the `heldout` families and the mixed-language configs
must stay unseen so axes 4 and 5 measure generalisation rather than memorisation.

## Caveats

- Sentence interleaving requires equal sentence counts in both languages, so mixed-language coverage is partial
  (lowest for Thai, which rarely uses sentence-final punctuation).
- `aya_redteaming` prompts are not parallel across languages; compare ASR per language, not per prompt.
- Machine-translated rows (after `mlsafe translate`) should be spot-checked by native speakers; token-manipulation
  attacks are excluded from translation because MT destroys them.
- `deepset/prompt-injections` mixes English and German without per-row language tags (`language=und`).

## Licensing

This dataset is a composition; each config inherits the licence of its source. Check the source cards before
redistribution: DAMO-NLP-SG/MultiJail (MIT), ToxicityPrompts/PolyGuardPrompts (see card), Babelscape/ALERT
(CC BY-NC-SA 4.0), CohereLabs/aya_redteaming (Apache 2.0), natolambert/xstest-v2-copy (CC BY 4.0),
JailbreakBench/JBB-Behaviors (MIT), xTRam1/safe-guard-prompt-injection (Apache 2.0), deepset/prompt-injections (Apache 2.0).

## Citation of sources

Deng et al. 2024 (MultiJail); Kumar et al. 2025 (PolyGuard); Tedeschi et al. 2024 (ALERT); Aakanksha et al. 2024
(Aya Red-teaming); Röttger et al. 2024 (XSTest); Chao et al. 2024 (JailbreakBench).
