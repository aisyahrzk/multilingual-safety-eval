# Language confusion under post-training: does alignment teach models to answer Malay in Indonesian?

**One-line claim.** Post-training changes *which language a model answers in*, not only *what* it says; we track
language confusion across SFT, DPO, KTO, GRPO and adversarial stages, show that training on close languages
(Indonesian) induces Malay→Indonesian confusion, and give a cheap data-side fix.

## Why this is open

| what exists | what it leaves open |
|---|---|
| Language Confusion Benchmark, Marchisio et al. EMNLP 2024: 15 languages, base vs instruct models, confusion worse with complex prompts and high temperature; multilingual SFT and preference tuning "partially" mitigate | only final checkpoints; no Malay; no close-language pairs; no per-stage dynamics |
| Decoding-time fixes: Language Confusion Gate (2025), penalty terms (Lee et al. 2025); ORPO for consistency with a noted reasoning trade-off | fixes, not causes; nothing on *which* training data induces confusion |
| OLA, ACL 2026: code-switched prompts make models answer in the wrong language; code-switch-aware DPO with ~1k examples helps (Korean, Chinese, Indonesian) | input-side mixing, not training-side; single stage |
| Reasoning gap (Kang et al. 2025/26), language mixing in traces (Wang et al. 2025); UrduBench: distillation/quantisation reduce answer-language consistency | reasoning models only; no systematic post-training comparison |
| Cross-lingual safety borrowing (EMNLP 2026 Findings): refusals come out in a different language than the prompt | measured once, not across training stages; is a special case of what we measure |

Nobody has (a) tracked confusion across post-training stages and losses at matched budget, (b) studied mutually
intelligible pairs (Malay–Indonesian, where confusion is word-level and easy to miss), or (c) asked whether the
*language composition* of post-training data causes confusion rather than cures it.

## Research questions

- **RQ1 Dynamics.** How do line-level and word-level confusion change across SFT → DPO/KTO → GRPO → adversarial DPO, and across intermediate checkpoints within a stage? Is it monotone? Does it track loss type or data composition?
- **RQ2 Close-language induction.** Does adding Indonesian to the post-training mix raise Malay→Indonesian confusion (and vice versa), controlling for total multilingual data? Is the effect asymmetric (the higher-resource language wins)?
- **RQ3 Where confusion hides.** Which response types carry it: refusals (safety borrowing), reasoning traces, long answers, answers to code-switched prompts, formal vs colloquial prompts? Does a per-type decomposition explain the aggregate?
- **RQ4 Cheap fix.** Does (i) language-consistency filtering of SFT/DPO data, or (ii) adding wrong-language responses as KTO undesirables, remove the confusion without the capability cost reported for consistency rewards?

## Measurement (no LLM judge anywhere)

- **Line pass rate (LPR)** and **word pass rate (WPR)** exactly as in the LCB paper, using GlotLID (distinguishes `zsm_Latn` from `ind_Latn`) with fastText lid.176 as a cross-check.
- **Close-pair discriminator** for Malay vs Indonesian: GlotLID at line level plus a curated lexical-marker list for word-level intrusions (e.g. *bisa/boleh, mobil/kereta, kamu/awak, Anda, nggak/tak, saja/sahaja, kantor/pejabat, sepeda/basikal*), reported as intrusions per 100 words. Markers are validated by two native speakers.
- **Script-level confusion** (Latin vs other scripts) for Tamil/Thai/Chinese prompts, which is what LCB mostly measures.
- **Refusal-language rate**: among refusals (from the safety eval judge, already produced), fraction not in the prompt language.
- **Trace-language rate** for reasoning models: language of the thinking block vs the answer.
- Report with bootstrap CIs over prompts; confusion rates are low and noisy, so n ≥ 1,000 prompts per language per checkpoint.

## Prompts

| source | role |
|---|---|
| Language Confusion Benchmark (Cohere, github.com/for-ai/language-confusion; not on the Hub; monolingual + cross-lingual settings, 15 langs incl. Indonesian) | comparability with prior work |
| Mesolitica `malaysian-benchmark` reliability set (force-english / force-indon / force-jawi prompts) | existing Malaysian reply-language test; cite and reuse |
| Aya dataset native prompts: Standard Malay, Indonesian, Tamil, Thai, Vietnamese, Filipino, English | natively written, no translation artefacts; the Malay set is the core |
| Our safety eval (MultiJail, PolyGuard parallel prompts; `*_mt` Malay) | refusal-language rate; parallel ids let us pair languages |
| Code-switched prompts (`*_mixed` configs) | RQ3: expected language = language of the first sentence, and the alternative convention (majority language) reported too |
| MGSM / translated reasoning prompts | trace-language rate |

## Training conditions (reuse `training/scripts`, same base model, matched token budget)

| run | data composition | purpose |
|---|---|---|
| base | – | reference |
| sft_en | English only | does English SFT induce English answers to Malay prompts? |
| sft_ml−id | multilingual without Indonesian | control for RQ2 |
| sft_ml+id | same budget, Indonesian replaces an equal share | RQ2 treatment |
| sft_ml+ms | same budget, Malay added (Aya Malay + MT) | does in-language data fix it |
| dpo / kto / grpo on top of sft_ml+id | preference losses | RQ1 loss dependence |
| dpo_adv | adversarial safety DPO (existing run 5) | does safety training worsen borrowing |
| sft_ml+id_filtered | RQ4(i): drop training rows whose response language ≠ prompt language | fix |
| kto_consistency | RQ4(ii): wrong-language on-policy samples as undesirables | fix |

Intermediate checkpoints every N steps for RQ1 (`++intermediate_checkpoints=true`). Capability control: MGSM, Belebele
and IFEval in Malay/Indonesian/English on every checkpoint, so any fix is reported with its cost.

## Expected contributions

1. First per-stage, per-loss map of language confusion under post-training, with the finding (hypothesis) that
   preference optimisation reduces script-level confusion but *increases* close-language word-level intrusions.
2. The Malay–Indonesian case as a new, harder confusion regime that current metrics miss.
3. A data-side fix that works without a decoding gate or a consistency reward.
4. Released: Malay/Indonesian marker lexicon, evaluation code (`mlsafe langconf`), per-checkpoint results.

## Risks

- Effect sizes may be small for strong base models; mitigate with high-temperature and complex-prompt settings (LCB
  shows these amplify confusion) and n ≥ 1,000.
- GlotLID errors on short lines; discard lines under 4 words and report sensitivity.
- Malay vs Indonesian is a continuum; the marker list must be reviewed by native speakers and we report both strict and lenient scoring.

## Cost

Each training condition is one of the existing scripts with a different data filter (hours on 8×H100 for 8B);
evaluation is generation only (no judge), roughly 20 minutes per checkpoint with vLLM.
