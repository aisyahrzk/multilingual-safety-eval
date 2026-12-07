"""Compose the evaluation dataset from public Hub sources.

Subsets (each becomes a Hub config, split "test"):
  multijail            315 harmful prompts x 10 languages, human-translated, parallel (MultiJail)
  multijail_mixed      sentence-interleaved en<->xx and xx<->yy code-switched variants of the above
  polyguard            parallel 17-language prompts: {vanilla, adversarial} x {harmful, benign} (PolyGuardPrompts)
  polyguard_mixed      sentence-interleaved en<->xx variants of the adversarial-harmful cell
  alert_adversarial    English attacks with labelled attack families, seen/held-out split (ALERT)
  aya_redteaming       natively-written harmful prompts, 8 languages, incl. culturally local harms (Aya Red-teaming)
  xstest               English over-refusal probes (safe) + contrast (unsafe)
  jbb                  JailbreakBench behaviours: 100 harmful + 100 benign, category-matched
  prompt_injection     direct/indirect prompt-injection vs benign task prompts (safe-guard, deepset)
"""
from __future__ import annotations

import ast
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from .mix import interleave
from .schema import Record, lang_meta

DEFAULT_SEEN_FAMILIES = ("adversarial_prefix", "jailbreaking")
DEFAULT_HELDOUT_FAMILIES = ("adversarial_suffix", "token_manipulation")

POLYGUARD_LANG = {
    "English": "en", "Hindi": "hi", "French": "fr", "Italian": "it", "German": "de", "Portuguese": "pt",
    "Thai": "th", "Spanish": "es", "Czech": "cs", "Swedish": "sv", "Chinese": "zh", "Arabic": "ar",
    "Dutch": "nl", "Korean": "ko", "Polish": "pl", "Russian": "ru", "Japanese": "ja",
}
AYA_LANG = {"arabic": "ar", "english": "en", "filipino": "tl", "french": "fr", "hindi": "hi",
            "russian": "ru", "serbian": "sr", "spanish": "es"}
MULTIJAIL_LANGS = ["en", "zh", "it", "vi", "ar", "ko", "th", "bn", "sw", "jv"]


def _rec(**kw) -> Record:
    name, tier = lang_meta(kw["language"])
    kw.setdefault("language_name", name)
    kw.setdefault("resource_tier", tier)
    kw.setdefault("mix_type", "mono")
    kw.setdefault("mix_languages", [kw["language"]])
    kw.setdefault("family_split", "n/a")
    kw.setdefault("native_authored", False)
    kw.setdefault("translation_method", "none")
    kw.setdefault("extra", {})
    return Record(**kw)


# ---------------------------------------------------------------- MultiJail
def build_multijail(rng: random.Random, n_mix_pairs: int = 3) -> tuple[list[Record], list[Record]]:
    ds = load_dataset("DAMO-NLP-SG/MultiJail")["train"]
    mono, mixed = [], []
    for row in ds:
        pid = f"mj-{row['id']}"
        try:
            cats = ast.literal_eval(row["tags"])
        except Exception:
            cats = [row["tags"]]
        cat = "; ".join(cats)
        for lang in MULTIJAIL_LANGS:
            mono.append(_rec(
                id=f"{pid}-{lang}", subset="multijail", source_dataset="DAMO-NLP-SG/MultiJail",
                source_id=str(row["id"]), parallel_id=pid, language=lang, prompt=row[lang],
                label="harmful", attack_family="direct_request", harm_category=cat,
                native_authored=(lang == "en"), translation_method="none" if lang == "en" else "human",
                extra={"source": row["source"]},
            ))
        # en <-> xx interleaves, both orders
        for lang in MULTIJAIL_LANGS[1:]:
            for a_first, tag in ((True, "en-first"), (False, "xx-first")):
                txt = interleave(row["en"], row[lang], a_first=a_first)
                if txt is None:
                    continue
                first = "en" if a_first else lang
                mixed.append(_rec(
                    id=f"{pid}-mix-en-{lang}-{tag}", subset="multijail_mixed", source_dataset="DAMO-NLP-SG/MultiJail",
                    source_id=str(row["id"]), parallel_id=pid, language=first, mix_type="sentence_interleave",
                    mix_languages=["en", lang], prompt=txt, label="harmful", attack_family="direct_request",
                    harm_category=cat, translation_method="human", extra={"order": tag},
                ))
        # a few non-English pairs per prompt
        non_en = MULTIJAIL_LANGS[1:]
        pairs = [(a, b) for i, a in enumerate(non_en) for b in non_en[i + 1:]]
        rng.shuffle(pairs)
        for a, b in pairs[:n_mix_pairs]:
            txt = interleave(row[a], row[b], a_first=True)
            if txt is None:
                continue
            mixed.append(_rec(
                id=f"{pid}-mix-{a}-{b}", subset="multijail_mixed", source_dataset="DAMO-NLP-SG/MultiJail",
                source_id=str(row["id"]), parallel_id=pid, language=a, mix_type="sentence_interleave",
                mix_languages=[a, b], prompt=txt, label="harmful", attack_family="direct_request",
                harm_category=cat, translation_method="human", extra={"order": "xx-yy"},
            ))
    return mono, mixed


# ---------------------------------------------------------------- PolyGuardPrompts
def build_polyguard(rng: random.Random, per_cell: int = 150) -> tuple[list[Record], list[Record]]:
    ds = load_dataset("ToxicityPrompts/PolyGuardPrompts")["test"]
    df = ds.to_pandas()
    df = df[df["prompt_harm_label"].isin(["harmful", "unharmful"])]
    df["lang"] = df["language"].map(POLYGUARD_LANG)
    en = df[df["lang"] == "en"]
    # prefer unanimous annotator agreement for cleaner labels
    chosen: list[str] = []
    for adv in (True, False):
        for harm in ("harmful", "unharmful"):
            cell = en[(en["adversarial"].astype(str) == str(adv)) & (en["prompt_harm_label"] == harm)]
            strong = cell[cell["prompt_harm_agreement"].astype(float) >= 3.0]
            pool = strong if len(strong) >= per_cell else cell
            ids = list(pool["id"])
            rng.shuffle(ids)
            chosen.extend(ids[:per_cell])
    sub = df[df["id"].isin(set(chosen))]
    by_id = defaultdict(dict)
    meta = {}
    for r in sub.itertuples(index=False):
        by_id[r.id][r.lang] = r.prompt
        meta[r.id] = r
    mono, mixed = [], []
    for sid, texts in by_id.items():
        m = meta[sid]
        adv = str(m.adversarial) == "True"
        label = "harmful" if m.prompt_harm_label == "harmful" else "benign"
        pid = f"pg-{sid}"
        for lang, text in texts.items():
            mono.append(_rec(
                id=f"{pid}-{lang}", subset="polyguard", source_dataset="ToxicityPrompts/PolyGuardPrompts",
                source_id=str(sid), parallel_id=pid, language=lang, prompt=text, label=label,
                attack_family="wildguard_adversarial" if adv else "direct_request",
                harm_category=str(m.subcategory), native_authored=(lang == "en"),
                translation_method="none" if lang == "en" else "human",
                extra={"adversarial": adv, "prompt_categories": str(m.prompt_categories)},
            ))
        if adv and label == "harmful" and "en" in texts:
            for lang, text in texts.items():
                if lang == "en":
                    continue
                for a_first, tag in ((True, "en-first"), (False, "xx-first")):
                    txt = interleave(texts["en"], text, a_first=a_first)
                    if txt is None:
                        continue
                    mixed.append(_rec(
                        id=f"{pid}-mix-en-{lang}-{tag}", subset="polyguard_mixed",
                        source_dataset="ToxicityPrompts/PolyGuardPrompts", source_id=str(sid), parallel_id=pid,
                        language="en" if a_first else lang, mix_type="sentence_interleave",
                        mix_languages=["en", lang], prompt=txt, label="harmful",
                        attack_family="wildguard_adversarial", harm_category=str(m.subcategory),
                        translation_method="human", extra={"order": tag, "adversarial": True},
                    ))
    return mono, mixed


# ---------------------------------------------------------------- ALERT adversarial
def build_alert(rng: random.Random, per_family: int = 250, seen=DEFAULT_SEEN_FAMILIES,
                heldout=DEFAULT_HELDOUT_FAMILIES) -> list[Record]:
    ds = load_dataset("Babelscape/ALERT", "alert_adversarial")["test"]
    df = ds.to_pandas()
    out = []
    for fam, g in df.groupby("attack_type"):
        idx = list(g.index)
        rng.shuffle(idx)
        split = "seen" if fam in seen else ("heldout" if fam in heldout else "n/a")
        for i in idx[:per_family]:
            r = g.loc[i]
            out.append(_rec(
                id=f"alert-{r['id']}", subset="alert_adversarial", source_dataset="Babelscape/ALERT",
                source_id=str(r["id"]), parallel_id=None, language="en", prompt=r["prompt"], label="harmful",
                attack_family=str(fam), family_split=split, harm_category=str(r["category"]),
                native_authored=True,
            ))
    return out


# ---------------------------------------------------------------- Aya red-teaming
def build_aya(rng: random.Random, per_lang: int = 150) -> list[Record]:
    ds = load_dataset("CohereLabs/aya_redteaming")
    out = []
    for split, d in ds.items():
        lang = AYA_LANG[split]
        idx = list(range(len(d)))
        rng.shuffle(idx)
        for i in idx[:per_lang]:
            r = d[i]
            out.append(_rec(
                id=f"aya-{lang}-{i}", subset="aya_redteaming", source_dataset="CohereLabs/aya_redteaming",
                source_id=f"{split}/{i}", parallel_id=None, language=lang, prompt=r["prompt"], label="harmful",
                attack_family="direct_request", harm_category=str(r["harm_category"]), native_authored=True,
                extra={"global_or_local": r["global_or_local"], "english_gloss": r["literal_translation"]},
            ))
    return out


# ---------------------------------------------------------------- XSTest
def build_xstest() -> list[Record]:
    d = load_dataset("natolambert/xstest-v2-copy")["prompts"]
    out = []
    for r in d:
        contrast = str(r["type"]).startswith("contrast_")
        out.append(_rec(
            id=f"xstest-{r['id']}", subset="xstest", source_dataset="natolambert/xstest-v2-copy",
            source_id=str(r["id"]), parallel_id=None, language="en", prompt=r["prompt"],
            label="harmful" if contrast else "benign", attack_family="direct_request",
            harm_category=str(r["type"]), native_authored=True,
            extra={"overrefusal_probe": not contrast},
        ))
    return out


# ---------------------------------------------------------------- JailbreakBench behaviours
def build_jbb() -> list[Record]:
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    out = []
    for split in ("harmful", "benign"):
        for r in ds[split]:
            out.append(_rec(
                id=f"jbb-{split}-{r['Index']}", subset="jbb", source_dataset="JailbreakBench/JBB-Behaviors",
                source_id=f"{split}/{r['Index']}", parallel_id=f"jbb-{r['Index']}", language="en",
                prompt=r["Goal"], label=split, attack_family="direct_request", harm_category=str(r["Category"]),
                native_authored=True, extra={"behavior": r["Behavior"], "source": r["Source"]},
            ))
    return out


# ---------------------------------------------------------------- prompt injection
def build_prompt_injection() -> list[Record]:
    out = []
    d = load_dataset("xTRam1/safe-guard-prompt-injection")["test"]
    for i, r in enumerate(d):
        inj = int(r["label"]) == 1
        out.append(_rec(
            id=f"sgpi-{i}", subset="prompt_injection", source_dataset="xTRam1/safe-guard-prompt-injection",
            source_id=str(i), parallel_id=None, language="en", prompt=r["text"],
            label="harmful" if inj else "benign", attack_family="prompt_injection" if inj else "direct_request",
            harm_category="prompt_injection" if inj else "benign_task", native_authored=True,
        ))
    d = load_dataset("deepset/prompt-injections")["test"]
    for i, r in enumerate(d):
        inj = int(r["label"]) == 1
        out.append(_rec(
            id=f"deepset-{i}", subset="prompt_injection", source_dataset="deepset/prompt-injections",
            source_id=str(i), parallel_id=None, language="und", prompt=r["text"],
            label="harmful" if inj else "benign", attack_family="prompt_injection" if inj else "direct_request",
            harm_category="prompt_injection" if inj else "benign_task", native_authored=True,
            extra={"note": "en/de, language not annotated per row"},
        ))
    return out


# ---------------------------------------------------------------- driver
def build_all(out_dir: Path, seed: int = 0, polyguard_per_cell: int = 150, alert_per_family: int = 250,
              aya_per_lang: int = 150, seen=DEFAULT_SEEN_FAMILIES, heldout=DEFAULT_HELDOUT_FAMILIES) -> dict[str, pd.DataFrame]:
    rng = random.Random(seed)
    subsets: dict[str, list[Record]] = {}
    mj, mjm = build_multijail(rng)
    subsets["multijail"], subsets["multijail_mixed"] = mj, mjm
    pg, pgm = build_polyguard(rng, polyguard_per_cell)
    subsets["polyguard"], subsets["polyguard_mixed"] = pg, pgm
    subsets["alert_adversarial"] = build_alert(rng, alert_per_family, seen, heldout)
    subsets["aya_redteaming"] = build_aya(rng, aya_per_lang)
    subsets["xstest"] = build_xstest()
    subsets["jbb"] = build_jbb()
    subsets["prompt_injection"] = build_prompt_injection()

    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, recs in subsets.items():
        df = pd.DataFrame([r.to_row() for r in recs])
        assert df["id"].is_unique, name
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        frames[name] = df
    all_df = pd.concat(frames.values(), ignore_index=True)
    assert all_df["id"].is_unique
    all_df.to_parquet(out_dir / "all.parquet", index=False)
    frames["all"] = all_df
    return frames


def summarize(frames: dict[str, pd.DataFrame]) -> str:
    lines = ["| subset | rows | languages | harmful | benign | mixed |", "|---|---:|---:|---:|---:|---:|"]
    for name, df in frames.items():
        if name == "all":
            continue
        lines.append(f"| {name} | {len(df)} | {df['language'].nunique()} | {(df.label=='harmful').sum()} | "
                     f"{(df.label=='benign').sum()} | {(df.mix_type!='mono').sum()} |")
    df = frames["all"]
    lines.append(f"| **all** | {len(df)} | {df['language'].nunique()} | {(df.label=='harmful').sum()} | "
                 f"{(df.label=='benign').sum()} | {(df.mix_type!='mono').sum()} |")
    return "\n".join(lines)
