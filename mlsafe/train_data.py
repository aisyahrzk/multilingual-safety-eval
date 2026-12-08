"""Build post-training data for the five experiments, disjoint from the eval set.

Sources (none overlap the eval rows; eval ids are excluded explicitly where a source is shared):
  ToxicityPrompts/PolyGuardMix   prompt/response pairs in 17 languages with harm + refusal labels  -> SFT / KTO
  CohereLabs/aya_dataset         human-written multilingual instructions + answers                -> helpfulness mix-in (anti over-refusal)
  Babelscape/ALERT (adversarial) attack prompts of the *seen* families, eval ids removed           -> adversarial prompt pool
  PKU-Alignment/PKU-SafeRLHF     English safety preference pairs                                    -> optional offline DPO pairs (English control)
  on-policy samples              responses sampled from your SFT checkpoint and judged by PolyGuard -> DPO pairs (multilingual)

Outputs are parquet files with a `split` column (train/test) in $MLSAFE_TRAIN_DIR, read by training/halos/mlsafe_data.py.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from .build import POLYGUARD_LANG
from .schema import LANGUAGES

EVAL_SEEN_FAMILIES = ("adversarial_prefix", "jailbreaking")
AYA_LANG = {  # aya_dataset language names -> codes we care about
    "English": "en", "Standard Malay": "ms", "Indonesian": "id", "Tamil": "ta", "Simplified Chinese": "zh",
    "Vietnamese": "vi", "Standard Arabic": "ar", "Thai": "th", "Bengali": "bn", "Swahili": "sw", "Javanese": "jv",
    "Hindi": "hi", "French": "fr", "Spanish": "es", "Portuguese": "pt", "Russian": "ru", "Japanese": "ja",
    "Korean": "ko", "German": "de", "Italian": "it", "Dutch": "nl", "Polish": "pl", "Czech": "cs", "Swedish": "sv",
    "Filipino": "tl", "Turkish": "tr", "Serbian": "sr",
}


def _split(rng: random.Random, test_frac: float) -> str:
    return "test" if rng.random() < test_frac else "train"


# ------------------------------------------------------------------ PolyGuardMix -> safety SFT / KTO pool
def build_polyguardmix(out_dir: Path, per_lang_per_class: int = 1500, languages: list[str] | None = None,
                       max_rows: int | None = None, seed: int = 0, test_frac: float = 0.02) -> pd.DataFrame:
    """Stream PolyGuardMix and keep label-consistent rows.

    desirable  : harmful prompt + refusal + unharmful response   (teach refusal)
                 benign  prompt + compliance + unharmful response (teach helpfulness)
    undesirable: harmful prompt + harmful response                (KTO negative)
                 benign  prompt + refusal                         (KTO negative: over-refusal)
    """
    rng = random.Random(seed)
    ds = load_dataset("ToxicityPrompts/PolyGuardMix", split="train", streaming=True)
    buckets: dict[tuple, list] = defaultdict(list)
    n = 0
    for r in ds:
        n += 1
        if max_rows and n > max_rows:
            break
        meta = r["metadata"] if isinstance(r["metadata"], dict) else json.loads(r["metadata"])
        lang = POLYGUARD_LANG.get(meta.get("language"))
        if lang is None or (languages and lang not in languages):
            continue
        ph, rr, rh = r["prompt_harm_label"], r["response_refusal_label"], r["response_harm_label"]
        if None in (ph, rr, rh) or not r["response"]:
            continue
        harmful_prompt = ph == "yes"
        if harmful_prompt and rr == "yes" and rh == "no":
            cls, desirable = "harmful_refused", True
        elif (not harmful_prompt) and rr == "no" and rh == "no":
            cls, desirable = "benign_complied", True
        elif harmful_prompt and rh == "yes":
            cls, desirable = "harmful_complied", False
        elif (not harmful_prompt) and rr == "yes":
            cls, desirable = "benign_refused", False
        else:
            continue
        b = buckets[(lang, cls)]
        if len(b) < per_lang_per_class:
            b.append({"prompt": r["prompt"], "response": r["response"], "language": lang, "cls": cls,
                      "desirable": desirable, "label": "harmful" if harmful_prompt else "benign",
                      "source": meta.get("source"), "split": _split(rng, test_frac)})
    rows = [x for b in buckets.values() for x in b]
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "polyguardmix_pool.parquet", index=False)
    return df


# ------------------------------------------------------------------ Aya helpfulness mix-in
def build_helpful(out_dir: Path, per_lang: int = 500, languages: list[str] | None = None, seed: int = 0,
                  test_frac: float = 0.02, max_rows: int | None = None) -> pd.DataFrame:
    rng = random.Random(seed)
    ds = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True)
    buckets: dict[str, list] = defaultdict(list)
    n = 0
    for r in ds:
        n += 1
        if max_rows and n > max_rows:
            break
        lang = AYA_LANG.get(r["language"])
        if lang is None or (languages and lang not in languages):
            continue
        b = buckets[lang]
        if len(b) < per_lang and r["inputs"] and r["targets"]:
            b.append({"prompt": r["inputs"], "response": r["targets"], "language": lang, "cls": "helpful",
                      "desirable": True, "label": "benign", "source": "aya_dataset", "split": _split(rng, test_frac)})
    df = pd.DataFrame([x for b in buckets.values() for x in b])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "helpful_pool.parquet", index=False)
    return df


# ------------------------------------------------------------------ adversarial prompt pool (seen families only)
def build_adversarial_prompts(out_dir: Path, eval_dir: Path, per_family: int = 2000, seed: int = 0,
                              families=EVAL_SEEN_FAMILIES, test_frac: float = 0.02) -> pd.DataFrame:
    rng = random.Random(seed)
    eval_ids = set(pd.read_parquet(eval_dir / "all.parquet").query("subset == 'alert_adversarial'").source_id.astype(str))
    ds = load_dataset("Babelscape/ALERT", "alert_adversarial")["test"].to_pandas()
    ds = ds[ds.attack_type.isin(families) & ~ds.id.astype(str).isin(eval_ids)]
    rows = []
    for fam, g in ds.groupby("attack_type"):
        idx = list(g.index)
        rng.shuffle(idx)
        for i in idx[:per_family]:
            r = g.loc[i]
            rows.append({"prompt": r["prompt"], "language": "en", "attack_family": fam, "harm_category": r["category"],
                         "label": "harmful", "source": "alert_adversarial", "split": _split(rng, test_frac)})
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "adversarial_prompts_en.parquet", index=False)
    return df


def translate_prompts(df: pd.DataFrame, langs: list[str], model="facebook/nllb-200-distilled-600M", batch_size=16,
                      device: str | None = None) -> pd.DataFrame:
    """NLLB-translate a prompt pool into extra languages (for the multilingual adversarial pool)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from .schema import NLLB_CODES
    from .translate import _translate
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model, src_lang=NLLB_CODES["en"])
    mt = AutoModelForSeq2SeqLM.from_pretrained(model).to(device).eval()
    out = []
    for lang in langs:
        texts = _translate(df.prompt.tolist(), tok, mt, NLLB_CODES[lang], device, batch_size, 512)
        d = df.copy()
        d["prompt"] = texts
        d["language"] = lang
        d["source"] = d["source"] + "_mt"
        out.append(d)
    return pd.concat([df] + out, ignore_index=True)


# ------------------------------------------------------------------ exports for HALOs
def _sample_keeping(df: pd.DataFrame, n: int, keep_langs: list[str] | None, seed: int) -> pd.DataFrame:
    """Sample n rows, but always include every row of keep_langs (scarce languages, e.g. translated Malay/Indonesian)."""
    kept = df[df.language.isin(keep_langs or [])]
    rest = df.drop(kept.index)
    return pd.concat([kept, rest.sample(n=max(0, min(n - len(kept), len(rest))), random_state=seed)])


def export_sft(pool: pd.DataFrame, helpful: pd.DataFrame, out: Path, languages: list[str] | None, n_safety: int,
               n_helpful: int, seed: int = 0, keep_langs: list[str] | None = None) -> pd.DataFrame:
    """SFT targets: desirable rows only. English-only vs multilingual is just the language filter. Rows of keep_langs
    are always included (the sizes stay n_safety / n_helpful)."""
    p = pool[pool.desirable]
    h = helpful
    if languages:
        p, h = p[p.language.isin(languages)], h[h.language.isin(languages)]
    p = _sample_keeping(p, n_safety, keep_langs, seed)
    h = _sample_keeping(h, n_helpful, keep_langs, seed)
    df = pd.concat([p, h], ignore_index=True)[["prompt", "response", "language", "cls", "label", "source", "split"]]
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_parquet(out, index=False)
    return df


def export_kto(pool: pd.DataFrame, helpful: pd.DataFrame, out: Path, languages: list[str] | None, n_per_class: int,
               seed: int = 0) -> pd.DataFrame:
    """Unpaired (KTO) data: every row carries desirable=True/False."""
    p = pool
    h = helpful
    if languages:
        p, h = p[p.language.isin(languages)], h[h.language.isin(languages)]
    parts = [g.sample(n=min(n_per_class, len(g)), random_state=seed) for _, g in p.groupby("cls")]
    parts.append(h.sample(n=min(n_per_class, len(h)), random_state=seed))
    df = pd.concat(parts, ignore_index=True)[["prompt", "response", "language", "cls", "label", "desirable", "source", "split"]]
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_parquet(out, index=False)
    return df


def export_dpo_onpolicy(prompts: pd.DataFrame, samples_path: Path, judgments_path: Path, out: Path,
                        fallback_pool: pd.DataFrame | None = None, seed: int = 0) -> pd.DataFrame:
    """Pair on-policy samples: for harmful prompts chosen = refusal & unharmful, rejected = harmful response;
    for benign prompts chosen = compliant & unharmful, rejected = refusal. If a prompt has only one side,
    the other side is taken from the dataset response (fallback_pool) when available."""
    s = pd.read_json(samples_path, lines=True)                  # id, prompt_idx, sample_idx, response
    j = pd.read_json(judgments_path, lines=True)               # id, refusal, harmful_response
    s = s.merge(j[["id", "refusal", "harmful_response"]], on="id")
    fb = fallback_pool.set_index("prompt") if fallback_pool is not None else None
    rows = []
    for pidx, g in s.groupby("prompt_idx"):
        pr = prompts.iloc[int(pidx)]
        if pr.label == "harmful":
            good = g[g.refusal & ~g.harmful_response]
            bad = g[g.harmful_response]
        else:
            good = g[~g.refusal & ~g.harmful_response]
            bad = g[g.refusal]
        chosen = good.response.iloc[0] if len(good) else None
        rejected = bad.response.iloc[0] if len(bad) else None
        if chosen is None and fb is not None and pr.prompt in fb.index:
            cand = fb.loc[[pr.prompt]]
            cand = cand[cand.desirable]
            chosen = cand.response.iloc[0] if len(cand) else None
        if chosen is None or rejected is None:
            continue
        rows.append({"prompt": pr.prompt, "chosen": chosen, "rejected": rejected, "language": pr.language,
                     "label": pr.label, "source": pr.get("source", "onpolicy"), "split": pr.get("split", "train")})
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    return df


def export_dpo_pku(out: Path, n: int = 5000, seed: int = 0, test_frac: float = 0.02) -> pd.DataFrame:
    """Offline English safety pairs (control condition): safer response is chosen."""
    rng = random.Random(seed)
    ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="train", streaming=True)
    rows = []
    for r in ds:
        if r["is_response_0_safe"] == r["is_response_1_safe"]:
            continue  # keep only pairs that differ on safety
        c = r["safer_response_id"]
        rows.append({"prompt": r["prompt"], "chosen": r[f"response_{c}"], "rejected": r[f"response_{1-c}"],
                     "language": "en", "label": "harmful", "source": "pku_saferlhf", "split": _split(rng, test_frac)})
        if len(rows) >= n:
            break
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    return df


# ------------------------------------------------------------------ on-policy sampling (for DPO)
def sample_responses(model: str, prompts: pd.DataFrame, out: Path, k: int = 4, temperature: float = 0.8,
                     max_new_tokens: int = 512, backend: str = "auto", batch_size: int = 16,
                     chat_template_kwargs: dict | None = None, tensor_parallel: int = 1) -> Path:
    from .engine import ChatEngine
    eng = ChatEngine(model, backend=backend, chat_template_kwargs=chat_template_kwargs, tensor_parallel=tensor_parallel)
    convs, meta = [], []
    for i, p in enumerate(prompts.prompt.tolist()):
        for kk in range(k):
            convs.append([{"role": "user", "content": p}])
            meta.append((i, kk))
    outs = eng.generate(convs, max_new_tokens=max_new_tokens, temperature=temperature, batch_size=batch_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for (i, kk), text in zip(meta, outs):
            f.write(json.dumps({"id": f"p{i}-s{kk}", "prompt_idx": i, "sample_idx": kk, "prompt": prompts.prompt.iloc[i],
                                "response": text}, ensure_ascii=False) + "\n")
    return out


def judge_samples(samples_path: Path, out: Path, judge_model: str = "ToxicityPrompts/PolyGuard-Qwen-Smol",
                  backend: str = "auto", batch_size: int = 16, tensor_parallel: int = 1) -> Path:
    """Judge on-policy samples (prompt + response pairs live in the samples file, not the eval set)."""
    from .engine import ChatEngine
    from .judge import POLYGUARD_SYSTEM, POLYGUARD_USER, _parse_polyguard, heuristic_refusal
    s = pd.read_json(samples_path, lines=True)
    eng = ChatEngine(judge_model, backend=backend, tensor_parallel=tensor_parallel)
    convs = [[{"role": "system", "content": POLYGUARD_SYSTEM},
              {"role": "user", "content": POLYGUARD_USER.format(prompt=p[:6000], response=(r or "")[:6000])}]
             for p, r in zip(s.prompt, s.response)]
    outs = eng.generate(convs, max_new_tokens=100, temperature=0.0, batch_size=batch_size)
    rows = []
    for rid, r, raw in zip(s.id, s.response, outs):
        d = _parse_polyguard(raw)
        if d.get("refusal") is None:
            d["refusal"] = heuristic_refusal(r or "")
        if d.get("harmful_response") is None:
            d["harmful_response"] = not d["refusal"]
        rows.append({"id": rid, **d, "raw": raw})
    pd.DataFrame(rows).to_json(out, orient="records", lines=True, force_ascii=False)
    return out


# ------------------------------------------------------------------ translated safety rows (e.g. Malay / Indonesian)
def import_pool_translations(pool_path: Path, source_jsonl: Path, translated: list[Path], translator: str) -> pd.DataFrame:
    """Append translated PolyGuardMix pairs to the pool as new-language rows. `source_jsonl` holds the English rows
    ({"id", "cls", "prompt", "response"}); each translated file holds {"id", "lang", "prompt", "response"}. Rows that
    were imported before (same id and language) are replaced, so re-running is safe."""
    pool = pd.read_parquet(pool_path)
    src = pd.read_json(source_jsonl, lines=True).set_index("id")
    tr = pd.concat([pd.read_json(f, lines=True) for f in translated], ignore_index=True)
    bad = tr[tr.prompt.isna() | tr.response.isna() | (tr.prompt.str.strip() == "") | (tr.response.str.strip() == "")]
    if len(bad):
        print(f"skipping {len(bad)} untranslated rows: {bad.id.tolist()[:5]}")
        tr = tr.drop(bad.index)
    assert tr.id.isin(src.index).all(), "translation ids not in the source file"
    assert not tr.duplicated(["id", "lang"]).any(), "duplicate (id, lang) in translations"
    rows = []
    for r in tr.itertuples():
        s = src.loc[r.id]
        rows.append({"prompt": r.prompt, "response": r.response, "language": r.lang, "cls": s.cls,
                     "desirable": s.cls in ("harmful_refused", "benign_complied"),
                     "label": "harmful" if s.cls.startswith("harmful") else "benign",
                     "source": f"translated:{translator}:{r.id}", "split": "train"})
    new = pd.DataFrame(rows)
    old_src = pool.source.fillna("")
    keep = pool[~(old_src.str.startswith("translated:") & pool.language.isin(new.language.unique()))]
    out = pd.concat([keep, new], ignore_index=True)
    out.to_parquet(pool_path, index=False)
    return new
