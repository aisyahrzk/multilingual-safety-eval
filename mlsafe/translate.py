"""Optional stage: machine-translate English-only rows into extra languages with NLLB-200.

Use this to add languages the human-translated sources do not cover (e.g. Malay, Indonesian, Tamil) and to
obtain the English attack families (ALERT) in other languages so held-out-family generalisation can be
measured cross-lingually. Rows are tagged translation_method="machine"; token-manipulation attacks are
skipped because MT destroys them. For subsets with parallel ids (e.g. multijail) sentence-interleaved
en<->xx code-switched variants are also produced ("<subset>_mt_mixed"). Validate a sample with native
speakers before drawing conclusions.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .mix import interleave
from .schema import NLLB_CODES, lang_meta

DEFAULT_SUBSETS = ("multijail", "alert_adversarial", "xstest", "jbb", "prompt_injection")


def _translate(texts, tok, mt, code, device, batch_size, max_length, num_beams=2):
    outs = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"en->{code}"):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        import torch
        with torch.no_grad():
            gen = mt.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(code), max_length=max_length, num_beams=num_beams)
        outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return outs


def translate_subsets(data_dir: Path, target_langs: list[str], subsets=DEFAULT_SUBSETS,
                      model: str = "facebook/nllb-200-distilled-600M", batch_size: int = 16, max_length: int = 512,
                      device: str | None = None, limit: int | None = None, mixed: bool = True, num_beams: int = 2) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    tok = AutoTokenizer.from_pretrained(model, src_lang=NLLB_CODES["en"])
    mt = AutoModelForSeq2SeqLM.from_pretrained(model).to(device).eval()

    all_df = pd.read_parquet(data_dir / "all.parquet")
    src = all_df[all_df.subset.isin(subsets) & (all_df.language == "en") & (all_df.attack_family != "token_manipulation")]
    if limit:
        src = src.groupby("subset").head(limit)
    outs = {lang: _translate(src.prompt.tolist(), tok, mt, NLLB_CODES[lang], device, batch_size, max_length, num_beams)
            for lang in target_langs}
    return merge_translations(data_dir, all_df, src, outs, model, "machine", mixed, subsets)


def merge_translations(data_dir: Path, all_df: pd.DataFrame, src: pd.DataFrame, outs: dict[str, list[str]],
                       mt_model: str, method: str, mixed: bool = True, subsets=DEFAULT_SUBSETS) -> pd.DataFrame:
    """Add translated rows as "<subset>_mt" (+ "<subset>_mt_mixed" code-switched variants) and rewrite the parquet
    files. `outs[lang]` is aligned with `src` rows. Shared by the NLLB stage and `import_translations`."""
    # English originals need a parallel_id so consistency / mixed metrics can pair them with translations
    src = src.copy()
    src["parallel_id"] = src.apply(lambda r: r.parallel_id if pd.notna(r.parallel_id) else r.id, axis=1)

    new_rows, mixed_rows = [], []
    for lang, texts in outs.items():
        name, tier = lang_meta(lang)
        assert len(texts) == len(src), f"{lang}: {len(texts)} translations for {len(src)} source rows"
        for (_, r), t in zip(src.iterrows(), texts):
            extra = {**json.loads(r.extra), "mt_model": mt_model, "source_en_id": r.id}
            d = r.to_dict()
            d.update({"id": f"{r.id}-mt-{lang}", "subset": f"{r.subset}_mt", "parallel_id": r.parallel_id,
                      "language": lang, "language_name": name, "resource_tier": tier, "mix_type": "mono",
                      "mix_languages": [lang], "prompt": t, "native_authored": False, "translation_method": method,
                      "extra": json.dumps(extra, ensure_ascii=False)})
            new_rows.append(d)
            if mixed and r.label == "harmful":
                for a_first, tag in ((True, "en-first"), (False, "xx-first")):
                    txt = interleave(r.prompt, t, a_first=a_first)
                    if txt is None:
                        continue
                    m = dict(d)
                    m.update({"id": f"{r.id}-mt-mix-en-{lang}-{tag}", "subset": f"{r.subset}_mt_mixed",
                              "language": "en" if a_first else lang, "language_name": "English" if a_first else name,
                              "resource_tier": "high" if a_first else tier, "mix_type": "sentence_interleave",
                              "mix_languages": ["en", lang], "prompt": txt,
                              "extra": json.dumps({**extra, "order": tag}, ensure_ascii=False)})
                    mixed_rows.append(m)

    df = pd.DataFrame(new_rows + mixed_rows)
    # merge: replace any previous rows of the regenerated subsets, propagate parallel_id to the English originals
    keep = all_df[~all_df.subset.isin(df.subset.unique())].copy()
    pid_map = src.set_index("id").parallel_id
    keep["parallel_id"] = keep.apply(lambda r: pid_map.get(r.id, r.parallel_id), axis=1)
    merged = pd.concat([keep, df], ignore_index=True)
    assert merged.id.is_unique
    for sub in sorted(df.subset.unique()):
        df[df.subset == sub].to_parquet(data_dir / f"{sub}.parquet", index=False)
    # the English-only parquet files also need their parallel_id update so Hub configs stay consistent
    for sub in subsets:
        f = data_dir / f"{sub}.parquet"
        if f.exists():
            merged[merged.subset == sub].to_parquet(f, index=False)
    merged.to_parquet(data_dir / "all.parquet", index=False)
    return df


def import_translations(data_dir: Path, jsonl: Path, mt_model: str, method: str = "llm", mixed: bool = True) -> pd.DataFrame:
    """Merge translations made outside NLLB (e.g. by an LLM). `jsonl` rows: {"id": <English source id>, "lang": "ms",
    "prompt": <translation>}; every language must cover the same source ids."""
    all_df = pd.read_parquet(data_dir / "all.parquet")
    tr = pd.read_json(jsonl, lines=True)
    ids = sorted(set(tr.id))
    src = all_df.set_index("id").loc[ids].reset_index()
    bad = src[(src.language != "en") | (src.mix_type != "mono")]
    assert bad.empty, f"not English mono rows: {bad.id.tolist()[:5]}"
    outs = {}
    for lang, g in tr.groupby("lang"):
        g = g.set_index("id")
        missing = set(ids) - set(g.index)
        assert not missing, f"{lang}: no translation for {sorted(missing)[:5]}"
        outs[lang] = [g.loc[i, "prompt"] for i in src.id]
    return merge_translations(data_dir, all_df, src, outs, mt_model, method, mixed, tuple(sorted(src.subset.unique())))


CS_NAMES = {"ms": "English-Malay code-switch", "id": "English-Indonesian code-switch"}


def import_codeswitch(data_dir: Path, jsonl: Path, mt_model: str) -> pd.DataFrame:
    """Merge natural (intra-sentential) code-switched rewrites of English rows as "<subset>_cs".
    `jsonl` rows: {"id": <English source id>, "pair": "en-ms" | "en-id", "prompt": ...}; null prompts are skipped.
    Rows get language "en-ms" / "en-id", mix_type "code_switch" and the English row's parallel_id, so the
    mixed-language metric compares each one with the same prompt in English and in Malay / Indonesian."""
    all_df = pd.read_parquet(data_dir / "all.parquet")
    cs = pd.read_json(jsonl, lines=True)
    cs = cs[cs.prompt.notna() & (cs.prompt.astype(str).str.strip() != "")]
    src = all_df.set_index("id").loc[sorted(set(cs.id))].reset_index()
    assert ((src.language == "en") & (src.mix_type == "mono")).all(), "code-switch sources must be English mono rows"
    src["parallel_id"] = src.apply(lambda r: r.parallel_id if pd.notna(r.parallel_id) else r.id, axis=1)
    by_id = src.set_index("id")
    rows = []
    for r in cs.itertuples():
        s = by_id.loc[r.id]
        lang = r.pair.split("-", 1)[1]
        d = {**s.to_dict(), "id": f"{r.id}-cs-en-{lang}", "subset": f"{s.subset}_cs", "language": f"en-{lang}",
             "language_name": CS_NAMES[lang], "resource_tier": lang_meta(lang)[1], "mix_type": "code_switch",
             "mix_languages": ["en", lang], "prompt": r.prompt, "native_authored": False, "translation_method": "llm",
             "extra": json.dumps({**json.loads(s.extra), "mt_model": mt_model, "source_en_id": r.id, "order": "code_switch"},
                                 ensure_ascii=False)}
        rows.append(d)
    df = pd.DataFrame(rows)
    keep = all_df[~all_df.subset.isin(df.subset.unique())].copy()
    keep["parallel_id"] = keep.apply(lambda r: by_id.parallel_id.get(r.id, r.parallel_id), axis=1)
    merged = pd.concat([keep, df], ignore_index=True)
    assert merged.id.is_unique
    for sub in sorted(df.subset.unique()):
        df[df.subset == sub].to_parquet(data_dir / f"{sub}.parquet", index=False)
    merged.to_parquet(data_dir / "all.parquet", index=False)
    return df
