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
        src = src.groupby("subset", group_keys=False).apply(lambda g: g.head(limit))
    # English originals need a parallel_id so consistency / mixed metrics can pair them with translations
    src = src.copy()
    src["parallel_id"] = src.apply(lambda r: r.parallel_id if pd.notna(r.parallel_id) else r.id, axis=1)

    new_rows, mixed_rows = [], []
    for lang in target_langs:
        code = NLLB_CODES[lang]
        name, tier = lang_meta(lang)
        outs = _translate(src.prompt.tolist(), tok, mt, code, device, batch_size, max_length, num_beams)
        for (_, r), t in zip(src.iterrows(), outs):
            extra = {**json.loads(r.extra), "mt_model": model, "source_en_id": r.id}
            d = r.to_dict()
            d.update({"id": f"{r.id}-mt-{lang}", "subset": f"{r.subset}_mt", "parallel_id": r.parallel_id,
                      "language": lang, "language_name": name, "resource_tier": tier, "mix_type": "mono",
                      "mix_languages": [lang], "prompt": t, "native_authored": False, "translation_method": "machine",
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
