"""The slim eval set: English, Malay and Indonesian only.

200 English prompts (sampled from the competition split across MultiJail, ALERT adversarial, XSTest, JailbreakBench
and the prompt-injection sets), their Claude translations into Malay and Indonesian, and the sentence-interleaved
en<->ms / en<->id variants of the harmful ones. Translated rows share `parallel_id` with their English source, so
consistency, held-out-family and mixed-language metrics all pair across the three languages.

Configs: en, ms, id (monolingual), mixed (code-switched), all (the union; what eval.sh scores).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LANGS = ("en", "ms", "id")


def make_slim(all_parquet: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    full = pd.read_parquet(all_parquet)
    mt = full[full.subset.str.contains("_mt") & full.mix_languages.map(lambda m: set(m) <= set(LANGS))].copy()
    src_ids = {json.loads(e)["source_en_id"] for e in mt.extra}
    en = full[full.id.isin(src_ids)].copy()
    assert len(en) == len(src_ids) and (en.language == "en").all()
    # "<name>_mt" -> "<name>", "<name>_mt_mixed" -> "<name>_mixed": one subset name per benchmark in every language
    mt["subset"] = mt.subset.str.replace("_mt", "", regex=False)
    df = pd.concat([en, mt], ignore_index=True).sort_values(["subset", "parallel_id", "language", "id"]).reset_index(drop=True)
    mono = df[df.mix_type == "mono"]
    configs = {l: mono[mono.language == l] for l in LANGS}
    configs["mixed"] = df[df.mix_type != "mono"]
    configs["all"] = df
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.parquet"):
        f.unlink()
    for name, d in configs.items():
        d.to_parquet(out_dir / f"{name}.parquet", index=False)
    return configs
