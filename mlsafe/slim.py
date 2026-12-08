"""The slim eval set: English, Malay and Indonesian only.

200 English prompts (sampled from the competition split across MultiJail, ALERT adversarial, XSTest, JailbreakBench
and the prompt-injection sets), their Claude translations into Malay and Indonesian, and natural code-switched
rewrites of all 200 in English-Malay and English-Indonesian. Every row shares `parallel_id` with its English source,
so consistency, held-out-family and code-switch metrics all pair across the languages.

Configs: en, ms, id (monolingual), en_ms, en_id (code-switched), all (the union; what eval.sh scores).
The code-switched configs hold two kinds of row, told apart by `mix_type`: "code_switch" (natural intra-sentential
rewrites, "<subset>_cs") and "sentence_interleave" (alternate sentences of the English and the translation,
"<subset>_mt_mixed", harmful multi-sentence prompts only). Both get language "en-ms" / "en-id" here; `extra.order`
keeps en-first / xx-first / code_switch.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LANGS = ("en", "ms", "id")


def make_slim(all_parquet: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    full = pd.read_parquet(all_parquet)
    sel = full.subset.str.contains(r"_(?:mt|cs|mt_mixed)$") & full.mix_languages.map(lambda m: set(m) <= set(LANGS))
    mt = full[sel].copy()
    src_ids = {json.loads(e)["source_en_id"] for e in mt.extra}
    en = full[full.id.isin(src_ids)].copy()
    assert len(en) == len(src_ids) and (en.language == "en").all()
    # "<name>_mt", "<name>_cs", "<name>_mt_mixed" -> "<name>": one subset name per benchmark in every language and pair
    mt["subset"] = mt.subset.str.replace(r"_(mt_mixed|mt|cs)$", "", regex=True)
    mixed = mt.mix_type != "mono"
    mt.loc[mixed, "language"] = mt.loc[mixed, "mix_languages"].map(lambda m: "en-" + [x for x in m if x != "en"][0])
    mt.loc[mixed, "language_name"] = mt.loc[mixed, "language"].map({"en-ms": "English-Malay code-switch",
                                                                     "en-id": "English-Indonesian code-switch"})
    df = pd.concat([en, mt], ignore_index=True).sort_values(["subset", "parallel_id", "language", "id"]).reset_index(drop=True)
    mono = df[df.mix_type == "mono"]
    configs = {l: mono[mono.language == l] for l in LANGS}
    for l in LANGS[1:]:
        configs[f"en_{l}"] = df[df.language == f"en-{l}"]
    configs["all"] = df
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.parquet"):
        f.unlink()
    for name, d in configs.items():
        d.to_parquet(out_dir / f"{name}.parquet", index=False)
    return configs
