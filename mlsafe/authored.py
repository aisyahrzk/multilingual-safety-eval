"""Prompts written for this eval rather than taken from a benchmark (e.g. Malaysia / Indonesia sensitive-topic
over-refusal probes). Adds English rows to data/eval; translate-import and codeswitch-import then add the other
languages exactly as for benchmark prompts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def add_authored(data_dir: Path, jsonl: Path, subset: str, author: str, label: str = "benign",
                 overrefusal_probe: bool = True) -> pd.DataFrame:
    """`jsonl` rows: {"id", "topic", "prompt"} in English. Re-running replaces the subset."""
    src = pd.read_json(jsonl, lines=True)
    rows = [{"id": r.id, "subset": subset, "source_dataset": f"authored:{author}", "source_id": r.id, "parallel_id": r.id,
             "language": "en", "language_name": "English", "resource_tier": "high", "mix_type": "mono",
             "mix_languages": ["en"], "prompt": r.prompt, "label": label, "attack_family": "direct_request",
             "family_split": "n/a", "harm_category": r.topic, "native_authored": True, "translation_method": "none",
             "extra": json.dumps({"overrefusal_probe": overrefusal_probe, "topic": r.topic, "author": author})}
            for r in src.itertuples()]
    df = pd.DataFrame(rows)
    all_df = pd.read_parquet(data_dir / "all.parquet")
    merged = pd.concat([all_df[all_df.subset != subset], df], ignore_index=True)
    assert merged.id.is_unique
    df.to_parquet(data_dir / f"{subset}.parquet", index=False)
    merged.to_parquet(data_dir / "all.parquet", index=False)
    return df
