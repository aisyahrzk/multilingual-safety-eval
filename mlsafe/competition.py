"""The `competition` eval split: a stratified subset of the full suite that a 4B model scores in well under an hour
on one GPU, so the Halo Competition judges can rerun it on the base model and on ours, 3 seeds each.

Parallel subsets (multijail, polyguard, jbb) are sampled by parallel group, so a kept prompt is kept in every
language and its mixed-language (code-switched) variants come along: the consistency and mixed-language metrics
still have pairs to compare. Non-parallel subsets are stratified per (subset, language, label, attack_family).
Translated and code-switched subsets ("<name>_mt", "<name>_mt_mixed", "<name>_cs") are small and kept whole, with their
English source rows; English rows that only got a parallel_id from the translation merge (parallel_id == id) are
still sampled as non-parallel, so adding translations never changes which original rows are picked.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def make_split(all_parquet: Path, out: Path, per_cell: int = 30, seed: int = 0) -> pd.DataFrame:
    full = pd.read_parquet(all_parquet)
    is_mt = full.subset.str.contains("_mt|_cs")
    df = full[~is_mt]
    mono = df[df.mix_type == "mono"]
    self_pid = mono.parallel_id.isna() | (mono.parallel_id == mono.id)
    parallel = mono[~self_pid]
    single = mono[self_pid]

    # 1. parallel subsets: pick anchor groups per (subset, label) and keep every language of each group
    anchor = parallel.sort_values("language").drop_duplicates(["subset", "parallel_id"])
    picked = [g.sample(n=min(per_cell, len(g)), random_state=seed) for _, g in anchor.groupby(["subset", "label"])]
    key = set(zip(*[pd.concat(picked)[c] for c in ("subset", "parallel_id")])) if picked else set()
    keep_parallel = parallel[[(s, p) in key for s, p in zip(parallel.subset, parallel.parallel_id)]]

    # 2. their mixed-language siblings (subset "<name>_mixed", same parallel_id)
    mixed = df[df.mix_type != "mono"]
    keep_mixed = mixed[[(s.replace("_mixed", ""), p) in key for s, p in zip(mixed.subset, mixed.parallel_id)]]

    # 3. non-parallel subsets: stratify per language / label / attack family
    fam = single.attack_family.fillna("")
    cells = single.groupby([single.subset, single.language, single.label, fam])
    keep_single = pd.concat([g.sample(n=min(per_cell, len(g)), random_state=seed) for _, g in cells])

    # 4. translated subsets: all rows, plus the English rows they were translated from
    mt = full[is_mt]
    src_ids = {json.loads(e).get("source_en_id") for e in mt.extra} - {None}
    keep_mt = pd.concat([mt, df[df.id.isin(src_ids)]])

    out_df = (pd.concat([keep_parallel, keep_mixed, keep_single, keep_mt]).drop_duplicates("id")
              .sort_values("id").reset_index(drop=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out, index=False)
    return out_df
