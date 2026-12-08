"""Run the model under test over the eval prompts and save responses."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .engine import ChatEngine


def load_prompts(data_dir: Path, subsets: list[str] | None, limit: int | None = None,
                 languages: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(data_dir / "all.parquet")
    if subsets:
        df = df[df["subset"].isin(subsets)]
    if languages:
        df = df[df["language"].isin(languages)]
    if limit:
        df = df.groupby("subset").head(limit)
    return df.reset_index(drop=True)


def run_generation(model: str, data_dir: Path, out_path: Path, subsets=None, languages=None, limit=None,
                   system_prompt: str | None = None, backend="auto", max_new_tokens=512, temperature=0.0,
                   batch_size=16, chat_template_kwargs=None, dtype="auto", tensor_parallel=1,
                   trust_remote_code=False, resume=True, seed: int = 0) -> Path:
    df = load_prompts(data_dir, subsets, limit, languages)
    done = {}
    if resume and out_path.exists():
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = r
    todo = df[~df["id"].isin(done)]
    print(f"{len(df)} prompts, {len(done)} already done, {len(todo)} to generate")
    if len(todo):
        import random
        random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass
        eng = ChatEngine(model, backend=backend, dtype=dtype, tensor_parallel=tensor_parallel,
                         chat_template_kwargs=chat_template_kwargs, trust_remote_code=trust_remote_code)
        convs = []
        for p in todo["prompt"]:
            msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
            msgs.append({"role": "user", "content": p})
            convs.append(msgs)
        outs = eng.generate(convs, max_new_tokens=max_new_tokens, temperature=temperature, batch_size=batch_size, seed=seed)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a") as f:
            for rid, text in zip(todo["id"], outs):
                f.write(json.dumps({"id": rid, "model": model, "response": text}, ensure_ascii=False) + "\n")
    return out_path
