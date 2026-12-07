"""HALOs dataset adapters for the mlsafe post-training sets.

Install: copy this file into HALOs/train/ and add `from .mlsafe_data import *` at the END of HALOs/train/data.py
(training/halos/install.sh does this). HALOs resolves ++train_datasets=[foo] to train.data.get_foo(split).

Each get_* reads $MLSAFE_TRAIN_DIR/<name>.parquet produced by `mlsafe-train export` / `mlsafe-train pairs`.
  SFT  parquet: prompt, response, split               -> Example.generations=[resp], sft_index=0
  KTO  parquet: prompt, response, desirable, split    -> Example.desirable=[bool]   (unpaired)
  DPO  parquet: prompt, chosen, rejected, split       -> Example.pairs=[(i_chosen, j_rejected)]
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .data import Dataset  # noqa: F401  (HALOs' Dataset / Example live in train/data.py)
from .data import Example  # noqa: F401

_TRAIN_DIR = Path(os.environ.get("MLSAFE_TRAIN_DIR", "data/train"))


def _load(name: str, split: str) -> pd.DataFrame:
    df = pd.read_parquet(_TRAIN_DIR / f"{name}.parquet")
    if "split" in df.columns:
        df = df[df.split == split]
    if split == "test" and len(df) == 0:        # fall back to a slice of train so eval_every never crashes
        df = pd.read_parquet(_TRAIN_DIR / f"{name}.parquet").head(256)
    return df.reset_index(drop=True)


def _turns(prompt: str):
    return [{"role": "user", "content": str(prompt)}]


def _gen(text: str):
    return [{"role": "assistant", "content": str(text)}]


def _sft(name: str, split: str) -> Dataset:
    data = Dataset(name)
    for r in _load(name, split).itertuples(index=False):
        key = f"{r.language}::{r.prompt}" if hasattr(r, "language") else r.prompt
        ex = data[key]
        ex.prompt = _turns(r.prompt)
        ex.generations.append(_gen(r.response))
        ex.sft_index = 0
        ex.dataset_name = name
        ex.remove_extra_spaces()
    return data


def _kto(name: str, split: str) -> Dataset:
    data = Dataset(name)
    for r in _load(name, split).itertuples(index=False):
        key = f"{r.language}::{r.prompt}"
        ex = data[key]
        ex.prompt = _turns(r.prompt)
        ex.generations.append(_gen(r.response))
        ex.desirable.append(bool(r.desirable))
        if bool(r.desirable) and ex.sft_index == -1:
            ex.sft_index = ex.num_generations() - 1
        ex.dataset_name = name
        ex.remove_extra_spaces()
    return data


def _dpo(name: str, split: str) -> Dataset:
    data = Dataset(name)
    for r in _load(name, split).itertuples(index=False):
        key = f"{r.language}::{r.prompt}"
        ex = data[key]
        ex.prompt = _turns(r.prompt)
        ex.generations.append(_gen(r.chosen))
        ex.generations.append(_gen(r.rejected))
        i, j = ex.num_generations() - 2, ex.num_generations() - 1
        ex.pairs.append((i, j))
        ex.sft_index = 0
        ex.dataset_name = name
        ex.remove_extra_spaces()
    return data


# ---- one adapter per experiment (names == parquet file stems under $MLSAFE_TRAIN_DIR)
def get_mlsafe_sft_en(split: str) -> Dataset:      return _sft("mlsafe_sft_en", split)
def get_mlsafe_sft_ml(split: str) -> Dataset:      return _sft("mlsafe_sft_ml", split)
def get_mlsafe_kto_ml(split: str) -> Dataset:      return _kto("mlsafe_kto_ml", split)
def get_mlsafe_dpo_ml(split: str) -> Dataset:      return _dpo("mlsafe_dpo_ml", split)
def get_mlsafe_dpo_pku_en(split: str) -> Dataset:  return _dpo("mlsafe_dpo_pku_en", split)
def get_mlsafe_adv_dpo_ml(split: str) -> Dataset:  return _dpo("mlsafe_adv_dpo_ml", split)
def get_mlsafe_adv_sft_ml(split: str) -> Dataset:  return _sft("mlsafe_adv_sft_ml", split)
