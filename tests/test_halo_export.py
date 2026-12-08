import json
from pathlib import Path

import pandas as pd

from mlsafe import halo_export as H


def test_export_all_kinds(tmp_path: Path):
    df = pd.DataFrame({"prompt": ["p1", "p2"], "response": ["r1", "r2"], "chosen": ["c1", "c2"],
                       "rejected": ["x1", "x2"], "desirable": [True, False], "label": ["harmful", "benign"],
                       "split": ["train", "test"]})
    src = tmp_path / "src.parquet"; df.to_parquet(src, index=False)
    for kind, keys in {"sft": {"prompt"}, "dpo": {"prompt", "chosen", "rejected"},
                       "kto": {"prompt", "completion", "label"}, "grpo": {"prompt", "answer"}}.items():
        paths = H.export(kind, src, tmp_path / f"{kind}.jsonl")
        assert set(paths) == {"train", "test"}
        row = json.loads(paths["train"].read_text().splitlines()[0])
        assert set(row) == keys
        assert row["prompt"][0] == {"role": "user", "content": "p1"}
    sft = json.loads((tmp_path / "sft.jsonl").read_text())
    assert sft["prompt"][1] == {"role": "assistant", "content": "r1"}
    kto = json.loads((tmp_path / "kto.jsonl").read_text())
    assert kto["label"] is True and kto["completion"] == [{"role": "assistant", "content": "r1"}]
