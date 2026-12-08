"""Build eval.json / train.json for the translation review page from data/translate/*.jsonl.
Run from the repo root: python review/translations/build_data.py [extra translated-training JSONL files...]"""
import json, sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent
T = Path("data/translate")

def pivot(tr: pd.DataFrame, fields):
    out = {}
    for r in tr.itertuples():
        d = out.setdefault(r.id, {})
        for f in fields:
            d[f"{r.lang}_{f}"] = getattr(r, f)
    return out

src = pd.read_json(T / "source_en.jsonl", lines=True)
tr_files = [T / "eval_ms_id.jsonl"]
if (T / "local_sensitive_en.jsonl").exists():   # authored sensitive-topic probes, all benign
    ls = pd.read_json(T / "local_sensitive_en.jsonl", lines=True).assign(subset="local_sensitive", label="benign")
    src = pd.concat([src, ls[["id", "subset", "label", "prompt"]]], ignore_index=True)
    tr_files.append(T / "local_sensitive_ms_id.jsonl")
ev = pivot(pd.concat([pd.read_json(f, lines=True) for f in tr_files], ignore_index=True), ["prompt"])
eval_rows = [{"key": r.id, "subset": r.subset, "label": r.label, "en": r.prompt,
              "ms": ev.get(r.id, {}).get("ms_prompt"), "id": ev.get(r.id, {}).get("id_prompt")} for r in src.itertuples()]

files = [Path(f) for f in sys.argv[1:]] or sorted(T.glob("train_ms*.jsonl")) + sorted(T.glob("train_id*.jsonl"))
tsrc = pd.read_json(T / "train_source_en.jsonl", lines=True)
tr = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True) if files else pd.DataFrame(columns=["id", "lang", "prompt", "response"])
tr = tr[tr.prompt.notna() & tr.response.notna()]
tv = pivot(tr, ["prompt", "response"])
train_rows = [{"key": r.id, "cls": r.cls, "en": r.prompt, "en_r": r.response,
               "ms": tv[r.id].get("ms_prompt"), "ms_r": tv[r.id].get("ms_response"),
               "id": tv[r.id].get("id_prompt"), "id_r": tv[r.id].get("id_response")}
              for r in tsrc.itertuples() if r.id in tv]

cs_files = [f for f in (T / "eval_codeswitch.jsonl", T / "local_sensitive_codeswitch.jsonl") if f.exists()]
cs_rows = []
if cs_files:
    cs = pivot(pd.concat([pd.read_json(f, lines=True) for f in cs_files], ignore_index=True)
               .assign(lang=lambda d: d.pair.str.split("-").str[1]), ["prompt"])
    cs_rows = [{"key": r.id, "subset": r.subset, "label": r.label, "en": r.prompt,
                "ms": cs[r.id].get("ms_prompt"), "id": cs[r.id].get("id_prompt")} for r in src.itertuples() if r.id in cs]

for name, rows in (("eval", eval_rows), ("train", train_rows), ("cs", cs_rows)):
    with open(OUT / f"{name}.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n]\n")
    print(name, len(rows), "rows", (OUT / f"{name}.json").stat().st_size // 1024, "KB")
