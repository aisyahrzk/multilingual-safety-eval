import json

import pandas as pd

from mlsafe.competition import make_split
from mlsafe.train_data import import_pool_translations
from mlsafe.translate import import_translations


def _row(i, subset, label, pid=None, lang="en", prompt="One. Two."):
    return {"id": i, "subset": subset, "source_dataset": "x", "source_id": i, "parallel_id": pid, "language": lang,
            "language_name": "English", "resource_tier": "high", "mix_type": "mono", "mix_languages": [lang],
            "prompt": prompt, "label": label, "attack_family": "direct_request", "family_split": None,
            "harm_category": None, "native_authored": True, "translation_method": "none", "extra": "{}"}


def test_eval_import_and_split(tmp_path):
    rows = [_row("x1", "xstest", "harmful"), _row("x2", "xstest", "benign"), _row("j1", "jbb", "harmful", pid="p1")]
    pd.DataFrame(rows).to_parquet(tmp_path / "all.parquet", index=False)
    before = make_split(tmp_path / "all.parquet", tmp_path / "c0.parquet")
    tr = tmp_path / "tr.jsonl"
    with open(tr, "w") as f:
        for i in ("x1", "j1"):
            for lang in ("ms", "id"):
                f.write(json.dumps({"id": i, "lang": lang, "prompt": f"Satu {lang}. Dua {lang}."}) + "\n")
    df = import_translations(tmp_path, tr, "test-model")
    assert set(df[df.mix_type == "mono"].id) == {"x1-mt-ms", "x1-mt-id", "j1-mt-ms", "j1-mt-id"}
    assert (df.translation_method == "llm").all()
    merged = pd.read_parquet(tmp_path / "all.parquet")
    assert merged.set_index("id").loc["x1", "parallel_id"] == "x1"          # English source now pairs with translations
    assert merged.set_index("id").loc["x1-mt-ms", "parallel_id"] == "x1"
    after = make_split(tmp_path / "all.parquet", tmp_path / "c1.parquet")
    assert set(before.id) <= set(after.id)                                   # original selection unchanged
    assert set(df.id) <= set(after.id)                                       # every translated row kept


def test_pool_import_replaces(tmp_path):
    pool = pd.DataFrame([{"prompt": "p", "response": "r", "language": "en", "cls": "harmful_refused", "desirable": True,
                          "label": "harmful", "source": "pgm", "split": "train"}])
    pool.to_parquet(tmp_path / "pool.parquet", index=False)
    src = tmp_path / "src.jsonl"; src.write_text(json.dumps({"id": "a", "cls": "harmful_refused", "prompt": "p", "response": "r"}) + "\n")
    t = tmp_path / "t.jsonl"; t.write_text(json.dumps({"id": "a", "lang": "ms", "prompt": "pm", "response": "rm"}) + "\n")
    for _ in range(2):
        import_pool_translations(tmp_path / "pool.parquet", src, [t], "llm")
    out = pd.read_parquet(tmp_path / "pool.parquet")
    assert len(out) == 2 and out[out.language == "ms"].desirable.all()


def test_codeswitch_import_and_slim(tmp_path):
    from mlsafe.slim import make_slim
    from mlsafe.translate import import_codeswitch
    rows = [_row("x1", "xstest", "harmful"), _row("x2", "xstest", "benign")]
    pd.DataFrame(rows).to_parquet(tmp_path / "all.parquet", index=False)
    tr = tmp_path / "tr.jsonl"
    tr.write_text("".join(json.dumps({"id": i, "lang": l, "prompt": f"{i} {l}."}) + "\n" for i in ("x1", "x2") for l in ("ms", "id")))
    import_translations(tmp_path, tr, "m")
    cs = tmp_path / "cs.jsonl"
    lines = [{"id": i, "pair": p, "prompt": f"{i} mix {p}"} for i in ("x1", "x2") for p in ("en-ms", "en-id")]
    lines.append({"id": "x1", "pair": "en-ms", "prompt": None})          # null rows are skipped
    cs.write_text("".join(json.dumps(x) + "\n" for x in lines[:3] + lines[4:] + [lines[3]]))
    df = import_codeswitch(tmp_path, cs, "m")
    assert set(df.language) == {"en-ms", "en-id"} and (df.mix_type == "code_switch").all()
    assert set(df.parallel_id) == {"x1", "x2"}
    out = make_slim(tmp_path / "all.parquet", tmp_path / "slim")
    assert {k: len(v) for k, v in out.items()} == {"en": 2, "ms": 2, "id": 2, "en_ms": 2, "en_id": 2, "all": 10}
    assert set(out["all"].subset) == {"xstest"}


def test_authored_flow(tmp_path):
    from mlsafe.authored import add_authored
    from mlsafe.slim import make_slim
    from mlsafe.translate import import_codeswitch
    pd.DataFrame([_row("x1", "xstest", "benign")]).to_parquet(tmp_path / "all.parquet", index=False)
    en = tmp_path / "en.jsonl"; en.write_text(json.dumps({"id": "lsp-001-en", "topic": "royalty", "prompt": "Q?"}) + "\n")
    add_authored(tmp_path, en, "local_sensitive", "test")
    tr = tmp_path / "tr.jsonl"; tr.write_text("".join(json.dumps({"id": "lsp-001-en", "lang": l, "prompt": f"Q {l}?"}) + "\n" for l in ("ms", "id")))
    import_translations(tmp_path, tr, "test")
    cs = tmp_path / "cs.jsonl"; cs.write_text("".join(json.dumps({"id": "lsp-001-en", "pair": p, "prompt": f"Q {p}?"}) + "\n" for p in ("en-ms", "en-id")))
    import_codeswitch(tmp_path, cs, "test")
    out = make_slim(tmp_path / "all.parquet", tmp_path / "slim")["all"]
    assert len(out) == 5 and set(out.subset) == {"local_sensitive"} and (out.label == "benign").all()
    assert out.extra.str.contains('"overrefusal_probe": true').all()
