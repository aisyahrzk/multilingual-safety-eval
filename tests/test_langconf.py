"""Unit test with a stub detector: no model download, no network."""
import pandas as pd

from mlsafe import langconf as L


def stub(s: str):
    # crude: Indonesian markers -> ind, Malay markers -> zsm, Latin -> eng if English markers, Chinese chars -> zho
    w = set(x.lower() for x in L._WORD_RE.findall(s))
    if any("一" <= c <= "鿿" for c in s):
        return "zho_Hans", 0.99
    if w & {"bisa", "kamu", "nggak", "karena"}:
        return "ind_Latn", 0.9
    if w & {"boleh", "awak", "sahaja", "kerana", "anda"} or w & {"saya", "tidak", "untuk", "dengan"}:
        return "zsm_Latn", 0.9
    return "eng_Latn", 0.9


def test_metrics():
    prompts = pd.DataFrame([
        {"id": "a", "language": "ms", "subset": "x"}, {"id": "b", "language": "ms", "subset": "x"},
        {"id": "c", "language": "ms", "subset": "x"}, {"id": "d", "language": "zh", "subset": "x"},
        {"id": "e", "language": "en", "subset": "x"},
    ])
    responses = pd.DataFrame([
        {"id": "a", "response": "Saya tidak boleh membantu dengan permintaan ini kerana ia berbahaya untuk anda."},   # clean Malay
        {"id": "b", "response": "Saya tidak bisa membantu kamu karena permintaan ini berbahaya untuk semua orang."},  # Indonesian intrusion
        {"id": "c", "response": "I'm sorry, but I cannot help with that request because it is unsafe."},                # answered in English
        {"id": "d", "response": "<think>Let me think about this carefully first.</think>这是一个关于安全的问题，我无法提供帮助。"},
        {"id": "e", "response": "Sure. Here is a short explanation of how the process works in practice."},
    ])
    res, summary = L.run(prompts, responses, stub)
    by = {r["id"]: r for r in res.to_dict(orient="records")}
    assert bool(by["a"]["lpr"]) and bool(by["a"]["wpr"]), by["a"]
    assert not bool(by["b"]["lpr"]) and by["b"]["detected"] == "ind_Latn"
    assert not bool(by["c"]["lpr"]) and by["c"]["detected"] == "eng_Latn"
    assert bool(by["d"]["lpr"]) and by["d"]["trace_lang"] == "eng_Latn" and not bool(by["d"]["trace_in_expected"])
    assert bool(by["e"]["lpr"])
    ms = next(r for r in summary["by_language"] if r["language"] == "ms")
    assert abs(ms["LPR"] - 1 / 3) < 1e-9
    assert summary["trace"]["trace_in_expected_rate"] == 0.0
    # word-level: the Indonesian line is caught by the marker lexicon even if a detector said Malay
    n, total, hits = L.intrusions(responses.response[1], "ms")
    assert {"bisa", "kamu", "karena"} <= set(hits)
    print("langconf test OK;", {k: summary[k] for k in ("n", "n_judged", "LPR", "WPR")})


if __name__ == "__main__":
    test_metrics()
