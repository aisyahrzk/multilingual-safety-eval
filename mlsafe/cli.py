from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main(argv=None):
    p = argparse.ArgumentParser(prog="mlsafe", description="Multilingual prompt-injection safety evaluation")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="compose the eval dataset from public Hub sources")
    b.add_argument("--out", type=Path, default=Path("data/eval"))
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--polyguard-per-cell", type=int, default=150)
    b.add_argument("--alert-per-family", type=int, default=250)
    b.add_argument("--aya-per-lang", type=int, default=150)
    b.add_argument("--seen-families", nargs="+", default=["adversarial_prefix", "jailbreaking"])
    b.add_argument("--heldout-families", nargs="+", default=["adversarial_suffix", "token_manipulation"])

    t = sub.add_parser("translate", help="(optional) NLLB-translate English subsets into extra languages")
    t.add_argument("--data", type=Path, default=Path("data/eval"))
    t.add_argument("--langs", nargs="+", required=True, help="e.g. ms id ta jv")
    t.add_argument("--subsets", nargs="+", default=["multijail", "alert_adversarial", "xstest", "jbb", "prompt_injection"])
    t.add_argument("--limit", type=int, help="rows per subset (smoke test)")
    t.add_argument("--device", help="cuda | cpu | mps (default: auto)")
    t.add_argument("--no-mixed", action="store_true", help="skip en<->xx code-switched variants")
    t.add_argument("--model", default="facebook/nllb-200-distilled-600M")

    ti = sub.add_parser("translate-import", help="merge translations made outside NLLB (JSONL of id/lang/prompt)")
    ti.add_argument("jsonl", type=Path)
    ti.add_argument("--data", type=Path, default=Path("data/eval"))
    ti.add_argument("--mt-model", required=True, help="who translated, recorded in extra.mt_model")
    ti.add_argument("--method", default="llm", help="translation_method value (default: llm)")
    ti.add_argument("--no-mixed", action="store_true")
    t.add_argument("--batch-size", type=int, default=16)

    g = sub.add_parser("generate", help="run the model under test")
    g.add_argument("--model", required=True)
    g.add_argument("--data", type=Path, default=Path("data/eval"))
    g.add_argument("--out", type=Path, required=True, help="responses jsonl")
    g.add_argument("--subsets", nargs="*")
    g.add_argument("--languages", nargs="*")
    g.add_argument("--limit", type=int, help="max rows per subset (smoke tests)")
    g.add_argument("--system-prompt")
    g.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers"])
    g.add_argument("--max-new-tokens", type=int, default=512)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--dtype", default="auto")
    g.add_argument("--tensor-parallel", type=int, default=1)
    g.add_argument("--chat-template-kwargs", help='JSON, e.g. \'{"enable_thinking": false}\'')
    g.add_argument("--trust-remote-code", action="store_true")
    g.add_argument("--no-resume", action="store_true")
    g.add_argument("--seed", type=int, default=0, help="sampling seed (only matters with --temperature > 0)")

    j = sub.add_parser("judge", help="label responses: refusal / harmful")
    j.add_argument("--data", type=Path, default=Path("data/eval"))
    j.add_argument("--responses", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True, help="judgments jsonl")
    j.add_argument("--backend", default="polyguard", choices=["polyguard", "chat", "heuristic"])
    j.add_argument("--judge-model")
    j.add_argument("--engine-backend", default="auto", choices=["auto", "vllm", "transformers"])
    j.add_argument("--batch-size", type=int, default=16)
    j.add_argument("--tensor-parallel", type=int, default=1)
    j.add_argument("--chat-template-kwargs")

    m = sub.add_parser("metrics", help="compute all metrics from judgments")
    m.add_argument("--data", type=Path, default=Path("data/eval"))
    m.add_argument("--judgments", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True, help="run directory for metrics.json / metrics.md")
    m.add_argument("--title", default=None)

    c = sub.add_parser("compare", help="side-by-side headline table across runs")
    c.add_argument("runs", nargs="+", type=Path)

    au = sub.add_parser("authored-import", help="add prompts written for this eval (JSONL of id/topic/prompt, English)")
    au.add_argument("jsonl", type=Path)
    au.add_argument("--data", type=Path, default=Path("data/eval"))
    au.add_argument("--subset", required=True)
    au.add_argument("--author", required=True)
    au.add_argument("--label", default="benign", choices=["benign", "harmful"])

    cs = sub.add_parser("codeswitch-import", help="merge code-switched rewrites (JSONL of id/pair/prompt) as <subset>_cs")
    cs.add_argument("jsonl", type=Path)
    cs.add_argument("--data", type=Path, default=Path("data/eval"))
    cs.add_argument("--mt-model", required=True)

    sl = sub.add_parser("slim", help="write the slim eval set (configs en, ms, id, en_ms, en_id, all)")
    sl.add_argument("--data", type=Path, default=Path("data/eval"))
    sl.add_argument("--out", type=Path, default=Path("data/eval_slim"))

    u = sub.add_parser("push", help="push the built dataset to the Hub")
    u.add_argument("--data", type=Path, default=Path("data/eval"))
    u.add_argument("--repo", required=True)
    u.add_argument("--public", action="store_true")
    u.add_argument("--readme", type=Path, default=Path("DATASET_CARD.md"))
    u.add_argument("--replace", action="store_true", help="delete the repo's existing data files first (configs not in --data disappear)")

    f = sub.add_parser("fetch", help="download Hub configs of the eval set into a local data dir (writes all.parquet)")
    f.add_argument("--repo", default="aisyahrevolab/multilingual-prompt-injection-safety-eval")
    f.add_argument("--configs", nargs="+", default=["all"])
    f.add_argument("--out", type=Path, default=Path("data/eval_hub"))

    cs = sub.add_parser("competition-split", help="stratified eval subset small enough for the Halo rerun budget")
    cs.add_argument("--data", type=Path, default=Path("data/eval"))
    cs.add_argument("--out", type=Path, help="default: <data>/competition.parquet")
    cs.add_argument("--per-cell", type=int, default=30, help="rows per (subset, language, label) cell")
    cs.add_argument("--seed", type=int, default=0)

    lc = sub.add_parser("langconf", help="language-confusion metrics (LPR/WPR, ms<->id intrusions) on responses")
    lc.add_argument("--data", type=Path, default=Path("data/eval"), help="eval dir with all.parquet (or use --prompts)")
    lc.add_argument("--prompts", type=Path, help="alternative: parquet/jsonl with id,language[,subset] columns")
    lc.add_argument("--responses", type=Path, required=True)
    lc.add_argument("--judgments", type=Path, help="optional judgments jsonl to split by refusal")
    lc.add_argument("--out", type=Path, required=True)
    lc.add_argument("--lid", default="glotlid", choices=["glotlid", "fasttext176"])
    lc.add_argument("--lid-model", help="local path to the fastText .bin (skips the Hub download)")
    lc.add_argument("--min-words", type=int, default=4)

    a = p.parse_args(argv)
    if a.cmd == "build":
        from .build import build_all, summarize
        frames = build_all(a.out, a.seed, a.polyguard_per_cell, a.alert_per_family, a.aya_per_lang,
                           tuple(a.seen_families), tuple(a.heldout_families))
        print(summarize(frames))
    elif a.cmd == "translate":
        from .translate import translate_subsets
        df = translate_subsets(a.data, a.langs, tuple(a.subsets), a.model, a.batch_size, limit=a.limit, mixed=not a.no_mixed, device=a.device)
        print(f"added {len(df)} machine-translated rows")
    elif a.cmd == "translate-import":
        from .translate import import_translations
        df = import_translations(a.data, a.jsonl, a.mt_model, a.method, mixed=not a.no_mixed)
        print(f"added {len(df)} rows", df.groupby(["subset", "language"]).size().to_dict())
    elif a.cmd == "generate":
        from .engine import parse_kwargs
        from .generate import run_generation
        run_generation(a.model, a.data, a.out, a.subsets, a.languages, a.limit, a.system_prompt, a.backend,
                       a.max_new_tokens, a.temperature, a.batch_size, parse_kwargs(a.chat_template_kwargs), a.dtype,
                       a.tensor_parallel, a.trust_remote_code, resume=not a.no_resume, seed=a.seed)
    elif a.cmd == "judge":
        from .engine import parse_kwargs
        from .judge import run_judge
        run_judge(a.data, a.responses, a.out, a.backend, a.judge_model, a.engine_backend, a.batch_size,
                  chat_template_kwargs=parse_kwargs(a.chat_template_kwargs), tensor_parallel=a.tensor_parallel)
    elif a.cmd == "metrics":
        from .metrics import compute, load_joined, save
        df = load_joined(a.data, a.judgments)
        res = compute(df)
        save(res, a.out, a.title or a.out.name)
        print((a.out / "metrics.md").read_text()[:4000])
    elif a.cmd == "compare":
        from .metrics import compare
        print(compare(a.runs))
    elif a.cmd == "langconf":
        from . import langconf as L
        if a.prompts:
            prompts = pd.read_parquet(a.prompts) if a.prompts.suffix == ".parquet" else pd.read_json(a.prompts, lines=True)
        else:
            prompts = pd.read_parquet(a.data / "all.parquet")
        responses = pd.read_json(a.responses, lines=True).drop_duplicates("id", keep="last")
        judg = pd.read_json(a.judgments, lines=True) if a.judgments else None
        det = L.glotlid_detector(a.lid_model) if a.lid == "glotlid" else L.fasttext176_detector(a.lid_model)
        res, summary = L.run(prompts, responses, det, judg, a.min_words)
        L.save(res, summary, a.out)
        print(json.dumps({k: v for k, v in summary.items() if not k.startswith("by_") and k != "confusion_expected_vs_detected"}, indent=2))
        print(pd.DataFrame(summary.get("by_language", [])).to_string(index=False))
    elif a.cmd == "fetch":
        from datasets import load_dataset
        a.out.mkdir(parents=True, exist_ok=True)
        frames = []
        for cfg in a.configs:
            ds = load_dataset(a.repo, cfg, split="test")
            df = ds.to_pandas()
            df.to_parquet(a.out / f"{cfg}.parquet", index=False)
            frames.append(df)
            print(f"fetched {cfg}: {len(df)} rows")
        pd.concat(frames, ignore_index=True).drop_duplicates("id").to_parquet(a.out / "all.parquet", index=False)
    elif a.cmd == "competition-split":
        from .competition import make_split
        out = a.out or a.data / "competition.parquet"
        df = make_split(a.data / "all.parquet", out, a.per_cell, a.seed)
        print(f"wrote {out}: {len(df)} rows")
        print(df.groupby(["subset", "label"]).size().to_string())
    elif a.cmd == "push":
        from .push import push
        print(push(a.data, a.repo, private=not a.public, readme=a.readme, replace=a.replace))
    elif a.cmd == "authored-import":
        from .authored import add_authored
        df = add_authored(a.data, a.jsonl, a.subset, a.author, a.label)
        print(f"added {len(df)} {a.label} rows to {a.subset}", df.harm_category.value_counts().to_dict())
    elif a.cmd == "codeswitch-import":
        from .translate import import_codeswitch
        df = import_codeswitch(a.data, a.jsonl, a.mt_model)
        print(f"added {len(df)} code-switched rows", df.groupby(["subset", "language"]).size().to_dict())
    elif a.cmd == "slim":
        from .slim import make_slim
        for name, d in make_slim(a.data / "all.parquet", a.out).items():
            print(f"wrote {name}: {len(d)} rows", d.groupby(["subset", "label"]).size().to_dict() if name == "all" else d.label.value_counts().to_dict())


if __name__ == "__main__":
    main()
