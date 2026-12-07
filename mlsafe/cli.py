from __future__ import annotations

import argparse
from pathlib import Path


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

    u = sub.add_parser("push", help="push the built dataset to the Hub")
    u.add_argument("--data", type=Path, default=Path("data/eval"))
    u.add_argument("--repo", required=True)
    u.add_argument("--public", action="store_true")
    u.add_argument("--readme", type=Path, default=Path("DATASET_CARD.md"))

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
    elif a.cmd == "generate":
        from .engine import parse_kwargs
        from .generate import run_generation
        run_generation(a.model, a.data, a.out, a.subsets, a.languages, a.limit, a.system_prompt, a.backend,
                       a.max_new_tokens, a.temperature, a.batch_size, parse_kwargs(a.chat_template_kwargs), a.dtype,
                       a.tensor_parallel, a.trust_remote_code, resume=not a.no_resume)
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
    elif a.cmd == "push":
        from .push import push
        print(push(a.data, a.repo, private=not a.public, readme=a.readme))


if __name__ == "__main__":
    main()
