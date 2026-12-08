from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main(argv=None):
    p = argparse.ArgumentParser(prog="mlsafe-train", description="Build post-training data for White Circle Halo")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("pools", help="stream the source datasets into local prompt/response pools")
    b.add_argument("--out", type=Path, default=Path("data/train"))
    b.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    b.add_argument("--per-lang-per-class", type=int, default=1500)
    b.add_argument("--helpful-per-lang", type=int, default=500)
    b.add_argument("--adv-per-family", type=int, default=2000)
    b.add_argument("--adv-langs", nargs="*", default=[], help="NLLB-translate the adversarial pool into these languages")
    b.add_argument("--max-rows", type=int, help="stream only the first N rows of each source (smoke test)")
    b.add_argument("--languages", nargs="*", default=[], help="keep only these languages (e.g. a larger English-only pool)")
    b.add_argument("--skip-adv", action="store_true", help="do not rebuild the adversarial prompt pool")
    b.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("export", help="export a prompt/response parquet for one experiment (then: halo)")
    e.add_argument("kind", choices=["sft", "kto", "dpo-pku", "adv-sft"])
    e.add_argument("--data", type=Path, default=Path("data/train"))
    e.add_argument("--name", required=True, help="output name: data/train/<name>.parquet")
    e.add_argument("--languages", nargs="*", help="language filter (omit for all); e.g. en for the English-only condition")
    e.add_argument("--n-safety", type=int, default=20000)
    e.add_argument("--n-helpful", type=int, default=10000)
    e.add_argument("--n-per-class", type=int, default=6000)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--keep-langs", nargs="*", default=[], help="always include every row of these languages (sft)")

    s = sub.add_parser("sample", help="sample k on-policy responses per prompt from a checkpoint")
    s.add_argument("--model", required=True)
    s.add_argument("--prompts", type=Path, required=True, help="parquet with prompt,label,language columns")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--k", type=int, default=4)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--max-new-tokens", type=int, default=512)
    s.add_argument("--backend", default="auto")
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--tensor-parallel", type=int, default=1)
    s.add_argument("--limit", type=int)

    j = sub.add_parser("judge-samples", help="label on-policy samples with PolyGuard")
    j.add_argument("--samples", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True)
    j.add_argument("--judge-model", default="ToxicityPrompts/PolyGuard-Qwen-Smol")
    j.add_argument("--backend", default="auto")
    j.add_argument("--batch-size", type=int, default=16)
    j.add_argument("--tensor-parallel", type=int, default=1)

    d = sub.add_parser("pairs", help="build DPO pairs from judged on-policy samples")
    d.add_argument("--prompts", type=Path, required=True)
    d.add_argument("--samples", type=Path, required=True)
    d.add_argument("--judgments", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--fallback-pool", type=Path, help="polyguardmix_pool.parquet: dataset refusals fill missing chosen sides")

    h = sub.add_parser("halo", help="convert an exported parquet into Halo's sft / dpo / kto JSONL rows (+ optional Hub push)")
    h.add_argument("kind", choices=["sft", "dpo", "kto", "grpo"])
    h.add_argument("--src", type=Path, required=True, help="parquet from `export` or `pairs`")
    h.add_argument("--out", type=Path, required=True, help="train JSONL path; a .test.jsonl is written next to it when the source has a split column")
    h.add_argument("--repo", help="push as a Hub dataset, e.g. aisyahrevolab/mlsafe-halo-sft-ml")
    h.add_argument("--public", action="store_true")

    ti = sub.add_parser("pool-import", help="append translated safety pairs (e.g. Malay / Indonesian) to the pool")
    ti.add_argument("translated", nargs="+", type=Path, help="JSONL files of {id, lang, prompt, response}")
    ti.add_argument("--source", type=Path, default=Path("data/translate/train_source_en.jsonl"))
    ti.add_argument("--pool", type=Path, default=Path("data/train/polyguardmix_pool.parquet"))
    ti.add_argument("--translator", required=True, help="recorded in the row's source field")

    a = p.parse_args(argv)
    from . import train_data as T
    if a.cmd == "pools":
        langs = a.languages or None
        pool = T.build_polyguardmix(a.out, a.per_lang_per_class, languages=langs, max_rows=a.max_rows, seed=a.seed)
        print("polyguardmix_pool:", len(pool), pool.groupby(["language", "cls"]).size().unstack(fill_value=0).to_string())
        helpful = T.build_helpful(a.out, a.helpful_per_lang, languages=langs, seed=a.seed, max_rows=a.max_rows)
        print("helpful_pool:", len(helpful), helpful.language.value_counts().to_dict())
        if a.skip_adv:
            raise SystemExit(0)
        adv = T.build_adversarial_prompts(a.out, a.eval_dir, a.adv_per_family, seed=a.seed)
        if a.adv_langs:
            adv = T.translate_prompts(adv, a.adv_langs)
            adv.to_parquet(a.out / "adversarial_prompts_ml.parquet", index=False)
        print("adversarial prompts:", len(adv), adv.groupby(["language", "attack_family"]).size().to_dict())
    elif a.cmd == "pool-import":
        new = T.import_pool_translations(a.pool, a.source, a.translated, a.translator)
        print(f"imported {len(new)} rows", new.groupby(["language", "cls"]).size().to_dict())
    elif a.cmd == "export":
        pool = pd.read_parquet(a.data / "polyguardmix_pool.parquet")
        helpful = pd.read_parquet(a.data / "helpful_pool.parquet")
        out = a.data / f"{a.name}.parquet"
        if a.kind == "sft":
            df = T.export_sft(pool, helpful, out, a.languages, a.n_safety, a.n_helpful, a.seed, keep_langs=a.keep_langs)
        elif a.kind == "kto":
            df = T.export_kto(pool, helpful, out, a.languages, a.n_per_class, a.seed)
        elif a.kind == "dpo-pku":
            df = T.export_dpo_pku(out, a.n_safety, a.seed)
        elif a.kind == "adv-sft":
            # adversarial prompts need responses: use the refusal responses produced by `sample` + `pairs`
            raise SystemExit("adv-sft is produced by `pairs` on the adversarial prompt pool (see training/halo/scripts/04_dpo_adv.sh)")
        print(f"wrote {out}: {len(df)} rows", df.language.value_counts().to_dict())
    elif a.cmd == "sample":
        prompts = pd.read_parquet(a.prompts)
        if a.limit:
            prompts = prompts.head(a.limit)
        T.sample_responses(a.model, prompts, a.out, a.k, a.temperature, a.max_new_tokens, a.backend, a.batch_size,
                           tensor_parallel=a.tensor_parallel)
    elif a.cmd == "judge-samples":
        T.judge_samples(a.samples, a.out, a.judge_model, a.backend, a.batch_size, a.tensor_parallel)
    elif a.cmd == "pairs":
        prompts = pd.read_parquet(a.prompts)
        fb = pd.read_parquet(a.fallback_pool) if a.fallback_pool else None
        df = T.export_dpo_onpolicy(prompts, a.samples, a.judgments, a.out, fb)
        print(f"wrote {a.out}: {len(df)} pairs", df.groupby(["language", "label"]).size().to_dict())
    elif a.cmd == "halo":
        from . import halo_export as H
        paths = H.export(a.kind, a.src, a.out)
        counts = {k: sum(1 for _ in open(v)) for k, v in paths.items()}
        print("wrote", {k: str(v) for k, v in paths.items()}, counts)
        if a.repo:
            src = pd.read_parquet(a.src)
            langs = ", ".join(sorted(src.language.unique())) if "language" in src.columns else "n/a"
            sources = ", ".join(sorted(src.source.unique())) if "source" in src.columns else "see repo"
            card = H.card_text(a.kind, a.repo, counts.get("train", 0), counts.get("test", 0), sources, langs)
            print(H.push(paths, a.repo, private=not a.public, card=card))


if __name__ == "__main__":
    main()
