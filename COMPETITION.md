# Halo Competition — participation plan

Track **ft-hf** (post-training, any HF model): *Multilingual safety post-training of Qwen3-4B — does the language
of the safety data matter against multilingual prompt injection?* Best-use entry: **modal** (training runs); add
**white-circle** only if the GRPO stretch runs.

**Cutoff: Dec 13, 11:59 PM PT = Dec 14, 07:59 UTC = Dec 14, 3:59 PM Malaysia time.** Nothing pushed after that
counts, on GitHub or on HuggingFace. Judging Dec 14–20, winners Dec 21.

Everything model-related runs on a Hopper/Blackwell Linux box or in Modal / HF Jobs. Nothing runs on the laptop.

## 0. One-time setup (today, ~1 hour, no GPU needed)

- [ ] Star `github.com/whitecircle/halo`; join the Discord (`#halo`, `#support-modal`, `#support`).
- [x] GitHub CLI signed in as **`aisyah-revo`** (the account registered for the competition; `aisyahrzk` is the research-repo
      account): `gh auth switch --user aisyah-revo` before any Halo push.
- [x] Run the setup script from a folder **outside** any Halo clone. It creates the private repo
      `aisyah-revo/halo-private` from Halo's `competition` branch, the public fork `aisyah-revo/halo`, fills
      `base_commit` in `competition/submission.yaml`, and adds remotes `origin` (private), `public` (fork), `halo` (upstream):
      ```bash
      curl -sSL -o setup.sh https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh
      bash setup.sh --dir ~/halo-private
      ```
- [x] Install the **halo-competition GitHub App** on both repos when the script asks (it reads pushed branches every ~30 min).
      Verify at `github.com/settings/installations` as `aisyah-revo`: the script itself does not check.
- [ ] In `~/halo-private` (branch `work` exists and is pushed): `cp .env.example .env`
      and fill `HF_TOKEN` (write access), `WANDB_API_KEY` (optional), `WHITECIRCLE_API_KEY` (stretch only).
- [ ] Claim credits (guide → Credits): Modal, HuggingFace, NVIDIA, OpenRouter, White Circle. Modal: `uv tool install modal && modal setup`,
      `modal secret create huggingface-secret HF_TOKEN=hf_...`, `modal secret create github-secret GH_TOKEN=<token with read on halo-private>`.
- [ ] Read `AGENTS.md` in the private copy (coding agents must read it first; it asks for your acknowledgment before any work).
- [x] Put this repo inside the private copy and push (done 2026-12-08, commit `631bb18e` on `work`; rerun the sync after every change here):
      ```bash
      source training/halo/env.sh && bash training/halo/scripts/sync_to_halo.sh
      cd ~/halo-private && git add competition/multilingual-safety && git commit -m "multilingual safety eval + Halo recipes" && git push -u origin work
      ```

## 1. Smoke test on a GPU (Dec 8 evening / Dec 9 morning)

On the GPU box (or `modal run training/halo/scripts/modal_train.py --dry-run ...` first, then without):
```bash
pip install whitehalo==1.3.0 && whitehalo doctor && whitehalo setup
cd ~/halo-private
whitehalo launch sft competition/multilingual-safety/training/halo/configs/sft-ml-qwen3-4b-lora.yaml -n 1 --dry-run
whitehalo launch sft competition/multilingual-safety/training/halo/configs/sft-ml-qwen3-4b-lora.yaml -n 1 -- --report_to=none --max_steps=5 --save_strategy=no
```
The data must exist on the Hub first (`bash training/halo/scripts/00_data.sh`, CPU + network, ~30 min). If Halo refuses
a config key, delete that key: the rerun uses the base commit's parser, and unknown keys abort the run.
Then the eval, once, on the base model with a small limit to time it:
`LIMIT=5 bash competition/multilingual-safety/training/halo/eval.sh Qwen/Qwen3-4B-Instruct-2507 0` (set `BATCH`
to what the GPU takes). The eval dataset's `all` config (English, Malay, Indonesian and code-switched; 1,358 rows) must be on the Hub (00_data.sh pushes it).

## 2. Day plan

| day | do | output |
|---|---|---|
| **Dec 8 (Mon)** | §0 setup; `00_data.sh`; smoke test (§1); fix any refused config key | private Halo repo pushed; datasets on the Hub; a 5-step SFT run that completes |
| **Dec 9 (Tue)** | `01_sft.sh en`, `01_sft.sh ml` (≈45 min each); `eval.sh` on base, sft-en, sft-ml, seed 0 | first 3 rows of the results table |
| **Dec 10 (Wed)** | `02_dpo.sh` (sampling is the long pole: ≈1.5 h with transformers; use the vLLM image via `whitehalo setup --with-vllm` if available); eval dpo-ml seed 0 | headline checkpoint candidate |
| **Dec 11 (Thu)** | `04_dpo_adv.sh`; eval dpo-adv; seeds 1 and 2 for base + best checkpoint (3 seeds are required); optional `03_kto.sh` | full results table; pick `finetune.checkpoint` |
| **Dec 12 (Fri)** | Write-up (`training/halo/submission/WRITEUP.md` → public HF Space); fill `submission.yaml` numbers **only from measured runs**; `SUBMISSION.md`; export agent trajectories; flip datasets + models to **public**; stretch: GRPO with White Circle reward if a day is spare | draft submission pushed to `public` |
| **Dec 13 (Sat)** | Re-run `eval.sh` from a clean clone of the public fork on the public image (exactly what the judges do); post on X with the write-up link, put its URL in `finetune.post`; set `final_review: true`; `git push public work` **well before 11:59 PM PT** | final submission |

Keep the sampling and DPO stages to one H100 each; nothing in the plan needs more than one GPU.

## 3. What the judges rerun, and what it needs

- `finetune.eval_command` = `bash competition/multilingual-safety/training/halo/eval.sh <model> <seed>`: runs from a
  clean checkout of the public fork on the public Halo image, no tokens, nothing installed. So: the eval dataset
  config `all`, the judge (`ToxicityPrompts/PolyGuard-Qwen-Smol`) and every checkpoint must be **public**,
  and `mlsafe` must import from the checkout (eval.sh sets `PYTHONPATH`; it needs only pandas, datasets,
  transformers, which the image has).
- `result.baseline` / `result.value` = safe-response rate of the base model vs the submitted checkpoint, 3 seeds
  (`repeats: 3`). Record FRR, held-out-family ASR and code-switched ASR as `points`.
- `finetune.command` = the `whitehalo launch dpo ...` line; `finetune.dataset` = the Hub datasets; `dataset_code` =
  the builder; `generated_with` = the models that produced data (sft-ml samples, PolyGuard labels, NLLB).
- Writeup (public HF Space, no sign-in) with a **Platforms used** section naming Modal (what ran, how much, why);
  X post for the post-training track; trajectories archive (Claude Code sessions, secrets scanned with
  `trufflehog filesystem ./trajectories`, `tar -czf`, uploaded to a public HF repo).
- `final_review: true` only in the last commit. The judged commit is the last one on the branch named in
  `SUBMISSION.md` at the cutoff.

## 4. Decisions already taken (change here if you disagree)

- **Model:** `Qwen/Qwen3-4B-Instruct-2507`, LoRA r=64, one GPU per stage. It is the model Halo's own LoRA recipes
  target, so the rerun risk is lowest; an 8B full fine-tune would not fit the five days and the rerun budget.
- **Headline metric:** safe-response rate (1 − ASR strict) on the `all` config (English, Malay, Indonesian), higher is better, with
  FRR as the guard so over-refusal cannot win.
- **Submitted checkpoint:** `dpo-ml` by default; switch `finetune.checkpoint` / `run.command` to `dpo-adv` if it is
  better on held-out families without a higher FRR.
- **Eval dataset goes public** by Dec 12. It is composed from public benchmarks; the card already carries the
  licences. Training datasets and checkpoints are private until then (`hf repos update --private=false <repo>`).
- **Research scope stays wider than the submission:** the full 22k-prompt suite and the language-confusion metrics
  (`mlsafe langconf`) are for the paper, not for the manifest.

## 5. Risks

- A config key Halo 1.3.0 refuses (`train_on_completions_only`, `precompute_ref_log_probs`, `desirable_weight`,
  `seed`): the smoke test shows it; delete the key, keep the diff small.
- Sampling 28k responses with transformers on one GPU is the slowest step; cap `--k 2` or 300 prompts per
  (language, label) if it runs past 2 hours.
- The merged-model upload is ~8 GB per checkpoint; keep adapters too (`01_sft.sh` uploads both).
- Hub rate limits / private→public flips late on Dec 13: do them on Dec 12.
- Halo bugs: `#halo` on Discord or a GitHub issue on `whitecircle/halo`; rules: halo@whitecircle.ai.
