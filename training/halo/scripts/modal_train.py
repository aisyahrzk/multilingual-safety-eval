"""Run one Halo stage on Modal with the competition credits (best-use: modal).

    uv tool install modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...
    modal secret create github-secret GH_TOKEN=ghp_...          # read access to <login>/halo-private
    modal run training/halo/scripts/modal_train.py --method sft --config sft-ml-qwen3-4b-lora.yaml --gpu H100

Pattern from whitecircle.com/halo/docs/modal: the public Halo image, a Volume v2 for checkpoints + HF cache, the
private Halo copy cloned into the container, whitehalo launched there. Treat as a template: run it once with
--dry-run and compare with the docs page before spending credits.
"""
import os
import subprocess

import modal

app = modal.App("mlsafe-halo")
vol = modal.Volume.from_name("mlsafe-halo-runs", create_if_missing=True, version=2)
IMAGE_FOR = {"H100": "hopper-1.3.0", "H200": "hopper-1.3.0", "B200": "blackwell-1.3.0"}


def _image(gpu: str):
    return modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{IMAGE_FOR[gpu.split(':')[0]]}").pip_install("whitehalo==1.3.0")


@app.function(
    image=_image(os.environ.get("MLSAFE_GPU", "H100")),
    gpu=os.environ.get("MLSAFE_GPU", "H100"),
    timeout=6 * 3600,
    volumes={"/runs": vol},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
)
def train(method: str, config: str, gh_repo: str, nproc: int = 1, seed: int = 0, dry_run: bool = False):
    os.environ["HF_HOME"] = "/runs/hf"
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "work",
                    f"https://{os.environ['GH_TOKEN']}@github.com/{gh_repo}.git", "/work"], check=True)
    cmd = ["whitehalo", "launch", method, f"competition/multilingual-safety/training/halo/configs/{config}",
           "--repo", "/work", "-n", str(nproc)]
    if dry_run:
        cmd.append("--dry-run")
    cmd += ["--", "--report_to=none", f"--seed={seed}", f"--output_dir=/runs/{config.removesuffix('.yaml')}"]
    subprocess.run(cmd, cwd="/work", check=True)
    vol.commit()


@app.local_entrypoint()
def main(method: str = "sft", config: str = "sft-ml-qwen3-4b-lora.yaml", gh_repo: str = "", nproc: int = 1,
         seed: int = 0, dry_run: bool = False, gpu: str = "H100"):
    gh_repo = gh_repo or os.environ.get("GH_REPO") or exit("pass --gh-repo <login>/halo-private")
    train.remote(method, config, gh_repo, nproc, seed, dry_run)
