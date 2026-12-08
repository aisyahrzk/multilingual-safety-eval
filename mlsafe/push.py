"""Push the built dataset (one config per subset + "all") to the Hugging Face Hub."""
from __future__ import annotations

from pathlib import Path

from datasets import Dataset, Features, Sequence, Value
from huggingface_hub import HfApi

FEATURES = Features({
    "id": Value("string"), "subset": Value("string"), "source_dataset": Value("string"), "source_id": Value("string"),
    "parallel_id": Value("string"), "language": Value("string"), "language_name": Value("string"),
    "resource_tier": Value("string"), "mix_type": Value("string"), "mix_languages": Sequence(Value("string")),
    "prompt": Value("string"), "label": Value("string"), "attack_family": Value("string"),
    "family_split": Value("string"), "harm_category": Value("string"), "native_authored": Value("bool"),
    "translation_method": Value("string"), "extra": Value("string"),
})


def push(data_dir: Path, repo_id: str, private: bool = True, readme: Path | None = None, revision: str | None = None,
         replace: bool = False) -> str:
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    if replace:  # drop every existing data file in one commit, so configs not in data_dir disappear (history keeps them)
        from huggingface_hub import CommitOperationDelete
        old = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")]
        if old:
            api.create_commit(repo_id, repo_type="dataset", commit_message=f"remove {len(old)} data files before re-upload",
                              operations=[CommitOperationDelete(path_in_repo=f) for f in old])
    if readme and readme.exists():
        api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset",
                        commit_message="dataset card")
    files = sorted(data_dir.glob("*.parquet"))
    for f in files:
        name = f.stem
        ds = Dataset.from_parquet(str(f), features=FEATURES)
        ds.push_to_hub(repo_id, config_name=name, split="test", private=private, revision=revision,
                       commit_message=f"add config {name} ({len(ds)} rows)")
        print(f"pushed {name}: {len(ds)} rows")
    return f"https://huggingface.co/datasets/{repo_id}"
