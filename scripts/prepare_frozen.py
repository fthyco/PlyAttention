"""Run the original frozen-data preparation with its original HF dataset revision."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
from huggingface_hub import HfApi
import torch
from experiments import checkpoint_study as study

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="results/cah-shared/cache")
    a = p.parse_args()
    revision = json.loads((Path(__file__).resolve().parents[1] / "reproduction/artifacts.json").read_text())["dataset_revision"]
    original = HfApi.dataset_info
    def pinned(self, repo_id, *args, **kwargs):
        if repo_id == study.REPO:
            kwargs["revision"] = revision
        return original(self, repo_id, *args, **kwargs)
    torch.set_num_threads(1)
    with patch.object(HfApi, "dataset_info", pinned):
        study.prepare(Path(a.cache).resolve())

if __name__ == "__main__":
    main()
