# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub", "datasets"]
# ///
"""Smoke test for the HF Jobs pattern: install deps, see GPU, push output to Hub."""
import argparse
import os
import platform
import subprocess

from datasets import Dataset

p = argparse.ArgumentParser()
p.add_argument("--out_repo", required=True)
a = p.parse_args()

print("python", platform.python_version())
try:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout or "no GPU")
except FileNotFoundError:
    print("no GPU")
print("HF_TOKEN present:", bool(os.environ.get("HF_TOKEN")))

Dataset.from_list([{"msg": "hello from job"}]).push_to_hub(a.out_repo, private=True)
print("pushed to", a.out_repo)
