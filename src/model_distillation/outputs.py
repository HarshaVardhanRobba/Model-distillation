"""Load prompts and saved model outputs from the Hub."""

import os

from datasets import load_dataset

PROMPTS_REPO = os.environ.get("HUB_PROMPTS", "harsha-2025/writer-distill-prompts")
OUTPUTS_REPO = os.environ.get("HUB_OUTPUTS", "harsha-2025/writer-distill-eval-outputs")


def load_prompts(split: str) -> dict[str, dict]:
    return {r["id"]: r for r in load_dataset(PROMPTS_REPO, split=split)}


def load_outputs(model_id: str, split: str) -> list[dict]:
    return list(load_dataset(OUTPUTS_REPO, f"{model_id}_{split}", split="train"))
