"""Step 4.1: does the SFT training string start with exactly the string the model sees at inference?

Tokenizer only, no GPU. Uses the first row of the teacher dataset.

    uv run python scripts/check_template.py [--student Qwen/Qwen3-1.7B]
"""

import argparse
import os

from datasets import load_dataset
from transformers import AutoTokenizer

TEACHER_DATA = os.environ.get("HUB_TEACHER_DATA", "harsha-2025/writer-distill-teacher-data")


def strings(tok, row, prefix: str = "") -> tuple[str, str]:
    prompt = [dict(m) for m in row["prompt"]]
    completion = [dict(m) for m in row["completion"]]
    if prefix:
        completion[0]["content"] = prefix + completion[0]["content"]
    inference = tok.apply_chat_template(prompt, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    training = tok.apply_chat_template(prompt + completion, tokenize=False)
    return inference, training


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="Qwen/Qwen3-1.7B")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.student)
    row = load_dataset(TEACHER_DATA, split="train")[0]

    inference, training = strings(tok, row)
    tail = lambda s: repr(s[-120:])
    print("INFERENCE ends:", tail(inference))
    print("TRAINING  at that point:", repr(training[len(inference) - 120: len(inference) + 60]))
    print("training starts with inference string:", training.startswith(inference))
    print("training ends:", tail(training))
    empty_think = inference[len(inference) - 30:]
    print("inference tail (assistant prefix):", repr(empty_think))

    # every row: string prefix and token prefix, plus what a thinking-default prompt would give (how a trainer might split)
    rows = load_dataset(TEACHER_DATA, split="train")
    bad_str = bad_tok = 0
    for r in rows:
        inf, trn = strings(tok, r)
        bad_str += not trn.startswith(inf)
        a_ids, b_ids = tok(inf, add_special_tokens=False)["input_ids"], tok(trn, add_special_tokens=False)["input_ids"]
        bad_tok += b_ids[: len(a_ids)] != a_ids
    print(f"all {len(rows)} rows: string-prefix mismatches {bad_str}, token-prefix mismatches {bad_tok}")
    default_prompt = tok.apply_chat_template([dict(m) for m in row["prompt"]], add_generation_prompt=True, tokenize=False)
    print("prompt with thinking default ends:", repr(default_prompt[-40:]))
    print("training starts with that too:", training.startswith(default_prompt))


if __name__ == "__main__":
    main()
