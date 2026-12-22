"""Step 3.3: build the Stage 1 SFT dataset from the filtered teacher outputs and push it (private) with a dataset card.

Target is the teacher's raw JSON text, in TRL conversational prompt-completion format.
"""

import argparse
import json
import os
from pathlib import Path

from datasets import Dataset, load_dataset
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = os.environ.get("HUB_PROMPTS", "harsha-2025/writer-distill-prompts")

CARD = """---
license: other
task_categories:
- text-generation
tags:
- distillation
- sft
- structured-output
---

# writer-distill-teacher-data (private)

Stage 1 (sequence-level distillation) training data for the MARA Writer step: a findings registry in, a cited
`ReportDraft` JSON out.

- **Teacher:** Qwen/Qwen3-8B, served with vLLM, `enable_thinking=False`.
- **Sampling:** temperature 0.7, top_p 0.8, 2 samples per prompt, `max_tokens` 2048, prompts up to 10,000 tokens.
- **Prompts:** the `train` split of `{prompts}` (70 questions: 60 original plus 10 promoted from the spare pool).
  The system message is the MARA Writer prompt plus the JSON instruction.
- **Filters** (code only, no judge): a sample is dropped if it does not parse and render, cites an id that is not in
  the registry, is truncated, leaks think text, has fewer than 3 valid citations when the registry has 5 or more
  findings, or has empty limitations when a sub-question shows "(no findings)". The first passing sample per prompt
  is kept.
- **Counts:** {samples} samples generated, {passing} passed ({rate:.0%}); {kept} of {prompts_n} prompts kept,
  {dropped} dropped because neither sample passed. Sample drop reasons (a sample can have several): {reasons}.
- **Format:** `prompt` is `[system, user]`, `completion` is one assistant message holding the teacher's raw JSON text.
  Loss is on the completion only.
- **Generated:** 2026-12-22.
- **No test or validation questions are included.** Question overlap with the val and test splits was checked and is zero.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("HUB_TEACHER_DATA", "harsha-2025/writer-distill-teacher-data"))
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()

    kept = [json.loads(l) for l in (ROOT / "data" / "teacher_filtered.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = json.loads((ROOT / "results" / "teacher_filter_stats.json").read_text(encoding="utf-8"))
    train = {r["id"]: r for r in load_dataset(PROMPTS, split="train")}
    heldout = {r["question"] for s in ("val", "test") for r in load_dataset(PROMPTS, split=s)}

    rows = []
    for k in kept:
        p = train[k["id"]]
        assert p["question"] not in heldout, "held-out question in teacher data"
        rows.append({"prompt": [dict(m) for m in p["prompt"]],
                     "completion": [{"role": "assistant", "content": k["raw_text"]}]})
    print(len(rows), "examples; first completion starts:", rows[0]["completion"][0]["content"][:80].replace("\n", " "))
    if a.no_push:
        return
    Dataset.from_list(rows).push_to_hub(a.repo, split="train", private=True)
    card = CARD.format(prompts=PROMPTS, samples=stats["samples"], passing=stats["samples_passing"],
                       rate=stats["sample_pass_rate"], kept=stats["prompts_kept"], prompts_n=stats["prompts"],
                       dropped=stats["prompts_dropped"], reasons=json.dumps(stats["sample_drop_reasons"]))
    HfApi().upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=a.repo, repo_type="dataset")
    print("pushed (private):", a.repo)


if __name__ == "__main__":
    main()
