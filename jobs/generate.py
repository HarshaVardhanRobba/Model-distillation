# /// script
# requires-python = ">=3.12"
# dependencies = ["vllm==0.35.0", "datasets", "huggingface_hub"]
# ///
"""Generate raw Writer outputs for one model on one or more splits (greedy, one output per item).

Pushes rows {id, model_id, sample, raw_text, finish_reason, prompt_tokens, completion_tokens, gen_seconds,
total_completion_tokens} to --out_repo as config <model_id>_<split>. Parsing, metrics and judging happen on the laptop.
"""

import argparse
import time

from datasets import Dataset, load_dataset
from vllm import LLM, SamplingParams

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--model_id", required=True)
p.add_argument("--split", default="val", help="val, test, train, or a comma list: val,test")
p.add_argument("--samples", type=int, default=1)
p.add_argument("--temperature", type=float, default=0.0)
p.add_argument("--top_p", type=float, default=1.0)
p.add_argument("--limit", type=int, default=0, help="only the first N prompts of each split (pilot runs)")
p.add_argument("--tag", default="", help="suffix for the pushed config name, e.g. _pilot")
p.add_argument("--max_tokens", type=int, default=2048)
p.add_argument("--max_prompt_tokens", type=int, default=10000)
p.add_argument("--prompts_repo", default="harsha-2025/writer-distill-prompts")
p.add_argument("--out_repo", default="harsha-2025/writer-distill-eval-outputs")
a = p.parse_args()

llm = LLM(model=a.model, max_model_len=a.max_prompt_tokens + a.max_tokens, dtype="bfloat16")
params = SamplingParams(temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, n=a.samples)

for split in a.split.split(","):
    ds = load_dataset(a.prompts_repo, split=split)
    if a.limit:
        step = max(1, len(ds) // a.limit)  # evenly spaced, so the pilot mixes buckets
        ds = ds.select(range(0, len(ds), step)).select(range(min(a.limit, (len(ds) + step - 1) // step)))
    prompts = [list(map(dict, row)) for row in ds["prompt"]]
    start = time.perf_counter()
    outputs = llm.chat(prompts, params, chat_template_kwargs={"enable_thinking": False})
    seconds = time.perf_counter() - start
    rows = []
    for item_id, out in zip(ds["id"], outputs):
        for k, o in enumerate(out.outputs):
            rows.append({"id": item_id, "model_id": a.model_id, "sample": k, "raw_text": o.text,
                         "finish_reason": o.finish_reason, "prompt_tokens": len(out.prompt_token_ids),
                         "completion_tokens": len(o.token_ids)})
    total = sum(r["completion_tokens"] for r in rows)
    for r in rows:
        r["gen_seconds"], r["total_completion_tokens"] = seconds, total
    print(f"[{a.model_id}/{split}] {len(rows)} outputs, {total} tokens in {seconds:.0f}s = {total / seconds:.0f} tok/s")
    print("first output:", rows[0]["raw_text"][:400].replace("\n", " "))
    print("think blocks with text:", sum("<think>" in r["raw_text"] and "</think>" in r["raw_text"]
                                          and r["raw_text"].split("</think>")[0].replace("<think>", "").strip() != ""
                                          for r in rows))
    Dataset.from_list(rows).push_to_hub(a.out_repo, config_name=f"{a.model_id}_{split}{a.tag}", split="train", private=True)
    print(f"pushed config {a.model_id}_{split}{a.tag} to {a.out_repo}")
