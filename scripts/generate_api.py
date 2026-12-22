"""API row of step 2.1: the current MARA Writer model (gpt-4o-mini, temperature 0, one shot) on the same prompts.

Same row format as jobs/generate.py, pushed to the outputs repo as config API_<split>.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import litellm
from datasets import Dataset
from dotenv import load_dotenv

from model_distillation.outputs import OUTPUTS_REPO, load_prompts

load_dotenv()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default="openai/gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()

    prompts = load_prompts(a.split)

    def one(item_id: str) -> dict:
        t = time.perf_counter()
        r = litellm.completion(model=a.model, messages=[dict(m) for m in prompts[item_id]["prompt"]], temperature=0)
        return {"id": item_id, "model_id": "API", "sample": 0, "raw_text": r.choices[0].message.content or "",
                "finish_reason": r.choices[0].finish_reason, "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens, "gen_seconds": time.perf_counter() - t,
                "total_completion_tokens": r.usage.completion_tokens}

    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, prompts))
    print(f"{len(rows)} API outputs, mean {sum(r['completion_tokens'] for r in rows) / len(rows):.0f} tokens")
    if not a.no_push:
        Dataset.from_list(rows).push_to_hub(OUTPUTS_REPO, config_name=f"API_{a.split}", split="train", private=True)
        print(f"pushed config API_{a.split}")


if __name__ == "__main__":
    main()
