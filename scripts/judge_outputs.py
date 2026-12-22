"""Step 2.3: judge every rendered report with the CI judge. Resumes by (id, model_id, sample).

    uv run python scripts/judge_outputs.py --split val --models API T S0 [--limit 3]

Rows that fail to render get no judge score (they count in the render-fail rate instead).
"""

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from llm_as_judge.judge import judge  # noqa: E402  (after load_dotenv so DATABASE_URL is set)

from model_distillation.metrics import check  # noqa: E402
from model_distillation.outputs import load_outputs, load_prompts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "openai/gpt-6-luna")
JUDGE_PROMPT = os.environ.get("EVAL_JUDGE_PROMPT", "report_v2")
lock = threading.Lock()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--models", nargs="+", default=["API", "T", "S0"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="judge at most this many new rows")
    a = ap.parse_args()

    out = ROOT / "results" / f"judgments_{a.split}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["id"], r["model_id"], r["sample"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines() if out.read_text(encoding="utf-8").strip() else [])}
    prompts = load_prompts(a.split)

    todo = []
    for model_id in a.models:
        for row in load_outputs(model_id, a.split):
            key = (row["id"], row["model_id"], row["sample"])
            if key in done:
                continue
            m = check(row["raw_text"], prompts[row["id"]]["registry"], row["finish_reason"])
            if m["render_ok"]:
                todo.append((row, m["report"]))
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(done)} already judged, {len(todo)} to judge with {JUDGE_MODEL} / {JUDGE_PROMPT}", flush=True)

    def work(job: tuple[dict, str]) -> None:
        row, report = job
        p = prompts[row["id"]]
        res = judge({"question": p["question"], "context": p["registry"], "answer": report}, JUDGE_PROMPT, JUDGE_MODEL)
        rec = {"id": row["id"], "model_id": row["model_id"], "sample": row["sample"], "scores": res["scores"],
               "reasoning": res["reasoning"], "cost_usd": res["cost_usd"], "attempts": res["attempts"],
               "latency_s": res["latency_s"]}
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{row['model_id']} {row['id'][:14]} {res['scores']} ${res['cost_usd']}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, todo))
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    print(f"{len(rows)} judgments in {out}; total judge cost ${sum(costs):.4f}")


if __name__ == "__main__":
    main()
