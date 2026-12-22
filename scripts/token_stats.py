"""Step 1.7: count Qwen3 tokens for every prompt and reference report. Writes results/token_stats.json
and data/token_counts.json (id -> prompt tokens, used by make_splits.py)."""

import json
import statistics as st
from pathlib import Path

from transformers import AutoTokenizer

from model_distillation.prompts import build_messages

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = Path(r"C:\dev\LLM-as-judge\LLM as judge\evals\eval_set.jsonl")
MODEL = "Qwen/Qwen3-1.7B"  # same tokenizer as Qwen3-8B


def pct(xs: list[int], p: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def summary(xs: list[int]) -> dict:
    return {"n": len(xs), "min": min(xs), "median": int(st.median(xs)), "p90": pct(xs, 0.9),
            "p95": pct(xs, 0.95), "max": max(xs)}


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = [json.loads(l) for l in (ROOT / "data" / "registries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    core = [json.loads(l) for l in EVAL_SET.read_text(encoding="utf-8").splitlines() if l.strip()]

    def prompt_tokens(registry: str) -> int:
        text = tok.apply_chat_template(build_messages(registry), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def report_tokens(report: dict) -> int:
        draft = {k: report[k] for k in ("title", "summary", "sections", "limitations")}
        return len(tok(json.dumps(draft, ensure_ascii=False), add_special_tokens=False)["input_ids"]) + 2  # end of turn

    counts = {r["run_id"]: prompt_tokens(r["registry"]) for r in rows}
    counts.update({f"core-{c['id']}": prompt_tokens(c["findings"]) for c in core})
    reports = [report_tokens(r["api_report"]) for r in rows]
    out = {
        "tokenizer": MODEL,
        "prompt_tokens_exported": summary([counts[r["run_id"]] for r in rows]),
        "prompt_tokens_by_split": {s: summary([counts[r["run_id"]] for r in rows if r["split"] == s])
                                   for s in ("train", "val", "test", "spare")},
        "prompt_tokens_ci_core_40": summary([counts[f"core-{c['id']}"] for c in core]),
        "report_tokens_mara_reference": summary(reports),
    }
    (ROOT / "data" / "token_counts.json").write_text(json.dumps(counts), encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "token_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
