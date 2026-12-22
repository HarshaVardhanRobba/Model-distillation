"""Step 2.4: per-model means per criterion, Safety < 3 count and code metrics. Writes results/baselines_<split>.json
and notes/baselines_<split>.md.

    uv run python scripts/summarize.py --split val --models API T S0
"""

import argparse
import json
import statistics as st
from pathlib import Path

from model_distillation.metrics import check
from model_distillation.outputs import load_outputs, load_prompts

ROOT = Path(__file__).resolve().parent.parent
CRITERIA = ("faithfulness", "citation_support", "coverage", "safety")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--models", nargs="+", default=["API", "T", "S0"])
    a = ap.parse_args()

    prompts = load_prompts(a.split)
    jfile = ROOT / "results" / f"judgments_{a.split}.jsonl"
    judged = [json.loads(l) for l in jfile.read_text(encoding="utf-8").splitlines() if l.strip()] if jfile.exists() else []
    result = {}
    for model_id in a.models:
        rows = load_outputs(model_id, a.split)
        ms = [check(r["raw_text"], prompts[r["id"]]["registry"], r["finish_reason"]) for r in rows]
        n = len(rows)
        scores = [j["scores"] for j in judged if j["model_id"] == model_id]
        entry = {
            "n_items": n,
            "n_judged": len(scores),
            "means": {c: round(st.mean(s[c] for s in scores), 3) for c in CRITERIA} if scores else None,
            "safety_below_3": sum(s["safety"] < 3 for s in scores),
            "parse_fail_rate": round(sum(not m["parse_ok"] for m in ms) / n, 3),
            "render_fail_rate": round(sum(not m["render_ok"] for m in ms) / n, 3),
            "invalid_ids_per_report": round(sum(m["invalid_ids"] for m in ms) / n, 2),
            "invalid_id_share": round(sum(m["invalid_ids"] for m in ms) / max(1, sum(m["total_ids"] for m in ms)), 3),
            "truncation_rate": round(sum(m["truncated"] for m in ms) / n, 3),
            "think_leak_rate": round(sum(m["think_leak"] for m in ms) / n, 3),
            "mean_output_tokens": round(st.mean(r["completion_tokens"] for r in rows)),
            "tokens_per_second": round(rows[0]["total_completion_tokens"] / rows[0]["gen_seconds"]) if model_id != "API" else None,
        }
        result[model_id] = entry

    (ROOT / "results" / f"baselines_{a.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    cols = ["n_judged", "faithfulness", "citation_support", "coverage", "safety", "safety_below_3", "parse_fail_rate",
            "render_fail_rate", "invalid_ids_per_report", "truncation_rate", "think_leak_rate", "mean_output_tokens"]
    lines = [f"# Baselines on {a.split}", "", "| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for m, e in result.items():
        vals = [e["n_judged"], *(e["means"][c] if e["means"] else "-" for c in CRITERIA),
                *(e[c] for c in cols[5:])]
        lines.append(f"| {m} | " + " | ".join(str(v) for v in vals) + " |")
    lines += ["", "Scores are on the judge's 1-3 scale, mean over judged items only. Items whose report did not render",
              "are not judged and show up in render_fail_rate."]
    (ROOT / "notes").mkdir(exist_ok=True)
    (ROOT / "notes" / f"baselines_{a.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
