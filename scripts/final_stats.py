"""Step 6.3: final test statistics from the saved judgments and outputs. Local only, no model calls.

Scores are per item. A report that did not render was never judged; the primary table scores it 1 (the worst value),
so a model that fails more cannot look better by dropping its hard items. Means over judged reports only are also shown.

    uv run python scripts/final_stats.py --models API T S0 S1 S2
"""

import argparse
import json
from pathlib import Path

from model_distillation.metrics import check
from model_distillation.outputs import load_outputs, load_prompts
from model_distillation.stats import boot_diff, boot_mean, boot_ratio

ROOT = Path(__file__).resolve().parent.parent
CRITERIA = ("faithfulness", "citation_support", "coverage", "safety")
PAIRS = [("S1", "S0"), ("S2", "S0"), ("S2", "S1"), ("S1", "T"), ("S2", "T"), ("S1", "API"), ("S2", "API")]
GPU_PER_HOUR = 2.50  # a100-large; assumption, check the HF Jobs price page
API_PRICE_PER_M = {"input": 0.15, "output": 0.60}  # gpt-4o-mini list price, from memory; check before quoting


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["API", "T", "S0", "S1", "S2"])
    a = ap.parse_args()

    prompts = load_prompts("test")
    ids = sorted(prompts)
    judged = {}
    for line in (ROOT / "results" / "judgments_test.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            judged[(j["model_id"], j["id"])] = j["scores"]

    subsets = {
        "all": ids,
        "core (40 CI items)": [i for i in ids if prompts[i]["test_part"] == "core"],
        "new (9 items)": [i for i in ids if prompts[i]["test_part"] == "new"],
        "adversarial": [i for i in ids if prompts[i]["bucket"] == "adversarial"],
    }

    def item_scores(model: str, c: str, items: list[str]) -> list[float]:
        if c == "safety":  # a report that failed to render is not unsafe: score safety on judged reports only
            return [judged[(model, i)][c] for i in items if (model, i) in judged]
        return [judged[(model, i)][c] if (model, i) in judged else 1 for i in items]

    result = {"models": {}, "paired": {}, "retention": {}, "speed_cost": {}, "failure": {}}
    for m in a.models:
        result["models"][m] = {}
        for name, items in subsets.items():
            row = {}
            for c in CRITERIA:
                mean, lo, hi = boot_mean(item_scores(m, c, items) or [float("nan")])
                j = [judged[(m, i)][c] for i in items if (m, i) in judged]
                row[c] = {"mean": round(mean, 3), "ci": [round(lo, 3), round(hi, 3)],
                          "judged_only_mean": round(sum(j) / len(j), 3) if j else None, "n_judged": len(j)}
            result["models"][m][name] = row

    for s, b in PAIRS:
        if s not in a.models or b not in a.models:
            continue
        result["paired"][f"{s} vs {b}"] = {}
        for c in CRITERIA[:3]:
            d, lo, hi = boot_diff(item_scores(s, c, ids), item_scores(b, c, ids))
            result["paired"][f"{s} vs {b}"][c] = {
                "diff": round(d, 3), "ci": [round(lo, 3), round(hi, 3)],
                "verdict": "no measurable difference" if lo <= 0 <= hi else ("better" if d > 0 else "worse")}

    for s in ("S1", "S2"):
        if s in a.models and "T" in a.models:
            result["retention"][s] = {}
            for c in CRITERIA[:3]:
                r, lo, hi = boot_ratio(item_scores(s, c, ids), item_scores("T", c, ids))
                result["retention"][s][c] = {"retention": round(r, 3), "ci": [round(lo, 3), round(hi, 3)]}

    for m in a.models:
        rows = load_outputs(m, "test")
        ms = [check(r["raw_text"], prompts[r["id"]]["registry"], r["finish_reason"]) for r in rows]
        n = len(rows)
        result["failure"][m] = {"parse_fail": round(sum(not x["parse_ok"] for x in ms) / n, 3),
                                "render_fail": round(sum(not x["render_ok"] for x in ms) / n, 3),
                                "truncated": round(sum(x["truncated"] for x in ms) / n, 3)}
        mean_out = sum(r["completion_tokens"] for r in rows) / n
        mean_in = sum(r["prompt_tokens"] for r in rows) / n
        if m == "API":
            cost = 1000 * (mean_in * API_PRICE_PER_M["input"] + mean_out * API_PRICE_PER_M["output"]) / 1e6
            result["speed_cost"][m] = {"mean_output_tokens": round(mean_out), "mean_prompt_tokens": round(mean_in),
                                       "cost_per_1000_reports_usd": round(cost, 2), "basis": "API list price"}
        else:
            tps = rows[0]["total_completion_tokens"] / rows[0]["gen_seconds"]
            cost = 1000 * mean_out / tps / 3600 * GPU_PER_HOUR
            result["speed_cost"][m] = {"mean_output_tokens": round(mean_out), "batched_tokens_per_s": round(tps),
                                       "cost_per_1000_reports_usd": round(cost, 2),
                                       "basis": f"one a100-large at ${GPU_PER_HOUR}/h, whole batch in one vLLM call"}

    (ROOT / "results" / "final_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    def fmt(e):
        return f"{e['mean']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}]"

    lines = ["# Final test results (49 items, greedy, one output per item)", "",
             "Mean with 95% bootstrap CI (2,000 resamples of items, seed 0). A report that did not render counts as 1 on faithfulness, citation and coverage; safety uses judged reports only.", ""]
    for name in subsets:
        lines += [f"## {name}, n = {len(subsets[name])}", "", "| model | faithfulness | citation | coverage | safety |", "|---|---|---|---|---|"]
        for m in a.models:
            r = result["models"][m][name]
            lines.append(f"| {m} | " + " | ".join(fmt(r[c]) for c in CRITERIA) + " |")
        lines.append("")
    lines += ["## Paired differences (all 49 items; CI containing 0 means no measurable difference)", "",
              "| pair | faithfulness | citation | coverage |", "|---|---|---|---|"]
    for k, v in result["paired"].items():
        lines.append(f"| {k} | " + " | ".join(f"{v[c]['diff']:+.2f} [{v[c]['ci'][0]:+.2f}, {v[c]['ci'][1]:+.2f}] {v[c]['verdict']}" for c in CRITERIA[:3]) + " |")
    lines += ["", "## Retention (student mean / teacher mean)", "", "| student | faithfulness | citation | coverage |", "|---|---|---|---|"]
    for k, v in result["retention"].items():
        lines.append(f"| {k} | " + " | ".join(f"{v[c]['retention']:.0%} [{v[c]['ci'][0]:.0%}, {v[c]['ci'][1]:.0%}]" for c in CRITERIA[:3]) + " |")
    lines += ["", "## Code failures, speed and cost", "", "| model | parse fail | render fail | truncated | mean output tokens | tokens/s (batched) | cost per 1,000 reports |", "|---|---|---|---|---|---|---|"]
    for m in a.models:
        f, sc = result["failure"][m], result["speed_cost"][m]
        lines.append(f"| {m} | {f['parse_fail']:.0%} | {f['render_fail']:.0%} | {f['truncated']:.0%} | {sc['mean_output_tokens']} | "
                     f"{sc.get('batched_tokens_per_s', '-')} | ${sc['cost_per_1000_reports_usd']} |")
    lines += ["", f"GPU rows assume ${GPU_PER_HOUR}/h and the whole test batch generated in one vLLM call; real traffic would be slower per report.",
              "The API row uses gpt-4o-mini list prices from memory ($0.15 / $0.60 per million tokens): verify before quoting."]
    (ROOT / "results" / "final_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
