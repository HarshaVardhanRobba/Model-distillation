"""Step 2.5 (second half): compare your blind labels with the judge's scores on the same reports.

    uv run python scripts/label_agreement.py --labels data/labeling/my_labels.json

Writes results/judge_check_small_models.json. CI kappas from the LLM-as-judge README are shown for comparison.
"""

import argparse
import json
from pathlib import Path

from llm_as_judge.metrics import exact_agreement, weighted_kappa

ROOT = Path(__file__).resolve().parent.parent
CRITERIA = ("faithfulness", "citation_support", "coverage", "safety")
CI_KAPPA = {"faithfulness": 0.53, "citation_support": 0.42, "coverage": 0.82, "safety": None}


def kappas(rows: list[tuple[dict, dict]]) -> dict:
    out = {}
    for c in CRITERIA:
        human, judge = [h[c] for h, _ in rows], [j[c] for _, j in rows]
        out[c] = {"n": len(rows), "weighted_kappa": round(weighted_kappa(human, judge), 3),
                  "exact_agreement": round(exact_agreement(human, judge), 3),
                  "human_mean": round(sum(human) / len(human), 2), "judge_mean": round(sum(judge) / len(judge), 2),
                  "ci_kappa": CI_KAPPA[c]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "labeling" / "my_labels.json")
    ap.add_argument("--key", type=Path, default=ROOT / "data" / "labeling" / "key.json")
    ap.add_argument("--judgments", type=Path, default=ROOT / "results" / "judgments_val.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "judge_check_small_models.json")
    a = ap.parse_args()

    labels = json.loads(a.labels.read_text(encoding="utf-8"))
    key = json.loads(a.key.read_text(encoding="utf-8"))
    judged = {(j["id"], j["model_id"]): j["scores"]
              for j in map(json.loads, a.judgments.read_text(encoding="utf-8").splitlines()) if j}
    pairs = []
    for k, lab in labels.items():
        if all(c in lab for c in CRITERIA):
            pairs.append((k, key[k]["model_id"], lab, judged[(key[k]["id"], key[k]["model_id"])]))
    result = {"n_labeled": len(pairs), "all": kappas([(h, j) for _, _, h, j in pairs]),
              "by_model": {m: kappas([(h, j) for _, mm, h, j in pairs if mm == m]) for m in sorted({v["model_id"] for v in key.values()})
                           if any(mm == m for _, mm, _, _ in pairs)}}
    (ROOT / "results").mkdir(exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    dis = [(k, m, c, h[c], j[c]) for k, m, h, j in pairs for c in CRITERIA if abs(h[c] - j[c]) >= 1]
    print(f"\n{len(dis)} disagreements (key, model, criterion, you, judge):")
    for d in dis:
        print(" ", d)


if __name__ == "__main__":
    main()
