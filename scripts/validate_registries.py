"""Step 1.6: validate data/registries.jsonl and print counts. Writes results/registry_validation.json."""

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

from llm_as_judge.writer import finding_ids

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "registries.jsonl"
OUT = ROOT / "results" / "registry_validation.json"
MIN_FINDINGS = 2


def problems(row: dict) -> list[str]:
    reg, out = row.get("registry") or "", []
    if not reg.startswith("Question: "):
        out.append("registry does not start with 'Question: '")
    if row["question"] not in reg.split("\n", 1)[0]:
        out.append("registry does not contain its question")
    if "## SQ-" not in reg:
        out.append("no '## SQ-' sub-question block")
    if len(finding_ids(reg)) < MIN_FINDINGS:
        out.append(f"fewer than {MIN_FINDINGS} finding ids")
    return out


def main() -> int:
    rows = [json.loads(l) for l in IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = [r["question"] for r in rows]
    bad = {r["question"]: p for r in rows if (p := problems(r))}
    dupes = [q for q, n in Counter(questions).items() if n > 1]
    good = [r for r in rows if r["question"] not in bad]
    n_ids = [len(finding_ids(r["registry"])) for r in good]
    sizes = sorted(len(r["registry"]) for r in good)
    summary = {
        "rows": len(rows),
        "valid": len(good),
        "invalid": bad,
        "duplicate_questions": dupes,
        "by_split": dict(Counter(r["split"] for r in good)),
        "by_kind": dict(Counter(r["kind"] for r in good)),
        "by_bucket": dict(Counter(r["bucket"] for r in good)),
        "by_status": dict(Counter(r["status"] for r in good)),
        "split_x_bucket": {f"{s}/{b}": n for (s, b), n in sorted(Counter((r["split"], r["bucket"]) for r in good).items())},
        "with_graphrag_source": sum(any(o != "web" for o in r["origins"]) for r in good),
        "corpus_with_graphrag_source": sum(r["kind"] == "corpus" and any(o != "web" for o in r["origins"]) for r in good),
        "findings_per_registry": {"min": min(n_ids), "median": st.median(n_ids), "max": max(n_ids)},
        "registry_chars": {"min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]},
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 3),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if bad or dupes else 0


if __name__ == "__main__":
    sys.exit(main())
