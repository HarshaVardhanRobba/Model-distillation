"""Step 1.8: build train/val/test from the exported registries and the 40 CI items, push to a private Hub dataset.

test = 40 CI items (test_part "core") + exported test rows (test_part "new"). Spare rows stay local.
"""

import argparse
import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict

from model_distillation.prompts import build_messages

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = Path(r"C:\dev\LLM-as-judge\LLM as judge\evals\eval_set.jsonl")
COLUMNS = ["id", "question", "kind", "bucket", "registry", "prompt", "api_report", "test_part", "prompt_tokens"]


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("HUB_PROMPTS", "harsha-2025/writer-distill-prompts"))
    ap.add_argument("--promote_spare", type=int, default=0, help="move N spare rows into train (stratified)")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()

    counts = json.loads((ROOT / "data" / "token_counts.json").read_text(encoding="utf-8"))
    exported = read(ROOT / "data" / "registries.jsonl")

    def row(r: dict, test_part: str) -> dict:
        return {"id": r["run_id"], "question": r["question"], "kind": r["kind"], "bucket": r["bucket"],
                "registry": r["registry"], "prompt": build_messages(r["registry"]),
                "api_report": json.dumps(r["api_report"], ensure_ascii=False), "test_part": test_part,
                "prompt_tokens": counts[r["run_id"]]}

    splits = {s: [row(r, "") for r in exported if r["split"] == s] for s in ("train", "val", "spare")}
    new_test = [row(r, "new") for r in exported if r["split"] == "test"]
    core = [{"id": f"core-{c['id']}", "question": c["question"], "kind": "core", "bucket": c["bucket"],
             "registry": c["findings"], "prompt": build_messages(c["findings"]), "api_report": "",
             "test_part": "core", "prompt_tokens": counts[f"core-{c['id']}"]} for c in read(EVAL_SET)]
    splits["test"] = core + new_test

    if args.promote_spare:
        quota = {"adversarial": 2, "hard": 4, "easy": args.promote_spare - 6}
        picked = []
        for bucket, n in quota.items():
            pool = [r for r in splits["spare"] if r["bucket"] == bucket]
            pool.sort(key=lambda r: (r["kind"], r["id"]))
            half = [r for r in pool if r["kind"] == "corpus"][: (n + 1) // 2] + [r for r in pool if r["kind"] == "web"][: n // 2]
            picked += half
        ids = {r["id"] for r in picked}
        assert len(ids) == args.promote_spare, f"picked {len(ids)}"
        splits["train"] += picked
        splits["spare"] = [r for r in splits["spare"] if r["id"] not in ids]
        print("promoted spare ids:", sorted(ids))

    questions = {s: {r["question"] for r in rows} for s, rows in splits.items()}
    names = list(questions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not questions[a] & questions[b], f"question overlap between {a} and {b}"

    (ROOT / "data" / "spare.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in splits.pop("spare")) + "\n", encoding="utf-8")
    for s, rows in splits.items():
        print(s, len(rows), "max prompt tokens", max(r["prompt_tokens"] for r in rows))
    ds = DatasetDict({s: Dataset.from_list(rows).select_columns(COLUMNS) for s, rows in splits.items()})
    if not args.no_push:
        ds.push_to_hub(args.repo, private=True)
        print("pushed (private):", args.repo)


if __name__ == "__main__":
    main()
