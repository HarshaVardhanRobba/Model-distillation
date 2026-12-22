"""Step 3.2: code filters on teacher samples (no judge, on purpose).

Drops a sample if it does not render, cites an invalid id, is truncated, leaks think text, has fewer than 3 valid
citations when the registry has >= 5 findings, or has empty limitations when a sub-question shows "(no findings)".
Keeps the first passing sample per prompt. Writes data/teacher_filtered.jsonl and results/teacher_filter_stats.json.

    uv run python scripts/filter_teacher.py --config T_train_pilot
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

from llm_as_judge.writer import finding_ids
from model_distillation.metrics import check
from model_distillation.outputs import OUTPUTS_REPO, load_prompts

ROOT = Path(__file__).resolve().parent.parent


def reasons(raw: str, finish: str, registry: str) -> tuple[list[str], dict]:
    m = check(raw, registry, finish)
    why = []
    if not m["render_ok"]:
        why.append("not_render_ok")
    if m["invalid_ids"]:
        why.append("invalid_id")
    if m["truncated"]:
        why.append("truncated")
    if m["think_leak"]:
        why.append("think_leak")
    if m["render_ok"]:
        n_valid = m["total_ids"] - m["invalid_ids"]
        if len(finding_ids(registry)) >= 5 and n_valid < 3:
            why.append("lt3_citations")
        if "(no findings)" in registry and not _limitations(raw):
            why.append("empty_limitations")
    return why, m


def _limitations(raw: str) -> list:
    from llm_as_judge.writer import _parse
    try:
        d = _parse(raw.split("</think>")[-1] if "</think>" in raw else raw)
    except Exception:
        return []
    return list(getattr(d, "limitations", []) or [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="T_train")
    ap.add_argument("--out", default=str(ROOT / "data" / "teacher_filtered.jsonl"))
    ap.add_argument("--stats", default=str(ROOT / "results" / "teacher_filter_stats.json"))
    a = ap.parse_args()

    prompts = load_prompts("train")
    rows = list(load_dataset(OUTPUTS_REPO, a.config, split="train"))
    by_id = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["sample"]):
        by_id[r["id"]].append(r)

    reason_ct, kept, dropped_prompts = Counter(), [], []
    n_samples_pass = 0
    for pid, samples in by_id.items():
        p = prompts[pid]
        chosen = None
        for r in samples:
            why, _ = reasons(r["raw_text"], r["finish_reason"], p["registry"])
            for w in why:
                reason_ct[w] += 1
            if not why:
                n_samples_pass += 1
                chosen = chosen or r
        if chosen:
            kept.append({"id": pid, "sample": chosen["sample"], "raw_text": chosen["raw_text"]})
        else:
            dropped_prompts.append(pid)

    def group(key):
        tot, k = Counter(), Counter()
        for pid in by_id:
            tot[str(prompts[pid].get(key))] += 1
        for r in kept:
            k[str(prompts[r["id"]].get(key))] += 1
        return {g: {"prompts": tot[g], "kept": k[g]} for g in tot}

    stats = {
        "config": a.config, "prompts": len(by_id), "samples": len(rows), "samples_passing": n_samples_pass,
        "sample_pass_rate": round(n_samples_pass / len(rows), 3), "prompts_kept": len(kept),
        "prompts_dropped": len(dropped_prompts), "sample_drop_reasons": dict(reason_ct),
        "by_kind": group("kind"), "by_bucket": group("bucket"), "dropped_ids": dropped_prompts,
    }
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")
    Path(a.stats).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "dropped_ids"}, indent=2))


if __name__ == "__main__":
    main()
