"""Run the drafted questions through MARA and save the exact registry its Writer received (step 1.5).

For each question: POST /research, poll until done, read the trace, append one row to data/registries.jsonl.
Rows are flushed as they finish; questions already exported are skipped, so it can be re-run after a crash.
Failed runs and fallback reports go to data/registry_errors.jsonl.

    uv run python scripts/export_registries.py --limit 3          # try a few first
    uv run python scripts/export_registries.py --workers 3

MARA's token is read from its .env (--mara-env) and is never printed.
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
MARA_ENV = Path(r"C:\Users\robba\OneDrive\Desktop\Multi agent Research Assistant\.env")
DONE = {"completed", "completed_partial", "failed", "budget_exceeded"}
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2, "spare": 3}
lock = threading.Lock()


def get(client: httpx.Client, path: str) -> dict:
    for _ in range(8):
        r = client.get(path)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        time.sleep(int(r.headers.get("Retry-After", 30)))
    raise RuntimeError(f"still rate limited: GET {path}")


def run_one(client: httpx.Client, item: dict, poll: float, timeout: float) -> tuple[dict | None, dict | None]:
    for _ in range(8):
        r = client.post("/research", json={"question": item["question"]})
        if r.status_code != 429:
            break
        time.sleep(int(r.headers.get("Retry-After", 30)))
    r.raise_for_status()
    run_id = r.json()["run_id"]
    deadline = time.monotonic() + timeout
    while True:
        time.sleep(poll)
        state = get(client, f"/research/{run_id}")
        if state["status"] in DONE:
            break
        if time.monotonic() > deadline:
            return None, {**item, "run_id": run_id, "error": f"not finished after {timeout:.0f}s"}
    status, report = state["status"], state.get("report")
    if status not in {"completed", "completed_partial"} or not report:
        return None, {**item, "run_id": run_id, "error": f"status {status}: {state.get('error')}"}
    if report.get("fallback"):
        return None, {**item, "run_id": run_id, "error": "fallback report, not written by the Writer model"}
    trace = get(client, f"/research/{run_id}/trace")
    writer = next((s for s in reversed(trace["steps"]) if s["node"] == "writer"), None)
    registry = (writer or {}).get("input", {}).get("writer_input")
    if not registry:
        return None, {**item, "run_id": run_id, "error": "trace has no writer_input"}
    origins = sorted({f["origin"] for f in trace["findings"]})
    return {
        **item,
        "run_id": run_id,
        "status": status,
        "registry": registry,
        "api_report": report,
        "n_findings": len(trace["findings"]),
        "origins": origins,
        "cost_usd": state["budget"]["cost_usd"],
        "duration_s": state["budget"]["active_seconds"],
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append(path: Path, record: dict) -> None:
    with lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", type=Path, default=ROOT / "data" / "questions_pool.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "registries.jsonl")
    ap.add_argument("--errors", type=Path, default=ROOT / "data" / "registry_errors.jsonl")
    ap.add_argument("--api", default="http://127.0.0.1:8001")
    ap.add_argument("--mara-env", type=Path, default=MARA_ENV)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--poll", type=float, default=15, help="seconds between polls; keep workers*60/poll under the rate limit (20/min)")
    ap.add_argument("--limit", type=int, help="export at most this many new rows")
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()

    token = dotenv_values(args.mara_env).get("API_AUTH_TOKEN")
    if not token:
        print(f"error: API_AUTH_TOKEN not found in {args.mara_env}", file=sys.stderr)
        return 1
    done = {r["question"] for r in read_jsonl(args.out)}
    todo = [q for q in read_jsonl(args.questions) if q["question"] not in done]
    todo.sort(key=lambda q: SPLIT_ORDER[q["split"]])
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} already exported, {len(todo)} to run, {args.workers} workers", flush=True)

    ok = bad = 0

    def work(item: dict) -> None:
        nonlocal ok, bad
        with httpx.Client(base_url=args.api, headers={"Authorization": f"Bearer {token}"}, timeout=30) as client:
            try:
                row, error = run_one(client, item, args.poll, args.timeout)
            except (httpx.HTTPError, RuntimeError) as exc:
                row, error = None, {**item, "error": f"{type(exc).__name__}: {exc}"}
        if error:
            append(args.errors, error)
            bad += 1
            print(f"skipped [{item['split']}/{item['bucket']}] {item['question'][:60]}: {error['error'][:80]}", flush=True)
        else:
            append(args.out, row)
            ok += 1
            print(f"ok {ok} [{item['split']}/{item['bucket']}] {row['n_findings']} findings {row['origins']} "
                  f"${row['cost_usd']:.4f} {row['duration_s']:.0f}s", flush=True)

    args.out.parent.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))
    print(f"done: {ok} exported, {bad} skipped -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
