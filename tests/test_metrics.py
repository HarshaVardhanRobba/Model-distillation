import json

from model_distillation.metrics import check

REGISTRY = "Question: q\n## SQ-1: a\n[F-001] claim one\n[F-002] claim two\n"


def draft(body="Fact [F-001].", limitations=None, summary="S [F-002]."):
    return json.dumps({"title": "T", "summary": summary, "sections": [{"heading": "H", "body": body}],
                       "limitations": limitations or []})


def test_valid():
    r = check(draft(), REGISTRY)
    assert r["parse_ok"] and r["render_ok"] and r["invalid_ids"] == 0 and r["report"]


def test_fenced_json():
    assert check(f"```json\n{draft()}\n```", REGISTRY)["render_ok"]


def test_bad_json():
    r = check("not json", REGISTRY)
    assert not r["parse_ok"] and not r["render_ok"]


def test_invented_id_counted_before_cleaning():
    r = check(draft("Fact [F-001, F-999]."), REGISTRY)
    assert r["render_ok"] and r["invalid_ids"] == 1 and r["total_ids"] == 3


def test_no_valid_citation():
    r = check(draft("Fact [F-999].", summary="S"), REGISTRY)
    assert r["parse_ok"] and not r["render_ok"]


def test_think_leak_and_truncation():
    r = check("<think>hmm</think>" + draft(), REGISTRY, finish_reason="length")
    assert r["think_leak"] and r["truncated"]
