"""Code-level checks on a raw Writer output, using the same helpers as the LLM-as-judge CI."""

import json
import re

from pydantic import ValidationError

from llm_as_judge.writer import (
    _CITATION,
    WriterError,
    _parse,
    finding_ids,
    render,
)

_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def check(raw_text: str, registry: str, finish_reason: str | None = None) -> dict:
    valid = finding_ids(registry)
    cited = [i.strip() for m in _CITATION.finditer(raw_text) for i in m.group(1).split(",")]
    result = {
        "parse_ok": False,
        "render_ok": False,
        "invalid_ids": sum(1 for i in cited if i not in valid),
        "total_ids": len(cited),
        "think_leak": any(m.strip() for m in _THINK.findall(raw_text)),
        "truncated": finish_reason == "length",
        "report": None,
    }
    try:
        draft = _parse(_THINK.sub(lambda m: "" if not m.group(1).strip() else m.group(0), raw_text))
    except (json.JSONDecodeError, ValidationError, ValueError):
        return result
    result["parse_ok"] = True
    try:
        result["report"] = render(draft, valid)
        result["render_ok"] = True
    except WriterError:
        pass
    return result
