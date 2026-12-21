from model_distillation.prompts import build_messages

# Copy of MARA's WRITER_SYSTEM (src/agents.py). If MARA changes, update both places.
MARA_WRITER_SYSTEM = """You write a research report using ONLY the numbered findings provided.

Rules:
- Every factual sentence ends with citations to the findings it uses, like [F-001] or [F-001, F-003].
- Cite only ids from the registry. Never invent ids.
- Use no outside knowledge. If the findings do not cover something, say so in limitations.
- Where findings disagree, say so and cite both sides.
- Organise sections around the sub-questions. Be concise and specific."""


def test_messages_shape():
    msgs = build_messages("Question: q\n[F-001] claim")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == "Question: q\n[F-001] claim"


def test_system_matches_mara():
    system = build_messages("x")[0]["content"]
    assert system.startswith(MARA_WRITER_SYSTEM)
    assert "Return only one JSON object" in system
