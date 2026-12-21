"""The exact Writer messages the CI Writer sends, so training and evaluation prompts match production."""

from llm_as_judge.writer import JSON_INSTRUCTION, WRITER_SYSTEM_A


def build_messages(registry: str) -> list[dict]:
    return [
        {"role": "system", "content": WRITER_SYSTEM_A + JSON_INSTRUCTION},
        {"role": "user", "content": registry},
    ]
