# Decisions

## 1.7 Token limits (measured 2026-12-22 with the Qwen3 tokenizer, non-thinking template)
- Prompt tokens: median 6,675, p95 8,849, max 9,414 (127 exported rows). The 40 CI items reach 9,911.
- MARA reference reports as JSON: median 927, p95 1,178, max 1,290 tokens.
- `MAX_PROMPT_TOKENS = 10000` (covers the longest CI item).
- `MAX_REPORT_TOKENS = 2048`. First tried 1536: the teacher (Qwen3-8B) writes longer than MARA (mean ~1,200 vs ~930 tokens)
  and 20% of its val reports were cut off. At 2048 truncation is 3-4%.
- Total length for `max_length` / vLLM `max_model_len`: 12,048.
- Deviation from the runbook: it says to drop the longest 5% of prompts. Nothing is dropped, because the longest
  prompt (9.9K) fits comfortably with 1.5K of output on an A100 80 GB, and train has only 60 rows.
  If a pilot run goes out of memory, drop the longest train rows then, never the test rows.

## 1.8 Splits
- Question pool of 130 drafted (60 train, 30 val, 10 test, 30 spare); 127 exported (3 failed in MARA).
- train 60, val 30, test = 40 CI items ("core") + 9 new = 49. Spare 28 stay local in data/spare.jsonl.
- No question appears in two splits (checked in scripts/make_splits.py).
- Pushed as a private dataset repo; columns: id, question, kind, bucket, registry, prompt, api_report, test_part, prompt_tokens.

## 2.1-2.4 Baselines (val, 30 items, greedy, one output per item)
- Prompt is `WRITER_SYSTEM_A` + JSON instruction (what MARA sends). The CI Writer instead reads prompts/writer_system.txt,
  a longer prompt, so the API row here will not match the CI baseline numbers.
- API row is one attempt (CI allows 3). Judge: openai/gpt-6-luna, report_v2, ~$0.002 per call.
- S0 means are over the 12 reports that rendered (60% did not), so they are not comparable one-to-one with API and T.
