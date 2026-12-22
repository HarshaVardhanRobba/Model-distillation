# 4.1 Chat template check

`scripts/check_template.py`, tokenizer only (Qwen3-1.7B, shared with the 8B teacher), run on all 68 teacher examples.

- Inference string (`add_generation_prompt=True`, `enable_thinking=False`) ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
- Training string (prompt + completion through the template) starts with exactly that string, then the JSON, then `<|im_end|>\n`.
- String prefix mismatches: 0 of 68. Token prefix mismatches: 0 of 68 (no merge across the boundary).
- Qwen3's template adds the empty think block to the final assistant turn by itself, so the data needs no fix.
- Two harmless details: the template ends the training string with a newline after `<|im_end|>`, and a trainer that
  builds the prompt without `enable_thinking=False` would put the empty think block into the completion, so those few
  tokens get loss. The token sequence the student sees is identical either way.
- Not checked here: how TRL 1.20 splits prompt and completion internally. The 4.3 pilot will show it in the first batch.
