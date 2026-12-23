# 4.3 SFT pilot

Job: `jobs/sft.py`, a100-large, 68 teacher examples, `--max_steps 30`, lr 1e-5, gradient accumulation 4 (the runbook's 32
would give only about 2 optimizer steps per epoch with 68 examples), `max_length` 12048. Model: `harsha-2025/qwen3-1.7b-writer-sft-pilot`.

- No OOM. 30 steps took 120 s (about 4 s per step), about 17 steps per epoch, so a 2-epoch run is roughly 2.5 minutes of training.
- Loss fell from 0.44 (step 1) to about 0.15 (last steps); token accuracy rose from 0.90 to about 0.95. Gradient norm settled near 2-3.
- Fix needed: this TRL/transformers version has no `warmup_ratio`; `warmup_steps=0.03` is used as a ratio instead.

First 10 val outputs from the pilot model (greedy, config `S1pilot_val_pilot`), checked with `metrics.check()`:

- 10 of 10 parse and render, 0 invalid ids, 0 think leaks, 0 truncated (all `stop`, 869-1,887 tokens).
- Every report carries citations (25-192 per report). The untrained student rendered only 40% of val reports and cited almost nothing.
- One report cites 192 ids in 1,781 tokens; worth reading for repetition when the full runs are judged.

# 5.4 On-policy distillation pilot

`jobs/distill.py`, a100-large, student Qwen3-1.7B (S0), teacher Qwen3-8B, 10 steps, accumulation 4, lr 1e-6, beta 1.0
(reverse KL), `max_completion_length` 2048, colocated vLLM at 0.3 GPU memory, `enable_thinking=False` for generation.

- No OOM with 10K-token prompts. Step time 13-22 s (mean about 18 s) for 4 prompts, so one epoch of 70 prompts (about 17 steps)
  takes about 5 minutes. A 60-step run takes about 18 minutes plus roughly 5 minutes of model loading.
- Completions: mean length 680-1,130 tokens, max 1,979, `clipped_ratio` 0 at every step. The student closes its JSON within the limit.
- Loss (the divergence) 0.31 at step 1 and 0.22-0.35 afterwards; 10 steps at lr 1e-6 is too short to show a trend.
- Left-padding and the pad token needed no change: the trainer sets them itself.
