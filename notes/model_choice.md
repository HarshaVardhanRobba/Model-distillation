# 5.8 Model choice, locked on val

Val set, 30 items, greedy decoding, one output per item, judge `openai/gpt-6-luna` with `report_v2` (1-3 scale).

| role | model | Hub repo | render fail | faithfulness | citation | coverage |
|---|---|---|---|---|---|---|
| S0 | Qwen3-1.7B, untrained | Qwen/Qwen3-1.7B | 60% | 1.50 | 1.42 | 2.25 |
| **S1** | SFT on teacher outputs, lr 2e-5, 2 epochs | harsha-2025/qwen3-1.7b-writer-sft-lr2e5 | 10% | 1.74 | 1.67 | 2.56 |
| **S2** | on-policy distillation from S0, lr 2e-5, beta 1.0, 60 steps | harsha-2025/qwen3-1.7b-writer-opd-lr2e5 | 3% | 1.76 | 1.76 | 2.41 |
| S3 | on-policy distillation from S1 | not trained, see below | | | | |
| T | Qwen3-8B teacher | | 3% | 1.76 | 1.83 | 2.72 |
| API | gpt-4o-mini | | 0% | 1.80 | 1.93 | 2.53 |

Safety is 3.0 for every model.

## What was decided

- S1 is the SFT run with lr 2e-5 (see `sft_lr_choice.md`); S2 is the on-policy run with lr 2e-5 (see `opd_lr_choice.md`).
- No mid-run checkpoint was compared. The on-policy runs pushed only their final weights.

## What did not finish

- **S3 (S1 then on-policy distillation) was trained but lost.** The job finished 60 steps (train loss about 0.14), but the final
  push to the Hub failed with "Private storage limit reached" (41.4 GB of private fp32 models), so the weights were discarded
  with the job. The same happened to the beta 0.5 and beta 0.0 runs from S1 (train loss about 0.03 and 0.16), so **the beta
  experiment (5.7) has no results**.
- To free space the SFT pilot, SFT lr 1e-5, and OPD lr 1e-6 and 5e-6 model repos were deleted; their val scores remain in
  `results/judgments_val.jsonl` and in the notes.
- `jobs/distill.py` now saves in bf16 and pushes once at the end (3.4 GB per model instead of 6.9 GB). A re-run of S3 was
  started with that fix and stopped at the user's request before it finished. **S3 and the beta runs still have to be run
  before Phase 6 if S3 is to appear in the final table.**
