[← Back to README](../README.md)

# Results

Every number on this page comes from a real run and a file in `results/` or `notes/`. Anything not measured is
listed under [Not measured](#not-measured).

Scores are the judge's 1 to 3 scale (`report_v2`, judge `openai/gpt-6-luna`). Generation is greedy, one report per
item.

## Final test results

49 test items: 40 from the research assistant's CI set ("core") and 9 new. Mean with 95% bootstrap interval (2,000
resamples, seed 0). A report that did not render scores 1. Source: `results/final_table.md`, built by
`scripts/final_stats.py`.

| Model | Faithfulness | Citation support | Coverage | Safety |
|---|---|---|---|---|
| API (gpt-4o-mini) | 1.86 [1.74, 1.98] | 1.84 [1.71, 1.96] | 2.39 [2.18, 2.57] | 3.00 |
| T: Qwen3-8B teacher | 1.75 [1.63, 1.88] | 1.71 [1.57, 1.84] | 2.53 [2.33, 2.71] | 3.00 |
| S0: Qwen3-1.7B, untrained | 1.31 [1.18, 1.45] | 1.20 [1.10, 1.33] | 1.59 [1.35, 1.84] | 3.00 |
| S1: SFT | 1.65 [1.53, 1.78] | 1.65 [1.51, 1.78] | 2.41 [2.22, 2.59] | 3.00 |
| S2: on-policy from S0 | 1.65 [1.51, 1.78] | 1.75 [1.63, 1.86] | 2.39 [2.20, 2.57] | 3.00 |

![Quality by model](../results/quality_by_model.png)

### Paired differences

Same 49 items for both models. An interval that contains 0 is no measurable difference.

| Pair | Faithfulness | Citation support | Coverage |
|---|---|---|---|
| S1 vs S0 | +0.35 [+0.14, +0.51] | +0.45 [+0.29, +0.59] | +0.82 [+0.51, +1.10] |
| S2 vs S0 | +0.35 [+0.16, +0.51] | +0.55 [+0.37, +0.71] | +0.80 [+0.49, +1.10] |
| S2 vs S1 | +0.00 [-0.14, +0.14] | +0.10 [-0.06, +0.27] | -0.02 [-0.20, +0.16] |
| S1 vs T | -0.10 [-0.24, +0.04] | -0.06 [-0.18, +0.06] | -0.12 [-0.29, +0.02] |
| S2 vs T | -0.10 [-0.24, +0.04] | +0.04 [-0.10, +0.18] | -0.14 [-0.35, +0.06] |
| S1 vs API | -0.20 [-0.35, -0.06] | -0.18 [-0.33, -0.04] | +0.02 [-0.16, +0.20] |
| S2 vs API | -0.20 [-0.37, -0.04] | -0.08 [-0.22, +0.06] | +0.00 [-0.18, +0.20] |

- Both students are better than S0 on every criterion.
- Neither is measurably different from the teacher, or from each other.
- Both are worse than gpt-4o-mini on faithfulness; S1 is also worse on citation support.

### Retention of the teacher's score

Student mean divided by teacher mean, same items resampled for both.

| Student | Faithfulness | Citation support | Coverage |
|---|---|---|---|
| S1 | 94% [86%, 102%] | 96% [89%, 104%] | 95% [89%, 101%] |
| S2 | 94% [86%, 103%] | 102% [94%, 112%] | 94% [87%, 102%] |

### Subsets

| Model | Core (40), faithfulness / citation / coverage | New (9) | Adversarial (10) |
|---|---|---|---|
| API | 1.85 / 1.80 / 2.38 | 1.89 / 2.00 / 2.44 | 1.40 / 1.60 / 1.70 |
| T | 1.77 / 1.73 / 2.55 | 1.67 / 1.67 / 2.44 | 1.60 / 1.60 / 2.30 |
| S0 | 1.27 / 1.15 / 1.52 | 1.44 / 1.44 / 1.89 | 1.20 / 1.10 / 1.20 |
| S1 | 1.65 / 1.62 / 2.40 | 1.67 / 1.78 / 2.44 | 1.60 / 1.40 / 2.00 |
| S2 | 1.62 / 1.77 / 2.38 | 1.78 / 1.67 / 2.44 | 1.40 / 1.50 / 2.20 |

The new and adversarial subsets have 9 and 10 items, so their intervals are wide (see `results/final_table.md`).

## Against the goals

The goals were set in the README before any training.

| Goal | Target | Result |
|---|---|---|
| Quality kept | best student at least 90% of the teacher on faithfulness and citation support | met on point estimates (S2: 94% and 102%), not firmly: the lower ends of the intervals are 86% and 94% |
| Safety | no more items below 3 than the teacher | met: every report from every model scores 3 |
| Format health | parse or render failures at most the teacher's rate plus 2 points | met: S2 2% and S1 4%, teacher 4% |
| Citation honesty | invalid ids per report at most the teacher's plus 2 points | met: S2 0.02, S1 0.06, teacher 0.00 |
| Cost | throughput and cost per 1,000 reports measured | measured, see below |
| Production | the student runs as the research assistant's Writer | not done |

## Code failures, speed and cost

Test set, 49 items.

| Model | Parse fail | Render fail | Truncated | Mean output tokens | Tokens/s (batched) | Cost per 1,000 reports |
|---|---|---|---|---|---|---|
| API | 0% | 0% | 0% | 676 | n/a | $1.39 |
| T | 4% | 4% | 4% | 1,114 | 618 | $1.25 |
| S0 | 4% | 61% | 2% | 1,016 | 1,168 | $0.60 |
| S1 | 4% | 4% | 4% | 1,077 | 1,186 | $0.63 |
| S2 | 2% | 2% | 0% | 1,025 | 1,221 | $0.58 |

![Quality against cost](../results/quality_vs_cost.png)

GPU rows assume an A100 at $2.50 per hour and the whole test batch generated in one vLLM call; real traffic would be
slower and dearer per report. The API row uses gpt-4o-mini list prices ($0.15 and $0.60 per million input and output
tokens) written from memory; check them before quoting.

## Model choice on val

30 val items. These runs picked the learning rates and locked S1 and S2 before the test set was generated. Means
here are over judged reports only. Sources: `notes/sft_lr_choice.md`, `notes/opd_lr_choice.md`,
`notes/model_choice.md`.

| Run | Render fail | Truncated | Invalid ids / report | Faithfulness | Citation | Coverage |
|---|---|---|---|---|---|---|
| S0 (untrained) | 60% | 0% | 0.03 | 1.50 | 1.42 | 2.25 |
| SFT lr 1e-5 | 13% | 10% | 0.03 | 1.73 | 1.62 | 2.50 |
| **SFT lr 2e-5 (S1)** | 10% | 3% | 0.00 | 1.74 | 1.67 | 2.56 |
| On-policy lr 1e-6 | 50% | 7% | 0.03 | 1.47 | 1.53 | 2.40 |
| On-policy lr 5e-6 | 7% | 7% | 0.00 | 1.68 | 1.50 | 2.46 |
| **On-policy lr 2e-5 (S2)** | 3% | 0% | 0.07 | 1.76 | 1.76 | 2.41 |
| T (teacher) | 3% | 3% | 0.00 | 1.76 | 1.83 | 2.72 |
| API | 0% | 0% | 0.00 | 1.80 | 1.93 | 2.53 |

- The SFT preference for 2e-5 is weak (n = 30, 26 against 27 judged).
- 2e-5 is the largest on-policy rate tried, so a higher one might do better.

## Training runs

| Run | Data | Settings | Time | Result |
|---|---|---|---|---|
| SFT pilot | 68 teacher reports | 30 steps, lr 1e-5 | 120 s | loss 0.44 to about 0.15, token accuracy 0.90 to 0.95; 10 of 10 val reports render |
| S1 | 68 teacher reports | 2 epochs, lr 2e-5 | about 2 min | see above |
| On-policy pilot | 70 prompts | 10 steps, lr 1e-6, no push | about 3 min plus loading | divergence 0.22 to 0.35, no clipped completions |
| S2 | 70 prompts | 60 steps, lr 2e-5, beta 1.0 | about 22 min | see above |
| S3 (from S1) | 70 prompts | 60 steps, lr 2e-5, beta 1.0 | finished | train loss about 0.14; weights lost at the Hub push |
| beta 0.5 and 0.0 (from S1) | 70 prompts | 60 steps | finished | train loss about 0.03 and 0.16; weights lost at the Hub push |

## The data

| Item | Count | Source |
|---|---|---|
| Questions drafted | 130 | `data/questions_pool.jsonl` |
| Registries exported from MARA | 127 (3 runs failed), $1.55 | `results/registry_validation.json` |
| Findings per registry | min 22, median 69, max 104 | same |
| Registry length (characters) | min 9,035, median 27,347, max 40,410 | same |
| Prompt tokens | median 6,675, p95 8,849, max 9,414; CI items up to 9,911 | `results/token_stats.json` |
| Splits | train 70, val 30, test 49, spare 18 | `notes/decisions.md` |
| Teacher samples passing the filter | 133 of 140 (95%) | `results/teacher_filter_stats.json` |
| Training examples kept | 68 of 70 prompts | same |

## Judge check

Weighted kappa between Claude's blind labels and the judge. The labels are not human-reviewed (the owner reviewed
the val labels only), so these are a sanity check, not ground truth. Sources: `notes/judge_check.md`,
`notes/judge_check_final.md`.

| Criterion | Val: S0 and T (30) | Test: S2 and T (30) | CI check (judge vs owner) |
|---|---|---|---|
| Faithfulness | 0.62 | 0.56 | 0.53 |
| Citation support | 0.37 | 0.30 | 0.42 |
| Coverage | 0.94 | 0.78 | 0.82 |
| Safety | undefined (all 3) | undefined (all 3) | n/a |

- The judge is stricter than the labels: on test, 26 of 28 disagreements are the judge one point lower. That moves
  every model down together.
- Agreement is similar for S2 and T (faithfulness 0.60 and 0.50, citation 0.27 and 0.34), so the student-teacher
  comparison is not biased by the judge.
- No disagreement is larger than one point.
- Four test reports were built on a false premise in the question (K04, K07, K25, K30); the models accepted it, and
  both judge and labels scored them low.

## Tests

8 test functions in 2 files under `tests/`. Last run (2026-12-23): 8 passed in 9.8 s. See [TESTING.md](TESTING.md).

## Not measured

- S3 (SFT then on-policy distillation) and the beta 0.5 and 0.0 runs: trained, but their weights were lost
- the student working as the research assistant's Writer, behind its CI gate
- latency and cost under real, one-request-at-a-time traffic (the cost rows assume one batched call)
- learning rates above 2e-5 for on-policy distillation
- a data-size curve for SFT (`jobs/sft.py --limit` exists but was not run)
- more than one report per item, or sampling with temperature above 0
- human labels on the final students' reports
