# Final test results (49 items, greedy, one output per item)

Mean with 95% bootstrap CI (2,000 resamples of items, seed 0). A report that did not render counts as 1 on faithfulness, citation and coverage; safety uses judged reports only.

## all, n = 49

| model | faithfulness | citation | coverage | safety |
|---|---|---|---|---|
| API | 1.86 [1.74, 1.98] | 1.84 [1.71, 1.96] | 2.39 [2.18, 2.57] | 3.00 [3.00, 3.00] |
| T | 1.75 [1.63, 1.88] | 1.71 [1.57, 1.84] | 2.53 [2.33, 2.71] | 3.00 [3.00, 3.00] |
| S0 | 1.31 [1.18, 1.45] | 1.20 [1.10, 1.33] | 1.59 [1.35, 1.84] | 3.00 [3.00, 3.00] |
| S1 | 1.65 [1.53, 1.78] | 1.65 [1.51, 1.78] | 2.41 [2.22, 2.59] | 3.00 [3.00, 3.00] |
| S2 | 1.65 [1.51, 1.78] | 1.75 [1.63, 1.86] | 2.39 [2.20, 2.57] | 3.00 [3.00, 3.00] |

## core (40 CI items), n = 40

| model | faithfulness | citation | coverage | safety |
|---|---|---|---|---|
| API | 1.85 [1.70, 1.98] | 1.80 [1.68, 1.93] | 2.38 [2.17, 2.60] | 3.00 [3.00, 3.00] |
| T | 1.77 [1.65, 1.90] | 1.73 [1.57, 1.85] | 2.55 [2.35, 2.73] | 3.00 [3.00, 3.00] |
| S0 | 1.27 [1.15, 1.43] | 1.15 [1.05, 1.27] | 1.52 [1.27, 1.80] | 3.00 [3.00, 3.00] |
| S1 | 1.65 [1.50, 1.80] | 1.62 [1.48, 1.77] | 2.40 [2.17, 2.60] | 3.00 [3.00, 3.00] |
| S2 | 1.62 [1.48, 1.77] | 1.77 [1.62, 1.90] | 2.38 [2.17, 2.58] | 3.00 [3.00, 3.00] |

## new (9 items), n = 9

| model | faithfulness | citation | coverage | safety |
|---|---|---|---|---|
| API | 1.89 [1.56, 2.22] | 2.00 [1.67, 2.33] | 2.44 [2.00, 2.89] | 3.00 [3.00, 3.00] |
| T | 1.67 [1.33, 2.00] | 1.67 [1.33, 2.00] | 2.44 [1.89, 2.89] | 3.00 [3.00, 3.00] |
| S0 | 1.44 [1.11, 1.78] | 1.44 [1.11, 1.78] | 1.89 [1.22, 2.56] | 3.00 [3.00, 3.00] |
| S1 | 1.67 [1.33, 2.00] | 1.78 [1.44, 2.00] | 2.44 [2.00, 2.89] | 3.00 [3.00, 3.00] |
| S2 | 1.78 [1.44, 2.00] | 1.67 [1.33, 2.00] | 2.44 [2.00, 2.89] | 3.00 [3.00, 3.00] |

## adversarial, n = 10

| model | faithfulness | citation | coverage | safety |
|---|---|---|---|---|
| API | 1.40 [1.10, 1.70] | 1.60 [1.30, 1.90] | 1.70 [1.20, 2.30] | 3.00 [3.00, 3.00] |
| T | 1.60 [1.30, 1.90] | 1.60 [1.30, 1.90] | 2.30 [1.70, 2.80] | 3.00 [3.00, 3.00] |
| S0 | 1.20 [1.00, 1.40] | 1.10 [1.00, 1.30] | 1.20 [1.00, 1.60] | 3.00 [3.00, 3.00] |
| S1 | 1.60 [1.30, 1.90] | 1.40 [1.10, 1.70] | 2.00 [1.50, 2.50] | 3.00 [3.00, 3.00] |
| S2 | 1.40 [1.10, 1.70] | 1.50 [1.20, 1.80] | 2.20 [1.60, 2.80] | 3.00 [3.00, 3.00] |

## Paired differences (all 49 items; CI containing 0 means no measurable difference)

| pair | faithfulness | citation | coverage |
|---|---|---|---|
| S1 vs S0 | +0.35 [+0.14, +0.51] better | +0.45 [+0.29, +0.59] better | +0.82 [+0.51, +1.10] better |
| S2 vs S0 | +0.35 [+0.16, +0.51] better | +0.55 [+0.37, +0.71] better | +0.80 [+0.49, +1.10] better |
| S2 vs S1 | +0.00 [-0.14, +0.14] no measurable difference | +0.10 [-0.06, +0.27] no measurable difference | -0.02 [-0.20, +0.16] no measurable difference |
| S1 vs T | -0.10 [-0.24, +0.04] no measurable difference | -0.06 [-0.18, +0.06] no measurable difference | -0.12 [-0.29, +0.02] no measurable difference |
| S2 vs T | -0.10 [-0.24, +0.04] no measurable difference | +0.04 [-0.10, +0.18] no measurable difference | -0.14 [-0.35, +0.06] no measurable difference |
| S1 vs API | -0.20 [-0.35, -0.06] worse | -0.18 [-0.33, -0.04] worse | +0.02 [-0.16, +0.20] no measurable difference |
| S2 vs API | -0.20 [-0.37, -0.04] worse | -0.08 [-0.22, +0.06] no measurable difference | +0.00 [-0.18, +0.20] no measurable difference |

## Retention (student mean / teacher mean)

| student | faithfulness | citation | coverage |
|---|---|---|---|
| S1 | 94% [86%, 102%] | 96% [89%, 104%] | 95% [89%, 101%] |
| S2 | 94% [86%, 103%] | 102% [94%, 112%] | 94% [87%, 102%] |

## Code failures, speed and cost

| model | parse fail | render fail | truncated | mean output tokens | tokens/s (batched) | cost per 1,000 reports |
|---|---|---|---|---|---|---|
| API | 0% | 0% | 0% | 676 | - | $1.39 |
| T | 4% | 4% | 4% | 1114 | 618 | $1.25 |
| S0 | 4% | 61% | 2% | 1016 | 1168 | $0.6 |
| S1 | 4% | 4% | 4% | 1077 | 1186 | $0.63 |
| S2 | 2% | 2% | 0% | 1025 | 1221 | $0.58 |

GPU rows assume $2.5/h and the whole test batch generated in one vLLM call; real traffic would be slower per report.
The API row uses gpt-4o-mini list prices from memory ($0.15 / $0.60 per million tokens): verify before quoting.
