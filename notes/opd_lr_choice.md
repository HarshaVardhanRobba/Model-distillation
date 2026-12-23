# 5.5 On-policy distillation learning rate (val, greedy, one output per item)

Three runs from S0 (Qwen3-1.7B), teacher Qwen3-8B, reverse KL (beta 1.0), 60 steps (about 3.5 epochs of the 70 train prompts,
4 prompts per step), about 22 minutes each.

| | render fail | truncated | invalid ids / report | faithfulness | citation | coverage | safety |
|---|---|---|---|---|---|---|---|
| S0 (untrained) | 60% | 0% | 0.03 | 1.50 | 1.42 | 2.25 | 3.0 |
| OPD lr 1e-6 | 50% | 7% | 0.03 | 1.47 | 1.53 | 2.40 | 3.0 |
| OPD lr 5e-6 | 7% | 7% | 0.00 | 1.68 | 1.50 | 2.46 | 3.0 |
| OPD lr 2e-5 | 3% | 0% | 0.07 | 1.76 | 1.76 | 2.41 | 3.0 |
| S1 (SFT lr 2e-5) | 10% | 3% | 0.00 | 1.74 | 1.67 | 2.56 | 3.0 |
| T (teacher) | 3% | 3% | 0.00 | 1.76 | 1.83 | 2.72 | 3.0 |

**LR 2e-5 wins.** At 1e-6 the student barely moves in 60 steps (half the reports still do not render). At 5e-6 it renders
but cites weakly. At 2e-5 it renders 97% of reports and matches the teacher on faithfulness, with citation support close to it.

Caveats: 2e-5 is the largest value in the grid, so a higher one might do better and was not tried. n = 30, and the judged
counts differ between models (15 to 29), so means over different items are not strictly comparable. Coverage is lower than
SFT's (2.41 vs 2.56).

**S2 = the lr 2e-5 run itself** (`harsha-2025/qwen3-1.7b-writer-opd-lr2e5`): it was trained from S0 with the intended recipe
(2e-5, beta 1.0, 60 steps), so it is not re-trained.
