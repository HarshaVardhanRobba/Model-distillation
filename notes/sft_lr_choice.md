# 4.4 SFT learning-rate comparison (val, greedy, one output per item)

Two full runs on the 68 teacher examples, 2 epochs, gradient accumulation 4, `max_length` 12048. Each took about 2 minutes of training.
Mean train loss 0.20 at lr 1e-5.

| | render fail | truncated | invalid ids / report | faithfulness | citation | coverage | safety |
|---|---|---|---|---|---|---|---|
| S0 (untrained) | 60% | 0% | 0.03 | 1.50 | 1.42 | 2.25 | 3.0 |
| SFT lr 1e-5 | 13% | 10% | 0.03 | 1.73 | 1.62 | 2.50 | 3.0 |
| SFT lr 2e-5 | 10% | 3% | 0.00 | 1.74 | 1.67 | 2.56 | 3.0 |
| T (teacher) | 3% | 3% | 0.00 | 1.76 | 1.83 | 2.72 | 3.0 |

**S1 = lr 2e-5** (`harsha-2025/qwen3-1.7b-writer-sft-lr2e5`): lower render and truncation failure, no invalid ids, and the higher
score on every criterion. The gap between the two LRs is small (n = 30, 26 vs 27 judged), so this is a weak preference, not a
clear win. The large effect is SFT against S0: render failures fall from 60% to 10%, and faithfulness and coverage reach about
the teacher's level. Citation support is still below the teacher (1.67 vs 1.83).
