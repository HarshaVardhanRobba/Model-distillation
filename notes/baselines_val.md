# Baselines on val

| model | n_judged | faithfulness | citation_support | coverage | safety | safety_below_3 | parse_fail_rate | render_fail_rate | invalid_ids_per_report | truncation_rate | think_leak_rate | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| API | 30 | 1.8 | 1.933 | 2.533 | 3 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 698 |
| T | 29 | 1.759 | 1.828 | 2.724 | 3 | 0 | 0.033 | 0.033 | 0.0 | 0.033 | 0.0 | 1245 |
| S0 | 12 | 1.5 | 1.417 | 2.25 | 3 | 0 | 0.033 | 0.6 | 0.03 | 0.0 | 0.0 | 915 |
| S1_lr1e5 | 26 | 1.731 | 1.615 | 2.5 | 3 | 0 | 0.1 | 0.133 | 0.03 | 0.1 | 0.0 | 1176 |
| S1_lr2e5 | 27 | 1.741 | 1.667 | 2.556 | 3 | 0 | 0.067 | 0.1 | 0.0 | 0.033 | 0.0 | 1125 |
| opd-lr1e6 | 15 | 1.467 | 1.533 | 2.4 | 3 | 0 | 0.067 | 0.5 | 0.03 | 0.067 | 0.0 | 1296 |
| opd-lr5e6 | 28 | 1.679 | 1.5 | 2.464 | 3 | 0 | 0.067 | 0.067 | 0.0 | 0.067 | 0.0 | 1196 |
| opd-lr2e5 | 29 | 1.759 | 1.759 | 2.414 | 3 | 0 | 0.033 | 0.033 | 0.07 | 0.0 | 0.0 | 997 |

Scores are on the judge's 1-3 scale, mean over judged items only. Items whose report did not render
are not judged and show up in render_fail_rate.
