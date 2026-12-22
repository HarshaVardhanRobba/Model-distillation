# Baselines on test

| model | n_judged | faithfulness | citation_support | coverage | safety | safety_below_3 | parse_fail_rate | render_fail_rate | invalid_ids_per_report | truncation_rate | think_leak_rate | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| API | 0 | - | - | - | - | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 676 |
| T | 0 | - | - | - | - | 0 | 0.041 | 0.041 | 0.0 | 0.041 | 0.0 | 1114 |
| S0 | 0 | - | - | - | - | 0 | 0.041 | 0.612 | 0.0 | 0.02 | 0.0 | 1016 |

Scores are on the judge's 1-3 scale, mean over judged items only. Items whose report did not render
are not judged and show up in render_fail_rate.
