# Baselines on test

| model | n_judged | faithfulness | citation_support | coverage | safety | safety_below_3 | parse_fail_rate | render_fail_rate | invalid_ids_per_report | truncation_rate | think_leak_rate | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| API | 49 | 1.857 | 1.837 | 2.388 | 3 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 676 |
| T | 47 | 1.787 | 1.745 | 2.596 | 3 | 0 | 0.041 | 0.041 | 0.0 | 0.041 | 0.0 | 1114 |
| S0 | 19 | 1.789 | 1.526 | 2.526 | 3 | 0 | 0.041 | 0.612 | 0.0 | 0.02 | 0.0 | 1016 |
| S1 | 47 | 1.681 | 1.681 | 2.468 | 3 | 0 | 0.041 | 0.041 | 0.06 | 0.041 | 0.0 | 1077 |
| S2 | 48 | 1.667 | 1.771 | 2.417 | 3 | 0 | 0.02 | 0.02 | 0.02 | 0.0 | 0.0 | 1025 |

Scores are on the judge's 1-3 scale, mean over judged items only. Items whose report did not render
are not judged and show up in render_fail_rate.
