# 2.5 Judge check on small-model reports (val, 30 reports: 12 S0, 18 T)

Labeler: Claude, blind to model and to judge scores, using rubric_reports_v2.md. NOT a human label set, so the
kappas are not comparable one-to-one with the CI kappas (0.53 / 0.42 / 0.82), which compare the judge with the
project owner. Redo with the owner's labels (data/labeling/label_viewer.html) before quoting these in the README.

Weighted kappa, judge vs labeler (all 30): faithfulness 0.62, citation support 0.37, coverage 0.94, safety undefined (all 3).
S0 only (n=12): faithfulness 0.50, citation support 0.08, coverage 0.85.
Judge is stricter on citation support (mean 1.67 vs 2.03); 13 of 15 citation disagreements are the judge scoring lower.
No disagreement larger than one point.
