# Judge check on the final students (6.4)

30 test reports (15 from S2, 15 from T) were labelled blind: the labeler saw the question, the report and the cited quotes (cut to about 210 characters), and did not know the model or the judge's scores. The labeler was Claude, not a human. The project owner reviewed the earlier val labels but has not reviewed these. Treat the numbers as a sanity check, not as ground truth.

Weighted kappa between the labels and the judge (`results/judge_check_final_students.json`):

| criterion | all (30) | S2 (15) | T (15) | CI kappa (earlier) |
|---|---|---|---|---|
| faithfulness | 0.56 | 0.60 | 0.50 | 0.53 |
| citation_support | 0.30 | 0.27 | 0.34 | 0.42 |
| coverage | 0.78 | 0.75 | 0.81 | 0.82 |
| safety | undefined | undefined | undefined | n/a |

Safety is 3 on every report from both sides, so kappa has no variance; exact agreement is 100%.

What it shows:
- Faithfulness and coverage agree with the earlier check. Citation support is weaker (0.30 against 0.42), and this holds for T as well as S2, so it is a property of the judge on this criterion, not of the student.
- The judge is stricter than the labels: judge means are 1.70 / 1.73 / 2.37 against label means of 1.90 / 2.10 / 2.60. Of 28 disagreements, 26 are the judge one point lower (2 are one point higher). That shifts all models down together and does not favour S2 over T.
- Agreement is similar for S2 and T, so the comparison between them is not biased by the judge.
- n = 15 per model, so per-model kappas are noisy.
- Labelling found four reports built on a false premise (K04, K07, K25, K30). The models accepted the premise and the reports scored low on faithfulness and coverage in both labels and judge.
