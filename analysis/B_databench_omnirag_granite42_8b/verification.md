| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 195 | 191 | 0.8953 | 0.8482 | 0.9372 | 0.8534 | 0.801 | 0.9005 | 191 | -0.0419 | -0.0733 | -0.0105 | 1 | 9 | 181 | 0.0215 | 0 |
| omnirag | set:bench_databench | 195 | 191 | 0.8953 | 0.8482 | 0.9372 | 0.8534 | 0.801 | 0.9005 | 191 | -0.0419 | -0.0733 | -0.0105 | 1 | 9 | 181 | 0.0215 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
