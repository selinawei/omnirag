| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 150 | 146 | 0.8904 | 0.8356 | 0.9384 | 0.863 | 0.8082 | 0.9178 | 146 | -0.0274 | -0.0548 | -0.0068 | 0 | 4 | 142 | 0.125 | 0 |
| omnirag | set:bench_oolong | 150 | 146 | 0.8904 | 0.8356 | 0.9384 | 0.863 | 0.8082 | 0.9178 | 146 | -0.0274 | -0.0548 | -0.0068 | 0 | 4 | 142 | 0.125 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
