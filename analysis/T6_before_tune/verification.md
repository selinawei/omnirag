| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 46 | 46 | 0.8043 | 0.6739 | 0.913 | 0.8478 | 0.7391 | 0.9348 | 46 | 0.0435 | -0.0435 | 0.1304 | 3 | 1 | 42 | 0.625 | 0 |
| omnirag | set:dev | 20 | 20 | 0.75 | 0.55 | 0.9 | 0.75 | 0.55 | 0.9 | 20 | 0.0 | -0.15 | 0.15 | 1 | 1 | 18 | 1.0 | 0 |
| omnirag | set:dev_tune | 26 | 26 | 0.8462 | 0.6923 | 0.9615 | 0.9231 | 0.8077 | 1.0 | 26 | 0.0769 | 0.0 | 0.1923 | 2 | 0 | 24 | 0.5 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
