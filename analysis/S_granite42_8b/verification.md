| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 72 | 61 | 0.8333 | 0.6957 | 0.9493 | 0.8261 | 0.6884 | 0.9348 | 23 | -0.0072 | -0.058 | 0.0507 | 1 | 2 | 58 | 1.0 | 0 |
| omnirag | set:dev | 60 | 49 | 0.8509 | 0.7193 | 0.9561 | 0.8596 | 0.7281 | 0.9649 | 19 | 0.0088 | -0.0526 | 0.0789 | 1 | 1 | 47 | 1.0 | 0 |
| omnirag | set:dev_public | 12 | 12 | 0.75 | 0.25 | 1.0 | 0.6667 | 0.25 | 1.0 | 4 | -0.0833 | -0.25 | 0.0 | 0 | 1 | 11 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
