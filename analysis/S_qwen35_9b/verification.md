| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 72 | 69 | 0.6806 | 0.5347 | 0.8194 | 0.6736 | 0.5278 | 0.8125 | 24 | -0.0069 | -0.0625 | 0.0417 | 1 | 1 | 67 | 1.0 | 0 |
| omnirag | set:dev | 60 | 57 | 0.6833 | 0.525 | 0.8333 | 0.675 | 0.525 | 0.8167 | 20 | -0.0083 | -0.075 | 0.05 | 1 | 1 | 55 | 1.0 | 0 |
| omnirag | set:dev_public | 12 | 12 | 0.6667 | 0.25 | 1.0 | 0.6667 | 0.25 | 1.0 | 4 | 0.0 | 0.0 | 0.0 | 0 | 0 | 12 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
