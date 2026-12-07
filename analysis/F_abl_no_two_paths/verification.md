| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 180 | 136 | 0.3601 | 0.247 | 0.4821 | 0.3542 | 0.244 | 0.4762 | 56 | -0.006 | -0.0179 | 0.0 | 0 | 1 | 135 | 1.0 | 0 |
| omnirag | set:core_easy | 90 | 66 | 0.3512 | 0.1905 | 0.5298 | 0.3512 | 0.1905 | 0.5298 | 28 | 0.0 | 0.0 | 0.0 | 0 | 0 | 66 | 1.0 | 0 |
| omnirag | set:core_hard | 90 | 70 | 0.369 | 0.2143 | 0.5238 | 0.3571 | 0.2024 | 0.5119 | 28 | -0.0119 | -0.0357 | 0.0 | 0 | 1 | 69 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
