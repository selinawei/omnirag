| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 180 | 138 | 0.4195 | 0.2989 | 0.5431 | 0.4195 | 0.2989 | 0.5431 | 58 | 0.0 | 0.0 | 0.0 | 0 | 0 | 138 | 1.0 | 0 |
| omnirag | set:core_easy | 90 | 70 | 0.3966 | 0.2241 | 0.569 | 0.3966 | 0.2241 | 0.569 | 29 | 0.0 | 0.0 | 0.0 | 0 | 0 | 70 | 1.0 | 0 |
| omnirag | set:core_hard | 90 | 68 | 0.4425 | 0.2759 | 0.6207 | 0.4425 | 0.2759 | 0.6207 | 29 | 0.0 | 0.0 | 0.0 | 0 | 0 | 68 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
