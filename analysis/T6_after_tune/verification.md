| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 46 | 45 | 0.8667 | 0.7556 | 0.9556 | 0.8889 | 0.8 | 0.9778 | 45 | 0.0222 | -0.0444 | 0.1111 | 2 | 1 | 42 | 1.0 | 0 |
| omnirag | set:dev | 20 | 20 | 0.85 | 0.7 | 1.0 | 0.9 | 0.75 | 1.0 | 20 | 0.05 | 0.0 | 0.15 | 1 | 0 | 19 | 1.0 | 0 |
| omnirag | set:dev_tune | 26 | 25 | 0.88 | 0.72 | 1.0 | 0.88 | 0.72 | 1.0 | 25 | 0.0 | -0.12 | 0.12 | 1 | 1 | 23 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
