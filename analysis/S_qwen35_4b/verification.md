| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 72 | 62 | 0.625 | 0.4722 | 0.7778 | 0.6528 | 0.5 | 0.7986 | 24 | 0.0278 | 0.0 | 0.0694 | 2 | 0 | 60 | 0.5 | 0 |
| omnirag | set:dev | 60 | 51 | 0.65 | 0.475 | 0.8167 | 0.6667 | 0.4917 | 0.825 | 20 | 0.0167 | 0.0 | 0.05 | 1 | 0 | 50 | 1.0 | 0 |
| omnirag | set:dev_public | 12 | 11 | 0.5 | 0.1667 | 0.8333 | 0.5833 | 0.1667 | 0.9167 | 4 | 0.0833 | 0.0 | 0.25 | 1 | 0 | 10 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
