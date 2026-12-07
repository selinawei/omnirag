| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 180 | 180 | 0.2611 | 0.1556 | 0.3722 | 0.2722 | 0.1667 | 0.3833 | 60 | 0.0111 | 0.0 | 0.0278 | 2 | 0 | 178 | 0.5 | 0 |
| omnirag | set:core_easy | 90 | 90 | 0.3222 | 0.1667 | 0.4889 | 0.3222 | 0.1667 | 0.4889 | 30 | 0.0 | 0.0 | 0.0 | 0 | 0 | 90 | 1.0 | 0 |
| omnirag | set:core_hard | 90 | 90 | 0.2 | 0.0778 | 0.3444 | 0.2222 | 0.1 | 0.3667 | 30 | 0.0222 | 0.0 | 0.0556 | 2 | 0 | 88 | 0.5 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
