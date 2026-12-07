| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 300 | 295 | 0.9057 | 0.8552 | 0.9495 | 0.9091 | 0.8619 | 0.9529 | 99 | 0.0034 | -0.0101 | 0.0168 | 3 | 2 | 290 | 1.0 | 0 |
| omnirag | set:core_easy | 90 | 85 | 0.9195 | 0.8276 | 1.0 | 0.908 | 0.8046 | 0.9885 | 29 | -0.0115 | -0.0345 | 0.0 | 0 | 1 | 84 | 1.0 | 0 |
| omnirag | set:core_hard | 90 | 90 | 0.8889 | 0.8111 | 0.9556 | 0.9111 | 0.8333 | 0.9778 | 30 | 0.0222 | -0.0222 | 0.0667 | 3 | 1 | 86 | 0.625 | 0 |
| omnirag | set:core_public | 120 | 120 | 0.9083 | 0.825 | 0.975 | 0.9083 | 0.825 | 0.975 | 40 | 0.0 | 0.0 | 0.0 | 0 | 0 | 120 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
