| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 36 | 35 | 0.4 | 0.2564 | 0.5714 | 0.4286 | 0.2857 | 0.6 | 35 | 0.0286 | 0.0 | 0.0857 | 1 | 0 | 34 | 1.0 | 0 |
| omnirag | set:core_large_dev | 20 | 20 | 0.35 | 0.15 | 0.55 | 0.35 | 0.15 | 0.55 | 20 | 0.0 | 0.0 | 0.0 | 0 | 0 | 20 | 1.0 | 0 |
| omnirag | set:finlong_dev | 16 | 15 | 0.4667 | 0.2 | 0.7333 | 0.5333 | 0.2667 | 0.8 | 15 | 0.0667 | 0.0 | 0.2 | 1 | 0 | 14 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
