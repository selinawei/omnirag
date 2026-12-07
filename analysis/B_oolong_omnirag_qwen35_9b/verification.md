| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 150 | 148 | 0.9595 | 0.9257 | 0.9865 | 0.9459 | 0.9054 | 0.9797 | 148 | -0.0135 | -0.0405 | 0.0135 | 1 | 3 | 144 | 0.625 | 0 |
| omnirag | set:bench_oolong | 150 | 148 | 0.9595 | 0.9257 | 0.9865 | 0.9459 | 0.9054 | 0.9797 | 148 | -0.0135 | -0.0405 | 0.0135 | 1 | 3 | 144 | 0.625 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
