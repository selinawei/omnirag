| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 10 | 9 | 0.4444 | 0.1111 | 0.7778 | 0.4444 | 0.1111 | 0.7778 | 9 | 0.0 | -0.3333 | 0.3333 | 1 | 1 | 7 | 1.0 | 0 |
| omnirag | set:officeqa_dev | 10 | 9 | 0.4444 | 0.1111 | 0.7778 | 0.4444 | 0.1111 | 0.7778 | 9 | 0.0 | -0.3333 | 0.3333 | 1 | 1 | 7 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
