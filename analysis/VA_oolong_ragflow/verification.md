| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag_verify | all | 75 | 75 | 0.2 | 0.12 | 0.2933 | 0.4933 | 0.3867 | 0.6 | 75 | 0.2933 | 0.1997 | 0.4 | 22 | 0 | 53 | 0.0 | 0 |
| omnirag_verify | set:bench_oolong_heldout | 75 | 75 | 0.2 | 0.12 | 0.2933 | 0.4933 | 0.3867 | 0.6 | 75 | 0.2933 | 0.1997 | 0.4 | 22 | 0 | 53 | 0.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
