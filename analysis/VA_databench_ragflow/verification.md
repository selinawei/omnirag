| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag_verify | all | 91 | 91 | 0.3077 | 0.2198 | 0.3956 | 0.6593 | 0.5604 | 0.7582 | 91 | 0.3516 | 0.2527 | 0.4615 | 33 | 1 | 57 | 0.0 | 0 |
| omnirag_verify | set:bench_databench_heldout | 91 | 91 | 0.3077 | 0.2198 | 0.3956 | 0.6593 | 0.5604 | 0.7582 | 91 | 0.3516 | 0.2527 | 0.4615 | 33 | 1 | 57 | 0.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
