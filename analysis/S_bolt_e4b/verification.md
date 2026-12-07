| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 72 | 72 | 0.3611 | 0.1806 | 0.5417 | 0.375 | 0.1944 | 0.5556 | 24 | 0.0139 | 0.0 | 0.0417 | 1 | 0 | 71 | 1.0 | 0 |
| omnirag | set:dev | 60 | 60 | 0.35 | 0.1667 | 0.55 | 0.3667 | 0.1833 | 0.5667 | 20 | 0.0167 | 0.0 | 0.05 | 1 | 0 | 59 | 1.0 | 0 |
| omnirag | set:dev_public | 12 | 12 | 0.4167 | 0.0 | 0.8333 | 0.4167 | 0.0 | 0.8333 | 4 | 0.0 | 0.0 | 0.0 | 0 | 0 | 12 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
