| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 244 | 242 | 0.876 | 0.8347 | 0.9174 | 0.8719 | 0.8306 | 0.9132 | 242 | -0.0041 | -0.0166 | 0.0083 | 1 | 2 | 239 | 1.0 | 0 |
| omnirag | set:bench_databench_dev | 72 | 72 | 0.9167 | 0.8472 | 0.9722 | 0.9167 | 0.8472 | 0.9722 | 72 | 0.0 | 0.0 | 0.0 | 0 | 0 | 72 | 1.0 | 0 |
| omnirag | set:bench_oolong_dev | 75 | 75 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 75 | 0.0 | 0.0 | 0.0 | 0 | 0 | 75 | 1.0 | 0 |
| omnirag | set:chartqa_dev | 15 | 15 | 0.7333 | 0.4667 | 0.9333 | 0.6667 | 0.4 | 0.8667 | 15 | -0.0667 | -0.2 | 0.0 | 0 | 1 | 14 | 1.0 | 0 |
| omnirag | set:core_large_dev | 20 | 19 | 0.4211 | 0.2105 | 0.6316 | 0.4211 | 0.2105 | 0.6316 | 19 | 0.0 | 0.0 | 0.0 | 0 | 0 | 19 | 1.0 | 0 |
| omnirag | set:dev_tune | 26 | 26 | 0.9615 | 0.8846 | 1.0 | 1.0 | 1.0 | 1.0 | 26 | 0.0385 | 0.0 | 0.1154 | 1 | 0 | 25 | 1.0 | 0 |
| omnirag | set:finlong_dev | 16 | 16 | 0.5 | 0.25 | 0.75 | 0.5 | 0.25 | 0.75 | 16 | 0.0 | 0.0 | 0.0 | 0 | 0 | 16 | 1.0 | 0 |
| omnirag | set:tatqa_dev | 20 | 19 | 1.0 | 1.0 | 1.0 | 0.9474 | 0.8421 | 1.0 | 19 | -0.0526 | -0.1579 | 0.0 | 0 | 1 | 18 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
