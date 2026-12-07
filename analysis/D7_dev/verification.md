| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 244 | 242 | 0.8306 | 0.781 | 0.876 | 0.8223 | 0.7727 | 0.8678 | 242 | -0.0083 | -0.0207 | 0.0 | 0 | 2 | 240 | 0.5 | 0 |
| omnirag | set:bench_databench_dev | 72 | 72 | 0.9306 | 0.875 | 0.9861 | 0.9167 | 0.8472 | 0.9722 | 72 | -0.0139 | -0.0417 | 0.0 | 0 | 1 | 71 | 1.0 | 0 |
| omnirag | set:bench_oolong_dev | 75 | 75 | 0.9867 | 0.96 | 1.0 | 0.9867 | 0.96 | 1.0 | 75 | 0.0 | 0.0 | 0.0 | 0 | 0 | 75 | 1.0 | 0 |
| omnirag | set:chartqa_dev | 15 | 15 | 0.6 | 0.3333 | 0.8667 | 0.6 | 0.3333 | 0.8667 | 15 | 0.0 | 0.0 | 0.0 | 0 | 0 | 15 | 1.0 | 0 |
| omnirag | set:core_large_dev | 20 | 20 | 0.3 | 0.1 | 0.5 | 0.3 | 0.1 | 0.5 | 20 | 0.0 | 0.0 | 0.0 | 0 | 0 | 20 | 1.0 | 0 |
| omnirag | set:dev_tune | 26 | 26 | 0.9615 | 0.8846 | 1.0 | 0.9231 | 0.8077 | 1.0 | 26 | -0.0385 | -0.1154 | 0.0 | 0 | 1 | 25 | 1.0 | 0 |
| omnirag | set:finlong_dev | 16 | 15 | 0.6 | 0.3333 | 0.8667 | 0.6 | 0.3333 | 0.8667 | 15 | 0.0 | 0.0 | 0.0 | 0 | 0 | 15 | 1.0 | 0 |
| omnirag | set:tatqa_dev | 20 | 19 | 0.5789 | 0.3684 | 0.7895 | 0.5789 | 0.3684 | 0.7895 | 19 | 0.0 | 0.0 | 0.0 | 0 | 0 | 19 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
