| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 300 | 295 | 0.8867 | 0.8333 | 0.9333 | 0.88 | 0.8267 | 0.93 | 100 | -0.0067 | -0.0267 | 0.01 | 2 | 4 | 289 | 0.6875 | 0 |
| omnirag | set:core_easy | 90 | 88 | 0.8556 | 0.7222 | 0.9556 | 0.8444 | 0.7111 | 0.9556 | 30 | -0.0111 | -0.0333 | 0.0 | 0 | 1 | 87 | 1.0 | 0 |
| omnirag | set:core_hard | 90 | 87 | 0.8444 | 0.7444 | 0.9333 | 0.8333 | 0.7333 | 0.9222 | 30 | -0.0111 | -0.0778 | 0.0444 | 2 | 3 | 82 | 1.0 | 0 |
| omnirag | set:core_public | 120 | 120 | 0.9417 | 0.875 | 0.9917 | 0.9417 | 0.875 | 0.9917 | 40 | 0.0 | 0.0 | 0.0 | 0 | 0 | 120 | 1.0 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
