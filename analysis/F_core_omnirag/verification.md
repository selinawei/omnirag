| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 300 | 289 | 0.8044 | 0.7381 | 0.8656 | 0.7908 | 0.7228 | 0.8554 | 98 | -0.0136 | -0.0442 | 0.0136 | 3 | 7 | 279 | 0.3438 | 0 |
| omnirag | set:core_easy | 90 | 87 | 0.8278 | 0.7111 | 0.9333 | 0.8167 | 0.6889 | 0.9278 | 30 | -0.0111 | -0.0333 | 0.0 | 0 | 1 | 86 | 1.0 | 0 |
| omnirag | set:core_hard | 90 | 89 | 0.7444 | 0.6111 | 0.8667 | 0.7778 | 0.6556 | 0.8889 | 30 | 0.0333 | 0.0 | 0.0778 | 3 | 0 | 86 | 0.25 | 0 |
| omnirag | set:core_public | 120 | 113 | 0.8333 | 0.7281 | 0.9211 | 0.7807 | 0.6579 | 0.886 | 38 | -0.0526 | -0.1228 | 0.0 | 0 | 6 | 107 | 0.0312 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
Note: 1 answer(s) assert non-existence in their lead ("does not exist", "do not exist", "doesn't exist", "no such", "not found in") but did not abstain (abstained = false): omnirag:core_easy-19. Scored by the system's abstention flag as given; column absence_unflagged.
