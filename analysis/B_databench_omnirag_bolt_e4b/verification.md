| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 195 | 195 | 0.7692 | 0.7077 | 0.8256 | 0.7179 | 0.6513 | 0.7795 | 195 | -0.0513 | -0.0872 | -0.0205 | 0 | 10 | 185 | 0.002 | 0 |
| omnirag | set:bench_databench | 195 | 195 | 0.7692 | 0.7077 | 0.8256 | 0.7179 | 0.6513 | 0.7795 | 195 | -0.0513 | -0.0872 | -0.0205 | 0 | 10 | 185 | 0.002 | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
