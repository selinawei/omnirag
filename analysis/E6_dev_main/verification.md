| system | group | results | n_draft | accuracy_draft | draft_ci_lo | draft_ci_hi | accuracy_final | final_ci_lo | final_ci_hi | n_questions | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | all | 24 | 23 | 0.8261 | 0.6522 | 0.9565 | 0.8696 | 0.7391 | 1.0 | 23 | 0.0435 | 0.0 | 0.1304 | 1 | 0 | 22 | 1.0 | 2 |
| omnirag | set:dev | 20 | 19 | 0.8421 | 0.6842 | 1.0 | 0.8947 | 0.7368 | 1.0 | 19 | 0.0526 | 0.0 | 0.1579 | 1 | 0 | 18 | 1.0 | 1 |
| omnirag | set:dev_public | 4 | 4 | 0.75 | 0.25 | 1.0 | 0.75 | 0.25 | 1.0 | 4 | 0.0 | 0.0 | 0.0 | 0 | 0 | 4 | 1.0 | 1 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
Note: Scored without the judge (--no-judge): accuracy is a lower bound. Answers that need the judge (long text, non-id lists, hedged numbers, conflict answers that do not abstain) count as wrong; judge_needed counts them per row. Claim-support rates are not computed.
