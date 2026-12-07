| system | group | results | n_draft | accuracy_draft | accuracy_final | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25rag | all | 20 | 0 |  |  |  |  |  | 0 | 0 | 0 |  | 0 |
| bm25rag | set:dev | 20 | 0 |  |  |  |  |  | 0 | 0 | 0 |  | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
Note: Scored without the judge (--no-judge): accuracy is a lower bound. Answers that need the judge (long text, non-id lists, hedged numbers, conflict answers that do not abstain) count as wrong; judge_needed counts them per row. Claim-support rates are not computed.
