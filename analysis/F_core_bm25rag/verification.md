| system | group | results | n_draft | accuracy_draft | accuracy_final | diff_final_minus_draft | ci_lo | ci_hi | wrong_to_right | right_to_wrong | same | mcnemar_p | draft_needs_judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25rag | all | 300 | 0 |  |  |  |  |  | 0 | 0 | 0 |  | 0 |
| bm25rag | set:core_easy | 90 | 0 |  |  |  |  |  | 0 | 0 | 0 |  | 0 |
| bm25rag | set:core_hard | 90 | 0 |  |  |  |  |  | 0 | 0 | 0 |  | 0 |
| bm25rag | set:core_public | 120 | 0 |  |  |  |  |  | 0 | 0 | 0 |  | 0 |

Note: Draft vs final: the answer before verification and after it, scored by the same scorer, settings and judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft was saved (older runs). The draft text is read from the question's trace.
