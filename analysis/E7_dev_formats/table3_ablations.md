(no rows)

Note: Accuracy: mean over questions of the per-question mean over repeats; CI: percentile bootstrap over questions (resamples and seed in eval/scoring.yaml). n = questions; judge failures are excluded and counted (judge_unusable_*).
Note: false_support_*, grounded_unsupported, citation_coverage: ratio of claim counts summed over repeats; CI: cluster bootstrap by question id (claims and repeats of a question are one cluster). Full-read is the reference: no citations, so these are N/A.
Note: Paired comparison: accuracy difference with a paired bootstrap over questions (per-question mean over repeats); McNemar exact test on per-repeat pairs (same qid and rep) pooled over questions (repeats of one question are not independent, so p is optimistic when repeats > 1).
Note: Scored without the judge (--no-judge): accuracy is a lower bound. Answers that need the judge (long text, non-id lists, hedged numbers, conflict answers that do not abstain) count as wrong; judge_needed counts them per row. Claim-support rates are not computed.
