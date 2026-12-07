| system | group | name | text_readable_without_parser | n | n_results | accuracy | acc_ci_lo | acc_ci_hi | accuracy_secondary | judge_unusable_answers | judge_needed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | dev_formats | all |  | 8 | 8 | 0.375 | 0.125 | 0.75 | 0.375 | 0 | 3 |
| omnirag | dev_formats | bib | True | 2 | 2 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 2 |
| omnirag | dev_formats | ics | True | 2 | 2 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| omnirag | dev_formats | srt | True | 2 | 2 | 0.5 | 0.0 | 1.0 | 0.5 | 0 | 1 |
| omnirag | dev_formats | vcf | True | 2 | 2 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 |

Note: Accuracy: mean over questions of the per-question mean over repeats; CI: percentile bootstrap over questions (resamples and seed in eval/scoring.yaml). n = questions; judge failures are excluded and counted (judge_unusable_*).
Note: Scored without the judge (--no-judge): accuracy is a lower bound. Answers that need the judge (long text, non-id lists, hedged numbers, conflict answers that do not abstain) count as wrong; judge_needed counts them per row. Claim-support rates are not computed.
