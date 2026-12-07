| system | group | name | text_readable_without_parser | n | n_results | accuracy | acc_ci_lo | acc_ci_hi | accuracy_secondary | judge_unusable_answers | judge_needed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| omnirag | overall | all |  | 40 | 40 | 0.2 | 0.075 | 0.325 | 0.2 | 0 | 1 |
| omnirag | summary | text-readable | True | 20 | 20 | 0.4 | 0.2 | 0.6 | 0.4 | 0 | 1 |
| omnirag | summary | container/binary | False | 20 | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| omnirag | format | eml | True | 5 | 5 | 0.2 | 0.0 | 0.6 | 0.2 | 0 | 1 |
| omnirag | format | epub | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| omnirag | format | gpx | True | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| omnirag | format | health | True | 5 | 5 | 0.6 | 0.2 | 1.0 | 0.6 | 0 | 0 |
| omnirag | format | ipynb | True | 5 | 5 | 0.8 | 0.4 | 1.0 | 0.8 | 0 | 0 |
| omnirag | format | parquet | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| omnirag | format | pptx | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| omnirag | format | slack | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| omnirag | difficulty | easy |  | 20 | 20 | 0.25 | 0.1 | 0.45 | 0.25 | 0 | 1 |
| omnirag | difficulty | hard |  | 20 | 20 | 0.15 | 0.0 | 0.3 | 0.15 | 0 | 0 |

Note: Accuracy: mean over questions of the per-question mean over repeats; CI: percentile bootstrap over questions (resamples and seed in eval/scoring.yaml). n = questions; judge failures are excluded and counted (judge_unusable_*).
Note: Scored without the judge (--no-judge): accuracy is a lower bound. Answers that need the judge (long text, non-id lists, hedged numbers, conflict answers that do not abstain) count as wrong; judge_needed counts them per row. Claim-support rates are not computed.
