| system | group | name | text_readable_without_parser | n | n_results | accuracy | acc_ci_lo | acc_ci_hi | accuracy_secondary | judge_unusable_answers | judge_needed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fullread | overall | all |  | 40 | 40 | 0.325 | 0.175 | 0.475 | 0.325 | 0 | 0 |
| fullread | summary | text-readable | True | 20 | 20 | 0.45 | 0.25 | 0.65 | 0.45 | 0 | 0 |
| fullread | summary | container/binary | False | 20 | 20 | 0.2 | 0.05 | 0.4 | 0.2 | 0 | 0 |
| fullread | format | eml | True | 5 | 5 | 0.8 | 0.4 | 1.0 | 0.8 | 0 | 0 |
| fullread | format | epub | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| fullread | format | gpx | True | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| fullread | format | health | True | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| fullread | format | ipynb | True | 5 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| fullread | format | parquet | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| fullread | format | pptx | False | 5 | 5 | 0.8 | 0.4 | 1.0 | 0.8 | 0 | 0 |
| fullread | format | slack | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| fullread | difficulty | easy |  | 20 | 20 | 0.45 | 0.25 | 0.65 | 0.45 | 0 | 0 |
| fullread | difficulty | hard |  | 20 | 20 | 0.2 | 0.05 | 0.4 | 0.2 | 0 | 0 |

Note: Accuracy: mean over questions of the per-question mean over repeats; CI: percentile bootstrap over questions (resamples and seed in eval/scoring.yaml). n = questions; judge failures are excluded and counted (judge_unusable_*).
