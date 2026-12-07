| system | group | name | text_readable_without_parser | n | n_results | accuracy | acc_ci_lo | acc_ci_hi | accuracy_secondary | judge_unusable_answers | judge_needed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ragflow | overall | all |  | 40 | 40 | 0.25 | 0.125 | 0.4 | 0.25 | 0 | 0 |
| ragflow | summary | text-readable | True | 20 | 20 | 0.2 | 0.05 | 0.4 | 0.2 | 0 | 0 |
| ragflow | summary | container/binary | False | 20 | 20 | 0.3 | 0.1 | 0.5 | 0.3 | 0 | 0 |
| ragflow | format | eml | True | 5 | 5 | 0.8 | 0.4 | 1.0 | 0.8 | 0 | 0 |
| ragflow | format | epub | False | 5 | 5 | 0.8 | 0.4 | 1.0 | 0.8 | 0 | 0 |
| ragflow | format | gpx | True | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| ragflow | format | health | True | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| ragflow | format | ipynb | True | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| ragflow | format | parquet | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| ragflow | format | pptx | False | 5 | 5 | 0.4 | 0.0 | 0.8 | 0.4 | 0 | 0 |
| ragflow | format | slack | False | 5 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| ragflow | difficulty | easy |  | 20 | 20 | 0.35 | 0.15 | 0.55 | 0.35 | 0 | 0 |
| ragflow | difficulty | hard |  | 20 | 20 | 0.15 | 0.0 | 0.3 | 0.15 | 0 | 0 |

Note: Accuracy: mean over questions of the per-question mean over repeats; CI: percentile bootstrap over questions (resamples and seed in eval/scoring.yaml). n = questions; judge failures are excluded and counted (judge_unusable_*).
Note: ragflow: no RAGFlow ingestion counts in the run manifest.
