"""Public-dataset questions of the core set (FinanceBench, TAT-QA, BIRD, ChartQA: 10 each) and 4 dev questions.

`python -m eval.public build` downloads the sources into `data/cache/public/`, converts the selected documents into
`data/corpora/public_<dataset>/files/` and writes `eval/data/questions/{core_public,dev_public}.jsonl` and
`eval/gold/{core_public,dev_public}.jsonl`; `python -m eval.public check` validates them. See README.md and
LICENSES.md in this directory.
"""
