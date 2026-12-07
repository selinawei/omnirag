# Public datasets: sources, licenses, use

The repository commits only question and gold text derived from these datasets (`eval/data/questions/*_public.jsonl`,
`eval/gold/*_public.jsonl`), each record citing its source id. It does not redistribute their documents: the 10-K
PDFs, TAT-QA contexts, BIRD databases and ChartQA chart images are downloaded from the sources below and rebuilt
locally by `python -m eval.public build` into the gitignored `data/corpora/public_<dataset>/` (cache in
`data/cache/public/`). Use is non-commercial course research (evaluation only); nothing here is used for training.
The committed question/gold records stay under each dataset's license (attribution below; share-alike and copyleft
terms apply to those records as derived data).

| dataset | source (pinned) | license | what we use | attribution |
| --- | --- | --- | --- | --- |
| FinanceBench (open sample, 150 questions) | questions: Hugging Face `PatronusAI/financebench` @ `e04404e3`, `financebench_merged.jsonl`; PDFs: GitHub `patronus-ai/financebench` @ `cc39aeb4`, `pdfs/` | CC BY-NC 4.0 (dataset card; the GitHub repository states no license, we follow the non-commercial card) | 10 questions + their 10-K PDFs (local rebuild only), 1 perturbed question | Islam et al., "FinanceBench: A New Benchmark for Financial Question Answering", arXiv:2311.11944, 2023 (Patronus AI) |
| TAT-QA | GitHub `NExTplusplus/TAT-QA` @ `870accc4`, `dataset_raw/tatqa_dataset_test_gold.json`, `tatqa_dataset_dev.json` | CC BY 4.0 (dataset, per the README; the repository code is MIT) | 10 questions; their tables rendered to XLSX and paragraphs to DOCX (local rebuild only), 1 perturbed question | Zhu et al., "TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance", ACL 2021 |
| BIRD (dev) | questions and SQL: Hugging Face `birdsql/bird_sql_dev_20251106` @ `3c11fb19`; databases: `https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip` (2024-06-27 release, Content-MD5 checked) | CC BY-SA 4.0 | 10 questions with their executed SQL results (the gold SQL is kept on the gold side for re-execution by `check`; the evidence hints are never shown to systems), 4 SQLite databases (local rebuild only), 1 perturbed question | Li et al., "Can LLM Already Serve as a Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs", NeurIPS 2023 |
| ChartQA | Hugging Face `ahmed-masry/ChartQA` @ `af8b6f5c`, `data/test-*.parquet`, `data/val-*.parquet` (GitHub `vis-nlp/ChartQA`) | GPL-3.0 | 10 human-written questions and labels, 10 chart PNGs (local rebuild only), 1 perturbed question | Masry et al., "ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning", Findings of ACL 2022 |

Notes:

- FinanceBench: non-commercial license; the PDFs are public SEC filings hosted in the FinanceBench repository and are
  not copied into this repository.
- BIRD: CC BY-SA 4.0 requires that adapted material be shared under the same license; the BIRD-derived records in
  the JSONL files (question text, executed answers) are therefore CC BY-SA 4.0.
- ChartQA: GPL-3.0 is a software license applied to the dataset; we use the data for evaluation, redistribute only
  question/label text (which remains GPL-3.0) and never the chart images, which come from Statista, Pew Research, Our
  World in Data and OECD pages and are fetched from the dataset at build time.
- No code from the datasets' repositories is used; the converters in `eval/public/` are our own.
