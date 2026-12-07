# Public-dataset questions (core 40 + dev 4)

40 of the 100 core questions come from four public datasets, 10 each: FinanceBench, TAT-QA, BIRD and ChartQA
(SYSTEM_DESIGN §5). Each dataset contributes 9 answerable questions and 1 unanswerable one, so with the 16
unanswerable questions of the generated sets the core set has 80 answerable and 20 unanswerable questions. Four more
questions, one per dataset, form `dev_public`; they are used only to tune parsing, chunking and chart handling.

```
python -m eval.public build [--datasets financebench tatqa bird chartqa] [--out data/corpora] [--cache data/cache/public]
python -m eval.public check [--out data/corpora]
```

`build` downloads the pinned sources into `data/cache/public/<dataset>/` (only on a cold cache; about 0.9 GB, most
of it BIRD's `dev.zip` and its inner database archive), selects the questions, converts the documents into `data/corpora/public_<dataset>/files/`
with a `MANIFEST.json` (sha256 per file), and writes `eval/data/questions/{core_public,dev_public}.jsonl` and
`eval/gold/{core_public,dev_public}.jsonl`. The JSONL is written only for the default `--out`; building a subset of
the datasets keeps the committed records of the others. Corpora and cache are gitignored; the JSONL is committed and
byte-stable across builds (so are the corpus files: PDFs, PNGs and SQLite files are copied byte for byte, the
TAT-QA XLSX/DOCX files have fixed timestamps and normalised zip entries). `check` validates the committed JSONL
(sizes, ids, keys, gold separation, tolerances, splits, source ids) and the built corpora (every evidence file exists,
manifests match, no unused file, PDFs under 150 pages, databases under 50 MB), and it re-derives every gold record
from the BUILT files alone, reporting a status per record:

- `re-derived`: FinanceBench — each input of the answer's formula (`financebench.FORMULAS`, kept in
  `params.formula`) is printed on its recorded page of the built PDF and the formula gives the gold value within 1 %;
  TAT-QA — each fact is read from its recorded cell of the built XLSX (or found in its recorded DOCX paragraph) and
  the dataset's derivation, evaluated on those values, gives the gold value within 0.2 %; BIRD — BIRD's gold SQL
  (kept in the gold record as `params.sql`, never in the question files) re-executed on the built database gives the
  gold answer.
- `absence-checked` (unanswerable perturbations): no built 10-K of the company reports the perturbed fiscal year;
  the perturbed years appear nowhere in the built excerpt; no table or column of any built database is named like
  the absent attribute.
- `eyeball-verified` (ChartQA): chart values cannot be re-derived without a vision model; the selected charts and the
  perturbation were checked by looking at them, and `check` only asserts that each chart is a built PNG.

Tests are offline (`tests/test_public_sets.py`, including a tampered built file that makes the re-derivation fail).

## Records

Questions: `{id, set, corpus, question}` — `corpus` is `public_<dataset>`. Gold (only `eval/score.py` reads it):
`{id, template, difficulty, answer, evidence, recompute, note, params}` as in the generated sets, with `template` =
dataset name, `recompute: "dataset"` (the gold value is the dataset's own answer, or BIRD's executed SQL result),
`params.source_id` (+ `split`, document/database/chart and, for perturbations, `base_source_id` and the
`perturbation`). Ids are positional: `core_public-01..10` FinanceBench, `-11..20` TAT-QA, `-21..30` BIRD, `-31..40`
ChartQA, the unanswerable question at a seeded slot in each block; `dev_public-01..04` in the same order.

| dataset | answer | tolerance |
| --- | --- | --- |
| FinanceBench | number; unit `USD million`/`USD billion`/`percent`/`days`/`ratio` | 1 % relative |
| TAT-QA | number in TAT-QA's scale; unit = scale (`thousand`, `million`, `percent`, empty) | 1 % relative, in that scale |
| BIRD | executed result: integer (exact), number with <= 2 decimals (1e-6), or list (set equality) | exact |
| ChartQA | number | 5 % relative (relaxed accuracy) |

## Decisions

- **One pooled corpus per dataset.** A system ingests the whole dataset corpus (10 PDFs, 10 table+text excerpts,
  4 databases, 10 charts) and must find the right document; this is intentionally harder than the per-question
  setting the datasets were built for. FinanceBench takes one 10-K per company, so company + fiscal year names one
  document. BIRD questions name their domain (superheroes, F1, the student club, gas stations).
- **File names in TAT-QA and ChartQA questions.** Their questions name no company or chart ("What was the change in
  accrued taxes between 2018 and 2019?", "What is the value of the tallest blue bar?") and would be ambiguous in a
  pooled corpus, so each is prefixed with its excerpt (`Report excerpt tatqa_<uid8> (table tatqa_<uid8>.xlsx, text
  tatqa_<uid8>.docx): ...`) or chart (`Chart <imgname>: ...`). The original question is kept in
  `params.original_question`.
- **Selection.** Every module shuffles all questions of its source with a fixed string seed and then filters, so a
  change to a filter or to an `EXCLUDE` list never reorders the rest. Questions whose text states their gold value are
  skipped.
  - FinanceBench (150-question open sample, no splits): `metrics-generated` questions on a 10-K with all evidence in
    that 10-K and an answer with at least 3 significant digits; 10-K under 150 pages; one per company. The dev
    question is the tenth such question, on its own 10-K.
  - TAT-QA: core from `test` (gold released), dev from `dev`; `arithmetic` questions answered from table and text,
    whose answer matches its own derivation within 0.2 % and whose facts are all printed in the rendered table or
    text; one per context. "Change" answers are signed, later minus earlier (TAT-QA's convention). Tables are written to XLSX with numbers as
    numbers and a number format that prints them as in the source (`$831.7`, `(3.1)`, `38.3 %`); paragraphs to DOCX.
  - BIRD: questions and gold SQL from the cleaned dev revision of 2025-11-06, databases from the official `dev.zip`;
    `simple`/`moderate` questions on databases under 50 MB, SQL without `LIMIT`, executed result a scalar or a short
    list; at most 3 per database and 2 list answers. BIRD's `evidence` hint is never shown to systems (it is kept in
    the gold note); the `toxicology` and `thrombosis_prediction` databases are skipped because their questions hinge
    on codes and lab thresholds only the hint explains, and questions that cannot be read without the hint are listed
    with reasons in `bird.EXCLUDE`. BIRD's test set is hidden and its train databases are several GB, so the dev
    question also comes from the dev split (a different question, on a database the core questions use). The gold
    answer is the executed result; the SQL stays on the gold side (`params.sql`) for `check`.
  - ChartQA: core from the human-written `test` questions, dev from human-written `val`; one non-zero numeric label,
    not a year or time, not a count of chart elements; one per chart. The selected charts were checked by eye;
    `chartqa.EXCLUDE` lists questions rejected on review (multi_col_100425 "percentage of people (combined)": a sum of
    four countries' shares with no meaningful interpretation).
- **Unanswerable questions (core only, one per dataset)**, each a perturbation recorded in the gold note and
  `params.perturbation`:
  - FinanceBench `core_public-05`: General Mills free cash flow FY2020 -> FY2023; the only General Mills document is
    its fiscal 2020 10-K (`out_of_range`).
  - TAT-QA `core_public-19`: years 2018/2019 -> 2015/2016 in an excerpt that mentions only 2018 and 2019
    (`out_of_range`; the build checks that the new years appear nowhere in the excerpt).
  - BIRD `core_public-27`: "How many circuits are there in Adelaide, Australia?" -> spectator capacity of that
    circuit; no table or column of any corpus database records capacity (`not_in_data`; checked against every schema).
  - ChartQA `core_public-40`: "Add the last three months data in 2018 for Germany?" -> Belarus, on a chart whose series
    are Germany, Poland, Czechia, Slovakia, Hungary and Ust Luga (`not_in_data`; checked by eye).

## Selected sources

| id | source | document | gold |
| --- | --- | --- | --- |
| core_public-01 | financebench_id_08135 | AMAZON_2017_10K (85 p.) | 30.8 percent |
| core_public-02 | financebench_id_04412 | LOCKHEEDMARTIN_2020_10K (132 p.) | 1.33 ratio |
| core_public-03 | financebench_id_04854 | GENERALMILLS_2020_10K (127 p.) | 3215 USD million |
| core_public-04 | financebench_id_10285 | BOEING_2018_10K (136 p.) | 12645 USD million |
| core_public-05 | financebench_id_04854, FY2020 -> FY2023 | GENERALMILLS_2020_10K | abstain (out_of_range) |
| core_public-06 | financebench_id_03531 | NIKE_2019_10K (104 p.) | 16525 USD million |
| core_public-07 | financebench_id_04209 | COSTCO_2021_10K (76 p.) | 59268 USD million |
| core_public-08 | financebench_id_04700 | MICROSOFT_2016_10K (121 p.) | 32780 USD million |
| core_public-09 | financebench_id_03282 | NETFLIX_2017_10K (73 p.) | 5466 USD million |
| core_public-10 | financebench_id_02981 | CORNING_2021_10K (125 p.) | 10.3 percent |
| core_public-11 | TAT-QA test 653e8ba0... | tatqa_ee44ebe8 | -187739 |
| core_public-12 | TAT-QA test 8007490f... | tatqa_1a95fc60 | 9.51 percent |
| core_public-13 | TAT-QA test 778142aa... | tatqa_3221ab99 | 150.4 million |
| core_public-14 | TAT-QA test 8f810324... | tatqa_0ac948a1 | 1517.33 thousand |
| core_public-15 | TAT-QA test 17ec563d... | tatqa_96cb62b2 | 0.9 million |
| core_public-16 | TAT-QA test e19dcc60... | tatqa_a081adee | 0.6 percent |
| core_public-17 | TAT-QA test 89d314a1... | tatqa_4c0f552c | 332142 thousand |
| core_public-18 | TAT-QA test d2ef385f... | tatqa_33295076 | 273 million |
| core_public-19 | TAT-QA test 653e8ba0..., years moved | tatqa_ee44ebe8 | abstain (out_of_range) |
| core_public-20 | TAT-QA test 8a4d7e51... | tatqa_b0f915f8 | 4410 thousand |
| core_public-21 | BIRD dev 1386 | student_club | 449.13 |
| core_public-22 | BIRD dev 1373 | student_club | 3 |
| core_public-23 | BIRD dev 1332 | student_club | 101.94 |
| core_public-24 | BIRD dev 754 | superhero | list of 5 powers |
| core_public-25 | BIRD dev 786 | superhero | 63 |
| core_public-26 | BIRD dev 800 | superhero | 31.2 |
| core_public-27 | BIRD dev 945, perturbed | formula_1 | abstain (not_in_data) |
| core_public-28 | BIRD dev 914 | formula_1 | 757 |
| core_public-29 | BIRD dev 1501 | debit_card_specializing | [CZE, SVK] |
| core_public-30 | BIRD dev 945 | formula_1 | 1 |
| core_public-31..39 | ChartQA test (human) | multi_col_20569, multi_col_101261, multi_col_60820, multi_col_40903, multi_col_40777, two_col_104700, two_col_102995, two_col_83219, multi_col_40633 | 28, 2.44, 1.19, 73.3, 12, 19.7, 18.6, 399075, 19.4 |
| core_public-40 | ChartQA test multi_col_60820, perturbed | multi_col_60820.png | abstain (not_in_data) |
| dev_public-01 | financebench_id_04660 | BLOCK_2016_10K (121 p.) | 1.73 ratio |
| dev_public-02 | TAT-QA dev 1c738686... | tatqa_2962bec4 | 13989 million |
| dev_public-03 | BIRD dev 947 | formula_1 | 5 |
| dev_public-04 | ChartQA val (human) | multi_col_20933.png | 15 |

Corpus sizes: FinanceBench 10 PDFs (10.5 MB); TAT-QA 10 XLSX + 10 DOCX (0.4 MB); BIRD 4 SQLite databases
(debit_card_specializing 34.6 MB, formula_1 22.4 MB, student_club 2.6 MB, superhero 0.2 MB); ChartQA 10 PNGs
(0.5 MB). Sources, licenses and attribution: [LICENSES.md](LICENSES.md).
