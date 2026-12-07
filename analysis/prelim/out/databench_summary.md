# DataBench evidence coverage (195 questions, rep 1)

| system | n | median table rows | median rows in context | mean row coverage | Qs with 0 table rows in context | Qs with headerless chunks | Qs trimmed for context | acc |
|---|---|---|---|---|---|---|---|---|
| ragflow | 195 | 5110 | 18 | 0.0056 | 0 | 0 | 0 | 0.22 |
| bm25rag | 195 | 5110 | 231 | 0.0883 | 21 | 99 | 31 | 0.27 |
| omnirag | 195 | - | (SQL over stored table) | - | - | - | - | 0.87 |

## Per table (chunked RAG)

| corpus | rows x cols | ragflow rows in ctx (median) | bm25 rows in ctx (median) | bm25 headerless chunk share | ragflow acc | bm25 acc | omnirag acc |
|---|---|---|---|---|---|---|---|
| databench_bakery | 20507 x 5 | 64 | 688 | 0.79 | 0.30 | 0.35 | 0.85 |
| databench_bank | 7088 x 15 | 24 | 102 | 0.63 | 0.30 | 0.10 | 0.90 |
| databench_delicatessen | 2240 x 29 | 12 | 570 | 0.67 | 0.05 | 0.20 | 0.95 |
| databench_ibm_hr | 1470 x 35 | 12 | 319 | 0.83 | 0.28 | 0.31 | 0.90 |
| databench_nba | 8835 x 30 | 12 | 149 | 0.62 | 0.08 | 0.28 | 0.81 |
| databench_professional | 1227 x 12 | 18 | 150 | 0.26 | 0.20 | 0.30 | 0.85 |
| databench_stroke | 5110 x 12 | 36 | 873 | 0.72 | 0.35 | 0.35 | 0.80 |
| databench_telco | 7043 x 21 | 18 | 213 | 0.93 | 0.20 | 0.25 | 0.90 |

## Finer requirement: rows in OmniRAG's (judge-correct) SQL scope

- ragflow: 168 questions with a reference scope; 120 need the full table; all needed rows in context for 0; of the 48 filtered ones (median 1642 rows) mean coverage 0.017, all covered 0; accuracy when all covered: []
- bm25rag: 168 questions with a reference scope; 120 need the full table; all needed rows in context for 0; of the 48 filtered ones (median 1642 rows) mean coverage 0.184, all covered 0; accuracy when all covered: []

OmniRAG: stored SQL table rows == CSV rows for all 8 tables: True; questions that ran SQL: 194/195; SQL scope = full table: 136/195; filtered scope: 56; no table read: 3.

## Accuracy by DataBench answer type

| type | n | ragflow | bm25rag | omnirag |
|---|---|---|---|---|
| boolean | 41 | 23 | 25 | 39 |
| category | 38 | 10 | 12 | 35 |
| number | 43 | 3 | 6 | 36 |
| list[category] | 37 | 5 | 9 | 32 |
| list[number] | 36 | 1 | 1 | 27 |

BM25: 61/195 answers empty (finish_reason=length: the model ran out of generation/context budget while reading hundreds of rows; median prompt 20870 tokens).
