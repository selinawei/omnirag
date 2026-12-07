# OOLONG evidence coverage (150 questions per system, rep 1)

| system | size | n | median needed | median covered | mean coverage | all needed covered | accuracy |
|---|---|---|---|---|---|---|---|
| ragflow | 32k | 50 | 182 | 16 | 0.130 | 0 (0%) | 0.42 |
| ragflow | 128k | 50 | 1041 | 22 | 0.037 | 0 (0%) | 0.34 |
| ragflow | 512k | 50 | 860 | 5 | 0.013 | 0 (0%) | 0.38 |
| ragflow | all | 150 | 602 | 8 | 0.060 | 0 (0%) | 0.38 |
| bm25rag | 32k | 50 | 182 | 16 | 0.078 | 0 (0%) | 0.36 |
| bm25rag | 128k | 50 | 1041 | 21 | 0.032 | 0 (0%) | 0.24 |
| bm25rag | 512k | 50 | 860 | 4 | 0.007 | 0 (0%) | 0.24 |
| bm25rag | all | 150 | 602 | 6 | 0.039 | 0 (0%) | 0.28 |
| omnirag | 32k | 50 | 182 | 182 | 1.000 | 50 (100%) | 0.96 |
| omnirag | 128k | 50 | 1041 | 1041 | 1.000 | 50 (100%) | 0.96 |
| omnirag | 512k | 50 | 860 | 860 | 1.000 | 50 (100%) | 1.00 |
| omnirag | all | 150 | 602 | 602 | 1.000 | 150 (100%) | 0.97 |

## By question kind (all sizes)

| system | kind | n | median needed | mean coverage | all covered | accuracy |
|---|---|---|---|---|---|---|
| bm25rag | all records | 61 | 2433 | 0.041 | 0 | 0.31 |
| bm25rag | date range | 20 | 390 | 0.033 | 0 | 0.50 |
| bm25rag | month filter | 28 | 239 | 0.032 | 0 | 0.25 |
| bm25rag | two users | 12 | 26 | 0.067 | 0 | 0.17 |
| bm25rag | user filter | 29 | 13 | 0.034 | 0 | 0.14 |
| omnirag | all records | 61 | 2433 | 1.000 | 61 | 1.00 |
| omnirag | date range | 20 | 390 | 1.000 | 20 | 0.95 |
| omnirag | month filter | 28 | 239 | 1.000 | 28 | 1.00 |
| omnirag | two users | 12 | 26 | 1.000 | 12 | 1.00 |
| omnirag | user filter | 29 | 13 | 1.000 | 29 | 0.90 |
| ragflow | all records | 61 | 2433 | 0.032 | 0 | 0.34 |
| ragflow | date range | 20 | 390 | 0.035 | 0 | 0.65 |
| ragflow | month filter | 28 | 239 | 0.037 | 0 | 0.39 |
| ragflow | two users | 12 | 26 | 0.157 | 0 | 0.58 |
| ragflow | user filter | 29 | 13 | 0.120 | 0 | 0.17 |

## Chunked RAG: accuracy split by whether all needed records were in context

| system | all covered: n / acc | not covered: n / acc | not covered & correct, by kind |
|---|---|---|---|
| ragflow | 0 / - | 150 / 0.38 | {'all records': 21, 'user filter': 5, 'date range': 13, 'two users': 7, 'month filter': 11} |
| bm25rag | 0 / - | 150 / 0.28 | {'all records': 19, 'two users': 2, 'month filter': 7, 'date range': 10, 'user filter': 4} |
| omnirag | 150 / 0.97 | 0 / - | {} |

## Context the chunked baselines saw

- ragflow 32k: table 602-683 records; median 53 complete records in context (max 66), median 6 chunks
- ragflow 128k: table 2433-2758 records; median 52 complete records in context (max 65), median 6 chunks
- ragflow 512k: table 9757-11059 records; median 54 complete records in context (max 66), median 6 chunks
- bm25rag 32k: table 602-683 records; median 60 complete records in context (max 65), median 5 chunks
- bm25rag 128k: table 2433-2758 records; median 62 complete records in context (max 69), median 5 chunks
- bm25rag 512k: table 9757-11059 records; median 62 complete records in context (max 69), median 5 chunks

## Accuracy by OOLONG answer type

| answer type | n | ragflow | bm25rag | omnirag |
|---|---|---|---|---|
| COMPARISON | 27 | 17/27 | 13/27 | 27/27 |
| DATE | 1 | 1/1 | 0/1 | 1/1 |
| LABEL | 44 | 32/44 | 25/44 | 40/44 |
| MONTH_YEAR | 2 | 0/2 | 1/2 | 2/2 |
| NUMERIC | 49 | 0/49 | 0/49 | 49/49 |
| USER | 27 | 7/27 | 3/27 | 27/27 |

OmniRAG: 150/150 questions ran SQL; 0 had a WHERE we could not re-execute; needed ⊆ SQL scope in 150/150.
