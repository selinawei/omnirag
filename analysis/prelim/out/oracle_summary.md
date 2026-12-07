# Oracle top-k reach (retriever-independent upper bound)

## OOLONG

| chunking | size | n | median needed rows | median chunks for full coverage | mean oracle coverage at own k | Qs fully reachable at own k | mean oracle cov k=20 | k=100 |
|---|---|---|---|---|---|---|---|---|
| ragflow (c=9, k=6) | 32k | 50 | 182 | 64 | 0.306 | 4 | 0.562 | 1.000 |
| ragflow (c=9, k=6) | 128k | 50 | 1041 | 268 | 0.151 | 0 | 0.354 | 0.611 |
| ragflow (c=9, k=6) | 512k | 50 | 860 | 650 | 0.119 | 0 | 0.294 | 0.428 |
| bm25rag (c=15, k=5) | 32k | 50 | 182 | 50 | 0.333 | 4 | 0.683 | 1.000 |
| bm25rag (c=15, k=5) | 128k | 50 | 1041 | 202 | 0.144 | 0 | 0.391 | 0.756 |
| bm25rag (c=15, k=5) | 512k | 50 | 860 | 520 | 0.111 | 0 | 0.308 | 0.482 |

RAGFlow chunking by question kind (all sizes): all records: median needed 2433, median chunks for full 271, oracle@6 0.04; date range: median needed 390, median chunks for full 271, oracle@6 0.08; month filter: median needed 239, median chunks for full 170, oracle@6 0.13; two users: median needed 26, median chunks for full 24, oracle@6 0.30; user filter: median needed 13, median chunks for full 13, oracle@6 0.61

## DataBench (whole table needed, per benchmark locator)

| system | corpus | rows | rows per chunk (measured) | chunks for whole table | oracle coverage at own k |
|---|---|---|---|---|---|
| ragflow | databench_ibm_hr | 1470 | 2 | 735 | 0.0082 |
| ragflow | databench_stroke | 5110 | 6 | 852 | 0.0070 |
| ragflow | databench_delicatessen | 2240 | 2 | 1120 | 0.0054 |
| ragflow | databench_professional | 1227 | 3 | 409 | 0.0147 |
| ragflow | databench_bank | 7088 | 4 | 1772 | 0.0034 |
| ragflow | databench_bakery | 20507 | 11 | 1865 | 0.0032 |
| ragflow | databench_telco | 7043 | 3 | 2348 | 0.0026 |
| ragflow | databench_nba | 8835 | 2 | 4418 | 0.0014 |
| bm25rag | databench_ibm_hr | 1470 | 76 | 20 | 0.2585 |
| bm25rag | databench_stroke | 5110 | 179 | 29 | 0.1752 |
| bm25rag | databench_delicatessen | 2240 | 143 | 16 | 0.3192 |
| bm25rag | databench_professional | 1227 | 150 | 9 | 0.6112 |
| bm25rag | databench_bank | 7088 | 102 | 70 | 0.0720 |
| bm25rag | databench_bakery | 20507 | 138 | 149 | 0.0336 |
| bm25rag | databench_telco | 7043 | 50 | 141 | 0.0355 |
| bm25rag | databench_nba | 8835 | 149 | 60 | 0.0843 |
