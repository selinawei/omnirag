# Core sets: failure mechanisms of chunked RAG (answerable questions)

## ragflow (1 rep; 80 answerable question-runs, 23 correct)

| mechanism | wrong answers | by benchmark/template |
|---|---|---|
| A aggregation over many records | 11 | {'A6': 6, 'A8': 5} |
| C2 chart garbled (OCR text only) | 8 | {'A7': 3, 'chartqa': 5} |
| D needed passage not retrieved | 2 | {'financebench': 2} |
| M0 structured source not ingested | 36 | {'A1': 4, 'A2': 5, 'A3': 5, 'A4': 4, 'A5': 4, 'A9': 5, 'bird': 9} |

Unanswerable: 20 question-runs, answered anyway 3.

## bm25rag (3 reps; 240 answerable question-runs, 39 correct)

| mechanism | wrong answers | by benchmark/template |
|---|---|---|
| A aggregation over many records | 126 | {'A1': 12, 'A2': 15, 'A3': 15, 'A4': 12, 'A6': 18, 'A8': 15, 'A9': 15, 'bird': 24} |
| C1 chart absent (image has no text) | 42 | {'A7': 15, 'chartqa': 27} |
| D needed passage not retrieved | 33 | {'A5': 12, 'financebench': 21} |

Unanswerable: 60 question-runs, answered anyway 12.

## Record coverage on aggregation questions (rep 1)

| system | qid | template | needed records | covered in context | run rows in context | correct |
|---|---|---|---|---|---|---|
| ragflow | core_easy-01 | A6 | 37 | 1 | - | False |
| ragflow | core_easy-03 | A3 | 24 | - | 3 | False |
| ragflow | core_easy-04 | A6 | 4 | 0 | - | False |
| ragflow | core_easy-05 | A3 | 13 | - | 0 | False |
| ragflow | core_easy-08 | A2 | 4 | - | 5 | False |
| ragflow | core_easy-09 | A2 | 7 | - | 5 | False |
| ragflow | core_easy-10 | A9 | 7 | - | 7 | False |
| ragflow | core_easy-16 | A1 | 33 | - | 5 | False |
| ragflow | core_easy-17 | A1 | 45 | - | 5 | False |
| ragflow | core_easy-23 | A9 | 17 | - | 1 | False |
| ragflow | core_easy-24 | A8 | 7 | 0 | - | False |
| ragflow | core_easy-25 | A8 | 31 | 0 | - | False |
| ragflow | core_easy-26 | A6 | 8 | 0 | - | False |
| ragflow | core_easy-27 | A9 | 7 | - | 5 | False |
| ragflow | core_hard-02 | A8 | 5 | 3 | - | False |
| ragflow | core_hard-03 | A8 | 7 | 0 | - | False |
| ragflow | core_hard-04 | A1 | 52 | - | 8 | False |
| ragflow | core_hard-05 | A6 | 3 | 0 | - | False |
| ragflow | core_hard-10 | A2 | 71 | - | 9 | False |
| ragflow | core_hard-11 | A3 | 41 | - | 12 | False |
| ragflow | core_hard-14 | A2 | 13 | - | 12 | False |
| ragflow | core_hard-15 | A2 | 9 | - | 12 | False |
| ragflow | core_hard-17 | A8 | 9 | 0 | - | False |
| ragflow | core_hard-18 | A9 | 15 | - | 1 | False |
| ragflow | core_hard-23 | A3 | 28 | - | 6 | False |
| ragflow | core_hard-24 | A6 | 10 | 0 | - | False |
| ragflow | core_hard-25 | A6 | 2 | 0 | - | False |
| ragflow | core_hard-26 | A3 | 45 | - | 12 | False |
| ragflow | core_hard-28 | A9 | 16 | - | 6 | False |
| ragflow | core_hard-30 | A1 | 29 | - | 10 | False |
| bm25rag | core_easy-01 | A6 | 37 | 0 | - | False |
| bm25rag | core_easy-03 | A3 | 24 | - | 1 | False |
| bm25rag | core_easy-04 | A6 | 4 | 0 | - | False |
| bm25rag | core_easy-05 | A3 | 13 | - | 0 | False |
| bm25rag | core_easy-08 | A2 | 4 | - | 3 | False |
| bm25rag | core_easy-09 | A2 | 7 | - | 1 | False |
| bm25rag | core_easy-10 | A9 | 7 | - | 3 | False |
| bm25rag | core_easy-16 | A1 | 33 | - | 3 | False |
| bm25rag | core_easy-17 | A1 | 45 | - | 1 | False |
| bm25rag | core_easy-23 | A9 | 17 | - | 3 | False |
| bm25rag | core_easy-24 | A8 | 7 | 7 | - | False |
| bm25rag | core_easy-25 | A8 | 31 | 0 | - | False |
| bm25rag | core_easy-26 | A6 | 8 | 0 | - | False |
| bm25rag | core_easy-27 | A9 | 7 | - | 2 | False |
| bm25rag | core_hard-02 | A8 | 5 | 0 | - | False |
| bm25rag | core_hard-03 | A8 | 7 | 0 | - | False |
| bm25rag | core_hard-04 | A1 | 52 | - | 2 | False |
| bm25rag | core_hard-05 | A6 | 3 | 0 | - | False |
| bm25rag | core_hard-10 | A2 | 71 | - | 5 | False |
| bm25rag | core_hard-11 | A3 | 41 | - | 0 | False |
| bm25rag | core_hard-14 | A2 | 13 | - | 11 | False |
| bm25rag | core_hard-15 | A2 | 9 | - | 5 | False |
| bm25rag | core_hard-17 | A8 | 9 | 0 | - | False |
| bm25rag | core_hard-18 | A9 | 15 | - | 3 | False |
| bm25rag | core_hard-23 | A3 | 28 | - | 5 | False |
| bm25rag | core_hard-24 | A6 | 10 | 0 | - | False |
| bm25rag | core_hard-25 | A6 | 2 | 2 | - | False |
| bm25rag | core_hard-26 | A3 | 45 | - | 5 | False |
| bm25rag | core_hard-28 | A9 | 16 | - | 3 | False |
| bm25rag | core_hard-30 | A1 | 29 | - | 5 | False |
