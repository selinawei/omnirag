# Chart fidelity after ingest (synthetic charts, core_easy + core_hard)

| set | chart | points | RAGFlow OCR chunks seen | RAGFlow values kept | RAGFlow pairs kept | BM25 | OmniRAG values kept (table) | OmniRAG pairs kept |
|---|---|---|---|---|---|---|---|---|
| core_easy | SPC-TERN_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_easy | VIS-MOTH_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_easy | LNG-HERON_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_easy | LNG-PLOVER_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_easy | PLT-OSPREY_eval_curve.png | 8 | 1 | 8 | 0 | 0 (dropped) | 8 | 8 |
| core_easy | monthly_gpu_spend_by_team.png | 40 | 1 | 40 | 0 | 0 (dropped) | 40 | 40 |
| core_hard | SPC-ORCA_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_hard | SPC-TERN_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_hard | LNG-EGRET_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_hard | LNG-PLOVER_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_hard | PLT-OSPREY_eval_curve.png | 8 | 0 | - | - | 0 (dropped) | 8 | 8 |
| core_hard | monthly_gpu_spend_by_team.png | 40 | 1 | 40 | 0 | 0 (dropped) | 40 | 40 |

Totals: 160 points. RAGFlow (charts whose chunk was seen: 88 points): values kept 88, label-value pairs kept 0. OmniRAG: values 160, pairs 160.
