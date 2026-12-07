# Configuration profiles

`default.yaml` holds every setting. A profile is an overlay `configs/<name>.yaml` that is deep-merged on top of it
(mappings merge key by key, anything else replaces; an unknown key is a `ConfigError`). Experiments change
configuration only.

```
omnirag ask "..." --index data/index --profile ablation_no_agentic
omnirag serve --index data/index --profile api_mode --profile ablation_no_verification
```

`--profile` is repeatable on `ask`, `ingest` and `serve`; profiles apply in the order given, then `--set key=value`
overrides. In code: `load_config(path, overrides, profiles=["api_mode"])`.

Local mode and the text check: `verifier_text` stays on the cross-family API model (`openrouter_verifier`). Without its
key (`OPENROUTER_API_KEY`) the text check falls back to the role named by `verify.text_fallback_role` (default `answer`,
which is the local model in local mode) instead of stopping: the run continues, the result's
`verification_summary` carries `text_check_independent: false` and `text_check_role`, the trace gets a
`verify.text_fallback` span, a warning goes to stderr once per process and the UI shows "text check: same model family".
No `--override roles.local.verifier_text=...` is needed. `text_fallback_role: null` turns the fallback off (a missing
key is then a `ConfigError`). `text_check_independent` means the answer model and the endpoint actually used for the text check differ in model family; a fallback to a different-family role still counts as independent and stays visible through `text_check_role` and the span. Ingestion never needs the verifier key.

| Profile | Changes | Effect |
| --- | --- | --- |
| `ablation_no_two_paths` | `components.two_paths: false` | Ingestion stores tables as row text chunks only (no SQL tables); the agent loses `run_sql` (main loop, research sub-agents, numeric verifier) and its prompt says so. The index records its ingest-time `two_paths`/`parsergen`; a different configuration on that index raises `IndexMismatchError`, so ingest ablations into separate index dirs. |
| `ablation_no_agentic` | `components.agentic: false` | Single-shot: one hybrid search with the question (`retrieval.top_k`) plus the source-card listing, then one answer call without tools. Planner, research sub-agents, reflection and the thorough self-check need tools and do not run (single-shot ignores `--mode thorough`); k is exactly `retrieval.top_k`, recorded in the trace and in a `single_shot` step. Verification still runs on the answer. |
| `ablation_no_verification` | `components.verification: false` | Answers are not verified. |
| `ablation_no_parsergen` | `components.parsergen: false` | Unseen formats get the plain-text fallback or are skipped. |
| `freeze7_controls` | every freeze-8 switch off: `ingest.table_headers: legacy`, `agent.direct_read: false`, `reflect.full_sql_evidence: false`, `verify.text_guard: false`, `verify.flag_style: inline`, `verify.max_recomputes: 2`, `verify.tie_aware_lists: false`, `verify.retry_hint: off` | Freeze-7 behaviour on the freeze-8 code (the header switch keeps the freeze-7 ingestion fingerprint, so freeze-7 indexes are reused). Single-fix ablations flip one of these keys with `--set`. |
| `freeze8_controls` | every freeze-9 switch off: `ingest.union_views: false`, `ingest.record_dates: false` | Freeze-8 behaviour on the freeze-9 code. Both switches are ingest-time; off, they leave the ingestion fingerprint at the freeze-8 value, so freeze-8 indexes are reused. `freeze7_controls` turns them off too. |
| `retry_unguided` | `verify.retry_hint: unguided` | Compute-matched control of verify-and-retry: the same extra agent pass without the verifier's hint, same acceptance rule. |
| `api_mode` | `mode: api` | Selects `roles.api` of `default.yaml`: answer, router, planner, reflect, verifier_num on `openrouter_answer`, verifier_text on `openrouter_verifier`. Needs `OPENROUTER_API_KEY`. |

Each ablation flips exactly one switch. Profiles combine, e.g. `--profile api_mode --profile ablation_no_agentic`.
