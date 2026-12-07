# Known limitations

Accepted at the final whole-branch review (2026-11-28): documented, not fixed. One line each.

## Measurement

- **Grounded rate is conservative for OmniRAG.** An OmniRAG result saves only the evidence its answer cites (`evidence`), not everything its tools returned, so the context-grounded unsupported rate judges OmniRAG's claims against less context than the baselines' full retrieval.
- **Extra verification model.** OmniRAG's text verifier (`verifier_text`) is an API model from another family (google/gemini-2.5-flash-lite) that no baseline uses; its tokens and cost are in OmniRAG's process numbers, but the comparison is not single-model.
- **Dirty flag covers tracked files only.** `dirty_tree` (and resume compatibility) uses `git status --untracked-files=no`; an untracked file that changes behaviour is not flagged, although the code-tree hashes cover tracked files' working-tree content.
- **RAGFlow ingest lock is same-host only.** The stale-lock check of `<dataset>.ingesting` tests whether the recorded PID is alive on this machine; two hosts sharing one cache directory are not protected.
- **Labels can share an index.** Two labels with the same ingestion fingerprint use one index (`<corpus>@<fp8>`), and each label's first preparation may re-process its degraded sources (at most `ingest.max_degraded_retries` times per source), so a later label can answer over a slightly repaired index; the methods section reports `systems_info.degraded` per label (and `index_drift` flags any change between the repetitions of one label).
- **Budget cap is soft under concurrency.** `budget.run_usd_cap` is checked before each question (runner) and each API call (client); work already in flight when the cap is reached still completes and is charged, so a run with concurrency > 1 can overshoot.
- **Scorer edge cases.** A decrease word under a negation ("did not fall") still lets a positive number match a negative gold (`sign_by_wording`); the `Answer:` label also matches inside prose such as "hard to answer: 7", so that number is taken as the answer; a Markdown header line can be the lead sentence whose numbers decide.
- **Token-level round trip.** The parser checks' round trip compares tokens, so a small integer that coincides with a date part (day 3, month 7) can pass as "found in the file" without being the same value.

## Question sets

- **Public-set disclosures.** ChartQA golds are the dataset's labels, checked only by eye against the charts; TAT-QA golds keep the dataset's sign convention, which a question's wording may not make obvious (the scorer's `sign_by_wording` rule is counted); a few BIRD questions keep the dataset's awkward wording; public corpus files keep their source file names and prefixes; FinanceBench golds are re-derived by the `check` helpers only where the built filings allow it; core_public-39 keeps the dataset's loose wording.
- **All-format disclosures.** The `.ics` golds are computed by a helper that expands the calendar with the generator's own logic, not an independent implementation; `extraction_accuracy` covers only what the reference parsers extract; the plain-text ablation is only a floor on container/binary formats; the gpx and health corpora are larger than the full-read reference's input limit, so full-read has no answer there (`context_overflow`).
- **Generator threats to validity.** Dev and core questions come from the same templates over different worlds, so some dev/core pairs are near-duplicates in form; the templates, worlds and wording were written by the same authors who built the system.

## System

- **Row windowing without two paths.** With `components.two_paths=false` a table is stored as row text and chunked like prose, so a chunk boundary can split a table's rows from its header.
- **Caveat-clause text check gap.** A sentence that states a limitation and a number is judged by its numbers only (Task 10 ruling); a wrong caveat clause next to a correct number is not caught.
- **Planner synthesis.** After a plan, the main loop synthesises the answer from the nodes' findings (and may still call tools) instead of the separate summary node ALGORITHM §5.3 describes.
- **No question-wide step cap.** Main turns, node steps, research calls, reflection rounds and verifier steps are each capped, but no single limit bounds the total model calls of one question.
- **Same-family text check without an API key.** Until the OpenRouter key is set, `verifier_text` falls back to the local answer model (`verify.text_fallback_role`); results then carry `text_check_independent: false` and the text check is not independent of the answering model. Dev and E4 runs of 2026-11-28 ran this way.
- **Sandbox image holds format libraries.** The parser sandbox image (built for Task 17) includes a few format-specific packages; the writer prompt names only general-purpose packages, but a generated parser may still import the others.
- **Parser regression check is per ingest.** A parser registered in an earlier ingest is regenerated without re-checking the files that earlier ingest parsed; each evaluation index is built in a single ingest.
- **Memory panel when memory is off.** With `components.memory=false` the UI hides the Memory panel; stored items are still listed and deletable through `omnirag memory list|delete` and `GET`/`DELETE /api/memory`.
- **Archived versions and memory in BM25 statistics.** Archived versions and stored memory items count in BM25 document frequencies even when they are excluded from search, so rankings of an index with history differ slightly from a fresh index of the same current files (evaluation indexes never have either; the runner refuses an index with memory).
- **Self-optimization on one dev run.** The optimizer accepts a patch on a single dev-set evaluation without repeats or a significance test, and retrieval keys it may tune also affect the numeric verifier's searches.
- **E4 injection sample.** Ten dev questions × three seeds; seeds of one question are correlated, so the effective sample per injection type is about ten.
- **Parser generation varies between ingests.** The local writer model (temperature 0, but batched serving is not bit-deterministic) writes different parsers on different ingests of the same files. On the 8 dev-format questions across three ingests: 6/8, 4/8 and 5/8 answered correctly when the judge-needed answers are counted (E5c, E7, E8), with a different format failing each time. The checks reject the wrong parsers (E7 had a silently empty `year` column, which Task 33 now rejects), so a failure means a plain-text fallback rather than a wrong table. Final all-format numbers should therefore come from more than one ingest.
