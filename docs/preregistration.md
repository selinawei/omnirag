# 50 Pre-registration of the new evaluation sets (DRAFT, 2026-12-03)

Status: draft written on branch `replan/bench` before any system has run on any set below. It becomes binding when
committed to `main`; that commit's hash and timestamp are the registration time. Plan references: `20_plan_v2.md`
§2, §8, v2.1, v2.2; `12_review_rigor.md` §1e and §4. Build details and measured sizes: `41_bench_report.md`.

## 1. Rules that apply to every set

1. **Selection is by rule and seed only.** Every set below was selected by the code named in its row, from the pinned
   source revision, with the seed shown. No system output was read during selection. Rebuilding gives byte-identical
   question and gold files (checked for the OOLONG and DataBench slices).
2. **Dev and test.** A `*_dev` set is the only data of that benchmark on which OmniRAG may be tuned (freeze-8 work,
   prompts, ingest fixes such as the annual-report table-header fix). A test / held-out set is run once per system
   at a frozen version; nothing is changed after its results are seen. Dev and test share no corpus (no table, no
   OOLONG source dataset, no company, no bulletin).
3. **Pilots check format, ingest and scoring only.** A pilot runs on dev questions only and checks the validity gates
   in §3. Nobody compares system accuracies in a pilot, and a pilot result never decides whether a benchmark is kept.
4. **Any formally run benchmark stays in the main table**, whatever the result. "If OmniRAG loses it goes to
   limitations" is not allowed. A benchmark that fails a validity gate is listed in §5 with the gate it failed.
5. **"Cannot run" is never scored as wrong.** Accuracy comparisons use only the questions every compared system ran
   (memory: comparison framing). A full-read model whose prompt exceeds its context is reported as "cannot run" for
   that question, with the count.
6. **Scoring is deterministic and frozen.** `eval/score.py` at tag `scorer-freeze-1` (not yet tagged: tag it before
   the first formal run). The LLM judge is used only where the existing scorer already sends a text or list answer to
   it; no new judge rules. OfficeQA's primary metric is its own `reward.py` (ported verbatim).
7. **One repeat** on local GPU runs (memory: local GPU single repeat). Paired comparisons use McNemar's exact test and
   a paired bootstrap of the accuracy difference (`eval/stats.py`), on the common questions.

## 2. The sets

| set | source (pinned) | selection rule and seed | size | split | scoring | builder |
|---|---|---|---|---|---|---|
| `bench_oolong_dev` | `oolongbench/oolong-synth` test split @ `81d2f8d`, labelled context | 6 source datasets not in `bench_oolong` (which uses metaphors, negation), sorted, shuffled with `oolong-clean:sources`; first 3 -> dev, one per length (32K, 128K, 512K); lowest window id per (length, source); all 25 questions | 75 (app_reviews 32K, multinli 128K, yahoo 512K) | dev | as `bench_oolong`: counts exact (`number`, rel_tol 0); labels/users/comparisons/dates `text` with aliases | `eval/bench/oolong_clean.py` |
| `bench_oolong_heldout` | same | next 3 sources of the same order | 75 (imdb 32K, formality 128K, agnews 512K) | test | same | same |
| `bench_databench_dev` | `cardiffnlp/databench` @ `e75d53a` | tables not in `bench_databench`, >= 1,000 rows, near-duplicates removed (033_Employee = 018_Staff); bands by measured o200k tokens and chars (`fits_all` <= 200K tok and <= 400K chars; `fits_1m` 272K-740K tok and <= 1.3M chars); per band sorted, shuffled with `databench-clean:<band>`; held-out takes 3 `fits_all` + 1 `fits_1m` first, dev the next 2 + 1; all questions of a table | 72 (Supermarket, Med_Cost; Staff) | dev | as `bench_databench` (official `databench_eval` rules: numbers abs_tol 0.005, booleans with yes/no, lists as sets, committed list) | `eval/bench/databench_clean.py` |
| `bench_databench_heldout` | same | same | 91 (German, Gestational, Predicting; Holiday) | test | same | same |
| `finlong_dev` | `Amian/FinLongDocQA` v1.1 @ `dc9f72b` + `reports.zip` (sha256 `61ae06db...`) | questions of type mixed/table with numeric answer and evidence pages present; reports >= 50 pages with readable text; companies shuffled with `finlong:companies`, years with `finlong:reports:<ticker>` (first eligible report, one per company), questions with `finlong:questions:<ticker>:<year>`, 4 per report; first 25 companies -> test, next 4 -> dev | 16 (4 reports) | dev | gold `number`: correct if \|pred - gold\| <= 1e-4 + 1e-3 \|gold\| (paper A.3 Tol. Acc); `%` unit when the question asks for a percentage (fraction accepted); question gets the benchmark's own "round to two decimals" instruction | `eval/bench/finlongdocqa.py` |
| `finlong_test` | same | same | 100 (25 reports, 4 each; 91 mixed, 9 table) | test | same | same |
| `officeqa_dev` | `databricks/officeqa` @ `763a836`, `officeqa_full.csv` + parsed TXT | rule revision 3 (below): 1-3 source bulletins, all from 1980 on, parsed text present, non-empty answer, not dropped by the audit rule (`AUDIT_DROPS`, 21 questions); sorted by uid, shuffled with `officeqa:questions`; dev = first 10 in that order whose bulletins no other eligible question uses; test = every other eligible question (cap 100) | 10 (10 corpora) | dev | `eval/score.py` calls OfficeQA's `reward.py` (ported verbatim): primary tolerance 0.0 (paper headline), secondary 1%, on the final `Answer:` line (or `<FINAL_ANSWER>`), citations stripped; no judge | `eval/bench/officeqa.py` |
| `officeqa_test` | same | same | 75 (61 corpora: 31 of one bulletin, 22 of two, 8 of three; 37 questions use a pre-1997 bulletin) | test | same | same |

OfficeQA rule revision 2 (made after access, before any system ran, from the question file only): the post-1996
pool is 57 of 246 questions (167 cite a pre-1997 bulletin, 22 cite more than 3), so the test set is 47, not ~100.
Revision 1 dropped questions with an external-value keyword; that keyword hit statistics terms and bulletin series
(e.g. "population standard deviation", "unemployment insurance tax receipts"), so the keyword now only flags a
question for the audit. Revision 1 also took dev first and then removed test questions sharing a dev bulletin (10 + 40);
revision 2 takes dev from questions with unshared bulletins (10 + 47). A larger OfficeQA test set needs pre-1997
bulletins (scanned issues): from 1990 the pool is 74, from 1980 it is 106 (user decision).

OfficeQA rule revision 3: user decisions, fixed before any system ran (recorded verbatim):

> 1. Extend the pool to bulletins from 1980 on (parsed TXT is supplied for all years; OCR quality affects every system
>    equally). Keep dev at ~10 with unshared bulletins as now.
> 2. Exclusion rule, applied uniformly to the whole pool: drop a question if its answer needs information that is not
>    in the bulletins' parsed text — an external value (exchange rates, CPI, BEA/Macrotrends data), outside knowledge
>    (dates of events, legal definitions, agency history), or values only plotted in a chart that the parsed TXT does
>    not carry. Keep the "flagged but in-bulletin" ones. So from the current list drop test-005, -010, -031, -033,
>    -038, -027, -039, -040, -041, -023, -003 and dev-007 (check dev-007's page: keep it if the rates are printed in
>    the bulletin), and apply the same rule to the newly added questions, listing each drop with its reason.

Applied (`eval/bench/officeqa.py`, `AUDIT_DROPS`, reasons per uid; the audit read the question, the gold and the
parsed text, never a system output):
- Kept dev-007 (UID0019): the September 2016 bulletin prints the March 16, 2016 rates (114.0 yen per dollar, 1.41
  dollars per pound) next to the net options positions (-74 billion yen, 369 million pounds): |-649.12 - 520.29| = 1169.41, the gold.
- Dropped from the revision-2 list (11): UID0219 (BEA GDP), UID0122 (BLS CPI-U), UID0172 (USD/GBP rate), UID0010
  (Macrotrends USD/JPY), UID0165 (USD/JPY rate), UID0009 (agency history), UID0008 (budget release dates), UID0054
  (WHO pandemic date), UID0068 (43 U.S.C. 1331), UID0037 (payroll chart), UID0194 ("visual figure").
- Dropped among the 49 questions added by the 1980 extension (10): UID0173, UID0196, UID0210 (CPI deflators),
  UID0223 (World Bank/IMF GDP of Germany), UID0034 (NBER publication date; the bulletin lists title and authors only),
  UID0030 (local maxima of line plots), UID0031 (Chart TF-G; the text has only its index entry), UID0046 (chart on
  report page 21), UID0056 (saving-rate peak 1950-1990; the text gives no peak year), UID0035 (digit counts on one PDF
  page, which the parsed text does not delimit).
- Kept although keyword-flagged (in-bulletin): UID0071, UID0053, UID0042, UID0066, UID0110, UID0047, UID0073,
  UID0083, UID0115, UID0144, UID0161, UID0207; kept UID0065 (both productivity rates are in the bulletins' text).

Result: pool 85 (246 minus 118 with a pre-1980 bulletin, 22 with more than 3 bulletins, 21 audit drops); dev 10
(unshared bulletins), test 75.

## 3. Validity gates for pilots (fixed now, pass/fail only)

A pilot runs every system on the dev set of the benchmark. The benchmark goes to its formal run if all gates pass:

1. The build completes and `python -m eval.bench check --bench <name>` prints `ok`.
2. At least 95% of the corpus files ingest non-degraded for every local system (OmniRAG, RAGFlow, BM25).
3. For every system, the deterministic score of every pilot answer agrees with a manual check (a disagreement is a
   scorer bug, fixed before `scorer-freeze-1`, for all systems).
4. Full-read fits: for each full-read model, the share of test questions whose prompt fits is recorded; it decides
   only which questions enter that model's comparison (rule 1.5), never whether the benchmark is kept.
5. FinLongDocQA only (plan v2.1 item 4): the table headers of the 4 dev reports are read correctly by OmniRAG's ingest
   (year columns and the row-label column); if not, the header detection is fixed on dev and the gate is rechecked.

## 4. Systems and comparisons

| set | local systems (one repeat) | full-read (API, after the local runs, plan v2.2) |
|---|---|---|
| `bench_oolong_heldout`, `bench_databench_heldout` | OmniRAG (frozen version, commit recorded), RAGFlow, BM25 | Claude Haiku 5.5, GPT-6 Luna |
| `finlong_test` | same | Haiku, Luna (every report is 60K-195K o200k tokens, so both fit) |
| `officeqa_test` | same | Haiku, Luna on the questions whose corpus fits (77K-951K o200k tokens; 6 test questions have corpora of 742K-951K o200k tokens, which likely exceed 1M Claude tokens: "cannot run" where the API says so) |
| dev sets | OmniRAG while tuning; pilots of all systems for §3 | pilot only (§3 gate 4) |

Primary comparison per test set: OmniRAG vs each full-read model, and OmniRAG vs RAGFlow, on the common questions,
with McNemar's exact p and the bootstrap CI of the difference. Sonnet only on a subset if budget allows (reported as a
subset). The old `bench_oolong` / `bench_databench` numbers stay as reported (freeze-7, test-informed, disclosed);
the held-out sets are the clean evidence.

## 5. Benchmarks considered and not built (with reason)

| benchmark | status | reason |
|---|---|---|
| AIDABench (QA subset) | not built | P2 in plan v2; judge-scored; time |
| MuDABench | not built | PDF ingest of 100+ filings does not fit the GPU budget |
| AOE, Loong | not built | LLM-mapped or judge scores; secondary in `02_benchmarks.md` |
| OfficeQA questions with >3 or pre-1980 bulletins, or needing information outside the parsed text (21, listed in §2) | excluded by rule | full-read cannot hold >3 bulletins; oldest scans; external data, outside knowledge or chart-only values are outside a document QA system's scope |
| FinLongDocQA `text` questions | excluded by rule | not about numbers in tables (257 of 7,527) |

Any benchmark started and then abandoned after this registration is added here with the failed gate.
