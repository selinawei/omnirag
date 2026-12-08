# OmniRAG

**Verifiable agentic RAG over all of a team's files, on a local open model.**

Lixuan Wei · CS2680 (Harvard, Fall 2026) final project, product track ·
[blog post](docs/blog/index.md) · [poster](docs/poster/omnirag_poster.pdf) ·
[playground](playground/index.html)

A team inherits hundreds of files in many formats (spreadsheets, databases, PDFs, Word documents, slides, charts,
exports in formats nobody planned for) and the files have to stay on its own machines. The two usual ways to ask
questions over them both break once the material gets long. Handing everything to a cloud long-context model loses
accuracy as the context grows, and the data leaves the machine. Local chunked RAG retrieves a few text chunks, so
any question that needs many records (count, sum, compare) never sees most of them.

OmniRAG stores every file by its structure and lets an agent work over it:

1. **Structured ingest.** Tables, spreadsheets, databases and tables inside documents become SQL tables. Text becomes
   chunks for hybrid search (BM25 + Qwen3-Embedding, RRF). Charts are read into data tables by the vision model.
   A format with no built-in reader gets a parser written by the model and run in a sandbox (`omnirag/parsergen`).
   Every source gets a *source card* computed from the data (rows, columns, units, date coverage, caveats).
2. **Agentic retrieval.** A tool-calling agent reads the source cards, writes SQL, searches text, calls a calculator,
   and hands sub-questions to research sub-agents. Every fact it uses carries an evidence ID.
3. **Two-layer verification.** A numeric verifier that never sees the draft recomputes every number from the
   evidence. A text check tests every cited sentence. Claims that fail are fixed or marked unverifiable.

Everything (ingest, answer, verification) runs on one local model, Qwen3.6-35B-A3B on a single 32 GB GPU.

## Main results

Accuracy judged by GPT-6.1 Terra (fixed rubric, `eval/scoring.yaml`); one repeat on the frozen system
(`eval-freeze-8`, freeze-7 for the mixed-format set). Questions a system cannot run (context overflow, unreadable
format) are left out of that comparison, never scored as wrong. Paired tests, the losses and every run are in the
[blog post](docs/blog/index.md) and [`RUNS.md`](RUNS.md).

| set (questions) | OmniRAG | Claude Haiku 5.5 full read | GPT-6 Luna full read | LlamaIndex text-to-SQL | RAGFlow | BM25 RAG |
|---|---|---|---|---|---|---|
| Mixed formats, team folder (80 common) | **0.88** | **0.88** | 0.75 | not run | 0.40 | 0.30 |
| OOLONG, 32K–512K tokens (75) | **0.97** | 0.52 | 0.52 | 0.76 | 0.20 | 0.25 |
| DataBench, full real tables (91) | **0.84** | 0.76 | 0.73 | 0.80 | 0.31 | 0.30 |
| Synthetic large team folder (60) | 0.42 | **0.52** | 0.37 | 0.13 | 0.27 | 0.23 |
| FinLongDocQA, one annual report per question (100) | 0.51 | **0.71** | **0.71** | 0.37 | 0.40 | 0.31 |
| OfficeQA, Treasury bulletins (54) | 0.28 | **0.75** (48 fit) | 0.66 (53 fit) | 0.13 | 0.19 | 0.09 |

OmniRAG vs. Haiku, paired per question: OOLONG 34 wins / 0 losses (p < 0.001), DataBench 13 / 6 (p = 0.17). The
last three rows are where OmniRAG loses. FinLongDocQA and OfficeQA ask for a number inside one report that a cloud
model can read whole; on FinLongDocQA most misses are false refusals from a date-coverage metadata bug. On the large
synthetic folder the agent queries the main table and misses same-kind records kept in other files. Every answer
is in `analysis/<label>/raw.json`.

Cost per 1,000 OOLONG questions in batch (GPU rented at RunPod's $0.72/h for an RTX PRO 4500; 822 questions/hour at
concurrency 16): OmniRAG $0.88, Haiku $4.43, Luna $2.60 (`analysis/cost_freeze8.json`).

## Try it

### 1. Playground (no install)

Open [`playground/index.html`](playground/index.html) in a browser. It replays recorded runs over three folders of
files (a mixed-format team folder, OOLONG, and formats OmniRAG had never seen): what each file became after ingest,
every agent step on a timeline, the answer with each claim's verification status, and what full read and RAGFlow
answered. Nothing is generated in the browser. `demo/omnirag_demo.html` is the two-minute poster demo (one question,
three systems).

### 2. Run it on your own files

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/); an OpenAI-compatible chat endpoint whose model
supports tool calling (vLLM, llama.cpp server, Ollama, or a hosted API) and an embeddings endpoint. Docker is optional:
it is only needed to run generated parsers for unseen formats.

```bash
uv sync
export OMNIRAG_BASE_URL=http://127.0.0.1:8000/v1   # your server
export OMNIRAG_MODEL=<chat model id>
export OMNIRAG_EMBED_MODEL=<embedding model id>
export OMNIRAG_API_KEY=<key>                      # any non-empty string if the server has no auth
bash examples/quickstart/run.sh ingest            # ingests examples/quickstart/files (or pass a directory)
bash examples/quickstart/run.sh ask "What was the total revenue in USD from Gadgets across both regions?"
bash examples/quickstart/run.sh serve             # web UI on http://127.0.0.1:8080
```

The answer cites the rows it used (`[row:sales:3]`), and `-v` on `ask` prints every step. The script only sets the
two endpoints with `--set`; the CLI itself is:

```
omnirag ingest <dir> --index <dir>                # build or update the index (unchanged files are skipped)
omnirag watch  <dir> --index <dir>                # keep the index in sync with a folder
omnirag ask "<question>" --index <dir> [--mode fast|thorough] [-v]
omnirag serve --index <dir> [--port 8000]         # web UI + REST API (ui/)
omnirag trace <trace.jsonl>                       # print a run as a span tree
```

Every model, limit and switch is in [`configs/default.yaml`](configs/default.yaml); profiles in `configs/` overlay it
(for example `--profile ablation_no_agentic`), and `--set key=value` overrides one key. See
[`configs/README.md`](configs/README.md).

### 3. The setup behind the reported numbers

| part | where | version |
|---|---|---|
| answer, vision and verifier model | course cluster, 1× NVIDIA RTX PRO 4500 Blackwell 32 GB, 8 cores, ~30 GB RAM | `nvidia/Qwen3.6-35B-A3B-NVFP4` on vLLM 0.34.0, 64K context, FP8 KV cache, prefix caching ([`ops/serve/qwen36_vllm.env`](ops/serve/qwen36_vllm.env)) |
| embeddings | Apple M1 Pro (CPU/MPS) | `Qwen/Qwen3-Embedding-0.6B` via `omnirag.serve.embed_server` (`uv sync --extra embed`) |
| parser sandbox, RAGFlow | Apple M1 Pro, Docker (OrbStack) | [`ops/sandbox/`](ops/sandbox/), RAGFlow `v1.0.0` ([`ops/ragflow/`](ops/ragflow/)) |
| other baselines | same local model | BM25 RAG (ours), LlamaIndex 0.14.26, LightRAG 1.5.8 (`uv sync --extra baselines`) |
| full-read baselines, judge | course API (OpenAI-compatible) | Claude Haiku 5.5, GPT-6 Luna (Claude Sonnet 5.5 and GPT-5 mini on some sets); judge GPT-6.1 Terra |
| clients | MacBook Air, Apple M1 Pro | Python 3.12, dependencies pinned in `uv.lock` |

The scripts in `ops/` that start the GPU job, tunnels and remote servers (`gpu.sh`, `m1.sh`, `m1_embed.sh`,
`m1_ragflow.sh`, `ops/remote/`) are specific to that cluster and those two laptops. On other hardware, serve the same
model with the vLLM arguments above and point `endpoints.local_answer` / `endpoints.local_embed` at it.

## Reproduce the evaluation

```bash
# 1. Build the test sets into data/corpora (gitignored). Questions and gold answers are committed in eval/.
uv run python -m eval.corpus_gen build-all                       # synthetic team folders (core_easy/hard/large + dev)
uv run python -m eval.public build                               # FinanceBench, TAT-QA, BIRD, ChartQA samples
uv run python -m eval.bench build --bench oolong_clean databench_clean finlongdocqa officeqa
uv run python -m eval.allformat build                            # unseen formats (40 questions, 8 formats)

# 2. Run a system over a set, then score it (judge key needed for the free-text answers).
uv run python -m eval.run --set bench_oolong_heldout --system omnirag --repeats 1 --label T8_oolong_omnirag
uv run python -m eval.score --label T8_oolong_omnirag            # writes analysis/T8_oolong_omnirag/raw.json

# 3. Recompute every reported number and the figures from analysis/*/raw.json (needs the corpora from step 1).
uv run python ops/results_page/story_numbers.py                  # analysis/story_numbers.json
uv run python ops/blog_figures.py                                # docs/blog/*.svg
bash analysis/prelim/run_all.sh                                  # preliminary coverage analysis (needs the indexes)
```

Systems: `omnirag`, `bm25rag`, `ragflow`, `ragflow_agentic`, `llamaindex_vector`, `llamaindex_sql`, `lightrag`,
`fullread`. The label of every run, its set, system, profile, client machine, freeze tag and spend are logged in
[`RUNS.md`](RUNS.md); the protocol (freezes, dev vs. held-out test, judging) is in
[`docs/preregistration.md`](docs/preregistration.md).

Raw measurements: `analysis/<label>/raw.json` holds one record per question and repeat (answer, correctness, judge
verdict, tokens, latency, tool calls) for every run reported. Run traces and indexes (`runs/`, `data/`) are not
committed because of their size.

The blog figures `docs/blog/figNN-*.webp` were drawn by hand for the poster. `ops/blog_figures.py` redraws each data
figure as `docs/blog/figNN-*.svg` from the committed data below. Labels like `T8_oolong_omnirag` mean
`analysis/<label>/raw.json`; the script column names the function in `ops/blog_figures.py`.

| figure or number | data | script |
|---|---|---|
| blog fig02, preliminaries | `H_oolong_fullread_{haiku,luna}`, `B_oolong_ragflow`, `B_databench_ragflow`, `P4_*`; `analysis/prelim/out/` | `fig02_preliminaries` |
| blog fig05, mixed formats | `story_numbers.json` `modality.core` (from `F7_core_omnirag`, `F_core_*`) | `fig05_mixed_formats` |
| blog fig06, OOLONG by length | `T8_oolong_omnirag`, `H_oolong_{fullread_haiku,fullread_luna,bm25rag,ragflow}` | `fig06_length` |
| blog fig07, verification | `T8_{oolong,databench}_omnirag`, `F7_core_omnirag`, `H_*_ragflow`, `F_core_ragflow`; `analysis/E4_injected_errors/results.jsonl` | `fig07_verification` |
| blog fig08, unseen formats | `story_numbers.json` `allformat_cmp` (from `AF_allformat_*`, `allformat_fullread_haiku`) | `fig08_unseen_formats` |
| blog fig09, cost | `analysis/cost_freeze8.json`, `TP7_core_c16/throughput.json`, `F_core_fullread_{haiku,luna}` | `fig09_cost` |
| blog fig10, ablation | `F7_core_omnirag`, `F7_abl_no_two_paths`, `F7_abl_no_agentic`; `story_numbers.json` `verification_replay_ragflow` (`VA_*`) | `fig10_ablation` |
| blog fig11, open models | `B_{oolong,databench}_omnirag[_<model>]`, `B_*_fullread_{haiku,luna,sonnet}` | `fig11_models` |
| blog fig12, large sources | `story_numbers.json` `modality.core.fullread_overflow`, `F_core_fullread_{haiku,luna}` | `fig12_large_sources` |
| preliminary coverage (RAGFlow 13% → 1.3%) | `runs/` traces, record stores | `analysis/prelim/` → `analysis/prelim/out/` |
| throughput and cost | `analysis/TP8_*`, vLLM metrics | `ops/throughput.sh`, `ops/vllm_metrics.py` |

## Repository layout

```
omnirag/          the system: ingest/ (readers, cards, SQL store), parsergen/, retrieve/, agent/, verify/, llm/, server.py, cli.py
configs/          default.yaml and the ablation / control profiles
eval/             question sets and gold (data/, gold/), set builders (corpus_gen/, public/, bench/, allformat/),
                  baselines (systems/), run.py, score.py, judge.py, stats.py
analysis/         raw measurements per run label, story_numbers.json, cost_freeze8.json, prelim/
ops/              serving and job scripts, story_numbers.py and the figure script
playground/, demo/, ui/   recorded-run playground, poster demo, live web UI for `omnirag serve`
docs/             blog post (blog/), poster, pre-registration of the test sets, known limitations
tests/            1,800+ unit and integration tests (`uv run pytest`)
```

Some code comments cite design notes and plans (`SYSTEM_DESIGN`, `docs/plans/`) that are kept in the private
development repository; the code and this README do not depend on them.

## Datasets and licenses

Test sets derived from public datasets keep their licenses; sources, pinned revisions and attributions are in
[`eval/public/LICENSES.md`](eval/public/LICENSES.md) and the docstrings of `eval/bench/*.py` (OOLONG, DataBench /
SemEval-2025 Task 8, FinLongDocQA, OfficeQA under CC BY-SA 4.0). Documents are downloaded and rebuilt locally, never
redistributed. The synthetic team folders are generated by `eval/corpus_gen` from a fixed seed.

## AI use

The code, experiments and most documents were written with Claude Code (Claude Opus) under my direction. I chose
the problem and the design, made every go/no-go decision on experiments and claims, and checked the numbers that
are reported. The blog post's last section describes what was delegated, where the AI helped, where it misled me and
how that was caught, and what it cost.
