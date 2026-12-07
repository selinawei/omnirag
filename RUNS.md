# Runs

Every evaluation run: label, commit, configuration, machine, and what it measures. Outputs are in `runs/<label>/`
(gitignored; `manifest.json` records the commit, config fingerprint, profiles and hardware), and scores are in
`analysis/<label>/`.

## Freeze 1 (2026-11-28): tag `eval-freeze-1`

The code, prompts, configs and question sets are frozen at the tag. A later fix gets a new tag. Only the runs that
the fix affects are repeated, and both tags are listed here.

**Hardware:**
- Answer model: `nvidia/Qwen3.6-35B-A3B-NVFP4` on vLLM, one RTX PRO 4500 (cluster job), served as `omni-answer`
  through an SSH tunnel.
- Embedding model: `Qwen3-Embedding-0.6B` on the M1 Pro (CPU), port 30010.
- Core runs execute on the MacBook Air. Core corpora use only built-in formats, so parser generation is never needed
  there; the Air has no Docker sandbox.
- All-format runs execute on the M1 Pro, which has the Docker sandbox `omnirag-sandbox:1`.

**No API key yet** (user decision 2026-11-28):
- Text verification uses the same-family local fallback.
- Scoring is `--no-judge`, which is a lower bound.
- The full-read reference, the judge, the cross-family verifier and API mode are run later, on the same frozen code.

### Validation of Tasks 33–34 (before the all-format runs)

| label | machine | set | system | repeats | notes |
|---|---|---|---|---|---|
| V1_dev_formats | M1 Pro | dev_formats | omnirag | 1 | fresh ingest, `paths.index_dir=data/index_v1` |
| V2_dev_formats | M1 Pro | dev_formats | omnirag | 1 | fresh ingest, `paths.index_dir=data/index_v2` |

### Full evaluation

| label | machine | set | system / profile | repeats | measures |
|---|---|---|---|---|---|
| F_core_omnirag | Air | core (100) | omnirag | 3 | Table 1, Figure 1 |
| F_core_bm25rag | Air | core (100) | bm25rag | 3 | Table 1 baseline |
| F_core_ragflow | M1 Pro | core (100) | ragflow (naive) | 1 | Figure 1 open-source comparison (more repeats if GPU time allows) |
| F_abl_no_two_paths | Air | core_easy, core_hard (60) | omnirag, `ablation_no_two_paths` | 1 | Table 3 |
| F_abl_no_agentic | Air | core_easy, core_hard (60) | omnirag, `ablation_no_agentic` | 1 | Table 3 |
| F_abl_no_verification | Air | core_easy, core_hard (60) | omnirag, `ablation_no_verification` | 1 | Table 3 |
| F_all_omnirag_i1 | M1 Pro | allformat (40) | omnirag, `paths.index_dir=data/index_f1` | 1 | Table 2, ingest 1 |
| F_all_omnirag_i2 | M1 Pro | allformat (40) | omnirag, `paths.index_dir=data/index_f2` | 1 | Table 2, ingest 2 |
| F_all_omnirag_i3 | M1 Pro | allformat (40) | omnirag, `paths.index_dir=data/index_f3` | 1 | Table 2, ingest 3 |
| F_abl_no_parsergen | M1 Pro | allformat (40) | omnirag, `ablation_no_parsergen` | 1 | Table 3 |

**How these numbers are compared:**
- Parser generation varies between ingests (`docs/LIMITATIONS.md`). Table 2 therefore reports the mean over three
  independent ingests, with the per-ingest range, rather than repeats over one index.
- The ablations are compared with the same 60 questions taken from `F_core_omnirag`.

**Waiting for `OPENROUTER_API_KEY`:**
- `F_core_fullread`.
- Judge scoring of every label above.
- E9: judge agreement with the human spot check.
- E4 with a cross-family verifier.
- API mode.

### Model swap (local, user request 2026-11-28)

This shows that the system runs on answer models from other vendors and series without code changes.

- **Same index for every model.** The index is built once with Qwen3.6-35B-A3B at `eval-freeze-1`. Each alternative
  model is served on the same port under the same served name `omni-answer`, so the ingestion fingerprint, the source
  cards, the parsers and the index are identical for every model; only the answering roles change model. Those roles
  are router, planner, research, reflection, numeric verifier, and the text-check fallback.
- **Family recorded per run.** `endpoints.local_answer.family` is overridden to the served model's family.
- **Actual model recorded.** The `--hardware` note names the actual served model, so the manifest records it. Each
  run is also listed below with the model.

| label | model (vendor) | sets | machine |
|---|---|---|---|
| M_qwen36 | Qwen3.6-35B-A3B NVFP4 (Alibaba): reference on the same frozen index | dev, dev_public | Air |
| M_qwen38 | Qwen3.8-27B NVFP4 (Alibaba, other series, dense) | dev, dev_public | Air |
| M_gptoss | gpt-oss-20b (OpenAI) | dev, dev_public | Air | 
| M_gemma4 | Gemma 4 (Google); checkpoint per research/R7 | dev, dev_public | Air |

**What is compared:**
- accuracy (`--no-judge` lower bound);
- abstentions;
- verification outcomes;
- tool-call validity (`process.md`);
- latency.

The API models come later (TODO.md).

### Small-model swap (user request 2026-11-29)

This shows how the system degrades on weaker hardware, with about 8B and 3–4B answer models
(`research/R8_small_local_models.md`). The setup matches the model swap above: same frozen index, served as
`omni-answer`, dev + dev_public, one repeat, `--concurrency 4`, family recorded per run.

**Sampling follows each model card, at the user's request.** The frozen setting is temperature 0. Every vendor
here recommends sampling, so the card's values are sent through `endpoints.local_answer.extra_body`; a config
override, with no code change. The values go on every call to the endpoint. Qwen3.5 gets its thinking-mode
values, because the answer loop runs with thinking on. Its structured JSON calls run with thinking off, and those
calls get the same values too.

These runs therefore differ from `M_*` in two ways, model size and decoding. Comparisons between them say so.

Context lengths:
- Qwen3.5 and Granite: 131072, per their cards.
- Bolt: 65536, which is the model's own limit.

Chain: `ops/small_chain.sh`. The server configs are in `ops/serve/`:
`qwen35_9b_vllm`, `granite42_8b_vllm`, `qwen35_4b_vllm`, `bolt_e4b_vllm`.

| label | model (vendor) | size tier | sampling (card) |
|---|---|---|---|
| S_qwen35_9b | Qwen3.5-9B BF16 (Alibaba) | 8B | T 1.0, top_p 0.95, top_k 20, presence 1.5 |
| S_granite42_8b | Granite-4.2-8B FP8 (IBM) | 8B | T 1.0, top_p 0.95 |
| S_qwen35_4b | Qwen3.5-4B BF16 (Alibaba) | 3–4B | T 1.0, top_p 0.95, top_k 20, presence 1.5 |
| S_bolt_e4b | Nemotron-3.5-Bolt-E4B BF16 (NVIDIA, Gemma 4 E4B base) | 3–4B | T 1.0, top_p 0.95, top_k 64 |

**On a laptop (`D_*`).** This measures the latency a user sees on their own machine. Everything runs on the
M1 Pro (32 GB):
- Model: the official Granite-4.2-8B GGUF Q4_K_M, served by llama.cpp b12774 `llama-server`. Settings: Metal,
  `--jinja`, 64K context, q8_0 KV cache, one slot, `--cache-reuse 256`. llama.cpp is used because it enforces
  `response_format` JSON schemas the way vLLM does; mlx-lm ignores them.
- Embeddings run on the same machine.
- The eval client runs there too, through `ops/m1.sh run`.
- The question set is the first 5 dev questions, one repeat, `--concurrency 1`, with the card's sampling.

**How it is wired:**
- A spare endpoint, `openrouter_answer`, is pointed at the local server (`kind: local`, timeout 3600 s,
  `max_concurrency 1`).
- The answer-time roles move to it: answer, router, planner, reflect, verifier_num, memory. Vision stays on
  `local_answer`.
- Moving planner also changes the source-card endpoint, so the ingestion fingerprint changes. The run therefore uses
  its own index root, `data/index_device/`. It holds a copy of the frozen `dev@500e0e75` stored under the new
  fingerprint name. Copying the index means no re-ingest, and the frozen index is never touched.
- The full override list is in RUNS.md's log row.

**Fingerprint change.** The fingerprint includes the endpoint's base URL, so changing the port gives a new name. A
first attempt hit this after a port change and was stopped before it wrote anything that mattered.

**No model servers on the MacBook Air.** It is the user's working machine. One attempt there was stopped because it
made the machine unusable.

| label | machine | model | set |
|---|---|---|---|
| D_granite42_8b_m1 | M1 Pro 32 GB (llama.cpp, Metal) | Granite-4.2-8B Q4_K_M | dev, first 5 |

## Freeze 2 (2026-11-30): tag `eval-freeze-2`, course API runs

The course API key arrived on 2026-11-30 (`api.cs2680.com`, one key for OpenAI, Anthropic and Google models). It
is read from `~/.config/omnirag/cs2680_fp.key` into `OMNIRAG_COURSE_KEY`; it is not in the repository.

**What the API is used for.** The story needs three things the local runs cannot give:
- **The frontier full-read reference.** It is the comparison the proposal's main hypothesis is stated against.
- **Judge grading of the answers the rules cannot score.** Every system is graded the same way, including full-read,
  whose answers are free text.
- **Claim-level support on real answers.** This comes from the same scoring pass, with no new system runs.

**What it is not used for:**
- API answer models and API mode. The product runs locally, and the 8 open models already show that it does not
  depend on one model.
- A cross-vendor text verifier. A text check through an API would send the files to the cloud; the frozen system
  checks text with the local model.

**Code change (tag `eval-freeze-2`).** Only the full-read baseline and the scorer's command line change. Elsewhere the
only change is the full-read prompt (`configs/default.yaml` and its default in `omnirag/config.py`), which only
full-read reads. The ingestion fingerprint stays `500e0e75`, so no existing run or index is affected. The tag was
moved once, before any freeze-2 result was kept, to include the cached layout below.
- `eval/systems/fullread.py` sends the corpus images as images, the way a multimodal chat assistant reads an
  uploaded folder. Before the change, 17 core questions had their key evidence only in images.
- The message layout also changes, so that the course API's Anthropic proxy reuses the cached corpus across the
  questions of a corpus:
  - the system message holds the instructions and the corpus text, as one block marked `cache_control`;
  - the user message holds the images, then the question.

  On 2026-11-30 a user-message prefix was never reused across different questions, while this system block was
  (cost $0.0018 instead of $0.020 on a 8k-token test). The full-read prompt's sentence about where the files are
  changed to match (`baselines.fullread_prompt`, used only by full-read).
- `eval.score` accepts `--override`, so the judge endpoint can point at the course API.

**Models and prices.** Prices were measured from `usage.cost` on 2026-11-30.

| role | model | $/M input | cached input | output |
|---|---|---|---|---|
| full-read | claude-sonnet-5.5 (1M context) | 2.00 (cache write 2.50) | 0.20 | 10.00 |
| judge | gpt-6.1-terra | 1.25 | 0.125 | 5.00 |

The judge comes from a different vendor than the answer model (Qwen) and the full-read reference (Anthropic).

**Script.** Use `ops/api_runs.sh fullread` and `ops/api_runs.sh score LABEL...`.
- The full-read run uses concurrency 1 and takes one corpus at a time, so the prompt cache is hit.
- Its run cap is $50.
- BIRD's SQLite corpus (57 MB) is far larger than any context window, so those 10 questions end as
  `context_overflow` with no call.

| label | machine | set | system | repeats | measures |
|---|---|---|---|---|---|
| F_core_fullread | Air (API client) | core (100) | fullread, claude-sonnet-5.5 | 1 | Table 3 frontier reference |

A first start of `F_core_fullread` used the earlier layout, with the corpus in the user message. It was stopped after
5 questions because no question hit the cache (about $0.70 each, $3.5 in total). Its directory was set aside as
`runs/F_core_fullread_uncached`, and the label was started again under the final layout.

## Log

Rows are added as runs finish: label, start (UTC), commit, outcome.

Disk: shared `/scratch` had 40 GB free (97% used) on 2026-11-28. The swap models are therefore downloaded one at a
time with `bash ops/gpu.sh cpusetup <config>` and deleted from `/scratch/$USER/hf` after their run. Serving configs:
`ops/serve/qwen38_vllm.env`, `gptoss20b_vllm.env`, `gemma4_vllm.env`.

| label | start (UTC) | commit | outcome |
|---|---|---|---|
| V1_dev_formats | 2026-11-28 17:51 | eval-freeze-1 | 5/8 strict (`--no-judge`). Parsers: ics, srt, vcf passed; bib failed checks (plain text) |
| V2_dev_formats | 2026-11-28 (after V1) | eval-freeze-1 | 4/8 strict. Parsers: bib, srt, vcf passed; ics partial / plain text |

Validation reading: 3 of 4 formats got a full parser in each ingest; which format fails changes between ingests
(E8: 4/8 strict). This is the variance that Table 2 reports over three ingests; no regression from Tasks 33–34.
The all-format chain (i1, i2, i3, then `ablation_no_parsergen`) runs in tmux `fp-F_all` on the M1 Pro; the Air
labels run through `ops/air_chain.sh`, which resumes after a GPU job ends.
| F_core_omnirag | 2026-11-28 18:3x (ingest), answers 13:36–17:54 local | eval-freeze-1 | done: 300 results, 6 context-overflow errors (final). `--no-judge` 0.670 (CI 0.587–0.747), rep sd 0.01; 49 answers need the judge |
| F_core_bm25rag | 2026-11-28 22:54 UTC | eval-freeze-1 | done: 300 results. `--no-judge` 0.273 (CI 0.19–0.36) |
| F_abl_no_two_paths | 2026-11-28 23:25 UTC | eval-freeze-1 | rep 1: 0.317 (60 q) |
| F_abl_no_agentic | 2026-11-29 03:33 UTC | eval-freeze-1 | rep 1: 0.233 |
| F_abl_no_verification | 2026-11-29 04:05 UTC | eval-freeze-1 | rep 1: 0.833 (full system on the same 60: reps 0.767 / 0.717 / 0.733) |
| F_all_omnirag_i1 | 2026-11-28 20:01 UTC | eval-freeze-1 | 0.200 (40 q) |
| F_all_omnirag_i2 | 2026-11-29 | eval-freeze-1 | 0.375 |

**Ruling (2026-11-29): ablations go to 3 repeats.** `ablation_no_verification` scored above the full system. The
switch only skips the verify stage; the draft path is identical, and in `F_core_omnirag` verification changes
paired accuracy on these 60 questions by +0.017 (draft → final). 15 of the 60 questions have mixed outcomes across
the full system's repeats, so one repeat cannot separate the systems. Each ablation label is resumed with
`--repeats 3` (same label; eval.run adds reps 2–3). Cost: about 3 GPU hours on the Air.

**Ruling (2026-11-29): F_all_omnirag_i1 is invalid; replaced by F_all_omnirag_i4.** GPU job 23816 reached its
6-hour limit during ingest 1. Parser generation for parquet and pptx then failed with `llm_error` (the endpoint
was down for longer than the client's retries, about 10 minutes), so those corpora were empty. This is an
infrastructure failure, not a parser-generation outcome. Ingest 3 was running when job 23885 timed out; it was
stopped and set aside (`data/index_f3_aborted_gpu_outage`, `runs/F_all_omnirag_i3_aborted_gpu_outage`) and started
again from scratch. Table 2 uses i2, i3 and i4. From here on, GPU jobs for the Qwen3.6 runs ask for 12 hours
(the partition allows 14 days), so that no ingest crosses a job boundary; the job is released when the runs end.
Before a label is scored, its trace is checked for `llm_error` parser outcomes.
The `ablation_no_two_paths` ingest (indexes `core_*@5bfa4c45`) also overlapped the first timeout: one image
(`LNG-EGRET_eval_curve.png`) has no vision description (`LLMError` in the ingest trace). Every other degraded
source there is a card reply cut at `cards.max_tokens` (the main index has these too). Kept, with this note: one
image cannot account for the gap to the full system.
| F_all_omnirag_i3 | 2026-11-29 05:5x UTC | eval-freeze-1 | 0.450; no `llm_error` |
| F_all_omnirag_i4 | 2026-11-29 (after i3) | eval-freeze-1 | 0.450; no `llm_error`. Resumed once after the Air–M1 link dropped (questions only; ingest complete) |
| F_abl_no_parsergen | 2026-11-29 | eval-freeze-1 | 0.125 (all-format mean over i2–i4: 0.425) |
| F_abl_* (3 repeats) | 2026-11-29 | eval-freeze-1 | no_two_paths 0.289, no_agentic 0.228, no_verification 0.772 (rep range 0.733–0.833); full system on the same 60: 0.739 |
| F_core_ragflow | 2026-11-29 13:07 UTC | eval-freeze-1 | `--no-judge` 0.36 (CI 0.27–0.46), 1 repeat. The 10 BIRD questions are errors that count as wrong: the corpus is 4 SQLite databases, which RAGFlow does not ingest (`unsupported: record`), so its dataset is empty and RAGFlow refuses to create a chat (`doesn't own parsed file`); a rerun gave the same result |
| M_qwen36 | 2026-11-29 13:05 UTC | eval-freeze-1 | dev 15/20, dev_public 1/4 (`--no-judge`) |

Disk (2026-11-29): shared `/scratch` is full (1.7 GB free, filled by other users). Qwen3.6 and gpt-oss stay in
`/scratch/$USER/hf`; Qwen3.8 and Gemma 4 are downloaded inside the GPU job to the node's `/local_scratch/$USER/hf`
(NVMe, owner-only, per handout/cluster.md) and deleted before the job ends.
| M_gptoss | 2026-11-29 15:2x UTC | eval-freeze-1 | gpt-oss-20b: dev 12/20 (7 abstentions), dev_public 3/4, no errors (`--no-judge`). Cites with 【】 brackets (its own convention) |
| M_qwen38 | 2026-11-29 | eval-freeze-1 | Qwen3.8-27B NVFP4: dev 17/20 (4 abstentions), dev_public 3/4, no errors (`--no-judge`) |
| M_gemma4 | 2026-11-29 | eval-freeze-1 | Gemma 4 26B-A4B NVFP4: dev 17/20 (6 abstentions), dev_public 2/4; 1 context overflow (49152-token window) |

Model swap summary (`--no-judge`, 24 questions, same frozen index, no code change):

| model | correct | abstained | errors | latency mean / p50 (s) | tool calls / q |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (reference) | 16/24 | 4 | 0 | 198 / 149 | 29.8 |
| gpt-oss-20b | 15/24 | 7 | 0 | 127 / 80 | 26.5 |
| Qwen3.8-27B (dense) | 20/24 | 4 | 0 | 389 / 255 | 49.2 |
| Gemma 4 26B-A4B | 19/24 | 6 | 1 | 73 / 47 | 22.3 |

GPU job 23937 released 2026-11-29 after the swap runs; `/local_scratch/$USER/hf` deleted first.
| S_qwen35_9b | 2026-11-29 22:59 UTC | eval-freeze-1 | 3 repeats: 14 / 16 / 15 of 24 (`--no-judge`), 7.3 abstentions per repeat |
| S_granite42_8b | 2026-11-29 23:41 UTC | eval-freeze-1 | 3 repeats: 16 / 19 / 12. In rep 3, 4 questions first ended with `endpoint_down_during_answer`: the Air's SSH tunnel to the GPU dropped, while the vLLM server stayed up. They were rerun on resume |
| S_qwen35_4b | 2026-11-30 00:44 UTC | eval-freeze-1 | 3 repeats: 9 / 11 / 13. In rep 2 the Air's forward to the M1 embedding server dropped (4 errors, rep 3 not started). Both were filled on resume. Since then `ops/small_chain.sh` checks both links before each run, and resumes up to 3 times |
| S_bolt_e4b | 2026-11-30 01:19 UTC | eval-freeze-1 | 3 repeats: 10 / 6 / 8. 19 abstentions per repeat, often after 0 tool calls (8.6 tool calls per question). The model gives up rather than searching |
| D_granite42_8b_m1 | 2026-11-30 03:2x UTC | eval-freeze-1 | M1 Pro, llama.cpp: 4/5 correct, mean 1,094 s per question (range 520–1,919). The same 5 questions on GPU vLLM (rep 1): 4/5, mean 304 s. The first call is cold (6–8k tokens, 45–80 s); prefix-cache hits take 7–10 s |

Small-model summary. All runs are scored `--no-judge` on dev + dev_public (24 questions), on the same frozen index.
The `M_*` runs use temperature 0; the `S_*` runs use each model card's sampling.

| model | tier | repeats | correct (per repeat) | mean | abstained | latency mean / p50 (s) | tool calls / q |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 27B dense | 1 | 20 | 0.83 | 4 | 389 / 255 | 49.2 |
| Gemma 4 26B-A4B | MoE (4B active) | 1 | 19 | 0.79 | 6 | 73 / 46 | 21.4 |
| Qwen3.6-35B-A3B (reference) | MoE (3B active) | 1 | 16 | 0.67 | 4 | 198 / 149 | 29.8 |
| gpt-oss-20b | MoE | 1 | 15 | 0.62 | 7 | 127 / 80 | 26.5 |
| Granite-4.2-8B FP8 | 8B | 3 | 16 / 19 / 12 | 0.65 | 8.0 | 501 / 401 | 33.2 |
| Qwen3.5-9B | 8B | 3 | 14 / 16 / 15 | 0.62 | 7.3 | 303 / 208 | 30.6 |
| Qwen3.5-4B | 3–4B | 3 | 9 / 11 / 13 | 0.46 | 8.3 | 248 / 138 | 37.1 |
| Nemotron-3.5-Bolt-E4B | 3–4B | 3 | 10 / 6 / 8 | 0.33 | 19.0 | 44 / 31 | 8.6 |

GPU job 24135 was released on 2026-11-30 after the fill-in runs; `/local_scratch/$USER/hf` was deleted first. The
llama-server on the M1 Pro was stopped after `D_granite42_8b_m1`.

### Course API runs (freeze 2)

| label | start (UTC) | commit | outcome |
|---|---|---|---|
| F_core_fullread | 2026-11-30 | eval-freeze-2 | Claude Sonnet 5.5, 1 repeat, $7.21. 80 questions answered: judged 0.89 on them. It has no 100-question total: the scorer's 0.71 counts the 20 overflows as wrong, but they could not run, so the proposal reports full-read on the 80 only (core_easy 0.90, core_hard 0.83, TAT-QA 0.90, ChartQA 1.00). 20 `context_overflow`: FinanceBench is 1.31M tokens (measured on a 10% slice) and BIRD about 6.4M, both above the 1M context. The FinanceBench requests first failed at the proxy (HTML error page, nothing billed), so the run was resumed with `fullread.max_input_tokens=900000` and `--force-mixed`. The chars/4 estimate then stops them before any call; the 60 finished questions were estimated under 200k, so the threshold does not touch them |
| judge scoring | 2026-11-30 | eval-freeze-2 | Every label was re-scored with GPT-6.1 Terra (`ops/api_runs.sh score`), about $14 in total. Core: OmniRAG 0.77, full-read 0.71, RAGFlow 0.38, BM25 RAG 0.29. Ablations (60): full system 0.79, no_two_paths 0.33, no_agentic 0.27, no_verification 0.83. All-format: mean of i2–i4 0.51, no_parsergen 0.15. Model swap: see `analysis/M_*`, `S_*`. RAGFlow and the all-format runs were copied from the M1 Pro first (`runs/` is not synced) |

| F_core_fullread_haiku | 2026-12-01 | eval-freeze-2 | Claude Haiku 5.5 (1M context), the same setup as F_core_fullread (`ops/api_runs.sh fullread` with `FULLREAD_MODEL`, `LABEL`, prices $0.10/M input, $0.01/M cached, $0.50/M output, `fullread.max_input_tokens=900000` from the start), $0.40. Judged 0.84 on the 80 runnable questions: core_easy 0.80, core_hard 0.80, TAT-QA 1.00, ChartQA 0.90; abstention 18/18 with no false refusals; mean latency 10 s; about $0.005 per question with cache hits. OmniRAG minus Haiku on the same 80 is −3.8 pts, paired bootstrap 95% CI −12.9 to +5.4. 20 `context_overflow`, as with Sonnet |
| F_core_fullread_luna | 2026-12-01 | eval-freeze-2 | GPT-6 Luna (922K context; an earlier, cheaper tier than GPT-6.1/6.2, same price as Haiku 5.5), the same setup with `FULLREAD_FAMILY=openai` (plain system string), `fullread.max_input_tokens=850000`, $1.34 ($0.017 per question; no cache hits on this proxy for GPT). Judged per benchmark: core_easy 0.67, core_hard 0.63, TAT-QA 1.00, ChartQA 1.00 (synthetic numeric questions 0.62 / 0.47); abstention precision 1.00, recall 0.83 on the 18 traps of those four; mean latency 7 s. 20 `context_overflow`, as with Sonnet and Haiku. Image check before the run: GPT-6 Luna, Gemini 3.8 Flash, Gemini 3.1 Pro, Claude Sonnet 5, GPT-6 Sol and Grok 4.7 all read a test image (reasoning models need a large `max_tokens`) |
| F_core_fullread_gpt5mini | 2026-12-01 | eval-freeze-2 | GPT-5 mini (272K context; fits the synthetic libraries with the GPT tokenizer, 194k / 245k), the same setup as Luna (`FULLREAD_FAMILY=openai`, prices $0.25/M input, $0.025/M cached, $2/M output, `fullread.max_input_tokens=850000`), $0.77 with cache hits. core_hard-22 first got a malformed response from the proxy and was rerun with the same command. Judged per benchmark: core_easy 0.37, core_hard 0.37, TAT-QA 1.00, ChartQA 1.00; synthetic numeric 0.19 / 0.21. The wrong numbers are real errors (no truncation, no empty answer; 23 of 25 numeric misses are off counts or sums), except two money answers within 0.2% of the gold (272 vs 271.71, 200 vs 200.36) that the rule path's 0.1% money tolerance marks wrong (known scorer issue, same for every system). Abstention precision 0.67, recall 0.78 on the four shared benchmarks: it also refuses 7 answerable numeric questions. Mean latency 38 s. 20 `context_overflow` |

**Ruling (2026-12-01, user decision): accuracy is reported per benchmark, never as a total across benchmarks.** Each question is one independent call; a cell is the mean over that benchmark's questions. There is no "80-question" or "100-question" figure: a system that cannot run on a benchmark gets "cannot run" in that cell, a run never made gets "not run". `ops/big_table.py` writes the table (`analysis/big_table.md`): a column per benchmark, a row per system or model, plus process metrics on the four benchmarks every main system ran on (core_easy, core_hard, TAT-QA, ChartQA). Accuracy uses `correct` with judge failures left out, as `eval/report.py` does. All full-read models are listed.

**Ruling (2026-12-01, user decision; revised the same day): the frontier references are the cheaper and earlier models.** The comparison is meant to be against the cheapest tier and earlier generations, not the newest flagship: Claude Haiku 5.5, GPT-6 Luna and GPT-5 mini. Context fit depends on each model's tokenizer: the synthetic libraries are 275k / 333k tokens for Claude but 194k / 245k for GPT, so Haiku 4.5 (200K) cannot hold them while GPT-5 mini (272K) can (the first version of this ruling said otherwise, counted with the Claude tokenizer). The Sonnet 5.5 run (`F_core_fullread`) is listed in the table as a reference row.

**Ruling (2026-11-30, user decision): the claim-level support rate is left out of the results.** The judge sees a
cited SQL result as bare rows, without the column meanings and units from the source card. For example, it rejects
"$1,000 budget" against `q1 = 1000`. As a result, 45% of OmniRAG claims that cite only SQL or calculations are
judged unsupported, against 23% of claims that cite text. The rate therefore measures how evidence is displayed, not
whether answers are made up. The columns stay in `analysis/` but are not reported. The verification claim rests on
E4 and on citation coverage.

Total course API spend on 2026-11-30: full-read $7.21, a first full-read attempt without cache hits $3.5, the
token-count probe $0.33, the judge about $14, and preflight under $0.1. About $25 in all.

## Freezes 3 to 5 (2026-12-01/02): the added benchmarks

Plan and selection: `docs/plans/2026-12-01-new-benchmarks.md`. Two sets, built by `python -m eval.bench build` from
pinned Hugging Face revisions:
- `bench_oolong` (150): OOLONG-synth, the labelled variant (`context_window_text_with_labels`), at 32K, 128K and
  512K tokens. Each corpus is one window as `data.csv` (Date, User, Instance, Label) plus a README.
- `bench_databench` (195): DataBench (SemEval-2025 Task 8), one table per corpus. Band "120–180K token" (IBM_HR,
  Stroke, Delicatessen, Professional) fits every full-read model; band "320–760K token" (Bank, Bakery, Telco, NBA)
  fits only the 1M-context models.

Measured tokenizer ratios on numeric CSV: about 1.6–2.4 characters per token with GPT and 1.4–2.2 with Claude, not
4. The full-read pre-check estimates chars / 4, so GPT-5 mini runs with `fullread.max_input_tokens=100000`, which
corresponds to its real 272K tokens; a corpus above it is recorded as `context_overflow` (cannot run) with no call.

- **`eval-freeze-3` (455b462):** the build scripts, `eval.run --corpora`, and the scorer's optional `abs_tol` (used
  only by DataBench numbers, which the official check compares at 2 decimals). OmniRAG is unchanged.
- **`eval-freeze-4` (866dbe1):** three fixes made after the runs, before the final scoring.
  - BM25 RAG fits its prompt to the context window. When the model rejects the prompt as too long, the lowest-ranked
    chunk is left out and the call is made again; prompts that fit are unchanged. The cause: a chunk is 300
    whitespace words, and a CSV row without spaces is one word, so a chunk of a wide table holds 16–32K characters.
  - The judge's reference for a text answer lists the other accepted answers (OOLONG ties, date spellings, yes/no).
  - DataBench list golds carry `committed_list`: the judge grades the list the answer commits to, as the official
    check does, and items named only as supporting detail do not count as extra items.
- **`eval-freeze-5` (fd064a4):** full read asks a reply that is empty at the 16,000-token output cap once more,
  with the same prompt and cap and `reasoning_effort: low` (`fullread.retry_effort`). Both calls count in tokens,
  cost and latency. The rule is the same for every model; only Claude replies ever triggered it.

Settings: local runs use 1 repeat (from 2026-12-01). Full-read uses `timeout_s` 1800, `max_concurrency` 4,
`--concurrency` 4; a question still unanswered after one retry counts as wrong and its cell carries `*`. Local runs:
answer model Qwen3.6-35B-A3B (vLLM, 64K context) in GPU jobs 27381 and 27419 (the first was ended by its watchdog
when the VPN dropped), embeddings on the M1 Pro; OmniRAG and BM25 RAG clients on the Air, RAGFlow in the M1 Pro's
Docker. On the Air the Docker sandbox was unavailable, so parser generation was off for these ingests; every file is
CSV or Markdown, which have built-in parsers, so it was never needed.

| label | start (UTC) | commit | outcome |
|---|---|---|---|
| B_oolong_fullread_haiku | 2026-12-01 23:44 | eval-freeze-3 | 150 answered, $0.88. 15 replies stopped at the 16,000-token output cap |
| B_databench_fullread_haiku | 2026-12-01 23:57 | eval-freeze-3 | 195 answered, $1.59 |
| B_oolong_fullread_luna | 2026-12-02 00:07 | eval-freeze-3 | 150 answered, $0.45 |
| B_databench_fullread_luna | 2026-12-02 00:47 | eval-freeze-3 | 195 answered, $0.90 |
| B_oolong_fullread_gpt5mini | 2026-12-01 23:44 | eval-freeze-3 | 512K: cannot run (50 overflows, no calls). 7 questions at 32K timed out twice and count as wrong (`*`). $1.02 |
| B_databench_fullread_gpt5mini | 2026-12-02 00:47 | eval-freeze-3 | band 320–760K: cannot run (96 overflows, no calls). $0.76 |
| B_oolong_fullread_sonnet | 2026-12-02 00:07 | eval-freeze-3 | `--corpora` 128K only (user decision: Sonnet runs part of the sets). 19 replies stopped at the output cap. $6.10 |
| B_databench_fullread_sonnet | 2026-12-02 00:47 | eval-freeze-3 | band 120–180K only. 4 replies stopped at the output cap, all 4 with no answer. In several IBM_HR answers it states that its counts come from its memory of the public dataset. $7.21 |
| B_databench_omnirag | 2026-12-01 23:43 | eval-freeze-3 | 195 answered; resumed after the VPN drop |
| B_oolong_omnirag | 2026-12-02 01:17 | eval-freeze-3 | 150 answered, every one through SQL over `data.csv` |
| B_databench_bm25rag | 2026-12-02 02:14 | eval-freeze-3 + eval-freeze-4 | 164 answered at freeze-3; the other 31 overflowed the 64K context and were answered again at freeze-4 with the fit (`--force-mixed`, manifest `mixed: true`; the 31 old results are in `runs/_superseded/`). Chunks kept: NBA 3–4, Delicatessen 4, Professional 2. 61 replies stopped at the 16,384-token cap |
| B_oolong_bm25rag | 2026-12-02 03:55 | eval-freeze-3 | 150 answered |
| B_databench_ragflow | 2026-12-02 00:07 | eval-freeze-3 (M1 worktree `freeze3`, 298a1d9; manifest commit `unknown`, code-tree hashes equal to the Air runs) | 195 answered; the 195 errors from the VPN drop were retried after the M1 tunnel pointed to job 27419 |
| B_oolong_ragflow | 2026-12-02 01:03 | eval-freeze-3 (same) | 150 answered; one `no choices in response` error retried by a resume |

After the VPN drop, the chain was started a second time while the first was still running, so both ran the same
labels from about 01:32 to 04:50 UTC. Each question's result is one atomically written file and ingest holds a
cross-process lock, so every label has one complete result per question. Latencies in that window were measured
under twice the load; the added benchmarks report accuracy only.

**Scoring.** Every `B_*` label was scored at `eval-freeze-4` with GPT-6.1 Terra (`ops/api_runs.sh score`), about
$12 in all ($6.37 of it BM25 RAG on DataBench, whose claim checks carry 16–32K-character chunks). The table is
`ops/big_table.py`; the figure is `ops/bench_figure.py` (`docs/figures/bench_accuracy_vs_size.png`). OOLONG is also
reported with its own metric (a count scores 0.75^|error|): it raises full-read cells by 0.03–0.09 and leaves
OmniRAG's unchanged.

**The full-read output cap on Claude models (`eval-freeze-5`).** `fullread.max_output_tokens` is 16,000. At
freeze-3, 40 Claude replies reached it, and every one is empty: all of its tokens went to reasoning (Sonnet OOLONG
19/50, DataBench 4/99; Haiku OOLONG 15/150, DataBench 2/195). The core-set runs and the GPT models never reached the
cap (at most 13K tokens). The cap stays at 16,000; instead the model is asked to reason less.
- Probe (2026-12-02, course API): the proxy honours `reasoning_effort` and drops `output_config.effort`. On a
  400-row count, Sonnet reasoned 4,026 tokens at its default effort, 3,497 at medium and 3,297 at low. Haiku
  reasoned about 3,880 tokens at its default, at low and at medium, and 6,094 at high.
- On the capped OOLONG questions, low or medium effort makes Sonnet estimate instead of count ("Cannot determine"
  for a count of 1,366; "1380" for 1,392).
- Rerun: the 40 empty results moved to `runs/_superseded/<label>/`, and the four labels resumed at freeze-5 with
  the prices, caps and corpora of their first runs (`--force-mixed`, manifest `mixed: true`). A resumed question
  makes its first call again at the default effort, so these 40 questions had one more draw than the others
  (removed by the strict rerun below).

| label | resumed (UTC) | redone first call | low-effort retry | spent |
|---|---|---|---|---|
| B_oolong_fullread_sonnet | 2026-12-02 | 3 answered (0 right) | 16 answered (2 right) | $5.61 |
| B_databench_fullread_sonnet | 2026-12-02 | 1 answered (0 right) | 3 answered (0 right) | $2.31 |
| B_oolong_fullread_haiku | 2026-12-02 | 7 answered (5 right) | 6 answered (2 right), 2 empty again | $0.19 |
| B_databench_fullread_haiku | 2026-12-02 | 1 answered (1 right) | 1 empty again | $0.05 |

Of the 28 low-effort retries, 25 gave an answer and 4 were right; many answers say they are estimates. Judged at
freeze-5 (GPT-6.1 Terra, $0.01): Sonnet OOLONG 128K 0.52 → 0.56, Haiku OOLONG 32K 0.58 → 0.72, Haiku DataBench
120–180K 0.70 → 0.71; the other cells are unchanged. Official OOLONG metric: Sonnet 128K 0.55 → 0.60, Haiku 32K
0.65 → 0.79.

Strict rerun of the 12 redone first calls (2026-12-02, user decision): so that no question has more than the
policy's two calls, the 12 results answered on a redone first call moved to
`runs/_superseded/<label>_redone_first_call/`, and the labels resumed through `ops/fullread_strict_replay.py`, a wrapper
around `eval.run` that, for these 12 only, takes the first call from the original freeze-3 result (empty at the cap, in
`runs/_superseded/<label>/`) instead of calling again; FullReadSystem then makes its low-effort call. Each of these
results carries `first_try.source` naming the original call; its tokens, cost and latency are counted. Code trees
unchanged (freeze-5), `--force-mixed`. Spent $1.43 (Sonnet OOLONG $0.99, Sonnet DataBench $0.36, Haiku OOLONG
$0.06, Haiku DataBench $0.02). The 28 earlier retries already follow the policy: their first call was empty at the
cap, then one low-effort call.

Final, all 40 now one empty capped call plus one low-effort call: 36 answered, 8 right, 4 still empty (counted
wrong). Per label: Sonnet OOLONG 19 answered, 2 right; Sonnet DataBench 4 answered, 0 right; Haiku OOLONG 12
answered, 5 right, 3 empty; Haiku DataBench 1 answered and right, 1 empty. Judged (GPT-6.1 Terra, $0.004): Haiku
OOLONG 32K 0.72 → 0.68 (official metric 0.79 → 0.76); Sonnet OOLONG 128K 0.56, Sonnet DataBench 0.85 and Haiku
DataBench 120–180K 0.71 are unchanged. Against the freeze-4 table: Sonnet OOLONG 128K 0.52 → 0.56, Haiku OOLONG 32K
0.58 → 0.68, Haiku DataBench 0.70 → 0.71.

### Model swap on the added benchmarks (user request 2026-12-02)

The seven alternative answer models of the earlier swaps run OmniRAG on `bench_oolong` (150) and `bench_databench`
(195), 1 repeat each, so the swap result is also measured where full-read struggles, not only on the 24 dev
questions. Chain: `ops/bench_swap_chain.sh` at `eval-freeze-5` (OmniRAG unchanged since freeze-3), GPU job 27715
(14 h), client on the Air, embeddings on the M1 Pro.
- Same index as `B_*_omnirag` (built at freeze-3 with Qwen3.6-35B-A3B; fingerprint `500e0e75`, the same name as the
  swap runs' `dev@500e0e75`): each model is served as `omni-answer` on the same port, so nothing is re-ingested.
- Settings per model are those of its earlier swap run: Qwen3.8-27B, Gemma 4 26B-A4B and gpt-oss-20b at the frozen
  decoding (as `M_*`); Granite-4.2-8B, Qwen3.5-9B, Qwen3.5-4B and Bolt-E4B with their model card's sampling (as
  `S_*`). `endpoints.local_answer.family` is set per model. Server configs: `ops/serve/*.env`, unchanged.
- Labels `B_oolong_omnirag_<model>` and `B_databench_omnirag_<model>`; order: granite42_8b, gemma4, qwen38, gptoss,
  qwen35_9b, qwen35_4b, bolt_e4b. A background loop in the chain keeps the job's heartbeat fresh.

| label | start (UTC) | commit | outcome |
|---|---|---|---|
| B_oolong_omnirag_granite42_8b | 2026-12-02 17:16 | eval-freeze-5 | 150 answered, no errors. Judged: 32K 0.92, 128K 0.96, 512K 1.00 ($0.26) |
| B_databench_omnirag_granite42_8b | 2026-12-02 17:51 | eval-freeze-5 | 195 answered; 5 errors from a dropped tunnel retried on attempt 2. Judged: 120–180K 0.93, 320–760K 0.74 ($0.78) |
| B_oolong_omnirag_gemma4 | 2026-12-02 19:49 | eval-freeze-5 | 150 answered, no errors. Judged: 32K 0.98, 128K 0.98, 512K 1.00 ($0.35) |
| B_databench_omnirag_gemma4 | 2026-12-02 19:59 | eval-freeze-5 | 195 answered, no errors. Judged: small 0.82, large 0.79 ($0.54) |
| B_oolong_omnirag_qwen38 | 2026-12-02 20:26 | eval-freeze-5 | stopped at 70/150 when the VPN dropped (21:26 UTC); the chain was stopped by hand and job 27715 ended by its watchdog. Resumed 23:12 in job 27840 from the 70 saved results; 150 answered 23:30, no errors. Judged: 32K 0.98, 128K 0.94, 512K 1.00 ($0.52) |
| B_databench_omnirag_qwen38 | 2026-12-03 00:37 | eval-freeze-5 | 195 answered, no errors. Judged: small 0.80, large 0.75 ($0.92) |
| B_oolong_omnirag_gptoss | 2026-12-03 00:42 | eval-freeze-5 | 150 answered, no errors. Judged: 32K 0.96, 128K 0.94, 512K 1.00 ($0.25) |
| B_databench_omnirag_gptoss | 2026-12-03 01:10 | eval-freeze-5 | 195 answered, no errors. Judged: small 0.86, large 0.77 ($0.61) |
| B_oolong_omnirag_qwen35_9b | 2026-12-03 02:06 | eval-freeze-5 | 150 answered, no errors. Judged: 32K 0.84, 128K 0.98, 512K 0.98 ($0.45) |
| B_databench_omnirag_qwen35_9b | 2026-12-03 02:44 | eval-freeze-5 | 195 answered, no errors. Judged: small 0.81, large 0.75 ($0.85) |
| B_oolong_omnirag_qwen35_4b | 2026-12-03 04:18 | eval-freeze-5 | 150 answered, no errors. Judged: 32K 0.64, 128K 0.70, 512K 0.66 ($0.28). 42 of the 50 wrong are abstentions (not_in_data); the other models abstain on 0–5 |
| B_databench_omnirag_qwen35_4b | 2026-12-03 04:40 | eval-freeze-5 | 195 answered, no errors. Judged: small 0.56, large 0.65 ($0.69). 22 of the 78 wrong are abstentions |
| B_oolong_omnirag_bolt_e4b | 2026-12-03 05:38 | eval-freeze-5 | 150 answered, no errors. Judged: 32K 0.80, 128K 0.76, 512K 0.96 ($0.29). 11 abstentions among 24 wrong |
| B_databench_omnirag_bolt_e4b | 2026-12-03 05:52 | eval-freeze-5 | 195 answered, no errors. Judged: small 0.79, large 0.65 ($0.46). 23 abstentions among 55 wrong. Chain complete 06:11 UTC |

### Round 6: fixes from the core-set error analysis (user request 2026-12-03)

Error analysis of F_core_omnirag (71 wrong of 300): 17 answered unanswerable questions (conflict, substituted entity,
period outside the data), 20 false "not in the data" (chart colours lost, 10-K tables fragmented, an oversized source
card), 19 real calculation errors, 6 right drafts turned wrong by verification (unverifiable list items were deleted),
6 context overflows. The no-verification ablation's +0.04 is run-to-run noise (paired bootstrap 95% CI −0.02 to +0.11;
inside the full system verification moved drafts 0.78 → 0.79). User decision: fix all four kinds, tune only on new
development questions, freeze, rerun the core set (3 runs), OOLONG, DataBench and the ablations, report before/after.

- Code: branch opt/round6 merged as 009e015; report docs/plans/2026-12-03-round6-fixes-report.md, review
  docs/plans/2026-12-03-round6-review.md (5 Important findings fixed; joint recompute off by default after the review).
- Tuning set `dev_tune` (26 questions, 10 unanswerable) from the generator on the dev world (`ops/make_dev_tune.py`),
  with `dev` (20): 46 questions, 15 unanswerable. Ingest fingerprint 500e0e75 → 86a8439e (vision prompt v2, PDF table
  captions); OOLONG, DataBench and BIRD indexes reused with `ops/reuse_index.py` (no image, PDF or container file).
- Server: `--max-num-seqs 8`, client `max_concurrency 8`, `verify.max_parallel 6`.

| label | code | dev+dev_tune (46) | answerable (31) | unanswerable (15) | false abstain | mean / median latency |
|---|---|---|---|---|---|---|
| T6_before_tune | eval-freeze-5 | 0.85 | 0.84 | 0.87 | 0 | 179 / 129 s |
| T6_after_tune | 009e015 | 0.87 | 0.81 | 1.00 | 1 | 157 / 91 s |

Both at concurrency 4, 1 run, judged ($0.35, $0.47). Verification wall time per question 129 → 87 s with the same
number of model calls. The answerable change (−1 question) is within one-run noise: 3 questions turned right, 4 turned
wrong, all wrong ones aggregation slips; the context guard never fired. T6_before_c1 (old code, concurrency 1, first
12 dev_tune questions): mean 109 s, median 91 s.

Reruns at eval-freeze-6 (`ops/round6_chain.sh`, GPU job 27977):

| label | set | before (freeze-5) | after (freeze-6) | notes |
|---|---|---|---|---|
| F6_core_omnirag | core, 3 runs | 0.77 (F_core_omnirag; runs 0.73/0.78/0.81) | 0.87 (runs 0.87/0.88/0.87) | paired diff +0.10, 95% CI +0.03 to +0.17 |
| B6_oolong_omnirag | OOLONG 150, 1 run | 0.97 (B_oolong_omnirag) | 0.97 (32K 0.96, 128K 0.96, 512K 1.00) | paired diff +0.01, CI −0.02 to +0.03; mean / median latency 73 / 57 → 24 / 20 s; judge $0.27 |
| B6_databench_omnirag | DataBench 195, 1 run | 0.81 (B_databench_omnirag) | 0.79 (120–180K 0.80, 320–760K 0.77) | paired diff −0.03, CI −0.07 to +0.02; mean / median latency 55 / 24 → 37 / 20 s; judge $0.77 |
| T6_after_c1 | dev_tune first 12, concurrency 1 | 109 / 91 s (T6_before_c1, mean / median) | 87 / 49 s | accuracy 0.92 (11/12); judge $0.15 |
| F6_abl_no_verification | synthetic 60, 3 runs | 0.83 (F_abl_no_verification) | 0.83 (runs 0.82/0.78/0.90) | full system on the same 60 questions (F6_core_omnirag) 0.83: full − no verification −0.01, CI −0.06 to +0.05; mean latency 164 vs 81 s; judge $1.65 |

F6_core_omnirag per benchmark (before → after): synthetic easy 0.81 → 0.83, hard 0.78 → 0.82, FinanceBench 0.60 → 1.00,
TAT-QA 0.90 → 0.93, BIRD 0.73 → 0.97, ChartQA 0.73 → 0.87. Answerable 0.79 → 0.86, unanswerable 0.72 → 0.93, false
"not in the data" 20 → 10, context overflows 6 → 0, verification right→wrong 7 → 4. Mean / median latency 155 / 92 →
131 / 83 s at concurrency 4. Judge $2.40. The flips sit where the fixes aimed: FinanceBench 6 overflows and 6 false
abstentions now answered; ChartQA 4 false abstentions answered; synthetic 13 unanswerable questions now refused.

Finding from B6_databench_omnirag: verification turned 17 right drafts wrong (17 also at freeze-5), 16 of them list
answers ("the 5 lowest monthly incomes"): each bullet is checked alone, the recompute does not know the item's rank and
recomputes the first item, so later items are removed or rewritten as copies of item 1. The round-6 list fix covered
only uncited items. Fixed on branch opt/round7 (verification code only); the chain was stopped after
F6_abl_no_verification, which does not run verification and so stands for the next freeze.

### Round 7: list-entry verification fix (2026-12-03)

Verification turned 17 right DataBench drafts wrong (16 ranked lists, see above). Root cause: each bullet is checked
alone and its masked statement (`<N1>`) does not say which entry it is, so both recomputes return entry 1 or the list
length and agree. Fix (verification code only, report docs/plans/2026-12-03-round7-list-verify-report.md, two review
rounds): the recompute is told the entry's position; an alike entry at position > 1 whose recompute equals an earlier
entry or the list length is unconfirmed; a revision that copies another entry is a failed revision. Offline replay of
the recorded recomputes: 38 of the 40 wrongly changed claims kept, nothing fires on core or OOLONG changed claims.
Dev check (dev + dev_tune, 46 questions) T7_check: 0.89 (T6_after_tune 0.87), unanswerable 15/15, no right→wrong.
Merged as 41c5a09, tag eval-freeze-7 (diff to freeze-6: omnirag/verify only). Reruns: `ops/round7_chain.sh`.
F6_abl_no_verification stands for freeze-7 (it runs no verification code).

| label | set | freeze-6 | freeze-7 | notes |
|---|---|---|---|---|
| F7_core_omnirag | core, 3 runs | 0.87 (F6_core_omnirag) | 0.86 (runs 0.87/0.86/0.85) | vs freeze-6 −0.01, CI −0.06 to +0.03; vs freeze-5 +0.09, CI +0.01 to +0.16; verification right→wrong 4 → 2; judge $2.79 |
| B7_oolong_omnirag | OOLONG 150, 1 run | 0.97 (B6_oolong_omnirag) | 0.97 (32K 0.96, 128K 0.96, 512K 1.00) | diff 0.00, CI −0.03 to +0.03; right→wrong 4 (text-check comparison errors, not lists); mean latency 25 s; judge $0.27 |
| B7_databench_omnirag | DataBench 195, 1 run | 0.79 (B6_databench_omnirag) | 0.87 (120–180K 0.88, 320–760K 0.85) | vs freeze-6 +0.08, CI +0.03 to +0.13; vs freeze-5 +0.06, CI +0.01 to +0.11; verification right→wrong 17 → 1; mean latency 31 s; judge $0.74 |
| F7_abl_no_agentic | synthetic 60, 3 runs | 0.27 (F_abl_no_agentic, freeze-5) | 0.27 (answerable 0.10, unanswerable 0.75) | full system (F7_core_omnirag, same 60) 0.83: full − ablation +0.56, CI +0.44 to +0.67; judge $0.20 |
| F7_abl_no_two_paths | synthetic 60, 3 runs | 0.33 (F_abl_no_two_paths, freeze-5) | 0.40 (easy 0.38, hard 0.42; answerable 0.21, unanswerable 0.94; 66 false abstentions) | full system (F7_core_omnirag, same 60) 0.83: full − ablation +0.43, CI +0.29 to +0.57; latency 256/207 s vs 129/89 s; resumed in GPU job 28121 and finished with the eval client on the M1 Pro (user request); judged from main with FREEZE_TAG=HEAD (scorer R1 merged), judge $3.58 |

F7_core_omnirag per benchmark: synthetic easy 0.80, hard 0.86, FinanceBench 1.00, TAT-QA 0.93, BIRD 0.93, ChartQA 0.77
(the three ChartQA flips from freeze-6 are wrong drafts, not verification). Answerable 0.85, unanswerable 0.90, false
abstentions 11, mean / median latency 129 / 89 s.

## Freeze-8 dev check and replan baselines (2026-12-04, M1 Pro client, 1 repeat)

D8_dev (all freeze-8 switches on) against D7_dev (same code, `--profile freeze7_controls`), 244 dev questions, paired,
judged from main with FREEZE_TAG=HEAD (judge $1.46 + $1.42). Wins/losses are per question.

| set | n | D8_dev | D7_dev | wins / losses |
|---|---|---|---|---|
| bench_oolong_dev | 75 | 1.00 | 0.99 | 1 / 0 |
| bench_databench_dev | 72 | 0.92 | 0.92 | 2 / 2 |
| core_large_dev | 20 | 0.45 | 0.30 | 3 / 0 |
| finlong_dev | 16 | 0.50 | 0.56 | 0 / 1 |
| dev_tune | 26 | 1.00 | 0.92 | 2 / 0 |
| tatqa_dev | 20 | 0.90 | 0.55 | 7 / 0 |
| chartqa_dev | 15 | 0.67 | 0.60 | 2 / 1 |

All 244: 17 wins, 4 losses, McNemar p = 0.007. Freeze-8 tagged eval-freeze-8 (system code identical to the D8_dev tree
b43db9d; later commits add only OfficeQA data and its reward scorer); scorer tagged scorer-freeze-1.

Baselines finished on the clean test sets (deterministic score, judge pending): H_oolong_bm25rag 0.01, H_oolong_ragflow
0.05 (75), H_databench_bm25rag 0.14, H_databench_ragflow 0.15 (91), L_large_bm25rag 0.23, L_large_ragflow 0.23 (60),
FL_finlong_bm25rag 0.30 (100). P4 agentic RAGFlow: OOLONG-128K 50 questions, 9 context_overflow (retrieved text exceeds
the 64K window); DataBench small tables 99 questions, 13 errors. FL_finlong_ragflow lost all 100 answers to the GPU job
handoff (28121 expired, 28505 started) and is being rerun.

Formal freeze-8 runs on the clean test sets (M1 Pro client, 1 repeat, judged from main with FREEZE_TAG=HEAD; judge for
all 17 new labels $15.4). Accuracy: OmniRAG / BM25 RAG / RAGFlow.

| set | n | T8 OmniRAG | BM25 RAG | RAGFlow | paired vs better baseline |
|---|---|---|---|---|---|
| bench_oolong_heldout | 75 | 0.97 | 0.25 | 0.20 | +72 pts vs BM25, 54/0, p < 0.001 |
| bench_databench_heldout | 91 | 0.84 | 0.30 | 0.31 | +53 pts vs RAGFlow, 53/5, p < 0.001 |
| finlong_test | 100 | 0.51 | 0.31 | 0.40 | +11 pts vs RAGFlow, 24/13, p = 0.099 |
| large | 60 | 0.42 | 0.23 | 0.27 | +15 pts vs RAGFlow, 11/2, p = 0.022 (answerable 0.25, unanswerable 0.88) |
| officeqa_test | 75 | running | 0.08 | running | |

OfficeQA dev switch check: D8_officeqa_dev 0.30, D7_officeqa_dev 0.40 (10 questions each). P4 agentic RAGFlow vs naive
RAGFlow vs OmniRAG freeze-7 on the same questions: OOLONG-128K (50) 0.38 / 0.34 / 0.96, 9 context_overflow; DataBench
small tables (99) 0.27 / 0.23 / 0.88, 13 errors. GPU job 28505 expired about 10:10 ET with no successor until 15:20 ET
(job 29205); the two OfficeQA runs waited through the gap and continued.

## Clean-test matrix (2026-12-04 23:30 ET; judged with GPT-6.1 Terra, FREEZE_TAG=HEAD; OfficeQA on the 54 questions whose corpora were indexed)

| method | OOLONG | DataBench | large | FinLongDocQA | OfficeQA (54) |
|---|---|---|---|---|---|
| OmniRAG freeze-8 | 0.97 (75) | 0.84 (91) | 0.42 (60) | 0.51 (100) | 0.28 (54) |
| BM25 RAG | 0.25 (75) | 0.30 (91) | 0.23 (60) | 0.31 (100) | 0.09 (54) |
| RAGFlow | 0.20 (75) | 0.31 (91) | 0.27 (60) | 0.40 (99) | 0.19 (54) |
| LlamaIndex vector | 0.19 (75) | 0.37 (91) | 0.25 (60) | 0.36 (100) | — |
| LlamaIndex text-to-SQL | 0.76 (75) | 0.80 (91) | 0.13 (60) | 0.37 (100) | — |
| Haiku 5.5 full read | 0.52 (75) | 0.76 (91) | 0.52 (60) | 0.71 (100) | 0.75 (48) |
| GPT-6 Luna full read | 0.52 (75) | 0.73 (91) | 0.37 (60) | 0.71 (100) | 0.66 (53) |

Not run / stopped: LightRAG (graph extraction ~100 chunks in 2 h under shared GPU load; stopped 19:15), Sonnet full read
(awaiting budget), LlamaIndex on OfficeQA (indexing at midnight), VA_finlong_ragflow (stopped at 22/100).
Verification replay (OmniRAG verify() over RAGFlow's final answers): OOLONG 0.20 -> 0.49 (22 wrong->right, 0
right->wrong), DataBench 0.31 -> 0.66 (33 / 1), large 0.25 -> 0.28 (2 / 0).
Throughput at c=16, MAX_NUM_SEQS=16 (TP8_*): OOLONG 822 q/h (judged 0.96), DataBench 593 q/h (0.85). Cost per 1,000
questions at RunPod $0.72/h, batch / one-off: OOLONG 0.9 / 6.4 vs Haiku 4.4 / 26.0, Luna 2.6 / 16.0; DataBench 1.2 /
12.6 vs Haiku 2.3 / 12.6, Luna 1.7 / 10.2 (analysis/cost_freeze8.json; $1.89/h sensitivity on the results page).
Freeze-9 (union views, record-only date coverage) on dev: core_large_dev 0.35 vs freeze-8 0.45 (2/4), finlong_dev 0.50
= 0.50: not adopted; freeze-8 is final. Error analysis: docs/plans/2026-12-03-replan/61_error_analysis_large_finlong.md.

## 2026-12-05: unseen-format comparison (results page 4.3) and core rescoring

| label | where | set | system | result (rep 1) |
|---|---|---|---|---|
| allformat_fullread_haiku | Air | allformat (40) | full read, claude-haiku-5.5 | 3/8 formats readable (epub, parquet, slack unreadable; gpx, health context_overflow); 13/40 correct; $0.017 |
| allformat_fullread_luna | Air | allformat (40) | full read, gpt-6-luna | same readability; not on the page; $0.010 |
| AF_allformat_ragflow | M1 r14 | allformat (40) | ragflow | gpx, ipynb, parquet, slack: no parsed file (prepare_failed); 10/40 correct |
| AF_allformat_omnirag | M1 r11 (freeze-8), `paths.index_dir=data/index_af8` | allformat (40) | omnirag, fresh ingest | slack: generated parser rejected, 0 sources; 23/40 correct |

Core labels F7_core_omnirag, F_core_fullread_{haiku,luna}, F_core_{ragflow,bm25rag} rescored with the current scorer
(scorer fix R1: chart reading tolerance); judge spend about $0.06. Core mixed-format accuracy (80 common questions):
OmniRAG 0.875, Haiku 0.875, Luna 0.75, RAGFlow 0.40, BM25 0.30.

Core-set throughput (2026-12-05, poster R8): TP7_core_c16 on M1 r11 with `--profile freeze7_controls` (same setup as
F7_core_omnirag), c=16, MAX_NUM_SEQS=16: 99 answered, 1 error (core_hard-23, one model call ReadTimeout at 619 s under
load, so throughput.json marks the level saturated), window 3,234.5 s, 110.19 q/h, prefix-cache hit 0.54. At $0.72/h:
$6.53 per 1,000 questions, 32.7 s per question. Full read on the 80 core questions that fit (billed with cache):
Haiku $5.01 per 1,000 (9.7 s mean), Luna $16.80 (6.8 s).
