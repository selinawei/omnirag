# RAGFlow v1.0.0 on the M1 Pro (Baseline 1, ledger D2.6)

RAGFlow is Baseline 1: an open-source agentic RAG system connected to the **same** local Qwen (`omni-answer`, vLLM on
the GPU job) and the **same** embedding endpoint (Qwen3-Embedding-0.6B, `ops/m1_embed.sh`, port 30010) as OmniRAG.
Adapter: `eval/systems/ragflow.py` (system name `ragflow`); settings: `baselines.ragflow` in `configs/default.yaml`.

## Stack

`bash ops/m1_ragflow.sh up` (from the Air) runs RAGFlow's official `docker/docker-compose.yml` at tag `v1.0.0`
(sparse clone in `~/fp/ragflow/src`, compose project `fp-ragflow`) with `docker-compose.override.yml` on top:

- ports on 127.0.0.1 only (API 9380, web UI 8090); ES, MySQL, MinIO, Kvrocks and NATS are not published;
- Elasticsearch memory 4 GiB (official default 8 GiB) on the 32 GB M1 Pro;
- the image's `conf/agentic_rag.yaml` with the agent template's pinned temperature 0.5 set to 0.0 (decoding parity),
  mounted read-only from `~/fp/ragflow/agentic_rag.yaml` (the unpatched copy is `agentic_rag.orig.yaml` beside it);
- 4 ingestor workers and 4 concurrent PDF pages (official 1 and 2; throughput only).

Images (all verified `linux/arm64` with `docker manifest inspect` and `docker image inspect`): `infiniflow/ragflow:v1.0.0`
(1.14 GB unpacked; there is no `-slim` tag for 1.0.0), `elasticsearch:8.11.3`, `mysql:8.0.40`,
`pgsty/silo:RELEASE.2026-08-06T00-00-00Z` (MinIO), `apache/kvrocks:2.16.0`, `nats:2.14.2`; about 3.7 GB in total.
`up` refuses to pull when that would leave less than 15 GB free.

`up` ends with `ops/ragflow/bootstrap.py` (stdlib Python, run on the M1 Pro; `m1_ragflow.sh models` reruns only it):

- a local account (`~/fp/ragflow/account.json`, 0600, random password) and an API key (`~/fp/ragflow/api_key`, 0600);
- two `OpenAI-API-Compatible` provider instances, set as the tenant defaults:
  `omni-answer@omni-chat@OpenAI-API-Compatible` → `http://host.docker.internal:30000/v1`, key `~/fp/.local_key`
  (copied from the cluster's `~/a4/serve.key` over ssh stdin), and
  `Qwen/Qwen3-Embedding-0.6B@omni-embed@OpenAI-API-Compatible` → `http://host.docker.internal:30010/v1`, key
  `~/fp/.embed_key`.

No key is printed or committed. The chat model is reachable only while the GPU tunnel is up on the M1 Pro:
`bash ops/m1.sh link up && bash ops/m1.sh tunnel`.

Other commands: `status` (also checks, inside the container, that every `temperature:` line of the mounted agent
template is 0.0), `down` (keeps the volumes, so datasets survive), `purge` (deletes the volumes and the account, API
key and `~/fp/.local_key` files `up` wrote, so `purge` then `up` starts clean; images are kept) and `purge-images`
(removes only the `infiniflow/ragflow:v1.0.0` tag, with the stack down).

## Two modes: Baseline 1 is naive

- **Baseline 1 (Figure 1) is RAGFlow's naive mode** (system `ragflow`). It is RAGFlow's own default
  chat flow: retrieve, answer, citations inserted by RAGFlow when the model writes none. The reply carries every
  retrieved chunk, so the whole context is saved (`evidence_texts`) and cited claims can be judged.
- **Agentic mode** (system `ragflow_agentic`, reasoning level 5) is a secondary row (tables only), reported with
  its citation coverage. Its reply carries only the chunks the answer cites; with our Qwen an answer often cites
  nothing, and then no context comes back: the result says `context_captured: false`, and the scorer reports file
  recall and the context-grounded rate as n/a for that answer (counted in `context_uncaptured`), never 0.

## Running the baseline

On the M1 Pro (after `bash ops/m1.sh push NAME`):

```bash
bash ops/m1.sh run NAME rf1 'export RAGFLOW_API_KEY=$(cat ~/fp/ragflow/api_key); uv run python -m eval.run --set core --system ragflow --label rf1'
# formats RAGFlow cannot parse, second mode: our own text conversion uploaded as <name>.txt
... --override baselines.ragflow.unsupported=convert --label rf1-convert
# the agentic row: its own system name, so it can run under the same label as Baseline 1
... --system ragflow,ragflow_agentic --label rf1
```

Per corpus the adapter creates one dataset `omnirag_<corpus>_<record|convert>_<hash>` (the hash covers the file
contents and the ingest settings; a finished dataset is reused, its ingest report cached in
`<paths.index_dir>/ragflow/<dataset>.json`) and one chat assistant `<dataset>_<mode>`, reconfigured from the config on
every run. Ingestion holds a lock file `<dataset>.ingesting` beside the report: a second run (another label, same
corpus) waits for it up to `parse_timeout_s`, then fails with a message naming the lock; a lock left by a dead process
on the same host is cleared. Nothing is ever deleted: an unfinished dataset (a crash, or a parse timeout) is resumed,
uploading only the missing files and parsing only documents that never started. Every result carries `evidence_texts` (RAGFlow chunk id → doc, file, chunk text, cited), `retrieved`,
`unsupported_files`, `converted_files` and `raw_answer`; the manifest's `systems_info` has a per-format table.

## What RAGFlow 1.0.0 parses (measured on this stack)

| Suffix | Result |
|---|---|
| md, csv, docx, xlsx, pptx, pdf, epub, eml, png, jpg (OCR), xml, txt | parsed (chunks produced) |
| sqlite, db, parquet, ipynb, gpx, ics, vcf, srt, bib, zip | rejected at upload: "This type of file has not been supported yet!" |

## Notes

- v1.0.0 has two thinking modes, Naive and Agentic (reasoning level 5). The Low/Medium/High/Ultra levels of the
  2026-08 releases were removed; any other level runs the naive path.
- The native endpoint (`POST /api/v1/chat/completions`, `store_history_messages: false`) is the default because it
  reports the model tokens of the whole turn; the OpenAI-compatible endpoint (`endpoint: openai`) counts only the
  question and the answer with RAGFlow's tokenizer.
- `agent.thinking` cannot be passed through: RAGFlow sends `chat_template_kwargs.enable_thinking` only for model names
  containing `qwen3`, and ours is `omni-answer`. With `agent.thinking: null` (model default, the default) both systems
  match. With `agent.thinking` set, the adapter refuses to run (ConfigError) unless
  `baselines.ragflow.allow_thinking_mismatch: true` (RAGFlow then runs the model default; the manifest records
  `thinking_parity: false`). **True parity:** serve the model under a second name containing `qwen3` (vLLM accepts
  several: `--served-model-name omni-answer omni-qwen3`), register that name in `bootstrap.py` (`MODELS`) and point
  `baselines.ragflow.chat_model` at it; RAGFlow then sends `enable_thinking` = the chat's `llm_setting.thinking`,
  which the adapter sets from `agent.thinking`. Not done yet: the serving config is unchanged.
- Error results: a RAGFlow `**ERROR**` about the context length becomes `context_overflow` (deterministic, not
  retried); all error text is redacted (the RAGFlow key and the local model key).
