"""Typed configuration: endpoints, roles, component switches, limits and overrides."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


class ConfigError(Exception):
    """Raised for invalid configuration, bad overrides or missing credentials."""


class Endpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    model: str
    api_key_env: str | None = None  # None -> literal "EMPTY"
    family: str
    kind: Literal["local", "api"]
    max_concurrency: int = 8
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    price_cached_in_per_m: float | None = None  # None -> same as price_in_per_m
    timeout_s: float = 300.0
    # the model's context window in tokens (prompt + output, e.g. vLLM --max-model-len); the agent loop keeps every call
    # under it by shortening old tool results (omnirag/agent/loop.py). None = unknown: no guard before the call
    context_tokens: int | None = Field(None, gt=0)
    extra_body: dict[str, Any] = {}
    template_kwargs: bool | None = None  # accepts chat_template_kwargs? None: local endpoints yes, API endpoints no

    def accepts_template_kwargs(self) -> bool:
        """Whether `chat_template_kwargs` (vLLM/SGLang chat-template switches such as enable_thinking) may be sent."""
        return self.kind == "local" if self.template_kwargs is None else self.template_kwargs


class LLMSettings(BaseModel):
    """LLM client (omnirag/llm/client.py): the process-wide per-endpoint "down" latch. A strike is one call that ran
    out of its whole (wall-clock) retry budget on connection errors, timeouts or 5xx (a final 429 never counts; single
    failed attempts, e.g. a 20 s tunnel reconnect, are not strikes)."""

    model_config = ConfigDict(extra="forbid")

    down_after_failures: int = Field(3, gt=0)  # consecutive strikes of one endpoint ...
    down_cooldown_s: float = Field(60.0, ge=0)  # ... after which its new calls fail fast for this long, then it is retried


class Paths(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: str = "data"
    index_dir: str = "data/index"
    runs_dir: str = "runs"


class TraceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # every span record also kept in memory (tests inspecting spans); off: totals are running sums, records go to
    # trace.jsonl only, so a long run's memory does not grow with its trace
    keep_records: bool = False


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_usd_cap: float = 30.0


class IngestSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vision_max_side: int = Field(1536, gt=0)  # px: longer images are downscaled before the vision call
    max_degraded_retries: int = Field(2, ge=0)  # automatic re-processings of a degraded source (then: --retry-degraded)
    # header detection of tables (csv, xlsx, and tables found in pdf/docx/md): multirow (freeze-8) also reads report
    # tables (blank top-left cell, a row of years, a spanning "Year Ended ..." title, unit rows, several header rows)
    # and keeps every row after the header; legacy = freeze-7 (first mostly-text row). In the ingestion fingerprint
    table_headers: Literal["multirow", "legacy"] = "multirow"
    # freeze-9 L1 (omnirag/store/unions.py): same-schema tables of several files get a SQL view `all_<name>` with a
    # `source_file` column, and the source list names the views and the related tables (same kind of record under
    # different headers). False = freeze-8 (no views; same fingerprint as freeze-8 indexes)
    union_views: bool = True
    # freeze-9 F1 (omnirag/ingest/cards.py): a source's date coverage comes only from the record date column of a
    # record-like table; dates in tables of prose documents (a signing date, a lawsuit list in a 10-K) are shown as
    # incidental and never drive the out-of-range rule. False = freeze-8 (every date column; same fingerprint)
    record_dates: bool = True
    record_date_min_rows: int = Field(20, ge=1)  # a prose document's table needs this many rows to give coverage


class VisionSettings(BaseModel):
    """Image reading at ingestion (omnirag/ingest/vision.py, role `vision`); the downscale size is `ingest.vision_max_side`."""

    model_config = ConfigDict(extra="forbid")

    thinking: bool | None = False  # vision call: enable_thinking flag; None = model default
    max_tokens: int | None = Field(4096, gt=0)  # per vision call; a reply cut at it (finish_reason=length) is a failed image


class AgentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    read_source_max_chars: int = Field(6000, gt=0)  # read_source output cap (characters)
    card_max_chars: int = Field(16000, gt=0)  # read_source_card window (characters); longer cards are read in parts
    # any tool result longer than this is cut (with a note) before it enters the conversation: one oversized result
    # (a 150k-character card) must not fill the context window
    tool_result_max_chars: int = Field(24000, gt=0)
    search_max_k: int = Field(10, gt=0)  # largest k the search tool accepts
    calc_max_expressions: int = Field(20, gt=0)  # named expressions per calculate call
    thinking: bool | None = None  # answer/research loops: None = model default; else chat_template_kwargs flag
    max_tokens: int | None = Field(16384, gt=0)  # output cap per answer-loop call (bounded: a runaway reply stops)
    max_parallel_tools: int = Field(8, gt=0)  # tool calls of one turn run in at most this many threads
    evidence_chars: int = Field(2000, gt=0)  # QAResult.evidence: rendered text per cited id, cut at this length
    # reflection and verification see the question plus the conversation's earlier USER turns (text only, each cut at
    # this length; never the agent's messages or SQL), so a follow-up is checked in its context
    history_chars: int = Field(500, gt=0)
    # freeze-8 R4 small-input route (omnirag/agent/direct.py): when the question's sources (the files it names, else the
    # whole collection) are at most `direct_max_sources` files, each at most `direct_max_source_tokens` (the agent
    # loop's estimate_tokens over the rendered text, images at a fixed estimate) and no table of the collection has
    # more than `direct_max_table_rows` rows, their full rendered text (and images) go into one answer call instead of
    # the planner and tool loop. false = always the tool path (freeze-7)
    direct_read: bool = True
    direct_max_sources: int = Field(2, gt=0)
    direct_max_source_tokens: int = Field(8000, gt=0)
    direct_max_table_rows: int = Field(50, gt=0)
    direct_images: bool = True  # attach an image source's picture (else only its caption / OCR text)


class PromptSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant: str = "default"  # a key of omnirag.agent.prompts.VARIANTS


class VerifySettings(BaseModel):
    """Answer verification (omnirag/verify): independent recomputation, text check, revise or delete."""

    model_config = ConfigDict(extra="forbid")

    rel_tol: float = Field(0.005, ge=0)  # numbers match within this relative tolerance (after unit/scale normalisation)
    count_rel_tol: float = Field(0.0, ge=0)  # counts (whole numbers, no unit): exact at the written precision
    max_revise_rounds: int = Field(1, ge=0)  # revision calls per failed claim; still failing afterwards -> removed
    max_parallel: int = Field(6, gt=0)  # claims checked (and revised) concurrently
    max_numeric_claims: int = Field(12, gt=0)  # claims recomputed per answer; numbers of later claims stay unchecked
    loop_thinking: bool | None = False  # verifier_num tool loop: enable_thinking flag; None = model default
    json_thinking: bool | None = False  # verifier_num final JSON call: enable_thinking flag; None = model default
    text_thinking: bool | None = False  # verifier_text calls: enable_thinking flag; None = model default
    evidence_chars: int = Field(3000, gt=0)  # rendered text per evidence id for the text verifier and the reviser
    max_tokens: int | None = Field(8192, gt=0)  # output cap of every verification call (loop too); None = default
    # draft shown to the numeric verifier: none (question + claim), neighbors (the claim's heading and previous sentence,
    # numbers hidden, to resolve references) or full (the whole draft, numbers hidden)
    draft_context: Literal["none", "neighbors", "full"] = "neighbors"
    # a numeric mismatch fails a claim only when confirmed: a second independent recompute agrees with the first, or
    # the draft's own cited sql:/calc: results give the recomputed value (`replay`); false = one recompute decides
    require_agreement: bool = True
    # role the text check uses when the endpoint of `verifier_text` has no API key set (reported, never silent);
    # None = no fallback: a missing key is a ConfigError
    text_fallback_role: str | None = "answer"
    # recomputes of one claim's numbers, the first included (agreement check). From the 3rd on (freeze-8 F3) a
    # recompute is a tie-break: it runs only for a number whose first two recomputes gave two different values (both
    # mismatching the draft), and only on a claim's first check of a claim in `tiebreak_scope`; a value mismatch is then
    # confirmed when any two of the recomputes agree (majority of 3); a tie-break that matches the draft is no majority
    max_recomputes: int = Field(3, ge=1)
    tiebreak_scope: Literal["lead", "all"] = "lead"  # claims that get tie-break recomputes: the lead only, or all
    # freeze-8 F6: an entry of a list or table whose value mismatch is another row of its cited sql: result tied with
    # the entry's own row (same other cells) at the list's boundary (that row is in no entry; the entry ties with the
    # list's last entry) counts as a match: the choice among tied rows is arbitrary (B7 DataBench-031). false = freeze-7
    tie_aware_lists: bool = True
    # freeze-8 F4 verify-and-retry (omnirag/pipeline.py, omnirag/verify/retry.py): when the lead's first number is an
    # unconfirmed mismatch, the agent runs once more; the new draft is verified from scratch and kept only when its lead
    # number then matches a fresh recompute and differs from the first draft's, else the first answer stays (flagged).
    # guided: the re-run is told only that its lead number could not be confirmed (never the recomputed values);
    # unguided: a neutral "re-check your work" line of the same length (the compute-matched control); off: freeze-7
    retry_hint: Literal["guided", "unguided", "off"] = "guided"

    @field_validator("retry_hint", mode="before")
    @classmethod
    def _off(cls, v: object) -> object:
        return "off" if v is False else v  # YAML reads a bare `off` (also in --set verify.retry_hint=off) as false
    replay: bool = True  # confirm a value mismatch from the stored results of the draft's cited sql:/calc: ids
    lead_failure: Literal["flag", "abstain"] = "flag"  # a failing lead is kept flagged (failed_kept), or the answer
    # abstains when agreeing recomputes contradict the lead; the lead sentence is never deleted
    min_revision_overlap: float = Field(0.5, ge=0, le=1)  # share of a revision's content words found in the original;
    # below it the revision is rejected (it rewrote the claim into another statement)
    revise_thinking: bool | None = False  # reviser call: enable_thinking flag (an edit task); None = model default
    max_attached_ids: int = Field(6, gt=0)  # ids attached to an uncited claim the verifier confirmed (cited_by_verifier)
    dedupe_recomputes: bool = True  # the same masked statement and context is recomputed once per answer
    # numeric claims of one scope (the same enclosing heading / label / parent lines) recomputed in one verifier loop, at
    # most this many statements per loop; 1 = off, one loop per claim (default: in a joint loop a value swapped between
    # two placeholders can pass as a match, round-6 review I2). Needs dedupe_recomputes (it pre-fills that cache);
    # agreement rechecks stay one independent loop per claim
    joint_max_statements: int = Field(1, ge=1)
    # freeze-8 R3/F1: a text verdict `contradicted` changes the answer only when confirmed, as a number mismatch is: it
    # never rewrites a claim whose numbers the recomputation did not confirm a mismatch for, never acts on evidence
    # that was cut for the check, and otherwise needs (ii) for a comparison/superlative over a cited multi-row sql:
    # result, values extracted by the verifier and compared in code, or (i) a second independent text check that
    # agrees. Unconfirmed: the claim is kept and flagged. false = freeze-7 (one contradicted verdict decides)
    text_guard: bool = True
    text_confirm_role: str | None = None  # role of the second text check; None = the role of the first one
    # freeze-8 F2: where a kept claim that could not be verified is marked. footer: its status stays in claims[] and
    # one number-free "Verification notes:" line is appended after the answer (the lead sentence stays as drafted);
    # inline: "(could not be verified)" inside the sentence (freeze-7; a judge can read it as a hedge, B7 OOLONG-031)
    flag_style: Literal["footer", "inline"] = "footer"


class ParsergenSettings(BaseModel):
    """Parser generation for unseen formats (omnirag/parsergen)."""

    model_config = ConfigDict(extra="forbid")

    role: str = "answer"  # LLM role that writes parsers
    sandbox: Literal["docker", "local"] = "docker"  # local = plain subprocess, NOT a security boundary (tests, dev)
    docker_image: str = "omnirag-sandbox:1"  # built from ops/sandbox/Dockerfile
    docker_bin: str = "docker"
    timeout_s: float = Field(60.0, gt=0)  # wall clock per sandbox run (one parse of one file)
    startup_grace_s: float = Field(30.0, ge=0)  # extra host-side wait for container start-up
    memory_mb: int = Field(2048, gt=0)
    cpus: float = Field(2.0, gt=0)
    max_output_mb: int = Field(64, gt=0)  # cap on a parser's JSON result
    min_coverage: float = Field(0.9, ge=0, le=1)  # share of the file's numbers/dates/capitalised words in the result
    max_attempts: int = Field(3, ge=1)  # writer attempts per generation (each retry sees the check report)
    roundtrip_samples: int = Field(20, gt=0)  # sampled values/text passages that must be found in the file
    coverage_max_tokens: int = Field(2000, gt=0)  # tokens checked for coverage (deterministic sample beyond this)
    truncate_fraction: float = Field(0.5, gt=0, lt=1)  # malformed-input check: keep this share of the bytes
    sample_bytes: int = Field(6000, gt=0)  # probe: text/hex sample shown to the writer
    dump_max_chars: int = Field(20_000_000, gt=0)  # checks: cap on the raw text dump of a file
    max_tokens: int = Field(8192, gt=0)  # writer reply budget
    thinking: bool | None = False  # writer call: enable_thinking flag; None = model default
    seed: int = 0  # sampling seed for the coverage and round-trip checks
    max_generations_per_format: int = Field(3, ge=1)  # generations per signature per run while none is registered
    max_regenerations_per_format: int = Field(2, ge=0)  # regenerations of a registered parser per signature per run
    regression_row_tol: int = Field(0, ge=0)  # regenerated parser: row count change allowed on earlier-parsed files
    salvage: bool = True  # coverage-only failure >= salvage_min_coverage: store its tables plus the plain text
    salvage_min_coverage: float = Field(0.6, ge=0, le=1)
    max_skip_share: float = Field(0.1, ge=0, le=1)  # skipped records, of (table rows + text blocks + skipped)
    empty_column_min_rows: int = Field(5, ge=1)  # empty-columns check: only tables with at least this many rows
    empty_column_label_share: float = Field(0.5, ge=0)  # all-empty column fails: name occurs >= max(3, share x rows)


class ReflectSettings(BaseModel):
    """Sufficiency reflection (omnirag/agent/reflect.py): rules, then one structured check; rounds in limits."""

    model_config = ConfigDict(extra="forbid")

    thinking: bool | None = False  # reflect call: enable_thinking flag (off: reasoning lowers abstention)
    evidence_chars: int = Field(1500, gt=0)  # rendered text per cited evidence id in the reflect prompt
    max_evidence_chars: int = Field(12000, gt=0)  # all cited evidence in the reflect prompt; further ids listed only
    # freeze-8 R2: a cited sql: result is shown with its row_count/lineage header first and its rows up to
    # `sql_evidence_chars`; rows beyond are elided with a note that the cut is for display only (row_count is
    # authoritative), so a display cut is never read as missing evidence. false = the freeze-7 rendering (the stored
    # text cut at `evidence_chars`, row_count last)
    full_sql_evidence: bool = True
    sql_evidence_chars: int = Field(8000, gt=0)  # per cited sql: result with full_sql_evidence (still within the total)
    conflict_rel_tol: float = Field(0.01, ge=0)  # conflict rule: values differing by more than this relative amount
    max_tokens: int | None = Field(4096, gt=0)  # output cap of the reflect call; None = server default
    recheck_abstentions: bool = False  # also reflect on drafts that already abstain (else they are kept as they are)


class PlannerSettings(BaseModel):
    """Router and task DAG (omnirag/agent/planner.py); concurrency and node steps are in limits."""

    model_config = ConfigDict(extra="forbid")

    thinking: bool | None = False  # router and planner calls: enable_thinking flag (off: cheap, deterministic JSON)
    max_nodes: int = Field(5, gt=0)  # nodes in a plan; more are dropped
    node_words: int = Field(300, gt=0)  # findings cap of a node
    max_tokens: int | None = Field(4096, gt=0)  # output cap of the router and planner calls; None = server default
    node_max_tokens: int | None = Field(8192, gt=0)  # output cap per call of a node's agent loop; None = server default


class CardSettings(BaseModel):
    """Source cards (omnirag/ingest/cards.py): one structured call per source at ingestion."""

    model_config = ConfigDict(extra="forbid")

    role: str = "planner"  # LLM role that writes the cards' description, caveats and example queries
    max_tokens: int | None = Field(2048, gt=0)  # output cap of a card call; a truncated reply gives the fallback card
    thinking: bool | None = False  # card call: enable_thinking flag; None = model default
    # documented table rules: sentences of the corpus's text chunks that name one of the source's tables or columns
    # (snake_case names anywhere, plain-word names only in code context: `name`, name = value, table.name) are copied
    # into the card's caveats with their chunk id, at most this many per card; 0 = off
    max_doc_rules: int = Field(5, ge=0)
    doc_rule_chars: int = Field(300, gt=0)  # a copied sentence is cut at this length
    # the card prompt shows the start of a source's text (whitespace-collapsed) up to this many characters, so a
    # text-only source without sections is not mistaken for an empty one; never copied into the card body; 0 = off
    doc_excerpt_chars: int = Field(1200, ge=0)
    # a sentence whose word tokens are at least this share identifiers (snake_case or `backticked` words) is a schema
    # listing (e.g. "`t`: a_id, b_name, c_ts, ..."), not a rule, and is skipped
    doc_rule_listing_share: float = Field(0.3, gt=0, le=1)
    doc_rule_listing_min_words: int = Field(6, gt=0)  # shorter sentences are never schema listings
    # a caveat for two-valued flag columns (0/1, yes/no, true/false): check the documentation for exclusion rules;
    # only when the corpus has document text and no copied rule already names the column
    flag_caveats: bool = True


class VersionSettings(BaseModel):
    """Continuous update and version comparison (omnirag/versions.py, omnirag/ingest/watch.py); switched by
    `components.versions`."""

    model_config = ConfigDict(extra="forbid")

    # a deleted and an inserted paragraph whose character similarity (difflib ratio) is at least this are one
    # `modified` change; stored diffs depend on it (ingestion fingerprint)
    rewrite_min_ratio: float = Field(0.5, ge=0, le=1)
    max_diff_chars: int = Field(4000, gt=0)  # the changes sent to the card model for a new version, cut here
    max_changes: int = Field(20, gt=0)  # changes compare_versions shows by default (the caller may ask for more)
    max_changes_cap: int = Field(100, gt=0)  # the most changes compare_versions shows in one call
    change_chars: int = Field(300, gt=0)  # old/new text per change shown by compare_versions
    watch_interval_s: float = Field(5.0, gt=0)  # `omnirag watch` poll interval (and debounce window)


class MemorySettings(BaseModel):
    """Confirmed memory (omnirag/memory.py, role `memory`); switched by `components.memory`. Proposals run only on
    the interactive entries (REST/UI chat, `omnirag ask --propose-memory`), never inside `OmniRAG.answer`."""

    model_config = ConfigDict(extra="forbid")

    max_proposals: int = Field(3, ge=0)  # items proposed after one answer; more are dropped
    conflict_k: int = Field(5, gt=0)  # related chunks retrieved from memory and from the corpus for the conflict check
    max_tokens: int | None = Field(1024, gt=0)  # output cap of a proposal or conflict call; None = server default
    thinking: bool | None = False  # proposal and conflict calls: enable_thinking flag; None = model default
    dedupe_overlap: float = Field(0.9, gt=0, le=1)  # word overlap with a stored item at or above which a proposal is a repeat
    min_quote_chars: int = Field(12, gt=0)  # a shorter supporting quote does not count (proposals and confirm)
    turn_chars: int = Field(2000, gt=0)  # each user turn shown to the proposal call is cut at this length


class FeedbackSettings(BaseModel):
    """Ranking feedback (omnirag/feedback.py; switched by `components.feedback_log`): per search call, hit@k, reciprocal
    rank and nDCG@k against the evidence cited by claims that passed verification. Recording only: answers, prompts
    and tool lists are unchanged."""

    model_config = ConfigDict(extra="forbid")

    k: int = Field(5, gt=0)  # cutoff of hit@k and nDCG@k (fixed, so configurations with another top_k compare)
    max_lineage_ids: int = Field(50, ge=0)  # row ids of one run_sql call's lineage written to feedback.jsonl
    max_missed: int = Field(20, ge=0)  # missed verified ids ranked per search call


class OptimizerSettings(BaseModel):
    """The dev-set optimizer (eval/optimize.py, role `optimizer`): one structured patch proposal per round."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: int | None = Field(2048, gt=0)  # proposal call output cap; None = server default
    thinking: bool | None = False  # proposal call: enable_thinking flag; None = model default
    max_failed_questions: int = Field(12, ge=0)  # failed dev questions summarised in the prompt
    answer_chars: int = Field(400, gt=0)  # each failed question's final answer is cut at this length in the prompt


class FullreadSettings(BaseModel):
    """Full-context baseline (eval/systems/fullread.py): the whole corpus in one prompt, role `fullread`."""

    model_config = ConfigDict(extra="forbid")

    max_output_tokens: int = Field(16000, gt=0)  # completion cap of the one call; a truncated answer is kept, flagged
    max_input_tokens: int = Field(1_000_000, gt=0)  # estimated (chars / 4) prompt size above which no call is made
    # A reply cut at the cap with no text (the model spent the cap on reasoning) is asked once more, same prompt and
    # cap, with this `reasoning_effort`; None = no second call
    retry_effort: Literal["minimal", "low", "medium"] | None = "low"


_BASELINE_INTRO = "You answer questions about a team's files. "
FULLREAD_PROMPT = (
    _BASELINE_INTRO + "The files are given in full below, and the question follows them. Answer using ONLY these "
    "files.\n\n{answer_format}"
)
BM25_PROMPT = (
    _BASELINE_INTRO + "The user message gives excerpts labelled [P1], [P2], ... retrieved for the question, then the "
    "question. Answer using ONLY these excerpts. Cite every fact inline with the label of the excerpt it comes from, in "
    "square brackets, e.g. [P1]; several as [P1] [P2]. Cite only labels that appear in the excerpts.\n\n{answer_format}"
)


RAGFLOW_NAIVE_PROMPT = (
    "You are an intelligent assistant. Please summarize the content of the dataset to answer the question. Answers "
    "need to consider chat history.\n      Here is the knowledge base:\n      {knowledge}\n      The above is the "
    "knowledge base.\n\n{answer_format}"
)
RAGFLOW_AGENTIC_RULES = (
    "\n\n### Answer format for this evaluation\nThese rules come on top of the ones above. Provenance stays mandatory: "
    "end every sentence that states a fact from the corpus with the handle of the passage it comes from, written "
    "exactly as [ID:n] where n is the ref number printed with that passage (for example [ID:3]; several as [ID:3] "
    "[ID:7]).\n{answer_format}"
)
RAGFLOW_EMPTY_RESPONSE = "Cannot determine: not in the data. Nothing relevant was retrieved from the files."


class RagflowSettings(BaseModel):
    """RAGFlow v1.0.0 baseline (eval/systems/ragflow.py; stack and model registration: ops/m1_ragflow.sh). The chat
    and embedding model ids name the instances ops/ragflow/bootstrap.py registers: the same local Qwen and the same
    embedding endpoint as OmniRAG. Retrieval settings are RAGFlow's own defaults; decoding is OmniRAG's (temperature
    0, neutral top_p and penalties). `{answer_format}` is replaced by OmniRAG's answer-format rules without the
    citation rule; `{knowledge}` is RAGFlow's slot for the retrieved chunks (naive mode)."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://127.0.0.1:9380"
    api_key_env: str = "RAGFLOW_API_KEY"
    chat_model: str = "omni-answer@omni-chat@OpenAI-API-Compatible"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B@omni-embed@OpenAI-API-Compatible"
    parser_id: str = "general"  # RAGFlow's built-in General parser and chunker (its default)
    language: str = "English"
    # The mode is the evaluated system, not a setting: `ragflow` = naive (Baseline 1, RAGFlow's default: retrieve then
    # answer, every retrieved chunk returned, citations inserted); `ragflow_agentic` = the Agentic thinking mode
    # (reasoning level 5), a secondary row. v1.0.0 removed the earlier Low/Medium/High/Ultra levels.
    # files RAGFlow rejects or fails to parse: `record` leaves them out (listed as unsupported in every result);
    # `convert` also uploads our own text conversion of them (eval/systems/text.py) as `<name>.txt`
    unsupported: Literal["record", "convert"] = "record"
    # native: POST /api/v1/chat/completions (reports the model tokens of the whole turn, agent steps included);
    # openai: POST /api/v1/openai/{chat}/chat/completions (its usage counts only the question and the answer)
    endpoint: Literal["native", "openai"] = "native"
    naive_prompt: str = RAGFLOW_NAIVE_PROMPT
    agentic_rules: str = RAGFLOW_AGENTIC_RULES  # appended to RAGFlow's own agentic template
    empty_response: str = RAGFLOW_EMPTY_RESPONSE  # RAGFlow's reply when retrieval finds nothing (naive mode)
    # RAGFlow sends enable_thinking only for model names containing "qwen3": with agent.thinking set, the adapter
    # refuses to run unless this is true (then RAGFlow runs the model default; recorded in the manifest)
    allow_thinking_mismatch: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    presence_penalty: float = 0.0  # RAGFlow's defaults are 0.4 / 0.7; OmniRAG sends none
    frequency_penalty: float = 0.0
    similarity_threshold: float = Field(0.2, ge=0, le=1)
    keywords_similarity_weight: float = Field(0.7, ge=0, le=1)
    top_n: int = Field(6, gt=0)
    top_k: int = Field(1024, gt=0)
    dataset_prefix: str = "omnirag"
    parse_timeout_s: float = Field(7200.0, gt=0)  # one corpus; past this, prepare fails (prepare_failed)
    poll_interval_s: float = Field(5.0, gt=0)
    request_timeout_s: float = Field(900.0, gt=0)  # one question (an agentic run can take minutes)


class LlamaIndexSettings(BaseModel):
    """LlamaIndex baselines (eval/systems/llamaindex_rag.py; extra `llamaindex`): `llamaindex_vector` (VectorStoreIndex,
    top-k dense retrieval, LlamaIndex's default compact synthesis) and `llamaindex_sql` (tabular files in a read-only
    SQLite queried by NLSQLTableQueryEngine, routed against the vector index of the other files by RouterQueryEngine
    with LLMSingleSelector). Calls go through OmniRAG's LLM client to the `answer` and `embed` roles. `{answer_format}`
    in `answer_rules` is replaced by OmniRAG's answer-format rules without the citation rule; the rules are appended
    to LlamaIndex's own system prompt of the synthesis (and refine) templates."""

    model_config = ConfigDict(extra="forbid")

    chunk_size: int = Field(512, gt=0)  # SentenceSplitter tokens (LlamaIndex's tokenizer)
    chunk_overlap: int = Field(64, ge=0)
    top_k: int = Field(5, gt=0)  # similarity_top_k (same passage count as bm25_top_k)
    # LLMMetadata.context_window; None = the answer endpoint's context_tokens
    context_window: int | None = Field(None, gt=0)
    answer_rules: str = "{answer_format}"


class LightRAGSettings(BaseModel):
    """LightRAG baseline (eval/systems/lightrag_rag.py; extra `lightrag`, pip lightrag-hku). One graph index per corpus
    under <index_root>/lightrag, built once and reused by every question and label (keyed by the corpus text and these
    settings). Calls go through OmniRAG's LLM client to the `answer` and `embed` roles. Retrieval and context budgets
    are LightRAG's defaults (recorded in the manifest). `{answer_format}` in `answer_rules` is replaced by OmniRAG's
    answer-format rules without the citation rule and passed as LightRAG's `user_prompt` (its "Additional
    Instructions" slot of the answer prompt)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["local", "global", "hybrid", "naive", "mix"] = "hybrid"
    chunk_token_size: int = Field(1200, gt=0)  # LightRAG's classic defaults (tiktoken gpt-4o-mini tokens)
    chunk_overlap_token_size: int = Field(100, ge=0)
    ingest_thinking: bool | None = False  # entity/relation extraction and summary calls; None = model default
    max_async: int | None = Field(None, gt=0)  # llm_model_max_async; None = the answer endpoint's max_concurrency
    llm_timeout_s: int = Field(900, gt=0)  # LightRAG's per-call timeout (its own default 240 s is below ours)
    embedding_timeout_s: int = Field(300, gt=0)
    answer_rules: str = "{answer_format}"


class JudgeSettings(BaseModel):
    """The evaluation judge (eval/judge.py, role `judge`); its prompts and retries are in eval/scoring.yaml."""

    model_config = ConfigDict(extra="forbid")

    max_parallel: int = Field(4, gt=0)  # results scored (judge calls) concurrently
    usd_cap: float = Field(5.0, gt=0)  # judge spend per scoring run (cached replies are free); reached -> scoring stops
    max_tokens: int = Field(600, gt=0)  # judge reply cap


class BaselineSettings(BaseModel):
    """Baselines (eval/systems): prompts and BM25 depth, and the RAGFlow section. `{answer_format}` in a prompt is
    replaced by OmniRAG's answer-format rules without the citation rule (omnirag/agent/prompts.py); the BM25 prompt
    adds its own citation rule for [P1]-style excerpt labels."""

    model_config = ConfigDict(extra="forbid")

    bm25_top_k: int = Field(5, gt=0)
    fullread_prompt: str = FULLREAD_PROMPT
    bm25_prompt: str = BM25_PROMPT
    ragflow: RagflowSettings = RagflowSettings()
    llamaindex: LlamaIndexSettings = LlamaIndexSettings()
    lightrag: LightRAGSettings = LightRAGSettings()


# The single source of the defaults of the three free-form sections (configs/default.yaml holds the same values; a
# test keeps them equal). A key a config leaves out takes its default here; an unknown key is a configuration error.
DEFAULT_COMPONENTS: dict[str, bool] = {
    "two_paths": True, "agentic": True, "planner": True, "reflection": True, "verification": True, "subagents": True,
    "parsergen": True, "thorough": False, "versions": True, "memory": True, "feedback_log": True,
}  # fmt: skip
DEFAULT_LIMITS: dict[str, int] = {
    "main_turns": 10, "subagent_steps": 6, "max_research_calls": 6, "research_max_words": 300, "verifier_steps": 6,
    "reflection_rounds": 2, "plan_concurrency": 2, "node_steps": 6, "card_concurrency": 4, "max_history_messages": 8,
    "show_budget": 1, "no_progress_turns": 2, "sql_timeout_s": 10, "sql_max_rows_model": 50,
}  # fmt: skip
DEFAULT_RETRIEVAL: dict[str, float | int | str] = {
    "chunk_words": 300, "overlap_words": 60, "embed_max_chars": 7500, "top_k": 6, "rrf_k": 60, "w_bm25": 1.0, "w_dense": 1.0,
    "result_style": "table",
    "query_instruction": "Instruct: Given a question about a team's documents and records, retrieve passages that "
                         "answer it\nQuery: ",
}  # fmt: skip


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["local", "api"] = "local"
    endpoints: dict[str, Endpoint]
    roles: dict[str, dict[str, str]]
    components: dict[str, bool] = {}  # missing keys: DEFAULT_COMPONENTS
    limits: dict[str, int] = {}  # missing keys: DEFAULT_LIMITS
    retrieval: dict[str, float | int | str] = {}  # missing keys: DEFAULT_RETRIEVAL
    paths: Paths = Paths()
    llm: LLMSettings = LLMSettings()
    budget: Budget = Budget()
    trace: TraceSettings = TraceSettings()
    ingest: IngestSettings = IngestSettings()
    vision: VisionSettings = VisionSettings()
    agent: AgentSettings = AgentSettings()
    prompts: PromptSettings = PromptSettings()
    verify: VerifySettings = VerifySettings()
    parsergen: ParsergenSettings = ParsergenSettings()
    reflect: ReflectSettings = ReflectSettings()
    planner: PlannerSettings = PlannerSettings()
    cards: CardSettings = CardSettings()
    versions: VersionSettings = VersionSettings()
    memory: MemorySettings = MemorySettings()
    feedback: FeedbackSettings = FeedbackSettings()
    optimizer: OptimizerSettings = OptimizerSettings()
    fullread: FullreadSettings = FullreadSettings()
    judge: JudgeSettings = JudgeSettings()
    baselines: BaselineSettings = BaselineSettings()

    @model_validator(mode="after")
    def _fill_defaults(self) -> Config:
        for section, defaults in (("components", DEFAULT_COMPONENTS), ("limits", DEFAULT_LIMITS),
                                  ("retrieval", DEFAULT_RETRIEVAL)):  # fmt: skip
            given = getattr(self, section)
            unknown = sorted(set(given) - set(defaults))
            if unknown:
                raise ValueError(f"unknown {section} key(s): {', '.join(unknown)} (known: {', '.join(defaults)})")
            setattr(self, section, {**defaults, **given})
        return self

    @model_validator(mode="after")
    def _check_roles(self) -> Config:
        for mode in ("local", "api"):
            if mode not in self.roles:
                raise ValueError(f"roles must contain mode '{mode}'")
        for mode, mapping in self.roles.items():
            for role, name in mapping.items():
                if name not in self.endpoints:
                    raise ValueError(f"roles.{mode}.{role} references unknown endpoint '{name}'")
        return self

    def endpoint_for(self, role: str) -> tuple[str, Endpoint]:
        try:
            name = self.roles[self.mode][role]
        except KeyError:
            raise KeyError(f"no endpoint for role '{role}' in mode '{self.mode}'") from None
        return name, self.endpoints[name]

    def enabled(self, component: str) -> bool:
        if component not in self.components:
            raise KeyError(f"unknown component '{component}'")
        return self.components[component]

    def api_key(self, endpoint_name: str) -> str:
        env = self.endpoints[endpoint_name].api_key_env
        if env is None:
            return "EMPTY"
        value = os.environ.get(env)
        if not value:
            raise ConfigError(f"environment variable {env} (api key for endpoint '{endpoint_name}') is not set")
        return value

    def text_check_role(self) -> str:
        """The role the text check calls: `verifier_text`, or `verify.text_fallback_role` when the endpoint of
        `verifier_text` needs an API key that is not set (and a fallback is configured)."""
        fallback = self.verify.text_fallback_role
        if fallback is None:
            return "verifier_text"
        try:
            _, ep = self.endpoint_for("verifier_text")
        except KeyError:
            return "verifier_text"  # reported as a missing role
        return fallback if ep.api_key_env is not None and not os.environ.get(ep.api_key_env) else "verifier_text"

    def roles_in_use(self, *, answering: bool = True, ingestion: bool = False, memory: bool = False) -> list[str]:
        """The model roles the enabled components call in this mode: answering (the agent and its stages) and/or
        ingestion (embeddings, image reading, source cards, parser generation); `memory` adds the `memory` role of the
        interactive entries (memory proposals and conflict checks) when `components.memory` is on."""
        on = self.components
        roles = ["embed"]
        if answering:
            roles.append("answer")
            if on["agentic"]:
                roles += ["router", "planner"] if on["planner"] else []
                roles += ["reflect"] if on["reflection"] else []
            roles += ["verifier_num", self.text_check_role()] if on["verification"] else []
        if ingestion:
            roles += ["vision", self.cards.role, *([self.parsergen.role] if on["parsergen"] else [])]
        if memory and on["memory"]:
            roles.append("memory")
        return list(dict.fromkeys(roles))

    def preflight(self, roles: Sequence[str], what: str = "this configuration") -> None:
        """Resolve the endpoint and API key of every role before any work starts; one ConfigError naming each missing
        role, endpoint and environment variable."""
        problems = []
        for role in dict.fromkeys(roles):
            try:
                name, ep = self.endpoint_for(role)
            except KeyError:
                problems.append(f"role '{role}' has no endpoint in mode '{self.mode}'")
                continue
            if ep.api_key_env is not None and not os.environ.get(ep.api_key_env):
                problems.append(f"role '{role}' -> endpoint '{name}' needs environment variable {ep.api_key_env} "
                                "(not set)")  # fmt: skip
        if problems:
            raise ConfigError(f"{what} cannot run: " + "; ".join(problems))

    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


# Dicts backed by a pydantic model: unknown leaf keys are rejected later by extra="forbid".
_MODEL_BACKED = {("paths",), ("llm",), ("budget",), ("trace",), ("ingest",), ("vision",), ("agent",), ("prompts",), ("verify",), ("parsergen",),
                 ("reflect",), ("planner",), ("cards",), ("versions",), ("memory",), ("feedback",), ("optimizer",), ("fullread",), ("judge",), ("baselines",),
                 ("baselines", "ragflow"), ("baselines", "llamaindex"), ("baselines", "lightrag")}  # fmt: skip


def _apply_override(data: dict[str, Any], override: str) -> None:
    key, sep, raw = override.partition("=")
    if not sep or not key:
        raise ConfigError(f"override '{override}' is not of the form key=value")
    parts = key.split(".")
    if parts[0] not in Config.model_fields:
        raise ConfigError(f"override of unknown top-level key '{parts[0]}'")
    if (parts[0],) in _MODEL_BACKED:
        data.setdefault(parts[0], {})
    node: Any = data
    for i, part in enumerate(parts):
        if not isinstance(node, dict):
            raise ConfigError(f"override path '{key}' runs through a non-dict value at '{'.'.join(parts[:i])}'")
        is_leaf = i == len(parts) - 1
        if not is_leaf and tuple(parts[: i + 1]) in _MODEL_BACKED:
            node.setdefault(part, {})  # a nested model section absent from the YAML (its defaults apply)
        model_backed = tuple(parts[:i]) in _MODEL_BACKED or (len(parts[:i]) == 2 and parts[0] == "endpoints")
        if part not in node and not (is_leaf and model_backed):
            raise ConfigError(f"override path '{key}' does not exist (no '{part}')")
        if is_leaf:
            try:
                node[part] = yaml.safe_load(raw)
            except yaml.YAMLError as exc:
                raise ConfigError(f"override '{override}' has an unparsable value") from exc
        else:
            node = node[part]


CONFIGS_DIR = DEFAULT_CONFIG.parent
_PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def profile_path(name: str) -> Path:
    """`configs/<name>.yaml` for a profile name (a trailing `.yaml` is accepted); ConfigError when there is none."""
    stem = name.removesuffix(".yaml")
    if not _PROFILE_NAME.match(stem):
        raise ConfigError(f"invalid profile name {name!r}")
    path = CONFIGS_DIR / f"{stem}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in CONFIGS_DIR.glob("*.yaml") if p.stem != DEFAULT_CONFIG.stem)
        raise ConfigError(f"unknown profile {name!r} (no {path}); available: {', '.join(available) or 'none'}")
    return path


def _merge(base: dict[str, Any], overlay: dict[str, Any], path: tuple[str, ...], source: str) -> None:
    """Deep-merge `overlay` into `base`: mappings merge, anything else replaces. A key the base does not have is a
    ConfigError, except in model-backed sections (pydantic rejects unknown keys there) and new endpoint names."""
    for key, value in overlay.items():
        here = (*path, key)
        if key not in base:
            open_level = path in _MODEL_BACKED or path == ("endpoints",) or (len(path) == 2 and path[0] == "endpoints")
            if not open_level:
                raise ConfigError(f"profile {source}: unknown key '{'.'.join(here)}'")
            base[key] = copy.deepcopy(value)
        elif isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value, here, source)
        else:
            base[key] = copy.deepcopy(value)


def _read_yaml(path: Path, what: str) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{what} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{what} must contain a YAML mapping")
    return data


def load_config(
    path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
    profiles: Sequence[str] | None = None,
) -> Config:
    """Load a YAML config (default: configs/default.yaml), deep-merge the overlay `profiles` (names of
    `configs/<name>.yaml`) in order, then apply dotted key=value overrides."""
    data = _read_yaml(Path(path or DEFAULT_CONFIG), "config file")
    for name in profiles or []:
        _merge(data, _read_yaml(profile_path(name), f"profile '{name}'"), (), name)
    for override in overrides or []:
        _apply_override(data, override)
    try:
        return Config.model_validate(data)
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        raise ConfigError(str(exc)) from exc
