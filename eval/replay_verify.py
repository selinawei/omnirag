"""Verification replay (V-A / V-B): OmniRAG's verifier applied to another run's answers, as a new run label.

    python -m eval.replay_verify --source-label B_oolong_ragflow --label VA_oolong_ragflow [--source-system ragflow]
        [--source-field answer|draft] [--source-rep 1] [--index current|source] [--set S] [--corpora a,b]
        [--limit N] [--concurrency 4] [--profile P] [--config C] [--override KEY=VALUE] [--runs-dir runs]
        [--hardware H] [--force-mixed]

For every question the source run answered (the qids of its result files, whichever invocation wrote them), the
source text (`answer`: the system's final answer, the default for a
baseline; `draft`: an OmniRAG run's pre-verification draft, the default for an OmniRAG source, read as `eval.score`
reads it) is handed to `omnirag.verify.verify` exactly as `OmniRAG.answer` hands its draft: the question, the text,
its claims and fresh tool contexts over OmniRAG's index of the question's corpus. The current config is used
(`--profile/--config/--override` as in `eval.run`), so the verifier models are a config choice.

Index (`--index`): `current` (default for a baseline source) is the index of the current config,
`<paths.index_dir>/<corpus>@<ingest fingerprint>`; `source` (default for an OmniRAG source) is the index the source
run answered from (its manifest), so the draft's own `sql:`/`calc:` ids resolve. The index must exist: nothing is
ingested (a missing or mismatching index fails that corpus with `prepare_failed`).

The output is an ordinary run label written by `eval.run.run_eval` (`runs/<label>/omnirag_verify/1/<qid>.json`,
`manifest.json`, resume, `MAX_CONCURRENCY`, endpoint-down stop, spend cap), so `python -m eval.score --label <label>`
scores the source text as the draft (`draft_answer`) and the verified text as the final answer: its draft -> final
transitions are the verifier's effect on that source. The manifest records the source (`replay_of`: label, system,
rep, field, index mode, source commit and config fingerprint).

Per question: a source result that is missing or an error gives a deterministic error result (`source_missing:` /
`source_error:`, wrong for draft and final alike, never retried); an abstaining or empty source is not verified (the
pipeline does not verify an abstention): the result keeps it, with `verification_summary.skipped`. Citation markers
of other systems (`[P3]` of BM25, `[ID:2]` of RAGFlow) are taken out of the text handed to the verifier; the draft
recorded for scoring is the source text unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.run import (
    MAX_CONCURRENCY,
    VERIFY_REPLAY,
    RunMismatch,
    read_result,
    run_eval,
    served_models,
    split_profiles,
    write_json,
)
from eval.score import draft_answer, load_scoring
from eval.sets import ROOT, Question
from eval.systems.base import SystemOutput, empty_usage
from eval.systems.omnirag_sys import OmniRAGSystem, check_no_memory, output_from_result
from omnirag.answer import parse_abstention, split_claims
from omnirag.config import Config, ConfigError, load_config
from omnirag.ingest.fingerprint import index_dir_for
from omnirag.llm import BudgetExceeded, ContextTooLong, LLMClient, LLMError
from omnirag.pipeline import OmniRAG, question_usage
from omnirag.store.render import UNRESOLVED, render_evidence
from omnirag.verify import verify

# citation markers of other systems: BM25 "[P3]", "[P1, P2]"; RAGFlow "[ID:2]"
FOREIGN_CITE = re.compile(r"[ \t]?\[\s*(?:P\d+|ID:\s*\d+)(?:\s*[,;]\s*(?:P\d+|ID:\s*\d+))*\s*\]")
FIELDS = ("answer", "draft")
INDEX_MODES = ("current", "source")


def strip_foreign_citations(text: str) -> str:
    return FOREIGN_CITE.sub("", text or "")


# ---------------------------------------------------------------------------------------------- the source run
class Source:
    """The run whose answers are verified: `runs/<label>/<system>/<rep>/<qid>.json` and its manifest."""

    def __init__(self, runs_dir: Path, label: str, system: str | None = None, rep: int = 1,
                 field: str | None = None) -> None:  # fmt: skip
        self.label = label
        self.root = Path(runs_dir) / label
        if not self.root.is_dir():
            raise ValueError(f"no source run {self.root}")
        self.manifest = read_result(self.root / "manifest.json") or {}
        systems = sorted(p.name for p in self.root.iterdir() if p.is_dir() and (p / str(rep)).is_dir()
                         and p.name not in ("judge", "judge_cache"))  # fmt: skip
        if system is None:
            if len(systems) != 1:
                raise ValueError(f"source {label} has systems {systems}: name one with --source-system")
            system = systems[0]
        if not (self.root / system / str(rep)).is_dir():
            raise ValueError(f"source {label} has no results for {system}/{rep}")
        self.system, self.rep = system, rep
        self.omnirag = system.startswith("omnirag")
        self.field = field or ("draft" if self.omnirag else "answer")
        if self.field not in FIELDS:
            raise ValueError(f"--source-field must be one of {FIELDS}")
        self.settings = load_scoring()

    def result(self, qid: str) -> dict | None:
        return read_result(self.root / self.system / str(self.rep) / f"{qid}.json")

    def text(self, rec: dict) -> tuple[str | None, bool, str]:
        """(source text, abstained, where it came from) of a result; text None when the field cannot be found."""
        if self.field == "answer":
            return str(rec.get("answer") or ""), bool(rec.get("abstained")), "answer"
        text, where = draft_answer(rec, self.root, self.settings)
        if text is None:
            if rec.get("abstained"):  # stopped before verification (reflection abstained): the draft is the answer
                return str(rec.get("answer") or ""), True, "answer(abstained before verification)"
            return None, False, "missing"
        summary = rec.get("verification_summary") if isinstance(rec.get("verification_summary"), dict) else {}
        abstained = parse_abstention(text)[0] or (bool(summary.get("skipped")) and bool(rec.get("abstained")))
        return text, abstained, f"draft({where})"

    def index_dir(self, corpus: str) -> Path | None:
        info = (self.manifest.get("systems_info") or {}).get(f"{self.system}/{self.rep}") or {}
        path = (info.get("indexes") or {}).get(corpus)
        return Path(path) if path else None

    def qids(self) -> list[str]:
        """The questions the source answered: the qids of its result files for this system and repetition (a retry
        invocation on some corpora adds to the same directory, so the files, not one invocation, are the source)."""
        out = []
        for f in sorted((self.root / self.system / str(self.rep)).glob("*.json")):
            rec = read_result(f)
            if rec and rec.get("qid") is not None:
                out.append(str(rec["qid"]))
        return out

    def corpora(self) -> list[str] | None:
        """The union of the corpora of the source's invocations; None when any invocation ran every corpus."""
        found: list[str] = []
        for inv in self.manifest.get("invocations") or []:
            if not inv.get("corpora"):
                return None
            found += [c for c in inv["corpora"] if c not in found]
        return found or None

    def sets(self) -> str | None:
        """The question sets of the source run (its invocations), as an `eval.run --set` value."""
        names: list[str] = []
        for inv in self.manifest.get("invocations") or []:
            for n in str(inv.get("sets") or "").split(","):
                if n.strip() and n.strip() not in names:
                    names.append(n.strip())
        return ",".join(names) or None

    def info(self, index_mode: str) -> dict[str, Any]:
        return {"source_label": self.label, "source_system": self.system, "source_rep": self.rep,
                "source_field": self.field, "index_mode": index_mode, "source_commit": self.manifest.get("commit"),
                "source_config_fingerprint": self.manifest.get("config_fingerprint"),
                "source_models": self.manifest.get("models")}  # fmt: skip


# ---------------------------------------------------------------------------------------------- the system
class VerifyReplaySystem(OmniRAGSystem):
    """`OmniRAGSystem` whose `answer` verifies the source text instead of drafting one; `prepare` opens the index
    (never ingests). One tracer and cost meter per run directory, as for OmniRAG."""

    name = VERIFY_REPLAY

    def __init__(self, config: Config, run_dir: str | Path, index_root: str | Path, source: Source,
                 index_mode: str, *, transport: Any = None) -> None:  # fmt: skip
        super().__init__(config, run_dir, index_root, transport=transport)
        if index_mode not in INDEX_MODES:
            raise ValueError(f"--index must be one of {INDEX_MODES}")
        if index_mode == "source" and not source.omnirag:
            raise ValueError(f"--index source needs an OmniRAG source run ({source.system} has no index)")
        self.source, self.index_mode = source, index_mode

    def index_for(self, corpus: str) -> Path:
        if self.index_mode == "source":
            path = self.source.index_dir(corpus)
            if path is None:
                raise ValueError(f"the source manifest names no index for {corpus}")
            return path
        return index_dir_for(self.index_root, corpus, self.config)

    def _rag(self, corpus: str) -> OmniRAG:
        with self._lock:
            if corpus not in self._rags:
                rag = OmniRAG(self.config, self.index_for(corpus), run_dir=self.run_dir, transport=self.transport,
                              migrate=False)  # fmt: skip  # an index another run made: never migrated here
                rag.tracer = self.tracer
                rag.llm = LLMClient(self.config, self.tracer, cost_meter=self.cost_meter, transport=self.transport)
                self._rags[corpus] = rag
            return self._rags[corpus]

    def prepare(self, corpus_dir: Path, *, reprocess_degraded: bool = True) -> None:
        rag = self._rag(Path(corpus_dir).parent.name)
        _ = rag.index  # opens the store and the retrieval index: missing or mismatching fails this corpus here
        check_no_memory(rag)

    def manifest_info(self) -> dict[str, Any]:
        sources, degraded_info = self.index_contents()
        return {"indexes": {c: str(r.index_dir) for c, r in sorted(self._rags.items())}, "sources": sources,
                "degraded": degraded_info, "replay": self.source.info(self.index_mode)}  # fmt: skip

    def answer(self, q: Question) -> SystemOutput:
        t0 = time.perf_counter()
        info = {"source_label": self.source.label, "source_system": self.source.system, "source_rep": self.source.rep}
        rec = self.source.result(q.id)
        if rec is None:
            return SystemOutput(answer="", error=f"source_missing: no result for {q.id} in {self.source.label}",
                                details={**info, "draft_answer": ""})  # fmt: skip
        if rec.get("error"):
            return SystemOutput(answer="", error=f"source_error: {str(rec['error'])[:300]}",
                                details={**info, "draft_answer": ""})  # fmt: skip
        text, abstained, where = self.source.text(rec)
        info["source_text_from"] = where
        if text is None:
            return SystemOutput(answer="", error=f"source_missing: no {self.source.field} for {q.id}",
                                details={**info, "draft_answer": ""})  # fmt: skip
        if abstained or not text.strip():
            reason = (rec.get("abstain_reason") or parse_abstention(text)[1]) if abstained else None
            return SystemOutput(answer=text, abstained=abstained, abstain_reason=reason, usage=empty_usage(),
                                latency_s=round(time.perf_counter() - t0, 3), trace_path=self.trace_path,
                                details={**info, "draft_answer": None, "verification_summary": {
                                    "skipped": "source abstained" if abstained else "empty source"}})  # fmt: skip
        try:
            res, unresolved = self.verify_text(q, text)
        except BudgetExceeded:
            raise
        except ContextTooLong as exc:
            return SystemOutput(answer="", error=f"context_overflow: {exc}", trace_path=self.trace_path,
                                details={**info, "draft_answer": text})  # fmt: skip
        except (LLMError, OSError, ValueError, KeyError) as exc:
            return SystemOutput(answer="", error=f"{type(exc).__name__}: {exc}", trace_path=self.trace_path,
                                details={**info, "draft_answer": text})  # fmt: skip
        out = output_from_result(res)
        out.details.update(info)
        if unresolved:  # cited ids of the source that this index does not hold (e.g. a draft over another index)
            out.details["source_ids_unresolved"] = unresolved
        return out

    def verify_text(self, q: Question, text: str) -> tuple[Any, list[str]]:
        """`OmniRAG.answer`'s verification stage on `text` (the same call, result assembly and draft bookkeeping):
        (the QAResult, the source's cited ids this index cannot resolve)."""
        rag = self._rag(q.corpus)
        rag.preflight(answering=True)
        if not self.config.components["verification"]:
            raise ConfigError("components.verification is off: nothing to replay")
        t0 = time.perf_counter()
        tracer = rag.tracer.for_question(q.id)
        given = strip_foreign_citations(text)
        with tracer.span("answer", "step", name="verify_replay", input={"question": q.question,
                                                                        "source": self.source.label}) as span:  # fmt: skip
            ctx = rag.new_context(tracer)
            v = verify(q.question, given, split_claims(given), lambda: rag.new_context(tracer), context="")
            result = rag._result(q.question, v.answer, list(v.steps), "fast", ctx)
            result.draft_answer = text  # always the source text: eval.score scores it as the draft
            result.claims = v.claims
            result.verification_summary = v.summary or ({"skipped": v.skipped} if v.skipped else None)
            if v.abstained:
                result.abstained, result.abstain_reason = True, v.abstain_reason
            span.set_output({"answer": v.answer, "abstained": result.abstained, "cited": list(result.evidence)})
        result.usage = question_usage(rag.tracer, q.id)
        result.latency_s = round(time.perf_counter() - t0, 3)
        unresolved = {i for c in split_claims(given) for i in c.evidence_ids
                      if render_evidence(ctx.store, i, 200) == UNRESOLVED}  # fmt: skip
        return result, sorted(unresolved)


# ---------------------------------------------------------------------------------------------- driver
def replay(*, source_label: str, label: str, config: Config, source_system: str | None = None,
           source_field: str | None = None, source_rep: int = 1, index_mode: str | None = None,
           sets: str | None = None, corpora: Sequence[str] | None = None, limit: int | None = None,
           concurrency: int = 1, profiles: Sequence[str] = (), custom_config: bool = False,
           runs_dir: Path | None = None, index_root: Path | None = None, hardware: str | None = None,
           force_mixed: bool = False, transport: Any = None, check_keys: bool = True, log=print,
           model_probe=None, root: Path = ROOT) -> dict:  # fmt: skip
    runs = Path(runs_dir if runs_dir is not None else root / config.paths.runs_dir)
    source = Source(runs, source_label, source_system, source_rep, source_field)
    mode = index_mode or ("source" if source.omnirag else "current")
    sets = sets or source.sets()
    if not sets:
        raise ValueError("the source manifest names no question set: pass --set")
    qids = source.qids()  # the questions the source answered, whichever invocation answered them
    if not qids:
        raise ValueError(f"source {source_label} has no result files for {source.system}/{source.rep}")
    if corpora is None:
        corpora = source.corpora()  # with qids this only narrows the set; None when any invocation ran them all
    if not config.components["verification"]:
        raise ConfigError("components.verification is off: nothing to replay")

    def factory(name: str, cfg: Config, run_dir: Path, idx_root: Path) -> VerifyReplaySystem:
        return VerifyReplaySystem(cfg, run_dir, idx_root, source, mode, transport=transport)

    manifest = run_eval(label=label, sets=sets, systems=[VERIFY_REPLAY], config=config, profiles=profiles,
                        custom_config=custom_config, repeats=1, concurrency=concurrency, runs_dir=runs,
                        index_root=index_root, limit=limit, corpora=corpora, qids=qids, hardware=hardware,
                        force_mixed=force_mixed, factory=factory, log=log, check_keys=check_keys,
                        model_probe=model_probe, root=root)  # fmt: skip
    manifest["replay_of"] = source.info(mode)
    write_json(runs / label / "manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eval.replay_verify", description=__doc__.split("\n\n")[0])
    p.add_argument("--source-label", required=True, help="the run whose answers are verified (runs/<label>/)")
    p.add_argument("--label", required=True, help="the new run label (runs/<label>/)")
    p.add_argument("--source-system", help="system directory of the source label (default: its only one)")
    p.add_argument("--source-field", choices=FIELDS,
                   help="answer: the final answer (default for baselines); draft: OmniRAG's pre-verification draft "
                        "(default for an OmniRAG source)")  # fmt: skip
    p.add_argument("--source-rep", type=int, default=1)
    p.add_argument("--index", choices=INDEX_MODES, dest="index_mode",
                   help="current: the current config's index (default for baselines); source: the source run's index "
                        "(default for an OmniRAG source)")  # fmt: skip
    p.add_argument("--set", dest="sets", help="question sets (default: the source run's)")
    p.add_argument("--corpora", help="comma list: only these corpora (default: every corpus the source answered)")
    p.add_argument("--limit", type=int, help="only the first N questions (smoke tests)")
    p.add_argument("--concurrency", type=int, default=1, help=f"1 to {MAX_CONCURRENCY}")
    p.add_argument("--profile", action="append", default=[], help="overlay configs/<name>.yaml; repeatable")
    p.add_argument("--config", help="base config YAML path instead of configs/default.yaml")
    p.add_argument("--override", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
                   help="dotted config override, repeatable (e.g. the verifier model)")  # fmt: skip
    p.add_argument("--runs-dir", help="default: paths.runs_dir of the config")
    p.add_argument("--hardware", help="hardware note for the manifest")
    p.add_argument("--force-mixed", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    profiles = split_profiles(a.profile)
    try:
        config = load_config(a.config, a.overrides, profiles=profiles)
        manifest = replay(
            source_label=a.source_label, label=a.label, config=config, source_system=a.source_system,
            source_field=a.source_field, source_rep=a.source_rep, index_mode=a.index_mode, sets=a.sets,
            corpora=[c for c in (a.corpora or "").split(",") if c.strip()] or None, limit=a.limit,
            concurrency=a.concurrency, profiles=profiles, custom_config=bool(a.config),
            runs_dir=Path(a.runs_dir) if a.runs_dir else None, hardware=a.hardware, force_mixed=a.force_mixed,
            model_probe=served_models,
        )  # fmt: skip
    except (RunMismatch, ConfigError, ValueError) as exc:
        print(f"eval.replay_verify: {exc}", file=sys.stderr)
        return 2
    print(f"{manifest['status']}: spent ${manifest['spent_usd']:.4f}; score with: python -m eval.score --label "
          f"{a.label}")  # fmt: skip
    print(json.dumps(manifest["replay_of"]))
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
