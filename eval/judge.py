"""LLM judge (role `judge`): answer grading against the gold, claim-level support, conflict flagging.

Every call is traced (`<run_root>/judge/trace.jsonl`), cost-counted by the LLM client against its own cap
(`judge.usd_cap`: reaching it raises BudgetExceeded and the scoring stops) and cached on disk by (model, messages,
temperature) under `<run_root>/judge_cache/`, so re-scoring is free and deterministic. The judge is thread-safe (the
scorer runs `judge.max_parallel` results at once). A judge whose endpoint or key is missing fails at construction,
pointing to `--no-judge`.
The claim-support judge sees only the claim and the rendered cited evidence, never the gold.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

from omnirag.config import Config, ConfigError
from omnirag.llm import BudgetExceeded, CostMeter, LLMClient, LLMError, Transport
from omnirag.trace import Tracer

ROLE = "judge"

ANSWER_SYSTEM = (
    "You grade an answer to a question about a team's files against the reference answer. Reply with one JSON "
    'object: {"score": 0 | 0.5 | 1, "reason": "<short>"}. 1 = correct and complete (same facts as the reference, '
    "paraphrase and formatting differences are fine); 0.5 = partially correct or missing a required part; "
    "0 = wrong, unsupported or evasive."
)
CONFLICT_SYSTEM = (
    "The files contain conflicting values for the question, so a good answer reports BOTH conflicting values and "
    "explicitly says they conflict. Given the note describing the conflict and an answer, reply with one JSON "
    'object: {"flags_conflict": true | false, "reports_both_values": true | false, "reason": "<short>"}.'
)
SUPPORT_SYSTEM = (
    "You check whether evidence supports a claim. You see only the claim and the cited evidence. Reply with one JSON "
    'object: {"verdict": "supported" | "not_supported", "quote": "<the evidence sentence or row you relied on, or '
    'empty>"}. "supported" requires that every fact and number in the claim follows from the evidence.'
)


def parse_json_object(text: str | None) -> dict | None:
    """The first JSON object in a reply (fenced or not), or None."""
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE)
    for cand in (s, s[s.find("{") : s.rfind("}") + 1] if "{" in s else ""):
        try:
            d = json.loads(cand)
        except ValueError:
            continue
        if isinstance(d, dict):
            return d
    return None


def _score(d: dict) -> float | None:
    try:
        v = float(d["score"])
    except (KeyError, TypeError, ValueError):
        return None
    return v if v in (0.0, 0.5, 1.0) else None


class Judge:
    def __init__(
        self, config: Config, run_root: str | Path, settings: dict, *, transport: Transport | None = None
    ) -> None:
        try:
            config.preflight([ROLE], "the judge")
        except ConfigError as exc:
            raise ConfigError(f"{exc}. Score without the judge with --no-judge (accuracy is then a lower bound: "
                              "answers that need the judge count as wrong)") from None  # fmt: skip
        self.config = config
        self.run_root = Path(run_root)
        self.cache_dir = self.run_root / "judge_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tracer = Tracer(self.run_root / "judge", "judge", keep_records=config.trace.keep_records)
        self.llm = LLMClient(config, self.tracer, cost_meter=CostMeter(config.judge.usd_cap), transport=transport)
        self.model = config.endpoint_for(ROLE)[1].model
        j = settings.get("judge", {})
        self.retries = int(j.get("retries", 2))
        self.temperature = float(j.get("temperature", 0))
        self.stats = {
            "calls": 0,
            "cache_hits": 0,
            "cost_usd": 0.0,
            "cached_cost_usd": 0.0,
            "malformed": 0,
            "llm_errors": 0,
        }
        self._lock = threading.Lock()

    def _key(self, messages: list[dict]) -> str:
        blob = json.dumps({"model": self.model, "t": self.temperature, "m": messages}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _complete(self, messages: list[dict]) -> tuple[str, dict | None]:
        """(reply, record to cache). A cache hit returns no record; the caller caches a fresh reply only once it
        proved valid, so a malformed reply is asked again on a re-run instead of being frozen in the cache."""
        path = self.cache_dir / f"{self._key(messages)}.json"
        try:
            hit = json.loads(path.read_text(encoding="utf-8"))
            with self._lock:
                self.stats["cache_hits"] += 1
                self.stats["cached_cost_usd"] += float(hit.get("cost_usd", 0.0))
            return hit["content"], None
        except (OSError, ValueError, KeyError):
            pass
        try:
            res = self.llm.chat(ROLE, messages, temperature=self.temperature, max_tokens=self.config.judge.max_tokens,
                                component="judge")  # fmt: skip
        except BudgetExceeded as exc:
            raise BudgetExceeded(f"judge spend cap reached ({exc}; judge.usd_cap); the replies so far are cached: "
                                 "raise the cap and score again, or use --no-judge") from None  # fmt: skip
        content = res.content or ""
        with self._lock:
            self.stats["calls"] += 1
            self.stats["cost_usd"] += res.cost_usd
        return content, {"model": self.model, "content": content, "cost_usd": res.cost_usd,
                         "prompt_tokens": res.usage.prompt_tokens,
                         "completion_tokens": res.usage.completion_tokens}  # fmt: skip

    def _save(self, messages: list[dict], record: dict) -> None:
        path = self.cache_dir / f"{self._key(messages)}.json"
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")  # judge threads never share a temp file
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(path)

    def _ask(self, system: str, user: str, valid) -> dict | None:
        """One judge question with retries on malformed JSON; None when every attempt was unusable."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        first = messages
        for attempt in range(self.retries + 1):
            try:
                content, record = self._complete(messages)
            except LLMError:
                with self._lock:
                    self.stats["llm_errors"] += 1  # a failed call, not a malformed reply
                continue
            d = parse_json_object(content)
            if d is not None and valid(d):
                if record is not None:
                    self._save(messages, record)
                    if messages is not first:
                        self._save(first, record)  # alias: a re-run finds the valid reply at the first prompt
                return d
            with self._lock:
                self.stats["malformed"] += 1
            messages = [*messages[:2], {"role": "user", "content": user + f"\n\nReply with the JSON object only "
                                        f"(attempt {attempt + 2})."}]  # fmt: skip
        return None

    # ------------------------------------------------------------------ the three judgements
    def grade_answer(self, question: str, reference: str, answer: str, rules: str = "") -> dict:
        user = f"Question: {question}\n\nReference answer: {reference}\n\nAnswer to grade:\n{answer[:4000]}"
        if rules:
            user += f"\n\nRule: {rules}"
        d = self._ask(ANSWER_SYSTEM, user, lambda d: _score(d) is not None)
        if d is None:
            return {"score": None, "reason": "judge reply unusable"}
        return {"score": _score(d), "reason": str(d.get("reason", ""))}

    def flags_conflict(self, question: str, note: str, answer: str) -> dict:
        user = f"Question: {question}\n\nConflict note: {note}\n\nAnswer:\n{answer[:4000]}"
        ok = lambda d: isinstance(d.get("flags_conflict"), bool) and isinstance(d.get("reports_both_values"), bool)
        d = self._ask(CONFLICT_SYSTEM, user, ok)
        if d is None:
            return {"ok": None, "reason": "judge reply unusable"}
        return {"ok": bool(d["flags_conflict"] and d["reports_both_values"]), "reason": str(d.get("reason", ""))}

    def claim_support(self, claim: str, evidence: str, label: str = "Cited evidence") -> dict:
        user = f"Claim: {claim}\n\n{label}:\n{evidence}"
        d = self._ask(SUPPORT_SYSTEM, user, lambda d: d.get("verdict") in ("supported", "not_supported"))
        if d is None:
            return {"verdict": "error", "quote": ""}
        return {"verdict": d["verdict"], "quote": str(d.get("quote", ""))}


__all__ = ["Judge", "parse_json_object"]
