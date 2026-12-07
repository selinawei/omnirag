"""Strict policy-only rerun: `eval.run` where, for the listed questions of this label, the first full-read call is
the original freeze-3 call (the empty reply cut at the cap, kept in runs/_superseded/<label>/) instead of a new one.
FullReadSystem then makes only its low-effort second call. usage: uv run python ops/fullread_strict_replay.py LABEL <eval.run args> (as in ops/api_runs.sh fullread). The question list
is ops/fullread_strict_replay.json (RUNS.md, "Strict rerun of the 12 redone first calls")."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(ROOT))
from eval.systems.base import SingleCallSystem, SystemOutput  # noqa: E402
from eval.systems.fullread import FullReadSystem  # noqa: E402
from eval.run import main  # noqa: E402

label = sys.argv[1]
qids = set(json.load(open(Path(__file__).with_name("fullread_strict_replay.json")))[label])
FIELDS = ("answer", "claims", "abstained", "abstain_reason", "evidence_ids", "usage", "latency_s", "trace_path", "error")
IDENT = ("qid", "set", "corpus", "question", "system", "rep", "label")
orig_single, orig_full = SingleCallSystem.answer, FullReadSystem.answer


def single(self, q):
    if q.id in qids and not getattr(self, "_effort", {}).get(q.id):
        r = json.load(open(ROOT / f"runs/_superseded/{label}/fullread/1/{q.id}.json"))
        assert r["finish_reason"] == "length" and not r["answer"].strip() and not r["error"], q.id
        details = {k: v for k, v in r.items() if k not in FIELDS + IDENT}
        return SystemOutput(**{k: r[k] for k in FIELDS}, details=details)
    return orig_single(self, q)


def full(self, q):
    out = orig_full(self, q)
    if q.id in qids:
        assert out.details.get("retry_effort"), q.id
        out.details["first_try"]["source"] = "original freeze-3 call (runs/_superseded), not called again"
    return out


SingleCallSystem.answer, FullReadSystem.answer = single, full
sys.exit(main(sys.argv[2:]))
