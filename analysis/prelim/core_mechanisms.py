"""Failure mechanisms of the chunked baselines on the core sets (synth easy/hard + public), from traces only.

Gold evidence locators are read here only to decide what evidence a question needs (analysis-side; nothing goes to
any model). Every wrong answer of RAGFlow (rep 1) and BM25 RAG (reps 1-3) on an answerable question gets one primary
mechanism, first match wins:

  M0 source not ingested  a needed .db/.sqlite was rejected at upload or the corpus could not be prepared (RAGFlow)
  C1 chart absent         a needed image was dropped as "no text content" (BM25)
  C2 chart garbled        a needed image reached the context only as OCR text (RAGFlow), answer wrong
  A  aggregation          the question aggregates many records (synth A1-A4, A6, A8, A9; BIRD); measured record
                          coverage reported where the locator lists the records (A6) or they are recomputable (A8)
  D  passage missed       single-passage question (FinanceBench, A5, A7 doc part) whose needed values are not in context
  E  reasoning            needed values are in context, answer still wrong
Unanswerable questions answered anyway are counted apart (U).
Run: python3 core_mechanisms.py -> out/core_mechanisms.csv, out/core_summary.md
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict

from common import OUT, REPO, context_chunks, load_json, norm, records, traces

AGG = {"A1", "A2", "A3", "A4", "A6", "A8", "A9", "bird"}
IMG = (".png", ".jpg", ".jpeg")
KIND_PREFIX = {"registration": "Registration -", "per_diem": "Per diem -"}


def gold() -> dict[str, dict]:
    out = {}
    for s in ("core_easy", "core_hard", "core_public"):
        with open(REPO / "eval/gold" / f"{s}.jsonl") as f:
            for line in f:
                x = json.loads(line)
                out[x["id"]] = x
    return out


def needed_expenses(g: dict, corpus: str) -> set[str] | None:
    t = g["template"]
    if t == "A6":
        for e in g["evidence"]:
            m = re.search(r"\(\d+ lines: ([^)]*)\)", e["locator"])
            if m:
                return set(re.findall(r"EXP-\d{4}", m.group(1)))
    if t == "A8":
        p = g["params"]
        pre = KIND_PREFIX[p["kind"]]
        with open(REPO / "data/corpora" / corpus / "files/finance/expenses_2026.csv", newline="") as f:
            return {r["expense_id"] for r in csv.DictReader(f)
                    if r["description"].startswith(pre) and r["date"][:7] in p["months"]}
    return None


def value_strings(g: dict) -> list[str]:
    """Numbers a single-passage question's locator names (FinanceBench 'page 67: 65,398')."""
    vals = []
    for e in g["evidence"]:
        m = re.search(r"page \d+:\s*(.*)", e["locator"])
        if m:
            vals += re.findall(r"\d[\d,]*\.?\d*", m.group(1))
    return vals


def main() -> None:
    G = gold()
    qtext = {}
    for s in ("core_easy", "core_hard", "core_public"):
        with open(REPO / "eval/data/questions" / f"{s}.jsonl") as f:
            for line in f:
                q = json.loads(line)
                qtext[q["id"]] = q
    runs = [("ragflow", "F_core_ragflow", "ragflow", [1]), ("bm25rag", "F_core_bm25rag", "bm25rag", [1, 2, 3])]
    out = []
    for name, label, sysdir, reps in runs:
        recs = records(label)
        for rep in reps:
            trs = traces(label, sysdir, rep)
            for qid, g in G.items():
                if (qid, rep) not in recs:
                    continue
                rec = recs[(qid, rep)]
                tr = trs.get(qid, {})
                corpus = qtext[qid]["corpus"]
                t = g["template"] if not g["template"] in ("financebench", "tatqa", "chartqa", "bird") else g["template"]
                bench = t if t in ("financebench", "tatqa", "chartqa", "bird") else "synth"
                files = [e["file"] for e in g["evidence"]]
                ctx = context_chunks(tr)
                ctx_files = {c["file"] for c in ctx}
                ctx_text = norm(" ".join(c["text"] for c in ctx)).replace("\xa0", " ")
                rejected = {u["file"] for u in tr.get("unsupported_files") or []}
                skipped = {u["file"] for u in tr.get("skipped_files") or []}
                answerable = g["answer"]["type"] != "abstain"
                row = {"system": name, "rep": rep, "qid": qid, "bench": bench, "template": t, "answerable": answerable,
                       "correct": bool(rec["correct"]), "abstained": bool(rec["abstained"]),
                       "error": (rec["error"] or "")[:60], "file_recall": rec["file_recall"],
                       "needed_files": ";".join(files)}
                need = needed_expenses(g, corpus)
                if need:
                    seen = {e for e in need if re.search(rf"\b{e}\b", ctx_text)}
                    row["n_needed_records"] = len(need)
                    row["n_covered_records"] = len(seen)
                m = [re.search(r"\((\d+) runs?", e["locator"]) for e in g["evidence"]]
                m = [x for x in m if x]
                if m:
                    row["n_needed_records"] = int(m[0].group(1))
                    row["n_run_rows_in_ctx"] = len(set(re.findall(r"\bR-\d{5}\b", ctx_text)))
                vals = value_strings(g)
                if vals:
                    row["needed_values_in_ctx"] = all(v in ctx_text for v in vals)
                mech = ""
                if not answerable:
                    mech = "" if rec["correct"] else "U answered an unanswerable question"
                elif not rec["correct"]:
                    if rec["error"] or any(f in rejected for f in files if f.endswith((".db", ".sqlite"))):
                        mech = "M0 structured source not ingested"
                    elif any(f in skipped for f in files if f.lower().endswith(IMG)):
                        mech = "C1 chart absent (image has no text)"
                    elif any(f.lower().endswith(IMG) and f in ctx_files for f in files):
                        mech = "C2 chart garbled (OCR text only)"
                    elif t in AGG:
                        mech = "A aggregation over many records"
                    elif vals and not row.get("needed_values_in_ctx"):
                        mech = "D needed passage not retrieved"
                    elif any(f not in ctx_files for f in files):
                        mech = "D needed passage not retrieved"
                    else:
                        mech = "E reasoning with evidence in context"
                row["mechanism"] = mech
                out.append(row)
    keys = []
    for r in out:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "core_mechanisms.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)

    L = ["# Core sets: failure mechanisms of chunked RAG (answerable questions)\n"]
    for name in ("ragflow", "bm25rag"):
        rs = [r for r in out if r["system"] == name]
        nrep = len({r["rep"] for r in rs})
        ans = [r for r in rs if r["answerable"]]
        c = Counter(r["mechanism"] for r in ans if r["mechanism"])
        L.append(f"## {name} ({nrep} rep{'s' if nrep > 1 else ''}; {len(ans)} answerable question-runs, "
                 f"{sum(r['correct'] for r in ans)} correct)\n")
        L.append("| mechanism | wrong answers | by benchmark/template |")
        L.append("|---|---|---|")
        for k, v in sorted(c.items()):
            by = Counter(r["template"] for r in ans if r["mechanism"] == k)
            L.append(f"| {k} | {v} | {dict(sorted(by.items()))} |")
        u = [r for r in rs if not r["answerable"]]
        L.append(f"\nUnanswerable: {len(u)} question-runs, answered anyway {sum(not r['correct'] for r in u)}.\n")
    L.append("## Record coverage on aggregation questions (rep 1)\n")
    L.append("| system | qid | template | needed records | covered in context | run rows in context | correct |")
    L.append("|---|---|---|---|---|---|---|")
    for r in out:
        if r["rep"] == 1 and r.get("n_needed_records") and r["answerable"]:
            L.append(f"| {r['system']} | {r['qid']} | {r['template']} | {r['n_needed_records']} | "
                     f"{r.get('n_covered_records', '-')} | {r.get('n_run_rows_in_ctx', '-')} | {r['correct']} |")
    (OUT / "core_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
