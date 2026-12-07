"""OOLONG evidence coverage: chunked RAG (RAGFlow, BM25) vs OmniRAG's SQL path.

Needed records per question are recomputed from the question's own filter (user ids, month, date range, two named
users) over the stored table; questions without a filter need every record. No gold answer is read.

Chunked RAG coverage = |needed rows that appear complete in the context the model saw| / |needed|.
OmniRAG coverage    = |needed rows inside the scope of its SQL| / |needed|, where scope = rows passing the
                      FROM/WHERE of every run_sql call with label predicates set to true (a label predicate selects
                      what to count among the needed records; it does not drop records from the evidence).
Run: python3 oolong_coverage.py  -> out/oolong_per_question.csv, out/oolong_summary.md
"""

from __future__ import annotations

import csv
import re
import statistics as st
from collections import defaultdict
from datetime import datetime

from common import OUT, norm, questions, records, ro_db, rows_in_text, context_chunks, traces, where_clauses

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def table(corpus: str):
    con = ro_db(corpus)
    rows = con.execute("SELECT _rid, date, user, instance, label FROM data").fetchall()
    return con, rows


def needed(question: str, rows) -> tuple[str, set[int]]:
    q = question
    m = re.search(r"associated with user IDs ([\d,\sand]+?)\.", q)
    if m:
        users = {int(u) for u in re.findall(r"\d+", m.group(1))}
        return "user filter", {r[0] for r in rows if r[2] in users}
    m = re.search(r"User (\d+) or User (\d+)", q)
    if m:
        users = {int(m.group(1)), int(m.group(2))}
        return "two users", {r[0] for r in rows if r[2] in users}
    m = re.search(r"occur in (\w+) of any year", q)
    if m:
        mo = MONTHS[m.group(1).lower()]
        return "month filter", {r[0] for r in rows if int(r[1][5:7]) == mo}
    m = re.search(r"between (\w{3} \d{2}, \d{4}) and (\w{3} \d{2}, \d{4}), inclusive", q)
    if m:
        a, b = (datetime.strptime(x, "%b %d, %Y").date().isoformat() for x in m.groups())
        return "date range", {r[0] for r in rows if a <= r[1] <= b}
    return "all records", {r[0] for r in rows}


LABEL_PRED = [
    re.compile(r"""(?:\w+\.)?(?:LOWER|UPPER|TRIM)?\(?\s*"?label"?\s*\)?\s*(?:=|==|!=|<>)\s*'[^']*'""", re.I),
    re.compile(r"""(?:\w+\.)?"?label"?\s+(?:NOT\s+)?IN\s*\([^)]*\)""", re.I),
    re.compile(r"""(?:\w+\.)?"?label"?\s+(?:NOT\s+)?LIKE\s*'[^']*'""", re.I),
]


def sql_scope(con, sqls: list[str]) -> tuple[set[int] | None, int]:
    """Union of rows in scope over `sqls`; None when no query read the data table. Second value: queries whose
    WHERE could not be re-executed (counted, scope then taken from the others)."""
    scope: set[int] | None = None
    failed = 0
    all_rids = None
    for sql in sqls:
        for w in where_clauses(sql, "data"):
            if w is None:
                if all_rids is None:
                    all_rids = {r[0] for r in con.execute("SELECT _rid FROM data")}
                scope = (scope or set()) | all_rids
                continue
            for p in LABEL_PRED:
                w = p.sub(" 1=1 ", w)
            try:
                got = {r[0] for r in con.execute(f"SELECT _rid FROM data WHERE {w}")}
            except Exception:  # noqa: BLE001
                failed += 1
                continue
            scope = (scope or set()) | got
    return scope, failed


def main() -> None:
    qs = questions("bench_oolong")
    systems = {"ragflow": ("B_oolong_ragflow", "ragflow"), "bm25rag": ("B_oolong_bm25rag", "bm25rag"),
               "omnirag": ("B7_oolong_omnirag", "omnirag")}
    tabs = {}
    out_rows = []
    for name, (label, sysdir) in systems.items():
        recs = records(label)
        trs = traces(label, sysdir)
        for qid, q in sorted(qs.items()):
            corpus = q["corpus"]
            if corpus not in tabs:
                con, rows = table(corpus)
                key = {}
                for r in rows:
                    key.setdefault((str(r[2]), norm(r[3]), norm(r[4])), set()).add(r[0])
                tabs[corpus] = (con, rows, key)
            con, rows, key = tabs[corpus]
            kind, need = needed(q["question"], rows)
            tr = trs[qid]
            rec = recs[(qid, 1)]
            row = {"system": name, "qid": qid, "corpus": corpus, "size": corpus.split("_")[1], "kind": kind,
                   "n_table": len(rows), "n_needed": len(need), "correct": bool(rec["correct"]),
                   "abstained": bool(rec["abstained"])}
            if name == "omnirag":
                sqls = [s["args"]["query"] for s in tr["steps"] if s.get("tool") == "run_sql" and not s.get("error")]
                scope, failed = sql_scope(con, sqls)
                row["n_sql"] = len(sqls)
                row["sql_unparsed"] = failed
                seen = scope or set()
                row["exact_scope"] = scope is not None and (need <= scope)
            else:
                seen = set()
                n_ctx_rows = 0
                for c in context_chunks(tr):
                    if c["file"] != "data.csv":
                        continue
                    for cells in rows_in_text(c["text"], 4):
                        n_ctx_rows += 1
                        seen |= key.get((cells[1], cells[2], cells[3]), set())
                row["n_chunks"] = len(context_chunks(tr))
                row["n_ctx_rows"] = n_ctx_rows
            row["n_seen"] = len(seen)
            row["n_covered"] = len(need & seen)
            row["coverage"] = round(len(need & seen) / len(need), 4) if need else 1.0
            row["all_covered"] = bool(need) and need <= seen
            out_rows.append(row)
    keys = sorted({k for r in out_rows for k in r}, key=lambda k: list(out_rows[0]).index(k) if k in out_rows[0] else 99)
    with open(OUT / "oolong_per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)

    # summary
    lines = ["# OOLONG evidence coverage (150 questions per system, rep 1)\n"]
    lines.append("| system | size | n | median needed | median covered | mean coverage | all needed covered | accuracy |")
    lines.append("|---|---|---|---|---|---|---|---|")
    g = defaultdict(list)
    for r in out_rows:
        g[(r["system"], r["size"])].append(r)
        g[(r["system"], "all")].append(r)
    for s in systems:
        for size in ["32k", "128k", "512k", "all"]:
            rs = g[(s, size)]
            lines.append(f"| {s} | {size} | {len(rs)} | {st.median(r['n_needed'] for r in rs):.0f} | "
                         f"{st.median(r['n_covered'] for r in rs):.0f} | {st.mean(r['coverage'] for r in rs):.3f} | "
                         f"{sum(r['all_covered'] for r in rs)} ({sum(r['all_covered'] for r in rs)/len(rs):.0%}) | "
                         f"{sum(r['correct'] for r in rs)/len(rs):.2f} |")
    lines.append("\n## By question kind (all sizes)\n")
    lines.append("| system | kind | n | median needed | mean coverage | all covered | accuracy |")
    lines.append("|---|---|---|---|---|---|---|")
    gk = defaultdict(list)
    for r in out_rows:
        gk[(r["system"], r["kind"])].append(r)
    for (s, k), rs in sorted(gk.items()):
        lines.append(f"| {s} | {k} | {len(rs)} | {st.median(r['n_needed'] for r in rs):.0f} | "
                     f"{st.mean(r['coverage'] for r in rs):.3f} | {sum(r['all_covered'] for r in rs)} | "
                     f"{sum(r['correct'] for r in rs)/len(rs):.2f} |")
    lines.append("\n## Chunked RAG: accuracy split by whether all needed records were in context\n")
    lines.append("| system | all covered: n / acc | not covered: n / acc | not covered & correct, by kind |")
    lines.append("|---|---|---|---|")
    for s in ("ragflow", "bm25rag", "omnirag"):
        rs = g[(s, "all")]
        a = [r for r in rs if r["all_covered"]]
        b = [r for r in rs if not r["all_covered"]]
        acc = lambda x: f"{len(x)} / {sum(r['correct'] for r in x)/len(x):.2f}" if x else "0 / -"
        lucky = defaultdict(int)
        for r in b:
            if r["correct"]:
                lucky[r["kind"]] += 1
        lines.append(f"| {s} | {acc(a)} | {acc(b)} | {dict(lucky)} |")
    lines.append("\n## Context the chunked baselines saw\n")
    for s in ("ragflow", "bm25rag"):
        for size in ["32k", "128k", "512k"]:
            rs = g[(s, size)]
            lines.append(f"- {s} {size}: table {min(r['n_table'] for r in rs)}-{max(r['n_table'] for r in rs)} records; "
                         f"median {st.median(r['n_ctx_rows'] for r in rs):.0f} complete records in context "
                         f"(max {max(r['n_ctx_rows'] for r in rs)}), median {st.median(r['n_chunks'] for r in rs):.0f} chunks")
    # accuracy by OOLONG answer type (gold metadata: answer type only, not the answer)
    import json as _json
    from common import REPO as _REPO
    at = {}
    with open(_REPO / "eval/gold/bench_oolong.jsonl") as f:
        for line in f:
            x = _json.loads(line)
            at[x["id"]] = x["params"]["answer_type"].split(".")[-1]
    lines.append("\n## Accuracy by OOLONG answer type\n")
    types = sorted({at[r["qid"]] for r in out_rows})
    lines.append("| answer type | n | " + " | ".join(systems) + " |")
    lines.append("|---|---|" + "---|" * len(systems))
    for t in types:
        cells = []
        for s in systems:
            rs = [r for r in g[(s, "all")] if at[r["qid"]] == t]
            cells.append(f"{sum(r['correct'] for r in rs)}/{len(rs)}")
        lines.append(f"| {t} | {len(rs)} | " + " | ".join(cells) + " |")
    om = g[("omnirag", "all")]
    lines.append(f"\nOmniRAG: {sum(r['n_sql'] > 0 for r in om)}/150 questions ran SQL; "
                 f"{sum(r['sql_unparsed'] > 0 for r in om)} had a WHERE we could not re-execute; "
                 f"needed ⊆ SQL scope in {sum(r['all_covered'] for r in om)}/150.")
    (OUT / "oolong_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
