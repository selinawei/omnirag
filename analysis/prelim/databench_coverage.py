"""DataBench evidence coverage: chunked RAG (RAGFlow, BM25) vs OmniRAG's SQL path.

Needed records. DataBench's own evidence locator is "whole table" for all 195 questions, so the strict requirement is
every row (`cov_table`). A finer requirement (`cov_filter`) takes the rows inside the FROM/WHERE scope of OmniRAG's SQL
on questions OmniRAG answered correctly (judge-verified filter; ORDER BY/LIMIT or MAX/MIN without WHERE need the whole
table to know the extreme). It is reported only for the chunked baselines, so OmniRAG is never scored by its own filter.

Header loss: a chunk whose text does not contain the table's header row (column names) gives the model bare numbers.
Run: python3 databench_coverage.py -> out/databench_per_question.csv, out/databench_summary.md
"""

from __future__ import annotations

import csv
import re
import statistics as st
from collections import defaultdict
from urllib.parse import unquote

from common import OUT, REPO, context_chunks, norm, questions, records, ro_db, rows_in_text, traces, where_clauses

CSV = {"databench_bakery": "Bakery.csv", "databench_bank": "Bank.csv", "databench_delicatessen": "Delicatessen.csv",
       "databench_ibm_hr": "IBM_HR.csv", "databench_nba": "NBA.csv", "databench_professional": "Professional.csv",
       "databench_stroke": "Stroke.csv", "databench_telco": "Telco.csv"}
SQLTABLE = {k: k.split("_", 1)[1] for k in CSV}


def cell(v: str) -> str:
    v = unquote(norm(v))
    try:
        f = float(v.replace(",", "")) if v not in ("", "nan", "NaN") else None
    except ValueError:
        return v.lower()
    return "" if f is None else repr(round(f, 6))


def load_table(corpus: str):
    with open(REPO / "data/corpora" / corpus / "files" / CSV[corpus], newline="") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]
    key: dict[tuple, set[int]] = {}
    for i, r in enumerate(data, 1):
        key.setdefault(tuple(cell(c) for c in r), set()).add(i)
    return header, data, key


def has_header(text: str, header: list[str]) -> bool:
    if "<th>" in text:
        return True
    names = [h for h in header if len(h) >= 3]
    hit = sum(1 for h in names if h in text)
    return hit >= max(2, int(0.6 * len(names)))


def scope_rids(con, table: str, sqls: list[str]) -> set[int] | None:
    scope: set[int] | None = None
    for sql in sqls:
        for w in where_clauses(sql, table):
            q = f'SELECT _rid FROM "{table}"' + (f" WHERE {w}" if w else "")
            try:
                got = {r[0] for r in con.execute(q)}
            except Exception:  # noqa: BLE001
                continue
            scope = (scope or set()) | got
    return scope


def main() -> None:
    qs = questions("bench_databench")
    tabs = {c: load_table(c) for c in CSV}
    om_recs = records("B7_databench_omnirag")
    om_trs = traces("B7_databench_omnirag", "omnirag")
    cons = {c: ro_db(c) for c in CSV}
    # reference filter from OmniRAG's correct answers (for the chunked baselines' finer coverage)
    ref: dict[str, set[int]] = {}
    om_rows = []
    for qid, q in qs.items():
        c = q["corpus"]
        tr = om_trs[qid]
        sqls = [s["args"]["query"] for s in tr["steps"] if s.get("tool") == "run_sql" and not s.get("error")]
        sc = scope_rids(cons[c], SQLTABLE[c], sqls)
        n_tab = len(tabs[c][1])
        n_db = cons[c].execute(f'SELECT count(*) FROM "{SQLTABLE[c]}"').fetchone()[0]
        rec = om_recs[(qid, 1)]
        if rec["correct"] and sc:
            ref[qid] = sc
        om_rows.append({"system": "omnirag", "qid": qid, "corpus": c, "difficulty": None, "n_table": n_tab,
                        "n_sql_table": n_db, "n_sql": len(sqls), "scope": len(sc) if sc is not None else 0,
                        "scope_full_table": sc is not None and len(sc) == n_db,
                        "correct": bool(rec["correct"]), "abstained": bool(rec["abstained"])})
    out = []
    for name, label in (("ragflow", "B_databench_ragflow"), ("bm25rag", "B_databench_bm25rag")):
        recs = records(label)
        trs = traces(label, name)
        for qid, q in sorted(qs.items()):
            c = q["corpus"]
            header, data, key = tabs[c]
            tr = trs[qid]
            rec = recs[(qid, 1)]
            seen: set[int] = set()
            n_ctx_rows = n_data_chunks = n_headerless = 0
            chars = 0
            for ch in context_chunks(tr):
                if ch["file"] != CSV[c]:
                    continue
                n_data_chunks += 1
                chars += len(ch["text"])
                if not has_header(ch["text"], header):
                    n_headerless += 1
                for cells in rows_in_text(ch["text"], len(header)):
                    k = tuple(cell(x) for x in cells)
                    if k in key:
                        n_ctx_rows += 1
                        seen |= key[k]
            need_f = ref.get(qid)
            out.append({"system": name, "qid": qid, "corpus": c, "n_table": len(data), "n_cols": len(header),
                        "n_chunks": len(context_chunks(tr)), "n_data_chunks": n_data_chunks,
                        "headerless_chunks": n_headerless, "ctx_chars": chars, "n_ctx_rows": n_ctx_rows,
                        "left_out_for_context": tr.get("left_out_for_context", 0),
                        "cov_table": round(len(seen) / len(data), 5),
                        "n_needed_filter": len(need_f) if need_f else None,
                        "cov_filter": round(len(need_f & seen) / len(need_f), 4) if need_f else None,
                        "all_filter_covered": (need_f <= seen) if need_f else None,
                        "correct": bool(rec["correct"]), "abstained": bool(rec["abstained"])})
    with open(OUT / "databench_per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(OUT / "databench_omnirag_scope.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(om_rows[0]))
        w.writeheader()
        w.writerows(om_rows)

    L = ["# DataBench evidence coverage (195 questions, rep 1)\n"]
    L.append("| system | n | median table rows | median rows in context | mean row coverage | Qs with 0 table rows in context | "
             "Qs with headerless chunks | Qs trimmed for context | acc |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for s in ("ragflow", "bm25rag"):
        rs = [r for r in out if r["system"] == s]
        L.append(f"| {s} | {len(rs)} | {st.median(r['n_table'] for r in rs):.0f} | {st.median(r['n_ctx_rows'] for r in rs):.0f} | "
                 f"{st.mean(r['cov_table'] for r in rs):.4f} | {sum(r['n_ctx_rows'] == 0 for r in rs)} | "
                 f"{sum(r['headerless_chunks'] > 0 for r in rs)} | {sum((r['left_out_for_context'] or 0) > 0 for r in rs)} | "
                 f"{sum(r['correct'] for r in rs)/len(rs):.2f} |")
    om = om_rows
    L.append(f"| omnirag | {len(om)} | - | (SQL over stored table) | - | - | - | - | {sum(r['correct'] for r in om)/len(om):.2f} |")
    L.append("\n## Per table (chunked RAG)\n")
    L.append("| corpus | rows x cols | ragflow rows in ctx (median) | bm25 rows in ctx (median) | bm25 headerless chunk share | ragflow acc | bm25 acc | omnirag acc |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in CSV:
        rf = [r for r in out if r["system"] == "ragflow" and r["corpus"] == c]
        bm = [r for r in out if r["system"] == "bm25rag" and r["corpus"] == c]
        o = [r for r in om if r["corpus"] == c]
        hl = sum(r["headerless_chunks"] for r in bm) / max(1, sum(r["n_data_chunks"] for r in bm))
        L.append(f"| {c} | {rf[0]['n_table']} x {rf[0]['n_cols']} | {st.median(r['n_ctx_rows'] for r in rf):.0f} | "
                 f"{st.median(r['n_ctx_rows'] for r in bm):.0f} | {hl:.2f} | {sum(r['correct'] for r in rf)/len(rf):.2f} | "
                 f"{sum(r['correct'] for r in bm)/len(bm):.2f} | {sum(r['correct'] for r in o)/len(o):.2f} |")
    L.append("\n## Finer requirement: rows in OmniRAG's (judge-correct) SQL scope\n")
    for s in ("ragflow", "bm25rag"):
        rs = [r for r in out if r["system"] == s and r["n_needed_filter"]]
        sub = [r for r in rs if r["n_needed_filter"] < r["n_table"]]
        L.append(f"- {s}: {len(rs)} questions with a reference scope; {len(rs) - len(sub)} need the full table; "
                 f"all needed rows in context for {sum(r['all_filter_covered'] for r in rs)}; "
                 f"of the {len(sub)} filtered ones (median {st.median(r['n_needed_filter'] for r in sub) if sub else 0:.0f} rows) "
                 f"mean coverage {st.mean(r['cov_filter'] for r in sub) if sub else 0:.3f}, all covered {sum(r['all_filter_covered'] for r in sub)}; "
                 f"accuracy when all covered: {[r['correct'] for r in rs if r['all_filter_covered']]}")
    L.append(f"\nOmniRAG: stored SQL table rows == CSV rows for all 8 tables: "
             f"{all(r['n_sql_table'] == r['n_table'] for r in om)}; questions that ran SQL: {sum(r['n_sql'] > 0 for r in om)}/195; "
             f"SQL scope = full table: {sum(r['scope_full_table'] for r in om)}/195; filtered scope: "
             f"{sum((not r['scope_full_table']) and r['scope'] > 0 for r in om)}; no table read: {sum(r['scope'] == 0 for r in om)}.")
    # accuracy by DataBench answer type (gold metadata: type only) and generation failures
    import json as _json
    gt = {}
    with open(REPO / "eval/gold/bench_databench.jsonl") as f:
        for line in f:
            x = _json.loads(line)
            gt[x["id"]] = x["params"]["type"]
    accs = {"ragflow": records("B_databench_ragflow"), "bm25rag": records("B_databench_bm25rag"), "omnirag": om_recs}
    L.append("\n## Accuracy by DataBench answer type\n")
    L.append("| type | n | ragflow | bm25rag | omnirag |")
    L.append("|---|---|---|---|---|")
    for ty in ("boolean", "category", "number", "list[category]", "list[number]"):
        ids = [q for q in qs if gt[q] == ty]
        L.append(f"| {ty} | {len(ids)} | " + " | ".join(
            f"{sum(bool(accs[s][(q, 1)]['correct']) for q in ids)}" for s in accs) + " |")
    bm = traces("B_databench_bm25rag", "bm25rag")
    empty = [q for q, t in bm.items() if not t["answer"].strip()]
    L.append(f"\nBM25: {len(empty)}/195 answers empty (finish_reason=length: the model ran out of generation/context "
             f"budget while reading hundreds of rows; median prompt "
             f"{st.median(t['usage']['prompt_tokens'] for t in bm.values()):.0f} tokens).")
    (OUT / "databench_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
