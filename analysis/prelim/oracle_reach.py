"""Upper bound on what top-k chunk retrieval can reach, independent of retriever quality.

Chunks are modelled as the baselines actually built them (measured from the traces: >98% of RAGFlow chunks and >96%
of BM25 chunks hold consecutive file rows): RAGFlow = disjoint blocks of c rows, BM25 = windows of c rows with
stride s. An oracle retriever picks the k chunks holding the most needed rows (greedy; exact for disjoint blocks).
Reported: oracle coverage at the baselines' own k (RAGFlow top_n=6, BM25 k=5) and over a sweep of k, and the number of
chunks needed to cover every needed row. Needed rows: OOLONG from the question filter (oolong_coverage.needed),
DataBench from the whole table (benchmark locator) and from OmniRAG's judge-correct SQL scope (databench_coverage).
Run: python3 oracle_reach.py -> out/oracle_oolong.csv, out/oracle_databench.csv, out/oracle_summary.md
"""

from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict

from common import OUT, questions
from oolong_coverage import needed, table

KS = [1, 2, 5, 6, 10, 20, 50, 100, 200, 500, 1000]


def blocks(n_rows: int, c: int, s: int) -> list[range]:
    out, start = [], 1
    while True:
        out.append(range(start, min(n_rows, start + c - 1) + 1))
        if start + c - 1 >= n_rows:
            return out
        start += s


def oracle(need: set[int], n_rows: int, c: int, s: int, ks: list[int]) -> tuple[dict[int, float], int]:
    if not need:
        return {k: 1.0 for k in ks}, 0
    bl = [set(b) & need for b in blocks(n_rows, c, s)]
    bl = [b for b in bl if b]
    covered: set[int] = set()
    res: dict[int, float] = {}
    order = []
    if c == s:  # disjoint: sort by size
        order = sorted(bl, key=len, reverse=True)
    else:  # greedy max coverage
        rem = list(bl)
        while rem and len(order) < max(ks):
            best = max(rem, key=lambda b: len(b - covered))
            if not best - covered:
                break
            order.append(best)
            covered |= best
            rem.remove(best)
        covered = set()
    cum, i = set(), 0
    for k in sorted(ks):
        while i < min(k, len(order)):
            cum |= order[i]
            i += 1
        res[k] = len(cum) / len(need)
    # chunks to cover everything
    if c == s:
        full = len(bl)
    else:
        full_cov, full, rem = set(), 0, list(bl)
        while full_cov != need and rem:
            best = max(rem, key=lambda b: len(b - full_cov))
            full_cov |= best
            rem.remove(best)
            full += 1
    return res, full


# rows per chunk measured from the traces (oolong_coverage / databench_coverage outputs, see 05_ingest_analysis.md)
OOLONG_CHUNK = {"ragflow": (9, 9, 6), "bm25rag": (15, 12, 5)}  # (rows per chunk, stride, k used by the baseline)


def main() -> None:
    qs = questions("bench_oolong")
    rows = []
    tabs = {}
    for qid, q in sorted(qs.items()):
        c = q["corpus"]
        if c not in tabs:
            tabs[c] = table(c)[1]
        trows = tabs[c]
        kind, need = needed(q["question"], trows)
        for sysname, (cr, sr, kk) in OOLONG_CHUNK.items():
            res, full = oracle(need, len(trows), cr, sr, KS + [kk])
            rows.append({"system": sysname, "qid": qid, "size": c.split("_")[1], "kind": kind, "n_table": len(trows),
                         "n_needed": len(need), "chunks_for_full": full, "oracle_at_own_k": round(res[kk], 4),
                         **{f"oracle_k{k}": round(res[k], 4) for k in KS}})
    with open(OUT / "oracle_oolong.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = ["# Oracle top-k reach (retriever-independent upper bound)\n", "## OOLONG\n",
         "| chunking | size | n | median needed rows | median chunks for full coverage | mean oracle coverage at own k | "
         "Qs fully reachable at own k | mean oracle cov k=20 | k=100 |", "|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in rows:
        g[(r["system"], r["size"])].append(r)
    for s in OOLONG_CHUNK:
        for size in ("32k", "128k", "512k"):
            rs = g[(s, size)]
            L.append(f"| {s} (c={OOLONG_CHUNK[s][0]}, k={OOLONG_CHUNK[s][2]}) | {size} | {len(rs)} | "
                     f"{st.median(r['n_needed'] for r in rs):.0f} | {st.median(r['chunks_for_full'] for r in rs):.0f} | "
                     f"{st.mean(r['oracle_at_own_k'] for r in rs):.3f} | {sum(r['oracle_at_own_k'] >= 1 for r in rs)} | "
                     f"{st.mean(r['oracle_k20'] for r in rs):.3f} | {st.mean(r['oracle_k100'] for r in rs):.3f} |")
    gk = defaultdict(list)
    for r in rows:
        if r["system"] == "ragflow":
            gk[r["kind"]].append(r)
    L.append("\nRAGFlow chunking by question kind (all sizes): " + "; ".join(
        f"{k}: median needed {st.median(r['n_needed'] for r in rs):.0f}, median chunks for full "
        f"{st.median(r['chunks_for_full'] for r in rs):.0f}, oracle@6 {st.mean(r['oracle_at_own_k'] for r in rs):.2f}"
        for k, rs in sorted(gk.items())))

    # DataBench: rows per chunk measured per table and system from the traces
    db = list(csv.DictReader(open(OUT / "databench_per_question.csv")))
    per = defaultdict(list)
    for r in db:
        if int(r["n_data_chunks"]):
            per[(r["system"], r["corpus"])].append(int(r["n_ctx_rows"]) / int(r["n_data_chunks"]))
    drows = []
    for r in db:
        rpc = max(1, round(st.median(per[(r["system"], r["corpus"])]))) if per[(r["system"], r["corpus"])] else 1
        n = int(r["n_table"])
        k = 6 if r["system"] == "ragflow" else 5
        whole = min(1.0, k * rpc / n)
        drows.append({"system": r["system"], "qid": r["qid"], "corpus": r["corpus"], "n_table": n, "rows_per_chunk": rpc,
                      "chunks_for_whole_table": -(-n // rpc), "oracle_whole_at_k": round(whole, 5)})
    with open(OUT / "oracle_databench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drows[0]))
        w.writeheader()
        w.writerows(drows)
    L.append("\n## DataBench (whole table needed, per benchmark locator)\n")
    L.append("| system | corpus | rows | rows per chunk (measured) | chunks for whole table | oracle coverage at own k |")
    L.append("|---|---|---|---|---|---|")
    seen = set()
    for r in drows:
        key = (r["system"], r["corpus"])
        if key in seen:
            continue
        seen.add(key)
        L.append(f"| {r['system']} | {r['corpus']} | {r['n_table']} | {r['rows_per_chunk']} | {r['chunks_for_whole_table']} | "
                 f"{r['oracle_whole_at_k']:.4f} |")
    (OUT / "oracle_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
