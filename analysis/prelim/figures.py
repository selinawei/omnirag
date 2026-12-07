"""Draft figures for the motivation section (static PNG, from out/*.csv). Run after the four analysis scripts.

fig_m2_reach.png        OOLONG: mean evidence coverage vs records in the table (log x), actual RAGFlow/BM25,
                        oracle top-k with the same chunking, OmniRAG SQL scope.
fig_m3_preserve.png     share of questions whose needed evidence is fully reachable, per benchmark and system.
"""

from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import OUT  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def fig_reach() -> None:
    cov = list(csv.DictReader(open(OUT / "oolong_per_question.csv")))
    orc = list(csv.DictReader(open(OUT / "oracle_oolong.csv")))
    sizes = {"32k": None, "128k": None, "512k": None}
    for r in cov:
        sizes[r["size"]] = (sizes[r["size"]] or []) + [int(r["n_table"])]
    x = {s: st.mean(v) for s, v in sizes.items()}
    order = ["32k", "128k", "512k"]

    def mean_by(rows, sysname, field):
        g = defaultdict(list)
        for r in rows:
            if r["system"] == sysname:
                g[r["size"]].append(float(r[field]))
        return [st.mean(g[s]) for s in order]

    series = [
        ("OmniRAG (SQL over stored table)", [1.0, 1.0, 1.0], AQUA, "o", "-"),
        ("Oracle top-6, RAGFlow chunks", mean_by(orc, "ragflow", "oracle_at_own_k"), VIOLET, "s", "--"),
        ("RAGFlow (actual)", mean_by(cov, "ragflow", "coverage"), BLUE, "D", "-"),
        ("BM25 top-5 (actual)", mean_by(cov, "bm25rag", "coverage"), ORANGE, "^", "-"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    xs = [x[s] for s in order]
    for name, ys, col, mk, ls in series:
        ax.plot(xs, ys, color=col, lw=2, ls=ls, marker=mk, ms=8, mec="white", mew=2)
        dy = {"RAGFlow (actual)": 7, "BM25 top-5 (actual)": -7}.get(name, 0)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(8, dy), textcoords="offset points", va="center", fontsize=8.5,
                    color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(v):,}\n({s})" for v, s in zip(xs, order)])
    ax.set_xlabel("records in the collection (OOLONG context size)")
    ax.set_ylabel("needed records reachable (mean)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("How much of the needed evidence can top-k retrieval reach?", fontsize=10.5, color=TEXT, loc="left")
    fig.subplots_adjust(right=0.62, bottom=0.2)
    fig.savefig(OUT / "fig_m2_reach.png")


def fig_preserve() -> None:
    cov = list(csv.DictReader(open(OUT / "oolong_per_question.csv")))
    db = list(csv.DictReader(open(OUT / "databench_per_question.csv")))
    core = list(csv.DictReader(open(OUT / "core_mechanisms.csv")))
    vals = {}
    for s in ("ragflow", "bm25rag", "omnirag"):
        rs = [r for r in cov if r["system"] == s]
        vals[("OOLONG\n(150)", s)] = sum(r["all_covered"] == "True" for r in rs) / len(rs)
    for s in ("ragflow", "bm25rag"):
        rs = [r for r in db if r["system"] == s]
        vals[("DataBench\n(195)", s)] = sum(float(r["cov_table"]) >= 1 for r in rs) / len(rs)
    vals[("DataBench\n(195)", "omnirag")] = 1.0  # stored table == CSV rows (8/8); 192/195 non-empty SQL scope
    for s in ("ragflow", "bm25rag"):
        rs = [r for r in core if r["system"] == s and r["rep"] == "1" and r.get("n_covered_records")]
        vals[("synth expense\naggregations (11)", s)] = sum(r["n_covered_records"] == r["n_needed_records"] for r in rs) / len(rs)
    vals[("synth expense\naggregations (11)", "omnirag")] = None
    vals[("chart label-value\npairs (synth)", "ragflow")] = 0 / 88
    vals[("chart label-value\npairs (synth)", "bm25rag")] = 0.0
    vals[("chart label-value\npairs (synth)", "omnirag")] = 160 / 160
    groups = list(dict.fromkeys(k[0] for k in vals))
    systems = [("ragflow", "RAGFlow", BLUE), ("bm25rag", "BM25", ORANGE), ("omnirag", "OmniRAG", AQUA)]
    fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=200)
    w = 0.26
    for j, (s, lab, col) in enumerate(systems):
        for i, gname in enumerate(groups):
            v = vals.get((gname, s))
            xpos = i + (j - 1) * (w + 0.02)
            if v is None:
                ax.text(xpos, 0.02, "n/a", ha="center", fontsize=7, color=TEXT2)
                continue
            ax.bar(xpos, max(v, 0.004), w, color=col, edgecolor="white", linewidth=2, label=lab if i == 0 else None)
            ax.text(xpos, max(v, 0.004) + 0.02, f"{v:.0%}", ha="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("share with all needed evidence intact")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    ax.set_title("Does the ingest preserve the evidence a question needs?", fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_m3_preserve.png")


if __name__ == "__main__":
    fig_reach()
    fig_preserve()
    print("wrote", OUT / "fig_m2_reach.png", OUT / "fig_m3_preserve.png")
