"""Figures for the course blog post (docs/blog/*.svg).

    uv run python ops/blog_figures.py

Inputs (nothing else is read):
  analysis/story_numbers.json        main results, length split, mixed-format split, ablation, verifier replay
  analysis/cost_freeze8.json         cost per question and throughput (RunPod $0.72/h and $1.89/h)
  analysis/prelim/out/*.csv          preliminary evidence-coverage analysis (analysis/prelim/run_all.sh)

Every figure is grayscale-legible: series differ by marker, line style, hatch and lightness, not by hue alone.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "blog"
SN = json.loads((ROOT / "analysis/story_numbers.json").read_text())
COST = json.loads((ROOT / "analysis/cost_freeze8.json").read_text())
PRELIM = ROOT / "analysis/prelim/out"

plt.rcParams.update({
    "svg.fonttype": "none", "font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "svg.hashsalt": "omnirag-blog",
})

# system -> (label, color, marker, linestyle, hatch). Colors are also separated by lightness for grayscale print.
STYLE = {
    "omnirag": ("OmniRAG (local 35B)", "#1d4e89", "o", "-", ""),
    "haiku": ("Claude Haiku 5.5, full read", "#d9822b", "s", "--", "//"),
    "luna": ("GPT-6 Luna, full read", "#f2c38b", "D", ":", "xx"),
    "llamaindex_sql": ("LlamaIndex text-to-SQL", "#6a6a6a", "v", "-.", ".."),
    "ragflow": ("RAGFlow", "#9bbf85", "^", "-", "\\\\"),
    "bm25rag": ("BM25 RAG", "#c9c9c9", "x", "--", "--"),
    "llamaindex_vector": ("LlamaIndex vector", "#b0b0b0", "P", ":", "++"),
    "lightrag": ("LightRAG (graph)", "#e0e0e0", "*", "-.", "oo"),
}
LENGTHS = ["32k", "128k", "512k"]


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    print(f"wrote docs/blog/{name}")


def pct(v: float) -> str:
    return f"{v:.2f}"


# ---- Figure 1: the two existing routes fail as the corpus grows --------------------------------------------------
def fig_prelim() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    x = range(3)
    for s in ("haiku", "luna"):
        lab, col, mk, ls, _ = STYLE[s]
        ys = [SN["oolong_by_length"][s][k] for k in LENGTHS]
        a.plot(x, ys, marker=mk, ls=ls, color=col, lw=2, ms=7, label=lab)
        for i, y in enumerate(ys):
            a.annotate(pct(y), (i, y), textcoords="offset points", xytext=(8, 4 if s == "haiku" else -12), fontsize=9)
    a.set_xticks(list(x), ["32K", "128K", "512K"])
    a.set_xlabel("Corpus length (tokens)")
    a.set_ylabel("Accuracy (fraction correct)")
    a.set_ylim(0, 1.05)
    a.set_title("(a) Cloud full read: counting degrades with length")
    a.legend(loc="lower left", fontsize=9)

    # (b) evidence coverage of chunked RAG (early OOLONG 150, 50 per band) and the oracle top-k bound
    cov, orc = defaultdict(list), defaultdict(list)
    with open(PRELIM / "oolong_per_question.csv") as f:
        for r in csv.DictReader(f):
            if r["system"] in ("ragflow", "bm25rag"):
                cov[(r["system"], r["size"])].append(float(r["coverage"]))
    with open(PRELIM / "oracle_oolong.csv") as f:
        for r in csv.DictReader(f):
            if r["system"] == "ragflow":
                orc[r["size"]].append(float(r["oracle_at_own_k"]))
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    o = [mean(orc[k]) for k in LENGTHS]
    b.plot(x, [100 * v for v in o], color="#555555", ls="--", marker="o", mfc="white", lw=1.6,
           label="Perfect retriever, RAGFlow chunks (top 6)")
    for s in ("ragflow", "bm25rag"):
        lab, col, mk, ls, _ = STYLE[s]
        ys = [100 * mean(cov[(s, k)]) for k in LENGTHS]
        b.plot(x, ys, color=col if s == "ragflow" else "#8a8a8a", marker=mk, ls=ls, lw=2, ms=7, label=lab)
        if s == "ragflow":
            for i, y in enumerate(ys):
                b.annotate(f"{y:.1f}%", (i, y), textcoords="offset points", xytext=(6, -12) if i < 2 else (-34, 6),
                           fontsize=9)
    for i, y in enumerate(o):
        b.annotate(f"{100 * y:.0f}%", (i, 100 * y), textcoords="offset points", xytext=(6, 4), fontsize=9)
    b.set_xticks(list(x), ["32K\n(683 records)", "128K\n(2,758)", "512K\n(11,059)"])
    b.set_xlabel("Corpus length (records in the table)")
    b.set_ylabel("Needed records in context (%)")
    b.set_ylim(0, 40)
    b.set_title("(b) Chunked RAG: most needed records never arrive")
    b.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig1-preliminaries.svg")


# ---- Figure 3: mixed-format core set, split by number of formats a question needs ---------------------------------
def fig_mixed() -> None:
    m = SN["modality"]["core"]
    groups = [("overall", "All 80"), ("k1", "1 format"), ("k2", "2 formats"), ("k3", "3+ formats")]
    systems = ["omnirag", "haiku", "luna", "ragflow", "bm25rag"]
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    w = 0.16
    for j, s in enumerate(systems):
        lab, col, _, _, hatch = STYLE[s]
        xs, ys = [], []
        for i, (g, _) in enumerate(groups):
            v = m["overall"][s] if g == "overall" else m["groups"][g][s]
            xs.append(i + (j - 2) * w)
            ys.append(v)
        bars = ax.bar(xs, ys, w, color=col, hatch=hatch, edgecolor="#222222", lw=0.6, label=lab)
        for bar, y in zip(bars, ys):
            ax.text(bar.get_x() + w / 2, y + 0.015, pct(y), ha="center", va="bottom", fontsize=7.5, rotation=90)
    ns = [m["n_common"]] + [m["groups"][g]["n"] for g, _ in groups[1:]]
    ax.set_xticks(range(len(groups)), [f"{t}\n(n={n})" if g != "overall" else f"{t}\n(n={n}, incl. unanswerable)"
                                       for (g, t), n in zip(groups, ns)])
    ax.set_ylabel("Accuracy (fraction correct)")
    ax.set_xlabel("Questions grouped by how many file formats their evidence spans")
    ax.set_ylim(0, 1.18)
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, "fig3-mixed-formats.svg")


# ---- Figure 4: OOLONG accuracy by length, all systems --------------------------------------------------------------
def fig_length() -> None:
    order = [s for s in ["omnirag", "llamaindex_sql", "haiku", "luna", "bm25rag", "ragflow", "llamaindex_vector"]
             if s in SN["oolong_by_length"]]  # LightRAG has no per-band split in story_numbers.json
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = range(3)
    labelled = set()
    for s in order:
        lab, col, mk, ls, _ = STYLE[s]
        ys = [SN["oolong_by_length"][s][k] for k in LENGTHS]
        lw = 3 if s == "omnirag" else 1.6
        c = col if s in ("omnirag", "haiku", "luna") else ("#4a4a4a" if s == "llamaindex_sql" else "#9a9a9a")
        ax.plot(x, ys, marker=mk, ls=ls, lw=lw, ms=7, color=c, label=lab, zorder=3 if s == "omnirag" else 2)
        if pct(ys[-1]) not in labelled:  # equal end values share one label
            labelled.add(pct(ys[-1]))
            ax.annotate(pct(ys[-1]), (2, ys[-1]), textcoords="offset points", xytext=(8, -3), fontsize=8.5)
    ax.set_xticks(list(x), ["32K", "128K", "512K"])
    ax.set_xlim(-0.2, 2.45)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("OOLONG corpus length (tokens), 25 questions per band")
    ax.set_ylabel("Accuracy (fraction correct)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.08, 0.5))
    fig.tight_layout()
    save(fig, "fig4-length.svg")


# ---- Figure 5: ablation and verifier replay -------------------------------------------------------------------------
def fig_components() -> None:
    ab = SN["ablations_synthetic_60x3"]
    rp = SN["verification_replay_ragflow"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    labels = ["Full system", "No structured\ningest", "No agentic\nretrieval"]
    vals = [ab["full"], ab["no_structured_ingest"], ab["no_agentic"]]
    bars = a.bar(range(3), vals, 0.6, color=["#1d4e89", "#bdbdbd", "#bdbdbd"], hatch=["", "//", "\\\\"],
                 edgecolor="#222222", lw=0.6)
    for bar, v in zip(bars, vals):
        a.text(bar.get_x() + 0.3, v + 0.02, pct(v), ha="center", fontsize=9)
    a.set_xticks(range(3), labels)
    a.set_ylim(0, 1.0)
    a.set_ylabel("Accuracy (fraction correct)")
    a.set_title("(a) Ablation: synthetic corpus, 60 Qs x 3 runs")

    sets = [("oolong", "OOLONG (75)"), ("databench", "DataBench (91)"), ("large", "Large synthetic (60)"),
            ("finlong", "FinLongDocQA (100)")]
    for i, (k, t) in enumerate(sets):
        y = len(sets) - 1 - i
        r = rp[k]
        b.plot([r["before"], r["after"]], [y, y], color="#777777", lw=2, zorder=1)
        b.scatter([r["before"]], [y], s=60, marker="s", facecolor="white", edgecolor="#4f7a3a", lw=1.6, zorder=2,
                  label="RAGFlow answer" if i == 0 else None)
        b.scatter([r["after"]], [y], s=60, marker="o", color="#1d4e89", zorder=2,
                  label="after OmniRAG verifier" if i == 0 else None)
        b.annotate(f"{pct(r['before'])} -> {pct(r['after'])}   (+{r['wrong_to_right']} / -{r['right_to_wrong']})",
                   (max(r["before"], r["after"]), y), textcoords="offset points", xytext=(8, -3), fontsize=8.5)
    b.set_yticks(range(len(sets)), [t for _, t in reversed(sets)])
    b.set_xlim(0, 1.15)
    b.set_ylim(-0.6, len(sets) - 0.4)
    b.set_xlabel("Accuracy (fraction correct)")
    b.set_title("(b) Verifier replay on RAGFlow's answers")
    b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    save(fig, "fig6-components.svg")


# ---- Figure 6: cost per 1,000 questions, batch scenario -------------------------------------------------------------
def fig_cost() -> None:
    rows = [("OmniRAG, GPU at $0.72/h", "omni_batch_0.72", "#1d4e89", ""),
            ("OmniRAG, GPU at $1.89/h", "omni_batch_1.89", "#7fa3cf", ".."),
            ("Claude Haiku 5.5, full read", "haiku_batch", "#d9822b", "//"),
            ("GPT-6 Luna, full read", "luna_batch", "#f2c38b", "xx")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True)
    for ax, (key, title) in zip(axes, [("H_oolong", "OOLONG"), ("H_databench", "DataBench")]):
        c = COST[key]
        vals = [1000 * c[k] for _, k, _, _ in rows]
        y = list(range(len(rows)))[::-1]
        bars = ax.barh(y, vals, color=[r[2] for r in rows], hatch=[r[3] for r in rows], edgecolor="#222222", lw=0.6)
        for bar, v in zip(bars, vals):
            ax.text(v + 0.06, bar.get_y() + bar.get_height() / 2, f"${v:.2f}", va="center", fontsize=9)
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_xlabel("US dollars per 1,000 questions")
        ax.set_title(f"{title} ({c['qph']:.0f} questions/hour on one GPU)")
    fig.tight_layout()
    save(fig, "fig5-cost.svg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_prelim()
    fig_mixed()
    fig_length()
    fig_components()
    fig_cost()
