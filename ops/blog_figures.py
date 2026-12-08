"""Figures for the course blog post: one SVG per data figure (docs/blog/figNN-*.svg, numbered like the WebP figures).

    uv run python ops/blog_figures.py

Inputs (nothing else is read):
  analysis/<label>/raw.json          per-question records of each run (labels named in each function)
  analysis/story_numbers.json        blocks computed from raw.json by ops/results_page/story_numbers.py
                                     (modality split, unseen formats, verifier replay)
  analysis/cost_freeze8.json         cost per question on OOLONG and DataBench (RunPod $0.72/h)
  analysis/TP7_core_c16/throughput.json   throughput on the mixed-format core set
  analysis/prelim/out/*.csv          preliminary coverage analysis (analysis/prelim/run_all.sh)
  analysis/E4_injected_errors/results.jsonl   error-injection run (eval/inject.py)

Every figure is grayscale-legible: series differ by marker, hatch, lightness or printed value, not by hue alone.
Accuracy is the fraction of questions answered correctly; a run that errors on a question counts it as not correct
unless a figure says otherwise.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "blog"
A = ROOT / "analysis"
SN = json.loads((A / "story_numbers.json").read_text())
COST = json.loads((A / "cost_freeze8.json").read_text())
PRELIM = A / "prelim/out"
E4 = ROOT / "analysis/E4_injected_errors/results.jsonl"
PRICE_H = SN["runpod_price_per_h"]["main"]  # US$ per GPU hour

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
NOTE = {"fontsize": 8, "color": "#555555", "ha": "left", "va": "top"}


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    print(f"wrote docs/blog/{name}")


def pct(v: float) -> str:
    return f"{v:.2f}"


def records(label: str, rep1: bool = True) -> list[dict]:
    rs = json.loads((A / label / "raw.json").read_text())["records"]
    return [r for r in rs if r.get("rep", 1) == 1] if rep1 else rs


def acc(rs: list[dict]) -> float:
    """Fraction correct; errored questions count as not correct."""
    return sum(bool(r["correct"]) for r in rs) / len(rs)


def acc_by(label: str, key: str = "difficulty", rep1: bool = True) -> dict[str, float]:
    g = defaultdict(list)
    for r in records(label, rep1):
        g[r[key]].append(r)
    return {k: acc(v) for k, v in g.items()}


# ---- Figure 1 (fig02): four preliminary experiments --------------------------------------------------------------
def fig02_preliminaries() -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2))
    (a, b), (c, d) = axs
    x = range(3)

    # (a) cloud full read on held-out OOLONG, 25 questions per band
    for s, lab in (("haiku", "H_oolong_fullread_haiku"), ("luna", "H_oolong_fullread_luna")):
        name, col, mk, ls, _ = STYLE[s]
        by = acc_by(lab)
        ys = [by[k] for k in LENGTHS]
        a.plot(x, ys, marker=mk, ls=ls, color=col, lw=2, ms=7, label=name)
        for i, y in enumerate(ys):
            a.annotate(pct(y), (i, y), textcoords="offset points", xytext=(8, 4 if s == "haiku" else -12), fontsize=9)
    a.set_xticks(list(x), ["32K", "128K", "512K"])
    a.set_xlabel("Corpus length (tokens)")
    a.set_ylabel("Accuracy (fraction correct)")
    a.set_ylim(0, 1.05)
    a.set_title("(a) Cloud full read loses count as files grow")
    a.legend(loc="lower left", fontsize=8.5)
    a.text(0, -0.3, "OOLONG held-out, 25 questions per length, 1 run", transform=a.transAxes, **NOTE)

    # (b) share of needed records in RAGFlow's context (OOLONG 150, 50 per band) and the oracle top-6 bound
    cov, orc = defaultdict(list), defaultdict(list)
    with open(PRELIM / "oolong_per_question.csv") as f:
        for r in csv.DictReader(f):
            if r["system"] == "ragflow":
                cov[r["size"]].append(float(r["coverage"]))
    with open(PRELIM / "oracle_oolong.csv") as f:
        for r in csv.DictReader(f):
            if r["system"] == "ragflow":
                orc[r["size"]].append(float(r["oracle_at_own_k"]))
    mean = lambda v: sum(v) / len(v)
    o = [100 * mean(orc[k]) for k in LENGTHS]
    rf = [100 * mean(cov[k]) for k in LENGTHS]
    b.plot(x, o, color="#444444", ls="--", marker="o", mfc="white", lw=1.8, ms=7,
           label="Oracle retriever, same 6 chunks")
    b.plot(x, rf, color=STYLE["ragflow"][1], marker="^", lw=2, ms=7, label="RAGFlow (top 6 chunks)")
    for i in x:
        b.annotate(f"{o[i]:.0f}%", (i, o[i]), textcoords="offset points", xytext=(7, 3), fontsize=9)
        b.annotate(f"{rf[i]:.1f}%", (i, rf[i]), textcoords="offset points", xytext=(4, 7), fontsize=9)
    b.set_xticks(list(x), ["32K", "128K", "512K"])
    b.set_xlabel("Corpus length (tokens)")
    b.set_ylabel("Needed records in context (%)")
    b.set_ylim(0, 40)
    b.set_xlim(-0.2, 2.4)
    b.set_title("(b) Top-k chunks miss most needed records")
    b.legend(loc="upper right", fontsize=8.5)
    b.text(0, -0.3, "OOLONG, 50 questions per length, 1 run", transform=b.transAxes, **NOTE)

    # (c) naive vs. agentic RAGFlow on the same questions
    rows = []
    for name, naive_lab, key, agentic_lab in (("OOLONG 128K", "B_oolong_ragflow", "128k", "P4_oolong128k_ragflow_agentic"),
                                              ("DataBench small", "B_databench_ragflow", "fits_all",
                                               "P4_databench_small_ragflow_agentic")):
        ag = records(agentic_lab)
        qs = {r["qid"] for r in ag}
        nv = [r for r in records(naive_lab) if r["difficulty"] == key and r["qid"] in qs]
        assert len(nv) == len(ag), (naive_lab, len(nv), len(ag))
        rows.append((name, len(ag), acc(nv), acc(ag), sum(1 for r in ag if r.get("error"))))
    y = [1, 0]
    h = 0.36
    for (name, n, nv, ag, err), yy in zip(rows, y):
        c.barh(yy + h / 2, nv, h, color="#d4d4d4", edgecolor="#222222", lw=0.6,
               label="RAGFlow, one search" if yy == 1 else None)
        c.barh(yy - h / 2, ag, h, color="#7a7a7a", hatch="//", edgecolor="#222222", lw=0.6,
               label="RAGFlow, agentic (more rounds)" if yy == 1 else None)
        c.text(nv + 0.01, yy + h / 2, pct(nv), va="center", fontsize=9)
        c.text(ag + 0.01, yy - h / 2, f"{pct(ag)}   ({ag - nv:+.2f})", va="center", fontsize=9)
    c.set_yticks(y, [f"{r[0]}\n(n={r[1]})" for r in rows])
    c.set_xlim(0, 1)
    c.set_ylim(-0.6, 2.0)
    c.set_xlabel("Accuracy (fraction correct)")
    c.set_title("(c) More search rounds: small gain")
    c.legend(loc="upper right", fontsize=8.5)
    c.text(0, -0.3, f"1 run, same questions. Agentic runs that overflowed the\ncontext ({rows[0][4]} and {rows[1][4]}) count as wrong",
           transform=c.transAxes, **NOTE)

    # (d) DataBench questions whose retrieved table chunks had no header row
    hl = defaultdict(lambda: [0, 0])
    with open(PRELIM / "databench_per_question.csv") as f:
        for r in csv.DictReader(f):
            hl[r["system"]][1] += 1
            hl[r["system"]][0] += int(r["headerless_chunks"] or 0) > 0
    sy = [("bm25rag", "BM25 RAG"), ("ragflow", "RAGFlow")]
    for i, (s, name) in enumerate(sy):
        k, n = hl[s]
        d.barh(i, k, 0.5, color="#7a7a7a" if s == "bm25rag" else "#d4d4d4", hatch="//" if s == "bm25rag" else "",
               edgecolor="#222222", lw=0.6)
        d.barh(i, n - k, 0.5, left=k, color="white", edgecolor="#222222", lw=0.6)
        d.text(n + 3, i, f"{k} / {n}", va="center", fontsize=10, fontweight="bold")
    d.set_yticks(range(len(sy)), [t for _, t in sy])
    d.invert_yaxis()
    d.set_xlim(0, 240)
    d.set_xlabel("DataBench questions (count)")
    d.set_title("(d) Chunking strips table headers")
    d.text(0, -0.3, "Hatched: questions that got at least one table chunk\nwith no header row (195 questions, 1 run)",
           transform=d.transAxes, **NOTE)
    fig.tight_layout(h_pad=3.2)
    save(fig, "fig02-preliminaries.svg")


# ---- Figure 3 (fig05): mixed-format core set, by evidence format and by formats per question ------------------------
def fig05_mixed_formats() -> None:
    m = SN["modality"]["core"]
    rows = [("overall", "All questions"), None, ("db", "Database"), ("sheet", "Spreadsheet"), ("doc", "Document"),
            ("pdf", "PDF"), ("image", "Chart image"), None, ("k1", "1 format"), ("k2", "2 formats"), ("k3", "3+ formats")]
    heads = {1: "By evidence format", 7: "By formats a question needs"}
    systems = ["omnirag", "haiku", "luna", "ragflow", "bm25rag"]
    off = {s: (j - 2) * 0.11 for j, s in enumerate(systems)}  # small vertical offset so equal values stay visible
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    ylab = []
    for i, row in enumerate(rows):
        y = -i
        if row is None:
            ylab.append((y, heads[i], True))
            continue
        g, t = row
        vals = m["overall"] if g == "overall" else m["groups"][g]
        n = m["n_common"] if g == "overall" else vals["n"]
        ax.axhline(y, color="#e6e6e6", lw=0.8, zorder=0)
        for s in systems:
            name, col, mk, _, _ = STYLE[s]
            big = s == "omnirag"
            ax.scatter([vals[s]], [y + off[s]], marker="*" if big else mk, s=150 if big else 42,
                       color="#555555" if s == "bm25rag" else col, edgecolor=None if s == "bm25rag" else "#222222",
                       lw=1.2 if s == "bm25rag" else 0.5, zorder=3,
                       label=name if i == 0 else None)
        ax.text(1.04, y, pct(vals["omnirag"]), va="center", fontsize=10, fontweight="bold")
        ylab.append((y, f"{t} (n={n})", False))
    ax.set_yticks([v[0] for v in ylab], [v[1] for v in ylab])
    for tick, (_, _, head) in zip(ax.get_yticklabels(), ylab):
        if head:
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.text(1.04, 0.9, "OmniRAG", fontsize=8.5, color="#555555")
    ax.set_xlim(-0.03, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Accuracy (fraction correct)")
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=3, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.text(-0.4, -0.13, "80 core questions every system ran (unanswerable ones only in 'All'). OmniRAG and BM25 RAG: "
            "mean of 3 runs,\nothers 1 run. A question with evidence in several formats is counted in each of those rows.",
            transform=ax.transAxes, **NOTE)
    fig.tight_layout()
    save(fig, "fig05-mixed-formats.svg")


# ---- Figure 4 (fig06): OOLONG accuracy by length ----------------------------------------------------------------------
LEN_LABELS = {"omnirag": "T8_oolong_omnirag", "haiku": "H_oolong_fullread_haiku", "luna": "H_oolong_fullread_luna",
              "bm25rag": "H_oolong_bm25rag", "ragflow": "H_oolong_ragflow"}


def fig06_length() -> None:
    by = {s: acc_by(lab) for s, lab in LEN_LABELS.items()}
    short = {"omnirag": "OmniRAG", "haiku": "Haiku", "luna": "Luna", "bm25rag": "BM25 RAG", "ragflow": "RAGFlow"}
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = range(3)
    for s in LEN_LABELS:
        name, col, mk, ls, _ = STYLE[s]
        ys = [by[s][k] for k in LENGTHS]
        c = col if s in ("omnirag", "haiku", "luna") else "#9a9a9a"
        ax.plot(x, ys, marker="*" if s == "omnirag" else mk, ls=ls, lw=3 if s == "omnirag" else 1.8,
                ms=11 if s == "omnirag" else 7, color=c, label=name, zorder=3 if s == "omnirag" else 2)
    end = sorted(((by[s]["512k"], s) for s in LEN_LABELS), reverse=True)
    ys_lab, last = [], None
    for v, s in end:  # end labels, nudged apart so close values do not overlap
        yy = v if last is None else min(v, last - 0.075)
        ys_lab.append((yy, v, s))
        last = yy
    for yy, v, s in ys_lab:
        ax.annotate(f"{short[s]} {pct(v)}", (2, v), xytext=(2.12, yy), textcoords="data", va="center", fontsize=9,
                    fontweight="bold" if s == "omnirag" else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.6})
    cloud = max(by["haiku"]["512k"], by["luna"]["512k"])
    om = by["omnirag"]["512k"]
    ax.annotate("", xy=(1.9, om), xytext=(1.9, cloud), arrowprops={"arrowstyle": "<->", "color": "#1d4e89", "lw": 1.2})
    ax.text(1.86, (om + cloud) / 2, f"+{om - cloud:.2f} over\nbest cloud", ha="right", va="center", fontsize=9,
            color="#1d4e89", fontweight="bold")
    ax.set_xticks(list(x), ["32K", "128K", "512K"])
    ax.set_xlim(-0.2, 2.75)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("OOLONG corpus length (tokens)")
    ax.set_ylabel("Accuracy (fraction correct)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.text(0, -0.36, "OOLONG held-out set, 25 questions per length, 1 run", transform=ax.transAxes, **NOTE)
    fig.tight_layout()
    save(fig, "fig06-length.svg")


# ---- Figure 6 (fig07): evidence IDs, recomputation, and injected errors ------------------------------------------------
def _claims(label: str) -> tuple[int, int, int]:
    c = [0, 0, 0]  # claims, cited, verified (all repeats)
    for r in records(label, rep1=False):
        v = r.get("verification_summary") or {}
        if v:
            c[0] += v.get("final", {}).get("claims", 0)
            c[1] += v.get("final", {}).get("cited", 0)
            c[2] += (v.get("statuses") or {}).get("verified", 0)
    return tuple(c)


def _rf_cited(label: str) -> float:
    rs = records(label, rep1=False)
    return sum(r.get("n_cited_factual") or 0 for r in rs) / sum(r.get("n_factual") or 0 for r in rs)


def e4_outcomes() -> dict[str, int]:
    out = {"fixed": 0, "flagged": 0, "unverifiable": 0, "passed as verified": 0}
    for line in E4.read_text().splitlines():
        r = json.loads(line)
        if r["injection"] == "none" or r.get("skipped"):
            continue
        if r["outcome"] == "detected":
            out["fixed" if r["corrected"] else "flagged"] += 1
        elif r["outcome"] == "flagged":  # status unchecked: marked unverifiable
            out["unverifiable"] += 1
        else:
            out["passed as verified"] += 1
    return out


def fig07_verification() -> None:
    sets = [("OOLONG", "T8_oolong_omnirag", "H_oolong_ragflow", "75 Qs"),
            ("DataBench", "T8_databench_omnirag", "H_databench_ragflow", "91 Qs"),
            ("Mixed formats", "F7_core_omnirag", "F_core_ragflow", "100 Qs, OmniRAG 3 runs")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    h = 0.34
    for i, (t, om, rf, _) in enumerate(sets):
        y = len(sets) - 1 - i
        n, cited, ver = _claims(om)
        a.barh(y + h / 2, 100 * cited / n, h, color="#a9c1df", edgecolor="#222222", lw=0.6,
               label="OmniRAG: claim cites an evidence ID" if i == 0 else None)
        a.barh(y + h / 2, 100 * ver / n, h, color="#1d4e89", edgecolor="#222222", lw=0.6,
               label="OmniRAG: and passes recomputation" if i == 0 else None)
        r = 100 * _rf_cited(rf)
        a.barh(y - h / 2, r, h, color="#d4d4d4", hatch="//", edgecolor="#222222", lw=0.6,
               label="RAGFlow: claim cites a source" if i == 0 else None)
        a.text(100 * ver / n - 2, y + h / 2, f"{100 * ver / n:.0f}%", ha="right", va="center", fontsize=9,
               color="white", fontweight="bold")
        a.text(100 * cited / n + 1.5, y + h / 2, f"{100 * cited / n:.0f}%", va="center", fontsize=9, fontweight="bold")
        a.text(r + 1.5, y - h / 2, f"{r:.0f}%", va="center", fontsize=9)
    a.set_yticks(range(len(sets)), [f"{s[0]}\n({s[3]})" for s in reversed(sets)], fontsize=9)
    a.set_xlim(0, 112)
    a.set_xlabel("Share of factual claims (%)")
    a.set_title("(a) Claims with an evidence ID")
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=1)

    e = e4_outcomes()
    tot = sum(e.values())
    parts = [("fixed", "Fixed", "#1d4e89", ""), ("flagged", "Flagged as wrong", "#a9c1df", "//"),
             ("unverifiable", "Marked unverifiable", "#e0e0e0", "..")]
    left = 0
    for k, name, col, hatch in parts:
        v = e[k]
        b.barh(0, v, 0.5, left=left, color=col, hatch=hatch, edgecolor="#222222", lw=0.6, label=f"{name}: {v}")
        if k == "fixed":
            b.text(left + v / 2, 0, str(v), ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        else:
            b.text(left + v / 2, 0.3, str(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
        left += v
    b.text(0, -0.75, f"{e['passed as verified']}", fontsize=34, fontweight="bold", color="#1d4e89", va="center")
    b.text(tot * 0.13, -0.75, "injected errors passed\nas \"verified\"", fontsize=10, va="center")
    b.set_xlim(0, tot)
    b.set_ylim(-1.25, 0.65)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.set_xlabel("Injected errors (count)")
    b.set_title(f"(b) {tot} injected errors")
    b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    b.text(0, -0.5, "10 dev questions x 3 seeds x 4 error types (7 not applicable), local verifier\n"
           "(analysis/E4_injected_errors)", transform=b.transAxes, **NOTE)
    fig.tight_layout(w_pad=3)
    save(fig, "fig07-verification.svg")


# ---- Figure 7 (fig08): unseen formats --------------------------------------------------------------------------------
def fig08_unseen_formats() -> None:
    af = SN["allformat_cmp"]
    fmts = [("eml", "Email\n.eml"), ("pptx", "Slides\n.pptx"), ("ipynb", "Jupyter\n.ipynb"), ("epub", "E-book\n.epub"),
            ("parquet", "Parquet"), ("slack", "Slack\nexport"), ("gpx", "GPS\n.gpx"), ("health", "Health\nexport")]
    sys_ = [("omnirag", "OmniRAG"), ("haiku", "Claude Haiku 5.5\nfull read"), ("ragflow", "RAGFlow")]
    why = {"no_import": "nothing\ningested", "unreadable": "cannot\nread file", "overflow": "exceeds\ncontext"}
    fig, ax = plt.subplots(figsize=(10.4, 2.9))
    for i, (s, _) in enumerate(sys_):
        y = len(sys_) - 1 - i
        if s == "omnirag":
            ax.axhspan(y - 0.5, y + 0.5, color="#eef2f7", zorder=0)
        ok = 0
        for j, (f, _) in enumerate(fmts):
            c = af[f][s]
            if "status" in c:
                ax.text(j, y + 0.12, "✗", ha="center", va="center", fontsize=15, color="#999999")
                ax.text(j, y - 0.24, why[c["status"]], ha="center", va="center", fontsize=7, color="#777777",
                        style="italic")
            else:
                ok += 1
                ax.text(j, y + 0.12, "✓", ha="center", va="center", fontsize=16, fontweight="bold",
                        color="#1d4e89" if s == "omnirag" else "#333333")
                ax.text(j, y - 0.24, f"acc {pct(c['acc'])}", ha="center", va="center", fontsize=7.5, color="#333333")
        ax.text(len(fmts) + 0.1, y, f"{ok} / {len(fmts)}", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.set_xticks(list(range(len(fmts))) + [len(fmts) + 0.1], [t for _, t in fmts] + ["formats\ningested"], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(sys_)), [t for _, t in reversed(sys_)], fontsize=9.5)
    ax.set_xlim(-0.6, len(fmts) + 0.6)
    ax.set_ylim(-0.5, len(sys_) - 0.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0, -0.08, "✓ = the system ingested or read the format (acc: accuracy on its 5 questions, 1 run); "
            "✗ = it could not, so the format's questions were not answered. 40 questions, 8 formats.",
            transform=ax.transAxes, **NOTE)
    fig.tight_layout()
    save(fig, "fig08-unseen-formats.svg")


# ---- Figure 8 (fig09): cost per 1,000 questions, batch scenario -----------------------------------------------------
def core_cost() -> dict[str, float]:
    qph = json.loads((A / "TP7_core_c16/throughput.json").read_text())["questions_per_hour"]
    out = {"omnirag": PRICE_H / qph}
    for s in ("haiku", "luna"):  # billed cost with prompt cache, on the 80 core questions whose files fit the context
        rs = [r for r in records(f"F_core_fullread_{s}") if not r.get("error")]
        out[s] = sum(r["cost_usd"] or 0 for r in rs) / len(rs)
    return out


def fig09_cost() -> None:
    core = core_cost()
    groups = [("OOLONG", {"omnirag": COST["H_oolong"]["omni_batch_0.72"], "haiku": COST["H_oolong"]["haiku_batch"],
                          "luna": COST["H_oolong"]["luna_batch"]}),
              ("DataBench", {"omnirag": COST["H_databench"]["omni_batch_0.72"],
                             "haiku": COST["H_databench"]["haiku_batch"], "luna": COST["H_databench"]["luna_batch"]}),
              ("Mixed formats", core)]
    bars = [("omnirag", f"OmniRAG on 1 rented GPU (${PRICE_H:.2f}/h)", "#1d4e89", ""),
            ("haiku", STYLE["haiku"][0], "#d9822b", "//"), ("luna", STYLE["luna"][0], "#f2c38b", "xx")]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    h = 0.26
    for i, (g, vals) in enumerate(groups):
        y0 = len(groups) - 1 - i
        for j, (s, name, col, hatch) in enumerate(bars):
            y = y0 + (1 - j) * h
            v = 1000 * vals[s]
            ax.barh(y, v, h * 0.92, color=col, hatch=hatch, edgecolor="#222222", lw=0.6, label=name if i == 0 else None)
            ax.text(v + 0.15, y, f"${v:.2f}", va="center", fontsize=9, fontweight="bold" if s == "omnirag" else "normal")
    ax.set_yticks(range(len(groups)), [g for g, _ in reversed(groups)])
    ax.set_xlim(0, 19)
    ax.set_xlabel("US dollars per 1,000 questions (batch)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.text(0, -0.17, "OmniRAG: GPU price / measured throughput at 16 concurrent questions (OOLONG 822, DataBench 593, "
            "mixed 110 questions/h).\nCloud: billed API cost with prompt cache (OOLONG 75, DataBench 91, mixed 80 "
            "questions that fit the context).", transform=ax.transAxes, **NOTE)
    fig.tight_layout()
    save(fig, "fig09-cost.svg")


# ---- Figure 9 (fig10): ablation and verifier replay -----------------------------------------------------------------
def ablation() -> dict[str, float]:
    def syn(label):  # 60 synthetic questions (core_easy + core_hard) x 3 runs
        rs = [r for r in records(label, rep1=False) if r["set"] in ("core_easy", "core_hard")]
        assert len(rs) == 180, (label, len(rs))
        return acc(rs)
    return {"full": syn("F7_core_omnirag"), "no_structured_ingest": syn("F7_abl_no_two_paths"),
            "no_agentic": syn("F7_abl_no_agentic")}


def fig10_ablation() -> None:
    ab = ablation()
    rp = SN["verification_replay_ragflow"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.4, 5.4), gridspec_kw={"height_ratios": [1, 0.8]})
    rows = [("Full system", "full", "#1d4e89", ""), ("Remove structured ingest", "no_structured_ingest", "#bdbdbd", "//"),
            ("Remove agentic search", "no_agentic", "#bdbdbd", "\\\\")]
    for i, (t, k, col, hatch) in enumerate(rows):
        a.barh(i, ab[k], 0.6, color=col, hatch=hatch, edgecolor="#222222", lw=0.6)
        d = "" if k == "full" else f"   ({ab[k] - ab['full']:+.2f})"
        a.text(ab[k] + 0.01, i, pct(ab[k]) + d, va="center", fontsize=9.5, fontweight="bold")
    a.set_yticks(range(3), [r[0] for r in rows])
    a.invert_yaxis()
    a.set_xlim(0, 1.0)
    a.set_xlabel("Accuracy (fraction correct)")
    a.set_title("(a) Ablation: synthetic corpus, 60 questions x 3 runs", loc="left")

    sets = [("oolong", "OOLONG"), ("databench", "DataBench")]
    for i, (k, t) in enumerate(sets):
        r = rp[k]
        b.annotate("", xy=(r["after"], i), xytext=(r["before"], i),
                   arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 1.6, "shrinkA": 5, "shrinkB": 7})
        b.scatter([r["before"]], [i], s=60, marker="o", facecolor="white", edgecolor="#555555", lw=1.6, zorder=3,
                  label="RAGFlow's answer" if i == 0 else None)
        b.scatter([r["after"]], [i], s=150, marker="*", color="#1d4e89", zorder=3,
                  label="after OmniRAG's verifier" if i == 0 else None)
        b.text(r["before"], i + 0.22, pct(r["before"]), ha="center", fontsize=9)
        b.text(r["after"], i + 0.22, pct(r["after"]), ha="center", fontsize=9, fontweight="bold")
        b.text(r["after"] + 0.05, i, f"{r['wrong_to_right']} fixed / {r['right_to_wrong']} broken", va="center",
               fontsize=8.5, color="#555555")
    b.set_yticks(range(len(sets)), [f"{t} ({rp[k]['n']} Qs)" for k, t in sets])
    b.invert_yaxis()
    b.set_ylim(len(sets) - 0.4, -0.6)
    b.set_xlim(0, 1.0)
    b.set_xlabel("Accuracy (fraction correct)")
    b.set_title("(b) Add only OmniRAG's verifier to RAGFlow's answers (1 run)", loc="left")
    b.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    fig.tight_layout(h_pad=2)
    save(fig, "fig10-ablation.svg")


# ---- Figure 10 (fig11): open models swapped in ----------------------------------------------------------------------
MODELS = [("", "Qwen3.6-35B (main)", "Alibaba"), ("_qwen38", "Qwen3.8-27B", "Alibaba"),
          ("_gemma4", "Gemma 4 26B", "Google"), ("_gptoss", "gpt-oss-20b", "OpenAI"),
          ("_qwen35_9b", "Qwen3.5-9B", "Alibaba"), ("_granite42_8b", "Granite-4.2-8B", "IBM"),
          ("_qwen35_4b", "Qwen3.5-4B", "Alibaba"), ("_bolt_e4b", "Bolt-E4B", "NVIDIA")]
COLS = [("oolong", "32k", "OOLONG\n32K"), ("oolong", "128k", "OOLONG\n128K"), ("oolong", "512k", "OOLONG\n512K"),
        ("databench", "fits_all", "DataBench\nsmall"), ("databench", "fits_1m", "DataBench\nlarge")]
CLOUD = [("haiku", "Haiku"), ("luna", "Luna"), ("sonnet", "Sonnet")]


def model_grid():
    grid = []
    for suf, _, _ in MODELS:
        by = {b: acc_by(f"B_{b}_omnirag{suf}") for b in ("oolong", "databench")}
        grid.append([by[b][k] for b, k, _ in COLS])
    best = []
    for b, k, _ in COLS:  # best cloud full read on the same questions; Sonnet ran only OOLONG 128K and DataBench small
        cand = []
        for s, name in CLOUD:
            if (A / f"B_{b}_fullread_{s}/raw.json").exists():
                by = acc_by(f"B_{b}_fullread_{s}")
                if k in by:
                    cand.append((by[k], name))
        best.append(max(cand))
    return grid, best


def fig11_models() -> None:
    grid, best = model_grid()
    _nr, nc = len(grid) + 1, len(COLS)
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    norm = TwoSlopeNorm(vmin=-0.35, vcenter=0, vmax=0.35)
    cmap = plt.get_cmap("RdBu_r")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            d = v - best[j][0]
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, color=cmap(norm(d)), lw=0))
            dark = abs(d) > 0.22
            ax.text(j, i - 0.1, pct(v), ha="center", va="center", fontsize=10.5, fontweight="bold",
                    color="white" if dark else "#111111")
            ax.text(j, i + 0.24, f"{d:+.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if dark else "#444444")
    i = len(grid) + 0.15
    ax.axhline(len(grid) - 0.42, color="#222222", lw=1)
    for j, (v, name) in enumerate(best):
        ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, color="#eeeeee", lw=0))
        ax.text(j, i - 0.1, pct(v) + ("*" if name == "Sonnet" else ""), ha="center", va="center", fontsize=10.5,
                fontweight="bold")
        ax.text(j, i + 0.24, name, ha="center", va="center", fontsize=7.5, color="#444444")
    ax.set_xticks(range(nc), [c[2] for c in COLS], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(list(range(len(grid))) + [i], [f"{m[1]}  ({m[2]})" for m in MODELS] + ["Best cloud full read"],
                  fontsize=9.5)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(-0.55, nc - 0.45)
    ax.set_ylim(i + 0.55, -0.55)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.03, ticks=[-0.3, -0.15, 0, 0.15, 0.3])
    cb.set_label("Accuracy minus best cloud full read\n(red: ahead, blue: behind)", fontsize=8.5)
    ax.text(0, -0.04, "Cell: accuracy (fraction correct) of OmniRAG with that model, and its difference from the best "
            "cloud full read below.\nOOLONG 150 questions (50 per length), DataBench 195 (99 small tables, 96 large); "
            "1 run each.\nBest cloud full read: the best of Claude Haiku 5.5 and GPT-6 Luna, and of Claude Sonnet 5.5 "
            "where it ran\n(OOLONG 128K and DataBench small only). * the 128K cell is Sonnet; Haiku 0.42, Luna 0.40 there.",
            transform=ax.transAxes, **NOTE)
    fig.tight_layout()
    save(fig, "fig11-models.svg")


# ---- Figure 11 (fig12): sources too large for full read ---------------------------------------------------------------
def fig12_large_sources() -> None:
    ov = SN["modality"]["core"]["fullread_overflow"]
    # why a system has no score: Haiku and Luna overflowed the context on all 20 questions (no API call was made);
    # RAGFlow parsed none of the BIRD SQLite files (prepare_failed)
    ovf = {s: {r["qid"] for r in records(f"F_core_fullread_{s}") if "context_overflow" in str(r.get("error") or "")}
           for s in ("haiku", "luna")}
    assert len(ovf["haiku"]) == len(ovf["luna"]) == ov["bird"]["n"] + ov["financebench"]["n"]
    rows = [("omnirag", "OmniRAG"), ("haiku", "Claude Haiku 5.5"), ("luna", "GPT-6 Luna"), ("ragflow", "RAGFlow"),
            ("bm25rag", "BM25 RAG")]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    for ax, (k, t) in zip(axs, [("bird", "BIRD: 57 MB SQLite databases"), ("financebench", "FinanceBench: 10-K PDFs")]):
        for i, (s, _) in enumerate(rows):
            v = ov[k].get(s)
            if v is None:
                msg = "exceeds context" if s in ("haiku", "luna") else "no file parsed (SQLite)"
                ax.text(0.02, i, f"✗  {msg}", va="center", fontsize=9, style="italic", color="#666666")
                continue
            _name, col, _, _, hatch = STYLE[s]
            ax.barh(i, v, 0.6, color=col if s == "omnirag" else "#bdbdbd", hatch=hatch, edgecolor="#222222", lw=0.6)
            ax.text(v + 0.02, i, pct(v), va="center", fontsize=9.5, fontweight="bold" if s == "omnirag" else "normal")
        ax.set_title(f"{t} ({ov[k]['n']} questions)", fontsize=10)
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("Accuracy (fraction correct)")
    axs[0].set_yticks(range(len(rows)), [r[1] for r in rows])
    axs[0].invert_yaxis()
    fig.tight_layout()
    fig.text(0.01, -0.04, "OmniRAG and BM25 RAG: 3 runs pooled; RAGFlow: 1 run. Full read was not attempted: the files "
             "exceed the model's context window.", **NOTE)
    save(fig, "fig12-large-sources.svg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig02_preliminaries()
    fig05_mixed_formats()
    fig06_length()
    fig07_verification()
    fig08_unseen_formats()
    fig09_cost()
    fig10_ablation()
    fig11_models()
    fig12_large_sources()
