"""Figure 1: accuracy, false support (cited claims) and context-grounded unsupported rate of Baseline 1 (RAGFlow,
naive mode, system `ragflow`), OmniRAG and the full-read reference, in that order.

    python -m eval.figures --label L        # reads analysis/<label>/raw.json, writes figure1.png and figure1.pdf

Other systems (the BM25 baseline, RAGFlow's agentic mode) are extra baselines shown in the tables only. Grayscale
legible: bars differ by fill lightness and hatch, values are printed on the bars; whiskers are 95% bootstrap
confidence intervals (percentile bootstrap over questions for accuracy, cluster bootstrap by question for the claim
rates; eval/scoring.yaml `stats`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.score import ROOT

ORDER = ("ragflow", "omnirag", "fullread")  # Baseline 1 = RAGFlow naive; bm25rag and ragflow_agentic: tables only
NAMES = {"ragflow": "Baseline 1\n(RAGFlow naive, same local model)", "omnirag": "OmniRAG\n(same local model)",
         "fullread": "Full-read reference\n(long-context model)"}  # fmt: skip
STYLE = {"ragflow": ("0.80", "//"), "omnirag": ("0.25", ""), "fullread": ("1.0", "xx")}


def figure1(rows: list[dict], out_base: Path, title: str | None = None) -> list[Path]:
    systems = [s for s in ORDER if any(r["system"] == s for r in rows)]
    by = {r["system"]: r for r in rows}
    n = max((int(r.get("n") or 0) for r in rows), default=0)
    title = title or f"Core set ({n} questions)"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = (
        ("accuracy", "acc_ci_lo", "acc_ci_hi", "Answer accuracy (fraction correct)"),
        ("false_support_cited", "fs_cited_ci_lo", "fs_cited_ci_hi", "False support: unsupported / cited claims"),
        ("grounded_unsupported", "grounded_ci_lo", "grounded_ci_hi", "Unsupported / all factual claims\n(vs saved context)"),
    )  # fmt: skip
    for ax, (key, lo, hi, label) in zip(axes, panels):
        for i, s in enumerate(systems):
            v = by[s].get(key)
            if v is None:
                note = "n/a\n(reference: no citations)" if s == "fullread" else "n/a\n(no judged claims)"
                ax.text(i, 0.02, note, ha="center", va="bottom", fontsize=8)
                continue
            color, hatch = STYLE[s]
            err = [[v - by[s][lo]], [by[s][hi] - v]]
            ax.bar(i, v, color=color, edgecolor="black", hatch=hatch, yerr=err, capsize=4)
            ax.text(i, min(1.0, by[s][hi]) + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels([NAMES[s] for s in systems], fontsize=7)
        ax.set_ylabel(label, fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", linestyle=":", color="0.6")
        ax.set_axisbelow(True)
    fig.suptitle(f"{title}; bars: estimate, whiskers: 95% bootstrap CI (questions / clusters)", fontsize=10)
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = out_base.with_suffix(f".{ext}")
        fig.savefig(p, dpi=200)
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.figures")
    ap.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    out = ROOT / "analysis" / a.label
    raw = json.loads((out / "raw.json").read_text(encoding="utf-8"))
    for p in figure1(raw["tables"]["table1_core"], out / "figure1"):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
