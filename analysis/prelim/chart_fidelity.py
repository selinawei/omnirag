"""What each ingest keeps of a chart: (label, value) pairs of the synthetic charts (ground truth in
data/corpora/<set>/_gen/charts.json, generator-side, never shown to a system).

  value kept  the value (as the chart prints it, or rounded to the printed precision) appears in the stored text
  pair kept   the value is bound to its label: same line as the label (text ingest) or the same row/column cell of
              the extracted table (OmniRAG's vision reading, 2 % tolerance = the A7 template tolerance)
RAGFlow text = union of the RAGFlow chunks of that image seen in any F_core_ragflow trace (its OCR output);
BM25 = nothing (images are dropped as "no text content"); OmniRAG = the stored vision reading (vision_cache.json of
the ingest used by F7, copied to ./vision by hand: cp data/index/<set>@86a8439e/vision_cache.json vision/<set>.json).
Run: python3 chart_fidelity.py -> out/chart_fidelity.md
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict

from common import HERE, OUT, REPO, load_json, traces

MONTH = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
         "November", "December"]


def truth(set_name: str) -> dict[str, list[tuple[str, str, float]]]:
    """file -> [(row label, series label, value)]."""
    g = load_json(REPO / "data/corpora" / set_name / "_gen/charts.json")
    out: dict[str, list] = defaultdict(list)
    for c in g["eval_curves"]:
        for p in c["points"]:
            out[c["file"]].append((p["run_id"], c["metric"], float(p["value"])))
    m = g["monthly_gpu_spend_by_team"]
    for s in m["series"]:
        for lab, v in zip(m["month_labels"], s["values"]):
            out[m["file"]].append((lab, s["team"], float(v)))
    return out


def printed(v: float) -> list[str]:
    s = [f"{v:.2f}", f"{v:,.0f}", f"{v:.0f}", f"{v:.1f}"]
    return list(dict.fromkeys(s))


def num_in(text: str, v: float) -> bool:
    for n in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            x = float(n.replace(",", ""))
        except ValueError:
            continue
        if abs(x - v) <= 0.02 * abs(v):
            return True
    return False


def table_pair(dt: dict, row_lab: str, ser: str, v: float) -> bool:
    cols = [str(c) for c in dt.get("columns", [])]
    for r in dt.get("rows", []):
        cells = [str(c) for c in r]
        if not any(row_lab.lower() in c.lower() for c in cells):
            continue
        # wide table: the series is a column; long table: one value column
        for j, c in enumerate(cols):
            if j < len(r) and (ser.lower() in c.lower() or len(cols) == 2):
                try:
                    x = float(str(r[j]).replace(",", "").replace("$", ""))
                except ValueError:
                    continue
                if abs(x - v) <= 0.02 * abs(v):
                    return True
    return False


def main() -> None:
    rag_text: dict[str, list[str]] = defaultdict(list)
    for qid, tr in traces("F_core_ragflow", "ragflow").items():
        for v in (tr.get("evidence_texts") or {}).values():
            if str(v.get("file", "")).lower().endswith(".png") and v["text"] not in rag_text[(tr["corpus"], v["file"])]:
                rag_text[(tr["corpus"], v["file"])].append(v["text"])
    L = ["# Chart fidelity after ingest (synthetic charts, core_easy + core_hard)\n",
         "| set | chart | points | RAGFlow OCR chunks seen | RAGFlow values kept | RAGFlow pairs kept | BM25 | "
         "OmniRAG values kept (table) | OmniRAG pairs kept |", "|---|---|---|---|---|---|---|---|---|"]
    tot = defaultdict(int)
    for set_name in ("core_easy", "core_hard"):
        vc = load_json(HERE / "vision" / f"{set_name}.json")
        for f, pts in truth(set_name).items():
            path = REPO / "data/corpora" / set_name / "files" / f
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            reading = next((v for k, v in vc.items() if k.startswith(h)), {})
            dt = reading.get("data_table") or {}
            om_text = json.dumps(dt)
            rtexts = rag_text.get((set_name, f), [])
            rt = "\n".join(rtexts)
            rv = sum(num_in(rt, v) for _, _, v in pts)
            rp = sum(any(lab.lower() in ln.lower() and num_in(ln, v) for ln in rt.splitlines()) for lab, _, v in pts)
            ov = sum(num_in(om_text, v) for _, _, v in pts)
            op = sum(table_pair(dt, lab, ser, v) for lab, ser, v in pts)
            n = len(pts)
            for k, x in (("n", n), ("rv", rv if rtexts else 0), ("rp", rp if rtexts else 0), ("ov", ov), ("op", op),
                         ("n_seen", n if rtexts else 0)):
                tot[k] += x
            L.append(f"| {set_name} | {f.split('/')[-1]} | {n} | {len(rtexts)} | {rv if rtexts else '-'} | "
                     f"{rp if rtexts else '-'} | 0 (dropped) | {ov} | {op} |")
    L.append(f"\nTotals: {tot['n']} points. RAGFlow (charts whose chunk was seen: {tot['n_seen']} points): values kept "
             f"{tot['rv']}, label-value pairs kept {tot['rp']}. OmniRAG: values {tot['ov']}, pairs {tot['op']}.")
    (OUT / "chart_fidelity.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
