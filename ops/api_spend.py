"""API spend of the formal runs, from the scored records: full-read answers (`cost_usd` of each `fullread` record)
and the judge (`judge.cost_usd` of each label). Costs are token counts times the prices configured for each run
(list prices), so they estimate what the course API billed; failed or superseded attempts whose labels were rescored
or deleted are not included.

    uv run python ops/api_spend.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
fullread: dict[str, float] = {}
judge: dict[str, float] = {}
for raw in sorted(ROOT.glob("analysis/*/raw.json")):
    data = json.loads(raw.read_text())
    label = raw.parent.name
    cost = sum(r.get("cost_usd") or 0 for r in data.get("records", []) if r.get("system") == "fullread")
    if cost:
        fullread[label] = cost
    j = data.get("judge")
    if isinstance(j, dict) and j.get("cost_usd"):
        judge[label] = j["cost_usd"]

print(f"full-read answers: ${sum(fullread.values()):.2f} over {len(fullread)} labels")
for label, cost in sorted(fullread.items(), key=lambda kv: -kv[1]):
    print(f"  {label:40s} ${cost:6.2f}")
print(f"judge: ${sum(judge.values()):.2f} over {len(judge)} labels")
print(f"total: ${sum(fullread.values()) + sum(judge.values()):.2f}")
