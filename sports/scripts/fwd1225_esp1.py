"""forward_review_1225: ESP1 kill rules (a) and (c) from notes/esports_pinnacle.md:32-34. Counts only, no re-pricing."""
import json, collections
from pathlib import Path
import numpy as np
P = Path.home() / ".claude/quant-sports/data/esports_pin"
m = {}; 
for l in open(P / "snaps.jsonl"):
    r = json.loads(l)
    if r.get("event"): m.setdefault(r["pin_id"], r["start"][:10])
ticks = collections.Counter(json.loads(l)["ts"][:10] for l in open(P / "fetch.jsonl"))
byday = collections.Counter(m.values())
days = sorted(d for d in ticks if "2026-11-19" <= d <= "2026-12-24")
v = [byday.get(d, 0) for d in days]
print("logger days", len(days), "first 14 days", days[0], "..", days[13], "distinct matched matches/day (by Pinnacle start date) mean", round(np.mean(v[:14]), 2), "| all days mean", round(np.mean(v), 2), dict(zip(days, v)))
b = [json.loads(l) for l in open(P / "bets.jsonl")]; bd = {x["ts"][:10] for x in b}
for n in (28, len(days)):
    z = sum(d not in bd for d in days[:n]); print(f"first {n} days ({days[0]}..{days[n-1]}): zero-signal days {z}/{n} = {z/n:.0%} (kill (a) at >= 70% after 28 days)")
s = [json.loads(l) for l in open(P / "settle.jsonl")]; print("bets", len(b), "settled", len(s), "ROI", round(sum(x["pnl"] for x in s) / sum(x["cost"] for x in s), 4))
