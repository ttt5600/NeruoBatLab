"""forward_review_1225: EV1/EV2 registration gate (notes/econ_event_ladders.md:88-90,114): >= ~5 rule-eligible quotes per release at p5.
Eligible (line 82): two-sided and tight (spread <= .06, line 59), tail-side mid <= .10, favourite ask in [.50,.96]."""
import gzip, json, collections
from pathlib import Path
p = Path.home() / ".claude/quant-sports/data/kx_forward/econ_events/books.jsonl.gz"
n = collections.Counter(); el = collections.Counter(); two = collections.Counter(); ev = set(); size = []
for l in gzip.open(p, "rt"):
    r = json.loads(l)
    if r["slot"] != "p5": continue
    k = (r["release"][:16], r["event"]); ev.add(k); n[k] += 1
    b, a = float(r["yes_bid"] or 0), float(r["yes_ask"] or 1)
    if not (b > 0 and a < 1): continue
    two[k] += 1
    if a - b > .06 + 1e-9: continue
    m = (a + b) / 2; tail = min(m, 1 - m); fav_ask = (1 - b) if m < .5 else a
    if tail <= .10 and .50 <= fav_ask <= .96:
        el[k] += 1; size.append(float((r["yes_bid_size"] if m < .5 else r["yes_ask_size"]) or 0))
rel = sorted({k[0] for k in ev})
per = collections.Counter(); 
for k, v in el.items(): per[k[0]] += v
print("p5 events", len(ev), "releases", len(rel), "| eligible quotes total", sum(el.values()), "events with any", len(el))
print("eligible per release: mean", round(sum(per.values()) / len(rel), 2), "| releases with >= 5:", sum(per[r] >= 5 for r in rel), "of", len(rel))
h = [r for r in rel if r >= "2026-12-10"]; print("since 12-10: releases", len(h), "mean", round(sum(per[r] for r in h) / max(len(h), 1), 2), ">=5:", sum(per[r] >= 5 for r in h))
bys = collections.Counter(k[1].split("-")[0] for k in el for _ in range(el[k])); print("by series", bys.most_common()); print("median size", sorted(size)[len(size)//2] if size else None)
tight = collections.Counter(); 
for l in gzip.open(p, "rt"):
    r = json.loads(l)
    if r["slot"] != "p5": continue
    b, a = float(r["yes_bid"] or 0), float(r["yes_ask"] or 1)
    if b > 0 and a < 1: tight["two-sided"] += 1; tight["spread<=6c"] += a - b <= .06 + 1e-9; tight["spread<=6c & tail<=.10"] += (a - b <= .06 + 1e-9) and min((a+b)/2, 1-(a+b)/2) <= .10
    tight["rows"] += 1
print("p5 rows", dict(tight))
