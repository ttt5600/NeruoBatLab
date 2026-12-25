"""new_series_nowcast census: series NEW or newly active since 2026-11-16 (daily snapshots of the deployed series_watch
+ the fresh pull). Writes census_all.csv (non sports/politics/mentions) with first-listed / first-active dates."""
import glob, gzip, json, os, re, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import series_watch as sw
OUT = HERE.parent / "results/new_series_nowcast"
raw = json.load(gzip.open(OUT / "open_20261225T07.json.gz", "rt"))
D = Path(os.path.expanduser("~/.claude/quant-sports/state/series_watch"))
snaps = sorted(p for p in D.glob("snap_*.json.gz") if p.name[5:15] >= "2026-10-29")
first_listed, first_active, days_active, volsum = {}, {}, defaultdict(int), defaultdict(float)
base_listed = base_active = None
for p in snaps:
    d = p.name[5:15]
    s = json.load(gzip.open(p, "rt"))
    for t in s["series"]:
        first_listed.setdefault(t, d)
    for t, a in s["active"].items():
        first_active.setdefault(t, d)
        if d >= "2026-11-16":
            days_active[t] += 1
            volsum[t] += a["vol24"]
    print(d, len(s["series"]), len(s["active"]), flush=True)
nd = sum(1 for p in snaps if p.name[5:15] >= "2026-11-16")
ev_by = defaultdict(list)
for e in raw["events"]:
    ev_by[e["series_ticker"]].append(e)
act = {}
sw.add_events(act, raw["events"])
meta = sw.series_meta(raw["series"])
rows = []
for t, m in meta.items():
    fl, fa = first_listed.get(t, "2026-12-25"), first_active.get(t, "2026-12-25" if t in act else "")
    a = act.get(t, {})
    c = sw.classify(t, m, a) if a else {"domain": "", "score": None, "pen": 0}
    note = sw.tested_note(t)
    sp = []
    for e in ev_by.get(t, []):
        for k in e.get("markets") or []:
            b, q = sw.fnum(k.get("yes_bid_dollars")), sw.fnum(k.get("yes_ask_dollars"))
            if b > 0 and 0 < q < 1:
                sp.append(q - b)
    rows.append(dict(series=t, title=m["title"], cat=m["category"], freq=m["frequency"], fee=m["fee_type"], first_listed=fl,
                     first_active=fa, open_now=t in act, n_ev=a.get("n_ev", 0), n_mk=a.get("n_mk", 0), max_mk=a.get("max_mk", 0),
                     vol=round(a.get("vol", 0)), vol24=round(a.get("vol24", 0)), avgvol24=round(volsum[t] / nd), days_active=days_active[t],
                     spread=round(pd.Series(sp).median(), 3) if sp else None, n2=len(sp), next_close=a.get("next_close", ""),
                     domain=c["domain"], score=c["score"], tested=note[0], tnote=note[1],
                     src=";".join(f"{x[0]}" for x in m["sources"])[:120], sample=a.get("sample_market", ""), rules=a.get("rules_primary", "")[:400]))
df = pd.DataFrame(rows)
df.to_csv(OUT / "census_all.csv", index=False)
new = df[(df.first_listed > "2026-11-16")]
na = df[(df.first_listed <= "2026-11-16") & (df.first_active > "2026-11-16")]
print("series", len(df), "new listed since 11-16", len(new), "of which ever active", (new.first_active != "").sum(), "open now", new.open_now.sum())
print("listed before, first active after 11-16 (vs snapshots 10-29..11-16)", len(na), "open now", na.open_now.sum())
print(new.cat.value_counts().to_string()); print(na.cat.value_counts().to_string())
