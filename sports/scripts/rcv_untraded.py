"""Control: score the same model on UNTRADED created markets (dev windows, cells already extracted) -> is the poor log loss on traded markets a bug or selection?"""
import json, gzip, random, numpy as np, pandas as pd
from rcv_common import *
from rcv_eval import model_p, SEAL, ll
random.seed(1); cells = pd.read_parquet(RAW / "cells.parquet"); have = set(zip(cells.row, cells.col)); rows = []
for s in SERIES:
    with gzip.open(RAW / f"markets_{s}.jsonl.gz", "rt") as g:
        for l in g:
            if random.random() > .15: continue
            m = json.loads(l)
            if m["result"] not in ("yes", "no"): continue
            p = parse_ticker(m["ticker"])
            if not p or p["start"] >= SEAL or p["n_hours"] > 24: continue
            r = 5500 - 1 - round(p["lat"] * 1000) // 10; c = (round(p["lon"] * 1000) + 130000) // 10
            if (r, c) in have: rows.append({**p, "row": r, "col": c, "result": m["result"], "vol": float(m["volume_fp"] or 0), "ts": m["created_time"], "ticker": m["ticker"]})
d = pd.DataFrame(rows).sample(frac=1, random_state=0); d["ts"] = pd.to_datetime(d.ts, utc=True, format="ISO8601"); d["start"] = pd.to_datetime(d.start, utc=True)
d = pd.concat([d[d.vol == 0].head(12000), d[d.vol > 0].head(6000)]).sort_values("ts").reset_index(drop=True); d = d.join(model_p(d)); d = d[d.q.notna()]
for k, g in d.groupby(d.vol > 0):
    y = (g.result == "yes").astype(int).values; q = g.q.values; b = pd.cut(np.where(g.strike_type == "less", 1 - q, q), np.linspace(0, 1, 11)); yy = np.where(g.strike_type == "less", 1 - y, y)
    print("traded" if k else "UNTRADED", len(g), "base", y.mean().round(3), "mean q", q.mean().round(3), "ll model", ll(y, q).round(4), "ll base", ll(y, np.full(len(y), y.mean())).round(4))
    print(pd.DataFrame(dict(b=b, q=np.where(g.strike_type == "less", 1 - q, q), y=yy)).groupby("b", observed=True).agg(n=("y", "size"), q=("q", "mean"), y=("y", "mean")).round(3).T.to_string())
