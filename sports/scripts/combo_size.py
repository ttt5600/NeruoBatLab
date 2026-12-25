"""Pool size and affordability from the random 5 s slices (prices and sizes only).  usage: combo_size.py dev|size"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "combo_seller"
mode = sys.argv[1]
R = []
for f in (OUT / f"raw_{mode}").glob("[0-9]*.json"):
    if "mk15" in f.name:
        continue
    r = json.loads(f.read_text())
    R += [(r["t0"], r["n_all_trades"], *t[:1], t[1], float(t[2]), float(t[3]), t[4]) for t in r["trades"]] or [(r["t0"], r["n_all_trades"], None, None, 0., 0., None)]
d = pd.DataFrame(R, columns=["t0", "nall", "ticker", "ts", "n", "P", "taker"])
ns = d.t0.nunique()
sc = 86400 / 5 / ns
y = d[d.taker == "yes"].copy()
y["prem"], y["coll"] = y.n * y.P, y.n * (1 - y.P)
rng = np.random.default_rng(1)
g = d.assign(prem=d.n * d.P * (d.taker == "yes"), c=d.ticker.notna().astype(float), coll=d.n * (1 - d.P) * (d.taker == "yes")).groupby("t0")[["c", "prem", "coll"]].sum().to_numpy()
b = np.array([g[rng.integers(0, len(g), len(g))].mean(0) for _ in range(4000)]) * 17280
print(mode, "slices", ns, "all trades/day %.2fM" % (d.groupby("t0").nall.first().mean() * 17280 / 1e6))
for i, nm in enumerate(["combo trades/day", "buyer premium $/day", "seller collateral $/day"]):
    print(f"  {nm}: {g[:, i].mean()*17280:,.0f}  95% [{np.percentile(b[:, i], 2.5):,.0f}, {np.percentile(b[:, i], 97.5):,.0f}]")
print("  taker yes share of combo trades %.3f" % (d.taker == "yes").sum().__truediv__(d.ticker.notna().sum()))
print("  zero-combo slices", int((g[:, 0] == 0).sum()))
print("  per-trade seller collateral $: quantiles", y.coll.quantile([.1, .25, .5, .75, .9, .99]).round(2).to_dict())
for c in (10, 25, 50, 100, 460):
    print(f"  collateral <= ${c}: {100*(y.coll<=c).mean():.0f}% of trades, {100*y.prem[y.coll<=c].sum()/y.prem.sum():.1f}% of premium")
h = pd.to_datetime(d.t0, unit="s", utc=True).dt.hour
print("  combo trades per second by UTC hour:", (d.ticker.notna().groupby(h).sum() / d.groupby(h).t0.nunique() / 5).round(1).to_dict())
