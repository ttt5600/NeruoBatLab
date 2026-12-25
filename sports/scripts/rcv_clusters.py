"""Near-duplicate points: how many traded markets sit within ~5 km of another traded market with the same window and direction (bet splitting), by region, and requester P&L of clustered vs isolated trades."""
import numpy as np, pandas as pd
from rcv_common import *
from rcv_roles import load_tape, row
d = pd.read_parquet(RAW / "traded_markets.parquet"); d["ct"] = d.volume_fp.astype(float)
d["g"] = (d.lat / .05).round().astype(int).astype(str) + "/" + (d.lon / .05).round().astype(int).astype(str) + "|" + d.start.astype(str) + "|" + d.n_hours.astype(str)
s = d.groupby("g").agg(n=("ticker", "size"), ct=("ct", "sum")); d["gn"] = d.g.map(s.n)
print("traded markets", len(d), "distinct (0.05 deg box, window)", len(s), "| share of markets in groups of >=3:", (d.gn >= 3).mean().round(3), ">=10:", (d.gn >= 10).mean().round(3), "| contracts share >=3:", (d.ct[d.gn >= 3].sum() / d.ct.sum()).round(3)); print("biggest groups:"); print(s.nlargest(8, "n").to_string())
d["box"] = (d.lat // 5 * 5).astype(int).astype(str) + "/" + (d.lon // 5 * 5).astype(int).astype(str); b = d.groupby("box").agg(n=("ct", "size"), ct=("ct", "sum"), in_ge3=("gn", lambda x: (x >= 3).mean())).sort_values("ct", ascending=False); b["share"] = b.ct / b.ct.sum(); print(b.head(12).round(3).to_string())
t = load_tape(); t["gn"] = t.ticker.map(d.set_index("ticker").gn); t["new"] = np.where(t.ts >= pd.Timestamp("2026-12-15", tz="UTC"), "new(>=12-15)", "old"); t = t[t.settled]; R = []
for w, g in t.groupby("new"):
    R.append(row(g, w + " all"))
    for lab, x in (("group>=3", g[g.gn >= 3]), ("group 1-2", g[g.gn < 3])): R.append(row(x, f"{w} {lab}"))
    for lab, x in g.groupby(np.where(g.lon < -115, "West coast/Intermtn", np.where(g.lon < -103, "Rockies/MT", np.where(g.lon < -90, "Plains", "East")))): R.append(row(x, f"{w} {lab}"))
pd.set_option("display.width", 250); r = pd.DataFrame(R); print(r.to_string()); r.to_csv(OUT / "roles_regime_region.csv", index=False)
