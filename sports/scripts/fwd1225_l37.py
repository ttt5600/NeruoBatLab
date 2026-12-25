"""forward_review_1225: L37 rule (nba_midgame_scan.py docstring, Scoring): descriptive until n >= 100, then one-sided test of mean P&L > 0 (game level; one entry per game)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path.home() / ".claude/quant-kalshi/data"
import sys; sys.path.insert(0, str(D.parent / "scripts")); sys.path.insert(0, str(D.parent))
import nba_midgame_scan as M
e = pd.DataFrame(M.jl(M.ENTRIES)); r = {x["eid"]: x for x in M.jl(M.RESULTS)}
print("entries", len(e), "dup games", e.eid.duplicated().sum(), "last", e.ts.max())
e["win"] = [r[k]["winner"] == t if k in r else None for k, t in zip(e.eid, e.team)]
e = e[e.win.notna()].sort_values("ts"); e["pnl"] = e.win.astype(float) - e.ask - e.fee; e["cost"] = e.ask + e.fee
e["day"] = (pd.to_datetime(e.ts, utc=True).dt.tz_convert("America/New_York") - pd.Timedelta(hours=6)).dt.date
rng = np.random.default_rng(0)
for nm, x in (("all", e), ("first 100", e.head(100)), ("after 100", e.iloc[100:]), ("trailer", e[e.side.isin(["trailer", "tr"])]), ("leader", e[~e.side.isin(["trailer", "tr"])])):
    g = x.groupby("day")[["pnl", "cost"]].sum().to_numpy(); i = rng.integers(0, len(g), (10000, len(g)))
    roi = g[i, 0].sum(1) / g[i, 1].sum(1)
    print(f"{nm}: n {len(x)} days {len(g)} mean P&L {x.pnl.mean():+.4f} ROI {x.pnl.sum()/x.cost.sum():+.2%} day-CI [{np.quantile(roi,.025):+.2%},{np.quantile(roi,.975):+.2%}] one-sided p {(roi<=0).mean():.3f} | win {x.win.mean():.3f} model {x.p_model.mean():.3f}")
