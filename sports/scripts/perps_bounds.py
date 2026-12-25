"""Best-case (zero trading cost) return on TOTAL capital of delta-neutral funding carry on Kalshi perps: half the capital in the hedge asset
(earning nothing), half as cash collateral of a 1x perp leg. Interest = 5.88% on the perp half (7% on pos/1.5 + 3.65% on the rest).
oracle = perfect foresight of the SIGN of every print, still zero cost. Hurdle = SPY 10%/yr. Also the share of prints whose period-average
premium exceeds the Kalshi round-trip taker fee (idea B)."""
import json, glob
import pandas as pd, numpy as np
from perps_kx import OUT
f = pd.read_parquet(OUT / "funding.parquet"); mk = json.load(open(sorted(glob.glob(str(OUT / "markets_*.json")))[-1]))["markets"]
cls = {m["ticker"]: m.get("asset_class") for m in mk}; fee = {"Crypto": 12, "Metals": .72, "Indices": .72, "Energy": 2.4, "FX": 1.68, "Equities": 0}
rows = []
for t, g in f.groupby("market_ticker"):
    g = g.sort_values("funding_time"); d = (g.funding_time.max() - g.funding_time.min()) / pd.Timedelta(days=1)
    if d < 45: continue
    a = 365 / d * 100; r = g.funding_rate
    last = g[g.funding_time >= g.funding_time.max() - pd.Timedelta(days=60)]; d2 = min(60, d)
    rows.append(dict(t=t, cls=cls[t], days=d, always=(abs(r.sum()) * a + 5.88) / 2, last60=(np.sign(r.sum()) * last.funding_rate.sum() * 365 / d2 * 100 + 5.88) / 2, oracle=(r.abs().sum() * a + 5.88) / 2,
                     share_gt_fee=float((1e4 * r.abs() > 2 * fee[cls[t]]).mean()), max_bp=1e4 * r.abs().max()))
x = pd.DataFrame(rows).sort_values("always", ascending=False); x.to_csv(OUT / "bounds.csv", index=False)
print(x.head(16).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print("always-on >= 10%:", x[x.always >= 10].t.tolist(), "| oracle >= 10%:", x[x.oracle >= 10].t.tolist())
c = x[x.cls == "Crypto"]; print(c[["t", "share_gt_fee", "max_bp"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
