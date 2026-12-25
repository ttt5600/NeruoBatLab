"""SIGNAL distribution only, dev window: no forward return is computed here. Used to set thresholds in the prereg."""
import numpy as np, pandas as pd
from perps_kx import OUT
d = pd.read_parquet(OUT / "dev_min.parquet")
print(len(d), d.t.nunique(), d.time.min(), d.time.max())
d = d[(d.bid > 0) & (d.ask > d.bid) & (d.ask < 1e6)].copy()
d["mid"] = (d.bid + d.ask) / 2; d["spr"] = 1e4 * (d.ask - d.bid) / d.mid
d["et"] = d.time.dt.tz_convert("America/New_York")
d["hm"] = d.et.dt.hour * 100 + d.et.dt.minute
for hm in (1555, 1700, 1905, 2030, 2100, 300, 330, 800, 935, 1000):
    x = d[(d.hm == hm) & ~d.t.str.contains("KXUS")]
    print(hm, "n", len(x), "med spr", round(x.spr.median(), 2), "p75", round(x.spr.quantile(.75), 2))
m = d.pivot_table(index="time", columns="t", values="mid")
et = m.index.tz_convert("America/New_York")
a = m[(et.hour == 21) & (et.minute == 0)]; b = m[(et.hour == 3) & (et.minute == 0)]
a.index = a.index.tz_convert("America/New_York").date; b.index = (b.index.tz_convert("America/New_York") - pd.Timedelta(days=1)).date
c = sorted(set(a.index) & set(b.index)); mv = 1e4 * np.log(b.loc[c] / a.loc[c])
res = mv.drop(columns=["KXUS500PERP", "KXUSTECH100PERP", "KXUS2000PERP"]).sub(mv["KXUS500PERP"], axis=0)
print("nights", len(c), c[0], c[-1]); s = res.stack()
print("|resid| 21:00->03:00 bps quantiles", s.abs().quantile([.5, .75, .9, .95, .99]).round(1).to_dict())
for X in (50, 75, 100, 150): print(X, "picks/night", (res.abs() >= X).sum(axis=1).describe()[["mean", "min", "50%", "max"]].round(1).to_dict())
for p, q in (("KXSPYPERP", "KXUS500PERP"), ("KXQQQPERP", "KXUSTECH100PERP")):
    r = np.log(m[p] / m[q]).dropna(); dv = 1e4 * (r - r.rolling(1440, min_periods=720).median().shift(1))
    print(p, "twin dev bps |q|", dv.abs().quantile([.5, .9, .99, .999]).round(2).to_dict(), "n", int(dv.notna().sum()), "share>6", round((dv.abs() > 6).mean(), 5))
