"""KXHDDCVG one-off: error distribution of 7-day HDD-sum forecasts at KCVG (Open-Meteo previous-runs vs ACIS actual), then
P(Oct 1 - Dec 31 total < strike). Method fixed on 2026-12-25 before the first run: equal-weight mean of ECMWF, GFS, GEM, ICON;
lead days 1..7 (conservative, today is really lead 0..6); windows Nov 15 - Feb 15 of 2024-25 and 2025-26 plus Oct 15 - Dec 24 2026;
P = share of error-shifted forecasts below the strike; non-overlapping weeks for the interval."""
import datetime as dt
import json
import urllib.request

import numpy as np
import pandas as pd

UA = {"User-Agent": "quant-sports-research/1.0 (read-only)"}
MOD = ["ecmwf_ifs025", "gfs_seamless", "gem_seamless", "icon_seamless"]
LAT, LON = 39.0444, -84.6724
BASE = 1132  # TWC sum Oct 1 - Dec 24 (raw twc_primary_1001_1224.json)
OUT = "/Users/jonathanwang/Desktop/vocalizations_lab/.claude/worktrees/quant-trader/sports/results/new_series_nowcast/"


def g(u, data=None):
    r = urllib.request.Request(u, data=data, headers={**UA, "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=120).read())


def hdd(mx, mn):
    return np.maximum(0, 65 - np.floor((mx + mn) / 2 + .5))


body = {"sid": "KCVG", "sdate": "2024-10-01", "edate": "2026-12-24", "elems": [{"name": "maxt"}, {"name": "mint"}, {"name": "hdd"}]}
act = g("https://data.rcc-acis.org/StnData", json.dumps(body).encode())["data"]
A = pd.DataFrame(act, columns=["d", "mx", "mn", "hdd"]).set_index("d").apply(pd.to_numeric, errors="coerce")
s = A.loc["2026-10-01":"2026-12-24", "hdd"]
print("ACIS Oct 1 - Dec 24 2026 HDD", s.sum(), "missing", s.isna().sum(), list(s.index[s.isna()]))

F = {}
HV = ",".join("temperature_2m_previous_day%d" % k for k in range(1, 8))
for a, b in (("2024-11-14", "2025-02-22"), ("2025-11-14", "2026-02-22"), ("2026-10-14", "2026-12-24")):
    d = g("https://previous-runs-api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s&hourly=%s&models=%s&temperature_unit=fahrenheit"
          "&timezone=America%%2FNew_York&start_date=%s&end_date=%s" % (LAT, LON, HV, ",".join(MOD), a, b))["hourly"]
    t = pd.Series(d["time"]).str[:10].values
    for m in MOD:
        for k in range(1, 8):
            v = d.get("temperature_2m_previous_day%d_%s" % (k, m))
            if v is None:
                continue
            q = pd.to_numeric(pd.Series(v), errors="coerce").groupby(t)
            h = hdd(q.max(), q.min())[q.count() >= 20]
            for day, z in h.items():
                F[(m, k, day)] = z

rows = []
for d0 in pd.date_range("2024-11-15", "2026-12-24"):
    ds = [(d0 + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(7)]
    if any(x not in A.index or np.isnan(A.hdd[x]) for x in ds):
        continue
    fs = []
    for m in MOD:
        z = [F.get((m, k + 1, x)) for k, x in enumerate(ds)]
        if all(v is not None for v in z):
            fs.append(sum(z))
    if len(fs) >= 3:
        rows.append((ds[0], float(np.mean(fs)), float(A.hdd[ds].sum()), len(fs)))
E = pd.DataFrame(rows, columns=["d0", "fc", "act", "nm"])
E["err"] = E.act - E.fc
print("windows", len(E), "err mean", round(E.err.mean(), 1), "sd", round(E.err.std(), 1))
print(E.groupby(E.d0.str[:7]).err.agg(["size", "mean", "std"]).round(1).to_string())

d = g("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s&hourly=temperature_2m&models=%s&temperature_unit=fahrenheit"
      "&timezone=America%%2FNew_York&start_date=2026-12-25&end_date=2026-12-31" % (LAT, LON, ",".join(MOD)))["hourly"]
t = pd.Series(d["time"]).str[:10].values
now = {}
for m in MOD:
    q = pd.to_numeric(pd.Series(d.get("temperature_2m_" + m)), errors="coerce").groupby(t)
    h = hdd(q.max(), q.min())[q.count() >= 20]
    now[m] = (len(h), float(h.sum()))
fc = np.mean([v for n, v in now.values() if n == 7])
print(dt.datetime.now(dt.timezone.utc).isoformat()[:16], "now", now, "mean of full models", round(fc, 1), "-> total", round(BASE + fc, 1))
wk = E.iloc[::7]
r = np.random.default_rng(0).choice(wk.err.to_numpy(), (5000, len(wk)))
for K in (1300, 1350, 1400):
    q = np.quantile((BASE + fc + r < K).mean(1), [.025, .975])
    print(K, "P(below)", round((BASE + fc + E.err < K).mean(), 3), "weekly-block CI", q.round(3), "n weeks", len(wk))
E.to_csv(OUT + "hddcvg_errors.csv", index=False)
