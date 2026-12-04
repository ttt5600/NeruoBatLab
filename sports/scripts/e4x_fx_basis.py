"""e4_expand T2i(b): settlement BASIS between ForecastEx RTMA daily highs and Kalshi CLI daily highs, same city-day.
Read-only. FX values: ForecastEx public Resolution Display files (results/e4_expand/fx_rtma/, S3 bucket
forecastex-public-data/supplemental_data/weather). Kalshi values: public /markets?event_ticker=... expiration_value.

Run from sports/: ../.venv_quant/bin/python scripts/e4x_fx_basis.py -> results/e4_expand/fx_basis.{csv,json}
Why: the brief assumed both venues now settle on "the same NWS data". They do not (FX = max of hourly RTMA analyses at a
FX-designated 2.5 km grid point, local midnight-midnight with DST; Kalshi = station CLI max incl. intra-hour obs, LST).
A same-instant price gap is only an arbitrage if the two settlement values cannot straddle the strikes; this measures how
far apart they land.
"""
import glob
import json
import re
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from sports.http import fetch  # noqa: E402

API = "https://api.elections.kalshi.com/trade-api/v2"
MAP = {"atlanta": "KXHIGHTATL", "austin": "KXHIGHAUS", "boston": "KXHIGHTBOS", "chicago": "KXHIGHCHI", "dallas": "KXHIGHTDAL",
       "denver": "KXHIGHDEN", "houston": "KXHIGHTHOU", "las_vegas": "KXHIGHTLV", "los_angeles": "KXHIGHLAX", "miami": "KXHIGHMIA",
       "minneapolis": "KXHIGHTMIN", "new_york_city": "KXHIGHNY", "oklahoma_city": "KXHIGHTOKC", "philadelphia": "KXHIGHPHIL",
       "phoenix": "KXHIGHTPHX", "san_antonio": "KXHIGHTSATX", "san_francisco": "KXHIGHTSFO", "seattle": "KXHIGHTSEA",
       "washington_dc": "KXHIGHTDC"}
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
rows = []
for f in sorted(glob.glob("results/e4_expand/fx_rtma/fex_daily_temperatures_*.csv")):
    m = re.search(r"temperatures_(.+)_(\d{8})\.csv", f)
    city, ds = m.group(1), m.group(2)
    if city not in MAP:
        continue
    hi = lo = None
    for line in open(f):
        if line.startswith("Daily high temperature"):
            hi = float(line.split(",")[1]); hi_at = line.split(",")[2]
        if line.startswith("Daily low temperature"):
            lo = float(line.split(",")[1])
    d = date(int(ds[:4]), int(ds[4:6]), int(ds[6:]))
    ev = f"{MAP[city]}-{d:%y}{MON[d.month - 1]}{d:%d}"
    mk = fetch(f"{API}/markets", {"event_ticker": ev}, cache=True).get("markets", [])
    ev_vals = {mm.get("expiration_value") for mm in mk if mm.get("result") in ("yes", "no")}
    kv = float(next(iter(ev_vals))) if len(ev_vals) == 1 and None not in ev_vals else None
    rows.append({"city": city, "series": MAP[city], "date": d.isoformat(), "fx_rtma_high": hi, "fx_high_at": hi_at,
                 "kalshi_cli_high": kv, "n_kalshi_mkts": len(mk)})
b = pd.DataFrame(rows)
b["basis"] = b.fx_rtma_high - b.kalshi_cli_high
b.to_csv("results/e4_expand/fx_basis.csv", index=False)
v = b.dropna(subset=["basis"])
out = {"city_days": int(len(v)), "cities": int(v.city.nunique()), "dates": [v.date.min(), v.date.max()],
       "mean": round(float(v.basis.mean()), 3), "median": float(v.basis.median()), "sd": round(float(v.basis.std()), 3),
       "quantiles": v.basis.quantile([.01, .05, .25, .5, .75, .95, .99]).round(2).to_dict(),
       "counts": v.basis.value_counts().sort_index().to_dict(),
       "share_abs_le1": round(float((v.basis.abs() <= 1).mean()), 3), "share_abs_ge3": round(float((v.basis.abs() >= 3).mean()), 3),
       "by_city_mean": v.groupby("city").basis.mean().round(2).to_dict()}
json.dump(out, open("results/e4_expand/fx_basis.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
