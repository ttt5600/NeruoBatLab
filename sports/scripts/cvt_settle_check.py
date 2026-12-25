"""Launch-day check: do settled temperature covers equal plain HRRR f00, or f00 plus the elevation shift seen on demo?
  cvt_settle_check.py settled.csv [--max 200]     csv columns: ticker, expiration_value (e.g. 47°F), one row per settled market (repeats of an event are dropped)
Recomputes max / min of f00 at the nearest cell over hours start..end-1, prints match rates with and without the shift, and the allowed interval of a fixed shift per point."""
import sys, argparse, datetime as dt, numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cvt_grib import *; import cvt_forecast as C
def hour(a):
    h, j, i = a; m = messages(hrrr_url(h, 0), {"t": T2}); return h, None if not m else K2F(decode(m["t"][0]))[j, i]
if __name__ == "__main__":
    A = argparse.ArgumentParser(); A.add_argument("csv"); A.add_argument("--max", type=int, default=200); a = A.parse_args()
    d = pd.read_csv(a.csv); d["event"] = d.ticker.str.rsplit("-", n=1).str[0]; d = d.drop_duplicates("event").tail(a.max); Q = [C.parse(t) for t in d.ticker]; z = d.expiration_value.astype(str).str.extract(r"(-?\d+)")[0].astype(float).values
    pts = sorted({(q["lat"], q["lon"]) for q in Q}); la, lo = np.array(pts).T; j, i = cells(HRRR, la, lo); col = {p: k for k, p in enumerate(pts)}
    H = sorted({q["start"] + dt.timedelta(hours=k) for q in Q for k in range(q["hours"])}); print(len(Q), "events", len(pts), "points", len(H), "hours to read")
    with Pool(8) as p: V = dict(p.imap_unordered(hour, [(h, j, i) for h in H]))
    x = np.array([(max if q["var"] == "high" else min)([np.nan if V[q["start"] + dt.timedelta(hours=k)] is None else V[q["start"] + dt.timedelta(hours=k)][col[q["lat"], q["lon"]]] for k in range(q["hours"])]) for q in Q])
    HG, _ = C.static(); g = np.array([C.ground(*p) for p in pts]); pi = np.array([col[q["lat"], q["lon"]] for q in Q]); c = (C.SLOPE * (HG[j, i] - g))[pi]; ok = ~np.isnan(x) & ~np.isnan(c); print("usable", ok.sum())
    for nm, y in (("plain f00", x), ("f00 + elevation shift", x + c)): print(f"{nm:24s} exact {np.mean(np.floor(y + .5)[ok] == z[ok]):.3f}  within 1 F {np.mean(np.abs(np.floor(y + .5) - z)[ok] <= 1):.3f}  mean miss {np.mean((z - y)[ok]):+.2f}")
    t = ok & (np.floor(x + .5) != np.floor(x + c + .5)); print("events where the two rules differ:", t.sum(), "| plain right", int((np.floor(x + .5) == z)[t].sum()), "| shift right", int((np.floor(x + c + .5) == z)[t].sum()))
    T = pd.DataFrame(dict(pt=pi, lo=z - .5 - x, hi=z + .5 - x, shift=c))[ok].groupby("pt").agg(n=("lo", "size"), lo=("lo", "max"), hi=("hi", "min"), formula_shift=("shift", "first")); T["one_constant_fits"] = T.lo < T.hi; T["lat"], T["lon"] = la[T.index], lo[T.index]
    print("points where one constant fits every event:", T.one_constant_fits.sum(), "/", len(T)); print(T.sort_values("formula_shift").round(2).to_string())
