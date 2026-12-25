"""Which hours / field / cell / rounding does Kalshi's temperature settlement use? Recompute every settled DEMO event from the HRRR archive under each reading.
needs truth/*.npz (f00 with 3x3 patches at the demo points). usage: cvt_demo_check.py"""
import sys, re, datetime as dt, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cvt_grib import *
D = Path.home() / ".claude/quant-sports/data/cover_temp"; O = Path(__file__).parents[1] / "results/cover_temp"
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
def parse(t):
    m = re.match(r"KXRFQ(HIGH|LOW)-(\d+)([NS])(\d+)([EW])-(\d\d)([A-Z]{3})(\d\d)(\d\d)Z-(\d+)H", t)
    return m[1], int(m[2]) / 1000 * (1 if m[3] == "N" else -1), int(m[4]) / 1000 * (1 if m[5] == "E" else -1), dt.datetime(2000 + int(m[6]), MON[m[7]], int(m[8]), int(m[9])), int(m[10])
if __name__ == "__main__":
    P = pd.read_parquet(D / "points.parquet"); q = P[P.kind == "D"].reset_index(drop=True); key = {(round(a, 3), round(b, 3)): i for i, (a, b) in enumerate(zip(q.lat, q.lon))}
    fj, fi = HRRR.ij(q.lat.values, q.lon.values); dj, di = fj - q.hj.values, fi - q.hi.values
    V = {}
    for f in sorted((D / "truth").glob("tr_2026*.npz")):
        z = np.load(f); d = dt.datetime.strptime(f.stem[3:], "%Y%m%d")
        for h in range(24): V[d + dt.timedelta(hours=h)] = z["patch"][h]
    d = pd.read_parquet(D / "demo_markets.parquet"); e = d[d.status == "finalized"].groupby("event_ticker").agg(v=("expiration_value", "first"), settle=("settlement_ts", "first")).reset_index()
    rows = []
    W = {"start..end-1": (0, 0), "start+1..end": (1, 1), "start..end": (0, 1)}
    for t, v, s in zip(e.event_ticker, e.v, e.settle):
        var, la, lo, S0, n = parse(t); i = key[(round(la, 3), round(lo, 3))]; r = dict(event=t, var=var, n=n, start=S0, z=int(re.match(r"-?\d+", v)[0]), pt=i)
        for w, (a, b) in W.items():
            hs = [S0 + dt.timedelta(hours=k) for k in range(a, n + b)]; X = np.stack([V[h] if h in V else np.full_like(next(iter(V.values())), np.nan) for h in hs])[:, i]
            aj, ai = dj[i], di[i]; j0, i0 = int(aj >= 0), int(ai >= 0); wj, wi = aj % 1, ai % 1
            near = X[:, 1, 1]; bil = (X[:, j0, i0] * (1 - wj) * (1 - wi) + X[:, j0 + 1, i0] * wj * (1 - wi) + X[:, j0, i0 + 1] * (1 - wj) * wi + X[:, j0 + 1, i0 + 1] * wj * wi)
            for c, x in (("nearest", near), ("bilinear", bil)): r[f"{w}|{c}"] = x.max() if var == "HIGH" else x.min()
        rows.append(r)
    R = pd.DataFrame(rows); R.to_parquet(D / "demo_check.parquet"); cols = [c for c in R if "|" in c]; ok = R[cols].notna().all(axis=1); print("events", len(R), "with all hours", ok.sum()); R = R[ok]
    out = []
    for c in cols:
        x = R[c]; z = np.floor(x + .5); out.append(dict(reading=c, n=len(R), match=(z == R.z).mean(), match_2h=(z == R.z)[R.n == 2].mean(), match_24h=(z == R.z)[R.n == 24].mean(), within1=(abs(z - R.z) <= 1).mean(), mean_diff=(R.z - x).mean(), sd=(R.z - x).std(), maxabs=abs(R.z - x).max()))
    out = pd.DataFrame(out).round(4); print(out.to_string()); O.mkdir(exist_ok=True, parents=True); out.to_csv(O / "demo_readings.csv", index=False)
    b = out.sort_values("match").reading.iloc[-1]; m = R[np.floor(R[b] + .5) != R.z]; print("best", b, "| mismatches", len(m)); print(m[["event", "z"] + cols].head(25).round(2).to_string())
