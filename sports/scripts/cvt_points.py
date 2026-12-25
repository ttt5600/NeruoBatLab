"""cover_temp points: 450 spread-out real rain-cover request points (one per random 1-degree box), the demo temperature points, and NWS climate-report (CLI) stations.
  cvt_points.py cli     -> daily CLI high/low for all stations (IEM geojson, 1 request a day) -> cli.parquet
  cvt_points.py points  -> points.parquet (id, kind, lat, lon, HRRR j/i, NBM j/i, HRRR terrain height, relief, land flag, region, split) """
import sys, time, json, datetime as dt, numpy as np, pandas as pd, requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cvt_grib import *
D = Path.home() / ".claude/quant-sports/data/cover_temp"
PER = [(dt.date(2025, 10, 12), dt.date(2026, 4, 20)), (dt.date(2026, 10, 12), dt.date(2026, 12, 24))]
def region(lat, lon):
    """coarse US climate regions by box"""
    r = np.select([lon < -117.5 + (lat < 36) * 1.0, (lon < -109) & (lat < 37.5), lon < -103.5, (lon < -90) & (lat >= 37), (lon < -90), (lat >= 40.5) | ((lat >= 38.5) & (lon > -78)), True],
                  ["Pacific", "Southwest", "Rockies", "N Plains/Midwest", "S Plains", "Great Lakes/Northeast", "Southeast"], ""); return r
if __name__ == "__main__" and sys.argv[1] == "cli":
    out = []; s = requests.Session()
    for a, b in PER:
        for k in range((b - a).days + 1):
            d = a + dt.timedelta(k); 
            for t in range(5):
                try: r = s.get(f"https://mesonet.agron.iastate.edu/geojson/cli.py?dt={d}", timeout=60); r.raise_for_status(); break
                except requests.RequestException: time.sleep(3 * (t + 1))
            for f in r.json()["features"]:
                p = f["properties"]; out.append(dict(date=str(d), station=p["station"], state=p["state"], name=p["name"], lat=p["lat"], lon=p["lon"], high=p["high"], low=p["low"], high_time=str(p["high_time"]), low_time=str(p["low_time"])))
            time.sleep(.5)
        print(b, len(out), flush=True)
    c = pd.DataFrame(out); c["high"] = pd.to_numeric(c.high, errors="coerce"); c["low"] = pd.to_numeric(c.low, errors="coerce"); c.to_parquet(D / "cli.parquet"); print(len(c), c.station.nunique(), c.date.nunique())
if __name__ == "__main__" and sys.argv[1] == "points":
    rng = np.random.default_rng(20261225); P = []
    a = np.load(D / "rain_points.npy"); a[:, 1] *= -1; box = np.floor(a).astype(int); u, inv = np.unique(box, axis=0, return_inverse=True); inv = inv.ravel()
    order = np.argsort(inv, kind="stable"); st = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1, len(a)]
    for b in rng.choice(len(u), 450, replace=False): P.append(("U", f"U{b:04d}", *a[order[rng.integers(st[b], st[b + 1])]]))
    d = pd.read_parquet(D / "demo_markets.parquet").ticker.str.extract(r"-(\d+)N(\d+)W-").astype(float).drop_duplicates().values / 1000
    for la, lo in d: P.append(("D", f"D{la:.3f}_{lo:.3f}", la, -lo))
    c = pd.read_parquet(D / "cli.parquet"); c = c[(c.lon > -125) & (c.lat > 24.4) & (c.lat < 49.5) & c.high.notna()]
    g = c.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"), n=("date", "nunique")); g = g[g.n >= 200]
    for s_, r in g.iterrows(): P.append(("S", s_, r.lat, r.lon))
    p = pd.DataFrame(P, columns=["kind", "id", "lat", "lon"]); p["hj"], p["hi"] = cells(HRRR, p.lat, p.lon); p["nj"], p["ni"] = cells(NBM, p.lat, p.lon)
    m = messages(hrrr_url(dt.datetime(2026, 12, 20, 12), 0), dict(h=r":HGT:surface:", l=r":LAND:surface:")); H, Ld = decode(m["h"][0]), decode(m["l"][0])
    p["hgt"] = H[p.hj, p.hi]; p["land"] = Ld[p.hj, p.hi]; p["relief"] = [H[j - 3:j + 4, i - 3:i + 4].std() for j, i in zip(p.hj, p.hi)]   # SD of terrain height in ~21 km box, metres
    p["coast"] = [Ld[j - 3:j + 4, i - 3:i + 4].mean() for j, i in zip(p.hj, p.hi)]
    p["region"] = region(p.lat.values, p.lon.values); p["hold"] = False
    uu = np.flatnonzero(p.kind == "U"); p.loc[rng.choice(uu, 150, replace=False), "hold"] = True          # locations never used in any fit
    np.savez_compressed(D / "hrrr_static.npz", hgt=H, land=Ld.astype("int8")); p.to_parquet(D / "points.parquet")
    print(p.groupby("kind").size(), p.land.value_counts()); print(p[p.kind == "U"].groupby("region").agg(n=("id", "size"), hold=("hold", "sum"), relief=("relief", "median")))
