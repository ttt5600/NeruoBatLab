"""Fetch NBM core CONUS PoP06 / PoP12 / QPF06 (6-hourly steps) and, to f048, PoP01 / QPF01, by byte range, and keep only the values at given cells.
run with venv_grib:  rcv_nbm.py cells.parquet outdir 2026-10-01 2026-11-18 "0,12"  [maxf=78] [hourly=0]
Output per run: outdir/nbm_YYYYMMDDHH.npz with arrays keyed 'pop06_f012' ... (float32, order = cells.parquet rows) + 'avail' = max S3 Last-Modified epoch."""
import sys, re, json, time, datetime as dt, numpy as np, pandas as pd, requests, eccodes as ec
from email.utils import parsedate_to_datetime
from multiprocessing import Pool
from pathlib import Path
from scipy.spatial import cKDTree
B = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
G = Path.home() / ".claude/quant-sports/data/rain_cover/nbm_grid.npz"
def xyz(lat, lon):
    a, o = np.radians(lat), np.radians(lon); return np.c_[np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]
def cell_idx(cells):
    g = np.load(G); t = cKDTree(xyz(g["lat"].astype(float), g["lon"].astype(float)))
    lat = 55 - (cells.row.values + 0.5) / 100; lon = -130 + (cells.col.values + 0.5) / 100
    d, i = t.query(xyz(lat, lon)); assert d.max() * 6371 < 2.6, d.max() * 6371
    return i
def getr(u, **k):
    for i in range(5):
        try:
            r = requests.get(u, timeout=60, **k)
            if r.status_code in (200, 206): return r
            if r.status_code in (403, 404): return None
        except requests.RequestException: pass
        time.sleep(1 + i)
    return None
def decode(h):
    """NBM scans alternate rows in opposite directions (scanningMode 80) but eccodes' latitudes/longitudes do not: flip odd rows, then prove it."""
    v = ec.codes_get_values(h).reshape(ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni"))
    if ec.codes_get(h, "alternativeRowScanning"):
        v = v.copy(); v[1::2] = v[1::2, ::-1]
    a, b = v[400:1200:2].ravel(), v[401:1201:2].ravel()
    if a.std() > 0 and np.corrcoef(a, b)[0, 1] < .9: raise ValueError(f"row scanning wrong: row-to-row r = {np.corrcoef(a, b)[0, 1]:.3f}")
    return v.ravel()
def job(a):
    run, f, hourly = a; base = f"{B}/blend.{run:%Y%m%d}/{run:%H}/core/blend.t{run:%H}z.core.f{f:03d}.co.grib2"
    r = getr(base + ".idx")
    if r is None: return a, None, None
    ls = [l.split(":") for l in r.text.strip().splitlines()]; off = [int(l[1]) for l in ls] + [None]
    want = {f"{f-6}-{f} hour acc fcst|prob >0.254": "pop06", f"{f-12}-{f} hour acc fcst|prob >0.254": "pop12", f"{f-6}-{f} hour acc fcst|": "qpf06"}
    if hourly: want.update({f"{f-1}-{f} hour acc fcst|prob >0.254": "pop01", f"{f-1}-{f} hour acc fcst|": "qpf01"})
    out = {}; av = 0
    for i, l in enumerate(ls):
        if l[3] != "APCP": continue
        st = l[5].replace("0-1 day acc fcst", "0-24 hour acc fcst")
        k = want.get(st + "|" + (l[6] if len(l) > 6 else ""))
        if not k: continue
        rr = getr(base, headers={"Range": f"bytes={off[i]}-{'' if off[i+1] is None else off[i+1]-1}"})
        if rr is None: continue
        h = ec.codes_new_from_message(rr.content); v = decode(h); ec.codes_release(h)
        out[f"{k}_f{f:03d}"] = v[IDX].astype("float32"); av = max(av, parsedate_to_datetime(rr.headers["Last-Modified"]).timestamp())
    return a, out, av
IDX = None
def init(i):
    global IDX; IDX = i
if __name__ == "__main__":
    cells = pd.read_parquet(sys.argv[1]); od = Path(sys.argv[2]); od.mkdir(parents=True, exist_ok=True)
    a, b = (dt.date.fromisoformat(x) for x in sys.argv[3:5]); hh = [int(x) for x in sys.argv[5].split(",")]
    mx = int(sys.argv[6]) if len(sys.argv) > 6 else 78; hourly = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    idx = cell_idx(cells); t0 = time.time()
    runs = [dt.datetime(d.year, d.month, d.day, h) for d in (a + dt.timedelta(i) for i in range((b - a).days + 1)) for h in hh]
    runs = [r for r in runs if not (od / f"nbm_{r:%Y%m%d%H}.npz").exists() and r < dt.datetime.utcnow() - dt.timedelta(hours=2)]
    with Pool(6, init, (idx,)) as p:
        for r in runs:
            fs = list(range(1, 49)) if hourly else []
            fs = sorted(set(fs) | set(range(6, mx + 1, 6)))
            D = {}; av = 0; miss = 0
            for x, o, v in p.imap_unordered(job, [(r, f, hourly) for f in fs]):
                if o is None: miss += 1; continue
                D.update(o); av = max(av, v)
            np.savez_compressed(od / f"nbm_{r:%Y%m%d%H}.npz", avail=av, **D)
            print(r, len(D), "miss", miss, "avail lag h", round((av - r.replace(tzinfo=dt.timezone.utc).timestamp()) / 3600, 2), round(time.time() - t0), flush=True)
