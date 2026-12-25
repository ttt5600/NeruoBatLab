"""Fetch 2 m temperature at the cover_temp points (values only; GRIB bytes are never written to disk).
  cvt_fetch.py truth 2026-11-10 2026-12-25     -> truth/tr_YYYYMMDD.npz : T[24, npts] F (HRRR f00), patch[24, ndemo, 3, 3], avail[24]
  cvt_fetch.py runs  a b step ncyc             -> runs/run_YYYYMMDDHH.npz : H[49, npts], N[85, npts] (NaN where no step), SD[85, npts], avH[49], avN[85]"""
import sys, time, datetime as dt, numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cvt_grib import *
D = Path.home() / ".claude/quant-sports/data/cover_temp"
NF = list(range(1, 37)) + list(range(39, 85, 3)); SF = list(range(6, 85, 6)); HF = list(range(1, 49))
P = pd.read_parquet(D / "points.parquet") if (D / "points.parquet").exists() else None
def job(a):
    kind, run, f = a
    try:
        if kind == "H":
            m = messages(hrrr_url(run, f), {"t": T2})
            if not m: return a, None
            v = K2F(decode(m["t"][0])); q = P[P.kind == "D"]; pt = None
            if f == 0: pt = np.stack([v[j - 1:j + 2, i - 1:i + 2] for j, i in zip(q.hj, q.hi)]).astype("float32")
            return a, (v[P.hj.values, P.hi.values].astype("float32"), pt, m["t"][1])
        pats = {"t": r":TMP:2 m above ground:\d+ hour fcst:$"}
        if f in SF: pats["s"] = r":TMP:2 m above ground:\d+ hour fcst:ens std dev"
        m = messages(nbm_url(run, f), pats)
        if not m or "t" not in m: return a, None
        t = K2F(decode(m["t"][0]))[P.nj.values, P.ni.values].astype("float32")
        s = (decode(m["s"][0])[P.nj.values, P.ni.values] * 1.8).astype("float32") if "s" in m else None
        return a, (t, s, max(x[1] for x in m.values()))
    except Exception as e: return a, repr(e)
if __name__ == "__main__":
    mode, a, b = sys.argv[1], *(dt.date.fromisoformat(x) for x in sys.argv[2:4]); t0 = time.time(); n = len(P); nd = (P.kind == "D").sum()
    days = [a + dt.timedelta(k) for k in range((b - a).days + 1)]
    with Pool(12) as pool:
        if mode == "truth":
            (D / "truth").mkdir(exist_ok=True)
            for d in days:
                o = D / "truth" / f"tr_{d:%Y%m%d}.npz"
                if o.exists(): continue
                T = np.full((24, n), np.nan, "float32"); Q = np.full((24, nd, 3, 3), np.nan, "float32"); av = np.full(24, np.nan); bad = []
                for x, r in pool.imap_unordered(job, [("H", dt.datetime(d.year, d.month, d.day, h), 0) for h in range(24)]):
                    if r is None or isinstance(r, str): bad.append((x[1].hour, r)); continue
                    T[x[1].hour], Q[x[1].hour], av[x[1].hour] = r
                np.savez_compressed(o, T=T, patch=Q, avail=av); print(d, "bad", bad, round(time.time() - t0), flush=True)
        else:
            step, ncyc = int(sys.argv[4]), int(sys.argv[5]); (D / "runs").mkdir(exist_ok=True); C = [0, 6, 12, 18]
            for k, d in enumerate(days[::step]):
                for c in ([C[k % 4]] if ncyc == 1 else [C[k % 2], C[k % 2 + 2]]):
                    R = dt.datetime(d.year, d.month, d.day, c); o = D / "runs" / f"run_{R:%Y%m%d%H}.npz"
                    if o.exists(): continue
                    H = np.full((49, n), np.nan, "float32"); N = np.full((85, n), np.nan, "float32"); SD = N.copy(); aH = np.full(49, np.nan); aN = np.full(85, np.nan); bad = []
                    for x, r in pool.imap_unordered(job, [("H", R, f) for f in HF] + [("N", R, f) for f in NF]):
                        if r is None or isinstance(r, str): bad.append((x[0], x[2], r)); continue
                        if x[0] == "H": H[x[2]], _, aH[x[2]] = r
                        else:
                            N[x[2]] = r[0]; aN[x[2]] = r[2]
                            if r[1] is not None: SD[x[2]] = r[1]
                    np.savez_compressed(o, H=H, N=N, SD=SD, avH=aH, avN=aN); e = R.replace(tzinfo=UTC).timestamp()
                    print(R, "bad", bad[:4], len(bad), "lag h HRRR", round((np.nanmax(aH) - e) / 3600, 2), "NBM", round((np.nanmax(aN) - e) / 3600, 2), round(time.time() - t0), flush=True)
