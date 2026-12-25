"""Frozen probability for Kalshi temperature covers (KXRFQHIGH / KXRFQLOW). Read-only NOAA + USGS fetches, no Kalshi call. Parameters: results/cover_temp/cvt_params.json.
PY=~/.claude/quant-sports/data/rain_cover/venv_grib/bin/python
  $PY cvt_forecast.py KXRFQHIGH-40785N73965W-26DEC2705Z-24H-G44 [--request 2026-12-25T18:00Z]
  $PY cvt_forecast.py --lat 40.785 --lon -73.965 --start 2026-12-27T05:00Z --hours 24 --var high --type greater --floor 44
  $PY cvt_forecast.py --file tape.csv --out scored.csv        # csv with columns ticker,request (one download per forecast run, any number of markets)
--request defaults to now. A run is used only if every file it needs was uploaded (S3 Last-Modified) before the request. --no-elev drops the elevation shift
(seen in demo settlements since 2026-12-06, not in the docs: check it against the first settled production markets)."""
import sys, re, json, argparse, hashlib, datetime as dt, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cvt_grib import *; import cvt_model as M
D = Path.home() / ".claude/quant-sports/data/cover_temp"; PF = Path(__file__).parents[1] / "results/cover_temp/cvt_params.json"
SLOPE, SLOPE_ERR = 0.0117, 0.41                       # F per metre of (HRRR height - ground height); SD of the shift as a share of the shift (demo settlements, notes section 3)
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
def parse(t):
    m = re.fullmatch(r"KXRFQ(HIGH|LOW)-(\d+)([NS])(\d+)([EW])-(\d\d)([A-Z]{3})(\d\d)(\d\d)Z-(\d+)H-([GLB])(M?\d+)(?:_(M?\d+))?", t.strip()); assert m, f"not a temperature cover ticker: {t}"
    v = lambda s: None if s is None else (-int(s[1:]) if s[0] == "M" else int(s)); a, b = v(m[12]), v(m[13])
    return dict(ticker=t.strip(), var=m[1].lower(), lat=int(m[2]) / 1000 * (1 if m[3] == "N" else -1), lon=int(m[4]) / 1000 * (1 if m[5] == "E" else -1), start=dt.datetime(2000 + int(m[6]), MON[m[7]], int(m[8]), int(m[9])),
                hours=int(m[10]), type={"G": "greater", "L": "less", "B": "between"}[m[11]], floor=a if m[11] in "GB" else None, cap=a if m[11] == "L" else b)
def ts(s): return pd.Timestamp(s).tz_convert("UTC").tz_localize(None).to_pydatetime() if pd.Timestamp(s).tzinfo else pd.Timestamp(s).to_pydatetime()
def epoch(d): return d.replace(tzinfo=UTC).timestamp()
_OK = {}
def uploaded(R):
    """latest S3 Last-Modified over the files this tool reads for run R, or None if a file is missing"""
    if R not in _OK:
        def one(u):
            r = ses().head(u, timeout=30); return parsedate_to_datetime(r.headers["Last-Modified"]).timestamp() if r.status_code == 200 else None
        with ThreadPoolExecutor(12) as ex: v = list(ex.map(one, [hrrr_url(R, f) for f in range(1, 49)] + [nbm_url(R, int(f)) for f in M.NF]))
        _OK[R] = None if any(x is None for x in v) else max(v)
    return _OK[R]
def pick_run(req):
    R = req.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=req.hour % 6)
    for k in range(8):
        r = R - dt.timedelta(hours=6 * k)
        if req - r < dt.timedelta(minutes=80): continue
        u = uploaded(r)
        if u is not None and u <= epoch(req): return r, u
    raise SystemExit("no complete forecast run was uploaded before the request")
def fetch(R, lat, lon):
    """H[49,p] N[85,p] SD[85,p] in F at the points, decoded in worker processes"""
    hj, hi = cells(HRRR, lat, lon); nj, ni = cells(NBM, lat, lon); H = np.full((49, len(lat)), np.nan); N = np.full((85, len(lat)), np.nan); SD = N.copy()
    from multiprocessing import Pool
    with Pool(8) as p:
        for (k, f), a, b in p.imap_unordered(_one, [("H", R, f, hj, hi) for f in range(1, 49)] + [("N", R, int(f), nj, ni) for f in M.NF]):
            if a is None: raise SystemExit(f"could not read {k} f{f} of run {R}")
            if k == "H": H[f] = a
            else:
                N[f] = a
                if b is not None: SD[f] = b
    return tuple(x.astype('float32').astype(float) for x in (H, N, SD))      # 32-bit like the training files
def _one(a):
    k, R, f, j, i = a; p = {"t": T2} if k == "H" else {"t": r":TMP:2 m above ground:\d+ hour fcst:$", **({"s": r":TMP:2 m above ground:\d+ hour fcst:ens std dev"} if f in M.SF else {})}
    m = messages(hrrr_url(R, f) if k == "H" else nbm_url(R, f), p)
    if not m or set(m) != set(p): return (k, f), None, None
    return (k, f), K2F(decode(m["t"][0]))[j, i], decode(m["s"][0])[j, i] * 1.8 if "s" in m else None
EF = D / "elev_cache.json"; _EL = {tuple(map(float, k.split(","))): v for k, v in json.loads(EF.read_text()).items()} if EF.exists() else {}
def ground(lat, lon):
    k = (round(lat, 3), round(lon, 3))
    if not np.isfinite(_EL.get(k, np.nan)):
        for t in range(4):
            try: _EL[k] = float(requests.get("https://epqs.nationalmap.gov/v1/json", params=dict(x=k[1], y=k[0], units="Meters", wkid=4326), timeout=20).json()["value"]); break
            except Exception: time.sleep(1 + t)
        else: _EL[k] = np.nan
    return _EL[k]
def static():
    f = D / "hrrr_static.npz"
    if not f.exists():
        m = messages(hrrr_url(dt.datetime.now(UTC).replace(tzinfo=None, minute=0, second=0, microsecond=0) - dt.timedelta(hours=3), 0), dict(h=r":HGT:surface:", l=r":LAND:surface:"))
        D.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, hgt=decode(m["h"][0]), land=decode(m["l"][0]).astype("int8"))
    z = np.load(f); return z["hgt"], z["land"]
def score(Q, elev=True):
    """Q: list of market dicts with 'request' (naive UTC datetime) -> list of result dicts"""
    J = json.loads(PF.read_text()); sha = hashlib.sha256(PF.read_bytes()).hexdigest()[:12]; assert J["hours"] == [M.HA, M.HB]
    P = {1: J["high"], 0: J["low"]}; HG, LD = static(); out = [None] * len(Q); by = {}
    for i, q in enumerate(Q):
        R, up = pick_run(q["request"]); a = int((q["start"] - R) / dt.timedelta(hours=1)); q.update(run=R, uploaded=up, a=a)
        if a + q["hours"] - 1 + M.HB > M.FMAX: out[i] = dict(ticker=q.get("ticker"), p_yes=None, note=f"window ends {a + q['hours']} h after the run; validated only to {M.FMAX} h"); continue
        if a + M.HA < 1: out[i] = dict(ticker=q.get("ticker"), p_yes=None, note="window starts before the forecast run"); continue
        by.setdefault(R, []).append(i)
    for R, ix in by.items():
        pts = sorted({(Q[i]["lat"], Q[i]["lon"]) for i in ix}); la, lo = np.array(pts).T; H, N, SD = fetch(R, la, lo); Nh, G, Sh = M.series(H, N, SD); col = {p: k for k, p in enumerate(pts)}
        pi = np.array([col[Q[i]["lat"], Q[i]["lon"]] for i in ix]); a = np.array([Q[i]["a"] for i in ix]); n = np.array([Q[i]["hours"] for i in ix]); hi = np.array([int(Q[i]["var"] == "high") for i in ix])
        X = pd.DataFrame(M.window_feats(Nh, G, Sh, a, n, hi, pi)); X["n"], X["hi"] = n, hi; X["cov"] = (X["last"] <= 48).astype(int); hj, hi_ = cells(HRRR, la, lo)
        X["relief"] = [HG[j - 3:j + 4, i - 3:i + 4].std() for j, i in zip(hj[pi], hi_[pi])]; X["coast"] = [LD[j - 3:j + 4, i - 3:i + 4].mean() for j, i in zip(hj[pi], hi_[pi])]
        X["h0"], X["lat"], X["lon"], X["hgt"] = (R.hour + a) % 24, la[pi], lo[pi], HG[hj, hi_][pi]; X["u"] = [(Q[i]["request"] - R) / dt.timedelta(hours=1) for i in ix]
        if J["model"] == "b1": mu, s, nu = M.base_pred(J["baseline"], X, "b1")
        else: mu, s, nu = M.predict(P, X)
        with ThreadPoolExecutor(4) as ex: gr = np.array(list(ex.map(lambda p: ground(*p), pts))) if elev else np.full(len(pts), np.nan)
        if elev: D.mkdir(parents=True, exist_ok=True); EF.write_text(json.dumps({f"{x[0]},{x[1]}": v for x, v in _EL.items() if np.isfinite(v)}))
        c = SLOPE * (HG[hj, hi_] - gr); miss = np.isnan(c); c = np.where(miss, 0, c)[pi]; s2 = np.sqrt(s ** 2 + (SLOPE_ERR * c) ** 2); m2 = mu + c
        F = lambda x: M.cdf(x, m2, s2, nu); fl = np.array([np.nan if Q[i]["floor"] is None else Q[i]["floor"] for i in ix], float); cp = np.array([np.nan if Q[i]["cap"] is None else Q[i]["cap"] for i in ix], float)
        ty = np.array([Q[i]["type"] for i in ix]); p = np.where(ty == "greater", 1 - F(fl + .5), np.where(ty == "less", F(cp - .5), F(cp + .5) - F(fl - .5)))
        for k, i in enumerate(ix):
            q = Q[i]; out[i] = dict(ticker=q.get("ticker"), p_yes=round(float(p[k]), 4), run=f"{R:%Y-%m-%dT%H}Z", run_uploaded=dt.datetime.fromtimestamp(q["uploaded"], UTC).strftime("%Y-%m-%dT%H:%MZ"), request=f"{q['request']:%Y-%m-%dT%H:%M}Z",
                                    lead_h=round((q["start"] - q["request"]) / dt.timedelta(hours=1), 1), median_F=round(float(m2[k]), 2), scale_F=round(float(s2[k]), 2), elev_shift_F=round(float(c[k]), 2), raw_hrrr_F=round(float(X.xG[k]), 2), raw_nbm_F=round(float(X.xN[k]), 2),
                                    model=J["model"], params=sha, note="" if not (elev and miss[pi[k]]) else "no ground elevation: shift set to 0")
    return out
if __name__ == "__main__":
    A = argparse.ArgumentParser(); A.add_argument("ticker", nargs="?"); A.add_argument("--request"); A.add_argument("--lat", type=float); A.add_argument("--lon", type=float); A.add_argument("--start"); A.add_argument("--hours", type=int)
    A.add_argument("--var", choices=["high", "low"]); A.add_argument("--type", choices=["greater", "less", "between"]); A.add_argument("--floor", type=int); A.add_argument("--cap", type=int); A.add_argument("--file"); A.add_argument("--out"); A.add_argument("--no-elev", action="store_true")
    a = A.parse_args(); now = dt.datetime.now(UTC).replace(tzinfo=None, microsecond=0); req = ts(a.request) if a.request else now
    if a.file: T = pd.read_csv(a.file); Q = [dict(parse(t), request=ts(r)) for t, r in zip(T.ticker, T.request)]
    elif a.ticker: Q = [dict(parse(a.ticker), request=req)]
    else:
        assert None not in (a.lat, a.lon, a.start, a.hours, a.var, a.type), "give a ticker, or --lat --lon --start --hours --var --type and thresholds"
        assert (a.floor is not None) == (a.type != "less") and (a.cap is not None) == (a.type != "greater"), "greater needs --floor, less needs --cap, between needs both"
        Q = [dict(ticker=None, var=a.var, lat=a.lat, lon=a.lon, start=ts(a.start), hours=a.hours, type=a.type, floor=a.floor, cap=a.cap, request=req)]
    r = score(Q, elev=not a.no_elev)
    if a.out: pd.DataFrame(r).to_csv(a.out, index=False); print(len(r), "scored ->", a.out)
    else: print(json.dumps(r if len(r) > 1 else r[0], indent=1))
