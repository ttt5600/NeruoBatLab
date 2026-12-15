"""KCORN1 dev scoring (prereg notes/kfg_port.md). Soccer total corners (KX<LG>CORNERS) + team corners (KX<LG>TCORNERS), big-5
leagues, T = start - 60 min, DEV = start < 2026-10-25 15:00Z only (sealed events never listed for fetching or joined).
usage: kfp_corners_dev.py --events     -> writes dev event lists results/kfg_port/corners/dev_events_<S>.parquet (for kfp_fetch_ev.py)
       kfp_corners_dev.py --mech       -> matching / timing / quote checks, no outcomes
       kfp_corners_dev.py              -> score (after the prereg)"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(Path.home() / "agent-harness" / "lib"))
import traps, kfp_core as C
from kfp_soccer_match import match_events, LEAGUE
DL = ROOT / "results" / "derived_ladders" / "ev"
MK = ROOT / "results" / "kfg_port" / "markets"; OUT = ROOT / "results" / "kfg_port" / "corners"
SEALED_FROM = pd.Timestamp("2026-10-25 15:00", tz="UTC")
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
SERIES = [f"KX{lg}{t}" for lg in LEAGUE for t in ("CORNERS", "TCORNERS")]

def settled(s):
    f = MK / f"settled_{s}.parquet"
    if not f.exists(): return None
    m = pd.read_parquet(f)
    m["occ"] = pd.to_datetime(m.occurrence_datetime, utc=True)
    m["start_utc"] = m.occ - pd.Timedelta(hours=3)
    return m

def dev_events():
    for s in SERIES:
        m = settled(s)
        if m is None or m.empty: continue
        ev = m.groupby("event_ticker").start_utc.first().reset_index()
        dv = ev[(ev.start_utc < SEALED_FROM) & (ev.start_utc >= pd.Timestamp("2026-08-01", tz="UTC"))]
        dv.to_parquet(OUT / f"dev_events_{s}.parquet")
        print(s, "settled events", len(ev), "dev", len(dv), "sealed-window (not listed)", int((ev.start_utc >= SEALED_FROM).sum()))

def strike_k(r):
    fs = float(r.floor_strike)
    return int(round(fs)) if r.strike_type == "greater_or_equal" else int(np.floor(fs) + 1)

def load(mech=False):
    preds = pd.read_parquet(OUT / "preds_2627.parquet")
    preds["kick_fd"] = (pd.to_datetime(preds.date.dt.strftime("%Y-%m-%d") + " " + preds.Time.fillna("15:00"))
                        .dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC"))
    rows = []
    for s in SERIES:
        qf = OUT / f"q_{s}.jsonl"; m = settled(s)
        if m is None or not qf.exists(): continue
        lgk = s[2:].replace("TCORNERS", "").replace("CORNERS", ""); lg = LEAGUE[lgk]; typ = "team" if s.endswith("TCORNERS") else "total"
        q = {}
        for l in qf.open():
            j = json.loads(l); j["qsrc"] = "live"; q[j["event"]] = j
        dlq, dlm = DL / f"q_{s}.jsonl", DL / f"markets_{s}.parquet"
        if typ == "total" and dlq.exists() and dlm.exists():   # amendment A1: older dev events from the 11-19 derived_ladders cache
            om = pd.read_parquet(dlm); om["occ"] = pd.to_datetime(om.occurrence_datetime, utc=True); om["start_utc"] = om.occ - pd.Timedelta(hours=3)
            om = om[(om.src == "live") & (om.start_utc < SEALED_FROM) & (om.start_utc >= pd.Timestamp("2026-08-01", tz="UTC")) & ~om.event_ticker.isin(q)]   # book-snapshot candles only
            keep = set(om.event_ticker)
            for l in dlq.open():
                j = json.loads(l)
                if j["event"] in keep:
                    q[j["event"]] = {"event": j["event"], "T": j["T"], "start": j["T"] + 3600, "q": j["q"], "qc": {}, "qsrc": "dl_cache"}
            om = om[om.event_ticker.isin(q)]
            m = pd.concat([m, om[[c for c in m.columns if c in om.columns]]], ignore_index=True)
        mm = m[m.event_ticker.isin(q)].copy()
        mm = mm[mm.start_utc < SEALED_FROM]
        mt = match_events(sorted(mm.event_ticker.unique()), preds, lg)
        print(s, "dev events with quotes", mm.event_ticker.nunique(), "matched to football-data", int(mt.ok.sum()),
              "| unmatched:", mt[~mt.ok].why.str[:40].value_counts().to_dict() if "why" in mt else {})
        mm = mm.merge(mt[mt.ok][["event_ticker", "fd_idx", "hcode", "acode", "home", "away"]], on="event_ticker", how="inner")
        mm["k"] = [strike_k(r) for r in mm.itertuples()]
        mm["tcode"] = mm.ticker.str.split("-").str[2].str.extract(r"^([A-Z]+)")[0] if typ == "team" else ""
        for r in mm.itertuples():
            j = q[r.event_ticker]; qt = j["q"].get(r.ticker); qc = j["qc"].get(r.ticker)
            p = preds.loc[r.fd_idx]
            if typ == "total":
                pv = p.get(f"pt{r.k}", np.nan); unit = f"{r.event_ticker}_T"; side = "total"
            else:
                side = "h" if r.tcode == r.hcode else ("a" if r.tcode == r.acode else None)
                pv = p.get(f"p{side}{r.k}", np.nan) if side else np.nan; unit = f"{r.event_ticker}_{r.tcode}"
            rows.append({"qsrc": j["qsrc"], "series": s, "typ": typ, "lg": lg, "ticker": r.ticker, "event_ticker": r.event_ticker, "unit": unit,
                         "tside": side, "cluster": f"{lg}_{r.fd_idx}", "day": str(r.start_utc.date()), "k": r.k, "p": pv,
                         "T": j["T"], "start_q": j["start"], "start_utc": r.start_utc, "kick_fd": p.kick_fd,
                         "open_time": r.open_time, "result": r.result,
                         "ask": float(qt["ask"]) if qt and qt["ask"] is not None else np.nan,
                         "bid": float(qt["bid"]) if qt and qt["bid"] is not None else np.nan,
                         "end": qt["end"] if qt else np.nan,
                         "cask": float(qc["ask"]) if qc and qc["ask"] is not None else np.nan,
                         "cbid": float(qc["bid"]) if qc and qc["bid"] is not None else np.nan})
    d = pd.DataFrame(rows)
    traps.check_epoch_seconds(d["T"].values, "T")
    st = (d.start_utc - EPOCH) // pd.Timedelta(seconds=1)
    assert ((d["T"] - st) == -3600).all()
    assert (d.end.dropna() <= d["T"][d.end.notna()]).all()
    off = (d.start_utc - d.kick_fd).dt.total_seconds() / 60
    print("occurrence-3h minus football-data kickoff (Europe/London) minutes:", off.describe().round(1).to_dict(),
          "| share |off|<=5:", round((off.abs() <= 5).mean(), 3))
    bad = off.abs() > 5   # Kalshi start disagrees with the real kickoff -> T not = kickoff - 60 (one is in-game): drop
    print("dropped (|off| > 5 min):", sorted(d[bad].event_ticker.unique()))
    d = d[~bad].copy()
    ot = (pd.to_datetime(d.open_time, utc=True, format="mixed") - EPOCH) // pd.Timedelta(seconds=1)
    d["valid"] = (ot <= d["T"]) & (d.bid > 0) & (d.ask < 1) & (d.ask > d.bid) & d.p.notna()
    d["stale_min"] = (d["T"] - d.end) / 60
    d["clv_src"] = np.where(d.cask.notna(), "live", None)
    hf = OUT / "hist_close.jsonl"   # amendment A2: trade-only historical candles for bet tickers without event candles
    if hf.exists():
        hq = {}
        for l in hf.open():
            j = json.loads(l)
            if j["qc"] and j["qc"].get("ask") is not None and j["qc"].get("bid") is not None: hq[j["ticker"]] = j["qc"]
        f = d.cask.isna() & d.ticker.isin(hq)
        d.loc[f, "cask"] = d.loc[f, "ticker"].map(lambda t: float(hq[t]["ask"])); d.loc[f, "cbid"] = d.loc[f, "ticker"].map(lambda t: float(hq[t]["bid"]))
        d.loc[f, "clv_src"] = "hist"
    d["cmid"] = np.where((d.cbid > 0) & (d.cask < 1), (d.cask + d.cbid) / 2, np.nan)
    if mech:
        v = d[d.valid]
        print("rows", len(d), "valid", len(v), "p missing", int(d.p.isna().sum()), "| by typ/k:")
        print(v.assign(sp=v.ask - v.bid).groupby(["typ", "k"]).agg(n=("p", "size"), p=("p", "mean"), sp=("sp", "median"),
              stale=("stale_min", "median")).round(3).to_string())
        return d
    d["y"] = (d.result == "yes").astype(int)
    return d

if __name__ == "__main__":
    if "--events" in sys.argv: dev_events(); sys.exit(0)
    mech = "--mech" in sys.argv
    d = load(mech)
    if mech: sys.exit(0)
    b = C.settle(C.pick(d))
    pl = C.placebo(d, n=200, group="typ")
    res = {"rule": "KCORN1", "main": C.summary(b, "KCORN1 dev", pl)}
    for t in ("total", "team"):
        bt = b[b.typ == t]
        if len(bt): res[f"by_{t}"] = C.summary(bt, f"{t} units")
    base = json.load(open(OUT / "base_rates.json"))   # training-set empirical P(>= k): total / home / away
    key = {"total": "total", "h": "home", "a": "away"}
    d0 = d.assign(p=[base[key[t]].get(str(k), np.nan) if t in key else np.nan for t, k in zip(d.tside, d.k)])
    res["B0_base_rate"] = C.summary(C.settle(C.pick(d0[d0.p.notna()])), "B0 constant ladder")
    res["fresh60"] = C.summary(C.settle(C.pick(d[d.stale_min <= 60])), "quotes <= 60 min stale")
    v = d[d.valid].assign(mid=lambda x: (x.ask + x.bid) / 2, sp=lambda x: x.ask - x.bid)
    cal = []
    for (t, k), g in v.groupby(["typ", "k"]):
        bm, bp = (g.mid - g.y) ** 2, (g.p - g.y) ** 2
        lo, hi = C.boot_mean((bm - bp).values, g.cluster.values, n=4000)
        cal.append({"typ": t, "k": int(k), "n": len(g), "rate": g.y.mean(), "mid": g.mid.mean(), "model": g.p.mean(),
                    "spread_med": g.sp.median(), "dBrier_mid_minus_model": float((bm - bp).mean()), "ci": [lo, hi]})
    res["calibration"] = cal
    for srcn in ("live", "hist"):
        bs = b[(b.clv_src == srcn) & b.clv.notna()]
        if len(bs):
            lo, hi = C.boot_mean(bs.clv, bs.cluster); res[f"clv_{srcn}"] = {"n": int(len(bs)), "mean_c": float(100 * bs.clv.mean()), "ci_c": [100 * lo, 100 * hi]}
    res["clv_missing"] = int(b.clv.isna().sum()); res["by_qsrc"] = {k: C.summary(g, k) for k, g in b.groupby("qsrc")}
    b.to_parquet(OUT / "bets_dev.parquet")
    json.dump(res, open(OUT / "result_dev.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "calibration"}, indent=1, default=str))
    print(pd.DataFrame(cal).round(3).to_string())
