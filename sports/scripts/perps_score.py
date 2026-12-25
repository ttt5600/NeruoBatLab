"""Scorer for the pre-registered perps_basis trials (notes/perps_basis.md section 3). Dev window only: refuses rows after DEV_END.

  A2  hold the index through a fully collateralised 1x long SPY perp vs holding the SPY ETF
  C1  fade idiosyncratic overnight moves (21:00 -> 03:00 ET) in single-stock perps, exit 10:00 ET, index-hedged, gross <= 1x
  C2  ETF perp vs same-index perp (SPY~US500, QQQ~USTECH100): converge an executable gap
usage: perps_score.py selftest | A2 | C1 | C2
"""
import json, os, sys
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from traps import check_epoch_seconds, check_no_lookahead, check_ci_reportable
OUT = Path(__file__).resolve().parent.parent / "results" / "perps_basis"
DEV_END = pd.Timestamp("2026-12-09T22:00:00Z")
FEE_IDX, FEE_STK = 0.72, 0.0            # bps per side on notional (FCM tier 0; stock perps waived)
HURDLE = 0.10 / 252 * 1e4               # SPY long-run 10%/yr in bps per trading day
CONF = 1 - 0.05 / 3                     # Bonferroni over A2, C1, C2
X_C1, X_C2 = 75.0, 3.0
NY = "America/New_York"


def load():
    d = pd.read_parquet(OUT / "dev_min.parquet")
    check_epoch_seconds(d.ts.astype(float), "ts")
    if d.time.max() > DEV_END: raise SystemExit("[sealed] rows after the dev end")
    d = d[(d.bid > 0) & (d.ask > d.bid) & (d.ask < 1e6)]
    if d.duplicated(["t", "ts"]).any(): raise SystemExit("duplicate rows")
    if "--open-only" in sys.argv:      # post-hoc data fix (notes section 4b): candles keep printing quotes while stock/ETF perps are CLOSED
        et_ = d.time.dt.tz_convert(NY); mn = et_.dt.hour * 60 + et_.dt.minute; dow = et_.dt.dayofweek; day = et_.dt.strftime("%m-%d")
        shut = (mn > 17 * 60) & (mn <= 18 * 60)                                       # candle END times inside the daily pause
        shut |= (dow == 5) | ((dow == 4) & (mn > 17 * 60)) | ((dow == 6) & (mn <= 18 * 60))
        shut |= ((day == "11-25") & (mn > 18 * 60)) | ((day == "11-26") & (mn <= 18 * 60)) | ((day == "11-27") & (mn > 13 * 60))
        n0 = len(d); d = d[~(shut & ~d.t.str.startswith("KXUS"))]; print("dropped closed-session rows", n0 - len(d), "of", n0, flush=True)
    return d.pivot(index="time", columns="t", values="bid"), d.pivot(index="time", columns="t", values="ask")


def boot(x, conf=CONF, n=20000, seed=0):
    """day-clustered bootstrap: x is already one number per day/night"""
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    a = (1 - conf) / 2
    return float(x.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


_AT, _BE = {}, {}


def at(df, ts, slack=0):
    k = (id(df), ts, slack)
    if k not in _AT: _AT[k] = _at(df, ts, slack)
    return _AT[k]


def betas(mid, idx, upto):
    k = (id(mid), idx, upto)
    if k not in _BE: _BE[k] = _betas(mid, idx, upto)
    return _BE[k]


def _at(df, ts, slack=0):
    """last row within `slack` minutes at or before ts (never after)"""
    w = df.loc[ts - pd.Timedelta(minutes=slack):ts]
    return w.iloc[-1] if len(w) else pd.Series(np.nan, index=df.columns)


def et(day, hh, mm=0, plus=0):
    return (pd.Timestamp(day) + pd.Timedelta(days=plus, hours=hh, minutes=mm)).tz_localize(NY).tz_convert("UTC")


def _betas(mid, idx, upto):
    h = np.log(mid.loc[:upto].resample("60min").last()).diff().iloc[1:]
    y = h[idx]; ok = y.notna(); v = {}
    for c in h.columns:
        k = ok & h[c].notna()
        if k.sum() >= 80 and y[k].var() > 0: v[c] = np.cov(h[c][k], y[k])[0, 1] / y[k].var()
    return v


_MID = {}


def c1(bid, ask, idx="KXUS500PERP", X=X_C1, placebo=None, exit_hm=(10, 0)):
    if id(bid) not in _MID: _MID[id(bid)] = (bid, ask, (bid + ask) / 2)   # keeps refs alive so ids stay unique
    mid = _MID[id(bid)][2]; stocks = [c for c in mid.columns if not c.startswith("KXUS")]
    days = sorted(set(mid.index.tz_convert(NY).date)); rows, picks = [], []
    for d in days:
        s0, dec, ent, ex = et(d, 21), et(d, 3, 0, 1), et(d, 3, 1, 1), et(d, *exit_hm, 1)
        if ex > mid.index.max() or idx not in mid: continue
        m0, m1 = at(mid, s0, 2), at(mid, dec, 2)
        if np.isnan(m0[idx]) or np.isnan(m1[idx]): continue
        be = betas(mid, idx, s0)
        if len(be) < 10: continue                       # needs 5+ prior sessions
        b0, a0, b1, a1 = at(bid, dec, 2), at(ask, dec, 2), at(bid, ex, 30), at(ask, ex, 30)
        be_, ae_ = at(bid, ent, 0), at(ask, ent, 0)
        rm = 1e4 * np.log(m1[idx] / m0[idx]); cand = []
        for c in stocks:
            if c not in be or np.isnan(m0[c]) or np.isnan(m1[c]): continue
            if 1e4 * (a0[c] - b0[c]) / m1[c] > 50: continue
            M = 1e4 * np.log(m1[c] / m0[c]) - be[c] * rm
            cand.append((c, M, be[c]))
        sel = [(c, -np.sign(M), b, M) for c, M, b in cand if abs(M) >= X]
        if placebo is not None and sel:
            pool = [cand[i] for i in placebo.choice(len(cand), len(sel), replace=False)]
            sel = [(c, placebo.choice([-1, 1]), b, M) for c, M, b in pool]
        sel = [q for q in sel if not np.isnan(be_[q[0]])]   # must have a quote in the entry minute
        w = 1 / max(len(sel), 5) if sel else 0
        h = -sum(w * s * b for _, s, b, _ in sel); sc = min(1, 1 / (w * len(sel) + abs(h))) if sel else 0
        tot = gross = 0.0
        for c, s, b, M in sel:
            miss = np.isnan(b1[c])
            r = (b1[c] / ae_[c] - 1 if s > 0 else 1 - a1[c] / be_[c]) if not miss else -0.01
            g = s * ((b1[c] + a1[c]) / (be_[c] + ae_[c]) - 1) if not miss else -0.01
            r = 1e4 * r - 2 * FEE_STK
            tot += w * r; gross += w * 1e4 * g
            picks.append(dict(night=d, t=c, side=s, M=M, beta=b, net=r, gross=1e4 * g, miss=miss))
        if h:
            r = (b1[idx] / ae_[idx] - 1 if h > 0 else 1 - a1[idx] / be_[idx])
            tot += abs(h) * (1e4 * r - 2 * FEE_IDX); gross += h * 1e4 * ((b1[idx] + a1[idx]) / (be_[idx] + ae_[idx]) - 1)
        rows.append(dict(night=d, k=len(sel), hedge=h * sc, net=tot * sc, gross=gross * sc, rm=rm))
    return pd.DataFrame(rows), pd.DataFrame(picks)


PAIRS = (("KXSPYPERP", "KXUS500PERP"), ("KXQQQPERP", "KXUSTECH100PERP"))


def c2(bid, ask, X=X_C2, placebo=None, pairs=PAIRS, maxhold=240):
    tr = []
    for p, q in pairs:
        j = pd.concat([bid[p], ask[p], bid[q], ask[q]], axis=1, keys=["bp", "ap", "bq", "aq"]).dropna()
        ms = np.log((j.bp + j.ap) / 2) - np.log((j.bq + j.aq) / 2)
        fair = ms.rolling(1440, min_periods=720).median().shift(1)
        rich = 1e4 * (np.log(j.bp / j.aq) - fair); cheap = 1e4 * (fair - np.log(j.ap / j.bq)); dv = 1e4 * (ms - fair)
        t = j.index; bp, ap, bq, aq = (j[c].values for c in ("bp", "ap", "bq", "aq")); rv, cv, dvv = rich.values, cheap.values, dv.values
        n, i = len(j), 0; gap = np.diff(t.values) == np.timedelta64(60, "s")
        rate = None
        if placebo is not None: rate = placebo["rate"][p]; rng = placebo["rng"]
        while i < n - 2:
            if np.isnan(dvv[i]) or not gap[i]: i += 1; continue
            if placebo is None: s = -1 if rv[i] >= X else (1 if cv[i] >= X else 0)
            else: s = rng.choice([-1, 1]) if rng.random() < rate else 0
            if s == 0: i += 1; continue
            e = i + 1; k = e
            while k < n - 2 and (t[k] - t[e]) < pd.Timedelta(minutes=maxhold) and dvv[k] * (-s) > 0: k += 1
            x = k + 1
            g = (bp[x] / ap[e] - 1) + (1 - aq[x] / bq[e]) if s > 0 else (1 - ap[x] / bp[e]) + (bq[x] / aq[e] - 1)
            tr.append(dict(pair=p, t_sig=t[i], t_in=t[e], t_out=t[x], side=s, dev=dvv[i], net=0.25 * (1e4 * g - 2 * FEE_IDX), hold=(t[x] - t[e]) / pd.Timedelta(minutes=1)))
            i = x
    return pd.DataFrame(tr)


def a2(bid, ask, etf, fund, perp="KXSPYPERP", sym="SPY", apy=0.0365):
    mid = (bid[perp] + ask[perp]) / 2; loc = mid.index.tz_convert(NY); m = mid[(loc.hour == 15) & (loc.minute == 55)]
    e = etf[etf.sym == sym].set_index("bar_end").Close; j = pd.concat([m.rename("p"), e.rename("e")], axis=1, join="inner").dropna()
    f = fund[fund.market_ticker == perp].set_index("funding_time").funding_rate
    rows = []
    for a, b in zip(j.index[:-1], j.index[1:]):
        fr = f[(f.index > a) & (f.index <= b)].sum(); cal = (b - a) / pd.Timedelta(days=1)
        rows.append(dict(a=a, b=b, basis=1e4 * (np.log(j.p[b] / j.p[a]) - np.log(j.e[b] / j.e[a])), funding=-1e4 * fr, interest=1e4 * apy * cal / 365, spy=1e4 * np.log(j.e[b] / j.e[a])))
    d = pd.DataFrame(rows); d["x"] = d.basis + d.funding + d.interest
    return d, j


def selftest():
    idx = pd.date_range("2026-11-05T21:00Z", "2026-11-25T22:00Z", freq="1min"); rng = np.random.default_rng(1)
    m = np.exp(np.cumsum(rng.normal(0, 1e-4, len(idx)))) * 100; M = {"KXUS500PERP": m}
    loc = idx.tz_convert(NY)
    for i in range(30):
        x = m * np.exp(np.cumsum(rng.normal(0, 1e-5, len(idx)))); bump = np.zeros(len(idx))
        for d in sorted(set(loc.date)):                 # +/-200 bp overnight overshoot that fully reverts by 09:45
            on = (idx >= et(d, 23)) & (idx < et(d, 9, 45, 1)); bump[on] = 0.02 * (1 if i % 2 else -1) if i < 6 else 0
        M[f"S{i}"] = x * np.exp(bump)
    mid = pd.DataFrame(M, index=idx); b, a = mid * (1 - 1e-4), mid * (1 + 1e-4)
    r, p = c1(b, a); assert abs(p.gross.mean() - 200) < 10 and (r.k == 6).all(), (p.gross.mean(), r.k.tolist())
    r0, p0 = c1(b, a, placebo=np.random.default_rng(0)); assert abs(p0.gross.mean()) < 90
    flat = mid.copy(); flat[[f"S{i}" for i in range(6)]] = flat[[f"S{i}" for i in range(6, 12)]].values
    r1, p1 = c1(flat * (1 - 1e-4), flat * (1 + 1e-4)); assert len(p1) == 0
    # C2: twin with a 20 bp gap for 10 minutes each noon ET; earns about 0.25*(20 - costs) per event
    n = len(idx); u = m; s = m * 0.1; gapm = (loc.hour == 12) & (loc.minute < 10); s2 = s * np.exp(np.where(gapm, 20e-4, 0))
    B = pd.DataFrame({"KXSPYPERP": s2 * (1 - .5e-4), "KXUS500PERP": u * (1 - .5e-4)}, index=idx); A = pd.DataFrame({"KXSPYPERP": s2 * (1 + .5e-4), "KXUS500PERP": u * (1 + .5e-4)}, index=idx)
    t = c2(B, A, pairs=PAIRS[:1]); assert len(t) >= 15 and (t.side == -1).all() and abs(t.net.mean() - 0.25 * (20 - 2 - 1.44)) < 0.6, (len(t), t.net.mean())
    # A2: perp == ETF with a constant 1 bp/day funding -> x = interest - 1
    f = pd.DataFrame({"market_ticker": "KXSPYPERP", "funding_time": [et(d, 16) for d in sorted(set(loc.date))], "funding_rate": 1e-4})
    etf = pd.DataFrame({"sym": "SPY", "bar_end": idx, "Close": m * 5}); d, _ = a2(B.assign(KXSPYPERP=m * .99), A.assign(KXSPYPERP=m * 1.01), etf, f)
    assert abs(d.basis).max() < 1e-6 and abs((d.funding + 1).max()) < 1e-9 and abs(d.interest.sum() - 1e4 * .0365 * (d.b.max() - d.a.min()).days / 365) < .2
    print("selftest OK: C1 recovers a planted 200 bp reversal, finds 0 picks without it; C2 recovers a planted 20 bp gap net of costs; A2 = interest - funding")


if __name__ == "__main__":
    what = sys.argv[1]; TAG = "_openonly" if "--open-only" in sys.argv else ""
    if what == "selftest": selftest(); sys.exit()
    if "PREREG-LOCKED" not in (OUT.parent.parent / "notes" / "perps_basis.md").read_text(): raise SystemExit("no pre-registration yet")
    bid, ask = load(); res = {}
    if what == "C1":
        r, p = c1(bid, ask); print("main", len(r), len(p), boot(r.net), boot(r.gross), flush=True); check_ci_reportable(len(p), (0, 1), 0)
        rng = np.random.default_rng(7); pl = [c1(bid, ask, placebo=rng)[0].net.mean() for _ in range(200)]
        res = dict(nights=len(r), picks=len(p), night_net_bps=boot(r.net), night_gross_bps=boot(r.gross), pick_net=p.net.mean(), pick_gross=p.gross.mean(), hit=float((p.gross > 0).mean()), missed_exit=int(p.miss.sum()),
                   placebo_mean=float(np.mean(pl)), placebo_p95=float(np.quantile(pl, .95)), placebo_pct=float(np.mean(np.array(pl) < r.net.mean())), hurdle=HURDLE)
        r.to_csv(OUT / f"c1_nights{TAG}.csv", index=False); p.to_csv(OUT / f"c1_picks{TAG}.csv", index=False)
    if what == "C2":
        t = c2(bid, ask); check_no_lookahead(t, "t_sig", "t_in")
        days = pd.Index(sorted(set(bid.index.tz_convert(NY).date))); days = [d for d in days if d >= t.t_in.min().tz_convert(NY).date()]
        dd = t.groupby(t.t_in.dt.tz_convert(NY).dt.date).net.sum().reindex(days, fill_value=0.0)
        rate = {p: (t.pair == p).sum() / max(1, bid[p].notna().sum()) for p, _ in PAIRS}; pl = []
        for s in range(100):
            q = c2(bid, ask, placebo=dict(rate=rate, rng=np.random.default_rng(s))); pl.append(q.net.sum() / len(days))
        res = dict(days=len(days), trades=len(t), trade_net_bps=t.net.mean(), day_net_bps=boot(dd), hit=float((t.net > 0).mean()), hold_med=t.hold.median(), by_pair=t.groupby("pair").net.agg(["size", "mean"]).to_dict(), placebo_p95=float(np.quantile(pl, .95)), hurdle=HURDLE)
        t.to_csv(OUT / f"c2_trades{TAG}.csv", index=False)
    if what == "A2":
        etf = pd.read_parquet(OUT / "etf_5m_dev.parquet"); fund = pd.read_parquet(OUT / "funding.parquet"); fund = fund[fund.funding_time <= DEV_END]
        for perp, sym in (("KXSPYPERP", "SPY"), ("KXQQQPERP", "QQQ")):
            for apy in (0.0365, 0.0588):
                d, j = a2(bid, ask, etf, fund, perp, sym, apy); cal = (d.b.iloc[-1] - d.a.iloc[0]) / pd.Timedelta(days=1); ann = 365 / cal * len(d)
                hs = 1e4 * ((ask[perp] - bid[perp]) / (ask[perp] + bid[perp])).loc[j.index].median(); m, lo, hi = boot(d.x)
                res[f"{sym}@{apy}"] = dict(days=len(d), excess_pct_yr=m * ann / 100, ci=[lo * ann / 100, hi * ann / 100], total_bps=d.x.sum(), basis_bps=d.basis.sum(), funding_bps=d.funding.sum(), interest_bps=d.interest.sum(), basis_sd=d.basis.std(), half_spread=hs, etf_total_bps=d.spy.sum())
                d.to_csv(OUT / f"a2_{sym}_{apy}.csv", index=False)
    (OUT / f"dev_{what}{TAG}.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))
