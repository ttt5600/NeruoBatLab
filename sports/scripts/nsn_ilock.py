"""ILOCK dev scorer. Prereg: notes/new_series_nowcast.md sec 4 (written before this file). usage: nsn_ilock.py [gate|score]"""
import json, re, sys, os, datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from nsn_data import TZ, RAW, OUT, settled, evdate, ILOCK_DEV_LAST
from traps import check_epoch_seconds, check_no_lookahead, check_ci_reportable
HRS = (15, 18, 21); UTC = dt.timezone.utc
fee = lambda p: 0.07 * p * (1 - p)
gb = lambda g: int(min(5, max(0, round(g))))


def obs_day(o):
    """[(available_epoch, tempC)] of one TWC local day. available = METAR time group; the day membership is the feed's own."""
    r = []
    for x in o.get("observations", []):
        rt = dt.datetime.fromisoformat(x["reportTime"].replace("Z", "+00:00"))
        m = re.search(r"\b(\d{2})(\d{2})(\d{2})Z\b", x["rawOb"])
        t = rt
        if m:
            for back in (0, 1):
                d = (rt - dt.timedelta(days=back))
                if d.day == int(m[1]):
                    t = d.replace(hour=int(m[2]), minute=int(m[3]), second=0)
        if x["tempC"] is not None:
            r.append((max(t, rt - dt.timedelta(minutes=70)).timestamp(), float(x["tempC"])))
    return sorted(r)


def state(rows, T, kind):
    r = [v for t, v in rows if t <= T - 600]
    if len(r) < 12:
        return None
    M = max(r) if kind == "HIGH" else min(r)
    return M, gb(abs(r[-1] - M)), r[-1]


def climo():
    """P(d | kind, T, g) and day-over-day change distribution from IEM winters 2022-23..2025-26."""
    ext, chg = {}, {"HIGH": [], "LOW": []}
    for c, z in TZ.items():
        fr = pd.concat([pd.read_csv(RAW / f"climo_{c}_{y}.csv", na_values="M") for y in (2022, 2023, 2024, 2025)]).dropna(subset=["tmpc"])
        t = pd.to_datetime(fr.valid, utc=True)
        loc = (t + pd.Timedelta(minutes=10)).dt.tz_convert(z)
        ep = ((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(); check_epoch_seconds(ep)
        fr = fr.assign(ep=ep, day=loc.dt.date)
        prev = {}
        for d, g in fr.groupby("day"):
            if not ((d.month, d.day) >= (11, 15) or (d.month, d.day) <= (1, 31)) or len(g) < 20:
                continue
            rows = sorted(zip(g.ep, g.tmpc.round()))
            for k in ("HIGH", "LOW"):
                F = max(v for _, v in rows) if k == "HIGH" else min(v for _, v in rows)
                if (d - dt.timedelta(1), k) in prev:
                    chg[k].append(F - prev[(d - dt.timedelta(1), k)])
                prev[(d, k)] = F
                for h in HRS:
                    T = dt.datetime(d.year, d.month, d.day, h, tzinfo=ZoneInfo(z)).timestamp()
                    s = state(rows, T, k)
                    if s:
                        ext.setdefault((k, h, s[1]), []).append(abs(F - s[0]))
    return ext, chg


def bracket(m):
    """inclusive whole-C range [lo, hi] of a market."""
    st, f, c = m["strike_type"], m.get("floor_strike"), m.get("cap_strike")
    if st == "less":
        return -99, int(np.ceil(c)) - 1
    if st == "greater":
        return int(np.floor(f)) + 1, 99
    return int(np.ceil(f)), int(np.floor(c))


def frame():
    obs = json.loads((RAW / "ilock_obs.json").read_text()); cd = json.loads((RAW / "ilock_candles_60.json").read_text())
    ext, chg = climo()
    rows = []
    for c, z in TZ.items():
        for k in ("HIGH", "LOW"):
            for m in settled(f"KX{k}C{c}"):
                d = evdate(m["event_ticker"])
                if d > ILOCK_DEV_LAST:
                    continue
                o = obs_day(obs[f"{c}|{d}"]); y = obs_day(obs[f"{c}|{d - dt.timedelta(1)}"])
                Y = (max if k == "HIGH" else min)(v for _, v in y)
                lo, hi = bracket(m)
                cs = sorted(cd.get(m["ticker"], []), key=lambda x: x["end_period_ts"])
                for h in HRS:
                    T = dt.datetime(d.year, d.month, d.day, h, tzinfo=ZoneInfo(z)).timestamp()
                    s = state(o, T, k)
                    q = [x for x in cs if x["end_period_ts"] <= T]
                    if not s or not q:
                        continue
                    q = q[-1]
                    M, g, last = s
                    dd = np.array(ext.get((k, h, g), [])); F = M + dd if k == "HIGH" else M - dd
                    G = Y + np.array(chg[k])
                    rows.append(dict(ticker=m["ticker"], event=m["event_ticker"], city=c, kind=k, date=str(d), h=h, T=T, qts=q["end_period_ts"], M=M, g=g, last=last, lo=lo, hi=hi,
                                     p=((F >= lo) & (F <= hi)).mean() if len(dd) else np.nan, ntr=len(dd), pnull=((G >= lo) & (G <= hi)).mean(),
                                     yb=float(q["yes_bid"]["close_dollars"]), ya=float(q["yes_ask"]["close_dollars"]), vol=float(m["volume_fp"]),
                                     feedF=(max if k == "HIGH" else min)(v for _, v in o), exp=m.get("expiration_value"), res=m["result"], close=m["close_time"]))
    f = pd.DataFrame(rows)
    check_epoch_seconds(f["T"]); check_epoch_seconds(f.qts)
    assert (f.qts <= f["T"]).all()
    f["ev_ts"] = pd.to_datetime(f.close, utc=True); f["T_ts"] = pd.to_datetime(f["T"], unit="s", utc=True); check_no_lookahead(f, "T_ts", "ev_ts")
    f.to_parquet(OUT / "ilock_dev_frame.parquet"); return f


def picks(f, col):
    out = []
    for tk, g in f.sort_values("h").groupby("ticker"):
        for r in g.itertuples():
            p = getattr(r, col)
            best = None
            for side, a, pr in (("yes", r.ya, p), ("no", 1 - r.yb, 1 - p)):
                quoted = (r.ya < 1 if side == "yes" else r.yb > 0)
                if quoted and .05 <= a <= .97 and pr - a - fee(a) >= .03 and (best is None or pr - a - fee(a) > best[2]):
                    best = (side, a, pr - a - fee(a), pr)
            if best:
                w = float(r.res == best[0]); out.append(dict(ticker=tk, event=r.event, city=r.city, kind=r.kind, date=r.date, h=r.h, side=best[0], ask=best[1], pr=best[3], M=r.M, g=r.g, lo=r.lo, hi=r.hi, F=r.feedF, spread=r.ya - r.yb, age_h=(r.T - r.qts) / 3600, vol=r.vol, win=w, cost=best[1] + fee(best[1]), pnl=w - best[1] - fee(best[1])))
                break
    return pd.DataFrame(out)


def boot(b, cl, B=10000, seed=1):
    if not len(b): return (np.nan,) * 3
    g = b.groupby(cl)[["pnl", "cost"]].sum().to_numpy(); r = np.random.default_rng(seed).integers(0, len(g), (B, len(g)))
    s = g[r].sum(1); return b.pnl.sum() / b.cost.sum(), *np.quantile(s[:, 0] / s[:, 1], [.025, .975])


if __name__ == "__main__":
    f = frame()
    e = f.drop_duplicates("event")
    ok = (pd.to_numeric(e.exp, errors="coerce") == e.feedF)
    print("GATE feed extreme == settled expiration_value:", ok.sum(), "/", len(e)); print(e[~ok][["event", "feedF", "exp"]].to_string())
    inb = (f.feedF >= f.lo) & (f.feedF <= f.hi); t = f.drop_duplicates("ticker"); ib = inb[t.index]
    print("bracket containing feed extreme settled YES:", ((t.res == "yes") == ib).sum(), "/", len(t))
    if sys.argv[1:] == ["gate"]: raise SystemExit
    for nm, col in (("ILOCK", "p"), ("NULL-P", "pnull")):
        b = picks(f, col); b.to_csv(OUT / f"ilock_dev_bets_{col}.csv", index=False)
        r = boot(b.assign(cd=b.city + b.date), "cd"); r2 = boot(b, "date")
        print(f"{nm}: n {len(b)} events {b.event.nunique()} win {b.win.mean():.3f} mean pr {b.pr.mean():.3f} ask {b.ask.mean():.3f} units {b.pnl.sum():+.2f} ROI {r[0]:+.1%} city-date CI [{r[1]:+.1%},{r[2]:+.1%}] date CI [{r2[1]:+.1%},{r2[2]:+.1%}]")
        print(b.groupby(["kind", "h", "side"]).agg(n=("pnl", "size"), ask=("ask", "mean"), pr=("pr", "mean"), win=("win", "mean"), pnl=("pnl", "sum"), spread=("spread", "median"), age=("age_h", "median")).round(3).to_string())
