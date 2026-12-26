"""Pre-registered test of notes/launch_maker.md.  usage: launch_maker_test.py pull | score      (dev only; the held-out launches are refused here)"""
import collections
import datetime as dt
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reserved import reserved  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "launch_maker"
P = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731


def launches():
    seen, new = set(), {}
    for f in sorted(glob.glob(os.path.expanduser("~/.claude/quant-sports/state/series_watch/snap_*.json.gz"))):
        s, d = json.load(gzip.open(f, "rt"))["series"], f[-18:-8]
        if seen and d > "2026-11-15":
            new.update({t: (d, s[t]["frequency"], s[t]["category"]) for t in set(s) - seen})
        seen |= set(s)
    return new


def universe():
    new, M, out = launches(), json.loads((OUT / "markets.json").read_text()), []
    for t, ms in M.items():
        if not ms or new[t][0] > "2026-12-05":            # held out: not even listed here
            continue
        o0 = min(P(m["open_time"]) for m in ms)
        out += [dict(m, series=t, freq=new[t][1], cat=new[t][2], o0=o0) for m in ms if float(m["volume_fp"] or 0) > 0 and m["status"] in ("finalized", "settled") and not reserved(m["event_ticker"])]
    return out


def pull():
    from combo_pull import get
    U = universe()
    want = [m for m in U if P(m["open_time"]) <= m["o0"] + dt.timedelta(hours=48) or P(m["close_time"]) >= m["o0"] + dt.timedelta(days=7)]
    print("markets with volume", len(U), "to pull", len(want), flush=True)
    f = OUT / "trades_dev.json"
    T = json.loads(f.read_text()) if f.exists() else {}
    for i, m in enumerate(want):
        if m["ticker"] in T:
            continue
        tr, cur = [], None
        for _ in range(5):
            d = get("/markets/trades", {"ticker": m["ticker"], "limit": 1000, **({"cursor": cur} if cur else {})}) or {}
            tr += [[x["created_time"], x["count_fp"], x["yes_price_dollars"], x["taker_outcome_side"], x["is_block_trade"]] for x in d.get("trades", [])]
            cur = d.get("cursor")
            if not cur:
                break
        T[m["ticker"]] = tr
        if i % 100 == 0:
            f.write_text(json.dumps(T))
            print(dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), i, len(want), flush=True)
    f.write_text(json.dumps(T))


def boot(x, key, n=10000, level=.975):
    g = x.groupby(key)[["pnl", "coll"]].sum().to_numpy()
    if len(g) < 5:
        return -np.inf, np.inf
    i = np.random.default_rng(1).integers(0, len(g), (n, len(g)))
    r = g[i, 0].sum(1) / g[i, 1].sum(1)
    return tuple(np.quantile(r, [(1 - level) / 2, (1 + level) / 2]))


def line(name, x):
    if len(x) == 0:
        return print(f"{name:40s} none")
    a, b = boot(x, "date"), boot(x, "series")
    lo, hi = min(a[0], b[0]), max(a[1], b[1])
    ev = x.groupby("event").pnl.sum()
    top = ev.abs().max() / abs(ev.sum()) if ev.sum() else np.nan
    print(f"{name:40s} trades {len(x):6d} events {x.event.nunique():4d} dates {x.date.nunique():3d} series {x.series.nunique():3d}  ROI {100 * x.pnl.sum() / x.coll.sum():+7.2f}%  97.5% [{100 * lo:+.1f}, {100 * hi:+.1f}]"
          f"  P&L ${x.pnl.sum():+9.2f} on ${x.coll.sum():10,.0f}  top event {top:.2f} of P&L")


def score():
    T, rows = json.loads((OUT / "trades_dev.json").read_text()), []
    for m in universe():
        s = float(m["settlement_value_dollars"]) if m["settlement_value_dollars"] not in (None, "") else {"yes": 1.0, "no": 0.0}.get(m["result"])
        if s is None:
            continue
        for t, n, p, side, blk in T.get(m["ticker"], []):
            p, n, age = float(p), min(float(n), 50.0), (P(t) - m["o0"]).total_seconds() / 3600
            if blk or not .02 <= p <= .98:
                continue
            cost = (1 - p if side == "yes" else p) + .01                  # the resting side holds the other outcome, one cent worse
            pay = 1 - s if side == "yes" else s
            tk = p if side == "yes" else 1 - p
            rows.append(dict(series=m["series"], event=m["event_ticker"], cat=m["cat"], freq=m["freq"], age=age, n=n, taker_px=tk, coll=n * cost, pnl=n * (pay - cost),
                             tcoll=n * (tk + .07 * tk * (1 - tk)), tpnl=n * (1 - pay - tk - .07 * tk * (1 - tk)), date=(P(m["close_time"]) - dt.timedelta(hours=5)).date().isoformat()))
    d = pd.DataFrame(rows)
    a, late = d[d.age <= 48], d[d.age >= 168]
    print("TRIALS (first 48 h, launches 11-16..12-05)")
    line("LM1 all trades", a)
    line("LM2 taker buys <= .20", a[a.taker_px <= .20])
    print("CONTROL (same series, 7+ days after launch)")
    line("LM1 control", late)
    line("LM2 control", late[late.taker_px <= .20])
    print("NO CLAIM")
    line("taker side after fee, first 48 h", a.assign(pnl=a.tpnl, coll=a.tcoll))
    line("LM1 without hourly series", a[a.freq != "hourly"])
    line("LM2 without hourly series", a[(a.freq != "hourly") & (a.taker_px <= .20)])
    for c, x in a.groupby("cat"):
        line("LM1 " + c, x)
    for c, x in a.groupby("freq"):
        line("LM1 " + c, x)
    line("LM1 without the one-cent penalty", a.assign(coll=a.coll - .01 * a.n, pnl=a.pnl + .01 * a.n))


if __name__ == "__main__":
    {"pull": pull, "score": score}[sys.argv[1]]()
