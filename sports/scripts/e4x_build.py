"""e4_expand T1 data build (pre-registered in notes/e4_expand.md). Read-only: local journals + public Kalshi trade tape.

Run from sports/:  ../.venv_quant/bin/python scripts/e4x_build.py
Output: results/e4_expand/picks.parquet  (one row per settled paper pick, with hypothetical maker q, tape proxy fill,
        and the live/dry executor outcome joined by ticker).
No orders, no auth.
"""
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import kalshi_temp_maker as K  # noqa: E402  (_tape: historical/trades then markets/trades, cached)
from sports import wx  # noqa: E402
from sports.http import fetch  # noqa: E402

QK = Path.home() / ".claude/quant-kalshi/data"
OUT = Path("results/e4_expand"); OUT.mkdir(parents=True, exist_ok=True)


def fold(hist, mode):
    """Copy of kalshi_exec.fold (deployed 12-04): ticker -> order + updates + settle for one mode."""
    out = {}
    for r in hist:
        if r.get("mode") != mode or "ticker" not in r:
            continue
        ev = r.get("event", "order")
        t = r["ticker"]
        if ev == "order" and t not in out:
            o = dict(r)
            if o.get("status") == "dry":
                o.setdefault("filled", o.get("count", 0))
                o.setdefault("avg_no", o.get("no_ask_now"))
            out[t] = o
        elif ev == "update" and t in out:
            out[t].update({k: v for k, v in r.items() if k not in ("event", "ts", "mode", "ticker")})
        elif ev == "settle" and t in out:
            out[t].update(settled=True, result=r["result"], pnl=r["pnl"], settled_ts=r["ts"])
    return out


def main():
    rows = [json.loads(l) for l in open(QK / "kalshi_paper.jsonl")]
    p = pd.DataFrame(rows)
    p["t0"] = pd.to_datetime(p.logged_at, utc=True)
    p["cohort"] = p.cohort.fillna("orig7")
    p = p[p.result.isin(["yes", "no"])].sort_values("t0").drop_duplicates("ticker").reset_index(drop=True)
    yb, ya = p.yes_bid.astype(float), p.yes_ask.astype(float)
    p["a"] = (1 - yb).round(4)
    mid = 1 - (yb + ya) / 2
    p["q"] = np.round(np.minimum(np.floor(np.round(mid * 100, 6)) / 100, p.a - 0.01), 4)
    p["maker_ok"] = (p.q > 0) & (p.a - p.q <= 0.05 + 1e-9)
    p["loss"] = (p.result == "yes").astype(int)
    p["cluster"] = p.event
    p["fee_taker"] = p.fee_per_contract.astype(float)

    hist = [json.loads(l) for l in open(QK / "kalshi_exec.jsonl")]
    for mode in ("live", "dry"):
        st = fold(hist, mode)
        cols = []
        for t in p.ticker:
            o = st.get(t)
            if o is None:
                cols.append({}); continue
            cols.append({f"{mode}_status": o.get("status"), f"{mode}_style": o.get("exec_style", "taker"),
                         f"{mode}_count": float(o.get("count") or 0), f"{mode}_filled": float(o.get("filled") or 0),
                         f"{mode}_maker_q": o.get("maker_q"), f"{mode}_avg_no": o.get("avg_no"),
                         f"{mode}_cost": float(o.get("cost") or 0), f"{mode}_pnl": o.get("pnl"),
                         f"{mode}_settled": bool(o.get("settled")), f"{mode}_ts": o.get("ts"),
                         f"{mode}_ct_cap": o.get("ct_cap"), f"{mode}_cohort": o.get("cohort")})
        p = pd.concat([p, pd.DataFrame(cols)], axis=1)

    def one(r):
        m = fetch(f"{wx.API}/markets/{r.ticker}", {}, cache=True).get("market", {})
        close = (int(pd.Timestamp(m["close_time"]).timestamp()) if m.get("close_time")
                 else int(r.t0.timestamp()) + 36 * 3600)
        t0 = int(r.t0.timestamp())
        tp = pd.DataFrame(K._tape(r.ticker, t0, close))
        if len(tp):
            tp = tp[(tp.ts > t0) & (tp.ts <= close)]
        lt = tp[tp.no_price < r.q - 1e-9] if len(tp) else tp
        le = tp[tp.no_price <= r.q + 1e-9] if len(tp) else tp
        return {"close_ts": close, "mkt_result": m.get("result"), "T_lt": float(lt["count"].sum()) if len(tp) else 0.0,
                "T_le": float(le["count"].sum()) if len(tp) else 0.0, "T_tot": float(tp["count"].sum()) if len(tp) else 0.0,
                "first_lt_ts": int(lt.ts.min()) if len(tp) and len(lt) else None,
                "min_no_px": float(tp.no_price.min()) if len(tp) else None}

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, p.itertuples()))
    p = pd.concat([p, pd.DataFrame(res)], axis=1)
    p["night_et"] = p.t0.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    bad = p[p.mkt_result.notna() & (p.mkt_result != p.result)]
    print("paper result != market result:", len(bad), bad.ticker.tolist()[:10])
    p.drop(columns=["forecasts"]).to_parquet(OUT / "picks.parquet", index=False)
    print(len(p), "picks ->", OUT / "picks.parquet")


if __name__ == "__main__":
    main()
