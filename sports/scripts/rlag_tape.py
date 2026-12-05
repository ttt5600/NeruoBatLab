"""release_lag step 3: trade-tape staleness metrics around a publication time (READ-ONLY public GETs, kx_throttle).

Pre-registered metric (notes/release_lag.md "PRE-REGISTRATION"): for a release r with publication time T_pub and the set of
markets decided by the print, a STALE FILL is a trade in [T_pub + delta, close) in which the taker bought the WINNING side
at price p with net = 1 - p - fee(p) >= 0.01 (fee = ceil_cent(0.07 p (1 - p)), quadratic series).
  C_r = sum size * net, K_r = sum size, W_r = minutes T_pub -> last stale fill.
Also: maker-capturable (taker bought the LOSING side at q, i.e. a resting winning-side bid filled at 1 - q), and the
alignment check (VW winning-side price in [T_pub+delta, +10m] vs [T_pub-10m, T_pub)).

Library used by rlag_<family>.py drivers. Timestamps: pandas UTC datetimes; epoch via traps.epoch_seconds.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from kx_throttle import kget  # noqa: E402
from traps import check_epoch_seconds, epoch_seconds  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results" / "release_lag"
TR = R / "trades"
TR.mkdir(parents=True, exist_ok=True)


def fee(p: float) -> float:
    return math.ceil(round(0.07 * p * (1 - p) * 100, 6)) / 100


def to_epoch(t) -> int:
    v = epoch_seconds(pd.Series([pd.Timestamp(t)]))
    check_epoch_seconds(v, "to_epoch")
    return int(v.iloc[0])


def trades(ticker: str, t0, t1, tag: str = "") -> pd.DataFrame:
    """All trades of `ticker` with created_time in [t0, t1]; cached per (ticker, window)."""
    a, b = to_epoch(t0), to_epoch(t1)
    p = TR / f"{ticker}_{a}_{b}.json"
    if p.exists():
        rows = json.loads(p.read_text())
    else:
        rows = []
        for ep in ("/markets/trades", "/historical/trades"):
            cur = None
            while True:
                q = {"ticker": ticker, "min_ts": a, "max_ts": b, "limit": 1000}
                if cur:
                    q["cursor"] = cur
                r = kget(ep, q) or {}
                rows += r.get("trades", [])
                cur = r.get("cursor")
                if not cur or not r.get("trades"):
                    break
            if rows:
                break
        p.write_text(json.dumps(rows))
    if not rows:
        return pd.DataFrame(columns=["t", "yes", "size", "taker"])
    d = pd.DataFrame(rows)
    out = pd.DataFrame({
        "t": pd.to_datetime(d["created_time"], utc=True, format="ISO8601"),
        "yes": pd.to_numeric(d.get("yes_price_dollars", d.get("yes_price")), errors="coerce"),
        "size": pd.to_numeric(d.get("count_fp", d.get("count")), errors="coerce"),
        "taker": d["taker_side"],
    })
    if out["yes"].max() > 1.5:  # cents -> dollars (older endpoints)
        out["yes"] = out["yes"] / 100
    return out.sort_values("t").reset_index(drop=True)


def release_metrics(tr: pd.DataFrame, result: str, t_pub, close, delta_s: float = 60) -> dict:
    """Per-market metrics for one decided market. result in {'yes','no'}."""
    t_pub = pd.Timestamp(t_pub)
    close = pd.Timestamp(close)
    if tr.empty:
        return {"C": 0.0, "K": 0.0, "W_min": 0.0, "n_stale": 0, "maker_C": 0.0, "pre_vw": np.nan, "post_vw": np.nan,
                "post_n": 0, "pre_n": 0}
    win_px = tr["yes"] if result == "yes" else 1 - tr["yes"]
    bought_win = tr["taker"] == result
    w = tr.assign(p=win_px, bw=bought_win)
    post = w[(w.t >= t_pub + pd.Timedelta(seconds=delta_s)) & (w.t < close)]
    st = post[post.bw].copy()
    st["net"] = 1 - st.p - st.p.map(fee)
    st = st[st.net >= 0.01]
    mk = post[~post.bw].copy()  # taker bought the losing side -> a resting winning-side bid at p was filled
    mk["net_m"] = 1 - mk.p
    mk = mk[mk.net_m >= 0.01]
    pre = w[(w.t >= t_pub - pd.Timedelta(minutes=10)) & (w.t < t_pub)]
    pw = w[(w.t >= t_pub + pd.Timedelta(seconds=delta_s)) & (w.t < t_pub + pd.Timedelta(seconds=delta_s + 600))]

    def vw(x):
        return float((x.p * x["size"]).sum() / x["size"].sum()) if len(x) and x["size"].sum() > 0 else np.nan

    return {
        "C": float((st["size"] * st.net).sum()), "K": float(st["size"].sum()), "n_stale": int(len(st)),
        "W_min": float((st.t.max() - t_pub) / pd.Timedelta(minutes=1)) if len(st) else 0.0,
        "maker_C": float((mk["size"] * mk.net_m).sum()), "pre_vw": vw(pre), "post_vw": vw(pw),
        "pre_n": int(len(pre)), "post_n": int(len(pw)),
    }


def boot_mean(x, n=5000, seed=7, q=(0.05, 0.95)):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return (float(x.mean()), float(np.quantile(m, q[0])), float(np.quantile(m, q[1])))


def boot_median(x, n=5000, seed=7, q=(0.05, 0.95)):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(x, size=(n, len(x)), replace=True), 1)
    return (float(np.median(x)), float(np.quantile(m, q[0])), float(np.quantile(m, q[1])))
