"""release_lag: PortWatch weekly chokepoint series (KXHORMUZWEEKLY, KXSUEZWEEKLY, KXBABELMANDEBWEEKLY, KXPANAMAWEEKLY,
KXHORMUZPEAK, KXHORMUZMAX) -- trade-tape staleness after the weekly PortWatch publication (READ-ONLY).

T_pub sources (no outcome data used to set them):
  - 'edit'  : ArcGIS layer editingInfo.lastEditDate observed by us or a prior agent (12-01 11:33:48Z today; 11-03 14:13Z
              in notes/data_ladders_far.md).
  - 'onset' : for weeks with no observed edit time, the FIRST trade in the event's decided rungs that is at a decided price
              (winning side >= 0.97) after having been contested (winning-side VW price < 0.80 in the prior 6 h). This is a
              conservative proxy: the real publication is at or before the onset, so W and C are lower bounds.

  python rlag_portwatch.py run   -> results/release_lag/portwatch_rows.csv, portwatch_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402
from rlag_tape import R, boot_mean, boot_median, fee, release_metrics, trades  # noqa: E402

SERIES = ["KXHORMUZWEEKLY", "KXSUEZWEEKLY", "KXBABELMANDEBWEEKLY", "KXPANAMAWEEKLY", "KXHORMUZPEAK", "KXHORMUZMAX"]
EDIT = {"2026-12-01": "2026-12-01T11:33:48Z", "2026-11-03": "2026-11-03T14:13:00Z"}  # observed lastEditDate (Tuesday)


def markets() -> pd.DataFrame:
    rows = []
    for s in SERIES:
        cur = None
        while True:
            q = {"series_ticker": s, "status": "settled", "limit": 1000}
            if cur:
                q["cursor"] = cur
            r = kget("/markets", q) or {}
            for m in r.get("markets", []):
                rows.append({"series": s, "ticker": m["ticker"], "event": m["event_ticker"], "close": m["close_time"],
                             "settle_ts": m.get("settlement_ts"), "result": m.get("result"), "vol": float(m.get("volume_fp") or 0),
                             "value": m.get("expiration_value")})
            cur = r.get("cursor")
            if not cur or not r.get("markets"):
                break
    d = pd.DataFrame(rows)
    d["close"] = pd.to_datetime(d["close"], utc=True)
    d["settle_ts"] = pd.to_datetime(d["settle_ts"], utc=True)
    return d[d.result.isin(["yes", "no"])]


def run() -> None:
    m = markets()
    m = m[m.close >= pd.Timestamp("2026-09-01", tz="UTC")]
    m.to_csv(R / "portwatch_markets.csv", index=False)
    out = []
    for (ev, cl), g in m.groupby(["event", "close"]):
        day = cl.strftime("%Y-%m-%d")
        lo = cl - pd.Timedelta(hours=30)
        tape = {tk: trades(tk, lo, cl + pd.Timedelta(minutes=1)) for tk in g.ticker[g.vol > 0]}
        # T_pub
        src, t_pub = "none", None
        if day in EDIT:
            src, t_pub = "edit", pd.Timestamp(EDIT[day])
        else:
            cands = []
            for tk, tr in tape.items():
                if tr.empty:
                    continue
                res = g.set_index("ticker").loc[tk, "result"]
                p = tr["yes"] if res == "yes" else 1 - tr["yes"]
                tr = tr.assign(p=p)
                for i in np.where(tr.p >= 0.97)[0]:
                    t = tr.t.iloc[i]
                    prior = tr[(tr.t < t) & (tr.t >= t - pd.Timedelta(hours=6))]
                    if len(prior) and (prior.p * prior["size"]).sum() / prior["size"].sum() < 0.80:
                        cands.append(t)
                        break
            if cands:
                src, t_pub = "onset", min(cands)
        for _, r in g.iterrows():
            row = {"series": r.series, "event": ev, "ticker": r.ticker, "close": cl, "result": r.result, "vol": r.vol,
                   "t_pub_src": src, "t_pub": t_pub}
            if t_pub is not None and t_pub < cl:
                tr = tape.get(r.ticker, pd.DataFrame(columns=["t", "yes", "size", "taker"]))
                for dl in (10, 60, 300):
                    mm = release_metrics(tr, r.result, t_pub, cl, delta_s=dl)
                    row.update({f"{k}_d{dl}": v for k, v in mm.items()})
            out.append(row)
    d = pd.DataFrame(out)
    d.to_csv(R / "portwatch_rows.csv", index=False)
    summarize(d)


def summarize(d: pd.DataFrame) -> None:
    d = d[d.t_pub.notna()].copy()
    d["t_pub"] = pd.to_datetime(d.t_pub, utc=True)
    d["close"] = pd.to_datetime(d.close, utc=True)
    d = d[d.t_pub < d.close]
    rel = d.groupby(["event", "t_pub_src"]).agg(C=("C_d60", "sum"), K=("K_d60", "sum"), W=("W_min_d60", "max"),
                                                C10=("C_d10", "sum"), C300=("C_d300", "sum"), maker=("maker_C_d60", "sum"),
                                                window_min=("close", "first")).reset_index()
    tp = d.groupby("event").t_pub.first()
    rel["window_min"] = [(pd.Timestamp(c) - tp[e]) / pd.Timedelta(minutes=1) for e, c in zip(rel.event, rel.window_min)]
    rel.to_csv(R / "portwatch_releases.csv", index=False)
    print(rel.sort_values("event").to_string())
    s = {}
    for src in ("edit", "onset", "all"):
        x = rel if src == "all" else rel[rel.t_pub_src == src]
        s[src] = {"n_rel": int(len(x)), "C_mean_ci90": boot_mean(x.C), "W_median_ci90": boot_median(x.W),
                  "K_sum": float(x.K.sum()), "C_sum": float(x.C.sum())}
    (R / "portwatch_summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps(s, indent=1, default=str))




def sweep() -> None:
    """POST-HOC descriptive (not pre-registered): per Tuesday, the 'sweep' = every taker buy of the winning side at
    net >= 1c from (earliest event onset that Tuesday - 10 min) to close, across all six series; plus the burst start
    (first 2-min bin with >= 200 contracts of such buys). Shows what the fastest taker collected each week."""
    m = pd.read_csv(R / "portwatch_markets.csv", parse_dates=["close"])
    rows = pd.read_csv(R / "portwatch_rows.csv")
    rows["close"] = pd.to_datetime(rows.close, utc=True, format="mixed")
    rows["t_pub"] = pd.to_datetime(rows.t_pub, utc=True, format="mixed")
    m["close"] = pd.to_datetime(m.close, utc=True, format="mixed")
    out = []
    for day, g in m.groupby(m.close.dt.date):
        cl = g.close.max()
        ons = rows[(rows.close.dt.date == day) & rows.t_pub.notna()].t_pub
        if ons.empty:
            out.append({"tuesday": str(day), "close": cl, "first_onset": None})
            continue
        t0 = ons.min() - pd.Timedelta(minutes=10)
        buys = []
        for _, r in g[g.vol > 0].iterrows():
            tr = trades(r.ticker, r.close - pd.Timedelta(hours=30), r.close + pd.Timedelta(minutes=1))
            if tr.empty:
                continue
            p = tr["yes"] if r.result == "yes" else 1 - tr["yes"]
            w = tr.assign(p=p, series=r.series)
            w = w[(w.t >= t0) & (w.t < r.close) & (w.taker == r.result)]
            w = w.assign(net=1 - w.p - w.p.map(fee))
            buys.append(w[w.net >= 0.01])
        b = pd.concat(buys) if buys else pd.DataFrame(columns=["t", "size", "net"])
        bins = b.groupby(b.t.dt.floor("2min"))["size"].sum() if len(b) else pd.Series(dtype=float)
        burst = bins[bins >= 200].index.min() if (bins >= 200).any() else None
        out.append({"tuesday": str(day), "close": cl, "first_onset": ons.min(), "burst_start": burst,
                    "sweep_C": float((b["size"] * b.net).sum()), "sweep_K": float(b["size"].sum()),
                    "C_first_10min_of_burst": float((b[(b.t >= burst) & (b.t < burst + pd.Timedelta(minutes=10))].eval("size*net")).sum()) if burst is not None else 0.0,
                    "minutes_burst_to_close": (cl - burst) / pd.Timedelta(minutes=1) if burst is not None else None})
    d = pd.DataFrame(out)
    d.to_csv(R / "portwatch_sweep_posthoc.csv", index=False)
    print(d.to_string())


if __name__ == "__main__":
    {"run": run, "sweep": sweep}[sys.argv[1]]()
