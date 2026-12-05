"""release_lag: ONSET-anchored staleness for families without verified publication timestamps (READ-ONLY).

Onset rule (notes/release_lag.md, fixed before these tapes were read): the first trade at a decided price (winning side
>= .97) in a market whose winning-side VW price over the prior 6 h was < .80. The real publication is at or before the
onset if the market reacts to the page, so W and C below are LOWER bounds on post-publication staleness; but if traders
react to a faster/other source, fills right after onset are NOT riskless -> LEAD at most, never a pass, without T_pub.

Modes:
  lockin : YES markets that closed EARLY (close < the event's latest close) -- decided by a publication, closed by Kalshi.
  event  : every market of an event closing at its scheduled time (winner-take-all reveal, e.g. Billboard Sunday);
           event onset = earliest market onset.

  python rlag_onset.py KXYTVIEWSW:lockin KXYTVIEWSHIGH:lockin KXTOPALBUM:event ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlag_tape import R, boot_mean, boot_median, release_metrics, trades  # noqa: E402

LOOK_H = 30


def onset(tr: pd.DataFrame, result: str):
    if tr.empty:
        return None
    p = tr["yes"] if result == "yes" else 1 - tr["yes"]
    tr = tr.assign(p=p)
    for i in np.where(tr.p.values >= 0.97)[0]:
        t = tr.t.iloc[i]
        prior = tr[(tr.t < t) & (tr.t >= t - pd.Timedelta(hours=6))]
        if len(prior) and prior["size"].sum() > 0 and (prior.p * prior["size"]).sum() / prior["size"].sum() < 0.80:
            return t
    return None


def run(series: str, mode: str) -> pd.DataFrame:
    m = pd.DataFrame(json.loads((R / "settled" / f"{series}.json").read_text()))
    m = m[m.result.isin(["yes", "no"])].copy()
    m["close"] = pd.to_datetime(m.close_time, utc=True)
    m["vol"] = pd.to_numeric(m.volume_fp, errors="coerce").fillna(0)
    m = m[(m.vol > 0) & (m.close >= pd.Timestamp("2026-09-01", tz="UTC"))]
    rows = []
    if mode == "lockin":
        last = m.groupby("event_ticker").close.transform("max")
        sel = m[(m.result == "yes") & (m.close < last - pd.Timedelta(minutes=30))]
        for _, r in sel.iterrows():
            tr = trades(r.ticker, r.close - pd.Timedelta(hours=LOOK_H), r.close + pd.Timedelta(minutes=1))
            t0 = onset(tr, "yes")
            row = {"series": series, "unit": r.ticker, "close": r.close, "onset": t0, "vol": r.vol}
            if t0 is not None:
                mm = release_metrics(tr, "yes", t0, r.close, 60)
                row.update(mm)
                row["window_min"] = (r.close - t0) / pd.Timedelta(minutes=1)
            rows.append(row)
    else:
        for ev, g in m.groupby("event_ticker"):
            cl = g.close.max()
            tapes = {r.ticker: (r.result, trades(r.ticker, cl - pd.Timedelta(hours=LOOK_H), cl + pd.Timedelta(minutes=1)))
                     for _, r in g.iterrows()}
            ons = [onset(tr, res) for res, tr in tapes.values()]
            ons = [o for o in ons if o is not None]
            row = {"series": series, "unit": ev, "close": cl, "onset": min(ons) if ons else None, "vol": g.vol.sum()}
            if ons:
                t0 = min(ons)
                tot = {"C": 0.0, "K": 0.0, "W_min": 0.0, "n_stale": 0, "maker_C": 0.0}
                for res, tr in tapes.values():
                    mm = release_metrics(tr, res, t0, cl, 60)
                    for k in ("C", "K", "n_stale", "maker_C"):
                        tot[k] += mm[k]
                    tot["W_min"] = max(tot["W_min"], mm["W_min"])
                row.update(tot)
                row["window_min"] = (cl - t0) / pd.Timedelta(minutes=1)
            rows.append(row)
    return pd.DataFrame(rows)


def main(args: list[str]) -> None:
    allr, summ = [], {}
    for a in args:
        s, mode = a.split(":")
        d = run(s, mode)
        allr.append(d)
        x = d[d.onset.notna()] if "onset" in d else d.iloc[0:0]
        span_days = (d.close.max() - d.close.min()) / pd.Timedelta(days=1) if len(d) > 1 else np.nan
        summ[s] = {"mode": mode, "units": int(len(d)), "with_onset": int(len(x)), "span_days": span_days,
                   "C_mean_ci90": boot_mean(x.C) if len(x) else None, "C_sum": float(x.C.sum()) if len(x) else 0.0,
                   "K_sum": float(x.K.sum()) if len(x) else 0.0,
                   "W_median_ci90": boot_median(x.W_min) if len(x) else None,
                   "window_median_min": float(x.window_min.median()) if len(x) else None,
                   "maker_C_sum": float(x.maker_C.sum()) if len(x) else 0.0,
                   "C_per_year": float(x.C.sum() / span_days * 365) if len(x) and span_days and span_days > 0 else None}
        print(s, json.dumps(summ[s], default=str), flush=True)
    out = pd.concat(allr, ignore_index=True)
    tag = "_".join(a.split(":")[0] for a in args)[:80]
    out.to_csv(R / f"onset_rows_{tag}.csv", index=False)
    (R / f"onset_summary_{tag}.json").write_text(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
