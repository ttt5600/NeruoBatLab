"""GS1 description on FIT: size and price at the real logged asks (agent gs1_fit; notes/state_gas.md choice 17).

    ../.venv_quant/bin/python scripts/gs1_depth.py
Reads the deployed book log, `am` slot only, and drops every event dated after the last FIT date while reading.
A YES ask at a is a resting NO bid at 1-a, and the reverse.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gs1_fit import B, OUT, cluster_ci, day  # noqa: E402

LOG = Path.home() / ".claude/quant-sports/data/kx_forward/state_gas_books.jsonl.gz"


def main():
    fit = {x: day(x) for x in json.loads((OUT / "gs1_fit_dates.json").read_text())["fit_dates"]}
    rows = {}
    with gzip.open(LOG, "rt") as f:
        for l in f:
            r = json.loads(l)
            e = r["event"].split("-")[1]
            if e not in fit or r["slot"] != "am" or not r["book_ok"]:
                continue
            t = fit[e] - pd.Timedelta(days=1) + pd.Timedelta(hours=14)
            lag = (pd.Timestamp(r["ts"]) - t).total_seconds() / 60
            if not 0 <= lag <= 240:                 # the am snapshot of D-1 itself, not an earlier or later day's
                continue
            k = (fit[e], r["state"], r["bucket"])
            if k not in rows or lag < rows[k]["lag"]:
                rows[k] = {"lag": lag, "yes": sorted(r["yes_book"], reverse=True), "no": sorted(r["no_book"], reverse=True)}
    bt = pd.read_parquet(OUT / "gs1_bets_lodo.parquet")
    out = []
    for _, x in bt.iterrows():
        k = (x.d.to_pydatetime(), x.state, x.bucket)
        o = {"has_book": k in rows}
        if o["has_book"]:
            bk = rows[k]
            opp = bk["no"] if x.side == "YES" else bk["yes"]
            asks = [(round(1 - p, 4), q) for p, q in opp]                           # best (lowest) ask first
            o["lag_min"] = bk["lag"]
            if asks:
                a, q = asks[0]
                fee = 0.07 * a * (1 - a)
                o.update(log_ask=a, log_size=q, log_usd=q * a, size_at_candle_ask=sum(q for p, q in asks if p <= x["ask"] + 1e-9),
                         log_edge=x.p - a - fee, log_pnl=(1 / (a + fee) if x.won else 0.0) - 1 if a < 1 else np.nan)
        out.append(o)
    z = pd.concat([bt.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    z.to_parquet(OUT / "gs1_bets_depth.parquet")
    h = z[z.has_book & z.log_ask.notna()]
    still = h[(h.log_edge >= 0.05) & h.log_ask.between(0.03, 0.97)]
    q = lambda s: {k: round(float(s.quantile(v)), 1) for k, v in (("p10", .1), ("median", .5), ("p90", .9))}      # noqa: E731
    rep = {"bets": len(z), "bet_dates": int(z.d.nunique()), "with_logged_am_book": len(h), "dates_with_logged_book": int(h.d.nunique()),
           "snapshot_lag_min_after_14Z": {str(d.date()): round(float(v), 1) for d, v in h.groupby("d").lag_min.first().items()},
           "contracts_at_best_logged_ask": q(h.log_size), "usd_at_best_logged_ask": q(h.log_usd),
           "contracts_at_or_below_candle_ask": q(h.size_at_candle_ask), "share_candle_ask_still_there": float((h.size_at_candle_ask > 0).mean()),
           "still_a_gs1_bet_at_logged_ask": len(still),
           "roi_at_logged_ask": cluster_ci(still.log_pnl, still.d) if still.d.nunique() > 1 else None,
           "roi_all_bets_ex_best_date": float(z[z.d != z.groupby("d").pnl.sum().idxmax()].pnl.mean()),
           "best_date": str(z.groupby("d").pnl.sum().idxmax().date())}
    P = pd.read_parquet(OUT / "gs1_panel.parquet")
    P = P[P.scored]
    spr = P[[f"ask_{b}" for b in B]].to_numpy() - P[[f"bid_{b}" for b in B]].to_numpy()
    rep["state_days_with_any_bucket_spread_le_5c"] = {str(d.date()): int(v) for d, v in pd.Series((spr <= 0.0501).any(1)).groupby(P.d.to_numpy()).sum().items()}
    (OUT / "gs1_depth_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
