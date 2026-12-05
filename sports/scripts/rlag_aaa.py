"""release_lag: AAA monthly min/max lock-in rungs (KXAAAGASMINM / KXAAAGASMAXM) -- stale fills between AAA's ~03:30 ET
daily print that decides a rung and Kalshi's early close of that rung (READ-ONLY public GETs).

T_pub rule (notes/release_lag.md, fixed before the tape was read): 03:30 ET on the first day d whose AAA print crosses
the strike (AAA(d) = KXAAAGASD expiration_value; exact 235/235 in gas_daily_v2). Sensitivity 05:00 ET.

  python rlag_aaa.py run -> results/release_lag/aaa_rows.csv, aaa_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402
from rlag_tape import R, boot_mean, boot_median, release_metrics, trades  # noqa: E402

ET = "America/New_York"


def aaa_daily() -> pd.Series:
    rows, cur = [], None
    while True:
        q = {"series_ticker": "KXAAAGASD", "status": "settled", "limit": 1000}
        if cur:
            q["cursor"] = cur
        r = kget("/markets", q) or {}
        rows += r.get("markets", [])
        cur = r.get("cursor")
        if not cur or not r.get("markets") or len(rows) > 6000:
            break
    v = {}
    for m in rows:
        ev = m["event_ticker"]  # KXAAAGASD-26NOV20
        try:
            day = pd.to_datetime(ev.split("-")[1], format="%y%b%d").date()
            v[day] = float(m["expiration_value"])
        except (ValueError, TypeError, KeyError):
            continue
    s = pd.Series(v).sort_index()
    s.to_csv(R / "aaa_daily_from_kalshi.csv")
    return s


def run() -> None:
    aaa = aaa_daily()
    print("AAA days", len(aaa), aaa.index.min(), aaa.index.max())
    out = []
    for s, kind in (("KXAAAGASMINM", "min"), ("KXAAAGASMAXM", "max")):
        ms = json.loads((R / "settled" / f"{s}.json").read_text())
        for m in ms:
            if m.get("result") != "yes":
                continue
            k = float(m["ticker"].rsplit("-", 1)[1])
            close = pd.Timestamp(m["close_time"])
            ev = m["event_ticker"]
            month_end = pd.to_datetime(ev.split("-")[1], format="%y%b%d").date()
            month_start = month_end.replace(day=1)
            days = aaa[(aaa.index >= month_start) & (aaa.index <= month_end)]
            hit = days[days < k] if kind == "min" else days[days > k]
            if hit.empty:
                out.append({"ticker": m["ticker"], "flag": "no_crossing_found"})
                continue
            d = hit.index[0]
            row = {"series": s, "ticker": m["ticker"], "strike": k, "cross_day": str(d), "aaa": float(hit.iloc[0]),
                   "prev_aaa": float(aaa[aaa.index < d].iloc[-1]) if (aaa.index < d).any() else None,
                   "close": close, "close_day_et": str(close.tz_convert(ET).date()), "vol": float(m["volume_fp"] or 0)}
            row["flag"] = "" if row["close_day_et"] == str(d) else "close_day_ne_cross_day"
            tr = trades(m["ticker"], pd.Timestamp(str(d) + " 00:00", tz=ET) - pd.Timedelta(hours=24), close + pd.Timedelta(minutes=1))
            for lab, hhmm in (("0330", "03:30"), ("0500", "05:00")):
                t_pub = pd.Timestamp(f"{d} {hhmm}", tz=ET).tz_convert("UTC")
                row[f"t_pub_{lab}"] = t_pub
                row[f"window_min_{lab}"] = (close - t_pub) / pd.Timedelta(minutes=1)
                for dl in (10, 60, 300):
                    mm = release_metrics(tr, "yes", t_pub, close, delta_s=dl)
                    row.update({f"{kk}_{lab}_d{dl}": vv for kk, vv in mm.items()})
            out.append(row)
    d = pd.DataFrame(out)
    d.to_csv(R / "aaa_rows.csv", index=False)
    ok = d[d.get("flag", "") != "no_crossing_found"]
    cols = ["ticker", "strike", "prev_aaa", "aaa", "cross_day", "close_day_et", "flag", "window_min_0330", "C_0330_d60",
            "K_0330_d60", "W_min_0330_d60", "pre_vw_0330_d60", "post_vw_0330_d60", "maker_C_0330_d60", "C_0500_d60"]
    print(ok[[c for c in cols if c in ok]].to_string())
    s = {"n_rungs": int(len(ok)), "C_mean_ci90_0330_d60": boot_mean(ok.C_0330_d60), "C_sum_0330_d60": float(ok.C_0330_d60.sum()),
         "C_sum_0330_d10": float(ok.C_0330_d10.sum()), "C_sum_0330_d300": float(ok.C_0330_d300.sum()),
         "C_sum_0500_d60": float(ok.C_0500_d60.sum()), "W_median_ci90_0330_d60": boot_median(ok.W_min_0330_d60),
         "window_median_min": float(ok.window_min_0330.median()), "K_sum_0330_d60": float(ok.K_0330_d60.sum())}
    (R / "aaa_summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps(s, indent=1, default=str))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
