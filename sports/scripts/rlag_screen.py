"""release_lag step 1b: outcome-agnostic SHAPE screen of settled markets (READ-ONLY public GETs, kx_throttle).

Question per series: is the outcome already known when Kalshi stops trading? If the settlement source publishes BEFORE
close_time, the last traded prices of settled markets sit at 0/1 (contested-at-close share ~ 0). If the market closes
before publication, each event keeps ~1-3 contested rungs at close. This uses only last_price vs result (no trade tape,
no timing), so it cannot measure staleness; it only sorts series into "window possible" vs "closes before the print".

  python rlag_screen.py fetch   -> results/release_lag/settled/<SERIES>.json (one /markets page, status=settled)
  python rlag_screen.py agg     -> results/release_lag/screen.csv
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results" / "release_lag"
S = R / "settled"
S.mkdir(parents=True, exist_ok=True)
REC = {"daily", "weekly", "monthly", "quarterly", "hourly", "fifteen_min", "custom"}
SKIP_CAT = {"Sports", "Crypto", "Mentions", "Elections"}


def universe() -> pd.DataFrame:
    d = pd.read_csv(R / "census_series.csv")
    d = d[~d.category.isin(SKIP_CAT)]
    d = d[d.frequency.isin(REC) | ((d.frequency == "annual") & (d.vol24 > 5000))]
    return d


def fetch() -> None:
    d = universe()
    print("series to fetch", len(d), flush=True)
    for i, st in enumerate(d.series):
        p = S / f"{st}.json"
        if p.exists():
            continue
        r = kget("/markets", {"series_ticker": st, "status": "settled", "limit": 1000}) or {}
        ms = r.get("markets", [])
        keep = ["ticker", "event_ticker", "close_time", "settlement_ts", "expected_expiration_time", "occurrence_datetime",
                "last_price_dollars", "result", "volume_fp", "expiration_value", "strike_type", "can_close_early",
                "rules_secondary", "open_time"]
        out = [{k: m.get(k) for k in keep} for m in ms]
        for o in out[1:]:
            o["rules_secondary"] = None
        p.write_text(json.dumps(out))
        if i % 50 == 0:
            print(i, st, len(out), flush=True)


def ts(x):
    return pd.to_datetime(x, utc=True, errors="coerce")


def agg() -> None:
    d = universe().set_index("series")
    rows = []
    for st in d.index:
        p = S / f"{st}.json"
        if not p.exists():
            continue
        ms = json.loads(p.read_text())
        if not ms:
            rows.append({"series": st, "n_settled": 0})
            continue
        m = pd.DataFrame(ms)
        m["vol"] = pd.to_numeric(m.volume_fp, errors="coerce").fillna(0)
        m["last"] = pd.to_numeric(m.last_price_dollars, errors="coerce")
        m["y"] = (m.result == "yes").astype(float)
        m = m[m.result.isin(["yes", "no"])]
        if m.empty:
            rows.append({"series": st, "n_settled": 0})
            continue
        t = m[m.vol > 0]
        cont = t[(t["last"] >= 0.15) & (t["last"] <= 0.85)]
        wrong = t[((t["last"] >= 0.5) & (t.y == 0)) | ((t["last"] < 0.5) & (t.y == 1))]
        ct, sts = ts(m.close_time), ts(m.settlement_ts)
        lag_min = ((sts - ct) / pd.Timedelta(minutes=1)).median()
        ev = m.event_ticker.nunique()
        span_days = (ct.max() - ct.min()) / pd.Timedelta(days=1) if ev > 1 else np.nan
        rows.append({
            "series": st, "n_settled": len(m), "events": ev, "vol_settled": m.vol.sum(),
            "contested_per_event": len(cont) / ev, "wrong_side_last_share": len(wrong) / max(len(t), 1),
            "brier_last": float(((t["last"] - t.y) ** 2).mean()) if len(t) else np.nan,
            "settle_minus_close_min": lag_min, "events_per_30d": ev / span_days * 30 if span_days and span_days > 0 else np.nan,
            "close_tod_utc": ct.dt.strftime("%H:%M").mode().iloc[0] if len(ct.dropna()) else "",
            "rules_secondary": (ms[0].get("rules_secondary") or "")[:300].replace("\n", " "),
        })
    s = pd.DataFrame(rows).set_index("series").join(d[["title", "category", "frequency", "src_names", "vol24", "oi"]])
    s.to_csv(R / "screen.csv")
    print(len(s), "series screened;", int((s.n_settled > 0).sum()), "with settled markets")


if __name__ == "__main__":
    {"fetch": fetch, "agg": agg}[sys.argv[1]]()
