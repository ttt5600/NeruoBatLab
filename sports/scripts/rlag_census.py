"""release_lag step 1: census of Kalshi series that settle on a published source (READ-ONLY public GETs, kx_throttle).

  pull   -> results/release_lag/series_all.json (all series) + open_events.json (open events, nested markets)
  agg    -> results/release_lag/census_series.csv (one row per series with >= 1 open event)

No orders, no keys. Notes: sports/notes/release_lag.md.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results" / "release_lag"
R.mkdir(parents=True, exist_ok=True)


def pull() -> None:
    s = kget("/series", {"include_volume": "true"}) or {}
    ser = s.get("series", [])
    (R / "series_all.json").write_text(json.dumps(ser))
    print("series", len(ser))
    evs, cur = [], None
    while True:
        p = {"status": "open", "with_nested_markets": "true", "limit": 200}
        if cur:
            p["cursor"] = cur
        r = kget("/events", p) or {}
        evs += r.get("events", [])
        cur = r.get("cursor")
        if not cur or not r.get("events"):
            break
        if len(evs) % 4000 < 200:
            print("events", len(evs), flush=True)
    (R / "open_events.json").write_text(json.dumps(evs))
    print("open events", len(evs))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def agg() -> None:
    ser = {s["ticker"]: s for s in json.loads((R / "series_all.json").read_text())}
    evs = json.loads((R / "open_events.json").read_text())
    by = defaultdict(lambda: {"events": 0, "markets": 0, "vol24": 0.0, "oi": 0.0, "liq": 0.0, "two_sided": 0,
                              "closes": [], "rules": "", "spread": []})
    for e in evs:
        st = e.get("series_ticker")
        b = by[st]
        b["events"] += 1
        for m in e.get("markets") or []:
            b["markets"] += 1
            b["vol24"] += f(m.get("volume_24h_fp", m.get("volume_24h")))
            b["oi"] += f(m.get("open_interest_fp", m.get("open_interest")))
            b["liq"] += f(m.get("liquidity_dollars"))
            yb, ya = f(m.get("yes_bid_dollars")), f(m.get("yes_ask_dollars"))
            if yb > 0 and 0 < ya < 1:
                b["two_sided"] += 1
                b["spread"].append(ya - yb)
            if m.get("close_time"):
                b["closes"].append(m["close_time"])
            if not b["rules"]:
                b["rules"] = (m.get("rules_primary") or "")[:600]
    rows = []
    for st, b in by.items():
        s = ser.get(st, {})
        src = s.get("settlement_sources") or []
        cl = sorted(b["closes"])
        # close time-of-day in ET (approx: UTC-5) for the earliest open close
        tod = ""
        if cl:
            t = datetime.fromisoformat(cl[0].replace("Z", "+00:00"))
            tod = t.astimezone(timezone.utc).strftime("%H:%MZ")
        sp = sorted(b["spread"])
        rows.append({
            "series": st, "title": s.get("title", ""), "category": s.get("category", ""),
            "frequency": s.get("frequency", ""), "src_names": "; ".join(x.get("name", "") for x in src),
            "src_urls": "; ".join(x.get("url", "") for x in src), "open_events": b["events"], "open_markets": b["markets"],
            "vol24": b["vol24"], "oi": b["oi"], "two_sided": b["two_sided"],
            "med_spread": sp[len(sp) // 2] if sp else None, "first_close": cl[0] if cl else "", "first_close_tod": tod,
            "series_volume": f(s.get("volume_fp", s.get("volume"))), "rules": b["rules"].replace("\n", " "),
        })
    df = pd.DataFrame(rows).sort_values("vol24", ascending=False)
    df.to_csv(R / "census_series.csv", index=False)
    print(len(df), "series with open events")
    print(df.groupby("category")[["vol24", "oi"]].sum().sort_values("vol24", ascending=False).to_string())


if __name__ == "__main__":
    {"pull": pull, "agg": agg}[sys.argv[1]]()
