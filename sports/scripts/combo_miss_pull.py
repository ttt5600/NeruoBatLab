"""One-leg-miss parlays (KXMVECROSSCATEGORY-1MISS): sample traded markets by creation time, with legs and same-minute leg quotes.
Plan: notes/combo_miss.md. Never requests creation times 2026-12-07 .. 2026-12-24 (reserved window). Results go to <key>.res, apart from prices.
usage: combo_miss_pull.py [extra]    (extra = the amendment: more windows, cross-game combos only)  (public GETs through combo_pull.get: throttled, none at 03-06Z or in minutes :00-:09)
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_build import leg_info  # noqa: E402
from combo_pull import get  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "combo_miss"
UTC = dt.timezone.utc
S = "KXMVECROSSCATEGORY-1MISS"
LAG = 15 * 60


def ts(s):
    return int(dt.datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp())


def windows():
    rng = np.random.default_rng(20261226)
    w = [(ts("2026-12-25T00:00") + 3600 * h + 60 * int(rng.integers(10, 58)), 90) for h in range(35)]
    w = [w[i] for i in rng.permutation(len(w))]
    return w + [(ts("2026-12-03T19:00") + 6 * 3600 * i, 6 * 3600) for i in range(12)] + [(ts("2026-12-07T00:00") - 5 * 3600, 5 * 3600)]


def extra_windows():
    rng = np.random.default_rng(20261227)
    w = [(ts("2026-12-25T00:00") + 3600 * h + int(x), 90) for h in range(35) for x in rng.integers(0, 3510, 6)]
    return [w[i] for i in rng.permutation(len(w))]


def cross_game(m):
    g = [leg_info(x["event_ticker"])[1] for x in m.get("mve_selected_legs") or []]
    return 2 <= len(g) <= 10 and None not in g and len(set(g)) == len(g)


def listing(t0, dur):
    ms, cur = [], None
    while True:
        d = get("/markets", {"series_ticker": S, "limit": 1000, "min_created_ts": t0, "max_created_ts": t0 + dur - 1,
                             **({"cursor": cur} if cur else {})}) or {}
        ms += d.get("markets", [])
        cur = d.get("cursor")
        if not cur or not d.get("markets"):
            return ms


def quotes(legs, me, lo=None):
    """state of each leg at the minute ending `me`: [end, bid lo/hi/close, ask lo/hi/close]; earlier end = carried forward"""
    out = {}
    steps = [(me - 60, me, 1, 100), (me - 95 * 60, me, 1, 100), (me - 160 * 3600, me - 60, 60, 60)]
    for a, b, iv, per in steps:
        todo = [x for x in legs if x not in out]
        for j in range(0, len(todo), per):
            q = get("/markets/candlesticks", {"market_tickers": ",".join(todo[j:j + per]), "start_ts": a, "end_ts": b, "period_interval": iv}) or {"markets": []}
            for m in q["markets"]:
                c = [c for c in m["candlesticks"] if c["end_period_ts"] <= me and c["yes_bid"].get("close_dollars")]
                if c:
                    c = max(c, key=lambda z: z["end_period_ts"])
                    y, n = c["yes_bid"], c["yes_ask"]
                    out[m["market_ticker"]] = [c["end_period_ts"], y["low_dollars"], y["high_dollars"], y["close_dollars"], n["low_dollars"], n["high_dollars"], n["close_dollars"]]
    return out


def main(extra=False):
    raw = OUT / ("raw_extra" if extra else "raw")
    raw.mkdir(parents=True, exist_ok=True)
    for i, (t0, dur) in enumerate(extra_windows() if extra else windows()):
        f = raw / f"{t0}.json"
        if f.exists():
            continue
        if t0 + dur > dt.datetime.now(UTC).timestamp() - 1200:      # needs its trades and the 15-minute markout
            print("not over yet, skipped", t0, flush=True)
            continue
        ms = listing(t0, dur)
        assert all(not ("2026-12-07" <= m["created_time"][:10] <= "2026-12-24") for m in ms)
        v = [m for m in ms if float(m.get("volume_fp") or 0) > 0 and (not extra or cross_game(m))]
        rows, res = [], {}
        for m in v:
            tr = (get("/markets/trades", {"ticker": m["ticker"], "limit": 1000}) or {}).get("trades", [])
            if not tr:
                continue
            x = min(tr, key=lambda z: z["created_time"])
            rows.append(dict(ticker=m["ticker"], created=m["created_time"], ts=x["created_time"], n=x["count_fp"], P=x["yes_price_dollars"], taker=x["taker_outcome_side"],
                             block=x["is_block_trade"], n_trades=len(tr), miss=m.get("allowed_leg_misses"),
                             legs=[[g["market_ticker"], g["event_ticker"], g["side"]] for g in m.get("mve_selected_legs") or []]))
            res[m["ticker"]] = [m.get("status"), m.get("result"), m.get("settlement_value_dollars"), m.get("settlement_ts")]
        by = {}
        for r in rows:
            t = dt.datetime.fromisoformat(r["ts"].replace("Z", "+00:00")).timestamp()
            r["me"] = int(t - t % 60 + 60)
            if len(r["legs"]) <= 10:
                by.setdefault(r["me"], set()).update(g[0] for g in r["legs"])
        q0 = {str(me): quotes(sorted(l), me) for me, l in by.items()}
        q15 = {str(me): quotes(sorted(l), me + LAG) for me, l in by.items() if me + LAG < dt.datetime.now(UTC).timestamp()}
        (raw / f"{t0}.res").write_text(json.dumps(res))
        f.write_text(json.dumps(dict(t0=t0, dur=dur, n_created=len(ms), rows=rows, q0=q0, q15=q15)))
        print(dt.datetime.now(UTC).isoformat(timespec="seconds"), i, dt.datetime.fromtimestamp(t0, UTC).isoformat()[:16], "created", len(ms), "traded", len(rows), "minutes", len(by), flush=True)


if __name__ == "__main__":
    main("extra" in sys.argv)
