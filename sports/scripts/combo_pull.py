"""Sample Kalshi combo (KXMVE*) trades in random 5 s slices, with legs, same-minute leg quotes and (separate file) results.

usage: combo_pull.py dev|size  [--dry]
  dev : 2026-11-09..12-06, trades + combo legs + leg 1-min candles; results go to outcomes.parquet and are NOT read here
  size: 2026-12-07..12-24 (sealed), trades only -- no legs, no results
Public GETs only, through kx_throttle; self-limited to ~1.5 req/s; no calls 03:00-06:00Z or in minutes :00-:09.
"""
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "combo_seller"
SELF_GAP = 0.60
UTC = dt.timezone.utc
_last = [0.0]


def get(path, params):
    while True:
        n = dt.datetime.now(UTC)
        if 3 <= n.hour < 6 or n.minute < 10:
            time.sleep(20)
            continue
        break
    w = _last[0] + SELF_GAP - time.time()
    if w > 0:
        time.sleep(w)
    _last[0] = time.time()
    return kget(path, params)


def slices(d0, d1, seed):
    rng = np.random.default_rng(seed)
    t = dt.datetime.fromisoformat(d0).replace(tzinfo=UTC)
    end = dt.datetime.fromisoformat(d1).replace(tzinfo=UTC) + dt.timedelta(days=1)
    out = []
    while t < end:
        m, s = int(rng.integers(0, 60)), int(rng.integers(2, 51))
        out.append(int((t + dt.timedelta(minutes=m, seconds=s)).timestamp()))
        t += dt.timedelta(hours=1)
    # visit in random order so a partial pull is still a uniform sample of the window
    return [out[i] for i in rng.permutation(len(out))]


def pull(mode):
    d0, d1, seed = ("2026-11-09", "2026-12-06", 20261225) if mode == "dev" else ("2026-12-07", "2026-12-24", 20261226)
    raw = OUT / f"raw_{mode}"
    raw.mkdir(parents=True, exist_ok=True)
    todo = slices(d0, d1, seed)
    if mode == "size":
        todo = todo[:120]  # random 120 of the 432 hours: enough for a flow estimate
    for i, t0 in enumerate(todo):
        f = raw / f"{t0}.json"
        if f.exists():
            continue
        tr, cur, pages = [], None, 0
        ntot = 0
        while True:
            p = {"limit": 1000, "min_ts": t0, "max_ts": t0 + 4}
            if cur:
                p["cursor"] = cur
            r = get("/markets/trades", p)
            ntot += len(r["trades"])
            tr += [x for x in r["trades"] if x["ticker"].startswith("KXMVE")]
            cur = r.get("cursor")
            pages += 1
            if not cur or pages > 30:
                break
        rec = {"t0": t0, "n_all_trades": ntot, "trades": [
            [x["ticker"], x["created_time"], x["count_fp"], x["yes_price_dollars"], x["taker_outcome_side"], x["is_block_trade"]]
            for x in tr]}
        res = {}
        if mode == "dev":
            tk = sorted({x["ticker"] for x in tr})
            mk = {}
            for j in range(0, len(tk), 100):
                q = get("/markets", {"tickers": ",".join(tk[j:j + 100]), "limit": 1000}) or {"markets": []}
                for m in q["markets"]:
                    mk[m["ticker"]] = {
                        "legs": [[l["market_ticker"], l["event_ticker"], l["side"]] for l in m.get("mve_selected_legs") or []],
                        "miss": m.get("allowed_leg_misses"), "created": m.get("created_time")}
                    res[m["ticker"]] = [m.get("status"), m.get("result"), m.get("settlement_value_dollars"),
                                        m.get("settlement_ts")]
            # quotes only for combos of 2-10 legs (longer ones double the leg count for ~20% of premium)
            legs = sorted({l[0] for m in mk.values() if len(m["legs"]) <= 10 for l in m["legs"]})
            mstart = t0 - t0 % 60
            me = mstart + 60
            cd = {}  # leg -> [end_ts of the candle used, bid lo/hi/close, ask lo/hi/close]; end_ts < me = carried forward

            def grab(tks, start, end, iv, per):
                for j in range(0, len(tks), per):
                    q = get("/markets/candlesticks", {"market_tickers": ",".join(tks[j:j + per]), "start_ts": start,
                                                      "end_ts": end, "period_interval": iv}) or {"markets": []}
                    for m in q["markets"]:
                        best = None
                        for c in m["candlesticks"]:
                            e = c["end_period_ts"]
                            if e <= me and (best is None or e > best["end_period_ts"]) and c["yes_bid"].get("close_dollars"):
                                best = c
                        if best is not None:
                            b, a, e = best["yes_bid"], best["yes_ask"], best["end_period_ts"]
                            cd[m["market_ticker"]] = [e, b["low_dollars"], b["high_dollars"], b["close_dollars"],
                                                      a["low_dollars"], a["high_dollars"], a["close_dollars"]]

            # no candle in a minute = bid and ask unchanged (578/578 gaps: next open == previous close), so carry forward
            grab(legs, mstart, me, 1, 100)
            grab([x for x in legs if x not in cd], me - 95 * 60, me, 1, 100)
            grab([x for x in legs if x not in cd], me - 160 * 3600, me - 60, 60, 60)
            rec["markets"], rec["candles"], rec["minute_end"] = mk, cd, mstart + 60
            (raw / f"{t0}.res").write_text(json.dumps(res))  # outcomes kept apart; not opened before the prereg is final
        f.write_text(json.dumps(rec))
        if i % 10 == 0:
            print(dt.datetime.now(UTC).isoformat(timespec="seconds"), mode, i, "/", len(todo), "trades", len(tr),
                  "mkts", len(rec.get("markets", {})), "legs", len(rec.get("candles", {})), flush=True)


if __name__ == "__main__":
    pull(sys.argv[1])
