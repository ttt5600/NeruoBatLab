"""GS1 FIT-window pulls (agent gs1_fit; notes/state_gas.md). Read-only public GETs through kx_throttle.

    gs1_pull.py settle  --max-day 26DEC14   # 50 GETs: finalized markets of the 50 state series, close <= max-day 23:59Z
    gs1_pull.py candles                      # ~2.5 batch GETs per FIT date: hourly candles ending in [t-24h, t], t = 14:00Z D-1
    gs1_pull.py rb                           # RB=F daily bars (Yahoo), dated <= last FIT date - 2

TEST guard: every pull is bounded by the last FIT date; any event dated later is dropped before it is written or printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from kx_throttle import kget  # noqa: E402

OUT = ROOT / "results" / "state_gas"
STATES = ("AK AL AR AZ CA CO CT DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ NM NV NY OH OK "
          "OR PA RI SC SD TN TX UT VA VT WA WI WV WY").split()
KEEP = ("ticker event_ticker status result expiration_value open_time close_time settlement_ts volume_fp open_interest_fp").split()


def day(s: str) -> datetime:
    return datetime.strptime(s.title(), "%y%b%d").replace(tzinfo=timezone.utc)


def quiet_ok() -> None:
    n = datetime.now(timezone.utc)
    if 3 <= n.hour < 6 or n.minute < 10:
        sys.exit(f"{n:%H:%M}Z is a no-pull window (03-06Z or :00-:09)")


def settle(max_day: str) -> None:
    quiet_ok()
    cap = day(max_day)
    hi = int((cap + timedelta(days=1)).timestamp()) - 1
    rows, drop = [], 0
    for st in STATES:
        cur = None
        while True:
            p = {"series_ticker": f"KXAAAGASCD{st}", "limit": 1000, "max_close_ts": hi}
            if cur:
                p["cursor"] = cur
            r = kget("/markets", p) or {}
            for m in r.get("markets") or []:
                if day(m["event_ticker"].split("-")[1]) > cap:
                    drop += 1
                    continue
                rows.append({"state": st, **{k: m.get(k) for k in KEEP}})
            cur = r.get("cursor")
            if not cur:
                break
    (OUT / "gs1_settle.json").write_text(json.dumps(rows))
    print(f"{len(rows)} markets, {len({r['event_ticker'] for r in rows})} events, later-than-cap dropped {drop}")


def candles() -> None:
    quiet_ok()
    fit = json.loads((OUT / "gs1_fit_dates.json").read_text())["fit_dates"]
    rows = json.loads((OUT / "gs1_settle.json").read_text())
    f = open(OUT / "gs1_candles.jsonl", "w")
    n = 0
    for d in fit:
        tk = sorted(r["ticker"] for r in rows if r["event_ticker"].split("-")[1] == d)
        t = int((day(d) - timedelta(days=1) + timedelta(hours=14)).timestamp())
        got = 0
        for i in range(0, len(tk), 100):
            j = kget("/markets/candlesticks", {"market_tickers": ",".join(tk[i:i + 100]), "start_ts": t - 86400, "end_ts": t,
                                               "period_interval": 60}) or {}
            n += 1
            for m in j.get("markets") or []:
                cs = [c for c in m.get("candlesticks") or [] if c["end_period_ts"] <= t]
                got += bool(cs)
                f.write(json.dumps({"day": d, "t": t, "ticker": m["market_ticker"], "candles": cs}) + "\n")
        print(d, len(tk), "tickers,", got, "with a candle <= t", flush=True)
    f.close()
    print("GETs", n)


def rb() -> None:
    import yfinance as yf
    fit = json.loads((OUT / "gs1_fit_dates.json").read_text())["fit_dates"]
    end = day(fit[-1]) - timedelta(days=1)          # yfinance end is exclusive -> last bar <= D-2
    df = yf.download("RB=F", start="2026-10-15", end=end.strftime("%Y-%m-%d"), interval="1d", auto_adjust=False, progress=False)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
    df.to_csv(OUT / "gs1_rb.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["settle", "candles", "rb"])
    ap.add_argument("--max-day", default="26DEC14")
    a = ap.parse_args()
    {"settle": lambda: settle(a.max_day), "candles": candles, "rb": rb}[a.cmd]()
