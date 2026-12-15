"""kfg_port: event-level 1-min candles for a Kalshi series, one call per event over [start-7h, start]:
q_T = last candle ending <= T (= start - 60 min), q_close = last candle ending <= start (for CLV). Read-only, restartable;
guard: never 03:00-06:00Z, waits out minutes :00-:09, <= 1 req/s (kfp_census.kget).
usage: kfp_fetch_ev.py SERIES EVENTS.parquet OUT.jsonl     (EVENTS.parquet: event_ticker, start_utc; caller filters to DEV)"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kfp_census import kget
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

def last_le(cs, t):
    cs = [c for c in cs if int(c["end_period_ts"]) <= t]
    if not cs: return None
    c = max(cs, key=lambda c: int(c["end_period_ts"]))
    g = lambda k: (c.get(k) or {}).get("close_dollars")
    return {"ask": g("yes_ask"), "bid": g("yes_bid"), "end": int(c["end_period_ts"])}

if __name__ == "__main__":
    s, evf, outf = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    ev = pd.read_parquet(evf)
    done = {json.loads(l)["event"] for l in outf.open()} if outf.exists() else set()
    with outf.open("a") as f:
        for i, r in enumerate(ev.itertuples()):
            if r.event_ticker in done: continue
            st = int((pd.Timestamp(r.start_utc) - EPOCH) // pd.Timedelta(seconds=1)); T = st - 3600
            j = kget(f"/series/{s}/events/{r.event_ticker}/candlesticks", {"start_ts": st - 7 * 3600, "end_ts": st, "period_interval": 1}) or {}
            qT, qC = {}, {}
            for tk, cs in zip(j.get("market_tickers") or [], j.get("market_candlesticks") or []):
                qT[tk] = last_le(cs, T); qC[tk] = last_le(cs, st)
            f.write(json.dumps({"event": r.event_ticker, "T": T, "start": st, "q": qT, "qc": qC}) + "\n"); f.flush()
            if i % 25 == 0: print(i, r.event_ticker, len(qT), flush=True)
    print("done", s)
