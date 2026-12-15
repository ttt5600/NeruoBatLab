"""kfg_port A2: close quote for tickers whose event candles are gone (behind /historical/cutoff): per-ticker
/historical/markets/{t}/candlesticks over [start-7h, start] (minutes with trades only) -> last candle ending <= start.
Read-only, guarded (kfp_census.kget). usage: kfp_fetch_hist_close.py TICKERS.parquet(ticker,start_utc) OUT.jsonl"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kfp_census import kget
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

def px(c, k):
    v = c.get(k) or {}
    return v.get("close_dollars", v.get("close"))

if __name__ == "__main__":
    tk, outf = pd.read_parquet(sys.argv[1]), Path(sys.argv[2])
    done = {json.loads(l)["ticker"] for l in outf.open()} if outf.exists() else set()
    with outf.open("a") as f:
        for r in tk.itertuples():
            if r.ticker in done: continue
            st = int((pd.Timestamp(r.start_utc) - EPOCH) // pd.Timedelta(seconds=1))
            j = kget(f"/historical/markets/{r.ticker}/candlesticks", {"start_ts": st - 7 * 3600, "end_ts": st, "period_interval": 1}) or {}
            cs = [c for c in (j.get("candlesticks") or []) if int(c["end_period_ts"]) <= st]
            q = None
            if cs:
                c = max(cs, key=lambda c: int(c["end_period_ts"]))
                q = {"ask": px(c, "yes_ask"), "bid": px(c, "yes_bid"), "end": int(c["end_period_ts"]), "n_candles": len(cs)}
            f.write(json.dumps({"ticker": r.ticker, "start": st, "qc": q}) + "\n"); f.flush()
    print("done", len(tk))
