"""Pull every KXRFQHIGH / KXRFQLOW market from Kalshi's DEMO environment (public GET, no key) to learn the settlement convention.
Demo prices mean nothing; `expiration_value` of settled markets is the settled temperature, which is what we want.
usage: cvt_demo.py  -> ~/.claude/quant-sports/data/cover_temp/demo_markets.parquet"""
import time, requests, pandas as pd
from pathlib import Path
B = "https://external-api.demo.kalshi.co/trade-api/v2"; D = Path.home() / ".claude/quant-sports/data/cover_temp"
KEEP = ["ticker", "event_ticker", "status", "result", "expiration_value", "strike_type", "floor_strike", "cap_strike", "open_time", "created_time",
        "close_time", "settlement_ts", "volume_fp", "last_price_dollars", "rules_primary", "rules_secondary"]
if __name__ == "__main__":
    out = []; s = requests.Session()
    for ser in ("KXRFQHIGH", "KXRFQLOW"):
        cur = ""; n = 0
        while True:
            r = s.get(f"{B}/markets", params=dict(series_ticker=ser, limit=1000, **({"cursor": cur} if cur else {})), timeout=60)
            if r.status_code != 200: print("HTTP", r.status_code, r.text[:200]); time.sleep(5); n += 1; assert n < 8; continue
            j = r.json(); m = j["markets"]; out += [dict(series=ser, **{k: x.get(k) for k in KEEP}) for x in m]; cur = j.get("cursor") or ""
            print(ser, len(m), len(out), flush=True); time.sleep(.6)
            if not cur or not m: break
    d = pd.DataFrame(out); d.to_parquet(D / "demo_markets.parquet"); print(d.groupby(["series", "status", "result"]).size()); print(d[d.expiration_value.fillna("") != ""][["ticker", "expiration_value", "result", "close_time", "settlement_ts"]].head(20).to_string())
