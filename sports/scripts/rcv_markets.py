"""Enumerate every KXRFQRAIN / KXRFQRAINHOURS market (compact rows). ~1000 markets per GET. Resumable by cursor file."""
import json, gzip, sys, time
from rcv_common import *
KEEP = ("ticker", "status", "result", "expiration_value", "volume_fp", "open_interest_fp", "last_price_dollars", "created_time", "open_time", "close_time",
        "settlement_ts", "floor_strike", "cap_strike", "strike_type", "title")
def main():
    ser = sys.argv[1]
    f = RAW / f"markets_{ser}.jsonl.gz"; cf = RAW / f"markets_{ser}.cursor"
    cur = cf.read_text() if cf.exists() else None
    n = nt = pg = 0; t0 = time.time()
    while True:
        p = {"series_ticker": ser, "limit": 1000}
        if cur: p["cursor"] = cur
        r = kget("/markets", p)
        ms = r["markets"]
        with gzip.open(f, "at") as g:
            for m in ms:
                g.write(json.dumps({k: m.get(k) for k in KEEP}) + "\n")
        n += len(ms); nt += sum(float(m.get("volume_fp") or 0) > 0 for m in ms); pg += 1
        cur = r.get("cursor")
        if pg % 20 == 0 or not cur:
            print(ser, pg, n, "traded", nt, ms[-1]["created_time"] if ms else None, round(time.time() - t0), "s", flush=True)
        if not cur or not ms:
            cf.write_text("DONE"); break
        cf.write_text(cur)
main()
