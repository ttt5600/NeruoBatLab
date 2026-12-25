"""Pull trades for every traded Weather Cover market (one GET per market; trades feed needs ticker). Random order so a partial pull is a random sample.
usage: rcv_trades.py MINVOL [CREATED_FROM]   (CREATED_FROM, e.g. 2026-12-15, restricts to newer markets; still random order)"""
import json, gzip, sys, time, hashlib
from rcv_common import *
def rows(f):
    try:
        with gzip.open(f, "rt") as g:
            for l in g: yield json.loads(l)
    except (EOFError, FileNotFoundError): return
minv = float(sys.argv[1]); seen = {}
for s in SERIES:
    for m in rows(RAW / f"markets_{s}.jsonl.gz"):
        v = float(m["volume_fp"] or 0)
        if v >= minv and m["created_time"] >= (sys.argv[2] if len(sys.argv) > 2 else ""): seen[m["ticker"]] = v
done = set(json.loads(l)["ticker"] for l in open(RAW / "trades_done.jsonl")) if (RAW / "trades_done.jsonl").exists() else set()
todo = sorted((t for t in seen if t not in done), key=lambda t: hashlib.md5(t.encode()).hexdigest())
print("traded", len(seen), "todo", len(todo), flush=True); t0 = time.time()
with open(RAW / "trades.jsonl", "a") as f, open(RAW / "trades_done.jsonl", "a") as g:
    for i, t in enumerate(todo):
        cur = None; n = 0
        while True:
            p = {"ticker": t, "limit": 1000}
            if cur: p["cursor"] = cur
            r = kget("/markets/trades", p) or {"trades": []}
            for x in r["trades"]:
                f.write(json.dumps({k: x.get(k) for k in ("ticker", "trade_id", "created_time", "count_fp", "yes_price_dollars", "taker_side", "taker_book_side", "is_block_trade")}) + "\n"); n += 1
            cur = r.get("cursor")
            if not cur or not r["trades"]: break
        g.write(json.dumps({"ticker": t, "n": n, "pulled": time.time()}) + "\n")
        if i % 200 == 0: f.flush(); g.flush(); print(i, round(time.time() - t0), "s", flush=True)
print("DONE", flush=True)
