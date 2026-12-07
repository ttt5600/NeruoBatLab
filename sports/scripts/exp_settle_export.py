"""Write settle rows for live KFG1 experiment fills to ~/.claude/quant-kalshi/data/exp_exec.jsonl for the money scoreboard.

Read-only on Kalshi (public market GETs, no keys). Rebuilds the whole file each run (idempotent, atomic rename), one row per
filled KFG1 order whose market is finalized. P&L uses the same math as scripts/exp_settle_probe.py: average_fill_price is the
YES price; a NO buy costs 1 - px; fee = average_fee_paid per contract. No executor reads this file (only /usr/local/bin/money).
"""
import json, os, sys, tempfile, time
from pathlib import Path
import requests

API = "https://api.elections.kalshi.com/trade-api/v2"
D = Path.home() / ".claude/quant-kalshi/data"
SRC, OUT = D / "exp_budget.jsonl", D / "exp_exec.jsonl"


def market(t):
    for i in range(3):
        try:
            return requests.get(f"{API}/markets/{t}", timeout=20).json().get("market", {})
        except requests.RequestException:
            time.sleep(2 * (i + 1))
    return {}


def main():
    log = [json.loads(l) for l in open(SRC) if l.strip()]
    sub = {(r.get("cid") or r.get("body", {}).get("client_order_id")): r for r in log if r.get("event") == "submit"}
    rows, pending = [], 0
    for r in log:
        if r.get("event") != "response" or r.get("strategy") != "KFG1":
            continue
        b, o = sub.get(r["cid"], {}).get("body", {}), r.get("out") or {}
        n = float(o.get("fill_count") or 0)
        if n <= 0:
            continue
        mk = market(b["ticker"])
        if mk.get("status") != "finalized" or mk.get("result") not in ("yes", "no"):
            pending += 1
            continue
        yes = b["side"] == "bid"
        px, fee = float(o["average_fill_price"]), float(o["average_fee_paid"])
        cost = px if yes else 1 - px
        won = (mk["result"] == "yes") == yes
        rows.append({"event": "settle", "mode": "live", "strategy": "KFG1",
                     "ts": mk.get("settlement_ts") or mk.get("close_time") or r.get("ts"), "ticker": b["ticker"],
                     "cid": r["cid"], "side": "yes" if yes else "no", "count": n, "cost_per_ct": round(cost, 4),
                     "fee_per_ct": fee, "won": won, "pnl": round(n * ((1 if won else 0) - cost) - n * fee, 4)})
    rows.sort(key=lambda x: x["ts"] or "")
    fd, tmp = tempfile.mkstemp(dir=D, prefix=".exp_exec.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    os.replace(tmp, OUT)
    imp = sum(x["cost_per_ct"] for x in rows)
    print(f"{OUT}: {len(rows)} settled KFG1 fills, {sum(x['won'] for x in rows)} won, net ${sum(x['pnl'] for x in rows):+.2f}; "
          f"market-implied wins {imp:.2f} (sum of cost of the side bought); {pending} filled but not finalized")
    return 0


if __name__ == "__main__":
    sys.exit(main())
