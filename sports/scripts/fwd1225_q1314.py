"""forward_review_1225: Q013 (RT/MC) and Q014 (Truth Social) scored with the loggers' OWN report_rows/boot_roi; settlements are
fetched per EVENT through kx_throttle and cached in results/forward_review_1225 (live data dirs are only read)."""
import json, sys, time, importlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from kx_throttle import kget
K = Path.home() / ".claude/quant-kalshi"
sys.path.insert(0, str(K / "scripts"))
OUT = ROOT / "results/forward_review_1225"
import q013_logger as C
SRC = {"q013": K / "data/q013", "q014": K / "data/q014"}
def quiet():
    while True:
        n = datetime.now(timezone.utc)
        if 3 <= n.hour < 6 or n.minute < 10: time.sleep(20); continue
        return
def settle(tag, picks):
    f = OUT / f"{tag}_results.json"; cache = json.loads(f.read_text()) if f.exists() else {}
    old = json.loads((SRC[tag] / "results.json").read_text()); cache = {**old, **cache}
    now = time.time()
    need = sorted({p["event"] for p in picks if p["ticker"] not in cache and p["close_ts"] < now})
    print(tag, "events to fetch", len(need))
    for ev in need:
        quiet(); j = kget("/markets", {"event_ticker": ev, "limit": 200}) or {}
        for m in j.get("markets", []):
            if m.get("result") in ("yes", "no"): cache[m["ticker"]] = {"result": m["result"], "expiration_value": m.get("expiration_value")}
    f.write_text(json.dumps(cache)); return cache
rd = lambda tag, n: [json.loads(l) for l in (SRC[tag] / n).read_text().splitlines() if l.strip()]
for tag in ("q013", "q014"):
    picks = rd(tag, "picks.jsonl"); res = settle(tag, picks)
    keys = [(p["decision"], p.get("slot"), p["ticker"]) for p in picks]
    print(tag, "decision rows", len(picks), "dups", len(keys) - len(set(keys)), "last pick", C.iso(max(p["ts"] for p in picks)), "bets", sum(1 for p in picks if p.get("side")))
    unset = sorted({p["event"] for p in picks if p["ticker"] not in res and p["close_ts"] < time.time()}); print("closed but no result:", unset[:10], len(unset))
    snaps = rd(tag, "snapshots.jsonl")
    out = C.report_rows(picks, res, snaps)
    for k, v in out.items():
        print(tag, k, json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "calibration"}))
        print("   calib", v.get("calibration"))
    # first-N-events reading: the rule judges at N settled events with bets
    N = {"q013": 30, "q014": 40}[tag]
    for dn in sorted({p["decision"] for p in picks}):
        b = [p for p in picks if p["decision"] == dn and p.get("side") and p["ticker"] in res]
        evs = sorted({p["event"]: p["close_ts"] for p in b}.items(), key=lambda x: x[1])
        n = N if not (tag == "q014" and dn.upper().startswith("W")) else 12
        first = {e for e, _ in evs[:n]}
        if len(evs) >= n:
            r = C.report_rows([p for p in picks if p["event"] in first and p["decision"] == dn], res, snaps)[dn]
            print(tag, dn, f"FIRST {n} EVENTS (closing by {C.iso(evs[n-1][1])}):", json.dumps({a: (round(b_, 4) if isinstance(b_, float) else b_) for a, b_ in r.items() if a != "calibration"}))
        else:
            print(tag, dn, f"events with settled bets {len(evs)}/{n}")
    if tag == "q014":
        cr = rd(tag, "counts.jsonl"); last = {}
        for r in cr:
            if r["ts"] <= r["we"] + 7200: last[r["event"]] = r
        bad = []; n = 0
        for ev, r in last.items():
            v = [x for t, x in res.items() if t.startswith(ev + "-") and x.get("expiration_value")]
            if not v or r["ts"] < r["we"] - 900: continue
            try: ex = float(str(v[0]["expiration_value"]).replace(",", ""))
            except ValueError: continue
            n += 1
            if abs(ex - r["count"]) > 0: bad.append((ev, r["count"], ex, r["count_incl_deleted"]))
        print("count vs expiration_value: checked", n, "mismatch", len(bad), bad[:12])
