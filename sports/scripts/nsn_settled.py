"""new_series_nowcast: settled-market metadata per candidate series (GET /markets status=settled). Prints counts only
(events, markets, volume, close range) -- result fields are stored but NOT printed. usage: nsn_settled.py SERIES ..."""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget
from nsn_fetch import guard
OUT = Path(__file__).resolve().parent.parent / "results/new_series_nowcast/settled"
OUT.mkdir(parents=True, exist_ok=True)
for t in sys.argv[1:]:
    ms, cur = [], None
    while True:
        guard()
        p = {"series_ticker": t, "status": "settled", "limit": 1000}
        if cur:
            p["cursor"] = cur
        d = kget("/markets", p) or {}
        ms += d.get("markets") or []
        cur = d.get("cursor")
        if not cur or not d.get("markets"):
            break
    (OUT / f"{t}.json").write_text(json.dumps(ms))
    ev = defaultdict(list)
    for m in ms:
        ev[m["event_ticker"]].append(m)
    vol = sum(float(m.get("volume_fp") or 0) for m in ms)
    cl = sorted(m["close_time"] for m in ms) or [""]
    print(f"{t:26s} ev {len(ev):4d} mk {len(ms):5d} traded {sum(float(m.get('volume_fp') or 0) > 0 for m in ms):5d} vol {vol:10.0f} {cl[0][:16]} .. {cl[-1][:16]} types {sorted({m.get('market_type','') + '/' + (m.get('strike_type') or '') for m in ms})}", flush=True)
