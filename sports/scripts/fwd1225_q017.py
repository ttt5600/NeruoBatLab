"""forward_review_1225: run the deployed q017_logger.report() with its Kalshi GETs routed through kx_throttle (read-only)."""
import sys, time
from datetime import datetime, timezone
from pathlib import Path
QS = Path.home() / ".claude/quant-sports"
sys.path.insert(0, str(QS / "scripts")); sys.path.insert(0, str(QS))
import q017_logger as L
from kx_throttle import kget
def get(url, params=None, **k):
    while True:
        n = datetime.now(timezone.utc)
        if 3 <= n.hour < 6 or n.minute < 10: time.sleep(20); continue
        break
    return kget(url, params) or {}
L.q.get = get
raise SystemExit(L.report())
