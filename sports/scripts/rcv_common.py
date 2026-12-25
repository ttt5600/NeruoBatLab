"""rain_cover shared helpers: paths, polite Kalshi GET (kx_throttle + quiet windows), ticker parsing. Read-only."""
from __future__ import annotations
import re, sys, time, datetime as dt
from pathlib import Path
S = Path("/Users/jonathanwang/Desktop/vocalizations_lab/.claude/worktrees/quant-trader/sports")
sys.path.insert(0, str(S / "scripts"))
sys.path.insert(0, str(Path.home() / "agent-harness" / "lib"))
from kx_throttle import kget as _kget  # noqa: E402
OUT = S / "results" / "rain_cover"
RAW = Path.home() / ".claude" / "quant-sports" / "data" / "rain_cover"
MRMS = Path.home() / ".claude" / "quant-sports" / "data" / "mrms"
for p in (OUT, RAW, MRMS):
    p.mkdir(parents=True, exist_ok=True)
SERIES = ("KXRFQRAIN", "KXRFQRAINHOURS")
UTC = dt.timezone.utc


def quiet_wait():
    """No Kalshi GETs 03:00-06:00Z or in minutes :00-:09 (lead's rule: live bots own those slots)."""
    while True:
        n = dt.datetime.now(UTC)
        if 3 <= n.hour < 6 or n.minute < 10:
            time.sleep(15)
            continue
        return


def kget(path, params=None):
    quiet_wait()
    return _kget(path, params)


MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
RX = re.compile(r"^(KXRFQRAIN(?:HOURS)?)-(\d+)([NS])(\d+)([EW])-(\d\d)([A-Z]{3})(\d\d)(\d\d)Z-(\d+)H-([GLB])([\d_]+)$")


def parse_ticker(t):
    m = RX.match(t)
    if not m:
        return None
    ser, la, ns, lo, ew, yy, mon, dd, hh, n, st, th = m.groups()
    start = dt.datetime(2000 + int(yy), MON[mon], int(dd), int(hh), tzinfo=UTC)
    a, _, b = th.partition("_")
    return dict(series=ser, lat=int(la) / 1000 * (1 if ns == "N" else -1), lon=int(lo) / 1000 * (1 if ew == "E" else -1),
                start=start, n_hours=int(n), end=start + dt.timedelta(hours=int(n)), strike_type={"G": "greater", "L": "less", "B": "between"}[st],
                k1=int(a), k2=int(b) if b else None)
