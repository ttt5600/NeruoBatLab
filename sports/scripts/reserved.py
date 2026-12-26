"""Kalshi windows that some test in notes/ has promised not to read. Broad scans must drop them: call `reserved(...)` before looking at a price or result.

Why it exists: on 2026-12-26 two broad scripts read rows that another test had reserved, because the reservation was only a sentence in a note
(notes/combo_miss.md, notes/launch_maker.md). It lists the windows a scan of the live tier (2026-11-08 on) can hit; edgelab data sets have their own guard in
edgelab/vault.yaml. Add a line here whenever a prereg reserves a window. Opening one needs the user's yes.
"""
import datetime as dt
import re

EVENT, TRADE = "event date", "trade date"
# (series pattern, which date counts, first day, last day (None = open end), who reserved it)
WINDOWS = [
    (r"KXMVE", TRADE, "2026-12-07", "2026-12-24", "wide-leg plain parlays, notes/combo_seller.md"),
    (r"KX(HIGH|LOW)C[A-Z]{4}$", EVENT, "2026-12-22", "2026-12-24", "ILOCK sealed days, notes/new_series_nowcast.md s7"),
    (r"KX(HIGH|LOW)C[A-Z]{4}$", EVENT, "2026-12-25", None, "ILOCK-F forward test, scored once at 90 bets"),
    (r"KXWINDSPEED(NYC|BOS|CHI|SFO)$", EVENT, "2026-12-14", None, "RMAX sealed weeks (ending 12-20 on), notes/new_series_nowcast.md s4"),
    (r"KXTOPSONG$", EVENT, "2026-09-01", "2026-11-08", "notes/billboard_top.md"),
]
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}


def event_date(event_ticker):
    """'KXHIGHCRJTT-26DEC18' (YYMMMDD) or 'KXWINDSPEEDCHI-06DEC26' (DDMMMYY) -> date, else None. Day-first only for the wind series."""
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})", event_ticker)
    if not m or m.group(2) not in MON:
        return None
    a, b = int(m.group(1)), int(m.group(3))
    y, d = (b, a) if event_ticker.startswith("KXWINDSPEED") else (a, b)
    try:
        return dt.date(2000 + y, MON[m.group(2)], d)
    except ValueError:
        return None


def reserved(event_ticker, trade_time=None):
    """Reason string if this market (and trade, if given) is reserved, else None. An unreadable date in a reserved series counts as reserved."""
    series = event_ticker.split("-")[0]
    for pat, kind, a, b, why in WINDOWS:
        if not re.match(pat, series):
            continue
        if kind == EVENT:
            d = event_date(event_ticker)
        else:
            if trade_time is None:
                continue
            d = dt.date.fromisoformat(str(trade_time)[:10])
        if d is None or (d >= dt.date.fromisoformat(a) and (b is None or d <= dt.date.fromisoformat(b))):
            return why
    return None


if __name__ == "__main__":
    T = [("KXHIGHCRJTT-26DEC18", None, False), ("KXHIGHCRJTT-26DEC22", None, True), ("KXLOWCVHHH-26DEC26", None, True), ("KXHIGHCHI-26DEC23", None, False), ("KXHIGHNY-26DEC23", None, False),
         ("KXWINDSPEEDCHI-13DEC26", None, False), ("KXWINDSPEEDCHI-20DEC26", None, True), ("KXMVECROSSCATEGORY-1MISS-S2026", "2026-12-07T00:00:01Z", True), ("KXHIGHCRJTT-ODD", None, True),
         ("KXMVECROSSCATEGORY-S2026", "2026-12-25T00:00:01Z", False), ("KXNFLGAME-26DEC20BUFNE", "2026-12-20T18:00:00Z", False)]
    for e, t, want in T:
        assert bool(reserved(e, t)) == want, (e, t, reserved(e, t))
    print(len(T), "cases ok")
