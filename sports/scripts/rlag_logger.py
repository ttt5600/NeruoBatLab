"""release_lag forward logger -- BOUNDED (hard cap 72 h), READ-ONLY, no keys, no orders.

Arms (all Kalshi calls through kx_throttle; PortWatch = public ArcGIS REST metadata, 1 request per poll):
  pw   : PortWatch Daily_Chokepoints_Data layer -- poll editingInfo.lastEditDate + max(date) every 2 min on Tue/Wed
         07:00-16:00Z (every 30 min otherwise). Order books of the open PortWatch-series markets closing within 36 h:
         every 60 s Tue 10-15Z, 10 min otherwise in Tue/Wed 07-16Z; every 30 s for 20 min after a detected edit, then every 2 min until close.
  aaa  : KXAAAGASMINM / KXAAAGASMAXM open markets (Kalshi data only; AAA's site terms forbid scripted reads, so the
         AAA print itself is NOT polled -- T_pub comes from the 03:30 ET rule): books every 1 min 03:10-05:00 ET,
         every 5 min 05:00-12:00 ET.
  bb   : KXTOPALBUM / KXBILLBOARDRUNNERUPALBUM open events closing within 24 h: books every 5 min Sun 09:00-23:59 ET.
Output: results/release_lag/logger/{pw_meta,books}.jsonl (append). Stop: kill the PID in results/release_lag/logger/pid.

  python rlag_logger.py --start 2026-12-05T15:00:00Z --end 2026-12-08T15:00:00Z
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "release_lag" / "logger"
OUT.mkdir(parents=True, exist_ok=True)
ET = ZoneInfo("America/New_York")
PW_URL = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Chokepoints_Data/FeatureServer/0"
PW_SERIES = ["KXHORMUZWEEKLY", "KXSUEZWEEKLY", "KXBABELMANDEBWEEKLY", "KXPANAMAWEEKLY", "KXHORMUZPEAK", "KXHORMUZMAX"]
AAA_SERIES = ["KXAAAGASMINM", "KXAAAGASMAXM"]
BB_SERIES = ["KXTOPALBUM", "KXBILLBOARDRUNNERUPALBUM"]
UA = {"User-Agent": "quant-sports-readonly-research (release_lag logger; contact via Kalshi research)"}
MAX_SPAN = timedelta(hours=72)


def now() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def append(name: str, row: dict) -> None:
    with open(OUT / name, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _hdr(r) -> dict:
    h = r.headers
    return {k: h.get(k) for k in ("X-Cache", "Age", "Date", "Cache-Control", "Last-Modified", "ETag")}


def _get(url: str, params: dict, bust: bool):
    q = dict(params)
    if bust:  # unique cache-busting param: the layer is CDN-cached (cacheMaxAge 3600, critic 2026-12-05)
        q["_"] = str(int(time.time() * 1000))
    r = requests.get(url, params=q, headers=UA, timeout=30)
    return r.json(), _hdr(r)


def pw_meta() -> dict:
    """lastEditDate + max(date), each via a CACHE-BUSTED URL and via the plain repeated URL (what a naive poller sees),
    with X-Cache/Age/Date headers; plus the latest Mon..Sun week rows from the cache-busted query.
    T_pub := first poll whose BUSTED query shows max(date) = the event Sunday with 7 rows for each of the 4 ports."""
    t0 = now()
    out = {"t_poll": iso(t0)}
    try:
        st = json.dumps([{"statisticType": "max", "onStatisticField": "date", "outStatisticFieldName": "mx"}])
        for tag, bust in (("bust", True), ("plain", False)):
            j, h = _get(PW_URL, {"f": "json"}, bust)
            ei = j.get("editingInfo", {})
            q, hq = _get(PW_URL + "/query", {"where": "1=1", "outStatistics": st, "f": "json"}, bust)
            out[tag] = {"lastEditDate": ei.get("lastEditDate"), "dataLastEditDate": ei.get("dataLastEditDate"),
                        "max_date": (q.get("features") or [{}])[0].get("attributes", {}).get("mx"),
                        "hdr_meta": h, "hdr_query": hq}
        mx = out["bust"]["max_date"]
        if mx:
            d1 = datetime.fromisoformat(str(mx)[:10]).date()
            d0 = d1 - timedelta(days=6)
            w, hw = _get(PW_URL + "/query", {
                "where": f"date >= '{d0}' AND portname IN ('Strait of Hormuz','Suez Canal','Bab el-Mandeb Strait','Panama Canal')",
                "outFields": "date,portname,n_total", "f": "json", "resultRecordCount": 100}, True)
            sums = {}
            for f in w.get("features", []):
                a = f["attributes"]
                sums.setdefault(a["portname"], []).append([str(a["date"])[:10], a["n_total"]])
            out["week"] = sums
        out["t_done"] = iso(now())
        # back-compat keys (scorer): the busted view is the truth
        out["lastEditDate"] = out["bust"]["lastEditDate"]
        out["max_date"] = out["bust"]["max_date"]
        out["max_date_cachehint"] = out["plain"]["max_date"]
        return out
    except Exception as e:  # noqa: BLE001 -- logger must not die on a transient error
        out["error"] = repr(e)[:200]
        return out


def open_markets(series: list[str], within_h: float) -> list[dict]:
    out = []
    lim = now() + timedelta(hours=within_h)
    for s in series:
        r = kget("/markets", {"series_ticker": s, "status": "open", "limit": 1000}) or {}
        for m in r.get("markets", []):
            ct = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
            if ct <= lim:
                out.append(m)
    return out


def snap(arm: str, mkts: list[dict], tag: str = "") -> None:
    t0 = now()
    tick = [m["ticker"] for m in mkts]
    books = {}
    for i in range(0, len(tick), 25):
        b = kget("/markets/orderbooks", {"tickers": tick[i:i + 25]}) or {}
        for ob in b.get("orderbooks") or []:
            books[ob["ticker"]] = ob.get("orderbook_fp") or {}
    t1 = now()
    for m in mkts:
        ob = books.get(m["ticker"], {})
        append("books.jsonl", {"arm": arm, "tag": tag, "t_req": iso(t0), "t_book": iso(t1), "ticker": m["ticker"],
                               "event": m["event_ticker"], "close_time": m["close_time"], "status": m.get("status"),
                               "yes_bid": m.get("yes_bid_dollars"), "yes_ask": m.get("yes_ask_dollars"),
                               "last": m.get("last_price_dollars"), "volume": m.get("volume_fp"),
                               "yes_book": ob.get("yes_dollars"), "no_book": ob.get("no_dollars")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    start = datetime.fromisoformat(a.start.replace("Z", "+00:00"))
    end = datetime.fromisoformat(a.end.replace("Z", "+00:00"))
    if end - start > MAX_SPAN:
        sys.exit("refusing: span > 72 h")
    (OUT / "pid").write_text(str(os.getpid()))
    append("events.jsonl", {"t": iso(now()), "event": "launched", "start": a.start, "end": a.end, "pid": os.getpid()})
    while now() < start:
        time.sleep(min(300, (start - now()).total_seconds() + 1))
    last = {"pw_meta": None, "pw_book": None, "aaa": None, "bb": None}
    last_edit, burst_until, pw_mk, pw_mk_t = None, None, [], None
    while now() < end:
        t = now()
        te = t.astimezone(ET)
        # ---- PortWatch
        tuewed = t.weekday() in (1, 2) and 7 <= t.hour < 16
        hot = t.weekday() == 1 and 10 <= t.hour < 15
        meta_gap = 30 if hot else (120 if tuewed else 1800)
        if last["pw_meta"] is None or (t - last["pw_meta"]).total_seconds() >= meta_gap:
            m = pw_meta()
            append("pw_meta.jsonl", m)
            last["pw_meta"] = t
            le = m.get("lastEditDate")
            if le and last_edit is not None and le != last_edit:
                burst_until = now() + timedelta(minutes=20)
                append("events.jsonl", {"t": iso(now()), "event": "pw_edit_detected", "lastEditDate": le, "prev": last_edit})
            if le:
                last_edit = le
        if pw_mk_t is None or (t - pw_mk_t).total_seconds() > 1800:
            pw_mk, pw_mk_t = open_markets(PW_SERIES, 36), t
            if not pw_mk:
                burst_until = None
        if pw_mk and (tuewed or burst_until):
            gap = 30 if (burst_until and t < burst_until) else (60 if hot else (120 if burst_until else 600))
            if last["pw_book"] is None or (t - last["pw_book"]).total_seconds() >= gap:
                snap("pw", pw_mk, "burst" if burst_until and t < burst_until else "base")
                last["pw_book"] = t
        # ---- AAA lock-in (03:10-12:00 ET)
        hm = te.hour * 60 + te.minute
        if 190 <= hm < 720:
            gap = 60 if hm < 300 else 300
            if last["aaa"] is None or (t - last["aaa"]).total_seconds() >= gap:
                snap("aaa", open_markets(AAA_SERIES, 24 * 40))
                last["aaa"] = t
        # ---- Billboard Sunday
        if te.weekday() == 6 and 9 <= te.hour <= 23:
            if last["bb"] is None or (t - last["bb"]).total_seconds() >= 300:
                snap("bb", open_markets(BB_SERIES, 24))
                last["bb"] = t
        time.sleep(10)
    append("events.jsonl", {"t": iso(now()), "event": "ended"})


if __name__ == "__main__":
    main()
