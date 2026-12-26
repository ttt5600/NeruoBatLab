"""Daily READ-ONLY watch for Kalshi products that every general feed hides (12-25, notes/cover_markets.md).

Series starting KXRFQ (markets created on request: rain, concerts, soon temperature and flights) are left out of GET /series,
/events, /markets and /markets/trades, so series_watch.py can never see them: it missed the rain product for 36 days while
requesters made about +23% (notes/rain_cover.md). They DO show up in three public places, which this script compares with the last run:
  1. the three availability endpoints (no key): which variables, covers and regions can be created
  2. GET /series/<code> for every KXRFQ code named in the docs, plus a few guesses
  3. docs.kalshi.com: KXRFQ codes in the API spec / changelog / weather guide, and guide pages named *_rfqs.md
  4. (12-26) parlay products: every KXMVE* series in GET /series, and which of them have markets. The one-miss parlay was priced like a
     plain parlay for about 27 hours after its launch (notes/combo_miss.md); KXMVECROSSCATEGORY-2MISS is listed but has no markets yet.
A failed fetch is reported and keeps the old value (it never counts as "gone"). First run = baseline, no alert.

    cover_watch.py [--state FILE] [--quiet]     exit 0 = every source read, 1 = something could not be read (launchd retries hourly)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
DOCS = "https://docs.kalshi.com/"
ENDPOINTS = ("weather_point_markets", "concert_cancellation_markets", "flight_disruption_markets")
GUESSES = ("KXRFQHIGH", "KXRFQLOW", "KXRFQSNOW", "KXRFQWIND", "KXRFQFLIGHT", "KXRFQFLIGHTC", "KXRFQFLIGHTD")


def flatten(o, p="") -> set[str]:
    """Availability JSON -> comparable strings. Drops counts and coordinates of concert metros, which move every day."""
    if isinstance(o, dict):
        return set().union(*[flatten(v, f"{p}.{k}") for k, v in o.items()
                             if k not in ("upcoming_shows", "latitude", "longitude", "id")] or [set()])
    if isinstance(o, list):
        return set().union(*[flatten(v, p) for v in o] or [set()])
    return {f"{p.lstrip('.')}={o}"}


def weather_pairs(o: dict) -> set[str]:
    """variable and region together, so 'max_temp offered in conus' is one fact."""
    return {f"offers {v.get('variable')} in {d}" for v in o.get("variables") or [] for d in v.get("domains") or ["?"]}


def text(path: str) -> str:
    req = urllib.request.Request(DOCS + path, headers={"User-Agent": "docs-change-check/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read().decode("utf-8", "replace")


def collect(old: dict) -> tuple[dict, list[str]]:
    from kx_throttle import kget
    cur, bad = {}, []
    codes = set(GUESSES) | set(old.get("codes in docs", [])) | set(old.get("codes with markets", []))   # docs may be down
    for e in ENDPOINTS:
        d = kget(f"/{e}/availability", {})
        if not isinstance(d, dict) or "enabled" not in d:
            bad.append(e)
            continue
        cur[e] = sorted(flatten({k: v for k, v in d.items() if k not in ("variables", "domains")}) | weather_pairs(d))
    pages, want = {}, ["llms.txt", "openapi.yaml", "changelog.md"]
    for p in want:                                                # grows: llms.txt adds every *_rfqs guide it lists
        try:
            pages[p] = text(p)
        except Exception as ex:                                   # noqa: BLE001  any network error = unread, retried
            bad.append(f"docs {p} ({type(ex).__name__})")
        if p == "llms.txt" and p in pages:
            cur["guide pages"] = sorted(set(re.findall(r"getting_started/(\w+_rfqs)\.md", pages[p])))
            want += [f"getting_started/{g}.md" for g in cur["guide pages"]]
    found = {c for t in pages.values() for c in re.findall(r"\bKXRFQ[A-Z]+", t)}
    if len(pages) == len(want):
        cur["codes in docs"] = sorted(found)
    live = []
    for c in sorted(codes | found):
        m = (kget("/markets", {"series_ticker": c, "limit": 1}) or {}).get("markets")
        if m is None:
            bad.append(f"markets {c}")
        elif m:
            live.append(c)
    if not any(b.startswith("markets ") for b in bad):
        cur["codes with markets"] = live
    sl = (kget("/series", {}) or {}).get("series")
    mve = sorted({x["ticker"] for x in sl or [] if x["ticker"].startswith("KXMVE")})
    if not mve:                                                   # there are always some: an empty answer is a failed read
        return cur, bad + ["series list"]
    cur["parlay products"] = mve
    got = {c: (kget("/markets", {"series_ticker": c, "limit": 1}) or {}).get("markets") for c in mve}
    bad += [f"parlay markets {c}" for c, m in got.items() if m is None]
    if None not in got.values():                                  # once traded, stays listed: old markets drop out of the feed
        cur["parlay products with markets"] = sorted({c for c, m in got.items() if m} | set(old.get("parlay products with markets", [])))
    return cur, bad


def compare(old: dict, cur: dict) -> list[str]:
    out = []
    for k, v in cur.items():
        if k not in old:
            out.append(f"{k}: first reading {v}")
            continue
        out += [f"{k}: NEW {x}" for x in sorted(set(v) - set(old[k]))] + [f"{k}: gone {x}" for x in sorted(set(old[k]) - set(v))]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default=str(ROOT / "state" / "cover_watch.json"))
    ap.add_argument("--quiet", action="store_true", help="no desktop notification")
    a = ap.parse_args()
    f = Path(a.state)
    old = json.loads(f.read_text()) if f.exists() else {}
    cur, bad = collect(old)
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    ch = compare(old, cur) if old else []
    print(f"{ts} baseline: {json.dumps(cur)}" if not old else f"{ts} changes: {len(ch)}")
    for c in ch:
        print("  CHANGED", c)
    for b in bad:
        print("  UNREAD", b)
    f.parent.mkdir(parents=True, exist_ok=True)
    if ch:
        with open(f.with_name(f.stem + "_changes.jsonl"), "a") as g:
            g.write(json.dumps({"ts": ts, "changes": ch}) + "\n")
        if not a.quiet and any("NEW" in c for c in ch):
            from om_fetch import notify
            notify("Kalshi: new product or new cover", "; ".join(c for c in ch if "NEW" in c)[:200])
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({**old, **cur}, indent=1))
    tmp.replace(f)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
