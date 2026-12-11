"""nba_injury_lag step 1 (news side only, no prices). Pre-reg: notes/nba_injury_lag_prereg.md

    ../.venv_quant/bin/python scripts/nil_news.py espn      # ESPN 2026-27 games + box scores -> results/nba_injury_lag/{games,box}_2027.parquet
    ../.venv_quant/bin/python scripts/nil_news.py fetch     # injury PDFs 2026-10-30..2026-12-10 at 1 req/s -> results/nba_injury_lag/reports/*.json
    ../.venv_quant/bin/python scripts/nil_news.py table     # -> report_index.parquet, report_rows.parquet
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from q011_reports import BASE, labels, norm, parse  # noqa: E402  (reuse Q011's verified URL pattern + PDF parser)

OUT = ROOT / "results" / "nba_injury_lag"
REP = OUT / "reports"
D0, D1 = pd.Timestamp("2026-10-30"), pd.Timestamp("2026-12-10")
UA = {"User-Agent": "quant-sports research (read-only backtest; 1 req/s)"}


def cmd_espn() -> int:
    from sports import espn
    g = espn.games("nba", [2027])
    g = g[g.start_utc < pd.Timestamp("2026-12-11 12:00", tz="UTC")]
    g.to_parquet(OUT / "games_2027.parquet", index=False)
    print(f"games {len(g)} {g.start_utc.min()} .. {g.start_utc.max()}; status {g.status.value_counts().to_dict()}", flush=True)
    fin = g[(g.status == "STATUS_FINAL") & (g.season_type != "preseason")]
    rows = []
    for i, eid in enumerate(fin.event_id):
        rows += espn.box("nba", eid)
        if i % 100 == 0:
            print(f"box {i}/{len(fin)}", flush=True)
    b = pd.DataFrame(rows)
    b.to_parquet(OUT / "box_2027.parquet", index=False)
    print(f"box rows {len(b)}, games {b.event_id.nunique()}/{len(fin)}", flush=True)
    return 0


def game_days() -> list[pd.Timestamp]:
    g = pd.read_parquet(OUT / "games_2027.parquet")
    g = g[g.season_type != "preseason"]
    d = g.start_utc.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    return sorted(x for x in set(d) if D0 <= x <= D1)


def cmd_fetch() -> int:
    REP.mkdir(parents=True, exist_ok=True)
    days = game_days()
    todo = [lab for d in days for lab in labels(d)]
    print(f"{len(todo)} labels on {len(days)} game days ({days[0].date()} .. {days[-1].date()})", flush=True)
    s = requests.Session()
    s.headers.update(UA)
    counts, t0, last = {}, time.time(), 0.0
    for i, lab in enumerate(todo):
        f = REP / f"{lab}.json"
        if f.exists():
            counts["cached"] = counts.get("cached", 0) + 1
            continue
        r = None
        for a in range(5):
            w = 1.0 - (time.monotonic() - last)
            if w > 0:
                time.sleep(w)
            last = time.monotonic()
            try:
                r = s.get(f"{BASE}{lab}.pdf", timeout=60)
            except requests.RequestException:
                time.sleep(2 ** a)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** (a + 2))
                r = None
                continue
            break
        if r is None:
            counts["neterr"] = counts.get("neterr", 0) + 1
            continue
        rec = {"label": lab, "http": r.status_code, "last_modified": r.headers.get("Last-Modified"),
               "fetched_utc": pd.Timestamp.now(tz="UTC").isoformat()}
        if r.status_code == 200:
            try:
                rec.update(parse(r.content))
            except Exception as e:
                rec["parse_error"] = repr(e)[:300]
        f.write_text(json.dumps(rec))
        counts[str(r.status_code)] = counts.get(str(r.status_code), 0) + 1
        if i % 200 == 0:
            print(f"{i}/{len(todo)} {counts} {time.time() - t0:.0f}s", flush=True)
    print("done", counts, flush=True)
    return 0


def cmd_table() -> int:
    idx, rows = [], []
    for f in sorted(REP.glob("*.json")):
        r = json.loads(f.read_text())
        idx.append({"label": r["label"], "http": r["http"], "last_modified": r.get("last_modified"), "header": r.get("header"),
                    "n_rows": len(r.get("rows", [])), "n_notsub": len(r.get("notsub", [])), "parse_error": r.get("parse_error")})
        for x in r.get("rows", []):
            rows.append({"label": r["label"], **x})
        for x in r.get("notsub", []):
            rows.append({"label": r["label"], **x, "player": None, "status": "NOT_SUBMITTED"})
    idx = pd.DataFrame(idx)
    idx["lm"] = pd.to_datetime(idx.last_modified, utc=True, format="%a, %d %b %Y %H:%M:%S GMT", errors="coerce")
    idx["hdr"] = pd.to_datetime(idx.header, format="%m/%d/%y %I:%M %p", errors="coerce").dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    idx.to_parquet(OUT / "report_index.parquet", index=False)
    rows = pd.DataFrame(rows)
    rows["pkey"] = rows.player.fillna("").map(lambda s: norm("".join(reversed(s.split(",", 1)))) if s else "")
    rows.to_parquet(OUT / "report_rows.parquet", index=False)
    ok = idx[idx.http == 200]
    print(f"labels {len(idx)}  200: {len(ok)}  non-200: {(idx.http != 200).sum()}  parse errors: {idx.parse_error.notna().sum()}")
    print(f"rows {len(rows)}  header parsed {ok.hdr.notna().sum()}/{len(ok)}  last-modified {ok.lm.notna().sum()}/{len(ok)}")
    lag = (ok.lm - ok.hdr).dt.total_seconds()
    print("Last-Modified minus PDF header time (s):", lag.describe(percentiles=[.01, .5, .99]).round(1).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit({"espn": cmd_espn, "fetch": cmd_fetch, "table": cmd_table}[sys.argv[1]]())
