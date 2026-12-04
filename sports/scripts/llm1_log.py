"""LLM1 forward logger: scan Kalshi -> forecast each qualifying THIN market once, at first sighting -> log + paper bet.

Pre-registration: sports/notes/prereg_LLM1_thin_markets.md (criteria unchanged). Universe / thin definition fixed
ex-ante in sports/notes/llm1.md section 1. PAPER ONLY: no order code path exists in this file; the only network calls
are public read-only Kalshi GETs (kx_throttle.kget), Google News RSS, the official-data tools, and the LLM.

    cd sports
    ../.venv_quant/bin/python scripts/llm1_log.py scan                       # universe count only, $0
    ../.venv_quant/bin/python scripts/llm1_log.py run --dry-run --max-events 3   # mock LLM, $0, writes to *_dryrun files
    ../.venv_quant/bin/python scripts/llm1_log.py run --daily-cap-usd 10 --max-events 40   # real LLM calls (money gate)
    ../.venv_quant/bin/python scripts/llm1_log.py spend                      # logged LLM cost per UTC day

Files (sports/results/llm1/): log.jsonl (one `forecast` row per market + run_start/run_end/event_error rows),
events.jsonl (per-event samples and research meta), scan.jsonl (per-run universe counts), sightings.jsonl (first
sighting of each qualifying ticker, with its quote).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SPORTS = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

RESULTS = SPORTS / "results" / "llm1"

# ---- universe definition (notes/llm1.md section 1; fixed 2026-12-04 before any outcome existed) ----
MIN_DAYS, MAX_DAYS = 1.0, 21.0
EXCLUDED_CATEGORIES = {"Sports", "Climate and Weather", "Crypto"}
WEATHER_SERIES = re.compile(r"^KX(HIGH|LOW)")
PRICE_SERIES = re.compile(r"^KX(10Y|30Y|2Y|5Y|GBP|USD|EUR|AUD|JPY|CAD|MXN|INX|NASDAQ|DOW|GOLD|SILVER|COPPER|NATGAS|WTI|"
                          r"BRENT|TTF|BTC|ETH|SOL|HYPE|DOGE|XRP)")
PRICE_CATEGORIES = {"Financials", "Commodities"}
MAX_V24 = 100.0          # contracts traded in the 24 h before sighting
MAX_OI = 5000.0          # open interest at sighting
MAX_SPREAD = 0.20        # yes_ask - yes_bid
# ---- paper bet rule (prereg) ----
CONTRACTS = 10
MARGIN = 0.05
TAKER_RATE = 0.07


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(d: datetime) -> str:
    return d.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def quote_of(m: dict) -> dict:
    return {"yes_ask": fnum(m.get("yes_ask_dollars")), "yes_bid": fnum(m.get("yes_bid_dollars")),
            "no_ask": fnum(m.get("no_ask_dollars")), "no_bid": fnum(m.get("no_bid_dollars")),
            "yes_ask_size": fnum(m.get("yes_ask_size_fp")), "yes_bid_size": fnum(m.get("yes_bid_size_fp")),
            "v24": fnum(m.get("volume_24h_fp")), "oi": fnum(m.get("open_interest_fp")), "volume": fnum(m.get("volume_fp")),
            "last": fnum(m.get("last_price_dollars")), "status": m.get("status"), "updated_time": m.get("updated_time")}


def two_sided(q: dict) -> bool:
    ya, yb = q["yes_ask"], q["yes_bid"]
    return (not math.isnan(ya)) and (not math.isnan(yb)) and yb >= 0.01 and ya <= 0.99 and ya > yb


def mid_of(q: dict) -> float | None:
    return round((q["yes_ask"] + q["yes_bid"]) / 2, 4) if two_sided(q) else None


def is_price_series(series: str, category: str) -> bool:
    return category in PRICE_CATEGORIES and (series.endswith("EVENT") or bool(PRICE_SERIES.match(series)))


def qualify(ev: dict, m: dict, now: datetime, include_price_series: bool = False) -> tuple[bool, str]:
    """(qualifies, reason). Reason names the FIRST failed condition (for the per-run exclusion counts)."""
    cat = ev.get("category") or ""
    series = ev.get("series_ticker") or ""
    if m.get("status") != "active" or (m.get("market_type") or "binary") != "binary":
        return False, "not_active_binary"
    close = parse_ts(m.get("close_time"))
    if close is None:
        return False, "no_close_time"
    days = (close - now).total_seconds() / 86400
    if not MIN_DAYS <= days <= MAX_DAYS:
        return False, "horizon"
    if cat in EXCLUDED_CATEGORIES:
        return False, f"category:{cat}"
    if WEATHER_SERIES.match(series) or WEATHER_SERIES.match(m.get("ticker", "")):
        return False, "weather_series"
    if not include_price_series and is_price_series(series, cat):
        return False, "asset_price_series"
    q = quote_of(m)
    if not two_sided(q):
        return False, "one_sided"
    if q["yes_ask"] - q["yes_bid"] > MAX_SPREAD + 1e-9:
        return False, "spread"
    if not (q["v24"] <= MAX_V24 and q["oi"] <= MAX_OI):
        return False, "not_thin"
    return True, "ok"


# ---- fees and the paper bet ----
def fee_total(n: float, p: float, mult: float = 1.0) -> float:
    """Kalshi taker fee for one order of n contracts at price p: ceil(0.07 * mult * n * p(1-p)) to the cent."""
    return math.ceil(round(TAKER_RATE * mult * n * p * (1 - p) * 100, 6)) / 100 if n > 0 else 0.0


def paper_bet(p: float | None, yes_ask: float, no_ask: float, contracts: int = CONTRACTS, mult: float = 1.0,
              margin: float = MARGIN) -> dict | None:
    """Prereg: buy the side whose ask is below the model probability by >= taker fee + 5c, 10 contracts."""
    if p is None:
        return None
    cands = []
    for side, prob, ask in (("yes", p, yes_ask), ("no", 1 - p, no_ask)):
        if ask is None or math.isnan(ask) or not 0 < ask < 1:
            continue
        fee = fee_total(contracts, ask, mult)
        edge = prob - ask
        if edge >= fee / contracts + margin - 1e-9:
            cands.append({"side": side, "price": round(ask, 4), "contracts": contracts, "fee": round(fee, 2),
                          "edge": round(edge, 4), "stake": round(contracts * ask + fee, 4)})
    if not cands:
        return None
    return max(cands, key=lambda c: c["edge"])


# ---- Kalshi reads (public, read-only) ----
def fetch_open_events(kget) -> list[dict]:
    evs, cur, pages = [], None, 0
    while True:
        prm = {"status": "open", "with_nested_markets": "true", "limit": 200}
        if cur:
            prm["cursor"] = cur
        d = kget("/events", prm)
        if d is None:
            raise RuntimeError(f"GET /events failed at page {pages}")
        evs += d.get("events") or []
        pages += 1
        cur = d.get("cursor")
        if not cur or not d.get("events") or pages > 2000:
            break
    if len(evs) < 1000:
        raise RuntimeError(f"only {len(evs)} open events -- refusing to treat a truncated scan as the universe")
    return evs


def scan(events: list[dict], now: datetime, include_price_series: bool = False) -> tuple[dict, Counter]:
    """-> ({event_ticker: (event, [qualifying markets])}, reason counts over all markets)."""
    out, reasons = {}, Counter()
    for ev in events:
        for m in ev.get("markets") or []:
            ok, why = qualify(ev, m, now, include_price_series)
            reasons[why] += 1
            if ok:
                out.setdefault(ev["event_ticker"], (ev, []))[1].append(m)
    return out, reasons


class FeeCache:
    def __init__(self, kget):
        self.kget, self.cache = kget, {}

    def __call__(self, series: str) -> tuple[float, str | None]:
        if series not in self.cache:
            d = self.kget(f"/series/{series}") or {}
            s = d.get("series") or {}
            mult = s.get("fee_multiplier")
            self.cache[series] = (float(mult) if mult not in (None, "") else 1.0, s.get("fee_type"))
        return self.cache[series]


# ---- files ----
def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def append_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def forecast_tickers(log_rows: list[dict]) -> set[str]:
    return {r["ticker"] for r in log_rows if r.get("kind") == "forecast"}


def spend_by_day(log_rows: list[dict]) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for r in log_rows:
        if r.get("kind") in ("event_cost",):
            out[r["ts"][:10]] += float(r.get("cost_usd") or 0)
    return dict(out)


def paths(dry: bool, tag: str | None = None) -> dict[str, Path]:
    sfx = "_dryrun" if dry else (f"_{tag}" if tag else "")
    return {k: RESULTS / f"{k}{sfx}.jsonl" for k in ("log", "events", "scan", "sightings")}


# ---- the run ----
def build_rows(run_id: str, ev: dict, markets: list[dict], fc, sight: dict, post_quotes: dict, fee_info: tuple,
               models: list[str], cli_ver: str, ts_end: datetime) -> list[dict]:
    mult, fee_type = fee_info
    nm = (fc.research_meta or {}).get("news") or {}
    max_pub = nm.get("max_pub")
    lookahead_ok = max_pub is None or parse_ts(max_pub) <= fc.as_of
    served = sorted({s.get("served") for s in fc.samples if s.get("served")})
    rows = []
    for m in markets:
        t = m["ticker"]
        qs = sight.get(t) or quote_of(m)
        qp = post_quotes.get(t)
        mid = mid_of(qp) if qp else None
        mid_source = "post_forecast"
        if mid is None:
            mid, mid_source = mid_of(qs), "sighting"
        p = fc.probs.get(t)
        qb = qp if (qp and qp.get("status") == "active") else None
        bet = paper_bet(p, qb["yes_ask"], qb["no_ask"], mult=mult) if qb else None
        bet_mid = paper_bet(mid, qb["yes_ask"], qb["no_ask"], mult=mult) if (qb and mid is not None) else None
        rows.append({
            "kind": "forecast", "ts": iso(ts_end), "run_id": run_id, "ticker": t, "event_ticker": ev["event_ticker"],
            "series_ticker": ev.get("series_ticker"), "category": ev.get("category"), "event_title": ev.get("title"),
            "title": m.get("title"), "yes_sub_title": m.get("yes_sub_title"), "close_time": m.get("close_time"),
            "expected_expiration_time": m.get("expected_expiration_time"), "open_time": m.get("open_time"),
            "created_time": m.get("created_time"), "ts_sighted": qs.get("ts_sighted"), "ts_forecast": iso(fc.as_of), "ts_forecast_end": iso(ts_end),
            "quote_sighting": {k: v for k, v in qs.items() if k not in ("ts_sighted", "ticker", "event_ticker")}, "quote_post": qp,
            "mid": mid, "mid_source": mid_source,
            "p_model": p, "p_raw_median": fc.raw_median.get(t),
            "p_samples": [s["probs"].get(t) for s in fc.samples if t in (s.get("probs") or {})],
            "n_samples": len(fc.samples), "models": models, "served_models": served, "cli_version": cli_ver,
            "prompt_version": fc.prompt_version, "template_hash": fc.template_hash, "prompt_hash": fc.prompt_hash,
            "news_n": nm.get("n_kept"), "news_max_pub": max_pub, "news_dropped_future": nm.get("n_dropped_future"),
            "lookahead_ok": lookahead_ok, "fee_multiplier": mult, "fee_type": fee_type,
            "event_cost_usd": round(fc.cost_usd, 5), "cost_alloc_usd": round(fc.cost_usd / max(1, len(markets)), 5),
            "bet": bet if lookahead_ok else None, "bet_mid_rule": bet_mid, "forecast_error": fc.error,
        })
    return rows


def run(args) -> int:
    from kx_throttle import kget
    import llm1_forecast as F

    P = paths(args.dry_run, args.tag)
    now = utcnow()
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    log_rows = read_jsonl(P["log"])
    done = forecast_tickers(log_rows)
    today = now.strftime("%Y-%m-%d")
    spent_today = spend_by_day(log_rows).get(today, 0.0)
    if not args.dry_run:
        if args.daily_cap_usd is None:
            print("refusing: a real run needs --daily-cap-usd (money gate: state the cap to the user first)")
            return 2
        if spent_today >= args.daily_cap_usd:
            print(f"daily cap reached: ${spent_today:.2f} >= ${args.daily_cap_usd:.2f}")
            return 0

    events = fetch_open_events(kget)
    found, reasons = scan(events, now, args.include_price_series)
    n_q = sum(len(v[1]) for v in found.values())
    # first sightings (a ticker is sighted once; its sighting quote is what qualified it)
    sightings = {r["ticker"]: r for r in read_jsonl(P["sightings"])}
    new_sight = []
    for et, (ev, mks) in found.items():
        for m in mks:
            if m["ticker"] not in sightings:
                row = {"ticker": m["ticker"], "event_ticker": et, "ts_sighted": iso(now), **quote_of(m)}
                sightings[m["ticker"]] = row
                new_sight.append(row)
    append_jsonl(P["sightings"], new_sight)
    todo = {et: (ev, [m for m in mks if m["ticker"] not in done]) for et, (ev, mks) in found.items()}
    todo = {et: v for et, v in todo.items() if v[1]}
    # backlog guard: forecast only markets first sighted within the last 24 h (else the 'first sighting' is stale)
    stale = 0
    for et in list(todo):
        ev, mks = todo[et]
        keep = [m for m in mks if (now - parse_ts(sightings[m["ticker"]]["ts_sighted"])) <= timedelta(hours=24)]
        stale += len(mks) - len(keep)
        if keep:
            todo[et] = (ev, keep)
        else:
            del todo[et]
    if args.events:
        want = set(args.events.split(","))
        todo = {et: v for et, v in todo.items() if et in want}
    order = sorted(todo, key=lambda et: min(m.get("close_time") or "" for m in todo[et][1]))
    scan_row = {"ts": iso(now), "run_id": run_id, "n_events_open": len(events),
                "n_markets_open": sum(len(e.get("markets") or []) for e in events), "reasons": dict(reasons),
                "qualifying_markets": n_q, "qualifying_events": len(found), "new_sightings": len(new_sight),
                "todo_markets": sum(len(v[1]) for v in todo.values()), "todo_events": len(todo), "stale_skipped": stale}
    append_jsonl(P["scan"], [scan_row])
    print(json.dumps({k: v for k, v in scan_row.items() if k != "reasons"}))
    if args.scan_only:
        return 0

    if args.dry_run:
        fcr = F.mock_forecaster(n=args.n_samples, use_tools=not args.no_tools, use_news=args.news)
        models, cli_ver = ["mock:mock"], "mock"
    else:
        llms = F.build_ensemble(args.models, effort=args.effort)
        rl = F.build(args.web_research, effort="low", tools="WebSearch") if args.web_research else None
        fcr = F.EventForecaster(llms, n_samples=args.n_samples, use_news=args.news, use_tools=not args.no_tools,
                                research_llm=rl)
        models, cli_ver = [l.name for l in llms] + ([f"research:{rl.name}"] if rl else []), F.cli_version()
    fees = FeeCache(kget)
    append_jsonl(P["log"], [{"kind": "run_start", "ts": iso(now), "run_id": run_id, "models": models,
                             "n_samples": args.n_samples, "effort": args.effort, "news": args.news,
                             "web_research": args.web_research, "daily_cap_usd": args.daily_cap_usd,
                             "todo_events": len(todo), "dry_run": args.dry_run}])
    n_ev = n_mk = n_bet = 0
    run_cost = 0.0
    for et in order[: args.max_events]:
        if not args.dry_run and spent_today + run_cost + args.event_reserve_usd > args.daily_cap_usd:
            print(f"stop: daily cap ${args.daily_cap_usd:.2f} would be exceeded (spent ${spent_today + run_cost:.2f})")
            break
        ev, mks = todo[et]
        mks = mks[: args.max_markets_per_event]
        evin = F.EventIn.from_api(ev, mks)
        as_of = utcnow()
        try:
            fc = fcr.forecast(evin, as_of=as_of)
        except Exception as e:  # noqa: BLE001
            append_jsonl(P["log"], [{"kind": "event_error", "ts": iso(utcnow()), "run_id": run_id, "event_ticker": et,
                                     "error": f"{type(e).__name__}: {str(e)[:300]}"}])
            continue
        ts_end = utcnow()
        run_cost += fc.cost_usd
        d = kget("/markets", {"event_ticker": et, "limit": 200}) or {}
        post = {m["ticker"]: quote_of(m) for m in d.get("markets") or []}
        rows = build_rows(run_id, ev, mks, fc, sightings, post, fees(ev.get("series_ticker") or ""), models, cli_ver, ts_end)
        append_jsonl(P["events"], [{"ts": iso(ts_end), "run_id": run_id, "event_ticker": et, "as_of": iso(fc.as_of),
                                    "seconds": fc.seconds, "cost_usd": round(fc.cost_usd, 5), "error": fc.error,
                                    "prompt_hash": fc.prompt_hash, "research_meta": fc.research_meta,
                                    "samples": fc.samples}])
        append_jsonl(P["log"], rows + [{"kind": "event_cost", "ts": iso(ts_end), "run_id": run_id, "event_ticker": et,
                                        "cost_usd": round(fc.cost_usd, 6), "n_markets": len(mks)}])
        n_ev += 1
        n_mk += len(rows)
        n_bet += sum(1 for r in rows if r["bet"])
        print(f"{et}: {len(rows)} mk, cost ${fc.cost_usd:.4f}, {fc.seconds}s, bets {sum(1 for r in rows if r['bet'])}"
              + (f", ERROR {fc.error}" if fc.error else ""))
    append_jsonl(P["log"], [{"kind": "run_end", "ts": iso(utcnow()), "run_id": run_id, "events": n_ev, "markets": n_mk,
                             "bets": n_bet, "cost_usd": round(run_cost, 5)}])
    print(f"run {run_id}: events {n_ev}, markets {n_mk}, paper bets {n_bet}, cost ${run_cost:.4f}")
    return 0


def cmd_spend(args) -> int:
    rows = read_jsonl(paths(args.dry_run, args.tag)["log"])
    for d, c in sorted(spend_by_day(rows).items()):
        print(d, f"${c:.4f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--dry-run", action="store_true", help="mock LLM, $0, writes *_dryrun.jsonl")
        p.add_argument("--tag", default=None, help="file suffix for a non-production run, e.g. costtest")
        p.add_argument("--events", default=None, help="comma list of event tickers to restrict to (cost test)")
        p.add_argument("--include-price-series", action="store_true")
        p.add_argument("--max-events", type=int, default=40)
        p.add_argument("--max-markets-per-event", type=int, default=40)
        p.add_argument("--models", default="claudecli:claude-opus-5-5,claudecli:claude-sonnet-5-5,claudecli:claude-opus-5-5,"
                                            "claudecli:claude-sonnet-5-5,claudecli:claude-opus-5-5")
        p.add_argument("--n-samples", type=int, default=5)
        p.add_argument("--effort", default="medium")
        p.add_argument("--news", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--no-tools", action="store_true")
        p.add_argument("--web-research", default=None, help="e.g. claudecli:claude-sonnet-5-5 (one WebSearch brief per event)")
        p.add_argument("--daily-cap-usd", type=float, default=None)
        p.add_argument("--event-reserve-usd", type=float, default=1.0, help="worst-case cost reserved before each event")
        p.set_defaults(fn=run, scan_only=(name == "scan"))
    p = sub.add_parser("spend")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tag", default=None)
    p.set_defaults(fn=cmd_spend)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
