"""arb_cells: same-instant, fee-inclusive, size-backed cross-venue gaps, Kalshi vs Novig (READ-ONLY, public endpoints).

    python scripts/arb_cells_sampler.py run --until 2026-12-08T02:00Z [--cycle-s 60]
    python scripts/arb_cells_sampler.py report

Pre-registration: notes/arb_cells.md "PRE-REGISTRATION" (written before any paired quote was computed).

Endpoints (no key, no login):
  Novig  https://api.novig.com/v3/public/catalog/{events,markets,markets/{id}/book}  (documented "Public" tag,
         docs.novig.com/api-reference/spec-files/openapi-v3.json; CloudFront-cached: markets max-age 10 s, book 5 s)
  Kalshi https://api.elections.kalshi.com/trade-api/v2/{markets,markets/orderbooks}
Etiquette: honest UA; Kalshi <= 1 req/s, no Kalshi call 03:00-06:00Z or in minutes :00-:09 (live executor shares the
budget) -> the whole cycle is skipped then; Novig ~<= 1 req/s, back off 5 min on 403/429.

Package = buy-and-hold both legs as TAKER:
  KY: Kalshi YES(X) + Novig outcome NOT-X        KN: Kalshi NO(X) + Novig outcome X
  Kalshi YES ask = 1 - NO bid; NO ask = 1 - YES bid.  Novig ask(outcome i) = 1 - bid(outcome j), size = qty/100.
  fees: Kalshi ceil-to-cent(0.07 * sum q p(1-p)) per market leg; Novig coef * Pavg(1-Pavg) * N exact, coef by event
  status (preGame 0.03 / live 0.06 since 2026-12-01).  net(C) = [C - costK - costN - feeK - feeN] / C.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "arb_cells"
OUT.mkdir(parents=True, exist_ok=True)
KAPI = "https://api.elections.kalshi.com/trade-api/v2"
NAPI = "https://api.novig.com/v3/public"
UA = {"User-Agent": "arb_cells-research/0.1 (read-only; personal research)"}
ET = ZoneInfo("America/New_York")
C = 10
QUAL = 0.01
SKEW_MAX = 5.0

LEAGUES = {  # novig league -> kalshi series: (family, novig marketType)
    "NBA": {"KXNBAGAME": ("winner", "MONEY"), "KXNBASPREAD": ("spread", "SPREAD"), "KXNBATOTAL": ("total", "TOTAL"),
            "KXNBAPTS": ("prop", "POINTS"), "KXNBAREB": ("prop", "REBOUNDS"), "KXNBAAST": ("prop", "ASSISTS"),
            "KXNBA3PT": ("prop", "THREE_POINTERS_MADE"), "KXNBAPRA": ("prop", "POINTS_REBOUNDS_ASSISTS")},
    "NHL": {"KXNHLGAME": ("winner", "MONEY"), "KXNHLSPREAD": ("spread", "SPREAD"), "KXNHLTOTAL": ("total", "TOTAL"),
            "KXNHLPTS": ("prop", "POINTS"), "KXNHLGOAL": ("prop", "PLAYER_GOALS"), "KXNHLAST": ("prop", "ASSISTS")},
    "NCAAB": {"KXNCAAMBGAME": ("winner", "MONEY"), "KXNCAAMBSPREAD": ("spread", "SPREAD"),
              "KXNCAAMBTOTAL": ("total", "TOTAL")},
    "NFL": {"KXNFLGAME": ("winner", "MONEY"), "KXNFLSPREAD": ("spread", "SPREAD"), "KXNFLTOTAL": ("total", "TOTAL"),
            "KXNFLPASSYDS": ("prop", "PASSING_YARDS"), "KXNFLRECYDS": ("prop", "RECEIVING_YARDS"),
            "KXNFLREC": ("prop", "RECEPTIONS"), "KXNFLTD": ("prop", "TOUCHDOWNS")},
    "NCAAF": {"KXNCAAFGAME": ("winner", "MONEY"), "KXNCAAFSPREAD": ("spread", "SPREAD"),
              "KXNCAAFTOTAL": ("total", "TOTAL")},
}
PRO = {"NBA", "NHL", "NFL"}

_lock_k, _lock_n = threading.Lock(), threading.Lock()
_last = {"k": 0.0, "n": 0.0}
_count = {"k": 0, "n": 0, "n_err": 0, "k_err": 0}
_novig_block_until = [0.0]
S = requests.Session()
S.headers.update(UA)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def kalshi_ok(now: datetime | None = None) -> bool:
    now = now or utcnow()
    return not (3 <= now.hour < 6) and now.minute >= 10


def kget(path: str, params=None):
    """Kalshi GET, <= 1 req/s. Returns (json, t_recv)."""
    with _lock_k:
        if not kalshi_ok():
            raise RuntimeError("kalshi window closed")
        wait = 1.05 - (time.time() - _last["k"])
        if wait > 0:
            time.sleep(wait)
        _last["k"] = time.time()
        _count["k"] += 1
    r = S.get(f"{KAPI}{path}", params=params, timeout=30)
    t = time.time()
    if r.status_code == 429:
        _count["k_err"] += 1
        time.sleep(10)
        raise RuntimeError("kalshi 429")
    r.raise_for_status()
    return r.json(), t


def nget(path: str, params=None, spacing: float = 0.6):
    """Novig public GET. Returns (json, t_recv, age_s, x_cache)."""
    if time.time() < _novig_block_until[0]:
        raise RuntimeError("novig backoff")
    with _lock_n:
        wait = spacing - (time.time() - _last["n"])
        if wait > 0:
            time.sleep(wait)
        _last["n"] = time.time()
        _count["n"] += 1
    r = S.get(f"{NAPI}{path}", params=params, timeout=30)
    t = time.time()
    if r.status_code in (403, 429):
        _count["n_err"] += 1
        ra = r.headers.get("Retry-After")
        _novig_block_until[0] = time.time() + (float(ra) if ra and ra.isdigit() else 300)
        raise RuntimeError(f"novig {r.status_code}")
    r.raise_for_status()
    age = float(r.headers.get("Age") or 0)
    return r.json(), t, age, r.headers.get("X-Cache", "")


# ---------------------------------------------------------------- normalisation / matching
def norm(s: str) -> str:
    s = s.lower().replace("&", "and")
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def subseq(abbr: str, full: str) -> bool:
    a, b = re.sub("[^a-z]", "", abbr.lower()), re.sub("[^a-z]", "", full.lower())
    i = 0
    for ch in b:
        if i < len(a) and a[i] == ch:
            i += 1
    return bool(a) and i == len(a)


def kdate(game_key: str):
    m = re.match(r"(\d{2})([A-Z]{3})(\d{2})", game_key)
    if not m:
        return None
    return datetime.strptime(m.group(0), "%y%b%d").date()


def team_uuid(cs) -> str | None:
    if not isinstance(cs, dict):
        return None
    for k, v in cs.items():
        if k.endswith("_team"):
            return v
    return None


def f(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def fee_k(levels_basis: float) -> float:
    return math.ceil(round(0.07 * levels_basis * 100, 6)) / 100


def novig_ask(bid: dict | None):
    """Ask to buy outcome i given best bid on the other outcome j."""
    if not bid or bid.get("price") is None:
        return None, 0.0
    return round(1 - float(bid["price"]), 4), float(bid.get("qty") or 0) / 100.0


# ---------------------------------------------------------------- data pulls
def kalshi_series_markets(series: str) -> tuple[list, float]:
    out, cursor, t = [], None, 0.0
    for _ in range(10):
        p = {"series_ticker": series, "status": "open", "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        d, t = kget("/markets", p)
        out += d.get("markets") or []
        cursor = d.get("cursor")
        if not cursor:
            break
    return out, t


def novig_league(league: str):
    evs, t_e, age_e, _ = nget("/catalog/events", {"league": league, "status": "OPEN_PREGAME,OPEN_INGAME",
                                                  "limit": 5000})
    events = {e["eventId"]: e for e in evs.get("items") or []}
    mk, after, t_m, age_m = [], None, 0.0, 0.0
    for _ in range(6):
        p = {"league": league, "eventStatus": "OPEN_PREGAME,OPEN_INGAME", "limit": 5000}
        if after:
            p["after"] = after
        d, t_m, age_m, _ = nget("/catalog/markets", p)
        mk += d.get("items") or []
        after = d.get("next")
        if not after:
            break
    return events, mk, t_m - age_m


def match_league(league: str, events: dict, nmk: list, kmk: dict) -> tuple[list, dict]:
    """Return list of pairs and match stats. kmk: series -> markets."""
    series = LEAGUES[league]
    stats = {"k_games": 0, "matched_games": 0, "pairs": 0, "unmatched_games": []}
    # Kalshi games from the winner series
    wser = [s for s, (fam, _) in series.items() if fam == "winner"][0]
    games = {}
    for m in kmk.get(wser, []):
        gk = m["event_ticker"].split("-", 1)[1]
        g = games.setdefault(gk, {"teams": {}, "date": kdate(gk)})
        g["teams"][team_uuid(m.get("custom_strike"))] = {"name": m.get("yes_sub_title") or "", "ticker": m["ticker"],
                                                       "code": m["ticker"].rsplit("-", 1)[-1]}
    stats["k_games"] = len(games)
    # Novig events by ET date
    by_date = {}
    for e in events.values():
        d = datetime.fromtimestamp(e["startsTs"] / 1000, timezone.utc).astimezone(ET).date()
        by_date.setdefault(d, []).append(e)
    nm_by_event = {}
    for m in nmk:
        nm_by_event.setdefault(m["eventId"], []).append(m)
    pairs = []
    for gk, g in games.items():
        if len(g["teams"]) != 2 or g["date"] is None:
            continue
        best = None
        for e in by_date.get(g["date"], []):
            desc = e.get("description") or ""
            if " @ " not in desc:
                continue
            away, home = desc.split(" @ ", 1)
            na, nh = norm(away), norm(home)
            roles, ok = {}, True
            for tu, t in g["teams"].items():
                n = norm(t["name"])
                ia, ih = bool(n) and n in na, bool(n) and n in nh
                if ia and not ih:
                    roles[tu] = "away"
                elif ih and not ia:
                    roles[tu] = "home"
            if not roles or len(set(roles.values())) != len(roles):
                continue
            need = 2 if league not in PRO else 1
            if len(roles) < need:
                continue
            if len(roles) == 1:
                tu0 = next(iter(roles))
                other = [x for x in g["teams"] if x != tu0][0]
                roles[other] = "home" if roles[tu0] == "away" else "away"
            score = sum(1 for tu, t in g["teams"].items() if norm(t["name"]) in (na + nh))
            if best is None or score > best[0]:
                best = (score, e, roles, away, home)
        if not best:
            stats["unmatched_games"].append(gk)
            continue
        _, e, roles, away, home = best
        stats["matched_games"] += 1
        live = e.get("status") == "OPEN_INGAME"
        nms = nm_by_event.get(e["eventId"], [])
        # role -> novig subjectId
        role_subj = {}
        money = [m for m in nms if m["marketType"] == "MONEY" and len(m["outcomes"]) == 2]
        if money:
            o = money[0]["outcomes"]
            role_subj = {"home": o[0].get("subjectId"), "away": o[1].get("subjectId")}
        else:
            for m in nms:
                if m["marketType"] == "SPREAD" and len(m["outcomes"]) == 2:
                    for o in m["outcomes"]:
                        ab = o["name"].split(" ")[0]
                        h, a = subseq(ab, home), subseq(ab, away)
                        if h and not a:
                            role_subj["home"] = o.get("subjectId")
                        elif a and not h:
                            role_subj["away"] = o.get("subjectId")
                    if len(role_subj) == 2:
                        break
        subj_of_k = {tu: role_subj.get(r) for tu, r in roles.items()}
        base = {"league": league, "game": gk, "n_event": e["eventId"], "live": live, "n_desc": e.get("description")}
        for ser, (fam, ntype) in series.items():
            for km in kmk.get(ser, []):
                if km["event_ticker"].split("-", 1)[1] != gk:
                    continue
                cands = [m for m in nms if m["marketType"] == ntype and len(m["outcomes"]) == 2]
                same = comp = nmkt = None
                if fam == "winner":
                    sj = subj_of_k.get(team_uuid(km.get("custom_strike")))
                    for m in cands:
                        ids = [o.get("subjectId") for o in m["outcomes"]]
                        if sj and sj in ids:
                            i = ids.index(sj)
                            nmkt, same, comp = m, m["outcomes"][i], m["outcomes"][1 - i]
                            break
                elif fam == "spread":
                    sj = subj_of_k.get(team_uuid(km.get("custom_strike")))
                    ks = f(km.get("floor_strike"))
                    for m in cands:
                        if f(m.get("strike")) != ks or ks is None:
                            continue
                        fav = [o for o in m["outcomes"] if re.search(r"\s-\d", o["name"])]
                        if len(fav) == 1 and fav[0].get("subjectId") == sj and sj:
                            nmkt, same = m, fav[0]
                            comp = [o for o in m["outcomes"] if o is not fav[0]][0]
                            break
                elif fam == "total":
                    ks = f(km.get("floor_strike"))
                    for m in cands:
                        if f(m.get("strike")) == ks and ks is not None:
                            ov = [o for o in m["outcomes"] if o["name"].lower().startswith("over")]
                            if len(ov) == 1:
                                nmkt, same = m, ov[0]
                                comp = [o for o in m["outcomes"] if o is not ov[0]][0]
                                break
                else:  # prop
                    ks = f(km.get("floor_strike"))
                    kname = norm((km.get("title") or "").split(":")[0])
                    for m in cands:
                        if f(m.get("strike")) != ks or ks is None:
                            continue
                        desc = m.get("description") or ""
                        pname = norm(re.sub(r"\s+[\d.]+\s+[A-Z_]+$", "", desc))
                        if pname and pname == kname:
                            ov = [o for o in m["outcomes"] if o["name"].lower().startswith("over")]
                            if len(ov) == 1:
                                nmkt, same = m, ov[0]
                                comp = [o for o in m["outcomes"] if o is not ov[0]][0]
                                break
                if nmkt is None:
                    continue
                fee = nmkt.get("fee") or {}
                rate = fee.get("live") if live else fee.get("preGame")
                coef = f((rate or {}).get("coefficient"), 0.0) if rate else 0.0
                pairs.append(dict(base, family=fam, series=ser, kt=km["ticker"], nm=nmkt["marketId"],
                                  n_same=same["outcomeId"], n_comp=comp["outcomeId"], n_same_name=same["name"],
                                  n_comp_name=comp["name"], strike=f(km.get("floor_strike")), coef=coef,
                                  k_title=km.get("title"), km=km, nmk=nmkt, same=same, comp=comp))
    stats["pairs"] = len(pairs)
    return pairs, stats


def screen(p: dict) -> list[dict]:
    km, same, comp = p["km"], p["same"], p["comp"]
    ya, yas = f(km.get("yes_ask_dollars")), f(km.get("yes_ask_size_fp"), 0.0)
    na_, nas = f(km.get("no_ask_dollars")), f(km.get("yes_bid_size_fp"), 0.0)
    out = []
    # KY: Kalshi YES + Novig comp (ask comp = 1 - bid(same)); KN: Kalshi NO + Novig same (ask = 1 - bid(comp))
    for d, pk, sk, (pn, sn) in (("KY", ya, yas, novig_ask(same.get("bid"))),
                                ("KN", na_, nas, novig_ask(comp.get("bid")))):
        if pk is None or pn is None or not (0 < pk < 1) or not (0 < pn < 1):
            continue
        fk = fee_k(C * pk * (1 - pk)) / C
        fn = p["coef"] * pn * (1 - pn)
        out.append({"dir": d, "pk": pk, "sk": sk, "pn": pn, "sn": sn, "net": round(1 - pk - pn - fk - fn, 5)})
    return out


def walk(levels, n):
    need, cost, basis = n, 0.0, 0.0
    for p, q in levels:
        take = min(need, q)
        if take <= 0:
            break
        cost += take * p
        basis += take * p * (1 - p)
        need -= take
        if need <= 1e-9:
            break
    filled = n - max(need, 0)
    return cost, basis, filled


def confirm(p: dict, d: str) -> dict:
    """Back-to-back Novig book + Kalshi orderbook; re-read once if Novig view older than 3 s."""
    rec = {"ts": utcnow().isoformat(timespec="seconds"), "kt": p["kt"], "nm": p["nm"], "dir": d,
           "family": p["family"], "league": p["league"], "game": p["game"], "live": p["live"], "coef": p["coef"]}
    for attempt in range(2):
        nb, tn, age, xc = nget(f"/catalog/markets/{p['nm']}/book", {"depth": 20}, spacing=0.3)
        kb, tk = kget("/markets/orderbooks", [("tickers", p["kt"])])
        if age <= 3 or attempt == 1:
            break
        time.sleep(max(0.0, 5.3 - age - (time.time() - tn)))
    asof_n = tn - age
    ob = ((kb.get("orderbooks") or [{}])[0].get("orderbook_fp")) or {}
    kyes = sorted((float(a), float(b)) for a, b in ob.get("yes_dollars") or [])
    kno = sorted((float(a), float(b)) for a, b in ob.get("no_dollars") or [])
    if d == "KY":   # buy Kalshi YES = lift NO bids at 1-p; buy Novig comp = match resting bids on SAME at 1-p
        klv = sorted((round(1 - a, 4), b) for a, b in kno)
        nlv = sorted((round(1 - float(o["price"]), 4), float(o["qty"]) / 100) for o in nb.get("orders", {}).get(p["n_same"], []))
    else:
        klv = sorted((round(1 - a, 4), b) for a, b in kyes)
        nlv = sorted((round(1 - float(o["price"]), 4), float(o["qty"]) / 100) for o in nb.get("orders", {}).get(p["n_comp"], []))
    ck, bk, fk_ = walk(klv, C)
    cn, bn, fn_ = walk(nlv, C)
    net = None
    if fk_ >= C - 1e-9 and fn_ >= C - 1e-9:
        pavg = cn / C
        net = (C - ck - cn - fee_k(bk) - p["coef"] * pavg * (1 - pavg) * C) / C
    # largest size with net >= 1c (coarse grid)
    maxc = 0
    for n in (1, 5, 10, 20, 50, 100, 200, 500):
        a1, b1, f1 = walk(klv, n)
        a2, b2, f2 = walk(nlv, n)
        if f1 < n - 1e-9 or f2 < n - 1e-9:
            break
        pv = a2 / n
        if (n - a1 - a2 - fee_k(b1) - p["coef"] * pv * (1 - pv) * n) / n >= QUAL:
            maxc = n
    rec.update({"net10": None if net is None else round(net, 5), "skew_s": round(abs(tk - asof_n), 2),
                "n_age": age, "n_xcache": xc, "k_top": klv[:5], "n_top": nlv[:5], "max_c_1c": maxc,
                "k_seq": None, "n_seq": nb.get("seq")})
    rec["qual"] = bool(net is not None and net >= QUAL and rec["skew_s"] <= SKEW_MAX)
    return rec


# ---------------------------------------------------------------- CDNA (Crypto.com Derivatives North America)
# Public, unauthenticated (exchange-developer.crypto.com/fcm-b2c/v1/docs). Not CDN-cached (CF-Cache-Status DYNAMIC).
# Each instrument = one binary YES; "No" = sell YES at the bid. Taker fee 0.07*C*P(1-P) (help.crypto.com 10208780),
# rounding unstated -> ceil-to-cent per leg (conservative, as Kalshi). Pre-registration amendment A1 (notes).
CAPI = "https://api.crypto.com/fcm/v1/public"
CLG = {"NBA": "NBA", "NHL": "NHL", "NFL": "NFL", "CFB": "NCAAF", "CBB": "NCAAB"}
CPROP = {("NBA", "Total Points"): ("KXNBAPTS", None), ("NBA", "Total Rebounds"): ("KXNBAREB", None),
         ("NBA", "Total Assists"): ("KXNBAAST", None), ("NBA", "Total 3-Pointers Made"): ("KXNBA3PT", None),
         ("NBA", "Total Points, Rebounds, & Assists"): ("KXNBAPRA", None),
         ("NFL", "Total Passing Yards"): ("KXNFLPASSYDS", None), ("NFL", "Total Receiving Yards"): ("KXNFLRECYDS", None),
         ("NFL", "Total Receptions"): ("KXNFLREC", None), ("NFL", "To Score a Touchdown"): ("KXNFLTD", 0.5),
         ("NFL", "To Score 2+ Touchdowns"): ("KXNFLTD", 1.5),
         ("NHL", "Total Points"): ("KXNHLPTS", None), ("NHL", "Total Assists"): ("KXNHLAST", None),
         ("NHL", "To Score a Goal"): ("KXNHLGOAL", 0.5), ("NHL", "Total Goals"): ("KXNHLGOAL", None)}
_lock_c = threading.Lock()
_last["c"] = 0.0
_count["c"] = 0
_count["c_err"] = 0


def cget(path: str, params=None, spacing: float = 0.12):
    with _lock_c:
        wait = spacing - (time.time() - _last["c"])
        if wait > 0:
            time.sleep(wait)
        _last["c"] = time.time()
        _count["c"] += 1
    r = S.get(f"{CAPI}{path}", params=params, timeout=30)
    t = time.time()
    if r.status_code == 429:
        _count["c_err"] += 1
        time.sleep(5)
        raise RuntimeError("cdna 429")
    r.raise_for_status()
    d = r.json()
    if d.get("code") not in (0, None):
        _count["c_err"] += 1
        raise RuntimeError(f"cdna code {d.get('code')} {str(d.get('message'))[:80]}")
    return d, t


class CdnaCat:
    """Full-Game sports instruments, refreshed incrementally (get-instruments since=<ns>)."""

    def __init__(self):
        self.ins: dict = {}
        self.last = 0.0

    def refresh(self, days: float = 5.0) -> int:
        t_start = time.time()
        since = int((t_start - days * 86400) * 1e9) if not self.ins else int((self.last - 1800) * 1e9)
        cur, n = None, 0
        for _ in range(90):
            p = {"since": since, "limit": 1000, "inst_type": "BINARY_OPTION"}
            if cur:
                p["cursor"] = cur
            d, _ = cget("/get-instruments", p, spacing=0.3)
            res = d.get("result") or {}
            it = res.get("data") or []
            for x in it:
                m = (x.get("event_details") or {}).get("metaData") or {}
                if m.get("PREDICT_CATEGORY") != "Sports" or m.get("LEAGUE") not in CLG \
                        or m.get("PREDICT_PERIOD_TYPE") != "Full-Game":
                    continue
                n += 1
                self.ins[x["symbol"]] = {
                    "sym": x["symbol"], "ev": x.get("underlying_symbol"), "lg": CLG[m["LEAGUE"]],
                    "clg": m["LEAGUE"], "mt": m.get("PREDICT_MARKET_TYPE"), "ct": m.get("PREDICT_CONTRACT_TYPE"),
                    "part": m.get("PARTICIPANT"), "ot": m.get("PREDICT_OUTCOME_TYPE"), "val": f(m.get("PREDICT_VALUE")),
                    "away": m.get("AWAY_PARTICIPANT") or "", "home": m.get("HOME_PARTICIPANT") or "",
                    "date": m.get("EVENT_DATE"), "tradable": x.get("tradable"), "name": x.get("display_name")}
            cur = res.get("next_cursor")
            if not cur or not it:
                break
        cutoff = utcnow() - timedelta(hours=8)
        for s in [s for s, v in self.ins.items()
                  if not v["date"] or datetime.fromisoformat(v["date"]) < cutoff]:
            self.ins.pop(s)
        self.last = t_start
        return n


def cdna_pairs(league: str, kmk: dict, cat: CdnaCat) -> tuple[list, dict]:
    series = LEAGUES[league]
    fam_ser = {fam: s for s, (fam, _) in series.items() if fam != "prop"}
    stats = {"k_games": 0, "matched_games": 0, "pairs": 0}
    wser = fam_ser["winner"]
    games = {}
    for m in kmk.get(wser, []):
        gk = m["event_ticker"].split("-", 1)[1]
        g = games.setdefault(gk, {"teams": {}, "date": kdate(gk)})
        g["teams"][team_uuid(m.get("custom_strike"))] = {"name": m.get("yes_sub_title") or "", "km": m}
    stats["k_games"] = len(games)
    kidx = {}  # (game, series) -> markets
    for ser, ms in kmk.items():
        for m in ms:
            kidx.setdefault((m["event_ticker"].split("-", 1)[1], ser), []).append(m)
    cev = {}
    for v in cat.ins.values():
        if v["lg"] == league and v["date"]:
            cev.setdefault(v["ev"], []).append(v)
    by_date = {}
    for ev, ins in cev.items():
        d = datetime.fromisoformat(ins[0]["date"]).astimezone(ET).date()
        by_date.setdefault(d, []).append(ev)
    pairs = []
    for gk, g in games.items():
        if len(g["teams"]) != 2 or g["date"] is None:
            continue
        best = None
        for ev in by_date.get(g["date"], []):
            i0 = cev[ev][0]
            na, nh = norm(i0["away"]), norm(i0["home"])
            roles = {}
            for tu, t in g["teams"].items():
                n = norm(t["name"])
                ia, ih = bool(n) and n in na, bool(n) and n in nh
                if ia and not ih:
                    roles[tu] = "away"
                elif ih and not ia:
                    roles[tu] = "home"
            if not roles or len(set(roles.values())) != len(roles):
                continue
            if len(roles) < (1 if league in PRO else 2):
                continue
            if len(roles) == 1:
                tu0 = next(iter(roles))
                other = [x for x in g["teams"] if x != tu0][0]
                roles[other] = "home" if roles[tu0] == "away" else "away"
            if best is None or len(roles) > best[0]:
                best = (len(roles), ev, roles)
        if not best:
            continue
        _, ev, roles = best
        stats["matched_games"] += 1
        tu_of_role = {r: tu for tu, r in roles.items()}
        i0 = cev[ev][0]
        role_of_name = {i0["away"]: "away", i0["home"]: "home"}
        live = datetime.fromisoformat(i0["date"]) <= utcnow()
        for ins in cev[ev]:
            km, fam = None, None
            if ins["mt"] == "Game Line" and ins["ct"] == "Moneyline":
                r = role_of_name.get(ins["part"]) or {"Home": "home", "Away": "away"}.get(ins["ot"])
                tu = tu_of_role.get(r)
                if tu and tu in g["teams"]:
                    km, fam = g["teams"][tu]["km"], "winner"
            elif ins["mt"] == "Game Line" and ins["ct"] in ("Spread", "Puck Line") and ins["val"] is not None \
                    and ins["val"] < 0:
                tu = tu_of_role.get(role_of_name.get(ins["part"]))
                for m in kidx.get((gk, fam_ser.get("spread")), []):
                    if team_uuid(m.get("custom_strike")) == tu and f(m.get("floor_strike")) == -ins["val"]:
                        km, fam = m, "spread"
                        break
            elif ins["mt"] == "Game Line" and ins["ct"] in ("Total Points", "Total Goals") and ins["ot"] == "Over":
                for m in kidx.get((gk, fam_ser.get("total")), []):
                    if f(m.get("floor_strike")) == ins["val"]:
                        km, fam = m, "total"
                        break
            elif ins["mt"] == "Player Prop" and (ins["clg"], ins["ct"]) in CPROP and ins["ot"] in ("Over", "Yes"):
                ser, fixed = CPROP[(ins["clg"], ins["ct"])]
                strike = fixed if fixed is not None else ins["val"]
                pn = norm(ins["part"] or "")
                for m in kidx.get((gk, ser), []):
                    if f(m.get("floor_strike")) == strike and norm((m.get("title") or "").split(":")[0]) == pn and pn:
                        km, fam = m, "prop"
                        break
            if km is None:
                continue
            pairs.append({"venue": "cdna", "league": league, "game": gk, "n_event": ev, "live": live,
                          "n_desc": f"{i0['away']} @ {i0['home']}", "family": fam, "series": km["ticker"].split("-")[0],
                          "kt": km["ticker"], "nm": ins["sym"], "n_same_name": ins["name"], "n_comp_name": "(sell)",
                          "strike": f(km.get("floor_strike")), "coef": 0.07, "k_title": km.get("title"), "km": km,
                          "c_tradable": ins.get("tradable")})
    stats["pairs"] = len(pairs)
    return pairs, stats


def cdna_tickers(syms: list[str]) -> dict:
    out = {}
    chunks = [syms[i:i + 100] for i in range(0, len(syms), 100)]

    def one(ch):
        d, t = cget("/get-tickers", {"instrument_name": ",".join(ch)})
        return {x["i"]: dict(x, _t=t) for x in (d.get("result") or {}).get("data") or []}

    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(one, chunks):
            out.update(res)
    return out


def screen_cdna(p: dict, tk: dict | None) -> list[dict]:
    if not tk:
        return []
    km = p["km"]
    ya, na_ = f(km.get("yes_ask_dollars")), f(km.get("no_ask_dollars"))
    cb, ca = f(tk.get("b")), f(tk.get("k"))
    out = []
    # CL: buy CDNA YES at ask + Kalshi NO;  CS: sell CDNA YES at bid (cost 1-b) + Kalshi YES
    for d, pk, pc in (("CL", na_, ca), ("CS", ya, None if cb is None else round(1 - cb, 4))):
        if pk is None or pc is None or not (0 < pk < 1) or not (0 < pc < 1):
            continue
        fk = fee_k(C * pk * (1 - pk)) / C
        fc = fee_k(C * pc * (1 - pc)) / C
        out.append({"dir": d, "pk": pk, "sk": None, "pn": pc, "sn": None, "net": round(1 - pk - pc - fk - fc, 5),
                    "c_t": tk.get("t"), "c_recv": tk.get("_t")})
    return out


def confirm_cdna(p: dict, d: str) -> dict:
    rec = {"ts": utcnow().isoformat(timespec="seconds"), "venue": "cdna", "kt": p["kt"], "nm": p["nm"], "dir": d,
           "family": p["family"], "league": p["league"], "game": p["game"], "live": p["live"], "coef": 0.07}
    kb, tk = kget("/markets/orderbooks", [("tickers", p["kt"])])
    cb, tc = cget("/get-book", {"instrument_name": p["nm"], "depth": 20})
    book = ((cb.get("result") or {}).get("data") or [{}])[0]
    ob = ((kb.get("orderbooks") or [{}])[0].get("orderbook_fp")) or {}
    kyes = sorted((float(a), float(b)) for a, b in ob.get("yes_dollars") or [])
    kno = sorted((float(a), float(b)) for a, b in ob.get("no_dollars") or [])
    if d == "CL":   # CDNA YES at asks + Kalshi NO (= 1 - YES bids)
        clv = sorted((float(x[0]), float(x[1])) for x in book.get("asks") or [])
        klv = sorted((round(1 - a, 4), b) for a, b in kyes)
    else:           # sell CDNA YES into bids (cost 1 - bid) + Kalshi YES (= 1 - NO bids)
        clv = sorted((round(1 - float(x[0]), 4), float(x[1])) for x in book.get("bids") or [])
        klv = sorted((round(1 - a, 4), b) for a, b in kno)
    ck, bk, fk_ = walk(klv, C)
    cc, bc, fc_ = walk(clv, C)
    net = None
    if fk_ >= C - 1e-9 and fc_ >= C - 1e-9:
        net = (C - ck - cc - fee_k(bk) - fee_k(bc)) / C
    maxc = 0
    for n in (1, 5, 10, 20, 50, 100, 200, 500):
        a1, b1, f1 = walk(klv, n)
        a2, b2, f2 = walk(clv, n)
        if f1 < n - 1e-9 or f2 < n - 1e-9:
            break
        if (n - a1 - a2 - fee_k(b1) - fee_k(b2)) / n >= QUAL:
            maxc = n
    # v2 (12-05 03:25Z, critic fix): skew_s now implements A1 AS WRITTEN = |Kalshi receipt - CDNA book t| (book t = time the
    # CDNA book last changed); v1 logged |CDNA receipt - Kalshi receipt| (kept as skew_rr, secondary). Frozen = book unchanged
    # > 60 s at receipt (Wiggins case). qual = A1 rule; qual_rr = v1 rule.
    bt = (book.get("t") or 0) / 1000.0
    skew_a1 = round(abs(tk - bt), 2) if bt else None
    lag = round(tc - bt, 2) if bt else None
    rec.update({"net10": None if net is None else round(net, 5), "skew_s": skew_a1, "skew_rr": round(abs(tc - tk), 2),
                "k_recv": round(tk, 3), "c_recv": round(tc, 3), "c_book_t": book.get("t"), "c_book_lag_s": lag,
                "c_frozen60": bool(lag is not None and lag > 60), "c_tradable": p.get("c_tradable"),
                "k_top": klv[:5], "n_top": clv[:5], "max_c_1c": maxc, "v": 2})
    ok_net = net is not None and net >= QUAL
    rec["qual"] = bool(ok_net and skew_a1 is not None and skew_a1 <= SKEW_MAX)
    rec["qual_rr"] = bool(ok_net and rec["skew_rr"] <= SKEW_MAX)
    return rec


def confirm_any(p: dict, d: str) -> dict:
    return confirm_cdna(p, d) if p.get("venue") == "cdna" else confirm(p, d)


# ---------------------------------------------------------------- run loop
class Episodes:
    def __init__(self):
        self.open: dict = {}
        self.fh = open(OUT / "episodes.jsonl", "a")

    def update(self, rec: dict, pair: dict):
        key = (rec["kt"], rec["nm"], rec["dir"])
        now = time.time()
        venue = rec.get("venue", "novig")
        ep = self.open.get(key)
        if rec["qual"]:
            if ep is None:
                ep = self.open[key] = {"venue": venue, "kt": rec["kt"], "nm": rec["nm"], "dir": rec["dir"],
                                       "family": rec["family"],
                                       "league": rec["league"], "game": rec["game"], "live": rec["live"],
                                       "first": rec["ts"], "t_first": now, "t_last": now, "last": rec["ts"],
                                       "n": 0, "max_net": rec["net10"], "pair": pair, "closed_by": None}
            ep["t_last"], ep["last"], ep["n"] = now, rec["ts"], ep["n"] + 1
            ep["max_net"] = max(ep["max_net"], rec["net10"])
        elif ep is not None:
            self.close(key, rec["ts"], "nonqual_confirm")

    def close(self, key, ts, why):
        ep = self.open.pop(key)
        ep["closed_by"], ep["close_ts"] = why, ts
        ep["dur_s_lower"] = round(ep["t_last"] - ep["t_first"], 1)
        ep["dur_s_upper"] = round(time.time() - ep["t_first"], 1)
        ep.pop("pair", None)
        self.fh.write(json.dumps(ep) + "\n")
        self.fh.flush()


def slim(p: dict) -> dict:
    return {k: v for k, v in p.items() if k not in ("km", "nmk", "same", "comp")}


def cycle(cf, sf, eps: Episodes, last_full_dump: list, cat: CdnaCat | None = None) -> dict:
    t0 = time.time()
    summ = {"ts": utcnow().isoformat(timespec="seconds"), "leagues": {}, "screen_hist": {}, "n_pairs": 0,
            "n_cand": 0, "n_conf": 0, "n_qual": 0, "cdna": {}, "screen_hist_cdna": {}, "n_pairs_cdna": 0,
            "n_cand_cdna": 0, "n_conf_cdna": 0, "n_qual_cdna": 0}
    ccands = []
    allpairs, cands, rawdump = [], [], {}
    for lg, series in LEAGUES.items():
        try:
            events, nmk, n_asof = novig_league(lg)
            kmk, kt = {}, {}
            for ser in series:
                kmk[ser], kt[ser] = kalshi_series_markets(ser)
        except Exception as ex:  # noqa: BLE001
            summ["leagues"][lg] = {"error": str(ex)[:200]}
            continue
        pairs, st = match_league(lg, events, nmk, kmk)
        st["unmatched_games"] = st["unmatched_games"][:30]
        st["k_span_s"] = round(max(kt.values()) - n_asof, 1) if kt else None
        summ["leagues"][lg] = st
        if time.time() - last_full_dump[0] > 3600:
            rawdump[lg] = {"novig_events": list(events.values()), "novig_markets": nmk, "kalshi": kmk}
        for p in pairs:
            p["k_t"], p["n_asof"] = kt[p["series"]], n_asof
            for s in screen(p):
                b = math.floor(s["net"] * 100)
                summ["screen_hist"][b] = summ["screen_hist"].get(b, 0) + 1
                if s["net"] >= -0.03:
                    sf.write(json.dumps({"ts": summ["ts"], **{k: p[k] for k in ("league", "game", "family", "kt", "nm",
                             "live", "coef", "strike", "n_same_name", "k_title")}, **s,
                             "pair_skew_s": round(p["k_t"] - n_asof, 1)}) + "\n")
                if s["net"] >= 0.0:
                    cands.append((s["net"], p, s["dir"]))
        allpairs += pairs
        if cat is not None and cat.ins:
            try:
                cp, cst = cdna_pairs(lg, kmk, cat)
                tks = cdna_tickers(sorted({p["nm"] for p in cp}))
                cst["tickers"] = len(tks)
                cst["k_to_c_s"] = round(max([t["_t"] for t in tks.values()] or [0]) - min(kt.values()), 1)
            except Exception as ex:  # noqa: BLE001
                cst, cp, tks = {"error": str(ex)[:200]}, [], {}
            summ["cdna"][lg] = cst
            if rawdump.get(lg) is not None:
                rawdump[lg]["cdna_tickers"] = tks
            for p in cp:
                p["k_t"] = kt[p["series"]] if p["series"] in kt else None
                for s in screen_cdna(p, tks.get(p["nm"])):
                    b = math.floor(s["net"] * 100)
                    summ["screen_hist_cdna"][b] = summ["screen_hist_cdna"].get(b, 0) + 1
                    if s["net"] >= -0.03:
                        sf.write(json.dumps({"ts": summ["ts"], "venue": "cdna", **{k: p[k] for k in (
                            "league", "game", "family", "kt", "nm", "live", "strike", "n_same_name", "k_title")},
                            **s}) + "\n")
                    if s["net"] >= 0.0:
                        ccands.append((s["net"], p, s["dir"]))
            summ["n_pairs_cdna"] += len(cp)
            allpairs += cp
    summ["n_pairs"] = len(allpairs) - summ["n_pairs_cdna"]
    if rawdump:
        with gzip.open(OUT / "raw" / f"full_{utcnow():%Y%m%dT%H%M}.json.gz", "wt") as g:
            json.dump(rawdump, g)
        last_full_dump[0] = time.time()
        (OUT / "matches_latest.json").write_text(json.dumps(
            [{k: p.get(k, "novig" if k == "venue" else None) for k in ("venue", "league", "game", "n_desc", "family",
              "kt", "k_title", "nm", "n_same_name", "n_comp_name", "strike", "coef", "live")} for p in allpairs],
            indent=0))
    cands.sort(key=lambda x: -x[0])
    ccands.sort(key=lambda x: -x[0])
    summ["n_cand"], summ["n_cand_cdna"] = len(cands), len(ccands)
    for net, p, d in cands[:12] + ccands[:12]:
        if not kalshi_ok():
            break
        try:
            rec = confirm_any(p, d)
        except Exception as ex:  # noqa: BLE001
            cf.write(json.dumps({"ts": utcnow().isoformat(timespec="seconds"), "kt": p["kt"], "nm": p["nm"],
                                 "dir": d, "error": str(ex)[:200]}) + "\n")
            continue
        rec["screen_net"] = net
        rec["stage"] = "cycle"
        cf.write(json.dumps(rec) + "\n")
        sfx = "_cdna" if p.get("venue") == "cdna" else ""
        summ["n_conf" + sfx] += 1
        summ["n_qual" + sfx] += int(rec["qual"])
        eps.update(rec, slim(p))
    # episodes whose pair was not even a screen candidate this cycle are closed
    cand_keys = {(p["kt"], p["nm"], d) for _, p, d in cands + ccands}
    for key in [k for k in eps.open if k not in cand_keys]:
        eps.close(key, summ["ts"], "screen_gone")
    summ["dur_s"] = round(time.time() - t0, 1)
    summ["calls"] = dict(_count)
    return summ


def reconfirm_open(cf, eps: Episodes, pairs_by_key: dict):
    for key, ep in list(eps.open.items()):
        if not kalshi_ok():
            return
        p = pairs_by_key.get(key)
        if p is None:
            continue
        try:
            rec = confirm_any(p, key[2])
        except Exception as ex:  # noqa: BLE001
            cf.write(json.dumps({"ts": utcnow().isoformat(timespec="seconds"), "kt": key[0], "error": str(ex)[:200]}) + "\n")
            continue
        rec["stage"] = "reconfirm"
        cf.write(json.dumps(rec) + "\n")
        eps.update(rec, slim(p))


def cmd_run(a) -> int:
    until = datetime.strptime(a.until, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
    (OUT / "raw").mkdir(exist_ok=True)
    eps = Episodes()
    last_dump = [0.0]
    cat = CdnaCat() if a.cdna else None
    print(f"run until {until.isoformat()} cycle {a.cycle_s}s cdna={bool(cat)}", flush=True)
    with open(OUT / "confirms.jsonl", "a") as cf, open(OUT / "cycles.jsonl", "a") as yf:
        while utcnow() < until:
            if not kalshi_ok():
                for key in list(eps.open):
                    eps.close(key, utcnow().isoformat(timespec="seconds"), "window_closed")
                time.sleep(20)
                continue
            t0 = time.time()
            day = utcnow().strftime("%Y%m%d")
            if cat is not None and time.time() - cat.last > 900:
                try:
                    n = cat.refresh()
                    print(json.dumps({"cdna_refresh": n, "catalog": len(cat.ins)}), flush=True)
                except Exception as ex:  # noqa: BLE001
                    print(json.dumps({"cdna_refresh_error": str(ex)[:200]}), flush=True)
            with gzip.open(OUT / f"screen_{day}.jsonl.gz", "at") as sf:
                try:
                    summ = cycle(cf, sf, eps, last_dump, cat)
                except Exception as ex:  # noqa: BLE001
                    summ = {"ts": utcnow().isoformat(timespec="seconds"), "error": str(ex)[:300]}
            yf.write(json.dumps(summ) + "\n")
            yf.flush()
            cf.flush()
            print(json.dumps({k: summ.get(k) for k in ("ts", "n_pairs", "n_cand", "n_conf", "n_qual", "n_pairs_cdna",
                                                       "n_cand_cdna", "n_conf_cdna", "n_qual_cdna", "dur_s", "error")}),
                  flush=True)
            # between cycles: re-confirm open gaps every ~15 s
            pairs_by_key = {(ep["kt"], ep["nm"], ep["dir"]): ep.get("pair") for ep in eps.open.values()}
            pairs_by_key = {k: v for k, v in pairs_by_key.items() if v}
            while time.time() - t0 < a.cycle_s:
                if eps.open and pairs_by_key:
                    time.sleep(min(15, max(0, a.cycle_s - (time.time() - t0))))
                    reconfirm_open(cf, eps, pairs_by_key)
                    cf.flush()
                else:
                    time.sleep(max(0, min(5, a.cycle_s - (time.time() - t0))))
    for key in list(eps.open):
        eps.close(key, utcnow().isoformat(timespec="seconds"), "run_end")
    return 0


# ---------------------------------------------------------------- report
def q(xs, ps=(0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)):
    xs = sorted(xs)
    if not xs:
        return {}
    return {f"p{int(p * 100)}": round(xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))], 5) for p in ps}


def _tsf(c: dict) -> float:
    return datetime.fromisoformat(c["ts"]).timestamp()


def a1_status(c: dict) -> str:
    """CDNA skew under A1 as written, |Kalshi receipt - CDNA book t|. v2 rows: exact. v1 rows did not log the Kalshi
    receipt; it lies in [ts, ts + 3.5] (ts = floor-second confirm start; <= 1.05 s limiter wait + request) -> yes/amb/no."""
    if c.get("v") == 2:
        return "yes" if c.get("skew_s") is not None and c["skew_s"] <= SKEW_MAX else "no"
    bt = (c.get("c_book_t") or 0) / 1000.0
    if not bt:
        return "no"
    lo = _tsf(c) - bt
    hi = lo + 3.5
    mn = 0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
    mx = max(abs(lo), abs(hi))
    return "yes" if mx <= SKEW_MAX else ("amb" if mn <= SKEW_MAX else "no")


def c_lag(c: dict):
    if c.get("c_book_lag_s") is not None:
        return c["c_book_lag_s"]
    bt = (c.get("c_book_t") or 0) / 1000.0
    return (_tsf(c) - bt) if bt else None


def net10_fee_per_ct(c: dict):
    """Sensitivity: CDNA fee rounded up to the cent PER CONTRACT (rounding unstated by CDNA); Kalshi as charged."""
    if c.get("net10") is None:
        return None
    ck, bk, fk_ = walk([tuple(x) for x in c["k_top"]], C)
    cost_c, fee_c, need = 0.0, 0.0, C
    for pr, qty in c["n_top"]:
        take = min(need, qty)
        if take <= 0:
            break
        cost_c += take * pr
        fee_c += take * math.ceil(round(0.07 * pr * (1 - pr) * 100, 6)) / 100
        need -= take
    if fk_ < C - 1e-9 or need > 1e-9:
        return None
    return (C - ck - cost_c - fee_k(bk) - fee_c) / C


def rebuild_episodes(rows: list, qf) -> list:
    """Episodes from confirm rows: a run of qualifying confirms on one (kt, nm, dir) ends at the next non-qualifying
    confirm of that key; same-key runs < 300 s apart merge (pre-reg: new event needs >= 5 min without qualifying)."""
    by = {}
    for c in rows:
        if c.get("error") or "dir" not in c:
            continue
        by.setdefault((c["kt"], c["nm"], c["dir"]), []).append(c)
    eps = []
    for key, rs in by.items():
        rs.sort(key=_tsf)
        cur = None
        runs = []
        for c in rs:
            if qf(c):
                if cur is None:
                    cur = {"kt": key[0], "nm": key[1], "dir": key[2], "family": c["family"], "league": c["league"],
                           "game": c["game"], "live": c["live"], "first": c["ts"], "t_first": _tsf(c), "n": 0,
                           "max_net": c["net10"], "end_t": None}
                cur["n"] += 1
                cur["last"], cur["t_last"] = c["ts"], _tsf(c)
                cur["max_net"] = max(cur["max_net"], c["net10"])
                cur["max_c_1c"] = max(cur.get("max_c_1c", 0), c.get("max_c_1c") or 0)
            elif cur is not None:
                cur["end_t"] = _tsf(c)
                runs.append(cur)
                cur = None
        if cur is not None:
            runs.append(cur)
        merged = []
        for r in runs:
            if merged and r["t_first"] - merged[-1]["t_last"] < 300:
                m = merged[-1]
                m["n"] += r["n"]
                m["max_net"] = max(m["max_net"], r["max_net"])
                m["max_c_1c"] = max(m["max_c_1c"], r["max_c_1c"])
                m["last"], m["t_last"], m["end_t"] = r["last"], r["t_last"], r["end_t"]
                m["merged"] = m.get("merged", 1) + 1
            else:
                merged.append(dict(r))
        for m in merged:
            m["dur_s_lower"] = round(m["t_last"] - m["t_first"], 1)
            m["dur_s_upper"] = round((m["end_t"] if m["end_t"] else m["t_last"] + 60) - m["t_first"], 1)
        eps += merged
    eps.sort(key=lambda e: e["t_first"])
    return eps


def ep_summary(ev: list) -> dict:
    r = {"episodes": len(ev), "days_with_episode": len({e["first"][:10] for e in ev}),
         "games_with_episode": len({e["game"] for e in ev}),
         "family_level_events": len({(e["game"], e["family"], e["dir"], e["first"][:10]) for e in ev}),
         "episode_max_net": q([e["max_net"] for e in ev]),
         "episode_dur_lower_s": q([e["dur_s_lower"] for e in ev]),
         "episode_dur_upper_s": q([e["dur_s_upper"] for e in ev]), "episodes_by_family": {}}
    for e in ev:
        k = f"{e['league']}/{e['family']}/{'live' if e['live'] else 'pre'}"
        r["episodes_by_family"][k] = r["episodes_by_family"].get(k, 0) + 1
    return r


def cmd_report(a) -> int:
    cyc = [json.loads(l) for l in open(OUT / "cycles.jsonl")] if (OUT / "cycles.jsonl").exists() else []
    conf = [json.loads(l) for l in open(OUT / "confirms.jsonl")] if (OUT / "confirms.jsonl").exists() else []
    raw_eps = [json.loads(l) for l in open(OUT / "episodes.jsonl")] if (OUT / "episodes.jsonl").exists() else []
    ok = [c for c in cyc if "n_pairs" in c]
    rep = {"window": [ok[0]["ts"] if ok else None, ok[-1]["ts"] if ok else None], "cycles_ok": len(ok),
           "cycles_err": len(cyc) - len(ok), "kalshi_open_hours_covered": round(len(ok) * 60 / 3600, 1),
           "scoring": "PRIMARY = <venue>.prereg.episodes (Novig: pre-reg rule; CDNA: A1 skew as written, v1 rows counted "
                      "only when the bound is certain). >= 20 SUCCESS, < 5 KILL. Other rule blocks are sensitivities."}
    for venue, hk, pk in (("novig", "screen_hist", "n_pairs"), ("cdna", "screen_hist_cdna", "n_pairs_cdna")):
        hist = {}
        for c in ok:
            for b, n in (c.get(hk) or {}).items():
                hist[int(b)] = hist.get(int(b), 0) + n
        cv = [c for c in conf if c.get("venue", "novig") == venue]
        good = [c for c in cv if c.get("net10") is not None]
        r = {
            "cycles_with_pairs": sum(1 for c in ok if c.get(pk)), "pairs_per_cycle": q([c.get(pk, 0) for c in ok]),
            "screen_rows": sum(hist.values()), "screen_rows_ge0": sum(n for b, n in hist.items() if b >= 0),
            "screen_rows_ge1c": sum(n for b, n in hist.items() if b >= 1),
            "screen_hist_cents_top": dict(sorted(hist.items())[-15:]),
            "confirms": len(cv), "confirm_errors": sum(1 for c in cv if c.get("error")),
            "confirms_with_10ct_both": len(good),
            "confirm_net10_quantiles": q([c["net10"] for c in good]),
            "confirm_net10_ge0": sum(1 for c in good if c["net10"] >= 0),
            "confirm_net10_ge1c": sum(1 for c in good if c["net10"] >= QUAL),
            "confirm_skew_quantiles": q([c["skew_s"] for c in good if c.get("skew_s") is not None]),
            "run_loop_episodes_raw": sum(1 for e in raw_eps if e.get("venue", "novig") == venue),
        }
        net_ok = lambda c: c.get("net10") is not None and c["net10"] >= QUAL  # noqa: E731
        if venue == "novig":
            rules = {"prereg": lambda c: bool(c.get("qual"))}
        else:
            rr = lambda c: net_ok(c) and (c["skew_rr"] if c.get("skew_rr") is not None else  # noqa: E731
                                          c.get("skew_s", 99.0)) <= SKEW_MAX
            rules = {
                "prereg": lambda c: net_ok(c) and a1_status(c) == "yes",
                "prereg_incl_ambiguous_v1": lambda c: net_ok(c) and a1_status(c) in ("yes", "amb"),
                "receipt_skew_v1rule": rr,
                "receipt_skew_not_frozen60": lambda c: rr(c) and (c_lag(c) is not None and c_lag(c) <= 60),
                "prereg_cdna_fee_ceil_per_contract": lambda c: a1_status(c) == "yes" and
                (net10_fee_per_ct(c) or -1) >= QUAL,
            }
            r["confirms_v2"] = sum(1 for c in cv if c.get("v") == 2)
            r["confirms_v2_frozen60"] = sum(1 for c in cv if c.get("c_frozen60"))
            r["confirms_v2_not_tradable"] = sum(1 for c in cv if c.get("v") == 2 and c.get("c_tradable") is False)
        for name, qf in rules.items():
            ev = rebuild_episodes(cv, qf)
            b = ep_summary(ev)
            b["qualifying_confirms"] = sum(1 for c in cv if not c.get("error") and "dir" in c and qf(c))
            if name == "prereg":
                b["episode_list"] = [{k: e.get(k) for k in ("kt", "nm", "dir", "family", "live", "first", "last", "n",
                                                            "max_net", "max_c_1c", "dur_s_lower", "dur_s_upper")}
                                     for e in ev][:200]
                n = b["episodes"]
                b["verdict_vs_prereg"] = ("SUCCESS (>= 20)" if n >= 20 else "KILL (< 5)" if n < 5 else
                                          "RARE (5-19)") + " -- final only after the 72 h window"
            r[name] = b
        rep[venue] = r
    rep["last_cycle_leagues"] = ok[-1].get("leagues") if ok else None
    rep["last_cycle_cdna"] = ok[-1].get("cdna") if ok else None
    txt = json.dumps(rep, indent=1, default=str)
    print(txt)
    (OUT / f"report_{utcnow():%Y%m%dT%H%MZ}.json").write_text(txt)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--until", required=True)
    r.add_argument("--cycle-s", type=float, default=60)
    r.add_argument("--cdna", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    return {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
