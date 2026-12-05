"""arb_cells: how close are Novig / CDNA quotes to Kalshi on matched contracts? (descriptive; uses one raw hourly dump)

    python scripts/arb_cells_quotes.py [results/arb_cells/raw/full_YYYYMMDDTHHMM.json.gz]

Reads the raw dump (Novig catalog, Kalshi lists, CDNA tickers) and matches_latest.json written in the same cycle.
For each matched pair: Kalshi YES bid/ask vs the venue's equivalent bid/ask (Novig: bid(same), 1 - bid(comp);
CDNA: b, k), mid difference, exact-equality of the top quotes, and the cheapest pre-fee and post-fee round trip at the
top of book (sizes ignored; the pre-registered count lives in arb_cells_sampler.py). Quotes on each venue are read up to
~10 s apart (one league at a time), so this is a closeness census, not an arb test.
"""
from __future__ import annotations

import glob
import gzip
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "arb_cells"


def fee_k(p):  # per contract at C = 10, ceil to cent per leg (Kalshi; CDNA assumed the same)
    return math.ceil(round(0.07 * 10 * p * (1 - p) * 100, 6)) / 100 / 10


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(str(OUT / "raw" / "full_*.json.gz")))[-1]
    dump = json.load(gzip.open(path, "rt"))
    matches = json.load(open(OUT / "matches_latest.json"))
    km, nm, ct = {}, {}, {}
    for lg, d in dump.items():
        for ms in d["kalshi"].values():
            for m in ms:
                km[m["ticker"]] = m
        for m in d["novig_markets"]:
            nm[m["marketId"]] = m
        ct.update(d.get("cdna_tickers") or {})
    rows = []
    for p in matches:
        k = km.get(p["kt"])
        if not k:
            continue
        kb, ka = f(k.get("yes_bid_dollars")), f(k.get("yes_ask_dollars"))
        if not kb or not ka or ka >= 1 or kb <= 0:
            continue
        if p["venue"] == "cdna":
            t = ct.get(p["nm"])
            if not t:
                continue
            vb, va = f(t.get("b")), f(t.get("k"))
            fv = fee_k
        else:
            m = nm.get(p["nm"])
            if not m:
                continue
            o = {x["name"]: x for x in m["outcomes"]}
            same, comp = o.get(p["n_same_name"]), o.get(p["n_comp_name"])
            if not same or not comp:
                continue
            vb = f((same.get("bid") or {}).get("price"))
            cb = f((comp.get("bid") or {}).get("price"))
            va = None if cb is None else round(1 - cb, 4)
            coef = p.get("coef") or 0.0
            fv = (lambda q, c=coef: c * q * (1 - q))
        if not vb or not va or va >= 1 or vb <= 0:
            continue
        # round trips: K YES + V NO (= 1 - vb), or K NO (= 1 - kb) + V YES (va)
        rt1 = ka + (1 - vb)
        rt2 = (1 - kb) + va
        net1 = 1 - rt1 - fee_k(ka) - fv(1 - vb)
        net2 = 1 - rt2 - fee_k(1 - kb) - fv(va)
        rows.append({"venue": p["venue"], "family": p["family"], "live": p["live"], "dmid": ((vb + va) - (kb + ka)) / 2,
                     "eq": vb == kb and va == ka, "kspread": ka - kb, "vspread": va - vb,
                     "rt_pre": min(rt1, rt2), "net_post": max(net1, net2)})
    out = {"dump": Path(path).name, "pairs_with_two_sided_quotes": len(rows)}
    for venue in ("novig", "cdna"):
        for fam in ("all", "winner", "spread", "total", "prop"):
            rs = [r for r in rows if r["venue"] == venue and (fam == "all" or r["family"] == fam)]
            if not rs:
                continue
            ad = sorted(abs(r["dmid"]) for r in rs)
            out[f"{venue}/{fam}"] = {
                "n": len(rs),
                "median_abs_mid_diff_c": round(100 * st.median(ad), 2),
                "share_abs_mid_diff_le_0.5c": round(sum(1 for x in ad if x <= 0.005) / len(ad), 3),
                "share_top_quotes_identical": round(sum(1 for r in rs if r["eq"]) / len(rs), 3),
                "median_kalshi_spread_c": round(100 * st.median(r["kspread"] for r in rs), 2),
                "median_venue_spread_c": round(100 * st.median(r["vspread"] for r in rs), 2),
                "median_cheapest_round_trip_prefee": round(st.median(r["rt_pre"] for r in rs), 4),
                "share_round_trip_prefee_lt_1": round(sum(1 for r in rs if r["rt_pre"] < 1) / len(rs), 4),
                "max_net_postfee_c": round(100 * max(r["net_post"] for r in rs), 2),
                "share_net_postfee_ge_1c": round(sum(1 for r in rs if r["net_post"] >= 0.01) / len(rs), 4),
            }
    txt = json.dumps(out, indent=1)
    print(txt)
    (OUT / f"quotes_{Path(path).stem.replace('.json', '')}.json").write_text(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
