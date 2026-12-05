"""Score one PortWatch publication Tuesday from the release_lag logger (READ-ONLY). Run after the Tuesday close, e.g.
  python rlag_logger_score.py 2026-12-08
Reads results/release_lag/logger/{pw_meta,books}.jsonl, fetches that Tuesday's Kalshi trades (public), writes
results/release_lag/logger/score_<date>.json with:
  T_seen (first CACHE-BUSTED poll showing all 7 days of the Mon..Sun week for all four chokepoints), lastEditDate,
  plain-URL (CDN-cached) flip time, sweep start (first 2-min bin with >= 200 contracts of winning-side taker buys at net >= 1c),
  lead = sweep start - T_seen, and the book at T_seen + 60 s: winning-side asks <= .97 (contracts, net $), paper bets.
Kalshi book format: yes_book / no_book = BIDS [price, size]; YES ask = 1 - best NO bid, NO ask = 1 - best YES bid.
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlag_tape import R, fee, trades  # noqa: E402

L = R / "logger"
PORT = {"KXHORMUZWEEKLY": "Strait of Hormuz", "KXSUEZWEEKLY": "Suez Canal", "KXBABELMANDEBWEEKLY": "Bab el-Mandeb Strait",
        "KXPANAMAWEEKLY": "Panama Canal", "KXHORMUZPEAK": "Strait of Hormuz"}


def load(name):
    p = L / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def main(tue: str) -> None:
    d_tue = date.fromisoformat(tue)
    sun = d_tue - timedelta(days=2)
    mon = sun - timedelta(days=6)
    days = {str(mon + timedelta(days=i)) for i in range(7)}
    meta = [m for m in load("pw_meta.jsonl") if m.get("t_poll", "").startswith(tue) or m.get("t_poll", "")[:10] == tue]
    t_seen, sums, peak = None, {}, None
    for m in meta:
        wk = m.get("week") or {}
        if all(days <= {d for d, _ in wk.get(p, [])} for p in set(PORT.values())):
            t_seen = pd.Timestamp(m["t_poll"])
            sums = {p: sum(n for d, n in wk[p] if d in days) for p in set(PORT.values())}
            peak = max(n for d, n in wk["Strait of Hormuz"] if d in days)
            last_edit = m.get("lastEditDate")
            break
    flip = next((m["t_poll"] for m in meta if str(m.get("max_date_cachehint", ""))[:10] == str(sun)), None)
    out = {"tuesday": tue, "week": [str(mon), str(sun)], "T_seen": str(t_seen), "sums": sums, "hormuz_peak": peak,
           "plain_url_flip": flip, "lastEditDate_at_seen": None if t_seen is None else
           str(pd.Timestamp(last_edit, unit="ms", tz="UTC"))}
    if t_seen is None:
        (L / f"score_{tue}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return
    books = pd.DataFrame([b for b in load("books.jsonl") if b["arm"] == "pw"])
    books["t_book"] = pd.to_datetime(books.t_book, utc=True)
    snap_t = books[books.t_book >= t_seen + pd.Timedelta(seconds=60)].t_book.min()
    snap = books[books.t_book == snap_t]
    bets, cap_k, cap_c, buys = [], 0.0, 0.0, []
    for _, b in snap.iterrows():
        s = b.ticker.split("-")[0]
        if s not in PORT or "-T" not in b.ticker:
            continue
        k = float(b.ticker.rsplit("-T", 1)[1])
        v = peak if s == "KXHORMUZPEAK" else sums[PORT[s]]
        win = "yes" if v > k else "no"
        opp = b.no_book if win == "yes" else b.yes_book  # bids on the other side = our asks
        asks = sorted(((1 - float(p), float(q)) for p, q in (opp or [])), key=lambda x: x[0])
        best = asks[0][0] if asks else None
        for a, q in asks:
            if a <= 0.97 and 1 - a - fee(a) >= 0.01:
                cap_k += q
                cap_c += q * (1 - a - fee(a))
        if best is not None and best <= 0.97:
            bets.append({"ticker": b.ticker, "win": win, "ask": round(best, 2), "net": round(1 - best - fee(best), 4)})
        tr = trades(b.ticker, pd.Timestamp(f"{tue}T06:00:00Z"), pd.Timestamp(b.close_time) + pd.Timedelta(minutes=1))
        if not tr.empty:
            p = tr["yes"] if win == "yes" else 1 - tr["yes"]
            w = tr.assign(p=p)
            w = w[w.taker == win]
            w = w.assign(net=1 - w.p - w.p.map(fee))
            buys.append(w[w.net >= 0.01])
    bb = pd.concat(buys) if buys else pd.DataFrame(columns=["t", "size"])
    bins = bb.groupby(bb.t.dt.floor("2min"))["size"].sum() if len(bb) else pd.Series(dtype=float)
    sweep = bins[bins >= 200].index.min() if (bins >= 200).any() else None
    out.update({"book_snapshot": str(snap_t), "decided_markets": int(len(snap)), "paper_bets": bets,
                "ask_present_share": len(bets) / max(1, len(snap)), "depth_contracts_le97": cap_k,
                "depth_net_usd_le97": round(cap_c, 2), "sweep_start": str(sweep),
                "lead_min": None if sweep is None else (sweep - t_seen) / pd.Timedelta(minutes=1)})
    (L / f"score_{tue}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
