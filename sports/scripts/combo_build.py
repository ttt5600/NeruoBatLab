"""Build one row per sampled combo trade: class, legs, same-minute fair value (product of leg mids), markup. NO outcomes here."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "combo_seller"
GAME = re.compile(r"^(\d{2})([A-Z]{3})(\d{2})(\d{4})?([A-Z0-9]{3,})$")
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
SPORT = [("NFL", "NFL"), ("NCAAF", "NCAAF"), ("NCAAMB", "NCAAB"), ("NCAAWB", "NCAAB"), ("NCAAB", "NCAAB"), ("WNBA", "WNBA"),
         ("NBA", "NBA"), ("NHL", "NHL"), ("MLB", "MLB"), ("ATP", "tennis"), ("WTA", "tennis"), ("ITF", "tennis"), ("UFC", "UFC")]


def leg_info(event_ticker):
    """(series, game key or None, ET date or None)"""
    p = event_ticker.split("-")
    if len(p) < 2:
        return p[0], None, None
    m = GAME.match(p[1])
    if not m or not re.search(r"[A-Z]{2}", m.group(5)) or m.group(2) not in MON:
        return p[0], None, None
    return p[0], p[1], f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}"


def sport(series):
    s = series[2:]
    for k, v in SPORT:
        if s.startswith(k):
            return v
    return "soccer/other"


def leg_prob(c, me, side):
    """-> mid, mid_lo, mid_hi, spread, constant?  Quote state during the trade's minute."""
    if c is None:
        return None
    e, bl, bh, bc, al, ah, ac = c[0], *[float(x) for x in c[1:]]
    if e < me:  # carried forward: no update in the minute
        bl = bh = bc
        al = ah = ac
    if bl <= 0 or ah >= 1 or ah - bl > 0.5:
        return None
    lo, hi, mid = (bl + al) / 2, (bh + ah) / 2, (bc + ac) / 2
    const = bl == bh and al == ah
    if side == "no":
        lo, hi, mid = 1 - hi, 1 - lo, 1 - mid
    # price the SELLER would pay to hedge this leg (buy the leg at the ask), per leg
    ask = ah if side == "yes" else 1 - bl
    return mid, lo, hi, ah - bl, const, ask


def build(mode="dev"):
    rows, legrows = [], []
    for f in sorted((OUT / f"raw_{mode}").glob("*.json")):
        r = json.loads(f.read_text())
        t0, me = r["t0"], r.get("minute_end")
        for tk, ct, n, p, side, blk in r["trades"]:
            m = r["markets"].get(tk)
            if m is None or not m["legs"]:
                rows.append(dict(t0=t0, ticker=tk, ts=ct, n=float(n), P=float(p), taker=side, block=blk, k=np.nan))
                continue
            info = [leg_info(l[1]) for l in m["legs"]]
            games = [i[1] for i in info]
            if any(g is None for g in games):
                cls = "O"
            else:
                cls = "X" if len(set(games)) == len(games) else "S"
            q = [leg_prob(r["candles"].get(l[0]), me, l[2]) for l in m["legs"]] if len(m["legs"]) <= 10 else [None]
            d = dict(t0=t0, ticker=tk, ts=ct, n=float(n), P=float(p), taker=side, block=blk, k=len(m["legs"]), miss=m["miss"],
                     cls=cls, n_games=len(set(games)), day=max([i[2] for i in info if i[2]], default=None),
                     day0=min([i[2] for i in info if i[2]], default=None),
                     sports="+".join(sorted({sport(i[0]) for i in info})), created=m["created"],
                     quoted=all(x is not None for x in q), sig="|".join(sorted(l[0] + ":" + l[2] for l in m["legs"])))
            if d["quoted"]:
                a = np.array([x[:4] for x in q])
                d.update(fair=a[:, 0].prod(), fair_lo=a[:, 1].prod(), fair_hi=a[:, 2].prod(), max_spread=a[:, 3].max(),
                         const=all(x[4] for x in q), ask_prod=float(np.prod([x[5] for x in q])), minleg=a[:, 0].min())
            rows.append(d)
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df.ts, format="ISO8601", utc=True)
    df["fee_mult"] = np.where(df.ticker.str.startswith("KXMVECROSSCATEGORY0"), 0.0, 0.035)
    df["fee"] = df.fee_mult * df.P * (1 - df.P)
    df["coll"] = 1 - df.P + df.fee
    df["steady"] = (df.fair_hi / df.fair_lo - 1 <= 0.02) & (df.max_spread <= 0.10)
    df["markup"] = df.P / df.fair - 1
    df["ev"] = (df.P - df.fee - df.fair) / df.coll
    t = df.P - 0.001
    df["ev_1tick"] = (t - df.fee_mult * t * (1 - t) - df.fair) / (1 - t + df.fee_mult * t * (1 - t))
    df.to_parquet(OUT / f"trades_{mode}.parquet")
    return df


if __name__ == "__main__":
    df = build(sys.argv[1] if len(sys.argv) > 1 else "dev")
    print(df.shape, df.t0.nunique(), "slices")
    print(df.groupby("taker").n.agg(["size", "sum"]))
    y = df[(df.taker == "yes")]
    print(y.cls.value_counts(dropna=False), y.quoted.mean(), y.steady.mean())
    print(y[y.steady].groupby("cls")[["markup", "ev"]].describe(percentiles=[.05, .25, .5, .75, .95]).T.to_string())
