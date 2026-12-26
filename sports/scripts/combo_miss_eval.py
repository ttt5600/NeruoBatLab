"""Score the one-leg-miss parlay test exactly as written in notes/combo_miss.md.  usage: combo_miss_eval.py [selftest | outcomes]"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_build import leg_info, leg_prob, sport  # noqa: E402
from reserved import reserved  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "combo_miss"
TICK = 0.001


def fair1(p):
    """P(at most one of the independent legs misses)"""
    d0, d1 = 1.0, 0.0
    for x in p:
        d0, d1 = d0 * x, d1 * x + d0 * (1 - x)
    return d0 + d1


def selftest():
    rng = np.random.default_rng(0)
    for k in range(2, 9):
        p = rng.uniform(.05, .98, k)
        b = sum(np.prod([q if w else 1 - q for q, w in zip(p, s)]) for s in itertools.product((0, 1), repeat=k) if sum(s) >= k - 1)
        assert abs(b - fair1(p)) < 1e-12
    print("fair1 = enumeration for 2-8 legs")


def boot(x, block, n=10000, level=.9833, seed=1):
    g = pd.DataFrame({"x": np.asarray(x), "b": np.asarray(block)}).groupby("b").x.agg(["sum", "count"]).to_numpy()
    if len(g) < 5:
        return np.nan, np.nan
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    m = g[i, 0].sum(1) / g[i, 1].sum(1)
    return tuple(np.quantile(m, [(1 - level) / 2, (1 + level) / 2]))


def load():
    rows = []
    for f in sorted((OUT / "raw").glob("*.json")) + sorted((OUT / "raw_extra").glob("*.json")):
        r = json.loads(f.read_text())
        for x in r["rows"]:
            L = x["legs"]
            info = [leg_info(g[1]) for g in L]
            games = [i[1] for i in info]
            cls = "O" if any(g is None for g in games) else ("X" if len(set(games)) == len(games) else "S")
            d = dict(t0=r["t0"], ticker=x["ticker"], created=x["created"], ts=x["ts"], n=float(x["n"]), P=float(x["P"]), taker=x["taker"], block=x["block"], miss=x["miss"],
                     k=len(L), cls=cls, sports="+".join(sorted({sport(i[0]) for i in info})), series="+".join(sorted({i[0] for i in info})), dur=r["dur"], quoted=False)
            for tag, key, end in (("", "q0", x["me"]), ("15", "q15", x["me"] + 900)):
                Q = r[key].get(str(x["me"]))
                if Q is None or len(L) > 10:
                    continue
                q = [leg_prob(Q.get(g[0]), end, g[2]) for g in L]
                if all(z is not None for z in q):
                    a = np.array([z[:4] for z in q])
                    d["fair" + tag] = fair1(a[:, 0])
                    if not tag:
                        d.update(quoted=True, lo=fair1(a[:, 1]), hi=fair1(a[:, 2]), max_spread=a[:, 3].max(), minleg=a[:, 0].min(), maxleg=a[:, 0].max(),
                                 fair_ask=fair1([z[5] for z in q]))
            rows.append(d)
    df = pd.DataFrame(rows).drop_duplicates("ticker").reset_index(drop=True)
    df["ts"] = pd.to_datetime(df.ts, format="ISO8601", utc=True)
    held = pd.Series([bool(reserved(t, x)) for t, x in zip(df.ticker, df.ts)], index=df.index)      # first trade inside the reserved window
    print("dropped, first trade 12-07..12-24:", int(held.sum()))
    df = df[~held].reset_index(drop=True)
    df["created"] = pd.to_datetime(df.created, format="ISO8601", utc=True)
    df["hour"], df["day"] = df.created.dt.floor("h"), df.created.dt.strftime("%m-%d")
    df["steady"] = df.quoted & (df.hi / df.lo - 1 <= .02) & (df.max_spread <= .10)
    fee = .07 * df.P * (1 - df.P)
    df["fee"] = fee
    for tag in ("", "15"):
        df["sell" + tag] = (df.P - TICK - df["fair" + tag]) / (1 - df.P + TICK)
        df["buy" + tag] = (df["fair" + tag] - df.P - fee) / (df.P + fee)
    df["markup"] = df.P / df.fair - 1
    return df


def line(name, x, col):
    x = x[x[col].notna()]
    if not len(x):
        return print(f"{name:34s} n 0")
    lo, hi = boot(x[col], x.hour)
    l5, h5 = boot(x[col], x.hour, level=.95)
    print(f"{name:34s} n {len(x):5d} hours {x.hour.nunique():3d}  {100 * x[col].mean():+7.2f}%  95% [{100 * l5:+.2f}, {100 * h5:+.2f}]  98.33% [{100 * lo:+.2f}, {100 * hi:+.2f}]  median {100 * x[col].median():+.2f}%")


def main():
    df = load()
    df.to_parquet(OUT / "trades.parquet")
    print("traded combos", len(df), "taker", df.taker.value_counts().to_dict(), "class", df.cls.value_counts().to_dict(), "block", int(df.block.sum()))
    b = df[(df.taker == "yes") & ~df.block.astype(bool) & df.k.between(2, 10) & df.P.between(.01, .99)]
    print("eligible", len(b), "quoted", round(b.quoted.mean(), 3), "steady", round(b.steady.mean(), 3))
    m = b[b.dur == 90]
    X = m[(m.cls == "X") & m.steady]
    print("\nTRIALS (steady, every leg a different game, 12-25 and 12-26)")
    line("M1 seller, one tick cheaper", X, "sell")
    line("M2 seller, >= 5 legs", X[X.k >= 5], "sell")
    line("M3 buyer after fee", X, "buy")
    print("\nMARKOUT, same bets 15 minutes later")
    for n, x in (("M1", X), ("M2", X[X.k >= 5])):
        line(n + " at trade, bets with a markout", x[x.sell15.notna()], "sell")
        line(n + " at +15 min", x, "sell15")
    line("M3 at +15 min", X, "buy15")
    print("\nBY DAY / LEGS / PRICE")
    for d, x in X.groupby("day"):
        line("seller " + d, x, "sell")
    for k, x in X.groupby("k"):
        line(f"seller {k} legs (mean price {x.P.mean():.2f})", x, "sell")
    for c, x in X.groupby(pd.cut(X.P, [0, .3, .5, .7, .85, .95, 1])):
        line(f"seller price {c}", x, "sell")
    line("markup on price (not a trial)", X, "markup")
    print("\nNO CLAIM: other groups")
    line("same-game, plain formula", m[(m.cls == "S") & m.steady], "sell")
    line("other, plain formula", m[(m.cls == "O") & m.steady], "sell")
    line("cross-game quoted, not steady", m[(m.cls == "X") & m.quoted & ~m.steady], "sell")
    line("launch days 12-03..06, cross-game", b[(b.dur != 90) & (b.cls == "X") & b.quoted], "sell")
    print("\nsize: median contracts", X.n.median(), " median premium $", round((X.n * X.P).median(), 2), " median seller collateral $", round((X.n * (1 - X.P)).median(), 2))


if __name__ == "__main__":
    selftest()
    if "selftest" not in sys.argv:
        main()
