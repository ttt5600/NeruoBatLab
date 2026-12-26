"""Fair value of a Kalshi parlay that allows misses, from live leg quotes. Read-only; places nothing.

    combo_miss_fair.py --miss 1 --price .12 KXNFLGAME-...-BUF:yes KXNBAGAME-...-LAL:no
Legs must be in different games (it assumes they are independent). `low` uses what each leg could be SOLD for, so a price below `low` is cheap even
if every mid is too high. Compares with the plain-parlay value too: a quote near `plain` is the launch-day mistake of notes/combo_miss.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_build import leg_info  # noqa: E402


def at_most(p, m):
    """P(at most m of the independent legs miss)"""
    d = [1.0] + [0.0] * m
    for x in p:
        d = [d[i] * x + (d[i - 1] * (1 - x) if i else 0.0) for i in range(m + 1)]
    return sum(d)


def main():
    from kx_throttle import kget
    a = argparse.ArgumentParser()
    a.add_argument("legs", nargs="+")
    a.add_argument("--miss", type=int, default=1)
    a.add_argument("--price", type=float)
    a = a.parse_args()
    mid, low, games = [], [], []
    for leg in a.legs:
        t, side = leg.rsplit(":", 1)
        m = (kget(f"/markets/{t}", {}) or {}).get("market")
        if not m or side not in ("yes", "no"):
            sys.exit(f"cannot read {leg}")
        b, k = float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"])
        if b <= 0 or k >= 1:
            sys.exit(f"{t}: no two-sided quote ({b} / {k}), so no fair value")
        b, k = (b, k) if side == "yes" else (1 - k, 1 - b)
        mid.append((b + k) / 2)
        low.append(b)
        games.append(leg_info(m["event_ticker"])[1])
        print(f"  {leg:60s} bid {b:.3f} ask {k:.3f}")
    if None in games or len(set(games)) < len(games):
        print("  WARNING: legs share a game, or are not games: not independent, the numbers below are not a fair value")
    f, lo, pl = at_most(mid, a.miss), at_most(low, a.miss), at_most(mid, 0)
    print(f"fair {f:.3f}   low {lo:.3f}   plain parlay (no miss) {pl:.3f}")
    if a.price:
        c = a.price + .07 * a.price * (1 - a.price)
        print(f"price {a.price:.3f}, with fee {c:.3f}: value per $ staked {100 * (f / c - 1):+.0f}% at mids, {100 * (lo / c - 1):+.0f}% at low")


if __name__ == "__main__":
    main()
