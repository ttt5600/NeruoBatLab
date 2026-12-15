"""KSACK1 dev scoring (prereg notes/kfg_port.md). KXNFLTEAMSACK, T = nflverse kickoff - 60 min, DEV = kickoff <
2026-10-26 00:20Z only (sealed rows are dropped BEFORE quotes/outcomes are joined).
usage: kfp_sack_dev.py --side defn|off [--mech]   (--mech: matching/timing checks only, no outcomes)
Inputs: results/derived_ladders/ev/{markets,starts,q}_KXNFLTEAMSACK.* (T-60 quotes), results/kfg_port/nfl_sack/preds_2026.parquet,
        results/kfg_port/nfl_sack/close_q.jsonl (last candle <= kickoff, for CLV; optional)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(Path.home() / "agent-harness" / "lib"))
import traps, kfp_core as C
DL = ROOT / "results" / "derived_ladders" / "ev"; OUT = ROOT / "results" / "kfg_port" / "nfl_sack"
S = "KXNFLTEAMSACK"
SEALED_FROM = pd.Timestamp("2026-10-26 00:20", tz="UTC")
FIX = {"JAC": "JAX", "LAR": "LA"}
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

def markets():
    m = pd.read_parquet(DL / f"markets_{S}.parquet")
    m = m[m.src == "live"].copy()
    tail = m.ticker.str.split("-").str[2]
    m["kteam"] = tail.str.extract(r"^([A-Z]+)")[0]; m["k"] = tail.str.extract(r"(\d+)$")[0].astype(int)
    m["team"] = m.kteam.replace(FIX)
    m["edate"] = pd.to_datetime(m.event_ticker.str.split("-").str[1].str[:7], format="%y%b%d")
    s = pd.read_csv(Path.home() / ".claude/quant-kalshi/data/nfl_schedule.csv"); s = s[s.season == 2026].copy()
    s["kick"] = pd.to_datetime(s.gameday + " " + s.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    s["gd"] = pd.to_datetime(s.gameday)
    long = pd.concat([s.assign(team=s.home_team), s.assign(team=s.away_team)])[["game_id", "week", "gd", "kick", "team"]]
    x = m.merge(long, on="team"); x = x[(x.gd - x.edate).abs() <= pd.Timedelta(days=1)]
    assert not x.duplicated("ticker").any() and (x.groupby("event_ticker").game_id.nunique() == 1).all()
    print("live markets", len(m), "matched", len(x), "events", x.event_ticker.nunique(), "games", x.game_id.nunique())
    return x

def load(side, mech=False):
    x = markets()
    x["T"] = (x.kick - EPOCH) // pd.Timedelta(seconds=1) - 3600
    dev = x[x.kick < SEALED_FROM].copy()          # sealed dropped here, before any quote/outcome join
    print("DEV events", dev.event_ticker.nunique(), "kick", dev.kick.min(), "..", dev.kick.max(), "| sealed events left out",
          x[x.kick >= SEALED_FROM].event_ticker.nunique())
    q = {}
    for l in (DL / f"q_{S}.jsonl").open():
        j = json.loads(l)
        if j["event"] in set(dev.event_ticker): q[j["event"]] = j
    dev["T_cache"] = dev.event_ticker.map(lambda e: q[e]["T"] if e in q else np.nan)
    off = (dev.T_cache - dev["T"]) / 60
    print("cached-quote T (ESPN start - 60) minus nflverse kickoff - 60, minutes:", off.describe().round(2).to_dict())
    dev = dev[off.abs() <= 5].copy()
    rows = []
    for r in dev.itertuples():
        qq = q[r.event_ticker]["q"].get(r.ticker)
        rows.append({"ticker": r.ticker, **({"ask": float(qq["ask"]), "bid": float(qq["bid"]), "end": qq["end"], "vol6h": qq["vol6h"]} if qq else {})})
    dev = dev.merge(pd.DataFrame(rows), on="ticker", how="left", validate="one_to_one")
    traps.check_epoch_seconds(dev["T"].values, "T")
    assert (dev.end.dropna() <= dev.T_cache[dev.end.notna()]).all()
    ot = (pd.to_datetime(dev.open_time, utc=True, format="mixed") - EPOCH) // pd.Timedelta(seconds=1)
    dev["valid"] = (ot <= dev["T"]) & (dev.bid > 0) & (dev.ask < 1) & (dev.ask > dev.bid)
    dev["stale_min"] = (dev.T_cache - dev.end) / 60
    pr = pd.read_parquet(OUT / "preds_2026.parquet")
    key = "defn" if side == "defn" else "off"
    pr = pr[["game_id", key, "mu"] + [f"p{k}" for k in range(1, 9)]].rename(columns={key: "team"})
    dev = traps.checked_merge(dev, pr, on=["game_id", "team"], how="left", validate="many_to_one")
    dev["p"] = [getattr(r, f"p{r.k}") for r in dev.itertuples()]
    dev["unit"] = dev.game_id + "_" + dev.team; dev["cluster"] = dev.game_id
    dev["day"] = dev.kick.dt.tz_convert("America/New_York").dt.date.astype(str)
    cf = OUT / "close_q.jsonl"
    if cf.exists():
        cq, src = {}, {}
        for l in cf.open():
            j = json.loads(l)
            for tk, v in j["qc"].items():
                if v and v.get("ask") is not None and v.get("bid") is not None: cq[tk] = v; src[tk] = "live"
        hf = OUT / "hist_close.jsonl"   # amendment A2: trade-only historical candles for events behind the cutoff
        if hf.exists():
            for l in hf.open():
                j = json.loads(l); v = j["qc"]
                if v and j["ticker"] not in cq and v.get("ask") is not None and v.get("bid") is not None:
                    cq[j["ticker"]] = v; src[j["ticker"]] = "hist"
        ok = lambda t: t in cq and float(cq[t]["bid"]) > 0 and float(cq[t]["ask"]) < 1
        dev["cmid"] = dev.ticker.map(lambda t: (float(cq[t]["ask"]) + float(cq[t]["bid"])) / 2 if ok(t) else np.nan)
        dev["clv_src"] = dev.ticker.map(lambda t: src.get(t) if ok(t) else None)
        dev["close_stale_min"] = dev.ticker.map(lambda t: (int(cq[t].get("end")) if ok(t) else np.nan))
        dev["close_stale_min"] = ((dev.kick - EPOCH) // pd.Timedelta(seconds=1) - dev.close_stale_min) / 60
    if mech:
        print("valid quotes", int(dev.valid.sum()), "of", len(dev), "| stale min median", dev.stale_min.median(),
              "| p by k", dev.groupby("k").p.mean().round(3).to_dict(), "| spread by k",
              dev[dev.valid].assign(sp=lambda d: d.ask - d.bid).groupby("k").sp.median().to_dict())
        return dev
    dev["y"] = (dev.result == "yes").astype(int)
    return dev

if __name__ == "__main__":
    side = sys.argv[sys.argv.index("--side") + 1]
    mech = "--mech" in sys.argv
    d = load(side, mech)
    if mech: sys.exit(0)
    b = C.settle(C.pick(d))
    pl = C.placebo(d, n=200)
    res = {"rule": "KSACK1", "side": side, "main": C.summary(b, "KSACK1 dev", pl)}
    # base-rate control B0: the same rule with a constant ladder = 2021-25 empirical P(sacks >= k) (no team info)
    base = json.load(open(OUT / "base_rates.json"))
    d0 = d.assign(p=d.k.map(lambda k: base[str(k)]))
    res["B0_base_rate"] = C.summary(C.settle(C.pick(d0)), "B0 constant ladder")
    # sensitivity (not the decision): quotes <= 60 min stale
    res["fresh60"] = C.summary(C.settle(C.pick(d[d.stale_min <= 60])), "quotes <= 60 min stale")
    # descriptive calibration per rung (valid quotes): outcome rate, mid, model; Brier(mid) - Brier(model)
    v = d[d.valid].assign(mid=lambda x: (x.ask + x.bid) / 2, sp=lambda x: x.ask - x.bid)
    cal = []
    for k, g in v.groupby("k"):
        bm, bp = (g.mid - g.y) ** 2, (g.p - g.y) ** 2
        lo, hi = C.boot_mean((bm - bp).values, g.cluster.values, n=4000)
        cal.append({"k": int(k), "n": len(g), "rate": g.y.mean(), "mid": g.mid.mean(), "model": g.p.mean(), "spread_med": g.sp.median(),
                    "dBrier_mid_minus_model": float((bm - bp).mean()), "ci": [lo, hi]})
    res["calibration"] = cal
    if "clv" in b:   # amendment A2: CLV by close-quote source
        for srcn in ("live", "hist"):
            bs = b[b.clv_src == srcn]
            if len(bs):
                lo, hi = C.boot_mean(bs.clv, bs.cluster)
                res[f"clv_{srcn}"] = {"n": int(len(bs)), "mean_c": float(100 * bs.clv.mean()), "ci_c": [100 * lo, 100 * hi],
                                      "close_stale_min_median": float(bs.close_stale_min.median())}
        res["clv_missing"] = int(b.clv.isna().sum())
    bb = b.copy(); bb.to_parquet(OUT / f"bets_dev_{side}.parquet")
    json.dump(res, open(OUT / f"result_dev_{side}.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
