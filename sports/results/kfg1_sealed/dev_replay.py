"""KFG1 SEALED weeks 8-10 scorer (user yes 2026-12-17; prereg notes/kalshi_fg_markets.md sections 2 + 6). ONE run.
Imports the dev rule unchanged (dev.fee / dev.bets / dev.score / dev.boot); quote logic = dev.quotes() with a path argument.
--coverage: candle coverage only (no outcomes, no returns)."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(__file__).resolve().parents[1] / "kalshi_fg_markets"
sys.path.insert(0, str(OUT))
import dev                      # noqa: E402  (also puts agent-harness/lib on sys.path)
import traps                    # noqa: E402
from dev import fee, bets, score, boot, fnum   # noqa: E402


def quotes(path):
    rows = []
    for l in path.open():
        j = json.loads(l); T = j["T"]; best = None
        for c in j["c"]:
            e = int(c["end_period_ts"])
            if e <= T and (best is None or e > int(best["end_period_ts"])): best = c
        if best:
            for k in ("yes_ask", "yes_bid"):
                if best.get(k): assert 0 <= float(best[k].get("close_dollars", best[k].get("close"))) <= 1, (j["ticker"], best[k])  # dollar units, not cents
        g = lambda k: fnum(best[k].get("close_dollars", best[k].get("close"))) if best and best.get(k) else np.nan
        rows.append(dict(ticker=j["ticker"], T=T, q_end=int(best["end_period_ts"]) if best else np.nan,
                         ask=g("yes_ask"), bid=g("yes_bid"), n_c=len(j["c"]), path=j.get("path", "dev")))
    return pd.DataFrame(rows)


def build():
    m = pd.read_parquet(OUT / "markets_matched.parquet")
    m = m[m.week.between(1, 7)]
    q = quotes(OUT / "candles_dev.jsonl")
    traps.check_epoch_seconds(q["T"], "T")
    d = m.merge(q, on="ticker", how="inner", validate="one_to_one")
    assert len(d) == 856, len(d)
    pr = pd.read_parquet(OUT / "preds_2026.parquet")
    d = d.merge(pr[["game_id", "team", "implied", "indoor", "p1", "p2", "p3", "p4"]], on=["game_id", "team"], how="left", validate="many_to_one")
    d["p"] = d.apply(lambda r: r[f"p{r.k}"], axis=1)
    kick = (d.kick - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    assert ((d["T"] - kick) == -3600).all()
    assert (d.q_end.dropna() <= d["T"][d.q_end.notna()]).all()
    return d


def clv_map():
    out = {}
    for l in (OUT / "clv_sealed.jsonl").open():
        j = json.loads(l); ks = j["ks"]
        c = [x for x in j["c"] if int(x["end_period_ts"]) <= ks]
        if not c: out[j["ticker"]] = (np.nan, np.nan, np.nan); continue
        last = max(c, key=lambda x: int(x["end_period_ts"]))
        a = float((last.get("yes_ask") or {}).get("close_dollars") or "nan"); b = float((last.get("yes_bid") or {}).get("close_dollars") or "nan")
        out[j["ticker"]] = ((a + b) / 2, int(last["end_period_ts"]), ks)
    return out


def trap_flag(fn, *a, **k):
    try:
        fn(*a, **k); return "ok"
    except traps.TrapError as e:
        return str(e)


def boot_mean(x, cl, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    g = x.groupby(cl).agg(s=("clv", "sum"), c=("clv", "size")); S, C = g.s.to_numpy(), g.c.to_numpy()
    idx = rng.integers(0, len(g), size=(n, len(g))); r = S[idx].sum(1) / C[idx].sum(1)
    return np.percentile(r, [2.5, 97.5]).round(4).tolist()


if __name__ == "__main__":
    d = build()
    print("sealed markets", len(d), "with >=1 candle", int((d.n_c > 0).sum()), "with quote at T", int(d.ask.notna().sum()),
          "games", d.game_id.nunique(), "path", d.path.value_counts().to_dict())
    nq = d.groupby("game_id").ask.apply(lambda s: s.notna().sum())
    print("games with no quote on any rung:", nq[nq == 0].index.tolist(), "| games with < 8 quoted rungs:", nq[nq < 8].to_dict())
    print("quote staleness min (T - q_end)/60:", ((d["T"] - d.q_end) / 60).describe().round(1).to_dict())
    print("missing preds", int(d.p.isna().sum()))
    print("spread (ask-bid) by k:", d.assign(sp=d.ask - d.bid).groupby("k").sp.median().round(3).to_dict())
    if "--coverage" in sys.argv: sys.exit()
    d = d[d.result.isin(["yes", "no"])]
    d["y"] = (d.result == "yes").astype(int); d["mid"] = (d.ask + d.bid) / 2
    q = d.dropna(subset=["mid"])
    print("\n== calibration per strike (sealed, descriptive): k n outcome-rate mid p Brier-mid Brier-model")
    for k, g in q.groupby("k"):
        print(k, len(g), round(g.y.mean(), 3), round(g.mid.mean(), 3), round(g.p.mean(), 3), round(((g.mid - g.y) ** 2).mean(), 4), round(((g.p - g.y) ** 2).mean(), 4))
    b = score(bets(d))
    roi = b.pnl.sum() / b.tc.sum()
    cig, pg = boot(b, "game_id"); cid, pdt = boot(b, "gd")
    print(f"\n== KFG1 SEALED: n {len(b)} (yes {int((b.side=='yes').sum())}, no {int((b.side=='no').sum())}) games {b.game_id.nunique()} "
          f"wins {int(b.win.sum())} vs market-implied {b.cost.sum():.2f} ROI {roi:+.4f} game-CI {cig} p {pg:.4f} | date-CI {cid} p {pdt:.4f}; "
          f"mean edge {b.edge.mean():.3f}")
    print(b.groupby(["side", "k"]).agg(n=("pnl", "size"), pnl=("pnl", "sum"), cost=("tc", "mean"), p=("p", "mean"), win=("win", "mean")).round(3).to_string())
    print("by week pnl:", b.groupby("week").pnl.sum().round(2).to_dict())
    # placebo exactly as dev (shuffle across the scored window's team-games, 200, seed 1)
    rng = np.random.default_rng(1); pl = []
    tg = d[["game_id", "team"]].drop_duplicates().reset_index(drop=True)
    for i in range(200):
        perm = tg.sample(frac=1, random_state=rng.integers(1e9)).reset_index(drop=True)
        mp = dict(zip(zip(tg.game_id, tg.team), zip(perm.game_id, perm.team)))
        src = d.set_index(["game_id", "team", "k"]).p
        dd = d.copy(); dd["pp"] = [src.get((*mp[(g, t)], k), np.nan) for g, t, k in zip(d.game_id, d.team, d.k)]
        bb = score(bets(dd, "pp")); pl.append(bb.pnl.sum() / bb.tc.sum() if len(bb) else np.nan)
    pl = np.array(pl); pct = float((pl < roi).mean() * 100)
    print(f"placebo ROI mean {np.nanmean(pl):+.4f} p95 {np.nanpercentile(pl,95):+.4f}; observed pct {pct:.1f}")
    print("DEV REPLAY roi", roi, "ci_game", cig, "p_game", pg, "ci_date", cid, "p_date", pdt, "placebo_mean", float(np.nanmean(pl)), "p95", float(np.nanpercentile(pl, 95)), "pct", pct); sys.exit()
    # CLV (forward-logger formula): side mid at last 1-min candle ending <= kickoff (fetched [kick-30m, kick]) minus cost
    cm = clv_map()
    b["close_mid"] = [cm[t][0] for t in b.ticker]; b["close_end"] = [cm[t][1] for t in b.ticker]
    b["clv"] = np.where(b.side == "yes", b.close_mid, 1 - b.close_mid) - b.cost
    kick_s = (b.kick - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    assert (b.close_end.dropna() <= kick_s[b.close_end.notna()]).all()
    bc = b.dropna(subset=["clv"])
    clv_ci = boot_mean(bc, "game_id") if len(bc) else [np.nan, np.nan]
    print(f"CLV mean {bc.clv.mean():+.4f} game-CI {clv_ci} (n {len(bc)} of {len(b)})")
    res_traps = dict(ci_roi=trap_flag(traps.check_ci_reportable, len(b), cig, pg),
                     clv=trap_flag(traps.check_clv_not_degenerate, dict(n=len(bc), coverage=len(bc) / max(len(b), 1),
                                   mean=float(bc.clv.mean()) if len(bc) else None, p_negative=None)))
    print("traps:", res_traps)
    # verdict per section 2 (PASS impossible below n 50)
    if roi <= 0 or pct < 80: verdict = "KILL"
    elif len(b) >= 50 and cig[0] > 0 and cid[0] > 0 and pct > 95: verdict = "PASS"
    else: verdict = "NOT DISTINGUISHABLE"
    print("VERDICT (prereg section 2):", verdict, "| n >= 50 bar met:", len(b) >= 50)
    b.drop(columns=[c for c in b.columns if b[c].map(lambda v: isinstance(v, (list, dict, np.ndarray))).any()]).to_parquet(OUT / "bets_sealed.parquet")
    res = dict(n=len(b), games=int(b.game_id.nunique()), wins=int(b.win.sum()), implied_wins=float(b.cost.sum()), roi=roi,
               ci_game=cig, p_game=pg, ci_date=cid, p_date=pdt, placebo_mean=float(np.nanmean(pl)),
               placebo_p95=float(np.nanpercentile(pl, 95)), placebo_pct=pct, clv_mean=float(bc.clv.mean()) if len(bc) else None,
               clv_ci_game=clv_ci, clv_n=len(bc), verdict=verdict, n50_met=len(b) >= 50,
               markets=len(d), markets_quoted=int(d.ask.notna().sum()), traps=res_traps)
    # SECONDARY (not the prereg verdict): pooled dev + sealed + forward paper
    dv = pd.read_parquet(OUT / "bets_dev.parquet")[["game_id", "team", "pnl", "tc", "win", "cost"]].assign(src="dev", clv=np.nan)
    fw = pd.DataFrame([json.loads(l) for l in (Path.home() / ".claude/quant-sports/data/kfg1/settled.jsonl").open()])
    fw = fw.assign(tc=fw.cost + fw.fee, src="fwd")[["game_id", "team", "pnl", "tc", "win", "cost", "clv", "src"]]
    sl = b[["game_id", "team", "pnl", "tc", "win", "cost", "clv"]].assign(src="sealed")
    pool = pd.concat([dv, sl, fw], ignore_index=True)
    assert not pool.duplicated(["game_id", "team"]).any()
    assert set(dv.game_id).isdisjoint(sl.game_id) and set(sl.game_id).isdisjoint(fw.game_id) and set(dv.game_id).isdisjoint(fw.game_id)
    proi = pool.pnl.sum() / pool.tc.sum(); pci, pp = boot(pool, "game_id")
    fci, _ = boot(fw, "game_id")
    pc = pool.dropna(subset=["clv"]); pcci = boot_mean(pc, "game_id")
    print(f"\n== SECONDARY pooled (NOT the prereg verdict): n {len(pool)} games {pool.game_id.nunique()} wins {int(pool.win.sum())} vs implied "
          f"{pool.cost.sum():.2f} ROI {proi:+.4f} game-CI {pci} p {pp:.4f} | by src: "
          + str(pool.groupby('src').apply(lambda g: (len(g), round(g.pnl.sum() / g.tc.sum(), 4))).to_dict())
          + f" | fwd alone CI {fci} | CLV sealed+fwd mean {pc.clv.mean():+.4f} game-CI {pcci} (n {len(pc)})")
    res["secondary_pooled"] = dict(n=len(pool), games=int(pool.game_id.nunique()), roi=proi, ci_game=pci, p_game=pp,
                                   wins=int(pool.win.sum()), implied_wins=float(pool.cost.sum()), fwd_n=len(fw),
                                   fwd_roi=float(fw.pnl.sum() / fw.tc.sum()), fwd_ci_game=fci,
                                   clv_sealed_fwd_mean=float(pc.clv.mean()), clv_sealed_fwd_ci=pcci, clv_n=len(pc))
    json.dump(res, open(OUT / "result_sealed.json", "w"), indent=1)
