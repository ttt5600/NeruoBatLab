"""goalie_lag step 5: lag distribution from the snapshot curves + per-event first-tick times; settlement/date-cluster lines.

    ../.venv_quant/bin/python scripts/glag_lag.py   -> results/goalie_lag/lag.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glag_prices import KX, asof, game_frame  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "goalie_lag"
rep = json.loads((OUT / "report.json").read_text())["tables"]
R = pd.read_parquet(OUT / "rows.parquet")
k = pd.read_parquet(OUT / "kx_game.parquet")
res = {}
for grp in ("S1", "S1_strong", "S2", "EXPECTED"):
    cur = {int(x): v[0] for x, v in rep[f"FIRST|{grp}|curve_c"].items()}
    mc = rep[f"FIRST|{grp}|moves_c"]["Mclose"]["mean"]
    m60 = rep[f"FIRST|{grp}|moves_c"]["M60"]["mean"]
    def reach(target):
        for x in sorted(cur):
            if x >= 0 and target is not None and target > 0 and cur[x] >= target:
                return x
        return None
    # per-event first q tick (either direction) after t_news, and first tick in the fade direction
    e = R[(R.kind == "FIRST") & (R.entry == "E_seen") & R[grp]]
    ft, fd = [], []
    for _, r in e.iterrows():
        w = game_frame(k, r.evt, KX.get(r.team, r.team), KX.get(r.opp, r.opp))
        w = w[(w.index < r.tip)]
        pre = asof(w, r.t_news - pd.Timedelta(minutes=2))
        if pre is None:
            continue
        aft = w[(w.index >= r.t_news) & (w.index <= r.t_news + pd.Timedelta(minutes=120))]
        if not len(aft) or (aft.index[-1] - aft.index[0]).total_seconds() < 100 * 60:
            continue   # need ~2 h of coverage after the news
        ch = aft[(aft.q - pre.q).abs() >= 0.0049]
        up = aft[(aft.q - pre.q) >= 0.0049]
        ft.append((ch.index[0] - r.t_news).total_seconds() / 60 if len(ch) else np.inf)
        fd.append((up.index[0] - r.t_news).total_seconds() / 60 if len(up) else np.inf)
    ft, fd = np.array(ft), np.array(fd)
    res[grp] = dict(curve_mean_c={x: cur[x] for x in (-60, -30, -10, -2, 0, 2, 4, 6, 10, 16, 20, 30, 60, 90, 120) if x in cur},
                    Mclose_c=mc, M60_c=m60, x50_of_M60=reach(0.5 * m60 if m60 else None),
                    x90_of_M60=reach(0.9 * m60 if m60 else None), x50_of_Mclose=reach(0.5 * mc if mc else None),
                    n_cov=int(len(ft)), share_any_tick_120m=float(np.isfinite(ft).mean()) if len(ft) else None,
                    first_any_tick_min_q=[float(np.quantile(ft, q)) for q in (.25, .5, .75)] if len(ft) else None,
                    share_fade_tick_120m=float(np.isfinite(fd).mean()) if len(fd) else None,
                    first_fade_tick_min_q=[float(np.quantile(fd, q)) for q in (.25, .5, .75)] if len(fd) else None)
    for ent in ("E_seen", "E_fast", "E_tweet"):
        t = rep[f"FIRST|{grp}|{ent}"]
        res[grp][ent] = dict(ok=t["ok"], net_fade_c=t["net_fade_c"], net_fade_dateclust=t["net_fade_c_dateclust"],
                             settle_fade_c=t["settle_fade_c"], net_back_c=t["net_back_c"],
                             absorbed_at_entry_c=t["absorbed_at_entry_c"]["mean"], spread_med_c=t["spread_q_median_c"],
                             px_med=t["px_q_median"], delay_s_med=t["entry_delay_s_median"])
(OUT / "lag.json").write_text(json.dumps(res, indent=1, default=lambda o: None if o is None or (isinstance(o, float) and not np.isfinite(o)) else o))
for g, v in res.items():
    print(g, {kk: v[kk] for kk in ("Mclose_c", "M60_c", "x50_of_M60", "x90_of_M60", "n_cov", "share_any_tick_120m",
                                   "first_any_tick_min_q", "share_fade_tick_120m", "first_fade_tick_min_q")})
    print("   curve", v["curve_mean_c"])
    for ent in ("E_seen", "E_fast", "E_tweet"):
        x = v[ent]; n = x["net_fade_c"]; s = x["settle_fade_c"]; dc = x["net_fade_dateclust"]
        print(f"   {ent}: ok {x['ok']} net {n['mean']:.2f} [{n['lo']:.2f},{n['hi']:.2f}] p{n['p']:.3f} (date-cl [{dc['lo']:.2f},{dc['hi']:.2f}])"
              f" | settle {s['mean']:.1f} [{s['lo']:.1f},{s['hi']:.1f}] | back {x['net_back_c']['mean']:.2f} | absorbed {x['absorbed_at_entry_c']:.2f}"
              f" | spread {x['spread_med_c']:.1f}c px {x['px_med']:.2f} delay {x['delay_s_med']:.0f}s")
