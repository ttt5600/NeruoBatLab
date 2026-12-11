"""nba_injury_lag: row inspection + checks (prints raw quotes around T0 for sampled P1 bets).

    ../.venv_quant/bin/python scripts/nil_audit.py fresh [n]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "nba_injury_lag"


def main() -> int:
    tag = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    r = pd.read_parquet(OUT / f"rows_{tag}.parquet")
    b = r[(r.trial == "P1_high_toOUT") & (r.L == 1) & (r.status == "ok")].sample(min(n, 10**6), random_state=1) if n else r
    cd = pd.read_parquet(OUT / "candles_fresh.parquet") if tag == "fresh" else pd.read_parquet(ROOT / "data/q011/candles_dev.parquet")
    for _, x in b.head(n).iterrows():
        print(f"\n== {x.et_date} {x.away}@{x.home} names={x.names} lv {x.lv_prev}->{x.lv_cur} benefit={x.benefit} T0={x.t0} tip={x.tip} "
              f"min_to_tip={x.min_to_tip:.0f}")
        c = cd[(cd.event_id == x.event_id)]
        for code in (x.benefit, x.opp):
            cc = c[(c.code == code) & (c.end >= x.t0s - 900) & (c.end <= x.t0s + 420)].sort_values("end")
            s = " ".join(f"{(e - x.t0s) / 60:+.0f}m:{bb:.2f}/{aa:.2f}" for e, bb, aa in zip(cc.end, cc.bid, cc.ask))
            print(f"  {code} ticker={cc.ticker.iloc[0] if len(cc) else None}: {s}")
        print(f"  q-10 {x['q-10']:.3f} q0 {x.q0:.3f} entry@{(x.entry_t - x.t0s):.0f}s P {x.P:.2f} "
              f"fee/ct {x.fee_ct:.4f} q_entry {x.q_entry:.3f} close {x.close:.3f} net {100 * x.net:+.2f}c")
    return 0


if __name__ == "__main__":
    sys.exit(main())
