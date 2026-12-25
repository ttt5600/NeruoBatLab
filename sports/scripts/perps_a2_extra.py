"""A2 registered placebo (random start/end), dividend and interest sensitivities, funding by sub-period (dev only)."""
import numpy as np, pandas as pd, json
from perps_score import OUT, DEV_END, boot
r = {}
for sym in ("SPY", "QQQ"):
    d = pd.read_csv(OUT / f"a2_{sym}_0.0365.csv", parse_dates=["a", "b"]); n = len(d); rng = np.random.default_rng(3); v = []
    cd = (d.b - d.a) / pd.Timedelta(days=1)
    for _ in range(5000):
        i, j = sorted(rng.choice(n + 1, 2, replace=False))
        if j - i >= 5: v.append(d.x[i:j].sum() / cd[i:j].sum() * 365 / 100)
    ann = 365 / cd.sum() / 100; m, lo, hi = boot(d.x)
    out = dict(random_window_pct_yr={q: round(float(np.quantile(v, q)), 2) for q in (.05, .5, .95)}, share_windows_positive=round(float(np.mean(np.array(v) > 0)), 3), lag1_autocorr_basis=round(d.basis.autocorr(), 2), n=n)
    for name, i_apy, div in (("base 3.65, dividend credited", 3.65, 0), ("base 3.65, NO dividend", 3.65, {"SPY": 1.1, "QQQ": .55}[sym]), ("zero interest", 0, 0), ("4.32 (7% on 20% IM only)", 4.32, 0), ("5.88", 5.88, 0)):
        sh = i_apy - 3.65 - div; out[name] = [round(z * n * ann + sh, 2) for z in (m, lo, hi)]
    out["breakeven_interest_pct"] = round(3.65 - m * n * ann, 2); r[sym] = out
print(json.dumps(r, indent=1)); (OUT / "dev_A2_extra.json").write_text(json.dumps(r, indent=1))
