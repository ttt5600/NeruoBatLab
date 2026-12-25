"""ILOCK dev diagnostics (after the preregistered score): rows, gain-over-null CI (joint city-date bootstrap), halves, and a DESCRIPTIVE
favourite control (not preregistered): at the same event-time, buy the side with mid > .5 in markets where ILOCK did not bet, ask .05-.97."""
import pandas as pd, numpy as np
from nsn_ilock import OUT, fee, boot
a = pd.read_csv(OUT / "ilock_dev_bets_p.csv"); n = pd.read_csv(OUT / "ilock_dev_bets_pnull.csv"); f = pd.read_parquet(OUT / "ilock_dev_frame.parquet")
print(a[["ticker", "h", "side", "ask", "pr", "M", "g", "lo", "hi", "F", "spread", "age_h", "vol", "win", "pnl"]].round(2).to_string())
for d in (a, n): d["cd"] = d.city + d.date.astype(str)
u = sorted(set(f.city + f.date.astype(str))); A = a.groupby("cd")[["pnl", "cost"]].sum().reindex(u).fillna(0).to_numpy(); N = n.groupby("cd")[["pnl", "cost"]].sum().reindex(u).fillna(0).to_numpy()
i = np.random.default_rng(1).integers(0, len(u), (10000, len(u))); s, t = A[i].sum(1), N[i].sum(1); g = s[:, 0] / s[:, 1] - t[:, 0] / t[:, 1]
print("gain ILOCK - NULL-P", round(a.pnl.sum() / a.cost.sum() - n.pnl.sum() / n.cost.sum(), 3), np.nanquantile(g, [.025, .975]).round(3), "city-dates", len(u))
print("by date", a.groupby("date").pnl.agg(["size", "sum"]).round(2).T.to_string())
c = a.groupby("cd").pnl.sum().sort_values(); print("top cluster", c.tail(2).round(2).to_dict(), "without top", round((a.pnl.sum() - c.iloc[-1]), 2), "p(mean calibration): win", a.win.mean(), "vs p", a.pr.mean().round(3), "vs ask", a.ask.mean().round(3))
z = f[~f.ticker.isin(a.ticker)].copy(); z["side"] = np.where((z.yb + z.ya) / 2 > .5, "yes", "no"); z["ask"] = np.where(z.side == "yes", z.ya, 1 - z.yb)
z = z[(z.ask >= .05) & (z.ask <= .97) & np.where(z.side == "yes", z.ya < 1, z.yb > 0)].sort_values("h").groupby("ticker").first().reset_index()
z["win"] = (z.res == z.side).astype(float); z["cost"] = z.ask + fee(z.ask); z["pnl"] = z.win - z.cost; r = boot(z.assign(cd=z.city + z.date), "cd")
print(f"favourite control (descriptive): n {len(z)} win {z.win.mean():.3f} ask {z.ask.mean():.3f} ROI {r[0]:+.1%} [{r[1]:+.1%},{r[2]:+.1%}]")
q = f[(f.h == 21)]; ins = (q.M >= q.lo) & (q.M <= q.hi); print("21h: bracket holding M settled YES", round((q[ins].res == "yes").mean(), 3), "n", ins.sum(), "| YES ask quantiles", q[ins].ya.quantile([.1, .25, .5, .75, .9]).tolist(), "| ruled-out brackets with yes_bid > 0:", int((q.p.eq(0) & (q.yb > 0)).sum()), "of", int(q.p.eq(0).sum()))
