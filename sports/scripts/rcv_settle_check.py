"""Recompute settlement of every settled traded market from MRMS Pass2 and compare with expiration_value and result.
usage: rcv_settle_check.py traded.parquet hourly.parquet out.parquet"""
import sys, re, numpy as np, pandas as pd
from decimal import Decimal, ROUND_HALF_UP
d = pd.read_parquet(sys.argv[1]); H = pd.read_parquet(sys.argv[2]).set_index(["row", "col"])
hrs = {pd.Timestamp(c[:8] + " " + c[8:], tz="UTC"): i for i, c in enumerate(H.columns)}
V = H.values; pos = {k: i for i, k in enumerate(H.index)}
def calc(r):
    # window hours = files stamped start+1h .. end (stamp = END of the accumulation hour)
    ends = [pd.Timestamp(r.start) + pd.Timedelta(hours=k + 1) for k in range(r.n_hours)]
    if any(e not in hrs for e in ends): return None
    v = V[pos[(r.row, r.col)], [hrs[e] for e in ends]].astype(float)
    if (v < 0).any(): return dict(miss=int((v < 0).sum()), val=np.nan, mm=np.nan, yes=None)
    mm = round(float(np.round(v, 4).sum()), 4)
    if r.series == "KXRFQRAINHOURS": val = int((v >= 0.254).sum()); k1, k2 = r.k1, r.k2
    else: val = int((Decimal(str(mm)) / Decimal("0.254")).quantize(Decimal("1"), ROUND_HALF_UP)); k1, k2 = r.k1, r.k2
    y = val > k1 if r.strike_type == "greater" else val < k1 if r.strike_type == "less" else k1 <= val <= k2
    return dict(miss=0, val=val, mm=mm, yes=bool(y))
if __name__ == "__main__":
    s = d[d.result.isin(["yes", "no"])].copy()
    c = [calc(r) for r in s.itertuples()]
    ok = [x is not None for x in c]; s = s[ok]; c = pd.DataFrame([x for x in c if x], index=s.index)
    s = s.join(c)
    ex = s.expiration_value.str.extract(r"^([\d.]+) in \(([\d.]+) mm\)"); s["k_in"] = pd.to_numeric(ex[0]); s["k_mm"] = pd.to_numeric(ex[1])
    eh = s.expiration_value.str.extract(r"^(\d+) (?:rainy )?hour"); s["k_hr"] = pd.to_numeric(eh[0])
    s["k_val"] = np.where(s.series == "KXRFQRAIN", (s.k_in * 100).round(), s.k_hr)
    s["res_ok"] = (s.result == "yes") == (s.yes == True)
    s["val_ok"] = s.k_val == s.val
    for ser, g in s.groupby("series"):
        print(ser, "n", len(g), "missing-cells", int((g.miss > 0).sum()), "| result match", round(g.res_ok.mean(), 4), "| value match", round(g.val_ok.mean(), 4))
        print(g[~g.res_ok | ~g.val_ok][["ticker", "result", "expiration_value", "val", "mm", "miss"]].head(15).to_string())
    print("expiration_value patterns:", s.expiration_value.str.replace(r"[\d.]+", "#", regex=True).value_counts().head(10).to_dict())
    s.to_parquet(sys.argv[3])
