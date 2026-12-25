"""KXTGAW-26DEC28 one-off: TGA close 12-23 = 872.525B (DTS). The 12-24 statement decides (12-25 has none). Thursday changes net of
auction settlement (TreasuryDirect issue minus maturing face) -> P(12-24 close > strike)."""
import json, urllib.request, collections, datetime as dt, numpy as np, pandas as pd
def g(u):
    return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "quant-sports-research/1.0 (read-only)"}), timeout=90).read())
d = g("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance?filter=record_date:gte:2022-01-01&sort=record_date&page[size]=10000")["data"]
bal = {r["record_date"]: float(r["open_today_bal"]) / 1000 for r in d if "TGA) Closing" in r["account_type"]}
s = pd.Series(bal).sort_index(); s.index = pd.to_datetime(s.index); ch = s.diff()
iss, mat = collections.Counter(), collections.Counter()
for y in range(2021, 2027):
    for a, b in ((1, 6), (7, 12)):
        r = g(f"https://www.treasurydirect.gov/TA_WS/securities/search?format=json&dateFieldName=issueDate&startDate={a:02d}/01/{y}&endDate={b:02d}/{30 if b == 6 else 31}/{y}")
        for x in r:
            v = float(x.get("totalAccepted") or x.get("offeringAmount") or 0) / 1e9 - float(x.get("somaAccepted") or 0) / 1e9
            iss[x["issueDate"][:10]] += v; mat[x["maturityDate"][:10]] += v
f = pd.DataFrame({"chg": ch}); k = f.index.strftime("%Y-%m-%d"); f["iss"] = [iss[i] for i in k]; f["mat"] = [mat[i] for i in k]; f["net"] = f.iss - f.mat; f["resid"] = f.chg - f.net
f["dow"] = f.index.dayofweek
print("12-24: issue", round(iss["2026-12-24"], 1), "mature", round(mat["2026-12-24"], 1), "net", round(iss["2026-12-24"] - mat["2026-12-24"], 1))
t = f[(f.dow == 3) & (f.index >= "2024-01-01")].dropna(); t = t[(t.index.day >= 18) & (t.index.day <= 28)]
a = f[(f.dow == 3) & (f.index >= "2024-01-01")].dropna()
for nm, x in (("Thu day 18-28", t), ("all Thu", a)):
    print(nm, "n", len(x), "resid mean/sd", round(x.resid.mean(), 1), round(x.resid.std(), 1), "corr(chg,net)", round(x.chg.corr(x.net), 2))
    n = iss["2026-12-24"] - mat["2026-12-24"]; L = s.iloc[-1] + n + x.resid
    print("   P(>850)", round((L > 850).mean(), 3), "P(>875)", round((L > 875).mean(), 3), "P(>900)", round((L > 900).mean(), 3))
print(f[(f.index.month == 12) & (f.index.day == 24)].round(1).to_string()); print(t.tail(16).round(1).to_string())
