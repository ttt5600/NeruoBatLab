"""Census of every Kalshi perp: static terms, quotes, volume, OI -> results/perps_basis/markets_<stamp>.json + .csv"""
import datetime as dt, json, pandas as pd
from perps_kx import mget, OUT
t0 = dt.datetime.now(dt.timezone.utc)
r = mget("/markets")
t1 = dt.datetime.now(dt.timezone.utc)
ms = r["markets"]
OUT.mkdir(parents=True, exist_ok=True)
st = t0.strftime("%Y%m%dT%H%M%SZ")
(OUT / f"markets_{st}.json").write_text(json.dumps({"t0": t0.isoformat(), "t1": t1.isoformat(), "markets": ms}))
rows = []
for m in ms:
    f = lambda k: float(m[k]) if m.get(k) not in (None, "") else float("nan")
    b, a = f("bid"), f("ask")
    ref = float((m.get("reference_price") or {}).get("price", "nan"))
    mk = float((m.get("settlement_mark_price") or {}).get("price", "nan"))
    ok = 0 < b < a < 1e9
    mid = (a + b) / 2 if ok else float("nan")
    rows.append(dict(ticker=m["ticker"], status=m["status"], cls=m.get("asset_class"), und=m["underlying_ticker"], size=f("contract_size"),
        mult=f("underlying_multiplier"), bid=b, ask=a, bsz=f("bid_size_fp"), asz=f("ask_size_fp"), mid=mid, spr_bps=1e4 * (a - b) / mid if ok else None,
        ref=ref, mark=mk, prem_bps=1e4 * (mid / ref - 1) if ok and ref else None, top_usd=min(b * f("bid_size_fp"), a * f("ask_size_fp")) if ok else 0,
        vol24=f("volume_24h_notional_value_dollars"), oi=f("open_interest_notional_value_dollars"), volall=f("volume_notional_value_dollars"),
        lev=m.get("leverage_estimate"), dead=m["funding_deadband"], cap=m["funding_cap"], unit=m["funding_limit_unit"], inv=m["funding_invalid_premium_handling"],
        open=(m.get("schedule") or {}).get("is_open"), frac=m["fractional_trading_enabled"], minq=m["minimum_quantity"], halt=",".join(m["halt_sources"])))
d = pd.DataFrame(rows).sort_values(["cls", "vol24"], ascending=[True, False])
d.to_csv(OUT / f"markets_{st}.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
print(len(d), d.status.value_counts().to_dict(), d.cls.value_counts(dropna=False).to_dict())
print(d[["ticker", "status", "cls", "und", "bid", "ask", "spr_bps", "prem_bps", "top_usd", "vol24", "oi", "volall", "lev", "dead", "cap", "unit", "inv", "open"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
