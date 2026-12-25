"""new_series_nowcast data pulls (DEV windows only; sealed dates are never requested).
usage: nsn_data.py ilock_candles | ilock_obs | ilock_climo | wind_candles | wind_obs"""
import json, sys, time, datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo
import requests
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget
from nsn_fetch import guard
OUT = Path(__file__).resolve().parent.parent / "results/new_series_nowcast"
RAW = OUT / "raw"; RAW.mkdir(exist_ok=True)
TZ = {"EGLL": "Europe/London", "EBBR": "Europe/Brussels", "EDDB": "Europe/Berlin", "EHAM": "Europe/Amsterdam", "LSGG": "Europe/Zurich",
      "LTFM": "Europe/Istanbul", "VHHH": "Asia/Hong_Kong", "RJTT": "Asia/Tokyo", "RKSI": "Asia/Seoul", "SBGR": "America/Sao_Paulo"}
ILOCK_DEV_LAST = dt.date(2026, 12, 21)
WIND = {"NYC": ("KNYC", "NYC", "America/New_York"), "BOS": ("KBOS", "BOS", "America/New_York"), "CHI": ("KORD", "ORD", "America/Chicago"), "SFO": ("KSFO", "SFO", "America/Los_Angeles")}
WIND_DEV_LAST = dt.date(2026, 12, 13)
W = requests.Session(); W.headers["User-Agent"] = "quant-sports-research/1.0 (read-only)"
ts = lambda s: int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def evdate(ev):
    p = ev.split("-")[1]
    return dt.datetime.strptime(p, "%y%b%d").date() if p[:2] == "26" and p[2].isalpha() else dt.datetime.strptime(p, "%d%b%y").date()


def candles(mk, period, name):
    """batch endpoint: <= 100 markets and <= 10,000 candles a call; grouped by event."""
    out = {}
    byev = {}
    for m in mk:
        byev.setdefault(m["event_ticker"], []).append(m)
    for ev, ms in byev.items():
        a = min(ts(m["open_time"]) for m in ms); b = max(ts(m["close_time"]) for m in ms) + 60
        step = int(9000 / len(ms)) * period * 60
        t0 = a
        while t0 < b:
            guard()
            d = kget("/markets/candlesticks", {"market_tickers": ",".join(m["ticker"] for m in ms), "start_ts": t0, "end_ts": min(b, t0 + step), "period_interval": period})
            for x in d.get("markets", []):
                out.setdefault(x["market_ticker"], []).extend(x["candlesticks"])
            t0 += step
        print(ev, len(ms), sum(len(out.get(m["ticker"], [])) for m in ms), flush=True)
    (RAW / f"{name}.json").write_text(json.dumps(out))


def settled(series):
    return json.loads((OUT / "settled" / f"{series}.json").read_text())


def iem(st, a, b, data, tries=4):
    u = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    p = [("station", st)] + [("data", d) for d in data] + [("year1", a.year), ("month1", a.month), ("day1", a.day), ("year2", b.year), ("month2", b.month), ("day2", b.day),
         ("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "M"), ("report_type", 3), ("report_type", 4)]
    for i in range(tries):
        try:
            r = W.get(u, params=p, timeout=60)
            if r.status_code == 200 and r.text.startswith("station"):
                return r.text
            err = f"{r.status_code} {r.text[:200]}"
        except requests.exceptions.RequestException as e:
            err = type(e).__name__
        time.sleep(30 * (i + 1))
    raise SystemExit(f"IEM {st} {err}")


def main(what):
    if what == "ilock_candles":
        mk = [m for c in TZ for k in ("HIGH", "LOW") for m in settled(f"KX{k}C{c}") if evdate(m["event_ticker"]) <= ILOCK_DEV_LAST]
        candles(mk, 60, "ilock_candles_60")
    elif what == "ilock_obs":
        out = {}
        for c in TZ:
            d = dt.date(2026, 12, 15)
            while d <= ILOCK_DEV_LAST:
                r = W.get("https://weather.com/kalshi/api/climate/international/observations", params={"icao": c, "date": d.isoformat()}, timeout=40)
                out[f"{c}|{d}"] = r.json() if r.status_code == 200 else {"error": r.status_code}
                d += dt.timedelta(1); time.sleep(0.5)
            print(c, [out[k].get("observationCount") for k in out if k.startswith(c)], flush=True)
        (RAW / "ilock_obs.json").write_text(json.dumps(out))
    elif what == "ilock_climo":
        for c in TZ:
            for y in (2022, 2023, 2024, 2025):
                f = RAW / f"climo_{c}_{y}.csv"
                if not f.exists():
                    f.write_text(iem(c, dt.date(y, 11, 14), dt.date(y + 1, 2, 2), ["tmpc"])); time.sleep(20)
                print(c, y, sum(1 for _ in f.open()), flush=True)
    elif what == "wind_candles":
        mk = [m for s in WIND for m in settled(f"KXWINDSPEED{s}") if evdate(m["event_ticker"]) <= WIND_DEV_LAST or "27NOV26" in m["event_ticker"]]
        candles(mk, 60, "wind_candles_60")
        candles(mk, 1, "wind_candles_1")
    elif what == "wind_obs":
        for s, (icao, st, z) in WIND.items():
            (RAW / f"wind_{s}.csv").write_text(iem(st, dt.date(2026, 11, 20), dt.date(2026, 12, 15), ["sknt", "gust", "peak_wind_gust", "metar"])); print(s, sum(1 for _ in (RAW / f"wind_{s}.csv").open()), flush=True); time.sleep(3)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        main(w)
