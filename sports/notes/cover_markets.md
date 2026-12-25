# Kalshi "cover" markets (series KXRFQ*, created on request, traded by RFQ) -- opened 2026-12-25 by the lead

## What was found (12-25 ~10:15Z, public GETs + docs.kalshi.com only)
- **Every general feed hides them.** `/series`, `/events`, unscoped `/markets` and `/markets/trades` leave out KXRFQ* (docs guide "Finding these markets"; I
  confirmed it: 0 of 12 five-minute slices of new markets, 0 of 5 known rain trades found in the unscoped trade feed). So series_watch.py could never see them.
  They are readable only by name: `/markets?series_ticker=`, `/series/<code>`, `/markets/trades?ticker=`, and the availability endpoints (no key).
- **Rain (KXRFQRAIN, KXRFQRAINHOURS):** live since ~11-19; requesters +22.9% [+19.9,+25.8] until ~12-15, then +1.9% [-6.5,+8.2] (notes/rain_cover.md).
- **Concerts (KXRFQCONCERT / C / P):** live, first market 11-24. 243 / 131 / 129 markets; 40 trades, 1,851 contracts, $368 premium in a month (results/cover_markets/
  concert_trades.json). **Every trade is a requester buying YES (cover) at .08-.32, average .20.** Settled "either" markets: 71, all NO. That is NOT an edge claim:
  only 7 of the 40 trades have settled, 58% of contracts are one artist (Ramon Ayala), buyers may know something, and a seller locks up ~.80 a contract for up to 5 months.
- **Temperature (KXRFQHIGH, KXRFQLOW): documented, demo only, NOT in production.** Highest / lowest HOURLY temperature in a window of up to 24 h at any point, whole F.
  **Settles on NOAA's HRRR analysis alone, no fallback** (guide "Settlement"). A window must start at least 6 h after the request. Kalshi's own pricing endpoint does not cover temperature.
- **Flights (KXRFQFLIGHTC / D):** the public availability endpoint answers `enabled: true` (US departures, 2 h to 60 days ahead, 30-360 min delay steps), but the spec
  says hidden "until flight disruption markets launch" and no series or market exists. Settlement source unknown.

## Watcher (live 12-25): scripts/cover_watch.py, run by the series-watch job (07:00 PT, hourly retry), desktop alert on anything NEW
State `~/.claude/quant-sports/state/cover_watch.json`, changes in `cover_watch_changes.jsonl`, log `logs/series-watch.log`. Tested: no change = silent, simulated launch = alert,
docs or feeds unreadable = old values kept, exit 1, retry. (First version reported live products as "gone" when the docs were down; fixed before install.)

## Launch plan for temperature covers (written before any price exists)
Question: in the first weeks after launch, do requesters who use a free forecast of the HRRR analysis beat the quoters after the .07 p(1-p) fee?
1. Now: build and freeze a forecaster of the settlement value (max / min of hourly HRRR analysis at a point over a window) from data available at request time. Score it on
   archived weather only: calibration and log loss against climatology and against a plain station forecast.
2. Launch day (the watcher says so): pull the public tape daily by series_ticker; score requester and quoter P&L by role from day 1.
3. Paper first: a rule passes to a user ask only if OUR OWN side choice (not the requester's) is profitable on the tape with a day-clustered CI above 0, and beats a constant
   0.5 forecast. That null "earned" +18% on the rain tape, so it is mandatory. Kill: point ROI <= 0 after 100 bets, or our picks against the requester lose.
4. Live RFQs need the user's yes (a new kind of order) and must be real requests, not price probes (Rule 5.3).
Limit: rain shows the window can close in ~3.5 weeks, and accepted prices are not the quotes we would get.

## Launch day (forecaster frozen 2026-12-25, notes/cover_temp.md; run from sports/ with PY=~/.claude/quant-sports/data/rain_cover/venv_grib/bin/python)
1. After the first ~20 settled markets: `$PY scripts/cvt_settle_check.py settled.csv`. The demo site adds a fixed, undocumented height shift per location (-0.3 to +2.9 F);
   production may not. If plain HRRR wins, add `--no-elev` below.
2. Score the public tape: `$PY scripts/cvt_forecast.py --file tape.csv --out scored.csv` (columns ticker,request). Always beside a constant 0.5 AND the plain NBM/HRRR average.
3. Do not trust it in the Rockies (worst calibration gap 8.2 points) or beyond 48 h ahead (untested).
Lead's check 12-25: accuracy recomputed from test_scored.parquet (same numbers), 150 held-out points share none with the fit, live run on a New York market took 22 s.
The agent's own kill rule ("under 90% of demo settlements reproduced: stop") fired at 68%; it amended the rule at 11:34Z, before any forecast was scored (test ran 12:39Z).
I accept that: the miss is one constant per location, which moves truth and every forecast equally. It does mean step 1 is mandatory before any price is judged.
