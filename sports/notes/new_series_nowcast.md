# new_series_nowcast -- new Kalshi series that settle on an accumulating free official number (started 2026-12-25)

Question: which Kalshi series listed or newly active since 2026-11-16 settle on a free official number that accumulates
or can be nowcast, and does buying the near-decided side at the real ask pay after fees? Dev only, no orders.
Status: STARTED 2026-12-25 07:15Z.

## 0. Inputs and corrections to the brief
- The brief said the last series_watch snapshot was 2026-11-15. That is the WORKTREE copy; the deployed launchd job has written
  daily snapshots to ~/.claude/quant-sports/state/series_watch through 2026-12-24, so the diff is current, not five weeks stale.

## 1. Census (12-25 07:13Z pull; scripts/nsn_fetch.py, nsn_census.py -> results/new_series_nowcast/census_all.csv)
- 18,356 series, 16,715 open events, 148,194 markets. NEW since the 11-16 snapshot: 1,902 series (1,367 ever active, 1,152 open now); listed
  before but first active after 11-16: 501 (128 open now). By category (new): Financials 441, Politics 433, Elections 257, Sports 193,
  Climate and Weather 174, Economics 121 (60 of them Zillow home values = dead family), Companies 78, Commodities 48, Crypto 44, Entertainment 43.
- Settled events of the accumulating new families (nsn_settled.py, counts only, no outcomes looked at): KXWINDSPEED NYC/CHI/SFO/BOS 17 city-weeks,
  89 markets, 34k contracts; KXWAVE* 11 buoys x 1 week, 49 mk, 15k; KXSNOW daily 7 days x 24 cities, 160 mk (53 traded), 7k;
  KXFIRSTSNOW* 7 one-shot city events, 300k; intl daily highs/lows (12 cities) 7-8 days each, 1-6k per series-week; precipitation-day scalars
  0 settled (season-settled). Everything else new is monthly or longer with 0 settled events.
- Best structural fit for "partial data already public, thin slow book": the 12 international cities' daily highs/lows (KXHIGHC*/KXLOWC*, listed
  12-03, first events 12-16, settle on The Weather Company, close 23:59 station-local). The day's extreme is observed on METAR hours before close.
- Dropped as already dead/covered: 60 Zillow home-value series (home_values.md), PortWatch straits (PW), Pyth/CF price ladders, EDGAR KPI series,
  Carbon Arc / Fiscal.ai panels (CA1), KXEOWEEK/KXTRUMPNOMNUM (EO1/NM1), monthly rain/snow (L39 live lead), KXBIGGESTQUAKEMONTH (own logger).

## 2. Year-end sweep (nsn_yearend.py -> yearend_universe.parquet, yearend_series.csv, yearend_screen.csv)
- 17,064 open non-sports markets / 1,839 events / 1,558 series close by 2027-01-10 (pull 12-25 07:13Z).
- **Source found:** weather.com/kalshi (the settlement display) has public JSON, allowed by robots.txt (only /api/payload etc. are disallowed):
  `/kalshi/api/climate/primary?date=` (73 US stations: max/min/precip/snowfall/hdd), `/kalshi/api/climate/international?date=` (21 cities),
  `/kalshi/api/climate/international/observations?icao=&date=` (HOURLY obs, 24/day; the daily max/min is taken from them),
  `/kalshi/api/climate/degree-days?station=&from=&to=` (cumulative HDD/CDD). So the international daily high/low is a running max/min of 24 public
  hourly values from the settlement source itself -- not a METAR proxy (US lock-in L26 died partly because 1-5 min obs beat hourly METAR).

### One-off O1: KXHDDCVG (Cincinnati HDD Oct 1 - Dec 31), checked 12-25 07:25Z
- Settlement source sum Oct 1 - Dec 24 = **1132** (twc_primary_1001_1224.json; all official, 12-24 preliminary HDD 24). 7 days left.
- Remaining 7-day HDD: ECMWF 212, GFS 205, GEM 241, JMA 208; 103-member ensemble min 193 / median 214 / max 265 (Open-Meteo, 07:26Z).
- < 1300 needs < 168 left -> 0/103 members. NO on T1300 = ask .96 x 11. < 1350 needs < 218 -> 71% raw (book .47/.56): a coin near its strike, not decided.

## 3. Scoring of the new accumulating families (metadata only, 12-25)
| family | source free + official | partial data public before close | settled events | volume seen | verdict |
|---|---|---|---|---|---|
| International daily high/low (10 cities x 2) | yes: TWC display itself, hourly obs JSON | yes: running max/min all day | ~7 dates x 20 | 1-6k contracts/series/week (~0.5-1k a day over all) | **TEST 1 (ILOCK)** |
| Weekly max sustained wind (NYC, BOS, CHI, SFO) | yes: NWS obs | yes: running max; Kalshi settles crossed rungs only in a daily ~16:00Z sweep | 17 city-weeks | 2-31k contracts/series | **TEST 2 (RMAX)** |
| Weekly max wave height (11 buoys) | yes: NDBC realtime2 | yes | 0 complete weeks (first ends 12-27) | ~15k contracts | forward only |
| Daily trace snow KXSNOW (24 cities) | yes: TWC display | yes: METAR SN = trace = YES | 7 days, 53 of 160 traded | 7k contracts | forward log; too thin |
| City HDD/CDD, city monthly snow, rain-day counts, weekday/weekend precip days | yes | yes | 0 | - | forward only, first settle Jan 2027 or later |
| KXRAINWKND (not new, first event 10-31) | yes | yes | 8 weekends, 1.87M contracts | - | daily rain RD1/RD2 and locked-YES W2 already dead; not reopened |

Same-station duplicate listings (KXSNOWCHRISTMAS vs KXSNOW-26DEC25 vs KXSNOWXMAS<city>, same trace-counts wording): 23 station
pairs at 07:24Z, 0 crossable after fees (nsn_dup.py, dup_snapshot.csv).

## 4. PRE-REGISTRATION (written 2026-12-25 07:27Z, before any result field, candle or settled price was joined)
**Seen so far:** rules, volumes, settled COUNTS and close times; live books of 12-25 events for Tokyo/Seoul/Hong Kong (07:23Z).
Close times leak one thing: a market that closed early settled YES. No outcome-by-price table has been looked at.

### ILOCK -- international daily high/low, late-day nowcast from the settlement source's own observations
- **Question:** late in the local day, does buying the side the running extreme nearly decides pay at the real ask after fees?
- **Universe:** all settled KXHIGHC*/KXLOWC* events. **DEV = event dates <= 2026-12-21. SEALED = 12-22 onward** (not loaded).
- **Decision times:** T = 15:00, 18:00, 21:00 station-local. First trigger only; one bet per market.
- **State at T:** M = running max (high) / min (low) of TWC observations of the local day whose METAR time group <= T - 10 min;
  gap g = |latest temperature - M|. Needs >= 12 observations.
- **Nowcast:** P(final extreme = M + d, d = 0,1,2,... whole C in the only possible direction) by (kind, T, g bucket 0,1,2,3,4,5+), from
  IEM METARs of the same 10 stations, Nov 15 - Jan 31 of the winters 2022-23 .. 2025-26 (all before the test). Pooled over stations.
- **Price:** YES ask / NO ask (= 1 - YES bid) at the close of the last candle ending <= T. Side must be quoted, ask in [.05, .97].
- **Rule:** buy the side whose nowcast probability - ask - fee >= .03. Stake 1 contract; ROI on cost.
- **Null control (NULL-P):** same rule and prices with M replaced by yesterday's final extreme and the training distribution of
  day-over-day change: no same-day information. Credit only ILOCK minus NULL-P.
- **Success:** net ROI > 0 with city-date-clustered 95% CI lower bound > 0, n >= 30, and the gain over NULL-P > 0 with its CI too.
  Also report date-clustered (only ~5 dates: weak). **Kill:** CI upper < 0, or obtainable pool < $50/month. Otherwise forward log.
- Differs from L26 (US, dead): there the book beat hourly METARs with 1-5 min data; here the hourly/half-hourly METAR IS the
  settlement input and the books are days old. Sanity gate before scoring: running-extreme of the feed must equal the settled value.

### RMAX -- weekly maximum sustained wind, crossed rungs not yet settled
- **Question:** once a public observation has crossed a rung, can YES still be bought below .97 before the daily settlement sweep?
- **Universe:** KXWINDSPEED{NYC,BOS,CHI,SFO}. **DEV = weeks ending <= 12-13 (9 city-weeks). SEALED = weeks ending 12-20, 12-27 +.**
- **State:** running max of METAR/SPECI sustained wind (IEM, kt x 1.15078 rounded to whole mph) from 00:00 local on the first day, obs
  time + 15 min. **Trigger:** first minute it is >= rung. **Buy** YES at the ask of the first candle ending after the trigger, ask <= .97.
- **Null control (NULL-W):** same entry minute, bought on the LOWEST rung not yet crossed (a rung the source does not decide).
- **Success:** as above with city-week clusters, n >= 15. **Kill:** CI upper < 0, or < 10 fillable bets in dev, or pool < $50/month.
- Secondary (descriptive, no verdict): lag from trigger to market close; YES ask path in that window; METAR max vs settled rung.

## 5. RESULT RMAX (dev, 12-25 07:34Z) -> DEAD by its own kill rule (< 10 fillable bets)
- 13 rungs in 9 city-weeks were crossed in the METARs before the market closed; the YES ask right after was .98-1.00 on 12 of them.
  **1 fillable bet** (KXWINDSPEEDNYC-27NOV26-T27 @ .89, won). NULL-W (next uncrossed rung): 6 bets, all won, +8.9% [+2.9,+15.2], so the
  "crossed" signal adds nothing. (results/new_series_nowcast/rmax_dev_frame.csv, scripts/nsn_rmax.py)
- Mechanism: the settled value is higher than the hourly METAR max in 9 of 9 weeks compared (e.g. SFO 12-06: METAR 20, settled 28; BOS 12-06: 24
  vs 32). Three rungs were settled YES 47-105 h BEFORE any METAR crossed. So hourly METARs are late, exactly the US daily-high result (L26).
- After the crossing a quoter shows .90-.97 / .99: 2c bid-side for a maker, nothing for a taker. Sealed weeks not opened.
- O1 update 07:39Z (nsn_hddcvg.py; ACIS 1108 through 12-23 + TWC 24 on 12-24 = 1132, two sources agree): 7-day HDD forecasts at KCVG, 254 overlapping
  windows / 37 weeks, ran COLD by 12.9 HDD (sd 13.2; actual minus forecast). Forecast now 219 -> 1351 raw, ~1338 after the bias. P(<1300) 0/254;
  **P(<1350) .84 [.68, .92]** vs YES ask .56 x100 (raw ensemble without the bias: .71). A value bet, not a decided one. Needs a critic.

### One-offs checked and NOT decided (12-25 07:35-07:39Z)
- **KXBILLSSIGNED-26DEC** (whitehouse.gov, archives.gov public-law list): 14 signed 12-01..12-12 + H.R. 11270 on 12-23 = 15 seen. P.L. 119-164 (H.R. 185)
  became law over a veto, so it was not signed. The book has >= 100 at .83/.98 because of a late enrolment wave (govinfo enrolled-bill feed: its 100-item cap spans
  only 12-19..12-24). Signature before or after 12-31 is the whole question (10-day clock). congress.gov answers 403 to scripts: not worked around.
- **KXTGAW-26DEC28** (Treasury DTS): close 12-23 = 872.5B; no 12-25 statement, so 12-24 decides. Auction net 12-24 +2.0B; Thursday residual -8.9 sd 11.4
  (n 51) -> P(>850) .96 vs ask .95 (no edge after fee); P(>875) .16 vs YES bid .21 x9 (NO @ .79: ~+4c on 9 lots). Dec-24 itself was -57.8 (2024), -22.9 (2025).
- **KXTBCOUNT-27JAN01 > 9000** (CDC NNDSS): 8,456 at week 50, last increments +229 / +256 / +271; weeks 50->52 added 427-627 in 2022-25; needs +545. Coin flip that
  also depends on week 52 being out by 01-08 10:00 ET. Book .22/.26.
- **KXGONORRHEACOUNT-27JAN01 > 400k**: already 407,298 at week 50. YES .98 x322 = 1.9c net: decided, but under the 2c bar. > 425k: coin flip, no depth.
- **KXCYCLOCOUNT-27JAN01 > 34000**: 33,891 at week 50, needs +109. Not decided (book .84/.97, 1-3 lots).
- **KXMPOXCOUNT**: cdc.gov page is 403 to scripts, not verified. **KXMEAD**: 1.9c, under the bar.
- **KXBALANCESHEET-EO26 > $6.8T** (Fed H.4.1): 6.7497T on 12-16; needs +50.3B by Wed 12-30. In 2025 the same two weeks added +83.8B, but 74.6B of that was
  standing repo on 12-31 itself. NO @ .94 x200 is about fair. Not decided. (FRED timed out; read from two H.4.1 releases.)
- **KXCREDITC-27JAN05 > 4.25%** (SOFR): 4.19 on 12-23; 12-23 -> year-end moved +60, +3, +1, 0, 0, +6, +18, +21 bp in 2018-25. Not decided.
- **KXSPACEXCOUNT-26B > 140**: Launch Library and GCAT both show 140; needs one more, two are scheduled (12-26, 12-30). YES .97 x1061 is priced for that.
- **KXCANEVTARIFF**: 25% surtax confirmed only to Feb 2026 (canada.ca timed out for me); not verified, dropped.
- **O2: KXPJMEMERGENCY-26DEC31 > 15 days** (PJM public Postings Report, nsn_pjm.py, 12-25 07:55Z): alert days in 2026 = Jan 27; May 18, 19, (20 excluded by Kalshi's
  clarification); Jun 30; Jul 1, 2, 3, 15, 16; Sep 1, 2, 3, 17; Oct 13, 14 = **at most 15**; none since Oct 14, none posted for 12-23..12-25. YES needs a 16th RTO-wide day by
  12-31. NO ask .97 x2953 = 2.8c net. Not certain: one alert flips it. Needs a critic.

## 6. RESULT ILOCK (dev, event dates 12-17..12-21, 12-25 08:07Z) -> NOT DISTINGUISHABLE, forward log only
- Gate: running extreme of the feed = settled value on 98 of 99 events (KXHIGHCSBGR-26DEC19: feed 31, settled 30); bracket consistent on 594/594.
- **ILOCK: 30 bets / 24 events, won 24 (80%) at mean ask .689 (nowcast said 85%), +3.04 per 1-lot, ROI +14.5%; city-date CI [-1.9%, +33.3%]** (the
  preregistered clustering; lower bound < 0 = no pass). Date-clustered [+2.2%, +44.5%] has only 5 clusters: do not quote it as a pass.
- NULL-P (yesterday's extreme, no same-day data): 110 bets, ROI -88.4%. Gain +103 pts [+82, +127]. That null is weak: it fights a book that already knows
  today's temperature. Descriptive favourite control (not preregistered): 45 bets, ROI -17.8% [-29.5, -6.1], so the spread is real money and ILOCK is not just "buy the favourite".
- Rows: 4 bets carry the profit (LOWCRJTT 12-19 +.70, LOWCRKSI 12-18 +.66, HIGHCLTFM 12-19 +.65, HIGHCRKSI 12-20 +.48); 13 of 30 are .94-.96 asks worth 4-6c each. Last date (12-21) negative.
- Mechanism seen: at 21h local the bracket holding M settles YES 94.9% (n 99), median YES ask .99; the edge is only where a quoter has not updated.
- Pool (nsn_pool.py, dev candles, final 24 h, scaled to 30 d): tail $1,831 + mirror $3,719, over the $500 gate. **Displayed depth is unknown in candles; live books on 12-25 showed
  1-6 lots**, so a realistic size is 1-5 contracts a bet, about 6 bets a day.
- RMAX pool for reference: tail $1,331 + mirror $789 per 30 d (dead for lack of fillable quotes, not lack of pool).
- Forward logger written, NOT scheduled (nsn_ilock_fwd.py, one pass, no orders; intended minute :12 of each hour). Depth probe 08:10Z for Tokyo, Seoul, Hong Kong:
  1 bracket with >= 3c model edge, size 3 lots (KXLOWCRKSI-26DEC25 -10..-8.1C: NO @ .86). It also shows the weak spot: Seoul was at its low (-2C, falling) and the book put 14-21% on
  -10..-8C while the gap-only nowcast said 0.0. **The nowcast has no weather forecast in it, so on a cold-front evening the LOW side sells against people who do.**
- **O1 critic verdict (fresh critic, 12-25 ~08:13Z): base stands, value claim weakened, T1300 stands.** 1132 confirmed on a second TWC endpoint and against ACIS on 84 days. The -12.9 bias is
  mostly GEM (-21 at leads 0..6; ECMWF -9.6, GFS -2.6, ICON -1.8), and my error sample used three models while the 219 uses four. An independent check on NBM
  station text (bias +0.7, sd 12.5, now 210) gives P .70. **Use P(<1350) = .76, range .63-.87**, not .84; break-even at .56 is .577. P(<1300) ~ .003, worth $0.41 on all 11 lots.
  Tail risk: if TWC settled on hourly-mean HDD the sum would be 1165 to date and about 1380 final (contract HDDAREA.pdf names the HDD (65) column, hourly mean only as fallback).
  Takers sold 99 YES from .60 to .52 at 01:40-04:23Z for no weather reason the critic could find.
- **O2 critic verdict (fresh critic, 12-25 ~08:15Z): stands.** The count is **exactly 15** (every date matched to message-level PJM-RTO postings; matches Kalshi's 11 through Sep 2), so ONE more RTO-wide
  day flips it. P(> 15) about 1% (critic's judgement, .3-2.5%) vs break-even 2.8%: EV about +1.8c a contract. 2011-2025 had one genuine Dec 25-31 alert day (12-25-2022, Elliott).
  PJM dashboard through 12-31 shows none posted; NWS Dec 26-31 highs 37-51F in seven PJM cities. Correction: nsn_pjm.py cannot see future dates, the dashboard can.
  Risks: surprise outages, an erroneous posting, a settler counting May 20 (raw total 16). Recheck the dashboard every afternoon through 12-30.
- **ILOCK critic verdict (fresh critic, 12-25 08:20Z): "lead, forward log" is right; not dead, not a canary.** Own scorer reproduces 30 bets / +14.5% [-2.3, +33.8].
  - **CORRECTION to the pool line above:** "$1,831 + $3,719" is loser-paid volume. My written kill bar is OBTAINABLE < $50/month. Prints at or below our ask after T give about $20/month
    at 1 lot and $51 at 5 lots, in-sample. That sits on the kill bar.
  - Without the four top winners: +2.8% [-12, +15]; those four printed 0.35, 1, 1 and 10 contracts at our price. 24 wins vs 20.7 implied by the asks, p .115.
  - Better null (post hoc, "final = current extreme"): 69 bets, -1.7%; ILOCK's gain over it is +16 pts [+1, +33], not +103.
  - With an 11-30 minute observation lag: 28 bets, +11.5% [-4.9, +31.5]. weather.com's own display delay is unmeasured.
  - Settlement ignores SPECI reports: METAR-only extremes match 99/99 dev events (this explains KXHIGHCSBGR-26DEC19).

## 7. FORWARD PRE-REGISTRATION ILOCK-F (written 2026-12-25 08:22Z; edgelab nsn_ilock_intl_temp_fwd-97de9e89; no forward bet logged before this)
- Rule: section 4 with two changes: METAR reports only, 15-minute lag. Frozen table results/new_series_nowcast/ilock_nowcast_table.json. Logger scripts/nsn_ilock_fwd.py
  (one pass, no orders) at minute :12 of every hour; the lead must schedule it. The 48 probe rows of 12-25 have pick = false and never count.
- Kill 1: after 40 logged bets, if profit capped at displayed size (max 5 lots a bet) runs under $50/month -> dead.
- Score once at 90 bets: pass = city-date-clustered 95% CI lower bound > 0 and gain over "final = current extreme" > 0. The edgelab family bar is p < 6.17e-4 (81 trials).
  Power (critic): about 80% only if the true ROI is ~14.5%; a true 5% would need ~750 bets.
- Dates 12-22..12-24 stay sealed. No canary before the forward score.

## 8. CANARY CARDS (both ONE-OFFS; need the user: exp_exec's $50 canary budget is exhausted, STATE 12-25). Quotes 08:21Z.
| | O1 value bet | O2 near-decided |
|---|---|---|
| Buy | YES KXHDDCVG-KCVG-01OCT26-31DEC26-T1350, limit .56 (100 lots offered) | NO KXPJMEMERGENCY-26DEC31-T15, limit .97 (4,743 lots) |
| Why | 1,132 HDD through 12-24; forecast 219, needs < 218 before bias | exactly 15 days counted; needs a 16th by 12-31 |
| P(win) | .76 [.63, .87]; break-even .577 | ~.99 [.975, .997]; break-even .972 |
| Stake / max loss | 8 contracts, $4.62 | 5 contracts, $4.86 |
| If it wins | +$3.38 | +$0.14 |
| Bets per week | one, never repeated | one, never repeated |
| Do not enter if | rerun of nsn_hddcvg.py + NWS forecast gives P < .65, or ask > .60 | any PJM-RTO Max Gen / Load Management Alert is posted on the dashboard |
| Exit | hold to settlement | hold to settlement |
| Main risk | cold front 12-29..31; settlement on hourly-mean HDD (~1380) | one emergency alert; May 20 counted after all |
One result on either proves nothing about a strategy. KXHDDCVG T1300 NO @ .96 (11 lots) is near-certain but pays $0.41 in total.

## Learnings
### International Kalshi temperature brackets settle on a public hourly feed that can be read live
weather.com/kalshi/api/climate/international/observations returns each METAR of the local day. Its METAR-only extreme equalled the settled value on 99 of 99 dev events (12-17..12-21). No proxy error,
unlike the US series (section 3, section 6).
### Late-day lock-in on those brackets is not distinguishable from zero
30 bets, ROI +14.5%, city-date CI [-1.9%, +33.3%]; +2.8% without the four best rows, which printed 0.35-10 contracts at our price (section 6).
### Hourly METARs are late for weekly wind maxima, as they were for US daily highs
Settled weekly max wind exceeded the hourly METAR max in 9 of 9 city-weeks and three rungs settled 47-105 h before a METAR crossed; 12 of 13 crossed rungs already asked .98-1.00 (section 5).
### A loser-paid pool is not an obtainable pool
ILOCK's pool looked like $5,550 per 30 days; prints we could have matched were worth about $20-51 a month. Check later prints at our price before quoting capacity (section 6).
### A null that fights an informed book proves little
Yesterday's extreme lost 88%, which made ILOCK look +103 points better. The fair null (the current extreme holds) left +16 points [+1, +33] (section 6).
### A forecast bias must be split by model and lead before it moves a price
The 12.9 HDD cold bias at KCVG was mostly GEM (-21 at leads 0-6; GFS and ICON about -2). Splitting it cut P(< 1350) from .84 to .76 (section 2, O1).
### Most new Kalshi listings cannot be backtested five weeks after listing
1,902 series were new since 11-16, but only daily and weekly weather series had enough settled events to test (58 series checked, section 1).
### Year-end one-offs with a public source are almost all priced
1,936 sides (504 series) asked .80-.975 with >= 2c left. Of the dozen or so I checked against an official source, only two one-offs survived a critic, and both are small (sections 2 and 8).

## 8. Reserved days partly seen (2026-12-26T12:35Z)
- notes/launch_maker.md read trades and results of international temperature events 12-23, 12-24 (ILOCK sealed) and 12-25 (ILOCK-F forward), and wind weeks 12-20 and 12-27 (RMAX sealed), as part of a pooled comparison. Shown: pooled taker ROI over all
  weather series, +2.1% [-6.6, +13.0]. No ILOCK / RMAX rule was applied to them and ILOCK-F's rule was already frozen. If the sealed days are ever scored, say this next to the number. Guard since then: scripts/reserved.py.
