# release_lag -- do Kalshi prices stay stale after the settlement source publishes? (agent release_lag, 2026-12-05)

Agent topic `release_lag` (research subagent of the quant-trader lead; AGENT_PROTOCOL: read-only public GETs, no orders,
no git, no .env/launchd). Code: scripts/rlag_*.py. Scratch/results: results/release_lag/.

## Question
Across ALL open Kalshi series that settle on a published official/numeric source at a knowable time, where does the
market keep trading at stale prices for >= minutes AFTER the source has published, with enough depth to matter?
The only mechanism that has survived sealed tests in this fund is a free-official-source nowcast (E4). A post-release
window is the extreme form: the number is out, the contract is decided, and the book has not caught up.

## RANKED TABLE (2026-12-05; details in RESULTS below; $ = net of taker fee, what the FASTEST taker collected)
| # | series | source | cadence | observed staleness (90% CI) | $ capacity per release (90% CI) | verdict |
|---|---|---|---|---|---|---|
| 1 | KXHORMUZWEEKLY, KXSUEZWEEKLY, KXBABELMANDEBWEEKLY, KXPANAMAWEEKLY, KXHORMUZPEAK (+MAX) | IMF PortWatch ArcGIS layer (Tue; sweeps 10:48-13:40Z on 7/10 weeks before the 13-14Z close) | weekly | 12-01 only (lastEditDate 11:33:48Z, n=1, FLAGGED by the pre-set alignment check: no reaction for ~25 min; layer is CDN-cached max-age 3600, so 'visible' is unproven). Onset anchor (= the fast bot's own first fill): W median 26 min [19, 50] over 7 Tuesdays | 12-01: $6,352 (51k ct) taken by the fast bot. Per Tuesday (onset lower bound + 12-01): $861 [100, 2,062] (10 Tuesdays) | **LEAD** -- no verified T_pub; whether a cache-busting poller is first is unknown -> logger 12-08 + trial pwlag1 |
| 2 | KXAAAGASMINM / MAXM | AAA ~03:30 ET daily | lock-in, ~9 crossings/month in a trend | median W 0 [0, 0]; window to Kalshi close 454 min | $3.83/rung [0, 11.10] | DEAD (+ AAA terms forbid bots) |
| 3 | KX{2,5,7,10,30}YR DIR | Treasury par yield curve | lock-in | 11 onsets / 164 rungs | $9 total (~$51/yr) | DEAD |
| 4 | KXBILLBOARDRUNNERUPALBUM / KXTOPALBUM | Billboard Sunday top-10 post | weekly | 1 onset / 18 events (22 h pre-close) | $23.56 total | DEAD (decided midweek) |
| 5 | KXYTVIEWSW / HIGH | YouTube Charts daily | lock-in | 1 onset / 236 rungs | $0 | DEAD |
| 6 | KXMEASLES | CDC weekly | lock-in | 0 onsets / 3 rungs | $0 | DEAD (too few) |
| -- | CPI/NFP/U3/claims/PCE/ADP/retail/Fed/BoC/SNB/BoJ/SOFR/TGA, AAA daily, TSA, Netflix, Spice, Carbon Arc | official | -- | market closes BEFORE publication (rules) | -- | STRUCTURALLY DEAD |
| -- | KXTRUMPAPPROVE / KXAPRPOTUS | RCP average | daily/weekly | not measured | -- | BLOCKED (DataDome captcha) |

## Do-not-redo (read first: FUND_BOOK 3d, IDEA_PATTERNS P-1..P-8, EDGES_AND_AGENTS)
- AAA gas daily (gas_daily_v2): book closes 23:59 ET, AAA prints ~03:30 ET -> no post-print window (2023 terms had one).
- KXTSAD / KXTSAW (ufc_tsa, e1x_tsa): close 11:59Z next day, TSA publishes later in the morning -> forecast, not lag.
- RT Tomatometer (rt_review_lag): reprices within ~4 min of the embargo (volume 10 -> 10,107). Dead.
- Exec orders / nominations (count_nowcast): book reprices off the FASTEST official page (White House), not the named
  settlement source (Federal Register ~5 d later). Dead. KXTGAW closes before the DTS publishes.
- Mortgage KX30YMORTW: closes early on release (mortgage_rates). Zillow *HOME: page blocks bots; release-day lock-in
  proposed but unmeasured (home_values) -> candidate to measure here if trading continues after the page flips.
- In-game sports, UFC JSON, NBA injury PDF, PM US lag: all reprice in <= ~1 min (FUND_BOOK 3d).
- Econ consensus-reject / CPI ladders / gas ladders: pre-release forecast tests, dead. NOT the same question as this one.
- KX*EVENT asset-after-release ladders (econ_event_ladders): logger exists; post-release quotes never examined; these
  settle on an asset price (not the release) -> out of scope unless the release itself settles them.

## Plan
1. Census (scripts/rlag_census.py): /series + open /events (nested markets) -> per-series source, cadence, close time,
   24h volume, OI, spread. Keep series whose settlement is a published number/list; drop 3d-dead and continuous-price
   series (crypto/index/FX/commodity tickers settle on a price at a minute: no "publication").
2. Structural filter (no prices): does trading stay open after publication? Compare each series' close_time with its
   source's publication time (rules text + official calendars). Only series with close > publication can have a window.
3. Empirical screen (outcome-agnostic shape, then pre-registered metric): settled markets' trade tapes around the
   publication time.
4. Pre-register the staleness metric + bars (below, written before any reaction data is read), then measure on past
   releases with /markets/trades (+ /historical/trades) and forward with a bounded read-only logger (<= 3 days).

## PRE-REGISTRATION (written 2026-12-05 ~02:00Z, BEFORE any trade/candle around any release was fetched)
Unit: one release r of series S (one publication that decides >= 1 open market). T_pub(r) = official publication time:
the scheduled minute for calendar releases (BLS/BEA/DOL/Census/EIA/Fed etc.; checked against >= 1 independent capture
per series), else the first capture by our logger / Wayback / the source's own timestamp, whichever is earliest and
verifiable. Decided markets D(r) = markets of the release's event(s) whose YES/NO is fixed by the published number
under the contract text (first print; rounding as the contract says). Markets not fixed by the print are excluded.

Stale fill = a Kalshi trade in a decided market with created_time in [T_pub + delta, close_time) where the TAKER bought
the WINNING side at price p with net = 1 - p - taker_fee(p) >= $0.01 (taker_fee = ceil_cent(0.07 p (1-p)) per order,
quadratic series; the series' own fee_type/multiplier if different). That is a resting stale ask we would have
competed for. delta = 60 s is the primary latency (we poll a page and send an order); 10 s and 300 s are sensitivities.
(Trades where the taker bought the LOSING side are reported separately as "maker-capturable"; they are not counted.)

Metrics per release:
- C_r = sum over stale fills of size x net ($ capacity at stale prices, upper bound: assumes we win every race).
- W_r = minutes from T_pub to the last stale fill (staleness window; 0 if none).
- K_r = contracts in stale fills.
Per series: mean C_r with a release-level bootstrap 90% CI (5,000 resamples), median W_r with bootstrap 90% CI,
annual capacity A = mean C_r x releases/year.

Bars (fixed now):
- SUCCESS (-> forward paper logger + edgelab registration, never live without the lead/user): >= 5 measured releases,
  lower 90% CI of A >= $250/yr (a quarter of the 12-month goal), AND median W_r >= 2 min.
- KILL: point A < $100/yr, OR median W_r < 1 min, OR < 2 releases with any stale fill. Between = LEAD (log forward).
- Too-good guard: any series with A > $5,000/yr is a bug until rows are inspected (timestamp units via traps.py,
  first print vs revised, wrong T_pub, settlement on a different number than we assumed).
- Alignment check (replaces a naive pre-release placebo, which would count every uncertain pre-release trade; amended
  before any data was read): per release, the volume-weighted winning-side price in [T_pub + delta, T_pub + delta + 10m]
  must be above that in [T_pub - 10m, T_pub). If it is not (no visible reaction at T_pub), either T_pub is wrong or a
  FASTER page revealed the number earlier (count_nowcast lesson) -> the release is flagged, not scored as lag, and the
  real reveal time is investigated.
- Fake-fill guard: a "stale fill" at p <= .50 on the winning side right after T_pub is first checked against the
  contract text (did the print really decide that rung? rounding, first vs revised print, a different source/vintage).

## Log
(filled as the work goes)

### 2026-12-05 ~02:00Z census (scripts/rlag_census.py pull/agg -> results/release_lag/census_series.csv, series_rules.json)
- Kalshi /series 16.7k+; open events 20,416 (open_events.json, 400 MB) -> 5,209 series with an open event. 24h volume by
  category: Sports 106M, Crypto 10.3M, Economics 9.6M (KXFEDDECISION 7.2M of it), Entertainment 3.7M, Elections 3.6M,
  Financials 2.2M, Politics 2.0M, Weather 1.6M, Sci/Tech 0.85M, Commodities 0.15M.
- STRUCTURAL FILTER (rules_secondary + close_time; results/release_lag/rules_econ.txt, rules_other.txt): Kalshi closes
  every scheduled macro print BEFORE publication -> no post-release window by construction:
  CPI family close 8:29/8:25 ET ("The market will always close at 8:29 AM ET on the scheduled day of the data release"),
  KXPAYROLLS/KXU3/KXJOBLESSCLAIMS/KXCONTCLAIMS/KXUSRETAIL 8:29 ET, KXADP 8:14 ET (release 8:15), KXPCECORE 8:25 ET,
  KXDATACENTCON + KXEXUSHOME 9:59 ET (10:00 releases), KXFED/KXFEDDECISION/KXFEDCOMBO/KXFOMCDISSENTCOUNT 13:55-13:59 ET
  (statement 14:00), BoC 9:29 ET, SNB 08:29Z, BoJ 03:29Z, KXSOFRD 7:59 ET (SOFR 8:00), KXTGAW before DTS, KXAAAGAS*/DIESEL
  23:59 ET (AAA ~03:30), KXTSAD/W before TSA posts, Netflix 23:59 ET Monday (Tudum Tuesday), Spice Data / Carbon Arc
  recorded at/after close, KX30YMORTW early close on release. Continuous-price series (Pyth/CF/ICE/S&P: gold, WTI,
  natgas, indices, crypto) have no publication event.
- WHERE A WINDOW CAN EXIST (close after the deciding publication), found from the rules text:
  (1) PortWatch weekly chokepoints (KXHORMUZWEEKLY/SUEZ/BAB/PANAMA/HORMUZPEAK/HORMUZMAX): PortWatch posts the week on
      Tuesday (layer lastEditDate 2026-12-01 11:33:48Z; 11-03 14:13Z per data_ladders_far; some weeks a day late) and
      the events close Tuesday 13:00-14:00Z (open events now 15:00Z). Hormuz week 11-23..29 rebuilt from the layer = 12
      = Kalshi expiration_value 12. Event volume 312k-615k contracts. -> TOP CANDIDATE.
  (2) Billboard 200 #1/#2 (KXTOPALBUM, KXBILLBOARDRUNNERUPALBUM): close Sunday 23:59 ET, Billboard posts the top 10 on
      Sunday (billboard_top.md) -> window of hours, but #1 is decided by HDD midweek (dead); #2 untested. Hot 100 songs
      close Sunday 23:59 ET, reveal Monday -> no window.
  (3) Lock-in "any time / count passes K" contracts that close early only when Kalshi acts: AAA min/max monthly/annual
      (KXAAAGASMINM/MAXM, KXAAAGASMAX, KXDIESELMINY; AAA ~03:30 ET daily), Treasury par-yield "any business day"
      (KX{2,5,7,10,30}YRDIR*), YouTube daily views (KXYTVIEWSHIGH/W: rungs close early on YES -- MEDIA), CDC measles
      (KXMEASLES), SpaceX counts, KXTRUMPACT (WH page). Window = publication -> Kalshi's early close.
  (4) "Value as observed at 10:00 ET" daily/weekly series where the source updates earlier (Vercel/OpenRouter shares,
      KXALBUMEQUIV Luminate, KXRT): all already dead (vercel_share VS2 post-day n10; ai_nowcast; AU; RT).

### T_pub rules per family (fixed 2026-12-05 ~02:45Z, BEFORE any of these tapes was read)
- PortWatch weekly (scripts/rlag_portwatch.py): 'edit' = observed layer lastEditDate (2026-12-01 11:33:48Z; 2026-11-03
  14:13Z); other weeks 'onset' = first decided-price trade (winning side >= .97) in a rung whose winning-side VW price was
  < .80 over the prior 6 h. Onset is a LOWER bound on the window (publication <= onset only if the market reacts to the
  page; if someone trades on a faster/other source the onset can precede publication -> flagged, those fills are not
  riskless). Primary verdict uses 'edit' weeks + 'onset' weeks reported separately.
- AAA lock-in (KXAAAGASMINM/MAXM): T_pub = 03:30 ET on the first day d the AAA national print crosses the strike
  (AAA posts 03:16-03:30 ET per gas_daily_v2 Wayback audit; AAA(d) = KXAAAGASD expiration_value, exact 235/235).
  Sensitivity: T_pub = 05:00 ET. Rungs whose early close date != d are flagged.
- YouTube views (KXYTVIEWSW/HIGH), Treasury par yield (KX*YRDIR*), Billboard 200 Sunday (KXTOPALBUM, runner-up),
  CDC measles: no verified publication timestamps -> 'onset' rule as above; reported as lower bounds, LEAD at most.

### 2026-12-05 ~02:10Z shape screen (scripts/rlag_screen.py -> results/release_lag/screen.csv; settled/<S>.json)
948 recurring non-sports/crypto/mentions/elections series (plus annual with 24h vol > 5k); 517 have settled markets in
the latest /markets page. Metric = contested-at-close rungs per event (last trade in [.15,.85], vol > 0): ~0 means the
outcome was known while trading was still open (by the named source OR a faster proxy). Near 0 with real volume:
KXRT, all KXHIGH*/KXLOW* weather, KXTRUMPAPPROVE (RCP 1 PM ET daily, 230k ct/event, 68 events), KXAPRPOTUS, KXLLM1,
KXTRUTHSOCIAL, KXTRUMPACT, KXTRUMPPHOTO, KXEOWEEK, KXTRUMPNOMNUM, KXNETFLIXRANK* (close Monday 23:59 ET, Tudum
Tuesday -> known from FlixPatrol dailies before close), KXAAAGASMINM/MAXM, KXFEAR, KXALBUMEQUIV, KXSPACEXCOUNT.
All except the min/max lock-ins and KXTRUMPAPPROVE are already dead in FUND_BOOK 3d (P-2: the book follows the
fastest page). PortWatch series are 0.7-1.2 contested per event -> most weeks the number is NOT known at the last
trade (publication after close), so only early-publication weeks can have a window.
- KXTRUMPAPPROVE / KXAPRPOTUS: the settlement page (realclearpolling.com) returns 403 + DataDome captcha to a
  scripted GET (2026-12-05) -> cannot be read by a bot without bypassing bot protection (never). BLOCKED, not tested.
- AAA (KXAAAGASMINM/MAXM): AAA's site terms s.22 forbid automated scraping of fuel price data (gas_daily_v2) -> a
  scripted post-print reader is not allowed; the tape is measured below only to size what a manual reader would face.
- Forward logger LAUNCHED 2026-12-05 02:06Z (PID in results/release_lag/logger/pid; stop = kill that PID):
  scripts/rlag_logger.py --start 2026-12-05T15:00:00Z --end 2026-12-08T15:00:00Z (72 h hard cap, read-only): PortWatch
  lastEditDate every 2 min Tue/Wed 07-16Z + PortWatch-series books (30 s burst after an edit) [relaunched twice:
  02:10Z 30-s polling (PID 41010), 02:19Z cache-busting per critic (PID 43872, current)], AAA min/max books
  03:10-12:00 ET (Kalshi only), Billboard 200 #1/#2 books Sunday 09-24 ET. Output results/release_lag/logger/*.jsonl.

## RESULTS (2026-12-05 ~02:20Z; every number from the files named)

### PortWatch weekly chokepoints -- LEAD (the only live window found) -- scripts/rlag_portwatch.py
Data: 113+ settled markets per series since 2026-09-01 (portwatch_markets.csv), Kalshi trades [close-30h, close]
(results/release_lag/trades/). Publication before close on 7 of 10 Tuesdays (09-29..12-01); 10-13, 10-27, 11-03
published after close (no window; settlement_ts a day+ late on those weeks).
- PRE-REGISTERED metric, 'edit' anchor (T_pub = lastEditDate 2026-12-01 11:33:48Z; ONE publication, 5 events):
  C = $6,351.81 net at delta 60 s (= delta 10 s = delta 300 s: nothing traded for ~25 min), K = 51,073 contracts,
  W 25-47 min (portwatch_summary.json). Rows inspected (too-good guard): Suez T300 NO sat at ~.17, Bab T185 NO ~.46,
  Hormuz T12 NO ~.33; a first wave 11:56:01-11:56:35Z (2,520 contracts) and the MAIN sweep 11:58:47-11:58:55Z across
  FIVE series (no yes/no KXHORMUZMAX event that week: it resolved scalar); 11:56:00-12:05:50Z total 506 fills, 50,026
  contracts, $6,263.72. 11:30:46Z buys (~268 ct Hormuz T13/T15 NO, T12 untouched) look like a forecast, not early
  knowledge (critic). Layer rebuild = all five settlements (Suez 295, Panama 189, Bab 178, Hormuz 12, peak 3).
  PRE-SET ALIGNMENT CHECK FAILED on 12-01 (1 trade, 1 contract, in [T_pub+60 s, +10 min]) -> per the prereg this
  release is FLAGGED, not scored as lag. Cause found by the critic: the layer and its queries are served with
  Cache-Control max-age=3600 (cacheMaxAge 3600; X-Cache TCP_HIT on repeated URLs), so a poller repeating one URL
  could see the old week until ~12:33Z; lastEditDate is NOT proof of public visibility. A cache-busting poller
  (unique `_=` param -> TCP_MISS, verified 12-05 02:19Z) would see it at the edit -- whether the fast bot already
  does that is exactly what the 12-08 logger measures. (The 11-03 14:13Z edit in data_ladders_far was NOT that
  week's publication: the layer still ended 10-25 on 11-06; Kalshi settled 26NOV01 on 11-07 ~20:10Z.)
- 'onset' anchor (23 event-weeks on 6 other Tuesdays). CAVEAT (critic): onset = the fast bot's OWN first fill, so this
  measures what trailed after the existing sniper, not a window anyone else had. C mean $98/event [90% CI 34, 179],
  W median 12.1 min [1.5, 24.1]. Per Tuesday (10 Tuesdays incl. zeros; portwatch_tuesday_summary.json): C $861 [100,
  2,062]; x52 = $44.8k/yr is a NAIVE extrapolation of 10 Tuesdays (3 with no window), not a capacity. The bootstrap
  CI over the five 12-01 events (portwatch_summary.json 'edit') is invalid: they are ONE publication.
  Time profile after onset (C by minutes): 10-20: 2-5 min $330, 5-10 $1,057, 10-20 $383, 20-40 $485 -> stale fills go
  on for 10-40 min after the first decided trade in some weeks; 11-10 and 09-29 mostly within 10 min.
- POST-HOC (not pre-registered) "sweep" = all winning-side taker buys at net >= 1c from onset-10 min:
  $2.8k / 5.2k / 21.0k / 9.0k / 8.6k / 3.7k / 6.5k on the 7 window Tuesdays (portwatch_sweep_posthoc.csv). Critic:
  BROKEN as evidence of a window (it is the incumbent bot's haul; 12-01 burst_start 11:30 = the forecast buys). Size
  of the prize only.
- READING: these $ are what the FASTEST taker collected, not what we would. The pre-registered SUCCESS bar needs >= 5
  publications with a verified T_pub; we have ONE (12-01), so the verdict is LEAD even though A's lower bound clears
  $250/yr and W >> 2 min. The A > $5,000/yr too-good guard fired; rows were inspected (genuine sweep, settlement
  rebuild exact); the open question is not the data but the race: on 12-01 the layer's lastEditDate preceded the
  main sweep by ~25 min, but the 1-h CDN cache means that gap may be cache lag that the incumbent also suffers --
  or a gap only a cache-busting poller can exploit. If the layer is publicly queryable at lastEditDate, a 30-s poller is first every such week; if the
  data only becomes visible to anonymous queries near the sweep (CDN/cacheHint/view lag), we tie a faster sniper.
- Our capacity is capital-bound, not depth-bound: winning sides were bought at ~.13-.95; with $450-750 of Kalshi cash
  (STATE: real ~$446, treated as $750) and an average entry ~.55, one Tuesday's capture is roughly 820-1,360 contracts
  x ~$0.43 = ~$350-600 if we are first (arithmetic, not measured), ~$0 if we are second.
- Forward: logger (above; FIXED 02:19Z per critic -> every PortWatch request cache-busted with a unique `_=` param,
  X-Cache/Age/Date/Last-Modified logged, plus the plain repeated URL for comparison) polls every 30 s Tue 10-15Z and
  books every 60 s; scorer scripts/rlag_logger_score.py 2026-12-08 (run after 15:00Z) gives T_seen, cacheHint flip, sweep start,
  lead, ask depth at T_seen + 60 s. Edgelab trial pwlag1_portwatch_pubsnipe_fwd-623c2d2a registered (family
  kalshi_data_ladders, 76 trials -> bar p < 6.58e-04; vault window NOT set -> user adds portwatch_pubsnipe_fwd).

### AAA monthly min/max lock-in -- DEAD (scripts/rlag_aaa.py -> aaa_rows.csv, aaa_summary.json)
18 YES rungs (Oct-Nov KXAAAGASMINM; MAXM had 0 YES). Window from the 03:30 ET print to Kalshi's early close median
454 min, yet C = $68.94 total (mean $3.83 [0, 11.10]; one rung, 10-13 T4.35, $66.58), median W 0 [0, 0];
at T_pub 05:00 ET C = $0.71. Book already at .97-.99 before the print (gas moves ~3c/day; the print is predictable).
KILL by the pre-set bar (median W < 1 min). Also: AAA terms forbid scripted reads.

### Onset-anchored lock-ins (scripts/rlag_onset.py -> onset_summary_*.json, onset_run.log) -- all DEAD
- YouTube KXYTVIEWSW (31 early-close YES rungs) / KXYTVIEWSHIGH (205): 0 and 1 onsets, C $0: rungs are already
  priced ~1 before Kalshi closes them (MEDIA verdict stands).
- Treasury par-yield KX{2,5,7,10,30}YR DIR (164 YES rungs): 11 onsets, C $9.17 total (~$51/yr). Dead.
- CDC measles KXMEASLES: 3 YES rungs, 0 onsets. Dead/too few.
- Billboard 200 #1 KXTOPALBUM (9 events): 0 onsets; runner-up (9): 1 onset 22 h before close (not the Sunday reveal),
  C $23.56; the race is decided midweek by HDD (billboard_top). Dead for post-reveal lag.

### Structurally dead (no window by contract design; rules text, results/release_lag/rules_*.txt)
Every scheduled macro print (CPI family, payrolls, U3, claims, retail, ADP, PCE, construction, existing homes, Fed,
BoC, SNB, BoJ, SOFR, TGA), AAA daily/weekly gas and diesel, TSA, Netflix Top 10, Spice Data, Carbon Arc: Kalshi stops
trading before the source publishes. RCP approval series: source behind DataDome (403 + captcha) -> blocked.
Company metrics (KX*EPS quarterly GAAP EPS for 20+ names, KXSPOTIFYSUBS, KXTESLADELIVERYBY, KXLCID, KXHMCM): lifetime
volume 0 for almost all EPS series (KXCOSTEPS 10,360; KXSPOTIFYSUBS 43,979; results/release_lag/series_all.json) ->
too thin to matter. Box office / app ranks / Spotify: no live free-source series (Carbon Arc is paid). Sports stat
feeds: in-game repricing <= ~1 min (FUND_BOOK 3d), not re-tested.

## Critic check (fresh critic subagent, 2026-12-05 ~02:16Z) -- verdict ACCEPT-WITH-CHANGES, stays LEAD
- Visibility WEAKENED: layer + queries carry Cache-Control max-age=3600; repeated URLs hit the CDN cache (TCP_HIT),
  so a naive poller could see the old week until ~12:33Z on 12-01. lastEditDate = dataLastEditDate = schemaLastEditDate
  (whole-table overwrite). Fixed in the logger (cache-busted + headers logged; relaunched 02:19Z).
- Timestamps HOLD; taker_side logic HOLDS (1,681 rows: taker_side == taker_outcome_side; yes+no = 1).
- C metric: no duplicate trade_ids; per-fill ceil-cent fee charges $636 vs $337 unrounded -> C errs LOW. But C is what
  the incumbent sweep took; nobody saw the 11:34 book; 77% of C is from fills below .90.
- First print = settlement for all five 12-01 events. Weekly overwrite -> revision risk remains for other weeks.
- Post-hoc sweep: BROKEN as evidence of a window (onset = incumbent's own fill). x52 annualisations = naive.
- Pre-reg alignment check could not run on 12-01 (1 contract in [T_pub+60 s, +10 min]) -> FLAGGED, not scored.
- The 11-03 'edit' anchor in EDIT{} was not that week's publication (data_ladders_far: layer ended 10-25 on 11-06;
  settled 11-07). It produced C = 0 (edit after close), so no number above depends on it; noted as a data-entry error.

## Proposal for the lead (paper only; nothing to approve yet)
1. Leave the logger (PID 43872, ends 12-08 15:00Z on its own) running. After 15:00Z Tue 12-08 run
   `cd sports && ../.venv_quant/bin/python scripts/rlag_logger_score.py 2026-12-08` -> logger/score_2026-12-08.json.
   The question is ONE number: lead = (incumbent sweep start) - (first cache-busted poll showing the full week).
2. lead >= 2 min on 12-08 -> keep paper-scoring pwlag1 for >= 4 Tuesdays (one more 3-day logger launch per Tuesday;
   the 72-h cap stays). lead < 1 min -> the incumbent already cache-busts; kill pwlag1 and PortWatch lag.
3. Even if we are first, capacity is OUR cash (~$350-600 per Tuesday at $450-750 bankroll; arithmetic, not measured),
   7 of 10 Tuesdays publish before close, and a taker bot needs orders = user gate (change in live trading).

## Learnings
### Kalshi closes every scheduled macro print before the release, so post-release lag cannot exist there
Rules text of CPI/payrolls/U3/claims/retail/PCE/ADP/construction/existing-homes/Fed/BoC/SNB/BoJ/SOFR series: "The market
will always close at 8:29 AM ET on the scheduled day of the data release" (or 1 min before the 10:00 / 14:00 / 8:15
release). Source: results/release_lag/rules_econ.txt. A release-lag edge needs a publication whose TIME is irregular.
### PortWatch's weekly chokepoint post lands inside Kalshi's Tuesday trading window on most weeks
Publication before the 13:00-14:00Z close on 7 of 10 Tuesdays (09-29..12-01); after close on 10-13, 10-27, 11-03.
On 2026-12-01 the layer's lastEditDate (11:33:48Z) preceded the main five-series sniper sweep (11:58:47-55Z; 11:56-12:06Z
total 50,026 contracts, $6,264 net) by ~25 min -- but the layer is CDN-cached (max-age 3600), so visibility is unproven. Source: results/release_lag/portwatch_*.csv/json, notes/release_lag.md.
### The money in a decided-but-open market is taken by one sniper in seconds; the edge is seeing the page first
Every window Tuesday shows a burst: stale winning-side asks from .13-.45 lifted to .99 within 1-10 min. Being second
earns ~0 except on some weeks with 10-40 min of trailing stale fills (10-20: $2.25k after the onset). Measure the
source-visibility time vs the sweep before building anything. Source: portwatch_sweep_posthoc.csv, portwatch_rows.csv.
### Lock-in markets on slow daily numbers (AAA min/max, Treasury par yields, YouTube views) are not stale after the print
AAA min rungs: 18 crossings, median window to Kalshi's early close 454 min, but C $68.94 total and median W 0 -- the
print is predictable to a cent so makers sit at .97-.99 before it. Treasury DIR $9 on 11 onsets; YouTube 0.
Source: results/release_lag/aaa_summary.json, onset_summary_*.json.
### ArcGIS layers are CDN-cached: lastEditDate is not public-visibility time, and pollers must cache-bust
PortWatch's FeatureServer answers with Cache-Control max-age=3600; a repeated URL returns TCP_HIT (old data up to 1 h),
a unique `_=<ms>` param returns TCP_MISS (fresh). Any "publication time" from ArcGIS metadata needs the X-Cache header
logged next to it. Source: critic check 2026-12-05 02:16Z, scripts/rlag_logger.py pw_meta.
### Settlement pages behind bot protection are not tradable by a bot (RCP approval, AAA terms)
realclearpolling.com answers a scripted GET with 403 + DataDome captcha; AAA's terms forbid scripted fuel-price reads.
Check robots/terms/bot protection at census time; never bypass. Source: notes/release_lag.md census.
