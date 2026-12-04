# e4_expand -- E4 pipeline audit (fill adverse selection, sub-.97 band) + capacity (ForecastEx NWS, other Kalshi wx series)
Agent e4_expand, started 2026-12-04 ~20:15Z. Brief: lead (task 1 = live-money audit first; task 2 = capacity).
Hard rules: no orders/cancels, no .env/launchd/kill, no deploys, no git. Read-only public GETs only.

## Questions
- T1a. Are E4 maker FILLS adversely selected vs all paper picks (fill-conditional loss rate vs unconditional)?
- T1b. Do losses concentrate in sub-.97 picks (the 19-ct band, KALSHI_PRICE_BAND_CAPS 0.97:48,0:19)?
- T2i. ForecastEx daily-high contracts settle on NWS since 2026-11-23. Does the E4 pick rule give TAKER-executable edges at
  ForecastEx asks after its fee, and are there same-instant Kalshi vs ForecastEx gaps on the same station/day/strike?
- T2ii. Kalshi weather series outside orig7/X1 where consensus-reject could add capacity (depth at .95-.99, model inputs).

## Verdicts (2026-12-04, after critic a5fde3b0; details below)
- T1a: fills ARE adversely selected (all 16 forward losers traded through q), as the sealed fill model already assumed;
  orig7 forward maker ROI +3.1% [-0.5, +6.1] ~ sealed E1, n.d. from 0. No action.
- T1b: losses concentrate in sub-.97 exactly as priced; LO-HI ROI -0.3pp [-8.4, +7.5] n.d. -> no band rule change.
  Separate sizing proposal: band caps per SIZING_RULE formula (ladder in T1 post-hoc), P&L/night -$0.27 [-1.66, +1.21].
- T2i: FX settles on RTMA grid-point hourly maxima, not station CLI -> no cross-venue arb. FX taker = LEAD at best:
  asks >= .80 +3.2% [-0.8, +5.5] n.d.; fresh-window trial fxr1 registered; size unknown.
- T2ii: no Kalshi weather series outside orig7/X1 qualifies; $0/night.

Do-not-redo checked (FUND_BOOK 3d + RESEARCH_QUEUE): E5 FX MAKER dead (adverse selection) -> taker/xvenue only here;
X2 lows dead; R1/RD1/RD2 daily rain dead; HT1 hourly dead; N1 day-of dead; L26 lock-in dead; E4C cold margin placebo fail;
earlier-decision timing dead; Kalshi-vs-PM weather 0/48 arb; FX lows (UL) / intl / legacy DH dead (forecastex_wx2.md);
census 10-28 + 11-12 found no new daily series. Prior E4 audits: e4_live_audit.md (11-09, dev <.90 floor NOT supported:
dropped slice +5.24%/fill [-1.73,+12.36]), e4_evidence.md, wx_capacity.md (tape proxy method + dev bucket loss rates).

## PRE-REGISTRATION (written 2026-12-04 ~20:30Z, BEFORE any band split / filled-vs-unfilled split was computed)
Seen before writing (from the brief / status line only): maker 104/172 filled, filled loss rate 4.1% of 98 vs paper loss
rate 2.4% of 165 (placed orders); two recent orig7 losses at q .58 and .95. No other outcome split seen.

### Data
- P = kalshi_paper.jsonl picks with result in {yes,no}, one row per ticker (610 at 12-04: orig7 167, x1 443).
- Prices from the logged quote: NO ask a = 1 - yes_bid (= no_price); NO mid m = 1 - (yes_bid+yes_ask)/2;
  maker q = min(floor_cent(m), a - 0.01) (executor _decide_maker). Executor skips maker if a - q > 0.05.
- Live/dry orders: kalshi_exec.jsonl folded per ticker (executor's fold()); filled = held > 0; style maker/taker.
- Tape proxy for every pick (read-only GET /markets/trades, (logged_at, close]): T_lt = contracts printed at NO price
  STRICTLY below q (level cleared -> a resting bid at q fills regardless of queue); T_le = printed at <= q.
  Proxy fill = T_lt >= 1 (primary), T_le >= 1 (optimistic). Validated against live maker orders (agreement table).
- Cluster = station-day = event ticker (city series + date). All CIs: cluster bootstrap, 10,000 resamples of events,
  percentile 95%. Exact tests reported as secondary.

### T1a adverse selection
- A1 (live, direct): live maker orders placed (count > 0, paper result known): loss rate filled vs unfilled;
  D1 = L(filled) - L(unfilled). Also L(filled) - L(all settled paper picks) (the brief's "fill-conditional vs
  unconditional").
- A2 (all history, proxy): all P: loss rate proxy-filled vs not; D2 = L(fill) - L(no fill).
- Price adjustment (loss rate alone is confounded by price): excess loss = loss - (1 - q) per pick; and ROI per $ at q
  for proxy-fills vs ROI at q if EVERY pick filled ("all at q", not executable). Selection cost = difference, with CI.
- Verdict wording: "adversely selected" only if the D CI excludes 0 with filled > unfilled; point > 0 with CI incl. 0 =
  "direction consistent, not distinguishable"; point <= 0 = "no evidence". Selection is EXPECTED (dev: all 70 dev losers
  filled), so the decision-relevant number is fill-conditional ROI vs 0 and vs sealed E1 maker +2.87% [+1.84,+3.87].

### T1b band
- Band by the price the order is sized on (q for maker, a for taker/paper): HI = c >= .97, LO = c < .97. Descriptive
  sub-bands: < .90, .90-.95, .96, .97, .98, .99.
- Per band: picks, station-days, losses, loss rate, mean (1-c), excess loss, ROI/$ (maker: proxy-fills at q; live: actual
  fills), cluster CI. Concentration = LO share of losses vs LO share of picks and of $ risked. Difference ROI(LO)-ROI(HI).
- PROPOSAL RULE (fixed now): propose a band change (skip / min price / smaller cap for c < .97) ONLY IF the forward
  ROI of LO (all paper picks, proxy fills at q, both cohorts) has 95% cluster-CI upper bound < 0, AND the orig7-only
  point estimate is also < 0. If the CI crosses 0 -> "not distinguishable", NO rule change; at most a pre-registered
  monitoring kill for LO proposed to the lead. Dev evidence (e4_live_audit q3: <.90 slice profitable on dev) is cited
  as the prior against a floor.
- Effect on P&L/night (if proposed): realised + modelled LO P&L per night at live sizes (19 ct) that the rule removes.

### T2i ForecastEx (taker + cross-venue only; maker is dead)
- Read both T&C PDFs: station list, resolution source (which NWS product), time; map stations to Kalshi's.
- Taker test: FX contracts with event date >= 2026-11-23 where the E4 rule (5 models all miss by > 3F, decision at the
  same 22:00 local D-1) rejects the strike; buy the rejected side at the FX ask + FX fee ($0.01/contract unless the T&C
  says otherwise). LEAD only if ask present on >= 25% of picks AND n >= 30 AND ROI > 0; DEAD if ask present < 25% or
  ROI CI upper < 0; else "not distinguishable / insufficient n". (E5 audit 11-09: ask present on 6.9%.)
- Cross-venue: same station + same day + same strike definition, both quotes within 60 s. Net gap = 1 - (YES ask_A +
  NO ask_B) - fees >= 1c with >= 10 contracts on both sides. LEAD only if >= 5 distinct station-days show such a gap; else dead.
  If the two venues use different stations, there is no same-contract gap to test (state that, no test).

### T2ii Kalshi weather census
- Census of open/recent Kalshi weather series (read-only). Report each series not in orig7/X1 with: settled event-days,
  depth (resting contracts) at NO .95-.99, whether forecast inputs exist (open-meteo models), and FUND_BOOK status.
  No trial unless >= 86 settled event-days (frozen kalshi_wx_new rule) and not on the dead list.

## Log
### T1 data (scripts/e4x_build.py -> results/e4_expand/picks.parquet; build.log)
610 settled paper picks 10-16..12-03 (orig7 167, x1 443), 509 station-days; paper result == market result on all 610.
Public tape fetched read-only for every pick, (logged_at, close]. Live journal folded per ticker (executor fold()).
Proxy validation on 163 live maker orders (t1.json proxy_validation): strict T_lt: 79 both-fill, 63 both-no, 19 live
fills the strict proxy missed (queue fills AT q), 2 proxy fills live missed. T_le: 97/42, 23 false fills, 1 miss.
At-q-only orders filled live 18/39 = 0.46 (queue weight used in the sensitivity).

### T1a adverse selection (scripts/e4x_t1.py -> results/e4_expand/t1.json; e4x_t1_sens.py -> t1_sens.json)
- A2, all forward history (proxy): ALL 16 forward losers traded strictly through the maker price (T_lt >= 512 ct each).
  Loss rate proxy-filled 16/259 = 6.2% [3.6, 9.2] vs proxy-unfilled 0/351; D = +6.2pp [+3.6, +9.2] (cluster bootstrap;
  the unfilled group has 0 events so its bootstrap CI is degenerate -> exact test too: Fisher one-sided p 8.5e-7).
  Optimistic T_le: 3.8% vs 0/194, p .002. VERDICT (pre-reg wording): ADVERSELY SELECTED.
- A1, live maker orders only: filled 4/98 = 4.1% vs unfilled 0/65. Bootstrap CI for D [+0.95, +8.4]pp is degenerate
  (0 unfilled losses); Fisher by order p .13 -> on live orders alone "direction consistent, not distinguishable".
- Brief's framing (fill-conditional vs unconditional): live filled 4.1% vs all paper picks 2.6% [1.5, 4.0];
  D = +1.5pp [-1.7, +5.2] -> not distinguishable (overlapping samples, same resample).
- What it costs: ROI/$ at q, every pick "filled" (not executable) +1.39% [+0.03, +2.61] vs proxy fills -0.30%
  [-3.49, +2.55]: selection cost -1.69pp [-3.54, -0.03]. This is EXPECTED and already inside the sealed number
  (dev/sealed fill model: losers always fill; e4_live_audit: all 70 dev losers filled).
- Decision number = forward maker ROI on fills (t1_sens.json; strict / queue-weighted / optimistic):
  all -0.30% [-3.5,+2.6] / +0.37% [-2.1,+2.6] / +0.86% [-1.1,+2.7];
  orig7 +3.21% [-1.4,+7.1] / +3.09% [-0.5,+6.1] / +2.99% [+0.1,+5.4]  (sealed E1 +2.87% [+1.84,+3.87] -> consistent
  with sealed, but the strict/queue CIs also cross 0 -> not distinguishable from 0; critic);
  Critic caveat: the proxy cannot come out the other way for losers (all 16 printed NO at .01 before close), but 15/16
  first traded through q before local noon on day D (first_lt_ts), i.e. well before the outcome was certain.
  x1 -1.91% [-6.1,+1.8] / -0.87% [-4.2,+2.0] / -0.13% [-2.8,+2.2]  (sealed X1 +1.67% [+0.87,+2.42] inside -> n.d.).
  Taker at logged ask+fee, all picks +0.10% [-1.21, +1.29]; maker(strict) - taker -0.41pp [-2.27, +1.28] n.d.
  Live realised: maker 98 fills +$7.38, ROI +0.79% [-5.3, +5.6]; taker 72 fills ROI -0.48% [-5.5, +2.3].
- Reading: fills are adversely selected (by construction: the price only trades down through a far-tail NO bid when
  the weather moves toward YES), but that was priced into the sealed test. orig7 forward is in line with sealed;
  X1's forward point estimate is ~0/negative, not distinguishable from its sealed +1.67%.

### T1b band (t1.json T1b, T1b_subbands)
- Sub-bands by maker q (all picks, losses / picks, price-implied 1-q): <.90 8/40 (20.0% vs 22.5%); .90-.95 3/50 (6.0% vs
  6.6%); .96 1/33 (3.0% vs 4.0%); .97 2/75 (2.7% vs 3.0%); .98 2/412 (0.5% vs 2.0%).
- Concentration: LO (q < .97) = 20% of picks, 19% of $ at q, 75% of losses (12/16). That is what the price says:
  LO loss rate 9.8% [4.9, 15.3] vs ~11% implied; EXCESS loss LO -1.3pp [-6.3, +4.2], HI -1.3pp [-2.0, -0.5].
- ROI/$ on proxy fills: LO -0.49% [-8.2, +6.8] (97 fills), HI -0.20% [-2.9, +1.7] (162); LO - HI -0.3pp [-8.4, +7.5]
  -> NOT DISTINGUISHABLE. orig7: LO +4.6% [-7.9, +15.5], HI +2.4% [+2.2, +2.5] (0 losses in 127 orig7 HI picks -> HI CI
  degenerate). x1: LO -3.1% [-13.1, +6.3], HI -1.3% [-5.2, +1.5].
- Live maker by band: HI (q >= .97) 69 fills, 0 losses, +$16.73 on $696 (+2.4%); LO 29 fills, 4 losses, -$9.35 on $238
  (ROI -3.9% [-25, +17]); orig7 LO 17 fills 3 losses -$7.52. The four live losses: MIA-26NOV02 q .85 3 ct -$2.55,
  ATL-26NOV19 q .83 6 ct -$4.98, MIA-26DEC01 q .58 19 ct -$11.02, AUS-26DEC03 q .95 19 ct -$18.05. Biggest LO win:
  AUS-26NOV17 q .51 24 ct +$11.76.
- PRE-REGISTERED RULE: LO forward ROI CI upper +6.8% > 0 -> NO band rule change on edge grounds. Dev prior
  (e4_live_audit q3) also says the sub-.90 slice made money. "Losses concentrate in sub-.97" is true in count and
  exactly as priced; it is not evidence of a weaker edge there.

### T1 post-hoc observation (NOT pre-registered; arithmetic, disclosed): the flat 19-ct band is over-Kelly below ~.92 (at B $750)
SIZING_RULE sizes 1/4 Kelly at constant edge r: stake fraction f = c r / (1-c) / 4, i.e. contracts n = r B / (4 (1-c)).
The "0:19" cap was derived AT c .96 (e4_evidence T3; ops_e4_prep: "19 ct at q .90/.94/.96") and is applied flat to every
q < .97. Holding r fixed, the rule's own count at price c is n_K = 19 x 0.04 / (1-c): .95 -> 15, .92 -> 9, .90 -> 7,
.85 -> 5, .75 -> 3, .67 -> 2, .58 -> 1 (floored). CRITIC CORRECTION: unrounded, 19 ct at q .58 is 19/1.81 = 10.5x the
anchor's 1/4-Kelly count (2.6x full Kelly), not "~19x / ~4.5x". AND the anchor is stale: 19 ct at .96 was set at bankroll
$382.72 with model-A r 0.80% (SIZING_RULE.md:59); the executor now treats B as $750 (step 3b). At r .0080, B $750 the
rule's count is n = floor(1.5/(1-c)): .96 -> 37 (19 is UNDER Kelly there), .93+ -> >= 21, .92 -> 18, .90 -> 15, .88 -> 12,
.85 -> 10, .80 -> 7, .75 -> 6, .67 -> 4, .58 -> 3. So at today's B the flat 19 is over the rule only below ~.92, and at
.58 it is ~5x 1/4-Kelly. (At the REAL cash ~$450 the counts are ~60% of these.) Constant-r is acceptable: a constant
excess-probability model gives the same direction (critic).
Counterfactuals (e4x_t1_sens.py -> t1_sens.json for the .96 anchor; inline rerun for B = $750):
- anchor .96 ladder: live LO P&L -$9.35 -> -$10.29; fwd LO $/night delta -$0.23 [-1.96, +1.67]; orig7 nightly SD
  $5.42 -> $2.81; capital/night $35.3 -> $20.5.
- B $750 ladder (min(19, floor(1.5/(1-c)))): live LO P&L -$9.35 -> -$12.14 (cuts the q .51 +$11.76 win more than the
  q .58 loss); fwd LO $/night delta -$0.27 [-1.66, +1.21]; orig7 nightly SD $5.42 -> $3.68, worst night unchanged
  (-$18.05 = AUS q .95 19 ct, inside the 19 cap); capital/night $35.3 -> $28.3.
PROPOSAL for the lead (sizing = human gate; not applied; arithmetic, not an edge finding): make the sub-.97 band follow the
SIZING_RULE formula at the configured bankroll instead of a flat 19, env-only (contract_cap takes the highest floor <=
price): KALSHI_PRICE_BAND_CAPS="0.97:48,0.93:19,0.92:18,0.90:15,0.88:12,0.85:10,0.80:7,0.75:6,0.67:4,0:3" (B $750, r .0080;
rescale if B changes). Expected effect on P&L/night: not distinguishable from 0 (-$0.27 [-1.66, +1.21]); nightly SD ~-30%;
~$7/night of cap room freed. It only bites on the rare deep-discount picks (q < .90: ~40 of 610 picks). Adopt for
consistency with the user's own Kelly rule and tail control, NOT because the low band is shown to lose.

### T2i ForecastEx after the 11-23 switch
**T&C read (results/e4_expand/fx_tc/daily.txt, hourly.txt; PDFs dated 2026-11-19, text via PDFKit):** the new source is
NOT the station data Kalshi uses. Resolution Value = max (daily high) / min (low) of the HOURLY NWS RTMA 2.5 km analyses
(rtma2p5.tHHz.2dvaranl_ndfd.grb2_wexp, TMP 2 m) at ONE grid point ForecastEx designates per city (e.g. New York =
i 2010, j 857, 40.7141N 74.0129W = lower Manhattan, not Central Park), every top-of-hour analysis 00:00-23:00 LOCAL time
with DST, converted K->F unrounded, aggregate rounded once half-away-from-zero. High: YES iff value STRICTLY > threshold.
Missing hour waits to 12:45 AM D+2 then URMA. First-published file, no revisions. Last trading 10:59 PM local on the
contract date; Resolution 12:45 AM local D+1. Tick $0.01; position accountability 250,000. No fee in the T&C (fund uses
$0.01/contract = the live E5 fill: 20 ct, $0.20 fee). 69 cities listed in the T&C; the public Resolution Display
(S3 forecastex-public-data/supplemental_data/weather/<city>/) has 23 cities with files from 2026-11-16 (daily
resolution + hourly). Hourly T&C: same RTMA grid point, the single top-of-hour analysis, last trade 1 min before the hour.
Kalshi (rules_primary, 12-04): "maximum temperature recorded at Chicago (CLIMDW) ... according to The Weather Company" =
station CLI max (includes intra-hour observations).
**Basis (scripts/e4x_fx_basis.py -> fx_basis.{csv,json}):** FX RTMA high - Kalshi CLI high on 342 city-days (19 matched
cities, 11-16..12-03): mean -0.51F, median 0, SD 1.49; 1st-99th pct -4..+3; |basis| <= 1F on 71.6%, >= 3F on 11.4%.
Per city: Houston -2.56, Phoenix -1.67, NYC -1.17, Philadelphia -1.06 (FX lower); San Antonio +0.72, Denver +0.5.
-> Same station/day/strike does not exist across the venues: the two settlement values straddle a strike often enough
that any "gap" is a basis bet, not an arbitrage. Per the pre-registration (different underlyings) NO same-instant gap test
was run. Cross-venue arb on weather: DEAD by construction (no shared underlying).
**Taker (scripts/e4x_fx_taker.py -> fx_taker.json, fx_rtma_taker_rows.csv):** FX1-fwd rows (frozen E5/E4 rule, 3F margin,
public IBKR ForecastTrader top-of-book at the 22:00-local tick, settlement from forecastex.com daily files; settlements
re-checked against the RTMA resolution files: 639/639 agree YES iff RV > X).
| era | rows | ask present | settled ask picks | losses | mean cost | ROI at ask+$0.01 | 95% CI (station-day) |
|---|---|---|---|---|---|---|---|
| WU (before 11-23) | 1,598 | 10.5% | 121 | 10 | .946 | -2.98% | [-9.5, +2.4] |
| RTMA (11-23..12-02 events) | 777 | 38.5% | 191 (105 st-days, 9 nights) | 4 | .911 | +7.48% | [+2.1, +12.7] |
Robustness on the RTMA rows (inline checks, numbers from the run): night-cluster CI [+1.0, +14.1] (only 9 clusters);
halves 11-24..27 +15.6% [+7.4, +25.0] (0 losses) vs 11-28..12-02 +3.05% [-3.2, +7.6] (4 losses) -> decaying;
asks >= .80 only: +3.2% [-0.8, +5.5] (171 picks); asks >= .90: +2.1% [-0.9, +3.7]; 20 picks with ask < .80 made +7.80
of the +13.01 units. All 4 losses are Nashville (BNA, not a Kalshi city); excluding BNA +8.8% [+5.4, +13.4]; worst
leave-one-city-out +5.1%. Ask is present more often on riskier picks (loss rate 2.1% with ask vs 0.25% without).
PRE-REG VERDICT: ask present 38.5% >= 25%, n 191 >= 30, ROI > 0 -> LEAD (not confirmed).
CRITIC (12-04, kept): HEADLINE IS "+3.2% [-0.8, +5.5] at asks >= .80 (171 picks), NOT DISTINGUISHABLE FROM 0"; the
+7.48% is 20 cheap asks (< .80; 13 of them 11-24..26) where the FX book disagreed with all models by 5-10F (e.g. LGA
11-26 NO ask .15 at X 55, models 46-52, RTMA 52) and made +7.80 of +13.01 units. With only 9 nights a t-interval on
nightly ROI is +8.3% [-0.6, +17.2] (crosses 0; the percentile night bootstrap understated it). Second half +3.05%
[-3.5, +7.6]; without 11-24/25 +5.9% [-0.8, +12.1]; asks >= .80 AND second half +1.7% [-4.3, +5.1]. Pre/post difference
+10.5pp [+2.7, +18.5] is confounded (nights, weather, liquidity: ask presence 10% -> 38%) and is NOT credited to the
switch. 45% of ask picks had open interest 0; no size data. Lookahead/duplicates/settlement/synthetic-ask checks all
passed (190/191 asks are the side's own book level; ts all 22:00-23:40 local D-1). One fresh night (12-03, outside the
sample, critic-settled from RTMA files): 26 ask picks, 0 losses, +4.38% -> fits the modest number, not the headline.
SIZE IS UNKNOWN (public feed has no size; IBKR market data disabled; IB Gateway retired 12-03).
Mechanism note (CORRECTED by critic): the E4 forecast is the max over model hours <= 18:00 local (kalshi_paper.py:84)
while RTMA covers 00-23 local; the RTMA high fell at >= 19:00 on 14/342 city-days (a loss path), so the two are NOT the
same quantity. The rule needs >= 3 models (forecastex_wx.py:199-201), not "all 5" (all 191 picks had 5).
$/night (1 contract per pick, ~21 ask picks/night): all RTMA rows +$1.45/night; asks >= .80 at +3.2% ~ +$0.57/night
(n.d. from 0); x10 contracts if depth exists (unknown). PROPOSAL (lead/user; no money): fresh-window forward test FXR1 on the already-running
quant-forecastex-paper log, events 2026-12-05..2027-01-15 (unseen): primary = ROI at ask + $0.01, success = station-day
95% CI lower > 0 AND the asks >= .80 subset CI lower > 0 (co-primary, added after the critic) AND n >= 150 AND ask
presence >= 25%, with a night-level t-interval reported next to it; kill = CI upper < 0 or ask presence < 25%; report asks >= .80
separately. Before any live use: a size check (IBKR market data subscription or a 1-contract IOC probe = user gates).

### T2ii Kalshi weather census (scripts/e4x_wx_census.py -> results/e4_expand/wx_census.{csv,json,log}, 12-04 ~20:45Z)
605 Climate-and-Weather series (was 505 on 11-12); 156 outside orig7/X1 have open markets. Depth = summed over up to 40
open markets per series: taker = resting YES bids 1-5c (NO .95-.99 liftable), maker = resting NO bids .95-.99 (queue).
| series group | cadence | vol24 (contracts) | settled events | taker / maker depth at NO .95-.99 | model inputs | status |
|---|---|---|---|---|---|---|
| KXRAIN (38 cities, "will it rain", CLI precip > 0) | daily | 522,001 | 137 | 127k / 137k | open-meteo precip: yes | DEAD: R1 sealed FAIL; RD1/RD2 dead (maker adverse selection) |
| KXLOWT* (24 cities incl. AUS/CHI/NYC/PHIL/MIA/LAX/DEN) | daily | 69,627 combined (AUS 13k, CHI 8k, NYC 7k) | 100-356 each | 168k / 454k | temp min: yes | DEAD: X2 -6.38%/224, X2b -8.57%/116 |
| KXTEMP*H/HS (NYC, MIA, LAX, CHI hourly directional) | hourly | 15,023 | ~2,000 each | 104k / 76k | hourly temp: yes | DEAD: HT1 n342 +1.16% [-1.08,+2.96] |
| KXRAINWKND (weekend rain, 36 cities) | weekly | 20,396 | 15 | 127k / 0.7k | yes | < 86 events (watch) |
| KXWINDSPEEDCHI | weekly | 592 | 0 | 5k / 0 | wind: yes | no history, thin |
| KX*SNOW*/KXRAIN*M monthly, KXPRECIPDAYS*, snow-on-holiday | monthly/custom | <= 3.8k each | 0-33 | -- | partly | L39 covers monthly; rest no history |
| KXBIGGESTQUAKE, KXHMONTHRANGE, KXGTEMP, quakes | -- | -- | -- | -- | not weather-forecastable | dead / not E4-like |
Verdict: no Kalshi weather series outside orig7/X1 qualifies (>= 86 settled daily event-days AND not dead). Added
capacity from Kalshi weather: $0/night. The pool with the most liquidity (KXRAIN) and the one most like E4 (KXLOWT) are
both on the dead list; lows already carry ~3x more resting NO maker bids at .95-.99 than taker depth (crowded).

### edgelab
Registered 2026-12-04: fxr0_rtma_taker_posthoc-baabad8f (post-hoc RTMA split, counted, not a pass) and
fxr1_rtma_taker_fwd-1599272c (fresh window 12-05..01-15, success/kill as above). Family kalshi_weather_temp now 79
trials, bar p < 6.33e-4. T1 is an audit of E4 (no new trial); the band-cap proposal is a sizing change, not a trial.

### Wrong turns / method notes
- First bootstrap for "filled vs unfilled" gave a CI of [0, 0] for the unfilled group: with 0 losses a cluster bootstrap
  cannot produce one; reported Fisher exact alongside and called A1 "not distinguishable" on the exact test.
- The strict tape proxy (prints strictly through q) misses the 19 live queue fills AT q, which are winners -> it biases
  maker ROI down; the queue-weighted and optimistic versions bracket it (t1_sens.json).
- The brief's premise "ForecastEx now settles on the same NWS data as Kalshi" is wrong: RTMA grid-point hourly analyses
  vs station CLI. Found by reading the T&C text (WebFetch could not read the compressed PDF; PDFKit via osascript could).

## Learnings

### E4 maker fills are adversely selected, and the sealed test already priced it
All 16 forward E4 losers (610 picks, 10-16..12-03) traded strictly through the maker price; proxy-filled loss 6.2%
[3.6, 9.2] vs 0/351 unfilled (Fisher p 8.5e-7). Selection costs ~1.7pp of ROI vs "every pick at q". orig7 forward maker ROI
+3.1% [-0.5, +6.1] is consistent with sealed E1 +2.87% (and not distinguishable from 0). Source: results/e4_expand/t1.json, t1_sens.json. Why it matters: a live
"filled loss rate above paper loss rate" is the expected shape, not an alarm; judge fill-conditional ROI vs sealed.

### Loss concentration in a cheap price band is what the price predicts
Sub-.97 picks: 20% of picks, 75% of losses, but loss rate 9.8% vs ~11% implied (excess -1.3pp [-6.3, +4.2]); LO-HI ROI
-0.3pp [-8.4, +7.5]. Source: t1.json T1b. Why: count of losses by band is not evidence; use excess loss or ROI.

### A flat contract cap below a price threshold breaks constant-edge Kelly
1/4 Kelly at constant edge r gives n = r B / (4 (1-c)) contracts; the E4 '0:19' cap was derived at c .96 and applied to
every c < .97, so at q .58 it was 10.5x the anchor's 1/4-Kelly count (critic, unrounded); at today's B $750 the flat 19 is
over the rule only below ~.92 (~5x at .58). The B-$750 ladder changes P&L/night by -$0.27 [-1.66, +1.21], nightly SD -30%. Why: derive a band cap at the band's worst price.

### ForecastEx weather now settles on RTMA grid-point hourly maxima, not station data
T&C 2026-11-19: max of top-of-hour RTMA 2.5 km analyses at a FX-designated grid point, local midnight-midnight with DST,
strictly > threshold. FX minus Kalshi CLI high: mean -0.51F, SD 1.49, |diff| >= 3F on 11.4% of 342 city-days
(fx_basis.json). Why: no same-contract Kalshi/FX arbitrage on weather; any gap is a basis bet.

### FX taker on the E4 rule looks positive right after the settlement switch, but is decaying
RTMA era (events 11-23..12-02): ask present 38.5% (was 10.5%), 191 ask picks ROI +7.48% [+2.1, +12.7] but carried by 20
asks < .80 on early nights; asks >= .80 +3.2% [-0.8, +5.5] (n.d.); 9-night t-interval crosses 0; size unknown. Fresh-window trial fxr1_rtma_taker_fwd registered.
Source: fx_taker.json. Why: settlement-source changes create short-lived mispricing; test on a fresh window before money.

### No Kalshi weather series outside orig7/X1 adds capacity
605 weather series, 156 untraded with open markets: biggest pools KXRAIN (daily, 522k vol24) and KXLOWT* (24 cities, 70k
vol24) are both dead (R1, X2); hourly dead (HT1); the rest lack history (wx_census.csv). Why: E4 capacity must come
from size/caps on existing series or another venue, not from new Kalshi weather series.
