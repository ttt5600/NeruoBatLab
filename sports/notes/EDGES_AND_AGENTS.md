**MASTER INDEX = `notes/FUND_BOOK.md` (2026-10-29): mandate, live ops, every edge by status, research system, tools,
lessons, pending asks. This file keeps the long-form detail (numbers, agent IDs, briefs); update both.**

# EDGES + AGENTS REGISTRY (read with STATE.md; last full rewrite 2026-10-22 ~09:30Z)

Every edge, lead, hypothesis and research agent from the quant-trader work, with numbers, status, files and how to reach
or re-run each agent. Status words mean exactly this:

- **PASSED SEALED**: passed dev, then passed a one-shot sealed/lockbox test on the user's yes. The only things that count as edges.
- **LIVE / PAPER**: running forward (real money or paper).
- **SEALED ASK**: passed dev; a pre-registered sealed test waits for the user's explicit "yes <name>".
- **LEAD**: interesting dev or descriptive signal, not past the bar. Needs a new pre-registered trial.
- **UNTESTED**: hypothesis written down, no test yet.
- **DEAD**: failed (dev or sealed). Don't redo without a new mechanism.

Protocol (notes/protocol.md): pre-register in the script docstring -> dev only -> ledger (lab/ledger.jsonl, 178 lines on
2026-10-22) with a Bonferroni bar per dataset -> sealed once on user yes -> paper -> small real. A dev number is never an edge.
Bet sizing: notes/risk.md (fractional Kelly on the conservative edge; scripts/ev_check.py checks any bet).

---------------------------------------------------------------------------------------------------------------------
## 1. EDGES THAT PASSED SEALED (real)

| # | Edge | Sealed result | Where it trades | Status / how to run |
|---|---|---|---|---|
| E1 | **Kalshi temp consensus-reject, orig 7 cities**: buy NO on daily-high brackets that all 5 forecast models miss by > 3F, decided ~22:00 local the night before | lockbox 2025Q3-2026Q4: +1.45% ROI, 1,844 bets, CI +10.9..+42.6u, p<.0001, 4/6 quarters + | Kalshi KXHIGH* | **LIVE on real $50 since 2026-10-22** ($1 units, 1 contract/order, $15/day). Paper: launchd L1 hourly. `~/.claude/quant-kalshi/.venv/bin/python ~/.claude/quant-kalshi/scripts/kalshi_exec.py status` |
| E2 | **X1 = same rule on 17 more daily-high cities** (KXHIGHT*) | sealed 2026-03..10: +0.78%, 2,464 bets, p .0047 | Kalshi | LIVE with E1 (cohort x1, 0.5% tier) |
| E4 | **E1/E2 executed as MAKER** (resting post-only NO bid at the mid, floored, <= ask-1c, until close; no taker fallback) | sealed 2025-07..2026-10, 4,308 picks: ROI +1.07% -> +2.22%, +30.6u [+26.2,+34.9] vs taker, p<.001; fill 80%; filled loss rate 3.07% vs 2.46%; both cohorts pass; +27.4u even with a maker fee | Kalshi | executor maker mode being implemented (KALSHI_EXEC_STYLE=maker); scripts/kalshi_temp_maker.py |
| E3 | **Soccer S12 soft books vs Pinnacle**: best of B365/WH/bwin vs power-de-vigged Pinnacle pre-close, edge >= 3%, price < 10 | sealed 2019-26: CLV +3.63%, ROI +8.71%, 2,004 bets, p .010 | UK-style soft books; NOT Kalshi (0/296 quotes >= 1% there) | Not tradeable from CA. **User is often in Colorado**: DK/FanDuel/BetMGM are legal there in person -> NEXT: re-test S12 logic with US-book prices before trusting it (US books differ from B365/WH). scripts/soccer_fd.py |

Paper record 2026-10-22 07Z (E1+E2): 54 picks, 26 settled, 26 wins, +0.84u. Expected money: ~1% on $ risked; at $1 units
roughly +$3-5/month; at a $5k bankroll (1% = $50 orig7, $25 X1) roughly $75-150/month, lumpy (2 of 6 sealed quarters < 0).

## 2. LIVE / FORWARD PAPER

| # | What | Status | Script / check |
|---|---|---|---|
| F1 | NFL in-game maker fade of the post-big-play overshoot (1.8-pt overshoot found post-hoc) | forward paper on games 2026-10-22..11-30 (pre-registered); weekly `interim` Tuesdays; score ONCE after 2026-12-02 | scripts/nfl_ingame_fade.py |
| F2 | NFL pre-kickoff rain -> totals unders (dev +8.0%/219, p .11 after the join-bug fix) | forward paper via launchd L2 | scripts/live_signals.py report |
| F3 | Kalshi vs Pinnacle gap logger: any Kalshi game contract with EV >= 1% after fee | logging every 2 min since 10-19; judge after ~1 week | scripts/gap_logger.py report |
| F4 | Polymarket US weather consensus-reject (exact port of E1; dev -0.14%/283, p .53 -> too few bets, history is display prices) | paper logger built, NOT installed | scripts/venues_weather.py `paper tick` |
| F5 | Pick'em PK1: Sleeper legs where Pinnacle's conservative fair P beats 1/multiplier by >= 2 pts (pass: >= 200 legs, ROI > 0, p < .05) | logger built, NOT installed (0 qualifying legs in the first snapshot) | `bash scripts/install_pickem_logger_agent.sh` |
| F6 | Inference-vs-training thesis baskets (rules hash b745e0d3aa0e) | daily tracker built, NOT installed | `bash scripts/install_thesis_tracker_agent.sh` |
| F7 | Thesis v2 "HPC for AI agents": MEMORY / COMPUTE-INF / ENERGY-GEN / ENERGY-EQUIP sleeves (rules hash 7e822f587214, frozen 10-22, monthly EW) | same tracker logs v1+v2 (tracker_v2.jsonl), NOT installed; history hindsight-only | notes/thesis_v2.md; install script as F6 |

## 3. SEALED ASKS -- ALL THREE SCORED 2026-10-22 (user "do the sealed tests"), ALL FAIL; none open now

| # | Name | Sealed result | Lesson |
|---|---|---|---|
| S1 | O1 NBA simple model vs opener (gap >= .06; opener amended PRE-SCORE in commit 1c04d34: ESPN BET where present, else DraftKings, since ESPN BET ended 2025-12) | 554 bets: close-implied EV at open -2.55% [-4.1,-1.0] p .999 FAIL; realised ROI -10.2%; CLV +0.68 pts p .005 (ESPN BET subset +1.37, DK +0.50) | model still leads the opener but by half the dev size, far below ~4% overround; DK openers are sharper; gap>=.06 mostly picks longshots (avg dec 3.44). DEAD for betting |
| S2 | E2 Polymarket earnings cheap-YES (p <= .60) | 97 bets / 40 days: ROI -6.5% [-30,+19] p .71 FAIL | market calibrated; dev +11.4% was noise |
| S3 | C1 graph-smoothed momentum minus plain momentum | 46 months 2023-01..2026-09: -0.69%/mo t -1.96 FAIL (graph net -0.25%/mo, plain +0.44%/mo) | graph neighbours add noise; decay seen in dev continued negative |

NEW SEALED ASK (10-22):

| # | Name | Dev evidence | Sealed set | Say |
|---|---|---|---|---|
| S4 | **[SCORED 10-23: FAIL -- d24 +0.45%/2,674 p .22; d6 +0.72%/4,524 p .061; edge shrank as volume grew ~10x]** M3 Kalshi MENTION markets: buy NO when YES <= 15c** (24h primary, 6h secondary before the event anchor) | dev 2025 (<10-01): 24h +4.32%/293 bets/79 events p<.0003; 6h +2.99%/394 p .0027 (bar .0083); positive in all groups, 7/8 months; only 6 losses at 24h -> insurance-like (break-even loss rate ~6%) | ~3,600 events 2025-10..2026-10, pass p < .025; prices pulled first (`kalshi_mentions.py prices --sealed`, no P&L) | "yes M3" -> `sealed --confirm M3_d24 M3_d6` |

Older never-scored sealed candidates (none passed their dev bar; not recommended): Kalshi sports G1_fav85 / G4_dog2050 /
maker_dog2050 (kalshi_longshot.py, kalshi_maker.py); NFL lockbox west_coast_night / div_unders_late / pre_rain_unders.

## 4. LEADS + UNTESTED HYPOTHESES (each needs a NEW pre-registered trial)
- **FXNWS (lead, 12-04 from gmailx lucky inbox, IBKR email 2026-11-19):** ForecastEx Daily High/Low + Hourly Temperature contracts
  resolve on NOAA NWS data from 2026-11-23 (was another source). Same settlement data as Kalshi weather -> E4 model applies directly;
  E5 died as MAKER (adverse selection), so test TAKER at ask + same-instant cross-venue gaps. IBKR market-data snapshots disabled
  (equity below minimum, email 11-13). Owner: e4_expand agent. Pattern P-1 (settlement-source change).

NBA / NFL / sports
- L1 **Opening-line models generally**: public models (538, ESPN) lose to the CLOSE but were never tested vs the OPEN; ESPN openers exist for 2024-25 (nba_public_models.md s8). Same idea as O1.
- L2 **Healthy-roster + preseason ratings for single games** (user idea, 10-22): scripts/nba_matchup.py (opponent-adjusted ORtg/DRtg with healthy-core splits and date windows) and scripts/nba_fourfactors.py (four-factor matchup regression). DEN@OKC 10-22: four-factor OKC -8.3, P(DEN) .280 vs Kalshi .27 -> no bet by the pre-committed rule; preseason starters +/-48 (data/espn/nba/*_2027) DEN +7.6 vs OKC +2.0 -> P(DEN) .30-.35 depending on a judgment weight = lean only. To make it an edge: freeze one model + a threshold, log every game forward vs the Kalshi/Pinnacle price at a fixed time, grade CLV + ROI after ~200 games.
- L3 **NBA rebound unders** were the best prop lead (dev +2.7-2.8%) but **R_REB FAILED sealed** (-1.56%/1,214, p .72). Dead as specified.
- L4 NFL prop sides by category x game script: TESTED 10-25 DEV, **0/8 cells pass** (notes/nfl_props_script.md, scripts/nfl_props_script.py, ledger dataset nfl_props_script, bar .00625). Only 2024 has yardage props (ESPN BET, openers); 2022-23 = TD/INT/tackles only. Best: C7 low-total rush-yds U +7.7pp p .039 q .31; C3 dog RB rush U +9.5pp p .078. Blind unders ~0 vs de-vig, -6 to -13% ROI at 6.4% vig. DEAD as specified; no sealed ask.
- L5 Shrink P2 toward the market (it claimed +17 pts, delivered 0). UNTESTED.
- L6 Referee crews: TESTED 10-22 for TOTALS (notes/nba_referees.md, scripts/nba_referees.py, 7 trials, bar .00714).
  Crews move fouls/FTA (positive control p .002), but on points vs the close only excess R^2 .005 (p .017, fails), split-half
  r .22; walk-forward bet-by-crew -1.9%/2,222 (p .83) -> DEAD for game totals. Untested: crew FTA vs FT/points PROPS at the open.
  Same study (user ask "prove bias / fixing"): no home/favourite L2M error bias, no playoff series-extension effect (n 125),
  Donaghy-style line-move screen within chance; L2M errors favour the team trailing at the time 58% (p<.0001, PASS) --
  bias not fixing. Post-hoc: partly opportunity (trailing teams commit 57.5% of infractions), but within call type their
  infractions are missed +5.7 pp more often (CI 3.7-7.7) -> leniency toward whoever is behind. No betting use.
- L7 Situational variables for props (arena, b2b, travel, altitude, nightlife/"city effects", time zone): user wants a feature-correlation model, unders first (books shade overs: NBA prop overs -4..-7%). UNTESTED as a combined model.
- L8 Player-level simulation (RotoBot-style) LOST to the simple model everywhere (too much variance: implied SD 23.7 vs real ~12.5) and books already price this way (DraftKings deck). Only reopen with a historical injury feed (none free).
- L9 Soccer S12 at US books in Colorado (see E3). UNTESTED.
- L10 Kalshi earnings-call MENTION markets (the only legal US earnings contracts; Tesla's had 117k contracts). UNTESTED.


From prior-research sweep 2026-10-22 (notes/prior_research_2026-10-22.md; Burgi-Deng-Whelan Kalshi paper read in full):
- L19 K-FAV: Kalshi favourite side 88-97c as MAKER in non-sports daily categories (paper: >70c earn small + after fees;
  makers -9.6% vs takers -31.5%). TESTED 10-22 -> DEAD (see s5; notes/kalshi_fav_maker.md).
- L20 Maker execution for E1/E2 picks (resting NO vs taking the ask) -- price improvement vs adverse selection. UNTESTED.
- L21 PredictIt midterm NO-bundle sums > 110 (NBER abstract); verify current fees/caps first. UNTESTED.
- L22 Kalshi politics underconfidence (arXiv; contradicted by Burgi et al.) -- weak prior. UNTESTED.
- L23 Mention markets buy NO (SSRN via Quantpedia, UNVERIFIED) = L10 with a direction. UNTESTED.
- Also: Kalshi crypto vs Deribit implied probs; Kalshi parlays above leg product. Stock anomalies (overnight, pre-FOMC,
  index adds, PEAD large-cap, 0DTE) reported dead for retail.

From social/forum sweep 2026-10-22 (notes/social_edges_2026-10-22.md; Reddit unreadable by the tool, X barely indexed):
- L24 E1/E2 AS MAKER (strongest): weather series charge TAKERS only (checked via API 10-22); Becker 72M trades: weather
  takers -1.29% / makers +1.29% pre-fee; taker fee ~0.7% of stake at NO .90 vs +1.45% edge. Executor is a pure taker
  (IOC at ask). Test = replay picks vs trade history (fill + adverse selection), then live A/B. Same as L20.
  -> TESTED 10-22 DEV (scripts/kalshi_temp_maker.py, notes/kalshi_temp_maker.md, 9 trials bar .0056): resting NO bid at ask-2c or
     mid (to close) beats taker on 1,713 dev picks: M3_N10 +9.5u [+4.2,+14.4] p .0003, M2_N10 +8.1u p .001; ask-1c and
     rest-10h-then-take fail. All losers fill (adverse sel. 4.1%->5.7% loss rate). Sealed replay needs user yes; exec change spec in note.
- L25 Fade YES in single-name/Mentions/Entertainment/World (Bartlett-O'Hara: takers buy YES 60%, 31% settle YES) ~ L23.
- L26 Weather late-day lock-in from OBSERVED station highs after the daily peak (not the dead 06:00 forecast test).
  -> TESTED 10-25 DEV (scripts/wx_lockin.py, notes/wx_lockin.md, 6 trials bar .0083): DEAD as taker. At 17:00, 99.8% of
     brackets below the METAR max already have NO at $1.00 (6 bets in 4 yrs); ABOVE_2 460 bets -8.3% p 1.0 (market sees
     1-min peaks the hourly METAR misses). Maker trials NOT SCORED (tapes 2,076/11,176). Official max < METAR max on
     4/5,365 days (sensor spike, `$` flag, garbled METAR, 1 unexplained); LST climate day matters (+19 traps if local midnight).
- L27 Kalshi liquidity-reward programs (6,926 active) -- negligible at 1 contract; revisit at ~$5k.
- Warning: free forecast-ensemble weather bots are public -> E1 edge may compress; watch paper/live ROI.

NEW 2026-10-23/25 (from the user's live NBA checks):
- L28 NBA big-lead LIVE rule: leader up >= 25 in Q3 (or >= 20 in Q4 > 6 min) with Kalshi ask <= 0.96; history 99.3%
  (25-40 pt leads mid-Q3, 702 games) vs break-even ~96.3%. DAL up 31 @ 96c 10-23 (won). Dev Kalshi sample tiny ->
  forward paper via scripts/nba_live_scan.py --log; sealed 2025-26 in-game candles untouched (needs pre-reg + yes).
- L29 Miami thin-depth thesis: MIA under its closing spread over next 20 games (0-2, two home blowouts). Track forward.
- Scanner: scripts/nba_live_scan.py (Kalshi ask vs historical win rate in the same period/clock/margin; paper only).

Markets / stocks
- L11 **Earnings straddles**: one paper (Gao, Xing & Zhang 2018) found straddles 3 days before earnings +3.34%; our implied-vs-realised check (implied ~1.33x past mean move) is biased. Robinhood now gives daily option OHLC history + IV -> a real backtest is possible. UNTESTED. BE 10-22: implied +-10% vs historical 10.4-10.8% -> fair.
- L12 Earnings consensus logging: log daily consensus so a model can price each contract's actual threshold. Not started.
- L13 Inference-vs-training tilt (F6): demand evidence strong, compute share flat 29-39% (SemiAnalysis, secondhand); basket outperformance mostly SNDK + INTC. A forward record, not a backtest.
- L14 Company graph as a DATA product (12,917 dated customer filings, ~96% precision; data/company_graph/edges.parquet), e.g. "customer guided down -> suppliers reporting in 30 days" screens. Not an alpha.
- L15 ForecastEx (IBKR) weather: different stations (LGA etc.) and Weather Underground source -> a NEW trial of the E1 idea; needs an IBKR account for live quotes.
  -> TESTED 10-28 DEV (scripts/forecastex_wx.py, notes/forecastex_wx.md, 2 trials bar .025): T1 D-1 last trade 159 bets
     +20.9u ROI +13.2% p .0004; T2 day-high price +14.4u p .001 -- but n < pre-reg floor 500 (= not resolvable), 128/159 bets
     in Jul-Aug (D-1 trading ~absent May-Jun), trade prices not quotes (mean cost .88). WU max 1-2F below NWS on 64% of days.
     SEALED ASK FX1 (08-15..10-26) awaits user yes; IBKR account only after.

Information / social
- L16 X post counts vs Kalshi rumor markets: GDELT timestamps are late, so it can't rule out X leading. One-off test ~$13 (`rumor_signals.py xcounts --confirm-spend`) needs X_BEARER_TOKEN in sports/.env + user "yes, spend". Live X monitoring would cost ~$7k/month for 100 names.
- L17 RotoBot pick record: tracker built (scripts/rotobot_tracker.py); needs posts (X API ~$5/1k posts, or the user pastes posts into data/rotobot/posts.txt). Grade on CLV (140-370 picks resolve a 2% edge), not win rate.
- L18 Midterms (election 11-03): run scripts/xvenue_elections.py; LA Senate 2-venue cost .9752 (Kalshi rule text says "Kentucky" -> verify); TX Gov Abbott .70-.72 vs poll-model ~.75 = judgment bet <= 1% of B.

### NEW 2026-10-25: comebacks / matchups / coaching / refs (user after DEN 23-pt comeback; NFL + NBA)
Agents: NFL study (notes/nfl_comebacks_matchups.md, scripts/nfl_comebacks.py; dev 2006-2019 + nfl_ingame dev 2025 wk1-12),
NBA study (notes/nba_comebacks_matchups.md, scripts/nba_comebacks.py, results/nba_comebacks.json; dev 2015-16..2024-25),
slate card (notes/slate_2026-10-25.md: 0 flags, in-game cheat sheets). Re-launch with the brief at the top of each note.
- NFL: 70 tests, 0 survive. vegas_wp calibrated within ~1pp; "better team comes back" +2.6pp/SD is mostly the spread and
  Kalshi already prices it (+3.9pp over vegas_wp for trailing favs). PROE/pace/4th-down/coach/head-ref flags: nothing.
  Leads: CB1 fade trailing dogs in-game (Kalshi +1.8pp over vegas_wp, ~1% after fees -> too small to test);
  bad-D x bad-D unders -0.79 pts/SD p .0049; offence EPA ATS +0.56 p .04.
- NBA: sides efficient (net rating +5.7 margin, -0.03 ATS). Comebacks depend only on deficit x time x spread (0/69 trait
  cells). ESPN WP under-rates trailers 30-50% (Kalshi is calibrated, so not an edge). Survivors over all 152 tests:
  **L30 P-PAINT** high paint-pts-allowed teams -0.54 ATS/SD (p 2.5e-5, 10/10 seasons) -> feed into L2 game model;
  **L31 P-TOT3** season 3P% (own/allowed) -> unders, bigger spreads -> overs; walk-forward 1,417 bets 53.6% ROI +2.3%
  (chosen post hoc, not sig) -> forward paper; sealed 2025-26 only on user's yes. Timeout-after-run = 0 (naive -0.92 was selection).

### NEW 2026-10-25b: SIMPLE player+style models (user: "simple model, players, playing style; not xgboost")
- **L32 NBA totals vs OPENER** (scripts/nba_simple_model.py, notes/nba_simple_model.md; dev 2023-24/2024-25, 8 trials):
  team ridge + player value (box-regressed +/-) x projected minutes + 5 style terms. Model >= 3 pts off opening total:
  1,190 bets 55.5%, no-vig ROI +8.7% [+3.1,+14.3] p .001, both seasons + both opener books (DK/ESPN BET). Fails
  whole-ledger bar (.00024); vs CLOSE only 52.4% -> stale-opener edge. Expect ~+3-4% true. SEALED ASK: frozen rule
  once on 2025-26 (results/nba_simple_model_frozen.json) -- needs user yes; ~25% power. FORWARD: log first-posted totals.
  Spreads: CLV +0.79 pts vs open (p<1/4000) but 52.1% ATS -> same as O1, no money. Absences: CLV +1.75 vs +1.03.
  Style: paint-D -1.1 pts/SD sides; 3P% for/against -1.9/-2.3 totals; pace/ORB/TOV/3PA volume = 0.
  **SEALED 2026-10-25 (user "yes L32"): FAIL** -- 575 bets 2025-26, no-vig ROI +6.4% [-1.6,+14.4] p .054 (bar .05); 53.2% vs
  open, -110 ROI +1.6%, CLV +1.20 pts, 48.2% vs close; DK +6.0%/500, ESPN BET +9.1%/75; 480/575 overs; months -10.8..+26.8u.
  Same sign/size as dev but not significant (pre-registered ~25% power). Never re-score. Continues as FORWARD paper via
  scripts/nba_open_totals.py (CLV is the leading indicator). Flag: box_2026 hash not in frozen MANIFEST (re-pulled).
- **L33 NFL simple model** (scripts/nfl_simple_model.py, notes/nfl_simple_model.md; SBR openers 2007-19, 14 trials):
  pass/run EPA + QB + style OLS. CLV vs open spread +0.76 / total +0.81 pts (6/6 pass); ROI at -110 none pass (totals C
  +6.6% p .014). QB-change weeks spread CLV +1.15. Matchup interactions all null. Live `week` output disagrees with
  current lines on 11/14 (fit on 2007-19; totals 3.1 under) -> do NOT bet live output until refit; sealed 2020-25 on yes.

- **L34 NHL simple model vs OPENER** (scripts/nhl_simple_model.py, notes/nhl_simple_model.md; ESPN BET opener, dev
  2023-24/2024-25, 8 trials bar .00625): ridge + starting-goalie GSAA + b2b + shots/PP/sh% -> Poisson. CLV passes (ML
  +1.04 prob pts, totals +0.073 implied goals, p<1/4000, both seasons, not blind drift) but NO money: ML -1.1% offered,
  totals +7.1% no-vig p .0125 (fails; ~half is a blind 6.5-under lean) / +2.6% offered; close-implied EV at open -1.8%.
  Goalie-change games CLV +1.23 vs +0.98, ROI ns. DEAD as a bet at ESPN BET (4% overround). No sealed ask.

- **NFL leads vs OPENER (loop 1, notes/nfl_leads_open.md, scripts/nfl_leads_open.py, dev 2010-19, 10 trials bar .005):**
  bad-D x bad-D unders DEAD (214 bets, CLV -0.16, -7.7% at open, both halves negative; market raises these totals).
  Offence-EPA: margin slope vs open +0.98 pts/SD p .0003 (real) but rule |z|>=1 994 bets 51.5%, -1.6% at -110 -> NO BET;
  mostly already inside model B (+0.71/SD incremental p .0077, fails).

- **L6b ref crew FT -> props (loop 3): DEAD.** notes/nba_ref_ft_props.md; 4 trials; crew effect real (+0.8 FTA/z) but lines move toward crew (+0.135/z open->close); overs -8.1%/2,174; no FT-made props in dev.

- **L35 Kalshi early NFL prices (loop 5, notes/kalshi_early_nfl.md):** first-listed KXNFLGAME prices move +3.3c toward the out-of-sample legacy model by kickoff (109 games, p<.0002). Maker at first bid adversely selected; taker at first ask -4.5% (59c placeholder spread). NEXT: forward-log the first tight quote (spread<=10c) vs model.

- **L36 CFB totals vs opener (loop 7, notes/cfb_simple_model.md):** CLV +1.02 pts, no-vig +7.4% p .0004 (passes), -110 +2.6% (fails). Spreads model miscalibrated (v2 needs fresh prereg). Cross-sport: opening TOTALS are the soft spot (NBA L32, NFL L33, NHL L34, CFB L36).

- **Kalshi early NFL totals (loop 8): not stale** (notes/kalshi_early_nfl_totals.md; 3 trials fail; first tight ladder ~6 days pre-kick already near close). Low-vig route for the totals-opener edge must be elsewhere (sportsbook openers / exchanges).

- **L28 NBA big-lead buy: SEALED FAIL 2026-10-26** (results/nba_l28_sealed.json): 15 bets 13-2, -8.6%; 253 trigger games never <= .96 (99.6% wins); cheap leaders = adverse selection. DEAD.
- **L37 NBA mid-game comeback rule** (scripts/nba_midgame_scan.py, frozen 2c29645): forward paper live; sealed prep in progress (user yes).

- **L37 NBA mid-game comeback rule: SEALED FAIL 2026-10-26** (results/nba_l37_sealed.json): 477 bets -3.9c/contract p .97; Kalshi in-game sharper than model (Brier .1284 vs .1319). Descriptive: trailer longshot bias ~1.5c in 0-15c bins -> forward-only L38 candidate (fade trailing longshots), fee-limited.

- **NFL recency/overreaction (10-27, notes/nfl_recency.md, 12 trials): DEAD.** Fades 48.7-51.7% ATS; line drifts toward last-week coverer open->close (+0.275/SD p 3e-13, EPA-driven = sharp) but outcomes don't reward it.

- **NBA shooting luck (10-27, notes/nba_luck.md, 14 trials): no bet.** Hot 3P -> slight unders (-0.31/luck pt p .002, 9/10 seasons) but quintile bet -1.1%/4,719; early-season +3.7% p .18; cold-cold-over seed only 5/10 seasons; already inside the model (L31 terms). Sheet luck column = context only.

- **Kalshi winter weather: monthly rain/snow ladders, unreachable-NO (10-27, notes/kalshi_wx_winter.md, scripts/kalshi_wx_winter.py, dataset kalshi_wx_winter, 6 trials, bar .0083): NO PASS.** ACIS reproduces 1,259/1,259 settlements. DEV best W1m rain NO maker +3.6%/146 bets, 1 loss, market-null p .016 (1/city-month .12); taker W1 +1.6%/167 p .10; snow S1/S1m 36/30 bets 0 losses, p .35/.24; locked-YES never trades (ask $1.00). Lead L39 = forward-log W1m this winter, then one sealed shot (rain Jul26-Jan27 + snow) ~Feb 2027. Sealed now = underpowered, not asked.

- **Weather confidence-based Kelly sizing (10-27, notes/kalshi_sizing.md): NOT ADOPTED.** Per-pick confidence beyond price is unmeasurable (features add nothing); YES hits ~0.69x the NO-ask-implied rate (sealed 0.665) -> Kelly ~ flat 4.4% of bankroll/pick (k .25, 80% LCB); Kelly sizing did not beat flat in dev backtest. Lever = flat unit size + maker.

- **Small/long-tail market calibration scan (10-27, notes/smallmarket_calibration.md, scripts/smallmarket_*.py; EXPLORATORY, no trials):**
  Q1 "small = less efficient" is a LOOK-AHEAD artifact of lifetime volume (upsets attract volume); ex-ante Kalshi 24h volume shows no
  gradient, only wider spreads (3c -> 12c). Longshot bias +1.5-4pp venue-wide but = crossing cost (FAV mid +2-4.5%, net ~0).
  Polymarket negRisk sums median 1.01-1.02; "overround legs" +10-14% is a DISPLAY-PRICE artifact (live median spread 63c).
  Worst calibrated: mentions (both venues, YES +4-7pp) and PM culture/awards. Leads: H1 PM mention+culture NO at real ask (~4.5k
  legs/~90 days forward; tens of $/day), H2 PM longshot-NO as MAKER via data-api tape on the untouched 2026-05..10 holdout.
  Holdout 2026-05-01..10-20 never priced -> reserve for pre-registered tests.

- **L40 Kalshi Liquidity Incentive Program on weather brackets (10-27, notes/kalshi_lip.md):** $20/bracket/period (~1.6 d) on all 48 daily temp series; 75% of temp brackets pay nobody (YES side < 1,000); 1,000 YES @1c (~$10) could claim up to ~$10/period vs fill cost ~$0.5-1.3/bracket-night. 10-day PAPER test 10-29..11-08 pre-registered; program ends 2027-01-01. **10-29 UPDATE: all KXHIGH/KXLOWT LIP programs ended 10-29 08:00Z (0 active, 0 upcoming); cohort has 0 orders; KILLED by its pre-registered rule; successor L40b = non-weather LIP paper (notes/kalshi_lip_b.md).**

- **L38 in-game trailing-longshot fade (10-27, notes/ingame_longshot.md, 8 trials): DEAD.** 3,051 dev snapshots NBA/NFL/NHL; L37-sealed 1.5c bias does not replicate (15-25c trailers +1.6c UNDER-priced); taker -0.2..-3.6c/contract; maker n.s. Weak: NHL 1-5c trailers 0/38. In-game Kalshi = efficient; live board kept as decision support/recorder only.

- **NBA live totals model vs Kalshi KXNBATOTAL (10-27, notes/nba_live_totals.md, 3 trials): DEAD.** Kalshi Brier .1196 < model .1240; rule -2.1%/336; close-Q4 -41.5%/46. Game pace carries ~no signal beyond pregame total/time/margin. Lead only: overs realised 2-6 pts below Kalshi mid in 5-55c bins (not prereg).

- **E5 ForecastEx weather consensus-reject: SEALED PASS-UNDERPOWERED 2026-10-28** (user "yes ForecastEx"; results/forecastex_wx_sealed.json): 219 bets 10 losses (4.6% vs b/e 10.2%), +15.05u, ROI +6.9% p .0004; T2 high-trade +5.5% p .0036; halves +4.3/+10.8. Caveats: last-trade (not quote) prices, thin (median 29/contract), <500 floor. WU settlement (independent of Kalshi NWS). NEXT: forward paper on live IBKR bid/ask (needs IBKR account).

- **L41/Q003 Kalshi Mentions maker NO (10-28, notes/q003_retail_maker.md, 4 trials):** IN1_d6 859 fills +7.08% p<.0002 (LEAD), MID_d6 +5.8%; d24 DEAD (2nd half negative). Adverse selection small (0.3-1.0c). DECAYING: halves +11.5%/+2.9% (cf. M3 death). Sealed ask: IN1_d6 on events >= 2026-06-25 (needs user yes). **SEALED FAIL 10-29 (lockbox q003_IN1_d6_sealed): IN1_d6 920/1,500 fills, ROI +1.56% [-1.86,+4.84] p .18 (bar .05); halves +3.30%/-0.01%; adverse selection 2.70c (YES filled .192 vs unfilled .131); MID_d6 +1.29% p .21. DEAD -- dev +7.08% decayed out; do not redo.**

- **NFL kicker over 3.5 "90%" system (social, 10-29, notes/nfl_kicker_system.md): DEAD.** 84.7% hit (n 354) vs 83.0% base; matched -0.7pp; needs ~-555 odds; ESPN BET lines open 4.5-9.5 and price 4+ at 89% (main-line over +0.6%/52).

## 5. DEAD (do not redo without a new mechanism)

| Idea | Result | Report |
|---|---|---|
| **L19 K-FAV** Kalshi fav side 88-97c, non-sports daily (scripts/kalshi_fav_maker.py, dataset kalshi_fav_maker) | DEV 2021-08..2025-06: F1 taker -0.32%/4,419 p .72; F2 maker (bid 1c under ask) -2.19%/2,829 p .999. Adverse selection: filled win 90.5% vs unfilled 99.3% (breakeven 92.5%). No sealed ask | notes/kalshi_fav_maker.md |
| NBA in-game lag (H1-H3) and NFL in-game (H1-H3) | Kalshi reprices within ~1 min, beats ESPN/nflfastR WP | STATE CLOSED list |
| **NBA big leads** (user 10-22: "teams up 20 win more than priced") | true they win a lot (first 20-pt lead Q2-Q3 .941, 20+ at half .968, 11 seasons) but Kalshi charges ~that; DEV (86 playoff games) B1 -8.9%/37 p .93, B2 15/15 but exact p .71 and 14/29 ask=$1, B3 -4.3%/23; favourites 90-99c realised .893 vs mid .939; ESPN WP overconfident 2-3.5 pts | notes/nba_big_lead.md; scripts/nba_big_lead.py |
| **NBA late-game comeback calibration** (user: "Pacers down 3 at 23%") | Kalshi calibrated in 7/7 bins (369 games); T1 -1.5%/311 p .55, T2 -5.4%/331. Pacers 23c was at down 8 = fair | notes/late_game_calibration.md |
| Public NBA models vs close (538 Elo/CARM/RAPTOR, ESPN) | all worse than the close (log loss +.008..+.019); 0/7 rules; stacking ties the market | notes/nba_public_models.md |
| NBA rebound unders sealed (R_REB) | -1.56%/1,214, p .72 | ledger, STATE |
| NBA props P1 rolling form / P2 empirical distribution | P1 -3.3%/130k; P2 +0.27%/60.8k p .26 | results.md |
| Parlays | legs' negative edge compounds (-9.3%/105k) | results.md |
| Kalshi vs Polymarket arbitrage (sports, elections, weather) | within 0.5-1c; weather 0/48 brackets under $1 after fees | venues.md |
| Polymarket US game winners vs Pinnacle | 0/116 +EV, within .72c | soft_venues.md |
| Sleeper pick'em vs Pinnacle | 0/1,047 legs past break-even (Sleeper margin ~12.4%) | soft_venues.md |
| Earnings beat markets (Polymarket) | calibrated (price .732 vs 74.3% beat, 971 mkts); beat-rate models disagree only through threshold/GAAP mismatches | earnings.md |
| Rumors/news (GDELT) -> Kalshi rumor markets | price moves BEFORE news (median 4 h); 4/4 rules lose | rumor_signals.md |
| Twin stocks / pairs (dual-class, ETF twins, dual-listed, S&P screen) | 47 trials 0 pass; dual-class +3.8% gross -> -3.5% net | pairs_twins.md |
| Classic pairs KO/PEP + 6 | +1.89%/yr p .052, ~0 after 2009 | results.md |
| Customer-supplier momentum + earnings spillover (A1, A2, B1-B3) | all fail net of costs | company_graph.md |
| Kalshi soccer 1X2, CPI, gas, hourly temp, lows (X2), daily rain (R1 sealed fail), day-of temp (N1) | see STATE CLOSED list | results.md |
| Econ consensus-reject 10-28 (claims, U3, payrolls, GDP vs GDPNow, core PCE; scripts/econ_reject.py) | DEV: T1 k=3 33 bets 0 losses +8.6% but market-price null p .08 (driven by 2021 revised-vintage claims); tails +2.7%/27 null p .48; T2 k=2 p .030 FAIL. Ladders don't quote stale tails -- family closed | econ_reject.md |
| 14 ETF rules (stocks_bt.py) | all failed | results.md |
| E1/E2 decided EARLIER on D-1 (11/14/18:00 local, lead-2 mixed forecasts, margin 3/5; scripts/wx_timing.py, dataset wx_timing, 12 trials, 10-27) | 0/6 taker pass, all deltas vs 22:00 negative (-2.1..-15.2u); NO 4-5c cheaper earlier but loss rate 7.6% vs 4.1%; 6 maker trials NOT SCORED (tapes stopped) | notes/wx_timing.md |
| NHL PDO/shooting luck + blind unders by opening total (scripts/nhl_luck.py, dataset nhl_luck, SBR 2007-08..2022-23 + NHL API shots) | 0/17 pass. Under at open 6.5 -4.3%/1,160 (L34 +5.8% no-vig lead does not replicate); luck bets lose ~vig; close prices ~90% of luck; totals drift TOWARD luck open->close | notes/nhl_luck.md |

---------------------------------------------------------------------------------------------------------------------
- **E1X-M media weekly (11-06, notes/e1x_media.md, scripts/e1x_media.py)**: YouTube KXYTVIEWSW maker-NO ytv_m1_maker-55fb9db5 dev FAIL (n 18, +14.5% [5.5,25.2], concentration 0.79, d_min_n) -> dead; capacity median $0/wk (only 3 of 10 weeks had any print through the bid, <= $69). Netflix (FlixPatrol 403, no free dailies) and charts (HDD projections prose-only, Kworb no PIT history, KXBBSINGLE n 8) DROPPED before any trial. Rungs close early on YES, so the locked-YES state is never tradable.

## 6. AGENTS: who did what, where the output is, how to reach them
- **2026-12-25 ~07:15Z launched (user: 'backtest and then canary and pilot')**: `forward_review_1225` -> notes/forward_review_2026-12-25.md;
  `combo_seller` -> notes/combo_seller.md; `perps_basis` -> notes/perps_basis.md; `new_series_nowcast` -> notes/new_series_nowcast.md.
  Codex (ask-codex, project fund): cover markets + combo RFQ economics; 12 untested ideas -> ~/.claude/codex-pilot/reports/.
  07:40Z follow-ups: `rain_cover` -> notes/rain_cover.md; `calendar_flow` -> notes/calendar_flow.md.
  RESULT forward_review_1225: no canary; F1 / Q014-D / ESP1 / L32 / early form KILL, Q004 / L37 / EV closed, F4 not canary-ready, DUL retired,
  2 loggers fixed. 07:45Z launched `gs1_fit` (state gas FIT) -> notes/state_gas.md.
  RESULT gs1_fit: GS1 DEAD at the FIT kill, GS1-NO not eligible.
  RESULT calendar_flow: CAL-A, CAL-C KILL; CAL-B1 weakened lead (user decides by 12-31). RESULT perps_basis: no lead.
  RESULT new_series_nowcast: RMAX dead, ILOCK-F forward paper live, 2 one-off bets (user decides).
  RESULT combo_seller: selling DEAD; BUYER credit-day lead (CREDIT-B, user only).
  RESULT combo_miss (lead, 12-26): one-leg-miss parlays DEAD for seller and buyer; launch-day mispricing 12-05/06 found after the fact; watcher extended to new parlay products -> notes/combo_miss.md.
  RESULT launch_maker (lead, 12-26): resting orders in new series' first 48 h DEAD on dev -> notes/launch_maker.md. New guard for reserved Kalshi windows: scripts/reserved.py (call it in every broad scan).
  RESULT rain_cover: DEAD, mispricing ended ~12-15. Lead follow-up: KXRFQ* products are hidden from all feeds -> cover_watch.py; COVER-T (temperature) not launched yet.
  RESULT cover_temp: forecaster frozen and checked, no prices so no edge shown; launch-day steps in cover_markets.md.
- **2026-12-18 ~07:30Z launched (user yes 12-17: score KFG1 sealed weeks 8-10)**: `kfg1_sealed` -> notes/kalshi_fg_markets.md
  section 6 (one-time unseal vs the written prereg; n >= 50 bar cannot be met by ~22 sealed bets).
  RESULT (merged 12-18): NOT DISTINGUISHABLE -- 24 bets / 20 games, 15 won vs 11.44 implied, ROI +26.7% (insufficient n for a CI),
  placebo p85, CLV +0.17c [-0.67,+1.27]; critic: no lookahead/drift; 344/344 markets quoted. Forward verdict path unchanged.
  Critic aside: forward logger covered 33/59 games wk 11-15 -> lead check: wk 12 = Kalshi DNS block (11-28..12-01), 12-06 early
  slate missing (laptop offline/asleep), wk 14 complete -> not code.
- **2026-12-15 ~03:30Z launched (user: 'keep trying')**: `kfg_port` (census of Kalshi team/game COUNT ladders with the KFG1
  structure + dev test of the top 1-2 with sealed windows kept) -> notes/kfg_port.md.
  RESULT (merged 12-15): no family deserves a sealed ask or forward paper. KSACK1 dead by its CLV rule (dev ROI +26.2% came from
  wide early books; CLV -1.56c); KCORN1 dead (Kalshi corners = model). Critic reproduced. FUND_BOOK 3d. Sealed sacks weeks 8-15
  untouched. Agent slips logged in kfg_port.md (one Kalshi curl outside the throttle at 06:10Z+, outside blackout).
- **2026-12-11 ~10:40Z launched (user away; portfolio relay)**: `nba_injury_lag` (queue #2: Kalshi NBA game-price reaction
  to official NBA injury-report status changes; GLAG method) -> notes/nba_injury_lag.md.
  RESULT (merged 12-11): DEAD by prereg kill, critic accepted (FUND_BOOK 3d NIL / Q011). Lesson: Q011 (10-30) had already
  killed this idea but was missing from FUND_BOOK 3d, so the do-not-redo check missed it; the agent tested a fresh window instead.
- **2026-12-05 10:05Z launched (cron tick)**: `goalie_lag` (Kalshi NHL price reaction to starting-goalie confirmations,
  logger data ~/.claude/quant-sports/data/nhl_goalie) -> notes/goalie_lag.md.
  RESULT (merged 12-05): DEAD by its pre-registered kill (FUND_BOOK 3d GLAG; critic accepted). Open bits: post-hoc spec
  sports/edgelab/specs/glag_s1_seen_taker_posthoc.yaml NOT registered (agent's edgelab register was denied by the classifier ->
  user's call, not done by the lead); totals prereg in ops_nhl_goalie.md (eligible 12-06) not run; logger's NHL-API starter source
  wrote 0 rows in 3 weeks (ops bug, DFO source fine).
- **2026-12-05 01:55Z launched (cron tick)**: `arb_cells` (same-instant Kalshi vs Novig / DK Predictions / Fanatics, 3-day bounded
  sampler) -> notes/arb_cells.md; `release_lag` (Kalshi series settling on published sources: post-release staleness census) ->
  notes/release_lag.md.
  RESULT release_lag (merged 12-05 ~02:30Z): one LEAD (PWLAG1 PortWatch weekly, FUND_BOOK 3b; decided by the 12-08 Tue
  publication: logger PID in results/release_lag/logger/pid stops 12-08 15:00Z, then scripts/rlag_logger_score.py 2026-12-08);
  macro prints / AAA / TSA / Netflix / lock-ins / YouTube DEAD; RCP blocked.
  INTERIM arb_cells (12-05 03:15Z): Novig 0 gaps (316 size-backed pairs, net median -4.0c, max -0.55c; KILL course); CDNA
  (Crypto.com/OG book, also behind some DK Predictions markets) 1 pre-registered gap (+3.7c x 100 ct, 2-3 min, live NHL prop; critic
  OPEN: needs sell-to-open + fee rounding checked by a human); Fanatics + DK Predictions BLOCKED (login / Akamai). 72 h sampler PID
  61863 ends 12-08 02:10Z -> results/arb_cells/final_report.json (score novig/cdna .prereg.episodes; bar >= 20 events over >= 3 d,
  kill < 5). One-shot cron set for 12-08 ~03:13Z.
  FINAL (scored 12-08 by lead): Novig 1 prereg episode -> KILL; CDNA 10 episodes / 4 days -> RARE ('not a strategy');
  71.8 h span, 2,495 cycles, 0 errors; FUND_BOOK 3d ARB-NOVIG / ARB-CDNA.
  PWLAG1 DECIDED 12-08 (lead): KILL. Logger ran to 15:08Z (413 polls since 12-07 12Z, median 0.5 min, max gap 44 min);
  layer edit 13:18:09Z seen 13:27:02Z (TCP_MISS); sweep 06:08Z -> lead -439 min; 0 asks <= .97 at 13:31Z. FUND_BOOK 3b PWLAG1 struck.
- **2026-12-04 20:15Z launched (user: 'you should be on a cron ... where are you stuck?')**: `e4_expand` (E4 loss audit: maker
  fill adverse selection 4.1%/98 vs paper 2.4%/165 + sub-.97 band losses; capacity: ForecastEx now NWS-settled as TAKER, same-instant
  Kalshi-vs-ForecastEx gaps, other Kalshi weather series) -> notes/e4_expand.md; `llm1` (prior art -> notes/ml_prior_art.md; build
  the pre-registered LLM1 forward paper logger/scorer, spend <= $2) -> notes/llm1.md. Both general-purpose, background, AGENT_PROTOCOL.
  Lead cron tick 3x/day (session-only, 7-day expiry, re-created by the tick): health + gmailx mail + inbox merge + next agent.
  RESULTS 12-04 ~20:40Z (merged): e4_expand -- (a) maker fills adversely selected (all 16 forward losers traded through q; proxy
  fill loss 6.2% [3.6,9.2] vs 0/351) but already priced into the sealed E1 number; live-only n.d. (4/98 vs 0/65, p .13); orig7
  forward maker ROI +3.1% [-0.5,+6.1]; (b) sub-.97 = 20% of picks, 75% of losses, loss rate 9.8% vs ~11% implied -> no band rule;
  sizing proposal (FUND_BOOK sec 7 #0); FXR1 lead registered; FX-Kalshi arb + other weather series DEAD. llm1 -- built, 48 tests,
  prior art notes/ml_prior_art.md; universe ~33 new events/day; $0.111/event list; deployed 12-04 20:42Z (install_llm1_agent.sh).
  Pre-existing: 2 failing tests in tests/test_bet.py (fail without llm1 too) -> fix later.

How to reach: the IDs below are background subagents of the session "automated trading system development" (peer id
f9a9b4). While THAT session is alive, `SendMessage(to="<agent id>")` resumes the agent with its full context. **After a
/clear or a new session, treat them as unreachable**: re-launch a general-purpose Agent with the brief below (each
report's header also restates its brief). Their outputs are durable files (code + notes in git; data gitignored).

| Agent (ID) | Brief | Key findings | Outputs |
|---|---|---|---|
| Earnings beat EV research (a8e77c7f039f5ec13) | earnings calendar; BE; which contracts are +EV | BE 10-22 AMC, est EPS ~$0.65; P(beat EPS) ~78% / rev ~65% (judgment); no Kalshi beat markets (only MENTION markets); Polymarket beat markets intl-only + calibrated; E2 sealed ask; straddles fair | notes/earnings.md; scripts/earnings_poly.py, earnings_moves.py, earnings_kalshi_scan.py; data/earnings/ |
| NBA late-game calibration (af10a2fe8963b5ac5) | P(win given down x with t left) vs Kalshi | model beats ESPN WP but adds 0 over Kalshi; Kalshi calibrated; T1/T2 lose -> DEAD | notes/late_game_calibration.md; scripts/nba_late_wp.py |
| Kalshi trade automation (a4bd1e4141e2b1688) | production-harden the executor | idempotent client_order_id, reconcile, demo env, caps, loss stops, KILL, preflight/status/kill/smoke; 30 tests | scripts/kalshi_exec.py, tests/test_kalshi_exec.py, notes/go_live.md, scripts/install_kalshi_paper_agent.sh |
| RotoBot X tracker (adcdb9063c5f2364d) | find RotoBot, X access, grade picks | @rotobot_ai, paid app, no public record; X has no free reads; tracker built (CLV grading) | notes/rotobot_tracker.md; scripts/rotobot_tracker.py; tests/test_rotobot_tracker.py |
| Twin-company pairs (a3088c103e49d74d3) | dual-class/ETF/dual-listed twins + screen | 47 trials 0 pass, net negative -> DEAD | notes/pairs_twins.md; scripts/pairs_twins.py |
| Public NBA models vs market (a010c1d7bfadaa9d2) | DARKO/EPM/538/ESPN/RotoBot vs close | only 538 + ESPN archived; all lose to close; suggests the OPENER test | notes/nba_public_models.md; scripts/nba_public_models.py; data/fte_nba/ |
| Venue expansion + Polymarket connection (a676a8ee8d7f0a373) | all US venues; port E1; Polymarket US API | Polymarket US = own book, automated orders allowed (Ed25519 key), weather rule dev -0.14%; no arb; ForecastEx different stations; Robinhood/Coinbase/Webull route to Kalshi | notes/venues.md; scripts/venues_weather.py, polymarket_us.py |
| Venue expansion 2 (10-28; ForecastEx sub-agent acdb9da8c46a1675e) | PMUS trading client; Kalshi-vs-PMUS map; ForecastEx feasibility | PMUS client built (read-only works; trading gated by --live + keys; 13 mocked tests); 6/24 weather cities overlap 48/48 brackets, PM depth >= Kalshi; ForecastEx 18/24 same airports, WU settlement, $0.01/contract fee, public daily price files since 2026-03 -> proxy backtest possible without account | notes/venue_expansion.md; scripts/venues/; tests/test_polymarket_us_client.py |
| Pick'em/exchanges vs Pinnacle (ac7c557ba06b23cd3) | soft-price idea at pick'em + P2P exchanges | Sleeper 0/1,047, PMUS 0/116; CA legality (pick'em grey, sweepstakes banned); PK1 pre-registered | notes/soft_venues.md; scripts/pickem.py, pmus_vs_pin.py, install_pickem_logger_agent.sh |
| Player-sim game models (a518265a341bceffc) | latest research; simple vs player sim; vs open and close | simple beats sim; both lose to close; simple leads the OPENER -> O1 | notes/player_sim.md; scripts/nba_player_sim.py |
| Rumor/social signals (a2edacd4c35612780) | do X/Reddit/news lead prices? | GDELT: price leads news; 4 rules lose; X test ~$13 optional | notes/rumor_signals.md; scripts/rumor_signals.py; data/rumor/ |
| Company relationship graph (a1d8d0577727268bd) | EDGAR graph; customer momentum; spillovers; graph momentum | 6 trials 0 pass; C1 near-miss decaying; graph = data product | notes/company_graph.md, company_graph_lit.md; scripts/company_graph.py; data/company_graph/ |
| Inference-vs-training thesis (a431ad01a84c61944) | user thesis: inference > training | demand strong, share flat; tickers classified; baskets fixed; tilt 1-3% | notes/inference_thesis.md; scripts/thesis_tracker.py, install_thesis_tracker_agent.sh |
| Thesis v2 HPC-for-agents (10-22; 3 web sub-agents: memory, energy, compute) | user thesis update: memory + inference compute + energy, de-emphasize networking/training | evidence + bear cases cited; 4 sleeves frozen; compute corr 0.95 / memory 0.84 to SMH, energy-gen 0.49 = only diversifier; top-2 = 35-48% of each sleeve's gain | notes/thesis_v2.md (public), notes/thesis_v2_private.md (gitignored); scripts/thesis_tracker.py rules-v2/history-v2 |
| Claude Code docs lookup (af0e08030d14425c0) | auto-accept cross-session messages | `crossSessionInbound: accept` (now set in ~/.claude/settings.json) | (memory reference_robinhood_mcp_and_cross_session) |
| Prior academic research sweep (a21559133abdc2479, 10-22) | Kalshi/PM/sports/equity literature 2015-26 | Kalshi longshot bias + maker advantage; weather mkt beats NBM; retail stock anomalies dead; leads L19-L23 | notes/prior_research_2026-10-22.md |
| Robinhood strategies (ad99111bd1ca1bb20, 10-22) | strategies for the user's real book | deleverage first (margin-call risk), tax-lot selection, wash-sale traps, index core; covered calls/CSPs no | notes/robinhood_strategies.md (public), robinhood_strategies_private.md (gitignored), scripts/rh_strategies_bt.py |
| Social/forum edge sweep (a9ae4292efc10313e, 10-22) | X/Reddit/HN/GitHub/Substack claims | online claims mostly unverified vendors; trade-level studies agree maker>taker, NO>YES, favs>longshots; L24-L27 | notes/social_edges_2026-10-22.md |
| Kalshi mention-NO backtest (add08d9ac940e74b9, 10-22) | L23 buy NO on mention markets | M3 (YES<=15c) passes dev at 24h + 6h; M1/M2 fail; sealed ask S4 | scripts/kalshi_mentions.py, notes/kalshi_mentions.md |
| Earlier research agents (10-21, pre-this-session) | prop-model research; situational variables | see report headers (re-launch brief at the bottom of each) | notes/research_prop_models.md, notes/research_situational_vars.md |

Work done directly by the lead (no agent): R_REB sealed scoring (scripts/nba_props_dist.py `sealed --confirm R_REB`, run
once, FAIL); DEN@OKC single-game models (scripts/nba_matchup.py, scripts/nba_fourfactors.py); go-live of E1/E2 on $50.

### Peer Claude sessions (reach with SendMessage(to="<name>"); messages auto-accept since 2026-10-22)
- **connect-robinhood-mcp** [3cc68f]: has the `robinhood-trading` MCP loaded. Route every Robinhood request there,
  read-only unless the user says otherwise. The agent can trade ONLY the (empty) agentic account; the main account and
  the Roth are read-only (even review_* is FORBIDDEN), so main-account changes are tickets the user enters in the app.
  Its output: sports/notes/robinhood_snapshot.md (sections 1-7; personal, GITIGNORED, never commit).
- automated trading system development [f9a9b4] = the quant-trader lead session (this work).
- Others on the machine (not quant): separate-voc-noise-metrics [cd2253], long-lived agent architecture [d21638],
  loop-harness-pi-check [a8eb37].

### Launchd loops (non-Claude, keep running)
L1 quant-kalshi-paper (hourly :03; paper + LIVE executor), L2 quant-live-signals (15 min), L3 quant-gap-logger (2 min).
Deployed copy: ~/.claude/quant-kalshi (launchd cannot read ~/Desktop). Redeploy after code edits:
`bash sports/scripts/install_kalshi_paper_agent.sh`. Emergency stop: `touch ~/.claude/quant-kalshi/KILL`.

## 7. Personal account context
THIS REPO IS PUBLIC. Balances, leverage, positions, account suffixes and the deleveraging plan live ONLY in the
gitignored files sports/notes/private_account.md and sports/notes/robinhood_snapshot.md. Read them locally; never copy
their numbers into tracked files.

## 8. Open asks to the user
(O1/E2/C1 scored 10-22, all FAIL); revoke + replace the pasted Kalshi key (it is a PROD key named kalshi-demo.pem); fund
Kalshi (~$5k later); Polymarket US keys -> sports/.env; X test yes/no; install F4/F5/F6 loggers; free disk (97% full);
confirm home state (CA vs CO) for venue legality.

- **L2 SIDES DEAD 10-29 (held-out 2025-26 vs ESPN close, notes/l2_team_rating_sides.md): T1 gap>=5c ML 789 bets ROI -13.87% [-23.80,-3.51]; model adds no info over close (logit coef .115 [-.213,+.442]); close Brier .1941 vs model .2048. Even oracle availability -11.8%. Losses = underdogs priced off rest/injury news. Do not bet team_rating side leans; l2_rating_logger.py = calibration only. (Not yet critic-reviewed.)**

- **NBA early-season bias (notes/nba_early_season_bias.md, dev 2021-22..2024-25, <=15 games): T1-T5 all FAIL (T1 form-vs-market ML 247 bets +3.14% [-11.2,+18.2] p .34; T5 form coef .164 [-.09,+.42]). LEAD: <=8-game window T1 137 bets +22.1% [+0.6,+44.5] p .022, T5 .322 [+.015,+.680] (sensitivity, carried by 2024-25) -> forward paper test 2026-27 weeks 1-3 (nba_early_form_logger.py).**

- **Q015 approval averages DEV FAIL 10-29 (notes/q015_approval_avg.md): T1 24h -17.4% [-28.6,-6.1]; T2 72h +6.2% [-5.1,+18.6] p .15; T3 daily -1.9%; T4 2h -50.3%; market Brier beats model (vol model too wide). Post-hoc lead: bracket holding last published value hit 58.3% vs mid 47.8% (n151) -> needs fresh prereg + forward. q015_logger.py built (not installed).**

- **Player x opponent/venue/revenge props DEAD 10-29 (notes/nba_player_opp_venue.md, dev 22-23..24-25 at OPEN): 0/5 pass; T1 pts opp decile 9,279 bets -5.3% [-7.2,-3.3]; T3 pooled -5.2%; T5 revenge overs 1,491 -6.7% [-11.2,-2.1]; T4 logit coef .020 [.001,.039] p .018 (bar .01). Reliability player-vs-opp r .017 [-.005,.039], venue r .024 -> ~0.36 pt persistent. Jokic vs NOP +3.25 pts over 22 games = within multiple-comparison noise.**

- **WCN NFL body-clock SEALED FAIL 10-29 (+12.2%/99, CI ~[-7,+31], p .105); NBA clock/calendar/arena 0/6 (notes/nba_clock_calendar_arena.md).**

- **Q013 RT/Metacritic + Q014 Truth Social FORWARD paper loggers LIVE 10-30 03:21Z (launchd com.jonathanwang.quant-q013/q014, 15 min; notes/q013_rt_scores.md, q014_truth_social.md). Q013 first picks ~10-30 08:00Z; Q014 calibrates until 11-06 then frozen. Report: scripts/q013_logger.py report | q014_logger.py report. Note: Truth Social count history backtestable via Roll Call (separate trial).**

- **Q017 ERCOT peak load (notes/q017_ercot_load.md): A edge rule DEV FAIL (-9.4%/128, -10.4%/143); B far-bracket NO (E1 pattern) 12/12 and 7/7 wins (+5.6%, +14.8%) = LEAD, too few bets. Market beats our day-ahead model by 10:00 CT. Forward logger scripts/q017_logger.py built, NOT yet in launchd (needs ~30-min ticks).**

- **Q011 NBA injury-report lag on Kalshi DEV FAIL 0/4 (notes/q011_nba_injury_lag.md): T1 game mkt 884 bets net CLV -1.61c [-1.76,-1.46]; real post-report drift +0.34c < half-spread .55c + fee ~1.75c; ~half the move happens BEFORE the PDF (reporters). Kills the taker 'sim repricer' speed edge. Untested lead: maker entry after report (adverse-selection risk, L19).**

- **Q012 Kalshi hourly crypto vs spot+vol model DEAD 10-30 (notes/q012_crypto_hourly.md): 4 trials underpowered, all CIs cross 0 (best T1 +3.7% [-2.0,+8.4] n113); Kalshi mid Brier beats model; mid overprices tails 1-2c but spread+fee eat it (far-fav at ask -0.82% [-1.64,-0.09], post hoc). L19 lesson at hourly horizon. No sealed ask.**

- **Q016 commodities (AAA gas vs RBOB, WTI/gold/natgas/Brent vs futures) DEAD 10-30 (notes/q016_commodities.md): 0/4, max 27 bets; far rungs have no YES bid -> favourite costs $1 (N2/N6 structure again); where two-sided, priced within ~1c of futures model; gas model Brier not better than Kalshi mid.**

- **NBA style matchups (shot zones / zone defense / passing) DEAD 10-30 (notes/nba_style_matchups.md): 0/4; matchup term SD ~0.25 pts; M1 totals -3.2%/993, M2 ATS -2.8%/1,034, M3 props -7.7%/6,571; zone-defense FG% stable only at rim/short; nba_sim --matchup no improvement (leave off). 2025-26 ESPN pbp FGA match only 61% -- check before using.**

- **10-30 (loop session): L36, injury/hot-streak and X2b all finished -- see DEAD lines below; no agents running.**
- **L36 CFB totals vs opener SEALED FAIL 10-30 (notes/l36_cfb_totals_sealed.md, prereg 39055da, result fb721e5): P1 ROI at real open price 399 bets +0.7% [-10.7,+11.5] p .455 (2025 ESPN BET -3.9%/251, 2026 DK +8.3%/148); P2 CLV +1.53 pts [+1.22,+1.86] p<.00025 holds out of sample; P3 wk1-4 -4.9%/134. Prereg said underpowered -> "no evidence", not "no edge"; the model leads the opener, the vig takes it. Only remaining angle: timestamped DK-opener paper logger (maker/near-no-vig at first number). BUG FOUND: sports/espn.py CFB scoreboard `limit=1000` returns only ~25 featured games/day (games_2024/2025 ~548 vs ~960); `limit=300` fixes; any CFB 2024+ analysis on old files is affected (agent wrote games_full_*/lines_full_*).**
- **NBA injury->teammate props + hot streaks DEAD 10-30 (notes/nba_injury_teammate_props.md; ledger 08:18:12Z canonical, 08:18:47Z rows are a duplicate): A 0/5 (A1 top-beneficiary pts OVER 1,438 bets -2.3% [-6.7,+2.3], hit +2.4pp vs no-vig but base pts over is -9.4%; A4 slope +.085 [-.006,+.179] p .035 > .00625). Open moves ~0.42 per sim pt [0.37,0.48] (EARLY .53, LATE .39), realized .63 -> residue ~.2 pt < hold. News timing by report: EARLY 27% / MID 23% / LATE 50%; 2023-24 open->current moves only for LATE (+.11/pt), so EARLY/MID news is in the open. B 0/3 (hot OVER -12.4%/6,064; slope -.156/SD WRONG sign = streaks slightly over-priced; fade-hot under -1.3%, still negative).**
- **X2b daily-lows window fix DEAD 10-30 (notes/x2_lows_window.md, prereg d54f8dd, result e98a981): diagnosis CONFIRMED the 18:00 cutoff caused 23/35 X2 losses (low at/after 19:00 LST, 20 of them the last reading of the day); fix cut them 23 -> 2, but X2b dev 116 bets -8.57% [-15.2,-2.0] p .995, loss 14.7% vs break-even 7.4%; remaining losses are 1-day-ahead model misses (9 at KAUS, 4-12F) -> 3F margin too small for lows. Sealed lows 2026-03+ NEVER loaded (still clean). QUIRK: Open-Meteo stamps a response with the request-day UTC offset, so data/wx_expand.parquet winter windows are shifted 1 h (23:00 prev -> 17:59 LST); same in sports/wx.py forecast_daily_max -- no leak for highs (window moves earlier), TODO request GMT + convert per date.**
- **10-30: Q009 finished (see DEAD line below). NBA early-form F1 ticks for 10-30 via nohup shell loop + caffeinate until 18:15 PT (log data/nba_early_form_ticks_2026-10-30.log).**
- **Q009 options VRP DEAD on dev 10-30 (notes/q009_options_vrp.md; prereg 2421dcf, amend A1 ae1e7f1, results 0d3bac1): DoltHub post-no-preference/options free SPY EOD chains w/ bid/ask 2020-01..2026-10 (M/W/F, 3 expiries, ~23 strikes; no QQQ). T1 16-delta put spread hold-to-expiry 240 trades +2.31% [-2.73,+8.20] p .127 (halves -1.32/+5.94); T2 iron condor -2.00% p .59. Bid/ask cost only ~3.4% of credit; SE 2.8%/trade -> detecting needs ~+8%; at +2.3% doubling would need ~60% of bankroll per position. Sealed 30% never opened. Possible next: L11 earnings straddles if DoltHub covers single names.**
- **L11 earnings straddles DEAD on dev 10-30 (notes/l11_earnings_straddle.md; prereg 3e081d1, A1 68b46dd, result 3e7f7b2): DoltHub single-name chains, 28 fixed names, 764 events 2020+ (311 scorable dev); yfinance x EDGAR 8-K 2.02 times, exit always before release. P1 ATM straddle T-5 -> last pre-release close: -3.95% [-5.34,-2.53] at bid/ask; mid-to-mid +1.19% [-0.22,+2.65] not distinguishable; P2 low-IV -2.82%. Spread ~3.4% of mid x2 eats it; median 53 DTE dilutes the run-up (literature uses nearest expiry -- untestable here). Median straddle $1,360 = 70-130% of bankroll. Only open angle: forward logger of WEEKLY ATM straddle quotes at 15:50. BUG: data/company_graph/earn_events.parquet EDGAR times shifted ~+4h (double tz convert, unverified across file).**
- **NBA defender-matchup graph (user idea 10-30) DEAD for betting (notes/nba_matchup_graph.md; commits f61346d..3af650d): stats.nba.com leagueseasonmatchups 2021-27 (per-game boxscorematchupsv3 throttled after 599 games). Pair interaction m_ij DEAD (season r .069 [-.001,.136], shrinks to 0); defender effect r .857 but mostly POSITION (C +6.4/100, G -3.7). Trials at OPEN dev 22-25: G1 over -2.4%/2,042, G2 under -4.1%/2,272 FAIL; G3 slope (actual-open) on graph shift +.118 [.048,.185] p .0008 = real but ~1-2pp hit vs ~7% hold; pass-through .22/pt, open prices ~.105. Sealed not spent. Possible use: small shrunk input to nba_sim projections. ALSO 10-30: nba_sim rates Jaylen Brown NEGATIVE for PHI (PHI weaker with --in Brown) -> impact prior for traded players looks broken; check before using sim on traded stars.**
- **NBA hype-vs-form (user thesis "underpriced/overhyped teams", 10-30) DEAD dev (notes/nba_hype_vs_form.md; prereg 7115ff0, results c577b91): preseason win totals sportsoddshistory 2019-27; games 4-20. H1 blended rating ML 325 bets -2.1% [-15.8,+11.7]; H2 slope (margin-line)~gap +.094 [-.005,+.193] p .032 (user's direction, carried by 23-24/24-25 like F1); H3 fade overhyped -19.2%/86; H4 fade popular teams -1.9%/334. Line weights hype .61/form .30 vs outcomes .49/.38 = small real tilt, < vig. Form-only variant +2.8%/325 n.d.; hype prior HURT. Sealed 2025-26 unspent. Also 10-30: 9 x $2 RH test bets (F1 3-2, L32 overs 2-1, judgment LAC 0-1), journal bets.jsonl; totals in private_account.md.**
- **10-30: scripts/user_calls.py = user's judgment-call tracker (call/grade/report; Kalshi ask at call vs last trade pre-tip = CLV). Data data/user_calls.jsonl (gitignored). First 4 calls 10-30 (backfilled at in-session prices): 3-1, CLV +0.8c. User declined-by-lead: Playwright into RH (full-control risk); use MCP read-only P&L + this log.**
- **10-31 nba_sim v2 (099f2b5, d3c01ca; notes/nba_sim.md): root cause of BOTH bugs = player impact (BPM-lite turnover/FGA penalties; Brown -3.18/48; Morant -2.0 so his absence HELPED POR). Mean margin NOT compressed (slope close~sim 1.01-1.09); 'favourite compression' = selection effect + undervalued star absences. v2 = BPM + 0.5 shrunk on/off + 0.2*(mpg-24); new-team minutes x0.77. Spread MAE vs close 2.30->1.97 (24-25), 2.74->2.39 (26-27, paired -0.35 [-0.59,-0.12]); still worse than close on Brier. --legacy reproduces v1; injury study pinned legacy. TODO: shrink box coefficients (turnover penalty on high-usage creators).**
- **10-31 nba_sim v2.1 DEFAULT (de89c3a rule, d7b049d code; notes/nba_sim.md): shrunk BPM (ridge lam 16 to pooled, TOV/FGA x0.9), A .25, KSHRINK 1000, HP 270d, recency 8x/30d (player stats), KROLE 50, early-season minutes shrunk to last-season mpg (KM 1). Arena effect FAILED validation (off). Spread MAE vs close 1.96->1.86 (24-25), 2.39->2.19 (26-27, paired -0.197 [-0.357,-0.052]); minutes MAE games 1-10 5.13->4.74 / 5.80->5.24; Brown -1.42 -> -0.10. Still worse than close. Remaining: bigs under / 32+ mpg over on minutes -> fix before prop ladders.**
- **NFL kicker x forecast-wind / run-pass matchup / player-stadium (user 10-31) DEAD dev <=2019 (notes/nfl_kicker_wx_matchups.md; prereg e5e3724, results 1f5ceee): B gate defence rush-minus-pass EPA split r .081 [-.003,.161] < .15 (levels persist, split is noise); C player x stadium r ~0; A1 UNDER at forecast wind >= 15 mph (IEM GFS MOS, issued >= 6 h pre-kick) 250 bets +5.1% [-6.8,+16.6] p .196 n.d. (close under-adjusts .19 pt/mph vs .22 already moved). Kicker model: avg 50-yd make 67.6% calm -> 56.6% at 20 mph. Lockbox 2020-25 unread.**
- **L32b de-biased opening totals PASSED DEV 11-01 (notes/l32b_debiased_totals.md; prereg 1cd5cf5, results+logger d07a171): model minus trailing-100-game mean(model-open); 967 bets 473 O/494 U, no-vig +8.1% [+1.9,+14.4] p .006, -110 +4.8% [-1.2,+11.1], CLV +2.39; SAME games/model/opener as T5 -> not independent evidence. L32's over tilt = model's normal level offset (+3.5/+1.4 dev) + Pinnacle first sighting ~1 pt below DK open, not a 2026-27 shift. Forward paper: scripts/l32b_logger.py (reads L32 state read-only).**
- **11-01 ops: scripts/week_runner.sh (nohup, until 11-08) ticks early-form F1 + L32b every 10 min 08:00-21:30 with caffeinate, writes data/tickets/<date>.md via scripts/daily_ticket.py. Missed BKN@IND F1 window 11-01 (Mac slept 12:26-13:40). Proposed to user: launchd deploy to ~/.claude/quant-sports + headless daily digest (awaiting yes).**
- **11-01 nba_sim v2.2 default (prereg 08fc20e, code d2898cf): role/starter minutes adjustments + cap 38 for player stats only (spread unchanged). Minutes MAE -0.066/-0.092, points MAE -0.007/-0.024 (CIs exclude 0). PREREG DEVIATION: parts passed only jointly, not individually as the rule said; lead accepted the joint test (tiny, clean out-of-sample gain); --v21 reverts. NEW FORWARD PAPER: Kalshi prop ladders (notes/kalshi_prop_ladders.md, scripts/kalshi_prop_logger.py): YES sim>=ask+.08 / NO sim<=bid-.08, vol>=100, proj>=20 min; judge at >=150 picks & >=20 games (ROI>0 p<.05 AND CLV>0). Dry run: flags mostly NO on star upper rungs (correlated). Runner: scripts/prop_runner.sh (nohup until 11-08).**
- **11-01 E1-pattern census search (notes/e1x_tsa.md, e1x_quake.md; latest 5145ad1): KXTSAW weekly TSA MAKER passed dev (89 fills +8.4% [+1.0,+20.7] p .008) and SEALED once (24 fills, 0 losses, +6.1% [+3.3,+11.8]) -- WEAK: one shutdown week = 3.50 of 6.40 dev units; critic "weakened, not broken"; amendment A1 loosened a settlement-audit gate pre-join. Taker version 0.0%. Capacity ~0.7 fills/wk. -> FORWARD PAPER via launchd quant-sports-tsa (scripts/e1x_tsa_logger.py; judge >= 60 fills; kill ROI <= 0 or 3 losses in first 30). Earthquake KXBIGGESTQUAKE DEAD (maker adverse selection: filled tail orders lost 25.7% vs 0% unfilled). Next candidate: KX30YMORTW mortgage-rate forward logger (10 events only).**
- **11-01 harness (85e822f, notes/HARNESS.md): launchd quant-sports-{early-form,l32b,props,ticket,q017,tsa,digest} from ~/.claude/quant-sports; digest 09:00/23:30 PT via claude -p sonnet (~$0.06/run) -> ~/.claude/quant-sports/digests/ + Mac notification. Session runners stopped. Stop all: scripts/qs_stop.sh. User to run: sudo pmset repeat wakeorpoweron MTWRFSU 07:55:00.**
- **11-02 EDGELAB (1ab8a1f; sports/edgelab, GOAL.md hash-locked by hub fund.yaml v2). Selftest: placebos 0/210 pass with trial-count bar (11/210 = 5.2% without, at no-vig); golden E1 sealed pass + L2 fail reproduce; 13/13 cheater cases refused. VERDICTS (retroactive, coarse families, 446 historical trials imported): ONLY E4 maker orig-7 at forward_paper (sealed 1,581 fills +2.87% [+1.85,+3.84]); E1/E2 taker DEAD under family bar (E1 dev p .0021 > .0011); E4-X1 needs_audit; TSA T2 DEAD (p + concentration); L32b REGISTERED (ESPN open has no timestamp -> PIT unverifiable; at quoted price +3.1% p .16); F1/props/Q017 need forward adapters. Post-hoc choices disclosed by builder: CLV = NO-ask prints only (chosen after seeing -0.69c), Sharpe>5 guard set after rough look. Open decisions for user: family granularity, retroactive application, sealed-once per trial vs dataset, forward-only entry, rule 6 vs E4 live.**
- **11-02 edgelab forward (7ed11c6): setkill (pre-set, only at forward_n 0, once), forward adapters (E4 from real kalshi_exec maker fills since 10-30T03Z; F1; props; TSA; Q017), ticket shows only >= forward_paper. Forward so far (copy, real registry untouched for E4/F1 so setkill stays possible): E4 orig-7 7 filled / 4 settled all won; E4-X1 (LIVE, edgelab DEAD) 15 filled / 12 settled all won; F1 12 bets +19.5% (CLV ~0, half missing). Q017 adapter mis-specified (start 00:00 CT) + logger missed 11-02 windows (Mac asleep 04-08 PT) -> needs new trial. Proposed E4 kill: >5 losses in first 50 (false-kill .42-.76%) + CLV<0 p<.05 after 100; lenient at .96-.98 fill prices. AWAITING USER: kill rule choice, X1 pause, 5 GOAL.md decisions.**

- **11-05 ACT LIST (notes/ACT_LIST.md) + forward sweep of leads (read-only subagent, deployed logs):** L39 monthly NO 22-0 maker +3.9% (15 fills; kalshi_wx_monthly_picks.jsonl); TSA maker 8 paper orders 0 fills; Q008 0 qualifying (kill); FX1 at ask n16 -6.1%, FX live 8 orders 0 fills; Q004 NHL 14-25 -27.0%, NBA 10-15 -24.6%; L34 NHL 32-43-1 (ML -24.8%, totals +6.0% post hoc); L33 NFL 2-1; L40b interim kill both fill models; W99 no logger; live weather 102: <.90 fills 3-1 -$2.00, >=.90 97-1 +$0.90; DUL rule div & wk>=10 under, dev 623 +9.81% p .0098 but registry marks dead (lines 49-50); NFL wk10 = 11-12..16. Open: 3 FX LAS/LAX orders unreconciled, IB gateway down from 11-04 23:48 PT.

- **11-05 NBA lineup-aware in-game WP (user idea) DEAD at no-money gates (scripts/nba_ingame_lineup.py; prereg 769916b, results 423d393; results/nba_ingame_lineup/):** 6,602 ESPN pbp games, lineups tracked 99.97%. Gate A (pre-Kalshi holdout 2,462 games): player terms log loss -0.00035 [-0.00080,+0.00011] n.d.; team effects worse +0.0124. Gate B (Kalshi dev 676 games, 81k candles): Kalshi LL .5524 < model .5595; model-minus-Kalshi coef +0.116 [-0.179,+0.434] -> no money trial registered. Availability is in the pregame price; mid-game lineup swings too small/short.

- **11-05 NHL/soccer in-game (Poisson/Skellam vs Kalshi) -- soccer DEAD dev, NHL too thin (5528c1f, f5c73d3; scripts/kalshi_ingame_lowscore.py, results/kalshi_ingame_lowscore_brier.json):** 15 soccer leagues, 2,004 matches, 680k snapshots. edgelab soc_ig_t1_taker-0cabb6e8 fail n1321 ROI -2.01% [-6.51,+2.19]; soc_ig_t2_draw_late-6ea76958 fail n721 -3.73% [-8.71,+0.97]. Kalshi Brier better in every minutes-left bucket and volume tercile. NHL only 83 non-sealed games: model edges Kalshi in last 15 min (empty-net) on 58-75 playoff games = weak lead; forward logger scripts/nhl_ingame_logger.py (not deployed; register trial before first forward eval).

- **11-05 Live Pinnacle vs Kalshi in-game lag -- UNTESTABLE with guest API (e6f456f; scripts/live_lag_logger.py; trial xv_live_lag_t03-e07c01f4 registered, no vault entry):** Pinnacle guest live odds are Cloudflare-cached (max-age ~905 s; median 440 s old at read). First sample 03:48-04:50Z, 3 games: 36 fresh views, |Pinnacle fair - Kalshi mid| median 0.94c, max 3.98c, 0 signals >= 3c; Kalshi within 1.5c of Pinnacle moves 81%. Naive (stale) reads show 293/1,812 fake ">=3c edges" -- the lag is OURS. Real test needs a logged-in Pinnacle push feed (user decision). Vault entry text in the agent report (dev null, sealed 2026-11-07..12-31, forward 2027+).

- **11-05 CBB in-game WP vs Kalshi DEAD dev (1658c1e; scripts/cbb_ingame.py):** KXNCAAMBGAME 4,777 games matched, 589k snapshots; probit fit on 2023-25 ESPN (beats ESPN WP .1181 vs .1193). edgelab: cbb_ig_t1_taker n2000 -1.40% [-5.47,+2.52]; t2_lowvol n611 -4.14% [-11.23,+4.38]; t3_maker n2020 +0.34% [-3.88,+4.77] -- all dead. Kalshi Brier <= model every minutes bucket; low-volume games = tie (lopsided games). Model logit adds 0.40 [0.29,0.51] beside Kalshi but gaps < spread+fee (descriptive lead only).
- **11-05 in-game sweep summary (4 agents, user idea "pregame odds + time + score + players"):** CBB, soccer, NBA-lineup dead; NHL empty-net = weak lead (forward logger, not deployed); live Pinnacle lag needs logged-in feed. Lesson: Kalshi in-game prices are sharp even in thin markets; the model's information is real but smaller than spread+fee.

- **11-06 Polymarket overreaction fade (user: "things swing wildly for things that don't affect the game/election") DEAD (fb2daf6; scripts/pm_jumps.py, notes/overreaction_fade.md):** 5,777 resolved markets, 14,004 jumps >=5c/15m. Chart reverts 1.7-3.4c (= bid/ask bounce); fade at next real ask to resolution W15 -0.8% [-6.9,+6.0] n4,395; "immaterial" thin jumps -1.3%..-13.9%; fading "material" jumps -35.9%. Trial ovr_t1_down_maker-492cf435 dev +26.5% -> needs_audit -> SELECTION ARTEFACT (market list filtered on lifetime volume, known only after resolution; excluded markets -10.0%) -> retired, sealed never opened. LESSON: never select markets by post-hoc volume. Bug flagged: pm_maker_no.py trades pagination truncates at 1,000 without `condition`+`cursor`.

- **11-06 Polymarket EV by time-to-resolution (user idea) -- pattern REAL at mid, NOT capturable (cbfa15f; scripts/pm_timing.py, notes/pm_timing.md):** 19,955 markets dev. Favourite return at mid: 30d +5.0% [+2.6,+7.3], 7d +4.9%, 1d +3.0%, 1h +1.7% [+0.6,+2.8] (per-trade bias ~3x larger far out; per-day the reverse). Driven by culture/tech + sports futures; politics flat. Kalshi: no time pattern, ~0 after fees. Trials pm_t1_fav7d_maker-7db3611f fail -2.49% [-4.77,-0.29] n1357; pm_t2_fav30d_maker-b127fc20 fail +0.08% [-4.05,+4.88] -> dead. Adverse selection: unfilled favourites ALL won; the +3.3% mid edge lives entirely in bids that never fill. Bug caught: unpriced 0.50 default markets faked a 35-50c mispricing. Taker-at-ask untestable (no historical asks); international Polymarket not US-accessible -> no logger built.

- **11-06 Cross-venue in-game Polymarket(intl) vs Kalshi DEAD at the pre-registered gate (notes/xvenue_ingame.md; scripts/xvenue_ingame.py + mirror_{minute,ticks}.py):** 12,176 games matched (dev 7,325); 1-min aligned moves contemporaneous (corr .69-.92); trade level Kalshi first by ~5-10 s (Poly on-chain stamps caveat). Buy-Kalshi-toward-Poly CLV_5min -2.6c [-3.1,-2.1] (X=3c, 2,578 sig) -> no trial registered. BUG caught: Poly prices-history points at :07 vs Kalshi :00 faked a 1-min Kalshi lead. LEAD (too-good, untradable intl book): buy Poly toward Kalshi +0.9..+4.1c at mid+0.5c+fee -> test on Polymarket US quotes (ask/bid history from 2026-05) with a new prereg + websocket logger.

- **11-06 Slow data ladders: PortWatch weekly chokepoints (KXHORMUZ/PANAMA/SUEZ/BABELMANDEB WEEKLY) + EIA crude DEAD at the pre-registered audit gate (notes/data_ladders_far.md; scripts/dl_portwatch.py, portwatch_fetch.py, data_ladders_fetch.py):** trial pw_t1_maker-49f5009f (family kalshi_data_ladders, now 32 trials, bar 1.56e-03) registered, then retired unscored: the current PortWatch layer matches Kalshi first-print settlements on only 49/63 events (gate 90%); Hormuz revisions up to 2x (MAY03 settled <=40, now 86) -> no point-in-time history. PortWatch publishes weekly (Tue ~14:13Z), so no in-week observation exists. EIA KXEIACRUDEW 10 events, mostly <100 contracts -> no trial. LEAD only: Tuesday vintage logger for first-print history. Fetch tip: the ArcGIS layer 429s unless queries carry cacheHint=true.

- **11-06 Polymarket US lag vs Kalshi at REAL ASK DEAD dev (c1c7232; scripts/pmus_lag.py, notes/pmus_lag.md):** 3,995 matched games; dev 700 (88% MLB). Kalshi jumps avg 5.0c; PM US ask moves +0.90c by 3-10 s and no further to 120 s, already 0.5c above Kalshi -> no stale price to buy. pmus_lag_t1 -3.60% [-8.80,+1.62] n2341; t2 +1.01% [-15.7,+21.0] n481; both dead, sealed not pulled. The international-mid "lead" was a no-real-ask artefact. Live logger PID 83500 11-07 00:05-02:05Z (descriptive; PM US REST cached 30 s; WebSocket needs a PM US API key).

- **11-06 Physical-ladder census beyond weather + SX1 SpaceX / SP1 SPR DEAD dev (notes/phys_ladders.md; prereg 72369aa; scripts/phys_census.py, phys_ladders.py):** 15,900 series scanned; only KXSPACEXCOUNT (22.9M contracts, 14 monthly events), KXTORNADO (40 ev, thin now), KXHURCAT (95 storms), KXSPRLVL (20 wk) have n. sx1_spacex_maker-099dcc58 dev n11 +1.58% [+1.11,+2.27] 0 losses -> fail 5c conc + 5d n<30; sp1_spr_maker-f6ebe4f5 dev n3 (2026 drain makes dmax 9.9) -> fail. Sealed unopened. Lesson: mechanical caps are real but already priced at ~1c; capacity a few $/month. Leads: KXTORNADO (SPC daily reports), ISO hub power weekly (new 10-23, forward only).

- **11-07 wave 3:** ForecastEx phantom-risk bug FIXED + deployed (b6adf10): 3 orders lost in an 11-05 gateway outage counted $42.30 open risk -> bet.py B+C 2.93u blocked all 110 FX picks 11-05/06; now expired_not_found, executor open risk $0, B+C 2.09u. FX climate FC1 (global temp nowcast) n2 / FC2 (CO2) n0 dead -- decided strikes stop trading; FX files have no bid/ask. Physical census (phys_ladders.md): SX1 SpaceX count n11 0 losses +1.6% and SP1 SPR n3 dead on min-n/concentration, capacity few $/month; parked leads KXTORNADO (SPC reports), weekly ISO hub prices (forward). NHL late-game forward test LIVE: nhl_ig_t1_late_taker-2036878f (forward from 11-08, threshold .03, kill CLV/ROI after 100), launchd com.jonathanwang.quant-sports-nhl-ingame (b06991a); dev taker was -15%/28 -> weak lead, stale-feed flags are the main risk.

- **11-09 wave 4:** False LEAD_KILL 11-08 (two-sided fill check tripped on price improvement .42 vs .45; 8f3586c, cleared). Tornado TC1 dead at data gate (SPC archive matches Kalshi first print 17/26, revisions up to +55). Power week PW1 forward logger built, NOT installed (rungs ~zero volume). Lock-in (81c6c95, NBA only): T1 taker dead (ask already $1.00 on 3,562/3,575 rows, n 2); T2 99c maker on locked rungs/post-horn moneylines dev n245 +0.99% 0 losses -> needs_audit, sealed NOT opened; queue depth is the deciding unknown (fills 246 @5k queue -> 65 @20k -> 0 @100k; N=5,000 frozen after seeing 98 games' prices). Next = log live 99c depth at the horn ~2 wks, then NEW trial with N from that. Use ESPN final status, not last play (3/78 sampled games had a bad "final"). In-game live so far: NHL 1-2 -$1.39; NFLF 1-7 -$2.80 (one loss from stop).

- **11-10 INCIDENT NFLF runaway exit (see STATE.md top):** exit loop re-sent IOC sells (new coid each tick) after find_order missed the fill; 14x17 + ~12x8 sells opened MIN NO 325 / BUF NO 60 (~$289 exposure). NFLF disabled; user: hold, do not sell. Lesson: every sell must be capped by the exchange position and never retried blind.

- **11-10 wave 5 (protocol notes/AGENT_PROTOCOL.md, inbox notes/findings_inbox.jsonl):** E5 ForecastEx audit (notes/e5_forecastex_audit.md, results/e5_forecastex_audit/) + critic ACCEPT-WITH-CHANGES: forecast right (12 losses/693 = 1.7%) but no executable channel shown profitable. Ask on 6.9% of picks, n36 -8.5% [-25.1,+6.1]; maker proxy (day low < bid) n53 -15.1% [-30.9,+2.3] (lenient low<=bid n70 -9.5% [-22.4,+3.4]); adverse selection: 6/6 losing station-days filled, 0/200 unfilled days lost (p 7.4e-6 station-level; strike-level Fisher 1.5e-14 overstated). Underpowered (6 events). Q008 KILLED by rule (0 qualifying/56). Live: 1 fill +$5.40; 4 resting orders $59.04 open risk. Proposal: stop E5 live (user yes pending). Side: bet.py loss stop blocks FX picks on other strategies' open risk; 26 orders from 10-29 lack fill rows. Lesson: a resting maker bid on an event-day market fills exactly when the event goes against it.
- **11-10 wave 5: NFLF incident ROOT CAUSE (notes/incident_find_order_miss.md, results/incident_find_order_miss/, scripts/diag_find_order.py):** Kalshi order-list read-after-write lag ~1-2 s. Exit IOC POST response already had `fill_count` (no `_fp`; kx.fills_from_order reads only `fill_count_fp`) but was discarded; immediate list lookup missed the new order -> "unfilled" -> new coid next tick. 27/27 live entry POSTs miss on the immediate lookup (all found later, 1-2 s where timed; exit-side lag inferred, responses were discarded). Critic: DEPLOY (no over-sell path; test_bet 2 failures pre-existing). Reconciles exactly: BUF 3-21x3=-60, MIN 25-14x8-14x17=-325; 7 other exit ids rejected at placement. Ruled out: status filter, pagination, IOC partial-cancel. Exposure: kalshi_exec reads response (safe); lead/ingame entries mark "unknown" and re-check same id (no runaway); needle bot only if positions lag > 60 s (unverified). Fix (worktree, critic pending, NOT deployed): order_guard fill = max(position delta, response fill_count); tests/test_find_order_lag.py. Lesson: never read your own write back from a list endpoint -- trust the POST response, and treat "not found" as "unknown", never "unfilled".
- **11-10 wave 5: E4 live audit HOLDS, underpowered (notes/e4_live_audit.md, results/e4_live_audit/):** STATE's "111 settled 109-2 +$1.42" pools E1/E2 taker pre-10-29. E4 maker only: 39 fills 38-1, +$1.84/$107, ROI +1.72% [-4.33,+6.11] (date-cluster bootstrap, 9 dates) -- sealed +2.22% inside, 0 inside; ~530-930 fills to separate. edgelab evaluate forward (run 11-10): e4_maker_e1 orig7 n18/100 +1.01% [-10.36,+7.07]. Adverse selection: fill 55%, only loss filled, 32/32 unfilled won; live fill 56.8% vs dev model 67.6% (queue at-price 8/14); haircut dev maker still > taker +7.4u [+2.2,+12.4]. Floor .90 trial e4f_floor90_e1 registered (family 46): dropped dev picks +11.9u [-4.4,+27.7] -> no rule. Capacity: binding cap = 6 ct/order; through-price depth 2x on 32/39, 4x on 29/39; live book 2x -> +$3.12, 4x -> +$4.96 vs +$1.84 (also needs $80 open cap raised) = USER sizing decision. Ops: 111/111 settlements reconcile; bets.jsonl has no KXHIGH rows; 6 E4 orders cancelled externally 11-04 03:05Z/07:18Z (likely needle-bot cancel-all; all 6 won).
- **11-10 wave 5: SCORECARDS (scripts/scorecards.py -> notes/SCORECARDS.md; agent notes notes/scorecards_agent.md, results/scorecards/):** 13 cards, kill rules quoted with file:line. FIRED: L34 (paper) CLV -0.0005 [-0.0044,+0.0033] n110 -> killed. Near-kill: F1 CLV vs ask -0.0068 [-0.0120,-0.0016] n29 (vs mid n.s.; rule ambiguous); Q004 NHL -27.6% [-49.4,-5.0] n76. Alive: L39 paper 22-0 (maker 15/22 +4.0%), L32b 16-10 CLV +0.75 [-0.13,+1.63], L33 n15. Too early: DUL (from 11-12), TSA (8 resting, 0 fills), NHL live 2-3 -$2.04. Lock-in 99c depth: 116 locks/7 games, horn queue median 201,371 (min 109,590) vs frozen N 5,000; over rungs median 24,866. REPLICATED (replicator_nflf, results/replicator_nflf/, all numbers match; 11-08 70 sells vs 8 intended exits, 11-09 49 vs 3; journal attempt counter also undercounts MIN 28 vs 21, WAS 21 vs 19): NFLF runaway also fired 11-08 (NYJ bought 9 sold 36; PHI bought 4 sold 75.58); strategy-only 4-7 -$0.23; incident +$63.47 incl. unsettled BUFMIN. Note: macOS case-insensitive FS -- notes/scorecards.md == SCORECARDS.md.
- **11-10 wave 5: LEARNING LOOP (notes/learning_loop.md, notes/lessons.jsonl 29 lessons, scripts/post_trade_review.py -> notes/post_trade_review_2026-11-10.md; ~/agent-harness/lib/traps.py +7 checks, tests 15/15):** 14-day review from exchange fills independently found the 11-08 NFLF runaway on 7 tickers (DAL IND DEN WAS NYG PHI NYJ; up to 20 cids per exit; unintended NO PHI -71.58, NYJ -27, WAS -22); exchange rebuild +$31.18 on those tickers vs journal -$2.80 (luck: PHI short +$35.68); rebuild agrees with journal within 5c on 87/94 settled tickers, the 7 misses = 11-08 NFLF. 0 fills worse than limit; 0 orders without terminal state; 16 tickers with orders no journal records (needle, KXNFLNEXTTEAM 12 filled, 2 NHL 10-27, KXMAYORLA). E4 live beat paper twin +$0.0056/ct [0.0042,0.0069] n82. Gaps (proposals): needle bot / bet.py / manual_bets.py post without order_guard; no longshot-size/stale-model pre-trade check; lead_exec kills on >10c price improvement. Lead checks 11-10: needle bot PID 45461 NOT running (open item b moot); order_guard.jsonl absent because no order since deploy (guard 04:11:48Z, last order 04:03Z) -- verify it appears after the next weather run. Nightly review launchd = proposal P1 (must write outside ~/Desktop, TCC).
- **11-10 wave 5: DAILY RAIN RD1/RD2 DEAD dev (notes/raind_daily_rain.md, scripts/raind_daily_rain.py, edgelab specs rd1_rain_dry_taker / rd2_rain_dry_maker; precip family now 10, bar p<.005):** KXRAIND* per-city premise wrong (0 settled except NYC 3, ORL 1) -> tested legacy KXRAINNYC (2021-26) + KXRAINSEA, GFS MOS 18Z (IEM), 22:00 local, max 6h PoP <= 5%, trace = YES; R1 window 2026-07-15..10-18 dropped from data. RD1 taker n140 +0.07% [-4.53,+4.28] p .48, CLV -0.69c; RD2 maker n69 (< min 100 kill) -4.42% [-13.15,+3.53]; adverse selection 9/9 losses filled vs 0/70 unfilled (p .0014). Sealed (201 mkts) not scored, not worth asking. LESSON (2nd market after E5): resting maker NO on event-day weather fills only when the event is coming; E4 survives because its brackets are far from reachable (dev losers all traded through).
- **11-11 GTA / video-game release slump (user idea) DEAD dev (notes/game_release_slump.md, scripts/game_release_slump.py, results/game_release_slump/score.txt; edgelab family game_release: gr7_release_unders, gr14_release_unders):** 14 pre-registered launch clusters 2008-22 (>= $500M first 7 days: GTA IV/V, RDR2, 10 CoD, Destiny, Fallout 4); unders at closing total NFL/NBA/NHL/CFB, clustered by release. Days 0-6 n1,766 ROI -4.97% [-8.63,-0.95] p .994; days 0-13 n3,560 -3.43% [-6.24,-0.69]; vs matched control weeks scoring +0.020 SD [-0.032,+0.077] (wrong sign, n.s.); Rockstar-only -10.1%/268 (3 events, descriptive). Rules out league-wide slumps > ~0.6 NBA / 0.4 NFL pts. Not tested: props (2022+ = sealed era), box-score pace. GTA VI due 2026-11-19; no paper test recommended. User also asked about "clutch": already dead 10-25 (notes/nba_comebacks_matchups.md: comebacks = deficit x time x spread, 0/69 trait cells).

### forward_review_1119 (merged 2026-11-19, notes/forward_review_2026-11-19.md, results/forward_review_1119/)
- No trial promote-eligible. LX1 will hit its kill (1 distinct violation vs 5 needed in 7 d); confirm + retire after the scan self-stops 11-20 08:00Z.
- E4 orig7 live: 32 fills, 1 loss (b/e 1.73), CONTINUE. X1: 0 settled. DUL/TSA/NHL-late CONTINUE (NHL-late ROI -15% [-46,+15] n19).
- K1: CLV vs Pinnacle close +0.78 pts [+0.04,+1.17] n20, BUT vs Kalshi's own close -0.4c [-3.0,+1.7], and -3.3c [-5.8,-1.2]
  after ask+fee (post-hoc descriptive; same for K-CFB, NHL-om-A). Openers do not beat Kalshi's own close after cost so far.
- Q014-D heading for its kill (ROI -18.7% [-24.0,-13.2] n12 events; counts match settlement 13/13 -> model error).
- Q013 was BROKEN 11-03..11-19 (fixed 03:38Z); backfill of 170 skipped rows = user call. qs_job.sh syntax error ~01:30-03:58Z
  11-19 (deployed == repo now, bash -n OK); runs in that window may be missing.
- edgelab cannot score most forward trials: vault.yaml forward windows needed (user step).

### altdata_kpi (merged 2026-11-19, notes/altdata_kpi.md) -- DEAD
- Carbon Arc family (168 series: foot traffic, card spend, TikTok Shop, app downloads...) settles on a PAID panel subscribers see
  daily. Free proxy (last settled month) CA1 dev: ROI +2.05% [-10.5,+13.2] n74/28 events, not distinguishable -> retired
  (ca1_carbonarc_persist_taker-13c39cc2). KXJBLU / Fiscal.ai KPIs (283 series): ~1 event/quarter -> watch only. KXSPRLVLDATE dead.
- Open: app-download series vs Google Trends YoY (untested, weak power); Carbon Arc free signup = user call.

### trading_ways_survey (merged 2026-11-19, notes/trading_ways_survey.md, results/trading_ways_survey/)
- No strategy plausibly doubles $1-2k in a month with +EV. Base rate of hitting 2x before 0.5x within 1 month, all-in from
  each month start: MSTR 2.6% [1.2,5.0], COIN 1.5%, SOXL 1.0% [0.1,3.6], SPY/QQQ/TQQQ/BTC/ETH 0 (dbl_baserates.json).
- FC1 crypto funding carry (Hyperliquid proxy) DEAD: holdout excess vs T-bill 90% CI [-0.018,+0.198]%/mo; T2 variant -0.89%/yr.
- Ranked positives (small, one-off): (1) CFTC venue sign-up promos hedged on Kalshi [UNVERIFIED terms; user identity step],
  (2) RSA scaling after first credits ~12-07..12-11, (3) odd-lot tender watcher on EDGAR SC TO-I (buildable), (4) RH IPO Access.
- Dead: merger arb, SPAC arb at this size, short vol, 0DTE, earnings straddles, PEAD, overnight drift, index adds.

### cs2_model (merged 2026-11-19, notes/cs2_model.md, results/cs2_model/) -- DEAD
- CS2E Elo vs Kalshi KXCS2GAME T-60 taker: dev n1815 ROI -15.6% [-20.6,-10.8] (date-clustered); placebo random ratings -13.6%;
  Elo log loss .6663 vs Kalshi mid .5963 -> Kalshi esports is well priced; asks sum to median 1.02. Retired cs2e_elo_vs_kalshi_t60-836708b5.
- Post-hoc lead (not a trial): favourites at mid .65-.80 bought at ask +4.0% [+0.8,+7.1] n1034, but band picked after seeing
  calibration and .50-.65 is -6.5% [-9.9,-3.0]. Needs fresh pre-reg (sealed window Oct 19 -> untouched).

### pm_full_census (merged 2026-11-19, notes/pm_full_census.md, results/pm_full_census/) -- T1 DEAD
- Census: 18,949 active global events ($202M vol/wk), 74,548 open PM US markets. Most volume is in categories already tested dead
  (sports games, elections, culture, fed/macro). Untested: PM crypto ladders, equities/IPO, AI-leaderboard (LMArena), intl weather (global only).
- PM US fee is 0.095 C p(1-p) on every market (was .0695 in our docs) -> PM US costs ~37% more than modelled.
- T1 XV-US (buy PM US when ask+fee >= 3c through global PM, non-game markets) dev +1.73% [-12.59,+15.93] n470/96 events;
  stale-price placebo +11.1% did as well -> dead. Trap: untraded global markets print ~0.5 in CLOB history (fake 30c edges).

### kalshi_fg_markets (merged 2026-11-19, notes/kalshi_fg_markets.md, results/kalshi_fg_markets/) -- LEAD (forward paper)
- Only KXNFLFG (team 1+/2+/3+/4+ FGs) has history: 161 events since 09-10. Others empty or one-off.
- KFG1 (logit P(FG>=k) on sportsbook implied team points, indoor; buy best side at T-60 ask if edge-fee >= .04):
  dev wk1-7 n56 ROI +23.0%, game-clustered [-0.7,+47.3] p .028 (date-clustered [+8.8,+41.1], ~20 clusters, too narrow);
  placebo mean +5.0%, real at 99.5th pct -> part is base-rate shape (3+ priced .218 vs .269 hit; 1+ mid low by spread).
  Not past bar (2.27e-3). Sealed wk8-10 unopened (too few bets to matter). Next: forward paper log from wk11 (kfg1_points_model_t60-751dc009).

### ufc_tsa (merged 2026-11-20, notes/ufc_tsa.md, results/ufc_tsa/) -- both DEAD
- U1 UFC method of victory (de-vigged winner x UFCStats finish model): dev n205 +4.38% [-7.50,+15.91]; base-rate placebo +4.05%;
  diff +0.33 [-8.68,+9.87]; Brier model - mid +0.00175 -> no fighter info beyond price. Retired ufc_mov_m1_t60-844fbeb5.
- KXTSAD daily TSA: far rungs one-sided (ask-only .15 avg, settled YES 1.6%) but the cheap side is unquoted -> no taker trade;
  41 events, ~14 maker fills in 28 dev days -> unpowered; sibling tsa_t2_maker already dead. Not pursued.

### derived_ladders (merged 2026-11-20, notes/derived_ladders.md, results/derived_ladders/) -- DEAD
- 698 Kalshi secondary sports series censused; 41 quoted. T-60 spreads mostly .01-.03. Only ~2 months of pre-game quotes
  exist (historical cutoff 2026-09-19). 339 shape cells examined: 32 CI-excl-0 vs ~17 by chance; excess = wide-spread series
  + whole-ladder level drift over weeks, not shape. Soccer correct score calibrated (.055 vs .052).
- NFLUP (YES on 2+ rungs of pass TDs / player TDs, ask .05-.30): dev n480 ROI -19.3% [-41.4,+5.0]; 1+ control -17.1% -> KILL,
  retired nflup_upper_rungs_t60-4e8e6ef1. Implication: KFG1's +5% placebo is likely window drift too; its forward paper decides.
- CS2F sealed (11-20, scored once by lead with the scorer unchanged since prereg commit e67ceac): favourites mid .65-.80 at ask
  n361 ROI -8.68% [-14.07,-3.35] -> KILL, retired cs2f_fav_65_80_t60-2e024a72. The dev +4.0% band was post-hoc noise.

### climate_nowcast (merged 2026-11-20, notes/climate_nowcast.md) -- CN1 DEAD
- Only KXHMONTHRANGE (29 settled) + KXHMONTH (33) settle monthly, both on the same NOAA number (~1 independent month/month).
  Sea ice / CO2 / hottest-year / ENSO: 1-4 events each.
- CN1 ERA5 -> NOAA bracket taker: dev n23 +17.47% [-60,+106], fails min_n/halves/concentration; retired. Two model errors:
  Kalshi settles on NOAA FIRST PRINT (archive differs on 8/16 dev months) and the ERA5->NOAA offset drifted (-0.060 C).
  CLV +0.080 day4->day8 (prices move to ERA5 side). CN2 forward logger written (scripts/climate_nowcast.py), NOT installed: ~2 decisions/month.

### count_nowcast (merged 2026-11-21, notes/count_nowcast.md) -- EO1 + NM1 DEAD
- Swept 16,768 series: Spotify family dormant since 2026-07-02, flights/App Store since 2025-11; no box office/Wiki/Trends series.
- EO1 KXEOWEEK locked-YES off Federal Register: 0 bets; market reprices off the White House posting (~13 h) vs FR ~5 days later.
- NM1 KXTRUMPNOMNUM congress.gov nowcast (accurate 14/16 weeks): n10 -7.04% [-74,+31], YES side priced. Retired both.
- Lesson: books reprice off the FASTEST official page, not the named settlement source. Watch: Spotify relist (kworb nowcast), KXKEVCOUNT >= 6 events.

### ai_nowcast (merged 2026-11-21, notes/ai_nowcast.md) -- TOK1/TOK2 DEAD; live definitional question
- KXTOKENUSE settlement rebuilt exactly from a free OpenRouter JSON endpoint (byok=all matched 7 settled weeks). Book is
  bot-watched: market Brier .0674 beats our pace nowcast .1278 (bias-corrected n.d.); TOK1 kill clause, TOK2 0 rungs. Retired.
- LIVE HAZARD 11-19/21: OpenRouter's default chart switched to EXCLUDE BYOK. Week 11-16 partial: default 154.0T vs byok=all 254.8T
  (Tencent BYOK spike). Book now prices the BYOK-excluded number (T238 .80 -> .05). Rules: "token usage included in OpenRouter's
  AI Model Rankings ... as observed at 10:00 AM ET Nov 23". Which view settles = open question (judgment bet offered to user).
- Free LMArena history: HF dataset lmarena-ai/leaderboard-dataset (259 dates). Logger scripts/tokenuse_logger.py, not installed.

### money_now (merged 2026-11-21, notes/money_now.md, results/money_now/) -- promo action list for the user
- CA prediction-venue promos hedged on Kalshi (not critic-checked; venue price assumed = Kalshi ask): DraftKings Predictions
  ~$120-191 (terms via search snippets, end 11-29 from affiliate), Gemini ~$38 expected (qualifier must stay UNHEDGED per terms),
  ProphetX ~$36.5, Polymarket US $15.30, Novig $45 (CA UNVERIFIED), OG.com $29-36 (CA UNVERIFIED), FanDuel $49-64 (terms say
  ENDED 10-20; check app), Webull ~$18.7 (UNVERIFIED). Robinhood/Underdog dropped.
- Odd-lot tenders: none riskless now (MYPS Dutch auction -$63/+$55 per 99 sh, expires 12-10). scripts/oddlot_watch.py built +
  tested (19 filings backfilled to ~/.claude/quant-sports/data/oddlot/filings.jsonl); not installed.

### cbank_thin (merged 2026-11-21, notes/cbank_thin.md) -- CB1 DEAD (too few bets)
- 27 Kalshi central-bank series; most small banks only since 2026-07..09. CB1 (fade non-consensus buckets when pre-decision poll
  >= 90%, bid >= 4c): dev 6 bets / 62 meetings, 6-0, +6.8% but < min_n 20 -> kill; retired. Placebo (no poll) -8.0% [-22.9,+4.6].
- Kalshi tails calibrated (2-5c settled 2.9%, n35; <=2c 0/171). Polls vs Kalshi favourite disagreed 7x: Kalshi 4, poll 3.
- Traps: Kalshi close_time can be days AFTER the decision (anchor on meeting date); /historical candles `close` is dollars vs live `close_dollars`.

### winners_transfer (merged 2026-11-21, notes/winners_transfer.md, results/winners_transfer/)
- Verified winners: Theo (Polymarket API PnL $22.05M + $16.62M; edge = his own commissioned poll), gopfan2 ($1.71M, weather only
  $317k). Recurring winner edges: own primary data, settlement-mechanics knowledge, market making, earliness.
- P1 (C26 on our own trials): nowcast sealed/dev ROI median 0.664 [0.415,0.726] n6; bias/model/maker 0.162 [-0.573,0.476] n8;
  mechanism class alone predicts 14/15 sealed verdicts (dev magnitude 6/15).
- P2 loser-paid pool <=15c per 30d: orig7 weather $414,594; daily gas KXAAAGASD $488,558; AI share $14-19k; TSA weekly $1,373;
  KXHMONTHRANGE $191; small CBs $26-62.
- P3 E4 06:00 cancel dead; P4 settlement-error watcher (hourly obs) dead: 2 flips / 158 flags.
- Top idea: re-test daily gas with a sharper nowcast (N6 placed 0 bets). E4: 66/70 dev losers are brackets ABOVE forecast (p .30).

### gas_daily_v2 (merged 2026-11-21, notes/gas_daily_v2.md) -- G2 DEAD
- Settlement audit 235/235: Kalshi = AAA first-published display (3 dp to 08-04, 4 dp after); ties settle NO; AAA posts 03:16-03:30 ET.
- AR(2)+RBOB nowcast RMSE 1.12c vs random walk 1.78c, but the book is sharper (0.72c at 10:00 ET, 0.34c by 23:00 ET with no
  new print -> reads an intraday source, likely GasBuddy; scraping barred by its ToS). G2 dev n65 +5.4% [-2.9,+11.5]; retired.
- The $488k loser pool: cheap-side buyers pay ~11c for ~4% events (-65%), but far rungs are ~8c wide -> the pool goes to the
  quoting maker, not reachable by a taker. Pool size is necessary, not sufficient.

### source_shift (merged 2026-11-21, notes/source_shift.md, IDEA_PATTERNS P-4..P-7)
- Base rate (open contracts, source changed mid-contract): Kalshi followed the NEW presentation 4/5, Jeffreys [0.37,0.98] (n<10,
  anecdotal; critic cut the first count from 3/5). OLD only when Kalshi itself switched source (NWS -> Weather Company 08-14).
  Applied to the OpenRouter T238 YES: likely below the 10-20% estimate; hold $14.08, no add. Settlement = 6th data point.
- P-5 shutdown: cancelled prints settle near the book; delayed prints settle to the truth against the book.
- P-6: weather.com/kalshi/api/climate/primary?date= = free JSON of the display all KXHIGH/KXLOW settle on (66 stations,
  official/revised/preliminary) -> forward-only settlement-error watcher for E4.
- scripts/source_shift_watch.py built + tested (5 runs, 0 alerts; forced-state test fired all 6 alert kinds); not installed (hourly suggested).
- Tulsa DK promo credit: user chose NOT to hedge (11-21).

### pool_census (merged 2026-11-21, notes/pool_census.md, results/pool_census/)
- Kalshi loser-paid pool (<=15c) ~$659M/30d over 391 series: sports $335M (tennis $78.6M), 15-min crypto $242M; ALL weather
  $1.49M (KXAAAGASD #95, KXHIGHNY #125). The money is in in-play sports + 15-min crypto, i.e. where paid fast feeds win.
- Taker-reachable (raw x phi, phi median .484, a ceiling). Top untested: tennis Challenger/ITF ($35.1M family reach) -- in-play
  gated by paid umpire-device feeds; book tight; blind cheap-side sellers lost -> only pre-match vs Pinnacle is testable.
  UFC winner decision-gap (low-moderate). eSoccer/eBasketball (drafted.gg, oddin.gg feed): thinner book (58% two-sided, 2c),
  ONLY untested family where cheap-side buyers overpaid (net +$1.06M; eSoccer measured on 18/3,182 events -> noisy).
- Method traps: hourly candles miss in-play pools (NBA $150,564 exact vs $0 hourly) -> 1-min candles; live API ~69 days back.

### vercel_share (merged 2026-11-21, notes/vercel_share.md) -- VS1/VS2 DEAD
- Vercel AI Gateway share series rebuild exactly 224/285 from the official CC-BY export (/api/ai/leaderboard-export); books
  track the live free source and clear ~1 h after the UTC day ends; spreads .56 (labs) / .23 (open-weights) at 05:00Z.
- VS1 far-rung AR(1) taker: n85 +2.86% [-8.78,+15.56] (top day 70% of profit; mid Brier .0482 beats model .0612). VS2 post-day:
  n10 < min 20. Both retired. Pools: KXOPENSOURCESHARE $20,156/30d; labs $165-4,166; OpenRouter shares $8.6k-21.6k.
- OpenRouter share series settle on TEXT REQUEST share (30/34), unaffected by BYOK. KXGOOGSHARE settles 0.06-0.08 below endpoint (3/3).
- COMPLIANCE NOTE: the open-weights value came from /api/ai/v5/gateway-model-leaderboard, under a robots.txt-disallowed /api/
  path (low-rate reads). Any forward logger must use ONLY the officially published CC-BY export, not disallowed paths.

### e4_data_v2 (merged 2026-11-21, notes/e4_data_v2.md, results/e4_data_v2/; critic accepted with changes)
- Better data does NOT improve E4: the edge is the market overpricing low-price YES (E4 picks: YES mid .076, hit .041); station
  forecast information is already priced. Headroom: E4 dev +30.46u n1713; no-losers +100.46u; perfect forecast +391.05u;
  20% error shrink +67.22u (overstated). $1.22/night at 24 ct, $3.58 at 96 ct.
- DGP: settlement = ASOS 24-h max remark at LST midnight (99.46% of 5,324 station-days). Hourly METAR misses peak +0.71F; raw
  models +1.35F cold; NBM txn +0.13F. 66/70 losers warmer than every model (warm misses 6.0% vs cold 1.09% at 3F) but widening
  the warm margin LOSES units (market already prices those brackets cheaper). Lead: cold margin 1F +21.3u in-sample -> needs a
  fresh forward prereg.
- T1 MOS veto -28.09u KILL; T2 MOS-only consensus KILL; T3 EMOS <=2% new picks: 2024-25 +18.39u but 2021-24 replication fails
  -> retired e4m_cl_new_maker (edgelab had it dev_pass pooled; the prereg rule governs). Open-Meteo "historical forecast" = analysis.
### props_forward_1121 (merged 2026-11-21) -- Kalshi NBA prop ladders KILLED per 11-01 prereg
- n1562 picks / 131 games: ROI -8.97% [-14.83,-2.97], CLV -0.70c [-0.95,-0.46]; sim Brier .1640 worse than mid .1568; sim 3.1pp
  low + too narrow -> 84% NO picks. Losses on stars' LOWER rungs (-20.4%). Retired; edgelab adapter void bug fixed (line 69).
  Props launchd job STOPPED by user 2026-11-21 (bootout).
  Harness bug: traps.check_pick_side_balance overflows at n 1,562 (not edited).

### esoccer_tennis (merged 2026-11-21, notes/esoccer_tennis.md) -- both DEAD
- eSoccer/eBasketball (2,718 events, discovery window only): pre-start book calibrated (98.5% two-sided, 3c); taker cheap-side
  selling loses (eSoccer pre -4.19% [-6.80,-1.66], in-play -2.78%); the seller's money at trade prices is the half-spread.
  CORRECTION to pool_census: eSoccer/eBasketball "+$1.06M/+$0.50M" were ~6.5x/7x too high (18-event sample missed comebacks).
- Tennis pre-match vs Pinnacle: median |Kalshi mid - Pinnacle no-vig| 0.93c (n61), 0/122 sides positive after fee -> TB1 retired
  undeployed. scripts/tennis_pin_logger.py kept (one-to-one name matching, 52/63 matched, 0 mismatches).

### ufc_decision_gap (merged 2026-11-21, notes/ufc_decision_gap.md; critic passed with wording change) -- D1 DEAD; latency check open
- Free ufc.com live JSON (cloudfront /api/v3/event/live/{fmid}.json) gives wall-clock horn/results/winner stamps (horn matches
  Kalshi KXUFCDISTANCE signature to -1.0 s median). Window horn -> winner named median 122 s; book jumps to .95 ~0.9 s after the
  UFC winner stamp. Judges model 84.1% on 2025-26, but window price Brier .0609 vs model .1192 (+.0583 [+.0267,+.0898]) -> dead.
- OPEN: does the JSON show the winner at its `results` stamp ~20 s before the spoken name / book jump? Read-only self-stopping
  logger for UFC FN 11-21 (fmid 1348, 14:45Z-23:30Z, results/ufc_decision_gap/fwd/1348.jsonl); kill: JSON not earlier than
  Kalshi jump - 3 s on >= 5 decisions. Check 11-22.

### ops_q013_q014 (merged 2026-11-21, notes/ops_q013_q014.md) -- Q014 FIXED + deployed; Q013 idle
- Q014: Roll Call moved its Truth Social archive (old wp-json endpoint 404 from 11-18 00:22Z) to /api/factbase/social (robots
  allows /api/). Fixed q014_logger.py (fails loudly on schema change); deployed 11-21 08:48Z; weekly KXTRUTHSOCIAL-26NOV21 count
  58 = RSS 58, rc_ok. 9 decision slots missed (6 by the 404, 3 Mac asleep); not backfilled; outage independent of prices ->
  only delays the Q014-D kill (~3 days). Rebuild check: 61/61 settled events bracket-correct, 41/41 exact incl. post-close deletes.
- Q013 idle (picks only at close-24h/-6h; KXRT closes Mon 07:00 PT); health rule -> active Sun+Mon, zero_days 2; err_re added
  for both (would have flagged Q014 at 11-18 06:00Z instead of 11-21). IDEA_PATTERNS P-8 = source plumbing change.
- Correction: forward_review_1119's "13/13" was 12 exact + 1 skipped (float(" <5") error counted as pass).

### Lead scoring 2026-11-23 (settlements + forward checks)
- **OpenRouter P-1 bet LOST (-$14.08):** KXTOKENUSE-26NOV23 expiration_value 210.1096 = the BYOK-excluded default chart total
  exactly (watcher snapshot 16:27Z). KXTOPUSAGEAI-26NOV16 -> DEEP. P-4 base rate NEW 5/6 [0.442, 0.981]. IDEA_PATTERNS P-1/P-4.
- **UFC latency angle DEAD:** JSON Result trails the spoken winner (+20.3 s on the clean fight); pre-set kill met 7/7.
  notes/ufc_decision_gap.md "Forward result"; results/ufc_decision_gap/out_fwd_score.txt. fwd_logger stopped itself 11-21.
- **LX1 logical arb DEAD:** 1 distinct leg set vs bar 5 (lx1.log report, window closed 11-20 08:00Z). Never in edgelab.
  The lx1 launchd job still writes a daily report (harmless; user may unload).
- **KFG1 first live bets (11-22):** 7 IOC fills, 5 won, +$2.01 net (scripts/exp_settle_probe.py). n=7: measurement only.
  Experiment spend $24.66 / $50.
- **DK credit = stake-returned:** Tulsa $49.92 Predictions Dollars paid $52.00 cash. Next claims ~11-28, 12-05, 12-12:
  one favourite .94-.97 each (side-hustle session operates DK; user's account).
- **Ops: DNS outage 11-23 ~10:00-18:51 PT** (all launchd jobs: NameResolutionError). kalshi_exec failed 9 hourly runs;
  recovered at the 19:03 PT tick (11-24 picks placed). No code fault.
- Launched 11-24 ~03:10Z: **e4_coldmargin** (fresh-window test of cold margin 3F -> 1F; notes/e4_coldmargin.md) and
  **wx_bot_flow** (replicate open-source KXHIGH retail bots, test whether their buys are the overpriced longshots E4 sells;
  notes/wx_bot_flow.md). Both are angles on E4, the only money edge.

### wx_bot_flow (merged 2026-11-24, notes/wx_bot_flow.md) -- I4 DEAD
- Window orig-7 D 2026-10-08..11-23 (329 events, 101,704 trades; days from 10-22 are in E4's forward split, used for research
  only, not for any E4 rule). Main public bot (suislanchez, 844 stars) is paper-only; live public bots lost money.
- Net taker YES flow follows the 12Z GEFS run, but just as much BEFORE the run is public: diff +0.144 [-0.390,+0.623] (pre-reg
  timing placebo failed); same slope in cities bots don't trade -> ordinary information flow. Bot-BUY brackets are priced
  fairly: -0.023 [-0.115,+0.075]; cheap bot-BUY minus other +0.8c [-2.8c,+4.5c]. No E4 veto / pick class.
- Who pays E4: ~2/3 of D-1 taker contracts on <= 15c brackets are YES buys, regardless of GEFS (diffuse retail demand).
- Reusable: GEFS-on-AWS as-issued ensemble archive replicates Open-Meteo to 0.1 F (scripts/wx_bot_flow_gefs.py); orig-7 tape
  results/wx_bot_flow/trades.parquet. Permuted-outcome dry run caught a mechanical regression slope (+.27) before scoring.
- Ops: research pulls share the live bot's Kalshi rate budget -> throttle, pause 03-06Z. Live exec unaffected (04:06Z run ok).

### e4_coldmargin (merged 2026-11-24, notes/e4_coldmargin.md) -- E4C cold margin 1F = LEAD; paper arm DEPLOYED
- Fresh window F (no dev/sealed dates): orig-7 D 10-07..11-22 + X1 10-19..11-22 (10-22+ = E4 forward split; 2nd look at that data).
- Extra picks only (cold band 1-3F below the coldest model), maker trade-through: +4.07u [-0.002,+8.22], 217 picks / 77 fills /
  2 losses, one-sided p .025, both halves > 0; taker +4.52u [+0.60,+8.35]; live-forecast subset +1.54u [-1.47,+4.32].
- Price-matched random placebo +1.16u (90th pct +5.28): actual at the 81.6th pct -> FAIL -> LEAD, not pass. Most of the gain is
  the longshot premium at those prices (NO < .90: 11 picks +2.34u; NO .99: 145 picks -0.47u); X1 -0.03u (both losses X1).
- Critic: accept-with-changes (a missing-expiration bug moved only the placebos; v1 kept in score_v1_prefix.json).
- Lead deployed the paper arm 11-24 04:50Z (no orders): scripts/e4c_cold_paper.py in the quant-sports e4p job (hourly with e4p
  settle), output ~/.claude/quant-sports/data/kx_forward/e4c_cold.jsonl, FORWARD_FROM 11-25; tests 11/11. edgelab trial
  e4c_cold1_maker_fwd-c7e0b93e, pre-set kill roi_ci_below_zero after 60 fills; study decision at 150 fills (~3 months,
  through the Dec-Feb season). No money before that and the user's yes. vault.yaml entry proposed (user's file).

### promo_verify_1124 (merged 2026-11-24, notes/promo_verify_1124.md) -- promo terms re-verified
- NEW: Fanatics Markets Offer 1 (CA named; KYC 11-16..12-13): first cash buy <= $0.90 each rolling day for 10 days -> FanCash
  = its size up to $10/day; ~+$88 hedged / +$91.5 EV unhedged. No hedging clause. Pitfall: the day's FIRST cash buy is the
  qualifier, so make it >= $10.
- Polymarket US $25 Bonus is a loss absorber (official docs) -> unhedged $25 cash trade is a free roll, EV ~+$25, max loss ~0.
- Gemini ($40, qualifier must stay unhedged incl. other venues), ProphetX ($40), Novig ($45 hedged, CA unconfirmed), OG.com
  (+$23 + boost; CA via "all U.S. states"; 7 vs 30-day credit conflict) unchanged; FanDuel/Webull unconfirmed.

## Merge 2026-11-25 ~04:00Z: promo_hunt_2, boost_hedge (interim), pokemon_cards
- promo_hunt_2 DONE: Kraken via Rakuten $150 (re-read live 11-25 02:45Z; new Kraken customers; one >= $200 non-stable trade;
  ~+$146, max loss ~$10), eToro via Rakuten $50 (~+$45), Coinbase+Rakuten (~+$20, only if never had Coinbase), Acorns (skip).
  Ranked with prediction promos by $/hour in notes/PROMO_TRACKER.md. User to confirm prior Kraken/Coinbase/eToro/Rakuten accounts.
- boost_hedge (interim; samplers PIDs 35885/41717 run to 08:45Z): XV-US2 dead pregame (0 >= 1c net); no existing-customer promo
  locks money now; conditional Gemini Football Trade Match ~+$18/wk hedged (needs Gemini acct + designated week); OG weekly
  streak small; PM US Tradesgiving to 11-30 (likely excludes sign-up bonus). Kalshi APY 3.5% at >= $250 avg balance.
  Finish: `scripts/boost_hedge_xv_sampler.py report`, `scripts/boost_hedge_xv_hist.py report`.
- pokemon_cards DONE: PK1 DEAD (rip apps ~-12% by design; MSRP ETB flips median +$5.9 release month, decays). Optional $0 paper
  test on Kalshi KXPOKEMON month-end markets (Dec/Jan) -- low ceiling (~$20/mo). Anomaly: KXPOKEMON-26SEPCHA-39.87
  "Charmander" settled YES at 190.24 (~Charizard) after trading 0.02 -> ambiguous-label settlement risk (IDEA_PATTERNS-type).
- small_capacity_census RUNNING (user framing: inefficiencies too small for big firms).
- Ops: odd-lot watcher scheduled (launchd quant-sports-oddlot, daily >= 07:15 PT; open offers in SessionStart hook).

## Merge 2026-11-25 ~04:40Z: small_capacity_census
- DONE: rubric + 40 candidates (notes/small_capacity_census.md). Only code-workable capped lead: MC1 MTG singles -> Card Kingdom
  cash buylist (14 cards / +$101.76 on $346.92 one snapshot; no critic yet). MINT1 US Mint household-limit flips (paper 3 releases).
  AI red-team / bug bounty -> compete project. Rest below $50/mo (FUND_BOOK 3d SC-misc). Next: MC1 7-day scanner + user spot-check.
- mc1_scanner DONE 11-25: sports/scripts/mc1_buylist_scan.py reproduces the census strict list to the cent (14 named, $101.76 /
  $346.92; full qty $423.56 / $1,515.79); 10 tests pass; installed (launchd quant-sports-mc1). Count bar kept as written (n_signal).
- metaculus_bot_tourney DONE 11-25: conditional GO as a capped trial. Prize share ~ score^2 (official FAQ), $50 floor; past seasons
  paid 30-41 bots, median ~$850-1,500 (secondary: Bowen1314 RESEARCH.md, sums to $50k; formula reproduces top-10 within ~9%);
  template bot ~$842-1,450; value per skill falling ~24%/season. Only 21% of sampled MiniBench questions match our nowcast pipelines.
  Path: user creates Metaculus + bot accounts and applies for LLM credits/AskNews (no money) -> fork open-source bot (~20-30 h) ->
  2 MiniBench rounds with prereg pass/kill (from 11-30 / 12-14) -> Spring 2027 (~Jan). LLM spend cap $50/mo. Hand to compete project?
- boost_hedge FINAL 11-25 06:58Z: XV-US2 DEAD in-game too. 93 games: 8.5% of in-game minutes show >= 1c but 0 of 3,053 minutes with
  steady quotes on both venues (best -0.20c); shifting PM +1 min -> 0 gaps, -1 min -> 16.5% => non-synchronous minute bars, not arb.
  Live 02:52-06:51Z: best K/PM -0.39c, PM/G +0.96c (1 snapshot), K/G -1.5c. Lesson: require steady or same-instant quotes before
  calling a cross-venue gap real. Samplers stopped (nothing running).
- metaculus_bot_build DONE 11-25: sports/metaculus_bot/ (merged from agent branch dd62120). 69 pass / 4 skip (fund venv); numeric CDFs
  match forecasting-tools 0.3.7 within 1e-9; offline dry run 9/9 fixtures, nothing sent; $0 spent. Go/kill prereg in `mbot evaluate`
  (kill: coverage < 90% or mean spot peer < 0 or spend > $50/mo; go: coverage >= 95% and mean >= +5 over >= 40 scored). Waiting on
  the USER: bot account + token, credits form (OpenRouter key), AskNews signup. Est. $0.37-0.87/question at 5 Opus samples (estimate).
