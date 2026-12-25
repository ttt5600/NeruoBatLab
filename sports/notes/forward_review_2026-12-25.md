# forward_review_1225 -- which forward/paper trials have reached the n or date their OWN rule needs (started 2026-12-25 07:13Z)

Review subagent for the quant-trader lead. Read-only. No orders, git, .env / launchd / kill-file changes, logins. Sealed
windows stay closed. Scratch + outputs: `sports/results/forward_review_1225/`; scripts `sports/scripts/fwd1225_*.py`.

## Judging frame (written BEFORE any outcome was computed)
- This review registers NO new rule. Success/kill = the rule already written for each trial, quoted with file:line.
- Verdict words: PASS (written success condition met), KILL (written kill condition met), PENDING (neither; date it should
  reach n at the observed rate), LOGGER BROKEN (not writing, or a data fault that invalidates the count).
- Where the rule forbids looking before n, only n is reported. Where it is silent, interim numbers are labelled
  "descriptive, not a verdict".
- CIs cluster on the unit whose outcomes move together: game date for sports openers, city-date (and date) for weather,
  settle day for crypto daily, month for crypto barriers / quakes, game for in-game NFL, station-day for ForecastEx.
- A CI that crosses 0 = "not distinguishable". A PASS goes to a fresh critic before it is reported as a PASS.

## Relation to the 11-19 review
Same trial list and method; numbers there: K1 n20, K50-NFL n9, K-CFB n11, NHL-om-A n5, OT1/OT1b 2/4, E4-0600 1 fill,
Q014-D 12/40 events, ESP1 0 bets, L32b 56, L33 21, Q004-NFL 19, Q004-NBA 92.

## Log (as I go)
- 07:14Z started row in inbox; `edgelab status` running in background.
- 07:19Z F1 coverage audited (86/86 games), then scored once (`lab/lockbox.jsonl`, sha 3473dba3f991).
- 07:32Z critic reported on F4 (HOLDS WITH LIMITS); main claims re-checked at source; `fwd1225_pmus.py` rounding fixed and re-run.
- 07:23Z Q017 report and econ re-census run. 07:27Z F4 sent to a fresh critic. 07:29Z early-form, L37, MC1, gap logger checked.
- Inbox `ts` on my Q014-D / F1 / ESP1 rows were typed by hand and run a few minutes fast; F1's true score time is 07:19:39Z.

## Results: trials that reached a verdict
CIs are 95%, clustered on the unit in the "n" column. ROI is net of the venue's exact fee. Exception: the NBA early-form
interval is its logger's own per-bet one, not date-clustered.

| Trial | Written rule (file:line) | n | ROI | CLV | Verdict |
|---|---|---|---|---|---|
| F4 Polymarket US weather NO | `pmus_weather_paper.py` docstring "DECISION RULE": >= 100 settled and >= 6 weeks, T units > 0, PM cost not worse than Kalshi by > 0.5c | 177 settled / 8 weeks, 0 losses | +2.29% [+1.76, +2.89] at the API fee .0695; +2.19% at the app fee .11 | n/a; PM minus Kalshi cost +0.22c at .0695, n 47 | **MEETS ITS RULE, NOT CANARY-READY** (see below) |
| F1 NFL in-game fade | `scripts/nfl_ingame_fade.py:11-20`, score once after 12-02 | 165 fills / 56 games | -9.2%; units -6.47 [-12.33, -1.01] | gross exit minus entry -2.4c | **KILL** (p .989) |
| Q014-D Truth Social daily | `q014_truth_social.md:55,60`: after 40 events ROI <= 0 or Brier >= mid | 316 bets / 43 events | -13.7% [-22.6, -2.9] | -0.097; Brier .132 vs mid .079 | **KILL** |
| ESP1 esports vs Pinnacle | `esports_pinnacle.md:30-34` (a): >= 70% of first 28 days with 0 signals | 28 days, 22 empty (79%) | 8 bets, +11% | n/a | **KILL** |
| L32 NBA totals vs opener | `nba_open_totals.py:26-31`: mean CLV <= 0 after 100, judge at 200 | 242 / 55 dates | -3.9% no-vig [-15.6, +7.4] | -0.010 pts [-0.292, +0.273] | **KILL** |
| Q004 first tight Kalshi quote | `QUESTIONS.md` Q004: >= 100 settled, CLV > 0 AND ROI > 0 -> sealed ask | 692 pooled | -3.8% [-11.1, +3.5] | NBA -0.133, NFL +0.156 pts, NHL +0.002 | **NO ASK**, close |
| NBA early form (F1-NBA) | `nba_early_season_bias.md:128-129`: end of window, kill if ROI <= 0 OR mean CLV <= 0 | 29 | +0.1% [-32.2, +32.6] | -0.0068 [-0.0120, -0.0016] | **KILL** (window shut ~11-08, never judged) |
| L37 NBA mid-game | `nba_midgame_scan.py` "Scoring": test at n >= 100 | 173 / 54 dates | +1.2% [-9.6, +11.7] | n/a | **NOT PASSED** (p .41); sealed FAIL 10-26 stands |
| Q008 ForecastEx econ | `QUESTIONS.md` Q008: qualifying-ask rate < 25% | 461 contract-days, 2.6% | 4 settled | n/a | **KILL** (confirms 11-10) |
| EV1 / EV2 econ-event ladders | `econ_event_ladders.md:88-90,114`, re-check 12-20: >= ~5 eligible quotes per release | 306 events / 60 releases, 0 eligible | n/a | n/a | **DO NOT REGISTER** |

Notes on the rows:
- **ACT_LIST B3 conflicts with the early-form pre-registration.** ACT_LIST says judge at 100 bets. The trial's own rule says judge
  once at the end of the window, and the window holds 25-40 bets a season. I applied the trial's own rule.
- B5 NHL last-15-min was already killed live (10 losses in 27 bets). Its paper arm is at n 159, ROI -5.2% [-13.5, +3.0]. The paper ROI
  kill has not fired, and CLV is not logged, so the CLV half of that rule cannot be evaluated.
- MC1 (trading cards) was judged NEITHER on 12-07. Its scanner still runs daily. L34 stays killed (now n 503, CLV +0.0008).

## Pending
Interim numbers are descriptive, not verdicts.

| Trial | n / needed | Interim | Reaches n |
|---|---|---|---|
| K50-NFL | 76 / 100, 12 more open | ROI +11.9% [-6.9, +26.6], p .102 (needs < .10); CLV +0.125 [-0.320, +0.374] | ~Jan 3; else judge at season end, "underpowered" (`k50_strike.md:105-106`) |
| L33 NFL vs opener | 86 / 100 | CLV +0.035 [-0.318, +0.314] | ~Jan 1-4 |
| K1 NBA totals taker | 74 / 100 | ROI -4.9% [-24.8, +14.6]; CLV +0.53 | ~Jan 8 |
| L32b / L32-bc | 122 / 200, 113 / 200 | CLV +0.36 / +0.43; ROI -1.6% / -8.0% | late Jan / early Feb |
| K-NFL | 45 / 100 | ROI -1.0% [-30.8, +20.7] | not this season |
| K-CFB | 31 / 100 | ROI -26.0% [-47.0, +18.6] | not this season; last row 12-06 |
| KFG1 | 28 / 100 | ROI +10.6% [-27.5, +48.1]; CLV -0.4c | not this season |
| E4-0600 | 17 / 60 fills | 0 losses vs 1.23 expected, ROI +8.9% | ~early Apr at the rate since 11-16 |
| E4C cold | 29 / 60 (150 to decide) | 4 losses, -2.05u [-5.80, +1.31] | ~late Jan for the kill check |
| E4P-C / E4P-CA | 26 / 60, 18 / 60 | 3 losses vs 2.29 expected; 0 losses | ~mid-Feb / ~late Mar at the rate since 11-18 |
| OT1 / OT1b | 27 / 150, 26 / 150 | 25-2, 24-2; ROI +4.2% / +4.0% | summer 2027 |
| CB1 / CB2 / CB3 | 2, 1, 0 settled of 60 | none | needs 12 months |
| QM1 / QM2 | 1 of 12 months | 2-1, 2-3 | kill check at 6 months |
| L39 rain/snow | 57 / 100 | 0 losses (2 kill it) | next picks tonight, 12-25..12-31 |
| FXR1 ForecastEx | counts only: 346 settled with an ask, 19 nights | ROI not read; window open | 2027-01-15 |
| Q013 T24 / T6 | 3 / 30, 6 / 30 events | not read | spring |
| Q014-W | 6 / 12 events | ROI -5.4% | ~6 more weekly events |
| Q017 B06 ERCOT | 15 / 30 | 0 losses; 4 of 15 on one day | ~mid-Feb |
| TSA maker | 5 / 60 paper fills | 0 losses | will not reach 60 at this rate |
| DUL (live) | 18 / 40 | 6-12, ROI -36.9%, CLV -0.0133 [-0.0204, -0.0062] | near-kill |
| SD1 / TG1 snow | 5 fires / 7 fires | SD1 settles Apr 2027; TG1 -25% | logger broken, see below |

**Overdue step, not a verdict: GS1 state gas.** Its 30-date FIT window was expected to close 12-14 (`state_gas.md:53`). No fit, freeze or
registration exists. Until someone does it, the forward TEST has not started.

F3 gap logger has no judge rule ("fix Shin de-vig then re-judge", FUND_BOOK 3b). It holds 2,166 episodes since 10-19. The largest are
team-matching artefacts from October, so the counts are not usable as they stand.

## Broken or impaired loggers
1. **NHL-om-A: broken since 2026-11-24T03:57Z.** `~/.claude/quant-sports/scripts/nhl_om_forward.py`. When `ladder()` returns NaN, `abs(gap) < K`
   is False, so the game is logged as a "no" bet. 8 of 30 bets are bogus this way. At line 201 settle then does `LC - None` and
   crashes before anything is appended, so 19 past games stay unsettled.
   Fix (not deployed): skip unless `np.isfinite(gap)`; skip settle rows whose `L_K` is None; void the 8 rows. Their games: 26NOV25CARTB,
   26NOV27LAANA, 26NOV28TBFLA, 26DEC02PITSTL, 26DEC02WPGUTA, 26DEC06SJPIT, 26DEC08NYRCAR, 26DEC20ANAEDM.
2. **snow-markets (TG1 / SD1 / SD2): broken, no rows for 33.6 days.** `~/.claude/quant-sports/scripts/snow_markets.py:223` raises
   `KeyError: 'STL'`, because Kalshi lists a St. Louis market that `SD_STN` (line 49) lacks. 333 runs died this way. Rows are written
   at the end of the run, so nothing was saved, and SD2 has had 0 rows since it began on Dec 2.
   Fix (not deployed): `stn = SD_STN.get(suf)`, skip if None; add the St. Louis station after checking the contract rules.
3. Impaired: open-lines had Pinnacle HTTP errors in 3 of the 4 runs seen in the 24 h before this review. econ-events missed 2 slots. Outage nights 11-29 and 11-30 have no rows
   in crypto_barrier, quake, e4c, state_gas, kalshi_paper and q014.
4. Still running for trials that are over: esports-pin, lx1, mc1, llm1, llm1-score, nhl-goalie, nfl-fade. Unloading them frees API budget. nfl-fade also feeds the NFLF live arm, which is
   DRY and disabled today; with F1 dead it should stay that way.

## F4 and the critic
Critic verdict: HOLDS WITH LIMITS. The rule is met and the records are real. The rule does not test for an edge, so it does not make F4 ready
for a canary. I re-checked the items marked [checked] at their source; the rest are the critic's own numbers.

- **The ladder bars it [checked].** `GOAL.md:49-51`: only a trial that reached sealed_pass can be promoted by forward data. The Polymarket version
  failed dev (283 bets, 8 losses, -0.14%, `venues.md:93-97`) and the registry has it `dead`. A canary is a named user exception, on a new
  venue, which is also a human gate.
- **The profit half of the rule is weak.** At true break-even it would still pass about 48% of the time (critic's simulation). The logger's own
  docstring says it measures price, depth and catastrophic failure, not the edge.
- **The profit sits outside the main bucket [checked]**, at fee .0695:

  | NO price | picks | losses | break-even expects | P(0 losses at break-even) | ROI |
  |---|---|---|---|---|---|
  | .99 | 130 | 0 | 1.2 | .30 | +0.94% |
  | below .99 | 47 | 0 | 2.5 | .07 | +6.01% |
  | all | 177 | 0 | 3.7 | .02 | +2.29% |

- **Planning number: about +0.4% ROI, not +2.3%.** The critic applied loss rates from the full Kalshi log to these prices. The same rule on
  Kalshi since 10-28 made +0.22% [-1.64, +1.96] on 685 picks in 24 cities.
- **The fee in our notes is stale [checked].** docs.polymarket.us/fees.md, read today: API orders pay .0695 with a 70% rebate; app orders pay .11
  below $10k of volume, or .0695 in days 1-7. Fees round to the nearest cent. `venues.md:28-29` (.0695, then .095) needs an update.
- **Spread check at send time is essential [checked].** Rows with a bid but a spread over 10c went 2 YES in 21. The picks went 0 in 177.
- The maker figure (88 of 179) is a simulated fill count. No order was posted, and maker did not beat taker (-0.007 units).
- Clean: decision timing, settlement (450 rows match NWS highs), and the 22 missing city-nights.
- The price comparison covers 47 of 177 picks, because the two venues' brackets are now often offset by 1F.

## Canary cards
No order was placed. **No trial here has reached sealed_pass, so under `GOAL.md:49-51` every card below is a named user exception**, not a
promotion. Each also needs new budget: the $50 `exp_exec` cap is spent (STATE 12-25).

### 1. F4 Polymarket US weather NO, as an execution test only
- Rule (frozen): once per city-night, first check in 22:00-23:59 city-local time the night before. Cities NYC, CHI, MIA, LAX, PHL, SFO.
  Take each bracket that all available models (at least 3 of 5) miss by more than 3F. Trade only if YES bid > 0, YES ask in (.01, 1) and
  the spread is <= 10c, re-checked at the moment of sending.
- Venue and order: Polymarket US through its API. Taker, buy NO at the ask, hold to settlement.
- Size: start at 1 contract (~$1). At $5 the logged book filled 116 of 177 picks in full (critic).
- Bets per week: about 24 at the logged rate.
- Kill (proposed; the user must fix it before the first order): 4 losses in the first 50, about a 2% chance at break-even.
  The written "9 of the first 100" kill would almost never fire.
- Max loss before that kill: about $4 at 1 contract, about $20 at $5.
- What it can earn: 8 weeks with no losses would have made $3.72 at 1 contract each. Judge it on fill rate, realised cost against the log and
  fee rounding, not on profit.
- Executor: only a client, `sports/scripts/venues/polymarket_us_client.py` (tested on mocked HTTP, not deployed). No strategy executor.
- Blocked on the user: a Polymarket US account (identity check) and an API key.
- Correlation: the same bet as the live Kalshi weather book, so losses would tend to land on the same nights.

### 2-4. Near-pass, still pending
**2. K50-NFL.** Wait for its rule before spending. Its written pass leads to a sealed ask, not to live money.
- Rule: at the first tight Kalshi quote, >= 30 min before kickoff, find the total or spread rung nearest 50c. Buy the model's side if the
  model differs by >= 2.5 pts (total) or >= 2.0 pts (spread). Full text `k50_strike.md:95-106`.
- Venue and order: Kalshi, taker at the ask. Hold to settlement.
- Size: $2 per bet. About 15 bets a week in season, so ~$30 a week at risk. Two regular-season weeks remain.
- Kill (existing): ROI CI upper < 0 after 60, or CLV <= 0 after 100.
- Executor: none. The logger writes the picks; `exp_exec.py` handles only KFG1 rows.
- Against it: Kalshi's own closing price is 3.8c below what we pay (ask + fee) [-5.9, -2.1], n 75. If the close is the better estimate,
  the +11.9% ROI is luck.

**3. Q017 B06, ERCOT daily peak.** Small, cheap, and half way to its n.
- Rule: at 06:00 Central, when the frozen model gives a strike <= 3% chance, buy NO if the NO ask is <= .96. Mirror rule for YES.
  `q017_ercot_load.md` "Trials".
- Venue and order: Kalshi KXTXERCOTPEAKD, taker, hold to settlement.
- Size: $1-5 per bet, about 2 bets a week. The NO ask had 10 to 200 contracts behind it on all 15 forward bets.
- Kill (existing): more than 2 losses in the first 30. Max loss before the kill: 3 bets, $3-15.
- Executor: none.
- Against it: 11 of the 15 bets cost about .95 and break-even expects only 0.6 losses there, so 0 losses says little. The other 4 are one
  event day.

**4. E4-0600 add-on.** A pass here only allows an ask to the user (`ops_e4_0600.md:33-39`).
- Rule: at 06:00 local on the event day, add one post-only NO bid on a bracket whose 22:00 order already filled. Same price rule as E4.
- Size: $1-5, about 3 fills a week. The added risk sits on a bracket we already hold, so one miss loses both.
- Kill (existing): SPRT lower bound -2.298, or losses at or above break-even expectation at 60 fills. Now 17 fills, LLR +0.42.
- Executor: `kalshi_exec.py` places E4 maker orders, but has no 06:00 pass.

**L39 monthly rain/snow** is already a live canary in `lead_exec.py` ($3 per order). Its next picks come tonight through 12-31.

### No canary
KFG1: CLV is -0.4c and it cannot reach 100 bets this season. OT1, CB and QM are months from their n. FXR1 may not be read before 01-15.

## Learnings
### A NaN passes an `abs(x) < K` skip test and becomes a bet
NHL-om-A logged 8 of 30 bets this way. Test `isfinite` first (`~/.claude/quant-sports/scripts/nhl_om_forward.py`).
### Saving results only at the end of a run lets one bad row erase all of them
Two loggers died this way: NHL-om-A (19 games unsettled) and snow-markets (33.6 days, one unknown city). Append row by row, and skip
unknown keys with a logged warning.
### A dead logger can look alive
Both broken jobs were still loaded in launchd and still ticking. Check the age of the last useful row, not the job's presence.
### With zero losses, a bootstrap CI only describes entry prices
F4 has 0 losses in 177, yet break-even expects 3.6. Report expected break-even losses and P(0 losses) beside the CI
(`results/forward_review_1225/pmus_checks.txt`).
### Read the venue's rounding rule before modelling small orders
I first assumed fees round up, which made one-contract orders at .99 look worthless. Polymarket US rounds to the nearest cent, so that fee is
$0.00. The fee rate had also changed since our notes (.0695, .095, now .0695 API / .11 app). Re-read the fee page before any costing.
### A pre-registered go-live rule can be met without evidence of an edge
F4 needed only "units > 0" after 100 picks. At break-even that passes about half the time. State the pass rate at break-even when writing a rule.
### Positive CLV against the sportsbook close can still be a bad Kalshi fill
K1 (n 74) beat the book close by +0.53 pts while Kalshi's own close was 3.1c below ask + fee. K-NFL, K50-NFL and K-CFB show the same gap.
### A reversion found after the fact did not survive forward
F1's price kept falling after the fill: -2.4c gross over 165 fills in 56 games.
### Two different judge rules for one trial means it never gets judged
NBA early form was due ~11-08 by its own rule, but ACT_LIST said 100 bets, which its window cannot reach. Copy the trial's rule verbatim.
