# combo_seller -- selling Kalshi combos (KXMVE*) to retail through RFQ (agent combo_seller, started 2026-12-25 07:13Z)

**Question.** (1) How much does the combo buyer overpay vs the product of same-instant leg mids, by leg count, same-game vs
cross-game, price level? (2) What did the seller (NO side) earn after fees per $ of collateral? (3) Could a ~$460 account
running on a laptop win any of that flow?

## Mechanics (docs.kalshi.com, read 2026-12-25; saved text in /tmp only)
- RFQ goes to all makers over REST / FIX / WebSocket `communications` (auth needed). Quotes = yes_bid + no_bid for the FULL RFQ
  size, private to the requester. Requester accepts a side; the exchange fills the earliest open quote at that price.
- Last look is REAL: after acceptance the quoter must confirm. Combos are "High Volatility Markets": confirm window 3 s,
  then a 1 s execution timer (standard markets: 30 s / 15 s). Nobody can withdraw after confirm.
- Penalty for not confirming: quote timeout, lower of two windows (last 50 / last 10,000 accepted quotes): confirm rate
  >= 90% -> 0 s; 88% -> 0.2 s; 80% -> 4.4 s; 50% -> 71 s; 0% -> 360 s. One 3-minute burst per hour with a looser table.
  So ~10% of accepted quotes can be declined for free: last look on 1 in 10.
- Grid: combos $0.001 steps in 0.01-0.99, $0.0001 outside. No minimum quote size in the docs; size is set by the
  requester (contracts from 0.01, or target_cost_dollars). Both bids > $0.75 rejected. RFQ lives ~3 h.
- Who can quote: docs say "members"; create-quote lists no tier; quote = 2 write tokens, Basic tier has 100 write
  tokens/s (= 50 quotes/s). No eligibility text found. NOT verified (needs an authenticated call, not made).
- Fees (series endpoint): KXMVECROSSCATEGORY + KXMVESPORTSMULTIGAMEEXTENDED `quadratic_with_combo_maker_fees` since
  2026-08-20 (maker multiplier 0.5 -> 0.035*P*(1-P)); KXMVECROSSCATEGORY0 (all-NFL, different games) `quadratic` = maker pays 0.
  Quoter pays the maker fee even if it hits a <5 s old resting order (changelog 2026-08-22).

## Data route (probed 07:14-07:16Z; no crawl of listings)
- `/markets/trades` over a short [min_ts, max_ts] window returns every trade; keep `KXMVE*`. A 10 s window has 314-1,147
  combo trades (5 probes). `/markets?tickers=` (100 per call) gives legs (`mve_selected_legs`) + result.
  `/markets/candlesticks` (batch, 100 legs, 1-min) gives open/high/low/close of bid AND ask, so a leg whose bid and ask have
  high == low in the trade's minute had ONE quote for that whole minute = a true same-instant mid.
- Live tier starts 2026-11-08 (`/historical/cutoff`); older data needs one call per leg, so mids are only cheap from 11-09.
- **Sampling rule:** for every UTC hour of every day in the window, one 5-second slice at a random minute (0-59) and second
  (2-50), numpy seed 20261225. Uniform in time, so trades are represented in proportion to actual flow.

## PRE-REGISTRATION (written 2026-12-25 07:16Z, before any outcome was joined; one combo's result was seen in an API probe)
- **Dev** = trades 2026-11-09 00:00Z .. 2026-12-06 23:59Z (28 days). **SEALED** = trades 2026-12-07 .. 2026-12-24: only trade
  prices/sizes for pool sizing; legs, mids and results are NOT fetched.
- (07:19Z amendment, before any outcome join) Leg quotes pulled only for combos of 2-10 legs. A minute with no candle = quote
  unchanged (578 of 578 gaps checked: next open == previous close), so the last candle is carried forward exactly.
- Universe: KXMVE* trades, not block, `allowed_leg_misses` = 0, price 0.01-0.95, taker side YES (requester buys the combo,
  quoter ends up with NO). Taker-NO trades reported separately, no claim. One bet per distinct combo per slice (first trade).
- Class X (cross-game): all legs in distinct games (event-ticker suffix), all legs sports. Class S (same-game): two or more
  legs share a game. Class O: any non-sports leg. S and O are never priced by the plain product in a claim.
- Fair = product of leg mids (NO legs use 1 - mid) in the trade's minute. "Steady" = product at the lowest mids and at the
  highest mids of that minute within 2% of each other, every leg two-sided with spread <= 0.10. Strict sensitivity: all legs
  high == low.
- Fee to seller: 0.035*P*(1-P) per contract; 0 on KXMVECROSSCATEGORY0. Collateral = 1 - P + fee.
- **Trials (3, Bonferroni -> 98.33% intervals):**
  R1 primary: class X, >= 2 legs, steady, markup-only net EV (P - fee - fair)/collateral >= 1.0%.
  R2: class X, >= 3 legs, every combo (no markup filter, no steadiness filter).
  R3: class S, every combo.
- Metric: realised ROI = (P - fee - payout)/collateral, equal $1 collateral per bet. Interval: bootstrap over game-days
  (cluster = ET date of the combo's last leg), 10,000 draws, seed 1.
- **Control:** the same bets with the payout replaced by fair (markup alone). Realised minus control = luck + adverse selection.
- **LEAD** if R1 realised CI lower bound > 0 AND control CI lower > 0 AND both halves of dev > 0 AND no single game-day gives
  > 50% of the P&L. **KILL** if R1 realised point <= 0 or control CI lower <= 0, or if the flow is not winnable (step d).
  **NEEDS FORWARD LOGGER** if the control is > 0 but the realised interval crosses 0.
- Power, stated in advance: the realised ROI of 28 clustered days is dominated by which favourites win; a null simulation
  from leg mids (no outcomes) gives the detectable size and is recorded below before outcomes are joined.
- Executable version: at the historical price somebody else won. We must undercut by >= 1 tick ($0.001), so every claim is
  also shown at P - 0.001.

### Added 07:24Z, still before any outcome join (prices only so far)
- **Power (scripts/combo_analyze.py power, first 37 slices):** drawing leg outcomes from their mids, the realised ROI of
  R2-size samples has SD ~3% per $ collateral with ~900 bets, against a markup-only EV of ~0.2-0.5%. Realised P&L over 28
  days therefore cannot confirm an edge of the size the markup implies. It can only rule out a large loss or a large gain.
- **Secondary test with more power: markout.** Re-price the same legs 15 minutes after the trade (exact carry-forward quotes)
  and compute seller EV against that later fair. Control EV minus markout EV = adverse selection. A one-sided book is
  priced at (bid+1)/2 or ask/2; an empty book drops the combo (count reported). If markout EV CI lower <= 0 for R1 the
  "markup" is stale or biased mids, not income -> KILL.
- **Growth check (decides usefulness for a $460 account):** per-bet Kelly growth = EV^2 / (2 * P/(1-P)); report the number of
  independent bets needed to double.

## SIDE FINDING (07:25Z): Kalshi pays BUYERS back on 5+ leg combos that miss by one -- Sports Combo Credit Program
- Source: CFTC self-certification dated 2026-12-11, https://www.cftc.gov/filings/orgrules/rules12102667947.pdf (read in full).
  Effective on Exchange notice, no earlier than 12-23/24-2026, through 2027-06-01.
- Terms: on a **Designated Day** (published >= 24 h ahead, 00:00-24:00 ET), buy a combo of >= 5 legs, every leg from a game
  played that day in the designated league (NFL / NBA / NCAAF / NCAAB), bought before the earliest game starts, never sold.
  If **exactly one leg loses**, Kalshi credits the price paid (ex fees), max $25. One credit per person per day, applied to the
  earliest-placed qualifying combo. Self-clearing (direct) members only. Several legs from one game are allowed. No opt-in, credits do not expire.
- EV from our sampled executed prices (scripts/combo_credit_ev.py, class X combos in those leagues, prices + leg mids only,
  partial sample of 398 combos / 27 days): at price 0.20-0.60 the buyer's EV goes from -7% to -10% without the credit to about **+30%
  per $ staked with it**. Five cross-game legs at ~0.80 each: price ~0.34, P(win) 0.33, P(exactly one loses) 0.41, EV about +$8 per $25.
- NOT verified: whether any Designated Day has been announced, and the Daily Maximum on it (kalshi.com/regulatory/notices returns
  429 to scripts, not bypassed). The user has to look at that page while logged in. Structures built so that exactly one leg
  must lose (for example over-low plus under-high in one game) would raise EV but could be ruled "abuse of the Program" (section 7),
  so they are not proposed.

## Results step a-c, prices only (written 09:15Z, before the outcome join)
- Dev pull complete: 672 slices, 664 with combo trades, 59,958 bets (31,173 cross-game X, 25,124 same-game S, 3,661 other),
  14,261 steady X with exact same-minute mids (results/combo_seller/markup.txt, power.txt).
- **Pool** (combo_size.py): dev 2.76M combo trades/day [2.60M, 2.92M], buyer premium $63M/day [$57M, $70M], seller collateral
  $2.0B/day; 12-07..12-24 (prices only, 120 slices): 2.97M/day, $55M/day. About 57-61 combo trades/s at 00-02Z.
- **Buyer markup, cross-game:** price over product of mids +2.42% [+2.28, +2.56] (payout-weighted), median +3.5%; by legs 2: +1.5%,
  3: +2.0%, 4: +2.7%, 5: +3.3%, 6: +3.9%, 8: +5.7%, 10: +7.3% (all with intervals in markup.txt). It grows with legs, as in Moshrefi.
- **But per $ of seller collateral, after the maker fee, that is only +0.144% [+0.073, +0.215]; undercutting by one $0.001 tick
  leaves +0.015% [-0.057, +0.085] = nothing.** Mechanism: a 3% markup on a $0.125 combo is $0.004, and the seller locks $0.875.
- Full-sample power: R1 867 bets, SD of realised ROI 8.6% (detectable ~28%); all steady X SD 1.9% (detectable ~6%).

## Results step c: outcomes (dev only; results/combo_seller/outcome.txt, outcome_dev.json)
| Rule | bets / game-days | realised ROI per $ collateral, 95% | 98.33% | control (markup only) |
|---|---|---|---|---|
| R1 cross-game, steady, markup EV >= 1% | 867 / 31 | -3.65% [-19.9, +14.3] | [-23.0, +17.9] | +2.40% [+2.09, +2.94] |
| R2 cross-game, >= 3 legs, all | 25,850 / 37 | +0.69% [-2.3, +3.0] | [-3.0, +3.3] | +0.34% [+0.29, +0.40] (20,344 quoted) |
| R3 same-game, all | 25,124 / 35 | +1.71% [-0.49, +3.99] | [-0.97, +4.46] | not valid (plain product, legs correlated) |
| all steady cross-game (not a trial) | 14,261 / 35 | +0.08% [-4.3, +3.9] | | +0.144% [+0.073, +0.215] |
- **The pre-registered KILL fires for R1** (realised point <= 0). By itself that number is weak evidence: with a true EV of +2.4% and
  SD 8.6% it would come out <= 0 about 39% of the time. My kill rule was badly chosen: the power note already said the realised
  number could not carry it. The rule stands as written, R1 is not traded; NEEDS FORWARD LOGGER's condition is met as well.
- No trial's realised interval excludes zero. Realised minus control crosses zero everywhere.

## Markout (secondary test named before the join; results/combo_seller/markout.txt)
- R1 pooled PASSED: +1.61% [+0.59, +2.90] at +15 min, one tick better +1.40% [+0.38, +2.68]. About two thirds of the markup survives.
- Split by leg spread (POST HOC): all legs <= 2c: +0.35% [-0.89, +1.70] (573 bets, adverse selection 1.65 pts: those mids were stale).
  A leg wider than 2c: +4.09% [+2.57, +5.83] (293 bets, both halves > 0), realised +3.5% [-9.5, +19.7]. Unresolved: on a wide leg the
  mid may simply not be fair, and 15 minutes later it is the same unfair mid. A markout cannot see that.
- Seller cannot lock it in: before the fee, buyers pay 0.26% of collateral LESS than the product of the leg asks (all steady X),
  R1 +0.07% [-0.11, +0.24], R1-wide -0.34% [-0.76, +0.07]; after the maker fee every group is negative.
- R1-type flow is large and small-ticket: ~22k trades/day, median collateral $23, 78% need <= $100. R1-wide ~7.5k/day.

## Step d: could this account win the flow?
- Allowed on paper: docs address "members", Basic tier affords 50 quotes/s, 72% of combo trades need <= $460 of collateral. Not proven:
  whether POST /communications/quotes accepts this account. Action Network (page 403, search summary only) says selling combos is institutional-only.
- Competition: Oddpool (2026-05-28, 270 test RFQs): 2.7-3.7 makers per combo RFQ, almost all quotes < 200 ms, RFQ median life 13 s.
  At an equal price the earliest quote fills, so a laptop has to be cheaper, not equal.
- One tick cheaper, average cross-game combo: +0.015% [-0.057, +0.085] equal-weighted; +0.146% [+0.041, +0.256] collateral-weighted.
- Collateral: a $0.125 combo locks $0.875; median hold 6 h. At +0.144% per turn full Kelly is ~1% of bankroll per bet, ~95,000 independent
  bets to double. Losses cluster: 154 R1 bets on NFL Sunday 11-15 lost 47% of collateral on average.
- **Win share is NOT measured.** Public data shows only the winning quote. It needs the authenticated `communications` feed.

## Critic pass (fresh critic, 09:15Z) -- corrections adopted, re-checked in critic_checks.txt
- Claim "seller dead because most markup is stale" was downgraded: I had left out the R1 markout pass, and my "0.94% below the leg asks" was
  mostly the maker fee. Both fixed above. Fee multiplier 0.5 comes from the changelog + the series fee_type; the fee page returned 429.
- Scope: mids are exact for 14,261 of 31,173 cross-game bets. Quoted non-steady ones show control +0.71% on unreliable mids, realised
  +0.73% [-1.5, +2.8]. Same-game needs a correlation model; not attempted.
- Credit claim accepted with changes (below).

## Combo credit (BUYER side), full dev sample (results/combo_seller/credit_ev.txt)
- 5-10 legs, cross-game, all games that ET day, price 0.20-0.60: 337 combos / 26 days. Model EV per $: -8.1% without the credit, +32.2% with
  it. The narrow interval [+31.8, +32.6] reflects price variation only. Realised proxy +17.6% [-9.4, +52.9], not distinguishable from zero.
  Exactly one leg lost 44.8% [35.5, 53.2] of the time vs 40.3% from mids; wins 24.2% vs 29.3%.
- One $25 combo at ~0.30: win +$56 (29%), one miss -$1.22 (40%), else -$26 (30%); mean +$8.1, SD $33. Pregame-only rows: same EV (critic).
- Conditions: a Designated Day must be announced (none verified), the maximum can be below $25, legs in the designated league, bought
  before the first game, no part sold, direct account. Kalshi can deny credits for undefined "abuse". Makers may reprice that day.

## Verdict
- **Seller: KILLED as pre-registered. No canary, no card.** Average cross-game flow pays ~0 after a one-tick undercut.
- **Open, not a lead yet: R1-wide** (cross-game, a leg spread > 2c, markup EV >= 1%). It was found after the fact. Cheapest honest test:
  score it once on the untouched 12-07..12-24 window (needs the user's yes and a new prereg using an outside fair price such as
  sportsbook lines for the wide legs). Only then a read-only authenticated RFQ logger that shadow-quotes and compares with the public trade.
- **Buyer: combo credit = conditional lead**, one combo per Designated Day, max loss ~$26 each.
- The 3 trials are NOT registered in edgelab (no combo dataset adapter there). The lead should add them to the family count.
- Sealed window 12-07..12-24: only prices/sizes read; legs, mids and results not fetched.

## Learnings

### Kalshi combo buyers overpay 2.4% versus leg mids but the seller earns only 0.14% of collateral
14,261 exact-minute cross-game combos, 11-09..12-06: markup +2.42% [+2.28, +2.56]; seller EV after fee +0.144% [+0.073, +0.215]
(results/combo_seller/markup.txt). Markups quoted on premium shrink by P/(1-P) on collateral. Always convert before getting excited.

### Combo buyers pay less than the product of the leg asks
-0.26% of collateral before fees (critic_checks.txt), so selling a combo and buying the legs at the ask loses money.

### Realised parlay P&L cannot confirm a small edge in a month
All-steady cross-game SD 1.9% over 28 days vs EV 0.14% (power.txt). Test markup and markout; do not make the realised sign a kill rule.

### Missing Kalshi 1-minute candles mean the quote did not change
578 of 578 gaps: next open == previous close. Carry-forward gives exact same-minute mids; batch endpoint takes 100 legs per call.

### Short random slices of /markets/trades sample the combo tape cheaply
672 five-second slices gave 107,449 combo trades in 145 MB, against ~61 GB for crawling listings.

### Kalshi refunds 5+ leg combos that miss by one leg on Designated Days
CFTC filing 2026-12-11, max $25 per person per day, through 2027-06-01; model EV about +32% of price, SD ~$33 per $25 combo.
