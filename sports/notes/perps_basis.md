# perps_basis -- Kalshi perpetual futures: carry, venue gaps, off-hours stock perps (agent perps_basis, started 2026-12-25)

Question: does any Kalshi-perp trade survive real costs at ~$500-1,000 of TOTAL capital, unlevered (1x or less, fully collateralised),
and beat holding SPY with the same capital? Ideas: A funding carry, B cross-venue gaps, C single-stock perps off-hours, D perp vs event markets.
No P&L has been computed at the time this header was written. The pre-registration goes in section 3 before any P&L.

## 1. Public vs authenticated (docs saved in results/perps_basis/docs/)
Public, no key (host external-api-read.kalshi.com/trade-api/v2/margin): /markets, /markets/{t}/candlesticks (1/60/1440-min bars with BID and ASK OHLC,
volume, OI; max 5,000 bars per call), /markets/{t}/orderbook, /markets/trades, /funding_rates/historical, /funding_rates/estimate,
/funding_rates/premium_index (1 h per call), /markets/schedules, /corporate_actions, /risk_parameters. Verified by GET 2026-12-25 07:14-07:18Z.
Needs login (not used): own fee tier, balances, orders, funding payments, dividend payments, websocket.

### Terms that matter (source)
- Funding (help.kalshi.com/en/articles/19008083): premium = [max(0, impact bid - ref) - max(0, ref - impact ask)]/ref, impact size $1,000, sampled each
  second, averaged over the period. NO interest-rate leg. Positive = longs pay shorts. Deadband/cap per event: crypto hard 1 bp / 2%; index hard 0.2 bp;
  stocks+ETFs SOFT 0.2 bp; metals hard 0.2 bp; FX hard 0.05 bp; energy hard $0.0001 per contract, cap $0.01.
  Times ET: crypto 00/08/16; index+stocks 16; metals 10; energy 14:30; FX 11.
- Fees (CFTC filing rules12152670681, 2026-12-15, saved in results/perps_basis/filings/; retail = FCM schedule via Kalshi Prime, tier 0, on notional, per side):
  crypto 12 bps taker / 2 maker; metals + index 0.72 / 0.12; energy 2.4 / 0.4; FX 1.68 / 0.28;
  single-stock/ETF ("Security Futures Product") perps: exchange fee WAIVED for FCM customers until further notice. An FCM may add its own commission (unverified).
- Interest (help.kalshi.com/en/articles/19008065 and 13823847, "updated this week" on 2026-12-25): 3.65% APY on perps cash; 7% on cash backing open positions,
  full only if position >= 1.5x that cash, else on position/1.5. So a 1x position on capital C: 7% on 0.667C (+3.65% on the rest) = 5.88%.
  Program can end any time; hard end 2027-08-28 or $7M paid. US users approved for perps.
- Dividends: stock/ETF perps pay/charge the cash dividend explicitly (docs corporate-actions.md). Index perps do not mention any dividend payment.
- Margin: max leverage 1.4-5x stocks, 10-12x index; customer owes any deficit after liquidation (help 15357594). At 1x long the loss is bounded by the notional.
- Hours ET: stocks/ETFs Sun 18:00 - Fri 17:00 with a 17:00-18:00 daily pause, closed weekends + NYSE holidays; index Sun 18:00 - Fri 17:00 no pause; crypto, gold, silver 24/7.

### Worked example of the funding sign and unit (scripts/perps_funding_check.py, run 2026-12-25 07:2xZ)
Mean per-second premium over the 23,400 s of 09:30-16:00 ET, then the deadband, reproduces the published print:
NVDA 12-08: 20303 x 1.694 / 23400 = 1.470 - 0.2 (soft) = 1.270 bp, published 1.270. SPY 12-08: 0.673 - 0.2 = 0.473, published 0.473.
US500 12-08: 21341 x -1.608 / 23400 = -1.467 (hard), published -1.467. So: decimal fraction per event, positive = perp above index = LONGS PAY,
and stock/index funding is computed on REGULAR HOURS ONLY (an overnight dislocation is never funded).
BTC 12-23 13:00Z: my mean 0.905 bp vs published 1.158 (same sign, crypto weights differ; docs say the public index is informational). Crypto is not traded here.

## 2. Census (scripts/perps_census.py, perps_funding_pull.py, perps_candles.py; results/perps_basis/)
- 2026-12-25 07:14Z: 151 perps, 150 active: 108 stocks/ETFs, 19 crypto, 9 FX, 6 energy, 6 metals, 3 indices.
- 24h volume: BTC $649M, ETH $358M, US Tech 100 $219M, US 500 $156M, gold $99M, INTC $47M, MU $32M. OI: BTC $23M, gold $15M, NVDA $5.9M, US 500 $5.2M.
- Funding history (funding.parquet, 15,386 prints): BTC/ETH/SOL/XRP from 06-03, other crypto 06-08..09-30, gold/silver 09-11, US 500 10-06, US Tech 100 10-14,
  first stocks 11-03/11-05, second batch 11-18, third 11-23, 12-14.
- Mean funding, annualised on notional, whole history to 12-24: BTC +8.6%, ETH -0.8%, XRP +7.6%, UNI +16.5%, SHIB -10.0%, WLD -11.0%, gold +9.5%, silver +7.2%,
  US 500 +3.1%, US Tech 100 +3.3%, SPY +0.6%, QQQ +0.7%, NVDA +2.0%, TSLA +2.5%, henry hub -92% (that is the futures roll, not free carry).
  51% of BTC and 73-88% of other-crypto prints are exactly zero (1 bp deadband).
- Dev-window stock-perp spreads (dev_hourly.parquet): median 9.6 bps overnight, 4.5 bps in regular hours; SPY 2.5 and QQQ 1.5 bps overnight.
  Books blow out for a few minutes around 16:00, 20:00 and 04:00 ET and during the 17:00-18:00 pause.

### Bounds that need no strategy test (scripts/perps_bounds.py -> results/perps_basis/bounds.csv)
- A1, delta-neutral carry (half the capital in the hedge asset, half as cash behind a 1x perp leg), ZERO trading cost, 5.88% interest on the perp half, return on
  TOTAL capital per year: UNI 11.2% (last 60 days 5.9%), gold 7.7%, BTC 7.2%, XRP 6.7%, silver 6.6%. Coins above 7% with NEGATIVE funding (WLD, SHIB, LTC, ADA)
  would need a short in the spot coin, which we cannot do unlevered. Even with perfect foresight of every print's sign only UNI and VVV pass 10%.
  FC1 (notes/trading_ways_survey.md, 2026-11-18) already killed this trade on Hyperliquid funding. -> A1 DEAD by bound.
- B, price gap: the period-average premium exceeded Kalshi's own 24 bp round-trip crypto taker fee in 0% of prints for 17 of 19 coins (UNI 1.2%, VVV 0.3%).
  That is an average over 8 h, not a same-instant quote, so it bounds a persistent gap, not a spike. -> B not worth a second account; not tested further.
- D: not picked (event ladders vs Deribit already covered by OT1/CB1; needs second-level quotes on both books).

## 3. PRE-REGISTRATION (PREREG-LOCKED 2026-12-25T07:32:52Z; written before any signal count, return or P&L was computed)
Disclosure of what I had seen: full-history mean funding to 12-24 for every perp (census above), dev-window spreads and volume by hour. No price return of any kind.
Data: Kalshi public 1-min bid/ask closes (dev_min.parquet). DEV = 2026-11-05 21:00Z .. 2026-12-09 22:00Z. SEALED = sessions opening 2026-12-09 18:00 ET ..
2027-01-29, not fetched (perps_candles.py refuses without --unseal); scored once, on the user's yes. Funding for 12-09..12-24 has been seen, so for A2 only
2026-12-28 onward is clean.
Capital = everything locked. Gross notional <= 1x capital in every trial. Three scored trials -> 98.33% day-clustered bootstrap CI (Bonferroni 3).
SPY hurdle for market-neutral trials = 10%/yr = 3.97 bps per trading day on total capital, collateral interest NOT credited (conservative).

**A2 (the "reverse" of A): hold the index through a fully collateralised 1x LONG KXSPYPERP instead of the SPY ETF.**
Why it could exist: Kalshi funding has no interest-rate leg, so longs do not pay the ~4% financing that futures embed, while the cash collateral earns 3.65%.
Measure: daily 15:55 -> 15:55 ET excess = perp mid return - funding + 3.65% interest - SPY ETF return (yfinance 5-min close, same minute). No SPY ex-date in dev.
Success: CI lower bound > 0 AND point >= +1%/yr. Kill: point <= 0. Replicate: QQQ. Sensitivity: 5.88% interest (7% program). Placebo: random start/end dates.
**C1: overnight overshoot in single-stock perps.** Night of day d: residual move M = move 21:00 -> 03:00 ET minus beta x US500 perp move (beta from hourly mids of prior dev
sessions, >= 80 hours). If |M| >= 75 bps and the spread at 03:00 <= 50 bps: fade at the 03:01 ask/bid, exit at the 10:00 ET bid/ask. Equal weight 1/max(K,5), hedge
net beta with US500 perp, scale to gross <= 1x. Stock fee 0, index 0.72 bps per side. A pick with no exit quote is booked at -1%.
Success: night net CI lower bound > 3.97 bps AND above the 95th percentile of the placebo (same number of random names, random direction, 200 draws). Kill: point <= 3.97 or below
the placebo p95. (21:00 start leaves out earnings, which land before 20:00 ET.)
**C2: ETF perp lags its index perp.** SPY~US500 and QQQ~USTECH100. Fair = trailing 1,440-min median of the log mid ratio, lagged one minute. If the gap after crossing BOTH
spreads is >= 3 bps, trade both legs at the NEXT minute's bid/ask (0.25x capital per leg), exit one minute after the mid gap crosses fair or after 240 min.
Success: day net CI lower bound > 3.97 bps AND above placebo p95 (random entry times and side, same rate). Kill: point <= 3.97.
"n < 30 picks/trades" = insufficient, not a result. Anything that passes goes to a fresh critic before it is called a lead.

## 4. DEV RESULTS (scored once each, no parameter was changed after the lock; caching was added to the scorer mid-run for speed, self-test re-passed)
Data check: dev_min.parquet 2,463,571 rows, 106 perps with quotes; 5 of the 111 requested were not listed yet (MRNA, NET, SNOW, SPOT, T).

| trial | n | result (98.33% day-clustered CI) | bar | verdict | file |
|---|---|---|---|---|---|
| A2 SPY via 1x long SPY perp | 21 days | **+1.74%/yr over the SPY ETF [+0.33, +3.20]** (basis +0.9 bp, funding -18.1 bp, interest +33.0 bp over 33 days) | LB > 0 and >= +1% | passes dev, see caveats | results/perps_basis/dev_A2.json |
| A2 replicate, QQQ | 21 days | +2.80%/yr [+0.06, +6.22] | same | same direction | dev_A2.json |
| C1 overnight fade | 253 picks / 20 nights | **-9.4 bps/night net [-42.3, +23.3]**; gross +7.6 [-29.7, +50.5]; placebo p95 +5.3, percentile 61 | > 3.97 and > placebo p95 | KILL (not distinguishable from random picks) | dev_C1.json, c1_picks.csv |
| C2 ETF perp vs index perp | 187 trades / 34 days | **-12.7 bps/day net [-29.1, -1.9]**; -2.3 bps per trade, 27% hit | > 3.97 | KILL | dev_C2.json, c2_trades.csv |
| A1 delta-neutral carry | bound | best zero-cost case UNI 11.2%, gold 7.7%, BTC 7.2% on total capital | 10%/yr | DEAD by bound | bounds.csv |

### What the A2 number rests on (dev_A2_extra.json)
- The market part is nearly nil: the perp tracked SPY to 0.97 bp a day. The excess is interest (assumed 3.65%) minus funding (about 2.0%/yr in dev).
  Break-even interest is 1.91%. With zero interest the trade LOSES 1.91%/yr [-3.32, -0.45].
- Dividends: the docs say stock perps credit the cash dividend. If the ETF perps did not, SPY falls to +0.64% [-0.77, +2.10], not distinguishable. I could not
  confirm it: QQQ went ex on 2026-12-21 ($1.181, yfinance) and /corporate_actions (scheduled + last 7 days, 29 notices) shows none for QQQ.
- The 7% rate is not safe to count on. The Klear program filing (filings/rules12162670834.txt) covers eligible contract participants clearing directly and pays on
  MAINTENANCE MARGIN. The help page describes a Kalshi Prime retail version. If only the ~20% initial margin earned 7%, blended = 4.32%, excess 2.41%.
- Registered placebo (random start/end, >= 5 days): SPY 5-95% = +0.17 to +3.47%/yr, positive in 97% of windows (these windows overlap, so that is not 97 independent wins).
- Not modelled: tax. The perp settles in cash daily and pays interest (ordinary income); an SPY holder defers gains. How ETF perps are taxed is unconfirmed.
- Size: 1.74% is about $17 a year on $1,000. It does not move the fund's goal (doubling), and it carries full SPY market risk.

## 4b. CORRECTIONS after the first scoring (use these numbers, not the table in section 4)
**Closed-session quotes (my bug).** Stock/ETF perps pause 17:00-18:00 ET but candles still print a few blown-out quotes then (1,226 rows). C2 "exited" on them
(-170 bp on 11-19 alone) and C1's hourly betas used them. Found by reading the worst rows. Post-hoc data fix, no parameter changed (`perps_score.py C1|C2 --open-only`):
| trial | first score | open-session only | verdict |
|---|---|---|---|
| C1 | -9.4 bps/night [-42.3, +23.3] | **-11.3 [-45.4, +22.5]**, gross +5.5 [-33.0, +49.5], 250 picks / 20 nights, placebo percentile 54.5 | KILL unchanged |
| C2 | -12.7 bps/day [-29.1, -1.9] | **-2.4 [-7.3, +3.7]**, -0.38 bp per trade, 186 trades / 29 days, 27% hit | KILL unchanged (upper bound below the 3.97 hurdle) |
Files: dev_C1_openonly.json, dev_C2_openonly.json. The largest C1 loss is real: short NVDA overnight 11-22, stock opened $167.04 on 11-23 vs $125.53 prior close (yfinance),
perp implied $166.45: -25% on that leg. Any single-name overnight short needs that gap in its max loss.

**A2 after a fresh critic (verdict: weakened, downgrade to open; numbers reproduced from raw rows).** I checked the two main points myself.
1. Interest: 3.65% was read on 12-25. In the dev window the fund's notes recorded 3.50% (notes/lx2_tail_no_carry.md:11, notes/boost_hedge.md:76), and that was the
   predictions-balance rate. At 3.50%: SPY **+1.59%/yr [+0.20, +3.02]**, QQQ +2.65 [-0.04, +6.01] (critic's recompute). Rule of thumb: excess = interest rate - 1.91%.
2. Dividends: my section 1 line is wrong for ETFs, or at least contested. The listing filing (filings/ptc11042642345.txt:1243-1246, Rule 14.27(a)) says ordinary
   dividends pass through the FUNDING RATE; the docs page says explicit cash. Evidence fits the filing: SPY funding -0.99/-5.56/-13.28 bp on 12-15..12-17 (sum -19.8)
   against a $2.337 dividend (~32 bp); QQQ -9.9 bp against ~18 bp. So ~55-62% was passed through. One event each. If typical, that costs an SPY long ~0.5%/yr.
3. The lower bound is fragile: below zero at 8 of 10 alternative mark minutes (critic), and from 11-18 on the excess is +0.72% [-0.9, +2.6] (critic's post-hoc split).
4. The CI treats interest as certain, and QQQ is not an independent replicate (same days, same assumed rate).
Disclosure: the critic's first query printed SPY perp mark prices for 12-10..12-24 (sealed); it reports using none. I then blanked post-dev marks in funding.parquet.

## 5. VERDICTS
- A1 funding carry: DEAD (bound). A2 index via perp: OPEN, not a lead: ~1-1.6%/yr = $11-16 a year per $1,000, before tax, with full SPY risk. No canary card.
- B cross-venue gaps: not worth testing further (8-h average premium never beat the 24 bp round-trip fee for 17 of 19 coins). Same-instant spikes were NOT tested.
- C overnight fade and twin lag: DEAD on dev. C around ex-dates: 2 events only; the mismatch is ~12 bp once a quarter, ~6 bp on total capital hedged, before spreads.
- D: not tested.
- No logger is needed: candles and funding are served back to each launch date. Only /corporate_actions forgets after 7 days.
- C1 power: night sd 62 bps, so resolving a true 10 bps edge against the 4 bps hurdle needs ~1,100 nights. Waiting does not fix it.
- Sealed window 12-09 -> 2027-01-29 untouched by any score. I recommend not spending it. If the user wants A2 settled: one GET of /corporate_actions around SPY's next
  ex-date (March 2027), or one Kalshi Prime statement showing the interest rate paid and any dividend credit.
- edgelab: not registered (its schema takes binary-payoff bets). Family = "perps", 3 scored trials (A2, C1, C2) + 1 bound; Bonferroni 3 applied.

## Learnings
### Kalshi perp funding has no interest leg, so 1x carry on it is capped near 7-8% a year
BTC +8.6%/yr on notional becomes 7.2% on total capital with interest credited and zero costs (bounds.csv). 1x collateral halves the rate before any fee.
### Kalshi stock-perp fees are waived but spreads are not
Exchange fee 0 for FCM customers until further notice (filing 2026-12-15), yet the median overnight spread is 9.6 bps and big movers are wider: C1 paid ~16 bps per pick.
### Kalshi perp candles print quotes while the market is closed
17:00-18:00 ET quotes on stock/ETF perps are not tradeable. They turned a -2.4 bps/day result into -12.7. Filter on /markets/schedules before scoring.
### ETF perp dividends appear to come through funding, only partly
SPY longs received ~20 bp of a ~32 bp dividend in December 2026; QQQ ~10 of ~18. One event each. Kalshi's docs page and its CFTC filing disagree on the mechanism.
### A tight CI can hide the assumption that carries the result
A2's basis noise is 1 bp a day, so the interval looks sharp, but +33 of its +16 bp net is an assumed interest rate read after the window.
### Exit code 0 on a pull that fetched 3 of 111 tickers
A mixed ticker list was not expanded. The pull now rejects unknown tickers and prints which ones came back empty.
