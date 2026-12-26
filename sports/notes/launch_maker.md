# launch_maker -- are newly launched Kalshi series mispriced in their first 48 hours, in general? (lead session, 2026-12-26)

**Why ask.** Two new products were mispriced for requesters right after launch (rain covers ~3.5 weeks, one-miss parlays ~27 h). Both were found after the fact. If it is general, a rule that works on
every new series would be worth more than any single one: ~50 new series a day appear. Prior against it: resting-order ("maker") ideas have failed in this fund 0 of 12 (STRATEGY_v2.md).

## PRE-REGISTRATION (2026-12-26T11:36Z; seen so far: series names, counts and volumes only (scripts/launch_maker_size.py), no price and no result)
- **Universe.** Series first seen in our daily snapshots 11-16..12-25 with a fixed period (hourly, daily, weekly, monthly), 321 series, 269 with markets. One-off / custom / annual series are left out: they settle early only when
  the answer is yes, so their settled set is biased. No parlays, no KXRFQ.
- **Dev** = launched 11-16..12-05 (73 series, 352 events, 209k contracts in markets listed in the first 48 h). **Held out** = launched 12-06..12-25 (20 series, 198 events, 337k contracts): prices, trades and results stay unread
  unless a dev trial passes; then it is scored once.
- **Trades.** Every non-block trade within 48 h of the series' first open time, in settled markets, YES price .02-.98. At most 50 contracts counted per trade (our size).
- **Bet = the resting side** of each trade, one cent worse than it traded (we would have to improve the price to be filled), no maker fee (all these series are plain `quadratic`), held to settlement.
- **Trials (2, 97.5% intervals):** LM1 all trades. LM2 only trades where the taker buys the side priced <= .20 (we sell the longshot).
- **Metric.** Total P&L / total collateral. Interval: bootstrap over settlement dates (ET), 10,000 draws, seed 1; the wider of that and a bootstrap over series counts.
- **Control.** The same series, trades 7 or more days after launch, same rule. A launch effect needs launch > control.
- **PASS dev** if lower bound > 0, mean >= +3% of collateral, mean above the control, >= 30 events on >= 10 dates, no event above 25% of the P&L. Pass -> held-out set once, same bar -> then a paper logger. **KILL** otherwise.
- **Also shown, no claim:** the taker's side after fee, by category, by period, without the hourly series.
- **Known weakness.** We only see trades that happened, so the resting side here includes the fastest quoters; the one-cent penalty is a guess at that. A pass is therefore only a reason to log forward.

## RESULT (2026-12-26T12:35Z): KILLED on dev (results/launch_maker/score.txt). Held-out launches stay unread.
| Trial | trades / events / dates | ROI on collateral, 97.5% | same series 7+ days later |
|---|---|---|---|
| LM1 resting side, all trades | 1,349 / 80 / 19 | -28.4% [-55.6, +5.6] | -10.3% [-22.1, +0.1] |
| LM2 selling the longshot (taker pays <= .20) | 137 / 20 / 8 | -5.9% [-57.1, +15.5] | -4.1% [-14.8, +7.8] |
- Both means are negative; the bar was +3% with a positive lower bound. LM2 also misses the 30-event floor.
- The first 48 hours do not show a general gift to whoever rests orders. The loss is mostly ONE evening: three international temperature events of 12-18 (Hong Kong low, Edinburgh low, Tokyo high) are $1,504 of the $2,100;
  without them -11.4%. Those takers did what ILOCK-F already logs (weather already observed or nearly so). The taker side after fee was +18.4% [-7.5, +41.0], not distinguishable from zero.
- Real size of the opportunity: $7,405 of collateral at 50 contracts a trade over 54 series and 48 h each. Even a good margin on that is tens of dollars a month.
- So "new products are mispriced at launch" holds only for the two cases where a quoting program had a specific error (rain model, forgotten miss). The useful habit is to read the rules of a new payout type on day one and compute fair value, not to trade every launch.
- Data check: trades add up to the listed volume in 4,343 of 4,343 markets. 2 trials, not in edgelab (no adapter).

## Slip: another test's reserved days were in the comparison group
- The "7+ days later" group first included ILOCK's sealed days 12-23 and 12-24, ILOCK-F's forward day 12-25 (international temperatures) and RMAX's sealed wind weeks (12-20, 12-27): 280 markets, 1,326 trades. What was shown: pooled resting-side and taker-side ROI
  (taker +2.1% [-6.6, +13.0] over all weather series), split by hours to close and price. No ILOCK or RMAX rule was scored on them, and ILOCK-F's rule was frozen on 12-25 before this. Rows deleted, results above are without them; the two trials did not change.
- Fix: `scripts/reserved.py` lists reserved windows in code with tests, and both of tonight's scripts drop them. Any new broad scan has to call it.
