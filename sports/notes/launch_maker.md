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
