# LLM1 -- does a model forecaster beat THIN Kalshi prices? (pre-registered 2026-12-03, before any data)

Origin: user 12-03 -- use what ML competitions and model progress teach to beat retail "vibe" pricing. The new ingredient vs
everything in FUND_BOOK is a MODEL forecast (the mbot pipeline built for Metaculus: news search + several LLMs + aggregation)
on low-attention markets. H1 (smallmarket_calibration.md) tested a static category bias; M3/Q003 tested mentions with base
rates; neither used a per-question model.

- Question: on thin, non-weather, non-sports, non-15-min-crypto Kalshi markets that settle within 1-21 days, is the mbot
  probability better than the market's, by enough to pay the taker fee?
- Design: FORWARD paper only. An LLM backtest on past markets is contaminated (the models may know the outcomes).
  Forecast each qualifying market once, at first sighting; log yes/no ask + bid, volume, open interest, timestamp, model
  versions, prompt hash. Paper bet: buy the side whose ask is below the model probability by >= taker fee + 5c, 10 contracts.
- Baseline: the market mid at forecast time (Brier), and P&L of the same rule with p = mid (= 0 minus fees).
- Success (both): (1) after >= 150 settled paper bets, mean P&L per $ > 0 with the 95% CI lower bound > 0, bootstrap
  CLUSTERED BY EVENT; (2) paired Brier(model) < Brier(mid) on all forecast markets, CI excludes 0.
- Kill: at 150 settled, CI upper bound < 0 OR model Brier worse than mid -> dead. At 300 settled, CI still crosses 0 ->
  "not distinguishable" -> dead. No re-slicing by category after the fact (any category cut = a new pre-registration).
- Traps: lookahead (forecast timestamp must precede every input; news search date-capped), settlement-rule mismatch (read
  each market's rules text into the prompt), duplicate strikes in one event (cluster), resolution by source display at the
  settlement minute (L-65a71eb9).
- Cost: LLM + news API spend capped and stated to the user before the first run (money gate); no real orders in LLM1.
- Owner/launch: after the weekly usage reset (12-04 ~12Z), one agent builds the logger + scorer from mbot; lead reviews.
