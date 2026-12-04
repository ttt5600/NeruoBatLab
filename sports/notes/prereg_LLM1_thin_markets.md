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

## Amendments 2026-12-04 ~21:30Z (lead; BEFORE any trial forecast was logged or any settlement looked at)
- Universe (agent's ex-ante definition, notes/llm1.md section 1, signed off): thin = 24h volume <= 100, OI <= 5,000, two-sided book
  with spread <= 20c, closes in 1-21 days; excluded Sports, Weather, Crypto AND asset-price series (yields, FX, gold, indices).
  Why the extra exclusion: those are priced off live market feeds by professional makers; a news-reading model has no plausible
  information edge there. Removes 4,603 of 9,102 open markets.
- LLM1b registered (second arm, same log, no extra LLM calls): p_blend = 1/3 model + 2/3 mid (fixed weight from prior art,
  notes/ml_prior_art.md; never re-fit). Question: does the model add information to the price? Success: paired Brier(blend) <
  Brier(mid) with the event-clustered 97.5% CI excluding 0 after >= 300 settled forecast markets. Kill: at 300 the CI includes 0 or
  the blend is worse. A pass does NOT license trading; a blend-based bet rule would need its own pre-registration (LLM1c).
- Family of 2 arms -> both LLM1 and LLM1b are judged at 97.5% intervals (tighter than the original 95%).
- Spend: Claude via `claude -p` on the user's subscription (not cash). Cap --daily-cap-usd 4 (list-price equivalent, ~35 events/day
  at the measured $0.111/event, ~= the measured new-event flow), --max-events 12 per hourly run.
