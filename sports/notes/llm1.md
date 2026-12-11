# llm1 -- model forecaster vs THIN Kalshi prices (builder notes, started 2026-12-04 20:15Z)

Pre-registration: `sports/notes/prereg_LLM1_thin_markets.md` (2026-12-03). Its success / kill criteria are NOT changed
here; this file only fixes the operational definitions the prereg left open, before any outcome exists (every market
in the universe is still open at sighting, so no outcome can have been seen).

Hard rules followed: no orders, no .env / launchd changes, no deploys, no git. Spend cap in this agent: $2.

## 1. Universe and "thin" -- fixed ex-ante (2026-12-04 ~20:25Z, before any forecast or settlement was looked at)

What I looked at before fixing these numbers: one snapshot of all open Kalshi events with nested markets
(GET /events?status=open&with_nested_markets=true, 2026-12-04 20:18Z: 20,144 events, 162,092 markets;
`sports/results/llm1/probe_markets.parquet`), i.e. categories, series names, 24h volume, open interest and quoted
spreads. No settlement, no price history, no forecast. The repo's prior (notes/smallmarket_calibration.md): median
Kalshi quoted spread 3-5c at >1k contracts/24h and 12-14c at zero 24h volume.

A market QUALIFIES at its first sighting by the scanner iff all of:
1. `status == active`, binary, and `close_time` is 1 to 21 days after the sighting timestamp.
2. Event category NOT in {Sports, Climate and Weather, Crypto}; series ticker not KXHIGH*/KXLOW* (weather) and not a
   15-min / hourly crypto series (covered by the Crypto exclusion).
3. NOT an asset-price-level market: series in Financials or Commodities whose ticker ends in `EVENT` (price at a
   time, e.g. KX10YRRATEEVENT, KXGOLDEVENT) or starts with a traded-asset root (10Y/30Y/2Y/5Y yields, FX pairs,
   INX/NASDAQ/DOW, gold/silver/copper/natgas/WTI/Brent/TTF, crypto roots). Reason, written before any outcome: these
   are priced by market makers off live spot feeds, not by retail "vibe" pricing (the prereg's origin), and an LLM
   without a live price feed has no information there; they are also ~half the 1-21 day non-sports stock
   (4,603 of 9,102 markets in the probe), so including them would spend most of the LLM budget where there is no
   hypothesis. **This is a universe restriction the prereg did not spell out -> lead to confirm** (the scanner logs
   the excluded counts so the choice is auditable; `--include-price-series` turns it off).
4. Two-sided book: `yes_bid >= 0.01` and `yes_ask <= 0.99` (so the prereg's "mid" exists) and
   `yes_ask - yes_bid <= 0.20` (a mid inside a 21c+ spread is not a price; without this cap a 1c/99c book scores
   mid = 0.50 and the paired-Brier criterion (2) would be won trivially).
5. **THIN: `volume_24h_fp <= 100` contracts AND `open_interest_fp <= 5,000` contracts at sighting.** 100 contracts in
   24 h is ~$50 of trading, a market few people are watching; OI <= 5,000 excludes markets where large positions
   already exist. (Snapshot counts for the alternatives are in section 2 so the lead can see the choice was not tuned
   on outcomes.)

Each qualifying market is forecast ONCE, at first sighting (dedupe on ticker in the log). Markets of one event are
forecast in ONE LLM call per sample (the prompt lists every qualifying market of the event; the answer has one line
per ticker), so ladders stay coherent and cost scales with events, not strikes. Clustering unit for every CI = event.

Paper bet (prereg, unchanged): for each forecast market, buy the side whose ask is at least fee/contract + 0.05 below
the model's probability for that side (YES: `p - yes_ask`; NO: `(1-p) - no_ask`; if both, the larger edge), 10
contracts, at the quote re-read right AFTER the forecast finishes (GET /markets?event_ticker=, ~1-2 min after the
forecast started). Taker fee = ceil(0.07 * fee_multiplier * C * P(1-P) to the cent) for the C=10 order (same formula as
`kalshi_exec.py fee_total`; fee_multiplier read from /series, default 1). P&L per $ = sum(payout - cost - fee) /
sum(cost + fee) (ratio of sums), event-clustered bootstrap. Brier baseline = mid of that post-forecast quote (falls
back to the sighting mid, flagged `mid_source`, if the post quote is one-sided). Any forecast whose newest news item is
later than the forecast timestamp gets `lookahead_ok=false` and no bet.

Order and backlog (ex-ante): within a run, events are forecast soonest-close first; a market is forecast only if first
sighted within the last 24 h (older sightings are counted as `stale_skipped`, never forecast later). On the first
production run the whole stock (~340 events) is sighted at once, so the daily cap decides how much of it is forecast;
the selection is by close time only, never by anything outcome-related.

## 2. Universe size (measured 2026-12-04 20:18-20:33Z; `scripts/llm1_log.py scan`, results/llm1/scan_*.jsonl)

| | markets | events |
|---|---|---|
| all open (GET /events, nested) | 162,092 | 20,144 |
| close in 1-21 d, not Sports/Weather/Crypto | 9,102 | -- |
| of which asset-price series (excluded, sec 1 item 3) | 4,603 | -- |
| **qualifying stock (thin, two-sided, spread <= 20c)** | **1,546-1,555** | **339-340** |
| by category: Economics / Financials (non-price) / Sci&Tech / Entertainment / Politics / Mentions / Elections | 589 / 407 / 217 / 165 / 129 / 35 / 4 | 126 / 84 / 37 / 48 / 40 / 2 / 3 |

Per-day FLOW (what the logger will actually forecast; first sightings), estimated from the snapshot, not yet measured
over a day: created in the last 24 h and qualifying now = 298 markets / 79 events (Friday, the heaviest creation day:
320 of 610 last-7-day creations); stock / mean days-in-window = ~158 markets / ~33 events per day; created in each of
the last 7 days and still qualifying = 610 markets / 152 events (~87 / ~22 per day, a lower bound: survivors only).
**Working range: ~90-300 markets/day, ~22-79 events/day, central ~160 markets / ~33 events per day.** The production
`scan.jsonl` (`new_sightings` per run) replaces this estimate after the first full day.
Snapshot alternatives (two-sided only, before the spread cap): v24 <= 0 & OI <= 500: 1,357 mk / 276 ev; v24 <= 100 &
OI <= 5,000: 2,090 / 392; v24 <= 1,000 & OI <= 20,000: 2,461 / 436 (tabulated 20:20Z from probe_markets.parquet; no outcome used).

## 3. Forecaster (`scripts/llm1_forecast.py`, reuses `sports/metaculus_bot` package mbot unchanged)

- Keys: none of ANTHROPIC_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY / ASKNEWS_* / METACULUS_TOKEN is set in the
  environment, ~/.zshrc, ~/.bash_profile, ~/.zprofile, ~/.config/*, sports/metaculus_bot/.env (absent) or
  ~/.claude/quant-kalshi/.env (only KALSHI_KEY_ID / KALSHI_PRIVATE_KEY_PATH). Checked names only, never values. A
  keychain probe was denied by the permission classifier; I did not retry it. The local `claude` CLI
  (/opt/homebrew/bin/claude, logged in through the user's subscription) works headless, so the LLM provider is
  `claudecli:<model>` = `claude -p --model M --output-format json --no-session-persistence --system-prompt <mbot SYSTEM>
  --tools "" --strict-mcp-config --setting-sources "" --disable-slash-commands --effort medium` run in an empty temp
  dir (overhead measured at ~640 input tokens per call; with the default settings it was ~30k). `--bare` does NOT work
  (it needs an API key: "Not logged in"). If the user later adds an API key, `--models anthropic:...` or
  `openrouter:...` uses mbot's own providers unchanged (needed for non-Claude model families).
- Research, once per event and shared by all samples: Google News RSS (free, keyless), 30-day lookback, 12 newest
  headlines with pubDate <= forecast timestamp (future/undated items dropped and counted), and headlines from or about
  prediction markets / odds blocked (`PM_BLOCK`, prior-art takeaway 2); plus mbot's official-data tools (FRED, BLS,
  BEA, Federal Register, AAA gas, TSA, ...) matched on the market text. Optional `--web-research claudecli:<model>`:
  one WebSearch brief per event (measured +$0.034/event; off by default).
- Prompt (`PROMPT_VERSION llm1-event-v1`, template hash logged): one call per sample covers every qualifying market of
  the event (title, YES outcome, rules_primary, common or per-market rules_secondary, close and expected settlement
  times, settlement sources); answer = one `TICKER: NN%` line each, parsed by regex. **The market price is not shown.**
- Ensemble: 5 independent samples cycling claude-opus-5-5, claude-sonnet-5-5 (3 Opus + 2 Sonnet), median per market
  (>= 2 valid samples), clip [0.02, 0.98] (mbot defaults), no extremizing. Logged per market: every sample, raw median,
  served model ids, CLI version, prompt + template hash, news count + newest pubDate, quotes at sighting and after the
  forecast, volume, OI, fee multiplier, the paper bet, and the p = mid rule's bet (always none by construction).
- Covariates logged for later PRE-REGISTERED cuts only (prior-art takeaway 4): open_time / created_time (market age),
  hours to close, |mid - 0.5|, news count.

## 4. Cost (measured 2026-12-04 20:27-20:35Z on 4 events / 9 markets; `results/llm1/events_costtest.jsonl`)

| event (markets) | cost (API list price, CLI `total_cost_usd`) | wall time |
|---|---|---|
| KXCBDTURKEY-26DEC10 (3) | $0.1073 | 80 s |
| KXAPRPOTUS-26DEC11 (4) | $0.1299 | 76 s |
| KXALBUMDEBUT-26DEC19-NIT (1) | $0.1099 | 84 s |
| KXCAPROP42V40-26DEC11 (1) + web brief | $0.1315 (brief $0.0345) | 99 s |
| **total** | **$0.4785** (+ ~$0.004 for two tiny CLI probes) | |

Per sample: Opus 5.5 $0.024-0.035 mean per event, Sonnet 5.5 $0.012-0.013; ~1.8-2.8k input and 0.4-1.2k output tokens.
**Per event (5 samples, brief excluded): $0.097-0.130 over 4 events, mean $0.111; per market ~$0.053 (9 markets / $0.4785).**
**Projected: central 33 events/day -> ~$3.7/day, ~$26/week; range 22-79 events/day -> $17-61/week** (+$0.034/event,
i.e. +31%, with the web brief). One-off: forecasting the whole first-day stock (340 events) would be ~$38; the daily cap
bounds it. Reaching the 150-settled-bet gate: 3 of 9 cost-test markets triggered a bet (tiny n), so at ~160
markets/day perhaps ~50 bets/day before settlement lags of 1-21 days -> the 150 gate plausibly within 1-3 weeks, i.e.
~$30-100 of LLM cost. **What the dollars mean:** these are API-list-price equivalents reported by the CLI; the calls
run on the user's Claude subscription, so they consume the weekly usage allowance rather than cash unless the
account bills extra usage. The lead must state this to the user before any scale run (money gate).

Cost-test forecasts (9 markets) are in `results/llm1/log_costtest.jsonl`, NOT in the trial log `log.jsonl`
(the production config had not been approved). Three would-be bets: YES 4c (model .14 vs mid .035, Turkey rate decision C250 contract),
NO 79c (approval-rating bracket, model .11 vs mid .235), NO 20c (album debut #1, model .50 vs mid .895 -- the model had
6 headlines and hedged to 0.5). That is the longshot / hedge-to-0.5 pattern prior-art takeaway 3 predicts; the scorer's
placebo diagnostic exists for exactly this.

## 5. Scorer + verdict (`scripts/llm1_score.py`)
Fetches settlements (GET /markets?tickers=, cached in results/llm1/settlements.json; status finalized/settled/determined
with result yes/no; anything else = void, excluded and counted). Primary = prereg verbatim: paired Brier(model - mid)
on all settled forecast markets and P&L/$ of settled paper bets, both with 10,000-draw bootstraps that resample whole
EVENTS; verdict PENDING (< 150 bets) / DEAD / PASS / CONTINUE / DEAD at 300. Secondary (printed to JSON, cannot pass
or kill): fixed blend w = 1/3 model + 2/3 mid vs mid; placebo = mid shrunk toward 0.5 by the model's average shrinkage
(computed from forecasts only) run through the same bet rule; MMC-style coefficient on logit(model) given logit(mid)
(cluster bootstrap); bets by side x price bucket. Trap checks: traps.check_no_lookahead (forecast < close),
check_epoch_seconds, news pubDate <= forecast. Output score_<date>.json carries `_sources` (path + sha256) and
`_generated_by`. Registered in edgelab: `llm1_thin_paper_fwd-454fd177` (family kalshi_llm_forecaster, bar p < .05).

## 6. Tests
`cd sports && ../.venv_quant/bin/python -m pytest tests/test_llm1.py -q` -> 48 passed (2026-12-04). Covers the universe
filter and its boundaries, fee rounding, the bet threshold, prompt (all contracts, rules, NO price), parser, median /
clip / min-valid, news date cap + PM block + dedupe, the CLI provider (fake subprocess: cost, tool stripping, errors,
timeout), logger rows (post-forecast quote, mid fallback, lookahead blocks the bet), refusal to run without a cap,
P&L, cluster bootstrap (whole-event resampling widens the CI), every verdict branch, and an end-to-end synthetic score.

## 7. Scheduling proposal for the lead (NOT installed; money gate first)
Hourly logger + daily scorer, both as user launchd agents. `claude` must be on PATH and the login keychain unlocked
(the CLI's OAuth credential): run one manual `run --max-events 1` from launchd first and check `log.jsonl`.
- `com.jonathanwang.quant-llm1-log`: StartCalendarInterval every hour at minute 17;
  ProgramArguments `/bin/bash -lc 'cd /Users/jonathanwang/.claude/quant-kalshi && .venv/bin/python scripts/llm1_log.py run
  --daily-cap-usd 6 --max-events 12'` (or the worktree path + ../.venv_quant if not deployed); EnvironmentVariables PATH
  `/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin`; StandardOut/ErrPath ~/.claude/quant-sports/logs/llm1_log.{out,err}.
  12 events x ~85 s ~= 17 min per run; launchd never overlaps one label. A $6/day cap ~= 50 events/day, ~$42/week
  (list-price equivalent); the user picks the number.
- `com.jonathanwang.quant-llm1-score`: daily 16:40 UTC, `scripts/llm1_score.py` (read-only GETs, $0).
- Install (after the user's yes): copy the two plists to ~/Library/LaunchAgents and
  `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.jonathanwang.quant-llm1-log.plist` (same for score).
  Deploy note: llm1_log.py imports `kx_throttle` (shared Kalshi throttle) and `../metaculus_bot/mbot`; a deploy to
  ~/.claude/quant-kalshi must copy sports/metaculus_bot too, or run from the worktree.

## 8. Prior art that changed the design (full note: `sports/notes/ml_prior_art.md`, written by a researcher subagent)
- Market price withheld from the prompt and prediction-market/odds headlines blocked (models shown a price copy it).
- Expect Brier(model) > Brier(mid): every market-withheld comparison found has the market ahead or tied (AIA 0.1258
  vs 0.1106; TimeSeek; Halawi .179 vs .149), while fixed blends beat the market (AIA w = 1/3: .106 vs .111). So prereg
  criterion (2) is the likeliest to fail. Not amended here (prereg is locked); the scorer logs the blend and an
  MMC-style test as SECONDARY. **Lead decision: pre-register an LLM1b (blend or MMC criterion) before outcomes arrive
  if that is the question worth answering.**
- LLMs hedge toward 0.5 and lean YES; the bet rule will mostly buy cheap sides, the worst Kalshi trade (takers -31.46%
  average; <= 10c contracts lose > 60%, Burgi-Deng-Whelan). Hence the placebo diagnostic and the side x price table.
- No published source shows an LLM profitable after fees on Kalshi/Polymarket; none measured markets this thin. Edges
  in the literature (0.003-0.011 Brier) are far below what 150-300 bets can resolve: only a large thin-market edge can
  pass. Prior for success: low.
- Several model FAMILIES (not only Claude) were what aggregation papers used; only Claude is reachable without a key.

## 9. Open decisions for the lead / user (nothing here was done)
1. Money gate: state ~$26/week (range $17-61; list-price equivalent, billed against the Claude subscription) and pick
   the daily cap before the first production run.
2. Confirm the asset-price-series exclusion (sec 1 item 3) as part of the LLM1 universe.
3. Decide whether to pre-register an LLM1b (fixed blend w = 1/3, or the MMC coefficient) before outcomes arrive; the
   prereg's criterion (2) is the one the literature says will fail.
4. Optional: an OPENROUTER_API_KEY would add non-Claude model families (mbot supports `openrouter:`), which the
   aggregation literature used; without it the ensemble is Claude-only.
5. Install the two launchd agents (sec 7) only after 1-2.
Side note: the full sports suite shows 2 failures in tests/test_bet.py (cmd_place maker sizing / NO-side price), which
also fail with test_llm1.py deselected -- pre-existing, unrelated to LLM1.

## Learnings

### Headless `claude -p` is a usable LLM provider when no API key exists, but strip its context first
With default settings one Haiku call carried ~30k cached input tokens (Claude Code system prompt, CLAUDE.md, MCP);
with `--system-prompt X --tools "" --strict-mcp-config --setting-sources "" --disable-slash-commands` and an empty cwd
it was ~640. `--bare` fails without an API key ("Not logged in"). `--output-format json` returns `total_cost_usd`
(API list price) and per-model usage, enough to log and cap spend. Source: sports/notes/llm1.md sec 3-4.

### LLM1 costs about $0.11 per Kalshi event, ~$26/week at the measured universe rate
5 samples (3 Opus 5.5 + 2 Sonnet 5.5, effort medium), one call per event covering all its markets: $0.097-0.130 per
event over 4 events, $0.053 per market; ~33 qualifying events/day (range 22-79) -> ~$26/week (range $17-61). These are
list-price equivalents billed against the subscription. Source: results/llm1/events_costtest.jsonl.

### The thin, two-sided, non-sports Kalshi universe is ~1,550 markets / ~340 events at any time
Defined at sighting: close 1-21 d, not Sports/Weather/Crypto, not asset-price series, yes_bid >= 1c, yes_ask <= 99c,
spread <= 20c, 24h volume <= 100, OI <= 5,000. Half of the 1-21 day non-sports stock (4,603 of 9,102) is asset-price
"EVENT" ladders (yields, FX, gold, indices) with zero volume and OI. Source: results/llm1/probe_markets.parquet,
scan_costtest.jsonl.

### Batch an event's strikes into one LLM call
Kalshi events are ladders/brackets; one prompt listing every qualifying market with `TICKER: NN%` answers keeps
strikes coherent and makes cost scale with events (~33/day) instead of markets (~160/day): about 5x fewer LLM calls.

### Prior art says score what the model adds to the price, not the model alone
Every market-withheld LLM comparison found has the market ahead or tied (AIA 0.1258 vs 0.1106; Halawi .179 vs .149);
fixed blends win (AIA w = 1/3: .106 vs .111). LLM1's criterion (2) Brier(model) < Brier(mid) is therefore the likely
failure; the blend / MMC test needs its own prereg. Source: sports/notes/ml_prior_art.md sec 0.

## 10. First launchd run (lead, 2026-12-04 20:42-~21:10Z; ~/.claude/quant-sports/results/llm1/log.jsonl)
- Works under launchd (claude CLI + keychain OK): 12 events, 32 markets, 29 paper bets, $1.41 list-price equivalent.
- Observation (forecasts vs prices only; NO outcomes seen): 21 of 29 bets buy the 2c side where the model says 0.2-0.84 and the mid
  is 0.015-0.025 or 0.985 (KX*ADS, KX*CC series). That is the prior-art failure mode (model hedges to 0.5 on markets whose resolution
  data the market already sees). Not changed mid-test: the prereg kill rule decides. At ~29 bets per 12 events the 150-bet LLM1 check
  arrives in days, and the LLM1b 300-market blend check soon after; a fast kill is a cheap answer.

## 11. VERDICT LLM1: DEAD (2026-12-09, ~/.claude/quant-sports/results/llm1/score_20261209.json)
- Pre-registered kill (prereg_LLM1_thin_markets.md line 16): at 150 settled, model Brier worse than mid -> dead. 153 settled
  paper bets / 233 settled forecast markets / 68 events (lookahead_flagged 0, void 0).
- Paired Brier model - mid +0.111 [97.5% event-clustered CI +0.052, +0.180]: model 0.216 vs mid 0.105. The market's own
  price is about twice as accurate as the 5-model ensemble with the price hidden.
- Paper P&L +$16.89 on $303.11 (+5.6% per $, CI -48.9% to +52.2%: not distinguishable). 85 bets at <= 10c lost $24.93 of
  $34.93 staked; the 'no 31-70c' bucket (+$27.47 on 17 bets) carries the positive point. No re-slicing (prereg line 17).
- LLM1b (blend 1/3 model + 2/3 mid) still PENDING: 233/300 settled, point +0.0095 [-0.0057, +0.025]. It needs no new
  LLM calls, so new forecasting is paused (state/llm1_forecast_stop; qs_job.sh llm1); llm1-score keeps scoring the 519
  logged forecasts until >= 300 settle.
- Lesson: with the price hidden, a general LLM ensemble is far worse calibrated than even thin Kalshi markets, mostly by
  putting 20-80% on outcomes the market prices at 1-3% (section 10). The disagreement was the model's error, not the
  market's. Retail 'vibe' pricing on thin markets is not where an LLM beats the crowd.

## 12. VERDICT LLM1b: DEAD (2026-12-11, score_20261211.json)
- Prereg (prereg_LLM1_thin_markets.md amendment): success = paired Brier(blend 1/3 model + 2/3 mid) < Brier(mid) with the 97.5%
  event-clustered CI excluding 0 after >= 300 settled forecast markets; kill = CI includes 0 or blend worse.
- 338 settled forecast markets / 86 events (first daily score past 300; 249 the day before): blend - mid -0.00009,
  97.5% CI [-0.0137, +0.0135] -> includes 0 -> DEAD (not distinguishable). LLM1 at the same date: model .194 vs mid .131,
  +0.064 [+0.016, +0.118] (still dead).
- Both arms dead. Forecasting already paused (state/llm1_forecast_stop); llm1-score still runs daily (harmless, $0).
- Lesson: even at a fixed 1/3 weight the LLM adds no information over a thin market's own price.
