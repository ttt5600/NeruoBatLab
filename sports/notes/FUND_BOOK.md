# FUND BOOK -- master index of the prediction-market research fund (written 2026-10-29)

Every edge we have ever considered, how the fund is run, what runs live, how research is done, and what waits on the PM.
Numbers are copied from the file cited next to them; nothing here is new analysis. REPO IS PUBLIC: no brokerage
balances or positions appear here (they live only in gitignored private notes, which this book never quotes).

Citation keys: **[S]** STATE.md · **[H5]** notes/HANDOFF_2026-10-29.md · **[H4]** notes/HANDOFF_2026-10-25.md ·
**[EA]** notes/EDGES_AND_AGENTS.md · **[R]** notes/results.md · **[L:x]** lab/ledger.jsonl dataset x · **[LB]**
lab/lockbox.jsonl · **[Q]** QUESTIONS.md · **[FS]** `scripts/fund_stats.py report` run 2026-10-29 · **[FE]**
notes/fund_economics.md · **[FA]** notes/FUND_ARCHITECTURE.md · **[PL]** notes/promising_leads_2026-10-26.md.

---------------------------------------------------------------------------------------------------------------------
## 0. How to use this book

Start here after any /clear. Section 1 = the rules the PM set; 2 = what is running with money and how to stop it;
3 = the edge registry (every idea, one row each, grouped by status -- check section 3d before proposing anything,
it is the do-not-redo list); 4 = how a new idea becomes a trade; 5 = commands; 6 = lessons; 7 = what the user owes us.
Update this file (and EDGES_AND_AGENTS.md, which keeps the long-form detail) whenever a trial is scored or a status moves.

| What | Where |
|---|---|
| Session resume | `sports/STATE.md` (top blocks), latest `notes/HANDOFF_*.md` (now HANDOFF_2026-10-30.md) |
| Long-form registry (numbers, agent IDs, briefs) | `notes/EDGES_AND_AGENTS.md` |
| Every trial (371 rows) / sealed scores (15 rows) | `lab/ledger.jsonl` / `lab/lockbox.jsonl`; stocks: `lab/stocks_ledger.jsonl` (15) |
| Older trial ledgers | `lab/reports/prop_loop_ledger.jsonl`, `parlay_ledger.jsonl`, `pattern_confirm.jsonl`, `pattern_survivors.json` |
| Stats gate | `scripts/fund_stats.py` (report / verdict / families / flags / power) |
| Pre-registered questions | `QUESTIONS.md` (Q001-Q008), hub project `fund`, notes log `notes/FUND_NOTES.md` |
| Fund blueprint / economics / cycle | `notes/FUND_ARCHITECTURE.md`, `notes/fund_economics.md`, `notes/FUND_CYCLE.md` |
| Model internals | `notes/MODELS_GUIDE.md` |
| Sizing | `notes/risk.md`, `notes/kalshi_sizing.md` |
| **Edge math standard (binding, protocol rule 8)** | `notes/EDGE_MATH.md` (12-step table + worked math per edge) via `scripts/edge_math.py`; playbook `notes/TRADING_PRINCIPLES.md`; situational factors tested/untested `notes/SITUATIONAL_FACTORS.md` |
| Venues | `notes/venues.md`, `notes/venue_expansion.md`, `notes/soft_venues.md` |
| Deployed code (launchd can't read ~/Desktop) | `~/.claude/quant-kalshi/` (own venv; redeploy with `scripts/install_*.sh`) |
| Daily brief output | `notes/briefs/brief_YYYY-MM-DD.md` |
| Private (gitignored, never copy numbers out) | notes/private_account.md, robinhood_snapshot.md, robinhood_strategies_private.md, thesis_v2_private.md |

---------------------------------------------------------------------------------------------------------------------
## 1. Fund mandate & management

**AGENT AUTHORITY 10-29 (user):** run pre-registered tests (sealed + paper) without asking; deposits, real-money caps and putting a NEW edge live stay the user's.

**LONG-RUN GOAL 10-29 (user):** ~$400k over time. Reality check given (session 10-29): today's edges are capacity-capped (~$150-300/month even at $5k; profit = edge x absorbable volume, not % of capital); compounding only works with edges that absorb capital. Path: prove live -> add income-funded capital as edges prove capacity -> find capacity-rich edges (LIP market making, more venues, options/volatility). Never via over-Kelly risk or the leveraged brokerage account.

**CAPITAL DECISION 10-29 (user):** no new deposits yet; current ~$50 Kalshi + ~$60 IBKR = small-stakes live test of E1/E2 + E5; scale only after forward results pass the gates below.


| Item | Rule (source) |
|---|---|
| Goal | Double a $1-2k UNLEVERED bankroll in 12 months, proven live; scale capital only as verified qualified daily volume grows (~$140-280/day of 2%-edge bets) [S], [Q] |
| Base bankroll | $2,000 on Kalshi, user to deposit (NOT yet deposited as of 10-29) [S], [H5] |
| Unit | 1u = $50 (2.5% of $2k). Units = dollars at risk incl. fee (scripts/bet.py docstring) |
| Tier A (sealed pass: weather E1/E2/E4) | <= 1u per night total [S] |
| Tier B (paper lead with forward evidence) | <= 0.5u per bet [S]. E5 ForecastEx runs as Tier B [S] |
| Tier C (judgment) | <= 0.25u per bet, monthly C loss cap [S] |
| Loss stops | TWO separate systems: (a) bet.py manual tiers B+C: daily -3u, weekly -6u (1u = $50) [S]; (b) kalshi_exec.py weather executor: daily -5% / weekly -10% of its bankroll B ($400 -> $20 / $40; weekly writes KILL), code constants DAY_LOSS_FRAC/WEEK_LOSS_FRAC (clarified 11-02 after harness audit; no limits changed) |
| Capital gates | $2k -> **$5k** when tier-A live ROI stays inside the sealed CI ~60 days AND verified qualified volume > ~$250/day; -> **$10k** when a 2nd edge (LIP / Polymarket-US maker / ForecastEx weather) passes sealed + forward [S] |
| Funding | Never fund betting from the leveraged brokerage account [S], [H5] |
| Router | Every bet (API or phone) through `scripts/bet.py`; phone bets via `bet.py log-external` [S] |

**PM (user) decides:** sealed tests ("yes <name>"), real-money size and caps, .env changes, deposits/allocations,
going live on a new edge, spend on data/APIs. **Agents may:** read-only status/report commands, dev-only backtests
(pre-registered, ledgered), build paper loggers, self-approve cheap reversible questions (no money, no orders, no
sealed data) [Q], [notes/FUND_CYCLE.md hard rules]. Agents never place orders, touch .env, score sealed data, or
print account values [FUND_CYCLE.md rules 1-3].

**Kelly guidance.**
- General: fractional Kelly on the CONSERVATIVE edge, never the point estimate; f* = (p - c)/(1 - c); quarter Kelly
  default; daily stop 5% of B, weekly 10%; turn a strategy off if live CLV/ROI after 200 bets is below the sealed CI
  [notes/risk.md].
- Weather E1/E2: confidence-based sizing NOT adopted -- price already carries the confidence; YES hits ~0.69x the
  NO-ask-implied rate (sealed 0.665); quarter Kelly at the 80% LCB = ~4.4% of B per pick, flat; the lever is unit size +
  maker [notes/kalshi_sizing.md].
- Weather maker capacity: above ~$75/pick adverse selection eats the gain; maker ceiling ~$144/month at plan ROI [FE].
- E5 ForecastEx: half-Kelly on the LCB ~5% per pick; liquidity (~29 contracts/pick) binds before Kelly does [H5]. Derivation (session 10-29): mean cost 0.898 + $0.01 fee -> b = 0.092/0.908 = 0.101; sealed win rate 0.954 (10/219 losses) -> full Kelly ~0.50; at the Wilson 95% LCB p = 0.918 -> f* = (0.101*0.918 - 0.082)/0.101 = ~0.11 -> half ~5%. Per-night total cap still needed (same-night weather picks are correlated). **Correction 10-29 (notes/EDGE_MATH.md):** the lockbox mean_cost .8977 already includes the $0.01 fee, so c = .8977, f*(LCB) = .198, half 9.9%, quarter 5.0%; the 5% pick cap and ~$26 liquidity bind either way.

---------------------------------------------------------------------------------------------------------------------
## 2. Live operations

### 2.1 Venues / accounts
| Venue | Access | Status |
|---|---|---|
| Kalshi | API (Ed25519 key in ~/.claude/quant-kalshi/keys; user-owned) | LIVE: weather executor E1/E2 taker. Account ~$49.7 on 10-29 [H5]. NBA markets sit on a separate shard ("insufficient_shard_balance") -> `bet.py shards`, `bet.py allocate 0=70 3=30 --confirm` after the $2k deposit [S], [H5] |
| IBKR ForecastEx | IB Gateway 10.50 + IBC 3.24.2 in ~/ibkr, launchd `com.jonathanwang.ibc-gateway`; `FX_BACKEND=tws` (ib_async); password from Keychain item `fund-ibkr` | LIVE E5 since 10-28/29. Logged in 10-29 09:54; gateway must stay running (minimized); auto-restarts nightly 11:45 PM without 2FA; **weekly re-auth (Sunday, IBKR Mobile)**. Old Client Portal Gateway (port 5050) retired [S], notes/ibkr_ibc_setup.md |
| Polymarket US | `scripts/polymarket_us.py` / `scripts/venues/` client: read-only works; trading gated by `--live` + user API key | read-only; F4 paper logger [EA], notes/venue_expansion.md |
| Robinhood | robinhood-trading MCP lives in peer session `connect-robinhood-mcp`; agent trades ONLY the empty agentic account; main + Roth read-only (even review_* forbidden) | NO event-contract API (its event contracts route to Kalshi/ForecastEx; manual only) [S], [EA s6], notes/venues.md |
| Sportsbooks | manual only (no API; automating breaks ToS); CA has no legal books; Bovada refused (offshore) | E3 soccer not tradeable from CA [S] |

### 2.2 launchd agents (all from ~/Library/LaunchAgents; deployed copy ~/.claude/quant-kalshi; loaded = `launchctl list`, 10-29)
| Label (com.jonathanwang.*) | What | Cadence | Report / check |
|---|---|---|---|
| quant-kalshi-paper | `kalshi_paper.py tick` (E1/E2 picks 22:00-23:59 city-local, 24 cities) then `kalshi_exec.py run --live` (REAL $) | hourly :03 | `kalshi_exec.py status`; `kalshi_paper.py report` |
| quant-forecastex-exec | `forecastex_exec.py run --live` (E5 LIVE, maker at best bid) | 5 min | `forecastex_exec.py status` |
| quant-forecastex-paper | FX1-fwd paper on public bid/ask + Q008 econ | 5 min | `forecastex_paper.py report` |
| quant-forecastex-live | old per-pick live script (other session) | 5 min | **plist present, NOT loaded** (stopped 10-29) [H5] |
| ibc-gateway | `~/ibkr/gatewaystartmacos.sh -inline` (IB Gateway via IBC) | hourly :07 | port 4001 up / ForecastEx status |
| quant-fund-brief | `fund_brief.py` daily PM brief -> notes/briefs/ | 07:30 daily | read the brief |
| quant-lip-paper | L40 LIP paper quotes (no orders) -- KILLED 10-29 (weather LIP removed); still loaded, idle | 60 s | `lip_paper.py report` |
| quant-lip-paper-b | L40b non-weather LIP paper (300 tickers, seed 4040; window 10-30..11-09; notes/kalshi_lip_b.md) | 60 s | `lip_paper_b.py report` |
| quant-nba-open-totals | L32 forward + Q004 pick_tight | 10 min | `nba_open_totals.py report` |
| quant-open-lines | NHL/NFL open-line loggers + Q004 | 15 min | `open_lines_logger.py report --league nhl\|nfl` |
| quant-kalshi-wx-monthly | L39 monthly rain/snow paper (decides 22:00 local, last 7 days of month) | hourly :05 | `kalshi_wx_monthly_logger.py report` |
| quant-pmus-weather-paper | F4 Polymarket US weather paper + same-pick Kalshi price | 5 min | `pmus_weather_paper.py report` |
| quant-live-board | NBA/NFL/NHL live board recorder (no orders) | 30 s | `live_board.py show\|report`; `lb <team>` |
| quant-nba-midgame | L37 mid-game recorder (sealed FAIL; calibration only) | 90 s | `nba_midgame_scan.py report` |
| quant-nba-bigleads | L28 logger | 2 min | **plist present, NOT loaded** (L28 dead) [S] |
| quant-live-signals | F2 NFL pre-kickoff rain -> totals paper | 15 min | `live_signals.py report` |
| quant-gap-logger | F3 Kalshi vs Pinnacle game gaps | 2 min | `gap_logger.py report` |
| quant-thesis-tracker | F6/F7 thesis v1/v2 baskets | weekdays 17:30 (+ 08:00 catch-up [H4]) | `thesis_tracker.py report` |
| quant-paper-step | separate 60/40 paper-journal project (`~/.claude/quant-paper/launch.py`) | weekdays 14:30 | its own journal |
| quant-sports-{early-form,l32b,props,ticket,q017,digest} | game-day paper loggers (F1, L32b, prop ladders, ticket, Q017) + headless digest; deployed copy ~/.claude/quant-sports (added 11-01) | 600 s (08:00-22:00 PT; q017 24 h) / digest 09:00 + 23:30 | notes/HARNESS.md; `scripts/qs_stop.sh` pauses all |

All report commands run as `cd ~/.claude/quant-kalshi && .venv/bin/python scripts/<x>.py ...`.

### 2.3 Executors + caps (.env key NAMES only; values are the user's)
- **Kalshi** (`~/.claude/quant-kalshi/.env`): `EXEC_ENV`, `EXEC_MODE`, `KALSHI_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH`,
  `KALSHI_BANKROLL_USD`, `KALSHI_MAX_CONTRACTS`, `KALSHI_MAX_ORDER_USD`, `KALSHI_MAX_DAILY_USD`, `KALSHI_MAX_OPEN_USD`;
  not yet set: `KALSHI_EXEC_STYLE=maker` (E4) or `KALSHI_AB=1` (A/B). Current sizing per [H5]: bankroll setting 400,
  3 contracts, $30/day, $40 open; loss stops 24h -$20 / 7d -$40 [S 10-27]. Taker.
- **ForecastEx**: `FX_BACKEND` (tws), `FX_MAX_ORDER_USD`, `FX_MAX_CONTRACTS`, `FX_MAX_DAILY_USD`,
  `FX_EXEC_LOSS_STOP_USD`, `FX_ALLOW_LIVE_ACCOUNT`, `FX_AUTO_CONFIRM`, `IBKR_MODE`, `IBKR_API_BASE`, `IBKR_ACCOUNT_ID`.
  Caps raised by user 10-29: $15/order, 20 contracts, $100/day, loss stop -$30 (backup .env.bak-2026-10-29) [S].
  TWS contract date = EVENT day (fixed, commit 7e31e02).
- Backups of every .env change sit next to it as `.env.bak-<date>[-tag]` [S].

### 2.4 Maintenance checklist
- **Daily (morning):** read `notes/briefs/` brief; `kalshi_exec.py status` (fills, KILL, errors); `forecastex_exec.py
  status`; confirm IB Gateway alive; `bet.py pnl`; glance at `lip_paper.py report` (until 11-08).
- **Game nights:** `lb <team>` / `live_board.py show` (decision support only); `nba_tonight_sheet.py` for the card.
- **Tuesdays:** `nfl_ingame_fade.py interim` (F1, descriptive only, until 11-30).
- **Weekly:** Sunday IBKR Mobile approval for IBC; `fund_stats.py report`; `launchctl list | grep quant` (16 expected
  loaded incl. ibc-gateway); check disk space.
- **After any code edit:** redeploy with the matching `scripts/install_*_agent.sh`, then a status run.

### 2.5 Emergency stop
1. `touch ~/.claude/quant-kalshi/KILL` -- halts the Kalshi executor and the ForecastEx executor (shared KILL) [S].
2. Unload: `launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.jonathanwang.quant-kalshi-paper.plist` and
   `.../com.jonathanwang.quant-forecastex-exec.plist` (re-enable with `launchctl bootstrap gui/$(id -u) <plist>`).
3. Cancel resting orders: `bet.py cancel --all` (Kalshi); ForecastEx orders are DAY / cancelled at cutoff by the executor.

---------------------------------------------------------------------------------------------------------------------
## 3. EDGE REGISTRY

**11-05: what to actually bet now (tiers A/B/C, stakes, pre-set kills) -> notes/ACT_LIST.md.**

Status words: PASSED SEALED = dev pass then one-shot sealed pass on the user's yes (the only real edges). PAPER = running
forward, no money. LEAD = dev/descriptive signal not past the bar, or awaiting a PM decision. DEAD = failed; do not
redo without a new mechanism. "dev" = development-period backtest; "sealed" = lockbox, scored once.

### 3a. PASSED SEALED -- live or ready (5)
| ID | Edge | Mechanism | Evidence | Status | Files |
|---|---|---|---|---|---|
| E1 | Kalshi daily-high temp consensus-reject, orig 7 cities: buy NO on brackets all 5 forecast models miss by >3F, ~22:00 local night before | stale far tails in a retail weather book; forecasts beat the price on brackets nobody models | sealed 2025Q3-2026Q4 +1.45% ROI, 1,844 bets, p<.0001 [LB], [EA]; fwd n 38 [FS] | **LIVE taker** since 10-22. E1+E2 live 59 settled 58-1, P&L -$0.67 (first loss 10-29, expected) [H5] | scripts/kalshi_paper.py, kalshi_exec.py, notes/go_live.md |
| E2 | X1 = same frozen rule on 17 more daily-high cities | same | sealed 2026-03..10 +0.78%, 2,464 bets, p .0047 [LB]; fwd n 91, -0.6%, p .66 [FS] | **LIVE** with E1 | scripts/wx_expand.py |
| E4 | E1/E2 executed as MAKER (post-only NO bid at mid, <= ask-1c, rest to close, no taker fallback) | weather charges takers only; saves spread + fee | sealed 4,308 picks: ROI +1.07% -> +2.22%, +30.6u [+26.2,+34.9] p<.001, fill 80% [LB], [R] | **LIVE since 10-29 ~11:00 PT**; 11-10 audit HOLDS: maker-only 39 fills 38-1 ROI +1.72% [-4.33,+6.11], underpowered (notes/e4_live_audit.md) (user "yes maker"; `KALSHI_EXEC_STYLE=maker`, backup .env.bak-2026-10-29-maker) [S] | scripts/kalshi_temp_maker.py, notes/kalshi_temp_maker.md |
| E3 | Soccer S12: best of B365/WH/bwin vs power-de-vigged Pinnacle pre-close, edge >=3%, price <10 | soft books lag the sharp book | sealed 2019-26 CLV +3.63%, ROI +8.71%, 2,004 bets, p .010 [LB] | **not tradeable from CA**; US-book version (L9) untested | scripts/soccer_fd.py |
| E5 | ForecastEx (IBKR) weather consensus-reject (WU settlement, different stations) | same tail mispricing on a thinner, independent venue | sealed PASS-UNDERPOWERED 10-28: 219 bets, 10 losses, +15.05u, ROI +6.9%, p .0004; last-trade prices, median 29/contract, below 500 floor [EA], [LB] | **STOP PROPOSED 11-10 (wave 5 audit + critic, notes/e5_forecastex_audit.md):** forecast is right (693 paper picks, 1.7% losses) but no executable channel is shown profitable -- ask exists on 6.9% of picks (n36 -8.5% [-25,+6]); maker fills adversely selected (6/6 losing station-days filled vs 0/200 unfilled days lost, p 7.4e-6 station-day; maker ROI -15% [-30,+2], not distinguishable from 0). Live: 1 fill, +$5.40. Awaiting user yes to unload exec. **11-12 FIX ATTEMPT FAILED (notes/e5_fix.md; IBKR reqHistoricalTicks = real FX tick tape):** losers sold through our bid 07:30-13:00 local on forecast updates while obs were still 3-17F away; F2 obs-cancel -10.8%/29 (too late), F3 lower bid worse (-14% -> -22%), F1 06:00 cutoff 3 fills 0 losses (n too small, ~$2/day). Kalshi proxy does not transfer (fills 67-77% vs FX ~8%). Untested: cancel on 06Z model runs narrowing the 3F margin. Recommendation unchanged: STOP | scripts/forecastex_exec.py, forecastex_wx.py, notes/forecastex_wx.md, forecastex_setup.md |

### 3b. PAPER / FORWARD TESTING (13) -- judge rule in the last column
| ID | Edge | Mechanism | Evidence | Judge rule | Files |
|---|---|---|---|---|---|
| KFG1 (11-22) | NFL team field-goals-made ladders (KXNFLFG): frozen model M1 vs Kalshi rungs, taker ~T-60; $2 live measurement fills via exp_exec | model prices the 2+/3+ rungs above Kalshi; about half the sealed profit is the league-wide ladder shape (placebo shuffled ladders earn +14%), not team info | dev +23% [-0.7,+47.3] n56 (n.d.); **SEALED wk 8-10 (user yes 12-17, scored once 12-18): 24 bets / 20 games, 15 won vs 11.44 implied, ROI +26.7%, insufficient n for a CI (< 30), placebo p85 (not a kill), CLV +0.17c [-0.67,+1.27] -> NOT DISTINGUISHABLE (n >= 50 bar unmet by design)**; forward paper 21 bets +22%; pooled dev+sealed+fwd 101 bets +23.6% [+4.4,+42.6] p .0071 (secondary; misses family bar 2.27e-3); exp_exec live 20 settled / 14 won / +$11.01 | forward judge at 100 bets (kalshi_fg_markets.md s5): pass = game-clustered CI lower > 0; kill = ROI CI upper < 0 after 60. Read CLV next to ROI (KSACK1 died with the same ROI-up / CLV-~0 signature) | notes/kalshi_fg_markets.md s5-6; results/kalshi_fg_markets/result_sealed.json |
| ~~PWLAG1 (12-05)~~ **DEAD 12-08** | PortWatch weekly chokepoint series (KXHORMUZWEEKLY, KXSUEZWEEKLY, KXBABELMANDEBWEEKLY, KXPANAMAWEEKLY, KXHORMUZPEAK): trade after the IMF PortWatch ArcGIS layer updates, before Kalshi reprices | release lag (P-2) | 12-01: layer lastEditDate 11:33:48Z, an existing sniper swept 11:56-12:06Z (50,026 ct, $6,264 net); prize per Tuesday $861 [90% CI 100, 2,062], window 26 min [19, 50] -- mostly timed from the sniper, ONE verified publication time, layer CDN-cached 1 h | edgelab pwlag1_portwatch_pubsnipe_fwd: sweep start minus first fresh (cache-busted) view on Tue 12-08; >= 2 min keeps it (paper), < 1 min kills | notes/release_lag.md, scripts/rlag_*.py, logger PID until 12-08 15:00Z |
|  | 12-08 decision (rlag_logger_score.py 2026-12-08): layer edit 13:18:09Z, first cache-busted view 13:27:02Z; winning-side sweep from 06:08Z (scorer window opens 06:00Z) -> lead -439 min (< 1 min = KILL by prereg); book at 13:31Z: 0 asks <= .97 on 70 decided markets. Markets were bought up ~7 h before the weekly layer moved: the weekly release is not the first source. | | | | |
| LLM1 / LLM1b (12-04) | Claude ensemble forecaster (3 Opus + 2 Sonnet, median; price hidden from the model) vs THIN non-weather/sports/crypto/asset Kalshi markets, forward paper | low-attention markets priced by few retail traders | prior art: no study shows an LLM beating a market after fees; 1/3 model + 2/3 market blend beat markets (notes/ml_prior_art.md) | prereg_LLM1_thin_markets.md (+12-04 amendments; 97.5% CIs; LLM1 P&L+Brier at 150 bets, LLM1b blend Brier at 300 markets) | scripts/llm1_*.py, launchd quant-sports-llm1(+score), $4/day subscription cap |
|  | **12-09 LLM1 DEAD by prereg** (153 settled bets): Brier model .216 vs mid .105, paired +0.111 [97.5% CI +0.052,+0.180]; paper +5.6%/$ n.d. LLM1b pending 233/300 (+0.0095 [-0.006,+0.025]); new forecasts paused (notes/llm1.md s11) | | | | |
|  | **12-11 LLM1b DEAD by prereg** (338 settled, 86 events): blend - mid Brier -0.00009 [97.5% CI -0.0137, +0.0135] -> includes 0. Both LLM arms dead (notes/llm1.md s12) | | | | |
| FXR1 (12-04) | E4/FX1 rule as TAKER at ForecastEx ask + $0.01, RTMA-settled temps | FX settles on RTMA grid-point max since 11-23; asks now present on 38.5% of picks | post-hoc fxr0 +7.48% [+2.1,+12.7]/191 (carried by 20 asks < .80); asks >= .80 +3.2% [-0.8,+5.5] | edgelab fxr1_rtma_taker_fwd: events 12-05..01-15, n >= 150, station-day CI lower > 0 AND asks >= .80 co-primary; pass = size check only (no size in public feed) | notes/e4_expand.md T2i, scripts/e4x_fx_taker.py, quant-forecastex-paper log |
| FX1-fwd | E5 rule on live ForecastEx bid/ask | E5 at real quotes | 93 picks by 10-29 [H5] | originally >= 100 settled before live (overridden) [S] | scripts/forecastex_paper.py |
| Q008 | ForecastEx econ: buy the Kalshi-favoured side when FX is >= 2c cheaper | FX = compressed copy of Kalshi + FLB at >= .85 | dev exploratory 64 bets/57 events, 0 losses, ROI +16% at last trade [Q] | judge at 60 settled: KILL if ROI <= 0 or qualifying-ask rate < 25%; early kill >= 3 losses in first 30 [Q] | forecastex_paper.py (q008), notes/q007_forecastex_breadth.md |
| L40/Q002 | Kalshi Liquidity Incentive Program on weather brackets (paper quotes) | LIP pays resting size; 75% of temp brackets paid nobody (YES side < 1,000) | $20/bracket/period; 1,000 YES @1c could claim up to ~$10/period [EA], notes/kalshi_lip.md | pre-registered 10-day test 10-29..11-08; **KILLED 10-29 by pre-registered rule: weather LIP programs ended 08:00Z (0 active/upcoming). Successor L40b (non-weather LIP, paper) notes/kalshi_lip_b.md** **L40b FINAL 11-29: KILL both policies x both fill models (P2 1c-YES completer: LIP $885 vs fills -$1,142 -> net -$256 phi / -$27 fifo; P3 join-cheaper-side net -$6.1k / -$18.4k). Rewards ~= adverse selection. Logger unloaded.** | scripts/lip_paper.py |
| L32 | NBA totals vs OPENER (model >= 3 pts off first-posted total) **DEAD 12-25: n 242, CLV -0.01 pts, ROI -3.9%** (forward_review_2026-12-25.md) | stale opener | dev +8.7% no-vig p .001; **sealed FAIL** +6.4% p .054 (~25% power) [LB]; forward 12 picks CLV +1.42 p .005 [FS]; 8-4, CLV +1.4 [H5] | logger rule at 100 settled: CLV <= 0 or ROI CI < 0 kills [Q004]; never re-score sealed | scripts/nba_open_totals.py, nba_simple_model.py |
| Q004 | Totals models taken at the first TIGHT Kalshi quote (NBA/NHL/NFL) **CLOSED 12-25, no sealed ask: n 692, ROI -3.8% [-11.1,+3.5]** (forward_review_2026-12-25.md) | timing edge needs early low-fee entry | deployed 10-28 (L35 basis: Kalshi early NFL CLV +3.3c p<.0002) [Q] | >= 100 settled pick_tight: CLV > 0 AND ROI at ask+fee > 0 -> sealed ask [Q] | nba_open_totals.py, open_lines_logger.py, kalshi_tight.py |
| L34 (**KILLED BY PRE-SET RULE 11-10: 110 settled, mean CLV -0.0005 [-0.0044,+0.0033] <= 0 (open_lines_logger.py:799); ML 57 -26.2%, totals 53 -1.5% (post-hoc split). notes/SCORECARDS.md**) | NHL ML/totals vs opener (open-lines logger) | stale opener | dev CLV passes (p<1/4000), money fails (totals no-vig +7.1% p .0125) [EA]; fwd n 20 [FS] | gate PAPER; >= 100 settled [FS] | open_lines_logger.py, nhl_simple_model.py |
| L33 | NFL spread/total vs opener | stale opener | dev CLV +0.76/+0.81 pts; totals C +6.6% at -110 p .014 [EA]; fwd n 0 [FS]; live coefficients refit 2020-25 -> sealed forfeited, forward only | gate PAPER; >= 100 settled | open_lines_logger.py, nfl_simple_model.py |
| L39/Q006 | Monthly rain/snow "unreachable" NO (maker) | thresholds already unreachable still trade a few cents | dev W1m +3.6%/146, 1 loss, market-null p .016 (bar .0083) [L:kalshi_wx_winter] | kill: any 2 losses in first 100; one sealed shot ~Feb 2027; capacity ~$7.5/month [Q], [FE] | scripts/kalshi_wx_monthly_logger.py, kalshi_wx_winter.py |
| F4 | Polymarket US weather consensus-reject (6 cities matching Kalshi) **12-25: meets its own rule (177 settled, 0 losses, +2.29%) but NOT canary-ready: rule passes ~48% at break-even, .99 picks not distinguishable, planning ROI ~+0.4%, dev failed** (forward_review_2026-12-25.md) | second book for the same bet | dev -0.14%/283 p .53 [L:pmus_temp]; forward "= Kalshi price" [H5] | pre-registered 10-28 (trial F4_pmus_weather_paper) | scripts/pmus_weather_paper.py |
| F1 | NFL in-game maker fade of the post-big-play overshoot **DEAD 12-25: scored once, 165 fills / 56 games, ROI -9.2%, units -6.47 [-12.33,-1.01]** (forward_review_2026-12-25.md) | Kalshi overshoots ~1.8 pts then reverts (post-hoc) [R] | forward games 2026-10-22..11-30 | score ONCE after 2026-12-02; `interim` Tuesdays (descriptive) [EA] | scripts/nfl_ingame_fade.py |
| COVER-T | Kalshi custom temperature covers (KXRFQHIGH/LOW), requester side in the first weeks | settle on the HRRR analysis alone; the rain sibling was mispriced for ~3.5 weeks after launch | NOT LAUNCHED (demo only 12-25); cover_watch.py alerts on launch | Forecaster FROZEN 12-25 (cvt_params sha 3ea9f7f9): error SD 2.3-2.8 F vs raw NBM 3.0-3.2 F at held-out points; log loss -1.149 [-1.230,-1.069] vs raw NBM but only -0.238 [-0.275,-0.204] (~5%) vs a bias-corrected NBM/HRRR average; Rockies calibration fails (8.2 pts). NO price seen = no edge shown. Next: paper on the public tape from launch day; live RFQs = user yes | notes/cover_markets.md, notes/cover_temp.md |
| CREDIT-B | BUY one 5+ leg NBA/NFL combo (~.80 legs) on a Kalshi credit day: price refunded (max $25) if exactly one leg loses | promo subsidy (CFTC filing 12-11, to 2027-06-01) | model EV ~+$8 per $25 at the measured 3.3% markup; realised dev proxy +17.6% [-9.4,+52.9] n.d.; SD ~$33, max loss ~$26 | user only (app); one per announced day; record each result | notes/combo_seller.md |
| CAL-B1 | Unlevered muni closed-end funds down on the year, top 3 by December volume: buy last Dec close, sell 5th Jan close | tax-loss selling widens discounts, which close in January | dev 9 Januaries 2008-19 net +1.66% [+0.61,+2.71] (recomputed by lead), minus MUB +1.23% [+0.23,+2.23], **minus SPY +1.73% [-1.07,+4.52] = not distinguishable**; survivors only (haircut +1.02%); overlaps published samples; volume sort adds nothing | sealed Januaries 2022-26 (<= 5) = user yes; entry 12-31, exit 2027-01-08; ~$8 per $500, haircut ~$5 | notes/calendar_flow.md, scripts/cal_b_*.py |
| ILOCK-F | Kalshi international daily high/low (10 cities): late-day nowcast from the settlement source's own hourly feed | late-day lock-in | dev 12-17..21: 30 bets, ROI +14.5% [-1.9,+33.3] = not distinguishable; +2.8% without the 4 best rows; obtainable ~$20-51/month | forward paper from 12-25 (hourly :12); kill 1 at 40 bets if < $50/month at <= 5 lots; score once at 90; sealed 12-22..24 | notes/new_series_nowcast.md s7, scripts/nsn_ilock_fwd.py |
| F2 | NFL pre-kickoff rain -> totals under | market under-reacts to weather | dev +8.0%/219 p .11 (after join-bug fix); old sealed INVALID [R]; gate DEAD [FS] | recorder; fires ~15-20x/season | scripts/live_signals.py |
| F3 | Kalshi vs Pinnacle gap logger (EV >= 1% after fee) | Kalshi lags the sharp book? | 2,244 ticks/168 episodes, almost all soccer draws (3-way de-vig artefact suspected), 0 US flags [H4] | N4: fix Shin de-vig then re-judge | scripts/gap_logger.py |
| F6/F7 | Thesis baskets: v1 inference vs training; v2 memory / compute-inference / energy-gen / energy-equip (rules 7e822f587214) | user thesis | hindsight backtest only; forward record since 10-23 [H4] | forward record, no pass bar | scripts/thesis_tracker.py, notes/inference_thesis.md, thesis_v2.md |

Recorders (no edge claimed, kept for calibration): L37 mid-game scanner, live_board (NBA/NFL/NHL), F5 Sleeper pick'em
logger (built, NOT installed; PK1 pass = >= 200 legs, ROI > 0, p < .05) [EA].

### 3c. LEADS -- awaiting a sealed test, a logger, or a PM decision (34)
| ID | Edge | Mechanism | Evidence | Status / next | Files |
|---|---|---|---|---|---|
| Q001 | E4 maker live + per-pick cap ladder toward ~$75 | maker > taker per $ | sealed E4 (above); ceiling ~$144/mo at plan [FE] | **RUNNING 10-29** (maker on); success = live maker ROI inside sealed CI [+1.57,+2.84]% after >= 486 filled [Q] | QUESTIONS.md Q001 |
| Q003/L41 (**DEAD: SEALED FAIL 10-29 (lockbox q003_IN1_d6_sealed): IN1_d6 920/1,500 fills, ROI +1.56% [-1.86,+4.84] p .18 (bar .05); halves +3.30%/-0.01%; adverse selection 2.70c (YES filled .192 vs unfilled .131); MID_d6 +1.29% p .21. DEAD -- dev +7.08% decayed out; do not redo.**) | Kalshi Mentions maker NO (IN1_d6) | retail YES over-buying; maker side | dev IN1_d6 +7.08%/859 fills p<.0002, MID_d6 +5.8%; d24 dead; decaying (halves +11.5/+2.9%) [EA], [L:q003_retail_maker] | **SEALED ASK "yes Q003"** (events >= 2026-06-25) | scripts/q003_retail_maker.py, notes/q003_retail_maker.md |
| L36 (**SEALED FAIL 10-30: ROI at real open +0.7%/399 [-10.7,+11.5] p .455; CLV +1.53 pts holds; notes/l36_cfb_totals_sealed.md**) | CFB totals vs opener | stale opener | dev CLV +1.02 pts, no-vig +7.4% p .0004, -110 +2.6% p .10 [L:cfb_simple_model] | gate LEAD, no logger [FS]; build CFB logger | scripts/cfb_simple_model.py |
| L35 | Kalshi early NFL game prices stale at listing | first listing before sharp money | CLV +3.3c p<.0002 (109 games); maker at first bid adverse +16% p .09; taker first ask -4.5% [L:kalshi_early_nfl] | folded into Q004 forward (don't re-mine the 109) | scripts/kalshi_early_nfl.py |
| LX1 (**DEAD 11-23, see 3d**; 11-12, side-hustle scout, ~/.claude/seed-runner/research_notes/opps_2026-11-12/02_prediction_markets.md) | Logical-dependency arb scanner: linked contracts across Kalshi series + Polymarket US (date ladders, seat totals vs races, KXFED vs KXFEDDECISION, rule mismatches like L18) | violations of no-arb constraints | literature: rare (13/46,360 strict; 290 NBA episodes ~101 bp, ~15 shares) | proposed: read-only scan 7 d; kill if < 5 violations >= 2c net, >= 10 ct. **11-12: 1/5 after 3 scans (Burgum ladder, ~$1); likely fail; 2-hourly schedule proposed, not installed (notes/lx1_logical_arb.md)** | scripts/lx1_arb_scan.py |
| LX2 (11-12, same source) | Long-dated tail-NO carry on Kalshi (YES <= 10c, >= 90 d out) at ask+fee | longshot bias over long horizons; Kalshi pays 3.5% APY on positions (offsets the time-value explanation) | mixed (Burgi: longshots lose > 60%; Maresca: interest removes ~83%) | **DEAD dev 11-12 (notes/lx2_tail_no_carry.md):** T-90 n768/280 ev +0.15% [-1.01,+1.18] (+0.94% w/ APY = cash rate); T-180 -1.90%; climate/hurricane NO +3.0% (36 ev, 0 losses) = post-hoc lead, sealed needs user yes | scripts/lx2_tail_no_carry.py |
| LX3 (11-12, same source) | Polymarket US liquidity rewards (CFTC PMX-2026-70, to 2027-11-18) | paid resting size | amounts redacted; weak prior (E5/L40b maker adverse selection) | PARKED: needs user's Polymarket US account | -- |
| L30 (**11-11 standalone bet DEAD, keep as model feature: notes/nba_l30_paint.md**) | P-PAINT: high paint-pts-allowed teams | style the line misses | reproduced leak-free -0.537/SD p 2.5e-5; vs DK/ESPN close -0.72 p .0006 (market prices ~30%); PP1 -110 n2,972 -0.01% [-3.6,+3.4]; PP2 real close n1,160 +0.66% [-5.1,+6.6]; beats close +0.86 pts but only to break-even; not shrinking | feature for a game model only | scripts/nba_l30_paint.py |
| L31 | P-TOT3: season 3P% -> unders; big spreads -> overs | 3P% regression | walk-forward 1,417 bets 53.6%, +2.3% (post hoc, not sig) [EA] | forward paper; sealed 2025-26 only on yes | results/nba_comebacks.json |
| L2 (**L2 SIDES DEAD 10-29 (held-out 2025-26 vs ESPN close, notes/l2_team_rating_sides.md): T1 gap>=5c ML 789 bets ROI -13.87% [-23.80,-3.51]; model adds no info over close (logit coef .115 [-.213,+.442]); close Brier .1941 vs model .2048. Even oracle availability -11.8%. Losses = underdogs priced off rest/injury news. Do not bet team_rating side leans; l2_rating_logger.py = calibration only. (Not yet critic-reviewed.)**) | Healthy-roster + preseason ratings for single games | roster info vs price | DEN@OKC 10-22: no bet by pre-committed rule [EA] | freeze model + threshold, log ~200 games | scripts/nba_matchup.py, nba_fourfactors.py, team_rating.py |
| -- | Player x opponent / venue / revenge-game props (user idea 10-29) | player-specific matchup history | **DEAD 10-29: 0/5, reliability r ~.02 (~0.36 pt), all ROI -4..-7%** | do not redo | notes/nba_player_opp_venue.md |
| L1 | Public models (538/ESPN) vs the OPENER | stale opener | lose to close; never tested vs open [EA] | untested | scripts/nba_public_models.py |
| L29 | Miami thin-depth: MIA under closing spread next 20 games | user thesis | 0-2 at 10-23 [H4] | track forward | -- |
| L9 | S12 soccer logic at US books in Colorado | E3 at legal books | untested [EA] | needs user's state + CO accounts | scripts/soccer_fd.py |
| L5 (**DEAD 11-12**) | Shrink P2 prop model toward the market | P2 overconfident | info replicates (coef +0.094/+0.112) but 2025 dev at ESPN BET open n5,569 -0.17% [-2.51,+2.31]; selection ~6.6 pts < vig; edgelab l5_props_shrunk_unders retired | dead | notes/props_situational.md |
| L7 (**DEAD 11-12**) | Situational prop model (arena, b2b, travel, altitude, nightlife, refs), unders first | books shade overs | 0/11 features pass on 141,746 dev props (only tz_east +0.43pp/h, one season, ~chance); no model fit | dead | notes/props_situational.md |
| L11 (**DEAD dev 10-30, see 3d**) | Earnings straddles (enter ~3-5 d before) / straddle selling | VRP at earnings | literature only (Gao-Xing-Zhang +3.34%; ORATS vendor 85%) [EA], notes/social_edges_2026-10-22.md | untested; needs bid/ask history | notes/earnings.md |
| L12 | Daily earnings-consensus logging | price each contract's threshold | not started [EA] | -- | -- |
| L14 | Company graph as a data product (12,917 dated customer filings) | screens, not alpha | data built [EA] | no alpha (see dead) | data/company_graph/, notes/company_graph.md |
| L16 | X post counts vs Kalshi rumor markets | X may lead (GDELT too late to tell) | one-off test ~$13 [EA] | needs X_BEARER_TOKEN + "yes, spend" | scripts/rumor_signals.py |
| L17 | RotoBot pick record (social) | AI picks app | no public record; tracker built [EA] | needs posts (X API or paste to data/rotobot/posts.txt) | scripts/rotobot_tracker.py |
| L18 | Midterms: LA Senate 2-venue cost .9752; TX Gov Abbott .70-.72 vs poll model ~.75 | cross-venue gap / poll model | Kalshi rule text says "Kentucky"; resolution mismatch [S] | judgment <= 1% B; PM's call before 11-03 | scripts/xvenue_elections.py |
| L21 | PredictIt midterm NO-bundle sums > 110 | NBER abstract | untested; verify fees/caps [EA] | time-boxed to 11-03 | -- |
| L22 (**DEAD 11-15, notes/pol_favourites.md**: T7 60-85c favourites -0.56% [-6.28,+5.07] n154 races; paper period -9.1%) | Kalshi politics underconfidence | ask 3-6c over mid ~ the bias | dead | -- | scripts/pol_favourites.py |
| -- | Kalshi crypto vs Deribit implied probs | options-implied fair | untested [EA] | -- | notes/prior_research_2026-10-22.md |
| -- | Kalshi combos/parlays above leg product, as maker | combo mispricing | untested [EA], social sweep #7 | -- | notes/social_edges_2026-10-22.md |
| H1 | Polymarket mention + culture/award NO at real ask | worst-calibrated categories (YES +4-7pp) | exploratory [EA] | ~4.5k legs/90 days forward; tens of $/day | scripts/smallmarket_*.py, notes/smallmarket_calibration.md |
| H2 | Polymarket longshot-NO as MAKER on untouched 2026-05..10 holdout | FLB via maker | exploratory [EA] | pre-register first | same |
| DKU | NBA under on high lines at DraftKings | pattern-mine survivor +1.9%/54k dev | 0 sealed bets (untestable on ESPN data) [R] | only via Odds API ($119/month, PM's call) [S] | scripts/pattern_mine.py |
| G1 | Kalshi sports favourite >= 85% 1 h pre-start | FLB | dev +2.0%/383 p .062 (bar .0083) [L:kalshi_sports] | never-scored sealed candidate, not recommended [EA] | scripts/kalshi_longshot.py |
| G4 | Kalshi sports dog 20-50c (post hoc) | FLB | dev +1.4%/4,429 p .21 [L:kalshi_sports] | same | same |
| MKdog | Kalshi maker on dogs 20-50c | spread capture | dev +9.8%/898 fills p .009 (bar .0063); gate LEAD q .066 [FS]; ladder test says spread capture doesn't survive [R] | never-scored sealed candidate | scripts/kalshi_maker.py |
| WCN (**SEALED FAIL 10-29: +12.2%/99 p .105 -> DEAD**) | NFL west_coast_night | body clock | dev +21.5%/107 p .007; gate LEAD q .053 [FS]; circadian mirror lost -10.6% [S] | NFL lockbox pending, not recommended | lab/strategies |
| DUL | NFL div_unders_late (wk >= 10, post hoc) **RETIRED EARLY 12-25 (futility, LEAD_DISABLE_DUL): live 18/40, 6 won, -$10.51, CLV -1.33c [-2.04,-0.62]; needed > +1.09c on the rest** (forward_review_2026-12-25.md) | familiarity | dev +9.8%/623 p .0098; gate LEAD q .070 [FS] | NFL lockbox pending | lab/strategies |
| QBC | NFL QB-change weeks | stale opener on QB news | spread CLV +1.15 pts/210 [L:nfl_simple_model T14] | tier 3 [PL] | nfl_simple_model.py |
| RYU | NFL rush-yard unders in low-total games / big-dog RB rush unders | game script | C7 +7.7pp p .039 n 155; C3 ROI +12% p .078 n 99 (2024 only) [L:nfl_props_script] | tier 3; L4 as a whole dead [PL] | scripts/nfl_props_script.py |
| ALT | NBA altitude home teams | altitude | +1.0 pt ATS p .055 [PL] | tier 3 | -- |
| W99 | Weather maker NO at 99c (tape subset) | descriptive | 275 fills, 0 losses (~1c/contract) [PL] | descriptive only | notes/wx_lockin.md |
| MC1 | MTG singles -> Card Kingdom cash buylist (small_capacity_census 11-25): CK buys 1-5 copies/card, flat foil tiers | capacity cap + condition grading | 1-day snapshot: 14 cards (12 old foils) +$101.76 on $346.92 at 1 copy; vintage rows were condition artefacts (no critic yet) | prereg: 7-day daily scan >= 15 flags/day + user spot-check >= 6/10 real NM listings -> <= $100 live batch (pass >= +$15 net, <= 1 downgrade). **12-07 JUDGED: NEITHER** (median 10/day of 7 valid dates); only 20 unique cards in 7 scans (~$125 one-time pool, ~1 new/day) -> paper phase stopped | notes/small_capacity_census.md |
| MINT1 | US Mint household-limit releases resold on eBay | per-household cap | CoinNews 2026-07-06 examples | paper 3 releases: 2/3 with eBay sold median >= 1.25x(cost)+$5; CA sales tax open | notes/small_capacity_census.md |

### 3d. DEAD -- the do-not-redo list (one line each: why it died)

**Weather (12-04, agent e4_expand, notes/e4_expand.md)**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| FXK-arb | Kalshi vs ForecastEx same-instant weather gaps | settlement highs differ mean -0.51F, SD 1.49, >= 3F on 11.4% of 342 city-days | different settlement sources (station CLI vs RTMA grid max) -> a gap is a basis bet, not arb | scripts/e4x_fx_basis.py |
| E4-series | E4 recipe on other Kalshi weather series (KXRAIN, KXLOWT 24 cities, hourly) | 605 series, 156 untraded with open markets, none qualifies (>= 86 settled event-days and not already dead) | no qualifying series | scripts/e4x_wx_census.py, results/e4_expand/wx_census.csv |

**Release lag (12-05, agent release_lag, notes/release_lag.md)**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| RL-macro | Trade Kalshi macro prints after the release (CPI, NFP, U3, claims, retail, PCE, ADP, Census/NAR, Fed, BoC, SOFR, TGA) | rules text: markets close before the release (e.g. 8:29 ET) | no post-release window by construction | results/release_lag/rules_econ.txt |
| RL-close | AAA daily gas, TSA, Netflix after publication | close before the source publishes | same | notes/release_lag.md |
| RL-lockin | AAA min/max lock-in rungs, Billboard runner-up, Treasury par-yield DIR, YouTube views, measles | AAA $3.83 mean [0, 11.10], median window 0 min; Billboard $23.56 total; yields $9.17 (~$51/yr); YouTube $0/236; AAA terms forbid scripts | too small / no window | results/release_lag/onset_* |
| RL-rcp | Approval series settling on RealClearPolling | 403 + DataDome captcha | blocked (not bypassed) | notes/release_lag.md |

**Cross-venue same-instant arb (12-08, agent arb_cells, notes/arb_cells.md; results/arb_cells/final_report.json)**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| ARB-NOVIG | Kalshi vs Novig two-leg arb (sports props/totals/winners) | 72 h sampler 12-05 02:10Z..12-08 01:59Z, 2,495 cycles, 0 errors; 6,832 size-backed confirms, net@10ct median -4.1c; prereg episodes 1 (< 5) | KILL by prereg | scripts/arb_cells_sampler.py |
| ARB-CDNA | Kalshi vs Crypto.com (CDNA) two-leg arb | prereg episodes 10 over 4 days / 9 games (RARE 5-19 = 'not a strategy' per prereg); sensitivities 7-16, all < 20; episode max net median 2.6c, most last one ~60 s cycle | rare + fleeting; sell-to-open + fee rounding never verified | scripts/arb_cells_sampler.py |
(DK Predictions, Fanatics: blocked/not sampled. Coverage caveat: by-design Kalshi blackout 03:00-06:00Z and :00-:09 each hour -> 41.6 Kalshi-open hours covered; prime-time US evenings partly unsampled.)

**Count ladders like KFG1 (12-15, agent kfg_port, notes/kfg_port.md; census results/kfg_port/census.csv, 57 series)**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| KSACK1 | Frozen negative-binomial NFL team-sacks model vs KXNFLTEAMSACK ladders, taker T-60 | dev 09-13..10-25: 97 bets / 78 games ROI +26.2% [+10.2,+41.9], placebo p99.5 BUT CLV -1.56c [-2.60,-0.52]; once spreads tightened (.05-.07) +10.3% [-15.7,+34.9] n34; model adds nothing over a base-rate ladder (+6.3pp [-9.7,+22.0]) | pre-registered CLV kill; edge = wide early-season books | scripts/kfp_*.py |
| KCORN1 | Corners model (football-data) vs Kalshi EPL/LaLiga corner ladders | 20 bets (< 50 min), +7.0% [-31.3,+47.8], placebo p78 (< 80 = kill); Kalshi mid = model on every rung, spreads .01-.02 | prereg kill | scripts/kfp_*.py |
(No settled markets: Bundesliga/SerieA/Ligue1/MLS corners, every NCAAF team count incl. bowls, NFL team turnovers/TDs, UCL shots, tennis aces, golf birdies; NBA/NCAAB have no team-count ladders. NHL goalie saves = one median line per goalie at .01 spread, not a ladder. Kalshi historical cutoff now 2026-10-16: older events keep only traded-minute candles.)

**Info lag (12-05, agent goalie_lag, notes/goalie_lag.md)**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| NIL / Q011 | Buy the opponent on Kalshi NBA winners after the official NBA injury-report PDF moves a high-impact player to Out/Doubtful | Q011 (10-30): -1.61c on 884 bets; fresh window 10-30..12-10 (agent nba_injury_lag, prereg notes/nba_injury_lag_prereg.md): 45 events / 43 games, taker at ~116 s net -1.94c/ct [-2.54,-1.31]; every variant < 0; zero-latency bound -0.43c [-0.87,+0.03] | the PDF is real news (+2.05c) but 97% is in the book within a minute; repricing prints start ~0.4 s BEFORE the PDF's Last-Modified (10/18); Rotowire/ESPN come ~5.7 min after; median move 1.00c < friction 1.95c | scripts/nil_*.py |
| GLAG | Buy the opponent on Kalshi NHL winners after a surprise starting-goalie report (DFO) | 116 surprises / 133 games; move +0.24c (strong +0.46c), at puck drop +0.06c [-0.35,+0.43]; taker net -2.12c/ct [-2.42,-1.83] (70 ev / 54 games); zero-fee -0.43c; placebo diff -0.07c | market barely moves on goalie news (92/116 'surprises' were already projected); friction 2.03c >> move | scripts/glag_*.py |

**In-game / live**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| -- | NFL run/pass matchup splits, player x stadium, FORECAST-wind unders (user 10-31) | split r .08 (noise); stadium r ~0; forecast wind >=15 unders +5.1%/250 p .20 n.d. | notes/nfl_kicker_wx_matchups.md |
| -- | NBA preseason hype vs early form, fade overhyped / popular teams (user 10-30) | H1 -2.1%/325; H3 fade overhyped -19.2%/86; H4 popular -1.9%/334; H2 slope +.094 p .032 (lead at most) | notes/nba_hype_vs_form.md |
| ESP1 | Esports vs Pinnacle (forward) | KILL 12-25 by its rule: 22 of first 28 days had no signal; 8 bets | notes/forward_review_2026-12-25.md |
| Q014-D | Truth Social daily post counts | KILL 12-25: 316 bets / 43 events, ROI -13.7% [-22.6,-2.9]; Brier .132 vs mid .079 | notes/forward_review_2026-12-25.md |
| B3 | NBA early-form sides | KILL 12-25 (window shut ~11-08): n 29, ROI +0.1% [-32,+33], CLV -0.7c [-1.2,-0.2] | notes/forward_review_2026-12-25.md |
| L37 | NBA mid-game | NOT PASSED 12-25: n 173, ROI +1.2% [-9.6,+11.7], p .41; sealed FAIL 10-26 stands | notes/forward_review_2026-12-25.md |
| GS1 / GS1-NO | State AAA gas daily-change brackets (KXAAAGASCD*), lag + RBOB model | DEAD 12-25 at the pre-registered FIT kill: 1,230 state-days / 26 dates, model log-loss worse than the book by +0.085 [+0.035,+0.138] in-sample, +0.133 [+0.074,+0.194] leave-one-date-out; NO arm not eligible (3.4% vs 20% bar). Spreads ~3c -> ~15c since 11-28. Reopen only with a new information source | notes/state_gas.md |
| RAIN-COVER rcv_t / rcv_q (rcv_s registered, unscored) | Kalshi Weather Cover RFQ rain markets, NBM forecast vs the tape | DEAD 12-25. Requesters made +22.9% [+19.9,+25.8] until quoters repriced ~12-15 (lead recomputed +22.9% per contract), +1.9% [-6.5,+8.2] since. Our own picks AGAINST the requester -16.3% [-25.6,-1.5]; constant 0.5 forecast earns +18.2%; quoting -10.6% [-19.3,+4.0]. Sealed 12-13+ unopened, not recommended. Re-look ~2027-01-20 with rcv_forward.sh | notes/rain_cover.md |
| COMBO-SELL R1-R3 | Selling Kalshi parlays (KXMVE*) by RFQ | DEAD 12-25 as pre-registered: buyer markup +2.42% [+2.28,+2.56] cross-game (5 legs +3.3%) leaves the seller +0.144% [+0.073,+0.215] of collateral after fees, +0.015% [-0.057,+0.085] one tick better; R1 realised -3.65% [-19.9,+14.3] (weak evidence alone). Open, not a lead: legs with spread > 2c; sealed 12-07..24 unopened (user yes + new prereg). 3 trials not in edgelab | notes/combo_seller.md |
| COMBO-MISS M1-M3 | One-leg-miss parlays (KXMVECROSSCATEGORY-1MISS), seller and buyer | DEAD 12-26 as pre-registered: seller one tick cheaper +0.38% of collateral [+0.06,+0.67] (bar 1.0%), >= 5 legs +0.47% [+0.20,+0.71], buyer -9.1% [-10.2,-8.1]. Post hoc: on 12-05/06, just after launch, 598 buys went at the plain-parlay price (.122 vs fair .484; cost $10.7k, paid $24.5k); 0 of 252 now. Watch -2MISS (listed, no markets). 3 trials not in edgelab | notes/combo_miss.md |
| LAUNCH-MM LM1/LM2 | Resting orders in any newly launched Kalshi series, first 48 h | DEAD dev 12-26: -28.4% [-55.6,+5.6] of collateral, 1,349 trades / 80 events; selling longshots -5.9% [-57.1,+15.5]; mostly one evening of international temperatures (12-18, ILOCK territory). Launches of 12-06..12-25 unread. 2 trials not in edgelab | notes/launch_maker.md |
| RMAX | Weekly max wind, YES on rungs already crossed in public METARs | DEAD 12-25: 13 crossings, 1 fillable bet (kill < 10); ask already .98-1.00 on the other 12 | notes/new_series_nowcast.md s5 |
| CAL-A | Month-end TLT / IEF (buy C-3, sell month-end close) | KILL 12-25: post-paper n 36 +0.38% [-0.02,+0.80]; week-earlier placebo +0.65%. Sealed 2022+ unopened | notes/calendar_flow.md |
| CAL-C | Dividend pay-date DRIP pressure | KILL 12-25: 988 dates net -1.6 bp [-12.8,+9.9], minus SPY -10.4 bp [-19.7,-1.5], below placebo | notes/calendar_flow.md |
| PERP A1/B/C1/C2 | Kalshi perps: funding carry; cross-venue 8 h premium; overnight stock fade; SPY/QQQ vs index perp | DEAD 12-25: carry ceiling 7.2%/yr BTC at zero cost; B never beats 24 bp fees on 17 of 19 coins (same-instant spikes untested); C1 -11.3 bp/night [-45.4,+22.5]; C2 -2.4 bp/day [-7.3,+3.7]. A2 (SPY via 1x perp) OPEN, ~$11-16/yr per $1,000 = interest minus ~1.9%, not a lead | notes/perps_basis.md s4b, s5 |
| EV1/EV2 | Econ-event ladders | DO NOT REGISTER 12-25: 0 eligible quotes in 60 releases | notes/forward_review_2026-12-25.md |
| -- | NBA who-guards-whom matchup graph -> props at OPEN (user 10-30) | pair effects noise (r .07); defender effect = position; G1/G2 -2.4%/-4.1%; G3 slope +.118 real but << hold | notes/nba_matchup_graph.md |
| L11 | Earnings ATM straddle T-5 -> pre-release, real bid/ask (10-30) | -3.95%/311 [-5.34,-2.53]; mid +1.19% n.d.; spread x2 eats run-up; weekly-expiry version untested | notes/l11_earnings_straddle.md |
| -- | Q009 SPY short-vol: put credit spread / iron condor, real bid/ask (10-30) | T1 +2.31%/240 [-2.73,+8.20] p .127; T2 -2.00%; variance, not spread, kills it | notes/q009_options_vrp.md |
| -- | NBA injury -> teammate props at OPEN + hot/cold streaks (10-30) | 0/8; A1 -2.3%/1,438, open moves ~.42 per sim pt (realized .63, A4 +.085 p .035); hot OVER -12.4%/6,064, momentum wrong sign | notes/nba_injury_teammate_props.md |
| N0 H1-H3 | NFL in-game: model gap hold, lag after big plays, late favourite | -5.6%/295, -7.2%/340, 6 bets [L:nfl_ingame] | Kalshi reprices big plays within ~1 min; beats nflfastR (first run had an epoch bug: fake +62%) | scripts/nfl_ingame.py |
| M4 H1-H3 | NBA in-game same three | -4.9%/1,016, -7.8%/8,397, -7.6%/27 [L:nba_ingame] | Kalshi Brier .171 < ESPN .180 | scripts/nba_ingame.py |
| T1/T2 | NBA late-game comeback calibration ("Pacers down 3 at 23%") | -1.5%/311 p .55, -5.4%/331 [L:nba_late_wp] | Kalshi calibrated 7/7 bins | notes/late_game_calibration.md |
| B1-B3 | NBA big leads ("teams up 20 win more than priced") | -8.9%/37, 15 bets exact p .71, -4.3%/23 [L:nba_big_lead] | leaders win ~what Kalshi charges | notes/nba_big_lead.md |
| L28 | NBA big-lead buy (>=25 Q3 / >=20 Q4, ask <= .96) | **sealed FAIL** 15 bets 13-2, -8.6% [LB] | adverse selection: cheap leaders = market knows something | scripts/nba_bigleads_logger.py |
| L37 | NBA mid-game comeback rule | **sealed FAIL** 477 bets -3.9c/contract p .97 [LB], [S] | in-game Kalshi sharper than model (Brier .1284 vs .1319) | scripts/nba_midgame_scan.py |
| L38 | Fade in-game trailing longshots | 0/8 trials, 3,051 snapshots [L:ingame_longshot] | sealed-period 1.5c bias did not replicate | notes/ingame_longshot.md |
| CBB-IG | CBB in-game WP vs Kalshi (11-05) | T1 -1.40%/2000, T2 lowvol -4.14%/611, T3 maker +0.34%/2020, all dev dead | Kalshi Brier <= model every bucket; thin games are lopsided | scripts/cbb_ingame.py |
| SOC-IG | Soccer in-game Poisson vs Kalshi (11-05) | T1 -2.01%/1321, T2 late draw -3.73%/721 dev dead | Kalshi better every bucket/tercile; NHL empty-net = weak lead, logger only | scripts/kalshi_ingame_lowscore.py |
| NBA-LU | NBA lineup-aware in-game WP (11-05) | no money trial: player term n.d.; resid coef +0.116 [-0.18,+0.43] | availability already priced | scripts/nba_ingame_lineup.py |
| H1/H2 | Polymarket longshot-NO maker, mention/culture (11-06) | pm_h2a_maker_no dev +1.11% [-1.54,+3.21] n398 p .18 dead; sealed 2026-05..10 unused | fills = losers: filled YES 4.8% vs unfilled 0% | scripts/pm_maker_no.py |
| OVR | Polymarket overreaction fade (11-06) | W15 fade at ask -0.8%/4,395; +26.5% maker = lifetime-volume selection artefact, retired | chart reversion = bid/ask bounce | scripts/pm_jumps.py |
| PM-T | Polymarket favourite by time-to-resolution (11-06) | mid +5.0% @30d vs +1.7% @1h real; maker 7d -2.49%, 30d +0.08% dead | unfilled favourites all won | scripts/pm_timing.py |
| MEDIA | YouTube/Netflix/charts weekly far-bracket (11-06) | ytv_m1_maker n18 fail (min n, 79% one week); Netflix/charts no PIT data | < $50/wk capacity | scripts/e1x_media.py |
| HT1 | Kalshi HOURLY temperature consensus-reject maker (11-06) | ht1_hourly_maker n342 +1.16% [-1.08,+2.96] p .13 dead; ~$0.50/day capacity | census of 501 weather series: no other untested series has enough events; KXRAIND* per-city recheck at ~60 days | scripts/kalshi_hourly_temp.py, wx_census_all.py |
| PW | PortWatch chokepoints / EIA crude (11-06) | pw_t1_maker dead at data gate: revisions, 49/63 match first print; EIA too thin | pure forecast market, nothing observed pre-close | scripts/dl_portwatch.py |
| XV-PM | Kalshi vs Polymarket in-game (11-06) | buy Kalshi toward PM -2.58c [-3.06,-2.08] dead; buy PM toward Kalshi looked +0.9..4.1c at mid; at PM US REAL ASK pmus_lag_t1 -3.60% [-8.80,+1.62] n2341, t2 +1.01% [-15.7,+21.0] n481 -> DEAD | Kalshi leads 10-20 s | scripts/xvenue_ingame.py |
| XV-LAG | Live Pinnacle vs Kalshi lag (11-05) | untestable: guest API cached ~15 min; 0 signals on fresh views | needs logged-in feed | scripts/live_lag_logger.py |
| -- | NBA live totals model vs KXNBATOTAL | Brier .1196 < model .1240; rule -2.1%/336 [L:nba_live_totals] | pace adds ~nothing beyond pregame total/time/margin | notes/nba_live_totals.md |
| CB1 | Fade trailing NFL dogs in-game | Kalshi +1.8pp over vegas_wp, ~1% after fees [EA] | too small to test | notes/nfl_comebacks_matchups.md |
| -- | Live Pinnacle-vs-Kalshi scanner flags | 0 flags >= 2% EV [R] | Kalshi within 1-2c | scripts/live_edges.py |
| UFC-LAT | Poll UFC live JSON for the decision before the announcer (11-23) | 8 decisions; clean fight JSON +20.3 s after the name; kill met 7/7 | JSON trails the broadcast; Kalshi follows the broadcast in ~1-5 s | notes/ufc_decision_gap.md |

**Sports models / angles vs the close**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| O1 | NBA simple model vs opener, gap >= .06 | **sealed FAIL** 554 bets EV -2.55%, ROI -10.2%; CLV +0.68 p .005 [LB], [R] | CLV half the dev size, below ~4% overround | scripts/nba_o1_sealed.py |
| L8 | Player-level simulation (RotoBot style) | sim open ROI -5.8%/1,784, close -9.0% [L:nba_player_sim] | too much variance; simple model better | notes/player_sim.md |
| -- | Public NBA models (538 Elo/CARM/RAPTOR, ESPN) vs close + stacking | 0/7; log loss +.008..+.019 [L:nba_public_models] | all worse than the close | notes/nba_public_models.md |
| CM1-4 (**11-12 DEAD**, notes/clutch_market.md) | Kalshi in-game price vs team comeback/clutch reputation (user) | tercile calibration gap -1.2c [-7.1,+4.8]; trait adds nothing to Kalshi mid; buy top-tercile trailer -17.6%/258 | trait = team quality, priced | -- |
| B2B-T (**11-12 DEAD**, notes/b2b_recovery_trend.md) | NBA B2B recovery-era trend (user: market overreacts to B2B now) | penalty grew -1.5 -> -2.7, spread markdown grew with it; back-B2B ATS -8.06%/1,787, B2B overs -3.78%/2,113 | market adjusts; recovery = rest days | -- |
| -- | NBA angles: rest ATS, big-spread dog, heavy fav ML, b2b unders, home dog ML | -1.5%..-3.9% (+0.6% dog) [L:nba_sbr] | priced; unsigned-spread bug caught | scripts/nba_angles.py |
| -- | NBA Elo disagree >= .10, walk-forward logit edge | +0.6%/3,916 p .40, -4.2%/744 [L:nba_sbr] | market Brier .199 < Elo .207 | scripts/nba_model.py |
| -- | NBA comebacks / matchups / coaching / timeouts (152 tests) | sides efficient; 0/69 trait cells [EA] | comebacks = deficit x time x spread only | notes/nba_comebacks_matchups.md |
| -- | NBA referees: crew totals, crew home, series extension, L2M home/fav, bet-by-crew | B1 -1.9%/2,222 p .83 [L:nba_referees] | crew effect priced (L2M trailing-team bias real, no betting use) | notes/nba_referees.md |
| -- | NBA shooting luck (14 trials) | quintile bet -1.1%/4,719; slope real but tiny [L:nba_luck] | inside the model; fails ledger bar | notes/nba_luck.md |
| -- | NFL comebacks / PROE / pace / 4th-down / coach / head ref (70 tests) | 0 survive [EA] | vegas_wp calibrated ~1pp | notes/nfl_comebacks_matchups.md |
| -- | NFL bad-D x bad-D unders vs opener | 214 bets CLV -0.16, -7.7% [L:nfl_leads_open] | market raises these totals | notes/nfl_leads_open.md |
| -- | NFL offence-EPA ATS | slope +0.98/SD p .0003 but rule 51.5%, -1.6% [L:nfl_leads_open] | already inside model B | same |
| -- | NFL recency/overreaction (blowouts, upsets, cover, luck; 12 trials) | fades 48.7-51.7% ATS [L:nfl_recency] | line drift is sharp (EPA-driven) | notes/nfl_recency.md |
| -- | NFL moneyline: home control, Elo disagree, heavy fav | -3.3%, -0.9%, -1.1% [L:nfl_moneyline] | vig | lab/strategies |
| -- | NFL spreads: late home dog, fade hot form, bye fade, west_early_east, den altitude, big fav fade, dome team cold | -7.8%..+4.7%, none past bar [L:nfl_spread] | priced (west_early_east -10.6% kills circadian story) | lab/strategies |
| -- | NFL totals: wind, TNF, div (all-season), primetime, pre-rain+wind | +7.3% p .11, +0.8%, +6.0% p .036, +1.4%, -10.2% (corrected) [L:nfl_total] | below bar / wrong sign after join fix | lab/strategies |
| -- | NFL weather oracle (observed in-game rain+wind) | +21.4%/70 p .033 corrected [R] | not causal (observed after kickoff) | scripts/nfl_game_weather.py |
| -- | MLB ML fav >= 60% at open vs close; follow/fade moves | -2.7%, -2.6%, -3.0%, -2.3% [L:mlb_ml_sbr] | no open-line FLB; close efficient | scripts/mlb_ml_open.py, mlb_ml_move.py |
| -- | MLB totals: weather GLM, Wrigley wind, temp tail, umpire, precip/cloud, day-night temp, line-move momentum | 7 trials, best +3.2% p .32 [L:mlb_total] | priced | lab/strategies |
| -- | MLB bullpen / starter rest / day-after-night | 0/21 BH, 12,808 games [R] | priced | -- |
| L34-bet | NHL simple model as a bet at ESPN BET | close-implied EV at open -1.8% [EA] | 4% overround (kept as L34 forward CLV) | notes/nhl_simple_model.md |
| -- | NHL PDO luck + blind unders by opening total (17 trials) | 6.5 under -4.3%/1,160 [L:nhl_luck] | luck priced; L34 under lean doesn't replicate | notes/nhl_luck.md |
| -- | CFB spreads model | -7.8% at -110, CLV negative [L:cfb_simple_model] | miscalibrated (v2 needs new prereg) | notes/cfb_simple_model.md |
| -- | Multi-book consensus deviation (NBA 2023) | +7.4%/23k dev [R] | stale-quote illusion | -- |
| -- | Edge report shrinkage (NFL candidates) | shrink to -3..+4% [R] | unproven | reports/ |

**Props / pick'em / parlays**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| R_REB | NBA rebound unders (P2 rule) | **sealed FAIL** -1.56%/1,214 p .72 [LB] | dev +2.7% didn't replicate | scripts/nba_props_dist.py |
| P1 | NBA props rolling-form model | -3.29%/130,000 [L:nba_props_model] | books shade overs; form priced | scripts/nba_props_model.py |
| P2 | NBA props empirical-distribution unders | +0.27%/60,826 p .26 [L:nba_props_dist] | selection +4.3 pts, not past vig; skew mechanism refuted | same |
| PM10 | Backwards pattern mine (2,280 cells) | sealed confirm 0/10 [R] | survivors were artefacts (MLB hits over reversed) | scripts/pattern_mine.py |
| -- | NFL 252-trial prop model loop | 0 at p<.05, median -7.5% [R] | no edge | reports/prop_loop_ledger.jsonl |
| -- | NFL FG props (defense style + script); zone/blitz -> FGs | -8.2u/53; r = 0.00 [R] | market wins | -- |
| L4 | NFL props by category x game script (8 cells) | 0/8, best q .31 [L:nfl_props_script] | one book/season, underpowered | notes/nfl_props_script.md |
| L6b | Ref crew FT tendency -> player points props | overs -8.1%/2,174 [L:nba_ref_ft_props] | lines move toward the crew | notes/nba_ref_ft_props.md |
| -- | MLB strikeout props (workload, short rest; 2025 real lines) | -4.1%/486; +1.1u/1,970 break-even [L:mlb_k_props], [R] | market beats model | -- |
| -- | Kalshi vs DraftKings player props (10-28 scan) | median fair gap 0c [S] | no edge | notes/props_scan_2026-10-28.md |
| -- | 2-leg parlays of high-prob legs | props -9.3%/105k; NFL ML -1.35%/885 [R] | parlays square the legs' edge | scripts/parlay_test.py |
| -- | Sleeper pick'em vs Pinnacle | 0/1,047 legs +EV, hold 12.4% [R] | margin too big | scripts/pickem.py |

**Social-media / practitioner systems**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| KICK | NFL kicker over 3.5 "90%" system (@linemakersports) | 84.7% hit (n 354) vs 83.0% base [L:nfl_kicker_system] | base rate; needs ~-555 odds | notes/nfl_kicker_system.md |
| -- | GDELT news/rumor spikes -> Kalshi rumor markets | 4/4 rules lose (-7%..-13%) [L:rumor_gdelt_kalshi] | price moves BEFORE news (median 4 h) | notes/rumor_signals.md |
| -- | Practitioner/vendor claims (X/Reddit/Substack) | mostly unverifiable vendor P&L [EA] | the verifiable ones became L24-L27 (E4, L40) | notes/social_edges_2026-10-22.md |
| -- | "Harden worse in strip-club cities" style nightlife effects | untested as such [S] | folded into L7 (section 3c) | notes/research_situational_vars.md |

**Weather variants**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| -- | Kalshi temp: forecast-error, ensemble, spread regime, fade longshots, longshot thin volume, revision lag, lead-2 check | -23.7%..+33% (revision lag n 69 p .13) [L:kalshi_temp] | only consensus-reject survived (= E1) | scripts/kalshi_temp*.py |
| X2 | Consensus-reject on daily LOWS | -6.38%/224 [L:kalshi_temp_expand] | 18:00 cutoff caused 23/35 losses (verified 10-30); window fix X2b still -8.57%/116 p .995 -> 1-day low forecasts miss > 3F (notes/x2_lows_window.md) | scripts/wx_expand.py |
| R1 | Daily rain all-models-dry -> NO | dev +3.42%/361; **sealed FAIL** +0.49%/274 p .28 [LB] | summer dev didn't carry into autumn | scripts/kalshi_rain.py |
| RD1/RD2 | Daily rain GFS-MOS dry (max 6h PoP <= 5%) -> NO, KXRAINNYC/KXRAINSEA 2021-26 (excl. R1 window), taker + maker (11-10 wave 5) | RD1 taker n140 +0.07% [-4.53,+4.28] p .48, CLV -0.69c; RD2 maker n69 < min 100 (kill), -4.42% [-13.2,+3.5]; 9/9 maker losses filled vs 0/70 unfilled (p .0014) | market prices it; maker adversely selected (same as E5). KXRAIND* per-city has ~0 settled history -- not a lead | notes/raind_daily_rain.md, scripts/raind_daily_rain.py |
| GR7/GR14 | Video-game mega-release (GTA etc.) -> totals unders, days 0-6 / 0-13 (user 11-11) | -4.97%/1,766 [-8.6,-1.0]; -3.43%/3,560; scoring vs control +0.02 SD n.s. (wrong sign) | athletes' gaming doesn't move totals; props untested (sealed era). DOSE (11-11, notes/game_release_dose.md): slope +0.042 SD per ln(week-1 revenue) [-0.046,+0.188], 22 launches/9,880 games; GTA-VI-scale extrapolation lower bound -0.07 SD (~break-even); grh7_hyped_unders dev -7.90%/1,129 -> sealed refused, power .08. PLAYER-LEVEL (11-11, notes/gamer_athletes.md): 50 sourced gamers frozen pre-outcome; NBA DiD days 0-6 +1.02 pts [-0.39,+2.38] player-resampled (wrong sign), minutes +1.1; NFL n25 underpowered | notes/game_release_slump.md |
| R2 | Daily rain all-wet -> YES | -0.9%/47 [L:kalshi_rain] | -- | same |
| N1 | Day-of temp consensus-reject (06:00) | D1 +0.19%/1,279 p .34; D2 -1.31%/364 [L:kalshi_temp_dayof] | Kalshi prices overnight runs by 06:00 | scripts/wx_dayof.py |
| N3 | Hourly temperature markets | median 1-71 contracts [R] | too thin | -- |
| L26 | Late-day lock-in from observed station max | ABOVE_2 -8.3%/460; below-max NO already $1.00 [L:wx_lockin] | traders see 1-5 min obs | notes/wx_lockin.md |
| -- | Decide E1/E2 earlier on D-1 (11/14/18:00) | 0/6 taker pass, all deltas negative [L:wx_timing] | cheaper NO but loss rate 7.6% vs 4.1% | notes/wx_timing.md |
| -- | New Kalshi weather cities/series | census: none to add [L:kalshi_wx_new] | all 24 KXHIGH covered | notes/kalshi_wx_new.md |
| -- | ForecastEx lows (UL), intl (SH), legacy highs (DH) | UL +3.5%/77 p .35; others ~0 bets [L:forecastex_wx2] | D-1 trades rare; event-day market | notes/forecastex_wx2.md |
| -- | Winter rain/snow taker + locked-YES (W1, W2, S1, S2) | 0/6 pass [L:kalshi_wx_winter] | locked-YES never trades; maker kept as L39 | notes/kalshi_wx_winter.md |
| -- | Confidence-based Kelly sizing for E1/E2 | Kelly 1.25x vs flat 1.32x dev [EA] | price already carries confidence | notes/kalshi_sizing.md |
| I4 | Fade/follow open-source KXHIGH retail-bot (GEFS 31-member) flow (wx_bot_flow 11-24) | flow follows the run before it is public: diff +0.144 [-0.390,+0.623]; bot-BUY brackets fair -0.023 [-0.115,+0.075] | flow not identifiable; main public bot is paper-only; longshot premium = diffuse YES demand | notes/wx_bot_flow.md |

**Kalshi structural (non-weather)**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| L19 K-FAV | Favourite side 88-97c in non-sports daily markets | taker -0.32%/4,419; maker -2.19%/2,829 [L:kalshi_fav_maker] | adverse selection: filled win 90.5% vs 99.3% unfilled | notes/kalshi_fav_maker.md |
| M3 | Mention markets buy NO (YES <= 15c), taker | **sealed FAIL** d24 +0.45%/2,674 p .22; d6 +0.72% p .061 [LB] | edge shrank as volume grew ~10x | scripts/kalshi_mentions.py |
| M1/M2 | Mention NO at wider YES bands | +2.2..+5.5%, none past bar [L:kalshi_mentions] | -- | same |
| G2/G3/L1/L2 | Kalshi sports fav 65-85, dog <= 15c, ladder tails | -5.6%, -45%, +0.5%, +0.4% [L:kalshi_sports] | longshots overpriced but no rule past bar | scripts/kalshi_longshot.py |
| -- | Kalshi maker fav 50-80c; symmetric ladder maker YES/NO | -5.4%; -2.6% / +2.7% [L:kalshi_sports] | spread capture doesn't survive adverse selection | scripts/kalshi_maker_ladder.py |
| S1-S3 | Kalshi soccer 1X2: draws YES, fav >= 60 YES, tail NO | -6.5%, -1.9%, +1.9% p .087 [L:kalshi_soccer] | mids sum 1.005; made off Pinnacle | scripts/kalshi_soccer.py |
| N2 | Kalshi CPI ladders vs Cleveland Fed nowcast | 0 bets [L:kalshi_cpi] | ladders only quote rungs inside ~3 sd | scripts/kalshi_cpi.py |
| N6 | Kalshi daily gas vs AAA random walk | 0 bets [L:kalshi_gas] | same ladder structure | scripts/kalshi_gas.py |
| N7 | Kalshi TSA throughput | deprioritized [S] | same ladder structure | -- |
| -- | Econ consensus-reject (claims, U3, payrolls, GDP, core PCE) | T1 33 bets 0 losses, market-null p .08; T2 p .030 [L:econ_reject] | quoted tails fairly priced; revised-FRED leakage | notes/econ_reject.md |
| -- | Kalshi early NFL TOTALS ladders | CLV +0.33 p .11/47; taker +1.7%/-1.1% [L:kalshi_early_nfl_totals] | not stale (first tight ladder near close) | notes/kalshi_early_nfl_totals.md |
| -- | "Small markets are mispriced" (by lifetime volume) | look-ahead artefact [EA] | ex-ante volume shows no gradient | notes/smallmarket_calibration.md |
| -- | Polymarket negRisk "overround legs" | +10-14% is display-price artefact [EA] | live median spread 63c | same |
| LX1 | Logical arb across dependent Kalshi contracts (11-12..20) | 1 distinct leg set vs bar 5 in 7 days | too rare | notes/lx1_logical_arb.md |
| P1-OR | Bet on the OLD settlement definition after a source change (OpenRouter BYOK, 11-21..23) | lost $14.08; Kalshi used the displayed view; NEW 5/6 | Kalshi settles on the display | notes/IDEA_PATTERNS.md P-1/P-4 |
| PK1 | Pokemon cards (user idea via Triumph/Rips, 11-25): rip apps, MSRP->secondary flips, redeem-and-sell, JP import | rip apps return 86.9-88.1% of spend (Crypto.com research 11-10); ETB release-month median +$5.9 (n13), 3 mo +$2.8, 4/11 lose; platform FMV vs eBay sold ratio 0.988 (n6) | house edge ~12%; MSRP premium needs a queue win and decays | notes/pokemon_cards.md |
| XV-US2 | Cross-venue arb Kalshi / PM US / Gemini game winners (boost_hedge 11-25) | 0 cases >= 1c net @10 ct; best -0.39c (410 snaps), Gemini copies Kalshi quotes | fees + same makers; in-game 93 games: 8.5% of minutes >= 1c but 0/3,053 steady-quote minutes (best -0.20c); gaps = minute-bar timing (PM +1 min shift -> 0) | notes/boost_hedge.md |
| SC-misc | Small-capacity census rejects (11-25): mutual-bank conversions (~$3-6/mo, deposits locked years), CEF tenders (~$2/mo), gov surplus (no data; GovDeals blocks scripts), retired LEGO (~T-bill), tax-defaulted land, allocated whiskey (licence), reservation resale (CA AB 1640), sneakers, CS2 skins, textbooks, pallets | per-event rationing or fees | below $50/mo | notes/small_capacity_census.md |

**Cross-venue / soft venues**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| M1 | Kalshi vs Polymarket midterms | median gap 0.5c; flagged arbs = 3-candidate races [R] | not arbs (LA Senate kept as L18) | scripts/xvenue_elections.py |
| M2 | Kalshi vs Polymarket sports game winners | median 0.5-1c, cheapest round trip $1.021 [R] | market-made against each other | scripts/xvenue_sports_snapshot.py |
| -- | Kalshi vs Polymarket weather | 0/48 brackets under $1 after fees [EA] | no arb | notes/venues.md |
| -- | Polymarket US game winners vs Pinnacle | 0/116 +EV, within .72c [R] | made off sharp line | scripts/pmus_vs_pin.py |
| -- | Kalshi soccer vs Pinnacle (live) | 0/296 quotes >= 1% EV [R] | E3 edge doesn't exist on Kalshi | scripts/kalshi_soccer_vs_pin_snapshot.py |
| Q007 | ForecastEx other families (crypto/fin dailies, sports, elections, climate, symmetric cross-venue arb) | do-not-pursue list [Q] | stale last-trade / delisted / no gap | notes/q007_forecastex_breadth.md |
| -- | Venue declines: Bovada (offshore), PrizePicks (captcha), tennis-data (403), sign-up promos (not legal in CA) | [S], notes/soft_venues.md | legal / ToS / never bypass | -- |

**Stocks / thesis / earnings**
| ID | Idea | Evidence | Why dead | File |
|---|---|---|---|---|
| -- | 14 ETF rules: dip/rip x6, tech gate x2, learned lead-lag, 2% loss cap x2, sector momentum, sector reversal, vol-target | 0/14; vol-target alpha +2.7%/yr p .024 (bar .0036) = risk control [lab/stocks_ledger.jsonl] | simple timing doesn't beat holding | scripts/stocks_bt.py |
| -- | Classic pairs KO/PEP + 6 | +1.89%/yr p .052, ~0 after 2009 [R] | decayed as published | scripts/pairs_bt.py |
| -- | Twin securities (dual-class, ETF twins, dual-listed, GGR screen; 47 trials) | 0 pass; dual-class +3.8% gross -> -3.5% net [L:stocks_twins_yf] | costs | notes/pairs_twins.md |
| A1-B3 | Customer momentum, Fama-MacBeth, earnings spillovers both ways, SIC4 | 0/5 [L:company_graph_edgar_yf] | turnover 315%/mo eats it | notes/company_graph.md |
| C1 | Graph-smoothed momentum minus plain | **sealed FAIL** -0.69%/mo t -1.96 [LB] | graph neighbours add noise | same |
| E1p/E3p | Polymarket earnings beats: all YES, rich NO | +0.07%/971; -18.6%/368 [L:poly_earnings_beat] | calibrated (.732 vs 74.3%) | notes/earnings.md |
| E2p | Polymarket earnings cheap YES <= .60 | **sealed FAIL** -6.5%/97 [LB] | dev +11.4% was noise | same |
| -- | BE earnings straddle 10-22 | implied +-9.8% vs mean move 10.4-10.8% [S] | fair, not +EV | notes/earnings.md |
| -- | Retail anomalies (overnight, pre-FOMC, index adds, PEAD large-cap, 0DTE) | literature [EA] | reported dead for retail | notes/prior_research_2026-10-22.md |

Count: 3a 5 · 3b 13 (+3 recorders) · 3c 34 · 3d 91 rows (many rows bundle several ledger trials; the ledger has 351
scored trials in 56 families [FS]).

---------------------------------------------------------------------------------------------------------------------
## 4. Research system

**Pipeline** [FA s2]: Scout (researcher agent + scanners) -> Designer (`prereg` skill / experiment-designer: baseline,
ONE change, metric, success/kill, power, trial budget in QUESTIONS.md) -> Builder (script with pre-registration in the
docstring; `shasum -a 256` recorded BEFORE any market join; after the hash the scorer is frozen, a fix = `void_bug` row +
new hash) -> Auditor (data-auditor: joins, timestamps/units, lookahead, duplicates, sealed-file access) -> run dev
trials, every one appended to lab/ledger.jsonl -> Critic + Replicator (independent recompute, no shared code) ->
deterministic gate `fund_stats.py verdict` (DEAD / INCOMPLETE / LEAD / PAPER / SEALED-ASK; agents can't override) ->
`finding` skill -> forward paper logger (launchd) -> PM sealed ask ("yes <name>") -> PM sizes -> deterministic executor
with caps, KILL, loss stops, post-only. Every arrow is a file in the repo.

**Protocol** (notes/protocol.md): freeze first (data/frozen/2026-10-14 MANIFEST); every trial counts; sealed = one shot,
human yes, never re-scored; cluster duplicates by event; evaluate vs the de-vigged market, not 50%; distrust EV > ~5%,
one-book/one-side profit, line-move or "current" timestamps; shrink then 1/4 Kelly.

**Bars** [FS]: 351 scored trials in 56 families; ledger-wide Bonferroni p < 1.42e-4; dataset bar = .05/trials in that
dataset; LEAD needs BH q < .10 + both halves agree; forward needs >= 100 settled; 11 trials flagged with q < .1 and no
halves check (`fund_stats.py flags`). Power: n = ((1.645 + 0.842) sigma / mu)^2 (`fund_stats.py power MU SIGMA`) [FE].

**Hub project `fund`** [notes/FUND_NOTES.md]: STATE + NOTES (`hub note fund "..."`) + QUESTIONS.md (Q001 proposed,
Q002 running, Q003 sealed FAIL, Q004 running, Q005 done, Q006 running, Q007 done, Q008 running) + findings/. One-agent
lease. Headless cycle: `hub launch fund "Run ONE research cycle exactly as written in notes/FUND_CYCLE.md (section 'The
cycle'). Obey its hard rules."` (not scheduled) [notes/FUND_CYCLE.md].

**Agent types**: researcher (prior art), experiment-designer (prereg), general-purpose (builder), data-auditor, critic,
replicator, Explore (search); skills: prereg, finding, fanout, hub-start / hub-handoff. Past agent IDs are unreachable
after a /clear -- re-launch with the brief at the top of each report [EA s6].

**Credit-light /loop prompt** (verbatim, as launched 2026-10-28 10:20Z; stopped for /clear 10-29 [H5]):

```
/loop Fund research loop (quant-trader worktree /Users/jonathanwang/Desktop/vocalizations_lab/.claude/worktrees/quant-trader, sports/). CREDIT BUDGET: keep ticks cheap. Each tick: (1) run ONE combined status check (cd ~/.claude/quant-kalshi; .venv/bin/python scripts/kalshi_exec.py status | head; scripts/bet.py pnl | head; scripts/lip_paper.py report | head; scripts/nba_open_totals.py report | head -4) and note only NEW things (settlements, errors, kill-rule hits, alerts); (2) only if no research agent is running AND >= 3 h since the last one was launched (track in sports/notes/FUND_NOTES.md), launch ONE background agent on the top [proposed] question in sports/QUESTIONS.md or the next build item in sports/notes/FUND_ARCHITECTURE.md milestones (prereg first, dev-only, ledger, fund_stats verdict; builds = platform work like IBKR/ForecastEx connector prep, LIP report tooling, brief improvements); (3) when an agent finishes: record verdict in EDGES_AND_AGENTS.md/STATE.md/QUESTIONS.md, commit + push (git -c credential.helper='!gh auth git-credential' push -q https://github.com/ttt5600/NeruoBatLab.git worktree-quant-trader). NEVER place orders, change .env/caps, run sealed tests, or touch accounts without the user's explicit yes -- queue asks in STATE.md. Replies: 1-3 lines unless something material happened.
```

**Launching research by hand**: write the question in QUESTIONS.md (template at its top) -> `/prereg` -> background
general-purpose agent with a written brief (dev only, sealed never read, ledger every trial, evaluate vs market, CIs,
bar) -> critic/replicator -> `fund_stats.py verdict <strategy>` -> update EDGES_AND_AGENTS.md + this book + STATE.

---------------------------------------------------------------------------------------------------------------------
## 5. Tools / commands cheat sheet
Deployed tools: `cd ~/.claude/quant-kalshi && .venv/bin/python scripts/<x>.py`. Research tools: `cd sports &&
../.venv_quant/bin/python scripts/<x>.py`.

| Command | Does |
|---|---|
| `lb <team> [--fresh]` (/usr/local/bin) | live game check: state, pregame line, model, Kalshi, gap (cached, decision support only) |
| `rating <team>` (/usr/local/bin) | Bayesian team rating (prior + season blend; scripts/team_rating.py) |
| `bet.py place TICKER yes\|no --units U [--price P] [--tier A\|B\|C] [--taker] [--dry]` | the one router for API bets (post-only by default) |
| `bet.py log-external --venue ... --market ... --side ... --price ... --tier C --strategy judgment` | log phone/Robinhood bets |
| `bet.py settle \| pnl \| orders \| cancel ID\|--all \| shards \| allocate 0=70 3=30 [--confirm]` | journal / shard balances |
| `kalshi_exec.py status \| preflight \| kill` | weather executor |
| `kalshi_paper.py report` | weather paper |
| `forecastex_exec.py status` / `run` (dry) / `run --live` | E5 executor |
| `forecastex_paper.py report \| q008-validate` | FX1-fwd + Q008 |
| `lip_paper.py report \| programs` | L40 LIP paper |
| `nba_open_totals.py report \| show` ; `open_lines_logger.py report --league nhl\|nfl` | L32 / L33 / L34 / Q004 |
| `kalshi_wx_monthly_logger.py report` ; `pmus_weather_paper.py report` | L39 ; F4 |
| `live_board.py show \| report` ; `nba_midgame_scan.py show\|report` | live recorders |
| `gap_logger.py report` ; `live_signals.py report` ; `thesis_tracker.py report` | F3 ; F2 ; F6/F7 |
| `fund_brief.py` (07:30 auto) | PM brief -> notes/briefs/ |
| `nba_tonight_sheet.py` | tonight's NBA card (sports/scripts) |
| `nfl_ingame_fade.py interim` (Tuesdays) / `score` (once, after 12-02) | F1 |
| `fund_stats.py report \| verdict S \| families \| flags \| power MU SIGMA` | stats gate |
| `ev_check.py` | EV after fees + fractional-Kelly stake for any single bet |
| `nfl_simple_model.py week --json` ; `nba_simple_model.py today` | model numbers (NFL live output not to be bet before refit check) |
| `xvenue_elections.py` | midterm cross-venue scan (until 11-03) |
| `manual_bets.py` | legacy manual post-only orders (superseded by bet.py) |

---------------------------------------------------------------------------------------------------------------------
## 6. Lessons learned
1. **Markets are efficient where they are watched.** Every NFL/NBA/MLB closing-line angle loses ~the vig; in-game
   Kalshi reprices within ~1 min and beats our models (Brier .1284 vs .1319) [S], [R].
2. **Our edges are structural, not predictive**: stale far tails in thin retail books (weather), maker vs taker, and
   thin/second venues (ForecastEx). Literature agrees: makers earn what takers lose [FA s1].
3. **Models lead the OPENER, never the close** (NBA/NFL/NHL/CFB CLV p < 1/4000) -- but positive CLV is necessary, not
   sufficient: it must clear the opener's overround (O1 sealed fail) [R]. The money question is low-vig early execution.
4. **Cheap prices are adverse selection.** A cheap leader means the market knows something (L28: 253/268 triggers never
   offered <= .96); filled maker bids lose more than unfilled (K-FAV 90.5% vs 99.3%) [S], [EA].
5. **Base rate vs price.** An 85% hit rate is not an edge at -200 when fair is ~-555 (kicker system); "75% of companies
   beat" is already in the price [notes/nfl_kicker_system.md], [notes/earnings.md].
6. **Leakage/bug list** (check every new dataset): datetime64[us] // 1e9 epoch bug froze quotes -> fake +62%; NFL weather
   joined by row position (53% wrong); NBA sqlite spread unsigned (fake +7.2%); Kalshi expected_expiration = start+6h;
   soccer occurrence_datetime = kickoff+3h; ESPN prop last_updated is post-tip; proportional de-vig fakes longshot CLV;
   lifetime volume is look-ahead; display prices aren't quotes; revised FRED vintages leak [S], [R], [EA].
7. **Dev edges shrink.** M3 +4.3% -> +0.45% sealed at 10x volume; R_REB +2.7% -> -1.56%; ~300 trials give ~15 false
   p < .05 by chance [PL]. Sealed once, never re-scored.
8. **Capacity caps everything.** Weather maker tops out ~$144/month; size above ~$75/pick loses to adverse selection;
   P(losing month) does not depend on stake [FE].
9. **Learning time depends on bet count, not bankroll** (maker weather ~1,050 filled picks ~3 months; L32 +3% ~12
   seasons) [FE].
10. **Ops**: never infer which job to run from the wall clock (launchd runs late after sleep); verify a fill before a
   convention KILL; Kalshi taker fee is charged exactly, not rounded to 1c [S], [H4].

11. **Information-latency gaps are real but only on FRESH sources** (election 11-03, notes/election_needle_2026.md).
   Buy when a public resolution-path feed (vote count) is current and the thin venue lags (AZ-08 47c->95c); a frozen
   feed is the trap (stale NYT needles lost ~$150 on 1-9c longshots). Gate on freshness, cross-check the 2nd venue.
12. **Churn eats thin edges**: ~$78 fees in one night > the realised edge. Enter once, hold to settlement.
13. **Measure the bank from the exchange** (cash + portfolio_value); partial marks + a withdrawal triggered forced sells.
14. **Long-lived bots must run from outside ~/Desktop** (TCC revokes python's Desktop access mid-run) and survive
   lid-close sleep; poll only held/needed series (85 series @20s -> Kalshi 429s).

---------------------------------------------------------------------------------------------------------------------
## 7. Pending user decisions / next steps

| # | Ask / event | Exact wording or action | Source |
|---|---|---|---|
| 0 | (12-04) E4 band caps to SIZING_RULE's own 1/4-Kelly (change_size = human) | `KALSHI_PRICE_BAND_CAPS=0.97:48,0.93:19,0.92:18,0.90:15,0.88:12,0.85:10,0.80:7,0.75:6,0.67:4,0:3`; P&L/night -$0.27 [-1.66,+1.21] n.d., orig7 nightly SD $5.42 -> $3.68; MIA .58 would have been 3 ct not 19 | notes/e4_expand.md proposal |
| 1 | Deposit $2k on Kalshi, then fund the NBA shard | `bet.py allocate 0=70 3=30 --confirm` + raise weather caps | [H5] |
| 2 | ~~Turn on maker (E4 / Q001)~~ DONE 10-29 | -- | [S] |
| 3 | ~~Sealed test Q003~~ DONE 10-29: FAIL | -- | [S] |
| 4 | Optional ~$500 to ForecastEx (unlevered); optional Polymarket US API key | user | [H5], [S] |
| 5 | Weekly IBKR Mobile approval (Sunday) for IBC | user | [S] |
| 6 | Revoke + replace the Kalshi PROD key that was pasted in chat (file named kalshi-demo.pem) | user | [S], [EA s8] |
| 7 | Agent authority / fund shard 3 asks | user | [S] |
| 8 | X post-count test (~$13) yes/no; install F5 pick'em logger; free disk; confirm home state (CA vs CO) | user | [EA s8] |
| 9 | LA Senate / TX Gov judgment (election 11-03) | PM's call | [S] |
| 10 | Fix `espn.py::parse_prop` (ESPN dropped the over/under marker; first of each pair = over), re-run `collect.py props` | agent | [S] |
| 11 | L40 KILLED (weather LIP removed 10-29). L40b non-weather LIP paper: score at its T1 per notes/kalshi_lip_b.md | agent | lip_paper_b.py |
| 12 | F1 NFL in-game fade: score once after 2026-12-02 | agent | [EA] |
| 13 | L32/Q004/L34 at 100 settled picks -> decision rule | agent | [Q] |
| 14 | L39 sealed shot ~Feb 2027 | PM yes later | [Q] |
| 15 | Build a CFB totals logger for L36; fix Shin de-vig in gap logger (N4) | agent | [FS], [H4] |
| 16 | Restart the research loop (prompt in section 4) only if wanted -- loops are off by default | user | [H5] |
