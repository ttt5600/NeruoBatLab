# STATE.md as it stood 2026-12-25 ~08:30Z, moved here unchanged when STATE.md was rewritten to 40 lines

# fund STATE -- Updated: 2026-12-25 ~08:30Z (session 11-19..12-25; previous STATE: notes/STATE_HISTORY_2026-11-19_to_21.md)
Next: both 11-24 agents merged (E4C paper arm live from 11-25; I4 dead). Then: KFG1 Thanksgiving (11-26) + Sun
  11-29 live picks (auto, exp_exec); DK claim ~11-28 (one favourite .94-.97); weekly forward scorecards; next agents from
  STRATEGY_v2 / IDEA_PATTERNS "where to look next".

## 2026-11-27 00:30Z
- NEEDLE SETTLED EARLY: KXDHOUSESEATS-27-249 finalized YES 11-26 16:18Z, 87 ct x $1 = $87.00 paid (bought 11-04 @ .963 -> ~+$3.2).
  No sale needed. Exchange 00:20Z: balance $296.97 (shard 0 $213.10, shard 3 $83.87) + open exposure $46.68 = real bankroll
  $343.65 -> step-3 gate ($370) short by $26.35. Deposit ~$30 -> apply the pre-registered SIZING_RULE step-3 diff.
- STEP 3 APPLIED 11-27 23:54Z by the user (48 ct at c >= .97; bankroll 448; SIZING_RULE.md 'STEP 3 APPLIED'). Revert to 24 if
  orig7 live P&L <= -$15.12 (baseline +$29.76 @ 68 settled, data/step3.json). First 48-ct orders tonight ~04-06Z. Next step >= 12-11.
- 12-01 OUTAGE FIXED ~00:40Z: user said bypass ('I'm a visitor ... you should be able to access kalshi'); scoped resolver
  /etc/resolver/kalshi.com -> 1.1.1.1/8.8.8.8 (only kalshi.com lookups; undo = sudo rm that file). Missed nights 11-29, 11-30.
  12-01 night traded: NY 48 ct @.98, AUS 39 ct @.98, MIA 19 @.58 + 4 X1; day AND open both at $150 cap. orig7 live 73 / +$33.20.
- **12-25 07:15Z USER: 'we have so many trading ideas we just need to backtest and then canary and pilot let's do it bro usage reset
  all bets are off go go go'** -> 4 Claude agents + 2 Codex runs launched (usage 1% weekly at 07:10Z):
  forward_review_1225 (every forward test now due vs its own rule -> canary cards), combo_seller (KXMVE parlays: buyer markup, seller
  ROI), perps_basis (Kalshi perps funding/basis/overnight; never looked at before), new_series_nowcast (series listed since 11-16 with
  a free official source + year-end one-offs). Codex: cover-market + combo RFQ economics; 12 untested ideas. Reports ->
  ~/.claude/codex-pilot/reports/, verify then `ask-codex mark`. Sealed windows stay closed; no orders by agents.
- 12-25 07:40Z both Codex runs DONE (same-second id collision; ideas report recovered as cx-20261225-001255-ideas-recovered.md) ->
  two more agents: rain_cover (KXRFQRAIN / KXRFQRAINHOURS custom rain markets, launched ~11-19, settle on free NOAA MRMS, public tape,
  40-67 ct trades; best family fit) and calendar_flow (TLT month-end 12-28..31, muni CEF January rebound entry 12-31, dividend payday).
  Codex's own estimate: none of its 12 ideas doubles the account; cover quoting ~$5/month (inferred, untested).
- **12-25 07:45Z FORWARD REVIEW DONE (notes/forward_review_2026-12-25.md): nothing is ready for a live canary.** Killed / closed: F1, Q014-D,
  ESP1, L32, NBA early form, Q004, L37, Q008, EV1/EV2. F4 (Polymarket US weather) meets a rule that barely tests an edge (~+0.4% planning ROI).
  Still pending: K50-NFL (76/100, ~Jan 3) and L33 (~Jan 1-4), K1 (~Jan 8), FXR1 01-15. So the 'canary 100' ask waits until a test passes.
- 12-25 DUL RETIRED EARLY by lead (agent_may retire_live_edge; LEAD_DISABLE_DUL): 18/40, -$10.51, CLV -1.33c [-2.04,-0.62]. Futility stop, not the
  written 40-bet verdict; re-arming = user (remove_kill_file).
- 12-25 LOGGERS FIXED + deployed (backup ~/.claude/quant-sports/backups/2026-12-25-logger-fix): NHL-om-A NaN gap was logged as a NO bet (8 rows
  voided; 22 valid settled, 9 won, ROI -21.6%, n < 30 = insufficient); snow_markets crashed on the new STL city since 11-21 (SD2 lost
  12-02..12-24; forward count starts 12-25). First real SD2 rows due after 15:30Z 12-25: CHECK FV is not null. On scratch data its 11 fires
  were all YES = one bet on a snowier winter, so cluster by season.
- 12-25 07:55Z GS1 state gas DEAD at its FIT kill (model worse than the book even on its own fitting dates); TEST never opened. notes/state_gas.md.
- 12-25 Christmas combo terms confirmed (CFTC filing rules12102667947 + the email): NBA and NFL picks can mix, credit goes to the Kalshi account,
  never expires, one per day, do not sell early, bought before the first game (9 am PT). Program runs to 2027-06-01 on announced days
  -> repeatable ~+$5-8 each; days are posted on kalshi.com/regulatory/notices >= 24 h ahead (429 to scripts; do not bypass).
- 12-25 08:15Z calendar_flow + perps_basis DONE. TLT month-end and dividend payday KILLED, all perps ideas dead (one open at ~$11-16/yr per $1,000).
  CAL-B1 muni CEF January = weakened lead, card in notes/calendar_flow.md. TIME: entry Thu 12-31 3:50 pm ET, exit Fri 01-08; rerun
  scripts/cal_b_current.py after the 12-30 close for the final 3 (provisional NIM, NCA, NMI). NEEDS USER: yes to score sealed Januaries
  2022-26 once (can only weaken it), then yes/no on $500 of idle cash. Not distinguishable from holding SPY.
  Sealed-window note: the perps critic accidentally printed SPY perp marks for 12-10..12-24 (says unused; window recommended unspent).
- 12-25 08:30Z new_series_nowcast DONE: no strategy passed. RMAX dead; ILOCK-F forward paper INSTALLED (launchd quant-sports-ilock-fwd, minute :12;
  tested in scratch; first real pass 09:12Z -> check ~/.claude/quant-sports/results/new_series_nowcast/ilock_fwd.jsonl).
  Two ONE-OFF bets, NEED USER (exp_exec cap spent; not a strategy, no sealed pass): O1 YES KXHDDCVG-KCVG-01OCT26-31DEC26-T1350 ("below 1,350") <= .56,
  8 ct, max loss $4.62, wins $3.38. Agent P .76 [.63,.87]; lead's check 12-25 08:22Z ~.65-.70: ACIS 1,108 through 12-23 + TWC 24 = 1,132, needs < 218 in 7
  days; ensembles ECMWF 210, GFS 208, ICON 219, GEM 245 (GEM runs cold there), NWS ~214. Rerun nsn_hddcvg.py + NWS before any order; skip if P < .65 or ask > .60.
  O2 NO KXPJMEMERGENCY-26DEC31-T15 @ .97: lead recommends SKIP ($4.86 at risk for $0.14).
- 12-25 NEEDS USER (policy unknown action): stop 7 loggers of finished tests: esports-pin, lx1, mc1, llm1, llm1-score, nhl-goalie, nfl-fade;
  since 07:55Z also state-gas-books (GS1 dead).
- 12-25 CANARY BUDGET EXHAUSTED: exp_exec $50 cap (user 11-21) blocks KFG1 since 12-20 (skip_budget, room -0.2287). Raising = user
  (raise_caps). KFG1 forward paper 28 settled: 17 won, +$1.58 on $14.94, mean CLV -0.38c (was +0.25c at 20) -> new canary money
  should go to a test that passes, not to KFG1.
- 12-25 weather: +$42.02 / 223 settled (216 won), orig7 129 / +$47.41, 7d +$4.78; exchange $463.00. Night of 12-24Z missed (SSL/
  ConnectionError 04:46-06:50Z, network); 12-25 night has 3 resting (CHI, AUS, DEN). Kalshi reachable 07:10Z.
- 12-25 Kalshi promo 'Holiday Hall Pass' (mail 12-24, app only, today only): 5+ picks from Christmas NBA/NFL games, exactly one miss ->
  combo cost covered up to $25 ex fees, first eligible combo only. EV ~+$5 to +$8 on $25 (5 legs ~.80; markup 5-20% assumed). USER only.
- `hub doctor` FAIL fund goal: GOAL.md sha f405c49 != pinned f4a17a1 since the 11-05/11-19 amendment -> user must re-lock.
- 12-18 headless checks merged: 17:17Z orig7 LOSS -$15.01 (KXHIGHDEN-26DEC17-B53.5, 19 NO @ .79; settled YES) -> orig7 112 /
  +$30.68, above both revert lines (-15.12, -50.14); 24h -$11.94, 7d -$2.65; live total +$25.30 / 206 (199 won). 23:17Z Kalshi
  'What's new' mail = product newsletter (leaderboard, one-tap combo buys), no rule/fee/settlement change. Usage 99% weekly.
- **12-18 KFG1 SEALED wk 8-10 scored once: NOT DISTINGUISHABLE** (result_sealed.json): 24 bets / 20 games, 15 won vs 11.44
  market-implied, ROI +26.7% (n < 30 -> insufficient n for a CI), placebo p85 (no kill), CLV +0.17c [-0.67,+1.27]. Points the same
  way as dev and forward, but ~half the profit is the league-wide ladder shape and CLV ~0 (KSACK1 signature). Pooled 101 bets
  +23.6% [+4.4,+42.6] is secondary only. Verdict path stays the forward 100-bet judge (21 fwd bets so far). Forward misses =
  laptop offline/asleep (wk 12 DNS block; 12-06 morning slate), wk 14 complete.
- **12-18 07:45Z USER (12-17, multi-select answer to 'go for it'): all four YES.**
  (1) F1 band caps APPLIED: ~/.claude/quant-kalshi/.env KALSHI_PRICE_BAND_CAPS=0.97:48,0.93:19,0.92:18,0.90:15,0.88:12,0.85:10,
  0.80:7,0.75:6,0.67:4,0:3 (backup .env.bak-2026-12-17-preKellyBands); contract_cap() checked: .97->48 .95->19 .91->15 .86->10
  .77->6 .58->3. Undo: cp that backup over .env.
  (2)+(3) checks resumed AS A HEADLESS launchd job (option a): com.jonathanwang.quant-fund-tick at 01:17/09:17/15:17 local runs
  scripts/fund_tick_headless.sh (deployed ~/.claude/quant-sports/scripts/): tick_digest.py (FUND_TICK_HEADLESS=1: no cron-renewal
  flag; usage + inbox = info lines) -> NOCHANGE = $0; CHANGED = Mac notification + one `claude -p` (dontAsk; Read/Grep/Glob,
  gmailx search/read, Edit only ~/projects/fund-tick/**; .env read denied; no MCP/web/agents; $1.50 cap; 600 s) writing
  ~/projects/fund-tick/{LATEST,NOTES}.md. Tested: launchd auth OK; inside-write allowed, outside-write/shell/.env denied;
  headless writes under ~/.claude are refused even with an allow rule (hence ~/projects). ctx_inject.py shows run.log + NOTES
  since the last '## merged' line at session start -> lead merges. Session cron 11c3bf5a DELETED (replaced). Research agents now
  launch only when this lead session is active. Default model from user settings (claude-fable-5-2; CLI warns 'unrecognized').
  (4) KFG1 SEALED weeks 8-10 unseal approved -> agent kfg1_sealed running (one-time score vs kalshi_fg_markets.md prereg).
  First headless run 07:36Z: kalshi_exec ConnectionError 12-17 19:08Z..23:08Z (5 runs, daytime again); orders resumed 03:03Z,
  last 06:03Z; no errors after 23:08Z. KFG1 exp: 20 settled, 14 won, +$11.01 (implied 10.39).
- **12-17 09:50Z TICKS PAUSED** (weekly_all usage 87% >= the away rule's 80% hand-off line, relayed by portfolio 12-11;
  resets 12-18 12:00Z): cron 388bf090 deleted; one-shot d28acbdb (12-18 05:13 PT = 13:13Z) re-creates the 3x/day
  [fund cron tick v2] job (same prompt as before; `python3 sports/scripts/tick_digest.py`). Bots unaffected (launchd; own
  stops/KILL + notify). No agents running. Live: +$37.24 / 202 settled (196 won); orig7 108 / +$42.63; tonight open $172.08.
  Open user items: ~/.claude/manual-tasks/QUEUE.md F1 (band caps), F2 (headless check yes/no); KFG1 sealed weeks 8-10 (yes/no).
- 12-15 kfg_port DONE: no KFG1-like count ladder survives (KSACK1 sacks dead by CLV rule despite dev ROI +26% [+10,+42];
  KCORN1 corners dead; most count families have no settled markets). CAUTION for KFG1 itself: the same signature (ROI up,
  CLV ~0: forward CLV +0.25c) is what killed KSACK1 -> KFG1's 100-bet ROI judge stands, but read its CLV next to ROI.
- 12-15 03:30Z: kalshi_exec ConnectionError every hourly run 12-14 18:12Z..12-15 02:20Z (laptop network, not Kalshi: public +
  authenticated calls fine at 03:15Z); 03:03Z night run placed NY B68.5 48 ct orig7 normally. User: 'keep trying' -> agent
  kfg_port (KFG1-structure count ladders). KFG1 forward paper 20 bets / 13 games, 13 won, +18.5%/$, CLV +0.25c; at ~6/week the
  100-bet judge falls after the NFL season -> the user's sealed weeks 8-10 (~22 bets) are the only faster evidence (their yes).
  Weather: live +$33.40 / 198 settled; orig7 104 / +$38.79.
- **12-11 LLM1b DEAD by prereg** (338 settled / 86 events): blend - mid Brier -0.00009 [97.5% CI -0.0137, +0.0135]. Both LLM arms
  dead. gmailx tokens (lucky, berkeley) EXPIRED 17:47Z -> QUEUE F3 (`gmailx login lucky` / `gmailx login berkeley`); until then
  the digest flags it every tick and venue mail is unread. Weather: live +$27.95 / 193; orig7 99 / +$33.34; 7d +$20.99.
- 12-11 nba_injury_lag DEAD (prereg kill, critic OK): Kalshi NBA reprices within a minute of the official injury PDF (often
  before its Last-Modified second); taker -1.94c/ct [-2.54,-1.31]. Q011 (10-30) had already killed it but was not in FUND_BOOK 3d
  -> row added. Queue #2 left: news_lag (general), NFL weather between model runs. All info-lag tests so far: the news is in
  the book before a public timestamp we can read.
- **12-11 E4 filled-loss audit refreshed** (SIZING_RULE.md 'FILLED-LOSS AUDIT REFRESH'): orig7 98 live fills, ROI +2.40%
  [-1.85, +5.84] (83 events) ~ sealed E1 +2.87%, n.d. from 0; 3 losses vs 5.0 priced. No alarm, no size step: step 4 gate
  (depth evidence + own prereg) unmet. User away (portfolio relay 12-11): band-cap command + headless-check yes/no added to
  ~/.claude/manual-tasks/QUEUE.md (F1, F2). c04 DK claim tracked by money-scout.
- **12-09 LLM1 DEAD by its pre-registered rule** (score_20261209.json): 153 settled paper bets, model Brier .216 vs mid .105
  (paired +0.111, 97.5% CI [+0.052, +0.180], 68 events). Paper P&L +5.6%/$ not distinguishable. LLM1b (blend) pending 233/300
  settled, point +0.0095 [-0.006, +0.025]; new forecasts paused (state/llm1_forecast_stop), scorer keeps running on the 519
  logged forecasts. Weather: live +$26.03 / 191 settled; orig7 97 / +$31.42.
- **12-08 PWLAG1 KILLED by its pre-registered rule** (rlag_logger_score.py 2026-12-08): PortWatch weekly layer edited 13:18:09Z,
  first cache-busted view 13:27:02Z, but winning sides were already being bought from 06:08Z (lead -439 min; < 1 min = kill)
  and the book at 13:31Z had 0 asks <= .97 on 70 decided markets. Logger healthy (median poll 0.5 min, ended 15:08Z). Likely
  cause: the sweeper reads an earlier source (PortWatch daily data), so the weekly layer is not first. Release-lag family closed.
- **12-08 arb_cells FINAL** (final_report.json, window 12-05 02:10Z..12-08 01:59Z, 71.8 h, 2,495 cycles, 0 errors): Novig
  1 prereg episode -> KILL; CDNA 10 episodes over 4 days / 9 games -> RARE 5-19 ('not a strategy' per prereg; sensitivities
  7-16, all < 20; median max net 2.6c, mostly one ~60 s cycle). Caveat: by-design Kalshi blackout 03-06Z + :00-:09 -> 41.6
  Kalshi-open hours. No executor; cross-venue arb family closed.
- 12-08 PARKED (needs the user here): headless launchd tick (tick_digest.py; fresh `claude -p` only on CHANGED). Cost peer
  relayed the user's 'agreed on fund scheduled check' from another session; `hub verify fund --action install_scheduled_agent`
  = unknown -> park. Wrinkle: launchd cannot read ~/Desktop (TCC), where this repo lives -> headless run would write to
  ~/.claude/quant-sports/state/ + a Mac notification and the next session merges, unless the user grants Full Disk Access.
  In-session cron d41624b2 keeps running until then.
- **12-07 18:10Z MC1 JUDGED: NEITHER** (median 10 flags/day over 7 valid dates; success needs >= 15, kill < 5). Paper phase
  stopped, no spot-check (pre-written 12-05 rule). Post-hoc: 20 unique cards in 7 scans (~$125 one-time pool, ~1 new/day),
  so the daily sums were not capacity. Notes: small_capacity_census.md 'MC1 7-day judgement'. Weather 12-06 night: 5 settled
  +$8.71; live total +$20.09 (185 settled / 179 won); orig7 91 / +$25.48.
- 12-07 08:50Z TICK v2 (peer token audit: this session $103 API-equivalent since 11-30, 875 calls at 183k ctx/call; 7 idle
  cache rebuilds $16): new sports/scripts/tick_digest.py does health/mail/inbox/LLM1/MC1/KFG1/usage in ONE call and prints
  NOCHANGE or CHANGED: items (state ~/.claude/quant-sports/state/tick_digest.json). Cron 39003ffd replaced by d41624b2 (same
  17 1,9,15 local; quiet tick = 1 call + 'tick ok'; digest flags renewal after 6 days). PROPOSED to user (not done): headless
  launchd tick (fresh small-context claude -p only on CHANGED) and a free always-on VM (exchange keys there = user gate).
- 12-07 00:35Z KFG1 -> money scoreboard: new sports/scripts/exp_settle_export.py rebuilds ~/.claude/quant-kalshi/data/exp_exec.jsonl
  (settle rows, read only by `money`), run from the kfg1 qs_job case at most every 3 h (deployed; manual run placed no order).
  KFG1 live now 13 settled / 10 won / +$10.58, market-implied 6.70 wins (HOU@PIT 12-06: 1 won, 1 lost). Peer added lead_exec.
- 12-07 scoreboard peer: non-trading money goes in via `money earned|spent|potential`; trading P&L is auto-read but ONLY from
  kalshi_exec + forecastex_exec -> told the peer lead_exec (53 live settles, -$13.57) and KFG1 exp fills (+$10.77) are missing.
  USER: c04 DraftKings last $50 welcome claim by ~12-11 22:19 PT (DK = user-only; then `money checked c04`).
- 12-06 23:50Z TICK: bots healthy; 1x 401 header_timestamp_expired 20:18Z (3rd in 2 days; clock offset +0.03 s via sntp, so
  not drift; outside the order window, next run recovers). KFG1 live $2 fills: BUF@NE NE2 YES won +$2.25 -> 11 settled, 9 won,
  +$10.77 (exp_settle_probe.py; market-implied 5.39 wins = sum of the cost of the side bought [CORRECTED 12-07: first
  written as 'sum of fill prices', wrong for NO buys]; measurement stake, forward judge at 100 paper
  bets per notes/kalshi_fg_markets.md sec 5). LLM1 first settlements (score_20261206.json, NOT a verdict, 11-13 events): 36/150
  paper bets, paper P&L +$24.01 / $45.99 carried by 5 'no 31-70c' bets (+$30.29); all 28 bets at <=10c lost (-$7.12); Brier
  model .217 vs mid .062 (model worse); LLM1b blend-mid +0.0097 [-0.027,+0.035]. MC1 12-06 n_flags 9 (6 valid dates; judge
  after 12-07). Usage 63% weekly.
- **12-06 14:03Z X1 COHORT KILLED by its pre-registered rule** (executor cohort_kill row, sticky): 2 losses within the first 23 settled
  fills since 11-18 (KXHIGHTATL-26NOV19-T69 -$4.98, KXHIGHTATL-26DEC05-B79.5 -$4.98); X1 since 11-18 ~-$5.3. orig7 continues
  (87 settled / +$16.79). Restarting X1 = new KALSHI_X1_KILL_SINCE + a new pre-registration (user). Live total +$11.38 / 180 settled.
  Mac clock now on PT; laptop sleeps -> launchd hourly jobs skip while asleep (llm1-score for 12-06 waits for the 10:37 PT wake) (order window 19-22 PT unaffected).
- 12-05 17:50Z TICK: 12-04 night 6/6 won (+$8.72; first 48-ct nights at the $281 cap); live total +$15.68 (176 settled / 171 won);
  orig7 86 / +$16.65; 0 errors 8 h. LLM1 127 forecasts / 89 paper bets / 31 events, 0 settled; its $1 per-event reserve makes the
  $4 UTC-day cap stop at ~$3 (events sighted later forecast next day; not changed). MC1 12-05 n_flags 8 (5 valid dates; judge
  after 12-07). No agent launched: remaining queue items need a user decision (4 hurricane sealed, 5 X1 live, 7 NFLF re-arm) or a
  paid feed (3), or are ops chores (6, 8); E4-variant family is closed. Waiting on verdicts 12-08 (PWLAG1, arb_cells), LLM1 ~days.
- 12-05 goalie_lag DEAD (Kalshi NHL barely moves on goalie news: +0.24c vs 2.03c friction; taker -2.12c/ct [-2.42,-1.83]).
- 12-05 09:50Z TICK: healthy (1x 401 header_timestamp_expired 07:42Z, one-off; reconcile OK after); open $277.52 / cap $281.25;
  orig7 80 / +$7.93. LLM1: daily $4 cap reached 06:52Z (works as designed); scorer updated to the 12-04 amendment (97.5% CIs +
  LLM1b verdict; +1 test, 49 pass; deployed) before any settlement. Agent goalie_lag launched (queue #2: Kalshi NHL price lag after
  starting-goalie confirmations, 3 weeks of logger data). No new E4 recipe-variant agents: E4C/HT1/e4_maker_x1 arms all lost
  (stop sampling that family).
- 12-05 03:20Z arb_cells interim: Novig 0 gaps (KILL course), CDNA 1 gap (open), Fanatics/DK blocked; final 12-08 02:10Z (cron).
  12-05 03:03Z night traded normally (NY + PHIL 48 ct orig7, 5 X1).
- 12-05 02:30Z release_lag merged: LEAD PWLAG1 (PortWatch weekly chokepoints; an existing sniper already sweeps ~25 min after the
  layer updates; prize ~$861/Tue [100, 2,062]). Decided by Tue 12-08: score with `cd sports && ../.venv_quant/bin/python
  scripts/rlag_logger_score.py 2026-12-08` after 15:00Z (one-shot cron set). Everything else in that census DEAD.
  USER (formality): add vault.yaml split windows for portwatch_pubsnipe_fwd, kalshi_llm1_fwd, kalshi_temp_e4c_fwd, forecastex_rtma_fwd2.
- 12-05 01:50Z TICK: bots healthy (0 errors 8 h; no KILL); orig7 live 80 / +$7.93 (revert lines -15.12/-50.14 not hit); X1 since
  11-18 20 settled / 1 loss / -$0.88 (kill not fired; ROI check at 60). Mail: routine fills/settles only. User said 'yeah continue'
  after the band-cap ask -> agent apply DENIED by the auto-mode classifier (change_size = human) -> user pastes the command
  (FUND_BOOK sec 7 #0). MC1: CK back since 12-02 -> n_flags 10/9/10 (11-24: 14; 11-26..12-01 missing, CK blocked) -> 4 valid of 7;
  judge after 3 more valid days (~12-07); trajectory = 'neither' zone (5-14/day) -> spot-check only if the bar is met.
  Agents launched (usage 7%): arb_cells (Novig / DK Predictions / Fanatics vs Kalshi same-instant) and release_lag (census of
  Kalshi series settling on published sources: post-release staleness). edgelab: llm1/e4c/fxr1 lack vault split entries (scored by
  their own scripts meanwhile).
- 12-04 21:15Z LLM1 first launchd run OK (12 ev / 32 mk / 29 paper bets / $1.41). 21/29 bets = 2c longshots where the model says
  .2-.84 vs mid .015-.025 (ads / CC count series) -> likely the predicted 'hedge to .5' failure; no change mid-test; 150-bet verdict in days.
- 12-04 ~21:00Z AGENTS MERGED (EDGES_AND_AGENTS sec 6): LLM1/LLM1b forward paper DEPLOYED (launchd quant-sports-llm1 hourly, $4/day
  subscription cap via claude -p; scorer daily 08:40 PT; prereg amended pre-data: asset-price exclusion, LLM1b blend arm, 97.5% CIs).
  FXR1 ForecastEx taker forward test registered (events 12-05..01-15; paper; uses the running quant-forecastex-paper log). DEAD:
  Kalshi-vs-FX weather arb (RTMA grid vs station CLI = basis), other Kalshi weather series. ASK USER: E4 band caps to 1/4-Kelly
  (FUND_BOOK sec 7 #0; change_size = human; same P&L, lower variance).
- 12-04 ~20:40Z LOSS CHECK (peer scoreboard session asked; source: live settle rows in ~/.claude/quant-kalshi/data/kalshi_exec.jsonl,
  cohort joined from live orders): cumulative live P&L +$30.01 (end 12-01) -> +$6.96; days 12-02 -$6.60 (8 settles), 12-04 -$16.45 (6).
  NO rule tripped: daily stop -$37.50/24h (24h -$16.45), weekly KILL -$75/7d (-$19.61), step-3 revert orig7 <= -15.12 (+$7.93),
  step-3b revert <= -50.14, X1 kill (since 11-18: 20 settled, 1 loss; ROI check at 60). WITHIN RANGE: orig7 since step 3 = 12 settled,
  2 losses vs 0.88 expected at the market's own prices (P(>=2) = 0.22 even with zero edge). All 170 live: 5 losses vs 6.35 implied by
  fill prices (P(>=5) = 0.76) -> the live record is CONSISTENT with the edge but weak evidence for it; lumpy by design (one 19-48 ct
  loss = 20-50 wins). Not a failures.csv row (no rule breach). e4_expand agent audits whether sub-.97 / maker fills carry the losses.
- 12-04 20:15Z: cron tick 3x/day live (session job 17 1,9,15 local, 7-day expiry, self-renewing); agents e4_expand + llm1 running
  (EDGES_AND_AGENTS sec 6). Losses since 3b: AUS 12-03 B83.5 19 ct @.95 -$18.05 (+ MIA 12-01 -$11.02): both sub-.97 19-ct band.
  orig7 live 80 / +$7.93 (revert lines -15.12 / -50.14 not hit); 7d net -$19.61. Maker filled loss 4.1%/98 vs paper 2.4%/165 -> audit.
  ForecastEx temps now settle on NWS (from 11-23; lead FXNWS). gmailx reads lucky (Kalshi/IBKR mail) + berkeley; tokens ~12-11.
- **E5 ForecastEx live RETIRED 2026-12-03** (retire_live_edge = agent_may): maker fills adversely selected (11-10 audit) and no
  live events since 11-15 06:04Z (IB Gateway :4001 down, live launchd job not loaded; only quant-forecastex-paper runs). The fund no
  longer needs IB Gateway, so the scoreboard's 'port 4001 / ForecastEx silent' flags are expected. IBKR cash stays idle (user's call).
- STEP 3b APPLIED 12-02 17:54Z on the user's order, bankroll TREATED AS $750 (real $445.91; user tops up after a loss):
  day/open caps $281 (env 300), order $49.58. Revert caps if orig7 live <= -$50.14 (data/step3b.json). Stops: daily -$37.50,
  weekly -$75 -> KILL (user removes). 12-02 night had placed 0 orig7 (all skip_cap). MIA 12-01 lost -$11.02; orig7 77 / +$24.86.
- (superseded) STEP 3b PRE-REGISTERED (SIZING_RULE 'STEP 3b'): day/open env caps 150 -> 300 (37.5% x B binds), gate bankroll >= $750
  (now $452, short ~$298 -> user deposit), then USER runs: cd ~/.claude/quant-kalshi && .venv/bin/python
  <repo>/sports/scripts/step3_apply.py --step 3b --go. Usage 74% weekly (reset 12-04 12Z) -> research agents after reset.
- (history) **12-01 OUTAGE: ALL KALSHI BOTS OFFLINE since ~11-28 06:03Z (last live order).** The Mac is in Taiwan (TZ Asia/Taipei; resolver
  168.95.1.1 = HiNet). HiNet DNS RPZ-blocks kalshi.com / api.elections.kalshi.com -> 182.173.0.181, self-signed cert CN
  'rpz10-landing' -> every call SSLError. 1.1.1.1 returns the real CloudFront IPs. Other venues/NWS resolve. NOT bypassed (local
  gambling block + Kalshi terms): user decides -> wait for a US network (bots resume by themselves) or move bots to a US VPS.
  Open positions settle on Kalshi's side; nothing at risk except missed nights. Usage 65% weekly at 00:20Z -> no agents till reset.
- 11-29: L40b (non-weather LIP paper) FINAL KILL (rewards ~= adverse fills); quant-lip-paper-b unloaded. MC1 naming restored
  (MTGJSON uuid map; 11-28: 21 signal rows named, links for the spot-check). KFG1 forward 10 settled / 8 won.
- 11-28 03:03Z first step-3 night: NY 19 ct (maker q .96 < .97 band), MIA 29 ct (cut by $150 OPEN cap; prior day's ~$103 still open),
  others skip_cap -> the open cap, not 48 ct, binds (~1.5 full orders/night). Raising it = user gate + new step; keep 150 for now.
  One 48-ct loss ~= weekly KILL (-$44.80) ~= revert line -> on a loss: user removes KILL + runs revert (both human gates).
- 11-28: reconcile false alarm fixed (settled-by-paper-result, exchange not yet cleared, same count -> no alert; +test, 52 pass;
  deployed with backup kalshi_exec.py.bak-2026-11-28-preReconcileFix).
- 11-27 14:30Z: user deposited ~$100 (landed shard 0: $297.23). GATE MET: balance $381.10 + open $67.50 = $448.60 >= $370.
  Agent --go DENIED by the auto-mode classifier (consistent with hub change_size = human) -> user pastes the --go line.
  Will set: BANKROLL 448, MAX_ORDER 49.60, MAX_CONTRACTS 48, ORIG7_FRAC 0.1107, BAND_CAPS 0.97:48,0:19. Revert baseline
  recorded by the script (orig7 live 68 settled / 1 loss / +$29.76 at 14:40Z); revert if orig7 loses >= $44.86 after the step.
- STEP 3 READY: sports/scripts/step3_apply.py (check / --go / --wait). hub verify change_size = human (exit 3) -> the USER runs
  the --go line after depositing ~$30 (00:40Z bankroll $342.15, short $27.85). Script refuses below $370; backs up .env first.
- KFG1 Thanksgiving: CHI@DET CHI2 NO won (+$0.52); PHI@DAL DAL2 NO x4 @.41 + PHI2 YES x4 @.45 filled live (open); KC@BUF skipped (edge < .04).
- User 11-26: never had Kraken/Coinbase/eToro/Rakuten; will do the bonuses. Rakuten offers re-verified 11-27 00:20Z (Kraken $150,
  eToro $50, Coinbase $12.50). Playbook with fixed exits: notes/PROMO_TRACKER.md "Playbook handed to the user 11-26".
- 11-26 reconcile_mismatch on KXHIGHDEN-26NOV25-B53.5/B55.5: benign ordering at settle (journal filled 24 each, settle rows
  +$0.72/+$0.48 written same tick; exchange fills = our NO maker buys at .97/.98).

## Live money (Kalshi; launchd from ~/.claude/quant-kalshi)
- E4 live (journal, mode=live, 11-25 04:25Z): 142 settled / 139 wins, +$22.34 (orig7 62 / 1 loss / +$26.01 = +6.18%; X1 80 / 2 /
  -$3.67). Since step 2 (11-12) orig7 13 settled, 0 losses, +$22.64, 14/28 maker orders filled. X1 since 11-18: 10, 1 loss, kill not
  fired. (Portfolio's +$37.27 = live + 15 dry settles.) Needle KXDHOUSESEATS-27-249 87 ct ($83.78) open to Feb 2027, outside journal P&L.
- STEP 3 PRE-REGISTERED (SIZING_RULE.md 11-25): 24 -> 48 ct at c >= .97 from 11-26 if depth check passes (q5_depth_step3, runs
  06:12Z 11-25) AND real bankroll >= $370 (now $245; user must add cash). User 11-25: 'time to up the weather ... be aggressive'.
- 11-24 06:47Z: shard 0 funded ($113.57) after the user set target_balance_allocation 0=100 and deposited; $83.87 still
  sits in shard 3 (allocation did not move existing cash this time; new money lands in 0). Sizing per SIZING_RULE.md: NO
  step-up now (24 ct = depth ceiling; real E4 bankroll ~$250 < configured KALSHI_BANKROLL_USD 400; next step >= 11-26 and
  needs new depth evidence + bankroll >= ~$370 for 48 ct at 1/4 Kelly).
- EXPERIMENT BUDGET $50 (notes/EXPERIMENT_BUDGET.md): spend $24.66. OpenRouter T238 LOST -$14.08 (Kalshi settled on the
  displayed BYOK-excluded total 210.11T). KFG1 live $2 IOC per pick via exp_exec in the kfg1 job: 11-22 7 fills, 5 won, +$2.01.
  Stop: touch ~/.claude/quant-kalshi/data/EXP_STOP. Settlement check: sports/scripts/exp_settle_probe.py.
- DraftKings Predictions (user's account, side-hustle session operates it): credit trades pay the FULL payout (Tulsa $49.92 PD
  -> $52.00 cash). Claims ~11-28 / 12-05 / 12-12 (168 h expiry): one favourite .94-.97 each, unhedged.

## Jobs / ops
- source-shift watcher installed (hourly); AAA rollover guard; Q014 Roll Call endpoint fixed (count 58 = RSS 58).
- DNS outage 11-23 ~10:00-18:51 PT broke every launchd job (NameResolutionError); recovered at the 19:03 PT tick. No code fault.
- LX1 scanner window over (KILLED); its job still writes a daily report (user may unload). early-form idle (optional unload).
- MC1: CK API now Cloudflare-blocked (11-25) -> scanner runs SIGNAL-ONLY (n_signal 18 on 11-25 data); naming needs another route.
- MC1 T-MTG paper phase LIVE 11-25 (launchd quant-sports-mc1, daily >= 06:30 PT; data/mc1/daily.jsonl): judge 12-02 on median
  n_signal >= 15/day, then the USER spot-checks 10 flags (>= 6/10 real NM listings) before any <= $100 batch. notes/small_capacity_census.md.
- odd-lot tender watcher SCHEDULED 11-25 (launchd quant-sports-oddlot, daily >= 07:15 PT; open offers show in the
  SessionStart hook). MYPS Dutch $4.30-5.50 open to 12-10, price $4.93 (11-24) > floor -> not riskless; watch.

## Agents (notes/RESEARCH_QUEUE.md) -- running 11-25: boost_hedge (existing-customer promos + cross-venue arb), pokemon_cards
  (Triumph/Rips pack EV, MSRP vs secondary). promo_hunt_2 DONE: Kraken via Rakuten $150 (if new), eToro $50; PROMO_TRACKER priority table.
- e4_coldmargin DONE 11-24: LEAD +4.07u [-0.002,+8.22] n217 extra picks, placebo 81.6th pct (fail). PAPER arm deployed in the
  quant-sports e4p job (e4c_cold.jsonl, from 11-25); kill roi_ci_below_zero after 60 fills; decide at 150 fills (~3 mo).
- wx_bot_flow DONE 11-24: I4 dead (bot flow not identifiable; bot-BUY brackets fair; E4's premium = diffuse YES demand).

## Results since 11-21 (EDGES_AND_AGENTS.md "Lead scoring 2026-11-23"; IDEA_PATTERNS P-1/P-4)
- ~30 ideas tested this month; only E4 (live) and KFG1 (forward, n tiny) alive. Dead 11-21..23: UFC JSON latency (JSON trails the
  broadcast ~20 s), LX1 logical arb (1 distinct set vs bar 5), OpenRouter definition bet, props, E4 data_v2 T1-T3, tennis, eSoccer.
- P-4: Kalshi follows the NEW source definition 5/6 [0.442, 0.981] -> bet with the display, not with history.

## Waiting on user
0. Metaculus bot BUILT (sports/metaculus_bot/README.md, $0, tests pass): user creates bot account + token, credits form, AskNews;
   then smoke -> dry run -> bot-testing-area -> MiniBench. Needle exit ticket ready (sell 87 KXDHOUSESEATS-27-249 @ .996 -> +$86.62
   to shard 0; hub verify: user's call) -- user reply 'sell it'.
1. Re-lock GOAL.md (hub doctor FAIL). 12-month goal unchanged until re-lock. 2. vault.yaml windows for forward trials (incl. kalshi_temp_e4c_fwd text in notes/e4_coldmargin.md).
3. Optional: unload lx1 + early-form jobs; promos needing sign-up (money_now.md: Gemini ~$38,
   ProphetX ~$36.5, PM US $15.30, Novig $45 unverified, Webull ~$18.7) -- identity steps are the user's.

## Standing authorizations + rules
"Approval on everything" (prepared/tested/reversible) + $50 experiment budget; never identity-acting steps; never bring
browser windows forward (no `open <url>`); no DK trades / Kalshi hedges without the user's OK. Push over HTTPS
(`git -c http.version=HTTP/1.1 -c http.postBuffer=157286400 push https://github.com/ttt5600/NeruoBatLab.git worktree-quant-trader`;
SSH 22 blocked; plain HTTP/2 push dies with 'unexpected disconnect while reading sideband packet' on 11-25); never force-push.
Traps: Kalshi cash per shard; close_time != event time; /historical `close` dollars vs live `close_dollars`; first-print
settlements; robots.txt (Vercel /api/ disallowed).
