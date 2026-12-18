#!/bin/bash
# Headless fund check (user 2026-12-17 chose "Background checks, option (a)"): launchd runs this at 01:17, 09:17 and 15:17
# local instead of the in-session cron tick.
#   quiet check  = tick_digest.py only (no Claude, $0)
#   CHANGED      = Mac notification + one fresh, small, locked-down `claude -p` that may READ files, read venue mail with
#                  gmailx, and write ONLY under ~/projects/fund-tick/ (no orders, no .env, no git, no MCP).
# Notes land in ~/projects/fund-tick/NOTES.md (Claude Code refuses headless writes under ~/.claude; tested 12-18);
# the next lead session merges them into sports/STATE.md.
# Side-effect-free test: `touch ~/projects/fund-tick/TEST_ONCE` then
# `launchctl kickstart gui/$(id -u)/com.jonathanwang.quant-fund-tick` -> runs only a trivial `claude -p` auth check (no digest,
# no state change) and logs the answer to run.log.
# Deployed copy: ~/.claude/quant-sports/scripts/ (with tick_digest.py), via acp from sports/scripts/atomic_deploy.sh.
set -u
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
QS="$HOME/.claude/quant-sports"
D="$HOME/projects/fund-tick"
mkdir -p "$D"
LOG="$D/run.log"
NOTES="$D/NOTES.md"
ts=$(date -u +%FT%H:%MZ)
REPO_SPORTS="/Users/jonathanwang/Desktop/vocalizations_lab/.claude/worktrees/quant-trader/sports"
MAX_USAGE=95            # above this weekly %, notify only (no Claude call)
CLAUDE_TIMEOUT=600      # seconds

notify() {  # $1 = text; quotes/backslashes stripped so osascript cannot break
  local t
  t=$(printf '%s' "$1" | tr -d '"\\' | cut -c1-230)
  osascript -e "display notification \"$t\" with title \"Fund check\"" >/dev/null 2>&1 || true
}

run_claude() {  # $1 = prompt; output -> $2
  (cd "$D" && perl -e 'alarm shift; exec @ARGV' "$CLAUDE_TIMEOUT" claude -p "$1" \
      --permission-mode dontAsk --strict-mcp-config --no-session-persistence --max-budget-usd 1.50 \
      --allowedTools "Read" "Grep" "Glob" "Edit(~/projects/fund-tick/**)" \
                     "Bash(gmailx search *)" "Bash(gmailx read *)" \
      --disallowedTools "Read(~/.claude/quant-kalshi/.env*)" "WebFetch" "WebSearch" "Agent") \
      < /dev/null > "$2" 2>&1
  return $?
}

if [ -f "$D/TEST_ONCE" ]; then
  rm -f "$D/TEST_ONCE"
  out="$D/test_$(date -u +%Y%m%dT%H%M).log"
  run_claude "Reply with exactly the word HEADLESS_OK and nothing else. Do not use any tools." "$out"
  rc=$?
  echo "$ts TEST rc=$rc answer=$(tr '\n' ' ' < "$out" | cut -c1-200)" >> "$LOG"
  notify "Headless test rc=$rc: $(head -c 80 "$out")"
  exit 0
fi

dig=$(cd "$QS" && FUND_TICK_HEADLESS=1 FUND_REPO="$REPO_SPORTS" python3 "$QS/scripts/tick_digest.py" 2>&1)
first=$(printf '%s\n' "$dig" | head -1)
echo "$ts $(printf '%s' "$first" | cut -c1-300)" >> "$LOG"
case "$first" in
  NOCHANGE*) exit 0 ;;
esac

printf '\n## %s (digest)\n```\n%s\n```\n' "$ts" "$dig" >> "$NOTES"
notify "${first#CHANGED: }"

usage=$(python3 -c "import json;print(int(json.load(open('$HOME/.claude/usage-watch/state.json')).get('percent') or 0))" 2>/dev/null || echo 0)
if [ "$usage" -ge "$MAX_USAGE" ]; then
  echo "$ts usage ${usage}% >= ${MAX_USAGE}%: notified only, no claude -p" >> "$LOG"
  exit 0
fi

prompt="Fund headless check (the user chose this on 2026-12-17). You are NOT the fund lead. You may read files and venue mail,
and write ONLY inside $D. Never place or cancel orders, never edit .env or any file outside $D, never run git.

The digest below flagged items. For EACH flagged item write 1-3 plain-English lines for the user: what happened, whether
money is at risk, and the exact command if the user must act. Rules:
- KILL file or orig7 at/below a revert line: reverts and KILL-file removal are the user's. Give the exact command; the revert
  backup and values are in ~/.claude/quant-kalshi/data/step3.json and step3b.json.
- New venue mail: read it (gmailx search all '...' then gmailx read ALIAS ID; run each gmailx command alone, no pipes) and say whether it changes market rules or
  settlement sources, restricts the account, or concerns deposits/withdrawals. Routine marketing = one line 'routine'.
- Errors: say whether trading stopped. Check the latest event=order rows in ~/.claude/quant-kalshi/data/kalshi_exec.jsonl
  (field ts, UTC). SSL errors -> the known fix is /etc/resolver/kalshi.com (check it exists).
- Losing settles, cohort_kill, loss_stop, test verdicts: one line each with the dollar amount.
Write the note to $D/LATEST.md. Its FIRST line must be a one-sentence summary under 150 characters (it becomes the Mac
notification). Then append the same note under a heading '## $ts (handled)' at the end of $D/NOTES.md. Do nothing else.

Digest:
$dig"

out="$D/claude_$(date -u +%Y%m%dT%H%M).log"
[ -f "$D/LATEST.md" ] && mv "$D/LATEST.md" "$D/LATEST.prev.md"
run_claude "$prompt" "$out"
rc=$?
echo "$ts claude -p rc=$rc log=$(basename "$out")" >> "$LOG"
if [ "$rc" -eq 0 ] && [ -s "$D/LATEST.md" ]; then
  notify "$(head -1 "$D/LATEST.md")"
else  # keep the answer even if the note file was not written
  printf '\n## %s (claude -p rc=%s; LATEST.md not written, reply below)\n%s\n' "$ts" "$rc" "$(grep -v unrecognized_model "$out" | tail -40)" >> "$NOTES"
  notify "Fund check: claude -p rc=$rc; see ~/projects/fund-tick/NOTES.md"
fi
exit 0
