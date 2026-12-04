#!/bin/bash
# Install (or refresh) the LLM1 / LLM1b forward paper test (notes/prereg_LLM1_thin_markets.md; build notes notes/llm1.md).
# launchd cannot read ~/Desktop (TCC) -> runs from the deployed copy ~/.claude/quant-sports via scripts/qs_job.sh.
#   com.jonathanwang.quant-sports-llm1        launchd 3600 s: llm1_log.py run --daily-cap-usd 4 --max-events 12
#   com.jonathanwang.quant-sports-llm1-score  launchd 3600 s: llm1_score.py once per PT day at the first run >= 08:40 PT
# Paper only: no orders, no Kalshi keys (public GETs). Forecasts call `claude -p` (the user's Claude subscription; capped).
# Output: ~/.claude/quant-sports/results/llm1/. Stop: launchctl bootout gui/$(id -u)/com.jonathanwang.quant-sports-llm1
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
. "$SRC/scripts/atomic_deploy.sh"
DST="$HOME/.claude/quant-sports"
LA="$HOME/Library/LaunchAgents"
[ -x "$DST/.venv/bin/python" ] || { echo "deployed venv missing: run scripts/install_quant_sports_agents.sh first" >&2; exit 1; }
command -v /opt/homebrew/bin/claude >/dev/null || { echo "claude CLI not at /opt/homebrew/bin/claude" >&2; exit 1; }
mkdir -p "$DST/scripts" "$DST/logs" "$DST/state" "$DST/results/llm1"
for f in qs_job.sh llm1_log.py llm1_forecast.py llm1_score.py kx_throttle.py; do acp "$SRC/scripts/$f" "$DST/scripts/$f"; done
chmod +x "$DST/scripts/qs_job.sh"
rsync -a --delete --exclude '__pycache__' --exclude 'tests' --exclude '.pytest_cache' "$SRC/metaculus_bot/" "$DST/metaculus_bot/"
for job in llm1 llm1-score; do
label="com.jonathanwang.quant-sports-$job"
cat > "$LA/$label.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$DST/scripts/qs_job.sh</string><string>$job</string></array>
  <key>WorkingDirectory</key><string>$DST</string>
  <key>EnvironmentVariables</key><dict>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>StartInterval</key><integer>3600</integer>
  <key>StandardOutPath</key><string>$DST/logs/launchd-$job.out</string>
  <key>StandardErrorPath</key><string>$DST/logs/launchd-$job.err</string>
</dict></plist>
PL
launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$LA/$label.plist"
echo "installed $label"
done
echo "verify: tail $DST/logs/llm1.log ; wc -l $DST/results/llm1/log.jsonl"
