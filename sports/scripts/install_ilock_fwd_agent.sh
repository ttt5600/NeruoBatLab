#!/bin/bash
# Install (or refresh) the READ-ONLY ILOCK-F forward paper logger (international daily high/low; prereg notes/new_series_nowcast.md sec 7).
#   com.jonathanwang.quant-sports-ilock-fwd   launchd, minute :12 of every hour -> qs_job.sh ilock-fwd
# No orders, no keys, no .env. Public GETs: Kalshi (kx_throttle), weather.com/kalshi JSON (the settlement source).
# The frozen table is copied; the deployed log (ilock_fwd.jsonl) is never overwritten.
# Stop: launchctl bootout gui/$(id -u)/com.jonathanwang.quant-sports-ilock-fwd   (all quant-sports jobs: touch ~/.claude/quant-sports/STOP)
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
. "$SRC/scripts/atomic_deploy.sh"
DST="$HOME/.claude/quant-sports"; LA="$HOME/Library/LaunchAgents"; R=results/new_series_nowcast
"$DST/.venv/bin/python" -c "import requests, numpy, pandas" || { echo "deployed venv lacks a package" >&2; exit 1; }
mkdir -p "$DST/$R/raw" "$DST/logs" "$DST/state"
for f in qs_job.sh kx_throttle.py nsn_ilock_fwd.py nsn_ilock.py nsn_data.py nsn_fetch.py; do acp "$SRC/scripts/$f" "$DST/scripts/$f"; done
chmod +x "$DST/scripts/qs_job.sh"
acp "$SRC/$R/ilock_nowcast_table.json" "$DST/$R/"
[ -f "$DST/$R/ilock_fwd.jsonl" ] || acp "$SRC/$R/ilock_fwd.jsonl" "$DST/$R/ilock_fwd.jsonl"
label="com.jonathanwang.quant-sports-ilock-fwd"
cat > "$LA/$label.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$DST/scripts/qs_job.sh</string><string>ilock-fwd</string></array>
  <key>WorkingDirectory</key><string>$DST</string>
  <key>EnvironmentVariables</key><dict>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>StartCalendarInterval</key><dict><key>Minute</key><integer>12</integer></dict>
  <key>StandardOutPath</key><string>$DST/logs/launchd-ilock-fwd.out</string>
  <key>StandardErrorPath</key><string>$DST/logs/launchd-ilock-fwd.err</string>
</dict></plist>
PL
launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$LA/$label.plist"
echo "installed $label (minute :12 hourly)"
