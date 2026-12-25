#!/bin/bash
# rain_cover forward refresh. NOT INSTALLED (no launchd). Everything the tape study needs is public and archived (Kalshi tape, AWS MRMS, AWS NBM),
# so no live logger is required: run this by hand (or once a day) and nothing is lost in between. Read-only; Kalshi GETs go through kx_throttle.
# usage: rcv_forward.sh FROM_DATE   e.g. 2026-12-26  (UTC; markets CREATED from that date). ~100-250 listing GETs + 1 GET per traded market (cap with MAXT).
set -e
FROM=${1:?from date}; TO=$(date -u +%F); S=/Users/jonathanwang/Desktop/vocalizations_lab/.claude/worktrees/quant-trader/sports/scripts
D=~/.claude/quant-sports/data/rain_cover; P=$S/../../.venv_quant/bin/python; V="nice -n 10 $D/venv_grib/bin/python -W ignore"; cd $S
for s in KXRFQRAIN KXRFQRAINHOURS; do rm -f $D/markets_$s.cursor $D/markets_$s.jsonl.gz; $P rcv_markets.py $s; done   # full relist (~55 min for both); listing is newest first
$P rcv_traded.py
$P rcv_trades.py 5 $FROM
$P rcv_mrms_dl.py $FROM $TO
$V rcv_mrms_extract.py $D/cells.parquet $D/hourly.parquet MultiSensor_QPE_01H_Pass2_00.00 20261119 $(date -u +%Y%m%d)
$P rcv_settle_check.py $D/traded_markets.parquet $D/hourly.parquet $D/settle_check.parquet
echo "cells.parquet changed: delete $D/nbm_tape and refetch: rcv_nbm.py $D/cells.parquet $D/nbm_tape <from> <to> 0,6,12,18 78 0"
echo "then: rcv_summary.py (roles), rcv_drift.py (outcome-free), rcv_eval.py (dev only). Scoring rule S on sealed days needs the user's yes."
