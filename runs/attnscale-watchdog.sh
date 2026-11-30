#!/bin/sh
# Hard deadline for the overnight budget: SIGTERM at 05:22:00Z, SIGKILL at 05:24:00Z (2-minute grace).
DL=$(python3 -c "import calendar,time;print(calendar.timegm(time.strptime('2026-11-30T05:22:00Z','%Y-%m-%dT%H:%M:%SZ')))")
while [ $(date -u +%s) -lt $DL ]; do sleep 20; done
echo "watchdog SIGTERM at $(date -u +%FT%TZ)" >> runs/attnscale-watchdog.log
pkill -TERM -f "v6/attnscale.py"; pkill -TERM -f "v6/attnlearn3.py"
sleep 120
echo "watchdog SIGKILL check at $(date -u +%FT%TZ)" >> runs/attnscale-watchdog.log
pkill -KILL -f "v6/attnscale.py"; pkill -KILL -f "v6/attnlearn3.py"
