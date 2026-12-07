#!/usr/bin/env bash
# One-screen status for the 20-minute monitor (docs/plans/2026-12-03-replan/60_monitor.md): GPU job time left, the
# heartbeat, the M1's link to the model server, tmux sessions, and per-label progress with a STALE flag when a running
# label has written nothing for STALE_MIN minutes. Read-only. Runs on the Air.
#   bash ops/monitor_status.sh
set -uo pipefail
cd "$(dirname "$0")/.."
STALE_MIN=${STALE_MIN:-20}
echo "== $(date '+%F %T %Z')"
echo "-- GPU job"; timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=20 cs2680 'squeue -u $USER -h -o "%i %T elapsed=%M left=%L %N"' 2>&1 | head -3 || echo "cluster unreachable"
echo "-- heartbeat loop on the Air: $(pgrep -f scratchpad/heartbeat.sh >/dev/null && echo running || echo MISSING)"
echo "-- M1 -> model server: $(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=20 m1pro "curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:30000/v1/models" 2>/dev/null || echo unreachable) (401 = up)"
# label specs: host:tree:label:expected  (host air = this repo, else M1 tree under ~/fp/wt)
SPECS=${SPECS_FILE:-ops/monitor_labels.txt}
echo "-- M1 tmux"; timeout 40 ssh -o BatchMode=yes m1pro 'zsh -lc "tmux ls 2>/dev/null"' | sed 's/: 1 windows.*//' | tr '\n' ' '; echo
echo "-- labels (done/expected, minutes since last write)"
now=$(date +%s)
m1_lines=$(grep -v '^#' "$SPECS" | awk -F: '$1=="m1"{print $2":"$3}' | tr '\n' ' ')
m1_out=$(timeout 60 ssh -o BatchMode=yes m1pro "zsh -lc 'for s in $m1_lines; do t=\${s%%:*}; l=\${s#*:}; d=~/fp/wt/\$t/runs/\$l; if [ -d \$d ]; then n=\$(find \$d -mindepth 3 -name \"*.json\" | wc -l | tr -d \" \"); m=\$(find \$d -type f -exec stat -f %m {} + 2>/dev/null | sort -n | tail -1); echo \$l \$n \${m:-0}; else echo \$l 0 0; fi; done; date +%s'" 2>/dev/null)
m1_now=$(echo "$m1_out" | tail -1)
grep -v '^#' "$SPECS" | while IFS=: read -r host tree label exp; do
  [ -n "$label" ] || continue
  if [ "$host" = air ]; then
    d=runs/$label; n=0; m=0
    if [ -d "$d" ]; then n=$(find "$d" -mindepth 3 -name '*.json' | wc -l | tr -d ' '); m=$(find "$d" -type f -exec stat -f %m {} + 2>/dev/null | sort -n | tail -1); fi
    ref=$now
  else
    read -r _ n m <<<"$(echo "$m1_out" | awk -v l="$label" '$1==l')"; n=${n:-0}; m=${m:-0}; ref=${m1_now:-$now}
  fi
  age=$(( (ref - ${m:-0}) / 60 )); flag=""
  if [ "$n" -ge "$exp" ]; then flag="DONE"; elif [ "${m:-0}" = 0 ]; then flag="not started"; elif [ "$age" -ge "$STALE_MIN" ]; then flag="STALE"; else flag="running"; fi
  printf '%-4s %-34s %4s/%-4s %5s min  %s\n' "$host" "$label" "$n" "$exp" "$([ "${m:-0}" = 0 ] && echo - || echo $age)" "$flag"
done
echo "-- Air API processes: fullread $(pgrep -f 'system fullread' | wc -l | tr -d ' '), judge $(pgrep -f 'eval.score' | wc -l | tr -d ' ')"
