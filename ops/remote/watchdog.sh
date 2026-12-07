#!/bin/bash
# In its own window of the job's screen: when ~/fp/heartbeat is older than WATCHDOG_MIN minutes (the Air slept or lost
# the VPN, or a run ended and nobody came back), stop our servers and end the job.
limit=$(( ${WATCHDOG_MIN:-30} * 60 ))
touch ~/fp/heartbeat
echo "$(date '+%F %T') watchdog for job ${SLURM_JOB_ID:-?} on $(hostname): limit $((limit / 60)) min" >> ~/fp/logs/watchdog.log
while sleep 60; do
  age=$(( $(date +%s) - $(stat -c %Y ~/fp/heartbeat 2>/dev/null || echo 0) ))
  [ "$age" -lt "$limit" ] && continue
  echo "$(date '+%F %T') no heartbeat for $((age / 60)) min: stopping servers, scancel ${SLURM_JOB_ID:-?}" >> ~/fp/logs/watchdog.log
  bash ~/fp/ops/serve_stop.sh all >> ~/fp/logs/watchdog.log 2>&1
  [ -z "${SLURM_JOB_ID:-}" ] || scancel "$SLURM_JOB_ID"
  exit 0
done
