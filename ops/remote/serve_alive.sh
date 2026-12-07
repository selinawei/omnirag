#!/bin/bash
# In the GPU job: exit 0 while the server process started for PORT is alive.
f=~/fp/logs/server-${1:-30000}.pid
[ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null
