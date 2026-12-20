#!/usr/bin/env bash
# guard.sh CMD...: runs one guarded command at a time (others wait), and kills
# its process group if MemAvailable drops below 8 GiB. Exit status: the
# command's, or 99 if the guard killed it.
min_kib=$(( ${GUARD_MIN_GIB:-8} * 1024 * 1024 ))
exec 9>"${GUARD_LOCK:-/tmp/rustile-guard.lock}"
flock 9                     # one build or GPU job at a time, across subagents
set -m                      # background jobs get their own process group
"$@" 9>&- &
pid=$!
trap 'kill -KILL -- -"$pid" 2>/dev/null' INT TERM
while kill -0 "$pid" 2>/dev/null; do
  avail=$(awk '/^MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$avail" -lt "$min_kib" ]; then
    kill -KILL -- -"$pid"
    wait "$pid" 2>/dev/null
    echo "guard: killed, only $((avail / 1024)) MiB available" >&2
    exit 99
  fi
  sleep 0.2
done
wait "$pid"
