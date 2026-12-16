#!/usr/bin/env bash
# Usage: stack_watchdog.sh SECONDS...
# Run in the background of a step. At each offset (seconds since start) print the
# process list and a py-spy stack of every Python process, so a hang that prints
# nothing still shows where it is blocked. Exits when the launching shell exits.
parent=$PPID
start=$SECONDS
for at in "$@"; do
    while ((SECONDS - start < at)); do
        kill -0 "${parent}" 2>/dev/null || exit 0
        sleep 10
    done
    echo "--- stack watchdog: t=${at}s ---"
    ps -eo pid,ppid,etimes,stat,pcpu,rss,comm,args --sort=start_time | cut -c1-240 | tail -60
    for pid in $(pgrep python); do
        echo "=== pid ${pid}: $(tr '\0' ' ' <"/proc/${pid}/cmdline" | cut -c1-200)"
        py-spy dump --pid "${pid}" 2>&1 | head -80
    done
    echo "--- end stack watchdog t=${at}s ---"
done
