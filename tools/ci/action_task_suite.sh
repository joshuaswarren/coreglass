#!/usr/bin/env bash
# G26: run the twenty fixed screen tasks offline, on four CPUs and 8 GiB.
#
#   tools/ci/action_task_suite.sh RECEIPT.json
#
# The caller starts this inside a network namespace of its own (`unshare --net`); this
# script adds the two limits the receipt has to be measured under: four CPUs and an 8 GiB
# cgroup v2 scope. It fails when either cannot be had: a run that is not capped is not the
# run the gate is about.
set -euo pipefail

out="${1:?usage: action_task_suite.sh RECEIPT.json}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python="${PYTHON:-python3}"
browser="${BROWSER:-google-chrome}"
limits=(--scope -p MemoryMax=8G -p MemorySwapMax=0)

# Pin four of the CPUs this machine actually offers; a runner may not number them from zero.
cpus="$("$python" -c 'import os; print(",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:4]))')"
have="$("$python" -c 'import os; print(len(os.sched_getaffinity(0)))')"
if [ "$have" -lt 4 ]; then
    echo "action-task-suite: needs 4 CPUs, this machine offers $have" >&2
    exit 2
fi

systemd-run --user "${limits[@]}" true   # fail here, not after twenty tasks
exec systemd-run --user "${limits[@]}" taskset -c "$cpus" "$python" \
    "$here/../action_task_suite.py" --browser "$browser" --browser-arg=--no-sandbox -o "$out"
