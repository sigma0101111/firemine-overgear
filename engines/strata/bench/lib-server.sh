#!/usr/bin/env bash
# lib-server.sh: shell helpers that alt_arm.sh and slots/slots_arm.sh source (it is not run on its own). It starts, waits for
# and stops upstream's server.py on a loopback port, the way the launcher's strata-inkling engine does, and reads the card's
# sysfs files. Nothing here touches the GPU.
#
# Environment (README.md, "Environment variables"):
#   STRATA_CHECKOUT   upstream's checkout at the pin, as scripts/build-strata.sh keeps it (it holds terminal/serve/server.py)
#   STRATA_PYTHON     the Strata venv's python
#   SERVER_PORT       the loopback port of the server (default 18350)
#   GPU_SYSFS         the card's sysfs folder (default: the /sys/class/drm/card*/device with the largest mem_info_vram_total)
#   INKLING_GGUF, INKLING_DSPARK_GGUF, ENGINE_CWD, MODEL_NAME: defaults below, inside the repository or plain names

BENCH_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
INKLING_GGUF=${INKLING_GGUF:-$BENCH_REPO/models/Inkling-2-Mini-heretic-GGUF/Inkling-2-Mini-heretic-attn-UD-Q4_K_XL.gguf}
INKLING_DSPARK_GGUF=${INKLING_DSPARK_GGUF:-$BENCH_REPO/models/Inkling-2-Mini-heretic-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf}
INKLING_BIN=${INKLING_BIN:-$BENCH_REPO/build-strata/src/inkling2/strata-inkling}
ENGINE_CWD=${ENGINE_CWD:-$BENCH_REPO/build-strata/src/inkling2}
MODEL_NAME=${MODEL_NAME:-inkling-2-mini-heretic-attn-ud-q4-k-xl-cabbe4}
SERVER_PORT=${SERVER_PORT:-18350}

# bench_usage FILE: prints the first comment block of FILE (after the shebang) without the leading "# "
bench_usage() {
    sed -n '2,/^\([^#]\|$\)/{/^#/s/^# \{0,1\}//p}' "$1"
}

# bench_need VAR ...: fails, naming the first one, when an environment variable is empty or unset
bench_need() {
    local v
    for v in "$@"; do
        [[ -n "${!v:-}" ]] || { echo "error: set $v (engines/strata/bench/README.md, \"Environment variables\")" >&2; return 1; }
    done
}

# gpu_sysfs: prints the card's sysfs folder: $GPU_SYSFS, else the card with the largest VRAM (the integrated GPU has the least)
gpu_sysfs() {
    if [[ -n "${GPU_SYSFS:-}" ]]; then echo "$GPU_SYSFS"; return; fi
    local best="" size=0 d s
    for d in /sys/class/drm/card[0-9]*/device; do
        [[ -r $d/mem_info_vram_total ]] || continue
        s=$(<"$d/mem_info_vram_total")
        if (( s > size )); then size=$s; best=$d; fi
    done
    echo "$best"
}

# start_server CONFIG LOG [VAR=value ...]: starts upstream's server.py with that run config on $SERVER_PORT (the log is
# overwritten, the extra variables are set for the server and its engine) and prints its pid
start_server() {
    local cfg log
    cfg=$(readlink -f "$1"); log=$(readlink -f "$2"); shift 2
    (cd "$STRATA_CHECKOUT/terminal/serve" && exec env "$@" setsid nohup "$STRATA_PYTHON" \
        "$STRATA_CHECKOUT/terminal/serve/server.py" --engine strata --config "$cfg" --port "$SERVER_PORT" \
        --host 127.0.0.1 --no-api-key --offline > "$log" 2>&1 < /dev/null) &
    echo $!
}

# wait_ready [seconds]: waits until GET /health on $SERVER_PORT says loaded true (default 120 s); returns 1 when it never does
wait_ready() {
    local i h
    for i in $(seq 1 "${1:-120}"); do
        h=$(curl -s -m 2 "http://127.0.0.1:$SERVER_PORT/health")
        case "$h" in *'"loaded": true'*|*'"loaded":true'*) echo "ready after ${i}s"; return 0;; esac
        sleep 1
    done
    echo "NOT READY"; return 1
}

# stop_server PID: SIGINT to the server pid (as Ctrl+C does), waits up to 20 s, then SIGTERM; waits for its engine child to go too
stop_server() {
    local pid=$1 kids k i
    kids=$(pgrep -P "$pid" | tr '\n' ' ')
    kill -INT "$pid" 2>/dev/null
    for i in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && { echo "server still up after 20 s: SIGTERM"; kill -TERM "$pid"; sleep 5; }
    for k in $kids; do kill -0 "$k" 2>/dev/null && { echo "engine $k still up"; sleep 5; kill -0 "$k" 2>/dev/null && kill -TERM "$k"; }; done
    sleep 2
    echo "stopped (server $pid, children: $kids)"; cat "$(gpu_sysfs)/mem_info_vram_used"
}
