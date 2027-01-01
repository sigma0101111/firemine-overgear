#!/usr/bin/env bash
# alt_arm.sh <binary> <arm label> <seq> [engine args ...]
#
# One arm of the conversation-cache test: a fresh upstream server with that strata-inkling binary, alt.py with that turn order
# (ABABABAB, AAAA, ...), then the server is stopped. Writes $BENCH_OUT/results/<label>.json and
# $BENCH_OUT/logs/<label>-{cfg.json,server.log,engine.log}. Run it under the GPU lock (README.md).
#
# The engine args are added after "--max-context 262144 --parallel 1 --draft off" (for example: --conversation-cache-mib 8192).
#
# Environment (README.md, "Environment variables"); required: BENCH_OUT PROMPTS STRATA_CHECKOUT STRATA_PYTHON INKLING_TOKENIZER
#   BENCH_OUT            folder for logs/ and results/ (made if missing; keep it outside the repository)
#   PROMPTS              prompts.json made by slots/prep_prompts.py
#   STRATA_CHECKOUT, STRATA_PYTHON, INKLING_TOKENIZER   as in README.md
#   DRAFT                off (default) or dspark (adds --dspark $INKLING_DSPARK_GGUF)
#   ALTARGS              more arguments for alt.py, for example --thinking
#   INKLING_GGUF, INKLING_DSPARK_GGUF, ENGINE_CWD, MODEL_NAME, SERVER_PORT, GPU_SYSFS   defaults in lib-server.sh
set -u
H=$(dirname "$(readlink -f "$0")")
# shellcheck source=lib-server.sh
source "$H/lib-server.sh"
if [[ ${1:-} == -h || ${1:-} == --help ]]; then bench_usage "$0"; exit 0; fi
[[ $# -ge 3 ]] || { bench_usage "$0" >&2; exit 2; }
bench_need BENCH_OUT PROMPTS STRATA_CHECKOUT STRATA_PYTHON INKLING_TOKENIZER || exit 1
BIN=$(readlink -f "$1"); ARM=$2; SEQ=$3; shift 3
EXTRA=$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1:]))' "$@")
DRAFT=${DRAFT:-off}
D=$(gpu_sysfs)
mkdir -p "$BENCH_OUT/logs" "$BENCH_OUT/results"
python3 - "$BIN" "$BENCH_OUT/logs/$ARM-engine.log" "$EXTRA" "$DRAFT" "$INKLING_GGUF" "$INKLING_DSPARK_GGUF" "$ENGINE_CWD" \
    "$INKLING_TOKENIZER" "$MODEL_NAME" > "$BENCH_OUT/logs/$ARM-cfg.json" <<'PY'
import json, sys
binary, log, extra, draft, gguf, dspark, cwd, tokenizer, name = sys.argv[1:10]
extra = json.loads(extra)
ds = ["--dspark", dspark] if draft == "dspark" else []
print(json.dumps({"exe": binary, "arch": "inkling2_loop", "backend": "hip",
  "args": ["--native", gguf, *ds, "--max-context", "262144", "--parallel", "1", "--draft", draft, *extra],
  "cwd": cwd, "tokenizer": tokenizer, "model_name": name, "drafting": draft, "host": "127.0.0.1", "gpu": 0,
  "log": log}, indent=1))
PY
echo "== $ARM $(date '+%F %T') bin $(sha256sum "$BIN" | cut -c1-12) seq $SEQ extra $EXTRA"
echo "vram before $(cat "$D/mem_info_vram_used"); MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB"
PID=$(start_server "$BENCH_OUT/logs/$ARM-cfg.json" "$BENCH_OUT/logs/$ARM-server.log")
wait_ready 400 || { echo "not ready"; stop_server "$PID"; exit 1; }
# shellcheck disable=SC2086  # ALTARGS is a list of arguments on purpose
python3 "$H/alt.py" --prompts "$PROMPTS" --port "$SERVER_PORT" --model "$MODEL_NAME" --arm "$ARM" --seq "$SEQ" \
    --out "$BENCH_OUT/results/$ARM.json" ${ALTARGS:-}
echo "MemAvailable after $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB; engine rss $(ps -o rss= -p "$(pgrep -P "$PID" | head -1)" 2>/dev/null) kB"
grep -a "conversation cache" "$BENCH_OUT/logs/$ARM-server.log" "$BENCH_OUT/logs/$ARM-engine.log" 2>/dev/null | tail -20
stop_server "$PID"
echo "== done $ARM $(date '+%F %T')"
