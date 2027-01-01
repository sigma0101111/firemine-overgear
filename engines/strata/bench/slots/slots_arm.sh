#!/usr/bin/env bash
# slots_arm.sh <parallel> <arm label> [cycles]
#
# One arm of the request-slot test: a fresh upstream server with --parallel N on strata-inkling, a warm-up request, workload.py
# (the Claude-Code-like load, 2 cycles unless told otherwise), notes on the machine's state, and the server stopped. Run it under
# the GPU lock, the card idle and the display on the motherboard (README.md, "Conditions for every run"). The load itself took 114 s
# with 1 slot and the conversation cache, 255 to 258 s with 1 slot and no cache, and 231 to 361 s with 2 or 4 slots (docs/amd-rdna3.md),
# plus the engine's start (4 s with the file in the page cache) and 20 s of rest advised between arms.
#
# Writes under $BENCH_OUT: logs/<label>-{cfg.json,server.log,engine.log,notes.txt,workload.log},
# results/<label>.json and results/<label>-metrics-final.json (the server's own record of every request).
#
# Environment (README.md, "Environment variables"); required: BENCH_OUT PROMPTS STRATA_CHECKOUT STRATA_PYTHON INKLING_TOKENIZER
#   BENCH_OUT            folder for logs/ and results/ (made if missing; keep it outside the repository)
#   PROMPTS              prompts.json made by prep_prompts.py
#   STRATA_CHECKOUT, STRATA_PYTHON, INKLING_TOKENIZER   as in README.md
#   INKLING_BIN          the strata-inkling binary (default: the repository's build-strata/src/inkling2/strata-inkling)
#   SLOTS_ENGINE_ARGS    more engine arguments after "--max-context 262144 --parallel N --draft off", for example
#                        "--conversation-cache-mib 8192" (the pc arms of 2026-11-28; without it, the p arms of 2026-11-25)
#   DISKS                the block devices whose reads and writes are counted before the start (default "sda nvme0n1")
#   INKLING_GGUF, ENGINE_CWD, MODEL_NAME, SERVER_PORT, GPU_SYSFS   defaults in ../lib-server.sh
set -u
H=$(dirname "$(readlink -f "$0")")
# shellcheck source=../lib-server.sh
source "$H/../lib-server.sh"
if [[ ${1:-} == -h || ${1:-} == --help ]]; then bench_usage "$0"; exit 0; fi
[[ $# -ge 2 ]] || { bench_usage "$0" >&2; exit 2; }
bench_need BENCH_OUT PROMPTS STRATA_CHECKOUT STRATA_PYTHON INKLING_TOKENIZER || exit 1
N=$1; ARM=$2; CYC=${3:-2}
D=$(gpu_sysfs)
mkdir -p "$BENCH_OUT/logs" "$BENCH_OUT/results"
NOTES=$BENCH_OUT/logs/$ARM-notes.txt
: > "$NOTES"
note() { echo "$*" | tee -a "$NOTES"; }
python3 - "$N" "$INKLING_BIN" "$BENCH_OUT/logs/$ARM-engine.log" "${SLOTS_ENGINE_ARGS:-}" "$INKLING_GGUF" "$ENGINE_CWD" \
    "$INKLING_TOKENIZER" "$MODEL_NAME" > "$BENCH_OUT/logs/$ARM-cfg.json" <<'PY'
import json, shlex, sys
n, binary, log, extra, gguf, cwd, tokenizer, name = sys.argv[1:9]
print(json.dumps({"exe": binary, "arch": "inkling2_loop", "backend": "hip",
  "args": ["--native", gguf, "--max-context", "262144", "--parallel", n, "--draft", "off", *shlex.split(extra)],
  "cwd": cwd, "tokenizer": tokenizer, "model_name": name, "drafting": "off", "host": "127.0.0.1", "gpu": 0,
  "log": log}, indent=1))
PY
rm -f "$BENCH_OUT/logs/$ARM-engine.log"
note "== arm $ARM parallel $N cycles $CYC  $(date '+%F %T')"
note "no other engine: $(ps -eo pid,cmd | grep -E 'strata-inkling|server.py|llama-server' | grep -v grep | wc -l) processes; GPU busy $(cat "$D/gpu_busy_percent") %; vram before $(cat "$D/mem_info_vram_used")"
# disk idle: sectors read/written on the disks over 3 s
disk_sectors() { awk -v disks="${DISKS:-sda nvme0n1}" 'BEGIN{n=split(disks,a," ");for(i=1;i<=n;i++)d[a[i]]=1} ($3 in d){r+=$6;w+=$10}END{print r, w}' /proc/diskstats; }
a=$(disk_sectors); sleep 3
b=$(disk_sectors)
note "disk io over 3 s before start (KB read, KB written): $(( ($(echo $b|cut -d' ' -f1)-$(echo $a|cut -d' ' -f1))/2 )) $(( ($(echo $b|cut -d' ' -f2)-$(echo $a|cut -d' ' -f2))/2 ))"
note "MemAvailable before start: $(awk '/MemAvailable/{print $2/1024 " MiB"}' /proc/meminfo)"
START=$(date +%s)
PID=$(start_server "$BENCH_OUT/logs/$ARM-cfg.json" "$BENCH_OUT/logs/$ARM-server.log")
echo "$PID" > "$BENCH_OUT/logs/$ARM.pid"
note "server pid $PID"
wait_ready 300 | tee -a "$NOTES"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { stop_server "$PID"; exit 1; }
note "load+ready wall: $(( $(date +%s) - START )) s"
note "VRAM after load: $(cat "$D/mem_info_vram_used") bytes ($(( $(cat "$D/mem_info_vram_used") / 1048576 )) MiB); total $(( $(cat "$D/mem_info_vram_total") / 1048576 )) MiB"
note "MemAvailable after load: $(awk '/MemAvailable/{print $2/1024 " MiB"}' /proc/meminfo)"
note "engine K/V lines:"; grep -E "KV|post-load|VRAM tight|spilled|Capped|arena" "$BENCH_OUT/logs/$ARM-engine.log" | tee -a "$NOTES"
# warm-up: a short request, not counted
python3 - "$SERVER_PORT" <<'PY'
import json, http.client, sys
b = {"model": "x", "messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 16, "temperature": 0,
     "chat_template_kwargs": {"enable_thinking": False}}
c = http.client.HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=300)
c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"}); print("warm-up:", json.loads(c.getresponse().read())["choices"][0]["message"]["content"])
PY
note "GPU after warm-up: busy $(cat "$D/gpu_busy_percent") %, power $(( $(cat "$D"/hwmon/hwmon*/power1_average) / 1000000 )) W, temp $(( $(cat "$D"/hwmon/hwmon*/temp1_input) / 1000 )) C, sclk $(grep '\*' "$D/pp_dpm_sclk" | tr -d ' ')"
python3 "$H/workload.py" --prompts "$PROMPTS" --url "http://127.0.0.1:$SERVER_PORT" --model "$MODEL_NAME" --arm "$ARM" \
    --out "$BENCH_OUT/results/$ARM.json" --cycles "$CYC" 2>&1 | tee "$BENCH_OUT/logs/$ARM-workload.log" | tail -40
note "VRAM after workload: $(cat "$D/mem_info_vram_used") bytes ($(( $(cat "$D/mem_info_vram_used") / 1048576 )) MiB)"
note "MemAvailable after workload: $(awk '/MemAvailable/{print $2/1024 " MiB"}' /proc/meminfo)"
note "GPU after workload: busy $(cat "$D/gpu_busy_percent") %, power $(( $(cat "$D"/hwmon/hwmon*/power1_average) / 1000000 )) W, temp $(( $(cat "$D"/hwmon/hwmon*/temp1_input) / 1000 )) C"
note "engine K/V lines after workload:"; grep -E "KV|post-load|VRAM tight|spilled|Capped" "$BENCH_OUT/logs/$ARM-engine.log" | tee -a "$NOTES"
curl -s "http://127.0.0.1:$SERVER_PORT/metrics?requests=all" > "$BENCH_OUT/results/$ARM-metrics-final.json"
stop_server "$PID" | tee -a "$NOTES"
note "== done $(date '+%F %T')"
