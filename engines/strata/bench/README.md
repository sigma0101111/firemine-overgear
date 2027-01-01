# Measurement harnesses for Strata and strata-inkling

The scripts that produced the Inkling-2-Mini numbers of [docs/amd-rdna3.md](../../../docs/amd-rdna3.md) (the conversation
cache, the request slots, patches 0002 and 0003, the v0.2.23 comparison, a real Claude Code run), kept here so that a later session
can run them again on a new pin, a new patch or a new model. They measure; they change nothing in the engine. A change to a patch in
`scripts/strata-patches` is checked with them as [scripts/strata-patches/README.md](../../../scripts/strata-patches/README.md)
and [AGENTS.md](../../../AGENTS.md) say: an independent reference for numbers, old and new back to back, the baseline and the worst
runs reported.

| Tool | What it measures | Section of docs/amd-rdna3.md |
|---|---|---|
| `alt.py`, `alt_arm.sh` | two long conversations alternating on one slot, against each alone (the conversation cache) | [The conversation cache](../../../docs/amd-rdna3.md#the-conversation-cache-patch-0004-2026-11-28) |
| `probe.py` | 5 frozen prompts through a version's own server: tok/s, drafts, answers | [Upstream v0.2.23 and its DFlash 2 drafter](../../../docs/amd-rdna3.md#upstream-v0223-and-its-dflash-2-drafter-2026-11-28) |
| `kl_prompts.py`, `kl_compare.py` | KL and top-1 agreement between two `--dump-ref` logit sets | [Patch 0002](../../../docs/amd-rdna3.md#patch-0002-q8_0-dense-matrices-kept-8-bit-on-hip) (checks), [Patch 0003](../../../docs/amd-rdna3.md#patch-0003-fewer-launches-and-a-pipelined-split-kv-attention-2026-11-25) (byte-identical logits) |
| `abbench.py` | old and new binary, back to back, on the engine's own `--bench` | Patch 0002 and Patch 0003 tables, [FP8 or FP16 K/V](../../../docs/amd-rdna3.md#fp8-or-fp16-kv) |
| `ktrace/ktrace.cpp` | a kernel timeline of one decode token through roctracer | Patch 0003, "where a token goes now" |
| `slots/prep_prompts.py`, `slots/workload.py`, `slots/slots_arm.sh` | a Claude-Code-like load (main conversation, subagents, side requests) on 1, 2 or 4 request slots | [Request slots with a coding agent's load](../../../docs/amd-rdna3.md#request-slots-with-a-coding-agents-load) and the request-slot load in The conversation cache |
| `ccsub.py` | one real Claude Code task through the launcher, with or without subagents | [Subagents and concurrent requests on one card](../../../docs/amd-rdna3.md#subagents-and-concurrent-requests-on-one-card-2026-11-28) |
| `ctest_cover.py` | not a measurement: overgear's `parity` check of the `strata-q4` families, which runs the parity programs of a build that cover a change (the files it touches, the kernels the session names) and fails when a kernel of it has no test that ran | [overgear RULES.md, Code jobs](../../../overgear/docs/rules/code-jobs.md) |
| `lib-server.sh` | shell helpers (start, wait for, stop the server) of the two arm scripts; not run on its own | |

Raw results, logs, binaries and prompt files never go in this repository: they go to a folder of the session (`BENCH_OUT` below).
What stays is the numbers, in docs/amd-rdna3.md, with the commands and conditions. The tools are written for the Inkling-2-Mini
file, `strata-inkling` and upstream's `server.py`; `abbench.py` takes any binary that prints the engine's `--bench` line and `ktrace`
any HIP program (`KTRACE_MARK` names the kernel that begins a token). Not here: the harness used
for Flash-Next.

## Environment variables

No script has a path of this machine as a default. A path outside the repository comes from an option or from one of these
variables; the "example" column is what they were on this machine, for copying, never read by a script. Paths inside the repository
(the model file, the engine binary, its working directory) have defaults relative to the repository.

| Variable | Meaning | Example, or default |
|---|---|---|
| `STRATA_CHECKOUT` | upstream's checkout at the pin, with firemine's patches, as `scripts/build-strata.sh` keeps it; `terminal/serve/server.py` and `terminal/tools/strata_tokenizer.py` come from it | `~/.cache/firemine/strata` |
| `STRATA_PYTHON` | the Strata venv's python (also the one with numpy and jinja2 for `kl_compare.py` and `kl_prompts.py`) | `~/.local/share/firemine/venv-strata/bin/python` |
| `INKLING_TOKENIZER` | the model's tokenizer folder: `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, `tokenizer.hf.json`, `chat_template.jinja`. The launcher exports it (`strata-inkling --export-tokenizer <gguf> <dir>` writes the last two, no GPU) and the server writes the rest at its first start | `~/.local/state/firemine/inkling-tokenizer/inkling-2-mini-heretic-attn-ud-q4-k-xl-cabbe4` |
| `INKLING_GGUF` | the model file, chosen by explicit path | `models/Inkling-2-Mini-heretic-GGUF/Inkling-2-Mini-heretic-attn-UD-Q4_K_XL.gguf` of the repository |
| `INKLING_DSPARK_GGUF` | the DSpark drafter, for `DRAFT=dspark` | `models/Inkling-2-Mini-heretic-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf` of the repository |
| `INKLING_BIN` | the engine of `slots_arm.sh` | `build-strata/src/inkling2/strata-inkling` of the repository |
| `ENGINE_CWD` | the engine's working directory in the run configs | `build-strata/src/inkling2` of the repository |
| `MODEL_NAME` | the model name in requests and run configs; a name, not a path | `inkling-2-mini-heretic-attn-ud-q4-k-xl-cabbe4` |
| `SERVER_PORT` | the loopback port of the server the arm scripts start | `18350` |
| `GPU_SYSFS` | the card's sysfs folder for VRAM, power and clock notes | the `/sys/class/drm/card*/device` with the most VRAM (`/sys/class/drm/card1/device` here) |
| `BENCH_OUT` | the folder of `logs/` and `results/` for the arm scripts (and the folder argument of `probe.py` and `ccsub.py`); outside the repository | `~/.cache/firemine/<what>-<date>` |
| `PROMPTS` | the `prompts.json` that `slots/prep_prompts.py` wrote | `$BENCH_OUT/prompts.json` |
| `DRAFT`, `ALTARGS`, `SLOTS_ENGINE_ARGS`, `DISKS` | options of the arm scripts: see each section | |
| `AB_OLD`, `AB_NEW`, `AB_EXTRA`, `AB_OLD_ENV`, `AB_NEW_ENV` | options of `abbench.py`: see its section | |

The tokenizer folder, the checkout and the venv exist once `scripts/build-strata.sh` and the launcher have run for Inkling
([engines/README.md](../../README.md#build)). Every script answers `--help` (the shell ones also `-h`) with its own arguments.

## Conditions for every run

These are the conditions of the numbers in docs/amd-rdna3.md; a number measured otherwise is a different measurement.

- **One engine at a time.** The launcher's own engine counts: stop it first (`scripts/firemine stop`; the launcher can stay up).
  With pictures or clips in its queue this stop holds them until the queue is resumed: resume it after the runs ("Riprendi" on
  the Immagini or Video page), or tell the user.
  The exception is `ccsub.py`, which needs the launcher's engine.
- **The GPU lock.** Every GPU job runs inside `flock ~/.cache/firemine/gpu-gate/gpu.lock <command>`, one hold per arm. Put 15 to 20 s of rest between the arms of a chain, outside the hold.
- **The card idle**: VRAM used under 1.5 GB and no other program on it. What the 2026-11-28 sessions did inside the hold: wait up
  to 5 minutes for it, then give up:

  ```bash
  flock ~/.cache/firemine/gpu-gate/gpu.lock bash -c '
    for i in $(seq 1 60); do
      u=$(cat /sys/class/drm/card1/device/mem_info_vram_used)     # your GPU_SYSFS
      [ "$u" -lt 1500000000 ] && break; sleep 5
    done
    [ "$u" -lt 1500000000 ] || { echo "card not idle: $u" >&2; exit 99; }
    exec "$@"' _ COMMAND ARGUMENTS...
  ```
- **The display on the motherboard's output**, not on the RX 7900 XTX: a display on the card holds VRAM (the launcher reserves
  `display_reserve_mib` for it). On 2026-11-28 the Inkling arms were repeated with the display moved and decode and answers did not
  change, but the rule stays.
- **The disk idle and the model in the page cache.** The first start after a reboot reads 17.6 GB from the disk; do one start first
  or let the harness's warm-up run absorb it. `slots_arm.sh` prints the disk's reads and writes over 3 s before it starts; a harness
  that measures should wait when they are above 4000 sectors in 3 s (the Strata A/B's rule).
- **No CPU-heavy work at the same time**: no build, test, benchmark or second engine. Prompt reading and sampling use the host.
- **Memory.** About 56 GB of MemAvailable at the start (the conversation cache parks about 0.7 GB per conversation in host RAM).
- **The 305 W cap** stays on: it is the machine's state.
- **Comparisons**: old, new, new, old (or old, new, new, old, old, new) in one sitting, a fresh server or engine per arm, greedy
  decoding, the same prompt files. Report the baseline, the medians, the spread and the worst run; do not drop a slow run without
  a cause. Answers that must be identical are compared as bytes (the snippet under `alt.py`).

## alt.py and alt_arm.sh

**Measures** the conversation cache (patch 0004): conversation A (a 30,000-token first prompt) and B (`B1`, 25,000) each have 4
turns; every turn sends the whole conversation so far plus new material (about 300 to 500 tokens) and a question, greedy,
`max_tokens` 200 (600 with thinking), one request at a time. The arms are each conversation alone (`AAAA`, `BBBB`) and the two
alternating (`ABABABAB`). With the cache the alternating arm should answer like the alone arms and each turn's first token should
take about a second instead of a re-read of 15 to 20 s. A lowercase letter in the sequence sends that conversation's last request
again exactly; `ALTARGS=--thinking` turns thinking on.

**Inputs**: a `prompts.json` (see `slots/prep_prompts.py`), the engine binary to measure, the engine arguments after the fixed
`--max-context 262144 --parallel 1 --draft off`. Keep every binary you compare in its own file, copied before the next build
(`scripts/build-strata.sh` keeps one build of before, and `build-strata/src/inkling2/strata-inkling` is always the last one).

```bash
export BENCH_OUT=... PROMPTS=... STRATA_CHECKOUT=... STRATA_PYTHON=... INKLING_TOKENIZER=...      # README, Environment variables
LOCK=~/.cache/firemine/gpu-gate/gpu.lock
cd engines/strata/bench
flock $LOCK ./alt_arm.sh "$BENCH_OUT/bin/strata-inkling-old" old-alt ABABABAB
flock $LOCK ./alt_arm.sh "$BENCH_OUT/bin/strata-inkling-new" new-alt ABABABAB --conversation-cache-mib 8192
flock $LOCK ./alt_arm.sh "$BENCH_OUT/bin/strata-inkling-new" new-alone-A AAAA --conversation-cache-mib 8192
DRAFT=dspark flock $LOCK ./alt_arm.sh "$BENCH_OUT/bin/strata-inkling-new" ds-alt ABABABAB --conversation-cache-mib 8192   # drafter on
```

`alt_arm.sh` makes a run config, starts upstream's `server.py` on `SERVER_PORT` with it, waits for `/health`, runs `alt.py`
and stops the server. To run `alt.py` alone against a server you started yourself:
`python3 alt.py --prompts "$PROMPTS" --arm alt --seq ABABABAB --out OUT.json [--port N] [--thinking]`.

**Outputs**: `$BENCH_OUT/results/<arm>.json` (per request the whole answer, content and reasoning, the client's and the server's
numbers joined by id: prompt tokens, reused, first engine token time, prompt ms, decode tok/s; at the end the server's
`conversation_cache` card), `logs/<arm>-{cfg.json,server.log,engine.log}`, and on the terminal one line per turn and then
`reused/prompt`, first-token time and decode speed per turn, and the arm's wall time. The cache's own park and restore lines
(tokens, milliseconds, bytes) are in the engine log and grepped at the end.

**Takes** (2026-11-28, the arm's turns only): A alone 28.9 s, B alone 23.4 s, alternating 53 s with the cache and 154 s without;
thinking on 91 s, DSpark on 79 s; plus the engine's start (4 s with the file in the page cache) and its stop.

Same answers, old against new, or alone against alternating (the optional third argument keeps one conversation's records,
`A` or `B`); it works on `alt.py` and `probe.py` results:

```bash
python3 - A.json B.json [A] <<'EOF'
import json, sys
rows = lambda p: (lambda d: d.get("records") or d["answers"])(json.load(open(p)))
keep = lambda r: [x for x in r if len(sys.argv) < 4 or x.get("conv") == sys.argv[3]]
a, b = keep(rows(sys.argv[1])), keep(rows(sys.argv[2]))
for x, y in zip(a, b):
    print(x.get("conv") or x["prompt"], x.get("turn") or x["round"],
          "identical" if (x["text"], x["reasoning"]) == (y["text"], y["reasoning"]) else "DIFFERENT")
EOF
```

## probe.py

**Measures** one version's own server on five frozen prompts (Italian prose, code, an edit, a refusal, counting; greedy, thinking
off, `max_tokens` 600): a fresh server, one warm-up request, then 2 rounds of the 5 prompts. Per request: the whole answer, decode
tok/s, drafts accepted and offered, first token time. Use it for a speed comparison of two versions, with and without a drafter, and
for "the same answers" checks. The ARM argument is only a name stored in the result.

**Inputs**: `--exe` (the engine binary) and `--root` (the checkout whose `terminal/serve/server.py` goes with it; a second
checkout when the version differs), `--drafting off|dspark|dflash2`, `--engine-args` (the engine's extra arguments as one string),
and `STRATA_PYTHON`, `INKLING_TOKENIZER`, `INKLING_GGUF` or the options of the same names.

```bash
cd engines/strata/bench; LOCK=~/.cache/firemine/gpu-gate/gpu.lock
run() { flock $LOCK python3 probe.py "$@" --out-dir "$BENCH_OUT"; sleep 15; }
OLD=(--exe "$OLD_BIN" --root "$STRATA_CHECKOUT" --engine-args "--conversation-cache-mib 8192 --draft off")
NEW=(--exe "$NEW_BIN" --root "$NEW_CHECKOUT")
run old-off o1 "${OLD[@]}";            run new-df2 d1 "${NEW[@]}" --drafting dflash2
run new-off f1 "${NEW[@]}";            run new-df2 d2 "${NEW[@]}" --drafting dflash2
run new-off f2 "${NEW[@]}";            run old-off o2 "${OLD[@]}"                # old, DF2, off, DF2, off, old
```

**Outputs**: `$BENCH_OUT/results/<label>.json` (`arm`, `label`, `ready_s`, `drafting` as the server reports it, `answers`: round,
prompt, wall, text, reasoning, completion tokens, decode tok/s, drafts, first token), `logs/<label>-{cfg.json,engine.log,server.log}`,
and one terminal line per request: `label arm rN prompt tokens tok/s drafts [accepted, offered]`.

**Takes** 35 to 55 s a session with the file in the page cache (the drafter's sessions are the shortest); the six sessions of
2026-11-28, 15 s apart, took about six minutes.

## kl_prompts.py and kl_compare.py

**Measures** how far one binary's (or setting's) logits are from another's: KL(reference || test) in nats per position and top-1
agreement, over all positions and at the last position of each prompt (the distribution of the first generated token, "first-token
KL"). `kl_prompts.py` renders 27 chat prompts (Italian, code, maths, short factual) with the model's own chat template and
tokenizes them with Strata's tokenizer; `strata-inkling --dump-ref` (patch 0001) writes the logits of every position to
`PREFIX.0` ... `PREFIX.26`; `kl_compare.py` reads two sets. A dump is `int32 n, int32 V`, `n` int32 ids, then `n x V` float32
logits: about 0.8 MB a position, 27 prompts (981 positions on 2026-11-24) about 0.8 GB a set, so keep the folder where there is room for two or
three sets. Identical logits (a change claimed exact, as patch 0003) are checked with `cmp` or `sha256sum` on the dump files.

```bash
cd engines/strata/bench; BENCH=$PWD; LOCK=~/.cache/firemine/gpu-gate/gpu.lock
$STRATA_PYTHON kl_prompts.py "$BENCH_OUT/kl"          # CPU only: kl/pNN.ids and kl/pNN.txt, 27 prompts
for f in "$BENCH_OUT"/kl/p*.ids; do cat "$f"; echo; done > "$BENCH_OUT/kl/all.ids"            # one prompt per line
cd ../../../build-strata/src/inkling2        # the engine's working directory, as the launcher runs it
flock $LOCK ./strata-inkling-ref --native "$INKLING_GGUF" --gpu 0 --dump-ref "$BENCH_OUT/kl/ref" --prompt-ids @"$BENCH_OUT/kl/all.ids"
flock $LOCK ./strata-inkling-test --native "$INKLING_GGUF" --gpu 0 --dump-ref "$BENCH_OUT/kl/test" --prompt-ids @"$BENCH_OUT/kl/all.ids"
$STRATA_PYTHON "$BENCH/kl_compare.py" "$BENCH_OUT/kl/ref" "$BENCH_OUT/kl/test" 27
```

(`strata-inkling-ref` and `-test` are the two binaries. `--kv fp16|fp8` and the engine's `INK_DUMP_CHUNK=N`, the rows of a
prefill chunk, change how the dump is computed; use the same ones on both sides unless the chunk size is what is compared.)

**Outputs**: `kl_compare.py` prints one row per prompt (positions, mean and max KL, last-position KL, top-1 agreement), then
`ALL POSITIONS (n): mean, median, p99, max KL; top-1 agreement; positions above 0.002` and
`FIRST-TOKEN (last position of each of 27 prompts): mean, median, max; top-1 agreement`. The engine's own floors, for reading the
numbers, are in the Patch 0002 section (BF16 in one batch against BF16 in one-token steps: mean KL 0.0156).

**Takes**: `kl_prompts.py` seconds; a dump is one engine start and the 981 positions (not timed separately); `kl_compare.py` seconds
with numpy. Only the dump needs the GPU and its conditions. Flash-Next's first-token KL (`STRATA_DUMP_FIRST_LOGITS`, series K of
the 0.2.21 comparison) used another harness that is not here.

## abbench.py

**Measures** two binaries back to back on the engine's own `--bench`: decode tok/s and prefill tok/s. One warm-up run of the new
binary, then old, new, new, old, old, new, 5 s apart; each run loads the model.

| KIND | run |
|---|---|
| `decode` | prompt 512, 2048 generated |
| `prefill4096`, `prefill8192`, `prefill32768` | that prompt, 32 generated |
| `deepNNNN` (for example `deep16384`) | a prompt of NNNN tokens, 256 generated: decode after a long prompt |

```bash
cd engines/strata/bench; LOCK=~/.cache/firemine/gpu-gate/gpu.lock
AB_EXTRA="--draft off --max-context 262144 --kv fp8" flock $LOCK python3 abbench.py decode "$BENCH_OUT/decode_fp8.json" \
    --old "$BENCH_OUT/bin/strata-inkling-old" --new "$BENCH_OUT/bin/strata-inkling-new"
```

`--new` defaults to the repository's build, `--model-file` to `INKLING_GGUF`; `AB_EXTRA` adds engine arguments to both sides
(`--draft off` is the setting of the decode figures, `--max-context 262144 --kv fp8` the launcher's); `AB_OLD_ENV` and `AB_NEW_ENV`
set `VAR=value` pairs for one side only (for example `STRATA_INK_Q8_0_DENSE=0`).

**Outputs**: one line per run on the terminal, then per binary and measure the median, minimum, maximum, spread and worst run; every
run in the JSON file. It stops with the engine's last 2000 characters when a run prints no bench line.

**Takes** (with the file in the page cache, 2026-11-25): `decode` about 3.5 minutes, `prefill4096` and `prefill8192` 1 to 1.5, `deep16384`
2, `prefill32768` 3.

## ktrace/ktrace.cpp

**Measures** where a decode token goes: a library that an `LD_PRELOAD` puts in front of any HIP program. Through roctracer it
records every kernel dispatch (also those a hipGraph launches) and at exit prints, for the last `KTRACE_TOKENS` tokens (a token
is the span from one `k_embed_lookup` to the next), per kernel: calls per token, mean microseconds per call and milliseconds per token,
then the kernels per token, the kernel-busy time, the token period and the idle between kernels. `KTRACE_DUMP=1` also prints the
kernels of the last token in order (`[ktrace-seq] index start_us dur_us idle_us name`); `KTRACE_MARK` names another start-of-token kernel.

```bash
# build, once per ROCm version (hipcc finds roctracer's header and library):
hipcc -O2 -std=c++17 -fPIC -shared -o "$BENCH_OUT/libktrace.so" engines/strata/bench/ktrace/ktrace.cpp -lroctracer64
# run: the table goes to stderr, the program's stdout is untouched
cd build-strata/src/inkling2
flock ~/.cache/firemine/gpu-gate/gpu.lock env LD_PRELOAD="$BENCH_OUT/libktrace.so" KTRACE_TOKENS=64 \
    ./strata-inkling --bench --native "$INKLING_GGUF" --gpu 0 --prompt-len 512 --gen 256 --kv fp8 2> "$BENCH_OUT/ktrace.err"
```

**Outputs**: `[ktrace] 64 tokens: 790.0 kernels/token, kernel busy 9.837 ms/token, token period 12.556 ms (idle between kernels
2.719 ms = 3.4 us per kernel)` and a table sorted by milliseconds per token (an intermediate build of 2026-11-25; the Patch 0003
section has the final one's). Speeds printed by the
bench with the tracer on are not decode speeds: use `abbench.py` for those. **Takes** one bench run (seconds to a minute); the
build 3 s. The `-lroctracer64` line was compiled with hipcc 7.2 (ROCm 7.2.4) on 2026-11-28.

## slots/prep_prompts.py, slots/workload.py and slots/slots_arm.sh

**Measures** how one engine serves a coding agent's load on 1, 2 or 4 request slots (`--parallel N`), with thinking off, greedy,
streaming. One arm is a fresh server and 2 cycles of: a main turn A (30K-token prefix), then at once subagents B and C (25K and
20K prefixes, 3 turns each, about 300 new tokens a turn) with two side requests of about 500 tokens at 5 s and 20 s, then A back
with about 500 new tokens; cycle 2 uses fresh subagents B2 and C2: 20 requests an arm. Every request is joined, by prompt and output
token counts and nearest start time, with the server's own record (`/metrics?requests=all`: tokens read, reused, first engine
token time, decode tok/s). The result also has a sample of the slots once a second and the server's final slot state.

1. `prep_prompts.py` makes the texts. They are real source text of the checkout (engine, terminal, docs, tools, app), shuffled with a
   fixed seed, dealt to disjoint groups and cut to exact token counts with the model's tokenizer, so no two conversations share a
   prefix. They depend on the checkout, so make the file once and use it for every arm of a comparison (and for `alt.py`). The file is
   about 1.2 MB; keep it in `BENCH_OUT`, not in the repository.

   ```bash
   $STRATA_PYTHON engines/strata/bench/slots/prep_prompts.py --out "$PROMPTS" --source "$STRATA_CHECKOUT" --tokenizer "$INKLING_TOKENIZER"
   ```
2. `slots_arm.sh` runs one arm: run config, server start, readiness, a warm-up request, `workload.py`, notes, server stop.

   ```bash
   cd engines/strata/bench/slots; LOCK=~/.cache/firemine/gpu-gate/gpu.lock
   flock $LOCK ./slots_arm.sh 1 p1-a                                                        # 1 slot, no conversation cache
   SLOTS_ENGINE_ARGS="--conversation-cache-mib 8192" flock $LOCK ./slots_arm.sh 4 pc4-a    # 4 slots with it
   ```

   The arms of 2026-11-25 were 1, 2, 4, 4, 2, 1 slots; those of 2026-11-28 `p1`, `pc1`, `pc4`, `pc2`, `pc4`, `pc1`, `p1` (`pcN`
   with the cache); 20 s between arms. `INKLING_BIN` names the binary, `DISKS` the block devices to watch (default `sda nvme0n1`).
   To run the load against a server you started: `python3 workload.py --prompts "$PROMPTS" --arm NAME --out OUT.json [--cycles 2]
   [--url http://127.0.0.1:18350] [--sample-slots 1.0]`.

**Outputs** (under `$BENCH_OUT`): `results/<arm>.json` (every request with the client's times and the server's numbers, slot samples,
cycle marks), `results/<arm>-metrics-final.json`, and `logs/<arm>-{cfg.json,server.log,engine.log,notes.txt,workload.log}`.
The notes hold what the machine looked like: other engines, GPU busy and VRAM before, disk reads and writes before, MemAvailable,
the engine's K/V and arena lines, the card's busy, power, temperature and clock after warm-up and after the load.

**Takes**: the load itself 114 s with 1 slot and the cache, 255 to 258 s with 1 slot and no cache, 231 to 361 s with 2 or 4 slots, plus
the engine start (4 s with the file in the page cache), 3 s of disk check and the server's stop (a few seconds). `prep_prompts.py` takes
seconds.

**Conditions**: the common ones; arms of a comparison in the interleaved order above, the display off the card, about 55 GB of
RAM free, the same `PROMPTS` file. Read the results by kind (A back, a subagent's later turns, a new subagent's first turn, side
requests, subagent decode) and report medians with the worst in brackets, as the two tables in docs/amd-rdna3.md do.

## ccsub.py

**Measures** a real Claude Code (2.1.300 on 2026-11-28) on the launcher's Inkling, doing one task twice over two ways: `nosub`
as the launcher runs it (`--disallowedTools=Agent,Workflow`) and `sub`, where the prompt asks for two subagents. The task:
two questions about a copy of firemine's own `firemine/` package ("where does the launcher decide which engine runs a registered
model, where are engine processes started and stopped"), answered as a list of `file:line` references. The environment and the
light-session flags come from `firemine/opencode.py` of this repository, so a change there is measured the way users get it.

**Inputs**: the launcher running and Inkling started (`scripts/firemine serve`, then `scripts/firemine start <model id> --wait`; the
launcher's address is `--proxy-url`, default `http://127.0.0.1:8080`, and the engine's own server, `--engine-url`, default
`http://127.0.0.1:18150`, whose `/metrics` lists the requests), `claude` on `PATH`, and a small git repository with a copy of the
package, which each run copies afresh:

```bash
mkdir -p "$BENCH_OUT/sub-src" && git archive HEAD firemine | tar -x -C "$BENCH_OUT/sub-src"            # from the repository root
git -C "$BENCH_OUT/sub-src" init -q && git -C "$BENCH_OUT/sub-src" add -A && git -C "$BENCH_OUT/sub-src" -c user.name=bench -c user.email=bench@localhost commit -qm init
cd engines/strata/bench; LOCK=~/.cache/firemine/gpu-gate/gpu.lock
flock $LOCK python3 ccsub.py nosub n1 "$BENCH_OUT/cc" --src "$BENCH_OUT/sub-src"
flock $LOCK python3 ccsub.py sub s1 "$BENCH_OUT/cc" --src "$BENCH_OUT/sub-src"
```

**Outputs**: `$BENCH_OUT/cc/<label>.json` (`arm`, `wall_s`, `exit`, `tools` called in order, `num_turns`, the final `result`, and per
engine request of the run: prompt tokens, reused, first engine token time, output tokens, duration) and `$BENCH_OUT/cc/run-<label>`
(the run's working copy; a label is used once per folder). The terminal shows `label arm wall S s, N requests, P prompt tokens read,
tools {...}` and the first 600 characters of the answer. 2026-11-28: `nosub` 154.0 s, 15 requests, 83,775 prompt tokens read;
`sub` 1,121.9 s, 90 requests, 238,165 read.

**Takes** about 3 minutes `nosub` and about 19 `sub` (the run's timeout is 40 minutes). **Conditions**: the common ones, but with the launcher's
engine loaded and nothing else asking it (no other program at its `/v1`, no other Claude Code, no benchmark: every new engine request during the run
counts as its own). Claude Code's turns differ from run to run, so one run an arm is an example, not a distribution; the model's
answer must also be read for correctness, not only timed.
