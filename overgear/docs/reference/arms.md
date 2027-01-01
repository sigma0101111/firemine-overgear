# The arms

## Arm files

An arm is one start of one engine. `confirm` and `series new` read two from JSON files, `profile` the one it profiles, `screen` its base, `numerics`
its base and its arms. An arm is an object with these fields; a field that is not listed is refused.

- `name`: required: the arm's name, one directory name (letters, digits, `.`, `_`, `-`, not starting with a dot).
- `model_id`: required: the registry id (`intake.json`, `model.id`).
- `engine`: required: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`, `strata`, `strata-q4`,
  `strata-inkling` or `strata-nemochonk`.
- `options`: the launcher's start options for the engine (`max_context`, `drafter`, `spec`, ...; [multi-engine.md](../../../docs/multi-engine.md)). An
  arm of `strata-nemochonk` starts with `expert_profile: off` when it names none (`overgear.arms.ISOLATION_OPTIONS`): the profile is a file that the
  next start reads, and an arm must not depend on the runs before it. `max_context` must be the campaign's. `kv` is refused
  (`option kv is refused: the K/V type is config_patch <section>.kv_type, which the matrix sizes`), and so is `gpu` of a Strata engine.
- `extra_argv`: words added at the end of the command line. llama.cpp only: for Strata that process is the Python server, not the engine.
- `env`: environment variables added to the process that the arm starts; `null` removes one.
- `workloads`: required in `SERIES.json`; absent in the files given to `confirm`, which take them from `--workloads`.
- `sampled`: true: send no temperature (the model card's own sampling). Default false: temperature 0.
- `draft_route`: for an engine run with `--draft auto`: workload to drafter (`mtp` or `dflash2`).
- `config_patch`: `null` (default), or an object laid over the launcher's configuration for this arm only (below).
- `variant`: `null` (default: the pinned engine), or the id of a variant, an engine built from a tree. It must be of the engine's family and flavour,
  unchanged since it was built, and, when a code job made it (`c<N>`), of a job that has `passed`; else the arm is refused before the engine starts:
  `variant <id> is a <family>/<flavour> build, not one for <engine>`, `variant <id> changed since it was built`,
  `variant <id> is the build of code job <id>, which is <state>, not passed`.

The simplest one, the old arm of a confirm:

```json
{"name": "base", "model_id": "gemma-4-e4b-it-q8-0-a1b2c3", "engine": "llama-vulkan", "options": {"max_context": 131072}}
```

### config_patch

It changes what `options` cannot. The keys are those of the launcher's configuration, in the arm's own engine section only (`PATCHABLE` of
`firemine/config.py`):

- `llama.<engine>`: `kv_type`, `extra_args` (flags of llama-server), `env`
- `strata_q4`: `kv_type`, `kv_resident_cells`, `spec`, `dflash2_spec`, `extra_args` (the engine's own arguments), `env`
- `strata_inkling`: `drafter`, `parallel`, `conversation_cache_mib`, `extra_args`, `env`
- `strata`: `kv_type`, `pcie_frac`, `drafter`, `vision`, `vision_max_tokens`, `extra_args`, `env`
- `strata_nemochonk`: `kv_type`, `cpu_threads`, `sampling` (what a request that names no temperature gets), `extra_args`, `env`; the depth of the
  drafts is the option `spec`

Any other key is refused before anything starts (`arm '<name>': config_patch key '<path>' is refused: <why>`). An object goes into the configured one
key by key; a list is added after the configured list; `null` removes a key; any other value replaces.

**The K/V type has this one route, for every engine**: the matrix sizes the cache from it, and an arm that does not fit the context is refused when it
is planned. A model whose heads are not whole blocks of 32 values can have `f16` only, and an arm that asks for another type is refused.

```json
{"name": "kvq8", "model_id": "<id>", "engine": "llama-vulkan", "options": {"max_context": 131072},
 "config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}}
```

**A flag or a variable of a Strata engine.** The flags come last on the engine's arguments, and the engine takes the last of a repeated one. A
variable that the adapter sets itself goes here too, because the server applies the run config's `env` over the arm's `env`; one that the server reads
itself (`STRATA_INKLING_SHARED_PREFIX`) goes in the arm's `env`.

```json
{"name": "mmap", "model_id": "<id>", "engine": "strata-q4", "options": {"max_context": 131072},
 "config_patch": {"strata_q4": {"extra_args": ["--ple-io", "mmap"], "env": {"STRATA_DECODE_TIMING": "1"}}}}
```

### What an arm may not add

What the arm adds in `extra_argv`, `env` and the patch is checked before anything starts (`overgear.arms.check_additions`):
`arm '<name>': <word> is refused: <why>`. The flags that the adapter itself gives are not looked at. The tables are in the code, and a word is matched
as the engine reads it (llama.cpp takes `--ctx_size` for `--ctx-size`):

- **llama.cpp** (`overgear.arms.REFUSED_LLAMA_FLAGS`): what changes the model, its prompt, the chat template, the context, the slots, the samplers,
  the device, where tensors go (`-ot`: use the option `cpu_moe_layers`), the prompt cache or the target's K/V type; and every flag that a start option
  gives (`overgear.arms.OPTION_FLAGS`: `-ub`, `-ngl`, `--n-cpu-moe`, `-t`, `--spec-draft-n-max`, `--moe-cache-mib` ...: say it in `options`). A draft
  K/V flag (`overgear.arms.DRAFT_KV_FLAGS`) is allowed only when the arm's target K/V type is `f16`.
- **llama.cpp, its `config.ini` files**: llama.cpp reads `/etc/llama.cpp/config.ini` and `~/.config/llama.cpp/config.ini` before its command line. An
  arm whose launch would find one is refused: `llama.cpp would read <file> before the command line`.
- **Strata engine flags** (`overgear.arms.REFUSED_STRATA_FLAGS`): the context, the model, the pack, the positional encoding, a drafter file, the
  device, the K/V type, the slots. The context is also read back from the run config.
- **Strata, the server**: any `extra_argv` (`extra_argv reaches the Strata server, not the engine: put engine flags in config_patch ...`), and an
  `env` key that the adapter sets.
- **strata-nemochonk**: `STRATA_NC_PIN_COLD` and `STRATA_NC_COLD_STAGE_MIB` (they page-lock tens of GiB), and `STRATA_PCIE_COLD_PREFILL` set to
  anything but `"0"`.
- **Every engine** (`overgear.arms.REFUSED_ENV`): every variable that selects a device or a driver, every `LLAMA_ARG_*`, and those that move
  `config.ini` (`XDG_CONFIG_HOME`, `HOME`).
- **The device, by result**: the VRAM in use of the card `0x744c` must have risen by at least 1 GiB when the engine is ready
  (`overgear.arms.MODEL_ON_CARD_MIN_BYTES`), else the arm fails with `the model did not load on the campaign's card (0x744c): ...`.

Not guarded: a flag that is in no table, such as one that a newer engine adds.

## arm.json

One per arm, written when the arm ends, whether it worked or not. A key that is `null` was not measured: it never means zero.

**What ran.**

- `name`, `engine`, `model_id`, `sampled`, `variant`; `options`: the options that the engine was started with; `config_patch`: as it was given.
- `argv`: the command line of the process; `env_set`: the variables that the launch set, `null` meaning removed; `started`: ISO time; `pgid`: the
  engine's process group.
- `binary_sha256`: the identity of the engine: for llama.cpp over every file in the directory of `llama-server`, its libraries included; for Strata of
  the one executable. `server_sha256`: for Strata, over the Python files of its server. Two arms that differ in either are two engines.
- `build_stamp`: for the pinned engine, the stamp of its build (`{"pin", "patches", "script", "tools", "since"}`,
  [The build stamp](../../../docs/multi-engine.md#the-build-stamp)); `null` for a variant. An arm of a pinned engine whose stamp is missing or not
  true is refused.
- `model_disk`: the model of the disk that holds the weights, as the kernel names it; `null` when they are on no single disk (a RAID, the network).
- `engine_argv`: the command line that the engine itself got, for Strata as its server wrote it to the log. When it does not say what the launch said,
  the arm fails: `the engine did not start as the launch said: ...`. `engine_env`: the variables of the engine's own process that engines and their
  runtimes read (`overgear.arms.ENGINE_ENV_PREFIXES`).
- `engine_context`: `{"asked", "served", "source"}`: the context that the arm asked for and the one that the engine says it serves. Less than asked
  fails the arm: `the engine serves a context of N tokens (<source>), less than the M the arm asked for`.
- `engine_files`: for a Strata engine the files that its launch handed it, `[{"flag", "path", "size", "mtime_ns", "files"}]`
  (`overgear.arms.ENGINE_FILE_FLAGS`; strata-nemochonk's `--mtp` is a switch and no file: `overgear.enginetable.Engine.switches`). Arms whose files
  differ are not compared (`machine regime differs: <path> is not the same in every arm, ...`).
- `invariants_checked`: the arm was checked against the campaign's model, quantization, context and files. `earlier_attempt`: `killed-<n>`: where the
  files of a killed attempt in the same directory went.

**The start and the memory.**

- `ready_s`: seconds from the start to ready. `warm_s`: seconds of reading the model's files through before the start (llama.cpp; `null` for a launch
  that drops the page cache). `settle_s`: seconds waited for the machine to be quiet, at most 60.
- `vram_before`, `vram_ready`, `gtt_ready`: bytes before the start and at ready. `vram_peak`, `vram_peak_request`: the most VRAM in use after that,
  and the request that ran then. HIP grows after the first request, so the figure at ready is not the most that an arm needs.
- `card_holders`: the programs that held the card before the start, `[{"name", "vram_mib"}, ...]`. `card_room`:
  `{"done", "before_mib", "after_mib", "seconds", "ended"}` when what others did not use was moved off the card first
  ([Making room on the card](../../../docs/multi-engine.md#making-room-on-the-card)).
- `engine_memory`: where the memory was that the engine asked of the card:
  `{"requested", "vram", "gtt", "evicted", "short", "free", "request", "samples", "samples_off"}`, at the sample with the most memory off the card.
  `short` is `requested` less `vram`, `free` what the card had left, `evicted` what the driver took off for a moment and brings back. More than 64 MiB
  off the card is said in the job log (`NOT ON THE CARD`) and raises the clue `off-card`; where the card had room, the arm has no word. Memory off the
  card is read over the bus at every step: 912 MiB of 21,848 made a first long prompt take 113.7 s in place of 51.0. `null` for the ROCm engines other
  than strata-nemochonk, whose driver does not say it.
- `mem_available_min`, `swap_growth`: the least RAM available and the most that the swap in use grew, in bytes. `swap_in_mib`: what the kernel swapped
  back in. `memory_start`: `mem_available` and `swap_used` before the start. `vmstat_delta`: how far the kernel's counters moved (`pswpin`, `pswpout`,
  `compact_stall`, `thp_collapse_alloc`, `pgscan_direct`, `pgscan_kswapd`, `pgmigrate_success`).
- `guard`: `null`, or what stopped the engine: `mem_available` or `swap_in`.

**The machine.**

- `quiet_before`: the last sample before the start: `ok`, `busy_cores`, `disk_kbps` (all the whole disks, each in `disks`), `top` (the busiest
  processes), `gpu_busy_pct`, `gpu_others_ms`, `kfd_clients` (`[pid, name]` of each process with a queue or memory on the card's ROCm side) and `why`
  (the rules that it broke). The limits are in [the rules](../rules/machine.md).
- `gpu`: the card from ready to the end: `sclk_mhz_median`, `mclk_mhz_median`, `junction_c_max`, `power_w_median`, `others_ms` (the GPU time of other
  programs) and `other_kfd` (the processes on its ROCm side that were not the engine: any of them disturbs the arm).
- `cpu_others`: other programs on the CPU while the engine ran: `cores_max` (the most cores in 5 s, over `verdict.max_others_cores` the arm is
  `DISTURBED`), `process` and `process_cores` (the busiest), `requests` (`[first, last]` that ran in those 5 s), `confined_max` (programs that a CPU
  set keeps off at least half of the engine's CPUs: they disturb nothing) and `samples`. An arm with no `requests` is older than 2026-12-22, and its
  `cores_max` is read by no rule.
- `machine_state`: `boot_id`, `kernel`, `gpu_power_profile`, `gpu_dpm_level`, `gpu_power_cap_w`, `gpu_sclk_max_mhz`, `gpu_link`, `cpu_governor`,
  `cpu_epp`, `cpu_max_mhz`, `sched_ext` and `thp`: what makes the same machine another one from one night to the next. A verdict compares them, each
  between the arms that recorded it.
- `kfd_pauses`: `count` and `total_ms` of the pauses that the engine's log printed for a request; the real pause is `total_ms / 2`. `kfd_between`:
  those between requests, which slowed none. Only `strata` and `strata-q4` print them.

**The model's behaviour.**

- `thinking`: what the chat template says: `mode` (`off`: it has a switch; `forced`: the model thinks whatever a request says; `none`; `server` for a
  Strata arm), `off` (the switch), `asked_off` (the workloads that ask for it off), `ran_with_thinking` (true when they decoded thoughts all the same)
  and `efforts` (the words that the template knows for an effort).
- `drafter_active`: whether the engine drafted: `true`, `false` or `null` (not known). An engine that loaded its drafter and never drafted is `false`.
  `drafter_lines`: what a Strata engine's log says of its drafter. `requantized`: `{"tensors", "from", "to"}` for tensors that a Strata engine serves
  in another type than the file holds.
- `probe`: with the workload `x3`: `requests` (6) and `file` ([probe.json](series.md#probejson)).

**The requests and the result.**

- `requests`: one record per request, in order:
  - `workload`, `prompt_sha`, `timed` (false for a warm-up), `draft` (the drafter of `draft_route`), `effort` (the word that a request of `cc` or
    `ccn` asked with; `overgear.arms.effort_sent`);
  - `ttft_ms` (time to the first token), `decode_tok_s` ((tokens - 1) / the time from the first token to the last; for `cc` the engine's own figure),
    `decode_source` (`stream`, `engine`, or `null` when no speed could be made), `completion_tokens`;
  - `usage` (`{"prompt_tokens", "cached_tokens"}` as the server says them) and `read` (`{"tokens", "seconds", "tok_s", "source"}`: what the server
    read of the prompt; `null` under 1,024 tokens, `overgear.arms.COLD_READ_TOKENS`, and where it did not say what it reused);
  - `mark` (a mark of the chat template left at the end of the answer) and `repeat` (`{"pieces", "share"}`: how much of the answer repeats itself;
    never the text);
  - `kernel_ms` (`{"busiest", "all"}`: what the engine's threads spent in the kernel after the first token) and `kfd_evicted_ms` (`{GPU id: ms}`: how
    long the kernel kept the engine's queues evicted; `null` for a Vulkan engine);
  - `log_spans` (where its lines are in the engine's log) and `engine` (what those lines say, below).
- `summary`: for each workload with timed runs, `n`, `median`, `min`, `max`, `worst`.
- `stopped`: why an exploration ended the requests early; never in a series.
- `failed`: `null`, or why the arm is no measurement; `log_tail`: the last 40 lines of the engine's log. An arm whose answers turn in a circle says
  `the model repeats itself without end: <n> of <m> long answers turn in a circle (<workloads>), so its speed is no speed`, or, for one workload by
  itself, `the model repeats itself without end: <n> of <m> long answers of <workload> turn in a circle, so its speed is no speed`.

An arm that was refused before its engine started has the same keys, empty, and `failed` begins with `refused before the engine started: `. One that
its series did not run goes on with `not run: ` and the arm at fault:
`refused before the engine started: not run: arm B1 failed, so no comparison of arm B2 can be judged`, or
`arm B1 was disturbed twice (<the reasons>)`, or `arm B1 was disturbed and not run again`, or `arm B1 was not all on the card, which had room for it`,
in the place of `arm B1 failed`.

The `engine` record of a request is `overgear.logs.parse` of the log lines written during it. A key appears only when a line gave it. Both families:
`requests` (always there), `prompt_eval_tok_s`, `eval_tokens`, `eval_tok_s`, `draft_accepted`, `draft_generated`, `draft_acceptance` (accepted /
generated). llama.cpp also `prompt_eval_tokens` and `draft_mean_len`. Strata, in place of `prompt_eval_tokens`, `prompt_tokens`, `prompt_reused` and
`prompt_read`, and also `windows` (always there, 0 without a decode timing line), `avg_t`, `tokens_per_window`, `ms_per_window`, `swaps_per_window`,
the split of a window in ms: `wait_ms`, `verify_ms`, `gpu_wait_ms`, `host_ms`, `stage_ms`, `commit_ms`, `draft_ms`, `join_ms`, `other_ms` (the split
needs `STRATA_DECODE_TIMING` in the arm's `env`), and `kfd_pauses` and `kfd_between` (always there; llama.cpp's record has none).

- A Strata request whose thinking reached the server's budget is two lines of the log and one request here: `continuations` counts the second lines
  and `wrapup_tokens` the tokens of the sentence that the server wrote.
- strata-nemochonk's log has no count of drafts: the arm asks its server after each request (`overgear.arms.request_drafts`) and keeps the `draft_*`
  keys only when the answer is of that request.
- `strata-inkling` is another binary: its record has `requests`, `eval_tokens`, `eval_tok_s` and `windows` (always 0), from the `[strata] done: ...`
  lines of its server.
