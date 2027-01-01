# Profile and families

## overgear profile

```
scripts/overgear profile <slug> --arm arm.json [--workloads w1] [--rule key=value]
```

Phase 6. Makes the series `profile` (a sweep that judges nothing) of the companions of one arm and starts its run as a job. It prints
`created series profile: sweep, order <arm>-<suffix> <arm>-<suffix>`, `file: <SERIES.json>`, `workloads: ...`, a `warning:` line for each companion
that the memory left now speaks against, and the job's three lines.

- `--arm arm.json` (required): the arm to profile ([Arm files](arms.md#arm-files)). Its `workloads` are replaced by `--workloads`; both companions
  keep every other field.
- `--workloads`: default `w1`, and `u2,u5,ccn` for `strata-nemochonk`. `x3` is refused: a profile reads decode steps.
- `--rule key=value`, repeatable: as for `confirm`. The profile's own rules are `runs` 2 and `warmup` 1 (`overgear.profile.RULES`). A model that takes
  longer than 900 s to load needs `--rule ready_timeout_s=1800`.

A companion is the arm with the loggers of its engine (`overgear.profile.COMPANIONS`):

- `llama-vulkan`, `llama-next-vulkan`, `llama-fm-vulkan`, in the arm's `env`:
  - `<arm>-perf`: `GGML_VK_PERF_LOGGER`
  - `<arm>-conc`, on the first workload alone: `GGML_VK_PERF_LOGGER` and `GGML_VK_PERF_LOGGER_CONCURRENT`
- `strata-q4`, `strata`, in `config_patch` `<section>.env`, the engine's own environment:
  - `<arm>-timing`: `STRATA_DECODE_TIMING`, `STRATA_DRAFT_LOG`
  - `<arm>-stages`: the same and `STRATA_VERIFY_PROFILE`
- `strata-nemochonk`, in `config_patch` `strata_nemochonk`:
  - `<arm>-timing`: the engine's `--step-times 64`
  - `<arm>-kprof`: the same, with the kernel recorder: `LD_PRELOAD` (built from `overgear/native/kprof.cpp`) and `KPROF_OUT`
    (`profile/kprof/<arm>-kprof.records`)

The loggers read a variable's presence: `GGML_VK_PERF_LOGGER=0` turns the logger on ([PITFALLS.md](../PITFALLS.md)). Any other engine is refused with
`<engine> prints no window anatomy: skip the phase with this reason`; without hipcc the recorder cannot be built, and the phase is refused with that.
Everything is checked before the phase starts, so a refusal changes nothing. Refused when the series `profile` exists.

## overgear profile-report

```
scripts/overgear profile-report <slug>
```

Phase 6, after the job. Reads the logs of the companions, writes `profile/PROFILE.json` and `profile/PROFILE.md`, journals a summary, and prints
`PROFILE.md`, the files and `next: ...`. It refuses while the series has no `RESULT.json` (`the profile series has not finished: <next step>`) and
when it was never made (`there is no profile series: scripts/overgear profile <slug> --arm <arm.json>`). It may be run again. A companion that failed
is a line of `warnings`. The steps and what to check are in [6. profile](../procedure/06-profile.md).

## PROFILE.json

`profile/PROFILE.json`; `PROFILE.md` is the same in words and tables.

- `arm`: the arm that was profiled. `engine`. `speed_note` (`overgear.profile.speed_note`):
  `loggers slow decode (llama -18 to -23 %, STRATA_VERIFY_PROFILE about -9 %): read shares, not speeds`, and for `strata-nemochonk`
  "strata-nemochonk's step times (--step-times) read the host's clock around the parts of a step, at a cost that was not measured; its kernel recorder
  (kprof: roctracer on every kernel and copy of the card, written out every two seconds) slows decode by an amount that was not measured: read shares,
  not speeds". Then one summary: `llama`, `strata` or `nemochonk`.
- `plain`: the summary of an engine with no table of findings of its own, which [improve](improve.md#overgear-improve) makes: no logger ran and
  nothing is timed. `start` (`options`, `flags`, `env`), `from` (`<series>/<arm>`), `warnings`.

**`llama`** (`overgear.profile.vk_summary`). Counts are **nodes** of the logger, where a fusion group is one node, and not dispatches. There is no
figure for host time.

- `blocks`: the complete blocks of `Vulkan Timings:`. `cycle`: the node totals that the end of the log repeats: `[87, 2428, 77]` for one MTP draft.
  `warnings`.
- `decode`: the largest graph of the cycle, the verification, or `null`: `nodes`, `total_us` (the median of its blocks; the serial logger puts a
  barrier after every node, so it overstates), `blocks`, `line` (of the median block in the log), `top` (the 15 largest entries: `name`, `count`,
  `total_us`, `share`), `fused` (groups of each fusion), `by_op` (the share of each op).
- `attention`, a key of `decode`: the attention at the longest text of the log, because it grows with the text and the median block is a short
  request's: `cells` (of the K/V cache), `blocks`, `total_us`, `us` (its nodes) and `entries`.
- `barrier_intervals`: the graph's `nodes` in the concurrent log: the groups between two barriers.
- **A model with experts on the CPU** runs a token in several graphs. The block with the output head (a matrix product of at least 20,000 rows) closes
  a *step*, and `cycle`, `decode` and `barrier_intervals` are of whole steps. Then there are two more keys: `splits` (the blocks of a step) and
  `off_gpu`: `null`, or `source`, `step_ms`, `gpu_ms`, `off_gpu_ms`, `share`, `tokens_per_step`: the wall time of a step less the logger's, an
  estimate.
- What [findings](findings.md#overgear-findings) reads beside it:
  - `graphs`: for each node total of `cycle`: `nodes`, `total_us`, `per_step` (how many for each verification).
  - `start`: how `<arm>-perf` was started: `options`, `flags`, `env`, `ubatch`, `threads`.
  - `workloads`: for each: `requests`, `steps`, `tokens` and `drafts` a step, `accepted` (the share of the drafts). `prompts`: the longest of each
    (`max`) and the `requests`.
  - `read_graph`: where the time of reading a whole micro-batch goes, or `null`: `chunk` (its tokens), `nodes`, `blocks`, `ms`, `top`, `by_op`.
  - `read`: how the start reads a prompt, by the client's clock: `tok_s`, `tokens`, `requests`, `workloads`, `spans`, `chunk`, `chunk_ms`, `from` and
    `logger` (true: no arm without the logger was there to read, so it is slower than the truth).
  - `memory`: `vram_before`, `vram_ready`, `gtt_ready`, `mem_available_min`. `drafters`: what the model could draft with: `mtp`, and `dflash2`
    (`path`, `block_size`). For the MTP head also `arch`, `list` (the draft vocabulary of its tokenizer, or `null`), `patched` (the build has
    firemine's patches) and `reads_list` (its graph of `arch` drafts among a list; `null` when the build has no `draft-vocabulary.txt`).

**`strata`** (`overgear.profile.strata_summary`).

- `requests`, `windows`, and the means of the timing lines, weighted by their windows: `avg_t`, `tokens_per_window`, `ms_per_window`, `adapt_wait_ms`,
  `verify_ms`, `gpu_wait_ms` (the host waits for the GPU), `host_ms` (the host's work per layer, of which `plan_ms`, `actq_ms`, `jobs_ms`, `cpu_ms`),
  `stage_ms` (staging), `commit_ms`, `draft_ms`, `join_ms`, `other_ms`, `swaps_per_window`; `layer_window` (`cpu_experts`, `cpu_entries`, `vram_hits`,
  `pcie`).
- `shares`: each part over `ms_per_window`: `gpu`, `host`, `draft`, `adapt`. The parts overlap, so they need not add to 1. `ms_per_token`.
- `stages`: the 12 GPU stages with the most time, from the stages arm (another program: read proportions): `kind` (`gdn` or `qsa`), `name`, `ms` a
  window, `share`; `stages_windows`, `stages_total_ms`. `warnings`.

**`nemochonk`** (`overgear.nemoprofile.profile_section`): where the time of a drafted step goes.

- From the load line: `isa` (`mxfp4`, `sk`), `threads`, `chunk`, `kv`, `mtp`, `promote`, `heat`, `blocks` (`total`, `gdp`, `dsa`, `moe`, `dense`,
  `hidden`). `warnings`.
- `start`: `ctx`, `elastic`, `kv_init` (the tokens mapped at the start), `draft_rows` (`rows`, `vocab`, `mib` of the head that the drafts read) and
  `flags`.
- `step`, and `workloads` with the same keys for each: `ms`, `tokens` and `drafts` a step, `experts_card` and `experts_cpu` (computed on each side),
  `parts` that add up to `ms`: `draft`, `router_wait` (the host waits for the card), `cpu_wait` (the host waits for the CPU's experts), `routing`,
  `rest`, `head`, `end`; `windows`, `steps`, and `left_out`: the windows of a `prompt` and those of a `stall`.
- `read`: how a prompt was read from nothing, by the client's clock: `chunk`, `chunk_ms`, `tok_s`, `tokens`, `requests`, `workloads` (with `longest`)
  and `spans` (the positions that each read covered). `prompts`: the longest of each workload (`max`) and the `requests`.
- `vram`, in GiB: `dense`, `context` (the K/V cache), `context_tokens`, `elastic`, `scratch`, `experts`, and the `slots` of `slots_total` that a MoE
  layer holds.
- `kernels`: the 30 largest kernels and copies of the card in a step: `name`, `ms`, `launches`. `gaps`: the time between two kernels: `under_10us`
  (the price of a launch), `10_to_50us`, `over_50us` (the card waited for the CPU or the host), each `ms` and `count`. `card`: `steps`, `window_s`,
  `slots`, `queue`, `idle_s`, `kernel_ms`, `launches`, `step_ms`, `timers_ms` (the step by the engine's own timers; a warning says when the two differ
  by 15 %). `null` without the recorder's file. A step here is a pass of the trunk, whatever its tokens: the launches of a kernel that every recurrent
  layer runs once (`k_gdp_step`, `k_gdp_recurrence_warp128x8`, `k_gdp_recurrence_128x8`).
- `read_card`: the same for a chunk of a prompt, told by the expert kernels that a chunk launches in each MoE layer (`k_mxfp4_w2_accum_grouped`,
  `k_mxfp4_wmma_grouped`), over every cold read of the run: `chunks`, `window_s`, `slots`, `queue`, `idle_s`, `kernel_ms`, `launches`, `chunk_ms`,
  `kernels`, `rest` (those past the 30th: `kernels`, `ms`, `host_ms`) and `gaps` (`under_10us`, `10_to_50us`, `50us_to_1ms`, `over_1ms`: the card
  waits for the CPU's experts).

## overgear families

```
scripts/overgear families <slug> [--no-recipe]
scripts/overgear families <slug> --make [--only <id>,...] [--budget-minutes <N>] [--driver local|claude] [--no-recipe]
```

What the campaign's profile asks a code job for (`overgear.families`). A **family** is one kind of change that goes after one cost: the table of the
engine, `overgear/families/<engine>.json` ([A families table](#a-families-table)), names the figure of the profile that it acts on and from what size.
It needs the profile, and no network or GPU.

**`families <slug>`** lists the families of the profile's engine (`overgear.families.figures`): the figure, the threshold, and `applies`,
`below its threshold` or `not measured: <why>`, with what the recipe says of each. It changes nothing. `llama-next-vulkan` and `llama-fm-vulkan` have
the families of `llama-vulkan` (`overgear.families.TABLE_OF`); `strata`, `strata-inkling` and the HIP builds have none.

**`--make`** (`overgear.families.make`) makes those that apply as `patch` jobs and one batch, and prints `scripts/overgear batch run <id>`. The
figures are in each job's task.

- `--only`: these ids alone. A family must apply: below its threshold it is refused, not made. `--budget-minutes <N>` (default 480): the time that one
  run of the batch may take. `--driver local|claude`: that driver alone.
- Each job (`overgear.code.new`, label `family-<id>`) is on the pin and every patch of firemine (`overgear.scout.patches`). A profile of `llama-hip`
  is refused: the checks name the Vulkan backend.
- Each has a speed entry (`overgear.batch.speed_entry`, checked first by `overgear.scout.check_speed_arm`): an A-B-B-A of its variant against the base
  variant, as the series `family-<id>-<job>` of the campaign that was profiled, with `"numerics": true`: when it is faster, the batch makes its
  numerics in the same GPU turn.
- **The recipe** (`overgear.families.recipe_advice`, [The cookbook](../procedure/cookbook.md)): a family whose every variant was `slower` on this
  model is left out, one that made no difference is not (a series cannot see less than 3 %), and one that won on a model like this one goes first
  (`overgear.families.recipe_winners`). `--only` makes what it names all the same; `--no-recipe` does not read it.
- A second `--make` makes new jobs: nothing remembers that a family was made.

The six families:

- `vk-fuse-small-ops` (`llama-vulkan`, from 25 % of the decode graph outside MUL_MAT, MUL_MAT_ID and FLASH_ATTN_EXT; the forms `MUL_MAT_VEC` and
  `MUL_MAT_ID_VEC` count as matrix ops): one more fusion of two adjacent nodes. Its check `decode-dispatches-fall` has the base and the variant decode
  the same 8 tokens (`ignore_eos`) and wants fewer nodes or fewer barrier intervals.
- `vk-moe-matmul` (`llama-vulkan`, from 30 % in MUL_MAT_ID): a faster expert matrix product.
- `vk-matvec` (`llama-vulkan`, from 15 % of a decode step that the products of the dense weights take over what their bytes need at the card's
  bandwidth): a faster product for the model's shapes. Its check `shader-bench` times the products of both builds and measures how exact each is
  ([the bench](kernels.md#the-shader-bench-of-a-code-job)).
- `vk-attention` (`llama-vulkan`, from 5 % of a decode step that the attention takes over its floor at the longest text of the profile): a faster
  attention, judged on `cc`, `w4` and `u5`. Its check is `attention-bench` ([the bench](kernels.md#the-attention-bench-of-a-code-job)).
- `mtp-draft-list` (`llama-vulkan`, from 3 % of a decode step that the drafts take to read the whole LM head): the MTP head of an architecture that
  no patch taught to drafts among the rows of a list, as `scripts/llama-patches/0007` does for qwen35. Only where the build has firemine's patches and
  the tokenizer has its list. Its check `reads-the-list` asks the tree (`python3 -m firemine.llama_arch --draft-vocabulary`).
- `hip-fewer-launches` (`strata-q4`, from 8 % for the largest GPU stage **that is work**, not a `wait...` stage, which no launch saves): fewer kernel
  launches, bitwise the same answers.

`launches-fall`, the check of the last one, counts the kernels a token under `engines/strata/bench/ktrace`, for the base and the variant, with the
profile's own arguments and then the reproducible mode (`overgear.numerics.REPRODUCIBLE_ENV`, `REPRODUCIBLE_ARGS`). It passes when the variant is **at
least 2 % below** the base (`margin=2`). It **fails when the variant is the base**, with the exit code 3 and after it counted, so the precheck sees
that it measures; 2 is a tool that does not build, 4 a base that gives no count.

`parity`, its other check, is `engines/strata/bench/ctest_cover.py`: the parity programs that pass on the unchanged base, and those that name what the
change touches or the kernels that the session named. A changed device-code file, or a named kernel, that no passing test mentions fails it: the
session adds a parity program. The families of a Vulkan build have `shaders-valid` first (`overgear.shadervalid`: `spirv-val` on every shader):
glslang can write an invalid shader without a word, and the driver then crashes or works by luck.

## Files of the families

The tables are `overgear/families/<engine>.json` (`overgear.families.FAMILIES_DIR`): `llama-vulkan.json` and `strata-q4.json`.

### A families table

An object with one key, `families`, a list. A family holds exactly these keys:

- `id`: lowercase words joined by dashes. `engine`: that of its file. `what`: what it goes after, in plain words.
- `exact` (optional): the change must not move any number: the numerics of its job pass only bit for bit. `no_numerics` (optional): the sentence that
  says why numerics would measure nothing.
- `acts_on`: `figure` and `min` (a share, above 0 and at most 1). The figure is a dotted path of PROFILE.json under `llama.` or `strata.`, or a rule
  of `overgear.families.RULES`:
  - `other_ops_share`: the decode graph outside the matrix ops and the attention. `mul_mat_id_share`: the expert products.
  - `dense_products_room`: what the dense products take over their floor; it needs the model's header and the machine's file. `attention_room`: the
    same for the attention. `draft_head_room`: what the drafts of the MTP head take to read the whole LM head.
  - `largest_work_stage_share`: the largest GPU stage whose name does not begin with `wait`.
- `goal`: the text that the driver is given, with `{{name}}` fields. Built in are `figure`, `threshold` and `model_id`.
- `fields`: the other fields of the texts: name to a dotted path of PROFILE.json (`llama.decode.nodes`) or a rule:
  - `arch`, `other_ops` (the five largest), `fused_groups`, `mul_mat_id_entries`, `mul_mat_entries`, `mul_mat_shapes` (as the
    [shader bench](kernels.md#the-shader-bench-of-a-code-job) reads them), `dense_products`;
  - `attention`, `attention_entries`, `attention_shapes` (as the [attention bench](kernels.md#the-attention-bench-of-a-code-job) reads them);
    `draft_head` (what a draft reads, in a sentence), `draft_list` (the name of the list);
  - `largest_stages`, `engine_args`, `engine_env` (as the profile's `stages` arm ran the engine, without its loggers), `reproducible_args`,
    `reproducible_env`.
- `files_hint`: the files that the driver is pointed to. `checks`: the [checks](code-jobs.md#a-check), as templates, at least one with `took_effect`.
  `workloads`: those of the speed series.
