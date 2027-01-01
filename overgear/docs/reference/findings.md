# Findings

## overgear findings

```
scripts/overgear findings <slug>
```

What the profile says is slow, how far each part of a decode step is from the least time that it could take on this machine, and which cures to try
(`overgear.findings`). It writes `findings/FINDINGS.json` and `findings/FINDINGS.md`, and prints the second. No GPU, no network, and it can be run
again. What to do with it: [What is slow and what to try](../procedure/improve.md#what-is-slow-and-what-to-try).

It needs the `profile-report` of an engine that has a table (`strata-nemochonk`, `llama-vulkan`, `llama-next-vulkan`, `llama-fm-vulkan`), the intake
(the header gives the bytes) and, for floors, the machine's file (`scripts/overgear machine`). Refused: no `PROFILE.json`, one that an older reader
wrote (`... scripts/overgear profile-report <slug> writes it again`), and `no table of findings for <engine>`.

- A **part** is a piece of a decode step or of a chunk of the reading of a prompt.
- Its **floor** is the larger of its bytes over a bandwidth measured here (the card's memory, or the RAM) and of its arithmetic over the best rate
  that the card was seen to reach. A part whose bytes are not known has no floor.
- Its **room** is its time less the floor. Within 15 % of the floor it is `bound`: closed, unless fewer bytes go through it. Faster than its floor, it
  has an `error`: the figures cannot be right.
- A **finding** is a rule of the engine's table with the figure that it measured, its threshold and its **cures**, in the order to try them.

**The parts of strata-nemochonk.** By the engine's timers a step is `trunk`, `head`, `drafts` and `end`; by the kernel recorder it is `card experts`,
`card dense products`, `card other kernels`, `card launches`, `card gaps` and `card waits`. When the two count the same step, `cut_by` of `trunk`
names the parts of the recorder. The reading is `read experts`, `read trunk matrices`, `read attention`, `read dequantization`, `read other kernels`,
`read host copies`, `read launches`, `read gaps` and `read waits`.

**The parts of llama.cpp** (`overgear.llamafindings`) are the operations of the decode graph by the Vulkan logger's clock: `matrix products`,
`expert products`, `attention`, `small operations`, `drafts` and, with experts in RAM, `off the card`. The reading is `read prompt` by the client's
clock, cut in `read matrix products`, `read attention` and `read small operations`. With an expert cache, or with layers off the card, the bytes are
not known, and there is no floor.

## FINDINGS.json

- `slug`, `engine`. `notes`: what could not be judged.
- `machine`: the machine file of the floors: `key`, `at`, `ram_gbps`, `vram_gbps`, `pcie_gbps`, `matrix_tflops` (`null` when not measured).
- `parts`: the largest `room_share` first:
  - `part`; `view` (`graph`, `timers`, `card`: a decode step by the logger, the timers or the recorder; `read`: a chunk of the reading); `ms`.
  - `bytes`, `flops` (the least that it did), `flops_max` (the most), `tflops_max` (the rate that it reached at most).
  - `floor_ms`; `by` (what the floor is of: `ram`, `vram`, `matrix`, `launches` or `null`); `room_ms`; `room_share` (of the time of its view);
    `bound`; `error`.
  - `cut_by`: the parts that have the same milliseconds, cut more finely. `top`: the three costliest operations of `read prompt` (`name`, `share`).
- `findings`: `id`, `part`, `workload` (where the rule is of one), `value` (the figure), `min` (its threshold), `direction` (`over`, `under`, or
  `trial`: no threshold, the cures are only a try), `says`, `cures`, and `own_floor` (true for `product-entry`: judged by the entry's own floor).
- a cure has a `kind`, `what` (a sentence), and:
  - `arm`: what an exploration arm changes of the start: `extra_args`, `env`, `options`, with its `ladder`, `exact` and `numerics`. One that the start
    already has is left out.
  - `make`: a `file` that overgear makes (`command`, `unless_flag`), which the `arm` after it names. `simulate`: a `command` that searches with no
    card, then an arm (`flags`).
  - `port`: a `patch` of this repository, carried to this engine as a code job. `upstream`: a scout of the engine's own upstream for the merged
    commits that name the operations in `about`; never an open pull request.
  - `patch`: a code job, with the `figures` for its goal, the `family` of job, and `faster` when its kernel bench must be faster
    ([the kernel bench](kernels.md#the-kernel-bench-of-a-code-job)). `words`: what only a person can do (`says`).

## A findings table

`overgear/findings/<engine>.json`; `plain.json` serves the engines whose profile cannot be judged (`llama-hip`, `llama-next-hip`, `strata-q4`,
`strata-inkling`, `strata`). `overgear.findings.load_table` checks it. The rules are code (`RULES` of the reader); their numbers, words and cures are
the table's.

- `engine`; `section` (the key of PROFILE.json); `reader` (`nemochonk`, `llama` or `plain`). A file with only `engine` and `same_as` is the table of
  that other engine.
- `thresholds`: `bound_share` (0.15: a part is bound when it is within 15 % of its floor), `error_share` (0.02; 0.10 for llama.cpp), `launch_gap_us`
  (10: a shorter gap is the price of a launch), `wait_gap_us` (50: a longer one is a wait).
- `isa_sets`: the kernel sets of the CPU's experts, from the narrowest: `name`, `needs` (the CPU's flags).
- `groups`: the model's tensors by name: `id`, `match`. `kernel_groups`: the kernels of a decode step whose bytes are known: `id`, `part`, `what`,
  `kernels` (their names) or `prefixes` (how they begin), `bytes`, `tensors` (ids of `groups`). `read_groups`: those of a chunk: also `flops`, `fixed`
  (it costs the same whatever the chunk's length), `reference` (its rate judges the others') and `ref_what`. `op_groups` (llama.cpp): `id`, `part`, `what`, `ops`, `bytes`.
- `not_a_speed_switch`: flags that change what the model says or what the campaign fixes, never offered. `switch_parts`: which part the `words` of a
  switch name (`any`: tried last).
- `findings`: `id`, `part`, `rule`, `direction`, `min`, `says` (with `{fields}`), `cures`, `over` (`kernel_groups` or `read_groups`: one finding for
  each group), and the numbers of the rule itself (`min_read`, `max_listed`, `min_gib`, `min_chunk`, `min_step`, `min_room`, `group`, `kernel`).

**A cure in the table** has the keys that it has [in FINDINGS.json](#findingsjson): `kind` (`arm`, `make`, `simulate`, `port`, `upstream`, `patch`,
`words`), `what` or `says`; `extra_args`, `env`, `options`, `numerics`; `file`, `command`, `unless_flag`, `flags`; `about`; `figures`, `family`,
`faster`. And:

- `knob`: a knob of [the catalog](../KNOBS.md), with its words, class and numerics sentence: one `value`, some `values`, or the numbers of its ladder
  up (`towards` `beyond`) or down (`below`).
- `ladder`: `flag`, `option` or `env`, and `values`: `improve` goes on while each is better than the one before.
- `when`: a field of the finding that must be true (`q6_k`, `k_quant`, `q4_0`, `alone`, `mtp`, `dflash2`, `block_deeper`, `cutoff`, `cache`,
  `no_cache`, `cpu`, `isa_narrow`, `no_patch`, `no_list`, `by_hand`). `above`: only for a start whose value of that option is lower. For a `port`: `patches`, the directory, and
  `match`, the name of the file.
- `exact`: `bitwise` or `rounding`. **A cure that sets the context, the K/V type or anything that the campaign fixes, or whose class is `changes`,
  makes the table unusable.**

**The findings of strata-nemochonk:**

- `cpu-isa` (`cpu_isa`): the engine's CPU kernels are narrower than the CPU allows, and the CPU holds up `min` (10 % of a decode step) or `min_read`
  (20 % of a prompt chunk).
- `cpu-experts` (`cpu_experts`): the card waits for the CPU's experts for 10 % of a step.
- `draft-head` (`draft_head`): the rows of the LM head that a draft reads are over 25 % of its bytes, while the list leaves more than `max_listed` (50
  % of the vocabulary). The cure is a short list.
- `idle-vram` (`idle_vram`): the context's K/V takes over `min_gib` (1 GiB), and the longest prompt fills under 25 % of the context.
- `card-kernels` (`card_kernels`): a kernel group reads its bytes at under 75 % of the card's memory bandwidth.
- `card-other-kernels` (`card_other`): the kernels that no group names take a tenth of a step. The six largest are named, for a code job.
- `card-launches` (`card_launches`): the short gaps between kernels add up to 15 % of a step.
- `few-accepted` (`few_accepted`): under 1.6 tokens a step.
- `read-card-arithmetic` (`read_card_arithmetic`): a group that takes a tenth of a chunk does under a quarter of the rate that the card reaches.
- `read-rows` (`read_rows`): a routed expert gets fewer than 64 tokens of a chunk, so its weights are decoded for few. The cure is a larger chunk.
- `read-cpu` (`read_cpu`): the card's waits of over a millisecond are a fifth of a chunk. The cure is a larger chunk (the option `chunk`), then wider
  CPU kernels.
- `read-chunk` (`read_chunk`): what a chunk costs whatever its length is a tenth of it.
- `read-other-kernels` (`read_other`): the kernels that no group names take a fifth of a chunk.
- `unused-switch` (`unused_switch`): a switch of [overgear flags](engines.md#overgear-flags) whose help recommends a value that the start has not.

**The findings of llama.cpp with Vulkan:**

- `matrix-products`, `expert-products` (`products`): the group reads at under 75 % of the card's memory bandwidth and takes a tenth of a step. For
  `matrix-products`, a group that keeps 75 % and is not bound by the memory is also named when `min_room` (10 %) of a step or more is over its floor,
  with that share as its figure and the direction `over`. The cures are the switches of the knob `vk_mmvq`, then the job `vk-matvec` or `vk-moe-matmul`. Not judged in
  a pass that verifies drafts (experts) or in a step that runs in splits.
- `product-entry` (`product_entry`): the products of one shape and type are under 75 %, with 3 % of a step over their own floor. All the products
  together may hide one that is slow. When `products` names the group, by its rate or its room, `matrix-products` asks for the kernel instead.
- `deep-attention` (`deep_attention`): with the longest text of the profile, the attention takes 5 % of the step over its floor. It grows with the
  text: 3 % of a step in a short request of Muse Glimmer 1.5, 13 % with 33,792 cells. The cures are the patch 0054 (K/V in q4_0), the job
  `vk-attention` and the merged changes that name FLASH_ATTN_EXT.
- `small-operations` (`small_operations`): the nodes that are no product and no attention take a quarter of the graph. The cures are the knob
  `vk_nodes`, three fusions of `scripts/llama-patches`, then the job `vk-fuse-small-ops`.
- `draft-head` (`draft_head`): a draft of the MTP head reads every row of the LM head, a quarter or more of its bytes and 3 % of a step. The cure is
  the job `mtp-draft-list` where the build has no port for the architecture, else the list (`drafters-vocab`).
- `no-drafter` (`no_drafter`): the start drafts nothing, and the model has something to draft with.
- `few-accepted` (`few_accepted`), of a workload: under `min` (60 %) of the drafts are taken. The cures are fewer drafts (`spec`), a floor on a
  draft's probability (`--spec-draft-p-min`) and the other drafter. The floor `cutoff` is measured, from arms with other numbers of drafts
  (`overgear.counters.draft_cost`): what a draft costs over what a token takes. When one number alone has run, a note says so, and the next round
  offers it.
- `short-drafts` (`short_drafts`), of a workload: at least `min` (70 %) of them are, so more drafts are the cure.
- `off-the-card` (`off_card`): `min` (15 %) of a step is not on the card. The cures: the cache's share for the CPU, the knobs `moe_cpu`, `moe_cache`
  (a cache as large as the room of the layers on the card: `cache_room_mib` of the launcher's row), `threads`, `readahead_on`, `cpu_pin`, `poll`.
- `cpu-kernel` (`cpu_kernel`), of a type: the processor's kernel reads the experts in RAM under `min` (95 %) of what the RAM gives at the engine's
  threads. Both are measured, by `overgear.cpukernels` ([machine](machine.md)); the floor of `off-the-card` takes for granted that the kernel keeps up.
- `empty-vram` (`empty_vram`): experts are in RAM while `min` (1 GiB) or more of the card was free.
- `read-products` (`read_products`): the products of a prompt do under 85 % of the rate of the card's matrix units. The cures are the patch 0043
  (K-quants) and the merged changes that name MUL_MAT.
- `read-attention` (`read_attention`): the attention takes a tenth of a micro-batch. The cures are the patch 0039 (K/V in q4_0), the knobs
  `short_ubatch` and `ub` (with experts in RAM `ub_moe` and `ub_cache`, which make room for its buffers), and the merged changes that name
  FLASH_ATTN_EXT.
- `read-trial` (`read_trial`), a `trial`: a prompt was read at the speed that it says. The three costliest operations are a place, not a cause; the
  cures are larger steps and a larger micro-batch.
- `unused-switch`, a `trial` here.

**The findings of the plain table**, each a `trial`:

- `steps-trial` (`steps_trial`): larger steps for a prompt fit in the buffers of the start (`measured_steps`:
  [overgear steps](machine.md#overgear-steps); only `improve` measures them).
- `ladder-trial` (`ladder_trial`): each knob of the catalog that has a ladder and does not change the answers, up and (`lower`) down from the start's
  value.
- `unused-switch`, as above.
