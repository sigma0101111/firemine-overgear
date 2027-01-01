# Knob catalog

This file is generated from the catalog (`overgear/knobs/*.json`) by `scripts/overgear knobs --markdown`. Do not edit it by hand: `tests/overgear/test_knobs.py` compares it with the text the program generates, so a hand edit fails the tests and is lost at the next generation. Change the data, then generate it again.

A knob is one change to the base arm that overgear can test. Each value of a knob is one arm: the base arm with the value's change laid over it (`overgear.knobs.arm_specs`), named as the value. A knob applies to a base arm only when its needs hold and its exclusions do not (`overgear.knobs.applicable`); the predicates read the model's intake and the base's matrix row.

## How to read it

**Class** (`exact`), how the answers move:

- **bitwise**: the answers are the base's, token for token and logprob for logprob (the exactness probe, `overgear exact`, must say identical)
- **rounding**: the same model computed in another order or place: the greedy text may part from the base's at a near-tie token, so the exactness probe replays the same request history on both sides
- **changes**: the answers change on purpose (a quantized K/V cache, another scheduling of the adaptive tier): a speed verdict makes it a candidate, not an adoption, until the KL gate or the user says so

**Numerics**: `kl` means the KL gate can judge the knob: the reference tool expresses it (K/V type, flash attention, ubatch, experts on the CPU, the expert cache, environment variables). Any other text says why KL does not apply to it.

**Acts at a filled context** (`acts_at_fill`): the K/V type, the micro-batches and the prefill chunk show at a long context, not on the prompts of 75 to 100 tokens that `u2` and `u5` send. The recipe of the cookbook (`overgear/recipes/`) leaves a value of such a knob out only when an earlier campaign judged it on `w4` or `cc`, whatever the verdict of the short prompts was.

**Depends on the experts in RAM** (`depends_on_ram`): the threads, the lazy loading, the experts on the CPU and their read-ahead and cache do what they do for the experts that the host holds. The recipe speaks for a value of such a knob only when the share of the layers whose experts live in RAM (`cpu_moe_layers` over the model's layers) of the entry is within 10 points of the campaign's.

**A memory lever** (`memory_lever`): the knob changes no computation of a token, only how much memory the engine asks for (the draft context's micro-batch). Its arm can be faster only through what the matrix plans with the memory it frees, so `screen` makes it only when the matrix's row for it differs from the base's in the placement (the context, the layers on the host, the micro-batch, the cache and its load mode, the threads), and leaves it out, with the reason, when the plan does not move.

**A ladder** (`ladder`): the number that the values of the knob step along (a start option, a variable, or the number after a flag in the `extra_args` of a Strata engine) and the values to try next. When the fastest arm of the knob is the highest of the numbers tried, the base's included, `screen-report` names the next values above it (`beyond`); when it is the lowest, those below it (`below`); `screen --again` makes arms for them, named `<knob id><number>`, in a series of its own.

**Where an environment variable of a Strata arm goes.** An arm's `env` reaches the Strata Python server, which starts the engine with its own environment and the run config's `env` laid over it, so the engine sees it too. `config_patch` `<section>.env` reaches only the engine for `strata` and `strata_q4`, whose adapters write it into the run config's `env`; the `strata_inkling` adapter has no run config `env`, so there it is part of the environment the server is started with. A variable that the server reads itself (`STRATA_INKLING_SHARED_PREFIX`) goes in `env`; a variable of the engine goes in `config_patch`, which wins over the arm's `env`. `extra_argv` reaches the server and never the engine.

**The K/V type of a target.** It is a key of the engine's section of the configuration, set by `config_patch` (`llama.<engine>.kv_type`, `strata_q4.kv_type`, `strata.kv_type`): the adapter and the matrix both read it, and the matrix sizes the K/V cache from it. A Strata engine also has a start option `kv`, which the matrix does not see, so an arm that sets it is refused (`overgear.arms.check_spec`). A knob changes the type through `config_patch` only.

**Predicates** (`needs` and `not with`):

- `mtp`: the model's file holds an MTP head (`model.mtp` of the intake)
- `moe`: the model is a mixture of experts (`model.moe` of the intake)
- `experts_on_cpu`: the base row keeps the experts of some layers in host RAM (`cpu_moe_layers` above 0)
- `dflash2`: the base row drafts with a drafter file (`drafter` is `dflash2` or `dspark`)
- `drafts`: the base row drafts at all (`spec` above 0)
- `draft_vocab`: the base row has a draft vocabulary (`draft_vocab` names a list file)
- `readahead`: the base row reads its experts ahead (`expert_readahead` is true)
- `short_ubatch`: the base row reads a prompt in larger steps while the context in use is short (`short_ubatch` names the steps)
- `resident`: the strata-q4 row keeps its experts resident in RAM (`resident_experts` is set)
- `arena`: the strata-q4 row does not (`resident_experts` is not set)
- `vulkan`: the engine is a Vulkan build of llama.cpp (`llama-vulkan`, `llama-next-vulkan` or `llama-fm-vulkan`)
- `hip`: the engine is a HIP build of llama.cpp (`llama-hip`, `llama-next-hip` or `llama-fm-hip`)
- `cache`: the base row has an expert cache in VRAM (`moe_cache_mib` above 0: the matrix planned one for it, or the base arm asks for one)
- `cache_room`: the layers that the base row keeps on the card with their experts leave, when they go, the room of an expert cache that is of use (`cache_room_mib` of the base row, by the matrix's plan for one)
- `pinned`: the base row loads its host experts into pinned memory (`load_mode` is `none`)
- `kv_f16_only`: llama.cpp cannot quantize the K/V cache of the model, whose heads are not whole blocks of 32 values: the cache is f16 whatever is configured (`kv_f16_only` of the base row)
- `steps_unused`: larger steps for a prompt were measured for this start (`overgear steps`: `measured_steps` of the base row) and the row does not use them

## llama

| id | class | numerics | values | needs | not with |
|---|---|---|---|---|---|
| `ub` | rounding | `kl` | `ub128`, `ub256`, `ub1024` |  |  |
| `short_ubatch` | rounding | `kl` | `short_ubatch` | steps_unused |  |
| `kv` | changes | `kl` | `kvf16`, `kvq8` |  | kv_f16_only |
| `spec` | rounding | sentence | `spec0`, `spec1`, `spec2`, `spec3` | drafts |  |
| `vocab_off` | rounding | sentence | `vocab_off` | draft_vocab, drafts | dflash2 |
| `p_min` | rounding | sentence | `pmin05`, `pmin07`, `s3pmin06` | drafts |  |
| `draft_ub` | rounding | sentence | `dub128` | mtp, drafts | dflash2 |
| `queue_off` | bitwise | sentence | `queue_off` | vulkan |  |
| `vk_nodes` | bitwise | sentence | `nodes50`, `nodes200` | vulkan |  |
| `vk_mmvq` | rounding | `kl` | `mmvq_off`, `mmvq_force` | vulkan |  |
| `threads` | bitwise | sentence | `t12`, `t14`, `t15` | experts_on_cpu |  |
| `moe_cpu` | rounding | `kl` | `moe_less`, `moe_more` | experts_on_cpu | cache |
| `readahead_off` | bitwise | sentence | `readahead_off` | readahead |  |
| `readahead_on` | bitwise | sentence | `readahead_on` | experts_on_cpu | readahead |
| `short_ubatch_off` | rounding | sentence | `short_ubatch_off` | short_ubatch |  |
| `moe_cache` | rounding | `kl` | `mcache`, `mcache_cs09` | experts_on_cpu, cache_room | cache |
| `moe_nocache` | rounding | `kl` | `nocache` | cache |  |
| `cpu_pin` | bitwise | sentence | `pin16` | experts_on_cpu |  |
| `poll` | bitwise | sentence | `poll0`, `poll100` | experts_on_cpu |  |
| `ub_moe` | rounding | `kl` | `ub1024p2`, `ub2048p6` | experts_on_cpu | cache |
| `ub_cache` | rounding | `kl` | `ub1024c2`, `ub2048c6` | cache |  |
| `moe_cache_hip` | rounding | `kl` | `mc_cs0`, `mc_cs05` | hip, cache, pinned |  |
| `hip_pinned_xfer` | bitwise | sentence | `pinned_xfer` | hip |  |
| `vk_xfer` | bitwise | sentence | `xfer` | vulkan |  |

### ub

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** The physical batch size, `-ub N` (start option `ubatch`): 128, 256 or 1024 in place of the matrix's choice.
- **Cost it acts on.** Prompt reading speed (the width of a batch) and the VRAM of the compute buffers. A model with an indexer (qwen4exp) has compute buffers that grow with the context, so the matrix already gives it the largest ubatch that keeps the whole context on the card; a larger value spills into GTT without a word on Vulkan and crashes on HIP. `-ub` is clamped to `-b` (2048 by default). It acts at a filled context: it is the width of the batches that read a prompt, and every prompt of the screen's judges (u2, u5) is 75 to 100 tokens, where it cannot show; only w4 (about 89,500 tokens) or cc fill a context.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Ladder.** Option `ubatch`; values to try past the ends: beyond 2048.
- **Why this class.** Inferred, not measured: no run compares answers across `-ub` values (the lab's FUSE runs compare builds at equal flags). Decode does not depend on it, because a verification batch is 1 + n tokens; the batch width changes the order of summation in prompt processing.
- **Numerics.** `kl`
- **Values** (each is an arm, named as shown):
  - `ub128`: `{"options": {"ubatch": 128}}`
  - `ub256`: `{"options": {"ubatch": 256}}`
  - `ub1024`: `{"options": {"ubatch": 1024}}`
- **History on this machine.** Gemma 4 E4B Q8_0, 131072, llama-vulkan, `-ub 256` against the matrix's 512: no difference measured on w2, u2, w5 and u5 (w2 -0.2 %), VRAM at ready 6.02 GiB against 6.15 to 6.16. Qwen4 Abliterated Q4_K_M, 131072, MTP 2, `-ub 128` against 512: the 4K prompt read at 1602 to 1616 tok/s against 2570 to 2715 (37 to 40 % slower), the 89K prompt at 878 and 875 against 1261 and 1338, decode equal, VRAM 23.68 GB against 24.15 GB. Qwen4 UD-IQ3_S heretic, 524288: 512 spills 2.1 GB into GTT (W4 85 tok/s), 256 fits at 23.9 GB, a 64K prompt read at 1138 to 1142 tok/s against 744 to 853 at 128. DFlash2 with a Q8_0 drafter, 524288, A-B-B-A of 256 against 512: decode equal, the 89,516-token prompt read 17 to 23 % faster at 512, VRAM 23.36 against 24.05 GB.
- **Source.** docs/amd-rdna3.md; docs/multi-engine.md; ~/.cache/firemine/overgear/gemma-4-e4b-it-q8-0/PIANO.md and series/s1/RESULT.md; ~/.cache/firemine/qwen4-2026-12-04/runs/A-ub128-a and A-ub512-a (bench.json); llama.cpp src/llama-context.cpp:321 (`-ub` clamped to `-b`).

### short_ubatch

Engines: `llama-vulkan`, `llama-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** Reads a prompt in steps larger than `-ub` while few cells of the context are in use, start option `short_ubatch` (`LLAMA_UBATCH_SHORT`, llama.cpp patch 0048). The steps, and up to how many cells each fits, are those that `scripts/overgear steps` measured for this model, engine and context.
- **Cost it acts on.** Prompt reading speed at a short context, with no memory taken from the context: the compute buffers are the ones that `-ub` reserves for the whole context, and the K/V cache grows by 64 MiB at the most. A decode has the same steps with and without it, and so has a prompt that finds more cells in use than the last step has. It acts at a filled context: the prompts of u2 and u5 (75 to 100 tokens) are one step either way, and only w4 and cc show it.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Measured 2026-12-28 on DeepSeek-V4.1-Flash UD-IQ1_S: the same step gives the same answers to the byte (`-ub 2048 -c 131072` against `LLAMA_UBATCH_SHORT=2048:131072`, four prompts of 105 to 1,888 tokens). Another step than the base's groups the tokens in another way, as `-ub` does (`ub`).
- **Numerics.** `kl`
- **Needs.** `steps_unused`
- **Values** (each is an arm, named as shown):
  - `short_ubatch`: `{"options": {"short_ubatch": {"row": "measured_steps"}}}`
- **History on this machine.** Muse Glimmer 1.5 Q4_K_M heretic, 1048576 tokens, llama-vulkan, DFlash2, `1024:425984,2048:114688` beside `-ub 512` (series short2 of muse-glimmer-1-5-q4-k-m-1m, 2026-12-29): the prompts of cc read at 854 and 853 tok/s against 798 and 800 (faster), those of w4 at 811 against 769 (faster), the decode of u2 and cc no difference measured, that of w4 at 87.1 against 90.1 (slower by its median, when the windows of `seriesresult.prompt_steps_alone` did not judge such a pair yet). A start that keeps experts in the RAM has the steps from the matrix, because each expert that a step uses is copied to the card once a step; this knob is for every other start.
- **Source.** scripts/llama-patches/0048-llama-LLAMA_UBATCH_SHORT-reads-a-prompt-in-larger-st.patch; overgear/steps.py; docs/multi-engine.md ('Measured steps'); firemine/matrix.py (`llama_steps`).

### kv

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **changes**. Numerics: `kl`.

- **What.** The target's K/V cache type, `config_patch` `llama.<engine>.kv_type`: f16 or q8_0 against the configured one (the user's is q4_0). The adapter then puts `-fa on -ctk T -ctv T` (and `-ctkd T -ctvd T` with the MTP drafter) on the command line once, and the matrix plans the memory for T, so a type that does not fit the context is refused with the matrix's reason. With f16, llama.cpp's own default, the adapter puts no K/V flag at all. A model whose heads are not whole blocks of 32 values has an f16 cache whatever is configured: the knob does not apply to it.
- **Cost it acts on.** Decode attention reads at long context, and the VRAM of the K/V cache, hence the largest context. It acts at a filled context: the attention reads the K/V of every token, so it shows at a long context only (f16 was +4 % on prompts of 100 tokens and -7 % and -10 % on w4); only w4 or cc fill one.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Measured: the answers change with a quantized K/V cache (overgear/docs/PITFALLS.md, 'The launcher's K/V q4_0 costs decode speed on a small model'). No KL or perplexity of any llama.cpp K/V type is recorded on this machine.
- **Numerics.** `kl`
- **Not with.** `kv_f16_only`
- **Values** (each is an arm, named as shown):
  - `kvf16`: `{"config_patch": {"llama": {"<engine>": {"kv_type": "f16"}}}}`
  - `kvq8`: `{"config_patch": {"llama": {"<engine>": {"kv_type": "q8_0"}}}}`
- **History on this machine.** Gemma 4 E4B Q8_0, 131072, llama-vulkan, against the user's q4_0: f16 (series s2) was faster on w2, u2, w5 and u5 by 3.5 to 3.6 %, arm gaps at most 0.54 tok/s, VRAM at ready 7.60 GiB against 6.15 to 6.16; q8_0 (s3) no difference measured on all four (-0.04, +0.10, +0.21 and +0.19 tok/s), VRAM 6.62 against 6.11 to 6.13; the A/A (s4) no difference measured. Qwen3.6 35B, `-c 32768`, Vulkan whole, drafts of 2: f16 213.1 / 208.9 / 235.2 (quick, real, edit) and q8_0 203.5 / 205.7 / 235.5 against q4_0 214.4 to 215.2 / 204.4 to 205.4 / 229.7 to 230.1; after a 15K prompt f16 203.4 against 197.8 (+2.8 %); HIP with the experts of 4 layers on the CPU f16 130.7 against 139.1 (-6 %). Qwen4-35B-A3B UD-IQ3_S at 524288 holds 7,920 bytes of K/V and indexer cache per token at q4_0, 14,960 at q8_0 and 28,160 at f16 (3.87, 7.32 and 13.75 GiB) and already uses 23.9 GB of the card at q4_0: f16 and q8_0 do not fit it without experts in RAM.
- **Source.** ~/.cache/firemine/overgear/gemma-4-e4b-it-q8-0/series/s2/RESULT.md and s3; overgear/docs/PITFALLS.md; docs/amd-rdna3.md; docs/multi-engine.md (the cost per token).

### spec

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The most tokens a step drafts, option `spec` (`--spec-draft-n-max N` with every drafter): 0 (no drafts), 1, 2 or 3.
- **Cost it acts on.** Tokens per verification pass against the acceptance and the cost of the draft step. `spec0` can be two changes in one: the matrix plans that arm without the drafter (its weights, its context and its layer of K/V) and gives what it held to the expert cache, the layers on the card, `-ub` or the context, so the verdict is of no drafts and of that room together. `moved` of RESULT.json lists it ("Also moved" in RESULT.md); a recipe does not keep it.
- **Ladder.** Option `spec`; values to try past the ends: beyond 4, 5.
- **Why this class.** Measured band: the logprob gap before the first divergence is 0.0004 to 0.001 nats at the median, 0.015 to 0.028 at the mean and 0.17 to 0.45 at the maximum (lab DFLASH.md); each token replayed was the target's first choice 95.6 % of the time with one MTP draft and 97.0 % with no drafts.
- **Numerics.** KL does not apply: the target verifies every draft, so the knob changes which tokens are tried and the batches they share, not the distribution the answers are drawn from; no gate judges it, so the speed verdict decides and its class is recorded
- **Needs.** `drafts`
- **Values** (each is an arm, named as shown):
  - `spec0`: `{"options": {"spec": 0}}`
  - `spec1`: `{"options": {"spec": 1}}`
  - `spec2`: `{"options": {"spec": 2}}`
  - `spec3`: `{"options": {"spec": 3}}`
- **History on this machine.** Qwen4 (the matrix's cost model): 1 draft beat 2 on Italian by 9 to 12 %; in English 2 was +6 % on Q3_K_XL and 1 +2 % on IQ3_S; 3 was slower than 2 by 13 % and 9 %. Qwen4 UD-IQ3_S heretic, 524288, `-ub 256`: 1 draft W1 176.9 to 180.5 and W2 141.7 to 155.3, 2 drafts 173.3 to 174.0 and 124.8 to 128.4. Qwen3.6 35B Vulkan whole (quick / real / edit): 2 drafts 214.4 to 215.2 / 204.4 to 205.4 / 229.7 to 230.1, 3 drafts 224.8 to 225.4 / 216.1 / 258.3 to 258.7, 4 drafts 231.1 to 231.2 / 213.1 to 213.4 / 271.9 to 272.7. DFlash2 (2 and 3; 4 and 7 lose), 524288: code +37 % at 3, calibration +3.9 %, Italian -25.6 %, the 89K prompt -6.6 %. R9700: 2 drafts 181.8, 3 drafts 178.6, 4 drafts 170.3 tok/s. A base that sets the option `drafter` is refused for `spec0` (llama.cpp's adapter: no drafts do not go with a drafter). The qwen3-5-4b-mtp-q8-0 screen (2026-12): `spec3` was the fastest on u5 (233.5 to 313.6 tok/s, +34.3 %) and the last value of this knob (tokens a step 1.88, 2.52 and 3.05 at 0, 2 and 3 drafts; the step took 8.02, 8.94 and 9.73 ms), which is why the knob has a ladder: the report names 4 and 5 after it. `spec1` was not a value until 2026-12-22, because the launcher's own start of an MTP head drafts one; its start of a DFlash2 drafter drafts three, and `improve` went down from it to 2 and then to none.
- **Source.** docs/multi-engine.md; docs/amd-rdna3.md; docs/amd-rdna4.md; firemine/matrix.py:78-83; ~/.cache/firemine/qwen4-2026-12-04/DFLASH.md:205-206 and :430.

### vocab_off

Engines: `llama-vulkan`, `llama-hip`. Class: **rounding**. Numerics: a sentence (below).

- **What.** Turns the MTP head's draft vocabulary off: `LLAMA_MTP_DRAFT_VOCAB_FILE` is removed from the server's environment (an arm's `env` is applied after the adapter's, so the null removes the variable the adapter set from the row's list), and every draft step reads the whole LM head. The row's list (65,536 ids, from firemine/mtp_vocab) is the launcher's default.
- **Cost it acts on.** The LM-head rows each draft step reads: 417 MB of Q6_K for the 35B, 1.04 GB for the 27B.
- **Why this class.** Inferred: the target verifies every draft, so the text differs only through the batches the accepted tokens fall into; the port of the list read quick identical and Italian different.
- **Numerics.** KL does not apply: the target verifies every draft, so the knob changes which tokens are tried and the batches they share, not the distribution the answers are drawn from; no gate judges it, so the speed verdict decides and its class is recorded
- **Needs.** `draft_vocab`, `drafts`
- **Not with.** `dflash2`
- **Values** (each is an arm, named as shown):
  - `vocab_off`: `{"env": {"LLAMA_MTP_DRAFT_VOCAB_FILE": null}}`
- **History on this machine.** The list's own gain, from the A-B-B-A steps on Qwen3.6 35B (quick / real / novel text / novel edit): the pinned build 263.1 / 243.5 / 265.6 / 273.6 against 280.5 / 270.5 / 277.3 / 305.5 with the 65,536-id list (+6.6, +11, +4.4 and +11.7 %); the 27B 83.4 -> 105.1 tok/s (+26 %). The list's order matters (the first N ids lose Italian) and 32,768 or 80,000 ids gave nothing more. Qwen4 Q4_K_M, 131072, series M1: 3 drafts without the list 160.73 / 161.05 on W1, with it 143.27 / 172.14 (noisy: the first arm of each pair runs slow). The list costs 110 MB of VRAM (35B, Qwen4) or 275 MB (27B).
- **Source.** docs/amd-rdna3.md; docs/multi-engine.md; firemine/engines/llama.py:108-111; firemine/mtp_vocab.

### p_min

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The least probability a drafted token needs for the chain to go on, `--spec-draft-p-min` 0.5 or 0.7; and the pair that the single arms cannot show, 3 drafts with a floor of 0.6 (`spec` 3 and `--spec-draft-p-min 0.6`): long drafts only when sure. The launcher starts a DSpark drafter with a floor of 0.6 of its own, and a flag of the arm comes after it and wins.
- **Cost it acts on.** Acceptance against wasted drafts. With experts on the CPU a drafted token that fails still costs a CPU read of its experts in each layer (10 of 512 experts, 33 MB a layer for Mistral 5 Nano), which the models of the history below, with their experts on the card, do not pay.
- **Why this class.** Inferred: only the drafts change and the target verifies them.
- **Numerics.** KL does not apply: the target verifies every draft, so the knob changes which tokens are tried and the batches they share, not the distribution the answers are drawn from; no gate judges it, so the speed verdict decides and its class is recorded
- **Needs.** `drafts`
- **Values** (each is an arm, named as shown):
  - `pmin05`: `{"extra_argv": ["--spec-draft-p-min", "0.5"]}`
  - `pmin07`: `{"extra_argv": ["--spec-draft-p-min", "0.7"]}`
  - `s3pmin06`: `{"options": {"spec": 3}, "extra_argv": ["--spec-draft-p-min", "0.6"]}`
- **History on this machine.** Lost on every measurement. Qwen3.6 35B, up to 5 drafts with p-min 0.5: 228.9 / 195.7 / 279.1 (prose 5 % slower). Qwen4 UD-IQ3_S heretic, 524288: 3 drafts at 0.5 and 4 at 0.7 gave W1 132.8 to 139.1 and W2 119.4 to 120.3 against 176.9 to 180.5 and 141.7 to 155.3 with 1 draft. DFlash2 before the tap fix (n = 7, one run each): p-min 0.3 / 0.5 / 0.7 gave W1 157.2 / 161.0 / 155.1 against 169.9 and W2 91.1 / 100.6 / 105.2 against 84.8, a little Italian for a lot of code speed. Never run with experts on the CPU and one draft, where a draft token costs about 1.5 % of a step in expert reads and not the 11 % of those models (assumed in the report of 2026-12-18, not measured): `pmin07` and `s3pmin06` test it. DSpark on DeepSeek-V4.1-Flash UD-IQ1_S, whose experts come from the disk (2026-12-31, one run of each start, so no verdict; Italian / code tok/s): 5 drafts at 0.6 10.81 / 14.30 and at 0.8 10.19 / 12.60, 3 drafts with no floor 9.21 / 13.31, at 0.6 10.75 / 13.15 and at 0.8 10.58 / 13.36, no drafts 10.62 / 10.08.
- **Source.** docs/amd-rdna3.md; docs/multi-engine.md; ~/.cache/firemine/qwen4-2026-12-04/runs/B2-df7-*; ~/.cache/firemine/llama.cpp-next/common/arg.cpp:4366 (`--spec-draft-p-min`).

### draft_ub

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The draft context's own batch size, option `draft_ubatch` (`--spec-draft-n-ubatch 128`): a memory lever, not a speed switch.
- **Cost it acts on.** The MTP draft context's compute buffer (it grows with the context like the target's, 2,150 bytes a token at `-ub 512`) and the batching of its prefill; a candidate that would let the target keep a larger `-ub` in the same VRAM. It acts at a filled context: its compute buffer grows with the context and the batching of its prefill shows on a long prompt, which only w4 or cc fill.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **A memory lever.** Yes (`memory_lever`): `screen` makes the arm only when the matrix plans another placement with it.
- **Why this class.** Inferred: only the drafts change, and by the batch they are prefilled in. The start option `draft_ubatch` is planned: the matrix makes the row for it (`plan_request`), so what the smaller compute buffers free is placed (a larger cache, fewer layers on the host) and the arm records what moved.
- **Numerics.** KL does not apply: the target verifies every draft, so the knob changes which tokens are tried and the batches they share, not the distribution the answers are drawn from; no gate judges it, so the speed verdict decides and its class is recorded
- **Needs.** `mtp`, `drafts`
- **Not with.** `dflash2`
- **Values** (each is an arm, named as shown):
  - `dub128`: `{"options": {"draft_ubatch": 128}}`
- **History on this machine.** Five llama.cpp screens (2026-12), models whole on the card: `dub128` was the base against the base in 2 of 2 arms (the draft context's buffers shrink, 6.07 against 6.20 GiB on qwen3.5-4b, and nothing else moves). A smaller draft micro-batch can only help through the memory it frees: on a model whose draft context holds a large share of the card (nemochonk: the draft's compute buffers are about half of a 6246 MiB start at `-ub 512`, docs/multi-engine.md, "The expert cache") the matrix plans the freed VRAM as a larger cache or fewer layers on the host, which is why the knob is a `memory_lever`: the screen makes the arm only when the plan moves. What it costs the draft's prompt reading is not measured.
- **Source.** docs/multi-engine.md and the expert cache section; firemine/engines/llama.py (`draft_ubatch`, `plan_request`); firemine/matrix.py (`_llama_draft_ubatch`, `_llama_hybrid_bytes`); ~/.cache/firemine/qwen4-2026-12-04/help-vk.txt:368-370 (llama-server --help of the stock Vulkan build of the pin).

### queue_off

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Turns the Vulkan universal (graphics) queue off: `GGML_VK_ALLOW_GRAPHICS_QUEUE` is removed from the environment, where the launcher's configuration sets it. The arm is the base itself when the configured environment lacks it.
- **Cost it acts on.** Which Vulkan queue computes: launch and barrier overhead per submission.
- **Why this class.** Measured: the token and draft counts of all 11 requests were identical and the answers the same (lab switches run, Qwen3.6 35B).
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token
- **Needs.** `vulkan`
- **Values** (each is an arm, named as shown):
  - `queue_off`: `{"env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": null}}`
- **History on this machine.** The variable's own gain on Qwen3.6 35B: +17.5 % (quick 230.3 to 231.4 -> 269.9 to 272.9, real 220.8 -> 259.5 to 262.2), the 27B -1 % (73.5 / 77.2 against 74.3 / 78.0), the experts of 4 layers on the CPU 148.6 / 136.0 -> 174.6 / 159.7. Adopted as the launcher's default env. With the monitor on this card the desktop would share the queue (not measured; today the monitor is on the integrated GPU). Never measured off on Qwen4 or Gemma.
- **Source.** docs/amd-rdna3.md; ~/.cache/firemine/llama-bw-2026-10-29 (README.md line 37, runs/switches); firemine/config.py:86-90.

### vk_nodes

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** How many graph nodes llama.cpp's Vulkan backend submits at once, `GGML_VK_MAX_NODES_PER_SUBMIT` (the default is 100): 50 or 200.
- **Cost it acts on.** Submission granularity: the host gaps between passes (0.7 to 0.9 ms a pass) against the queue's idle time.
- **Ladder.** Variable `GGML_VK_MAX_NODES_PER_SUBMIT`; values to try past the ends: below 25; beyond 400.
- **Why this class.** Inferred: scheduling only, the same kernels in the same order.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token
- **Needs.** `vulkan`
- **Values** (each is an arm, named as shown):
  - `nodes50`: `{"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "50"}}`
  - `nodes200`: `{"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "200"}}`
- **History on this machine.** None. The host gaps are measured (0.7 to 0.9 ms a pass); the variable never was.
- **Source.** llama.cpp ggml/src/ggml-vulkan/ggml-vulkan.cpp:5176-5180 (the read of the variable); docs/amd-rdna3.md.

### vk_mmvq

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** Which Vulkan mat-vec kernel family runs: `GGML_VK_DISABLE_MMVQ=1` (not the integer-dot kernels) or `GGML_VK_FORCE_MMVQ=1` (always them).
- **Cost it acts on.** The mat-vec path of the decode step.
- **Why this class.** Inferred: the switches change which kernel runs a mat-vec, so the sums are in another order.
- **Numerics.** `kl`
- **Needs.** `vulkan`
- **Values** (each is an arm, named as shown):
  - `mmvq_off`: `{"env": {"GGML_VK_DISABLE_MMVQ": "1"}}`
  - `mmvq_force`: `{"env": {"GGML_VK_FORCE_MMVQ": "1"}}`
- **History on this machine.** `GGML_VK_DISABLE_MMVQ` was slower on Qwen3.6; the other was never measured.
- **Source.** docs/amd-rdna3.md; llama.cpp ggml/src/ggml-vulkan/ggml-vulkan.cpp:5944-5946.

### threads

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** The CPU threads of the server, option `threads` (`-t N`): 12, 14 or 15 (the default is 16: the 9950X has 16 cores and 32 threads). Only with experts on the CPU: a model that the card holds whole has no CPU work for them to speed up.
- **Cost it acts on.** The CPU's share of a token: the experts that live in RAM. With 16 workers and the Vulkan submit thread on 16 cores, each of the 40 to 50 handoffs between the card and the CPU that a token makes (about 24 graphs of the card with a CPU part between) ends at a barrier that waits for a descheduled worker; 14 or 15 workers leave a core to the submit thread and the driver, and fewer workers read less of the RAM's bandwidth. It depends on the experts the host holds: the CPU work is theirs, so it is heard only for a campaign whose share of layers with their experts in RAM is close.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Ladder.** Option `threads`; values to try past the ends: below 8, 10.
- **Why this class.** Inferred: the CPU operations are partitioned by rows, so the sums are the same; the probe decides.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token
- **Needs.** `experts_on_cpu`
- **Values** (each is an arm, named as shown):
  - `t12`: `{"options": {"threads": 12}}`
  - `t14`: `{"options": {"threads": 14}}`
  - `t15`: `{"options": {"threads": 15}}`
- **History on this machine.** Models wholly on the card, five llama.cpp screens (2026-12): `threads` 10 of 10 arms (`t8`, `t12`) were no difference measured, 9.9 of the 69.9 minutes of those screens; hence it is only for experts on the CPU now, and `t8` (half the cores, one CCD's bandwidth) is gone. With experts on the CPU never run: no screen ever had one. The only figure on this machine is `n_threads = 16` in the log.
- **Source.** ~/.cache/firemine/llama.cpp-next/common/arg.cpp:1508-1528 (`-t`, `-tb`: the batch threads take the generation's count unless given) and firemine/engines/llama.py (the option `threads`; the HIP cache plan already passes `-t 14`); the server log (`n_threads = 16`).

### moe_cpu

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** How many layers keep their experts in host RAM, option `cpu_moe_layers` (`--n-cpu-moe N`), one fewer or one more than the base row. For a base whose plan keeps layers on the host with no expert cache: with the cache the plan keeps every block of the trunk on the host and the cache is what varies (`moe_nocache`, `ub_cache`), and one layer more would move the MTP block's experts off the card.
- **Cost it acts on.** VRAM (the experts of N layers in RAM) against decode speed (the host reads them). One more needs more RAM; one fewer than the matrix's count is the placement it computed not to fit (`--n-cpu-moe` is the fewest first layers whose real sizes make the weights and the context fit), so the matrix refuses `moe_less` on a base that has its own count (the gate `host_layers`, and the screen leaves the arm out) and it runs only for a base arm that asks for more layers. It depends on the experts the host holds: it moves the count that the share is made of.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Inferred: the experts are multiplied on the CPU in place of the GPU, so the sums are in another order.
- **Numerics.** `kl`
- **Needs.** `experts_on_cpu`
- **Not with.** `cache`
- **Values** (each is an arm, named as shown):
  - `moe_less`: `{"options": {"cpu_moe_layers": {"row_delta": -1}}}`
  - `moe_more`: `{"options": {"cpu_moe_layers": {"row_delta": 1}}}`
- **History on this machine.** Qwen3.6 35B, the experts of 4 layers on the CPU against the whole model on the card: 148.6 / 136.0 against 230.3 / 220.8 on Vulkan, HIP 143.5 / 146.0. Qwen4 UD-IQ3_S at 1M with the experts in RAM: W1 86.5, W2 52.7 against 205.9 to 208.9 and 182 at 524288; the Q8: 40.7 / 25.3 at 524288, 35.3 / 28.2 at 1M.
- **Source.** docs/amd-rdna3.md; docs/multi-engine.md (the matrix's placement).

### readahead_off

Engines: `llama-vulkan`, `llama-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Turns the read-ahead of the experts off, option `expert_readahead` false: `GGML_CPU_MOE_WILLNEED` (llama.cpp patches 0037 and 0038) is not set, and the experts mapped from the disk are read by page faults only. The matrix gives a start whose host experts exceed the RAM (`disk_backed`) the option true; the arm is the same row without it.
- **Cost it acts on.** The disk reads of the experts a token uses: with the hint the kernel queues all of them at once, without it each thread faults a few pages at a time. It depends on the experts the host holds: it reads them from the disk when they do not fit.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Measured: the x3 exactness probe of 2026-12-16 (the repository's build with the variable, the launcher's own start) answers token for token as the baseline, 6 of 6 prompts, 128 of 128 tokens each (campaign ds41-iq1s, `x3check/ra1` with patch 0037 and `x3check/rs1` with 0037 and 0038, against `baseline/llama-vulkan`). The hint changes when pages are read, not a value.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token; KL does not apply, because no value changes (the hint moves when the pages are read, not what is computed)
- **Needs.** `readahead`
- **Values** (each is an arm, named as shown):
  - `readahead_off`: `{"options": {"expert_readahead": false}}`
- **History on this machine.** DeepSeek-V4.1-Flash-1214 UD-IQ1_S, llama-vulkan, 524288, `--n-cpu-moe 36 -nr` (95.8 GiB of experts on the host by the file's header, of 107.3 GiB, against about 55 GiB of page cache), campaign ds41-iq1s series s1, A-B-B-A of 2026-12-16, ten unseen 256-token (u2) and ten unseen 512-token (u5) requests, medians base1/base2 -> wn1/wn2: u2 3.5/3.8 -> 5.5/5.0 tok/s (+1.60 tok/s, +43.7 %), u5 3.5/3.3 -> 5.2/4.7 (+1.54 tok/s, +45.3 %); worst runs base 1.4 (u2) and 2.4 (u5), willneed 4.0 (u2) and 3.5 (u5). Series s1 ran the hint as the arm against a base without it; with the option in the row, the base has it and this arm is the other side of the same pair. Series s2 (2026-12-16) added patch 0038, which hints the up, gate and down projections of a layer together: u2 +0.9 % (no difference measured), u5 +9.9 % (faster) over 0037 alone.
- **Source.** scripts/llama-patches/0037-ggml-cpu-GGML_CPU_MOE_WILLNEED-1-asks-the-kernel-to-.patch, 0038-ggml-cpu-the-first-mul_mat_id-of-a-MoE-layer-reads-t.patch; docs/multi-engine.md ('Experts beyond the RAM'); firemine/engines/llama.py (the variable).

### readahead_on

Engines: `llama-vulkan`, `llama-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Turns the read-ahead of the experts on, option `expert_readahead` true: `GGML_CPU_MOE_WILLNEED=1` (llama.cpp patches 0037 and 0038) makes the CPU matmul of the experts ask the kernel (`madvise` WILLNEED, 4 MiB steps) to read the slices of the experts a batch uses before the threads touch them. The matrix sets it for a `disk_backed` start only; this arm tries it where the experts on the host are in RAM or the row does not have it.
- **Cost it acts on.** A syscall per 4 MiB of every used expert slice, a token, against the disk reads it queues: nothing is gained when the experts are in RAM already. It depends on the experts the host holds: it reads them from the disk when they do not fit.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Measured: the x3 exactness probe of 2026-12-16 (the repository's build with the variable, the launcher's own start) answers token for token as the baseline, 6 of 6 prompts, 128 of 128 tokens each (campaign ds41-iq1s, `x3check/ra1` with patch 0037 and `x3check/rs1` with 0037 and 0038, against `baseline/llama-vulkan`). The hint changes when pages are read, not a value.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token; KL does not apply, because no value changes (the hint moves when the pages are read, not what is computed)
- **Needs.** `experts_on_cpu`
- **Not with.** `readahead`
- **Values** (each is an arm, named as shown):
  - `readahead_on`: `{"options": {"expert_readahead": true}}`
- **History on this machine.** DeepSeek-V4.1-Flash-1214 UD-IQ1_S, llama-vulkan, 524288, `--n-cpu-moe 36 -nr`, experts beyond the RAM, campaign ds41-iq1s series s1, A-B-B-A of 2026-12-16 (ten unseen 256-token and ten unseen 512-token requests, medians): 3.5/3.8 -> 5.5/5.0 tok/s (u2, +43.7 %) and 3.5/3.3 -> 5.2/4.7 (u5, +45.3 %). Series s2 (2026-12-16) added patch 0038 (the three projections of a layer hinted together): u2 +0.9 % (no difference measured), u5 +9.9 % (faster) over 0037 alone. Never measured with the experts in RAM, where the hint should cost syscalls and gain nothing.
- **Source.** scripts/llama-patches/0037-ggml-cpu-GGML_CPU_MOE_WILLNEED-1-asks-the-kernel-to-.patch, 0038-ggml-cpu-the-first-mul_mat_id-of-a-MoE-layer-reads-t.patch; docs/multi-engine.md ('Experts beyond the RAM'); firemine/engines/llama.py (the variable).

### short_ubatch_off

Engines: `llama-vulkan`, `llama-hip`. Class: **rounding**. Numerics: a sentence (below).

- **What.** Turns the larger steps of a prompt off, option `short_ubatch` with an empty text: `LLAMA_UBATCH_SHORT` (llama.cpp patch 0048) is not set, and a prompt is read in steps of `-ub` tokens at any length. The matrix gives a start with experts on the host the steps whose compute buffers fit what `-ub` reserves for the whole context, while so few cells are in use; the arm is the same row without them.
- **Cost it acts on.** Prompt reading speed where a step has a fixed cost, as the copy of the experts that it uses from the host; a decode has the same steps with and without it. It depends on the experts the host holds: with more tokens a step each expert is copied fewer times. It acts at a filled context: the prompts of u2 and u5 (75 to 100 tokens) are one step either way, and only w4 and cc show it.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Measured 2026-12-29: the engine with `2048:131072` at `-ub 512` answers as the engine without the patch at `-ub 2048`, 4 of 4 prompts (`~/.cache/firemine/deepseek41-2026-12-15/quick`, x4-short against x-pinned): the same step gives the same bits. Another step than the base's groups the tokens in another way, as `-ub` does (`ubatch`).
- **Numerics.** the gate reads every prompt of its set in one step with and without them, and reads a longer one only for an arm whose steps are wider than its base's: this arm's are narrower, so it would score the base's own numbers. What the larger steps do to the numbers is what `short_ubatch` measures with `kl`
- **Needs.** `short_ubatch`
- **Values** (each is an arm, named as shown):
  - `short_ubatch_off`: `{"options": {"short_ubatch": ""}}`
- **History on this machine.** Never measured as an arm of its own. With the steps on, and the reader of the experts that came with them (patches 0047 to 0052), DeepSeek-V4.1-Flash UD-IQ1_S at 524288 tokens on 2026-12-29: six turns of an agent session 185.0 and 183.2 s against 443.7 and 478.7 s without all of it; u2 (Italian prose) 10.7/10.8 -> 12.1/12.1 tok/s (+12.3 %, faster), u5 (code) 10.3/10.4 -> 11.8/11.7 (+13.5 %, faster); worst runs 9.9 and 9.9 before, 10.1 and 11.1 after (series s3 of ds41-iq1s).
- **Source.** scripts/llama-patches/0048-llama-LLAMA_UBATCH_SHORT-reads-a-prompt-in-larger-st.patch; docs/multi-engine.md (start option `short_ubatch`); firemine/matrix.py (`llama_steps`); firemine/engines/llama.py (the variable).

### moe_cache

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** An expert cache in VRAM for a base that has none, in the room of the layers that the base keeps on the card: option `moe_cache_mib` (`--moe-cache-mib`) with the size that the matrix's plan for a cache gives at the base's context (`cache_room_mib` of the row). The matrix makes the row again for it: the experts of every trunk block stay in host RAM and the cache takes the VRAM that they leave. `mcache` has no share of the misses for the CPU (each is uploaded and computed on the card), `mcache_cs09` gives the CPU nine tenths of them (`--moe-cache-cpu-share 0.9`).
- **Cost it acts on.** The share of the host-resident experts that is computed on the GPU, for the same VRAM: the cache holds the experts that are asked for most, of any layer, where the plan kept every expert of a few layers. It depends on the experts the host holds: it caches those that live in RAM or on the disk. A base that has a cache already (the matrix plans one when it is useful) is not tried with another (`moe_nocache` is its control), and a build whose llama-server does not take `--moe-cache-mib` refuses the option, so the values are left out with the adapter's words.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Inferred: with the default `--moe-cache-cpu-share 0` every expert of a cached layer is computed on the device (hits from the slots, misses uploaded and computed there; llama.cpp's src/llama-moe-cache.cpp:185-186 and :913-914), where the CPU computed it before: another unit and another order of the sums, the change `moe_cpu` makes for one layer, here for all the host layers. The KL gate judges it (`ref_tool` takes `--moe-cache-mib` and `--moe-cache-cpu-share`).
- **Numerics.** `kl`
- **Needs.** `experts_on_cpu`, `cache_room`
- **Not with.** `cache`
- **Values** (each is an arm, named as shown):
  - `mcache`: `{"options": {"moe_cache_mib": {"row": "cache_room_mib"}}}`
  - `mcache_cs09`: `{"options": {"moe_cache_mib": {"row": "cache_room_mib"}, "moe_cache_cpu_share": 0.9}}`
- **History on this machine.** HIP, Qwen3.6 35B, the experts of 4 layers on the CPU, drafts of 2, a cache of 1024 MiB: quick 159.3 against 136.4 to 141.5, real 154.7 against 137.7 to 139.1, edit 175.3 against 156.6 (+12 %), VRAM 22585 against 21562 MiB; not adopted, because it takes the same VRAM as the whole model, which gives +47 %. llama-vulkan, DeepSeek-V4.1-Flash UD-IQ1_S at 524288 tokens with its experts read from the NVMe disk, 2026-12-28, before the universal queue: four pairs of single runs by hand, 36 layers of experts on the host against all 40 with a cache of 12000 MiB and a share of 0.9 for the CPU, 3 to 17 % less time a token in each pair, no verdict (docs/amd-rdna3.md). The first pin's cache is the early one, which a start has only when it asks for it; the second build's is planned by the matrix (docs/multi-engine.md, "The expert cache"): on Mistral 5 Nano with HIP the plan is the cache, the pinned load, a CPU share and 14 threads.
- **Source.** docs/amd-rdna3.md ("HIP", and the record of 2026-12-28); llama.cpp src/llama-moe-cache.cpp; firemine/matrix.py (`_llama_cache_room`).

### moe_nocache

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** The base without its expert cache, option `moe_cache_mib` 0: the matrix makes the whole-layers row again (`--n-cpu-moe N` for the fewest first layers that fit) and the cache's VRAM is the layers' again.
- **Cost it acts on.** The cache against whole layers on the card: what the cache buys, and the control of the arm that was planned. It depends on the experts the host holds: the cache serves those that live in RAM.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Inferred: the experts that the cache computed on the device are computed on the CPU again (the sums of another unit, in another order). The KL gate judges it.
- **Numerics.** `kl`
- **Needs.** `cache`
- **Values** (each is an arm, named as shown):
  - `nocache`: `{"options": {"moe_cache_mib": 0}}`
- **History on this machine.** Never run. The cache was explored on Mistral 5 Nano with llama-next-hip (+54 % decode over the whole-layers plan, `--moe-cache-mib 8000`, three prompts; docs/multi-engine.md, "The expert cache"): this arm is that comparison made by the screen, with the matrix's own plan on both sides.
- **Source.** firemine/matrix.py (`_llama_plan`: a cache of 0 asked for is no cache, the whole-layers plan stands); firemine/engines/llama.py (`moe_cache_mib`, `plan_request`); docs/multi-engine.md, "The expert cache".

### cpu_pin

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** One worker on each physical core, none moved between the two CCDs or doubled on an SMT pair: `-Cr 0-15 --cpu-strict 1` (CPUs 0 to 15 are the first thread of each of the 9950X's 16 cores and 16 to 31 their SMT siblings, `lscpu -e`; the batch threads take the generation's mask and strictness unless given). Only with experts on the CPU.
- **Cost it acts on.** The CPU's share of a token: the scheduler may move a worker between cores and CCDs, and two workers may share one core's two threads, so a barrier waits for the slower one. It depends on the experts the host holds: the workers it pins compute them, so it is heard only for a campaign whose share of layers with their experts in RAM is close.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Inferred: where a worker runs does not change what it computes.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token
- **Needs.** `experts_on_cpu`
- **Values** (each is an arm, named as shown):
  - `pin16`: `{"extra_argv": ["-Cr", "0-15", "--cpu-strict", "1"]}`
- **History on this machine.** Never run. The CPU numbering is this machine's (`lscpu -e`), so the arm is for this machine only.
- **Source.** ~/.cache/firemine/llama.cpp-next/common/arg.cpp:1540-1556 (`-Cr`, `--cpu-strict`) and common/common.cpp:309-331 (`postprocess_cpu_params`: the batch parameters copy the generation's).

### poll

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** How long a CPU worker spins before it sleeps while it waits for work, `--poll 0` (sleeps at once) or `--poll 100` (spins most of the time); the default is 50. Only with experts on the CPU.
- **Cost it acts on.** The wake-up latency of the workers against the cores they hold busy: a CPU expert layer starts and ends 23 times a token with GPU work in between, so the spin length sets the cost of each start. It depends on the experts the host holds: the workers wake for each layer of them, so it is heard only for a campaign whose share of layers with their experts in RAM is close.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Inferred: it changes when a worker runs, not what it computes.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token
- **Needs.** `experts_on_cpu`
- **Values** (each is an arm, named as shown):
  - `poll0`: `{"extra_argv": ["--poll", "0"]}`
  - `poll100`: `{"extra_argv": ["--poll", "100"]}`
- **History on this machine.** Never run on this machine. The default in the pin is 50.
- **Source.** ~/.cache/firemine/llama.cpp-next/common/arg.cpp:1567 (`--poll <0...100>`) and common/common.h:84 (`poll = 50`).

### ub_moe

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** A larger physical batch with the experts of more layers on the CPU to pay for it: `-ub 1024` and 2 layers more (`ub1024p2`), `-ub 2048` and 6 layers more (`ub2048p6`). Each arm is both changes: the plan for a larger `-ub` alone would choose the layers itself, and the arm names its own count so that what pays for the batch is the report's estimate, which the matrix refuses when it falls short. For a base whose plan has no expert cache: with the cache (the plan of Mistral 5 Nano since the cache is planned) the cache pays, and the knob is `ub_cache`.
- **Cost it acts on.** Prompt reading against decode and VRAM. A prompt uploads the experts it uses once per ubatch, so a larger ubatch reads faster when the upload is the limit; the compute buffers grow with it, and the lightning indexer's scores are 4 bytes a cached token per ubatch row (2.0, 4.0 and 8.0 GiB at 512, 1024 and 2048 for 1,048,576 tokens), which the extra layers must make room for (about 1.2 GiB of experts a layer on average). Decode may lose a little (assumed -3 % and -9 %): the user decides, the screen only measures. It depends on the experts the host holds: it moves the count that the share is made of, and a prompt uploads them once per ubatch. It acts at a filled context: it is the width of the batches that read a prompt, and every prompt of the screen's judges (u2, u5) is 75 to 100 tokens, where it cannot show; only w4 (about 89,500 tokens) or cc fill a context. The matrix plans the `-ub` of an arm and the layers it asks for: an arm whose layers are fewer than its plan needs at that `-ub` is refused before it starts (the gate `host_layers`, with the plan's own count), so the two numbers of layers here are the report's estimate and the matrix is the judge of them.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Inferred, not measured: the batch width changes the order of summation in prompt processing, and a layer's experts move from the card to the CPU.
- **Numerics.** `kl`
- **Needs.** `experts_on_cpu`
- **Not with.** `cache`
- **Values** (each is an arm, named as shown):
  - `ub1024p2`: `{"options": {"ubatch": 1024, "cpu_moe_layers": {"row_delta": 2}}}`
  - `ub2048p6`: `{"options": {"ubatch": 2048, "cpu_moe_layers": {"row_delta": 6}}}`
- **History on this machine.** Never run. Prompt reading with experts on the CPU, Qwen4 Q8 on llama-vulkan, 1,048,576 tokens, `-ub 128`: 92.1 tok/s (lab run `qwen4-2026-12-04/runs/E-q8h-1m-fit`), about the time of a PCIe 4.0 upload of the used experts for every ubatch of 32 tokens or more. The gains for Mistral 5 Nano are assumed in the report of 2026-12-18: 390 to about 790 tok/s at 1024 and about 1570 at 2048. The decode verdict does not see prompt reading: judge on the prompt-reading table of RESULT.md (`w4`).
- **Source.** ~/.cache/firemine/llama.cpp-next/docs/moe-cache.md (`once per ubatch, so a larger ubatch is faster`); docs/multi-engine.md (`Memory of nemochonk`); docs/amd-rdna3.md.

### ub_cache

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** A larger physical batch paid for with the expert cache: `-ub 1024` and 2048 MiB less cache (`ub1024c2`), `-ub 2048` and 6144 MiB less (`ub2048c6`). Each arm is both changes: the plan for a larger `-ub` alone would take the cache it needs from the cache itself, and the arm names how much it gives up, which the matrix refuses when it is more than the card leaves (`expert_cache_tight`). For a base that has a cache.
- **Cost it acts on.** Prompt reading against decode and cache. A prompt uploads the experts it uses once per ubatch, so a larger ubatch reads faster when the upload is the limit; the compute buffers grow with it, and the lightning indexer's scores are 4 bytes a cached token per ubatch row (2.0, 4.0 and 8.0 GiB at 512, 1024 and 2048 for 1,048,576 tokens, which is what the two numbers of MiB are made from: the plan counts 512), so the cache gives up the difference, 2 and 6 GiB at that context (half of it at 524288 tokens: the arm then gives up more than it needs). Decode may lose a little to the smaller cache: the user decides, the screen only measures. It depends on the experts the host holds: the cache serves them, and a prompt uploads them once per ubatch. It acts at a filled context: it is the width of the batches that read a prompt, and every prompt of the screen's judges (u2, u5) is 75 to 100 tokens, where it cannot show; only w4 (about 89,500 tokens) or cc fill a context.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Inferred, not measured: the batch width changes the order of summation in prompt processing, and a smaller cache moves experts from the card to the CPU.
- **Numerics.** `kl`
- **Needs.** `cache`
- **Values** (each is an arm, named as shown):
  - `ub1024c2`: `{"options": {"ubatch": 1024, "moe_cache_mib": {"row_delta": -2048}}}`
  - `ub2048c6`: `{"options": {"ubatch": 2048, "moe_cache_mib": {"row_delta": -6144}}}`
- **History on this machine.** Never run. The sizes are the report of 2026-12-18's for Mistral 5 Nano (`ub_moe`): prompt reading assumed at 390 to about 790 tok/s at 1024 and about 1570 at 2048, from the upload of the used experts for every ubatch of 32 tokens or more (lab run `qwen4-2026-12-04/runs/E-q8h-1m-fit`: 92.1 tok/s at `-ub 128` with experts in RAM). The decode verdict does not see prompt reading: judge on the prompt-reading table of RESULT.md (`w4`).
- **Source.** ~/.cache/firemine/llama.cpp-next/docs/moe-cache.md (`once per ubatch, so a larger ubatch is faster`); docs/multi-engine.md (`Memory of nemochonk`, "The expert cache"); firemine/matrix.py (`_llama_cache_plan`: the cache is what is left of the VRAM).

### moe_cache_hip

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **rounding**. Numerics: `kl`.

- **What.** The share of the cache's misses that the CPU computes on HIP, option `moe_cache_cpu_share` (`--moe-cache-cpu-share`): 0 (the card computes them all) and 0.5, in place of the matrix's 0.9. Only for a HIP build whose base has a cache and the pinned load.
- **Cost it acts on.** The cache's misses: the card uploads the experts it needs and computes them, or the CPU reads them from the pinned RAM and computes them while the card uploads the others. It helps when the CPU reads the RAM faster than the link uploads; it needs threads that leave 2 CPUs free (the plan passes `-t 14`). It depends on the experts the host holds: it is the share of those that miss.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Inferred: a missed expert is multiplied on the CPU or on the card, so the sums are those of another unit. The KL gate judges it (`ref_tool` takes `--moe-cache-cpu-share`).
- **Numerics.** `kl`
- **Needs.** `hip`, `cache`, `pinned`
- **Values** (each is an arm, named as shown):
  - `mc_cs0`: `{"options": {"moe_cache_cpu_share": 0.0}}`
  - `mc_cs05`: `{"options": {"moe_cache_cpu_share": 0.5}}`
- **History on this machine.** Never run on this machine with a share of the pinned experts. The matrix's 0.9 is upstream's: `scripts/moe-cache-tune.py` of the second llama.cpp measures the share in 6 starts. HIP, Qwen3.6 35B, the experts of 4 layers on the CPU, drafts of 2, `--moe-cache-mib 1024` only (no share): +12 % on edits.
- **Source.** ~/.cache/firemine/llama.cpp-next/docs/moe-cache.md; common/arg.cpp:2799-2820 (`--moe-cache-mib`, `--moe-cache-cpu-share`); firemine/matrix.py (`llama_cache_cpu_share`, `_llama_cache_plan`: the share is planned for HIP in the pinned load mode).

### hip_pinned_xfer

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Stops ROCclr from locking the server's pageable copies in place on a HIP build: `GPU_PINNED_MIN_XFER_SIZE=1048576` (MiB). Unset, the runtime's own limit is 1 MiB, so every copy of 1 MiB or more between the card and an ordinary (not pinned) host buffer is locked in place, in 32 MiB pieces; at 1048576 nothing is locked and the runtime stages the copy. The Strata engines set it and the llama.cpp HIP builds do not. The arm is the base itself when the configured environment (`llama.<engine>.env`) already sets it, and the screen leaves it out then.
- **Cost it acts on.** The copies of the conversation state between the card and ordinary host memory: the checkpoints of the speculative drafts and of the context, and the prompt cache's entries (164 to 175 MiB each on Mistral 5 Nano). Locked in place, each costs a KFD range for every 32 MiB and, when it is freed while still locked, a pause of the driver that evicts and restores every queue of the engine; staged, it costs a copy through the runtime's own buffer. Which of the two is faster for llama.cpp is not known.
- **Why this class.** Inferred: the same bytes are copied either way, locked in place or staged through the runtime's buffer, so no kernel and no order of summation changes.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token
- **Needs.** `hip`
- **Values** (each is an arm, named as shown):
  - `pinned_xfer`: `{"env": {"GPU_PINNED_MIN_XFER_SIZE": "1048576"}}`
- **History on this machine.** Never run on llama.cpp: every HIP start that was measured there (Mistral 5 Nano on llama-next-hip, 42 to 54 tok/s in exploration) ran with the variable unset, and the launcher does not set it for a llama.cpp build, so no number for it exists on llama.cpp. Under Strata (gap workload of 46 to 49 requests an arm, the conversation cache's copies of 112 MiB): 55 to 57 queue evictions of 10 to 50 ms unset against 1 in 48 set, 27 of 28 requests with a driver pause against 0 of 28 on 2026-11-12, decode +1.0 % median paired (worst -6.9 %), request time -0.8 % (docs/amd-rdna3.md, "KFD queue evictions under Strata"). An arm of this knob shows what the variable does to speed only: `seriesresult.paused` counts a pause from a line of the engine's log, which llama.cpp does not print.
- **Source.** ROCclr `rocclr/device/rocm/rocsettings.cpp:60-61` (unset means 1 MiB) and `rocblit.cpp:645` (the 32 MiB pieces), as read for docs/amd-rdna3.md, "KFD queue evictions under Strata"; docs/optimizations.md (the row of `GPU_PINNED_MIN_XFER_SIZE=1048576`: llama.cpp HIP was not tried); ~/.cache/firemine/llama.cpp-next `ggml/src/ggml-cuda/ggml-cuda.cu:1205-1211` (`get_tensor`: a plain `cudaMemcpyAsync` into the caller's buffer, a hipMemcpyAsync on HIP) and `:1189-1201` (`set_tensor`: staged by llama.cpp itself from 128 MiB up on HIP, a plain copy below), `tools/server/server-context.cpp:387` and `common/common.cpp:2931-2983` (the state that is copied out and in: the prompt cache's entries and the speculative checkpoints); firemine/engines/strata.py `ENV` (the Strata engines' setting).

### vk_xfer

Engines: `llama-vulkan`, `llama-hip`, `llama-next-vulkan`, `llama-next-hip`, `llama-fm-vulkan`, `llama-fm-hip`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Sends the Vulkan backend's asynchronous uploads to the transfer queue (SDMA) while the graphics queue stays on: `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1`. Run it last: it touches the SDMA path.
- **Cost it acts on.** Where a prompt's uploads of the experts go, so that they do not wait behind compute. The pinned build sends async uploads to the transfer queue only when the graphics queue is off (`prefers_transfer_queue`); the variable asks for it with the graphics queue kept, which is worth +17.5 % of decode on Qwen3.6.
- **Why this class.** Inferred: the same data on another queue.
- **Numerics.** not asked: a bitwise class is decided by the exactness probe (`overgear exact`), which compares the answers token for token
- **Needs.** `vulkan`
- **Values** (each is an arm, named as shown):
  - `xfer`: `{"env": {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"}}`
- **History on this machine.** Never run on this machine. The SDMA path has aborted before (ROCr SDMA abort, the GPU stability notes of 2026-11-12): hence last, and judged on the prompt-reading table (`w4`).
- **Source.** ~/.cache/firemine/llama.cpp-next/ggml/src/ggml-vulkan/ggml-vulkan.cpp:6252-6266 (the variable is read by its presence: `getenv(...) != nullptr`).

## strata-q4

| id | class | numerics | values | needs | not with |
|---|---|---|---|---|---|
| `adapt_swaps` | rounding | `kl` | `swaps12`, `swaps48` | resident |  |
| `pcie_direct` | bitwise | sentence | `pcie_direct` |  |  |
| `fuse_wait` | bitwise | sentence | `fuse_wait` |  |  |
| `fuse_hits` | bitwise | sentence | `fuse_hits` |  |  |
| `lookahead_off` | bitwise | sentence | `lookahead_off` |  |  |
| `gdn_split_off` | bitwise | sentence | `gdn_split_off` |  |  |
| `no_mmvq_rows2` | bitwise | sentence | `no_mmvq_rows2` |  |  |
| `adapt_overlap` | changes | `kl` | `adapt_overlap` | arena |  |
| `q4_spec` | rounding | `kl` | `q4spec2`, `q4spec6` |  |  |
| `spec_min_p` | rounding | `kl` | `minp03`, `minp07` |  | dflash2 |
| `draft_conf` | rounding | `kl` | `conf04`, `conf06` | dflash2 |  |
| `prefill` | rounding | `kl` | `prefill2048`, `prefill8192` |  |  |
| `kv_fp16` | changes | `kl` | `kv_fp16` |  |  |

### adapt_swaps

Engines: `strata-q4`. Class: **rounding**. Numerics: `kl`.

- **What.** How many experts the adaptive tier swaps per round, `--adapt-swaps N` in the engine's arguments: 12 or 48 (the launcher passes 24 in the resident mode with either drafter, which these come after; the engine's default is 96).
- **Cost it acts on.** The swap volume per adapt round: the GPU-reach wait against the hit rate. Each swap adds a copy-back and a copy-in, about 0.11 to 0.13 ms in the wait.
- **Why this class.** Inferred: placement only (which experts sit in VRAM). It cannot be checked bitwise: the reproducible mode fixes it at 0.
- **Numerics.** `kl`
- **Needs.** `resident`
- **Values** (each is an arm, named as shown):
  - `swaps12`: `{"config_patch": {"strata_q4": {"extra_args": ["--adapt-swaps", "12"]}}}`
  - `swaps48`: `{"config_patch": {"strata_q4": {"extra_args": ["--adapt-swaps", "48"]}}}`
- **History on this machine.** The lab, resident mode with DFlash2: 48 against 96, w5 167.7 -> 177.8 and u5 155.0 -> 160.8 tok/s. overgear's campaign qwen4-q8-1m (2026-12-08, 1,048,576 tokens, A-B-B-A): with MTP, 24 against 96 u5 127.7 -> 136.6 tok/s (+7.0 %), u2 and w4 no difference (c1); with DFlash2, 24 against 48 w5 182.1 -> 193.7 (+6.4 %), u5 and w4 no difference (c6). 24 became the launcher's value on 2026-12-09. 12 was never run.
- **Source.** docs/amd-rdna3.md (the resident mode, step 2); ~/.cache/firemine/qwen4-2026-12-04/speed/STEP2.md; firemine/engines/strata_q4.py:92 (ADAPT_SWAPS); ~/.cache/firemine/overgear/qwen4-q8-1m/series/c1-swaps24 and c6-df2-swaps24; ~/.cache/firemine/strata-q4/engine/src/program/generate.cpp:1115 (the default 96) and :4447 (the option; the numbers are those of the pinned checkout, v0.2.31).

### pcie_direct

Engines: `strata-q4`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Takes the missed experts over the PCIe link with the direct mode, `--pcie-mode direct` (the engine's default is auto).
- **Cost it acts on.** The cost of a missed expert (the PCIe transfer path).
- **Why this class.** Inferred: placement of a transfer, the same bytes. Claimed, never checked on Qwen4.
- **Numerics.** not asked: a bitwise class is claimed, not probed (a Strata engine has no exactness probe: its answers differ run to run outside the reproducible mode), and `overgear numerics` can check the claim only with a fixed share on both sides. Its reproducible mode passes `--pcie-frac 0`, which empties the share of the misses that the link carries (the engine says `always none at pcie_frac 0`, and a given `--pcie-frac` also turns PcieAuto off), so an arm that differs from the base in `--pcie-mode` alone has nothing to move and would read exactly 0 whatever direct mode does: `overgear numerics` refuses such a pair before anything runs, because its pass would say nothing of the mode. Give the base and the arm the same `--pcie-frac 0.15` in the `extra_args` of their `config_patch` (an arm's own flags win over the mode's); the arm must then read exactly 0 against the base (ratio 1.0), and a pass inside the absolute limits only says the change is small. In production PcieAuto sets a share that depends on timing, where direct mode does act
- **Values** (each is an arm, named as shown):
  - `pcie_direct`: `{"config_patch": {"strata_q4": {"extra_args": ["--pcie-mode", "direct"]}}}`
- **History on this machine.** Flash-Next: -0.41 ms a window, adopted there. None on Qwen4. `--pcie-frac` 0 pins the share to 0; on Flash-Next direct needed a pcie_frac of 0.15 or less.
- **Source.** ~/.cache/firemine/qwen4-2026-12-04/speed/LEVERS.json; ~/.cache/firemine/strata-q4/engine/src/program/generate.cpp:1073-1075 (`pcie_frac_auto`, `pcie_mode`), :4275 and :4287 (`--pcie-frac`, `--pcie-mode`) and engine/src/core/verify.cpp:3876 ("always none at pcie_frac 0"); firemine/engines/strata.py:78.

### fuse_wait

Engines: `strata-q4`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Fuses the wait nodes of the one-token and the window graphs, `STRATA_FUSE_WAIT=1` (on by default only for gfx12 on HIP, so off here).
- **Cost it acts on.** The GPU-reach wait of a window: graph nodes (0.9 to 1.7 microseconds each in production).
- **Why this class.** Claimed in the lab's LEVERS.json and never checked on Qwen4: reproducible-mode engine runs are the check.
- **Numerics.** not asked: a bitwise class is claimed, not probed (a Strata engine has no exactness probe: its answers differ run to run outside the reproducible mode), and `overgear numerics` run by hand on the arm checks the claim: it must read exactly 0 against the base in the reproducible mode (ratio 1.0); a pass inside the absolute limits only says the change is small
- **Values** (each is an arm, named as shown):
  - `fuse_wait`: `{"config_patch": {"strata_q4": {"env": {"STRATA_FUSE_WAIT": "1"}}}}`
- **History on this machine.** None on Qwen4.
- **Source.** ~/.cache/firemine/qwen4-2026-12-04/speed/PLAN-critic.md and LEVERS.json; the strata-q4 checkout's engine/src/core/verify.cpp:511, :527 and :537.

### fuse_hits

Engines: `strata-q4`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Fuses the VRAM-hit path, `STRATA_FUSE_HITS=1`.
- **Cost it acts on.** Graph nodes of the hit path.
- **Why this class.** Claimed in the lab's LEVERS.json and never checked on Qwen4.
- **Numerics.** not asked: a bitwise class is claimed, not probed (a Strata engine has no exactness probe: its answers differ run to run outside the reproducible mode), and `overgear numerics` run by hand on the arm checks the claim: it must read exactly 0 against the base in the reproducible mode (ratio 1.0); a pass inside the absolute limits only says the change is small
- **Values** (each is an arm, named as shown):
  - `fuse_hits`: `{"config_patch": {"strata_q4": {"env": {"STRATA_FUSE_HITS": "1"}}}}`
- **History on this machine.** None on Qwen4.
- **Source.** ~/.cache/firemine/qwen4-2026-12-04/speed/LEVERS.json; the strata-q4 checkout's engine/src/core/verify.cpp:555.

### lookahead_off

Engines: `strata-q4`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Turns the window loop's lookahead off, `STRATA_LOOKAHEAD=0`.
- **Cost it acts on.** Host work between windows.
- **Why this class.** Measured on Flash-Next: bit-identical in the reproducible mode. Not checked on Qwen4.
- **Numerics.** not asked: a bitwise class is claimed, not probed (a Strata engine has no exactness probe: its answers differ run to run outside the reproducible mode), and `overgear numerics` run by hand on the arm checks the claim: it must read exactly 0 against the base in the reproducible mode (ratio 1.0); a pass inside the absolute limits only says the change is small
- **Values** (each is an arm, named as shown):
  - `lookahead_off`: `{"config_patch": {"strata_q4": {"env": {"STRATA_LOOKAHEAD": "0"}}}}`
- **History on this machine.** Flash-Next: -0.64 ms a window. None on Qwen4.
- **Source.** ~/.cache/firemine/qwen4-2026-12-04/speed/LEVERS.json; ~/.cache/firemine/strata-q4/engine/src/program/generate.cpp:11293.

### gdn_split_off

Engines: `strata-q4`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Turns the gated-delta-net layer's launch split off, `STRATA_GDN_SPLIT=0` (on by default in the gfx11 list).
- **Cost it acts on.** Launches of the GDN layers.
- **Why this class.** Listed by the engine under its exact switches. Not checked on Qwen4.
- **Numerics.** not asked: a bitwise class is claimed, not probed (a Strata engine has no exactness probe: its answers differ run to run outside the reproducible mode), and `overgear numerics` run by hand on the arm checks the claim: it must read exactly 0 against the base in the reproducible mode (ratio 1.0); a pass inside the absolute limits only says the change is small
- **Values** (each is an arm, named as shown):
  - `gdn_split_off`: `{"config_patch": {"strata_q4": {"env": {"STRATA_GDN_SPLIT": "0"}}}}`
- **History on this machine.** Flash-Next: 0.45 to 0.63 ms, left out. None on Qwen4.
- **Source.** ~/.cache/firemine/qwen4-2026-12-04/speed/LEVERS.json.

### no_mmvq_rows2

Engines: `strata-q4`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Does not use the two-row MMVQ kernel, `STRATA_NO_MMVQ_ROWS2=1`.
- **Cost it acts on.** The mat-vec kernel the window's small batches use.
- **Why this class.** Claimed bitwise in the lab's plan. Not checked on Qwen4.
- **Numerics.** not asked: a bitwise class is claimed, not probed (a Strata engine has no exactness probe: its answers differ run to run outside the reproducible mode), and `overgear numerics` run by hand on the arm checks the claim: it must read exactly 0 against the base in the reproducible mode (ratio 1.0); a pass inside the absolute limits only says the change is small
- **Values** (each is an arm, named as shown):
  - `no_mmvq_rows2`: `{"config_patch": {"strata_q4": {"env": {"STRATA_NO_MMVQ_ROWS2": "1"}}}}`
- **History on this machine.** Flash-Next: -0.55 ms on the fork, on upstream -0.06 +/- 0.12 (no difference). None on Qwen4.
- **Source.** ~/.cache/firemine/qwen4-2026-12-04/speed/LEVERS.json; the strata-q4 checkout's engine/src/kernels/cuda/native_mmvq.cu:1395 and :1699.

### adapt_overlap

Engines: `strata-q4`. Class: **changes**. Numerics: `kl`.

- **What.** Overlaps the adaptive tier's work with the window, `STRATA_ADAPT_OVERLAP=1`. It excludes `--adapt-async` and `STRATA_VERIFY_DEVICE_HITS`, and the resident mode refuses it unless `STRATA_ADAPT_OVERLAP_RESIDENT=1`, so it is for the arena.
- **Cost it acts on.** The adapt wait (about 2.5 ms a window), by another mechanism than the async tier.
- **Why this class.** Claimed token-exact, but it failed on 1 of 3 prompts in the reproducible mode (wx_italiano, token 6, a 0.6 nat shift) and was not investigated.
- **Numerics.** `kl`
- **Needs.** `arena`
- **Values** (each is an arm, named as shown):
  - `adapt_overlap`: `{"config_patch": {"strata_q4": {"env": {"STRATA_ADAPT_OVERLAP": "1"}}}}`
- **History on this machine.** DFlash2 w5 +5.2 %, u5 +5.4 %; u5 133.64 is below the baseline's 134.53. The async tier was kept on the tie-break.
- **Source.** ~/.cache/firemine/qwen4-2026-12-04/speed/STEP1.md; ~/.cache/firemine/strata-q4/engine/src/program/generate.cpp:15592-15599 and :15666-15671.

### q4_spec

Engines: `strata-q4`. Class: **rounding**. Numerics: `kl`.

- **What.** The verify window of the drafter, option `spec` (`--spec N`): 2 or 6 (the launcher uses 4 with the MTP layer and 8 with DFlash2).
- **Cost it acts on.** Tokens per window against the window's cost.
- **Why this class.** Lossless at greedy by construction, but the window's width picks the MoE kernel path: windows of 5 to 9 rows take the f16 matrix-core path, which the KL windows used so far (one row) did not cover.
- **Numerics.** `kl`
- **Values** (each is an arm, named as shown):
  - `q4spec2`: `{"options": {"spec": 2}}`
  - `q4spec6`: `{"options": {"spec": 6}}`
- **History on this machine.** DFlash2 with `--spec 4` gave 146 against 166 tok/s on code (with 8); `--spec 6` gave no gain on Flash-Next's MTP drafter and was not rerun on Qwen4. The matrix does not size the window, so it stays a start option: it takes the configured `spec` into the drafting record (firemine/matrix.py:697-698, from firemine/httpd.py:148) and copies it into the row's `spec` (matrix.py:722, 811), and no gate, cache room or estimate of strata-q4 reads it.
- **Source.** docs/amd-rdna3.md (DFlash2 on Qwen4); ~/.cache/firemine/qwen4-2026-12-04/speed/STEP0.md; firemine/engines/strata_q4.py:289-290.

### spec_min_p

Engines: `strata-q4`. Class: **rounding**. Numerics: `kl`.

- **What.** The MTP drafter's confidence floor, `--spec-min-p P` in the engine's arguments: 0.3 or 0.7 (the adapter's own 0.5 comes earlier and the engine takes the last of a repeated flag).
- **Cost it acts on.** Draft acceptance against the window's width.
- **Why this class.** Lossless at greedy by construction, as the spec knob.
- **Numerics.** `kl`
- **Not with.** `dflash2`
- **Values** (each is an arm, named as shown):
  - `minp03`: `{"config_patch": {"strata_q4": {"extra_args": ["--spec-min-p", "0.3"]}}}`
  - `minp07`: `{"config_patch": {"strata_q4": {"extra_args": ["--spec-min-p", "0.7"]}}}`
- **History on this machine.** 0.3 and 0.7 gave no gain on Flash-Next and were not rerun on Qwen4. At the default 0.5 on Qwen4: calibration 160.05 / 160.94 tok/s (all experts cached), Italian 133.3.
- **Source.** firemine/engines/strata_q4.py:80; ~/.cache/firemine/strata-q4/engine/src/program/generate.cpp:4281.

### draft_conf

Engines: `strata-q4`. Class: **rounding**. Numerics: `kl`.

- **What.** The DFlash2 drafter's confidence threshold, `--draft-conf C` in the engine's arguments: 0.4 or 0.6 (the adapter's 0.5 comes earlier and the engine takes the last of a repeated flag).
- **Cost it acts on.** Tokens per window on predictable text against wasted drafts.
- **Why this class.** Lossless at greedy by construction. The numerics of the 5 to 9 row windows are unchecked.
- **Numerics.** `kl`
- **Needs.** `dflash2`
- **Values** (each is an arm, named as shown):
  - `conf04`: `{"config_patch": {"strata_q4": {"extra_args": ["--draft-conf", "0.4"]}}}`
  - `conf06`: `{"config_patch": {"strata_q4": {"extra_args": ["--draft-conf", "0.6"]}}}`
- **History on this machine.** No value beat 0.5; 0.3 and 0.7 gave no gain on Flash-Next. Through the launcher at 1M with 0.5 (2026-12-06): code frozen 181.2, unseen 163.1 greedy, Italian 93.1.
- **Source.** docs/amd-rdna3.md (DFlash2 `--spec 8` and `--draft-conf` 0.3 / 0.7, no gain); firemine/engines/strata_q4.py:81-89, :402-407.

### prefill

Engines: `strata-q4`. Class: **rounding**. Numerics: `kl`.

- **What.** The prompt chunk, option `prefill` (`--prefill N`): 2048 or 8192 (the launcher's is 4096).
- **Cost it acts on.** Prompt reading speed against the compute buffer of a chunk. It acts at a filled context: a chunk is a share of the reading of a long prompt, and the prompts of u2 and u5 are shorter than one chunk, so only w4 or cc can show it.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Inferred: chunking changes the order of accumulation only in principle.
- **Numerics.** `kl`
- **Values** (each is an arm, named as shown):
  - `prefill2048`: `{"options": {"prefill": "2048"}}`
  - `prefill8192`: `{"options": {"prefill": "8192"}}`
- **History on this machine.** Not swept in the lab.
- **Source.** firemine/engines/strata_q4.py:78; ~/.cache/firemine/strata-q4/engine/src/program/generate.cpp:4218.

### kv_fp16

Engines: `strata-q4`. Class: **changes**. Numerics: `kl`.

- **What.** The K/V cache in fp16, `config_patch` `strata_q4.kv_type` (`--kv fp16`; the configured type is q4_0).
- **Cost it acts on.** K/V read bandwidth and VRAM: fp16 costs expert cache slots. It acts at a filled context: the K/V read bandwidth grows with the context, which only w4 or cc fill.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Measured on a Q8 file: Strata's continuation KL20 was 1.65 and 1.87 times llama.cpp Vulkan's, about two thirds of the excess coming from the q4_0 K/V (1.25 times with fp16 K/V).
- **Numerics.** `kl`
- **Values** (each is an arm, named as shown):
  - `kv_fp16`: `{"config_patch": {"strata_q4": {"kv_type": "fp16"}}}`
- **History on this machine.** Int8 K/V gave no gain on Flash-Next. Not measured on Qwen4 in the lab. It goes through `config_patch` and not through the start option `kv` because the matrix sizes the K/V from the adapter's configured `kv_type` (firemine/httpd.py:147 hands `q4.kv_type` to the matrix, firemine/matrix.py:706 reads it): with the option the arm would be judged on the configured q4_0 K/V, and an fp16 arm that does not fit the context would not be left out when the screen is planned. An arm that sets the option `kv` is refused (`overgear.arms.check_spec`).
- **Source.** docs/amd-rdna3.md; ~/.cache/firemine/strata-q4/engine/src/program/generate.cpp:4124.

## strata-inkling

| id | class | numerics | values | needs | not with |
|---|---|---|---|---|---|
| `drafter_off` | bitwise | sentence | `drafter_off` |  |  |

### drafter_off

Engines: `strata-inkling`. Class: **bitwise**. Numerics: a sentence (below).

- **What.** Turns the DFlash 2 drafter off, option `drafter` `off` (`--draft off`).
- **Cost it acts on.** Tokens per window on predictable text against the drafter's cost.
- **Why this class.** Measured: the answers are byte-identical to `--draft off` (the drafter is lossless).
- **Numerics.** numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW
- **Values** (each is an arm, named as shown):
  - `drafter_off`: `{"options": {"drafter": "off"}}`
- **History on this machine.** The drafter's gain: prose 94.6 to 95.0 against 101.8 off (Italian prose 7 % slower), code 151.4 to 153.6 against 99.4, edit 139.0 to 143.7 against 103.0, refusal 111.8 against 101.7, counting 192.1 against 99.7; the quick suite 107.6 with it against 113.0 without (v0.2.21). Without a `dflash2.safetensors` beside the model the engine already runs `--draft off`, and then the arm is the base.
- **Source.** docs/multi-engine.md (Inkling); inkling2 ink_main.cpp:1049-1057 of the pinned checkout; firemine/engines/inkling.py:49.

## strata-nemochonk

| id | class | numerics | values | needs | not with |
|---|---|---|---|---|---|
| `cpu_threads` | rounding | sentence | `threads16`, `threads8` |  |  |
| `chunk` | rounding | sentence | `chunk256`, `chunk1024`, `chunk4096` |  |  |
| `mtp_depth` | rounding | sentence | `depth5`, `depth1` | drafts |  |
| `promote` | rounding | sentence | `promote0`, `promote8` |  |  |
| `elastic` | rounding | sentence | `elastic1` |  |  |
| `expert_heat` | rounding | sentence | `heat128`, `heat256`, `heat512` |  |  |
| `mtp_min_p` | rounding | sentence | `minp50`, `minp30`, `minp70` | drafts |  |
| `lookup` | rounding | sentence | `lookup3` | drafts |  |
| `cuda_graph` | rounding | sentence | `graph1` |  |  |

### cpu_threads

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The threads that compute the experts the card does not hold, `--cpu-threads N` (the launcher passes 12; the engine's own default picks the count itself).
- **Cost it acts on.** The CPU's share of a token: the experts that are in no VRAM slot are computed by AVX2 on these threads while the card computes the mixers, the shared expert and the hot experts. More threads shorten that share until the memory bandwidth of the host is the limit, and take the cores the launcher and the desktop use. It depends on the experts the host holds: the share of them that the card does not serve is what the CPU computes.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Why this class.** Argued from the source (nc_cpu_mxfp4.cpp:1170-1200 and 1352-1395): each thread sums its tiles into its own buffer and the buffers are added in thread order, and the tiles are handed out by an atomic counter, so the order of the float additions of an expert group's output changes with the count and between two runs of the same count. Not a bitwise knob.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Values** (each is an arm, named as shown):
  - `threads16`: `{"options": {"cpu_threads": 16}}`
  - `threads8`: `{"options": {"cpu_threads": 8}}`
- **History on this machine.** run-night1 of 2026-12-18 (--mtp 1, 1,048,576 tokens, 4096 and 16384 token prompts, two runs each): 16 threads decode 78.7, 84.5, 81.5, 79.5 and prompt reading 472.8, 797.1, 862.6, 844.4; 8 threads decode 78.6, 83.5, 78.2, 79.8 and prompt reading 308.2, 586.0, 652.4, 621.4; 12 threads (the base, run twice) decode 80.1, 88.4, 81.3, 85.5 and 83.1, 87.1, 81.4, 81.3, prompt reading 420.8, 750.7, 793.4, 763.6. 8 reads the prompt about 20 % slower, 16 reads it a little faster and decodes the same. The first run of a start is cold.
- **Source.** ~/.cache/firemine/overgear/lab/strata-nemochonk/run-night1/bench-thr16.log, bench-thr8.log, bench-base.log, bench-base2.log; engine/src/nemochonk/nc_cpu_mxfp4.cpp:1170-1200, 1352-1395 of 8014537d.

### chunk

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The tokens of a prompt that the engine reads together, `--chunk N` (the launcher passes 2048 since patch 0005; the engine alone picks 1024 on this card). The chunk's buffers take VRAM in proportion, which the matrix counts.
- **Cost it acts on.** The prompt path: a larger chunk keeps the GEMMs fuller and costs 276 KiB of VRAM a token of it with patch 0005 (the experts' slots: 196 a layer at 1024 and 192 at 2048 in the engine's logs); a smaller one gives VRAM back to the experts and reads the prompt in more steps. It acts at a filled context: the chunk shows on a long prompt, not on the 75 to 100 tokens that u2 and u5 send.
- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`.
- **Why this class.** Inferred: the prefill kernels, the recurrent layers' state update and the indexer's top-k run per chunk, so the batch of each product and the order of the sums change with the chunk. Not checked.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Values** (each is an arm, named as shown):
  - `chunk256`: `{"options": {"chunk": 256}}`
  - `chunk1024`: `{"options": {"chunk": 1024}}`
  - `chunk4096`: `{"options": {"chunk": 4096}}`
- **History on this machine.** run-night1 of 2026-12-18 (prompts of 4096 and 16384 tokens, two runs each): chunk 4096 read 328.0, 595.0, 638.1, 599.7 tok/s and decoded 74.7, 88.2, 81.7, 81.6; chunk 256 read 487.0, 617.5, 661.5, 643.5 and decoded 86.4, 95.1, 82.8, 83.5; the base read 420.8, 750.7, 793.4, 763.6 and decoded 80.1, 88.4, 81.3, 85.5. The larger chunk was never run past its noise (it leaves fewer expert slots: one start at 4096 had no log of its slots), and the smaller one decoded about 5 % faster in two of four runs. Run16 of 2026-12-19 (the engine's own `--bench` on a prompt of 16,384 tokens, the engine variant `nc-fn1` with its usual options, one arm each and so no verdict; the figures are in the Nano campaign's ledger of that day): chunk 1024 read 1,286, 1,247 and 1,239 tok/s in three repeats, chunk 2048 1,349, 1,291 and 1,262, chunk 4096 1,337, 1,329 and 1,287; a start at 2048 held 189 expert slots a layer against 195 at 1024 (`run16.out`). The engine with patch 0005, 2026-12-20 (its own `--bench`, one load each, the first and cold run left out): chunk 1024 read 16,384 tokens at 2,526 and 2,549 tok/s and 65,536 at 2,512 to 2,517, chunk 2048 at 2,753 and 2,792 and at 2,694 to 2,708 (+9 and +7 %), with 196 and 192 expert slots a layer. overgear's series read1 of 2026-12-21 ran the engine of 0005 at 2048 against the engine of 0001 to 0004 at 1024: prompts read +83.7 and +78.5 %, `faster`, the patch and the chunk together. The launcher passes 2048 since, so `chunk1024` measures the earlier default against it. A reading is what a chunk acts on, so the screen should judge the knob on `w4` and `cc`.
- **Source.** ~/.cache/firemine/overgear/lab/strata-nemochonk/run-night1/bench-chunk4k.log, bench-chunk256.log, bench-base.log; engine/src/nemochonk/nc_engine.cu:3433-3464 (the chunk it picks); ~/.cache/firemine/overgear/lab/work/explore/run16.out (the slots of the starts at 1024 and 2048); ~/.cache/firemine/overgear/lab/work/bench/f1024-12.log and f2048-12.log (the engine of 0005 at 1024 and 2048); ~/.cache/firemine/overgear/nemochonk-nano-95b-a7b-heretic-mxfp4-moe/series/read1/RESULT.md.

### mtp_depth

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The draft tokens a step, option `spec` (`--mtp-depth N`, 1 to 5; the launcher passes 3, the engine's own default): 1 and 5, as the value says, whatever the base asks for.
- **Cost it acts on.** The drafts' payoff against their cost: a deeper step verifies more tokens in one pass when the drafts are accepted (2.5 tokens a step at depth 3 on Mistral 5 Nano, 60 to 65 % accepted) and wastes more work when they are not. The matrix counts no VRAM for it.
- **Why this class.** Inferred: a verify batch of depth+1 tokens takes the engine's short-batch path (chunk of 6 or less, Q8 activations), which the one-token step and the prompt do not take in the same way, and an accepted draft is the token the verify pass computed. Not checked.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Needs.** `drafts`
- **Values** (each is an arm, named as shown):
  - `depth5`: `{"options": {"spec": 5}}`
  - `depth1`: `{"options": {"spec": 1}}`
- **History on this machine.** run-night1 of 2026-12-18 (MTP, adaptive on, prompts of 4096 and 16384 tokens, two runs each): depth 5 decoded 72.6, 87.1, 77.3, 83.1; depth 1 decoded 79.7, 82.3, 82.3, 83.1; depth 3 (the base) 80.1, 88.4, 81.3, 85.5 and 83.1, 87.1, 81.4, 81.3. Neither beat the base outside the noise (two runs a point, the machine's decode varies by 5 %).
- **Source.** ~/.cache/firemine/overgear/lab/strata-nemochonk/run-night1/bench-depth5.log, bench-depth1.log, bench-base.log; engine/src/nemochonk/nc_engine.hpp (mtp_depth, mtp_adaptive).

### promote

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** When a decoded token's missed expert is promoted into a VRAM slot, `--promote N` (the number of misses that make an expert hot; the engine's default and the launcher's is 3; 0 is a static placement: the experts the card holds at the start stay).
- **Cost it acts on.** The share of experts the card serves: a lower threshold promotes sooner and copies more over PCIe, a higher one or 0 keeps what the start put on the card. It depends on the experts the host holds: the share of them that the card does not serve is what the CPU computes. With `--expert-heat` on (the knob `expert_heat`), any value above 0 is the same: the rule of the heat lists the experts to move afresh at every call (`count_expert_heat` clears the list that the threshold made), so only `--promote 0`, which turns the heat's moves off as well, changes anything (source of the engine with patch 0003, nc_engine.cu:2645-2810 and 2942; the launcher's configuration carried `--promote 8` beside `--expert-heat 128` until 2026-12-21, and the proof run of `improve` that day did not try it, rightly).
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Ladder.** Flag `--promote`; values to try past the ends: beyond 16, 32, 64.
- **Why this class.** Argued from the source (nc_engine.cu:1357-1389, 2384-2470): the same expert is computed by the GPU kernel when it is in a slot and by the AVX2 kernel when it is not, in different arithmetic, so moving an expert changes the sum in the last bits. Not checked.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Values** (each is an arm, named as shown):
  - `promote0`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "0"]}}}`
  - `promote8`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}}`
- **History on this machine.** The engine's own benchmark reports the promotions: 2,500 to 4,700 a run at 3 (28 % of the experts in VRAM, hit rate 66 to 80 % in decode). Screen of 2026-12-19 (Mistral 5 Nano Heretic MXFP4_MOE at 1,048,576 tokens, against the default 3): `promote0` slower (u2 -26.3 %, u5 -40.6 %), `promote8` faster (u2 +4.4 %, u5 +4.3 %). 8 was the last value of the knob and the faster one, so the knob's ladder goes on past it (16, 32 and 64: `screen --again` makes those arms, named `promote16`, `promote32` and `promote64`). Series p16 of 2026-12-19, an A-B-B-A of 8 against 16, made by hand because the screen could not follow the knob: no difference measured on u2 (16 minus 8: -0.59 tok/s, -0.8 %) and u5 (-1.33 tok/s, -1.2 %), so 8 stayed the value; 16 and 32 against the default 3 were never run by the screen.
- **Source.** ~/.cache/firemine/overgear/lab/strata-nemochonk/run-bench1/bench-c-ctx1m-q4-mtp.log; engine/src/nemochonk/nc_engine.cu:1357-1389 and 2384-2470 of 8014537d.

### elastic

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The experts use the VRAM that the context does not fill yet, `--elastic 1 --kv-init N`: the K/V cache starts with N tokens of memory and takes 2 MiB chunks back from the experts as it grows.
- **Cost it acts on.** Nothing at a full context, where the experts hold what they hold without it; at the start of a conversation the card holds a third more experts a layer (194 in place of 144 on 24 GB at 1,048,576 tokens), so fewer are read from the RAM. A long context loses speed as it grows, down to the fixed layout's. It depends on the experts the host holds: only an expert that the card does not hold has something to gain from the slot.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Ladder.** Flag `--kv-init`; values to try past the ends: below 16384; beyond 65536, 131072.
- **Why this class.** The same experts are computed, more of them by the card's kernels than by the CPU's, whose sums differ in the last bits (the knob `promote`).
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Values** (each is an arm, named as shown):
  - `elastic1`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--elastic", "1", "--kv-init", "32768"]}}}`
- **History on this machine.** Explorations of 2026-12-19 on Mistral 5 Nano Heretic MXFP4_MOE at 1,048,576 tokens, one arm each and so no verdict: with the draft vocabulary and expert_heat, coding prompts of real use 107.5 to 113.3 tok/s, code 124.9 to 137.6, prose 79.8 to 81.3, a prompt of 78,000 tokens 71.1 to 74.6. The ladder of `--kv-init` is the context at which the start maps its K/V cache: 32,768 is the value of the catalog, and 16,384, 65,536 and 131,072 are the powers of two around it that `screen --again` makes as arms (`elastic16384`, `elastic65536`, `elastic131072`); none of them has been run.
- **Source.** scripts/strata-nemochonk-patches/0003-decode-with-experts-in-ram.patch (its note names the files).

### expert_heat

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** Which experts the card holds, `--expert-heat N`: those used most, a use counting half after N rows, in place of those used last (`--promote`). An expert moves in only when it is used more than twice as often as the coldest one, plus two.
- **Cost it acts on.** A move reads an expert from the RAM, writes it to a pinned buffer and the card reads it again: as much memory traffic as about three experts computed by the CPU. Too eager a rule (64 rows and no threshold) was slower than `--promote 8`. It depends on the experts the host holds: with all of them in VRAM nothing moves.
- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's.
- **Ladder.** Flag `--expert-heat`; values to try past the ends: below 64.
- **Why this class.** As `promote`: where an expert is computed changes the last bits.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Values** (each is an arm, named as shown):
  - `heat128`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--expert-heat", "128"]}}}`
  - `heat256`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--expert-heat", "256"]}}}`
  - `heat512`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--expert-heat", "512"]}}}`
- **History on this machine.** On a recorded trace of 16,397 rows (`overgear experts simulate`) the rule with 128 rows moves 7 % less memory than `--promote 8`. Explorations of 2026-12-19 on Mistral 5 Nano Heretic MXFP4_MOE at 1,048,576 tokens, one arm each and so no verdict: with the draft vocabulary, coding prompts of real use 96.7 to 107.5 tok/s, code 110.3 to 124.9 (of which the draft vocabulary alone 117.5), prose 78.9 to 79.8. The ladder is the half-lives that `overgear experts simulate` ranks (64, 128, 256 and 512 rows): the values of the catalog are 128, 256 and 512, and `screen --again` makes the arm `expert_heat64` below them. 64 has no figure of an arm on this machine: only the simulator ranks it, and its `cost` says an eager rule was slower than `--promote 8`.
- **Source.** scripts/strata-nemochonk-patches/0003-decode-with-experts-in-ram.patch (its note names the files).

### mtp_min_p

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** When the drafts of a step stop, `--mtp-min-p P` with a depth of 5: they go on while the product of their own probabilities is at least P, and there is none when the first is below it.
- **Cost it acts on.** Each draft costs a pass of the MTP block and a row of the verify pass. On code five in a row are often right; on prose most are rejected, and a sure drafter is right more often than the running average of `--mtp-adaptive` says.
- **Why this class.** As `mtp_depth`: the length of the verify window changes the kernels' order of additions.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Needs.** `drafts`
- **Values** (each is an arm, named as shown):
  - `minp50`: `{"options": {"spec": 5}, "config_patch": {"strata_nemochonk": {"extra_args": ["--mtp-min-p", "0.5"]}}}`
  - `minp30`: `{"options": {"spec": 5}, "config_patch": {"strata_nemochonk": {"extra_args": ["--mtp-min-p", "0.3"]}}}`
  - `minp70`: `{"options": {"spec": 5}, "config_patch": {"strata_nemochonk": {"extra_args": ["--mtp-min-p", "0.7"]}}}`
- **History on this machine.** Explorations of 2026-12-19 on Mistral 5 Nano Heretic MXFP4_MOE at 1,048,576 tokens, one arm each and so no verdict: 0.3 on prose 82.8 to 87.0 tok/s and on code 136.6 to 141.9; then 0.5 against 0.3: prose 89.0 and 86.5, code 146.4 and 145.7. 2026-12-30, after patch 0009 (a window of 1 to 6 tokens takes 10.1, 11.9, 14.5, 16.5, 18.5 and 19.4 ms, a draft 0.57): the 7,041 steps of an arm at 0.4, replayed with other values, give their most tokens a second at 0.6 to 0.7 on each of w4, u2, u5 and ccn (all together 147.6 at 0.7, 146.3 at 0.5 and 0.8, 143.6 at 0.9), and a rule that weighs each draft's chance against the time of its row gives 147.9: no rule for the end of a draft is worth a kernel's work here.
- **Source.** scripts/strata-nemochonk-patches/0003-decode-with-experts-in-ram.patch (its note names the files).

### lookup

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** Drafts copied from the text already in the context when its last tokens were seen before, `--lookup N` (N tokens must match); the engine's own switch, off by default.
- **Cost it acts on.** It costs nothing when nothing matches. It can only help where an answer repeats its prompt: code that is edited, a file that is written again.
- **Why this class.** As `mtp_depth`.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Needs.** `drafts`
- **Values** (each is an arm, named as shown):
  - `lookup3`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--lookup", "3"]}}}`
- **History on this machine.** Explorations of 2026-12-19 on Mistral 5 Nano Heretic MXFP4_MOE at 1,048,576 tokens, one arm each and so no verdict: 3 on code written from nothing gave no gain; on prompts that edit a file it was not tried.
- **Source.** engine/src/nemochonk/nc_main.cpp and nc_engine.cu of 8014537d.

### cuda_graph

Engines: `strata-nemochonk`. Class: **rounding**. Numerics: a sentence (below).

- **What.** The launches of a recurrent block recorded once and started as one graph, `--cuda-graph 1`; the engine's own switch, off by default.
- **Cost it acts on.** On CUDA a graph is one launch for the driver; on HIP the packets of its kernels are still written one by one and the card takes the same time from one to the next.
- **Why this class.** The same kernels with the same arguments.
- **Numerics.** not built as a gate of arms: the engine's server gives no distribution (it refuses `logprobs`), so `overgear numerics` has no row of the engine to judge an arm by; the arm is judged by `overgear.ncnumerics`, run as `scripts/overgear ncnumerics <slug> --arm <arm.json>` with the arm's own options: every position of 12 prompts that a CPU reference of the model does not force, on the path that reads a prompt and on the path that generates (the arm's own steps and drafts), and one prompt past 34,000 tokens against the engine's own reading, all from one load of the engine and made twice, against llama.cpp with the K/V cache at the arm's type (KL20, top-1 and confident flips, and the engine's own spread from run to run), and until it has been, the verdict of a speed series on this arm is not a clearance
- **Values** (each is an arm, named as shown):
  - `graph1`: `{"config_patch": {"strata_nemochonk": {"extra_args": ["--cuda-graph", "1"]}}}`
- **History on this machine.** Explorations of 2026-12-19 on Mistral 5 Nano Heretic MXFP4_MOE at 1,048,576 tokens, one arm each and so no verdict: twice, on two states of the engine: no difference (prose 89.2 against 89.0, code 148.6 against 146.4 the second time).
- **Source.** engine/src/nemochonk/nc_engine.cu of 8014537d (run_segment).

## strata

The `strata` engine (Flash-Next) has had no model since 2026-12-05, when the user deleted it, so there is no catalog for it: a catalog nobody can run is dead data. What was measured on it, the knobs that gave a gain and the ones that did not, is in docs/amd-rdna3.md (search for Flash-Next) and in engines/README.md.

## Left out of the catalog on purpose

A switch that a screen arm could not test by its name is not offered: its reason, so that nobody adds it again without the thing that was missing.

- `kv_draft`: the draft K/V type under an f16 target (`-ctkd`, `-ctvd`). Every base of this machine has a q4_0 target (the user's configuration), and the launcher already puts the draft K/V in the target's type; a draft type other than the target's is refused unless the target is f16 (`overgear.arms.DRAFT_KV_FLAGS`), so on every screen the knob was `needs kv_f16` and never made an arm. What was measured is in docs/amd-rdna3.md ("Second round: the Vulkan queue, the draft K/V, a smaller file").
- `lazy_off`: `-lzm off`. llama.cpp reads a tensor lazily only when its loader marks it and it is larger than 4 GiB (`llama_lazy_table_min_bytes`: the per-layer tables of deepseek41, gemma4, hy_v4_flash and qwen4exp), and every llama.cpp arm reads the whole model file through the page cache before it starts, so decode cannot see lazy reads: 5 of 5 arms on the five screens of 2026-12 were the base against the base. Where a table is lazy the flag replaces the matrix's plan, which holds none of it in RAM (`-lzm off` loads it: 105 GiB for DeepSeek-V4.1-Flash).
- `load_none`: `-lm none`. The matrix plans the load mode with the expert cache (`load_mode` of the row: `none` when the RAM holds the host experts pinned, else `mmap`), so on a base with a cache the arm is the base, and on one without a cache the pinned experts are RAM that no gate of the matrix counts for a flag. The start option `load_mode` is the way to ask for one (the `memory` gate counts what it pins, with a cache or without), and `moe_cache`, `moe_nocache` and `moe_cache_hip` are the arms of the cache.
- `shared_prefix`: strata-inkling's request-slot router with its shared prefix. The server turns it on only for a request that starts with system or developer messages, and every body that overgear sends is one user message, so the arm was the base on every workload; Inkling-2-Mini has had no model here since 2026-12-15.

## Refused

An arm cannot add these; `overgear.arms.check_additions` refuses them before anything starts (REFERENCE.md, Arm files).

### llama-server flags (`overgear.arms.REFUSED_LLAMA_FLAGS`)

- `-c`, `--ctx-size`: the context is options max_context, which must be the campaign's
- `-ub`, `--ubatch-size`: it is the start option ubatch: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put ubatch in `options`
- `-ngl`, `--n-gpu-layers`, `--gpu-layers`: it is the start option gpu_layers: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put gpu_layers in `options`
- `--n-cpu-moe`, `-ncmoe`: it is the start option cpu_moe_layers: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put cpu_moe_layers in `options`
- `-nr`, `--no-repack`: it is the start option no_repack: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put no_repack in `options`
- `--spec-type`, `--spec-draft-n-max`: it is the start option spec: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put spec in `options`
- `-md`, `--model-draft`, `-hf`, `-hfr`, `-hff`, `-hft`, `--hf-*`, `-hfd`, `-hfrd`, `--spec-draft-hf`, `-mu`, `--model-url`, `--spec-draft-model`: it names another model file or drafter: the model is the campaign's and the drafter is the `drafter` option's
- `--moe-cache-mib`: it is the start option moe_cache_mib: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put moe_cache_mib in `options`
- `--moe-cache-cpu-share`: it is the start option moe_cache_cpu_share: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put moe_cache_cpu_share in `options`
- `-lm`, `--load-mode`: it is the start option load_mode: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put load_mode in `options`
- `-t`, `--threads`, `-tb`, `--threads-batch`: it is the start option threads: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put threads in `options`
- `--spec-draft-n-ubatch`: it is the start option draft_ubatch: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put draft_ubatch in `options`
- `-cmoed`, `--cpu-moe-draft`, `--spec-draft-cpu-moe`, `-ncmoed`, `--n-cpu-moe-draft`, `--spec-draft-ncmoe`, `--spec-draft-n-cpu-moe`: it is the start option draft_cpu_moe: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace the plan and skip what the adapter refuses; put draft_cpu_moe in `options`
- `-np`, `--parallel`, `--kv-unified-per-slot`, `-kvu`, `--kv-unified`, `-no-kvu`, `--no-kv-unified`: the slot's context is the smaller of the context, the per-slot size and the model's training context: the server could serve less than the campaign's context while -c still equals it
- `--context-shift`: it discards the tokens of a long prompt: the context stops being the campaign's
- `--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-*`: it changes the positional encoding: another model behaviour and another effective context
- `--override-kv`, `--lora*`, `--control-vector*`, `-mm`, `--mmproj*`, `-mmu`, `--no-mmproj*`, `--chat-template*`, `--reasoning*`, `-rea`, `--no-jinja`: it changes the model or its prompt
- `--device`, `-dev`, `-sm`, `--split-mode`, `-ts`, `--tensor-split`, `-mg`, `--main-gpu`, `-devd`, `--device-draft`, `--spec-draft-device`: it could put the arm on another GPU (the integrated GPU read prompts at 29 tok/s): the launcher pins the device
- `-bs`, `--backend-sampling`, `--samplers`, `--sampler-seq`, `--sampling-seq`: it restricts the sampler chain of every /v1 client
- `--cache-reuse`: it shifts cached state, which is unsafe on a model with a recurrent state
- `-nkvo`, `--no-kv-offload`: it moves the K/V cache to the host: decoding collapses
- `--no-op-offload`: it keeps a prompt's products of the weights in host memory on the CPU: prompt reading collapses
- `-m`, `--model`: the model is the arm's model_id, which must be the campaign's file
- `-ctk`, `-ctv`, `--cache-type-k`, `--cache-type-v`: the target's K/V type is config_patch llama.<engine>.kv_type, which the matrix sizes: the flag would change what the card holds without a plan for it
- `-ot`, `--override-tensor`, `-otd`, `--override-tensor-draft`, `--spec-draft-override-tensor`: it places tensors on another device or buffer type than the launcher's plan: the experts' place is the option `cpu_moe_layers`
- `--moe-cache-fit`: it picks the experts kept on the CPU, --moe-cache-mib, --load-mode, the threads and the batch sizes from the free memory at the start: what runs is no longer the matrix's plan or the arm's options
- `-cdisk`, `--cache-disk*`: it keeps a prompt cache on the disk that outlives the server: an arm would no longer start from the cache state of the others (as --cache-reuse)
- `--chat-input-special`, `--no-chat-input-special`: it changes the tokens of the prompt (special tokens of the user's messages are parsed or not): it changes the model's prompt, as --chat-template does
- `--service-sock`: it opens the server to a router's service socket: the launcher is the only client of its engine

### Draft K/V flags, refused unless the arm's target K/V type is `f16` (`overgear.arms.DRAFT_KV_FLAGS`)

- `-ctkd`, `-ctvd`, `--cache-type-k-draft`, `--cache-type-v-draft`, `--spec-draft-type-k`, `--spec-draft-type-v`: the matrix counts the MTP head's K/V in the target's type (firemine/engines/llama.py), so a draft type that differs from the target's is only safely smaller when the target is f16

### Engine flags of Strata, in the `extra_args` of the section (`overgear.arms.REFUSED_STRATA_FLAGS`)

- `--max-context`, `--max-ctx`, `--ctx`: the context is options max_context, which must be the campaign's
- `--model`, `--native*`, `--pack*`, `--ple-gguf`, `--embd-gguf`, `--no-ple`: it names another model file, pack or table, or leaves a part of the model out: the model is the campaign's
- `--rope-*`, `--yarn-*`: it changes the positional encoding: another model behaviour and another effective context
- `--control-vector*`, `--loop*`: it changes the model's computation
- `--draft-model`, `--mtp`: it names another drafter file: the drafter is the `drafter` option's
- `--gpu`, `--gpus`, `--device`, `--devices`, `--peer-device`, `--split-device`: it could put the arm on another GPU: the launcher pins the device
- `--kv`, `--kv-dtype`: the K/V type is config_patch <section>.kv_type, which the matrix sizes: the flag would change what the cache holds without a plan for it (fp16 is 2048 bytes a cell against 576 for q4_0, which at 1,048,576 tokens is 20 GiB against 5.6 GiB, mostly in pinned host RAM), and the engines take the last of a repeated flag
- `--parallel`, `--batch`, `--slots`: the request slots are the adapter's (`--parallel 1`, and Inkling's option `parallel`): Inkling takes FP8 K/V by itself from 16 slots (ink_main.cpp), so the K/V type would no longer be the configured one

### Environment variables, on every engine (`overgear.arms.REFUSED_ENV`)

- `DRI_PRIME`, `MESA_VK_DEVICE_SELECT*`, `GGML_VK_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL`, `NODEVICE_SELECT`, `VK_LOADER_DEVICE_SELECT`, `VK_LOADER_DEVICE_ID_FILTER`, `VK_LOADER_VENDOR_ID_FILTER`, `VK_LOADER_DRIVER_ID_FILTER`, `VK_LOADER_DRIVERS_SELECT`, `VK_LOADER_DRIVERS_DISABLE`, `VK_LOADER_LAYERS_DISABLE`, `VK_LOADER_DISABLE_SELECT`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_ADD_DRIVER_FILES`: it could put the arm on another GPU: the launcher pins the device
- `LLAMA_ARG_*`: it sets a flag the launcher's command line sets too: the command line wins, and the arm is unreadable
- `XDG_CONFIG_HOME`, `HOME`, `APPDATA`, `PROGRAMDATA`: llama.cpp applies the config.ini files of the directories these name before its command line (`common_params_apply_system_config`, common/arg.cpp): any key the launcher's command line does not set would apply to the arm, and no table of refused flags sees it
