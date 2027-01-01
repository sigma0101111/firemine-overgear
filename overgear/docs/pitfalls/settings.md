# Pitfalls: the options of an engine

## Arms run with `--ple-io direct` instead of the launcher's `--ple-io mmap`

- **Symptom.** Arms that were started by hand lacked one option of the launcher's (`--ple-io mmap`). A drafter looked 31 % slower than another on
  Italian where it is 11 to 12 % slower, and its gain on code was wrong too. The numbers were real and they described an engine that nobody runs.
- **Date.** 2026-12-05
- **Guard.** `overgear.arms.run_arm` takes the command line from the engine's adapter, as the launcher does, and puts the arm's options on top.
  Compare the `argv` of an arm with the launcher's own start line before you trust its numbers.

## The server dropped `--draft`

- **Symptom.** A Strata arm was started with the flags of a DFlash2 drafter and ran another one: upstream's server keeps one drafter and strips the
  other's flags. The acceptance was 15 %, and the arm looked like a bad drafter.
- **Date.** 2026-12-05
- **Guard.** Partial. The drafter is an option of the arm (`drafter`), not a raw flag, and `overgear.arms.check_additions` refuses the flags.
  `overgear.logs.parse` keeps the draft acceptance of every request: one with none, or far from the drafter's usual, was not drafted as you meant.

## The launcher's K/V q4_0 costs decode speed on a small model

- **Symptom.** On Gemma 4 E4B Q8_0 at context 131072, K/V f16 was 3.5 % faster than the launcher's q4_0 on all four workloads, for 1.4 GiB more of the
  card; q8_0 made no difference. No other model was measured.
- **Date.** 2026-12-06
- **Guard.** Partial. The K/V type is set in the `config_patch` (`{"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}`), which the matrix sizes; the raw
  flags are refused (`overgear.arms.check_additions`). A K/V type changes the answers, and `overgear.stats.verdict` judges speed only: a `faster` is a
  candidate until it passes [phase 9](../procedure/09-numerics.md).

## A Strata arm's extra_argv reaches the server, not the engine

- **Symptom.** The process that a Strata arm starts is upstream's Python server; the engine's flags are the `args` of the run config that the server
  reads. An arm with `--spec 3` in `extra_argv` runs the baseline, and its `argv` ends with the words, which looks like proof.
- **Date.** 2026-12-06
- **Guard.** `overgear.arms.check_additions` refuses `extra_argv` of a Strata arm. Engine flags go in `config_patch`:
  `{"strata_q4": {"extra_args": ["--ple-io", "mmap"]}}`. The engine's real arguments are in the run config under the arm's `state/run/`.

## An env key the Strata adapter sets is applied after the arm's

- **Symptom.** The server applies the `env` of the run config, which is the adapter's, over the arm's `env`. An arm that sets such a key runs with the
  adapter's value while `arm.json` shows the arm's, and looks like "no effect".
- **Date.** 2026-12-06
- **Guard.** `overgear.arms.check_additions` refuses the key and says where it goes: `config_patch`,
  `{"strata_q4": {"env": {"STRATA_DF2_HEAD": "native"}}}`. A key that the adapter does not set stays in `env`.

## llama.cpp reads an underscore as a hyphen: `--ctx_size` passed a table of exact spellings

- **Symptom.** llama.cpp replaces every `_` with `-` in an argument that starts with `--`. `--ctx_size 4096` passed a table that listed `--ctx-size`,
  and the arm would have been recorded with the campaign's context. Found in a review.
- **Date.** 2026-12-06
- **Guard.** `overgear.arms.check_additions` and `overgear.arms.check_invariants` read a word as the engine does (`overgear.arms._spelling`). Partial:
  a table lags its parser. Read `arg.cpp` again when the pin moves. The Strata engines compare each word as it is written.

## Strata engine flags in `config_patch` could change the context or the model

- **Symptom.** `extra_args` goes last on the engine's arguments, and the engine takes the last of a repeated flag: `--max-context 4096` or
  `--native <other file>` there ran another context or model than the arm's record said. Found in a review.
- **Date.** 2026-12-06
- **Guard.** `overgear.arms.check_additions` refuses the flags that name the context, the model, the pack, a drafter file or the device
  (`overgear.arms.REFUSED_STRATA_FLAGS`), and `overgear.arms.check_invariants` reads the context back from the run config. Partial: a new spelling,
  and the number of slots, are not read back.

## A `config_patch` outside the engine's section moved the device

- **Symptom.** `{"gpu": 1}` in a `config_patch` pins the integrated GPU, where a model of 35B read its prompt at 29 tok/s. Other keys name another
  program or another folder of models. Found in a review.
- **Date.** 2026-12-06
- **Guard.** `overgear.arms.check_additions` accepts the arm's own engine section only, and in it the keys that its adapter reads and an arm may
  change.

## `GGML_VK_PERF_LOGGER=0` still turns the logger on

- **Symptom.** llama.cpp's Vulkan backend and Strata look only whether a logger variable exists: any value switches it on, `0` and the empty one too.
  An arm that sets it to `0` decodes about a fifth slower.
- **Date.** 2026-12-06
- **Guard.** `overgear.profile.COMPANIONS` sets it to `1` in the companions of a profile, and nowhere else. To leave a logger off, leave the variable
  out, or give it `null` in an arm's `env`.

## `strata-inkling` prints no window lines

- **Symptom.** The parser read Inkling's log as Strata's and found 0 requests: it is another binary, with no decode timing. Its speed is the
  `[strata] done: <n> tokens in <s> s (<r> tok/s)` line of the server.
- **Date.** 2026-12-06
- **Guard.** `overgear.logs.parse` reads those lines for `strata-inkling` alone. `overgear.profile.plan` refuses it
  (`strata-inkling prints no window anatomy: skip the phase with this reason`): skip the phase so. Its kernels are seen only with `ktrace`
  (`engines/strata/bench/README.md`), which overgear does not run.

## An arm could run on another GPU through a route no list named

- **Symptom.** The guard on the device was a list of names, and an option (`gpu`), three groups of variables and llama.cpp's `-ot` were not in it. On
  the integrated GPU an arm is measured as slow, not refused. Found in a review.
- **Date.** 2026-12-07
- **Guard.** The names are refused (`overgear.arms.check_spec`, `overgear.arms.REFUSED_ENV`, `overgear.arms.REFUSED_LLAMA_FLAGS`), and by result
  `overgear.arms.run_arm` fails an arm whose card did not take at least 1 GiB of VRAM (`overgear.arms.MODEL_ON_CARD_MIN_BYTES`).

## "Thinking off" was not off for a model whose template has no switch

- **Symptom.** Mistral 5 Nano's chat template ignores `enable_thinking`. A duel scored the first 64 tokens of its thoughts under the names of the
  answers, and the workloads that say "thinking off" timed thoughts.
- **Date.** 2026-12-18
- **Guard.** `overgear.thinking.analyze` reads what the template can do, the numerics and the duel score the thought and the answer apart, and
  `arm.json` `thinking` and the `## Thinking` section of `RESULT.md` say what an arm did. Read them before you compare such a model with another.

## An effort that the chat template does not know ended every request with an error

- **Symptom.** Claude Code sends the effort of its `/effort` with each request, and a chat template accepts only its own words: Mistral 5 Nano's
  raises an exception for `medium`. Every request failed, with the model and the engine in order.
- **Date.** 2026-12-22
- **Guard.** `firemine.proxy.effort_to_template` turns the effort into the nearest word of the model's own template (`firemine.efforts`). A request to
  the engine's own port passes no proxy: send it to the launcher's.

## A rule for one model switched off what the others had

- **Symptom.** A new rule of the attention's shader halved the time of one model's attention. It stood before a rule that did the same for other
  shapes, and switched it off: with 2, 4 or 8 heads a K/V head the attention took up to 2.9 times as long. All 6117 tests passed: a slow result is a
  right one.
- **Date.** 2026-12-30
- **Guard.** `attention-bench` times the shapes of other models too (`overgear.attentionbench.OTHERS`). A new rule in a backend goes after the ones
  that are there, and what it changes for other shapes is measured, not thought.
