# Baseline, confirm and the series

## overgear baseline

```
scripts/overgear baseline <slug> [--engines a,b] [--workloads w1,w2] [--sampled-too] [--rule runs=3]
```

Phase 5. Makes the series `baseline` (a sweep that judges nothing: the numbers to beat), one arm per engine, and starts its run as a job. It returns
at once and prints `created series baseline: sweep, order <arms>`, `file: <SERIES.json>`, `workloads: ...`, `left out: <engine> (<why>)` lines and the
job's three lines (`job <job> started (pid N): ...`, `log: ...`, `next: scripts/overgear wait <slug> <job>`).

- `--engines`: the engines to measure, comma-separated. Default: every engine of language models that can run the model at the campaign's context. One
  that is named must be able to, or the command refuses.
- `--workloads`: comma-separated ([Workloads](workloads.md#workloads)). Default: all, `w4` only from a context of 98,304 tokens (its prompt has about
  89,000). `x3` and `cc` are never a default.
- `--sampled-too`: also one arm per engine that sends no temperature (the model card's sampling); its name ends in `-sampled`.
- `--rule key=value`, repeatable: as for `confirm`.

Each arm starts as the launcher would start it, with `{"max_context": <context>}`. The matrix judges the machine as it will be when the launcher's own
engine has left: the RAM that this engine holds counts as available. A `warning:` line says that an engine stays although its memory could not be
judged so.

Refused when the series `baseline` exists, when the model is not registered (run `intake`), when no engine can run it, or when the model that drives
the command is the campaign's own ([overgear series](#overgear-series)).

## overgear confirm

```
scripts/overgear confirm <slug> <sid> --old A.json --new B.json --workloads w1,u2,u5 [--target u2=100] [--without-primary "<why>"]
```

Phase 8. Makes the A-B-B-A series `<sid>` of two arms and starts its run as a job. Prints `created series <sid>: abba, order A1 B1 B2 A2`, `file: ...`
and the job's three lines.

- `--old A.json`: the arm to beat. `--new B.json`: the arm that is tried. Each has the fields of [an arm](arms.md#arm-files), without `workloads`.
- `--workloads` (required): what both arms run and the series judges. `w1,u2,u5` is the list that `next` prints (with `w4` from a context of 98,304
  tokens: `overgear.workloads.confirm_set`) and that `adopt` asks for. `u2` and `u5` are the user's own prompts, on which a change is kept or not
  (`overgear.stats.PRIMARY_WORKLOADS`); `w1` is the prompt of the launcher's calibration, which `adopt` compares.
- `--without-primary "<why>"`: needed for a series that lacks `u2` or `u5`; the reason goes to the journal. `adopt` reads the verdicts all the same:
  `slower` on any workload, or `faster` on neither `u2` nor `u5`, refuses the arm (`overgear.stats.decision_problem`).
- `--target w=value`, repeatable: tok/s that the new arms should reach on a compared workload.
- `--rule key=value`, repeatable: a rule of this series other than its default ([RULES.json](dossier.md#rulesjson-and-ruleslock)), for example
  `--rule runs=3`, `--rule guard.mem_available_min_gib=4`, `--rule targets.u2=100`. The value is JSON when it reads as JSON, else text. An unknown key
  or a wrong kind of value is refused.

Everything is checked before the phase starts, so a refusal changes nothing. The job freezes `RULES.json` at once: to edit that file by hand, use
`series new`, edit, then `series run`.

## overgear series

```
scripts/overgear series new <slug> <sid> --abba A.json B.json --workloads w2,u2 [--target w2=100] [--rule runs=3]
scripts/overgear series run <slug> <sid>
scripts/overgear series resume <slug> <sid>
```

What is under the commands above. Start `series run` and `series resume` through `run`, so that they are jobs.

- `series new`: makes an A-B-B-A series without starting it and without touching a phase. Set its rules with `--rule`, or by editing `RULES.json`
  before `series run`. A file with an unknown or missing key, or a wrong kind of value, stops `series run` before any arm. What differs from the
  defaults is written to `DIARIO.md` and to the result (`rules_differ`).
- `series run`: freezes the rules, runs the arms, writes `RESULT.json` and `RESULT.md`, and prints `series <sid> finished: <RESULT.md>`, the verdicts
  (or each arm's numbers), one `arm <name>: prompt reading ...` line per arm that has a cold read, and `next: ...`. Refused for a series that has
  started.
- `series resume`: goes on with a series that has started: it checks that the rules are still the frozen ones, stops the engine that `progress.json`
  names as running, takes over an arm that has a result and is not listed
  (`arm <name> has a result that progress.json did not list: taken over, not run again; ...`), and runs the arms that have no result, in the order of
  `SERIES.json`. With no arm left to run it does not ask for the GPU.

Exit code of both: 0 finished, every verdict evaluated (except a read cell, `<workload>.read`, for which nothing fails), no arm failed or disturbed. 3
finished, `RESULT.md` written, but a verdict is "not evaluated" or an arm failed or was disturbed: the job is recorded `failed`, nothing crashed, read
`RESULT.md`. 1 stopped by an error (`series resume` goes on). 143 stopped by SIGTERM.

**Holds.** A hold is one take of the GPU lock and one reservation at the launcher. An A-B-B-A is one hold; a sweep's ends when the next arm would not
fit in `max_hold_minutes`. When the launcher drops the reservation while an arm runs (`GPU reservation LOST` in the log), that arm is `DISTURBED` and
the others take a new one, that arm first. A reservation that is found lost before an arm starts stops the series; `resume` goes on.

**An arm that fails** gets a result with the reason and the series goes on. An arm that would break an invariant of the campaign stops it.
`max_start_failures` (2) arms in a row whose engine never became ready stop the series with `Forse la scheda video non risponde: riavvia il PC.`; an
engine that an update of the system broke stops it with the launcher's sentence (`overgear.arms.EngineBroken`). `resume` goes on once that is
repaired.

**Arms that are not run** (`overgear.series.no_word_left`): after an arm that failed, that was disturbed and is not run again, or that was off a card
with room for it, the arms that are only in comparisons with it are not run, because those verdicts are "not evaluated" whatever they read. Each gets
an `arm.json` that says so (`not run: ...`, [arm.json](arms.md#armjson)). An engine that never became ready leaves the others to run, and so does any
arm of a series that judges nothing.

**A disturbed arm is run again once, before the next one** (`overgear.series.run_again`; the rule `repeat_disturbed`), in the same hold. Disturbed is
an arm that did not have the machine to itself, for any of the reasons of `disturbed` in [RESULT.json](#resultjson).

- The second run has the arm's name and its place in every verdict. The first is moved whole to `arms/<arm>/disturbed/`
  ([DISTURBED.json](#disturbedjson)), and no verdict reads it; the log says `arm B1: DISTURBED: <the reasons>: it is run again, once; ...`.
- When the second run is disturbed too, it stays, and the comparisons of the arm are "not evaluated". Then **no other arm is run again until one has
  run quietly**: what disturbs the machine goes on, and a second run of every arm would cost hours.
- An arm that failed, or whose engine never became ready, is not run again, with one exception: the ROCm runtime aborted its engine
  (`overgear.arms.runtime_aborted`: the line of ROCr's own assertion is in the engine's log). That fault strikes any engine on HIP at random, so the
  arm is run again once as a disturbed one is, with that reason. When it happens in the second run too, the arm has failed.
- `series resume` runs such an arm again only when it was the last to run.

**An arm that was off a card with room for it has no word** (`overgear.seriesresult.off_card_arms`): more than 64 MiB of what its engine asked of the
card were made in the PC's memory, while the card had at least as much free ([arm.json](arms.md#armjson), `engine_memory`;
`overgear.arms.made_elsewhere`). It is not run again: the same start does the same. An arm on a full card is judged, and so is one whose driver does
not say what was free, and one of which the driver took a part off the card for a moment (`evicted`).

**A speed counts only when the answers are still the model's** (`overgear.answers`). The arms of the two sides are compared on the prompts that both
answered, over the workloads whose answers run to a cap (`u2`, `u5`, `w1`, `w2`, `w4`, `w5`). Two things fire:

- answers that end early (shorter than `answers.early_share` of the cap) more often in one arm than in the other, by a sign test from `answers.max_p`;
- the share of drafts accepted moved by more than `answers.accept_shift` between two arms that were asked for the same things.

Then **no cell of the entry has a word**, the prompt reading's too:
`not evaluated (6 of 20 answers ended before the token limit more often in B1 than in A1 (...; sign test p 0.031): the engine may no longer compute the model; run its numerics before any speed counts ...)`.
The next step is the arm's numerics, never a speed. Arms of different sampling, or that answered no prompt in common, are not compared, and
`RESULT.md` says so (`answers not compared: ...`).

**The model that drives the command.** `series run`, `series resume`, `baseline` and `confirm` read `ANTHROPIC_MODEL`, which `firemine claude` sets,
and refuse when it is the campaign's own model:
`overgear: the model that drives you (<id>) is this campaign's own model: the GPU reservation would stop it. Drive this campaign from another model (scripts/overgear exec <slug> --model <id>) or from Claude`.
Nothing is changed by the refusal.

**One process at a time.** A run holds `series/<sid>/RUN.lock` until it ends, however it ends. A second one is refused:
`series <sid> is being run by another process: wait for its job (`scripts/overgear next <slug>` names it)`.

## overgear exact

```
scripts/overgear exact <slug> <sid>/<arm> <sid>/<arm>
```

Compares the answers of the exactness probe (`x3`) of two arms token by token (`overgear.exact.compare`). Each argument is a series and one of its
arms (`s1/A1`, `screen/base1`), or `probes/<name>` for a probe made alone. It changes nothing and uses no GPU.

For each of the six prompts it prints `== <label>: IDENTICAL, common prefix N of N / N tokens` when the text, the reasoning and every token, logprob
and alternative are the same, else `== <label>: differs, common prefix P of A / B tokens` (`P` tokens at the start are the same, `A` and `B` are the
lengths of the old and the new answer) and:

- `first difference at token <index> after '<the six tokens before it>'`, what each side chose with its logprob and its best alternatives (`old ended`
  when its answer was over), and `top-1/top-2 gap: old <gap>, new <gap> (nats)`: a gap near 0 is a tie broken the other way, a large one is another
  computation;
- `largest logprob difference before it <x>`: the noise that was there already;
- when all the tokens are the same: `the tokens are the same; the logprobs or the alternatives differ, ... by at most <x>`, or
  `the tokens and logprobs are the same; the text or the reasoning differs`.

The last line is `verdict: identical (6 of 6 prompts identical)`, `verdict: differs (<k> of 6 prompts differ)` or `verdict: not comparable: <why>`
(the arms did not answer the same prompts). Exit code: 0 identical, 4 differs, 1 not comparable or an error
(`overgear: <arm directory> has no probe.json ...`).

```
== code-cold: differs, common prefix 0 of 2 / 2 tokens
   first difference at token 0 after ''
   old chose '#' lp -0.8445   top: '#' -0.8445 | '```' -0.8747
   new chose '```' lp -0.8543   top: '```' -0.8543 | '#' -0.8890
   top-1/top-2 gap: old 0.0302, new 0.0347 (nats)
verdict: differs (1 of 1 prompts differ)
```

An answer of llama.cpp depends on what its server has seen before ([RULES.md](../RULES.md)), so `x3` is always the first six requests of a fresh
server. Compare only arms that run the same drafter: another one answers differently by construction, and the command does not check it.

## overgear probe

```
scripts/overgear probe <slug> <arm-file> --name <name>
```

The exactness probe of one arm outside a series, for a change that is claimed exact (an engine patch, a variable, a variant): it asks the six greedy
answers of `x3` ([probe.json](#probejson)), to be compared with those of the arm that it changes ([overgear exact](#overgear-exact)). It checks what
can be checked, submits the job `probe-run` and prints the job's three lines, after a `warning:` line when the memory left now speaks against the arm.

- `<arm-file>`: the arm ([Arm files](arms.md#arm-files)). Its `name` is replaced by `--name`, its `workloads` by `x3`.
- `--name <name>` (required): one directory name under `series/probes/arms/` that nothing has yet.

Refused, with exit code 1, no job and no directory:

- `overgear: the model that drives you (<id>) is this campaign's own model: ...`: as for `baseline` and `confirm`
- `overgear: intake is pending|running|skipped: the arm is checked against the files of the model, which a finished intake recorded; next: <command>`
- `overgear: cannot read <path>: ...`, `<path> is not valid JSON: ...`, `arm '<name>': unknown field <field> (the fields are ...)`: the file is not an
  arm
- `overgear: arm name '<name>' is not one directory name (letters, digits, '.', '_' and '-', not starting with a dot)`
- `overgear: arm '<name>': x3 needs llama.cpp: Strata answers differ run to run outside the reproducible mode`
- `overgear: probe '<name>' exists: <directory>: give another name (...)`: to go on with a probe that was killed, run
  `scripts/overgear run <slug> -- probe-run <slug> <arm file> <name>`
- `overgear: no usable registered model '<id>'`, `<engine> cannot run <id>: ...`, `unknown engine ...`: the registry or the matrix refuses the arm

## overgear probe-run

```
scripts/overgear probe-run <slug> <arm-file> <name>
```

The job of `probe`. It holds the GPU as a series does, waits up to 180 s for a quiet machine (and runs on a loud one too: the answers do not depend on
it), and runs the arm with `x3` under the default rules. The arm is written to `series/probes/arms/<name>/` like the arm of a series; no series may be
named `probes`. Its last lines:

```
probe ra1: 6 answers are saved (the engine was ready in 118.4 s)
file: <campaign dir>/series/probes/arms/ra1/probe.json
next: scripts/overgear exact <slug> baseline/<arm> probes/ra1
```

Put in the place of `baseline/<arm>` an arm that ran `x3`: of the baseline (made with `--workloads ...,x3`), `screen/base1`, or another probe. A probe
that has its `arm.json` is not run again (`probe <name>: done before, skipped`). One that failed ends with exit code 1 and
`overgear: probe <name> failed: <the arm's failed>; its record is <arm.json>, and another name runs it again`.

## SERIES.json

- `sid`, `kind` (`abba` or `sweep`).
- `arms`: the arms in run order, each with the fields of [an arm](arms.md#arm-files).
- `order`: the arm names in run order. An A-B-B-A of `A` and `B` runs `A1`, `B1`, `B2`, `A2`: copies of the two arms, with `1` or `2` added to the
  name.
- `compare`: what is judged, a list of objects: `old` and `new` (the arm names of each side), `workloads` (those compared) and `targets` (a map from
  workload to tok/s). A sweep may compare nothing.

## RESULT.json

`RESULT.md` says the same in words and tables, with a sentence that says how to read each figure.

- `sid`, `kind`, `order`, `rules_sha256` (the frozen hash).
- `rules_differ`: the rules that are not the defaults: dotted name (`runs`, `targets.u2`) to `{"value", "default"}`. `rules_added_later`: the rules
  that the frozen file lacks because it is older than they are, taken from today's defaults.
- `arms`: for each arm:
  - `failed`: the reason or `null`. `summary`: as in [arm.json](arms.md#armjson).
  - `disturbed`: true when the machine was not quiet before the arm, when another process held the card's ROCm side while it ran, when other programs
    used more CPU than `verdict.max_others_cores`, or when the launcher no longer held the reservation at its end. `why_disturbed`: the reasons
    (`CPU 1.50 cores (limit 0.5)`). `repeated`: `null`, or the first run of an arm that was run again (`kept`, `why`, `start`, `end`): every other
    figure is of the second run.
  - `off_card`: `null`, or the words for an arm that was off a card with room for it. `taken_over`: true for an arm whose result `series resume`
    found: nobody asked whether the reservation was still held when it ended.
  - `machine`: whether the arm ran clean, from `arm.json`: `ready_s`, `vram_before`, `vram_ready`, `vram_peak`, `vram_peak_request`, `gtt_ready`,
    `mem_available_min`, `swap_growth`, `swap_in_mib`, `kfd_pauses` (`count`, `total_ms`), `kfd_evicted_ms` (summed over the requests;
    `overgear.seriesresult.evicted_ms`), `sclk_mhz`, `junction_c_max`, `gpu_others_ms`, `cpu_others_max`, `cpu_others_process`, `cpu_confined_max`,
    `drafter_active`, `guard`, `quiet_before_ok`. `null` was not measured, and is no zero.
  - `prompt_reading`: for each workload with a cold read: `n`, `median`, `min`, `max` (tok/s by the client's clock), `tokens` (the median read) and
    `engine_median` (the engine's own speed, `null` where its log has none). A cold read is a request for which the server read 1,024 tokens or more
    of its prompt; less is a hit of the prompt cache, or too short to time.
  - `engine_figures`: for the brain's `cc`: `requests`, and `without_figure`: those whose log gave no speed, which are left out of the median.
  - `thinking`: the arm's record. When arms that should not think are not all in one regime, `RESULT.md` says which is which
    (`seriesresult.thinking_regimes`).
- `compare`: one object per compare entry. Its keys are the workloads, and `<workload>.read` (`w4.read`) for the prompt reading of a workload that
  every arm read cold: the same kind of cell on the client's reading speed, whose `target`, `reached`, `decode_time` and `windows` are `null`. A cell
  has:
  - `word`: `faster`, `slower`, `no difference measured`, or `not evaluated (<why>)`: an arm failed, was disturbed, was not run, was off the card or
    has no timed run; too few requests are left after those that the driver paused; `machine regime differs: ...`;
    `effort: cc was asked for xhigh in A1, high in A2`; `arms ran N minutes apart`; or the answers are no longer the model's.
  - `pooled_diff` (tok/s: the mean of the new arm medians less that of the old), `old_gap` and `new_gap` (the largest less the smallest arm median of
    a side), `rel` (the difference over the old mean).
  - `target` and `reached` (every new arm median at or above it).
  - `decode_time`: `{"old": {"tokens", "seconds", "tok_s"}, "new": {...}, "rel"}`: all the tokens of a side over all its decode time. The word is on
    the median of single requests, where one of 60 tokens weighs as much as one of 700; this is what the brain waits. It judges nothing.
  - `windows`: for arms that decoded with drafts: `{"old", "new", "word", "pooled_diff", "old_gap", "new_gap", "rel", "drafted"}` of the verify
    windows a second (`overgear.seriesresult.verify_windows_per_s`); `drafted` is the share of tokens that a draft gave. Tokens a second carry how
    well the text could be drafted, which changes from run to run; windows a second do not. Read the word of `windows` for a change that cannot touch
    drafting (a kernel, a placement, a prompt step), the decode speed's for a change of the drafter. `null` without a drafter or its figures.
  - `speed_word`: `null`, except where the two sides are one start of llama.cpp but for the size of the prompt steps (`-ub`, `LLAMA_UBATCH_SHORT`:
    `overgear.seriesresult.prompt_steps_alone`): there `word` is the word of `windows`, and this is the one of the tokens a second.
  - `old` and `new`: for each arm `n`, `median`, `min`, `max`, `worst` of the requests that were judged: the same requests in every arm.
  - `requests`: for each arm `timed` (sent), `without_figure`, `paused` (by the graphics driver), `not_in_every_arm` (left out because another arm has
    none that is fine) and `judged`.
  - `answers`: what `overgear.answers.check` found, the same in every cell: `says` (the sentence, or `null`), `pairs` (`old`, `new`, `units`: the
    prompts both answered, `new_only` and `old_only`: those that ended early more often in one arm, `p`, `workloads`, `acceptance` with `drafts`,
    `fires`, `says`) and `not_compared` (the pairs left out, and why).
- `read_notes`: for each compare entry the sentences that say which answers were not compared, and why a workload has no read verdict.

`RESULT.md` has two sections for every series. `## Machine`: a line for each arm that was run again, disturbed, off the card or taken over
(`overgear.seriesresult.arm_notes`), then the figures of `machine`, one row per arm; `-` is a figure that the arm never got. `## Prompt reading`:
`prompt_reading`, one row per arm and workload.

## progress.json

It exists once the series has started.

- `finished`: the arms that have a result, in the order they ended.
- `timing`: for each finished arm that started: `start` and `end` (epoch seconds), `failed`, and `taken_over`. The series estimates from it how long
  an arm takes.
- `disturbed`: for each arm that did not run on a quiet machine, the sample taken before it, or `{"ok": false, "why": [the launcher's words]}` when
  its reservation was lost.
- `repeated`: for each arm that was run again, its first run: `kept` (`arms/B1/disturbed`), `why`, `start`, `end`.
- `running`: the engine that is running, or `null` between arms: `arm`, `pgid` (its process group) and `start_ticks` (when its leader started: field
  22 of `/proc/<pgid>/stat`). `series resume` reads it first: `leftover <arm>: stopped` (SIGTERM, SIGKILL after 15 s), `gone`, or `not ours` when the
  id now belongs to another process, to which nothing is sent.

## DISTURBED.json

Why the first run of an arm was put aside, in the arm's `disturbed/` beside the files of that run (`overgear.arms.keep_disturbed`): `ok` (false),
`why` (the reasons; `overgear.arms.RUNTIME_ABORT` for an engine that the ROCm runtime aborted), `start` and `end` (epoch seconds), and the keys of the
sample that was not quiet, where one was the reason (`quiet_before` of [arm.json](arms.md#armjson)). That of an exploration has `asked` too: `against`
(the base) and `arm`, for which the command goes on with this run. `arm.json` is moved last, so a move that a kill cut is finished by the next
`series resume` or `explore-run`.

## SIM.json

What `experts simulate` writes beside a trace; `SIM.md` is the same as a document. The trace is the file of the engine's `--expert-trace`
(`overgear.experts`): little-endian records of four int32 {layer, rows, K, experts} and then `rows * K` uint16 expert ids, one for each call of each
MoE layer. The first time a layer is seen a record {layer | 1<<30, slots, 1, experts} comes first, with the experts that its slots hold (65535 for an
empty one).

- `trace`: `path`, `layers`, `calls`, `decode_steps` (the calls of layer 0 with fewer than 32 rows), `prompt_rows` (the rows of its other calls),
  `experts` (a layer's), `k` (experts asked for a row), `slots` (a layer's at first sight), `dropped_bytes` (a torn last record).
- `slots`: a layer's slots in the simulation. `move_cost`: the cost of a move, in cold experts. `chunk_moves`: the moves that a prompt chunk allows a
  heat rule. `program`: what ran the rules.
- `rows`: one object per rule, the cheapest first: `rule`, `kind` (`lru`, `heat` or `never`), `cold` (cold experts a decode step), `moves` (moves a
  decode step), `cost` (`cold + move_cost x moves`: the figure that ranks) and `hit_percent`.
- `best`: the first row. `engine`: the row of `lru promote 8`, or `null`; `saved_percent`: what `best` saves of its cost. `engine_stamped` and
  `saved_percent_stamped`: the same for `lru promote 8 stamped`, the rule as the engine's code reads.
- `engine_option`: the best row that an option of the engine runs, with `argv` the words (`--expert-heat <half-life>`), or `null`. `ceiling`: the
  cheapest of the rules that know the next uses ([overgear experts](kernels.md#overgear-experts)), with `room_percent`: the most that a better rule
  could save over `engine_option`.

## probe.json

One per arm that ran `x3`, beside its `arm.json`, written when all six answers are in. A list of six objects in the order of the requests
(`quick-cold`, `quick-cached`, `code-cold`, `code-cached`, `italiano-cold`, `italiano-cached`; a prompt is asked twice, the second time from the
server's cache):

- `label`: the prompt's file name, `-cold` or `-cached`. `prompt_sha`: the sha256 of the prompt.
- `text`: the answer. `reasoning`: its `reasoning_content`, `""` when there is none.
- `tokens`: one entry per token, `[token, logprob, alternatives]`; `alternatives` are the engine's two best candidates as `[token, logprob]`, best
  first.
- `draft`: `null`, or the drafter's counts for the request, `accepted` and `generated`. They are not compared.

The request is greedy whatever the arm's `sampled` says, thinking off, 128 tokens, with `"stream": false`, `"logprobs": true` and `"top_logprobs": 2`.
A request that fails, or an answer without logprobs, fails the arm: `probe request <n> of 6 (<label>) failed: ...`.
