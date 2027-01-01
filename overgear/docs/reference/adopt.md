# Adopt

## overgear adopt

```
scripts/overgear adopt <slug> --arm <arm.json> [--engine-numerics-ok "<the user's words>" --engine-numerics-of <made>] [--not-loaded]
scripts/overgear adopt <slug> --again --arm <arm.json> [--not-loaded]
```

Phase 10. Adopts the arm that the campaign chose: the one that `confirm` judged as its new side or, when nothing was confirmed, the baseline's winner.
The launcher calibrates the model with that start, the start goes into the launcher's registry, the record is written in `docs/amd-rdna3.md`, and one
local commit holds the record and the files that the campaign made.

`--arm` is a file with the fields of [an arm](arms.md#arm-files), as `confirm --new` takes it, or as `series/baseline/SERIES.json` has it; its
`workloads` are ignored. **The command is not a job**: it waits for the calibration, some minutes, so run it where its output is read. Exit code 0
when the model is adopted, 1 for a refusal or an error (one line on stderr), 2 for a mistake in the command line.

The steps, in this order:

1. It checks everything and writes nothing ([below](#what-is-checked-first)). An adoption that was cut is brought to its end first of all
   ([below](#an-adoption-that-was-cut)).
2. It starts the phase and writes `adopt/PREVIOUS.json`: this process adopts.
3. The launcher calibrates the model with the start ([below](#the-calibration)).
4. It adopts the start, writes the record and commits ([below](#the-record-and-the-commit)).
5. It writes [ADOPT.json](#adoptjson), decides the phase with the commit's hash, and has the launcher load the model with the start that it has now.
   With `--not-loaded` the card is left free. What keeps the model from being loaded (another start took the engine's place, pictures or clips wait in
   the queue, the launcher refused) is no failure of the adoption: it says
   `<why>: <id> is not loaded now, and a request that names <id> starts it with the start that was adopted`.

Then it prints one line for the user: `Installato <model name>: <workload> <tok/s> tok/s, commit <8 digits> (locale, nessun push).`

**A failure after the phase started** leaves things as they were and the phase `running`: the start that the model had comes back in the registry, the
record and the recipe have the text of the last commit again, and nothing is staged. Run the command again.

### What is checked first

- **The phase** can start and can be closed: every phase before it is `done` or `skipped`, and no job of the campaign runs. The calibration is not the
  step that the machine went off with (`overgear.powerlog.guard`; `scripts/overgear --after-power-off adopt ...` lets one start go).
- **The arm is one that a start can hold**: ``arm <name> has env: a start in the registry holds an engine, its options and its config_patch, and
  nothing else: a code change (variant) is adopted through scripts/*-patches with the user's yes; the variables and the arguments of an engine (env,
  extra_argv) go in the arm's `config_patch`; a draft_route is of the requests of a series, so take it out; the arm that comes of it is judged
  (scripts/overgear confirm) before it is adopted``.
- **A `config_patch` goes into the start**, in the part that the launcher's configuration does not hold (`overgear.arms.unheld_patch`): a list extends
  the configured list, so what is there already would be said twice. The launcher lays the patch over its configuration for the starts of that model
  alone ([multi-engine.md](../../../docs/multi-engine.md#adopted-start-options)): no edit of the configuration, no restart, no change to another
  model. The planned start and the engine's numerics record are asked for the arm with that part; the series are matched with the arm file whole. A
  patch that no start may lay is refused in the launcher's words.
- **The repository**: `docs/amd-rdna3.md` and the recipe file have no uncommitted change (the commit takes the whole file), the record's anchor is
  there once and its heading is not. Every file that the record is made from is there, and every path of `repo_files` of `stato.json`.
- **The recipe**: what the campaign learned (`overgear.cookbook.entry_of`), for `overgear/recipes/<arch>--<engine>--<memory>.json`. A file there that
  is no recipe refuses the command. A campaign with nothing to learn is adopted without one: `recipe: none, <why>`.
- **The speed**, **the numbers** and **the engine's numbers**: the next three paragraphs.

**The speed comes only from arms that ran the start as the launcher would build it now** (`overgear.adopt._plan_start`): options, command line,
variables, the identity of the binary and of the server's files, and a Strata engine's run configuration are compared field by field. The figures of
an engine that was rebuilt, patched or given a variable since say nothing of the start:
`arm best1 ran another launch than the start as the launcher would build it now (<field>: ...)`. The first of three sources that has such an arm is
taken:

1. **A confirmed arm**: the new side of a finished A-B-B-A series, the newest one, whose arms have the fields of the arm file, with at least one
   workload that was evaluated.
2. **A baseline arm**, when no such series exists: the arm of that name in the `baseline` sweep, with the same fields
   (`the baseline's arm llama-vulkan has fields that differ from the arm file's (options)`), that did not fail and was not disturbed. Nothing was
   compared in a sweep, so the record has the arm's own figures: `baseline only: nothing was compared`.
3. **An old side**: the old arms of the newest finished A-B-B-A series that ran the start: `old side only: nothing of the new side is claimed`.

With none of them it is refused, with the `confirm` command that makes one.

**The numbers of llama.cpp and strata-q4** are those of `numerics/NUMERICS.json`, when the phase is `done`. The report must gate this arm, and its
plan must be of what is adopted: the same command line and variables (llama.cpp), or the same arm file (strata-q4, which is measured in its
reproducible mode). A size of `expert_cache` and a `--pcie-frac` that the plan's base has too are conditions of the measurement and are set aside, and
the record says so. A gate that failed is not refused, because the driver decided the phase: the record says `FAIL: <reasons>`.

**The numbers of strata-nemochonk** are those of `engine-numerics/ENGINE-NUMERICS.json` (`overgear.ncnumerics.require`,
[overgear ncnumerics](engine-numerics.md#overgear-ncnumerics)). A record that is a trial, or of another model file, engine, rule, option or command
line than the start has now, is refused with the command that makes it again. One that **did not pass by its figures** is refused too, with the
figures against their limits. The limits are not changed after a measurement. The one thing that accepts such a record is the user's own words, for
the record that they read:

- `--engine-numerics-ok "<the user's words>"`: a driver asks them and quotes them and never writes them itself.
- `--engine-numerics-of <made>`: the `made` time of the record that they were shown (the refusal prints it, and so does `ENGINE-NUMERICS.md`). The
  words of one record do not accept the figures of another: one made at another time is refused, with its own figures, and the user is asked again.
- The words are recorded verbatim: `ADOPT.json` has them under `engine_numerics_ok`, `null` when none were given, and the time under
  `engine_numerics_of`; the record says `NOT PASSED`, which check failed with its figure and its limit, and the words in quotes. Nothing else changes:
  `ENGINE-NUMERICS.json` stays what was measured and the commit is the one it always is.
- The flags are refused when the words or the time are missing, for an arm of another engine, and for a record that passed, so that no record carries
  words that decided nothing.

### The calibration

The start is an argument of the calibration ([multi-engine.md](../../../docs/multi-engine.md#calibration)) and is not in the registry yet: a
calibration takes an idle machine to full load, where this PC has gone off, and whatever comes of it the launcher has no start that was not measured.
The launcher starts the engine, runs the quick suite and stops it; the job is kept in `adopt/CALIBRATION.json`.

- **The launcher is reserved** from before the calibration until everything is written and the model begins to load, so a `/v1` request waits and
  finds the start that was adopted (`overgear.launcher.reservation`). A launcher that another command holds is asked again for at most an hour; a
  calibration that it is at already is waited for, at most 4 hours.
- **An engine that runs is not stopped**, because it may be the model that drives the session: ``<its model> is loaded, or loading: an engine runs at
  the launcher, and a calibration needs the card; adopt does not stop it, ...: stop it and adopt in one shell call,
  `scripts/firemine stop && scripts/overgear adopt <slug> --arm <arm.json>` ``. An engine that is `stopping` is waited for, at most 120 s
  (`STOP_WAIT_S`). A picture, a clip or a benchmark is an engine that runs: wait for its end.
- **The engine must be measured**, else nothing is adopted: `<engine> could not be measured with the adopted options (...): <the launcher's reason>`,
  or `launcher answered 502 calibration_failed: ...` when the engine was told to stop, or `the launcher's calibration has no step for <engine>, ...`.
- **It must have run the planned start.** The launcher's `quick` record (`bench.json`) and, for a Strata engine, the run configuration that it wrote
  are compared with the start: `the launcher's calibration ran another launch than the start ...`. A launcher that was not restarted after its code or
  configuration changed is found so.
- **It must be about as fast.** Its median is held to the series' `w1`, which asks the same prompt, and to no other workload. Between 0.9 and 1.1
  times that figure (`adopt.CALIBRATION_BAND`) it agrees; above it the record says that this is not the speed of the user's requests (the suite asks
  one prompt again and again, which the caches flatter); below 0.9 the command refuses. When the series has no `w1` nothing is compared, and the
  record says so (`not_compared`).

### The record and the commit

The start goes into the registry once:
`Registry.set_start(<model id>, {"engine": <arm engine>, "options": <arm options>, "config_patch": <that part of the arm's patch, or null>})`. A start
of the model that names no options, the Control Center's and the `/v1` switch's, now uses them; a request's own options win key by key.

The record is `overgear/templates/adopt-record.md` filled from the campaign's files, put before the line `## What would make the models faster here`
of `docs/amd-rdna3.md`, under `## <model name> installed by overgear (<date>)`. It says:

- the model, its quantization by the tensors' size, and what the engine serves in another type than the file holds;
- the adopted start, with its configuration change and where each part of it is held (`Launch:`);
- the quality: the KL20 against the reference with its interval, the refusals with their limit and the `cautions`, whether the limits passed;
- the speed as a table, **the user's workloads first** (`u2`, `u5`, `cc`, `ccn`): the old and the new tok/s, the change, the change in decode time,
  the slowest run of each side and the word of the series; a row `<workload>.read` is the prompt reading. `w1`, `w2`, `w4` and `w5` ask one prompt
  again, which flatters the engine, and the text says so;
- the machine that it was measured on, the numerics verdict, and the calibration.

The commit is `docs(models): <model name> installed by overgear, <best workload> <tok/s> tok/s`, by `overgear <overgear@localhost>`, with no hook, no
signature and **no push**. It takes only the record, `repo_files` and the recipe file; what else is changed or staged stays as it is. The best
workload is the fastest evaluated one of the user's, else the fastest evaluated one.

### An adoption in the place of another

`adopt <slug> --again --arm <arm.json>` is for a campaign whose phase `adopt` is `done`: a faster arm, which the loop of
[improve](improve.md#overgear-improve) kept (`improve/ARM.json`) or which a series of the campaign judged, takes the place of the start that the
launcher has. It opens no phase and decides none; the steps and the ways back are those above. What differs:

- **What the arm is compared with** is the start that the registry has now (`overgear.adopt.plain_start`). When the registry has the arm's own start
  (somebody wrote it by hand), the old side is the start that the loop began with, and the registry is not written. An engine that was built again
  since that series leaves nothing to adopt, and `improve` says so. When the registry has a start that the campaign neither adopted nor measured, the
  arm is refused:
  `arm <name> (<start>) is not adopted: the launcher starts <model> with <start>, which this campaign neither adopted nor measured; compare them first: scripts/overgear improve <slug> --base <the arm.json of that start>`.
  An arm that was adopted already is refused too: `there is nothing to adopt again`.
- **The speed** is that of the newest finished A-B-B-A that judged the arm in that start's place, and the decision rule must keep it. The record has
  every series of the loop's chain of winners.
- **The numbers** are those that the loop proved ([improve.standing](improve.md#improvejson)). What is missing is refused with its commands:
  `arm <name> is not adopted yet. <what is known> What is left to do: ...`.
- **The quality** is of the model's file, which does not change: the record names the one of the adoption before.
- **The words**: the heading `## <model name> made faster by overgear (<date>)`, the commit
  `docs(models): <model name> made faster by overgear, <workload> <tok/s> tok/s`, and the user's line
  `Più veloce <model name>: <workload> <tok/s> tok/s (prima <tok/s>), commit <8 digits> (locale, nessun push).`
- `adopt/ADOPT.json` is the new adoption's; the one before stays as `adopt/ADOPT-<n>.json`.

**Every adoption moves the campaign's loop**, the first one too: the start and the base of `improve/IMPROVE.json` are then the arm that was adopted
(`overgear.improve.stand_at`). An adoption is refused while the loop runs, and `improve` while an adoption is not at its end.

### An adoption that was cut

A kill or a power-off can fall anywhere. **Wherever it falls, the launcher starts the model with the start that it had, or with the new one,
measured**, and the same `adopt`, run again, carries the adoption to its end with no step by hand. It goes by `adopt/PREVIOUS.json`, which is removed
at the end:

- **cut before the registry was changed**: the start and the repository are as they were. The adoption is made from the beginning.
- **cut between the registry and the commit**: the start that the model had, the two files and the index are put back
  (`the adoption of <slug> was cut (a kill, or the machine went off) before its commit: what it had written in the launcher's registry and in the repository is taken back`),
  and the adoption is made again.
- **cut after the commit**: what is missing of the report, the journal and the decision is written, and nothing is done a second time. With `--arm`
  the arm that was adopted the command ends there, with exit code 0.

Until then `next` prints the `adopt` command, `status` says it, and `decide` and `skip` refuse to close the phase
([overgear decide](campaign.md#overgear-decide)).

What is somebody else's is left alone: a start that the registry got since, and a record or a recipe that somebody worked in since. The latter refuses
the command and says the two ways out: commit the adoption's files as they are, or put that one back. A process that is still at it refuses a second
one.

Keys of `adopt/PREVIOUS.json`: `at`; `pid` and `pid_start` (the process that adopts); with `--again`: `again`, `arm` and `replaced` (the name that the
`ADOPT.json` of before is kept under); and, from just before the registry is changed: `head` (the last commit of before), `start` (the start that the
model had), `files` (the files of the commit, each with the SHA-256 of its new text), `report` (`ADOPT.json` without its `commit`), `headline`, `said`
(the user's line) and `recipe`.

## ADOPT.json

`adopt/ADOPT.json`, written after the commit:

- `arm`: the arm that was adopted: `file`, `name`, `model_id`, `engine`, `options`, `sampled` and `config_patch` (whole).
- `start`: what went into the registry then: `engine`, `options` and `config_patch` (the part of the arm's that the launcher's configuration did not
  hold when `adopt` ran). The start of today is in `registry.json`.
- `launch`: what the speed is of: `sid` (the series), `arms` (those whose figures the record has), `launch` (the start as the launcher would build it:
  `options`, `argv` with `<port>` and `<arm>`, `env_set`, `binary_sha256`, `server_sha256`, `run_configs`) and `isolated` (the options that overgear's
  arms set and the start does not: `overgear.arms.ISOLATION_OPTIONS`, `{"expert_profile": "off"}` for strata-nemochonk).
- `calibration`: `choice` (the engine that the launcher would choose), `engines` (`engine`, `state`, `decode_tok_s`) and `quick`: the launcher's
  record (`record`, `n`, `median`, `min`, `max`), the series' `w1` that it was held to (`reference`: `workload`, `tok_s`), `ratio`, `band`, `within`,
  and `not_compared`: why nothing was compared, else `null`.
- `record_heading`: the heading of the record in `docs/amd-rdna3.md`.
- `again`: whether it took the place of another adoption. `was`: the start that gave its place, else `null`.
- `recipe`: the recipe file of the commit, or `null`.
- `engine_numerics_ok`: the user's words, verbatim, that accepted a record that did not pass, else `null`. `engine_numerics_of`: when that record was
  made.
- `commit`: the 40 digits of the local commit.
