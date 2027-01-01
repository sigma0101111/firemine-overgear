# 10. adopt

What it does: ends the install. It has the launcher calibrate the model with the start that is adopted, makes that start the model's own in the
launcher, writes the record in `docs/amd-rdna3.md`, teaches the cookbook what the campaign measured, and commits it, locally, once. It checks
everything before it writes anything, and it is **not a job**: it runs in the foreground for some minutes, under the GPU lock and the launcher's
reservation. What each step writes is in [overgear adopt](../reference/adopt.md#overgear-adopt).

**Which arm.** `<arm.json>` is:

- the arm file that `confirm` took as `--new`, the arm that won;
- or, when nothing was confirmed (no survivor, or no change was `faster`), **the baseline's winner**: copy its object from
  `series/baseline/SERIES.json` (`arms`), remove `workloads`, and keep every other field as it is. Which arm is the winner is your reading of
  `series/baseline/RESULT.md`: the highest tok/s on the primary workloads. Its record says `baseline only: nothing was compared`, with no old side and
  no change.

`adopt` takes the arm's speed from a finished series of the campaign that ran the start **as the launcher would build it now**. An engine that was
rebuilt, or a variable that the launcher sets since, is refused with the field that differs: measure the start as it is (`baseline`, or a `confirm`
with it as the new side).

A start is an engine, its options and its `config_patch`, and nothing more: an arm with a `variant`, an `env`, `extra_argv` or a `draft_route` is
refused (check 5).

**An arm of strata-nemochonk** needs the record of phase 9, `engine-numerics/ENGINE-NUMERICS.json`, made for this arm and passed. When it has none,
run `scripts/overgear ncnumerics <slug> --arm <arm.json>`. One that did not pass by its figures alone is taken only with the user's own words:

```bash
scripts/firemine stop && scripts/overgear adopt <slug> --arm <arm.json> --engine-numerics-ok "<the user's words>" --engine-numerics-of <made>
```

The words are the user's: a driver never writes them itself. Tell them the figures against their limits and the time of the record (`made`), ask them,
and quote them. The record says `NOT PASSED`, the check that failed and their words, and `ADOPT.json` has them under `engine_numerics_ok`. The flag is
refused for an arm of another engine, for a record that passed (it needs no words) and when empty; words that were given for one record do not accept
another.

**Command.** Before it: no overgear job runs, `git status --porcelain -- docs/amd-rdna3.md overgear/recipes` prints nothing (a change there is
somebody's own work: the user commits or undoes it), and the user does not need the card, which the calibration takes. In mode 2 this step is
**(Claude)**.

The calibration needs the card, and `adopt` does not stop an engine itself, because the engine may be the model that drives you. So stop the engine
and adopt **in one shell call**, with `&&`:

```bash
scripts/firemine stop && scripts/overgear adopt <slug> --arm <arm.json>
```

`next` prints `adopt` alone: type the stop before it. When the launcher serves the model that drives you, this is the only form that works: after a
stop in a call of its own, your next request loads your model again. When `firemine stop` says `the queue of pictures and clips waits: ...`, tell the
user, who lets them go on with "Riprendi" on the Immagini or Video page.

**Expected output.**

```text
GPU reserved at the launcher: its engine is stopped
calibration: <engine> loading
calibration: <engine> measuring
calibration: <engine> measured, <tok/s> tok/s
GPU released at the launcher
the launcher serves <model id> with the start that was adopted
recipe: overgear/recipes/<arch>--<engine>--<memory>.json, what campaign <slug> learned, committed with the record
Installato <model name>: <workload> <tok/s> tok/s, commit <8 digits> (locale, nessun push).
file: ~/.cache/firemine/overgear/<slug>/adopt/ADOPT.json
file: ~/.cache/firemine/overgear/<slug>/adopt/CALIBRATION.json
next: scripts/overgear brain check <model id>
```

A line that says why the launcher does not serve the model is no failure: the adoption is whole, and the next request that names the model starts it.
`--not-loaded` leaves the card free (a night adopts so).

**After it, one real tool call.** The command of the last line loads the adopted model and has a session on it use one tool
([overgear brain](../reference/exams.md#overgear-brain)). It is a job: wait with the `brain wait` that it prints, in the background, and make no
request before it has ended, because yours would load another model over this one. In mode 2 both commands are (Claude). Exit code 0: it used the
tool. 5: it did not, in two sessions, or its engine did not start: tell the user why, the last line says it in Italian. 1: nothing was judged, and
`next` asks again; after two such ends tell the user and leave it. The model stays installed whatever the job ends with.

Then `next` says `scripts/overgear improve <slug>` ([Making an adopted engine faster](improve.md)), and `campaign complete` when that loop has
finished and nothing it kept is left to adopt.

**Checks.**

1. **The commit.** `git log -1`: author `overgear`, subject `docs(models): <model name> installed by overgear, <best workload> <tok/s> tok/s`.
   `git show --stat HEAD` lists `docs/amd-rdna3.md`, the `repo_files` of the campaign (the draft vocabulary of phase 4), the recipe file and **nothing
   else**. Nothing was pushed: do not push.
2. **The record**, the new section of `docs/amd-rdna3.md`: the model, its file, the start, the quality, the speed table, the numerics verdict and the
   calibration. It is made from the campaign's files; add nothing by hand without saying so.
3. **The start.** `GET /api/models` shows it as `start`. Every start of the model that names no engine or the adopted one begins with it, and a
   request's own options win key by key ([multi-engine.md](../../../docs/multi-engine.md#adopted-start-options)).
4. **The recipe.** `scripts/overgear cookbook show <slug>` prints the campaign's entry. `recipe: none, <why>` is right for a campaign with no screen
   and no patch series; a file that cannot be read is a damaged dossier: tell the user. A campaign that is not adopted is learned with
   `scripts/overgear cookbook learn <slug>` ([The cookbook](cookbook.md)).
5. **An arm that carries a `config_patch`** is adopted like any other, **with the same arm file that `confirm` took as `--new`**. The change goes into
   `options.start.config_patch` of the model's entry, for the starts of this model alone: the launcher's configuration is not written and nothing is
   restarted. In `adopt/ADOPT.json`, `arm.config_patch` is what the arm carried and `start.config_patch` what the start has of it (`null` when the
   configuration holds all of it already). What no start holds goes elsewhere, and the arm that comes of it is another arm, which `confirm` judges
   first:
   - a code change (a `variant`) goes into `scripts/*-patches` with the user's yes: [Carry a change that measured faster](bump.md);
   - an `env` or an `extra_argv` goes into the arm's `config_patch` ([Arm files](../reference/arms.md#arm-files));
   - a `draft_route` is of the requests of a series: take it out.

**Write in PIANO.md.** Under `## adopt`: the arm adopted (its file, engine, options and `config_patch`), the numbers that justify it, what was left to
do by hand and why, and the commit. The command has decided the phase already; write the line anyway (the second is for a baseline arm):

```bash
scripts/overgear note <slug> "adopted <arm name> (<engine>, <options>): <workload> <old> -> <new> tok/s (<change> %); commit <8 digits>, local"
scripts/overgear note <slug> "adopted <arm name> (<engine>, <options>), the baseline's winner: <workload> <tok/s> tok/s; commit <8 digits>, local"
```

Then tell the user, in Italian: the model, the engine and its options, the speed, the commit (local, not pushed), and what stays for them (the push,
the deletion of what the campaign made on the disk, a code change you proposed).

**A faster arm for a model that is adopted already.** When `next` prints it, in one shell call as above:

```bash
scripts/firemine stop && scripts/overgear adopt <slug> --again --arm <campaign>/improve/ARM.json
```

The arm that the loop kept takes the place of the start that the launcher has: the same calibration, a record of its own, one local commit, and the
loop goes on from there ([An adoption in the place of another](../reference/adopt.md#an-adoption-in-the-place-of-another)). Its last line,
`Più veloce <name>: ... (prima ...)`, is for the user. It never needs a `reopen`, and nobody writes a start into the registry by hand.

**If it fails.** A refusal before the phase starts has written nothing. A failure after it puts back what was done and leaves the phase `running`:
remove the cause and run the command again. A kill or a power-off leaves a model that can be used, and the same `adopt`, run again, carries the
adoption to its end ([An adoption that was cut](../reference/adopt.md#an-adoption-that-was-cut)). The line you see, then what to do; a message that is
not here says itself what to do.

- `overgear: ...: an engine runs at the launcher, and a calibration needs the card`: run exactly
  `scripts/firemine stop && scripts/overgear adopt <slug> --arm <arm.json>`, as one call; never `scripts/firemine stop` in one call and `adopt` in the
  next. The stop also ends a picture, a clip or a benchmark: wait for the end of that first.
- `launcher answered 409 gpu_reserved`: another job held the GPU for an hour: wait for it. `409 reservation_lost`: the launcher was restarted
  meanwhile and everything is put back: run the command again, with the stop.
- ``arm <name> has <variant, env, ...>: a start in the registry holds an engine, its options and its config_patch, and nothing else``: check 5.
- `docs/amd-rdna3.md has uncommitted changes`, or the same of the recipe file: tell the user: they commit it or put it aside, and you run the command
  again. Never commit, stash or revert it yourself.
- `docs/amd-rdna3.md already has the record <heading>`: another campaign adopted this model today. Tell the user; the heading has the date, so
  tomorrow the command is not refused for it.
- `no finished A-B-B-A series of campaign <slug> judged arm <name> as its new side`, or `whose fields differ from the arm file's (<fields>)`: give the
  file that `confirm --new` took, or the baseline's arm as `series/baseline/SERIES.json` has it.
- `the baseline's arm <name> failed, so it has no speed to record`, `has no workload that was evaluated with a speed of the arm`: repeat the series,
  or take another arm.
- `it does not keep the arm under the decision rule of the campaign`: the series says `slower` on a workload, or `faster` on nothing that counts
  ([phase 8](08-confirm.md)). Confirm it again once the cause is gone, or adopt the baseline's winner.
- `<path> does not gate arm <name>`, `the numerics of arm <name> were made on another launch than the start as the launcher would build it now`: phase
  9 judged something else. Give the arm as the numerics had it, when a series judged that one; what changed in the launcher is the user's to undo;
  else the arm needs a new campaign: tell the user. `numerics`, `skip` and `reopen` refuse a phase that is decided.
- `<path> is missing`: put the file back. `NUMERICS.json` is made again with `scripts/overgear run <slug> -- numerics-run <slug>`, `QUALITY.json` by
  its command after `scripts/overgear reopen <slug> quality "<why>"`.
- `the engine's numerics record <path> did not pass: <reasons>`: the user's words, as above. When it is of another arm, model, engine or rules, or
  names a reference that changed, no words lift that: make it again, `scripts/overgear ncnumerics <slug> --arm <arm.json> --again "<why>"` (`reopen`
  the phase `numerics` first when it is decided).
- `<slug> is not adopted while its loop runs`: wait for the job of `improve-run`, or stop the loop with the printed command.
- `the adoption was cut before its end` (at `decide` or `skip`): run that `adopt` again, with the stop before it.
- `the adoption of <slug> was cut ... before its commit: what it had written ... is taken back`,
  `... after its commit <hash>: the model is adopted, and what was left to write of it is written`: lines of the progress, no errors. Tell the user
  that the PC went off, or what killed the command.
- `<file> is neither as the last commit has it nor as the adoption wrote it`: somebody worked there after the cut: tell the user, then run the
  command again.
- `the machine went off at <time> (...) with this step under way`: tell the user, with the figures of the message; with their yes, in one shell call:
  `scripts/firemine stop && scripts/overgear --after-power-off adopt <slug> --arm <arm.json>`.
- `the launcher's calibration ran another launch than the start as it would build it now`: the launcher runs since before its configuration or its
  code changed. With the engine stopped, `systemctl --user restart firemine-serve`, then the same `adopt`.
- `could not be measured with the adopted options`, `400 invalid_start`: the engine did not load with this start. Nothing is adopted; tell the user.
  `502 calibration_failed`: somebody pressed Stop: run the command again. With `La scheda video non risponde: riavvia il PC.` the PC has to be
  restarted first.
- With `--again`: `arm <name> is not adopted yet. ... What is left to do: ...`,
  `judged arm <name>, on the engine as it is now, in the place of the start`: run the printed commands in their order, then the adoption.
  `the launcher starts <model> with ..., which this campaign neither adopted nor measured`: tell the user both starts; with their yes run the printed
  `improve --base`. `is of a first adoption that was cut and whose phase a person closed then`: tell the user.
- `git <command> failed in <repo>`: read git's words. After a kill, git may find its own `index.lock`, which no process holds any more: do what its
  words say.
