# overgear procedure

How a campaign is driven by hand, and every other road of overgear, one file each. A model that the user asks for is installed by
`scripts/overgear upgrade "<X>"`, which runs the same phases and decides by rules ([overgear upgrade](reference/upgrade.md#overgear-upgrade)): this
page is for a campaign that they want driven by hand, or that somebody began. Read this page once, then the file of the phase you are in.

| Phase | Commands |
|---|---|
| [1 intake](procedure/01-intake.md) | `intake` |
| [2 quality](procedure/02-quality.md) | `refusals`, `quality` |
| [3 engines](procedure/03-engines.md) | `engines` |
| [4 drafters](procedure/04-drafters.md) | `drafters`, `drafters-vocab` |
| [5 baseline](procedure/05-baseline.md) | `baseline` |
| [6 profile](procedure/06-profile.md) | `profile`, `profile-report` |
| [7 screen](procedure/07-screen.md) | `screen`, `screen-report` |
| [8 confirm](procedure/08-confirm.md) | `confirm` |
| [9 numerics](procedure/09-numerics.md) | `numerics`, `ncnumerics`, `probe`, `exact` |
| [10 adopt](procedure/10-adopt.md) | `adopt` |

| Another road | Commands |
|---|---|
| [From a name to a file](procedure/find.md) | `find`, `fetch`, `duel` |
| [Novelty checks: "is this true?"](procedure/novelty.md) | `duel`, `baseline` |
| [Moving an engine's pin](procedure/bump.md) | `bump` |
| [An engine that does not start](procedure/mend.md) | `mend` |
| [Making an adopted engine faster](procedure/improve.md) | `improve`, `findings`, `experts` |
| [Trying one idea](procedure/explore.md) | `explore`, `same`, `kernel` |
| [A research night](procedure/night.md) | `scout`, `families`, `batch`, `night` |
| [Pull requests and other engines](procedure/upstream.md) | `prscout`, `strangers` |
| [Code jobs and exams](procedure/code-jobs.md) | `code`, `batch`, `exams` |
| [Engines that overgear writes](procedure/written-engines.md) | `arch` |
| [Clues of a campaign](procedure/clues.md) | `clues`, `review` |
| [The cookbook](procedure/cookbook.md) | `cookbook` |
| [The hours of the card and the machine](procedure/hours-and-machine.md) | `hours`, `machine`, `clean` |

## How to read a phase

- Type the commands from the root of the repository. `<slug>` is the campaign's name, `<sid>` a series', `<job>` a job's (`j1`).
- Every command ends with a `next:` line, and `scripts/overgear next <slug>` prints it again at any time. In the log of a job the lines of its clues
  come after it ([Clues of a campaign](procedure/clues.md)).
- A `next:` line with `<...>` in it is a template: the file of the phase says what to put there.
- A `next:` line that begins with `stopped by the user` is no command. They want the card: start nothing and end here
  ([resume](MODES.md#resume-after-a-crash)).
- **(Claude)** marks a step that writes a file, deletes one, or runs another program than `scripts/overgear`. In mode 2 the executor may not do it: it
  writes a `note` that names the step, and stops. In mode 1 the brain does it itself, unless the step says "in mode 2" or why the brain cannot
  ([MODES.md](MODES.md)).
- The outputs shown are those of real campaigns, copied as they were, with paths shortened (`...`). The numbers are those models' on their day.

## Who decides what

| What | `upgrade` | A campaign driven by hand |
|---|---|---|
| Which model a name means, which file, the context they did not say | rules (`overgear.choose`); the user when the name fits more than one model | the driver, who shows the user what `find` lists |
| The decision that closes a phase | rules (`overgear.settle`, `overgear.remedies`), written in `PIANO.md` | the driver, with the reason in `PIANO.md` |
| A bump, an engine that is missing | rules: it moves the engine, measures the models in use and takes it back when they lose | the driver, when the user said so |
| A model that refuses or is slow, a context that does not fit, a step that failed twice, a start after the machine went off | the user, with the answers ready | the user |
| What leaves the disk | the user, by the press that names the files | the user |
| A push, a publication, money | nobody: it is not done | the user |
| The reading of a correction of firemine (`clues land`) | not part of an upgrade | somebody other than its writer |

Never drive by hand a campaign that an upgrade is running: `scripts/overgear upgrade --show` says whether one is.
`scripts/overgear upgrade --campaign <slug>` hands a campaign that you drove to the program, which goes on from what you decided.

## Before you start

1. The user's sentence fixes the model file, its quantization and the context. A result that needs another one is a new campaign: stop and ask them.
2. Make the campaign: `scripts/overgear new <model file> --quant Y --context Z` prints its name and the first command. With a name and no file, start
   at [From a name to a file](procedure/find.md). A refusal that names open clues is for the user to read ([Clues](procedure/clues.md)).
3. Every GPU command is a detached job. `refusals`, `drafters-vocab`, `baseline`, `profile`, `screen`, `confirm`, `probe` and `numerics` start their own
   and print its id; so does `duel`, whose job `duel-wait` follows. `series run`, `series resume` and `numerics-run` go through
   `scripts/overgear run <slug> -- <command...>`; never put there a command that starts its own job. `adopt` is no job: it stays in the foreground until
   the launcher has calibrated the model.
4. Wait for a job with `scripts/overgear wait <slug> <job>`. An interactive session starts it with `run_in_background`; the headless executor of mode 2
   runs it in the foreground, because nothing would wake it. Exit code 124 means that the job still runs: call it again.
5. While a job runs do no CPU or disk work on this machine: no build, no test, no search over the repository, `models/` or `~/.cache/firemine`, no other
   agent reading the tree. A busy machine makes the arm `DISTURBED`; it is run again once, and an arm that stays disturbed has no verdict.
6. Never kill a process by name (`pkill -f`, `pgrep -f`): overgear records the process groups.
7. Write the plan in `PIANO.md` before a phase and the decision after it. As you go, `scripts/overgear note <slug> "<text>"`: the next session starts from
   `DIARIO.md`, `PIANO.md` and `stato.json`.
8. A push, a deletion and every commit that is not overgear's own ([the contract](README.md#the-contract)) wait for the user's yes. To make a step of
   `numerics` or of a duel again you delete the file that it wrote: that is a deletion too. A file that `fetch` would replace is refused, and the user
   moves it.

## How a phase is closed

- `decide <slug> <phase> "<text>"` closes a running phase with your decision; `skip <slug> <phase> "<reason>"` closes one that you do not run. The next
  phase does not start while an earlier one is open (`<phase> has no decision`).
- Both refuse while a job of the campaign runs or a series of the phase has no result, and `adopt` is not closed while an adoption that was cut has not
  been run again. `--force "<why>"` passes, and the journal keeps why. `skip intake` is refused until the files are recorded.
- `drop-series <slug> <sid> "<why>"` gives up a series that nobody will finish: `next` stops asking for it.
- `reopen <slug> <phase> "<why>"` makes a phase that is `done` run again: `intake` and `quality`, when their report was written by an older overgear that
  the project no longer reads; `screen`, to add a series with `screen --again`, until `confirm` is done; `numerics` of an engine's own check. The others
  are refused with the reason, and none is reopened after `adopt`. The journal keeps the reason and the decision that was closed.
- The executor of `exec` cannot run `decide`, `skip`, `drop-series` or `reopen`
  ([what is Claude's in mode 2](MODES.md#mode-2-claude-plans-the-local-model-executes)).

A session that has lost the thread runs `scripts/overgear status <slug>` and `scripts/overgear next <slug>`, then reads `PIANO.md` and the end of
`DIARIO.md`.
