# Batches

## overgear batch

```
scripts/overgear batch new --codes <c1,c2> [--budget-minutes <N>]
scripts/overgear batch run <id> [--budget-minutes <N>] [--here]
scripts/overgear batch wait <id> <job> [--max-minutes <N>]
scripts/overgear batch show <id>
scripts/overgear batch pause <id>
scripts/overgear batch resume <id>
```

A batch takes code jobs ([overgear code](code-jobs.md#overgear-code)) from a task to a verdict on the one GPU of this machine. The ids are `b1`, `b2`,
... Its runner alternates GPU turns, where checks and series run, and brain turns, where a model edits code.

- `new --codes <c1,c2>`: makes the batch from existing code jobs. The time of one run is `--budget-minutes` (default 480); the most attempts that
  Claude may make is `config["overgear"]["claude_attempts"]` (default 2). A job that [`improve`](improve.md#overgear-improve) made gets its speed
  series, `speed-<code id>`, with the numerics of a faster variant (`overgear.improve.speed_of`). It prints for each job its series, or
  `no speed: no loop made <code id>`, and `next: scripts/overgear batch run <id>`.
- `run <id>`: starts the runner as a job and prints `next: scripts/overgear batch wait <id> <j>`. `--here` runs it in this process. Exit code 0: the
  batch is `done`; 4 (`overgear.batch.STOPPED_CODE`): it stopped before every job had a verdict, and `run` again goes on; 6
  (`overgear.batch.PAUSED_CODE`): paused, `resume` goes on; 1: an error, `run` again goes on; 143: SIGTERM.
- `wait <id> <job>`: prints the log as it arrives and returns the exit code of the job, or 124 after `--max-minutes` (default 30).
- `show <id>`: the state and why, the budget, one line per job, per series and per turn. It changes nothing.
- `pause <id>`: the runner stops within seconds; `show` says `paused` then. Pausing a batch that nobody runs keeps its next run from starting.
- `resume <id>`: takes the pause back and starts the runner. Refused while a runner holds the lock, and for a batch that is `done`.

One runner works at a time in the lab: `<lab root>/batches/RUN.lock` holds the id of the batch that runs. `bump adopt`, `bump undo` and
[`mend`](mend.md#overgear-mend) hold it too, so that no batch starts while an engine is replaced.

### The turns

**What needs no GPU** runs first, between the turns, with the GPU lock held because it takes every core: the base variant of a job is built once for
all the jobs of the same base, and the checks are tried on it (`overgear.batch._Run.precheck`). A took-effect check must fail there, with its
`base_exit` when it names one, or the job is `refused` with `no check that can fail: ...`; each other check must pass there, or it is `refused` with
`no check can pass: ...`. The results are kept in `PRECHECK.json` of the base's directory, one for each check and build; delete the file to run them
again. A check that the machine ended (its timeout, the OOM killer) is not kept, no job is refused for it, and the batch stops. A job whose base
patches have changed since it was made is refused alone.

**A GPU turn** takes the GPU lock and the launcher's reservation once: the launcher stops the brain, and requests to it wait. In it run the checks
that need the GPU, then each speed series that waits, then the numerics of a faster variant. A reservation that the launcher dropped stops the batch:
what ran meanwhile is recorded nowhere, and the next run makes it again. A brain that is found loaded stops it too
(`the brain is loaded during a GPU turn`).

**A brain turn** holds the GPU lock and no reservation: every job that is `ready` gets one attempt after the other, until something waits for the GPU
and each has had one, or the turn has run `overgear.batch.BRAIN_TURN_MINUTES` (60) while a built job waits. The attempts of Claude stop at
`claude_cap` for the whole batch.

- **The model** of a `local` attempt is the one that `config["overgear"]["local_models"]` gives to the job's kind, else the brain, `claude_code.model`
  (`overgear.drivers.brain`). The launcher loads it by its own switch (`overgear.launcher.load_model`). Jobs of the model that is loaded go first.
- **With `config["overgear"]["brain_options"]`** ([MODES.md](../MODES.md#the-drivers-of-a-code-job)) the runner starts the brain itself with those
  options (`overgear.launcher.start_model`: `POST /api/engine/start`; 400 `bad_options` for one that the engine cannot take). While the launcher
  answers one of `overgear.launcher.BUSY_CODES` (`engine_busy`, `bench_running`, `gpu_reserved`) it asks again every `overgear.launcher.LOAD_POLL_S`
  (5 s). An engine is the turn's from the moment the launcher accepts the start.
- **The runner stops no engine that it did not start.** A brain that is up already is used as it is, and another model that is up is replaced through
  the launcher's switch: the journal says that `brain_options` were not applied.
- **The card is free when a brain turn ends** (`overgear.batch._Run.release_brain`): the model that the turn had loaded is stopped once its requests
  are served, within `overgear.launcher.STOP_WAIT_S` (120 s); after a pause, the end of the window or a SIGTERM at once
  (`overgear.launcher.stop_engine`).
- **A model that does not start gives its turn** for the rest of the run (`overgear.batch._Run.load_brain`), to the first that starts of the models
  that passed their works check ([BRAIN.json](exams.md#brainjson)). The user is told once:
  `Il motore di overgear <id> non parte: i lavori sul codice vanno avanti con <other id>.` When none starts, the batch stops with the launcher's
  words. A batch with a `brain` of its own (an exam) never gives its turn.
- **A model that repeats itself gives the job**: a session that makes the same call again and again is stopped, another session tries, and after the
  second one of a model on the job the next model does (`overgear.code.worn_out`). With none left the job is `failed`.

A brain turn follows when no GPU turn has anything to do. The batch is `done` when every job is `passed`, `failed`, `refused` or `escaped` and every
series is `done`, `skipped` or `screened`.

### The speed series of a job

A series is made when its job has `passed`, as an A-B-B-A of the job's variant against the base variant. When it says `faster` on `u2`, `u5` or a
prompt reading, and `slower` on none, the numerics follow in the same turn ([BATCH.json](#batchjson), `numerics`).

**A series that stops** for the state of the machine (a card that does not become free, an engine that an update of the system broke) stops the batch:
the entry stays `created` and `scripts/overgear batch run <id>` goes on from its files; do not finish it by hand. For what no later run changes (rules
that were edited, another model file, a series that was given up) the entry is `skipped` with the reason and the batch goes on. Engines that do not
start stop the batch once, and the second time (`overgear.batch.MAX_START_STOPS`) the entry is `skipped`.

**A check that waits for a series.** A check that the job names in `late` ([JOB.json](code-jobs.md#jobjson)), such as llama.cpp's operator test of
four minutes, is run only when the series says faster (`overgear.batch._Run.waits`, `overgear.batch._Run.run_owed`): most commits are not. Until then
the job is `passed (check backend-ops not run)` and owes it: `bump new --carry`, `clues land` and the cookbook refuse such a job. When it fails after
the series, the job is `failed` and its numerics are not made. When the machine ended it, it runs once more, and the second time it counts as failed.
When the engines of the job's own arms do not start, the owed check is asked first, on a fresh base: a check that fails there is a broken card.

**One base pair for a batch.** After the first series whose two base arms agree, the next jobs on the same start are looked at with one arm each
beside that pair (`overgear.batch._Run.screened`, the exploration `screen-<sid>`). When a workload or a prompt reading is `better`, the A-B-B-A is
run, and only its words count. When none is, the entry is `screened`: that is no verdict, the job stays `passed`, and its series is given up. The pair
is of arms that ran whole and undisturbed, on the machine as it is now, and that are not apart from one another (`overgear.explore.apart`). An exam
and the final job of a pin bump are never looked at so.

**A commit that the model never runs** gets no series (`overgear.batch._Run.leaves_out`): the entry is `skipped` with `never_runs`. This holds for a
scouted commit whose files make shaders and nothing else (`overgear.reach.makes_only_shaders`), when each shader that differs is one that this start
does not run (`overgear.reach.never_runs`): it needs cooperative matrix 2 and the card does not have it (`overgear.batch.CARD_QUESTION`), or its name
holds a quantized type that no file of the start has, nor its K/V cache. Everything else, and every doubt, is measured. The commit stays open for
every other start.

**A commit that this build does not compile** ends its job at the first attempt (`overgear.batch._Run.never_reaches`): `reaches-build` exits 3 and the
tree has all of the commit but for files that the build does not compile. A session that is asked to make that check pass could only write what is not
the commit's.

### Time, pause and the window

- **The budget** is looked at before each unit of work (a check set, an attempt, a build, a series), never inside one. A session lasts at most
  `min(overgear.code.SESSION_TIMEOUT_S, the time the budget has left)`, and none starts with less than `overgear.batch.MIN_SESSION_S` (300 s) left.
  One that the budget cut is `paused` and given back.
- **The window** `config["overgear"]["window"]` is `{"start": "HH:MM", "end": "HH:MM"}`, local time; it may span midnight. Without it a batch runs at
  any hour. Outside it the batch is `waiting`: it holds nothing, and goes on when the window opens (`overgear.batch._Run.wait_for_window`). The time
  waited is no part of the budget.
- **A pause or the end of the window** is found by a watcher thread every `overgear.batch.PAUSE_POLL_S` (5 s). It stops what runs as a SIGTERM would.
  An attempt that is cut so does not count; a check set and an arm that were running are made again. A `PAUSE` file that is there when a run starts
  stops it before anything is done: `resume` takes it back, `run` does not.
- **After a kill** `run` goes on from the states of the jobs: it stops what an earlier runner left (`RUNNING.json`), mends an attempt that was cut
  (`overgear.code.recover`) and goes on.

The runner removes every `ANTHROPIC_*` variable from its own environment: it measures, and no model drives it.

## Files of a batch

In `<lab root>/batches/<id>/` (`overgear.batch.batch_root`): `BATCH.json` (below); `DIARIO.md`, the journal (`created`, `batch`, `job`); `jobs/`, the
runner's jobs and logs ([A job file](dossier.md#a-job-file)); `RUNNING.json`, the process group that runs now (`what`, `pgid`, `start_ticks`).

The checks are in the job's directory ([Files of a code job](code-jobs.md#files-of-a-code-job)): `precheck/` on the base (a result that an earlier job
left has its log in that job's), `attempts/<n>/checks/` of an attempt, `card/` what the engine said of the card.

### BATCH.json

- `id`, `created`, `codes` (the jobs, in order), `budget_minutes`, `claude_cap` and `claude_used`.
- `brain`: the registered model that every `local` session runs on (an exam's), or `null`: the configuration's, by the kind of the job.
- `turns`: for each: `kind` (`gpu` or `brain`), `start`, `end` (`null` for one that runs or was cut). `waiting_s`: the seconds spent outside the
  window.
- `state`: `new`, `running`, `waiting`, `paused`, `done` or `stopped`. `why`: what stopped it, or when the window opens, else `null`.
- `speed`: for each series:
  - `code` (the job), `exam` (or `null`), `campaign`, `sid`, `old_variant` (what the `old` arm runs; `null`: the pinned engine) and `spec`
    (`model_id`, `engine`, `options`, `config_patch`, `workloads`).
  - `state`: `waiting` (the job has not passed), `created` (made and not finished), `done`, `skipped` or `screened`, with `why`. `never_runs`: true
    when the start runs nothing of the commit. `start_stops`: why engines did not start.
  - `no_numerics`: the sentence that says why numerics would measure nothing (the change touches only what the drafter reads).
  - `numerics`: `false`; `true` (when the series is faster); `"always"` (a pin bump's); then the record: `state` (`passed`, `failed` or `skipped`),
    `why` and `dir`: `<campaign>/numerics-<code id>`, or `engine-numerics-<code id>` for strata-nemochonk. They are `skipped` when the series says
    `slower` somewhere or `faster` nowhere (`the series says faster on no workload (...)`), or on `w4` alone, which is no primary workload; when the
    plan was refused (`the plan was refused: ...`); or when no series was run. A failed one does not stop the batch.

A series that was cut, and is gone on with more than `verdict.max_arm_gap_minutes` (20) after its last arm, has its arms put aside in
`<series>/stale-<n>/` and runs all four again.
