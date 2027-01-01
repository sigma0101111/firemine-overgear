# overgear modes

Who drives a campaign, who runs a code job, and how the one graphics card passes from the model that drives to the measurement and back.

An agent, always Claude Code, calls the program, in one of two modes. Everything else is the same in both.

| | Mode 2 | Mode 1 (the target) |
|---|---|---|
| Plans, reviews, decides | Claude, in a normal session in this repository | the local model, the brain |
| Types the commands | a local model, started headless by `scripts/overgear exec` | the brain, through `scripts/firemine claude` |
| Why | a local model is free but weaker at free-form work | it works without Claude: nothing leaves this machine |

overgear itself starts a headless Claude Code session in two places only: `scripts/overgear exec` (one step of mode 2) and the attempts of a
[code job](#the-drivers-of-a-code-job).

## Mode 2: Claude plans, the local model executes

Claude keeps the judgement: what to try, the plan in `PIANO.md`, the `decide` and `skip` of each phase. The executor does one step at a time: it runs
the commands, waits for the jobs and writes down what it did. The loop:

1. Read where the campaign is:

   ```bash
   scripts/overgear status <slug>
   scripts/overgear next <slug>
   ```

   A line that begins with `stopped by the user` is no command: they pressed `Ferma` and want the card. Start nothing and end here
   ([Resume after a crash](#resume-after-a-crash)).
2. Read the page of that phase ([PROCEDURE.md](PROCEDURE.md)) and write the step under its heading in `PIANO.md`: the exact commands, and what "done"
   means.
3. Hand the step to the executor, with the Bash tool's `run_in_background`: the harness wakes you when it ends.

   ```bash
   scripts/overgear exec <slug> --model <q8-id> --task "Run scripts/overgear baseline <slug> --engines llama-vulkan --workloads w2,u2,w5,u5, wait for its job, write the medians in DIARIO.md with scripts/overgear note, and stop." --max-turns 40
   ```

   - Give `--model` every time: the registered id of the model that drives the step (`scripts/firemine models`). Without it `exec` takes the model
     that the launcher has ready, and refuses when there is none:
     `no model is ready at the launcher: pass --model <id> (the local model that drives the step)`. The campaign's own model cannot drive it.
   - One task is one step, in one or two sentences: the slug, the phase, the number to look at. A task that uses the GPU is one whole series, because
     every hand-off costs a reload. `scripts/overgear brief <slug> --task "..."` shows what the executor will read.
   - The executor's output is `<campaign>/exec/<time>.log`. A session that repeated itself was stopped (`DIARIO.md` says so): give the step to another
     model, or do it yourself.
4. While it runs, do no CPU or disk work on this machine: no tests, no builds, no searches over the cache or `models/`. A busy machine makes an arm
   `DISTURBED`.
5. When it ends, read the end of `DIARIO.md`, the log, `RESULT.md` of the series and, where a number looks wrong, its `arm.json`. Then
   `scripts/overgear decide <slug> <phase> "<what you decided and why>"`, and the next step.

**What stays yours.** The executor may run `scripts/overgear` and read files, nothing else, and each page marks your steps "(Claude)": do them before
`exec`, or name their result in the task.

- `new`, `decide`, `skip`, `reopen`, `drop-series`, `adopt`, `bump`, `fetch`, `mend`, `memfit`, `steps`, `arch new`, `arch run`, `arch land`, `upgrade`,
  `clean`, `pause`, `resume`, `brain set`, `clues close`, `clues land`, `clues undo`, `cookbook learn`, `review`, `night` and `ncnumerics --again`:
  each refuses in the executor's environment (`OVERGEAR_EXECUTOR`).
- What writes or deletes a file (an arm file, `PIANO.md`, `NOVELTY.md`) or runs another program (`scripts/build-ref-tool.sh`, `python3`, `ps`,
  `kill`). A line of `next` with `<arm.json>` or `<sid>` in it is a template: name the files in the task.
- What needs the card or the launcher while the executor's model must not come back. The executor sends a request to its model after every tool call
  (a `wait` that returns 124 included), and that request would load the model under the job. Run these with no executor running, then give the
  executor the step that follows:
  - `duel` and `duel-wait`: the hold of a duel stops the local model.
  - `refusals` and `drafters-vocab` are yours too, each with its `wait`: they hold the GPU lock and no reservation, and the launcher would switch the
    engine under them.
  - `bump run` and `bump repair` are yours for the same reason, each with its `bump wait`; so are `bump adopt`, which runs the engine's build script,
    and `bump undo`, which runs it to take the adoption back.
  - `brain check` and `brain set`, each with its `brain wait`.
  - So is `adopt`: it refuses while the executor's model runs. Free the card and adopt in one call:
    `scripts/firemine stop && scripts/overgear adopt <slug> --arm <arm.json>`.

**Permissions.** `exec` starts Claude Code with `--allowedTools=Bash(scripts/overgear:*),Read --permission-mode=dontAsk`, through
`scripts/firemine claude --no-skip-permissions`: any other tool call is refused, not asked. The user's setting `claude_code.skip_permissions` still
holds in mode 1, where the local model runs any command and edits any file.

## Mode 1: the local model drives alone

1. Somebody opens Claude Code on the local model, in this repository. The `overgear` skill loads by itself:

   ```bash
   scripts/firemine claude --model <registered id>
   ```

2. The user says the sentence ("aggiungi X", "installa X a Y con contesto Z"). The skill's table gives the command: `scripts/overgear upgrade "<X>"`,
   with `--quant <Y>`, `--context <Z>` and `--brain` when they said so. **The program drives the install, and the model does not**: it tells the user
   what the command printed and ends. It does not wait for the job, because each of its requests loads it on the card that the job measures on. A
   question of the upgrade goes to the user with its numbered answers, and their number goes back with
   `scripts/overgear upgrade --answer <uN> <question id> <numero>`.
3. **A campaign driven by hand**, when they ask for one or one is under way with no upgrade. The loop, until `next` says `campaign complete` or
   `stopped by the user`:

   ```bash
   scripts/overgear next <slug>
   ```

   Run the command that it prints. A line with `<...>` in it is a template: read the phase's page, write the files that it names, and run it filled
   in. A line that begins with `stopped by the user` is no command: start nothing and end here, with no other request: each one loads you on the card
   again. If it starts a job (`baseline`, `profile`, `screen`, `confirm`, `numerics`, `duel` (`duel-wait`, not `wait`) or `run`), wait for it with
   `scripts/overgear wait <slug> <job>` in the background (`run_in_background`), and call `wait` again when it returns 124. Then check the output as
   the page says, write the plan and the decision in `PIANO.md`, `note` what you found, and `decide` or `skip`.
4. A failure that the documents do not explain: `scripts/overgear note <slug> "<what happened>"`, and stop. The next session starts from the dossier.
5. A campaign is never driven by its own model, in either mode. Every GPU command stops with
   `overgear: the model that drives you (<id>) is this campaign's own model: the GPU reservation would stop it`: drive it from another model, or from
   Claude.
6. **A research night.** When the user asks to look for speed in an engine's upstream or in a model's profile, there is no model to install
   ([A research night](procedure/night.md)). Run `scripts/overgear scout <family>` and `scripts/overgear scout make <sN> --model <id>`, or
   `scripts/overgear families <slug> --make`; tell the user the `scripts/overgear batch run <id>` that they print, and start it only when they say so.
   `scripts/overgear batch pause <id>` gives them the GPU back at once. In the morning read `scripts/overgear batch show <id>`, report the verdicts as
   they are, and leave the adoption to them.

## The drivers of a code job

A [code job](procedure/code-jobs.md) is a change to an engine's source or to firemine's own. Each attempt is one fresh headless session on the job's
`TASK.md`, which overgear's batch runner starts. A **driver** says which model it runs on. What a session may do is in the
[rules of code jobs](rules/code-jobs.md).

- `local`: the brain, the registered model `claude_code.model` of firemine's configuration, or the one that `local_models` gives to the job's kind.
  Started as `scripts/firemine claude --no-skip-permissions --no-memory`. With no brain an attempt is refused (`overgear.drivers.brain`:
  `no brain: set claude_code.model`).
- `claude`: Claude, on the model `claude_model`, over the network and against the user's usage. Started directly, with no engine.

Both give a session two hours for one command and for one request (`BASH_DEFAULT_TIMEOUT_MS`, `BASH_MAX_TIMEOUT_MS`, `API_TIMEOUT_MS`): a build of an
engine is one command, and Claude Code would stop it after two minutes.

A driver makes 3 attempts on a job, then the next one of the list takes over; with no driver left the job is `failed`. The default list is the brain
alone: nothing that overgear does by itself sends code out of this machine.

The brain is changed with `scripts/overgear brain set <model>` ([overgear brain](reference/exams.md#overgear-brain)): the model must drive a tool
first, and it gets a kind of job when it has passed that kind's exams. A brain that does not start, or that repeats the same call without end, stops
no batch: another model that was checked takes its turn, and the user is told ([overgear batch](reference/batch.md#overgear-batch)).

**The configuration** is the section `overgear` of `~/.config/firemine/config.json` (or `FIREMINE_CONFIG`). Every key is optional, and a value that is
not of its form is refused before anything runs. `brain set` writes `claude_code.model` and `local_models` and takes `brain_options` out; every other
key is the user's.

- `config["overgear"]["drivers"]`: an object: a kind (`port`, `patch`, `fix`, `overgear-fix`) to its list of drivers, tried in turn
  (`overgear.drivers.order`), for instance `"patch": ["local", "claude"]`. Default: `["local"]` for every kind.
- `config["overgear"]["claude_model"]`: the model of the `claude` driver. Default: none, and `claude` is refused.
- `config["overgear"]["claude_attempts"]`: how many attempts `claude` may make in one batch. Default: 2 attempts.
- `config["overgear"]["window"]`: the hours of a batch, local time, also across midnight ([below](#give-the-gpu-back-pause-resume-and-the-window)).
  Default: any hour.
- `config["overgear"]["local_models"]`: an object: a kind to the registered model of its `local` attempts (`overgear.drivers.local_models`). A model
  that cannot be started any more (`overgear.drivers.startable`) gives its kind back to the brain. Default: every kind runs on the brain.
- `config["overgear"]["brain_options"]`: start options of the launcher that a batch starts the brain with (`overgear.drivers.brain_options`;
  `POST /api/engine/start`, [multi-engine.md](../../docs/multi-engine.md#suggested-configuration)). Only a batch uses them. Default: the
  launcher's own choice.

```json
{
  "claude_code": {"model": "qwen4-35b-a3b-ud-q8-k-xl-heretic-4243e7"},
  "overgear": {"window": {"start": "22:00", "end": "07:00"}, "local_models": {"patch": "muse-glimmer-1-5-30b-heretic-q4-k-m-876eb3"},
               "brain_options": {"drafter": "dflash2"}}
}
```

`brain_options` is for a drafter that is faster on code than the launcher's choice: drafting changes no answer, only the time, so the faster drafter
costs no quality. An A-B-B-A on the brain's own requests says which one is
([Files of a frozen workload](reference/workloads.md#files-of-a-frozen-workload)).

## A batch alternates brain turns and GPU turns

The brain's engine and a measurement cannot be on the card together. So a batch alternates:

- **A brain turn**: every job that is ready gets an attempt, one after the other. The runner has the launcher load the model of the job's kind, and
  stops at the end what it had loaded. It stops no engine that it did not start: a brain that was already up is used as it is, and the journal says
  that `brain_options` were not applied.
- **A GPU turn**: under one reservation run the checks that need the card, the speed series of the jobs that passed, and the numerics of a variant
  that was faster. A brain that is loaded meanwhile stops the batch (`the brain is loaded during a GPU turn`).
- **Between the turns**, what needs every core and no card: the builds, and the checks without a GPU.

Before a driver works, every check of a new job is tried on the unchanged base: a took-effect check must fail there and every other check must pass
there.

A session that is open on the brain while a GPU turn runs waits for its end ([the hand-off](#the-gpu-hand-off)); after more than 7,800 s it reads a
503 `gpu_reserved`: send the request again when the turn has ended. One batch runs at a time. Whatever stops it, `scripts/overgear batch run <id>`
goes on from the states of the jobs. Do nothing else on the machine meanwhile, and do not edit this repository or the engine checkouts: a change there
during an attempt makes the job `escaped`. The whole behaviour is in [overgear batch](reference/batch.md#overgear-batch).

## Give the GPU back: pause, resume and the window

**Whatever runs**, one command with nothing to name gives the card back, `scripts/overgear pause`, and `scripts/overgear resume` takes it all up again
([overgear pause](reference/night.md#overgear-pause)). For one batch alone:

```bash
scripts/overgear batch pause <id>
scripts/overgear batch show <id>
scripts/overgear batch resume <id>
```

- **`batch pause <id>`** writes the file `PAUSE`. Within `overgear.batch.PAUSE_POLL_S` (5 s), plus the time that the processes take to stop, the
  session, the check or the arm is stopped and the GPU is free. `batch run` ends with exit code `overgear.batch.PAUSED_CODE` (6), and only
  `batch resume` goes on.
- **Nothing is lost.** A session that was stopped does not count against its driver, and its job gets a fresh one. An arm that was cut runs again from
  its start.
- **The window** (`config["overgear"]["window"]`) does the same by the clock: outside it nothing starts, and at its end what runs is stopped as by a
  pause; the same process then waits for the next window (it looks every `overgear.batch.WINDOW_POLL_S` (30 s)) and goes on. The time spent waiting
  (`waiting_s`) is not taken from the budget. No session starts with less than `overgear.batch.MIN_SESSION_S` (5 minutes) left of the window, and one
  that is still running at the end is cut at the end and recorded `paused`; a session may last 2 hours, so a window should end well after the last
  session can finish.

## The GPU hand-off

A GPU command that finds the launcher's engine up does three things by itself:

1. It takes the GPU lock. While another job holds it, it says `waiting for the GPU lock` and the launcher's engine runs on.
2. It reserves the GPU at the launcher, which lets the requests being served finish (at most 120 s), stops its engine, and makes new requests wait.
   The Control Center says what overgear does in a strip on every page, beside the button `Ferma`:
   `overgear lavora: confronto delle velocità (nano), da 2 h 10 min` for a job, `overgear usa la scheda video: <reason>` for a command that somebody
   started in a terminal. `GET /api/status` shows `gpu_reservation`.
3. It runs its arms, releases the reservation and lets the lock go, also after an error. When the reservation is lost on the way
   (`GPU reservation LOST: ...`), the arm that was running counts as disturbed and runs again.

**What the driver sees.** Your request that is being answered is answered to the end. Your next one is held, before its first byte, until the job has
ended and the model has loaded again (about 150 s for a large one). The engine is stopped on purpose: **do not send the request again, do not restart
the launcher, and do not conclude that it hung.** Only a 503 `gpu_reserved` is sent again, once the job has ended.

The job's log says how it went:

- `GPU reserved at the launcher: its engine is stopped`, and `GPU released at the launcher` at the end: all is well.
- `launcher not reachable: GPU lock only`, `launcher has no /api/gpu/reserve: GPU lock only`: it measures without the launcher.
- `launcher busy (<code>): waiting to reserve the GPU`: a benchmark, a calibration or a picture runs there. It waits up to an hour.

The launcher writes its side in `~/.local/state/firemine/serve.log` ([its lines](../../docs/multi-engine.md#gpu-reservation)): who reserved, how many
requests it let finish (`cut` above 0: a stream was longer than 120 s), how long the card was held, and the load of the model afterwards. When that
load fails, the driver's request fails with it: retry once, then read [The local model did not load again after a series](PITFALLS.md).

## Resume after a crash

Nothing is lost at a Ctrl-C, an out-of-memory kill, a reboot or a closed session: the dossier is the state.

**A job that the user stopped is no crash, and you repair nothing.** `Ferma` on their page (`scripts/overgear pause`) ends a job with exit code 143,
as a kill does. The difference is in what `scripts/overgear next <slug>` prints, so ask it first:
`stopped by the user (overgear pause, <when>): start nothing and end here; it goes on when they press Continua`. Do that. `Continua`
(`scripts/overgear resume`) is theirs: never run it unless they tell you to. A duel, a bump and a batch have no `next`: what they stopped is in
`~/.cache/firemine/overgear/lab/PAUSED.json`.

1. `scripts/overgear status <slug>` and `scripts/overgear next <slug>`. When a series was left half way, `next` prints its resume command: run exactly
   that. The end of `DIARIO.md` says how far it went.
2. A job that still runs is left alone: `scripts/overgear wait <slug> <job>`. One whose process is gone is recorded `failed` by `wait`.
3. Look at the machine: the card must hold under 1.5e9 bytes of VRAM. It is the one whose `device` file says `0x744c`; its number changes between
   boots.

   ```bash
   for d in /sys/class/drm/card?/device; do [ "$(cat $d/device)" = 0x744c ] && echo "$d: $(cat $d/mem_info_vram_used) bytes of VRAM in use"; done
   ps -eo pid,ppid,pgid,args | grep -E "[l]lama-server|[s]trata"
   ```

   The launcher's engine is stopped by the reservation, and the engine of the arm that was cut by `series resume`. Only an engine whose parent is gone
   (`PPID` 1) and that nothing names is yours to stop, with `kill -TERM -<pgid>`, never by name. If you cannot tell which is which, ask the user.
4. Resume the series (never `series run`, which refuses one that has started):

   ```bash
   scripts/overgear run <slug> -- series resume <slug> <sid>
   scripts/overgear wait <slug> <job>
   ```

   It runs only the arms that have no result, with the rules as they were frozen. `series <sid> is being run by another process`: its job is alive:
   wait for it.
5. Then read `RESULT.md` and `decide`. A new session needs only `PIANO.md`, `DIARIO.md`, `stato.json` and `next`.

`numerics` and a duel go on from their files: `scripts/overgear run <slug> -- numerics-run <slug>`, and `scripts/overgear duel-run <name>`. Neither
has a lock of its own: start them again only after `wait` or `duel-wait` says that the job ended.
