# 5. baseline

What it does: makes the series `baseline`, a sweep with one arm for each engine that can run the model at Z, each started as the launcher would start
it, and starts its run as a job. The numbers are the ones to beat; nothing is judged. GPU: for each engine its start and 38 requests of 128 to 512
tokens, and three of the long prompt `w4` when the context holds it.

**Command.**

```bash
scripts/overgear baseline <slug>
scripts/overgear wait <slug> <job>
```

Useful options: `--engines llama-vulkan` (only that engine), `--workloads w2,u2,w5,u5` (the default is `w1,w2,w4,w5,u2,u5`, with `w4` from a context
of 98,304 tokens), `--sampled-too` (each engine also with the model card's sampling).

**First, for a model with experts in the RAM** (the row of `llama-vulkan` or `llama-hip` in `intake.json` has `cpu_moe_layers`), run
`scripts/overgear steps <model id> --engine <engine> --context <tokens>` for each such engine
([overgear steps](../reference/machine.md#overgear-steps)). Measured after this phase, the steps would make the start another one than the baseline
ran, and `adopt` would refuse it. An engine that answers `the engine did not say what it would reserve on the card` goes without them for the whole
campaign. (An install runs it by itself.)

**Expected output.** `created series baseline: sweep, order <engines>`, the job's three lines, and at the end of the job's log one line for each arm
(the campaign `gemma-4-e4b-it-q8-0`, 2026-12-06):

```text
arm llama-vulkan: w1 117.4 tok/s (n 5, 117.3-117.4); w2 114.0 tok/s (n 5, 114.0-114.1); w5 113.6 tok/s (n 5, 113.4-113.7); w4 73.2 tok/s (n 3, 73.1-74.0); u2 113.4 tok/s (n 10, 113.3-113.4); u5 113.1 tok/s (n 10, 113.0-113.2)
next: scripts/overgear decide gemma-4-e4b-it-q8-0 baseline "<what you decided>"
job j1 done: exit code 0
```

The first lines say who has the card: `waiting for the GPU lock` (another job of overgear), `launcher busy (<code>): waiting to reserve the GPU` (a
benchmark, a calibration or a picture: it waits up to an hour), `GPU reserved at the launcher: its engine is stopped`, and
`GPU released at the launcher` after the last arm. `launcher not reachable: GPU lock only` (or `launcher has no /api/gpu/reserve: GPU lock only`) is
no error: the lock keeps overgear's jobs apart. `GPU reservation not released (...)`: the launcher drops it by itself once the job is gone.

**Checks.**

1. **The engines.** `left out: <engine> (<why>)` names an engine that suits the file and cannot run here. `warning:` says an engine stays although the
   memory left now speaks against it: the arm decides again when it starts.
2. **The arms.** Every arm ends with `arm <name>: done`. `FAILED: <reason>`: read the reason in the list below and in `arm.json` (`failed`,
   `log_tail`).
3. **The figures**: `<workload> <median> tok/s (n <runs>, <min>-<max>)`. The runs are 5 for `w1`, `w2` and `w5`, 10 for `u2` and `u5` (ten different
   prompts), 3 for `w4`. A wide range is an unstable arm: note it. `u5` below `w5` is normal: a repeated code prompt flatters the caches by about 25
   %. The unseen `u2` and `u5` are the honest figures.
4. **`(DISTURBED)`** after an arm: it did not have the machine to itself. Do not use its numbers. The line `arm <name>: DISTURBED: <why>` says what it
   was. The series runs such an arm again by itself, once, so an arm that is still `(DISTURBED)` was disturbed twice, or once after an arm that was
   (then no arm is run again until one has run quietly): the program that did it stayed, and has to be found first.
   `arm <name>: run again, because its first run was disturbed`: its numbers are clean.
5. **The exit code**: 0 clean; 3 finished, but an arm failed or was disturbed; 1 an error stopped it.
6. **The Machine table** of `series/baseline/RESULT.md`, a row for each arm. What must be true:

   | Column | Good | Otherwise |
   |---|---|---|
   | `guard` | `none` | the memory guard stopped the engine |
   | `MemAvailable min GiB` | well above 3 | the RAM is short |
   | `swap-in MiB` | small | the engine's own pages were on the disk (`swap growth MiB` may be large: idle pages) |
   | `KFD pauses`, `KFD total ms`, `KFD evicted ms` | low | the driver paused the GPU: a slow run at the same time is the pause, not the setting. `-` is an engine that does not count them, not "no pauses" |
   | `drafter` | `on` for an engine that should draft | `OFF`: its speed is not the drafter's |
   | `quiet before` | `ok` | the machine got busy just before the start: `quiet_before.why` and `top` in `arm.json` |
   | `other CPU cores` | under 1 | over 4 the arm is disturbed; `cpu_others` in `arm.json` says who and during which requests |
   | `sclk MHz`, `junction max °C`, `other GPU ms`, `confined CPU cores` | alike in the arms you compare | they explain a slower arm that no other figure does |
7. **The Prompt reading table**: the speed of each cold read of 1,024 tokens or more, by the client's clock, beside the engine's own figure where its
   log has one. In a baseline only the first `w4` request is one, because the second and third hit the prompt cache: compare engines on it, and never
   average a read with a hit. No such request means that prompt reading was not measured.

An arm that failed or is `(DISTURBED)` cannot be run again in this series. The baseline is orientation: phase 8 runs the old arm again beside the new
one. Write the failure in `PIANO.md` and decide without that engine, or ask the user.

**Write in PIANO.md.** Under `## baseline`: for each engine and workload the median, the range and the worst run; the prompt reading; which arms
failed or were disturbed and why; which engine is the baseline to beat (the fastest on `u2` and `u5`, not on the frozen prompts) and its
configuration. Then:

```bash
scripts/overgear decide <slug> baseline "llama-vulkan is the baseline to beat: u2 113.4, u5 113.1 tok/s (llama-hip u2 78.5, u5 77.8); no failure, guard null"
```

**If it fails.** At the command:

- `overgear: <earlier phase> has no decision (...); next: ...`: run what it prints: decide `intake`, then run `quality`, `engines` and `drafters` as
  their sections say. `skip` them only for a speed check of a published quant ([Novelty checks](novelty.md)).
- `<path> is not registered`: `scripts/overgear intake <slug>`.
- `unknown engine '<x>'`, `is named twice in --engines`, `unknown workload '<x>'`: correct the option.
- `<engine> cannot run <id> at context <Z>: <why>`: read the reason and drop the engine from `--engines`. `no engine can run <id>`: stop, and tell the
  user what is missing.
- `series 'baseline' exists`: read its `RESULT.md` and `decide`.

In the job of any series (the arm's `failed` holds the same text). The engine:

- `card not free after 300 s: <N> GB of VRAM in use`: another engine holds the card. Find it with
  `ps -eo pid,pgid,stat,args | grep -E "[l]lama-server|[s]trata"`. The leftover of a killed arm is stopped by `series resume` when `progress.json`
  names it, else by you with `kill -TERM -<pgid>` (never by name). The launcher's own engine: ask the user. Then
  `scripts/overgear run <slug> -- series resume <slug> baseline`.
- `engine exited with code N before it was ready`: read `log_tail` in `arm.json` and `engine.log`: usually memory, a missing file or a wrong option.
  `cannot start <binary>`: build the engine.
- `not ready after <N> s`: the engine did not load in `ready_timeout_s` (900): read `engine.log`; for a big model on a cold disk ask the user before
  you change the rule.
- `port <P> answers, but process <pid> (<command>) holds it, not the engine this arm started`: stop the process it names, then resume.
- `the engine sent nothing for <N> s (the stall limit of a streamed request)`: silent for 600 s (`request_stall_s`; the longest wait on record is 186
  s). A card that hangs needs a restart of the PC; a prompt that takes longer needs the rule raised, with the user's word.
- `memory guard stopped the engine (mem_available)` or `(swap_in)`: MemAvailable under 3 GiB, or 256 MiB/s and more swapped in for 15 s with less than
  6 GiB. The arm failed on purpose: free the RAM, or accept that this engine does not fit.
- `request <k> of <n> (<w>) failed: ...`: read `engine.log`, and for Strata its own log in `state/logs/` of the arm
  (`the engine stopped unexpectedly (...)`: its server stays up and says it in the stream). `no decode speed (<N> tokens)`: the answer was one token:
  the prompt or the engine is wrong.
- `the model repeats itself without end: <n> of <m> long answers turn in a circle (<workloads>), so its speed is no speed`, or
  `the model repeats itself without end: <n> of <m> long answers of <workload> turn in a circle, so its speed is no speed`: the engine loads the model
  and does not compute it, or the file is broken. Never quote these speeds. Read `requests[].repeat` in `arm.json` and `## Open bugs` in `ENGINES.md`,
  write both in `PIANO.md`, and decide without that engine. When every engine does it, tell the user: another file of the model, or a pin that has
  the cure ([Moving an engine's pin](bump.md)).
- `Il motore <whose> non parte ...: <what is missing>.`: a system update took a part from under the engine. Tell the user the sentence and
  [mend the engine](mend.md), then `series resume`.
- `refused before the engine started: <the refusal>`: the memory left cannot hold this arm, in the matrix's own words. The series went on; a resume
  does not run the arm again.
- `refused before the engine started: not run: arm <X> failed, so no comparison of arm <Y> can be judged` (or `was disturbed twice`,
  `was not all on the card, which had room for it`): nothing is wrong with `<Y>`. Read why `<X>` failed, or see the clue `off-card`
  ([clues](clues.md)); then make a new series.
- `the model did not load on the campaign's card (0x744c)`, `cannot confirm that the model loaded on the campaign's card`: it is on another device.
  Look for a variable or a flag that moves it, and tell the user. `cannot read the card`: check `grep -H . /sys/class/drm/card*/device/device`.

What disturbs an arm (`arm <name>: DISTURBED: <why>`): stop what it names, or the second run meets it too.

- `the machine is not quiet after 180 s`, `other programs used <N> CPU cores while the arm ran, ... (limit 4)`: a build, a test suite, another agent.
  Work that must go on beside a series belongs in `systemd-run --user --scope -p AllowedCPUs=...`, half of the processor at most, which is not
  counted.
- `<program> (pid <N>) held the card through ROCm while the engine ran`: another program computes on the card. A torch job that must go on computes on
  the CPU with `HIP_VISIBLE_DEVICES=` (empty).
- `GPU reservation LOST`: the launcher was restarted, or somebody released it. The series took a new one and ran the arm again.

The launcher, the card and the job:

- `Forse la scheda video non risponde: riavvia il PC. <N> arms in a row did not get their engine started`: read each arm's `engine.log`. A bad arm
  file needs another arm; a card that hangs needs a restart, which the user makes; then `series resume`.
- `launcher answered 503 card_stuck`: only a restart of the PC frees the card. Tell the user, and run the same command again after it.
- `launcher answered <status> <code>`: a wrong `api_key`, or busy for over an hour ([multi-engine.md](../../../docs/multi-engine.md)).
- `series <sid> is being run by another process`: do nothing to it: `scripts/overgear next <slug>` names its job.
- exit code 143, or `ended without recording its exit`: ask `scripts/overgear next <slug>` first. When it says `stopped by the user`, start nothing:
  the job goes on when they press `Continua`. Else `scripts/overgear run <slug> -- series resume <slug> baseline`, after the check in
  [MODES.md](../MODES.md), "Resume after a crash".
