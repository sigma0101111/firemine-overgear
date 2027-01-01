# Making an adopted engine faster

What it does: looks for more speed in the engine of an adopted model, as one job ([overgear improve](../reference/improve.md#overgear-improve)). A
round is: profile, what is slow and its floor on this machine, the cures in the order `arm`, `make`, `simulate`, `port`, `patch`, `upstream` (at most
six explorations), one A-B-B-A of what helped, and again from the arm that won, until nothing is left to gain. It begins with what won on a model like
this one ([The cookbook](cookbook.md)), and leaves out what a series called slower there.

**You seldom start it by hand.** `upgrade` runs it for at most 240 minutes before the engine is profiled, and
[`overgear night`](../reference/night.md#overgear-night) goes on with it night after night. This page is for a campaign that was driven by hand, a
search that ran out of time, or a model that was adopted before: `next` offers it then.

**Before the command.** The phases that run a series are closed. Tell the user that the job holds the card in steps of 5 to 60 minutes for up to 480
minutes (`--budget-minutes`), and that `--stop` gives it back after a step.

```bash
scripts/overgear improve <slug>
scripts/overgear wait <slug> <job>
```

**Expected output.** A line for each step, `round 1: ...` when a round ends, then `improve ended: <why>`, the numbered commands that adopt the arm,
and `file: <campaign>/improve/IMPROVE.md`. The loop ends when no cure is left, after two rounds in a row with nothing `faster`, at the budget or at
`--stop`. After the last two, a kill or a reboot, the same command goes on from the step that was next: no arm that finished runs again. `--workloads`
goes on with other workloads, and judges the winners again on the new ones first.

**Checks.**

1. **Read `IMPROVE.md` from the top**: what was kept and by which series, why it stopped, then each round. Only the words of the series count
   (`faster`, `slower`, `no difference measured`): an exploration's `better` is no gain, and is never reported to the user as one.
2. **What was not tried.** A finding whose cures were all `refused` was not tried: read the reasons.
   `<cure>: left out, <why>; improve --no-recipe tries it` was judged by an earlier campaign and not here: write it as left out by the recipe. When
   the driver, ROCm or Vulkan changed since that day, `--no-recipe` tries it.
3. **The winner.** It is kept when it is `faster` on any workload and `slower` on none; a note says when the campaign's decision rule (a primary
   workload or a prompt reading) would not have kept it: that decision is yours. When the first of the last commands says that no series judged the
   arm on all the workloads of now, run `improve` once more before you adopt it.
4. **The proof of the winner.** For strata-nemochonk the loop makes the numerics of exactly that arm; for llama.cpp it compares the winner with the
   base of its round, by the numerics when a cure changes the arithmetic, by the exactness probe when it promises the same bits. `IMPROVE.md` says
   `passed`, `not passed` (the arm is not the base: look at the figures; the loop never changes a limit) or `not made` (**not proved**: say so in
   `PIANO.md` and make them, the last commands say how). For llama.cpp build the tool before the loop (`scripts/build-ref-tool.sh <family> vulkan`),
   and give it the budget: the first numerics of a model file on an engine makes its reference on the CPU, hours for a 30B model.
5. **The code jobs it made wait for you.** `scripts/overgear code show <cN>`, then `scripts/overgear batch new --codes <cN>,<cM>` and
   `batch run <id> --budget-minutes <N>` when the user gives the night. A job whose series is `faster` and whose numerics passed is carried into the
   engine: [Carry a change that measured faster](bump.md). The commits that a cure `upstream` found wait in a batch of their own, which `IMPROVE.md`
   names.
6. **An engine with no logger** (`llama-hip`, `strata-q4`, `strata-inkling` and the like) has no times: the loop tries the ladders of the catalog, the
   switches the engine's help recommends and what the recipes say. `strata-inkling` and `strata` have no numerics: tell the user that nobody compared
   the numbers.

**Write in PIANO.md.** Under `## improve`: the arm it ended with, the series that judged each step, what was tried and did not help, the code jobs,
and what you did of the commands it left.

**After it.** Nothing is adopted yet. The numbered commands are the rest, in order, and `next` prints them one at a time: the engine's own build when
a `port` won, the numerics that are still missing (**until they pass, the numbers are not proved**), then `adopt`, or for a campaign that has adopted
`scripts/firemine stop && scripts/overgear adopt <slug> --again --arm <campaign>/improve/ARM.json` ([phase 10](10-adopt.md)), and
`scripts/overgear cookbook learn <slug>`.

**If it fails.** The loop keeps its place: when the cause is gone, run `improve` again and the same round goes on.

- `<phase> is running: the loop's series would be counted among its own`: close that phase first.
- `overgear: the base repeats itself without end, so no cure can be compared with it (series ...)`: the start answers in circles, so its speed is of
  nothing ([phase 5](05-baseline.md)). When its arms of the baseline were clean, something changed since: the card or its driver (the user restarts
  the PC first), the engine's build, the file or the start.
- `overgear: Forse la scheda video sbaglia i calcoli: riavvia il PC. 2 explorations in a row failed ... now repeats itself`
  ([phase 5](05-baseline.md)): the card or its driver went bad while the loop ran. Tell the user to restart the PC. When it still repeats itself
  after that, look for an update of the driver or of the system since its arms (`/var/log/pacman.log`).
- `Forse la scheda video non risponde: riavvia il PC. 2 explorations in a row failed ... and the base does not run either`: the user restarts the PC.
  Without the first sentence another program took the memory: close it (`free -g`).
- `improve-r<n>-alive<k>: 2 explorations in a row failed, and the base is sound ...`, in the notes of a round: the base was started to see whether it
  repeats itself ([phase 5](05-baseline.md)), and it does not: the options of two cures were bad, and the loop went on. Nothing to do.
- `the base itself did not run, so no cure can be compared with it (series ...)`: read the arm's `engine.log` in the series that the line names, and
  repair it.
- `the base was not all on the card`: the engine made a buffer in the PC's memory although the card had room. The clue `off-card` has the figures, and
  [Clues of a campaign](clues.md) says how the engine is corrected.
- `the two arms of the base did not have the machine to themselves`: end what the line names. `the machine moved between the two arms of the base`:
  something came onto the card or left it, or a setting changed: leave the machine as it is while the loop runs.
- `the engine was built again, or its configuration changed, while the round was open`: nothing: the next round measures the new one.
- `La scheda video non risponde: riavvia il PC.`, `Il limite di 2500 MHz ... non è attivo ...`: tell the user the sentence; when the PC was
  restarted, and not before, run the `improve` that `next` prints.
- `Il motore <whose> non parte ...: <what is missing>.`: tell the user the sentence and [mend the engine](mend.md), then run `improve`
  again: it goes on with the round.

## What is slow and what to try

What it does: compares the profile of an arm with what this machine can do, and says where a decode step or the reading of a prompt has room, and
which cures to try, in order ([overgear findings](../reference/findings.md#overgear-findings)). `improve` runs it by itself. **It judges nothing and
tries nothing**: a finding is where to look, a cure is an idea, and only an A-B-B-A against the base makes either a gain. The engines with a table of
findings are `strata-nemochonk`, `llama-vulkan` and `llama-next-vulkan`.

**Before the command.** The profile (`profile-report`; for the reading of a prompt it must hold a workload that reads one cold, such as `ccn`), the
intake, and the machine's file (`scripts/overgear machine`, a minute on the card, once for a boot configuration).

```bash
scripts/overgear findings <slug>
```

**Expected output.** `FINDINGS.md`: the parts of a step and of a prompt chunk with their floors (a part within 15 % of its floor is bound), then each
finding with its cures, numbered in the order to try them. `None: no rule of the table fired.` when nothing is slow.

**Checks.** Read `notes` first: a machine file without a figure leaves floors out, which does not mean that there is no room; a part with an `error`
has figures that cannot be right: run `machine --again` or the profile again. In a llama.cpp profile the milliseconds are the logger run's, not the
engine's, and the finding `read-trial` is a try, not a cause that was seen.

Where a cure goes: `arm` to `explore`, as `extra_args` of an arm; one with `options` in the `options` of the arm file, never as a flag; `make` and
`simulate` make a file first; `port` and `patch` are code jobs ([overgear code](../reference/code-jobs.md#overgear-code)), and for llama.cpp the job
of a family (`scripts/overgear families <slug>`).

**If it fails.** `was written before ...`: the profile is an older overgear's: `scripts/overgear profile-report <slug>` writes it again from the
series. `PROFILE.json does not exist`, `has no 'nemochonk' section`: profile the arm of the engine that the table is of. `has no 'plain' section`: the
engine has no table; `improve` makes what it needs. No `read ...` part: profile with `ccn` among the workloads.

## The experts of a strata-nemochonk engine

What it does: records which experts every MoE call asked for, and replays the record under rules for the cache of the card's slots, to find out what a
better rule would save before an engine is changed. The recording is one arm on the GPU; the replay is a few seconds of the CPU. Use it when the CPU's
wait for the experts that the card does not hold is more than a tenth of a decode step, and before any change of the rule.

**Commands.**

```bash
scripts/overgear experts trace <slug> <arm-file> --name <name> [--workloads u2,u5,ccn] [--variant <id>]
scripts/overgear wait <slug> <job>
scripts/overgear experts simulate <trace>
```

Give the arm file of the adopted start, with its options: what the card holds at the start depends on them. `<trace>` is the `file:` line that the job
printed. Record the workloads that the user's requests are made of: a rule that is best for prose may not be for code.

**Checks.** The speeds of the recording arm are no measurement: it writes a 100 MB file as it goes. In `SIM.md`, `Best:` says the rule and what it
saves against the engine's own, the last lines say which option of the engine runs it (`--expert-heat N`), and `Room left:` is what a rule that knew
the future would save: under 15 % no better rule is worth an arm. A simulation ranks the rules and judges none: a rule that saves is an arm to try,
never an adoption.

**Failures.**

- `overgear: trace <name> failed: <why>; its record is <arm.json> ...`: read the arm's `engine.log`; another name runs it again. For
  `the model repeats itself without end: ...` another name says the same: [phase 5](05-baseline.md) says what it means.
- `the engine wrote no trace`: it was built without the patch that has `--expert-trace`: give `--variant`, or build it. `is not a trace of experts`:
  another kind of file. `the C++ simulator needs g++`: install it, or `--python`, which takes minutes for a trace of 200,000 calls.
