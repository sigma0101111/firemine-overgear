# Improve: the loop that looks for more speed

## overgear improve

```
scripts/overgear improve <slug> [--base <arm.json>] [--workloads <w,w,...>] [--budget-minutes N] [--no-recipe] [--rule KEY=VALUE ...]
scripts/overgear improve <slug> --stop
```

The loop that makes an engine faster until nothing is left to gain (`overgear.improve`): it profiles the engine, asks what is slow
([findings](findings.md#overgear-findings)), tries the cures, judges what helped, and starts again from the arm that won. The command checks what it
can, writes `improve/IMPROVE.json` and submits **one** job, [improve-run](#overgear-improve-run), which holds the GPU for each step and not for the
whole loop. It adopts nothing.

- `--base`: [an arm file](arms.md#arm-files) to begin with. With a loop that is there it closes the open round, unless it is the arm that the loop
  stands at.
- `--workloads`: what the loop judges on. Default: `u2`, `u5`, the coding sessions of the model's architecture when they are frozen, and `w4` when the
  context holds it. A loop that is there goes on with the new ones ([below](#new-workloads-another-base)).
- `--budget-minutes`: no step begins after this many minutes of steps (default 480 minutes).
- `--no-recipe`: what other campaigns measured is not heard, for this call: the plan is what the profile asks for.
- `--rule`: as for [baseline](series.md#overgear-baseline), for every series of the loop.
- `--stop`: the loop ends after its step; `next` does not offer it again by itself.

It prints `file: <campaign>/improve/IMPROVE.md` and the job's three lines. Refused, with one line on stderr, exit code 1 and no job:

- `overgear: the model that drives you (<id>) is this campaign's own model: ...`: as for `baseline`
- `overgear: intake is pending|running|skipped: ...`
- `overgear: <phase> is running: the loop's series would be counted among its own; ...`: `baseline`, `profile`, `screen` or `confirm` is open
- `overgear: job <j> of the campaign runs: scripts/overgear wait <slug> <j>`: one job of a campaign at a time
- `overgear: no table of findings for <name>: ... (the engines that have one: llama-fm-vulkan, llama-next-vulkan, llama-vulkan, strata-nemochonk)`:
  the arm names no engine of the launcher (an engine without a table of its own has [the plain one](findings.md#a-findings-table))
- `overgear: the campaign has no adopted arm, no confirm and no baseline of the engine that its intake chose: give the arm to begin with (--base <arm.json>)`
- `overgear: no loop of <slug> runs`: `--stop` with no job of the loop

### A round

**1. The profile of the base**: a series `improve-r<n>-profile`. The base is the winner of the round before; at first the arm that the campaign
adopted, else the one that its newest confirm kept, else the baseline's. A round with the base, engine and workloads of an earlier one takes its
profile. An engine with no table of findings of its own has no logger to start: its profile is the start alone
([PROFILE.json](profile.md#profilejson), `plain`).

**2. The plan**: the findings' cures that were not tried on this engine binary and these workloads
([what was tried](#what-was-tried-and-what-was-left)), in this order:

- first what a series called faster before on this engine and memory placement ([the cookbook](cookbook.md#a-recipe-file)), then by kind, the cheapest
  first: `arm`, `make`, `simulate`, `port`, `patch`, `upstream`; within a kind the part with the most room over its floor, as a share of the time of
  its own view (`room_share`); last, what explorations saw nothing in or found worse.
- **A model like this one** (the same architecture, or the same `traits`) says more, but for `--no-recipe`. What a series called `faster` there is
  tried before everything else, also when no finding asks for it, at most three a round (`overgear.cookbook_advice.seeds`). What a series called
  `slower` there is left out when build, card, format, context and traits are equal (`<cure>: left out, <why>; improve --no-recipe tries it`), and
  goes to the end of the order when only the build and the card are.
- The larger steps for a prompt (the knob `short_ubatch`) are measured here, some 15 seconds of the card, when this build has not said them for such a
  start ([overgear steps](machine.md#overgear-steps)).

**3. The explorations**: at most six explorations ([explore](explore.md#overgear-explore)), `improve-r<n>-e<k>`, each beside two arms of the base
([below](#the-base-that-a-cure-is-read-beside)), on the workloads without `w4` when another of them reads a prompt cold.

- An `arm` adds its words to the engine's `extra_args`, its variables to `env` and its options to the start's. A `make` makes its file first (in
  `improve/make/`, nothing in the repository). A `simulate` records a trace of the experts and runs the two cheapest rules that an option of the
  engine has; when even the ceiling would cost under 15 % less, it is refused. A `port` of a patch that this repository has builds a variant.
- A cure with a `ladder` is explored from its first value on while each is better than the one before; from the value that won on a model like this
  one, when there is one. A ladder that the limit cuts goes on in the next round.
- A cure of the reading (a part `read ...`) is judged by the `<workload>.read` cells, with the words of a decode cell. A cure that reads faster and
  decodes slower is not kept, nor the other way round. When no workload of the loop reads a prompt cold, it is refused.

**4. The series**: what was `better` goes in one arm and one A-B-B-A against the base, `improve-r<n>-bundle`, on all the workloads. When it is faster
nowhere, or slower somewhere, one more, `improve-r<n>-best`, has the single best cure. Of two cures that set one thing to two values the better goes
in the bundle (`overgear.changes`). An arm that the launcher's plan refuses has no series: a bundle gives way to the best cure, and a best cure waits
for a later round. The arm of a series with a `faster` and no `slower` is the next base, once its numbers are proved.

**5. The proof of a winner** ([below](#the-proof-of-a-winner)).

**6. Code jobs**: a `patch` cure is a code job with the finding's figures in its goal ([overgear code](code-jobs.md#overgear-code)), made once for a
finding, when its other cures were tried and none was better, and not for a part that is within 15 % of its floor. For llama.cpp it is the job of the
[family](profile.md#overgear-families) that the cure names. The loop says the job's id and does not wait for it:
`scripts/overgear batch new --codes <cN>` and `batch run` run it.

### How it ends

The loop ends when no finding has a cure left to try on this engine, after two rounds in a row without a `faster` series, at `--budget-minutes`, and
at `--stop`. The last two are looked at between two steps, and the next `improve` goes on from there.

- A cure that the engine does not have, that does not fit, or whose file or variant cannot be made is refused with its reason, and the loop goes on.
- A round whose engine was built again, or whose configuration changed, is closed: figures of two engines are never compared.
- A step that fails for the machine's fault (the launcher restarted, the card is not free) is made again twice, after two minutes each. What only a
  restart of the PC mends (`card_stuck`, a missing clock limit) ends the loop at once with the user's sentence, and `next` prints `improve` again.
- **After two explorations in a row that failed** the base is started (`improve-r<n>-alive<k>`). When it is sound the options were bad, and the loop
  goes on. When it fails too the loop stops with `Forse la scheda video non risponde: riavvia il PC.` (without that sentence when the memory guard
  ended it), and the cures that failed since wait for a later call.
- When that base **repeats itself without end**, it is started again on all the explored workloads (`improve-r<n>-alive<k>-all`). Sound there: the
  loop goes on. Repeating there too: the card or its driver went bad, and the loop stops with
  `Forse la scheda video sbaglia i calcoli: riavvia il PC.`
- An engine that an update of the system broke (`overgear.arms.EngineBroken`) ends the loop with the launcher's sentence; no cure is refused for it.

### What was closed under other conditions

The recipe of the campaign says under which conditions a lever was slower or gave nothing ([`closed_under`](cookbook.md#a-recipe-file)). When one of
them is another now by enough to matter, the next loop tries the lever again:

- What a round of before saw under the other conditions counts for nothing: its cures are asked again, and its profile is not taken over. The
  `notes` of the new round say which round and what changed. The engine is not among these conditions here: a round is of its binary anyway.
- A value of the screen that the recipe closed is a cure of its own in the plan, after those that nobody has seen, with `lever` and the reason in
  `seen`; at most three of them and of the winners of other models in a round. The K/V type and the context are never among them.
- The round keeps in `again` which levers it heard of. A finished loop is offered once more (`next` prints `improve`, and a night takes it) while
  there is one that no round under the conditions of now has heard of.
- A patch that was slower is no cure of the loop: [`families`](profile.md#overgear-families) lists its kind again.

### The base that a cure is read beside

Two arms of the base that had the machine to themselves, on the machine as it is now: those of the newest series in which the start ran twice on this
binary with no arm `DISTURBED`, when an exploration beside them can have a word (`overgear.explore.why_no_base`), else a pair that the round makes,
`improve-r<n>-pair`.

- A series is passed over, with the reason in the log (`<sid>/<arm> ran this start, but it is no base now: ...`), when the card holds more than 256
  MiB more or less than before its arms, when a setting of the machine has another value (`machine_state`; a new boot alone is none), when a file that
  a Strata launch hands the engine was made again, when its arms do not say their clock limits, when the model was asked for another effort than now,
  or when an older overgear froze its rules.
- A pair is put aside when an arm was disturbed, when the machine moved under it, or when an arm was off a card with room for it
  (`series/improve-r<n>-pair-disturbed-<k>`, `-moved-<k>`, `-off-card-<k>`). A pair that the machine moved under is made once more. Without a base the
  run ends there with the reasons, no cure is refused, and the next `improve` goes on. After an `off-card` pair the job fails: a person has to correct
  the engine.

### The proof of a winner

**strata-nemochonk**: the numerics of exactly the arm that was called `faster` are made as a trial, `engine-numerics-<series id>/`
([overgear ncnumerics](engine-numerics.md#overgear-ncnumerics)), in the loop's own job: two loads of the engine, a few minutes.

- `passed`: the arm is the next base.
- `not passed`: the arm is **not** the base. A bundle gives way to the single best cure in one more series, which is proved too; else the round ends
  with no winner. The cures of that arm are `refused` on this engine binary. The loop changes no limit and accepts no failed record for the user:
  `IMPROVE.md` says that they may look at the figures.
- `not made` (no `--dump-list` in the engine's `--help`, a tokenizer that does not run, no reference, too little memory now): the winner stays the
  next base, and every text says that its numbers are **not proved**, and why.

**The llama.cpp engines**: the winner is compared with the base of its round by the class of each cure:

- one that only chooses which tokens are drafted changes no number: a winner made of such cures alone is `passed` with nothing measured;
- `bitwise` cures: the base with and without them answers the exactness probe (`<series id>-exact`, [overgear exact](series.md#overgear-exact)): other
  answers are `not passed`;
- `rounding` cures (and what says nothing of itself: a patch): [the numerics](numerics.md#overgear-numerics) of the winner against the base with the
  other cures, as the plan `numerics-<series id>/` (`overgear.numerics.prove`). **The reference is made on the CPU and is hours for a large model**;
  it is made once for a model file, and every later proof takes it.

**strata-q4, strata-inkling and strata**: the loop proves no winner. When a cure changed the arithmetic, `strata-q4` has the numerics of the whole
change left to do (`improve/WHOLE.base.arm.json`, its command is among the last ones); for the other two, which have no such check, the text says that
nobody compared the numbers.

The proof is a step like the others: the budget, `--stop` and a kill hold for it, and a record that is there for this arm and engine is not made
again. The cookbook learns nothing from a series whose proof is `not passed`.

### New workloads, another base

**The base on other workloads.** A winner was kept on the workloads of its round. When the loop has one now that this round did not run, the next
round begins with the A-B-B-A of that winner against the arm that it took the place of, on all of them (`improve-r<n>-check<k>`); with several such
winners the first one first.

- `slower` or `mixed`: the winner is taken back, with those that were kept on top of it, and what was tried beside it is offered again.
- `faster`: it stays. `none`: it stays under the series that called it faster, and the last commands say that no workload tells it from the arm
  before.
- No verdict on a workload that its round did not run: it stays, the next round asks again, and the last commands say what was not judged.

**A round that is closed while it is open** (another configuration, base, workloads or rules) leaves what it had found to the next one, when that
one's own findings name the cure and it was better on the workloads that stay.

## overgear improve-run

```
scripts/overgear improve-run <slug> [--budget-minutes N]
```

The job of `improve`. It writes `IMPROVE.json` and `IMPROVE.md` after every decision and prints a line for each step, what the last round decided, the
commands that are left to adopt the arm (the numerics, `adopt`, with `--again` for a campaign that adopted before, `cookbook learn`), the file and the
`next:` line. When the launcher starts the model with the arm already and no series judged it on the engine of now, nothing is left to adopt, and the
calibration takes the place of that command. After a kill `improve` takes it up: every step that is found done is not made again. Two processes never
run one loop (`improve/RUN.lock`). Exit code 0 when the loop ended, for whatever reason; 1 when a step failed for the machine's fault (its series is
put aside as `series/<sid>-failed-<n>`): call it again; 143 for SIGTERM.

## IMPROVE.json

`improve/IMPROVE.json`, written by `improve`, by `improve-run`, and by `adopt`, which makes the arm that it adopted the `start` and the `base`
(`overgear.improve.stand_at`). `overgear.improve.standing` reads from it what the loop kept since that start.

- `schema` (1), `slug`, `engine`, `workloads`, `rules` (what its series have over the defaults), `recipe` (`false` after `--no-recipe`).
- `start` and `base`: the arm that the loop began with and the one that it stands at: `arm` and `from` (in words). `start_rounds`: how many rounds
  were made before that start was.
- `next`: the sentences with the commands that are left to adopt the arm; `[]` while the loop runs and when there is nothing to adopt.
- `runs`: for each call: `started`, `ended`, `budget_minutes`, `spent_s`, `finished` (nothing was left to do), `stopped` (`--stop`, or a hold that
  `overgear.powerlog` refused after a power-off: `scripts/overgear --after-power-off improve <slug>` goes on) and `why`.
- `rounds`: for each round:
  - `n`, `run`, `started`, `ended`, `why`, `workloads`, `base`, `binary` (the identity of the engine), `launch` (a digest of what the configuration
    and the arm give it), `rebuilt` (closed because the engine, its configuration or what was asked for changed);
  - `base_checks`, `profile` (`sid`, `file`), `start` (what the profiled engine ran with: `flags`, `options`, `env`), `parts` and `findings`
    ([FINDINGS.json](findings.md#findingsjson)), `table` (the digest of the findings table: a loop that finished under another one is offered once
    more), `notes`;
  - `plan`, `left_out` (cures that a recipe left out), `again` (the levers closed under other conditions that it heard of), `against` (`<sid>/<arm>` that the explorations are beside), `explored` (how many it started),
    `sound` (how many when the base was last seen sound);
  - `bundle` (the ids of the cures in one arm), `series`, `winner` (`null`, or `arm`, `sid`, `cures`).
- `rounds.base_checks`: for each winner that was judged on new workloads: `sid`, `winner` (the series that kept it), `lacked` (the workloads that its
  round did not run), `old` (`arm`, `from`), `binary`, `launch`, `arm`, `verdicts`, `change_pct`, `outcome`, `back` (the series of the winners that
  were taken back) and `why` (why nothing was compared).
- `rounds.plan`: for each cure, in the order of trying:
  - `id` (its kind and words with every value: `arm spec=4/5`), `key` (the same without values: what the cookbook keeps it by), `kind`, `findings`
    (the ids that ask for it), `part`, `workload`, `room_ms`, `what`, `cure` (as `findings` gave it), `reading` (it is of the reading of a prompt);
  - `worked` (the cookbook's sentence when it was faster before), `seen` (when explorations saw nothing), `won` (the value that won on a model like
    this one), `lost` (why it is at the end of the order), `left_out` (the values that a recipe took out), `left_by` (the round that left it), `lever` (only
    when the campaign closed it under other conditions: its name in the recipe);
  - `state`: `waiting`, `tried`, `refused` (with `why`) or `job` (with the id in `job`);
  - `change` (what it does to the base: `options`, `extra_args`, `env`, `ladder`, `patches`, `variant`, `says`), `values`, `tries`, `refused` (values
    that could not be tried), `exploring` (an exploration that was begun), `best` (the index of the best try), `did` (its words and patches),
    `values_left` (what a later round has still to try) and `unjudged` (it was refused for the machine's state of the moment, and is asked again).
- `rounds.plan.tries`: for each exploration: `name`, `value`, `arm`, `says` (`better`, `worse`, `unclear`), `cells` (for each workload and
  `<workload>.read`: `says`, `median`, `base_median`, `vs_base`), `failed`, `stopped`, `why`, `notes`.
- `rounds.series`: for each A-B-B-A: `sid`, `cures`, `arm`, `verdicts` (`{cell: word}`), `change_pct`, `outcome` (`faster`: a cell faster and none
  slower; `slower`, `mixed`, `none`, or `null`) and `proof`: `null`, or `says` (`passed`, `not passed`, `not made`), `name`, `directory`, `file`,
  `sentence` (the figures, or the reason) and, for llama.cpp, `classes` (`bitwise`, `rounding`).

### What was tried, and what was left

- **What was tried is not offered again**, on the same `binary` and when the round saw it on every workload that is asked now: a value that has a
  word, one that comes after a value that was no better, and a cure that was refused. A change that gives the same arm under other words was tried
  with it. A cure that a proof refused stays refused on any workload, and a code job is made once.
- **What a round left is tried by a later one**, however the round ended: the values that a ladder did not come to (`values_left`), what the machine
  kept from a word (`unjudged`), and the best value of a cure that was better, until a series settles it. A series settles more than an exploration:
  the best value that a series did not call faster stays settled until a later series does.
- With fewer workloads than the round had, the words are taken again from the cells of those that stay: what only a workload that is gone spoke
  against is tried again.
- What the rounds of another engine tried or left says nothing of this one.
