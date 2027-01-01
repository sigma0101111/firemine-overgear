# Moving an engine's pin

What it does: moves the `PIN=` of an engine's build script (`llama`, `llama-next`, `strata` or `strata-q4`; `llama-fm` never moves) to a newer commit
of its upstream, with firemine's patches following. The move is adopted only after the new commit, with the patches on it, built, passed the family's
checks and the adapter check, was measured against the pinned engine (an A-B-B-A series of each model you name) and passed the numerics. `bump undo`
takes an adoption back.

A bump is no phase of a campaign, because a pin moves for every model of the engine: its dossier is `<lab root>/bumps/<pN>/`
([Files of a bump](../reference/bump-run.md#files-of-a-bump)). You come here from:

- the stop of [phase 3](03-engines.md): no pinned engine reads the model's architecture (`bump new llama --for-arch <arch>`);
- the merges in a scout's `SCOUT.md`: a research night brings commits one by one, and only a bump brings merges;
- the user's "e uscito il nuovo aggiornamento" of an engine (no `--for-arch`: the newest tag).

[`upgrade`](../reference/upgrade.md#overgear-upgrade) makes the whole bump by itself for a model that no engine reads. Every option and output is in
[overgear bump](../reference/bump.md#overgear-bump) and [bump-run](../reference/bump-run.md#overgear-bump-run); the rules are in
[Code jobs](../rules/code-jobs.md).

**Say the limits first, before anything starts.**

- `bump new` uses the network: the first time it clones the upstream's history, some minutes.
- `bump run` holds the GPU for hours, in turns that each stop the launcher's engine: two builds, the checks and, for each model, a file hash, a series
  and the numerics. One batch runs at a time in the lab, and the card serves nobody else meanwhile: start it at the hours that the user gives,
  a night for example.
- A patch that conflicts is a `port` code job: the brain tries first, then Claude where the user's configuration lists it, against their Claude usage
  (`--driver local` gives Claude none).
- `bump adopt` rebuilds the launcher's engine and replaces its patch files, for every model of the family from its next start: **adopt only with the
  user's yes.** The sentence that asked for the bump is that yes; a bump you started from a scout's merges waits for their word.
- `bump commit` makes a local commit, which the user's yes to the bump covers ([RULES.md](../RULES.md)): do not ask again. Nothing is pushed.

**Command.** The first form of `new` is for a model that no pinned engine reads, the second for a new release (`--to <tag>` names one that is not the
newest).

```bash
scripts/overgear bump new llama --for-arch <arch>
scripts/overgear bump new strata-q4
scripts/overgear bump show <pN>
scripts/overgear bump run <pN> --model <id> [--model <id> ...] [--driver local]   # (Claude) in mode 2
scripts/overgear bump run <pN>                                               # the same, for an engine that no model uses (check 3)
scripts/overgear bump wait <pN> <jN> [--max-minutes N]                       # (Claude) in mode 2
scripts/overgear bump show <pN>
scripts/overgear bump repair <pN> [--flavour vulkan|hip] [--driver local]    # (Claude) in mode 2; only for a final job that failed (check 5)
scripts/overgear bump adopt <pN>                                              # (Claude) in mode 2
scripts/overgear bump commit <pN>
scripts/overgear bump undo <pN> [--why "<the reason>"]                       # (Claude) in mode 2; only to take the adoption back
```

`bump run` starts a detached job and prints the command that waits for it. `scripts/overgear wait` opens campaigns only, so a bump has its own:
`bump wait <pN> <jN>` prints the job's log as it arrives and returns its exit code. Start it with `run_in_background`.

| Exit code | After `bump run` | After `bump repair` |
|---|---|---|
| `0` | every patch has an answer and the final batch is done; `show` says whether it passed | the repair is in the record: `bump run` makes the next final |
| `4` | it stopped (a time budget, a pause, a brain that was loaded in a GPU turn): the same command goes on | the same |
| `1` | an error or a failed bump | an error, or a repair that did not pass |
| `124` | the time of `--max-minutes` (30) ran out and the job runs on: `wait again: scripts/overgear bump wait <pN> <jN>` | the same |

**In mode 2** `bump run`, `bump wait` and `bump adopt` are **(Claude)**, and so are `bump repair` and `bump undo` ([MODES.md](../MODES.md)). The
executor sends a request to its model after every tool call (a `wait` that returns `124` included), and one that arrives during a GPU turn loads that
model under the batch, which stops with `a brain that was loaded` (exit code `4`) again and again. In mode 2 it is Claude's, never the mode 2
executor's: run `bump run` and `bump wait` with no executor running, and give the executor the step that follows.

**Expected output.** `new` says what became of each patch and where the dossier is:

```text
bump p1 made: <lab root>/bumps/p1
bump p1: llama <12 digits> -> b<N> (<12 digits>, <date>): conflict
  0001-<subject>.patch: clean
  0002-<subject>.patch: upstream: upstream has this change: the patch applies in reverse (`git apply -R --check`), so it is dropped
  0003-<subject>.patch: conflict: <what git said>
  0004-<subject>.patch: pending
```

`run` ends with `next: scripts/overgear bump wait <pN> <jN>`; the job's state is in `<lab root>/bumps/<pN>/jobs/<jN>.json` (a job that ended with `4`
is `failed` there, and is no failure of the bump). After it, `show` has `final: batch <bM>; vulkan job <cM> passed, hip job <cK> passed` and, for each
model, its series (`<workload>: faster|slower|no difference measured|not evaluated ...`) and `numerics passed|failed|skipped`. `adopt` prints a line
for each step and `next: rewrite the lines that BUMP.md lists, then scripts/overgear bump commit <pN>`.

**Checks.**

1. **The target.** The first line of the bump says the tag it goes to and its date: tell the user before `run`. The default is the newest tag of the
   family's pattern (`^b\d+$` for `llama` and `llama-next`; `^v\d+\.\d+\.\d+$` for the Strata families) that descends from the pin; `--for-arch` is
   the oldest tag whose `src/llama-arch.cpp` lists the architecture; `--to <ref>` is a tag, a branch or a commit. For a Strata family read the release
   notes first (`gh api repos/Niko1221/Strata/releases/tags/<tag> --jq .body`): a changed flag, a new required option or a moved file is what the
   adapters may need.
2. **The patches**, one answer each:
   - `clean`: it applies with its context exactly as it is, no fuzz and no three-way merge.
   - `upstream`: it does not apply, but applies in reverse: the new commit has the change, so the patch is dropped.
   - `conflict`: neither. The replay stops there, and the later patches are `pending`, because they may depend on it.
   - `ported`, after `run`: a port job made it apply. Of a patch that upstream has only in part, the hunks that applied are the port, when the session
     ended with the exit code 0 and wrote a note that says where the new commit has the rest. A whole patch is `upstream` after a port job on the same
     evidence; the same tree with no such evidence fails the bump, because a patch is never dropped on no evidence.
   - `repair`: a patch of firemine's own that `bump repair` added (check 5), after all the others.

   A ported patch is judged by the family's checks only. Its own row of the patch README may name others (a kernel's own test, a KL against a
   reference): run those on the new base too before you call the port right ([AGENTS.md](../../../AGENTS.md)). The bump's state is `replaying`
   (patches are still to try), `conflict`, `replayed` (every patch has an answer), `failed` (a port job ended with no port: tell the user and make
   the bump again), `adopting`, `adopted`, `undoing` or `undone`. A bump whose every patch is `upstream`, or whose family has none, still has its
   final: the bare new commit is built, checked and measured.
3. **The models of `run`.** Name with `--model <id>` the model that needs the bump and, when the user asks for it, the others of the engine:
   registered models that the launcher starts on an engine of the family. Each is measured at its adopted start, or else at the start that the
   launcher makes of it now, and each costs hours of the GPU. Every later `run` of this bump names the same models. A final job has no driver at all:
   no session ever edits its tree, so what is measured is exactly the patch files that `adopt` installs.

   **An engine that no model uses.** Name none for a llama.cpp family with no patch of firemine's on which no registered model runs (`llama-next`,
   before the model that needs its new version is installed): `scripts/overgear bump run <pN>`. The two final jobs are built and pass their checks, or
   do not, and nothing is measured: `show`, `BUMP.md` and the record say `not measured: no model runs on this engine`, never `passed`. You need not
   know whether a model runs there: `run` refuses an empty list when one does, and names it. It also refuses one for a family that has patches,
   because a patch is judged by a model, and for a Strata family, whose adapter check starts from the run configuration of a model.
4. **The verdict**, in `show`. The bump is **adoptable** when the final batch is `done`, every final job is `passed`, every workload of every series
   says `faster` or `no difference measured`, and every numerics is `passed`. `adopt` refuses any other, with one reason for each. No switch takes a
   pin that is slower: say so to the user and stop. A `numerics` that is `skipped` is accepted in two ways only:
   - on the user's own words: `--numerics-skipped-ok "<their words>"`, recorded as they are: never write those words yourself. `strata` has no
     numerics (its engine has no `STRATA_FOLLOW`), so there only their words accept it;
   - for llama.cpp, when the reason is `its numerics needs a ref_tool built from its tree, and it does not compile: <line>`, on `--probe`: the pinned
     build and the bumped one answer six prompts identically ([below](#the-probe-in-place-of-a-numerics)).
5. **A final job that failed** (`show`: `<build> job <cM> failed`) is no dead end. `scripts/overgear bump repair <pN> --flavour <build>` (`vulkan` or
   `hip` for llama.cpp, no flavour for Strata) makes a `port` job on the new commit with the whole series, and a driver fixes it. When it passes, its
   change is the patch `<NNNN>-repair-<build>.patch`, the failed final is put aside, and `bump run <pN> --model <id> ...` makes a new one: a hash, a
   series and the numerics for each model again. When both builds failed, repair one and let the new final show whether the other still fails. A
   `refused` final did not build or pass on the bare new commit: that is upstream's to fix, not firemine's. Tell the user that the pin now carries a
   patch that firemine never had, and what it repairs.
6. **After `adopt`**, `BUMP.md` lists the lines that still name the old version and the data that is coupled to the pin (a table of refused flags, a
   revision, a requirements file, an exam). Make each true for the new version: `adopt` writes the record, the patch table and nothing else in prose.
   Run the launcher's tests (`python3 -m unittest discover -s tests/launcher -t .`) and overgear's. Then `commit` takes the files the adoption wrote
   and, whole, each listed file that you changed: no other change may be in those files. Do not restart the launcher: tell the user which engines
   changed.
7. **What the adoption does to the trees of the lab**: it leaves them alive
   ([The two folders of an engine](../../../docs/multi-engine.md#the-two-folders-of-an-engine)). A code job that did not finish keeps its tree and its
   work, at the old commit. Two things do not go on by themselves: an exam is verified again with `scripts/overgear exams verify <id>`, and a job
   whose base variant no batch had built yet is made again with `scripts/overgear code new`. Tell the user which ones.

`adopt` does its steps in this order: `pin`, `patches`, `readme` (the patch table), `build` (the real build script), `record` (`docs/amd-rdna3.md`)
and `notes` (the two lists of check 6). When one fails, the next `adopt` goes on from it, or `bump undo` takes back what was written. Both `adopt` and
`undo` are refused while a batch, a series or a job of a campaign or a duel runs, and no batch can start beside them.

**Back an adoption out.** When a model does not start on the new build, or shows a regression that the series did not,
`scripts/overgear bump undo <pN> --why "<the reason>"` takes the adoption back, whether it was committed or not. It needs the user's yes, because it
changes the engine that the launcher starts. Its steps; when one fails, the same command goes on with the step that is left:

1. `files`: the `PIN=` of `scripts/build-<family>.sh`, the patches of `scripts/<family>-patches` and their table (the README beside them, or
   `docs/multi-engine.md` for `llama`) are those of before again. What an adoption that was not committed wrote is kept in `<dossier>/undone.patch`.
2. `build`: the build script with `--back` leads the engine to the folder of before in seconds, with no compile and no network; only when no folder
   holds a build that is provably of the old pin does it compile the old commit. After an adoption whose build failed it says
   `the engine is at <the old ref> already: the build script is not run`. The logs are `<dossier>/undo-back.log` and `<dossier>/undo-build.log`.
3. `record`, only for an adoption that was committed: a record of the return in `docs/amd-rdna3.md` and one local commit.

It refuses, before anything is written, when going back would lose what was made since: a patch that was added or changed in the patch directory, a
model that the old engine does not read, a later move of the pin, or uncommitted work in the files that it writes. After it:

- `not taken back, read it again: <file> ...` names what only a reader can judge: make each true for the old version.
- `<engine> still runs from the build that was undone: it changes at its next start`: tell the user, and do not stop it.
- `<id> (<arch>) runs on <family>, and <the old ref> does not read it: ...`: tell the user; the bump that the line names gives the model its engine
  again.
- The bump is `undone`: `run`, `adopt` and `commit` refuse it. The next try is `scripts/overgear bump new <family> [--to <ref>]`.

**Carry a change that measured faster.** A code job that passed, whose series says `faster` and whose numerics passed, is in no engine yet. The same
commands bring it into the launcher, with the pin where it is and one patch more:

```bash
scripts/overgear bump new llama-next --carry <cN>
scripts/overgear bump run <pN>                                               # (Claude) in mode 2
scripts/overgear bump wait <pN> <jN>                                         # (Claude) in mode 2
scripts/overgear bump adopt <pN>                                             # (Claude) in mode 2
scripts/overgear bump commit <pN>
```

- `new` uses no network. `run` needs no `--model`: the change is judged by the model that it was measured on, the brain and the model of the chat,
  those of them that this engine runs.
- The series is today's engine against the same engine with the patch. `bump wait` ends with `0` when the bump can be adopted, and with `5` when the
  change was measured and is given up: a result, not an error. Tell the user and stop.
- After `adopt` there is no line to rewrite: `commit` follows at once. A carry takes no words of the user in place of a measure, and is not repaired.
- A correction for the clue `off-card` is not carried, because no series beside today's engine can judge it: see [Clues of a campaign](clues.md).

## The probe in place of a numerics

Only for a numerics that no `ref_tool` can compute (check 4). The final batch made a campaign for each model: `bump-<pN>-<id>`, or
`bump-<pN>-<K>-<id>` after repairs (`K` is one more than the number of `final put aside:` lines of `show`). Copy the arms `old` and `new` from
`series/bump/SERIES.json` of that campaign into two files and remove `workloads` ([Arm files](../reference/arms.md#arm-files)). Change nothing else:
`adopt` refuses two arms that differ in more than their variant, or a probe at another start than the series. It does not see an option or a variable
that both files add: such a probe is taken and says nothing of the start.

```bash
scripts/overgear probe bump-<pN>-<id> <pinned-arm.json> --name pinned             # (Claude) in mode 2
scripts/overgear probe bump-<pN>-<id> <bumped-arm.json> --name bumped             # (Claude) in mode 2
scripts/overgear bump adopt <pN> --probe bump-<pN>-<id> probes/pinned probes/bumped
```

**Write in PIANO.md.** Under `## engines` of the campaign that sent you here, when there is one: the bump's id, the ref and its date, what each patch
became, the series and numerics of each model and how the numerics was accepted, the commit, and the user's yes. A bump with no campaign has
`BUMP.md` as its record. After the adoption run `scripts/overgear engines <slug>` again, because it reads the pin that the build made, and then
`decide`:

```bash
scripts/overgear decide <slug> engines "llama.cpp b<N> reads <arch> (bump p1 adopted and committed); llama-vulkan runs it, llama-hip is not built"
```

**If it fails.** The line you see, then what to do. Where the message itself says what to do, do that.

`bump new`:

- `the upstream has nothing newer that is tagged`, or `none of the <n> tags of <family> after <12 digits> has an entry for it in src/llama-arch.cpp`:
  nothing to bump to. Tell the user.
- `there is nothing newer to bump to`, `a bump moves forward on the history of the pin`, `is not a tag, a branch or a commit of the mirror`: name a
  tag of the mirror that follows the pin.
- `--for-arch is for the llama.cpp families`, `give either a target or an architecture, not both: the architecture picks the tag`: take the wrong
  option away.
- `overgear: git ... failed` in `new`: the network. Before the line `bump <pN> made: <dossier>` no dossier was made, so run `new` again; after it use
  `bump run` (a second `new` would make a second bump beside it).
- `the family llama-fm is frozen`: for a model that a later release reads, bump `llama-next`.
- `only a change that passed its checks is carried` (`--carry`): nothing to carry. `scripts/overgear batch new --codes <cN>` measures a job that was
  never measured.
- `run scripts/build-<family>.sh, and carry the change then`: the engine that is there is not the one that the script pins. Run the script with no
  batch, series or job running.

`bump run`:

- `only a bump that is replaying, in conflict or replayed is run`: a `failed` bump is made again; the others are past `run`. Its twin in `adopt` is
  `only a bump that is replayed (or begun to be adopted) is adopted`.
- `no registered model '<id>' that the registry can read`, `has no adopted start, and the launcher would not start it as it is: <reason>`,
  `name a model of that family`, `the models of a bump are registered ids, each named once, not ...`: name each model once, one that the launcher
  starts on an engine of the family. A reason that names the memory means that the machine is short now: free it and run again.
- `for the models that run on it: --model <id>`, `carries firemine's patches, and a patch is judged by a model: name one with --model`,
  `is checked with the run configuration of a model: name one with --model`: there is something to measure. Name the models of the message.
- `bump <pN> has its final batch <bM> already, which measures <models> ... so name the same models`, or
  `so name none, or make the bump again to measure one`: do that. Other models need a new bump.
- `the lab runs one batch at a time`: wait for that batch (`batch show <bM>`), then the same command; what was made is gone on with.
- `is being run by another process: wait for its job`: `bump wait <pN> <jN>` for that job.
- `is not provably <family> <pin> with its patches`, or `has no build stamp`: the launcher's own build is not what the repository says. Run the script
  that the message names, then the command again.
- `why: batch <bM> is paused`: `scripts/overgear batch resume <bM>` when the user is done with the GPU; when `batch show <bM>` says `done`,
  `bump run` again takes the result.
- `why: batch <bM> is <state>: ...` and exit code `4`: the same command goes on.
- `the port job <cM> of <name> is failed|refused|escaped: <why>`: read `scripts/overgear code show <cM>`, tell the user, make the bump again.
- `ended with no change and a tree equal to its base, and nothing says that the new commit has the change (...): the patch is not dropped`, or
  `no driver has attempts left; the last attempt: no change`: the port session crashed, was cut, or wrote no note. Read the attempt's `driver.log`
  (`<lab root>/code/<cM>/attempts/<n>/`), remove the cause, make the bump again.

`bump repair`:

- `only a final job that failed is repaired`, `a final job is repaired when every patch has an answer (replayed) and the final batch has ended`,
  `name it with --flavour vulkan or hip`, `leave --flavour out`: do what the message says.
- `there is nothing of firemine's to repair: tell the user`: the bare new commit fails, and that is upstream's.
- `why: the repair job <cM> of <build> is failed|refused|escaped`, or `passed, and it cannot be taken: <error>`: the bump is as it was. Read the job;
  `bump repair` again is another try (`--driver claude` after `local`).
- `a carried change that does not build is given up: nothing depends on it`: nothing to do.

`bump adopt` and `bump commit`:

- `overgear: bump <pN> is not adoptable: ...`: read each reason. A batch that is not done: `run`. `slower`, `failed`, `not evaluated`: tell the user.
  A skipped numerics: check 4. A `no difference measured` whose medians lose more than 1 %, or a patch that a port job's note alone dropped: only the
  user's words (`--loss-ok`, `--drops-ok`), after they have read the medians or the patch.
- `and the final batch measured none: make the bump again ... and name it`: a model was installed on the engine since. After
  `first take back what the adoption wrote`, `bump undo` comes before.
- `a carried change is adopted for what was measured and nothing else: ...`: leave the option out.
- `is not adopted while <batch, series or job> ...`: wait for it to end, never stop it. With
  `the build script replaces the engine that they measure; wait for them to end` nothing was written; with `it began after the adoption did` the steps
  that are done stay; with `it began while the build script ran, ... the build is not noted as done` the next `adopt` builds again, and a numerics or
  a duel that ran meanwhile is made of two engines: make it again.
- `this bump is being adopted or undone by another process` (`<dossier>/ADOPT.lock`): wait for it, then `show`.
- ``tracked files that the `notes` step reads ... have uncommitted changes``, or
  `files that the adoption writes have uncommitted changes (git status: ...): the commit takes the whole files, so work of the user's in them would go with it; commit or undo them first`:
  ask the user to commit it or put it aside, then `adopt` again.
- `the pin or the script was changed after the bump was made; make the bump again`,
  `patches were changed after the bump was made; make the bump again`, `the dossier was changed by hand; make the bump again`: do that. Never edit a
  `PIN=` or a patch of an engine by hand.
- `failed with exit code <n>; the last lines of <dossier>/adopt-build.log: ...`: the engine in use is the one of before. Remove the cause and run the
  same command, or `bump undo`.
- `is adopted already`: `commit` is next. `only an adopted bump is committed`: `adopt` first. `is committed already`: nothing to do.
- ``bump <pN> is undoing: `scripts/overgear bump undo <pN>` goes on``, or `is undone: the next try is ...`: finish the undo, or make a new bump.

`bump undo`:

- `nothing of it was adopted, so there is nothing to undo`: nothing to do.
- `is not undone while ...`, `it began after the undo did`: wait for it to end, then the same command.
- `bump <pM> carried another change onto it; take that one back first: ...`: undo that one first, with the user's yes.
- `<id> (<arch>) runs on <family>, and <the old ref> does not read it; keep this engine, or move to a later one`: tell the user. An adoption that is
  not committed is ended first, with the commands of the message.
- `scripts/<family>-patches changed after it (<names>), and going back would lose them; make a new bump instead`,
  `undo first what moved it since, the latest bump first`: do that.
- `files that it writes have uncommitted changes (git status: ...)`, `what it wrote was committed by hand, not with ...`,
  `has patches that are neither of before nor of the adoption`: do what the message says, with the user; a commit needs their own yes.
