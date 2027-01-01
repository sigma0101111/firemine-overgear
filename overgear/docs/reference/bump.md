# Pin bump: the command

## overgear bump

```
scripts/overgear bump new llama
scripts/overgear bump new llama-next
scripts/overgear bump new strata-q4 --to <ref>
scripts/overgear bump new llama --for-arch <arch>
scripts/overgear bump new llama-next --carry <cN>
scripts/overgear bump run <pN> --model <id> [--model <id> ...] [--driver local] [--budget-minutes N]
scripts/overgear bump run <pN>
scripts/overgear bump repair <pN> [--flavour vulkan|hip] [--driver local] [--budget-minutes N]
scripts/overgear bump wait <pN> <jN> [--max-minutes N]
scripts/overgear bump show <pN>
scripts/overgear bump adopt <pN> [--probe <slug> <sid>/<arm> <sid>/<arm> ...] [--numerics-skipped-ok "<the user's words>"] [--drops-ok "<the user's words>"] [--loss-ok "<the user's words>"]
scripts/overgear bump commit <pN>
scripts/overgear bump undo <pN> [--why "<words>"]
```

Moves the `PIN=` of an engine family to a newer commit of its upstream, with firemine's patches on it (`overgear.bump`). The road, with what to check
after each command, is [Moving an engine's pin](../procedure/bump.md). A bump is not a campaign; its dossier is `<lab root>/bumps/p<N>/`
([Files of a bump](bump-run.md#files-of-a-bump)). **Until `adopt`, no pin moves and nothing of the family is touched**: the trees are made in the lab,
from the scout's mirror. Only `run` uses the GPU.

**Output.** `new` prints `bump <pN> made: <dossier>` and `patch <name>: <status>` for each patch. `show` prints the pins, the state, each patch, the
final jobs, for each model its series and numerics, the adoption or the undo, the dossier and the report (`BUMP.md`; the record is `BUMP.json`), and
the others end with the same. `adopt` ends with ``bump <pN> is adopted: the driver rewrites the lines that name <old ref> (BUMP.md lists them), then
`scripts/overgear bump commit <pN>` ``, `commit` with `bump <pN>: committed <sha> (local, not pushed)`, `undo` with
`bump <pN> is undone: <family> is at <old ref> again`.

**Exit codes.** `new`, `show`, `adopt`, `commit`, `undo`: exit code 0 when done (a replay that ends in a `conflict` is done), exit code 1 for a
refusal or an error, exit code 2 for a mistake in the command line. `run` and `repair`: exit code 0 when the job was started. `wait` returns the job's
own code.

- `new <family> [--to <ref> | --for-arch <arch>]` (network) picks the commit, makes the dossier and replays the patches. The family is `llama`,
  `llama-next`, `strata` or `strata-q4`; `llama-fm` is frozen and refused.
  - **The target**: `--to`, a tag, a branch or a commit of the mirror; without it the newest release tag that descends from the pin
    (`overgear.bumpfile.TAG_PATTERNS`). `--for-arch <arch>` (llama.cpp only): the oldest such tag whose `src/llama-arch.cpp` names the architecture.
    Refused: the pin itself, a commit that does not descend from it, no tag that fits.
  - **The replay** tries each patch of the family in order, on the tree with the ones before it. `clean`: it applies exactly (another line number is
    fine, a fuzz is not). `upstream`: it applies in reverse, so upstream has it, and it is dropped. `conflict`: neither; the replay stops, because a
    later patch may depend on it. `run` goes on from there, and also with a `new` that failed half way.
- `new <family> --carry <cN>` moves no pin: it adds the change of a code job to the family's patches, with no network. The job has `passed` and owes
  no check, is on the pin and the patches of today, and has a proof: a speed entry of a batch whose series keeps the change by the decision rule, and
  whose numerics passed or had nothing to measure. The change becomes `<dossier>/CARRY.patch`, numbered after the last one. A carried change that
  conflicts gets one `port` job; it is kept whole or given up.
- `run <pN> [--model <id> ...] [--driver local|claude] [--budget-minutes N]` starts the job [`bump-run`](bump-run.md#overgear-bump-run): it ports the
  patches that conflict, then builds, checks and measures. It prints `job <jN> started: ...`, `log: ...` and
  `next: scripts/overgear bump wait <pN> <jN>`. Refused for what the job would refuse: a model that is not registered or that starts on another
  family's engine (its start is `overgear.scout.installed_start`), another run of the same bump, and, once there is a final batch, other models than
  those it measures (`bump <pN> has its final batch <bM> already, which measures <models>, and ...`).
  - With no `--model` the bump builds and checks the new commit and measures nothing: right only for a llama.cpp family with no patch of firemine's on
    which no registered model runs (`overgear.bumpfile.models_on`, by `overgear.scout.installed_start`). Else a model is asked for, and always for a
    Strata family. `not measured: no model runs on this engine` stands then where a series or a numerics would.
  - A carry with no `--model` is judged by the model that it was measured on, then by the brain and the model of the chat, when they run on the
    family.
- `repair <pN> [--flavour vulkan|hip] [--driver local|claude] [--budget-minutes N]` starts the job [`bump-repair`](bump-run.md#overgear-bump-repair)
  for a final job that `failed`: a new patch of firemine's own. `--flavour` is required for llama.cpp. A `refused` final is not repaired (its base did
  not build or pass, and nothing of firemine's is in it), nor is a carry, nor a bump with no patch left.
- `wait <pN> <jN> [--max-minutes N]` prints the job's log as it arrives and returns the job's own exit code: 0 done, exit code 4 when it stopped with
  no verdict (the same command again goes on), 1 for an error or a bump that failed. After `--max-minutes` (30) it returns 124, and the job keeps
  running. A job that is not there: `no job '<jN>' (<path> is missing)`.
- `show <pN>` prints the bump, with the verdicts of each series and the figures behind them.
- `adopt <pN>` writes the adoption into the repository and runs the real build; **it commits nothing**.
  - **Adoptable** (`overgear.bumpjudge.adoptable` says every reason against it):
    - every final job is `passed`, for llama.cpp both `vulkan` and `hip`, and none of them passed after a driver's attempt;
    - for each model every workload is `faster` or `no difference measured`, and the point estimates show no loss: the new commit is not more than 1 %
      below the old (`overgear.bumpjudge.LOSS_REL`), nor its best arm below the worst old one. `--loss-ok "<words>"` accepts a loss. A read cell
      (`<workload>.read`) that was not evaluated is no reason;
    - no patch was dropped or cut on the note of a session alone, unless git proves that the change is there. `--drops-ok "<words>"` accepts it;
    - for each model the numerics `passed`. `--numerics-skipped-ok "<words>"` accepts one that was skipped. So does, for a llama.cpp variant whose
      changed header no `ref_tool` compiles against, `--probe <slug> <sid>/<arm> <sid>/<arm>`: two probes of the same start, the pinned build and the
      final job's variant, with six identical answers.
    - The words are the user's, recorded as given; the driver never writes them.
  - **Refused before anything is written**: a bump that is not `replayed`; a batch, a series or a job that runs (the build replaces the engine that
    they measure); a `PIN=` or patch files that are not those that the bump replayed; uncommitted changes in a tracked file that it writes or lists.
    It holds `<dossier>/ADOPT.lock` and the lab's lock, and the GPU lock while it builds.
  - **The steps**, each recorded when done; `adopt` again goes on with those that are left: `pin` (the `PIN=` line of the build script), `patches`
    (the files of the patch directory), `readme` (the patch table), `build` (the real build script; its log is `<dossier>/adopt-build.log`), `record`
    (in `docs/amd-rdna3.md`), `notes` (what the driver rewrites).
  - **What the driver rewrites** is in `BUMP.md`: the lines that still name the old version, and the data that is coupled to the pin (the table of
    refused flags, `strata_q4.MTP_REVISION`, `terminal/requirements.txt`, exams on a dropped patch, rows of the table that need a hand).
  - A model that came onto the engine since the bump was measured with none stops it: take back what was written with `bump undo`.
  - Of a **carry** it adds one patch file, its row and a record, and nothing is left to rewrite. The decision rule must keep the change for at least
    one model, and none may be slower. The four options are refused.
- `commit <pN>` makes the one local commit of the adoption, author `overgear`, not pushed:
  `build(<family>): move the pin to <ref> (overgear bump <pN>)`; of a carry `perf(<family>): <the patch's subject> (overgear bump <pN>)`. It takes the
  adoption's files and the lines that the driver rewrote, and nothing else.
- `undo <pN> [--why "<words>"]` takes an adoption back, committed or not, and goes on where one was cut. It holds the locks of `adopt`, and refuses
  while something runs.
  - **The steps**: `files` (the pin, the patches and the table are those of before; what an adoption that was not committed had written is kept in
    `<dossier>/undone.patch`), `build` (`scripts/build-<family>.sh --back`: the folders of before, with no compile and no network; when they are gone,
    a build of the old commit), `record` (for a committed adoption: a record and one local commit,
    `build(<family>): back to <old ref> (overgear bump <pN> undone)`).
  - **Refused with nothing written**: nothing was adopted; a model that runs on the family now and that the old engine does not read; patch files that
    changed since; a later bump or carry on the same engine, which goes first.
  - **What stays is named** (`not taken back, read it again: <file> <why>`): the driver's own lines and the data that moved with the pin. An engine
    that is running changes at its next start. The bump is `undone`: `run`, `adopt` and `commit` refuse it.
