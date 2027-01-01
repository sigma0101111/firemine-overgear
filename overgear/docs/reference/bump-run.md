# Pin bump: the job, the repair and the files

## overgear bump-run

```
scripts/overgear bump-run <pN> [--model <id> ...] [--driver local|claude] [--budget-minutes N]
```

The job of `bump run`: it replays the patches on the new commit, gets a port of each that conflicts, and measures the result. The GPU is used only
inside the turns of its batches.

- **The port job** is a `port` code job of the conflicting patch; its tree is the new commit with the patches replayed so far. Its label is
  `bump-<pN>-<name>`. `--driver` names who works on it; without it the configuration's order holds. It runs in a batch of its own, with
  `--budget-minutes` (480) for each run.
- **Its verdict:**
  - `passed`: the diff becomes `patches/<name>`, with the author and the message of the original: the patch is `ported`.
  - It ended with no change: upstream has the patch. It is dropped (`upstream`) only when the last attempt's session ended with the exit code 0 and
    left a non-empty note. When some hunks had applied, those hunks are the port. Without that evidence the bump is `failed`: a driver that did
    nothing leaves the same tree.
  - Any other end makes the bump `failed`, with the job's `why`.
- **The final batch** builds the bare new commit with all the patches that apply (`clean`, `ported` and `repair`) as one change, checks it and
  measures it against the pinned engine.
  - Its code job works for no driver and is given none (`drivers` is `[]`): what is measured must be what the patch files make. llama.cpp has two
    final jobs, `vulkan` and `hip`; a Strata family has one.
  - The checks are the family's, and `overgear.adaptercheck`: the launcher's adapters still fit the engine.
  - For each model, a campaign `bump-<pN>-<model id>` (`bump-<pN>-<K>-<model id>` for the K-th final) with the model's own start, the series `bump`
    and the numerics, whatever the series says. The campaigns are made first: hashing a model takes minutes and can fail.
  - A bump with no patch left (every patch is `upstream`, or the family has none) still has its final: an empty `change` for `drivers: []`.
  - Of a carry, the base is the engine of today, and what is measured is the carried patch alone.
- **A run that does not end** (the budget, a brain that was loaded, `batch pause`) leaves the job without a verdict, and `bump run` again goes on with
  the same job and batch. A paused batch first needs `batch resume <id>`.
- One run at a time on a bump (`RUN.lock`), and one batch at a time in the lab.
- **Output**, in the job's log: `patch <name>: <status>`, `bump <pN>: every patch has an answer`, `bump <pN>: patch <name> conflicts`, and the
  batches' lines. [`bump wait <pN> <jN>`](bump.md#overgear-bump) waits for it: `wait` opens campaigns only.
- Exit codes: exit code 0: the final batch is done (whether its jobs passed is in `bump show`). exit code 4: a batch stopped with no verdict. exit
  code 5 (`overgear.bumpfinal.NOT_KEPT_CODE`): a carry was measured and is given up: a result, not an error. exit code 1: an error, or a bump that
  failed.

## overgear bump-repair

```
scripts/overgear bump-repair <pN> [--flavour vulkan|hip] [--driver local|claude] [--budget-minutes N]
```

The job of `bump repair`, for a bump whose final batch is done and whose final job of one build failed: for example a patch that was ported on Vulkan
and breaks the HIP build. The repair becomes one more patch of firemine's.

- **The repair job** is a `port` code job on the bare new commit (`<dossier>/no-patches/` is its empty patch directory) that carries the whole series.
  It is `driverless` at first: the batch builds it as it is, and the failure is what the driver starts from. Its goal names the failed checks and
  their logs.
- **Its verdict:**
  - `passed`: the difference becomes `patches/<NNNN>-repair-<build>.patch`, with the subject `Repair the series at <ref> for <build>` and the author
    `overgear <overgear@localhost>`. The failed final goes into `finals_failed`, and `bump run <pN> --model <id> ...` makes a new one, whose campaigns
    are `bump-<pN>-<K>-<model id>`. The whole final is put aside, also when the other build had passed.
  - It passed with the series as it is: no patch is written, and the final is put aside the same way.
  - Any other end leaves the bump as it was, with the reason in `why`; `bump repair` again makes another try.
- A repair that does not end goes on with `bump repair` again. It holds the bump's RUN.lock.
- Exit codes: exit code 0: the repair is in the record. exit code 4: the batch stopped with no verdict. exit code 1: an error, or a repair that
  failed.

## Files of a bump

In `<lab root>/bumps/<id>/`:

- `BUMP.json` (the record), `BUMP.md` (the same as a document): written by `bump new`, the replay, `bump run`, `bump repair`, `bump adopt`,
  `bump commit` and `bump undo`.
- `CARRY.patch`: the change of the code job that is carried. The replay refuses a file that changed since.
- `patches/<NNNN-subject.patch>`: each patch that applies, as `git format-patch` gives it for the new commit. `no-patches/`: empty.
- `replay/`: the scratch tree: the new commit with the patches committed one by one.
- `adopt-build.log`: what the build script printed. `undone.patch`: what an adoption that was not committed had written, which the undo took away.
  `undo-back.log`, `undo-build.log`: the build scripts of an undo.
- `ADOPT.lock`, `RUN.lock`: one process at a time adopts, and one runs. `jobs/`: the detached jobs.

### BUMP.json

- `id`, `family`, `pin_from`, `pin_to`, `ref` (what the target was named by), `date` (of that commit), `created`.
- `carry`: `null` for a move of the pin, else `{"job", "patch", "flavour", "proof"}`; `proof` is
  `{"batch", "campaign", "sid", "model", "says", "numerics"}`.
- `patches`: for each, in order: `name`, `sha256` (one that changed since is refused), `why`, `job`, `batch`, `unproven` (only a note says that
  upstream has it) and `status`:
  - `pending`: not tried. `clean`: it applies. `ported`: a job made it apply. `upstream`: the new commit has it. `conflict`: the replay stopped here.
    `repair`: a patch of firemine's own that `bump repair` added.
- `jobs`, `batch`: of the ports. `final`: `null`, or `{"jobs", "batch", "series", "cells", "numerics", "repairs"}`: the verdict lines, the figures and
  the numerics (`passed`, `failed`, `skipped`) of each model. `finals_failed`: those that a repair put aside.
- `adopt`: `null` until `bump adopt` begins, then `{"started", "date", "ref_from", "steps", "basis", "accepted", "mentions", "reread", "commit"}`: the
  steps that are done (`pin`, `patches`, `readme`, `build`, `record`, `notes`), why each numerics is accepted, what the user's words accepted, the
  lines that still name the old ref, and what must be read again.
- `undo`: `null` until `bump undo` begins, then `{"started", "date", "steps", "why", "rebuilt", "commit"}`: the steps that are done (`files`, `build`,
  `record`), and whether the old pin had to be built again.
- `state`: `replaying`, `conflict` (a patch has no answer yet), `replayed` (every patch has one), `failed` (no command continues it), `adopting`,
  `adopted` (`bump commit` is left), `undoing` or `undone`. `why`: why it failed or stopped.
