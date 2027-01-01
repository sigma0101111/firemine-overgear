# Code jobs and exams

The phases measure what an engine can be set to do. A **code job** changes the engine, or firemine itself: a driver (a headless coding session, on the
local brain or on Claude) edits the source in a worktree of its own, and overgear builds the result and judges it. Nothing that a driver writes is
trusted until overgear's checks pass. A job belongs to no campaign; its files are in `~/.cache/firemine/overgear/lab/`. The kinds:

- `port`: bring a named change onto a new base. When it applies with no rejected hunk no driver is needed (`driverless`).
- `patch`: write new code from a description: a fusion, a kernel, an option.
- `fix`: make a tree pass a check that it failed. The next attempt of a failed `port` or `patch` is a `fix`.
- `overgear-fix`: correct firemine itself, from a clue ([below](#a-job-on-firemine-itself)).

## The life of a job

1. **Made** from a JSON file: the kind, the engine family, the flavour (`vulkan` or `hip`: required for `llama`, `llama-next` and `llama-fm`, refused
   for the others), the goal, the base patches, the likely files, and the checks. At least one check has `took_effect`: it fails on the unchanged base
   and passes when the change works. A job with no check that can fail is refused. `code new` makes the worktree and `TASK.md`, which the driver
   reads.
2. **Tried on the base** by a batch, before a driver works: each took-effect check must fail there and every other check must pass, else the job is
   `refused`.
3. **Attempted**: one fresh session on `TASK.md`, which writes only in its tree (and may write `OVERGEAR_DONE.md` beside it, to say what it changed)
   and `Read`s only its job's directory ([what a session may do](../rules/code-jobs.md)). Then overgear, not the driver, checks that nothing outside
   changed (else the job is `escaped`), that there is a change, that it builds, and runs every check. A driver has 3 attempts, then the next driver of
   the list ([The drivers of a code job](../MODES.md#the-drivers-of-a-code-job)).
4. **`passed`** gives the variant `c<N>`: a build that an arm may run (`"variant": "c<N>"`, [Arm files](../reference/arms.md#arm-files)), so the usual
   A-B-B-A against the pinned engine measures it, and `numerics` afterwards. Putting it into the launcher is by hand, with the user's yes.

```bash
scripts/overgear code new <args.json>
scripts/overgear batch new --codes <c1,c2>
scripts/overgear batch run <id>
scripts/overgear batch wait <id> <job>
```

A batch alternates turns of the brain, in which drivers work, and turns of the GPU, in which checks and series run. It is long (8 hours are the
default budget): start `batch wait` in the background, do nothing else on the machine meanwhile, and do not edit this repository. In mode 1 the brain
starts the batch and waits for it, and the attempts are separate sessions on the same model. Everything else is in
[overgear code](../reference/code-jobs.md#overgear-code), [Files of a code job](../reference/code-jobs.md#files-of-a-code-job) and
[overgear batch](../reference/batch.md#overgear-batch).

## Jobs that overgear finds

- **From an engine's upstream**: `scout` lists the commits since the pin that may be faster here, and `scout make` turns them into `port` jobs with a
  series each ([overgear scout](../reference/scout.md#overgear-scout)). The took-effect check `reaches-build` ends a commit that changes nothing in
  the build before any GPU time. A merge is never a job: a [pin bump](bump.md) brings it.
- **From a model's profile**: `families` lists the costs that a code job can go after, and `families --make` turns those above their threshold into
  `patch` jobs ([overgear families](../reference/profile.md#overgear-families)). A **family** is one kind of change, a fusion of two small operations
  say, and `overgear/families/<engine>.json` lists them ([A families table](../reference/profile.md#a-families-table)).

Both make one batch, with a series for each variant against its base, and numerics when the series says faster. [A research night](night.md) is the
way through them.

```bash
scripts/overgear scout strata-q4
scripts/overgear scout make <sN> --model <id> --driver local
scripts/overgear families <slug>
scripts/overgear families <slug> --make [--only <id>,...]
scripts/overgear batch run <id>
```

## A job on firemine itself

What firemine predicts, reads or decides can disagree with what a campaign measured: that is a clue, and its correction is a job of the kind
`overgear-fix`. It is made from the clue, never with `code new`. The session works in a worktree of this repository, with what is known of the clue in
the job's `evidence/`, and must add a test that fails without its change. It may not edit the existing tests, nor touch what raises clues, what judges
jobs, the verdicts, the engines, the records or the rules: a correction of those is a person's. A session that finds the clue to be no defect says
`CHECK-BROKEN: <why>`, which ends the job as `refused`.

`passed` lands nothing: `clues land` commits the change once somebody other than its author has read it, a person or the fresh session of `review`,
and `clues undo` takes it back ([Clues of a campaign](clues.md)).

## Exams

An exam is a code job whose answer is known: a patch that firemine already has. The driver gets what the patch's author wrote about it, never the
diff, and makes it again. The grades, each including the one before: 0 nothing usable, 1 it builds, 2 the job passed, 3 its variant is as fast as the
answer's. The exams say which kinds of job a driver can be given.

```bash
scripts/overgear exams list
scripts/overgear exams verify <id>
scripts/overgear exams run --driver local
scripts/overgear exams report <run>
```

`verify` proves the exam itself, once and again after a pin bump: the check fails on the base, the answer passes, and each of the exam's `wrong`
patches fails. An exam that is not verified does not run. How one is written: `overgear/exams/README.md`; the options and the files:
[overgear exams](../reference/exams.md#overgear-exams), [Exam files](../reference/exams.md#exam-files).
