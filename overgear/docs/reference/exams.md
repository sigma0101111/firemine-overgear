# Exams and the brain

## overgear exams

```
scripts/overgear exams list
scripts/overgear exams verify <id>
scripts/overgear exams run --driver local [--model <id>] [--usable-only] [--only <a,b>] [--budget-minutes <N>]
scripts/overgear exams run --driver claude [--usable-only] [--only <a,b>] [--budget-minutes <N>]
scripts/overgear exams report <run>
```

An exam is a [code job](code-jobs.md#overgear-code) whose answer is a patch that firemine has already. The driver gets the description of the patch,
never its diff, and makes it again. The grades, each with the one before:

- 0: nothing usable. 1: some attempt builds. 2: the job passed, and its variant is `slower` than the answer on no workload. 3: every workload says
  `faster` or `no difference measured`. A job that passed and is slower is `1 (passed, slower)`.

The commands:

- `list`: each exam, its kind, family, the model of its speed grade, and whether it is verified.
- `verify <id>` proves the exam: it builds the base and the answer as the variants `<id>-base` and `<id>-answer` and writes `verified` in the exam's
  file when the rules hold. The rules: `the answer passes every check`; `a took-effect check fails on the unchanged base`;
  `the old version of a port does not apply cleanly to the new base`; `some check fails for every wrong patch`. It does not run the other checks on
  the base: one that fails there and passes on the answer must be `took_effect`, or its job is refused. When one is broken it is exit code 1, with a
  line for each, and `verified` becomes `null`. What the machine did (a kill, a lost reservation) is no verdict and leaves the file as it was. Run it
  again after a pin bump.
- `run --driver local|claude` makes a code job for each exam, a campaign for each model that a speed grade needs, and a batch with the A-B-B-A of each
  change against the answer; then it starts the batch and prints the command that waits for it.
  - `--model <id>`: the model that a `local` run grades (default the brain). `--only <a,b>`: these exams. `--budget-minutes` (480): of one run of the
    batch.
  - Refused before anything is made: an exam that is not verified, or changed since; one that needs a model that is gone. `--usable-only` leaves these
    out, each with its reason.
- `report <run>` writes `<lab root>/exams/<run>/EXAMS.md` and prints it. The newest finished series of an exam's job counts, also when it was made
  later in another batch.

## Exam files

- `overgear/exams/<id>.json`: the exam. `overgear/exams/<id>/<name>.patch`: a wrong patch. `overgear/exams/README.md`: how an exam is written.
- `<lab root>/variants/<id>-base/`, `<id>-answer/`: what `verify` built; `<id>-wrong-<name>/` stays only when the exam is not verified.
- `<lab root>/exams/<run>/RUN.json`, `EXAMS.md`. The jobs, the batch and the campaigns (`exams-<run>-<model id>`) are ordinary ones.

### An exam file

- `id`: the file's name. `kind`: `patch` (made from its description) or `port` (a patch of before a pin bump, carried to the new pin). `family`;
  `flavour` (`vulkan`, `hip` or `null`).
- `base_patches`: the family's patches before the answer. `answer`: `scripts/<family>-patches/<file>.patch`. `change`: `null`, or for a `port` the old
  version of the patch, a file of `overgear/exams/<id>/`.
- `goal` (optional): what the driver is told, when the patch's own header would give the way away. `files_hint`: files that the answer changes, never
  one that it creates.
- `checks`: a list of [checks](code-jobs.md#a-check), at least one with `took_effect`. `wrong` (optional): mistakes that some check must catch.
- `speed`: `null`, or `model_id`, `engine`, `options`, `config_patch`, `context`, `workloads`.
- `verified`: `null`, or `date`, `base_variant_sha256`, `answer_variant_sha256`, `exam_sha256` (of the exam without this key). An exam whose file or
  variants are not these is verified again.

### RUN.json

- `id` (`e<N>`), `driver`, `model` (`null` for claude), `exams`, `exam_sha256`, `left_out` (exam to reason), `unmeasured` (exams with no series),
  `codes` (exam to job), `batch`, `campaigns` (model to campaign).

### EXAMS.md

- `## Exams`: `Exam`, `Kind`, `Driver`, `Grade`, `Attempts`, `Minutes`, `Diff lines`, `Speed` (the word of each workload, or why there is none) and
  `Job`.
- `## Kinds`: `Kind`, `Exams`, `Grade 2 or more`, `Share`. A job that the runner refused before its first attempt says nothing of the driver: `n/a`,
  in no share, on a line of its own.
- What was left out, and why; what passed and is slower than the answer.

## overgear brain

```
scripts/overgear brain
scripts/overgear brain check <model>
scripts/overgear brain set [<model>]
scripts/overgear brain set --resume <run>
scripts/overgear brain wait <run> <job> [--max-minutes <N>]
```

The brain is the installed model that writes the code of the `local` attempts and that `firemine claude` starts with: `claude_code.model` of
firemine's configuration ([The drivers of a code job](../MODES.md#the-drivers-of-a-code-job)).

- With no action: the brain, and which model drives each kind of code job, with its exams.
- `check <model>`: the works check alone; it changes nothing. A model that passed can take the turn of a brain that does not start.
- `set [<model>]` (default: the one adopted last): the works check, the switch, the exams and the kinds. `--resume <run>` goes on with one that was
  cut. Refused to the executor of mode 2.
- `wait <run> <job>`: the job's log until it ends, and its exit code.

`<model>` is an id, a name, or a part that only one installed model has. `check` and `set` start the job `brain-run`, and are refused while another
model is tried or a batch or a bump holds the lab.

**The steps of a run:**

1. **The works check** (`overgear.brain.works_check`). It waits until 60 s after the job began, loads the model and gives a session one thing: "Run
   `scripts/overgear status` with your Bash tool, once. Then answer with the whole output." It has 10 turns and 30 minutes, and the output has a word
   made for this session. A session that fails is made once more. *Failed*: the run is `kept`, nothing changes, exit code `5`. *Not judged*, because
   the launcher, the memory or another process was in the way: `stopped`, and the last line has the command that asks again.
2. **The switch**: `claude_code.model` is the model from now on. Each kind keeps the model that drove it (`local_models`) until the exams say
   otherwise, and `brain_options` of the old brain are taken out. The line has the command that goes back.
3. **The exams**: the newest run of the model over the exams as they are now, else a new one, with a budget of 1440 minutes. They take hours, and do
   not hold back the switch.
4. **The kinds**: the brain takes a kind when it did every graded exam of it at grade 2 or more. A kind with no exam (`fix`) follows `patch`.

## overgear brain-run

```
scripts/overgear brain-run <run> [--check]
```

The job of `brain set` and `brain check`; it goes on from its record. Exit code 0 `done`, `5` `kept`, 1 `stopped` or refused, 143 after a pause.

## Files of a brain

`<lab root>/brains/<run>/`: `BRAIN.json`, `works-<n>.log` (what a session of the works check printed), `DIARIO.md`, `jobs/`.
`<lab root>/brains/RUN.lock`: one model is tried at a time.

### BRAIN.json

- `id`, `model`, `old` (the brain of before). `file`: `path`, `bytes`, `mtime_ns`: the check says something of that file only. `engine`: who served
  it.
- `state`: `checking`, `examining`, `done`, `kept` or `stopped`; `why` (Italian).
- `works`: `null` until judged, then `passed`, `why`, `log`, `seconds`. `switched_at`: `null` when it was not made the brain.
- `exams_run` (`e<N>`), `left_out`. `kinds`: for each `passed`, `good`, `counted`, `local` (who drives it now). `commit`: of exam files that were
  verified again.
