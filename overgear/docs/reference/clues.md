# Clues and reviews

What to do with one: [Clues of a campaign](../procedure/clues.md).

## overgear clues

```
scripts/overgear clues check <slug>
scripts/overgear clues list [--open] [--campaign <slug>]
scripts/overgear clues close <id> --commit <sha>
scripts/overgear clues close <id> --not-a-defect "<the user's words>"
scripts/overgear clues replay <id>
scripts/overgear clues fix <id> [<id> ...] [--driver local|claude] [--budget-minutes N] [--carry <code-id>]
scripts/overgear clues fix <id> --again "<what the reader refused in the change>" [--driver local|claude] [--budget-minutes N]
scripts/overgear clues land <code-id> --reviewed "<who read the change>: <what they saw>"
scripts/overgear clues land <code-id> --by-review
scripts/overgear clues undo <id>
```

A **clue** is a gap between what the launcher or the user's rules say and what the arms measured or the files hold, with the files and the numbers
that raised it. The same gap in two campaigns is one entry of the register, `<campaign root>/clues/register.json`. No GPU, no network, no engine.
`close`, `land` and `undo` are refused in the executor's process (`OVERGEAR_EXECUTOR`).

Exit code 0, 1 for a refusal or an error (one line on stderr), 2 for a mistake in the command line; `replay` has 4, 5 and 6 too.

### check

Makes the clues of the campaign, puts them into the register and writes `clues/CLUES.json` and `clues/CLUES.md`: a summary in Italian for the user,
then each open clue with what to do and its evidence, and what could not be judged. It prints a line for each clue that is new, open again or not
raised any more, and the count. Exit code 0 whatever it finds; 1 when one of the checks ended in an error, which loses its own clues only.

- **It runs by itself** at the end of each job of `overgear.clues.GPU_COMMANDS` (`series`, `explore-run`, `improve-run`, `probe-run`), done or failed
  but not stopped. Its lines are in the job's log.
- **`job-error` has no check**: what met the error raises it. That is a job that ends with an exception (not a refusal, and not a fault of the machine
  such as a full disk), or a check that every change must pass and that fails on the unchanged base of a code job. The key is the exception's class,
  the file and the text of its line, so the same fault is one clue. A job that began before the fix does not open the clue again.
- **What could not be judged** raises no clue, and is in `not_judged`: `kind`, `why`, `asked`, `arms`, `of`. `asked` is `not here` (the engine is not
  built in this checkout), `cannot` (the model, the variant or the figures are gone), `failed` (the check ended in an error) or `answered` (the
  launcher would start that arm another way now). Only the last lets an open clue go.

### What raises a clue

An arm is judged by its `arm.json`: by what ran, not by what was planned. *Judged now* asks today's code about the campaign's files, on the machine as
the arm found it: raised again after a commit closed it, the fix does not work, and the clue opens again. *Judged then* says what ran: it opens again
only when it ran after the clue was closed, by code that was loaded after it.

A clue that no campaign raises any more stops nothing, and `list` asks to close it. Raised again after that, it is `reopened`.

*Kind: Key.*

- `memory-prediction`: `over:<engine>:<arch>`, `under:<engine>:<arch>`. Judged now; stops the new campaigns of the architecture.
  - The VRAM that the launcher predicts for a llama.cpp engine (`engine_vram`) is more than 1 GiB over, or more than 256 MiB under, the most that an
    arm held. `under` counts no more than the engine itself asked of the card (`engine_memory`, where the driver says it): what another program took
    of the card while the arm ran is not the engine's.
- `owner-rules`: `no-drafts:<engine>`. Judged then; stops every model.
  - An engine answered without drafts, though the drafters phase found an MTP head or a drafter file and the arm did not ask for none.
- `owner-rules`: `not-abliterated:<slug>`. Judged now; the model's own `quality` refuses it.
  - `QUALITY.json` says so, and has not the user's words for it (`not_abliterated_ok`).
- `header-keys`: `<arch>`. Judged now; stops the architecture.
  - The header has keys that `firemine.classify` does not read and that `overgear/clues/known-keys.json` does not list (`keys` for every architecture,
    `by_architecture` for one).
- `context-left`: `<slug>`. Judged now.
  - A context larger than the campaign's leaves the weights where they are and fits the card.
- `engine-log`: `<pattern>:<engine>`. Judged then.
  - A warning or an error line of a llama.cpp arm is of a pattern that `overgear/clues/log-patterns.json` calls `bad`.
- `engine-log-unknown`: the line, with `#` for its numbers. Judged then.
  - Such a line, of any engine, is of no pattern of that file. Logs over 8 MiB, and those of the Vulkan logger, are not read.
- `engine-counter`: `<counter>:<engine>`. Judged then.
  - A counter is outside its bound on a workload (below).
- `off-card`: `room:<engine>`, `full:<engine>:<arch>`. Judged then.
  - More than 64 MiB of what the engine asked of the card were in the PC's memory (`short` of `engine_memory` in [arm.json](arms.md#armjson)): `room`
    when the card had as much free, `full` when it had not.
- `card-held`: the program that holds the most, or `unknown`. Judged then.
  - Other programs held over 256 MiB more than before another arm that asked for the same start, and the start was worse for it (fewer layers on the
    card, a smaller cache or micro-batch, a refusal).
- `same-start`: `<engine>:<model id>`. Judged then.
  - An engine took 8 % longer or more for a decode step in one series than in another with the very same start. The clue says what else differs by
    over 2 %: the clocks, the power, the memory off the card, the settings. A series counts with two arms or more of that start, by the fastest. An
    arm of which a part was off a card with room for it does not count: `off-card` tells that. Explorations are not judged, nor an engine that reads
    its experts from the disk.
- `answer-mark`: `<engine>:<arch>`. Judged then.
  - Two different prompts or more were answered with a mark of the chat template at the end (`<|im_end|>`), which the reader sees. The speeds hold.
- `unexplained-room`: `<engine>:<arch>:<part>`. Judged then.
  - A part of a profile has room (`room_share`) and no finding names it: from 3 % of the step when no rule of the
    [findings table](findings.md#a-findings-table) looks at it, from 10 % when one did and let it pass, or when its cures were tried and gave nothing.
- `machine-figure`: `vram_read_gbps`. Judged now.
  - A product of an engine read the card's memory over 3 % faster than the [machine file](machine.md#files-of-the-machine) says that the card can, so
    every floor made from that figure is too high.
- `job-error`: `<exception> <file> <text of the line>`, `check <name> of <family>`. Judged then.
  - An error of the program (above).

**The counters of an engine** (`overgear.counters`) are in `overgear/clues/counters.json`, `{"schema": 1, "counters": [...]}`. Each has an `id`, the
`engines` that print it, the expression of its line (`re`) and whether it is `cumulative`, or in their place `of`, the field of a request that has the
figure; what it is divided by (`per`: `step` or `request`); the bound (`min` or `max`); `why` (what it means, and where the bound comes from) and
`italian`. `unless` is a flag of the engine: an arm that was started with it is not judged, because the flag makes on purpose what the counter counts.
Workloads of fewer than 50 steps are not judged. Only timed requests count, and not one without the line; for a `cumulative` counter not the one after
it either. With a small `-ub`, a long prompt hides in `graph-reuse` what the decode did: read the workloads with a short prompt (`u2`, `u5`).

### list, close, replay

- `list` prints each entry: its state (`open`, `closed` or `not-a-defect`), what it stops, what it says, what to do with it and the campaigns that saw
  it.
- `close <id>` appends the lesson to `overgear/clues/lessons.json` and **commits that file, alone** (`docs(overgear): the lesson of clue <id>`, not
  pushed). It is refused while the file has a change that is not committed.
  - `--commit <sha>`: the commit that fixed it. It must be in the history and change a file under `tests/`; for `header-keys`, `engine-log-unknown`
    and `engine-counter` the line in the reviewed table (`known-keys.json`, `log-patterns.json`, `counters.json`) is enough. For a kind that is judged
    now, the check is asked again with today's code on each campaign that saw the clue:
    `today's code still raises <id> in <slug>, so the commit is not its fix`.
  - `--not-a-defect "<the user's words>"`: their word, which holds for what was judged and no more (the same keys; the same campaigns; a gap at most
    256 MiB larger; a context no larger). A `machine-figure` that went away because the card was measured again needs none: the words are
    `measured again: <GB/s>`.
- `replay <id>` runs the check again with today's code on the campaigns that saw the clue, and writes nothing. Exit code 0 (`not raised: ...`), 4
  (`raised again: ...`), 5 (`not judged: ...`: something that the evidence names could not be looked at, or the clue has no replay) or 6
  (`raised besides: ...`: a change that corrects one clue at another's cost is no fix). A campaign that is gone is passed over.

### fix

Makes a [code job](code-jobs.md#overgear-code) of firemine's own source (kind `overgear-fix`, on `HEAD`) for each open clue that one can correct, and
one [batch](batch.md#overgear-batch) of them. It prints a line for each job, then `to run it: scripts/overgear batch run <b>`. The entry of the
register keeps it in `fix`. When one of the clues is refused, nothing is made.

*Clue: Its proof.*

- `memory-prediction`, `header-keys`, `unexplained-room` under 10 %: `replay`. What is wrong is in `firemine/matrix.py`, in `firemine/classify.py`, or
  in `overgear/findings/<engine>.json`. A key that changes nothing is listed in `known-keys.json` by a person, not by a job.
- `unexplained-room` from 10 % on, `no-drafts:<engine>`, `engine-log`, `job-error`: a new test with the numbers of the evidence, because what ran is
  not taken back by a change of the code.
- The others are refused with the sentence of what is done in their place: `context-left` (start a campaign at the larger context), `not-abliterated`
  (the user's words, or another file), `engine-log-unknown` (name the line by hand, with its why), `engine-counter` (look for a commit with `scout`
  and `prscout`, or write a patch job), and `off-card`, `card-held`, `same-start`, `answer-mark`, `machine-figure`, a `job-error` in a file that no
  job may change (`overgear.codejudge.FROZEN_OWN`) and one of `check <name> of <family>`: `it waits for a person`.

The checks of a job are commands of [`overgear.selfcheck`](code-jobs.md#the-checks-of-firemines-own-source), in this order:

| Check | Which jobs | On the unchanged base | `timeout_s` |
|---|---|---|---|
| `replay` | those whose proof it is | exit code 4: the clue is raised again, and nothing besides | 600 |
| `found-tests` | those that `--again` makes, when a test showed what was wrong | passes | 1800 |
| `new-test` | all | exit code 4: `no test in the change` | 3600 |
| `suites` | all | passes | 3600 |
| `brain-start` | all | passes | 300 |

- `--driver local|claude`: the one driver of every attempt. Without it, the configuration's order for `overgear-fix` ([MODES.md](../MODES.md)).
  `--budget-minutes N` (480): the time of one run of the batch.
- `--carry <code-id>`: the change of a job that passed on another commit, as it is on `HEAD`, built and checked again with no session. A landing moves
  `HEAD`, so of two clues in one batch the second is carried.
- `--again "<words>"`: a new job after a reader refused the change: it has the words in its goal, and in its evidence the refused change
  (`refused.diff`) and the tests that failed on it (`found_tests.py`), which have to pass now. The job before has `failed` from then on.

### land and undo

- `land <code-id> --reviewed "<who read the change>: <what they saw>"` commits the change of a job that passed, closes its clue with that commit and
  commits the lesson. **Whoever wrote a change does not approve it**: the reader is the user, a stronger driver, or a fresh session that saw only the
  change and the clue. `--by-review` takes the verdict of [overgear review](#overgear-review) in place of the words; without an approval of that very
  change it is refused: `no review approved this change: scripts/overgear review <code-id>`.
  - Refused, with nothing changed, while a batch holds the lab or a job or a series runs, when a file of the change is not clean, and when `HEAD`
    moved: `scripts/overgear clues fix <id> --carry <code-id>`.
  - The commit is `fix(launcher): close clue <id>` when all of it outside `tests/` and `docs/` is under `firemine/`, else
    `fix(overgear): close clue <id>`; author `overgear`, not pushed.
  - When it stops half way, the commit stays, and the last line says what goes on; the same `clues land` goes on too.
  - It ends with a line in Italian for the user, the two commits, `the way back:` with the `git revert` that takes it back, and, for a file of
    `firemine/`, `the launcher runs the old code until it is restarted`.
- `undo <id>` reverts the commit by which `clues land` closed the clue, and opens the clue again; the lesson stays. It asks what `land` asks. A commit
  that was taken back already is not reverted twice. Its last line is for the user:

  | What happened | In Italian |
  |---|---|
  | taken back | `Ho tolto la riparazione.`, and for a change under `firemine/` `Ho tolto la riparazione: vale dal prossimo riavvio del PC.` |
  | taken back already | `Era già stata tolta.` |
  | something runs | `overgear sta lavorando: premi Ferma, o riprova quando ha finito.` |
  | it does not apply, a file is not clean, or git has something under way | `Dopo questa riparazione gli stessi file sono cambiati ancora: per toglierla serve una persona.` |
  | `clues land` did not close the clue with a commit of this repository | `Qui non c'è una mia riparazione da togliere.` |

**A register that cannot be read** is refused by `check`, `list`, `close` and `new`. Move the file away: `check` makes it again from each campaign,
all but its open `job-error` clues, which are in the file that was moved. An entry of a kind that this checkout does not know: run the command from
the checkout that wrote it.

## overgear review

```
scripts/overgear review <code-id>
```

Fresh sessions of the brain read a repair of firemine before it lands (`overgear.review`). The job has passed, is of the family `firemine`, and was
made from a clue that is open.

- `<job>/review/` is made anew with `DIFF.patch` and `CLUE.json`, and `<job>/review-source/` has the source with the change in it until the end. The
  sessions get nothing else: not the task, not what the writer said. They may only `Read`, `Grep` and `Glob` these two, with 80 turns and one hour each,
  and the second may write one file, `tests/overgear/test_found.py` of that source.
- The first looks for faults (`overgear/templates/review.md`): the neighbours of what was changed, what each name that it uses is for, the cause of the
  defect, and what else it changes. It is strict, and finds something in most changes.
- The second shows what was found (`overgear/templates/show.md`): it writes a test for each finding, and overgear runs them in the sandbox of
  [selfcheck](code-jobs.md). A finding blocks when its test fails by an assertion. One whose test passes, or that has none for a reason that the
  session says, is kept as `minor`. When a test ends in an error, one more session is told what was printed; one that still does blocks, and so does a
  finding that nobody says anything of.
- A test that fails is run on the source of before too: one that fails there as well shows what was wrong `before`. When two changes for the clue were
  refused already (`cluefix.REDOS`), such a finding blocks no more, because it is no worse with the change. One that the change brings blocks always.
- The change is approved when nothing blocks. No verdict at all, a session that was cut, and an `approve` with a finding are a `reject`. A session that
  failed because the card or the launcher was taken away judged nothing: an error, and no verdict is kept. One that repeats itself is asked once more,
  then the next brain that passed its works check reads.

It holds the GPU lock while the brain works. It prints the findings, the file, the verdict, and the command that comes next: the landing, or
`clues fix <id> --again "<what blocks it>"`, which has the change made again with those words and those tests. A [night](night.md#overgear-night) gives it by itself.
Exit code 0 for `approve`, 5 for any other verdict, 1 when none could be asked for.

## REVIEW.json

`<job>/review/REVIEW.json`:

- `verdict`: `approve` or `reject`. `findings`: what blocks the change, a list of `{"file", "line", "what"}`, empty for an approval. One that was shown
  has `test` (its name in `found_tests.py`, beside this file) and `before` (true when the test fails without the change too); `why` is what the session that
  wrote the tests said of it. `minor`: the findings that do not block, in the same form.
- `what`: one line in Italian, what the change does; for a session that judged nothing, why. `model`: who read it. `diff_sha256`: the digest of the
  change that it read. `at`: when.
