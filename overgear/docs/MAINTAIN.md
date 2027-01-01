# Changing overgear

For whoever keeps the program: a person, Claude, or the brain. Find your change in the list and follow its steps in order. What each module is for is
in [CODE-MAP.md](CODE-MAP.md).

- [Before any change](#before-any-change), [how the program is built](#how-the-program-is-built)
- Engines: [move a pin](#move-the-pin-of-an-engine), [add a patch](#add-a-patch-to-an-engine), [add an engine or a family](#add-an-engine-or-a-family)
- Speed: [add a knob](#add-a-knob), [add a finding or a cure](#add-a-finding-or-a-cure), [add a code job family](#add-a-family-of-code-jobs),
  [add a workload](#add-a-workload)
- What was learned: [add a lesson](#add-a-lesson-or-a-pitfall), [read a new line of a log](#read-a-new-line-of-a-log-or-a-new-key-of-a-header)
- The program: [add a command](#add-a-command), [change a limit](#change-a-limit), [write in these documents](#write-in-these-documents)
- [Which tests to run](#which-tests-to-run), [take a change back](#take-a-change-back)

## Before any change

1. `scripts/overgear outdated` says what is old and gives the command for it. Do not do by hand what a command does.
2. `scripts/overgear status` says whether a job runs. A job, the launcher and the nights run from the main checkout: work in a worktree of your own on
   a branch of your own, and merge when nothing runs. A change of the source between two arms of a series compares two programs.
3. Tests, builds and searches use the CPU and the disk that a measurement needs: run none of them beside one.
4. The user decides what is theirs: a limit of [RULES.md](RULES.md), a deletion, a push, the hours of the card when they are at the PC.
5. A change is one commit with its test and its document, with a [Conventional Commit](https://www.conventionalcommits.org) subject:
   `fix(overgear): ...`. Nothing is kept for the way it was before: what is replaced goes, with its tests.

## How the program is built

- `scripts/overgear` runs `overgear/__main__.py`, which runs `overgear.cli.main`. Each module in `overgear.cli.MODULES` has a `register(subparsers)`
  that adds its commands with `overgear.cli.add_command`.
- The modules stand in seven layers. A module imports from its own layer and from those above it in [CODE-MAP.md](CODE-MAP.md), never from one below.
  What must call down imports inside the function that needs it. A test holds the code to it.
- What the program knows is data beside the code: the knobs, the findings, the families of code jobs, the clues, the recipes, the exams. A new fact
  goes in a table, and each table is checked when it is read.
- A small helper that two modules need (a time, a line of a log, a number out of a JSON file, a Markdown table) is in `overgear/common.py`, or in
  `overgear/fsio.py` when it reads or writes a file. Look there before you write one.
- Every file of a campaign is written whole or not at all (`overgear.fsio`), and every step can be cut: the machine may go off at any line. A new step
  says what it leaves when it is cut, and the same command goes on from there.
- A verdict is a function of files on the disk. Print and judge from the same record, so that a report can be made again with no card.
- What only one engine has is told by its table, not by an `if` with its name: `overgear/enginetable.py` for how it is built and started,
  `overgear/knobs/` and `overgear/findings/` for what may make it faster.

## Move the pin of an engine

By hand never: [the road of a bump](procedure/bump.md) is five commands. `scripts/overgear bump new <family>`, `bump run <pN> --model <id>`,
`bump show <pN>`, `bump adopt <pN>`, `bump commit <pN>`. They replay our patches, build, run the parity programs, measure old against new, move the
`PIN=` line and write the record.

- `llama-fm` never moves: its patches are written for its release.
- `strata-nemochonk` moves only after somebody read the new commit and wrote its row in `scripts/strata-nemochonk-patches/README.md`
  ([how](../../docs/agent-guide.md#4-strata-work-a-patch-or-a-new-pin)).
- After it: the lines that `BUMP.md` lists (documents, comments and data that name the old version). Tests: `test_docs`, `test_knobs`,
  `test_exam_catalog`, and the launcher's `test_engines`.

## Add a patch to an engine

A patch is a file `NNNN-what-it-does.patch` in `scripts/<family>-patches`, made by `git format-patch` on the pin with the patches before it.

**A change that must make it faster.** Let the program judge it:

1. Write the arguments of a code job in a JSON file ([overgear code](reference/code-jobs.md#overgear-code)): kind `patch` for a driver to write it;
   kind `port` with the diff in `change` when you have it already (one that applies needs no driver). Name a check that fails without the change
   (`took_effect`).
2. `scripts/overgear code new <args.json>`, then `scripts/overgear batch new --codes <cN>` with the speed series, and the `batch run` that it prints.
3. When the series says faster and the numerics passes: `scripts/overgear bump new <family> --carry <cN>`, `bump run <pN>`, `bump adopt <pN>`,
   `bump commit <pN>`. The patch file and its row in the table of patches are written for you.

**A correction that no series can judge** (a crash, a wrong answer, a start that did not work): by hand, as
[the agent guide](../../docs/agent-guide.md#4-strata-work-a-patch-or-a-new-pin) says for a patch, with no batch, series or job running. Its judge is
the test that failed before it, and for anything that touches numbers an independent reference ([AGENTS.md](../../AGENTS.md)). Then its row in the
README of the patches (for `llama`, in [multi-engine.md](../../docs/multi-engine.md#llamacpp-patches)), and the build script of the family.

A patch that a whole architecture needs is worth an exam (`overgear/exams/`, [the exams](../exams/README.md)). Tests: `test_exam_catalog`,
`test_build_scripts`, `test_docs`.

## Add an engine or a family

A **family** is what one build script builds from one checkout at one pin; an **engine** is one program of it.

1. The build script `scripts/build-<family>.sh`, which sources `scripts/build-place.sh` (two folders side by side, `--back`), takes
   `--tree DIR --out DIR [--tests]` and has one `PIN=` line; the directory `scripts/<family>-patches` with a `README.md`.
2. The launcher: the adapter in `firemine/engines/`, its place in `firemine/engines/__init__.py`, its section of the configuration
   (`firemine/config.py`), its row and memory in `firemine/matrix.py`. Then a section in [multi-engine.md](../../docs/multi-engine.md).
3. overgear: the `Family` and the `Engine` in `overgear/enginetable.py`. Its docstring says what is data there and which modules hold the rest, and
   its test says what is missing. `overgear mend` makes a lost part again with the scripts named there: `--again`, and `--python` of the family that
   `environment` names.
4. What it can have more, each when it is needed: how its log is read (`overgear/logs.py`), its scout table (`overgear/scout/<family>.json`), its
   knobs, its findings (without a table it has those of `overgear/findings/plain.json`), and how its answers are compared with a reference
   (`overgear/numerics.py`, or a command of its own as `overgear/ncnumerics.py`). An engine with no numerics cannot adopt a change that alters the
   answers.
5. An engine of a stranger's code: its pin is reviewed first, and a table of reviewed pins is in its README (`overgear.trees.REVIEWED_FAMILIES`).

Tests: `test_enginetable`, `test_mend`, `test_trees`, `test_variants`, `test_build_scripts`, `test_arms`, `test_logs`, `test_knobs`, `test_findings`; the
launcher's `test_engines` and `test_matrix`.

## Add a knob

A knob is one setting of an engine that is worth an arm in the phase `screen`.

1. Look for it first: `scripts/overgear knobs --engine <engine>`; `scripts/overgear flags <slug>` lists the switches that nothing uses.
2. Add an object to `overgear/knobs/llama.json`, `strata-q4.json`, `strata-inkling.json` or `strata-nemochonk.json`. The docstring of
   `overgear/knobs/__init__.py` explains every field. The ones that matter most: `exact` (`bitwise`, `rounding` or `changes`) with its `evidence`,
   `numerics` (`kl`, or why no gate is needed), `requires` (when it applies), and `values`, one arm each. Say in `history` what was measured, and in
   `source` where.
3. A value may not touch the model, the quantization or the context, and may not write a flag that a start option sets.
4. `scripts/overgear knobs --markdown > overgear/docs/KNOBS.md`. Never edit that file.

Tests: `test_knobs`, `test_screen`, `test_cookbook_advice`, `test_docs`. A value that was measured slower stays in the catalog: the recipe of the
architecture leaves it out by itself.

## Add a finding or a cure

A finding says that a part of a step is slow; its cures are what `improve` tries.

1. The table is `overgear/findings/<engine>.json` ([its format](reference/findings.md#a-findings-table)): an entry of `findings` has a `rule`, its
   thresholds, what it `says` and its `cures` in order. An engine built from the same source points to the other's table with `same_as`.
2. A cure that is a setting names a knob: add the knob first. A cure that is a patch names a family of code jobs.
3. A new `rule` is a function in the reader of the engine (`overgear/llamafindings.py`, `overgear/nemofindings.py`, `overgear/plainfindings.py`),
   listed in the `RULES` of its class. It reads the profile, the machine and the intake, and states only what a figure shows.
4. Try it with no card on a campaign that has a profile: `scripts/overgear findings <slug>`.

Tests: `test_findings`, `test_llamafindings`, `test_changes`, `test_improve`.

## Add a family of code jobs

A family turns a cost of a profile into a `patch` job: `overgear/families/<engine>.json` ([its format](reference/profile.md#a-families-table)).
`acts_on` names the part of the step and the least share that is worth a job, `checks` what proves the change. A check must fail on the unchanged
engine: build a base and try it before a driver spends hours on it. `scripts/overgear families <slug>` lists what would be made, with no card. Tests:
`test_families`, `test_code`, `test_batch`.

## Add a workload

1. The prompts are frozen: every series of the past was measured on them. **Never edit a file of `overgear/prompts/`**; add a new one, with its line
   in `overgear/prompts/SHA256SUMS` (`sha256sum <file>`, run in that folder).
2. Add the name to `overgear.workloads.WORKLOADS`: how its requests are made (`SERIES`, `LONG`, `ROTATION`, `PROBE` or `MESSAGES`), the tokens of an
   answer, the files, and for a rotation the prompt that warms it up. The requests of the brain are no files of this repository:
   `scripts/overgear workload freeze` makes them in the lab.
3. A workload is used only where a list names it: `overgear.workloads.CONFIRM_WORKLOADS`, `overgear.screen.DEFAULT_WORKLOADS`,
   `overgear.stats.PRIMARY_WORKLOADS` (the ones that decide), `overgear.adopt.OWNER_WORKLOADS`. The last two are the user's to change.
4. Its row in [the workloads](reference/workloads.md#workloads).

Tests: `test_workloads`, `test_arms`, `test_series`, `test_stats`, `test_docs`.

## Add a lesson or a pitfall

- **What a campaign measured** is a recipe, and a command writes it: `scripts/overgear cookbook learn <slug>`, and `cookbook single` for runs
  by hand. Never edit `overgear/recipes/*.json`.
- **A clue that is closed** leaves its lesson by itself (`scripts/overgear clues close <id>`, in `overgear/clues/lessons.json`).
- **A mistake that cost a measurement** is an entry of `pitfalls/`: a `##` heading in the words of the symptom, then **Symptom.**, **Date.** and
  **Guard.**, the function that prevents it now. Write the guard first: an entry without one asks a reader to remember. Then its line in
  [PITFALLS.md](PITFALLS.md).
- **How a speed was found** is a case of [LESSONS.md](LESSONS.md), with the source of each figure. That page is read whole and has a limit: a new case
  takes the place of an old one.
- **A thing done by hand in a campaign** that the next one will need is a feature: a knob, a finding, a clue or a command.

Tests: `test_docs`, `test_clues`, `test_cluefix`, `test_cookbook`.

## Read a new line of a log, or a new key of a header

The clues `engine-log-unknown` and `header-keys` ask for it.

- A line: `overgear/clues/log-patterns.json`, with `kind` `bad` or `benign`, `why`, and for a bad one the user's sentence in Italian.
- A key that changes nothing: `overgear/clues/known-keys.json`, with why. A key that changes the memory or the placement is read by
  `firemine/classify.py` instead.
- A counter that the engine prints: `overgear/clues/counters.json`, with the bound that is normal and why.
- A figure of a request: `overgear.logs.parse`, with a cut of the real log in `tests/overgear/fixtures/`.

Tests: `test_clues`, `test_counters`, `test_logs`; the launcher's `test_classify`.

## Add a command

1. A module `overgear/<name>.py` whose docstring says what it does and which files it writes. `register(subparsers)` calls `overgear.cli.add_command`
   with the function wrapped in `overgear.cli.guarded` and the errors that are a refusal: one line and exit code 1.
2. Its name in `overgear.cli.MODULES`, its row in [CODE-MAP.md](CODE-MAP.md).
3. Work of more than a minute, or on the card, is a job: `overgear.jobs.submit` starts the command `<name>-run`, and the command prints how to wait
   for it. A job on the card takes the lock and the reservation through `overgear.series.hold_gpu`, never by itself.
4. What the user reads of it: the words of the job for the page in `firemine/overgear_link.py` (`KINDS`), of its end in `overgear/jobs.py`, and the
   phase of its hours in `overgear/hours.py` (`JOB_PHASES`).
5. One that only the reviewer may give calls `overgear.campaign.refuse_under_executor` first.
6. Its documents: a heading `## overgear <name>` in the file of its subject in `reference/`, every key of a file that it writes, its line in the
   tables of [REFERENCE.md](REFERENCE.md), and, when it answers a sentence of the user, the same row in [the front
   page](README.md#what-the-user-says-and-what-to-run) and in `.claude/skills/overgear/SKILL.md`.

Tests: `test_<name>`, `test_cli`, `test_docs`, `test_link`, `test_hours`.

## Change a limit

The numbers of [RULES.md](RULES.md) are the user's: without their word, change none, and never to let one case pass.

1. For one series only: `--rule key=value`. Nothing of the program changes.
2. For good: the default in `overgear.rules.DEFAULTS`, with a comment that says the user's word, the day and the figures behind the number. A limit
   that is no rule of a series is a constant of its module (`overgear.gate`, `overgear.drivers.ATTEMPTS`).
3. The sentence of `rules/` that says it, and the other places that name the number: search the old one in `overgear/`, `docs/` and `tests/`.
4. A new key is documented in [RULES.json](reference/dossier.md#rulesjson-and-ruleslock).

A series that is frozen keeps the rules that it began with. Tests: `test_rules`, the module's own, `test_docs`.

## Write in these documents

- One subject, one place: `reference/` what a command or a file is, `procedure/` what to do in which order, `rules/` what is refused and why,
  `pitfalls/` what went wrong. Elsewhere a link.
- Write for a small model and for a person who opens one page: short sentences, one meaning a word, the command before its reason. How a thing came to
  be is in git: keep the rule, its reason and the number that decides.
- Lines of 150 characters; a table only when its rows are short, else a list. A file has a limit of 60 KB: past it, split it by subject and add the
  new file to its index.
- `overgear/docs/KNOBS.md` is generated. `overgear/prompts/` holds frozen copies of old documents: never correct them.
- Whoever moves or renames a heading searches its anchor in the whole repository. The program names some documents too (`overgear/clues.py`,
  `overgear/handoff.py`).

`test_docs` finds a link that leads nowhere, a command, a key or a module that no page explains or that two do, a name of the code that does not exist
any more, a file or a line that is too long, and a number that is not the code's.

## Which tests to run

From the root of the repository; no test needs the card, and none leaves the machine.

```bash
nice -n 15 python3 -m overgear.whichtests                      # finds the test modules that your change reaches, and runs them
nice -n 15 python3 -m overgear.whichtests --list               # only their names
nice -n 15 python3 -m unittest tests.overgear.test_docs        # the documents alone: 20 s
nice -n 15 python3 -m overgear.whichtests --all                # the whole suite of overgear; `--all launcher` is the launcher's
```

`tests/overgear/test_<x>.py` guards `overgear/<x>.py`: run that one after each edit, `whichtests` before the commit, and both suites before a merge.
`whichtests` follows the names in the source, so it does not see a call by a name made at run time. It says when only the whole suite is enough. The
tests that guard more than a module:

| Test | Guards | Run it after |
|---|---|---|
| `test_docs` | documents against code, in both directions | any change of a command, a key, a limit, a refusal or a document |
| `test_cli` | the command line, exit codes, what a press prints | a new command, a change of `cli.py` |
| `test_link` | what the launcher's page and overgear must agree on | a file or a job that the page shows |
| `test_days`, `test_third_day` | the user's days, from a name to the chat, with power-offs and a broken engine | a change of `upgrade`, `night`, `pause`, `jobs` |
| `test_engine_env` | every program of an engine runs with the launcher's variables | a new place that starts an engine |
| `test_build_scripts`, `test_build_place` | the build scripts, the two folders of an engine | a change under `scripts/build-*` |
| `test_exam_catalog` | the exams still match the patches | a patch that is added, changed or dropped |
| `test_strata_nemochonk` | all that overgear knows of that engine | its pin, patches, knobs or log |
| `test_selfcheck`, `test_codejudge`, `test_code` | the walls around a job on firemine itself, and what it may not touch (`overgear.codejudge.FROZEN_OWN`) | a new module that judges or guards |
| `test_ref_tool`, `test_judge` | the programs that score answers | a change of `ref_tool/` or `judge/` |

A test that goes red says that the change is wrong or that the rule changed. When the rule changed, change the test in the same commit and say why.
Never loosen a test or a limit to make something green. Make sure that a new test fails without the change.

## Take a change back

| What | Command |
|---|---|
| an engine that moved, a patch that was carried | `scripts/overgear bump undo <pN> --why "<why>"` |
| the engine alone, to the build of before, at once | `scripts/build-<family>.sh --back` ([two folders](../../docs/multi-engine.md#the-two-folders-of-an-engine)) |
| a correction of firemine from a clue | `scripts/overgear clues undo <id>` |
| what a night did | `scripts/overgear night --undo <nN> <step>` |
| the start of a model | `scripts/overgear adopt <slug> --again --arm <arm.json>` with the arm of before |
| the brain | `scripts/overgear brain set "<the one of before>"` |
| a change of the source, by hand | `git -c user.name=<name> -c user.email=<mail> revert --no-edit <sha>`, while no job runs: name an author when git has none: without one the revert stops half way |

A campaign's files are records: none is edited to change a verdict. What a wrong program measured is measured again.
