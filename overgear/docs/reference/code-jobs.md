# Code jobs

## overgear code

```
scripts/overgear code new <args.json>
scripts/overgear code build <id>
scripts/overgear code diff <id>
scripts/overgear code show <id>
```

A code job: a headless driver changes an engine's source, or firemine's own, in a worktree of its own, and overgear builds the result and judges it.
The ids are `c1`, `c2`, ... These four commands make a job and look at it; the batch runner starts the sessions and runs the checks
(`overgear.code.attempt`, `overgear.code.record_checks`, `overgear.code.next_driver`). A driver's session may run `build` and `diff` and nothing else.

**`new <args.json>`** makes the worktree and `TASK.md` and prints `code job <id> made: <directory>` and the state. The keys of the file are the
arguments of `overgear.code.new`:

- `kind`: `port` (carry an upstream change), `patch` or `fix`. `family`: `llama`, `llama-next`, `llama-fm`, `strata` or `strata-q4`. `goal`: what is
  asked, in words.
- `checks`: a list of [checks](#a-check), at least one with `took_effect`.
- `flavour`: `vulkan` or `hip`: required for the llama.cpp families, refused for the others.
- `patches`: the names of the family's patch files that make the base, in order; none by default. `files_hint`: paths likely to be involved. `label`:
  a name for the reader.
- `late`: the names of the checks that may wait for the speed series of the job.
- `change`: a patch as text: required for a `port`, refused for the others. An empty one is allowed only with `drivers: []`.
- `commits`: the upstream commits that a `port` carries. Required for a family whose code is a stranger's (`strata-nemochonk`): each needs a row in
  the table of reviewed pins of its README, and the `change` must be exactly their patch.
- `drivers`: the drivers of this job in order, in place of `config["overgear"]["drivers"]`. `[]`, an empty list is a job that no driver works on: a
  build or a check that fails ends it.

A `port` whose change applies without a rejected hunk is `driverless`: overgear builds it and asks no driver. Else the rejected hunks are in
`TASK.md`. An error in the file, a patch that does not apply, a set of checks of which none can fail
(`no check that can fail: name one with took_effect`) and a task of more than 100 000 bytes are refused, with nothing made. A job on firemine itself
is made from a clue: `scripts/overgear clues fix <id>`.

**`build <id>`** builds the job's tree as the variant `<id>`, tests included, with the family's build script and the flags of the pinned build, behind
the wall that hides the user's credentials ([what is hidden](#the-checks-of-firemines-own-source)). It prints `variant <id> built in <directory>`; on
failure the first line of the error and `the last 60 lines of <build.log>:`, exit 1. After `overgear.code.BUILD_TIMEOUT_S` (3600 s) a build is stopped
and has failed.

**`diff <id>`** prints the tree against its base as one patch, new files included. **`show <id>`** prints the state and its reason, the goal, the
tree, the drivers and the attempts. A job whose tree [`clean`](machine.md#overgear-clean) took says
`job <id> was cleaned on <date>: its tree is gone, and what it changed is in <job>/variant/change.patch`.

## Files of a code job

Everything is in `<lab root>/code/<id>/` (`overgear.code.job_dir`), where the session of a driver starts.

- `JOB.json`: the job's state (below).
- `TASK.md`: what the driver reads: the goal, the tree, the likely files, the build command, the checks and what each expects, what not to do, how to
  finish. A `port`'s first task has the rejected hunks. After a failed attempt it is the `fix` task, with the last 60 lines of what failed (at most
  8000 characters of each log). That of an `overgear-fix` job names the clue, the files of `evidence/`, the documents to read first and what it may
  not touch. A job with the check `kernel-bench` is told where to write the bench ([kernels](kernels.md#the-kernel-bench-of-a-code-job)).
- `CHANGE.patch` and `CONFLICTS.md`: of a `port`: the change as it was given, and each hunk that git rejected.
- `checks/<name>/`: what a check runs, for the session to read: `script.sh` and the files that its `sources` name. `evidence/<name>`: what is known of
  the clue, of a job on firemine itself.
- `KERNELS.txt`: the kernels that the session named on the `Kernels:` line of its `OVERGEAR_DONE.md` (`{kernels}` of a check).
- `OVERGEAR_DONE.md`: what the driver changed and why, if it wrote it; it is moved into the attempt's directory.
- `tree/`: a git worktree of the family's checkout at its pin, with the base patches in one commit `overgear base` and upstream's agent rules hidden
  (`overgear.trees`); for a job on firemine itself, a worktree of this repository.
- `attempts/<n>/`: `driver.log` (the session's output), `diff.patch` (the tree against its base, byte for byte), `build.log`, `OVERGEAR_DONE.md` and
  `result.json` (below).
- `review/`, `review.log`, `show.log`, `review-ran/`: what fresh sessions read and said of the change, the tests that they wrote and what those printed
  ([overgear review](clues.md#overgear-review)).
- `variant/`: the build of the tree: `VARIANT.json`, `build.log`, `build/`, and its own [`ref_tool`](ref-tool.md#ref_tool) where the change needed
  one. [`clean`](machine.md#overgear-clean) takes `tree/` and `build/` when nobody uses them any more, and leaves `change.patch`.

### An attempt

An attempt is one fresh session of a driver on `TASK.md`. After it overgear, not the driver, looks at the outcome, in this order:

1. **Nothing outside the tree changed**: the firemine repository, the family's checkout and, for a pin bump, the scout's mirror. Else the job is
   `escaped`: it ends, and its variant can never be measured.
2. **The diff is there and new.** An empty one, or for a `port` the one that `new` left, fails with `no change`. One that an earlier attempt had ends
   the job with `no change since attempt <n>`, because it gets the same verdict; a session that was cut at its limit of turns only fails, and the next
   one goes on.
3. **`CHECK-BROKEN: <why>`** in the `OVERGEAR_DONE.md` of a `fix` session, or of any session on firemine itself, refuses the job.
4. **What judges the change is as it was.** A job on firemine itself touches none of the files that [no such change may](../rules/code-jobs.md)
   (`the change touches files that no job may: <names>`; they are put back). No line of a test, a parity program, a reference CPU backend or a test's
   CMake line is removed or changed, and no added line turns one off (`the change edits a test`). What a `port`'s own commit does to them is the
   commit's.
5. **The tree builds.** Then the runner runs the checks.

A session that is not over after `overgear.code.SESSION_TIMEOUT_S` (7200 s) is stopped with all that it started: `timed out after N s`. A failed
attempt makes the next one a `fix` attempt (120 turns), on the tree as it was left. A driver makes `overgear.drivers.ATTEMPTS` attempts (3); then the
next driver of the order takes over, and a job with none left is `failed`. `claude` is asked only while the batch's budget
(`config["overgear"]["claude_attempts"]`) lasts.

**An attempt that does not count** is given back to its driver: one that `batch pause`, the end of the window or the end of its run's time stopped
(`paused`), and one of `local` whose session made the same call again and again (`repeats itself`, `overgear.repeats`; the next task quotes the call).
Any other interrupted attempt counts. An overgear that is killed leaves the job `attempting`; `overgear.code.recover` stops what is left of the
session and makes the job `ready` again.

**What the machine ended has judged nothing**: a check that hung with the card until its timeout, a build that the OOM killer stopped (`machine` of
`result.json`). The same diff is built and checked again, and a job that no driver has worked on is built once more by overgear itself
(`overgears_turn`, `MACHINE_RETRIES`) before it goes to its drivers.

**What a session may do** (`overgear.drivers.session`): read its job's directory, edit under its tree, write `OVERGEAR_DONE.md`, and run the job's
`build` and `diff`. By name it is denied this repository and `<lab root>/variants/` (they hold the answers of the exams), every `git` command, and the
tree's `.git` file.

### JOB.json

- `id`: `c<N>`. `kind`: `port`, `patch`, `fix` or `overgear-fix`. `family`: as above, or `firemine`. `flavour`, `label`, `goal`. `clue`: the clue that
  a change to firemine itself is made from, else `null`.
- `again_of`: the `failed` job that this one makes again for another brain (`overgear.code.again`), else `null`: the same question, checks and
  evidence on a tree of today, once (`a finding gets two brains, not three`), by a registered model that has not worked on it. `brain`: that model,
  for whoever makes the job's batch.
- `tree`: `family`, `pin` (the commit it is made at), `patches` (`name` and `sha256` each), `base_commit` (the commit `overgear base`), `dest` (the
  worktree), `source` (the repository it was added from) and `patch_dir`. The runner makes the base variant from them; a patch file that is gone or
  changed refuses the job.
- `checks`: the validated [checks](#a-check). `late`: those that may wait for the speed series (`after_faster` of
  [a scout table](scout.md#a-scout-table)); never a `took_effect` one. `owed`: those of `late` that were not run when the job passed. A job that owes
  one is not proved (`overgear.code.proved`), and its change goes nowhere.
- `files_hint`. `commits`: what a `port` carries. `carries`: the `passed` job whose change a `port` has (`bump new --carry`), else `null`: the change
  must be that job's, line by line.
- `drivers`: the order that applied, written at the first attempt; `[]` (a bump's final job) is a job that no driver works on. `drivers_used`: the
  attempts of each. `driverless`: true for a `port` whose change applied cleanly.
- `exact`: true for a job that promises that no computed number moves: its numerics pass only bit for bit.
- `applied_diff_sha256`: for a `port`, the digest of the tree's diff as `new` left it, else `null`. An attempt that leaves it fails with `no change`,
  unless the machine ended the build or the checks of that very diff.
- `state`: `new` (made, its checks not yet tried on the base), `ready` (a driver may make an attempt), `attempting`, `built` (its checks are to run),
  `passed`, `failed` (no driver or no tree is left, or a check that it owed failed), `refused` (no check can fail on the base, or one cannot pass
  there, or the base cannot be built, or no start to be measured runs what the change touches) or `escaped`. `why`: the reason of the last three, else
  `null`.
- `attempts`: for each: `n`, `driver`, `model`, `outcome` (`running`, `built`, `passed`, `failed`, `escaped`, `interrupted`, `paused`,
  `repeats itself`) and `why`.
- `base_variant`: the id of the build of the unchanged base, shared by the jobs of the same pin and patches (`overgear.code.base_variant_id`).
  `variant`: the id of the build of the tree as it is, `null` from the start of the next attempt.

### An attempt's result.json

- `n`, `driver`, `model`, `kind` (of its task: the job's kind, or `fix` after a failure).
- `started`, `finished`, `seconds`; `exit`: the session's exit code, `null` when it was stopped or could not start.
- `outcome`: as in `JOB.json`, or `refused`. `why`: the first line of the failure: `no change`, `the change edits a test`, `timed out after 7200 s`,
  `cannot start the session: ...`, the build's error, `checks failed: <names>`; for `escaped`, what changed and where.
- `log`: the session's log. `build_log`. `tail`: what the next task is told of the failure.
- `checks`: the result of each check: `name`, `passed`, `exit`, `seconds`, `log`, `why`.
- `before`: what was not committed before the session, for `firemine`, `<family> checkout` and `<family> mirror`: `files` and `digest`.
- `processes`: `session` and `build`: `pgid` and `start_ticks` while the group runs, and for the session its `scope` or `token`, by which `recover`
  stops what is left. `recovered`: what it found: `stopped`, `gone` or `not ours`.
- `max_turns_reached`: the session was cut at its limit of turns. `done`: the path of its `OVERGEAR_DONE.md`. `diff_sha256`: the digest of the diff,
  once it was judged.
- `machine`: the failure was the machine's and not the diff's: a timeout or a kill of the build or of every failed check
  (`overgear.code.machine_signal`). `judge_touched`: the files that judge the change and that the diff touches: `file`, `added`, `removed`.

### A check

An entry of `checks` (`overgear.checks.validate` fills the defaults in and refuses a key that it does not know). Only `name` and `argv` are required.

- `name`: a file name, unique in the job. `argv`: the command, a list of strings. `gpu` (false): it needs the GPU, so it runs in a GPU turn.
  `timeout_s` (1800). `env`: variables set over those with which the launcher starts the engine of that build.
- `took_effect` (false): the check fails on the unchanged base and passes on a good change. Any other check passes on both. The runner tries every
  check on the base before a driver works, and refuses the job when one does not do so: `no check that can fail: ...`, or
  `no check can pass: check parity fails on the unchanged base (...), so no variant can pass it`.
- `expect` (`{"exit": 0}`): `exit`, `stdout_matches` (a regular expression) and `count` (`pattern` with `min` and/or `max`). All must hold.
- `sources`: the files of the repository that the check runs, copied to `checks/<name>/` for the session to read.

Three keys, only with `took_effect`, tell a failure that proves something from one that does not:

- `base_exit`: the exit code that the check gives on the base. Another one refuses the job (`check launches-fall exited 2 on the base, expected 3`): a
  tool that does not build must not count as the proof.
- `base_stdout_matches`: what the output on the base must match: the numbers that it compares. Else the check stopped at a guard of its own before it
  measured (`check <name> did not measure on the base`).
- `base_value`: a regular expression with one group: the number that the check measures on the base. Every later run gets it in `OVERGEAR_BASE_VALUE`,
  so the engine of the base is not run again for each attempt.

In `argv` and `env` these are filled in before the command starts:

- `{tree}`, `{build}`, `{bin}`: the variant's worktree, its build directory, and the directory of its engine. `{base_tree}` and `{base_bin}`: those of
  the base variant; on the base itself `{base_bin}` is `{bin}`, so a check that compares the two fails there.
- `{diff}`: a file with the variant's change. `{kernels}`: a file with the lines of `KERNELS.txt`. `{out}`: a fresh empty directory of the run.
  `{repo}`: this repository.
- `{model:<id>}`: the path of a registered model. `{vulkan_device}`: Mesa's selector of the launcher's card (`pci-0000_03_00_0!`), which a check of a
  Vulkan variant has already.

**`reaches-build`** (`python3 -m overgear.reach {build} {bin} {base_bin}`, `took_effect`, `base_exit` 3) proves that the change reached the compiled
code. It compares the object files of the two builds by their code and constants, those of the GPU included, and the generated shaders by their bytes,
and leaves out test programs, the shader generator and the web page of llama.cpp's server. Exit 0: something differs, and its log names it. 3: nothing
does (a commit of a CUDA file, or of code that a `#if` leaves out): no GPU time is spent on it. 2: the builds cannot be compared. A bump's final job
with no patch has the older check `differs` in its place (`overgear.bumpfinal.NO_CHANGE_CHECK`), which proves only that the build changed: not that
the commit's hunks run (that a driver changed something is told by `applied_diff_sha256`).

### The checks of firemine's own source

A job of the family `firemine` (`overgear.trees.OWN`) changes this repository, in a detached worktree of it at a commit
(`overgear.trees.make_own_tree`). Its kind is `overgear-fix` (`overgear.drivers.OWN_KIND`), or `port` when a change that passed is carried to another
commit. Its variant is "built" by `selfcheck compile`, and no arm runs it.

`python3 -m overgear.selfcheck <command>` judges such a tree: this repository's copy, never the tree's own. Exit code: 0 passed, 1 failed, 2 it could
not run and says nothing of the change, 4 what the unchanged base gives in a check that a change must turn. It writes only in `--out`: the output of
each test module in `<module>.log`, and `work/`, the one place where the tree's code may write.

- `compile --tree T --commit C --out O`: every changed `.py` compiles, every changed `.json` parses, and nothing is newly red in the test modules of
  the change (`overgear.selfcheck.modules_of`).
- `new-test --tree T --base B --diff F --out O`: the change brings a test that is red on the base and green in the tree. Else
  `passes without the change`, or exit 4 and `no test in the change`.
- `found-tests --tree T --base B --tests F --names N --out O`: the tests N of the module F, which showed what was wrong in the change before
  ([review](clues.md#overgear-review)), fail no more. One that ends in an error is named and fails nothing: it asks for a name of that change.
- `suites --tree T --base B --diff F --out O`: nothing is newly red in `tests/launcher` and `tests/overgear`, 8 modules at a time
  (`overgear.selfcheck.MODULES_AT_ONCE`) or one for each 2 GiB of free RAM. A module that failed runs once more alone, and is `flaky` when it then
  passes, unless the change touches it. The old tests that the change touches run once more as they were: `red with the tests as they were: <names>`.
  On the base alone, `none of the <n> test modules of <B> runs a test` (exit 2) is of the machine: no change can be judged there.
- `replay --tree T --out O --clue ID --register F`: the replay of a clue by the tree's own `scripts/overgear`.
- `brain-start --tree T --base B --out O`: the launcher starts the brain with the same words from both trees: command line, environment, run
  configuration and memory guard. A difference fails and is printed.

**A red test counts by its name** (`overgear.selfcheck.red_tests`). Newly red is what is red in T and not in the base; a module that does not import,
runs no test or does not end is red by its own name. What fails in the base runs there twice, and only what is red both times excuses the change. A
test that is red in both is printed: `red on the base too, for a person to look at: <names>`. A module is stopped after
`overgear.selfcheck.MODULE_TIMEOUT_S` (900 s); one that the machine ended is no verdict.

`replay` and `brain-start` read the user's configuration through a copy (`overgear.selfcheck.real_config`): their file and their `FIREMINE_*`
variables, without any key.

**What is hidden, and from what.** The tree's code runs in a sandbox (`overgear.selfcheck.sandbox`, made by `bwrap`, the package `bubblewrap`): it
reads the machine, writes in `O/work` alone, and has no card, no network but a loopback of its own, no process of the host to see, a `/tmp` of its own
and nothing under `/run`. It finds none of the user's credentials, because what a failed test prints goes into the next task:

- hidden files: `~/.ssh`, `~/.gnupg`, `~/.claude` with `~/.claude.json`, `~/.config/gh`, the launcher's configuration, the files that `api_key_file`
  and `FIREMINE_API_KEY_FILE` name, `claude-terminal.json` and `ssh` in the launcher's state, the logins of other programs
  (`overgear.selfcheck.LOGINS`: browsers, editors, assistants, the keyring; add there what a new program brings), and any copy `<name>.*` beside one;
- hidden variables: `PYTHONPATH`, `PYTHONSAFEPATH`, `TMPDIR`, `OVERGEAR_*`, `FIREMINE_*`, `ANTHROPIC_*` and those of
  `overgear.selfcheck.KEY_VARIABLES`.

Each folder that holds one is made again in memory with its other entries, so what a build writes directly in such a folder (`~`, `~/.config`) is gone
with it. `bwrap` takes some 2900 entries: the key's file does not belong among thousands of others.

**The builds of the engines** run what a session edited too: every build has the same files hidden, `KEY_VARIABLES` and the sockets of the user's
session (`overgear.selfcheck.without_keys`, put before every build by `overgear.code.bounded_run`). Without `bwrap` nothing is built and no tree is
run: `bwrap is not installed, and the code of a session is not run without it; install bubblewrap`; a batch is `stopped` with it, and its jobs stay as
they were.
