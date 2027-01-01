# Pitfalls: engines, builds and code jobs

## `exec` with no driver model started Claude Code on an arbitrary model

- **Symptom.** With no `--model`, and no engine ready after a series, `firemine claude` takes the first registered model: an arbitrary one, which may
  be the campaign's own.
- **Date.** 2026-12-06
- **Guard.** `overgear.handoff.driver_model` takes `--model`, else the model that is ready, and refuses when there is none
  (`no model is ready at the launcher: pass --model <id>`). Every GPU command refuses the campaign's own model as its driver
  (`overgear.handoff.refuse_own_driver`: `the model that drives you (<id>) is this campaign's own model: the GPU reservation would stop it`).

## The executor's allow-list restricted nothing

- **Symptom.** `--allowedTools` only pre-approves. The user's setting added `--dangerously-skip-permissions`, and without it Claude Code's default
  mode, `auto`, still ran `ls /tmp`.
- **Date.** 2026-12-06
- **Guard.** `exec` starts Claude Code with `--no-skip-permissions` and `--permission-mode=dontAsk`, which refuses what the list does not name
  (`overgear.handoff.EXECUTOR_MODE`). A claim about permissions is tried with a real run: a test sees only the command line.

## The pinned checkouts are shallow, hold the patches uncommitted, and a build names its own directory

- **Symptom.** A checkout of an engine has one commit, the pin, and firemine's patches lie in it uncommitted: `git worktree add` gives the engine
  without them. A build carries its own directory as an absolute path: a copy of it loads the libraries of the place where it was built.
- **Date.** 2026-12-09
- **Guard.** `overgear.trees.make_tree` applies the patches and commits them as one commit. Never move, copy or rename the directory of a variant:
  build it again (`overgear.variants.load` refuses what changed). Never fetch into a checkout: the history after a pin is in the scout's mirrors,
  `<lab>/upstream/<family>.git` (`overgear.scout.mirror`). An engine of the launcher is built in one of [two
  folders](../../../docs/multi-engine.md#the-two-folders-of-an-engine): start its programs through the name, never by the path of a folder, which may
  be the engine of before.

## A pin edited by hand while a batch runs stops the batch's jobs

- **Symptom.** The trees of the lab are worktrees of the engine's checkout. After a hand edit of `PIN=`, the next tree of the batch is refused
  (`checkout <path> is not at the pin <pin> of <script> (<head>): run the build script to fetch it`). The script that the message advises leads the
  launcher's engine and the checkout to another commit in the middle of the jobs, so it must not run while a batch does, whatever the message says.
- **Date.** 2026-12-17
- **Guard.** A pin moves only with `scripts/overgear bump adopt` (`overgear.bumpadopt.adopt`), which refuses while a batch, a series or a job runs.
  The build scripts never delete the `.git` of either folder, so a tree outlives the pin it was made at; one that is gone is said
  (`tree <path> is gone`: `overgear.trees.check_tree`), and `overgear.code.attempt` ends the job. Nothing stops a hand edit: never make one
  ([RULES.md](../RULES.md)). What an adoption leaves at the old commit: [Moving an engine's pin](../procedure/bump.md), check 7.

## `llama-server` alone does not identify a llama.cpp build

- **Symptom.** `llama-server` loads its kernels from libraries beside it: two builds that differ only there had the same hash of the executable.
- **Date.** 2026-12-09
- **Guard.** `overgear.variants.identity` hashes every file of its directory, and `arm.json` `binary_sha256` is that. An arm from before 2026-12-09
  has the hash of the executable alone.

## The escape check cannot tell a driver from the user editing the firemine repository during a batch

- **Symptom.** A job whose session ends with the repository, the engine's checkout or the scout's mirror changed is `escaped`, whoever changed it: an
  edit of a document, a commit, a build script, a `scout` of the same engine. For a port job of a bump the price is the whole bump.
- **Date.** 2026-12-09
- **Guard.** Partial: `overgear.code.attempt` errs on the safe side. Run a batch when nobody edits, commits or builds. The files are in `why` of the
  job's `result.json`; when they are not the driver's, make the job again.

## Parallel test suites collide on fake-engine ports

- **Symptom.** Two runs of overgear's tests at once failed at random: `Address already in use`, or a request that reached the other run's fake engine.
  Once an arm of a real series took a fake engine for its own.
- **Date.** 2026-12-09, found again 2026-12-17.
- **Guard.** Every run takes a block of ports of its own (`tests/overgear/ports.py`, `tests/launcher/ports.py`), and waits up to 15 minutes for one
  (`NoBlock`); an arm counts a listener as its engine's only when a process of its group holds the port (`firemine.supervisor.foreign_listener`). Run
  no suite while a job of overgear runs all the same: it disturbs the measurement. A run that is killed leaves its fake engines: stop them by their
  pids.

## The `claude` driver inherited the user's session and worked on the local engine

- **Symptom.** A batch that is started from `firemine claude` inherits the launcher's address and the brain's name, which would have sent the `claude`
  driver to the local engine. Found in a review.
- **Date.** 2026-12-09
- **Guard.** `overgear.drivers.session` removes every `ANTHROPIC_*` variable and the markers of the session, and `overgear.batch.run` removes them
  from its own process first.

## A driver that could read the repository could read the answer of an exam

- **Symptom.** An exam's answer is a patch of this repository. A session with a bare `Read`, `Grep` or `Glob` could find it here, in the lab, in the
  pinned checkouts, in older working copies and in the user's transcripts, and with `git log --all` in the store that the worktrees share. A first
  fix used `Write(...)` rules, which Claude Code ignores, and took the search away altogether: only a real run showed it.
- **Date.** 2026-12-09
- **Guard.** `overgear.drivers.session` confines the three tools to the job's directory and denies `git`; `overgear.exams.goal` gives the mail header
  of the answer, never its diff ([What a session may do](../rules/code-jobs.md#what-a-session-may-do)). Partial: `code build` runs the tree's own
  build, which a driver's edits change.

## A check that no variant can pass burned three attempts, and a ktrace build that needed `ROCM_PATH`

- **Symptom.** A brain made three attempts at a job whose two checks failed whatever it did. One ran tests that the build does not have and one
  (`gr_parity`) that fails on the unchanged base too. The other built a tool that needed `ROCM_PATH`, which a batch started by systemd has not; it
  stopped at its own guard on the base, so it "failed as it must". Later its marker named no kernel of the engine, and it counted nothing.
- **Date.** 2026-12-14
- **Guard.** `overgear.batch._Run.precheck` runs every check on the unchanged base before the brain works, and `overgear.batch._Run.base_problem`
  refuses the job. A check names the exit code that it gives there (`base_exit`) and the numbers that it must print (`base_stdout_matches`). Run a
  check that you write on the base before you ship it. On `strata-q4` a token is marked by `doorbell_publish_res_kernel` (`KTRACE_MARK`), because the
  kernels of its graphs have no name in the tracer, and what is counted is kernels for each layer of a round: a job must be at least 2 % below the
  base.

## The one job of a night that passed had been checked on other kernels

- **Symptom.** A job changed the router and passed `parity`, whose 31 tests do not read the router. Three jobs had edited the source of the program
  that judged them. A build that a stopped session had started went on. Three attempts left one diff, and four sessions made no edit in 282 tool
  calls.
- **Date.** 2026-12-19
- **Guard.** The [rules of code jobs](../rules/code-jobs.md) come from here: tests that cover the change (`engines/strata/bench/ctest_cover.py`), no
  edit of a judge (`overgear.codejudge._judge_edits`), a scope for each session, an end for a repeated diff, `CHECK-BROKEN: <why>`. Open:
  `ctest_cover.py` chooses by names and by the files that a parity program is built from, not by what is linked, so a change that only switches a path
  on is covered as far as the session names its kernels, and a new parity program may only name the kernel it is said to cover.

## Seven exams of seven passed, and both tables of the next models did not

- **Symptom.** Six published models were made exams before the program that writes engines had seen them. The three that it could not write waited, as
  they should; the two that need a table alone failed, and the look sent the sixth to the brain for a step that no part reaches. Each time the program
  had a rule that was true of the models it had been corrected on, and of no other.
- **Date.** 2026-12-29
- **Guard.** All of them are exams now (`overgear.archexam`), and a table passes only when it fits the real names and shapes too
  (`overgear.archtable.misfits`). Exams that were corrected for prove that nothing broke, not that the next model works: add some before the program
  sees them ([how](../procedure/written-engines.md#when-the-brain-changes)).

## The brain was asked twelve times for a part that it had written right the first time

- **Symptom.** The brain's first answer for a missing part was right to the last digit, and the numbers parted in another layer, for a cause outside
  the part. The program blamed the part and asked eleven times more. In another exam it had been shown the wrong lines, and the search bent the table
  until more numbers agreed by chance.
- **Date.** 2026-12-29
- **Guard.** `overgear.archbrain.block` judges the ordinary block before the first question, so that the judge's lines are in it and a refused table
  asks nobody. When a brain fails an exam, put its answers through the judge by hand, layer by layer, before you call it too weak.

## The first real model stopped a right engine three times, and the fault that a reader sees was in no number

- **Symptom.** Every made-up model had passed. With the first real one the tokenizer cut spaces in another way, the limit on a long text was tighter
  than the rounding of the angles, and there were no expected numbers to compare with. Then the engine wrote `<|END_OF_TURN_TOKEN|>` at the end of
  each right answer.
- **Date.** 2026-12-29
- **Guard.** The limit has the room that the rounding of the angles needs (`turned` of `overgear/judge/reference.py`), `overgear.answers.mark_of`
  looks at the end of each answer and `overgear.clues.answer_mark` makes a clue. When a limit refuses an engine, give the maker's program the engine's
  own input first: equal numbers then mean that the limit is wrong.

## An expression in a constant made a shader that crashed the driver

- **Symptom.** `const bool X = A && HSK % 32 == 0 && HSK <= 256;` with specialization constants compiled without a word and crashed the driver:
  glslang turns the second `&&` after a remainder into a branch, which is no valid SPIR-V outside a function.
- **Date.** 2026-12-30
- **Guard.** The check `shaders-valid` (`overgear.shadervalid`) runs `spirv-val` on all the shaders of a build. The remainder gets a constant of its
  own (`const uint REST = HSK % 32;`).
