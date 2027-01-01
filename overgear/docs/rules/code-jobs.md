# Code jobs

A code job is a change to an engine's source, or to firemine's own, that a driver writes in a worktree and overgear builds and judges
([Code jobs and exams](../procedure/code-jobs.md)). A driver is untrusted: every rule below is a check that overgear makes, not a request made to the
model.

## What a session may do

- **A session edits and writes only inside its job's tree, and may write one file beside it**, `OVERGEAR_DONE.md`. It starts in the job's directory,
  with `--permission-mode=dontAsk`: every tool call that `--allowedTools` does not name is refused. There is no `Write` rule: Claude Code applies an
  `Edit` rule to every tool that edits a file, and ignores a `Write` rule. A tree or an id with a character that would change a permission rule is
  refused.
  - Enforced by: `overgear.drivers.session`
- **`Read` is confined to the job's directory, and the repository, the lab's variants and `git` are denied by name.** `Read(//<job>/**)`,
  `Grep(//<job>/**)` and `Glob(//<job>/**)`; there is no bare `Read`, `Glob` or `Grep`, which would reach the places where an exam's answer is.
  `--disallowedTools` denies `Read` of this repository and of `<lab>/variants/`, every `git` command (`Bash(git:*)`), and `Edit` of the tree's `.git`
  link.
  - Enforced by: `overgear.drivers.session`
- **A session runs two commands and no others**: `scripts/overgear code build <id>` and `scripts/overgear code diff <id>`, for its own job.
  - Enforced by: `overgear.drivers.session`
- **The code that a session edited finds none of the user's credentials.** Every build and every run of it stands behind a wall of `bwrap` that hides
  `~/.ssh`, `~/.gnupg`, `~/.claude`, `~/.config/gh`, the launcher's configuration and key, the variables that carry one and the sockets of the user's
  session. A tree of firemine's own source runs in a sandbox that also has no card, no network, no process of the host and one directory to write in.
  Without `bwrap` nothing is built or run ([The checks of firemine's own source](../reference/code-jobs.md#the-checks-of-firemines-own-source)).
  - Enforced by: `overgear.selfcheck.without_keys`, `overgear.selfcheck.sandbox`, `overgear.code.bounded_run`
- **A session talks to the endpoint of its driver and to no other.** Both drivers lose every `ANTHROPIC_*` variable. `local` is pointed at the
  launcher; `claude` keeps only what it needs to sign in (`CLAUDE_CODE_OAUTH_TOKEN`, `CLAUDE_CODE_USE_*`).
  - Enforced by: `overgear.drivers.session`
- **A session that changed anything outside its tree has escaped, and its change is never measured.** The state of the firemine repository, of the
  engine's checkout and, for a bump, of the scout's mirror is compared before and after. A difference ends the job as `escaped`, with no further
  attempt.
  - Enforced by: `overgear.code.attempt`, `overgear.code.recover`
- **Stopping a session stops everything it started.** It runs in a systemd scope of its own (`overgear-code-<id>-a<n>-<time>.scope`), or with a token
  in its environment (`OVERGEAR_SESSION`) where no user manager runs, and both are stopped on every way out (SIGTERM, then SIGKILL after
  `overgear.arms.KILL_GRACE_S`).
  - Enforced by: `overgear.code.containment`, `overgear.code._run_session`, `overgear.code.recover`
- **A session and a build are bounded, and leave no process.** A session ends after 7200 s (`overgear.code.SESSION_TIMEOUT_S`) and a build after 3600
  s (`overgear.code.BUILD_TIMEOUT_S`).
  - Enforced by: `overgear.code.attempt`, `overgear.code.bounded_run`
- **A session that repeats itself is stopped, and is no verdict on the work.** Every headless session of overgear is stopped at the fifth call in a
  row of one tool with one input (`overgear.repeats.LIMIT`). Looking at a job (`wait`, `show`, `status`, a log) has 30 (`overgear.repeats.JOB_LIMIT`).
  The attempt is given back and the next session is told what was repeated; after two on a job (`overgear.code.MAX_REPEATS`) the next brain has it.
  - Enforced by: `overgear.repeats.Watch`, `overgear.code.worn_out`, `overgear.batch._Run.first_brain`

## What a change may not touch

- **What judges a change is not edited by it.** The tests are built from the session's own tree, so the diff is read before any build. The attempt
  fails with `the change edits a test` when it removes or changes a line of code in a file that judges (`tests/`, a `*_parity*` or `*_test*` source of
  Strata, the CPU backend `ggml/src/ggml-cpu/`), deletes or renames one, changes an `add_test` or `set_tests_properties` line, or adds a line that
  turns a test off or cuts it short (`DISABLED`, a lone `return` or `exit`, a `#define` over an existing name). Lines may be added, and a comment may
  go. What the ported commit itself does is not the session's. The llama.cpp families also run the base's own operator test against the variant's
  libraries (`backend-ops-pinned-cases`). What stays open: a new parity program that only names the kernel it is said to cover.
  - Enforced by: `overgear/families/llama-vulkan.json`, `overgear.codejudge._judge_edits`, `overgear.code._judges_note`
- **Code of a pull request is built and run only from a commit whose static review is recorded, whoever makes the job.** The code of
  `strata-nemochonk` is a stranger's (Niko1221/Strata #10138). `scout make` refuses a commit with no dated row in
  `scripts/strata-nemochonk-patches/README.md`; a `port` job made by `code new` names the upstream commits that it carries (`commits`), each with its
  row, and its `change` is exactly their patch; `code build` reads the record again. A `patch` or `fix` job is code that a session writes itself, so
  no check sees where it comes from: never feed the fork's diff, or any text of a commit that has no row, to one.
  - Enforced by: `overgear.code.review_problem`, `overgear.code._check_commits`, `overgear.scout.require_review`, `overgear.trees.unreviewed`
- **A change to firemine itself leaves alone what found the defect, what judges the change and what every verdict stands on.** A session could
  otherwise close its clue where it is raised, pass its checks where they are run, or move a limit that every later campaign trusts. The diff may not
  touch, not even to add a line: what raises a clue (`overgear/clues.py`, `overgear/clues/`, `overgear/counters.py`); what runs and judges the job
  (`overgear/selfcheck.py`, `overgear/code.py`, `overgear/codejudge.py`, `overgear/checks.py`, `overgear/drivers.py`, `overgear/trees.py`,
  `overgear/variants.py`, `overgear/batch.py`, `overgear/jobs.py`, `overgear/repeats.py`, `overgear/review.py`, `overgear/cluefix.py`,
  `overgear/templates/`, `firemine/supervisor.py`); what these stand on (`overgear/common.py`, `overgear/fsio.py`, `overgear/enginetable.py`); the
  verdicts, what they are made from and the guards (`overgear/stats.py`, `overgear/rules.py`, `overgear/gate.py`, `overgear/confine.py`,
  `overgear/powerlog.py`, `overgear/series.py`, `overgear/seriesresult.py`, `overgear/arms.py`, `overgear/logs.py`, `overgear/answers.py`,
  `overgear/workloads.py`, `overgear/explore.py`, `overgear/exact.py`, `overgear/same.py`, `overgear/kl.py`, `overgear/numerics.py`,
  `overgear/deep.py`, `overgear/ref_tool/`, `overgear/ncnumerics.py`, `overgear/quality.py`, `overgear/adopt.py`, `overgear/prompts/`); the judge of a
  written engine and what asks it (`overgear/archjudge.py`, `overgear/judge/`, `overgear/archbrain.py`, `overgear/archfile.py`, `overgear/archs.py`,
  `overgear/archtable.py`, `overgear/archexam.py`, `overgear/archexams/`, `overgear/upgradearch.py`); the engines, the entry points and the records
  (`scripts/`, `overgear/recipes/`, `overgear/exams/`); the rules (`AGENTS.md`, `.claude/`). Nor what would take the place of one: a folder with a
  module's name, a new file at the root of the repository, an `AGENTS.md`, a `CLAUDE.md` or a dot file in any folder. The attempt fails before
  anything runs (`the change touches files that no job may: ...`), and overgear puts those files back. A file that git ignores is removed before the
  change is judged.
  - Enforced by: `overgear.codejudge.FROZEN_OWN`, `overgear.codejudge._put_back_frozen`
- **The tests of firemine gain lines and lose none.** Stricter than the rule on judges above, for `tests/` and every other `test_*.py`, and read from
  the syntax of the Python file, not from its words. No line is removed or changed, a comment neither; every statement stays in its block; nothing
  that was there gains a decorator or is bound again; a test that was there gains no `return`, `raise`, `yield`, `break` or `continue`; and a new skip
  stands only in a test that the change adds. A changed binary fixture is an edit. A correction that needs a test changed is a person's. The syntax
  does not show everything (a value set again before its assertion, a `load_tests`, a patch in a `setUp`). So the check `suites` runs each test module
  that the change touches once more as it was, on the changed source, and what is red there and not on the base fails the change. What it still cannot
  see (a line in a helper or a fixture of modules that the change does not touch, a source that does something else when a test runs it), the review
  of the diff has to see.
  - Enforced by: `overgear.codejudge._judge_edits`, `overgear.codejudge._python_edits`, `overgear.selfcheck.suites`

## What proves a change

- **A job has a check that can fail, and it fails on the unchanged base (the took-effect rule); every other check passes there.** `code new` refuses a
  job none of whose checks has `took_effect` (`no check that can fail: name one with took_effect`). Before a driver works, the runner runs every check
  on the base. A took-effect check must fail there, with its `base_exit` when it names one, and any other must pass, else the job is refused
  (`no check that can fail: ...`, `no check can pass: check parity fails on the unchanged base (...), so no variant can pass it`). One that does not
  finish stops the batch: a card that hung says nothing about the jobs. Each check runs once per build of the base (`PRECHECK.json`). `exams verify`
  proves an exam the same way, and requires that some check fails for each of its `wrong` patches.
  - Enforced by: `overgear.checks.require_took_effect`, `overgear.batch._Run.precheck`, `overgear.batch._Run.base_problem`,
    `overgear.batch._Run.on_base`, `overgear.exams.verify`
- **A job passes only when every check passes on the built attempt.** The diff must not be empty (for a `port`, not only what `new` had applied), and
  the tree must build. A check that the job names in `late` runs after a series that says faster; a change that still owes one is not carried, landed
  or adopted. After a failure the next attempt is a `fix` task with the last 60 lines of what failed, on the same tree.
  - Enforced by: `overgear.code.attempt`, `overgear.code.record_checks`, `overgear.code.record_owed`, `overgear.code.proved`
- **An attempt that repeats an earlier diff ends the job, and a check that does not measure on the base refuses it.** The same diff gets the verdict
  that it had (`no change since attempt <n>`), unless the machine ended that attempt; a session that was cut at its limit of turns fails alone. A
  check may name the numbers that its run on the base must print (`base_stdout_matches`), so that one that stopped at its own guard is not taken for a
  failure that proves a change. A `fix` session, and any session of an `overgear-fix` job, may end the job as `refused` with `CHECK-BROKEN: <why>` in
  its `OVERGEAR_DONE.md`.
  - Enforced by: `overgear.code._judge`, `overgear.checks.measure_problem`, `overgear.batch._Run.base_problem`
- **A parity check tests what the change touches.** It runs the parity programs whose sources include a changed file, or that mention a name that a
  changed device-code file defines, or a kernel that the session named on the `Kernels:` line of its `OVERGEAR_DONE.md`. It fails when a changed
  kernel has no test that ran and passed. A change that only switches a path on is covered as far as the session names its kernels.
  - Enforced by: `engines/strata/bench/ctest_cover.py`, `overgear.code.declared_kernels`
- **A check leaves nothing behind.** It runs in a fresh directory, with no stdin, in a process group of its own that is stopped on every way out. A
  placeholder that cannot be filled (no AMD GPU for `{vulkan_device}`) is an error before anything runs, and an unknown key is refused.
  - Enforced by: `overgear.checks.run`, `overgear.checks.validate`
- **A kernel's bench judges the results, and the time only of a job that asks for a faster kernel; a kernel alone is no speed of the engine, which
  only a series says.** `kernel-bench` fails at a shape with `other results` (the new kernel is over twice as far from the double-precision reference
  as the old one, and over the program's tolerance, which counts for 1 % at most) and at one that is `a wrong bench` (the old kernel is 10 % of the
  largest value or more from it: the copy or the reference is not the engine's computation). A job whose cure asks for a faster kernel fails also when
  no shape takes 3 % less time.
  - Enforced by: `overgear.kernel.judge`, `overgear.kernel.check_main`, `overgear.kernel.NOTE`
- **A change of a Vulkan matrix product goes to a series only when the products alone are faster.** `shader-bench` times both builds at the shapes of
  the profile, in the order base, change, change, base: the products of a decode step must take at least 3 % less time, and the gain must be more than
  two runs of one build differ. It costs minutes, where a series costs most of an hour.
  - Enforced by: `overgear.shaderbench.judge`, `overgear.shaderbench.MIN_GAIN_PERCENT`
- **A rounding must pay for itself.** A product that the change computes less exactly than the base (more than twice the error, and over 1e-6) must
  save 1 % of the step's products by itself, or the check fails: the numerics gate counts all the roundings together.
  - Enforced by: `overgear.shaderbench.judge`, `overgear.shaderbench.ROUNDING_PAYS_PERCENT`
- **A change of the attention goes to a series only when the attention alone is faster, and no other model's is slower.** `attention-bench` times it
  at the model's shapes and at those of other models: at least 5 % less time for the model's step, no shape with 6 % more in both runs, and none more
  than 1.25 times as far from the exact result. A rule that made one model's attention twice as fast made another's up to 2.9 times slower, with every
  test green.
  - Enforced by: `overgear.attentionbench.judge`, `overgear.attentionbench.OTHERS`
- **A llama.cpp variant has the gate, and it measures the variant's code.** Its `ref_tool` runs with `LD_LIBRARY_PATH` set to the variant's own
  libraries. A variant that changes a public header (`include/llama.h`, `ggml/include/*.h`) is scored by a `ref_tool` compiled from its own tree; when
  that does not compile, `numerics` refuses it, and the change is "unchecked numerically", as a strata-inkling change is. The CPU reference is the
  pinned build's for every arm.
  - Enforced by: `overgear.numerics.variant_tool`, `overgear.numerics._plan_entry`, `overgear.numerics.write_plan`, `overgear.batch._Run.run_numerics`
- **An exam hides its answer and runs only when it was proved.** The driver's goal is the mail header of the answer, never its diff. An exam that is
  not verified, or whose file or variants changed since, is refused.
  - Enforced by: `overgear.exams.goal`, `overgear.exams.start`

## Drivers and the brain

- **Three attempts per driver, then the next driver, then the job has failed.** A driver makes 3 attempts (`overgear.drivers.ATTEMPTS`); an
  interrupted one counts, a paused one does not, nor one that the end of the run cut. A failed job may be made again, once, for another brain. The
  first attempt has the turn limit of the job's kind (60 turns for `port`, 120 turns for `patch`, `fix` and `overgear-fix`), every later one that of
  `fix`.
  - Enforced by: `overgear.code.next_driver`, `overgear.code.attempt`, `overgear.code.again`, `overgear.drivers.order`
- **Claude makes a limited number of attempts in a batch**: `config["overgear"]["claude_attempts"]` (default 2), interrupted ones included. An exam
  run has one attempt for each exam with `--driver claude`, in one pool, and none with `--driver local`.
  - Enforced by: `overgear.code.next_driver`, `overgear.batch._Run.brain_turn`, `overgear.drivers.claude_attempts`
- **The brain is a registered model that the configuration names** (`no brain: set claude_code.model`), or the one of `local_models` for the job's
  kind. One that does not start, or that repeated itself twice on a job, gives its turn to the next one that drove a tool when it was checked; never
  in a batch that names its `brain`. With no such model, or when the launcher refuses for another reason, the batch stops with its words.
  - Enforced by: `overgear.drivers.brain`, `overgear.batch._Run.load_brain`, `overgear.brain.passed`
- **A model becomes the brain only after it drove a tool, and takes a kind of code job from another model only after it passed the kind's exams**:
  every one of them that has a grade, and at least one. A model that fails, and a check that could not be made, change nothing. The exam files that
  had to be verified again are committed.
  - Enforced by: `overgear.brain.works_check`, `overgear.brain.run`, `overgear.exams.passed_kinds`

## The batch

- **The runner measures; no model drives it, and one batch runs at a time** (`<lab>/batches/RUN.lock`). It removes every `ANTHROPIC_*` variable from
  its own environment first.
  - Enforced by: `overgear.batch.run`
- **Nothing is checked or measured while the brain is loaded.** A GPU turn holds the reservation and the lock once. Before each check, series and
  numerics the runner asks which model the launcher serves: any means that someone started it again, and the batch is `stopped`
  (`the brain is loaded during a GPU turn`). A reservation that the launcher dropped stops it too, and `batch resume` goes on.
  - Enforced by: `overgear.batch._Run.guard_brain`, `overgear.launcher.ready_model`, `overgear.series.hold_gpu`
- **The user can take the GPU back, and a window keeps a batch to the night. A stopped session is not an attempt.** `batch pause` is found within
  `overgear.batch.PAUSE_POLL_S` (5 s), and everything is stopped and released. The end of the window does the same, and the same process waits for the
  next one. A SIGTERM from anyone else counts against the driver. The time waited is not taken from the budget.
  - Enforced by: `overgear.batch._Run.watch`, `overgear.batch.pause`, `overgear.batch.resume`, `overgear.batch.window`, `overgear.code.attempt`
- **A batch does not end with built jobs never checked, and a session does not outlast the budget.** A brain turn that has run an hour
  (`overgear.batch.BRAIN_TURN_MINUTES`) while a built job waits for the GPU ends before its next attempt. No session starts with less than
  `overgear.batch.MIN_SESSION_S` (300 s) left of the budget or of the window.
  - Enforced by: `overgear.batch._Run.brain_turn`, `overgear.batch._Run.session_seconds`
- **What a killed runner left running is stopped by the next run**: its group and start time are in `RUNNING.json` of the batch.
  - Enforced by: `overgear.batch._Run.tracked`, `overgear.batch._Run.stop_recorded`

## Trees, variants and pins

- **A worktree is made and removed only inside the lab, and at one commit**, from the family's checkout at that commit or from a git repository of the
  lab (the scout's mirror). The named patches become one commit, `overgear base`. `remove_tree` never deletes a git checkout or a symbolic link.
  - Enforced by: `overgear.trees.make_tree`, `overgear.trees.remove_tree`
- **A variant is built with the pinned flags and runs only as it was built.** The family's own build script builds it (`--tree DIR --out DIR`), so
  only the source differs. An arm that names it is refused when it is unknown, is for another engine, has changed since
  (`variant <id> changed since it was built`), or is a code job's (`c<N>`) that has not `passed`. The arm records the hash of the engine it started:
  for Strata that of the one executable, which is not the `sha256` of a variant that built both.
  - Enforced by: `overgear.variants.build`, `overgear.variants.load`, `overgear.arms.arm_app`
- **A program of llama.cpp runs as the launcher's engine does**: with the card by its address (`DRI_PRIME`) and the launcher's Vulkan queue
  (`GGML_VK_ALLOW_GRAPHICS_QUEUE`). A copy from the RAM to the card is 24 GB/s on that queue and 8.8 on the compute-only one. A Vulkan check is
  refused when nothing says which card is the launcher's.
  - Enforced by: `firemine.engines.llama.LlamaAdapter.build_env`, `tests/overgear/test_engine_env.py`, `overgear.numerics.ref_args`,
    `overgear.checks._build_env`
- **A pin moves only through `bump adopt`, and only for a bump whose new commit, with firemine's patches on it, passed its checks, its series and its
  numerics (its checks alone, for an engine of llama.cpp with no patch that no model uses). It goes back only through `bump undo`.** A bump makes
  every tree from the scout's mirror, inside the lab: the launcher's checkout, the build script and the patches stay as they are until `adopt`.
  `adoptable` wants the final batch `done`, every final job `passed` (one that passed after a driver's attempt is refused), no series `slower` or
  `not evaluated` (a prompt reading that was not evaluated is said and refuses nothing), and every model's numerics `passed`. A numerics that was
  skipped is accepted only on the user's words or, for llama.cpp when no `ref_tool` compiles, on an identical x3 probe. `adopt` and `undo` refuse,
  before they write a file, while a batch, a series or a job of a campaign or a duel runs, and when what they would write has uncommitted changes or
  is not what the bump replayed. `undo` also refuses what would lose something: a model that the old engine does not read, a later patch, a later move
  of the pin. Each step is recorded, so a second `adopt` goes on after the step that failed. `commit` makes one local commit and pushes nothing.
  - Enforced by: `overgear.bumpjudge.adoptable`, `overgear.bumpadopt.adopt`, `overgear.bumpadopt.commit`, `overgear.bumpadopt.undo`
- **A code job's change reaches the launcher's engine only through `bump new --carry`, `bump run`, `bump adopt` and `bump commit`, and only when it
  was measured twice**: by the job's own series and numerics, and by the final batch of the bump, against the engine of today. A change that is faster
  for no model, slower for one, or at a loss is given up (`bump-run` ends with 5, a result), and no words of the user take the place of a measure.
  The pin and the other patches stay byte for byte. `llama-fm` takes no carried change. One kind of correction is outside this road, the one that the
  clue `off-card` asks for ([Clues of a campaign](../procedure/clues.md)).
  - Enforced by: `overgear.bump._carry_proof`, `overgear.bumpjudge._carry_reasons`, `overgear.bumpadopt.adopt`, `overgear.bumpadopt.undo`
