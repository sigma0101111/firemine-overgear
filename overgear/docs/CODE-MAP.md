# The modules of overgear

What each module of `overgear/` is for, by layer. A module imports from its own layer and from those above it in this page, never from one below (what
must call back imports inside the function that needs it). A test holds this page to the code: every module is here once, and no import breaks the
order. What to do for a change is in [MAINTAIN.md](MAINTAIN.md); what a module does in full is in its own docstring.

## Layer 1: the ground

No knowledge of a campaign: files, clocks, the card, words.

| Module | Does |
|---|---|
| `cli.py` | the command line: `MODULES`, `add_command`, exit codes, the Italian last line of a press |
| `paths.py`, `fsio.py` | the campaign root, the lab root, the GPU lock's path; JSON written whole or not at all, read, and a file's sha256 |
| `gate.py` | the GPU lock, the free card, the quiet machine, the memory guard, the page cache |
| `confine.py` | the programs that the user opened, on one half of the processors while an arm runs |
| `common.py` | the small helpers of every module, written once: the time of a record, a line of a log, a number, a count, a Markdown table |
| `launcher.py` | the client of the launcher: the reservation of the GPU, the calibration, a model that is loaded |
| `powerlog.py` | the load log of every hold, the power-offs, the clock limits, `--after-power-off` |
| `rules.py`, `stats.py` | the frozen rules of a series with their defaults; the verdict and the decision rule |
| `kl.py` | the maths of the numerics: KL20, bootstrap, floor, gate |
| `workloads.py` | the workloads and their frozen prompts (`prompts/`) |
| `logs.py`, `repeats.py` | the engines' own log lines; the watch of a headless session that repeats itself |
| `thinking.py`, `quantword.py` | what a chat template says of thinking; the quantization word of a file's name |
| `enginetable.py` | the engines and the families that build them, each described once as data: checkout, script, patches, tags, how its pin moves |
| `trees.py` | the engine families (pin, checkout, patches) and the worktrees of their sources |
| `hf.py` | the client of Hugging Face: search, files at a commit, a checked download |
| `reach.py`, `shadervalid.py` | two checks of a code job: did the change reach the binary; is every shader valid |
| `nightpage.py` | the page of the morning, from the record of a night |

## Layer 2: one arm, one job, one campaign

| Module | Does |
|---|---|
| `campaign.py` | the dossier, the phases and their order, `next`, `decide`, `skip`, `reopen` |
| `jobs.py` | detached jobs, `run`, `wait`, the notices on the user's desktop |
| `handoff.py` | mode 2: `brief`, `note`, `exec`; what a driver is refused |
| `hours.py` | the hours of the card, by phase and arm: `hours` |
| `arms.py` | one engine arm: what it may ask for, its start, requests, stop and record |
| `conditions.py` | what an arm ran under (disk, free RAM, copy queue, engine), and whether it is another by enough to measure again |
| `answers.py`, `exact.py` | are the answers still the model's; two arms' probes compared: `exact` |
| `deep.py` | the judge of a llama.cpp patch on long texts |
| `variants.py` | an engine built from a tree, and its identity |
| `checks.py` | a command with an expected outcome: how a change is judged |
| `selfcheck.py` | the checks of a change to firemine's own source, in a sandbox |
| `whichtests.py` | `python3 -m overgear.whichtests`: the tests that a change reaches, or a whole suite, eight modules together (`--all`) |
| `adaptercheck.py` | the launcher's adapters still fit an engine at a new commit |
| `shaderbench.py`, `attentionbench.py` | two checks of a code job on llama.cpp's Vulkan build: products, attention |
| `drivers.py` | the headless session of a driver: command line, rights, the driver table |
| `brainload.py` | the brain's own requests, frozen: `workload` |

## Layer 3: series and measures

| Module | Does |
|---|---|
| `series.py` | A-B-B-A and sweep series, holds, resume: `series` |
| `seriesresult.py` | the result of a series: each cell judged by the frozen rules, `RESULT.json`, `RESULT.md` |
| `phases.py` | `intake`, `baseline`, `confirm`, and what the other phases share |
| `machine.py` | what this PC can do: `machine` (programs in `native/`) |
| `cpukernels.py` | how fast the processor's kernels of a llama.cpp build read packed experts, against the RAM (`native/vecdot.cpp`) |
| `numerics.py` | phase 9 for llama.cpp and strata-q4: `numerics`, `numerics-run` |
| `ncnumerics.py` | phase 9 for strata-nemochonk: `ncnumerics`, `ncnumerics-run`, `prove` |
| `same.py` | does a changed strata-nemochonk engine compute the same: `same`, `same-run` |
| `probe.py`, `explore.py` | one arm outside a series: its answers (`probe`), its speed (`explore`) |
| `duel.py` | a file scored against another, on the CPU: `duel`, `duel-run`, `duel-wait` |
| `kernel.py` | one HIP kernel alone, old against new: `kernel` (`native/kernbench.hpp`) |
| `experts.py` | the experts that a model asks for, and rules for the card's cache: `experts` |
| `knobs/` | the catalog of the knobs (its tables are beside it), what applies to an arm, the text of KNOBS.md: `knobs` |
| `flags.py` | the switches of an engine that nothing uses: `flags` |
| `find.py` | `find`, `fetch`: a model's published files, and one of them downloaded |
| `drafters.py` | phase 4: `drafters`, `drafters-vocab` |
| `quality.py` | phase 2: `refusals`, `quality` |
| `nemoprofile.py` | the profile of strata-nemochonk (`native/kprof.cpp`) |

## Layer 4: code jobs and upstream

| Module | Does |
|---|---|
| `code.py` | a code job: tree, task (`templates/`), attempts, build: `code` |
| `codejudge.py` | what a code job's change may not touch (`FROZEN_OWN`), and the edits of a judge that end it, before any build |
| `batch.py` | many jobs, brain turns and GPU turns, then series and numerics: `batch` |
| `exams.py` | code jobs whose answer is known (`exams/`): `exams` |
| `scout.py`, `prscout.py` | commits and pull requests of an engine's upstream: `scout`, `prscout` |
| `enginecheck.py` | phase 3: `engines` |
| `mend.py` | the lost part of an engine, made again by its build script beside the old one: `mend` |
| `pause.py` | one stop and one go-on for whatever runs: `pause`, `resume` |

## Layer 5: adoption, and what was learned

| Module | Does |
|---|---|
| `adopt.py` | phase 10: calibration, start, record, commit: `adopt` |
| `bump.py` | the pin of an engine, moved, measured, adopted, taken back: `bump` |
| `bumpfile.py` | the record of a bump: its target, `BUMP.json`, its report, the models on its engine |
| `bumpreplay.py` | the patches on the new commit, and the port jobs of those that conflict |
| `bumpjudge.py` | what the evidence of a bump leaves open: may it be adopted |
| `bumpfinal.py` | the last batch of a bump, the repair of its job, and `run` |
| `bumpdocs.py` | the patch table that an adoption edits |
| `bumpadopt.py` | an adoption step by step, its commit, and the way back |
| `brain.py` | which model is the brain: `brain` |
| `cookbook.py`, `cookbook_advice.py` | the recipes (`recipes/`): learned; what one says to a new campaign |
| `changes.py` | what a cure changes of an arm, and its ladder |
| `profile.py`, `counters.py` | phase 6: `profile`, `profile-report`; the counters of an engine |
| `screen.py` | phase 7: `screen`, `screen-report` |

## Layer 6: what is slow, what to choose, what to repair

| Module | Does |
|---|---|
| `choose.py` | which model a name means, which files and contexts to try: pure rules |
| `findings.py` | the parts of a step with their floors, what is slow, the cures: `findings` |
| `findbase.py` | what the readers of a profile share |
| `llamafindings.py`, `nemofindings.py` | the reader of llama.cpp on Vulkan; of strata-nemochonk |
| `plainfindings.py` | the reader of an engine with no logger |
| `families.py` | code jobs from the costs of a profile (`families/`): `families` |
| `improve.py` | the loop: profile, try, judge, again: `improve` |
| `clues.py` | what the files say and nobody compared, and its register (`clues/`): `clues` |
| `cluefix.py` | the repair of a clue: the code job, its proof, the commit of what passed, the way back |
| `strangers.py`, `claims.py` | engines that are not here: `strangers`; the speed that a text of others says |
| `board.py` | the leaderboard: `board` |
| `leftovers.py` | what nobody uses on the disk; the one place that deletes a model file: `clean` |
| `archjudge.py`, `archtable.py` | is a written engine right (`judge/`); the table of an architecture |
| `archfile.py`, `archs.py` | from the maker's weights to a file; the job of a written engine: `arch` |

## Layer 7: overgear alone

| Module | Does |
|---|---|
| `upgrade.py` | a model from its name to its adoption: `upgrade`, `upgrade-run`, `upgrade-wait` |
| `settle.py`, `remedies.py` | the driver's decisions in the ten phases, by rule; the rules for what those leave open |
| `upgradearch.py`, `upgradeengines.py` | an upgrade and a model that no engine reads; engines that age |
| `upgradelarge.py`, `upgradenames.py` | an upgrade and a file larger than the memory; a name that no repository has |
| `upgrademeasure.py`, `upgradereport.py` | its steps that measure; the user's report, in Italian |
| `again.py` | what `upgrade --continue` does after a restart and every night |
| `memfit.py`, `steps.py` | what a model holds of the card: `memfit`; the steps of a prompt: `steps` |
| `review.py` | a fresh session reads a repair, another writes a test for each thing it found: `review` |
| `archbrain.py`, `archexam.py` | what the brain is asked for an engine; the exams of the road: `arch exam` |
| `night.py`, `nightwork.py` | overgear alone at night: the runner; what waits, and in which order: `night` |
| `outdated.py` | what is old in firemine, what each step costs, its command; it changes nothing: `outdated` |
| `__main__.py` | the entry of `scripts/overgear` |

## Data and programs beside the modules

| Folder | Holds |
|---|---|
| `clues/`, `findings/`, `families/` | the tables that the modules of those names read |
| `scout/`, `prscout/`, `strangers/` | what a scout looks for; the cards' names; the known formats and engines |
| `recipes/`, `exams/`, `archexams/` | what was learned; the code jobs with an answer; the exams of a written engine |
| `prompts/`, `templates/` | the frozen texts of the workloads and the questions; the tasks and records |
| `native/`, `ref_tool/`, `judge/` | the programs in C++ and HIP; the one that scores rows; the judge of a written engine |
| `docs/` | these documents |

**The programs of `native/`.** What a card can do: `vram.cpp`, `matrix.cpp`, `gap.cpp`, `membw.cpp` (the RAM). What an engine did: `kprof.cpp` (every
kernel of a HIP program), `vk_dispatches.c` (every dispatch of a Vulkan one), `expert_hints.py` with `madvise_log.c` (the experts that a build reads
ahead). An idea for a kernel alone: `kernbench.hpp`, `kernbench-example.hip`. A build against the exact result: `llama_program.sh` compiles a program
of one file on a variant's libraries (`products.cpp`, `attention.cpp`, `logits_of.cpp`, `batched_add.cpp`, `conv_replay.cpp`), and `same_logits.sh`
compares a variant with its base to the bit. `expsim.cpp` is the fast simulator of `experts`; `settings_page.py` checks Strata's page of settings.

**The programs of `judge/`.** `archjudge.py`, `archtable.py` and `archfile.py` run them in a box, with the interpreter of `scripts/build-arch-env.sh`.
The verdict: `judge.py` (its steps), `tiny.py` (the tiny models), `reference.py` (the maker's program), `convert.py`, `judge_tool.cpp` and
`exact_cpu.sh` (the engine), `records.py`, `compare.py`. The table: `fill.py`, `search.py` with `moves.json`, `keys.py` with `harmless.json`. The real
weights: `tokens.py`, `real.py`, `cut.py`, `texts/`. A part that the brain wrote: `own_part.sh`, `allowed.json`.

**The templates.** `patch.md`, `port.md`, `fix.md`, `overgear-fix.md` are the tasks of a session, `review.md` and `show.md` those of the readers of a repair;
`adopt-record.md`, `bump-record.md`, `carry-record.md`, `bump-undo-record.md` the records in `docs/`; `upgrade-report.md` the user's page.
