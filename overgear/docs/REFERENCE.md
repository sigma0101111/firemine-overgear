# overgear reference

The index of every command, option, file and JSON key: find the name below and open the one file that has it. The code is the authority: a test
(`tests/overgear/test_docs.py`) fails when a command or a key of a written file is not explained, or is named here twice. The order of the work is in
[PROCEDURE.md](PROCEDURE.md), the reasons of a refusal in [RULES.md](RULES.md).

## Conventions

- `scripts/overgear` keeps your working directory and puts this repository first on the Python path. Run it from the root of the repository.
- `<slug>` is a campaign, `<sid>` a series, `<job>` a job (`j1`), `<name>` a duel or a find: these two have no campaign.
- Exit codes: 0 done; 1 a refusal or an error, one line `overgear: <message>` on stderr; 2 a mistake in the command line. The commands that run or
  wait for jobs have more, told with them.
- A command that changes a campaign ends with `next: <command>`. `new`, `intake`, `decide`, `skip`, `note`, `series run`, `series resume`,
  `profile-report`, `screen-report`, `numerics-run`, `adopt` and `exec` print what `scripts/overgear next` would; a command that starts a job prints
  the `wait` for it (`duel` prints `duel-wait`); `series new` prints the command that runs the series. After a `wait`, run `next`. `find` prints the
  `fetch` of the reference file, `fetch` the `duel` or the `new` of the file it brought.
- `--after-power-off` is the one option that comes before the command: `scripts/overgear --after-power-off improve <slug>`. It is a person's word that
  one start of a step may go that the machine went off with ([the load log](reference/machine.md#files-of-the-load-log)). The jobs that the command
  starts have it too.

## Environment and paths

| Path | What |
|---|---|
| campaign root | `$XDG_CACHE_HOME/firemine/overgear/` (`overgear.paths.campaign_root`), usually `~/.cache/firemine/overgear/`: a folder for each campaign |
| duel root | `<campaign root>/duels/` (`overgear.duel.duel_root`) |
| lab root | `<campaign root>/lab/` (`overgear.paths.lab_root`): all that belongs to no campaign, a folder for each kind of file [below](#files-and-formats) |
| GPU lock | `$XDG_CACHE_HOME/firemine/gpu-gate/gpu.lock` (`overgear.paths.gpu_lock_path`), which every GPU job of this machine takes |

`lab` and `duels` are no campaign names. The variables that a person may set:

- `XDG_CACHE_HOME`: the cache directory when it is an absolute path, else `$HOME/.cache`.
- `FIREMINE_CONFIG`: the launcher's configuration file, read with `firemine.config.load` as `scripts/firemine` does.
- `FIREMINE_NOTICES`: `off`: this command and its jobs show no notice on the user's desktop and keep none for later (`firemine.notice`;
  [which ends are told](reference/dossier.md#a-job-file)).
- `PYTHON`: the interpreter that the wrapper runs (default `python3`).

Those that overgear or the launcher sets, never by hand:

- `OVERGEAR_JOB`: in a detached job, the path of its job file.
- `OVERGEAR_EXECUTOR`: in the executor of `exec` and its jobs: the commands that are Claude's are refused.
- `OVERGEAR_AFTER_POWER_OFF`: what `--after-power-off` sets for the command and its jobs.
- `OVERGEAR_SESSION`: in a session of a code job where no user manager runs, the token by which its processes are found and stopped.
- `OVERGEAR_BASE_VALUE`: in a check of a code job, the number that it printed on the base ([a check](reference/code-jobs.md)).
- `OVERGEAR_ASKED`: in the checks of a repair, a mark that nothing reads: it makes them other checks than those of the job before.
- `OVERGEAR_WORKS_WORD`: in the session that tries a model as the brain, the word that `status` without a slug prints first
  ([overgear brain](reference/exams.md#overgear-brain)).
- `FIREMINE_PRESS_LOG`: in a program that a page started for the user (a press), the file that takes its output. When the program fails the page
  shows its last line, so that line is in Italian: the `italian` of the error, else `C'è stato un errore del programma: i dettagli sono in <path>.`
  (`overgear.cli`). The command takes the variable out of its environment first: no job of a press is a press.

## Commands

**From a name to the chat**

| Command | Does |
|---|---|
| [upgrade](reference/upgrade.md#overgear-upgrade) | a model from its name to its adoption, with nobody to drive it |
| [upgrade-run](reference/upgrade.md#overgear-upgrade-run) | its job |
| [upgrade-wait](reference/upgrade.md#overgear-upgrade-wait) | its job's log and exit code |
| [find](reference/find.md#overgear-find) | the files published for a model's name |
| [fetch](reference/find.md#overgear-fetch) | download one of them, checked |
| [board](reference/find.md#overgear-board) | where our models stand on the leaderboard |
| [arch](reference/written-engines.md#overgear-arch) | the engine of a model that none reads |

**A campaign**

| Command | Does |
|---|---|
| [new](reference/campaign.md#overgear-new) | make the dossier: file, quantization, context |
| [status](reference/campaign.md#overgear-status) | where a campaign is, or all of them |
| [next](reference/campaign.md#overgear-next) | the command to run now |
| [decide](reference/campaign.md#overgear-decide) | close a phase with a decision |
| [skip](reference/campaign.md#overgear-skip) | close a phase that is not run |
| [reopen](reference/campaign.md#overgear-reopen) | make a phase's report again |
| [drop-series](reference/campaign.md#overgear-drop-series) | give up a series |
| [note](reference/campaign.md#overgear-note) | write in the journal |
| [run](reference/campaign.md#overgear-run) | start a command as a job |
| [wait](reference/campaign.md#overgear-wait) | a job's log and exit code |
| [brief](reference/campaign.md#overgear-brief) | what the executor of mode 2 is told |
| [exec](reference/campaign.md#overgear-exec) | run a step on the local model (mode 2) |
| [selftest-sleep](reference/campaign.md#overgear-selftest-sleep) | a job that sleeps, for a test by hand |

**The phases**

| Command | Does |
|---|---|
| [intake](reference/quality.md#overgear-intake) | 1: classify, hash and register the file |
| [refusals](reference/quality.md#overgear-refusals) | 2: count the refusals |
| [refusals-run](reference/quality.md#overgear-refusals-run) | its job |
| [quality](reference/quality.md#overgear-quality) | 2: the KL beside the refusals |
| [engines](reference/engines.md#overgear-engines) | 3: which engine runs it |
| [flags](reference/engines.md#overgear-flags) | the switches of an engine that nothing uses |
| [drafters](reference/engines.md#overgear-drafters) | 4: what it can draft with |
| [drafters-vocab](reference/engines.md#overgear-drafters-vocab) | 4: make the draft vocabulary |
| [drafters-vocab-run](reference/engines.md#overgear-drafters-vocab-run) | its job |
| [baseline](reference/series.md#overgear-baseline) | 5: every engine that runs it |
| [profile](reference/profile.md#overgear-profile) | 6: an arm with the loggers on |
| [profile-report](reference/profile.md#overgear-profile-report) | 6: read them |
| [screen](reference/screen.md#overgear-screen) | 7: an arm for each knob |
| [screen-report](reference/screen.md#overgear-screen-report) | 7: read them |
| [knobs](reference/screen.md#overgear-knobs) | the catalog of the knobs |
| [confirm](reference/series.md#overgear-confirm) | 8: old against new, A-B-B-A |
| [numerics](reference/numerics.md#overgear-numerics) | 9: the KL of a change (llama.cpp, strata-q4) |
| [numerics-run](reference/numerics.md#overgear-numerics-run) | its job |
| [ncnumerics](reference/engine-numerics.md#overgear-ncnumerics) | 9: the check of strata-nemochonk |
| [ncnumerics-run](reference/engine-numerics.md#overgear-ncnumerics-run) | its job |
| [adopt](reference/adopt.md#overgear-adopt) | 10: the start, the calibration, the record, the commit |

**Measures and trials**

| Command | Does |
|---|---|
| [series](reference/series.md#overgear-series) | any A-B-B-A or sweep series |
| [exact](reference/series.md#overgear-exact) | two arms' answers, token by token |
| [probe](reference/series.md#overgear-probe) | the exactness probe of one arm |
| [probe-run](reference/series.md#overgear-probe-run) | its job |
| [duel](reference/duel.md#overgear-duel) | a file scored against another |
| [duel-run](reference/duel.md#overgear-duel-run) | its job |
| [duel-wait](reference/duel.md#overgear-duel-wait) | its job's log and exit code |
| [explore](reference/explore.md#overgear-explore) | one arm outside a series |
| [explore-run](reference/explore.md#overgear-explore-run) | its job |
| [same](reference/explore.md#overgear-same) | does a changed engine compute the same |
| [same-run](reference/explore.md#overgear-same-run) | its job |
| [kernel](reference/kernels.md#overgear-kernel) | one kernel alone, old against new |
| [kernel-run](reference/kernels.md#overgear-kernel-run) | its job |
| [experts](reference/kernels.md#overgear-experts) | trace and simulate the expert cache |
| [workload](reference/workloads.md#overgear-workload) | freeze the brain's own requests |
| [memfit](reference/machine.md#overgear-memfit) | what a model holds of the card |
| [steps](reference/machine.md#overgear-steps) | in how large steps a prompt can be read |
| [machine](reference/machine.md#overgear-machine) | what this PC can do |

**More speed, and what was learned**

| Command | Does |
|---|---|
| [improve](reference/improve.md#overgear-improve) | the loop: profile, try, judge, again |
| [improve-run](reference/improve.md#overgear-improve-run) | its job |
| [findings](reference/findings.md#overgear-findings) | what is slow, and what to try |
| [families](reference/profile.md#overgear-families) | code jobs from a profile |
| [cookbook](reference/cookbook.md#overgear-cookbook) | what earlier campaigns learned |
| [clues](reference/clues.md#overgear-clues) | what nobody compared, and its repair |
| [review](reference/clues.md#overgear-review) | a fresh session reads a repair |
| [hours](reference/night.md#overgear-hours) | the hours of the card, by phase and arm |

**Engines and code jobs**

| Command | Does |
|---|---|
| [outdated](reference/outdated.md#overgear-outdated) | what is old, what each step costs, the command for it |
| [bump](reference/bump.md#overgear-bump) | move an engine's pin |
| [bump-run](reference/bump-run.md#overgear-bump-run) | its job |
| [bump-repair](reference/bump-run.md#overgear-bump-repair) | repair a final job that failed |
| [mend](reference/mend.md#overgear-mend) | make the lost part of an engine again |
| [scout](reference/scout.md#overgear-scout) | commits of upstream that may be faster |
| [prscout](reference/scout.md#overgear-prscout) | open pull requests, ranked |
| [strangers](reference/scout.md#overgear-strangers) | engines that are not here |
| [code](reference/code-jobs.md#overgear-code) | one code job |
| [batch](reference/batch.md#overgear-batch) | many, day and night |
| [exams](reference/exams.md#overgear-exams) | code jobs whose answer is known |

**The brain, the night, the card**

| Command | Does |
|---|---|
| [brain](reference/exams.md#overgear-brain) | show, try or choose the brain |
| [brain-run](reference/exams.md#overgear-brain-run) | its job |
| [night](reference/night.md#overgear-night) | work alone through what waits |
| [night-run](reference/night.md#overgear-night-run) | its job |
| [pause](reference/night.md#overgear-pause) | stop everything, give the card back |
| [resume](reference/night.md#overgear-resume) | take it up again |
| [clean](reference/machine.md#overgear-clean) | builds of the lab that nobody uses |

## Files and formats

Folders without another root are in the campaign's dossier; those of the lab are in `<lab root>/`.

**Of a campaign**

| File | What, or where |
|---|---|
| [Files of a campaign](reference/dossier.md#files-of-a-campaign) | the folder, file by file |
| [stato.json](reference/dossier.md#statojson) | the state: invariants, phases, series, jobs |
| [A job file](reference/dossier.md#a-job-file) | `jobs/<job>.json`, and which ends are told to the user |
| [RULES.json and RULES.lock](reference/dossier.md#rulesjson-and-ruleslock) | the frozen rules of a series |
| [intake.json](reference/quality.md#intakejson) | phase 1 |
| [REFUSALS.json](reference/quality.md#refusalsjson) | phase 2 |
| [QUALITY.json](reference/quality.md#qualityjson) | phase 2 |
| [THINKING.json](reference/quality.md#thinkingjson) | what a chat template says of thinking |
| [ENGINES.json](reference/engines.md#enginesjson) | phase 3 |
| [FLAGS.json](reference/engines.md#flagsjson) | switches that nothing uses |
| [DRAFTERS.json](reference/engines.md#draftersjson) | phase 4 |
| [PROFILE.json](reference/profile.md#profilejson) | phase 6 |
| [FINDINGS.json](reference/findings.md#findingsjson) | what is slow |
| [CANDIDATES.json](reference/screen.md#candidatesjson) | phase 7: the arms |
| [SCREEN.json](reference/screen.md#screenjson) | phase 7: what they did |
| [ADOPT.json](reference/adopt.md#adoptjson) | phase 10 |
| [IMPROVE.json](reference/improve.md#improvejson) | the loop |

**Of a series and its arms**

| File | What, or where |
|---|---|
| [Arm files](reference/arms.md#arm-files) | what an arm may ask for |
| [arm.json](reference/arms.md#armjson) | what an arm was and did |
| [SERIES.json](reference/series.md#seriesjson) | the plan of a series |
| [RESULT.json](reference/series.md#resultjson) | the verdicts |
| [progress.json](reference/series.md#progressjson) | where a series is |
| [DISTURBED.json](reference/series.md#disturbedjson) | the first run of a disturbed arm |
| [SIM.json](reference/series.md#simjson) | a verdict tried on numbers |
| [probe.json](reference/series.md#probejson) | a probe |
| [Files of an exploration](reference/explore.md#files-of-an-exploration) | `explore/<name>/` |
| [Workloads](reference/workloads.md#workloads) | the workloads and their prompts |
| [Files of a frozen workload](reference/workloads.md#files-of-a-frozen-workload) | the brain's own requests |

**Of the numerics**

| File | What, or where |
|---|---|
| [numerics PLAN.json](reference/numerics.md#numerics-planjson) | what will be compared |
| [NUMERICS.json](reference/numerics.md#numericsjson) | the gate's figures |
| [PLACEMENT.json](reference/numerics.md#placementjson) | where each step runs |
| [ENGINE.json](reference/numerics.md#enginejson) | the build |
| [REFERENCE-FROM.json](reference/numerics.md#reference-fromjson) | a reference that was taken |
| [ENGINE-NUMERICS.json](reference/engine-numerics.md#engine-numericsjson) | the check of strata-nemochonk |
| [Files of a check of two engines](reference/explore.md#files-of-a-check-of-two-engines) | `same/` |
| [Files of a duel](reference/duel.md#files-of-a-duel) | `duels/<name>/` |
| [duel PLAN.json](reference/duel.md#duel-planjson) | what a duel will score |
| [DUEL.json](reference/duel.md#dueljson) | its figures |
| [MEMORY.json](reference/duel.md#memoryjson) | its memory guard |
| [ref_tool](reference/ref-tool.md#ref_tool) | the program that scores the rows |
| [strata logpos](reference/ref-tool.md#strata-logpos) | the rows of strata-q4 |
| [strata-nemochonk](reference/ref-tool.md#strata-nemochonk) | the rows of strata-nemochonk |

**Of the lab**

| File | What, or where |
|---|---|
| [Files of a find](reference/find.md#files-of-a-find) | `finds/<name>/` |
| [FIND.json](reference/find.md#findjson) | the repositories and their files |
| [FETCH.json](reference/find.md#fetchjson) | what was downloaded |
| [NAMES.json](reference/find.md#namesjson) | the user's words for a model |
| [Files of an upgrade](reference/upgrade-rules.md#files-of-an-upgrade) | `upgrades/u<N>/` |
| [UPGRADE.json](reference/upgrade-rules.md#upgradejson) | the record of an upgrade: steps, questions, waits |
| [Files of a code job](reference/code-jobs.md#files-of-a-code-job) | `code/c<N>/` |
| [JOB.json](reference/code-jobs.md#jobjson) | the record of a code job |
| [An attempt's result.json](reference/code-jobs.md#an-attempts-resultjson) | what a session left |
| [A check](reference/code-jobs.md#a-check) | a command with an expected outcome |
| [The checks of firemine's own source](reference/code-jobs.md#the-checks-of-firemines-own-source) | `overgear.selfcheck` |
| [REVIEW.json](reference/clues.md#reviewjson) | the verdict of a reader, in the job's `review/` |
| [Files of a batch](reference/batch.md#files-of-a-batch) | `batches/b<N>/` |
| [BATCH.json](reference/batch.md#batchjson) | the record of a batch |
| [Exam files](reference/exams.md#exam-files) | `exams/e<N>/` |
| [An exam file](reference/exams.md#an-exam-file) | `overgear/exams/<id>.json` |
| [RUN.json](reference/exams.md#runjson) | an exam run |
| [EXAMS.md](reference/exams.md#examsmd) | its report |
| [Files of a brain](reference/exams.md#files-of-a-brain) | `brains/r<N>/` |
| [BRAIN.json](reference/exams.md#brainjson) | a model tried as the brain |
| [Files of a night](reference/night.md#files-of-a-night) | `nights/n<N>/` |
| [Files of a scout](reference/scout.md#files-of-a-scout) | `scouts/s<N>/` |
| [SCOUT.json](reference/scout.md#scoutjson) | the commits that a scout kept |
| [Files of a prscout](reference/scout.md#files-of-a-prscout) | `prscout/` |
| [PRSCOUT.json](reference/scout.md#prscoutjson) | the ranked pull requests |
| [Files of a bump](reference/bump-run.md#files-of-a-bump) | `bumps/p<N>/` |
| [BUMP.json](reference/bump-run.md#bumpjson) | the record of a bump |
| [Files of a repair](reference/mend.md#files-of-a-repair) | `mend/` |
| [MEND.json](reference/mend.md#mendjson) | the record of a repair |
| [Files of a kernel bench](reference/kernels.md#files-of-a-kernel-bench) | `kernels/<name>/` |
| [The line of a shape](reference/kernels.md#the-line-of-a-shape) | what a bench prints |
| [The kernel bench of a code job](reference/kernels.md#the-kernel-bench-of-a-code-job) | a check of a HIP engine |
| [The shader bench of a code job](reference/kernels.md#the-shader-bench-of-a-code-job) | a check of llama.cpp on Vulkan: products |
| [The attention bench of a code job](reference/kernels.md#the-attention-bench-of-a-code-job) | a check of llama.cpp on Vulkan: attention |
| [Files of the machine](reference/machine.md#files-of-the-machine) | `machine/` |
| [Files of a memory measure](reference/machine.md#files-of-a-memory-measure) | `memory/m<N>/` |
| [MEMFIT.json](reference/machine.md#memfitjson) | what a model holds |
| [STEPS.json](reference/machine.md#stepsjson) | the steps of a prompt |
| [Files of the load log](reference/machine.md#files-of-the-load-log) | `power/`, and the record of the power-offs |

**Of a written engine**

| File | What, or where |
|---|---|
| [Files of a written engine](reference/written-engines.md#files-of-a-written-engine) | `archs/a<N>/` |
| [ARCH.json](reference/written-engines.md#archjson) | the record of a written engine |
| [EXAM.json of a written engine](reference/written-engines.md#examjson-of-a-written-engine) | a sitting of `arch exam` |
| [Files of the table](reference/written-engines.md#files-of-the-table) | what the program fills in |
| [SOURCE.json](reference/written-engines.md#sourcejson) | what the maker published |
| [TABLE.json](reference/written-engines.md#tablejson) | the table of the architecture |
| [Files of the judge](reference/written-engines.md#files-of-the-judge) | the maker's numbers against the engine's |
| [STAMP.json](reference/written-engines.md#stampjson) | the environment of the judge |
| [ENGINE.json of the judge](reference/written-engines.md#enginejson-of-the-judge) | the engine that was judged |
| [MAKER.json](reference/written-engines.md#makerjson) | the maker's side |
| [VERDICT.json](reference/written-engines.md#verdictjson) | right or not, and where |
| [Files of a file that is made and judged](reference/written-engines.md#files-of-a-file-that-is-made-and-judged) | from the weights to a file |
| [TEXT.json](reference/written-engines.md#textjson) | the words and the chat template |
| [CUT.json](reference/written-engines.md#cutjson) | the quantized file |
| [CARD.json](reference/written-engines.md#cardjson) | the file on the card |
| [Files of the questions to the brain](reference/written-engines.md#files-of-the-questions-to-the-brain) | what was asked and answered |

**Tables of the repository**

| File | What, or where |
|---|---|
| [A findings table](reference/findings.md#a-findings-table) | `overgear/findings/<engine>.json` |
| [Files of the families](reference/profile.md#files-of-the-families) | `overgear/families/` |
| [A families table](reference/profile.md#a-families-table) | its keys |
| [Files of the cookbook](reference/cookbook.md#files-of-the-cookbook) | `overgear/recipes/` |
| [A recipe file](reference/cookbook.md#a-recipe-file) | its keys |
| [A scout table](reference/scout.md#a-scout-table) | `overgear/scout/<family>.json` |
