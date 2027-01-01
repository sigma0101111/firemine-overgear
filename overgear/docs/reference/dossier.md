# Files of a campaign

## Files of a campaign

Everything lives in `<campaign root>/<slug>/`. A file that holds a result is never written over: an arm that has an `arm.json` is not run again, a
series that exists is not made again, a frozen rules file is not written again.

At the top:

- `stato.json`: the machine's state ([below](#statojson)). `PIANO.md`: the plan: under each `## <phase>` heading, what the driver decided and why.
  `DIARIO.md`: the journal, newest last: `## <ISO time> <kind>`, then the text; every command that changes the campaign writes in it, and the driver
  through `note`.
- `ORE.md`: the hours of the GPU, by phase and by arm ([overgear hours](night.md#overgear-hours)).
- `intake.json`: what the model is, and what each engine can do ([intake.json](quality.md#intakejson)).
- `jobs/<job>.json`, `jobs/<job>.log`: a job and its output ([below](#a-job-file)). `exec/<time>.log`: what Claude Code printed.

Of the phases, in order:

- `quality/`: `REFUSALS.json` (the refusal count, with every answer), `QUALITY.json`, `QUALITY.md` ([quality](quality.md)).
- `engines/`: `ENGINES.json`, `ENGINES.md`: which engine runs the model, and what blocks the others. `engines/flags/<engine>/FLAGS.json`, `FLAGS.md`:
  options of an engine that nothing covers ([FLAGS.json](engines.md#flagsjson)).
- `drafters/`: `DRAFTERS.json`, `DRAFTERS.md`: what the model can draft with. `drafters/vocab/`: what the job of the draft vocabulary made
  ([overgear drafters-vocab-run](engines.md#overgear-drafters-vocab-run)).
- `series/<sid>/`: `SERIES.json`, `RULES.json`, `RULES.lock`, `progress.json`, `RUN.lock`, `RESULT.json`, `RESULT.md` ([series](series.md)),
  `DROPPED.json` when it was given up ([overgear drop-series](campaign.md#overgear-drop-series)), and in `arms/<arm>/` each arm's `arm.json`,
  `engine.log`, `state/`.
  - `arms/<arm>/disturbed/`: the first run of an arm that was disturbed and run again ([DISTURBED.json](series.md#disturbedjson)): no verdict reads
    it. An exploration has the same.
  - `series/probes/arms/<name>/`: an arm that was run alone ([overgear probe](series.md#overgear-probe)).
- `profile/`: `PROFILE.json`, `PROFILE.md` ([PROFILE.json](profile.md#profilejson)); `kprof/<arm>-kprof.records` and `.records.names`: every kernel
  and copy that the card ran, records `{u32 name, u32 queue, u64 begin_ns, u64 end_ns}`.
- `findings/`: `FINDINGS.json`, `FINDINGS.md` ([FINDINGS.json](findings.md#findingsjson)).
- `screen/`: `CANDIDATES.json` (the plan), `SCREEN.json`, `SCREEN.md` (what each knob did) ([screen](screen.md)).
- `numerics/` ([numerics](numerics.md)), or `<name>/` for a plan with `--name`:
  - `PLAN.json`, `RULES.json`, `RULES.lock`, `THINKING.json`, `PLACEMENT.json`, `ENGINE.json`, `numerics/REFERENCE-FROM.json`, `NUMERICS.json`,
    `NUMERICS.md`.
  - The runs: `ids.jsonl`, `gen-in.tsv`, `ref-gen.tsv`, `score-in.tsv`, `ref.tsv`, `floor-batch.tsv`, `floor-decode.tsv`, `arm-<name>.tsv`: the ids,
    the reference and every run, in the format of [ref_tool](ref-tool.md#ref_tool), each output with its `.log`. A file that was taken from another
    plan has no `.log` here. `long/` and `score-all.tsv`: the same for the long prompt.
  - Of a strata-q4 plan: `dump.json`, `tokens/<key>.txt`, `base.logpos`, `floor.logpos`, `arm-<name>.logpos`, `base.spans.json`, `floor.spans.json`,
    `arm-<name>.spans.json` ([strata logpos](ref-tool.md#strata-logpos)), `arms/<run>/`.
- `engine-numerics/`: the numerics of strata-nemochonk ([its page](engine-numerics.md)).
- `adopt/`: `ADOPT.json` (what was adopted; `ADOPT-<n>.json` those before an `--again`), `CALIBRATION.json` (the calibration as the launcher gave it),
  `PREVIOUS.json` (only while it adopts: what a cut needs, [an adoption that was cut](adopt.md#an-adoption-that-was-cut)).

Of the roads beside the phases:

- `explore/<name>/`: `EXPLORE.json`, `EXPLORE.md`, `RUNNING.json` and the arm's files ([Files of an exploration](explore.md#files-of-an-exploration)).
- `same/<name>/`: `SAME.json`, `base/`, `new/` ([Files of a check of two engines](explore.md#files-of-a-check-of-two-engines)).
- `kernels/<name>/`: `KERNEL.json`, `KERNEL.md`, `program.<ext>`, `bench.o`, `bench`, `build.log`, `run.log`
  ([Files of a kernel bench](kernels.md#files-of-a-kernel-bench)).
- `experts/<name>/`: `expert.trace`, `arm/<name>/`, `SIM.json`, `SIM.md` ([SIM.json](series.md#simjson)).
- `improve/`: `IMPROVE.json`, `IMPROVE.md` ([IMPROVE.json](improve.md#improvejson)), `START.arm.json` (the arm that the loop begins with), `ARM.json`
  (the arm that it ended with), `INSTALL.json` (IMPROVE.json as the adoption found it), `RUN.lock`, `STOP`.
  - `<sid>.arm.json`, `<sid>.base.arm.json`: a winner and what it was compared with; the proofs of its numbers are `numerics-<sid>/`,
    `engine-numerics-<sid>/` or `series/<sid>-exact/`, beside `improve/`. `WHOLE.plain.arm.json`, `WHOLE.base.arm.json`: what the whole change is
    compared with. `make/`: a draft vocabulary that it made.

**What `pause` stopped** is one file for every dossier, `<lab root>/PAUSED.json`, there only while something is to be taken up again:
`{"at", "works": [{"dossier", "argv"}], "batches": [{"id", "own"}], "upgrades": [<uN>], "resumed"}`. `dossier` is the folder from the campaign root;
`own` is true for a batch that a job of its dossier ran. A second [`pause`](night.md#overgear-pause) adds to it, and
[`resume`](night.md#overgear-resume) empties it; `resumed` is the time of one that could not start everything.

## stato.json

- `schema`: 1. `slug`, `model_path` (absolute), `created`.
- `invariants`: what every arm keeps: `model`, `quant`, `context`, and `files`: `null` until the intake (every arm is refused until then), then for
  each shard `path`, `size`, `mtime_ns`, `sha256`. An arm is refused when a size or a time is another now; the hash is made once.
- `phases`: for each of the ten: `status` (`pending`, `running`, `done`, `skipped`), `decision`, `skip_reason`, and for one that runs series
  `series_before`: the series that were there when it started.
- `jobs`: ids, in order. `best`: free form; nothing writes it.
- `repo_files`: files of the repository that the campaign made or changed. `adopt` commits them with its record, and nothing else.
- `hours`: one entry for each hold of the GPU: `started`, `minutes`, `phase`, `part`, `step` (the reason of the hold), `job` (or `null`), `cut` (a
  kill or a power-off ended it).

## RULES.json and RULES.lock

The rules that a series is judged by. The defaults are the numbers of [RULES.md](../RULES.md), which says why each is so.

- `verdict`: `min_rel` (0.03), `min_unpaused_share` (0.4: the share of timed requests that must be left), `max_vram_before_gap_mib` (256: between two
  arms, before their start), `max_arm_gap_minutes` (20: between two arms of an A-B-B-A), `max_others_cores` (4: CPU that other programs may use while
  the engine is ready).
- `targets`: workload to tok/s. `max_hold_minutes` (120), `runs` (5), `warmup` (1), `w4_runs` (3).
- `repeat_disturbed` (1): how many times a disturbed arm is run again: 1 or 0.
- `guard`: `mem_available_min_gib` (3.0): the engine is stopped below it. `swap_in_max_mib_s` (256), `swap_in_window_s` (15), `swap_in_mem_gib` (6.0):
  also when pages come back from the swap this fast over this many seconds while less than this is available.
- `kl`: of the [answer-changing gate](../rules/answers.md#the-answer-changing-gate):
  - against the baseline: `max_ratio` (1.1), `max_p95_ratio` (1.1), `top1_points` (0.5), `flip_margin_nats` (1.0);
  - against a floor: `floor_within` (2.0), `floor_top1_points` (2.0), `floor_degraded` (5.0), `degraded_top1_points` (5.0);
  - when the baseline repeats itself exactly: `zero_floor_kl_max` (0.01) and `zero_floor_top1_min_pct` (97.0);
  - of `ncnumerics`: `floor_kl_max` (0.03), `floor_top1_min_pct` (90.0), `window_rows_min` (100);
  - `topk` (20), `continuation_tokens` (64), `bootstrap` (2000), `seed` (7).
- `deep`: of the deep texts: `prompt_tokens` (12288), `scored_tokens` (512), `texts_min` (4), `block_tokens` (64), `bootstrap` (10000), `seed`
  (20261222), `cap_nats` (1.0), `distance_nats` (0.005), `own_nats` (0.015), `outlier_chance` (0.025).
- `answers`: what is asked before a speed counts ([The verdict](../rules/series.md#the-verdict)): `early_share` (0.9), `max_p` (0.05), `accept_shift`
  (0.2), `accept_min_drafts` (200).
- `quality`: `refusals_max` (10). No series reads it.
- `ready_timeout_s` (900), `request_stall_s` (600: a request that sends nothing for so long fails), `max_start_failures` (2: engines in a row that
  never became ready, before the series stops with `Forse la scheda video non risponde: riavvia il PC.`).
- `notes` (free text), `written`.

A plan that sets a limit of the gate differently must say why in `notes` (`--rule kl.max_ratio=1.2 --rule notes="why"`), and the report shows it.

`RULES.lock` has `sha256` (of the bytes of `RULES.json`) and `frozen_at`: the first arm freezes the rules. A key that is unknown, or a value of the
wrong kind, is refused before. A key that the file lacks has its default, and `rules_added_later` of the result names it. A file with the guard of
before is refused: `RULES.json was frozen by an older overgear`: start a new series. `numerics/RULES.json` is the same file.

## A job file

- `id`, `argv`, `pid`, `pid_start` (in ticks since boot: a pid that is alive with another start is another process), `pgid`, `scope` (its systemd
  scope, stopped when the job is found lost), `boot_id`, `started`, `log`.
- `status`: what it is doing now, in a line. `state`: `running`, `done` (exit code 0) or `failed`.
- At its end `finished`, `exit_code` (`null` when it was killed), and `note` for a job that could not start or was lost. Whoever reads the file of a
  job whose process is gone records it as failed.

**The notice to the user.** The end of an `improve-run`, `batch`, `bump-run`, `brain-run`, `upgrade-run` or `mend` is told on their desktop, in one Italian
sentence (`overgear.jobs.ENDS`); a `night-run` tells only an error. When the log asks for a restart of the PC, the notice says so too: only they can
do it. Nothing is told of a job that they stopped, or that was killed before it could write its end. A notice that no desktop shows is kept for the
launcher.
