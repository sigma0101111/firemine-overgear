# 6. profile

What it does: reads where the time of a decode step goes, from the engine's own loggers. The series `profile` is a sweep of two companions of one arm,
the arm of your file with the loggers of its engine on, named `<arm>-<suffix>`; `profile-report` reads what they wrote. GPU, as a job. The loggers
slow decode, so a companion's speed is never the arm's, and nothing judges it.

*Engine: Companions.*

- `llama-vulkan`, `llama-next-vulkan`, `llama-fm-vulkan`: `<arm>-perf` (`GGML_VK_PERF_LOGGER`: the time of every node of every graph) and `<arm>-conc`
  (`GGML_VK_PERF_LOGGER_CONCURRENT`: the count of the barrier intervals).
- `strata-q4`, `strata`: `<arm>-timing` (`STRATA_DECODE_TIMING`, `STRATA_DRAFT_LOG`: the split of a window) and `<arm>-stages`
  (`STRATA_VERIFY_PROFILE`: the GPU stages of a window).
- `strata-nemochonk`: `<arm>-timing` (`--step-times 64`: where the time of a drafted step goes) and `<arm>-kprof` (a recorder of every kernel the card
  runs, built on the spot; its records go to `profile/kprof/`). It runs `u2,u5,ccn` unless `--workloads` says others.
- `llama-hip`, `llama-next-hip`, `llama-fm-hip` and `strata-inkling` print nothing of the kind:
  `scripts/overgear skip <slug> profile "<engine> prints no window anatomy"`.

**Before the command (Claude).** Write the arm to profile as `~/.cache/firemine/overgear/<slug>/arms-input/base.json`
([Arm files](../reference/arms.md#arm-files)): copy the object of the baseline's winner from `series/baseline/SERIES.json` (`arms`) and rename it.

**Command.**

```bash
scripts/overgear profile <slug> --arm ~/.cache/firemine/overgear/<slug>/arms-input/base.json
scripts/overgear wait <slug> <job>
scripts/overgear profile-report <slug>
```

`profile` starts its own job: never put it inside `run`. `--workloads w2` profiles another workload than `w1`; one is enough, because the loggers
print every decode graph.

**Expected output.** `created series profile: sweep, order base-perf base-conc`, the job's lines, and the report `profile/PROFILE.md`. For llama.cpp
(the campaign `qwen3-5-4b-mtp-q8-0`, 2026-12-08):

```text
- nodes of the graph: 892; median Total time 7360.6 us over 205 blocks (the block of that time is at line 16803 of the arm's log)
- the cycle the end of the log repeats, in nodes: 32 892 27
- barrier intervals of the concurrent logger: 482

| Entry | Count | Total us | Share |
|---|---|---|---|
| MUL_MAT_VEC q8_0 m=9216 n=1 k=2560 | 64 | 1880.24 | 25.8 % |
| MUL_MAT_ADD MUL_MAT_VEC q8_0 m=2560 n=1 k=9216 | 32 | 1069.76 | 14.7 % |
```

For Strata:

```text
175 windows in 1 request: avg T 1.67, 1.46 tokens per window, 19.49 ms per window, 13.35 ms per token.

| Part | ms per window | Share |
|---|---|---|
| GPU-reach wait | 9.6 | 49.3 % |
| per-layer host + staging | 7.67 + 5.23 | 66.2 % |
| draft | 1.34 | 6.9 % |
| adapt wait + join | 0.03 + 0.0 | 0.1 % |
```

Every key is in [PROFILE.json](../reference/profile.md#profilejson).

**Checks.**

1. **Both companions** end with `arm <name>: done`. A failed one is a line of `warnings`, and the report is made from the other.
2. **Read shares and counts, never tok/s.** The loggers cost llama.cpp about a fifth of its decode speed, and `STRATA_VERIFY_PROFILE` about 9 % with
   some fusions turned off: a different program. Never write a companion's speed as the arm's, or compare it with the baseline
   ([PITFALLS.md](../PITFALLS.md)).
3. **llama.cpp, the graph.** `cycle` is what the end of the log repeats. Without drafts it is one number; with a drafter it is a round, such as
   `[87, 2428, 77]` for one MTP draft: the small graphs are the drafter's, and the largest is the verification graph, which `decode` describes. The
   counts are **nodes** of the logger (a fusion group is one node), not dispatches: do not write them as dispatches.
4. **llama.cpp, the costs.** `top` has the entries that cost most, `by_op` the share of each op, `fused` how many groups each fusion made. The logger
   waits for the GPU after every graph, so no output shows the time of the host.
5. **A llama.cpp model with experts on the CPU** is cut into about 24 graphs a token, and `decode` then describes the **step**, all of them added.
   `off_gpu` is the share of the step's wall time that is not on the card: an estimate of where the time goes, not a speed. A warning
   `no block holds the output head` means that the summary is one split's only.
6. **Strata.** `shares.gpu` is the host waiting for the GPU to reach a layer, `shares.host` the work of the host for each layer and the staging,
   `shares.draft` the drafter, `shares.adapt` the adaptive tier. They overlap: read each on its own and do not add them. The stages come from the
   other companion: read their proportions only. A pause of the driver (`KFD pauses` in the Machine table, [phase 5](05-baseline.md)) inside the
   measured request is not the engine's cost.
7. **`warnings`** is empty or understood. `no graph repeats at least 3 times in the last 30 blocks`: the log held no steady decode: look in
   `engine.log` for `Vulkan Timings:`. `no strata decode timing line`: the timing companion failed, or no request ran a decode window.

**Write in PIANO.md.** Under `## profile`: the two or three largest costs with their shares, what you suspect and which switch of phase 7 would test
it, and what you could not see (the host side of llama.cpp). Then:

```bash
scripts/overgear decide <slug> profile "decode graph 2157 nodes: MUL_MAT_VEC 43 %, MUL_MAT_ID_VEC 13 %; suspect the small kernels and the barriers; test fusions in phase 7"
```

**What follows it: the costs as code jobs.** `scripts/overgear families <slug>` reads the profile and says which costs a code job can go after: for
each family of the engine the figure the profile gives it, the size it acts from, and whether it applies. It changes nothing and takes no GPU.
`families <slug> --make [--only <id>,...]` makes a `patch` job of each family that applies and one batch: a night's work ([Code jobs](code-jobs.md)),
not a step of the phases. A family that the cookbook's recipe found slower is left out unless you name it
([overgear families](../reference/profile.md#overgear-families)).

**If it fails.**

- `overgear: <engine> prints no window anatomy: skip the phase with this reason`: do that. For `strata-inkling` the speed of each request is in
  `arm.json`.
- `series 'profile' exists`: read `PROFILE.md` and `decide`: a profile is not repeated inside the campaign.
- `workload x3 is the exactness probe`: use `w1`, `w2`, `w4`, `w5`, `u2` or `u5`.
- `<engine> cannot run <id> at context <Z>: <why>`, `options: ...`, `config_patch: ...`: edit the arm file, as for `confirm`.
- `the profile series has not finished: <next step>`: run the command it names. `there is no profile series`: run `profile`.
- `the model that drives you (<id>) is this campaign's own model`: drive the campaign from another model ([MODES.md](../MODES.md)).

In the job the failures are those of [phase 5](05-baseline.md). A failed companion cannot be run again inside the series: if the other has what you
need, read the report; else write the failure in `PIANO.md` and `decide`.
