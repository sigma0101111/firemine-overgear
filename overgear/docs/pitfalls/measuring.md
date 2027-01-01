# Pitfalls: how a speed is measured

## Frozen prompts flatter code by about 25 %

- **Symptom.** A code prompt that is repeated makes the expert cache and the page cache optimistic (hit rates up to 98 %). A RAM mode looked 9.5 %
  slower on the frozen prompt and was 15.7 % to 20.0 % faster on ten prompts that the engine had not seen.
- **Date.** 2026-12-05
- **Guard.** The unseen rotations `u2` (prose) and `u5` (code) send ten different prompts, one request each (`overgear.workloads.WORKLOADS`). They are
  the judge: name them in `confirm` and decide on them.

## The timing counters cost nothing, and one bad arm looked like their cost

- **Symptom.** The one arm without `STRATA_DECODE_TIMING` ran at half the speed of the arms with it, and was read as "the counters cost half". It was
  disturbed by other work on the CPU; run again it was inside the spread of the others.
- **Date.** 2026-12-05
- **Guard.** A verdict needs two arms on each side (`overgear.stats.verdict`), and an arm on a busy machine is `DISTURBED` and run again once
  (`overgear.gate.quiet`, `overgear.series.run_again`). Repeat an arm before you explain it. The counters are safe to use.

## An engine that the ROCm runtime aborts is not a bad engine

- **Symptom.** An engine on HIP dies in the middle of a request with SIGABRT, and its log ends with
  `stl_vector.h:1253: ... Assertion '__n < this->size()' failed` for a vector of `long unsigned int`. The arm is `failed` and the series has no word.
  The change under test looks guilty.
- **Date.** 2026-11-12 (Strata), 2026-12-30 (Nano, series `kernels9d`)
- **Cause.** ROCr 7.2.4 reads its own copy ring out of range ([the ROCr
  abort](../../../docs/amd-rdna3.md#strata-speed-and-gpu-queue-evictions-2026-11-1011)). It strikes at random, with the old engine too.
- **Guard.** `overgear.arms.runtime_aborted` knows the line, and `overgear.series.run_again` runs the arm again once. Do not look for the fault in the
  patch before the same arm has died twice.

## Warm-up runs are not timed

- **Symptom.** The first requests of a fresh engine run cold: one arm's `w1` went from 87 to 140 tok/s over its runs. The first `u2` of a fresh
  `strata-q4` engine ran 15 % under its arm's median, the first `u5` 19 %, the first `cc` 21 %.
- **Date.** 2026-10-26
- **Guard.** `overgear.workloads.plan_requests` sends `warmup` (1) untimed request before every workload but `w4`, whose first request is there to
  read the long prompt. Do not set `warmup` to 0.

## A repeated prompt hits the engine's prompt cache

- **Symptom.** `w4`, a prompt of 91,380 tokens, is sent three times. The first run read it at 2,657 tok/s; the other two hit the cache, read 1 token,
  and the engine printed a "prompt speed" of 28 to 34 tok/s. A median over the three would have reported about 30. Decode is not affected.
- **Date.** 2026-12-06
- **Guard.** `overgear.seriesresult.prompt_reading` takes the prompt speed only from cold reads of 1,024 tokens or more
  (`overgear.arms.COLD_READ_TOKENS`, `overgear.arms.read_of`). In a normal baseline that is one read for each arm: never average it with a hit, and do
  not read one speed as a range.

## The old arm that runs last drifts below the one that runs first

- **Symptom.** In every A-B-B-A of the first campaign the old arm that ran first was above the one that ran last, by about 0.5 %, also when all four
  arms were the same configuration. The cause was not looked for.
- **Date.** 2026-12-06
- **Guard.** `overgear.series.create` runs the old arm at both ends, so a linear drift cancels, and `overgear.stats.verdict` asks for more than the
  old arm gap and more than 3 %. Do not compare an arm with an arm of another series.

## The first arm of a series reads the model file from the disk

- **Symptom.** The first arm was `ready in 16.5 s`, the others `in 1.5 s`: its file was not in the page cache, because a start of a large model of the
  launcher drops the page cache of every registered file. Decode is slower too, also for a model in VRAM, because llama.cpp reads some tensors from
  the mapped file: with a cold cache an arm gave `u2` 141.6 tok/s where its twins gave 164.0 to 167.5.
- **Date.** 2026-12-06
- **Guard.** `overgear.arms.run_arm` reads the files of a llama.cpp launch through before the engine starts (`overgear.gate.warm_model_cache`,
  `warm_s` of `arm.json`). A Strata arm is not warmed: its first `ready s` shows the read of the disk.

## The first arm of a series ran 10 to 13 % slower

- **Symptom.** In both series of an exams run the first arm decoded 10 to 13 % slower than the last, with the same binary and command line, and no
  recorded figure explained it. The cause was the page cache (the entry above).
- **Date.** 2026-12-09
- **Guard.** `overgear.gate.warm_model_cache` removes that cause, `overgear.gate.quiet` also reads the card, and `arm.json` `gpu` records its clocks,
  temperature and power. A first arm that is slower with a warm cache and a quiet card is neither: look at `sclk MHz` and `junction max °C` before you
  call it noise.

## An arm was DISTURBED by the tail of its own warm-up read

- **Symptom.** Two arms of a model of 217 GiB were `DISTURBED` with nothing else running: the quiet sample came right after the read of the files,
  while the file system was still finishing it.
- **Date.** 2026-12-17
- **Guard.** `overgear.arms.run_arm` samples again until a sample is quiet or 60 s have passed (`settle_s`). Read `quiet_before.top` and `settle_s`
  before you blame the warm-up.

## The loggers slow decode by a fifth

- **Symptom.** With llama.cpp's perf logger the same request ran at 211.7 to 219.7 tok/s in place of 272.6 (-19 to -22 %). Strata's
  `STRATA_VERIFY_PROFILE` costs about 9 % and turns several fusions off. A profile read as a speed looks like a regression.
- **Date.** 2026-12-06
- **Guard.** `overgear.profile.report` gives shares and counts with a note, and no verdict reads a companion's speed. Do not copy one into `PIANO.md`:
  speeds come from the arm without a logger.

## A prompt's time counted in a decode step

- **Symptom.** A log of step times added the waits of a prompt that was read between two drafted steps to the decode window: 19 of 37 windows had
  waits longer than the part they belong to, and the mean said that a decode step waits 80 ms for the card.
- **Date.** 2026-12-19
- **Guard.** `overgear.nemoprofile.holds_prompt` leaves such windows out and `overgear.nemoprofile.step_summary` counts them. A part that is faster
  than its floor is an error of the figures, never "no room" (`overgear.findings.parts`).

## An arm that the hold refused stopped the whole series

- **Symptom.** A candidate that did not fit the memory was kept with a warning, because the card was taken when the series was planned. Inside the
  hold it was refused, the job ended, and every resume was refused the same way: the phase could never be decided.
- **Date.** 2026-12-07
- **Guard.** `overgear.series.run` makes such an arm a failed arm (`refused before the engine started: ...`) and goes on, and
  `overgear.phases.check_arms` plans on the memory as it will be after the hand-over. Read the `left out:` and `FAILED:` lines of a screen.

## A burst of other programs was blamed for requests that had ended before it

- **Symptom.** Three `cc` requests ran 14 to 18 % slower than in the twin arm, and other programs had used 21.1 cores for some 14 s: the two were put
  together. The logs show that the requests had ended minutes before. Their verify steps a second were the twin's; what fell was the share of accepted
  drafts, because the answers had parted.
- **Date.** 2026-12-22
- **Guard.** `cpu_others.requests` of `arm.json` names the requests that ran in the burst, and the job log says them (`overgear.arms.burst`). Before
  you write that one thing slowed another, see that they were at the same time, and that the steps a second fell and not only the tokens.

## Three rounds of single runs were read while another job ran its tests

- **Symptom.** Six variants of an engine with experts on the CPU were compared by one run each while an agent ran test suites on the same cores. Each
  fall was given a cause in the code; on a quiet machine all were equal.
- **Date.** 2026-12-28
- **Guard.** An arm says what other programs used (`overgear.arms.burst`); a script outside overgear says nothing. Measure with an arm, also for a
  first look, and start no tests beside it.

## Every version of a patch read at one speed: the script had lost a variable

- **Symptom.** Four versions of an engine that copies experts to the card read a prompt in 82 to 83 s each. The script that started them lacked
  `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`, which the launcher sets: on the compute queue this card copies from the RAM at 8.8 GB/s, on the universal queue at
  24, and the copy hid all the rest.
- **Date.** 2026-12-29
- **Guard.** An arm starts the engine with the launcher's own variables (`overgear.arms`); a script of yours takes them from
  `scripts/firemine engine-env`. When several versions give the same time, look for the part that none of them touches.

## One run of each build, in order, read five shapes 12 to 14 % slower that were not

- **Symptom.** A new shader was timed after the old one, once each, and five shapes looked 12 to 14 % slower. In the order old, new, new, old they
  were equal within 1 %.
- **Date.** 2026-12-30
- **Guard.** Every bench of two builds runs base, change, change, base (`overgear.shaderbench.ORDER`). A time by hand has the same order, also when it
  takes seconds.

## Both builds ran the same libraries, and the bench said that they were equal

- **Symptom.** A script had exported the `LD_LIBRARY_PATH` of the new build. The variable comes before the path that is written in a program, so the
  old build's program loaded the new libraries, and every shape was equal within 1 %.
- **Date.** 2026-12-30
- **Guard.** `overgear.shaderbench` and `overgear.attentionbench` set the variable to each build's own directory. Two builds that are equal where one
  was faster an hour before have run the same code: look with `LD_DEBUG=libs` before anything else.

## The replay of a trace promised a gain, and the engine did not give it

- **Symptom.** A rule that skips useless calls of a drafter was replayed on a trace of 2,500 steps, with one half of the texts kept aside: +1 to
  +2 % in prose. In the engine the same texts ran at 12.00 tok/s with the rule and at 12.08 without it.
- **Date.** 2027-01-01
- **Guard.** `overgear.stats.verdict` alone calls a change faster, on the arms of a series. A replay gives each kind of step one mean cost, and
  what it compares is smaller than what that leaves out: it says which rule to try first. The one run of each build that followed was no better: it read
  +3 % for a patch in a model whose series then showed nothing. The times of the same trace did show a cost that was worth a patch: a graph built again at
  each step.

## A cache that lost on the old disk was left alone on a disk eleven times faster

- **Symptom.** The expert cache of a model that is read from the disk lost on the SATA disk, in December 2026. The model moved to the NVMe disk, and
  four pairs of single runs made there by hand all favoured the cache, but they were in no recipe and in no document: it passed for a thing that loses
  until the figures of another program asked why.
- **Date.** 2027-01-01
- **Guard.** A recipe keeps the conditions that it closed a lever under (`closed_under`), and `overgear.conditions.changed` opens it again: the screen
  and the loop ask for it, and `overgear.outdated` lists it. Runs by hand go beside it with `scripts/overgear cookbook single`.
