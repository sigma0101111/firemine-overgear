# Trying one idea

## Trying an idea beside a series

What it does: runs one arm of ten minutes, outside a series, beside the figures of an arm that ran, and says `better`, `worse` or `unclear` for each
workload ([overgear explore](../reference/explore.md#overgear-explore)). It sorts out which ideas are worth an hour. **It is no verdict**: nothing is
`faster` here and nothing is adopted. What is `better` goes to one A-B-B-A against the base (`confirm`), which is what judges it.

**Say the limits first.** It holds the GPU for the arm, the engine's start included. It needs a base that ran the same workloads in the same campaign,
and the arm may change neither the model, the quantization, the context nor the K/V type of that base.

```bash
scripts/overgear explore <slug> <arm.json> --against <sid>/<arm> --workloads u2,ccn --name <name>
scripts/overgear wait <slug> <job>
```

`--against` is an arm of a finished series (`baseline/strata-nemochonk`, `avx512p/ncpin1`). The difference must beat the spread between that arm and
its twin (the other arm of its side, or `base2` of `base1`); with no twin the spread is estimated, and `EXPLORE.json` says which was used.

**Expected output.** `explore <name>: <word> (an exploration gives no verdict ...)`, a line for each workload, the notes, and
`file: <campaign>/explore/<name>/EXPLORE.json`.

**Checks.**

1. A `better` is a reason to run an A-B-B-A, never a gain: say it so in `PIANO.md`. `unclear` is the answer to most ideas.
2. Read the notes first. `withheld` says why there is no word: the machine was busy, or another machine than the base's (clocks, kernel).
3. **An `unclear` whose `withheld` begins `N of M answers ended before the token limit ...` is the one that matters most**: that is how a variant
   looks that does not compute the model (one of 2026-12-19 read +24 % and was broken). Its speed counts for nothing: run its numerics.
4. **It stops by itself when it can no longer be `better`**: after a whole workload that reads more than 6 % under the base's lowest arm, the others
   are not run (`unclear: not run: ...`, exit code 0). For their figures explore one alone, or run a series.
5. **An engine that is not the base's is checked first** (a variant of strata-nemochonk): each engine starts once with the same forced answers, and
   `same` of `EXPLORE.json` says how far their distributions are:
   - `far`: the variant does not compute what its base does. No timed arm ran; the sentence says where to look. Fix the variant.
   - `unsure`: the speed stands, but `ncnumerics` comes before any A-B-B-A.
   - `same`: the two engines agree; the numerics still say whether either is right.
   - `not checked: ...`: the engine could not be started that way; only the look at the answers is behind the speed.

   `scripts/overgear same <slug> <arm.json> --against <arm.json>` does this check alone.

**If it fails.** The line you see, then what to do:

- `far: the new engine does not compute the base's distributions ...`: read the sentence, look at the code it names, build again, explore again.
- `the check that the engine computes the base's distributions failed, and no speed was read: ...`: read the `engine.log` under
  `same/<name>/<base|new>/starts/run1/`.
- `overgear: the base <sid>/<arm> has no timed figure of <workload> ...`: name another base or other workloads.
- `overgear: the arm cannot be compared with <sid>/<arm>: K/V type: ...`: the model, the context and the K/V type are the campaign's, not an idea to
  explore. With `effort: ...`, the model was asked to think more in one of the two: explore beside a base that ran since, or run the start again
  first.
- `overgear: explore '<name>' exists: ...`: another name.
- `explore <name>: unclear (...)` with `the arm failed: the model repeats itself without end: ...`: the answers turn in a circle
  ([phase 5](05-baseline.md)). When the base's arm does not, the arm's options or its variant make the engine compute wrongly: write it down, and
  never take them.
- `the arm failed: ...`: read `explore/<name>/engine.log`: an option that the engine does not take is a finding too.
- `the word is withheld: the machine was not quiet when the arm started (...)`, `the arm was disturbed: ...`: run it again under another name when the
  machine is quiet.
- `the word is withheld: the arm was not all on the card, which had room for it: ...`: the engine needs a correction before another try: the clue
  `off-card` has the figures.
- `the word is withheld: machine regime differs: ...`: another program came onto the card or left it, or a setting changed, since the base ran. Put it
  back, or run the start again first.
- `card not free after 300 s: ...`: as for a series ([phase 5](05-baseline.md)), then the same command again.
- `not compared with <sid>/<arm>: engine binary: ...`: the engine was rebuilt since: use a base that ran on this build.
- `answers not compared: <sid>/<arm> ran greedy and <name> sampled: ...`: a note: read the figures as for any exploration.

## Timing one kernel alone

What it does: times one HIP kernel alone, the old one against the new one, at the shapes of the model, and compares both outputs with a reference in
double precision, in minutes and before an engine is built with it ([overgear kernel](../reference/kernels.md#overgear-kernel)). **It is no speed of
the engine** and no verdict: its words are a ratio and `same results`, `other results` or `a wrong bench`. What the engine's step gains is for
`explore` and then a series.

**Say the limits first.** The program is yours to write: copy `overgear/native/kernbench-example.hip`, put the two kernels in it, the model's shapes
(`--set rows=4096 --set k=3072`) and the reference on the CPU. It holds the card for at most 600 s, after a build that does not.

```bash
scripts/overgear kernel <slug> <program.hip> --shapes tokens=1,2,4,8,16
scripts/overgear wait <slug> <job>
```

To make the engine's own kernel the old side, link its build:
`--link <build>/libnemochonk_core.a --cflag=-I<tree>/engine/include --cflag=-DSTRATA_USE_HIP=1 --cflag=-lhipblas`.

**Expected output.** `kernel <name>: <sentence>`: the threshold
(`From tokens=4 up the new kernel takes at least 3 % less time than the old one at every shape measured (...), with the same results.`) or why there
is none, a line for each shape, and `file: <campaign>/kernels/<name>/KERNEL.json`.

**Checks.**

1. **The results first.** `a wrong bench`: the old kernel is far from the reference, so the copy or the reference is not the engine's computation: fix
   the program. `other results`: the new kernel computes something else, and its time says nothing.
2. **Then the ratio.** Under 1.03 it does not reach the line of 3 %. A table whose spread is as large as its ratio says nothing: run it again.
3. The threshold is what a dispatch rule is made of (use the new kernel from 4 tokens up). It speaks of the kernel at the shapes that were timed, not
   of the engine.
4. Then build the engine with the kernel, `explore` it beside the last series, and run one A-B-B-A of what was `better`.

**A Vulkan shader** (`.comp`) is refused here. By hand:
`env $(scripts/firemine engine-env llama-vulkan) <build>/bin/test-backend-ops perf -b Vulkan0 -o <OP>`, on a build of
`scripts/build-llama.sh --tests`. A code job of the families `vk-matvec` and `vk-attention` is timed by overgear itself
([The shader bench of a code job](../reference/kernels.md#the-shader-bench-of-a-code-job),
[The attention bench of a code job](../reference/kernels.md#the-attention-bench-of-a-code-job)). Check the shaders of a build with
`python3 -m overgear.shadervalid <build>/bin` before they run: glslang can write an invalid one, which crashes the driver.

A `patch` code job of strata-nemochonk asks its driver for a kernel bench when the change is a kernel, and its check `kernel-bench` runs it after the
build ([The kernel bench of a code job](../reference/kernels.md#the-kernel-bench-of-a-code-job)).

**If it fails.**

- `hipcc on <program> failed (exit code 1): ...`: read `build.log`; an engine's headers need the `--cflag`s above.
- `bench exited with code 2: kernbench: hipMalloc(...) failed ...`: a call of the HIP runtime failed: read `run.log`.
- `line <n> of what the program printed is not JSON: ...`: write what is not a row to stderr.
- `a kernel is timed on a free card: card not free after ...`: wait for the job that holds it, then `scripts/overgear run <slug> -- kernel-run ...`.
- `kernel '<name>' exists: ...`: another name. `bench did not end in 600 s and was stopped`: fewer or smaller shapes; the reference on the CPU counts.
