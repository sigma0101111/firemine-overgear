# Kernel benches and expert traces

## overgear kernel

```
scripts/overgear kernel <slug> <program> [--shapes <axis>=<n,n,...>] [--link <file>] [--cflag=<word>] [--name <name>]
```

Times one kernel alone, the old one against the new one, and checks both against a reference (`overgear.kernel`): minutes, where a build and a load
take tens of them. It checks everything before the card is asked for, then starts the job `kernel-run`.

- `<program>`: a HIP program (`.hip` or `.cpp`) made from `overgear/native/kernbench.hpp`. Copy `overgear/native/kernbench-example.hip` and replace
  the two kernels and the reference in double precision.
- `--shapes <axis>=<n,n,...>`: the shapes to time (`tokens=1,2,4,8`). Take those that the profile names, not round ones.
- `--link <file>` (repeatable): an object or an archive, for example the engine's library, whose kernels are then the old side. `--cflag=<word>`
  (repeatable): one word for the compiler, with the equals sign.
- `--name`: a new directory under `<campaign>/kernels/`; default the program's name.

It is built with the `hipcc` of `config["rocm_path"]` for the card's gfx name.

**A shader (`.comp`) is not timed here**: `overgear: <program> is a shader, and shaders are not timed here: ...`. llama.cpp's own
`test-backend-ops perf -b <backend> -o <OP>` does it, by hand (`scripts/build-llama.sh --tests`), and the check `shader-bench` of a code job (below).
Of that program overgear runs the `test` mode, for right answers (`backend-ops-pinned-cases` in `overgear/families/llama-vulkan.json`).
`overgear exact` compares an engine's answers and runs no operator.

Refused, exit code 1, with no job: the driver is the campaign's own model; the program or a `--link` is not there; shapes that are none; no `hipcc` or
no GPU; a name that exists.

## overgear kernel-run

```
scripts/overgear kernel-run <slug> <program> --name <name> [--shapes <axis>=<n,n,...>] [--link <file>] [--cflag=<word>]
```

The job of `kernel`. It builds the program outside the hold (two steps, each at most 1800 s, in `build.log`), then holds the GPU as a series does,
waits for a free card and runs it for at most 600 s (`overgear.kernel.RUN_TIMEOUT_S`; `run.log`). **A kernel alone is no speed of the engine**
(`overgear.kernel.NOTE`): an exploration and then a series say what the engine gains.

- The **ratio** of a shape is the old median over the new one. The new kernel takes 3 % less time when its median is 97 % of the old one's or less.
- **`same results`**: the new kernel is at most twice as far from the reference as the old one, or within the program's own tolerance, which counts
  for 1 % of the largest |reference| at most (`overgear.kernel.TOLERANCE_CAP`). Else **`other results`**, and the time says nothing.
- **`a wrong bench`**: the old kernel itself is 10 % of the largest |reference| or more away (`overgear.kernel.OLD_FAR`; any distance on one that is
  all zeros). The copy of the old kernel or the reference is not the engine's computation: fix the bench.
- A shape **counts** when it takes 3 % less time with the same results. The **threshold** is the smallest shape from which every one counts.

Exit code 0 is a bench that ran, whatever the table says; 1 is a build, a program, a line or a card that failed, with no `KERNEL.json`. One that has
its `KERNEL.json` is not run again.

## Files of a kernel bench

`<campaign>/kernels/<name>/`: `program.<ext>`, `bench.o`, `bench`, `build.log`, `run.log`, `KERNEL.json` and `KERNEL.md` (the same in words). The keys
of `KERNEL.json`:

- `name`, `slug` (`null` for a check of a code job), `at`, `axis`.
- `program`: `path`, `sha256`, `kernbench_sha256`. `build`: `compiler`, `arch`, `argv`, `seconds`. `run`: `argv`, `shapes`, `seconds`.
- `rows`: for each shape `value`, `shape`, `old` and `new` (`median_us`, `min_us`, `max_us`, `spread`, `runs`, `inner`, `tflops`, `gbps`), `old_error`
  and `new_error` (`max_abs`, `max_rel`), `identical`, `ref_max`, `tolerance`, and the judgement: `ratio`, `gain`, `results` (`same results`,
  `other results` or `a wrong bench`) and `counts`.
- `threshold`: `null`, or `axis`, `value`, `sentence`. `says`: the sentence of the whole. `note`: what a kernel alone is. `machine_state`: clocks,
  power and link at the run. `notes`.

### The line of a shape

The program prints one JSON object on a line for each shape, and nothing else on stdout:

- `shape`: `{axis: value}`, one axis.
- `old`, `new`: `median_us` (of one launch; old and new alternate, 3 samples of each are warm-up and 15 are timed), `min_us`, `max_us`, `spread` (the
  range over the median), `runs`, `inner` (launches in a sample), `tflops`, `gbps` (`null` unless the program told the work).
- `old_error`, `new_error`: the largest distance from the reference, `max_abs` and `max_rel`; `null` when not finite. `between`: old against new, with
  `identical`. `ref_max`; `tolerance`.

Its options: `--shapes <axis>=a,b,c`, `--runs N`, `--warmup N`, `--inner N`, `--seed N`, `--set name=value` (the model's own sizes).

### The kernel bench of a code job

A `patch` job for an engine of `overgear.kernel.ENGINE_BENCH` (strata-nemochonk) has the check `kernel-bench`. The driver may run no program: it
writes `overgear-kernbench/bench.hip` in its tree, from the header and the example that are in `<job>/checks/kernel-bench/`. After the build the check
runs `python3 -m overgear.kernel <tree>/overgear-kernbench/bench.hip --out {out}`:

- With no such file it passes and says so (`no kernel bench at <path>: ...`), exit code 0.
- With one: exit code 0 when no shape is wrong, 1 when one has other results or is a wrong bench, 2 when it cannot build or run.
- For a cure with `"faster": true` ([a findings table](findings.md#a-findings-table)) the exit code is 1 also when no shape counts:
  `no shape where the new kernel takes 3 % less time than the old one`.

The bench is in the job's diff; whether it stays there is the user's call. The kernels of another family are timed by hand with
`scripts/overgear kernel`.

### The shader bench of a code job

A job of the family `vk-matvec` has the check `shader-bench` (`overgear.shaderbench`): the matrix products alone, the base's build against the
change's, before a series of an hour.

- The shapes are the products of a decode step in the profile (`mul_mat_shapes`), each with its count, timed with `test-backend-ops perf` in four
  processes: base, change, change, base. Each is timed at its own size and at 200 MB, so that the card's cache does not hide the memory, and the
  longer time counts.
- `overgear/native/products.cpp` measures the errors against double precision. A product **is rounded by the change** when its error is more than
  twice the base's and over 1e-6; it must then save 1 % of the time of the step's products by itself, or the table says to keep the kernel of the base
  for it.
- Exit code 0 when the products of a step take at least 3 % less time, by more than the two runs of a side differ; 1 when they do not, or one is
  rounded for too little; 2 when a build cannot be measured. It is a took-effect check: on the unchanged base it must say 1.
- `SHADERBENCH.json` keeps the four runs, and for each row `error`, `saves_percent` and `rounds`. Expert products (`MUL_MAT_ID`) are not timed.

### The attention bench of a code job

A job of the family `vk-attention` has the check `attention-bench` (`overgear.attentionbench`), made the same way: the nodes of attention of the step
at the longest text (`attention_shapes`), and with a count of 0 the shapes of other models (`OTHERS`), because the shader is one for every model.
`overgear/native/attention.cpp` gives each node its own K/V, so that it comes from the card's memory.

Exit code 0 when the attention of a step takes at least 5 % less time, no shape takes 6 % more, and none is more than 1.25 times as far from the exact
result; 1 when one of them is not so; 2 when a build cannot be measured. `ATTENTIONBENCH.json` keeps the times. Half a minute.

## overgear experts

```
scripts/overgear experts trace <slug> <arm-file> --name <name> [--workloads u2,u5,ccn] [--variant <id>]
scripts/overgear experts trace-run <slug> <arm-file> <name> [--workloads u2,u5,ccn] [--variant <id>]
scripts/overgear experts simulate <trace> [--out <dir>] [--slots <n>] [--move-cost <x>] [--chunk-moves <n>] [--python]
```

Which experts of a strata-nemochonk engine hold the card's memory is a rule, and what a rule saves is read from a recording of the experts that a real
run asked for (`overgear.experts`).

- `trace <slug> <arm-file> --name <name>` starts the job `experts trace-run`: the arm with `--expert-trace` (a patch of firemine's). Refused: an arm
  of another engine, one that has the flag already, a name that exists.
- `trace-run` holds the GPU, runs the arm and leaves `<campaign>/experts/<name>/expert.trace`: a trace that is there is whole. An arm that failed, or
  whose engine does not know the flag, is exit code 1.
- `simulate <trace>` replays it with no engine and writes `SIM.md` and `SIM.json` ([SIM.json](series.md#simjson)) beside it, or in `--out`. It holds
  the GPU lock for some seconds. A long trace is run by `overgear/native/expsim.cpp`; `--python` does without a compiler.
  - `--slots <n>`: slots a layer (the trace's own by default). `--move-cost <x>`: what a move costs in cold experts (3). `--chunk-moves <n>`: moves of
    a layer in a prompt chunk (12).
  - The rules (`overgear.experts.default_rules`): `lru promote N` (the engine's own), `never moves`, `heat <half> x<times> +<more>` (each use counts
    one and halves after `half` rows; the hottest one without a slot moves in when it is hotter than the coldest slot by that much), and
    `lru promote 8 stamped` (the engine's own as its code reads).
  - **The figure** is the cold experts a step plus the moves times their cost. It is a simulation: it ranks the rules and judges none.
  - **The ceiling** (`overgear.experts.ceiling_rules`) is a rule that knows the next rows, which no engine can: the most that a better rule could
    save. `improve` closes this cure when that is under 15 %.

Exit code 0, 1 for a refusal or an error, 2 for a mistake in the command line.
