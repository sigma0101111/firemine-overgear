# 9. numerics

What it does: judges the changes that alter the answers. Every run is forced through the same text, 24 prompts of the frozen set with a reference's
own continuation (64 tokens each), and prints the distribution it gives the next token at every position. KL20 is how far that distribution is from
the reference's, over the reference's 20 most likely tokens. The gate compares each arm with the base on the same positions; the **floor** is two
correct runs of the same file, and says how much of a difference is noise. What passes is in
[The answer-changing gate](../rules/answers.md#the-answer-changing-gate).

Which command, by the engine of the arm:

| Engine | Command | Reference |
|---|---|---|
| llama.cpp (pinned or a variant) | `numerics` | the file's own run on the CPU, by `ref_tool` |
| strata-q4 (pinned or a variant) | `numerics` | the base arm itself ([below](#strata-q4)) |
| strata-nemochonk | `ncnumerics` | llama.cpp's run of the file on the CPU ([below](#strata-nemochonk)) |
| strata, strata-inkling | none: `numerics for <engine> is not built: the engine has no STRATA_FOLLOW` | the change stays unchecked numerically |

When no adopted candidate alters the answers (every survivor is `bitwise`, or a `rounding` knob whose catalog sentence says KL does not apply, or none
survived), there is nothing to judge: `scripts/overgear skip <slug> numerics "no change alters the answers"`. Never skip it for a strata-nemochonk
arm: `adopt` asks for its record.

**Before the command.**

1. **(Claude)** Build the tool, once and again after every llama.cpp build: `scripts/build-ref-tool.sh llama vulkan` (or `hip`; `llama-next` or
   `llama-fm` in place of `llama` for an engine of those builds). The command refuses a tool that is missing or older than the engine, and prints this
   line.
2. **(Claude)** Write the base arm and the arms as JSON files in `~/.cache/firemine/overgear/<slug>/arms-input/`
   ([Arm files](../reference/arms.md#arm-files)). The base is the baseline's winner: copy its object from `series/baseline/SERIES.json`, `arms`. Each
   arm is the base with one change: copy the survivor's object from `series/screen/SERIES.json`. The names become file names and must differ.
3. A knob whose `numerics` in the catalog is a sentence, not `kl`, is not run here: the sentence says why. Adopt it on the speed verdict alone, and
   write its class in `PIANO.md`.

What an arm can change here: the K/V type (`config_patch` `kv_type`), flash attention, `-ub`, `--n-cpu-moe` and the environment. Any other word of the
command line is refused (`<flag> is not measurable by teacher forcing`): a draft length changes the batches that the target verifies, not the
distribution of the answers, and the exactness probe of phase 7 is its check.

**Command.**

```bash
scripts/overgear numerics <slug> --base ~/.cache/firemine/overgear/<slug>/arms-input/base.json --arm ~/.cache/firemine/overgear/<slug>/arms-input/kvq8.json --arm ~/.cache/firemine/overgear/<slug>/arms-input/ub256.json
scripts/overgear wait <slug> <job>
```

`numerics` checks everything, writes `numerics/PLAN.json` and `numerics/RULES.json` and starts its own job: never put it inside `run`. The job takes
the GPU for the floor and the arms, and for the CPU steps too when the model does not fit in the RAM beside the launcher's. When it was killed or
failed, `scripts/overgear run <slug> -- numerics-run <slug>` goes on: each step writes one file and is skipped when its file exists. A reference that
another plan of the same file made with the engine of now is copied, and the log says so
([overgear numerics-run](../reference/numerics.md#overgear-numerics-run)). To make a step again, **(Claude, with the user's yes: it is a deletion)**
delete its file and the files after it.

A 37 GB file with 60 prompts took about 11 minutes for the CPU reference and 1 to 3 minutes for each GPU run (2026-12-05); a 6 GB one took 1 min 51 s
in all.

**Expected output.** `planned numerics: base <base>, arms <names>`, the job's three lines, then in its log a line for each step
(`numerics: the floor, token by token, on the GPU`, `waiting for the card to be free: 5.48 GB of VRAM in use`: it goes on by itself) and the report
`numerics/NUMERICS.md`. From the campaign `minicpm5-15b-a2-5b-i1-iq3-s` (2026-12-09), whose base had the launcher's K/V cache `q4_0` and whose one arm
had `f16`:

```text
| run | mean KL20 | p95 | top-1 % | confident flips |
|---|---|---|---|---|
| **floor** (the two) | 0.02832 | 0.14283 | 95.01 |  |

`base`: mean KL20 0.11981, p95 0.56367, top-1 88.03 % over 1512 continuation positions, 89 confident flips; against the floor it is **degraded**.

| arm | mean KL20 | ratio | p95 ratio | top-1 points | confident flips, difference (95 % interval) | floor | verdict |
|---|---|---|---|---|---|---|---|
| kvf16 | 0.02820 | 0.235 | 0.245 | +7.21 | -80 (-110 to -52) | within | PASS |
```

An arm that does not pass says why: `FAIL: the mean KL20 is 1.429 times the baseline's (at most 1.1); ...`. The exit code of the job is 0 when every
arm passes, 5 when one does not (the job is recorded `failed`, and the report is written) and 1 on an error.

**Checks.**

1. **The floor.** `floor.top1` in `NUMERICS.json` is above 90 %, and a base with the library's defaults (K/V `f16`) is `within`. If not, the reference
   or the build is wrong, not the arm: read no arm until `ref_tool` is rebuilt, and look at the `device N:` lines of its `.log`, which say which GPU
   it used. A base with a quantized K/V cache is `worse` or `degraded` by that cache: its own cost, not an error. A floor whose top-1 is under 90 %,
   or a base with the floor's own flags that is not `within`, means that the reference or the build is wrong, not the arm.
2. **Each arm**: `pass` and `reasons`. A PASS is "not worse than the base beyond the rules", not "the same answers". Where the arm lies against the
   floor is reported and decides nothing.
3. **An arm that runs a variant its base does not** is judged on five long texts too, and passes only when both paths are `no loss`. A reason that
   begins `not settled: ` carries nothing, and is no failure of the build.
4. **The memory.** `cpu_steps` says where the CPU steps ran (`outside the hold` or `inside the hold`), and the log says why. A guard stops a step when
   the memory runs short, and the next run makes it again: run the phase when the machine is quiet.

**A change claimed exact is probed, then compared.** An engine patch, an environment variable or a variant that no screen probed is checked on the
answers: `scripts/overgear probe <slug> <arm.json> --name <name>`, then `scripts/overgear exact <slug> <baseline series>/<arm> probes/<name>`. The
probe is a job that holds the GPU, and saves six greedy answers of the workload `x3`. The arm it is compared with must have run `x3` too
(`screen/base1` did). `verdict: identical (6 of 6 prompts identical)`, exit code 0: the change is bitwise on these prompts, the numerics phase has
nothing to judge, and `scripts/overgear skip <slug> numerics "bitwise: the x3 probe probes/<name> is identical to <the arm>'s"` closes the phase.
`verdict: differs`, exit code 4: `numerics` judges it. `verdict: not comparable`, or exit code 1, is no answer yet: read the line
([overgear probe](../reference/series.md#overgear-probe)).

**Thinking.** A template with a switch (`enable_thinking`) is asked for thinking off. A model that always thinks (`mode` `forced` in
`numerics/THINKING.json`: Mistral 5 Nano) cannot be asked: its reference runs past the closing marker, up to 1024 tokens of thought and then 64 of
answer, and `NUMERICS.md` scores the thought and the answer as two groups. A thought that has not closed by then is closed by `ref_tool`, and the
report says for how many prompts. The comparison is fair, because every arm is forced through the same text; it says nothing of how a model ends a
thought by itself.

**A variant.** An arm may run a llama.cpp variant (`"variant": "<id>"`: the `c<N>` of a passed [code job](code-jobs.md)). The tool then loads the
variant's libraries; the reference stays the pinned build's, and the floor the base's. A variant that changes a public header gets a `ref_tool` of its
own, compiled from its tree, and is refused only when that does not compile. A batch makes the numerics of a faster variant by itself, in
`<campaign>/numerics-<code id>/`: read its `NUMERICS.md` before the variant is adopted.

## strata-q4

No second program reads its pack, so the engine is its own reference: the base answers the 24 prompts, then every scored run is the same engine made
to write those tokens. A plan of the base and N arms is `3 + N` starts of the engine, in one hold of the GPU. The first scored run of the base is the
reference, its second is the floor.

- Every run is in the **reproducible mode** of [engines/README.md](../../../engines/README.md#how-to-verify-a-change), put under the arm's own words:
  a flag that the arm sets itself is measured with its value, and a change that acts only on what the mode switches off is not exercised. Pin
  `expert_cache` to a number in the base and the arms: the log's `expert cache M slots` must be the same in every run. The number is a condition of
  this measurement: phase 10 is given the arm file that `confirm` took, without it.
- When the base reproduces itself exactly there is no noise, so absolute limits judge: a mean KL20 of at most 0.01 and a top-1 agreement of at least
  97 % (`kl.zero_floor_kl_max`, `kl.zero_floor_top1_min_pct`). A change that is claimed bitwise must read exactly 0 (`bitwise`: `exact`): passing
  inside the limits says only that it is small.
- Those limits are for a change that alters the answers on purpose. On Qwen4-35B-A3B Q8 (2026-12-17) every change in the order of the sums read 0.035
  to 0.039 and 95.6 to 95.9 %, and two correct runs of llama.cpp differ by as much there: the limits fail every change that is not bitwise. What limit
  a model has is the user's to set, with the reason: `--rule kl.zero_floor_kl_max=<x> --rule kl.zero_floor_top1_min_pct=<y> --rule notes="<why>"`.

## strata-nemochonk

The engine of Mistral 5 Nano has a command of its own, and `next` prints it:

```bash
scripts/overgear ncnumerics <slug> --arm <arm.json>
scripts/overgear wait <slug> <job>
scripts/overgear decide <slug> numerics "<what you decided>"
```

Give it the arm that `adopt` will be given: the record is made for its options, and `adopt` takes it only for them. The engine must have firemine's
patches (`scripts/build-strata-nemochonk.sh`), and the tools of `llama-next` must be built (`scripts/build-llama-next.sh --backend hip`,
`scripts/build-ref-tool.sh llama-next hip`): the command refuses with the one to run. It takes about 15 minutes of the CPU for a reference (none when
another check of the file has it) and nine minutes of the card.

It makes the reference with llama.cpp on the CPU at `f16`, and again at the arm's quantized K/V type: the second is the floor, what llama.cpp itself
does with that cache. Then it starts the engine twice and gives it every prompt on two paths: the one that reads and the one that generates, with the
arm's own drafts. A record passes when both paths are within the floor, the confident flips are not above it, and enough rows were judged; a prompt of
34,500 tokens has no reference and is a check of the engine against itself. Every limit is in
[The answer-changing gate](../rules/answers.md#the-answer-changing-gate), every figure in
[overgear ncnumerics](../reference/engine-numerics.md#overgear-ncnumerics).

- **Read `engine-numerics/ENGINE-NUMERICS.md` before you decide**: each path against its floor, the distance of run 2 from run 1 (the engine does not
  repeat itself: read it before a difference between two records), the drafts' windows, the worst rows, and
  `the mean log-probability that the read gives to the text's own next token`, which must not fall past `--kv-init`.
- **A record that did not pass is not a reason to move a limit.** One thing lets `adopt` take a record that failed by its figures alone: the user's
  own words (`adopt --engine-numerics-ok "<the user's words>" --engine-numerics-of <made>`). Tell them the figures against their limits, ask them, and
  quote them: a driver never writes them itself. They are about one record: `<made>` is the time that `ENGINE-NUMERICS.md` prints, and a record that
  was made again needs their words again.
- **To make a record again** (`adopt` said that it was made with other options, by another engine, or with another command line):
  `scripts/overgear ncnumerics <slug> --arm <arm.json> --again "<why>"`. It moves the old directory to `engine-numerics-<n>` and deletes nothing.
  After `decide`, `scripts/overgear reopen <slug> numerics "<why>"` comes first.
- **After an adoption** the phase cannot be made again. Run the check as a trial, `--name <word>`: the same figures, which `adopt` does not take. A
  trial with `--prompts 2` shows that the machinery works.

## The decision and the failures

**Write in PIANO.md.** Under `## numerics`: for each change PASS or FAIL with the ratio, the p95 ratio, the top-1 points and the flips; the floor's
and the base's numbers; the changes that were not run and why ("unchecked numerically: <change>" for strata-inkling). Then:

```bash
scripts/overgear decide <slug> numerics "kvq8 PASS (ratio 1.005, top-1 -0.07 points); ub256 FAIL (mean 1.43 times, p95 1.32 times); floor 0.0199, base within"
```

A FAIL removes the change from the adoption, whatever its speed was.

**If it fails.** The line you see, then what to do. Where the message says what to do, do that.

At the command:

- `numerics for <engine> is not built: the engine has no STRATA_FOLLOW`: for strata-inkling or strata leave the change out of the adoption, or `skip`
  the phase when every change is theirs. For strata-nemochonk run `ncnumerics` and **do not `skip` the phase**: a skipped phase cannot be reopened.
- `arm '<a>': STRATA_FOLLOW_DIR is set by the numerics themselves`: take the variable out of the arm.
- `arm '<a>' differs from the base in --pcie-mode alone, and the reproducible mode runs both at --pcie-frac 0`: give the base and the arm the same
  `--pcie-frac 0.15` in the `extra_args` of their `config_patch`, for this phase only.
- `arm '<a>' runs <e>, the base runs <b>`: one numerics for each backend.
- `ref_tool is missing: rebuild it`, `is older than`: **(Claude)** run the command it prints.
- `<flag> is not measurable by teacher forcing`: take the change out of the arm, or leave it to the probe of phase 7.
- `K/V type <t> is not one ref_tool takes`, `arm name '<n>' is used twice`: correct the arm file.
- `PLAN.json exists: numerics is planned once`: `scripts/overgear run <slug> -- numerics-run <slug>` continues it.
- `the model that drives you (<id>) is this campaign's own model`: drive the campaign from another model ([MODES.md](../MODES.md)).
- `kl.max_ratio ... differ(s) from the defaults and the rules say no reason`: the user decides the limit; give the reason with `--rule notes="..."`.

In the job:

- `the ids would not be what the model sees`: stop and report. The numbers would score a text that the model never sees; look at
  `numerics/ids.jsonl.log` and the template.
- `the reference's continuation starts with <think> ... although the request turned thinking off`: stop and report the model and its template.
- `THINKING.json is missing`, or `the reference's thought has no [/THINK]`: the files are from an older overgear. **(Claude, with the user's yes: a
  deletion)** delete `ids.jsonl` (in the first case), `ref-gen.tsv`, `ref.tsv` and what was made from them, and run the job again.
- `its ubatch (N) and the base's (M) are both at least as long as the longest prompt`, or
  `need a prompt of L tokens to be told apart, which does not fit ref_tool's context`: the change is invisible to these prompts. Do not measure this
  arm here.
- `the reference wrote an empty continuation (the model ended at once)`: the prompt is no input for this model: report it.
- `<file>: stopped by the memory guard: ...`: free the memory, then run the job again: it makes only the step that is missing.
- `ref_tool exited with code N`: 2 an unknown option, 3 no GPU matches `--gpu-match 7900`, 4 the model did not load, 5 no context, 6 a decode failed.
  Read the log and run the job again.
- `the ids server exited with code N before it was ready`, `was not ready after 1800 s`: read `numerics/ids.jsonl.log`.
- `Il motore <whose> non parte ...: <what is missing>.`: a system update took a part from under an engine, and no arm is at fault. Tell the user the
  sentence, [mend the engine](mend.md), then run the job again.
- `changed since intake`, `changed since the plan was made`: restore the file; a new campaign if the model really changed.
- `changed since the run began: <files> of <directory> were made by another engine than the one that is there now`, or
  `has <files> and no ENGINE.json`: move the directory away (nothing is deleted) and plan the numerics again with the printed command.
- `rules changed after the first arm`: restore `numerics/RULES.json`.
- `card not free after ...`: another engine holds the GPU: as for a series ([phase 5](05-baseline.md)).
- `<run>: the engine run failed: <reason> (<path>)` (strata-q4): read `arms/<run>/arm.json` (`failed`, `log_tail`) and the engine's log beside it,
  then run the job again: only that run is made again.
- `position <n> follows position <m>`, `tokens in the dump, <b> in <run>` (strata-q4): the rows are not those of the forced text. Do not read the arm;
  report it with the files.
