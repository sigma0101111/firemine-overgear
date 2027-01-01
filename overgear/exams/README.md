# Exams

An exam is a code job whose answer is a patch firemine already has. The driver (the brain, or Claude) is given what the patch's author wrote
about it, and asked to make the patch again; overgear grades the result with checks that need no model. A driver's score on the exams is
what decides which driver a kind of job is given first (`config["overgear"]["drivers"]`). The schema is explained here in prose, the commands and
the files a run leaves in [Exam files](../docs/reference/exams.md#exam-files), the code in `overgear/exams.py`.

One exam is one file, `<id>.json`, in this directory, and the patches that it brings (the old version that a port starts from, the wrong patches) in the directory `<id>/` beside it. The id is lowercase letters
and digits separated by single dashes (it names the variants `<id>-base` and `<id>-answer` and the series `exam-<id>`). The file holds these keys and no
other; only `goal` and `wrong` may be left out.

| Key | What it is |
|---|---|
| `id` | the file's name without `.json` |
| `kind` | `patch` (a patch that is made from its description) or `port` (a patch that existed before a pin moved and is carried onto the new pin) |
| `family` | the engine family: `llama`, `strata` or `strata-q4` (`overgear.trees.FAMILIES`) |
| `flavour` | llama.cpp's backend, `vulkan` or `hip`; `null` for the other families |
| `base_patches` | the names of the family's patches applied, in order, before the answer: the tree the driver starts from. It holds every patch the answer depends on, and none that comes after it |
| `answer` | the patch itself, from the repository root: `scripts/<family>-patches/<file>.patch`. It must be a file of the family's patch directory, and not one of `base_patches` |
| `change` | `null` for a `patch` exam. For a `port` exam the name of a patch file in `<id>/`: the old version of the patch, as it was before the pin moved. It is given to the driver as the change to port (the hunks that do not apply are in its task) |
| `goal` | optional, for a `patch` exam: what the driver is told, in place of the message of the answer ([The goal](#the-goal)) |
| `files_hint` | the files the answer modifies, as the driver's starting point. Never one the answer creates: a new file's name would give its design away. So each is a file of the base tree |
| `checks` | the checks that grade the result ([A check](../docs/reference/code-jobs.md#a-check)): at least one has `took_effect`, which must fail on the base and pass on the answer, with the exit code of its `base_exit` when it names one. A check that fails on the base and passes on the answer is a took-effect check: the runner's precheck on the base (`overgear.batch._Run.precheck`) requires every other check to pass there, and refuses a job whose check does not. A check that needs the GPU has `gpu: true` |
| `wrong` | optional: names of patch files in `<id>/`, each a mistake that some check must fail for ([Wrong patches](#wrong-patches)). An exam written today has one for each trap of its answer; [the first ones](#the-first-exams) have none |
| `speed` | `null`, or the speed grade: `{"model_id", "engine", "options", "config_patch", "context", "workloads"}`. `model_id` is a registered model, `engine` and `options` and `config_patch` are the arm's (as in an arm file), `context` is the campaign's context in tokens (`options.max_context` is set to it unless `options` names it), and `workloads` are the workloads of the A-B-B-A of the driver's variant against the answer's. An exam whose answer is not about speed has no speed grade, and neither has one whose answer no installed model exercises |
| `verified` | `null` until `overgear exams verify <id>` has proved the exam, then `{"date", "base_variant_sha256", "answer_variant_sha256", "exam_sha256"}`: the day, the identity (`overgear.variants`) of the two variants that were checked, and the sha256 of the exam file without this key (with the text of its wrong patches). An exam whose file or whose variants are no longer those does not run: edit an exam, and `verify` it again |

## The goal

The driver is told the answer's mail header and nothing else of it: the `Subject:` (without `[PATCH n/m]`) and the message body up to the first
line of three dashes, as `git format-patch` writes them. Never the diff. For a `port` exam it is the header of the old version of the patch, and the driver has the whole old
version. A patch whose message says too little to make it again is a bad exam: the message is what the author would have told a colleague.

A message that says too much is a bad exam too. An author writes what was done: the function that is called, the condition, the object and its strides. A driver that is told
all of it only has to put it in its place, and passes an exam that says nothing of the jobs where nobody writes the condition down. Such an exam has a `goal` of its own: what
is wrong today, what must be true after the change, what must not change, and the names that the checks use (a variable, an option). It does not say where, how, or which
condition; `tests/overgear/test_exam_catalog.py` refuses a goal that names what the answer's lines write.

## Wrong patches

An exam that cannot tell a right patch from a wrong one is worse than none: it grades, and its grade gives the driver real jobs. A took-effect check that fails on the base
shows that doing nothing is seen; it does not show that doing it wrong is. So an exam names its `wrong` patches: a file for each mistake that a driver could make and that looks
right, the first of them the trap of the answer (a condition left out, a page left unaligned, a half of a view at the wrong offset). A file is a few words that say the mistake
and then a diff on the tree of the answer. `exams verify` builds the answer with each of them on it (`<id>-wrong-<name>`) and runs the checks until one fails, first the ones that
do not need the GPU. When none fails the exam is not verified. The driver never sees these files.

## Writing an exam

1. Pick a patch of `scripts/*-patches` that is self-contained: its base (the pin and the patches before it) must build without the ones after it.
2. Write the checks. One of them must tell that the change took effect: it fails on the base and passes on the answer (a count of kernel launches,
   a line of the log, a flag that the engine now understands). Checks that need the GPU say so. A check names the repository's own tools with
   `{repo}` (its root) and never with an absolute path, and lists their files in `sources`, so that the driver can read what judges it. A check of a llama.cpp variant
   has the card and the queue of the launcher's engine by itself (`overgear.checks._build_env`). A took-effect check that measures names what it reads on the base (`base_exit`, `base_stdout_matches`), so that a base where nothing was measured is not taken for a failure.
   Three traps. A program must not be built into the `{bin}` of a llama.cpp variant: every file there is the variant's identity, and one more makes it "changed since it was built" (`overgear/native/llama_program.sh`
   compiles into `{out}`). A driver may only add lines to what judges a change (`overgear.codejudge._judge_edits`: `tests/`, llama.cpp's CPU backend, Strata's test programs), so an answer that changes a line there is no exam.
   And **a check of the numbers needs one side that the change cannot touch**. `test-backend-ops -b CPU` compares the CPU backend with itself; a changed model graph is the same graph on the CPU and on the card.
   Both pass whatever the change broke. The card is the other side of a change to the CPU backend and the CPU of a change to a shader; for a change to a graph it is the base's own build (`{base_bin}`, `{base_tree}`).
3. Write the wrong patches, and ask of each which check fails for it: a mistake that no check sees asks for another check. Make them from the tree of the answer
   (`<lab root>/variants/<id>-answer/tree` after a first `verify`): edit, `git diff`, and put the words before the diff.
4. Write the file, with `verified: null`, and its `goal` when the message of the answer tells how.
5. `scripts/overgear exams verify <id>` builds the base, the answer and the answer with each wrong patch, runs the checks inside one hold of the GPU, writes `verified` and deletes the wrong builds.
   It refuses, naming each check and the rule it broke, when a took-effect check passes on the base or the answer fails a check, when no check fails for a wrong patch, and, for a `port`
   exam, when the old version of the patch applies cleanly to the base (`git apply --check`): a patch that needs no change to the new pin is not a port.
6. `scripts/overgear exams run --driver local` (or `claude`) makes the code jobs, the campaigns of the speed grades and the batch, and starts the
   batch's runner; `scripts/overgear exams report <run>` writes the grades.

## When an exam cannot run

An exam names installed models, in a check (`{model:<id>}`) and in its speed grade, and the user deletes models; an edit or a pin bump makes its record old. `exams run` refuses to start while one of the
exams that it is asked for cannot run. With `--usable-only` it starts with the others:

- an exam whose check needs a model that is gone, or that is not verified as it is now, is left out, and the report says which and why;
- an exam whose speed model is gone runs its checks and has no series, and so does one whose speed model is larger than the card and the RAM, because its series would take hours. Its grade is 2 at most,
  and the report says `speed not measured`.

`--model <id>` grades a registered model that is not the brain: every session of the run is on it.

## The first exams

Each line gives the kind and the patches it stands for (`ROWS` of `tests/overgear/test_exam_catalog.py`), what the driver is asked for, and the mechanism of the took-effect check
and why it fails on the base. The checks read the engine's own reporting and tests, as of the pin llama.cpp `1579b025`. The variants are built
with `--tests`, which makes `{bin}/test-backend-ops`; their Vulkan checks also set `DRI_PRIME` to `{vulkan_device}`,
the launcher's own selector of its GPU (`firemine.engines.vulkan_device_of`), which the runner gives every check now: the lines stay because an exam whose file changes has to be verified again, on the card.

These four are what is left of the eight exams of 2026-12-09, which the run `e1` graded
([amd-rdna3.md](../../docs/amd-rdna3.md#overgears-exams-of-the-local-brain-2026-12-09)). The two models that the eight were written for are deleted. On
2026-12-22 the four with a check that loads one of them were removed (`qwen4exp-gate-view`, `strata-dump-ref-prompts`, `strata-hip-fewer-launches` and
`strata-q8h-dense-port`). The checks of the four that stay load no model, and their speed grades measure an installed one:
`huihui-qwen3-5-4b-abliterated-q8-0-be63b8` on `llama-vulkan` at the context 262144, on the workloads `u2` and `u5`, and `w4` when the change touches the
path of a long prompt. The graph of its linear-attention layers has the nodes that the answers change, as each line says. The edit set `verified` to
`null`: each has to be verified again.

- `llama-gdn-cache-port` (port, llama.cpp): patch 0003 (the gated delta net writes its state straight into the recurrent cache) from its old
  version onto the pin `1579b025`; 7 of the old version's 17 hunks are rejected there (upstream's replay left one state slot where the old
  patch kept K snapshots). Took-effect `gdn-cache-cpy-gone`: `GGML_VK_PERF_LOGGER=1` on upstream's `GATED_DELTA_NET_CACHE_FUSION` cases that the
  fusion takes. On the base the pinned Vulkan backend has no such fusion, so the `CPY` of the state is dispatched and the log has `CPY:` lines; the
  fused gated delta net swallows it and the log has none. In the speed model each linear-attention layer copies its state so at every token.
- `vk-rms-norm-scale` (patch, Vulkan fusion; row 0004/0005/0012): patch 0005, RMS_NORM and SCALE in one dispatch. Took-effect `scale-dispatch-gone`:
  the perf logger on upstream's `RMS_NORM_SCALE` cases; the base dispatches the `SCALE`, so the log has `SCALE:` lines, and the fused norm applies the
  scale itself and leaves none. In the speed model the pair is the L2 norm of Q and that of K (`build_gdn_l2_norm`).
- `vk-unary-mul-strided` (patch, Vulkan fusion; it stands in the row of 0020/0021): patch 0012, UNARY and MUL fuse for an input whose rows are
  contiguous and whose tokens are strided. Patches 0020 and 0021 have no check: what they save, a `quantize_q8_1` dispatch and its barrier, is inside
  the mat-vec's node, which the perf logger, the sync logger and `test-backend-ops` do not see, and they have no case, label or switch of their own.
  Took-effect `mul-dispatch-gone`: the perf logger on upstream's `SILU_MUL` case `layout=strided_dim1`, which the pin says must not fuse; on the base
  the `MUL:` is dispatched, with the change the pair is one dispatch and the log has no `MUL:` line. It has no speed grade: the pair of one token is one
  dispatch on the base too, and the speed model has no drafts, so it decodes one token at a time.
- `vk-gdn-gate` (patch, Vulkan fusion; row 0028/0030): patch 0030, the gate of the gated delta net (ADD, SOFTPLUS, MUL) in one dispatch.
  Took-effect `gate-in-one-dispatch`: the perf logger on upstream's f32 `ADD_SOFTPLUS_MUL` cases with the bias and the factor one value per head. The
  base dispatches the `ADD` and then the pair SOFTPLUS and MUL, so the log has `SOFTPLUS:` lines; the fused gate is one dispatch named by its first
  node, `ADD`, and the log has none. The speed model computes its gate with the same three nodes, and the line that the answer adds to the graph of
  qwen4exp is not in its graph.

## The second set

Six more, written on 2026-12-21, in the order of their difficulty. All have `verified: null`: nothing of them has run on the card, and `overgear exams verify <id>` is what proves them; until then `exams run` needs `--usable-only`, or `--only` with
the exams that are verified. The checks were written from the source of the pins (llama.cpp `1579b025`, Strata v0.2.31), from logs of the same programs that the first exams left in the lab, and from the messages of the patches; those that
need no card (the read-ahead, the exact logits, the settings page) were tried on 2026-12-22 on builds of the lab with and without the answers, and with the effect of the mistakes. The lines that the
took-effect checks of the four Vulkan exams count were read the same day on a Vulkan device that the CPU computes (the SwiftShader library of a browser, with every shader of 8- or 16-bit types left empty): on the base and on the answer they are
those that the checks ask for (of `vk-expert-dispatch-port` the answer only: the lab has no build without that change), and `batched_add.cpp` and `conv_replay.cpp` find there what the CPU backend computes. The results of the card are not known from
that. None of the six needs a model file for its checks, so they do not end when a model is deleted, as four of the exams of 2026-12-09 did (above).

| Exam | Kind | Answer | Skill | The mistakes it must see |
|---|---|---|---|---|
| `vk-mat-vec-add-columns` | patch | llama 0004 | a Vulkan fusion: find the matcher, widen it no further than the dispatcher goes | the matcher takes a batch of matrices too, and their ADD is lost |
| `strata-ple-anon-ram-port` | port | strata-q4 0001 | a port that is nearly done: three hunks are rejected, four lines of a struct and two places of a generated page | the page is left as it was |
| `cpu-expert-read-ahead` | patch | llama 0037 | a host-side change: the CPU backend's threads and the kernel's read-ahead | an address inside a page; hints after the product; each hint just before its own product; an expert that is no longer computed |
| `qwen4exp-one-qk-norm` | patch | llama 0013 | a model graph: one node over two views, strides and offsets right | K is not normalized; K is Q |
| `vk-expert-dispatch-port` | port | llama 0002 | a port to a new pin: a shader and its dispatch; two hunks are rejected, one in each | the weights are fused and each token still has its dispatch |
| `vk-conv-replay` | patch | llama 0029 | a Vulkan fusion of five nodes with a shader of its own, two outputs, and the builder that makes the nodes follow each other | a step with no draft is left out; the history of the next step is not written |

The four `patch` exams have goals of their own: the messages of 0004, 0013, 0029 and 0037 tell their design.

- `vk-mat-vec-add-columns`. Took-effect `add-dispatch-gone`: the perf logger on upstream's `MUL_MAT_ADD` cases of 2 and 3 columns, the residual on either side. On the base the matcher takes one column only, so the log has an `ADD:` line for
  each graph; fused, it has none. Two and three columns are under the limit of every device (4 with coopmat2, 8 elsewhere). `mat-vec-add-numerics` runs every `MUL_MAT_ADD` case, the ones that must not fuse (a residual of one column, more columns) among them.
  All of them multiply one matrix, so `a-batch-of-matrices-keeps-its-add` (`overgear/native/batched_add.cpp`) multiplies batches of 2 and 3 on the card and on the CPU: `ggml_vk_mul_mat` gives those to a kernel that never reads what was fused into the product.
- `strata-ple-anon-ram-port`: patch 0001 from its old version (for v0.2.26) onto v0.2.31. The host memory, the files and the threads of the change apply as they are; what is rejected is four lines of a struct, without which it
  does not compile, and the two places of docs/SETTINGS.md that name the switch. Took-effect `table-in-anonymous-ram`: the engine's own `ple_reader_test --selftest` (CPU and a temporary file) with `STRATA_PLE_ANON_RAM=1` prints the line that says
  the table was loaded so, after it compared the rows of a mapped and of a resident table. The base passes the test and prints no such line. `mapped-without-the-variable` asks the opposite with the variable unset, `settings-register-agrees` is
  upstream's check that the register names every variable the engine reads, and `settings-page-is-the-registers` (`overgear/native/settings_page.py`) that the page is the one the register gives. The answer also changes `gather_batch`, which the old
  patch did not: no check runs that path (it needs 2,048 rows, and the test gathers 256 at most), and it is not graded.
- `cpu-expert-read-ahead`. Took-effect `used-experts-hinted-once`: `overgear/native/expert_hints.py` computes two `mul_mat_id` nodes with the variant's own CPU backend, the experts mapped from a new file at an offset that is no page's, as in a GGUF file, and
  a library in `LD_PRELOAD` logs every `MADV_WILLNEED` with the kernel's answer, the pages that were in RAM and the page faults of the program until then: with the variable each used expert is hinted whole and once by hints that the kernel took
  before a thread read its pages, no other is, no hint is longer than the 4 MiB that the goal names, and the threads read no expert of a node between its hints (reading one takes 96 page faults at the least, and 48 are refused; a copy of the loop
  with two threads, 20 runs of each order on tmpfs and on btrfs, had 6 at the most when all the hints come first and 193 at the least when each comes just before its own product). The base gives no hint. `no-hint-without-the-variable` passes on
  both. `expert-mat-mul-numerics` compares the changed CPU backend with the card. The speed grade is DeepSeek-V4.1-Flash on `u2` alone: the series `s1` of `u2` and `u5` that measured the patch held the GPU for 257 minutes, so `exams run --usable-only` does not make it.
- `qwen4exp-one-qk-norm`. Took-effect `one-norm-a-delta-net-layer`: llama.cpp's `test-llama-archs`, which makes a two-layer qwen4exp with random weights, under the perf logger. Its one linear layer has two `RMS_NORM_SCALE` dispatches of one shape a graph on the base
  (`2 x`) and one after the change (`1 x`), which a change that normalizes only one of the two has as well. `same-logits-as-the-base` (`overgear/native/same_logits.sh` and `logits_of.cpp`) is what sees that: the base's build and the variant's decode the same
  tokens with the same model on the CPU, plainly and with drafts that are rejected, and the change keeps every bit. A tolerance would not do: with random weights the two mistakes move a log-probability by less than 0.01 (an NMSE of 2e-7 at most, tried on
  the CPU), where `test-llama-archs` allows 1e-4. `small-model-numerics`, the test without the logger, says that the card computes the graph at all. This is the graph exam that needs no qwen4exp file.
- `vk-expert-dispatch-port`: patch 0002 from its old version onto the pin `1579b025`. Took-effect `weights-in-the-expert-dispatch`: the perf logger on upstream's `MUL_MAT_ID_FUSION` cases of 4 tokens with the experts' weights behind the product. On the
  base the weights fuse for one token only and the log has `MUL:` lines. The logger times a node and not a dispatch, so `one-dispatch-for-the-experts-of-every-token`, a took-effect check too, reads what the backend records
  (`overgear/native/vk_dispatches.c` in `LD_PRELOAD`): the 8 experts of the 4 tokens in one dispatch of 32 workgroups, where the base has four of 8. `expert-mat-mul-numerics` has the cases with skipped experts (an id of -1), which are what the pin changed under the old patch.
- `vk-conv-replay`. Took-effect `replay-conv-in-one-dispatch`: `test-llama-archs` as above. Its decodes with rejected drafts are 65 graphs on the replay path (64 tokens at once, then 64 steps of 1 to 3), each with one `SSM_CONV_SILU SSM_CONV:` line on the base; its other
  11 graphs take the path that keeps no pending tokens and have the line before and after. So the base has 76 lines and the change leaves 11; the check asks for 20 at most, because 21 of the 64 steps have one token and a change that leaves them out has 32,
  and for one at least, which shows that the logger ran. `replayed-convolution-numerics` (`overgear/native/conv_replay.cpp`) computes the layer's convolution on the card and on the CPU, for 1 to 64 new columns, 3 and 4 taps, one and two sequences and both orders of
  the graph, and compares both results, the convolution's and the stored history. `same-logits-as-the-base` holds the builder that the answer changes to the base's bits. `small-model-numerics` sees a history that is lost whole (zeros in place of the window fail its decode with drafts, tried on the CPU) and may not see
  less, as above.

**What was left out, and why.** No HIP kernel: only a model of strata-inkling shows that the engine uses the ones that two of `scripts/strata-patches` write (their exams were two of the four that were removed), and the patches of `scripts/strata-nemochonk-patches` have a note in
place of a mail header, which an exam without a `goal` of its own cannot read, and need a check that loads no model. llama 0038 changes lines of the CPU backend, so every honest attempt would end with `the change edits a test`. 0032 and 0036 were left out because their messages
tell the function to call and the object to make: with a `goal` they can be exams. 0006, 0018 to 0022, 0026, 0027 and 0033 change what neither the perf logger nor a test sees (a dispatch inside a node, which `vk_dispatches.c` could count now; a barrier, a refusal, a crash on
another graph). 0009 to 0011, 0014 to 0016, 0023 to 0025, 0028 and 0031 show only on a real qwen4exp file or in cases that the answer itself adds. 0017, whose exam read a qwen4exp file, can have another on `test-llama-archs`, whose small model has a layer of that kind. 0001,
0007, 0008 and 0035 need a model with a drafter. 0034 is tests. The conversation cache (strata 0004) has a test of its scheduler and none of its half on the card without the Inkling file.

**The first exams are weaker by these rules.** They were written before `wrong` and `goal` were there: none names a mistake that it must see, and the goals of the three `patch` ones (`vk-gdn-gate`, `vk-rms-norm-scale`, `vk-unary-mul-strided`) name what the answer writes.
