# Numerics

How to use them, and what to check: [9. numerics](../procedure/09-numerics.md). What passes:
[The answer-changing gate](../rules/answers.md#the-answer-changing-gate).

## overgear numerics

```
scripts/overgear numerics <slug> --base arm.json --arm arm.json [--arm arm.json ...] [--rule kl.bootstrap=500] [--name numerics-c12]
```

Phase 9: plans the numerical check of the changes that alter the answers, and starts it as a job (`numerics-run`). It prints
`planned numerics: base <name>, arms <names>`, `file: <PLAN.json>`, a `warning:` for each arm that the memory left now speaks against, and the job's
three lines.

- `--base arm.json` (required): the arm that every other is compared with ([Arm files](arms.md#arm-files); its `workloads` are not used).
- `--arm arm.json` (required, repeatable): an arm that changes something. The names of the arms and of the base must differ.
- `--rule key=value`, repeatable: a rule other than its default, as for `confirm`: those of `kl` (`kl.bootstrap`, `kl.continuation_tokens`, `kl.topk`,
  the gate's limits) and of `guard`.
- `--name numerics-<word>` (default `numerics`): the directory in the dossier (another word `is not a name of a numerics directory`). Only the plan
  named `numerics` is the campaign's phase 9: it starts the phase and needs the earlier ones closed. One with another name is a measurement of its own
  (the batch runner makes `numerics-<code id>` for each faster variant): it starts no phase, and `next` does not look for it.

Everything is checked before the phase starts, so a refusal writes nothing. It is refused when `<name>/PLAN.json` exists. The base and the arms must
have the same engine, and strata and strata-inkling have no numerics: `numerics for <engine> is not built: the engine has no STRATA_FOLLOW`.
strata-nemochonk has [`ncnumerics`](engine-numerics.md#overgear-ncnumerics).

**What a llama.cpp arm may change** is what `ref_tool` takes: the K/V type (`-ctk`, `-ctv`), flash attention (`-fa`), `-ub`, `--n-cpu-moe` and the
environment. Another word of the command line that differs from the base is refused:
`<arm>: <flag> is not measurable by teacher forcing: ref_tool scores the target model with K/V type, flash attention, ubatch, experts on the CPU and environment`.
Two differences are let through, because they change no answer:

- The draft's K/V flags (`-ctkd`, `-ctvd` and their other spellings, `overgear.arms.DRAFT_KV_FLAGS`) are not compared and not measured: the target
  checks every draft. But every other draft flag (`--spec-*`, `-md`, `-ngld`) is still refused.
- The load mode (`-lm`) says where the weights live.

**The tool** is the pinned build's [`ref_tool`](ref-tool.md#ref_tool). One that is missing, or older than its source or than the `libllama.so` of the
build, is refused with `rebuild it: scripts/build-ref-tool.sh <family> <flavour>`.

- An arm that runs a variant is scored by the variant's code: `LD_LIBRARY_PATH` is set to the directory of its server.
- A variant that changes `include/llama.h` or one of `ggml/include/*.h` gets a tool compiled from its own tree (`overgear.numerics.variant_tool`),
  made before anything is written. When that does not compile:
  `arm '<name>' runs variant <id>, which changes <header>: its numerics needs a ref_tool built from its tree, and it does not compile: <line>`.
- The CPU reference is always the pinned build's, and the floor the base's.

**A strata-q4 arm** needs no `ref_tool`: the engine is made to follow a text. Its `env` may not set a variable of the measurement (`STRATA_FOLLOW`,
`STRATA_FOLLOW_DIR`, `STRATA_FOLLOW_LOGPOS`, `STRATA_LOGPOS`, `STRATA_LOGPOS_TOPK`, `STRATA_DUMP_TOKENS_DIR`):
`arm '<name>': <variable> is set by the numerics themselves: it is how the engine is made to follow the reference`. An arm that differs from the base
in `--pcie-mode` alone is refused, because the reproducible mode would read 0 whatever the mode does: give the base and the arm the same `--pcie-frac`
above 0 in `extra_args`, and give `adopt` the arm without it.

## overgear numerics-run

```
scripts/overgear numerics-run <slug> [--name numerics-c12]
```

The job of `numerics`. After an error or a kill, start it again with `scripts/overgear run <slug> -- numerics-run <slug>` (and the `--name` of the
plan). Each step writes one file, whole, and is skipped when the file exists:

1. `ids.jsonl`: for each prompt the token ids that the model sees (`name`, `file`, `ids`). A llama-server on the CPU renders the chat with thinking
   off when the template can, and tokenizes it; the count must be what the same server reads for the same request, else the run stops:
   `<file>: <n> ids from /tokenize, the server reads <m> tokens for the same chat request: the ids would not be what the model sees`. What the
   template says of thinking goes in `THINKING.json` ([its keys](quality.md#thinkingjson)).
2. `ref-gen.tsv`: the reference's own continuation of each prompt, `kl.continuation_tokens` long, made on the CPU and merged into `ids.jsonl` as
   `cont`. An empty one is refused. A model that always thinks writes at most `thought_tokens_max` (1024) tokens of thought, which `ref_tool` closes
   if the model does not, and then the answer. A model that was asked not to think and does is refused: what would be scored is no answer.
3. `ref.tsv`: the reference's distribution at every position, on the CPU.
4. In a hold of the GPU: `floor-batch.tsv` and `floor-decode.tsv` (the file with the library's defaults, in one batch and token by token), then
   `arm-<name>.tsv` for the base and for each arm.
5. `NUMERICS.json` and `NUMERICS.md`, made again at every run.

It prints `NUMERICS.md`, the two `file:` lines and `next: ...`. Exit code 0 when every arm passes the gate, 5 when the run finished and an arm does
not (the job is recorded `failed`; the report is written, read it), 1 on an error.

**A reference that another plan made is copied** (`overgear.numerics.take_reference`), from this campaign or another: the same `sha256` for every part
of the model, the same prompts and the same `kl.continuation_tokens`, made by the same `ref_tool` and the same pinned build
([ENGINE.json](#enginejson)). The log says `the reference's files are those of <directory>: the same model, prompts and tool`, and
[REFERENCE-FROM.json](#reference-fromjson) keeps it. Once `floor-batch.tsv` is there nothing is taken any more.

**The files must be of the engine that is there now.** `ENGINE.json` is compared at every start and before each step. When a bump or a new build came
in between, the run is refused: `<what changed> changed since the run began: ...`; move that directory away and plan the numerics again. A directory
with files and no `ENGINE.json` is refused too. So are a model file, a prompt or a variant that changed.

**Where the CPU steps run** is decided from the memory (`overgear.numerics.placement`): outside the hold when MemAvailable is at least the size of the
model plus `guard.mem_available_min_gib`, else inside it, where the launcher's model is stopped. The log and `PLACEMENT.json` say which. Every process
is watched by the memory guard of the rules, which stops it with `<file>: stopped by the memory guard: <reason>`; the next run makes that step again.
Inside a batch everything is in the hold of the turn.

**An arm that runs a patch** (a variant that the base does not run) is scored on five deep texts too: one run of `ref_tool --ctx 13312` for each path
of the reference, the base and the arm. A finished run is kept in `<lab root>/deep/<16 hex digits>/` (`rows.tsv`, its log, and `KEY.json`: `model`,
`tool`, `libraries`, `args`, `env`, `mode`, `texts`, `window`, `tokens`), so that the next patch over the same base makes only its own two.

**An arm that reads in wider batches than the base** (a larger `ubatch`, or the steps of `LLAMA_UBATCH_SHORT`) would score the base's numbers on
prompts that are one batch in both. Its plan has one longer prompt (`long`): the beginning of `long64k.txt`, cut where the last batch differs in the
two (1537 tokens for 512 against 1024, 3073 for 1024 against 2048), with the text's own next tokens forced. Its reference is in `long/`. The arm must
not be `degraded` beside the base on that prompt alone. An arm with a smaller ubatch alone is refused, when both widths hold the longest prompt.

**A strata-q4 plan** has no CPU step. In one hold, each of its runs is one start of the engine (`overgear.arms.run_arm` with a `session`):

1. `dump`: the base answers each prompt, and the engine writes the tokens of its answers in `tokens/<key>.txt`; `dump.json` lists them.
2. `base`: the base again, made to write those tokens. `base.logpos` has one row for each ([strata logpos](ref-tool.md#strata-logpos)), and
   `base.spans.json` the lines of each prompt. This is the reference.
3. `floor`, the base once more, and `arm-<name>`, each arm.

Each has the reproducible mode of [engines/README.md](../../../engines/README.md#how-to-verify-a-change) under the arm's own words
(`overgear.numerics.REPRODUCIBLE_ENV`, `REPRODUCIBLE_ARGS`: `--prompt-cache 0 --adapt-swaps 0 --pcie-frac 0`): a flag that the arm sets is measured
with its value.

**When a step fails because an update of the system broke the engine**
([An engine that lost a part](../../../docs/multi-engine.md#an-engine-that-lost-a-part)), the run ends with the launcher's sentence
(`Il motore ... non parte dopo l'aggiornamento: ...`), and goes on from its files once the part is back. In a batch, move
`<campaign>/numerics-<code id>` away before `batch run`: else they are recorded `failed` for good.

## numerics PLAN.json

`<name>/PLAN.json`, what `numerics-run` runs. The rules are beside it, in `RULES.json`; the first run freezes them (`RULES.lock`).

- `base`, `arms`: the base and the others, each with `name`, `engine`, `variant` (`null` for the pinned build; a plan without the key is read as
  `null`), `argv` (the planned command line), `env` (the variables of its run; `null`: removed), and for llama.cpp `tool` (the `ref_tool` compiled for
  a variant; `null`: the pinned one) and `args`, the options of `ref_tool`: `--ctk`, `--ctv`, `--fa`, `--ubatch`, `--cpu-moe`, `--moe-cache-mib`,
  `--moe-cache-cpu-share`, `--window` (one more than the draft length: the width of the batch that verifies the drafts), `--repack`. A strata-q4 arm
  has `spec` in their place: the arm as it was given.
- `prompts`: the 24 frozen prompts (`overgear.numerics.PROMPTS`), each with `file` and `sha256`.
- `long`, for an arm with wider batches: `prompt` (`file`, `sha256`, `tokens`, `continuation`) and `note`. `deep`, for an arm that runs a patch, when
  no expert is in the RAM: `texts` (`file`, `sha256`), `arms` and `note` (what it costs).
- `model`: the first file of the model. `files`: all of them, as the intake recorded them.

## NUMERICS.json

`NUMERICS.md` is the same in words and tables. A **summary** is `n` (positions), `mean`, `median`, `p95` and `max` of KL20, `top1` (percent of the
positions where the most likely token is the reference's), `flips` (confident flips: the reference prefers its token by more than the rule's margin),
`first` (`n`, `mean`, `top1` of the first tokens: reported, never judged), `target_lp_change` (how the logprob of the reference's own next token
changes: negative is less likely), and `outside_mass` and `ref_outside_mass` (the probability given to ids outside the reference's top ones).

- `base_name`; `base`: the base's summary, with `floor` (`within`, `worse` or `degraded` against the floor) and `parts` (`thought` and `answer`, a
  summary each, for a model that always thinks).
- `floor`: the noise: `mean`, `p95`, `top1`, and the summaries of its two runs, `batch` and `decode`. `floor_gate`: the gate applied to those two
  correct runs, one as the arm of the other: `pass`, `reasons`, `ratio`, `p95_ratio`, `top1_points`, `within_noise`. When one fails, the limits are
  tighter than this model's own noise, and what to do is the user's decision.
- `limits_changed`: `null`, or the limits that this plan sets (`rules`: `value` and `default` of each) and the `reason`, without which the plan is
  refused.
- `arms`: for each arm:
  - what decides: `pass`; `reasons`, a sentence for each check that failed; `ratio` and `p95_ratio` (over the base's; `null` when the base's is 0, and
    then the absolute limits judge); `top1_points`; `flips` (`arm`, `base`, `diff`, `low`, `high`: more flips than noise when `low` is above 0);
    `paired` (`mean`, `low`, `high`: arm minus base; negative is closer to the reference).
  - what informs: `floor` (its class), `arm` and `base` (the two summaries), `parts`, `limits` (`check`, `value`, `op`, `limit`, `pass`, `rule`),
    `spread` (how far apart the floor's two runs are), `within_noise`, and `exact` (whether it reproduced a base of which every KL20 is 0).
- `long`: `file`, `tokens`, `positions`, `base` and `arms`, each arm's summary with `says`; `degraded` fails the arm.
- `deep`: `texts`, `windows` (2 when one window of each text did not settle it), and `reading` and `step`, each `{arm: verdict}`. A verdict
  (`overgear.deep.judge`) has `says` (`no loss`, `loss` or `not settled`; only the first passes), `reasons`, `distance` and `own` (`mean`, `low`,
  `high`, in nats a token: above 0 the arm is worse), `texts` (the same for each text), `outliers` (positions above 1 nat in one of the two only:
  `arm`, `base`, `chance`), `identical` and `windows`. `not_in_depth`: `{arm: why}` for a patch that has no such verdict.
- `thinking`: what the template says and what was scored: `mode` (`off`: asked not to think; `forced`: it always thinks; `none`), `source`, `text`,
  `open`, `close`, `efforts`, `thought_tokens_max`, `answer_tokens`, `thought_prompts`, `unfinished` (the model ended inside the thought: no answer is
  scored), `closed_here` (`ref_tool` closed the thought), `unanswered` (nothing after the thought) and `positions` (`thought`, `answer`).
- `cpu_steps`, `mem_available_bytes`, `model_bytes`: those of [PLACEMENT.json](#placementjson); the first two are `null` when the whole reference was
  taken. `reference_from`: the object of [REFERENCE-FROM.json](#reference-fromjson), `{}` when it was all made here.

A strata-q4 plan's file has only `base_name`, `floor`, `slots`, `limits_changed` and `arms`: `floor` is the summary of the base's second start against
its first (0 and 100 % when it repeated itself): with a floor of exactly 0 the gate judges by the absolute limits of the rules
(`kl.zero_floor_kl_max`, `kl.zero_floor_top1_min_pct`), and the ratios are `null`. `slots` is how many experts the cache held (`base`, `floor`; in an
arm `arm`, `base`, `same`), and an arm has `bitwise`: `exact`, `not exact (max KL20 x)`, or
`not comparable: the expert cache held N experts, the base's M`.

## PLACEMENT.json

Written as the first CPU step starts, and read by a run that has none left to make.

- `cpu_steps`: `outside the hold` or `inside the hold`. `mem_available_bytes`: the MemAvailable that decided it. `model_bytes`: the size of the
  model's files.

## ENGINE.json

Which engine made the files of the directory: one key for each part, with the sha256 of its content (`overgear.numerics.engine_identity`).

- `ref_tool`: the tool. `the pinned build`: every file beside the `libllama.so` that it loads; for a strata-q4 plan the pinned engine with its Python
  server.
- `variant <id>`: a variant that an arm runs: the `sha256` of its `VARIANT.json`.

## REFERENCE-FROM.json

Where the files of the CPU reference were taken from, when another plan or another duel had made them; no file when nothing was taken.

- `reference`: the directory of the plan (in a duel's file, the name of the duel) whose `THINKING.json`, `ids.jsonl`, `ref-gen.tsv` and `ref.tsv` were
  copied. `long`: the `long/` directory whose reference was copied.
