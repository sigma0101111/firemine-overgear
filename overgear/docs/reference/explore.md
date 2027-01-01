# Explorations and the check of two engines

## overgear explore

```
scripts/overgear explore <slug> <arm-file> --against <sid>/<arm> --workloads <w,w,...> --name <name>
```

One arm outside a series, run beside the figures of an arm that ran, with no verdict (`overgear.explore`). An A-B-B-A takes an hour, and most ideas do
not deserve one. It checks everything before the GPU is asked for, then starts the job `explore-run` and prints its three lines.

- `<arm-file>`: the arm ([Arm files](arms.md#arm-files)); its `name` and its `workloads` are replaced by the options.
- `--against <sid>/<arm>` (required): the base, an arm of a series of the same campaign. Its **twin**, the other arm of its side (`A1` and `A2`,
  `base1` and `base2` of a screen), says how far two runs of the same thing are apart.
- `--workloads` (required): the base must have a timed figure of each. `--name` (required): a new directory under `<campaign>/explore/`.

Refused, exit code 1, with no job:

- the driver is the campaign's own model, or the intake is not done;
- the base is not there, failed, was off a card that had room for it, or lacks a figure of the workload;
- the arm is of another model, context, K/V type or effort of the brain's requests than the base ran:
  `overgear: the arm cannot be compared with <sid>/<arm>: ...`;
- the name exists (`explore '<name>' exists: <directory>: give another name (...)`), unless only the second run of a disturbed arm is missing;
- the arm file is not an arm, or the registry or the matrix refuses it.

## overgear explore-run

```
scripts/overgear explore-run <slug> <arm-file> --against <sid>/<arm> --workloads <w,w,...> --name <name>
```

The job of `explore`; after a kill, start it again with `scripts/overgear run <slug> -- explore-run ...`. It holds the GPU as a series does, stops the
engine that a killed exploration left, waits for a free card and a quiet machine, and runs the arm with the rules that the base's series froze. It
writes `<campaign>/explore/<name>/`; nothing goes under `series/`.

**The word.** Each workload is a cell, and `<workload>.read` the prompt reading of one that is read cold. The spread is the gap between the base and
its twin; without a twin, the larger of 2 % of the median and half the range over the root of the number of requests. A cell is `better` when the
arm's median is over the base's highest arm by more than the spread and by more than 2 %, `worse` when it is under the lowest by as much, else
`unclear`. The whole is `better` when a cell is better and none is worse. **It adopts nothing**: what is `better` goes to one A-B-B-A.

**It stops early** when it can no longer be `better` (`overgear.explore.far_worse`): a workload that ended more than 6 % under the base's lowest arm
(`overgear.explore.STOP_MARGIN` times `overgear.stats.MIN_REL`), with others left to run. `stopped` says so, and a workload that was not run is
`unclear` with `not run: ...`. To read that one, explore it alone.

**The figures are not compared** (`incomparable`, exit code 1) when the model, the context, the K/V type or the effort is another, or, under the same
variant, the engine's binary or files are.

**The word is withheld** (`withheld`, all `unclear`) when:

- the machine was not quiet, or the arm was disturbed twice (the first time it is run again at once; [DISTURBED.json](series.md#disturbedjson));
- the arm was off a card with room for it, or the reservation was lost;
- the base ran on another machine (`machine regime differs: ...`);
- **the answers are no longer the model's** (`overgear.answers`, the rule of a [series](series.md#overgear-series)): a variant that read +24 % was
  broken.

**When the arm's binary is not the base's** (strata-nemochonk), the check of [same-run](#overgear-same-run) comes first, in the same hold: `far` runs
no timed arm.

A card that is not free after 300 s is an error of the machine (exit code 1), and the same command makes the run. An arm that failed is a finding, not
an error: `unclear` with `failed`, exit code 1. Else exit code 0 for any word. An exploration that has its `EXPLORE.json` is not run again.

It prints `explore <name>: <word> (an exploration gives no verdict ...)`, a line for each cell and each note, and `file: ...`.

## Files of an exploration

`<campaign>/explore/<name>/`: the arm's own files ([Arm files](arms.md#arm-files)), `EXPLORE.json` and `EXPLORE.md`; `RUNNING.json` (`arm`, `pgid`,
`start_ticks`) while the engine runs, by which the next exploration stops one that a killed job left. The keys of `EXPLORE.json`:

- `name`, `slug`, `at`, `against`, `twins`, `workloads`, `arm` (as it ran), `note` (what an exploration is).
- `says`: the word of the whole.
- `cells`: for each workload `says`, `why`, `n`, `median`, `min`, `max`, `worst`, `base_median`, `base_n`, `base_arms`, `base_highest`, `base_lowest`
  (the lines to pass), `spread`, `spread_source`, `vs_base` (over the mean of the base arms, minus 1) and `requests` (for each arm `timed`,
  `without_figure`, `paused`, `not_in_every_arm`, `judged`).
- `incomparable`, `withheld`, `failed`, `stopped`: the reasons, as above. `notes`: what was seen and changes no word.
- `answers`: `says`, `pairs`, `not_compared`, as in [RESULT.json](series.md#resultjson). `repeated`: `null`, or the first run of a disturbed arm:
  `kept`, `why`, `start`, `end`.
- `base`, `explored`: `engine`, `binary_sha256`, `variant`, `kv`, `context`.
- `same`: `null` when there was nothing to check; else `{"says", "sentence", "file", "reused_from"}`.

## overgear same

```
scripts/overgear same <slug> <arm-file> --against <arm-file> [--name <name>]
```

Does a changed strata-nemochonk engine compute the distributions of the engine that it replaces (`overgear.same`)? The same answers are forced through
both, and the KL between them is read. `explore` makes this check by itself; the command makes it alone, as the job `same-run`.

- `<arm-file>`: the new arm; its options are used for **both** engines. `--against <arm-file>` (required): only its `variant` is used. `--name`: a
  directory under `<campaign>/same/` (default: the arm's name).

**It says that two engines are the same, not that either is right**: `ncnumerics` still comes before an adoption. Refused as `explore`; and an arm of
another engine (`this check is of strata-nemochonk`), or two models.

## overgear same-run

```
scripts/overgear same-run <slug> <arm-file> --against <arm-file> --name <name>
```

The job of `same`. In one hold of the GPU it starts each engine once, with `--dump-list`: three short prompts and a long one, each read whole and then
written token by token. The base has every item twice: its own repetition is the floor. The long prompt goes `overgear.ncnumerics.LONG_PAST` (1,500)
tokens past `--kv-init` when that is at most 40 s of reading at the speed of the base (700 tok/s when it is not known), else to 12,000 tokens. A pair
that was checked before is copied and loads nothing; two arms of one binary have nothing to compare.

*Word: When.*

- `same`: both paths are within the floor. `explore` runs its timed arm.
- `unsure`: a path is worse than the floor, and none is degraded. The arm is run, and a note says that the numerics come before any adoption.
- `far`: a path is degraded (mean KL20 above `kl.floor_degraded` times the floor's, or top-1 more than `kl.degraded_top1_points` below it). **No timed
  arm is run**; the sentence says where to look. A `series` with such an engine says `not evaluated` in every cell.
- `not checked`: the check cannot be made, for example an engine built without firemine's patches, whose `--help` has no `--dump-list`. The arm is
  run, with a note.

A start that fails is no verdict: the job stops with exit code 1, and the start of the base is kept for the next try. It prints
`same <name>: <sentence>`, the figures and `file: ...`. Exit code 1 for `far`, 0 for any other word.

## Files of a check of two engines

`<campaign>/same/<name>/`: `SAME.json`, and in `base/` and `new/` the files of each start, as `ncnumerics` keeps them. The keys of `SAME.json` (`null`
for what a `not checked` has not):

- `version`, `slug`, `name`, `made`, `says`, `sentence`, `reused_from` (the file that this one is a copy of), `seconds`.
- `key`: by what a second check is looked up: `base`, `new`, `argv`, `items`, `rules`.
- `base`, `new`: `identity`, `exe`, `variant`. `argv`: the command line of each. `left_out`: options of the new arm that the base's engine does not
  know. `rules`: the rules of `kl` that judged.
- `items`: `from`, `prompts` (`name`, `ids`, `forced`), `long` (`tokens`, `forced`, `kv_init`, `why`), `base_items`, `new_items`, `counted`.
- `figures`: for `read` and `decode`: `new` and `floor` (summaries as in [NUMERICS.json](numerics.md#numericsjson): `n`, `mean`, `median`, `p95`,
  `max`, `top1`, `flips`, `target_lp_change`, `outside_mass`, `ref_outside_mass`), `class` (`within`, `worse`, `degraded`) and `flips` (`new`,
  `floor`, `limit`).
- `rows`: for each item and path `item`, `path`, `counted`, `mean_kl20`, `floor_mean_kl20`, `top1_pct`, `floor_top1_pct`, `class`. `worst`: the five
  worst rows of each path: `item`, `path`, `k`, `kl20`, `top1`, `flip`, `base_top1_p`, `base_margin_nats`.
