# 7. screen

What it does: tries every switch of the knob catalog ([KNOBS.md](../KNOBS.md)) that applies to the base arm, one change each, and says what each does
to speed and to the answers. The series `screen` is a sweep: `base1`, the knob arms in catalog order, `base2` (the base twice, before and after them).
Each knob arm is judged against both base arms, on the workloads the engine has not seen (`u2` and `u5`); a knob that acts at a filled context (the
K/V type, the micro-batches, the prefill chunk) also on the long prompt `w4`, when the campaign's context holds it (98,304 tokens or more). GPU, as a
job.

A screen finds candidates: a faster arm is not an adoption, it goes to phase 8.

Every llama.cpp arm first runs the exactness probe `x3`: six greedy answers, compared with `base1`'s token by token
([probe.json](../reference/series.md#probejson)). It judges no speed. A Strata arm has no probe, because its answers differ from run to run.

**What is not run, and why.** Nothing of the catalog is missing silently:

- `not applicable: <knob> (needs mtp)`: the model or the base arm does not allow it (the predicates are in KNOBS.md).
- `left out: <value> (<knob>): <why>`: it applies and cannot be tested here: the matrix refuses it, or the arm would start the engine in the same way
  as `base1`, so its name would say what it does not test.
- `left out by the recipe: <value> (<knob>): <reason>`: the newest entry of the [cookbook](cookbook.md) that judges this model (same build, card, file
  type, context and traits) found it slower or without effect. It was not measured here and has no verdict: write it as left out by the recipe, not as
  "no difference". `recipe hint:` lines tell what an entry that does not judge this model found; they leave nothing out. The recipe is read only for a
  plain base arm (no option but the context) and a screen of every knob.

What else an arm moved beyond its own change is `## Also moved` in the report: `kvf16` on a full card also moves layers to the host, which is two
changes in one arm. How each of these is decided is in [overgear screen](../reference/screen.md#overgear-screen).

**In an install** (`upgrade`) the loop of `improve` runs before this phase, and the command gets `--without <ids>`, the knobs that the loop tried. By
hand do the same after a loop.

**Before the command (Claude).** Write the base arm as `~/.cache/firemine/overgear/<slug>/arms-input/base.json`
([Arm files](../reference/arms.md#arm-files)): copy the object of the baseline's winner from `series/baseline/SERIES.json` (`arms`) and rename it. The
knobs that apply depend on this arm, so screen the arm you mean to confirm. For `llama-vulkan` or `llama-hip` with a base that is whole on the card,
run `scripts/overgear steps <model id> --engine <engine> --context <tokens>` first ([overgear steps](../reference/machine.md#overgear-steps)): the
knob `short_ubatch` tries what it measured. To see the recipe first: `scripts/overgear cookbook list`, then `cookbook show <name>`.

**Command.**

```bash
scripts/overgear screen <slug> --base ~/.cache/firemine/overgear/<slug>/arms-input/base.json
scripts/overgear wait <slug> <job>
scripts/overgear screen-report <slug>
```

`screen` starts its own job: never put it inside `run`. `--knobs ub,kv` tries only those knobs, `--workloads w2,u2` judges other workloads,
`--rule runs=3` changes a rule, and `--no-recipe` screens every value whatever the recipe says: decide it before the command, because the first series
of a screen is made once.

**Expected output.** `screen` prints `created series screen: sweep, order base1 ub128 ub256 ... base2`, the lines of what is not run, and the job's
three lines. The report `screen/SCREEN.md`, from the campaign `nvidia-nemotron-3-nano-4b-q8-0` (2026-12-08):

```text
| arm | knob | class | probe | u2 | u5 | survivor | needs numerics |
|---|---|---|---|---|---|---|---|
| kvf16 | kv | changes | differs at token 0 | no difference measured (159.5 to 157.5 tok/s, -1.2 %) | no difference measured (159.3 to 155.2 tok/s, -2.5 %) | no | no |
| nodes50 | vk_nodes | bitwise | identical | faster (159.5 to 170.7 tok/s, +7.1 %) | faster (159.3 to 170.6 tok/s, +7.1 %) | yes | no |

## Survivors

- `nodes50` (knob `vk_nodes`, bitwise): u2 faster, u5 faster
```

A Strata screen says `No probe decides (Strata arms are not probed, or a base probe is missing).` and `not probed` for every arm. The last cell of a
survivor is `yes` (it needs the KL gate of phase 9), `no`, or `not measured`
(`needs numerics: numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW`).

`## Switches of the engine that nothing uses` counts the options of the engine that no knob covers and names their list, `FLAGS.md`. The catalog is
what overgear knows to try, so a screen that finds nothing is not a proof that the engine has nothing to give. Read the top of that list for the
cache, the experts, the threads, the batch and the chunk, and write in `PIANO.md` what is worth a measurement; a new knob is a change of the catalog
([MAINTAIN.md](../MAINTAIN.md)), never a flag in an arm's `extra_argv`.

**Checks.**

1. Every line of what is not run is one you understand. A knob you expected that is not there did not apply: look at the base arm.
2. `base_probe` in `SCREEN.json` is `identical`: the engine is deterministic here, and the probe can decide. `differs`: no probe decides
   (`not decidable`), so read the speed and write no exactness class from this screen. `null`: a Strata screen, or a base that failed.
3. No arm has a `contradiction` (below).
4. A **survivor** has a workload `faster` and none `slower`. One whose class is not `bitwise`, or whose probe differs, must pass the KL gate when its
   `numerics` is `kl`. When its `numerics` is a sentence, the class decides: a `rounding` knob whose sentence says that the target verifies every
   draft is adopted on the speed alone, with its class written down; for a `changes` knob write "unchecked numerically: <knob>".
5. **`next_arms` is empty.** When a knob's fastest arm was the last of its values, the best may lie past the end, and `## Next values to try` names
   the next numbers. `next` prints the command that makes them:

   ```bash
   scripts/overgear screen <slug> --base ~/.cache/firemine/overgear/<slug>/arms-input/base.json --again p --knobs promote
   ```

   It makes the series `screen-p` with the same base. Wait, run `screen-report` again, and repeat until it is empty, or write in the decision why the
   rest is not run. A screen that was decided is set back with `reopen <slug> screen "<why>"` first, while `confirm` is not done.
6. The classes say how the answers move: `bitwise` (token for token the base's), `rounding` (the same model computed in another order: the text may
   part at a near-tie), `changes` (they change on purpose). `differs` on a `rounding` or `changes` knob is expected.
7. `warnings` is empty or understood. An arm that failed, or whose machine was not quiet (`(DISTURBED)`), has `not evaluated` verdicts and is no
   survivor; before you take such a knob to `confirm`, read the sample's `why` and `top` in its `arm.json`.

**A contradiction stops the campaign.** `STOP: <arm> (knob <k>): the catalog says bitwise and the probe differs at token N`: either the class is
wrong, or the engine's build changed under it. Do not take the arm to `confirm`, and do not `decide`. Read the first divergence with
`scripts/overgear exact <slug> screen/base1 screen/<arm>` (a small gap between the top two candidates is a tie broken the other way, a large one a
different computation). Then correct the knob's `exact` in `overgear/knobs/<catalog file>.json` with the `evidence` that says why, regenerate KNOBS.md
(`scripts/overgear knobs --markdown`), run the tests, commit the class with its evidence, and run `screen-report` again. A catalog that is edited
without that evidence defeats the probe.

**Write in PIANO.md.** Under `## screen`: the survivors with their class, their probe word and whether they need numerics; what was left out and why;
the values left out by the recipe, each with the campaign that judged it; the knobs not applicable that you would want. Then:

```bash
scripts/overgear decide <slug> screen "survivors: ub256 (rounding, needs numerics) and t12 (bitwise); both go to confirm; moe_nocache not applicable (no expert cache)"
```

Each survivor goes to phase 8 as its own `confirm`: `--old` is the base arm file, `--new` the survivor's arm, copied from `series/screen/SERIES.json`
(`arms`; `series/screen-<word>/` for one that `--again` made) without `workloads`: a step of Claude's.

With no survivor, `decide` the screen so, then close the two phases that follow: `scripts/overgear skip <slug> confirm "no survivor"` and
`scripts/overgear skip <slug> numerics "no survivor"`. The campaign then adopts the baseline's winner ([phase 10](10-adopt.md)).

**If it fails.** The line you see, then what to do:

- `<engine> has no knob catalog`: `scripts/overgear skip <slug> screen "<engine> has no knob catalog"`.
- `no knob arm to try on <engine>: ...`: nothing is left to screen for this base. Give another base or other `--knobs`, else `skip` the phase with the
  reasons.
- `Every value that applies was left out by <the recipe>`: run the `skip` line that the message prints, then `skip` `confirm` and `numerics` with
  `no survivor`. To measure them anyway (the driver or the kernel changed, which the recipe cannot see), `--no-recipe`.
- `<path> is not a recipe`, `the recipe entry of <campaign> is malformed`, `is not a build stamp`: somebody changed or cut a file that only overgear
  writes: tell the user. `--no-recipe` screens without reading it.
- `'<x>' is not a knob of <engine>`: use the ids of `scripts/overgear knobs --engine <engine>`. `workload x3 is the exactness probe`: the screen adds
  it itself.
- `<engine> cannot run <id> at context <Z>: <why>`, `options: ...`, `config_patch: ...`: the base arm is refused: read the reason and edit the file.
- `series 'screen' exists`: read the report. For the next numbers of a knob use `--again` (check 5), else `decide`.
- `the screen series has not finished: <next step>`: run the command it names. `there is no screen series`: run `screen`.
- `arm <a> was made from knob <k>, which has no such value in the catalog now`: restore the knob, or write the screen off in `PIANO.md` and `decide`.
- `the model that drives you (<id>) is this campaign's own model`: drive the campaign from another model ([MODES.md](../MODES.md)).

In the job the failures are those of [phase 5](05-baseline.md), and `probe request <n> of 6 (<label>) failed: ...`. A failed arm cannot be run again
inside the series: if the other arms have what you need, read the report; else write the failure in `PIANO.md` and `decide`.
