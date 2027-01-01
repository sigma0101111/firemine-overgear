# Cookbook

## overgear cookbook

```
scripts/overgear cookbook learn <slug> [--engine <engine>] [--dry-run]
scripts/overgear cookbook learn --all [--dry-run]
scripts/overgear cookbook single <slug> <file> [--engine <engine>]
scripts/overgear cookbook list
scripts/overgear cookbook show <name>
```

The recipes of what finished campaigns measured ([The cookbook](../procedure/cookbook.md) says what they are for): one file for each architecture,
engine and place of the weights. No GPU and no network. `adopt` learns its campaign by itself, and `screen`, `families` and `improve` read the recipes
by themselves.

- `learn <slug>` writes the campaign's entry in the recipe, in place of an earlier one, prints what it learned, what it left out and why (`note:`) and
  what an entry loses, and commits the file.
  - `--engine <engine>`: default the engine of the screen's base, else the adopted one.
  - Refused, with nothing written, when there is nothing to learn:
    `campaign <slug> has no screen and no patch series: a baseline alone is not enough to learn from`; also a screen whose base arm is not plain.
- `learn --all` does it for every campaign and every engine that it measured. A campaign that cannot be read is a `note:` and stops nobody else; a
  recipe that cannot be read stops the command.
- **The commit** has only the recipes that were written: `docs(overgear): what <slug, or n campaigns> taught the recipes`. A recipe that is changed
  already refuses the command. `--dry-run` writes and commits nothing. A night with nothing left to do does the same as `--all`. `learn` without
  `--dry-run` is refused to the executor of mode 2.
- `single <slug> <file>` puts runs that a person made by hand, outside any series, beside what the campaign taught (`singles`), and commits the recipe.
  `<file>` is a JSON list of objects with the keys of [`singles`](#a-recipe-file); one from the same `source` is replaced. A single run has no verdict
  and leaves nothing out; it says that a lever was looked at, where, and under which conditions. `--engine <engine>` is needed when two recipes have
  the campaign. `learn` keeps the single runs that are there. It is refused to the executor of mode 2, as `learn` is.
- `list`: a line for each recipe. `show <name>`: one recipe, or a campaign's entries in all of them, as tables.

Exit code 0, 1 for a refusal, 2 for a mistake in the command line.

**What a campaign teaches:**

- *Values*: the arms of the screen whose verdicts were all decided.
- *Patches*: the finished series of a code job's variant. The series of a pin, of a bump or of a hand-made variant are none, and neither is a `faster`
  whose job failed or owes a check.
- *Cures*: what a series judged of a change to the engine: those of `improve`, and any other series whose sides differ in a patch, a start option, a
  variable or a word of the command line. When several changed at once, each is a cure with the others in `with`: nothing tells the parts apart.
- *Tried*: cures that explorations found worse or saw nothing in. They are no verdict.
- The baseline, what was adopted, and the minutes of the GPU.

A series with an arm that was off the card, though the card had room, teaches nothing.

## Files of the cookbook

`overgear/recipes/<arch>--<engine>--<memory>.json`, written whole by overgear and never by hand. A file that is not a recipe refuses every command
that reads it.

### A recipe file

- `schema`: 3. `key`: `arch` (for an architecture that overgear wrote, `fm-...:<base model>`), `engine`, `memory` (`vram`, `ram`, `disk`: where the
  weights live). `entries`: oldest measurement first, one for each campaign.
- Of an entry:
  - `campaign`, `measured` (the latest of `values_measured`, `patches_measured`, `cures_measured`: each part has its own time, because a night can run
    a week after the screen).
  - `model`, `weights_bytes`, `format` (the type of most of the weights), `context`, `card`.
  - `traits`: `moe`, `drafter` (`mtp`, `dflash2`, `dspark`, `none`), `swa` (some layers see a sliding window only); `null` when they are not known.
  - `build`: `family`, `pin`, `patches`, as [the build stamp](../../../docs/multi-engine.md#the-build-stamp) said when the arms ran. `null` when the
    arms disagree or it cannot be told: such an entry skips nothing and only gives hints.
  - `base`: what the values were judged on: `drafter`, `spec`, `kv_type`, `env`, `flags`, `ram_share` (the share of the layers in the RAM).
    `base_gap_pct`: how far apart the two base arms were, for each workload.
  - `baseline`, `adopted` (`engine`, `options`, `config_patch`), `phase_minutes`.
- `values`: `name`, `knob`, `change`, `verdicts`, `change_pct`, `outcome`. `patches`: `name`, `series`, `verdicts`, `outcome`.
- `cures`: `cure` (its words), `key` (without values: another campaign finds it by this), `change` (what can be given to another model: `options`,
  `extra_args`, `env`; `null` when it is only for this one), `class` (`exact`, `numerics`), `findings` (what asked for it), `with`, `series`,
  `verdicts`, `change_pct`, `outcome`.
- `tried`: `cure`, `key`, `with`, `says` (`worse`, `unclear`), `change_pct`, `source`, `at`.
- `closed_under`: the conditions of the arms that **closed** a lever, each `levers` with what those arms say. Closed are the values and the cures that
  were `slower` or `none`, what was only tried, and the patches that were `slower`, as `patch <name>`. `overgear.conditions` has the limits of what is
  enough to open one again:
  - `disk` (the model of the disk with the weights): another one; `disk_gb_s` (how fast it gave them before the start): twice, or half;
  - `ram_free_gib` (free when the engine was about to start): 8 more; `card_taken_mib` (what other programs held of the card): 1,024 fewer;
  - `copy_queue` (what an engine on Vulkan copies with: `universal` or `compute`): the other one;
  - `build` (`pin`, `patches`): another pin, or 5 patches that are new, gone or others.

  The disk is there only for a model whose weights are read from it (`disk`), the RAM and the card for one that is not all on the card. What the
  arms do not say is not there, and nobody claims that it changed: arms of before 2027 do not say their disk, those of before 2026-12-19 not the RAM.
- `singles`: runs of a person outside any series: `what`, `key` (as of a cure), `figures` (`without`, `with`) and their `unit`, `source` (where they
  are), `at`, `under` (the conditions, as above).
- `outcome`: `faster` (a workload faster and none slower), `slower`, `mixed` or `none`.

**What a campaign is told** (`overgear.cookbook_advice`):

- An entry is *fresh* when the build, the card, the format, the context and the traits are equal, and the weights within a factor of 1.5. Else it is
  *stale*: it skips nothing, and its hint says why and what it found.
- A **value** is skipped when the newest fresh entry that has it says `slower` or `none`. The entry has it only when it judged every workload that
  this campaign judges, on the same base, and with the same change; for a knob that acts at a filled context it must have judged `w4` or `cc`, and for
  one that depends on the experts in RAM the `ram_share` must be within 10 points.
- A `none` skips only when that screen could have seen a gain: every change and every gap of its base arms within 3 %.
- **What was closed under other conditions than those of now is skipped by nobody**: a value, a family or a cure of `closed_under` of which one is
  another by enough (`overgear.conditions.changed`). A hint says what changed. The campaign's own loop tries it again
  ([improve](improve.md#what-was-closed-under-other-conditions)), and so does it with a cure of which it has `singles` alone, and [`outdated`](outdated.md#overgear-outdated) lists it.
- A value that was `faster` on any workload is never skipped, and neither is a `mixed` one.
- A **family of patches** is skipped only when every variant of it was `slower`: one patch is often worth less than a series can see.
- A **cure** that was `faster` is tried first by the next loop on the same engine and memory, those of a model like this one before the others; one
  that was `slower` alone on such a model is left out by a fresh campaign. What was only tried comes last, and is tried all the same.
