# The cookbook

The cookbook is what a finished campaign leaves for the next one, so that nothing useless is tried twice. For each architecture, engine and place of
the weights there is one **recipe**, `overgear/recipes/<arch>--<engine>--<memory>.json` (`memory`: `vram`, `ram` when part of the weights lives in
RAM, `disk` when part is read from there). It holds one entry for each campaign: the settings that its screen tried, the changes to the engine that a
night or `improve` tried, and what each did on each workload, in the words of the verdict rule. overgear writes the recipes and nobody edits them
([A recipe file](../reference/cookbook.md#a-recipe-file)).

```bash
scripts/overgear cookbook list
scripts/overgear cookbook learn <slug>
scripts/overgear cookbook learn --all
scripts/overgear cookbook single <slug> <file>
```

You rarely need these: `adopt` learns its campaign, and a night with nothing left to do learns all of them. `single` is for runs that
somebody made by hand: they have no verdict, and the recipe says that they were made, on what and under which conditions. **Who commits them:** the command that
wrote them, at once, in a local commit.

**What it does.** It says where to start:

- `screen` leaves out a value that a campaign like this one found `slower`, or without effect when that screen could have seen one:
  `left out by the recipe`. A value that was `faster` on any workload is never left out.
- `families --make` leaves out a kind of change whose every variant was `slower`. "No difference" leaves nothing out there: one patch is often worth
  less than a series can see.
- `improve` tries first what was `faster` on a model like this one, the largest gain first, and leaves out what was `slower`.
- Everything else that a recipe knows is printed as a hint, for you to try.

**What it never replaces.** A recipe says what is tried and in which order, and nothing else: the quality, the baseline, `confirm`, `numerics` and the
calibration run as always. A value that was left out has no verdict in this campaign: write "not measured by this campaign, left out by the recipe",
never "no difference". `--no-recipe` of `screen`, `families` and `improve` measures everything.

**When a recipe goes stale.** An entry judges another campaign only when all of these are equal: the build of the engine (its pin and patches, as
[the build stamp](../../../docs/multi-engine.md#the-build-stamp) beside it says), the card, the type of the weights, the context, and the model's
traits (experts, drafter, sliding window); and when the weights are within a factor of 1.5. Otherwise it leaves nothing out and gives only hints,
which say what differs. So after an engine is built from a new pin every entry of the old build is stale at once: the first screen measures
everything, and its adoption writes the entry that works. That is no fault. **An entry with no build skips nothing for any campaign and only gives
hints.** **What was slower on another disk, with less free RAM, with another copy queue or on a much older engine is open again**: the recipe keeps
the conditions, `scripts/overgear outdated` lists the lever, and the loop of that model tries it again. What makes two values comparable, and what a
campaign teaches: [overgear cookbook](../reference/cookbook.md#overgear-cookbook).
