# Screen and knobs

## overgear screen

```
scripts/overgear screen <slug> --base arm.json [--knobs ub,kv | --without ub,kv] [--workloads u2,u5] [--rule runs=3] [--no-recipe] [--again <word>]
```

Phase 7: one arm for each value of each knob that applies, beside the base twice (`base1`, the arms in catalog order, `base2`), as the series `screen`
in a job. It prints the order, the file, and a line for each value that gets no arm, with the reason: `left out`, `not applicable`,
`left out by the recipe`, `not tried`; `recipe hint` is what an entry that no longer judges the model had found. How to read it:
[7. screen](../procedure/07-screen.md).

- `--base arm.json` (required): the base ([Arm files](arms.md#arm-files)); its `workloads` are replaced by the option.
- `--knobs`: ids of the [catalog](../KNOBS.md); default all those of the engine. Named knobs are never filtered by the recipe.
- `--without`: ids of knobs that get no arm (an install names those that the loop of `improve` tried). Not beside `--knobs` or `--again`.
- `--workloads`: the judged ones, default `u2,u5`. The exactness probe `x3` runs first in every llama.cpp arm and is never judged. The arm of a knob
  that acts at a filled context (`acts_at_fill`) is judged on `w4` too, when the context holds its prompt (`overgear.workloads.W4_MIN_CONTEXT`).
- `--no-recipe`: every value, whatever earlier campaigns found. `--rule key=value`, repeatable: as for `confirm`.
- `--again <word>`: adds the series `screen-<word>` to a finished screen, for a knob whose fastest arm was the last number tried (`next_arms` of the
  report; `next` prints the command). It needs `--knobs` and the same base; the arms are the values not made yet and the numbers of `next_arms`. The
  report must be made again after it. A phase that is decided is set back first by [overgear reopen](campaign.md#overgear-reopen).

**What gets no arm.** A knob applies when its `requires` hold and its `excludes` do not, from `intake.json` and the matrix's row of the base. Each arm
is checked alone as the first hold will check it, and one that is refused is left out with the refusal's words. A value that starts what the base
starts makes none.

**The recipe** (`overgear.cookbook_advice.ask`): a value that the newest entry judging this model found `slower`, or `none` when a gain of 3 % would
have been seen, gets no arm. An entry speaks only for the same card, build, tensor type and context, the same change on the same base, and every
workload of `--workloads`; for a knob with `acts_at_fill`, only if it judged `w4` or `cc`; for one with `depends_on_ram`, only with a like share of
the experts in RAM. A value that was `faster` anywhere is never left out. With a base that is more than a plain one, the recipe leaves nothing out
([A recipe file](cookbook.md#a-recipe-file)).

Everything is checked before the phase starts, so a refusal writes nothing. A screen with no arm to try is refused with the reason of every knob; when
it is the recipe's doing, the message has the `skip` line with its reason.

## overgear screen-report

```
scripts/overgear screen-report <slug>
```

Phase 7, after the job. Reads every series of the screen and the probe of each arm, writes `screen/SCREEN.json` and `screen/SCREEN.md`, and prints the
second, a `STOP:` line for each contradiction and `next: ...`. It can be run again. Refused while a series has not finished.

- The probe of each arm is compared with `base1`'s token by token. When the two base probes differ, no probe decides.
- **A contradiction**: the catalog says `bitwise` and the answers differ. The catalog is wrong or the build changed: the campaign stops until the
  class is fixed with evidence.
- A survivor of an engine that has no numerics (strata-inkling) is `not measured`, never cleared.
- `## Switches of the engine that nothing uses`: the count and the file of [overgear flags](engines.md#overgear-flags).

## overgear knobs

```
scripts/overgear knobs [--engine E] [--markdown]
```

Prints the catalog of the changes that overgear may make to a base, one line each; `--engine` those of one engine. `--markdown` prints
[KNOBS.md](../KNOBS.md), which is generated and never edited by hand: `scripts/overgear knobs --markdown > overgear/docs/KNOBS.md`. No GPU, no
campaign.

The data are `overgear/knobs/llama.json`, `strata-q4.json`, `strata-inkling.json` and `strata-nemochonk.json`; `overgear.knobs.load` refuses a catalog
that breaks a rule. A knob has:

- `id`, `engines`, `what`, `cost` (which cost it acts on), `history` (what was measured on this machine) and `source`.
- `exact`: `bitwise` (the same answers, token for token), `rounding` (the same model in another order of arithmetic: the text may part at a near-tie)
  or `changes` (other answers, on purpose). `evidence`: how that is known.
- `numerics`: `kl` when the gate can judge it, else the sentence that says why not.
- `acts_at_fill`: it acts at a filled context, which short prompts cannot show. `depends_on_ram`: what it does depends on how many experts the RAM
  holds. `memory_lever`: it changes only how much memory is asked for, so it gets an arm only when the plan moves (`overgear.knobs.PLACEMENT`). Each
  says why in `cost`.
- `ladder`: the number that its values step along: `{"option": name}`, `{"env": name}` or `{"extra_arg": flag}`, with `default`, `below` and `beyond`,
  the numbers to try past each end. A flag that is there twice counts by its last place, as the engine reads it.
- `requires`, `excludes`: names of `overgear.knobs.PREDICATES`.
- `values`: `name` (the arm's name, one in all the files) and `change` (`options`, `extra_argv`, `env`, `config_patch`). An option `{"row_delta": d}`
  is the base's value plus `d`, and `{"row": key}` what the base row says under `key`: `measured_steps` (the larger steps for a prompt) and
  `cache_room_mib` (the expert cache that fits in the place of the layers on the card: [The expert cache](../../../docs/multi-engine.md#the-expert-cache)).
  A llama.cpp value never writes a flag that a start option sets (`overgear.arms.OPTION_FLAGS`): the raw flag would
  replace the plan. A Strata knob puts its flags and variables in `config_patch`.

## CANDIDATES.json

`screen/CANDIDATES.json` (`screen/CANDIDATES-<word>.json` for `--again`): what the plan decided. Written with no arm too, when the recipe or
`--without` left nothing.

- `base`: the base arm's fields. `row`: the matrix's settings that the knobs were judged on, with `kv_type` (the base's `config_patch`
  `<section>.kv_type`, else the configured type), `kv_f16_only`, `measured_steps` and `cache_room_mib`. `workloads`: the judged ones.
- `arms`: `name`, `knob`, and `moved`: what else the matrix planned differently for the arm (`{option: [the base's, the arm's]}`).
- `left_out`: `knob`, `value`, `reason`. `not_applicable`: `knob`, `reason` (`needs mtp`, `every value is what the base arm has already`).
- `by_recipe`: `knob`, `value`, `reason` (`<value> was slower in <campaign> (<date>, <workload> <change> %)`). `hints`: a sentence for each entry that
  no longer judges this model. `without`: the knobs of the option.

## SCREEN.json

- `base`; `series` (those that the report is made from); `base_probe`: whether the two base arms answered the same: `identical`, `differs`, or `null`
  (not probed, or not comparable).
- `arms`: for each `name`, `knob`, `exact_class`, `numerics`, `moved`, and:
  - `verdicts`: for each workload `faster`, `slower`, `no difference measured` or `not evaluated (<why>)`; `<workload>.read` is a prompt read cold.
    `medians`: `old` and `new`, in tok/s.
  - `probe`: `identical`, `differs`, `not decidable` or `not probed` (Strata). `first_divergence`: the earliest token at which the answers part.
  - `survivor`: `faster` somewhere and `slower` nowhere. `needs_numerics`: a survivor that must pass phase 9 before its adoption.
  - `contradiction`: `null`, or `the catalog says bitwise and the probe differs at token N`.
- `left_out`, `not_applicable`, `by_recipe`: as in CANDIDATES.json.
- `next_arms`: for a knob whose fastest survivor is at an end of its ladder: `knob`, `after`, the setting (`option`, `env` or `extra_arg`) and
  `values`, at most two numbers to try next.
- `short_only`: arms whose knob acts at a filled context and that were judged on short prompts only: their word says nothing of a long one.
- `flags`: `file`, `options`, `unused`, `words`, `error`, as in [FLAGS.json](engines.md#flagsjson). `warnings`: arms that failed or were disturbed,
  and probes that cannot decide.
