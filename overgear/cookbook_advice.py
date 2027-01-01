"""What the recipes say to a campaign that starts. `advise`, a pure function over the entries of the campaign's own recipe, and `ask`, which reads that recipe: which knob values and patch families to leave out, and
why. And, from every recipe of the engine and the place of the weights, what the loop of `improve` and a research night try first, last or not at all: `cures_that_worked`, `cures_tried`, `seeds`, `lost` and
`families_that_won`.

The rules:

- An entry is *fresh* for a campaign when its build (neither side null; the stamp of the build script, `overgear.cookbook.build_of`), card, format, context and the traits of its model (neither side null) are equal and its
  `weights_bytes` is within a factor of 1.5 of the campaign's, 1.5 itself included; otherwise it is *stale*, and `stale` says each reason. So nothing is left out for a model that is of another kind, or of a kind that nobody knows.
- The entries are in the order of the recipe file, which is the order of their measurements, oldest first. What is newest is told for the values and for the families each by its
  own time, not by the entry's: the entry that screened last (`values_measured`) is the newest for a value, the one whose research night ran last (`patches_measured`) for a family,
  so that a night after an old screen does not make the screen new; entries of one moment keep their order in the file.
- A knob value is skipped when the newest fresh entry that has it says `slower` or `none`. That is decided value by value: an older fresh entry still speaks for a
  value that the newer ones do not have. `faster` and `mixed` are never skipped, and neither is a value that was `faster` on any workload the entry judged, the campaign asking for
  that workload or not (a hint says the gain). An entry *has* a value for a campaign when
  - it judged every workload the campaign judges (`workloads`; the outcome is then taken over those workloads and no others), with the same change under the same name (`changes`,
    the catalog of the campaign: another change under the name is another value);
  - its values were judged on the base arm of the campaign (`Subject.base`, the facts of `overgear.cookbook.base_facts`: the drafter, the draft size, the K/V type, the flags and
    variables of the launch and, for Strata, of the engine's run config): an entry whose base differs leaves its values unheard and says so in a hint (its patches are not about
    the base, and are read all the same). The share of the layers whose experts the host holds (`ram_share`) is not part of that equality: a value of a knob that depends on it
    (`by_ram`: the threads, the lazy loading, the experts on the CPU) is heard only from an entry whose share is within `overgear.cookbook.MAX_RAM_SHARE_GAP` (10 points) of the
    campaign's (the layers whose experts are in RAM, and for a model with none to move the layers that the card does not hold); on llama.cpp a share that is not known on either side
    (no `layers` in the intake) is not close, and both none is alike only for Strata, which has no such number;
  - a value of a knob that acts at a filled context (`at_fill`: K/V type, micro-batch, prefill) was judged on `w4` or `cc` too, and the outcome counts those workloads as well: a verdict
    on prompts of a hundred tokens says nothing of a long one;
  - and, when it says `none`, the screen could have seen a gain: every change and the gap between its two base arms, on every workload, is within the minimum relative effect of a
    verdict (`overgear.cookbook.MIN_EFFECT_PCT`, 3 percent). Else the value is tried again.
- A patch family is skipped only when every variant of it in the newest fresh entry that has it was `slower`; `none` skips nothing, because the largest single patch is worth less
  than one series can see, and is a hint instead. The family of a variant is its name `family-<id>` or `family-<id>-...`; `advise` knows no list of the ids, so the key of
  `Advice.skip_families` is the part of the variant name after `family-` with one trailing `-c<number>` or `-<number>` (the id of the code job that made the variant,
  `family-<id>-c19`) removed. An id that itself ends so would be cut short: the ids of overgear/families/*.json do not, and a test of this module fails the day one does.
  Several variants of one family in an entry (one for each job) are one family there.
- A stale entry skips nothing: `Advice.hints` says why it is stale and what it found faster.
- What a value of a cure did is told by one word, the newest of the nearest models (`_cure_words`): those of the campaign's architecture, else those with the same *traits* (`cookbook.traits_of`: the experts, the drafter, the sliding
  window), else any other. The first two are *models like this one*; a model whose traits are not known is like those of its own architecture alone. A word changes the order in which `improve` tries the cures that it has.
  That order knows no values, so a cure has one word there (`_one_word`): that of a value that a series called faster, when it has one, else the newest of the nearest.
- Of a model like this one a word does more. A cure that a series called `faster` is tried although no finding asks for it (`seeds`), and a family that won is made first (`families_that_won`). A value that a series called
  `slower` on a workload that the loop judges, with no other cure in its arm, is left out when the entry is fresh by the rule above (`lost`); when it shares the build and the card alone, or the model is not like this one, it is
  tried last. `mixed`, `none` and an exploration's words leave nothing out.
- All of this is for the conditions that a lever was closed under (`overgear.conditions`: the disk, the free RAM, what was taken of the card, the queue, the build). `opened` says which levers of an entry were closed under others
  than those of now, by enough to matter: no value, family or cure is left out for such a word, and what the campaign closed itself is tried again by its loop (`reopened`). Who asks gives the conditions of now
  (`conditions.now`); without them nothing is opened.
- An unknown outcome word or a malformed entry raises ValueError, naming the campaign. Nothing is left out silently."""

from __future__ import annotations

import dataclasses
import math
import re

from overgear import conditions, cookbook, stats, trees
from overgear.changes import ChangeError, normal, settings, words
from overgear.cookbook import FASTER, MIXED, NONE, SLOWER, moment_of

OUTCOMES = (FASTER, SLOWER, MIXED, NONE)
SKIPPED = (SLOWER, NONE)  # the outcomes of a value that a campaign leaves out (a family is left out for `slower` alone)
BETTER = (FASTER, MIXED)  # the outcomes in which a workload was faster
FILL_WORKLOADS = ("w4", "cc")  # the workloads with a filled context: the one long prompt, and Claude Code's own requests
MAX_WEIGHTS_FACTOR = 1.5  # the weights of two campaigns that are within this factor (it included) are alike
FAMILY_PREFIX = "family-"
_JOB_SUFFIX = re.compile(r"-c?[0-9]+$")
_LONG_HEX = re.compile(r"[0-9a-f]{20,}$")


@dataclasses.dataclass(frozen=True)
class Subject:
    """The campaign that asks."""
    build: dict
    card: str
    format: str
    context: int
    weights_bytes: int
    base: dict | None = None  # the facts of the base arm the values are asked on (`overgear.cookbook.base_facts`); None: no value is asked, and no entry is compared with it
    traits: dict | None = None  # what kind of model it is of (`overgear.cookbook.traits_of`); None: not known, and then no other campaign's entry is of a model like it
    campaign: str | None = None  # its slug: an entry of its own is of its own model, whatever is known of the traits
    now: dict = dataclasses.field(default_factory=dict)  # the conditions of this PC for its model (`conditions.now`); {}: not known, and every lever that is closed stays so


@dataclasses.dataclass(frozen=True)
class Advice:
    skip_values: dict  # {value name: the reason, one sentence that names the campaign, its date and its outcome}
    skip_families: dict  # {family id: the reason}
    known_values: dict  # {value name: the outcome in the newest fresh entry that judged it, over the workloads that were asked}
    hints: list  # one sentence for each stale entry (why it is stale and what was faster in it), for each entry whose base is another, and for each family that made no difference


# ------------------------------------------------------------------ the subject

def subject_of(intake: dict, engine: str, build: dict | None, base: dict | None = None, traits: dict | None = None) -> Subject:
    """The subject of a campaign's intake.json for `engine`: its `hardware_key`, the type with the most bytes of `model.quant.formats` (the first by name when two
    have as many), its `context` and its `sizes.weights_bytes`. `build` is the build of `engine` that the campaign measures, `{"family", "pin", "patches"}` of
    `overgear.cookbook.build_of` or None when it is not known (then every entry is stale). The engine is the one `build` belongs to: the intake does not change
    with it, so it is not read. `base` is the facts of the base arm of the campaign (`overgear.cookbook.base_facts`), None when no value is asked, and `traits` those of its model (`overgear.cookbook.traits_of`). ValueError, naming the campaign,
    for an intake that lacks one of these or has one that is not as it should be."""
    who = f"the intake of {intake.get('slug')!r}" if isinstance(intake, dict) and isinstance(intake.get("slug"), str) else "an intake"
    try:
        card, context, weights = intake["hardware_key"], intake["context"], intake["sizes"]["weights_bytes"]
        formats = intake["model"]["quant"]["formats"]
    except KeyError as error:
        raise ValueError(f"{who} lacks {error}: the subject of the recipe cannot be read") from None
    except TypeError:
        raise ValueError(f"{who} has a section that is not an object: the subject of the recipe cannot be read") from None
    if not isinstance(card, str) or not card:
        raise ValueError(f"{who} has no hardware_key")
    if not _is_count(context):
        raise ValueError(f"{who} has a context that is not a positive integer: {context!r}")
    if not _is_count(weights):
        raise ValueError(f"{who} has sizes.weights_bytes that is not a positive integer: {weights!r}")
    if not isinstance(formats, dict) or not formats or not all(isinstance(name, str) and _is_count_or_zero(size) for name, size in formats.items()):
        raise ValueError(f"{who} has model.quant.formats that is not a table of byte counts by GGUF type: {formats!r}")
    kind = max(sorted(formats), key=formats.__getitem__)
    return Subject(build=build, card=card, format=kind, context=context, weights_bytes=weights, base=base, traits=traits, campaign=intake.get("slug"))


# ------------------------------------------------------------------ fresh or stale

def stale(entry: dict, subject: Subject) -> list:
    """The reasons why `entry` does not judge `subject`, one phrase each, in the order build, card, format, context, weights, traits ("there" is the entry, "here" the
    subject); [] for a fresh one. A build or traits that are null on either side are a reason of their own; both null gives both. The traits of the campaign's own entry are not asked: it is the same model.
    ValueError for a malformed entry."""
    _check(entry, None)
    reasons = []
    there, here = entry["build"], subject.build
    if there is None:
        reasons.append("its build is not known")
    if here is None:
        reasons.append("the build of this campaign is not known")
    if there is not None and here is not None and there != here:
        reasons.append(f"the build differs ({_build_difference(there, here)})")
    if entry["card"] != subject.card:
        reasons.append(f"the card differs ({entry['card']} there, {subject.card} here)")
    if entry["format"] != subject.format:
        reasons.append(f"the format differs ({entry['format']} there, {subject.format} here)")
    if entry["context"] != subject.context:
        reasons.append(f"the context differs ({entry['context']} there, {subject.context} here)")
    # 1.5 is 3/2: the comparison is in integers so that exactly 1.5 is alike on every machine.
    big, small = max(entry["weights_bytes"], subject.weights_bytes), min(entry["weights_bytes"], subject.weights_bytes)
    if 2 * big > 3 * small:
        reasons.append(f"the weights differ by more than a factor of {MAX_WEIGHTS_FACTOR} "
                       f"({entry['weights_bytes'] / 1024 ** 3:.1f} GiB there, {subject.weights_bytes / 1024 ** 3:.1f} GiB here)")
    if entry["campaign"] != subject.campaign and (entry["traits"] is None or entry["traits"] != subject.traits):
        reasons += ["the traits of its model are not known"] * (entry["traits"] is None) + ["the traits of this campaign's model are not known"] * (subject.traits is None)
        if entry["traits"] is not None and subject.traits is not None:
            reasons.append(f"the model is of another kind ({cookbook.traits_text(entry['traits'])} there, {cookbook.traits_text(subject.traits)} here)")
    return reasons


def _build_difference(there: dict, here: dict) -> str:
    """The parts in which two builds differ, each with both values (a long hash is cut to 12 characters)."""
    keys = ["family", "pin", "patches"] + sorted((set(there) | set(here)) - {"family", "pin", "patches"})
    return "; ".join(f"{key} {_short(there.get(key))} there, {_short(here.get(key))} here" for key in keys if there.get(key) != here.get(key))


def _short(part) -> str:
    text = "none" if part is None else str(part)
    return text[:12] if _LONG_HEX.match(text) else text


# ------------------------------------------------------------------ what was closed under other conditions

def opened(entry: dict, now: dict) -> dict:
    """`{a lever that the entry closed (`cookbook.closed`): what is another now (`conditions.changed`)}` of those that it closed under conditions that are not those of `now`."""
    found = {}
    for group in entry["closed_under"]:
        changes = conditions.changed({name: each for name, each in group.items() if name != "levers"}, now)
        found.update(dict.fromkeys(group["levers"], changes) if changes else {})
    return found


def reopened(intake: dict, engine: str, repo: str, now: dict) -> list:
    """What the campaign of `intake` closed on `engine` under other conditions than those of `now` (`opened`) and did not judge or try since: `[{"lever", "key", "change", "class", "what", "why", "changed"}]`, for its loop, which tries
    it again, and the cures of which it has single runs alone, made under such conditions (`singles`). `change` is None for those, for a value that is sized by the launcher's row and for a cure that an exploration tried: the loop
    has them from its own findings. A K/V type is not here, because no loop changes it, and neither is a patch: a research night asks `advise`. [] for an engine that
    the intake has no row for, and for a campaign with no entry. CookbookError for a recipe file that cannot be read."""
    try:
        key = cookbook.key_of(intake, engine)
    except cookbook.CookbookError:
        return []
    entry = cookbook.entry_in(repo, key, intake.get("slug"))
    if entry is None:
        return []
    found, closed, back = [], cookbook.closed(entry), opened(entry, now)
    since = [item for item in (*entry["cures"], *entry["tried"]) if item["key"] not in back]
    for lever, changes in back.items():
        item = closed[lever]
        if "knob" in item:
            try:
                change = normal(item["change"], engine)
            except ChangeError:
                continue
            name, value, day, did = cookbook.cure_key({"kind": "arm", **change}), " ".join(words(change)), entry["values_measured"], _did(item["outcome"], 1)
            change = None if any(isinstance(each, dict) for each in (change.get("options") or {}).values()) else change  # sized by the launcher's row: the findings size it again
        elif "key" in item:
            change, name, value = item.get("change"), item["key"], _value_of(item)
            day, did = (item["at"], "was worse" if item["says"] == "worse" else "gave nothing") if "says" in item else (entry["cures_measured"], _did(item["outcome"], 1))
        else:
            continue
        if not any(each["key"] == name and _judged_again(value, _value_of(each)) for each in since):
            found.append({"lever": lever, "key": name, "change": change, "class": item.get("class") or dict.fromkeys(cookbook.CLASS_KEYS), "what": "what %s closed under other conditions" % entry["campaign"],
                          "why": "%s %s in %s (%s), but under other conditions: %s" % (lever, did, entry["campaign"], day[:10], conditions.difference(changes)), "changed": changes})
    alone = {item["key"]: (item, changes) for item in entry["singles"] if (changes := conditions.changed(item["under"], now))}
    known = {item["key"] for item in (*entry["cures"], *entry["tried"])}
    return found + [{"lever": key, "key": key, "change": None, "class": dict.fromkeys(cookbook.CLASS_KEYS), "what": item["what"],
                     "why": "%s has single runs alone (%s), under other conditions: %s" % (item["what"], item["at"][:10], conditions.difference(changes)), "changed": changes} for key, (item, changes) in alone.items() if key not in known]


# ------------------------------------------------------------------ the advice

def base_reasons(entry: dict, subject: Subject) -> list:
    """The reasons why the values of `entry` were judged on another base than `subject.base`, one phrase each; [] when the base is the same, and when the subject has no base to
    compare (nobody asks it for values). An entry whose base is not known (null) is another base. ValueError for a malformed entry."""
    _check(entry, None)
    if subject.base is None:
        return []
    if entry["base"] is None:
        return ["its base is not known"]
    difference = _base_difference(entry["base"], subject.base)
    return [f"its values were judged on another base ({difference})"] if difference else []


def _base_difference(there: dict, here: dict) -> str:
    """How two bases differ, each part with both sides: the drafter, the draft size and the K/V type, the variables set, the flags only one has."""
    parts = [f"{key} {_none(there[key])} there, {_none(here[key])} here" for key in ("drafter", "spec", "kv_type") if there[key] != here[key]]  # `ram_share` is not alike or not, `_ram_close`
    for name in sorted(set(there["env"]) | set(here["env"])):
        before, after = there["env"].get(name, _UNSET), here["env"].get(name, _UNSET)
        if before != after:
            parts.append(f"env {name} {_variable(before)} there, {_variable(after)} here")
    parts += [f"flag {flag} only there" for flag in sorted(set(there["flags"]) - set(here["flags"]))]
    parts += [f"flag {flag} only here" for flag in sorted(set(here["flags"]) - set(there["flags"]))]
    return "; ".join(parts)


_UNSET = object()


def _none(part) -> str:
    return "none" if part is None else str(part)


def _variable(value) -> str:
    return "not set" if value is _UNSET else "removed" if value is None else str(value)


# ------------------------------------------------------------------ the advice

def advise(entries: list, subject: Subject, workloads: list | None = None, changes: dict | None = None, at_fill=None, by_ram=None) -> Advice:
    """The advice of a recipe's entries for `subject`: what the newest fresh entry that has each knob value or patch family says of it (see the module's text), and the hints. The
    entries of a recipe are in the order of their measurements; the newest for a value is the one whose screen ran last (`values_measured`) and for a family the one whose research
    night ran last (`patches_measured`): a night after an old screen does not make the screen new. `workloads` are the ones the campaign judges (None: all that an entry judged),
    `changes` `{value name: the catalog's change now}` (None: not compared), `at_fill` the names of the values whose knob acts at a filled context and `by_ram` those of the values
    whose knob depends on the experts the host holds (None: none does). ValueError, naming the campaign, for an unknown outcome word or a malformed entry, stale or not."""
    for position, entry in enumerate(entries):
        _check(entry, position)
    fill, ram = set(at_fill or ()), set(by_ram or ())
    hints, heard = [], []
    for entry in entries:
        reasons = stale(entry, subject)
        if reasons:
            hints.append(_hint(entry, reasons))
            continue
        other = base_reasons(entry, subject)
        if other:
            hints.append(_base_hint(entry, other))
        heard.append((entry, not other))
        hints += _none_hints(entry)
    values: dict = {}    # name -> (entry, the value's dict, its outcome over the judged workloads, the workloads, whether a `none` was a proof, the workloads it was faster on that were not asked)
    for entry, same_base in sorted(((entry, same) for entry, same in heard if same and entry["values_measured"]), key=lambda found: moment_of(found[0]["values_measured"])):
        for item in entry["values"]:
            seen = _seen(entry, item, workloads, changes, item["name"] in fill, item["name"] in ram, subject)
            if seen is not None:
                values[item["name"]] = (entry, item) + seen
    families: dict = {}  # family id -> (entry, the variants that were all slower, or None)
    for entry in sorted((entry for entry, same in heard if entry["patches_measured"]), key=lambda found: moment_of(found["patches_measured"])):
        back = opened(entry, subject.now)
        for family_id, slower in _families_of(entry).items():
            families[family_id] = (entry, None if slower and any("patch " + name in back for name in slower) else slower)
    skip_values, known_values = {}, {}
    for name, (entry, item, outcome, judged, proof, elsewhere) in values.items():
        if not proof:
            continue
        since = opened(entry, subject.now).get(name)
        if outcome in SKIPPED and since:
            hints.append("%s is tried again: it %s in %s (%s), but under other conditions: %s." % (name, _did(outcome, 1), entry["campaign"], _day(entry, "values_measured"), conditions.difference(since)))
            continue
        if not elsewhere:
            known_values[name] = outcome
        if outcome in SKIPPED:
            if elsewhere:  # faster where this screen does not look: never left out
                hints.append(_faster_elsewhere(entry, item, elsewhere))
            else:
                skip_values[name] = _why_value(entry, item, outcome, judged)
    return Advice(
        skip_values=skip_values,
        skip_families={family_id: _why_family(entry, slower, SLOWER) for family_id, (entry, slower) in families.items() if slower},
        known_values=known_values,
        hints=hints)


def _seen(entry: dict, item: dict, workloads: list | None, changes: dict | None, fill: bool, by_ram: bool, subject: Subject) -> tuple | None:
    """(the outcome, the workloads it is over, whether it is a proof, the workloads the value was `faster` on that are not among them) of a value of an entry for a campaign that
    judges `workloads`, or None when the entry has nothing to say of it: it did not judge every one of them, or the catalog's change under that name is another (`changes`), or the
    value acts at a filled context (`fill`) and the entry judged neither `w4` nor `cc`, or the value depends on the experts the host holds (`by_ram`) and the share of the layers
    whose experts it held was not within `MAX_RAM_SHARE_GAP` of this campaign's. The workloads of a value that acts at fill are the campaign's and those of `FILL_WORKLOADS`
    that the entry judged, and of any value the read cell (`<workload>.read`, `stats.READ_SUFFIX`) of each workload that is judged, when the entry has one: a faster reading of `w4` was a gain
    "elsewhere" and a slower one "no difference" for a value that does not act at fill (`cpu_threads`: `threads16` read `w4` in 121.6 s against 133.0). The outcome of `none` is no proof when the screen could not have seen a gain (`_could_see`); any other outcome is."""
    if changes is not None and item["change"] != changes.get(item["name"]):
        return None
    if by_ram and not _ram_close(entry["base"], subject.base, subject.build):
        return None
    verdicts = item["verdicts"]
    judged = list(verdicts if workloads is None else workloads)
    if any(workload not in verdicts for workload in judged):
        return None
    if fill:
        if not any(workload in verdicts for workload in FILL_WORKLOADS):
            return None
        judged += [workload for workload in FILL_WORKLOADS if workload in verdicts and workload not in judged]
        judged += [workload for workload in verdicts if workload.endswith(stats.READ_SUFFIX) and workload not in judged]  # what it does to a long prompt's reading is its verdict at fill
    judged += [reading for workload in list(judged) if (reading := workload + stats.READ_SUFFIX) in verdicts and reading not in judged]  # a workload that is judged has its prompt reading judged too
    outcome = cookbook.outcome_of({workload: verdicts[workload] for workload in judged})
    if outcome is None:
        return None
    elsewhere = sorted(workload for workload, word in verdicts.items() if word == stats.FASTER and workload not in judged)
    return outcome, judged, outcome != NONE or _could_see(entry, item, judged), elsewhere


def _ram_close(there: dict | None, here: dict | None, build: dict | None) -> bool:
    """Whether the weights the host holds are alike in two bases: the share of the layers that are in RAM is within `MAX_RAM_SHARE_GAP`. An engine that places its weights by its own
    rules (Strata: `build` of a family that is not llama.cpp's) has none on either side, and then alike. On llama.cpp a share that is not known (the intake has no `layers`) on either
    side is not alike, however the other reads: nothing says how much of the model the host holds. A base that is not known is not alike."""
    if there is None or here is None:
        return False
    before, after = there["ram_share"], here["ram_share"]
    if before is None or after is None:
        return before is None and after is None and build is not None and not trees.is_llama(build["family"])
    return abs(before - after) <= cookbook.MAX_RAM_SHARE_GAP + 1e-9


def _within(pct) -> bool:
    return pct is not None and abs(pct) <= cookbook.MIN_EFFECT_PCT


def _could_see(entry: dict, item: dict, judged: list) -> bool:
    """Whether the screen of `entry` could have seen a gain on every workload of `judged`: the change of the value and the gap between the two base arms, each known and within the
    minimum effect of a verdict (a gain has to be more than 3 percent of the base, and more than the gap, to be called faster)."""
    return all(_within(item["change_pct"].get(workload)) and _within(entry["base_gap_pct"].get(workload)) for workload in judged)


def _variants_of(entry: dict) -> dict:
    """{family id: [the patches of the entry that are variants of it]}, in the order the families first appear."""
    groups: dict = {}
    for item in entry["patches"]:
        family_id = _family_of(item["name"])
        if family_id is not None:
            groups.setdefault(family_id, []).append(item)
    return groups


def _families_of(entry: dict) -> dict:
    """{family id: the names of its variants when every one of them was `slower`, else None} for the patch variants of an entry that are those of a family. A family is left out only
    for `slower` in every variant; a variant that was `faster`, `mixed` or `none` keeps it in."""
    found = {}
    for family_id, items in _variants_of(entry).items():
        found[family_id] = [item["name"] for item in items] if all(item["outcome"] == SLOWER for item in items) else None
    return found


def _none_hints(entry: dict) -> list:
    """One hint for each family of the entry that made no difference in some variant and had none better: the effect was too small for one series to see."""
    hints = []
    for family_id, items in _variants_of(entry).items():
        names = [item["name"] for item in items if item["outcome"] == NONE]
        if names and not any(item["outcome"] in BETTER for item in items):
            hints.append(f"{_list(names)} made no difference in {entry['campaign']} ({_day(entry, 'patches_measured')}): the effect was too small for one series to see "
                         f"(a series judges a change of {cookbook.MIN_EFFECT_PCT:g} % or more), so the family is not left out.")
    return hints


def _family_of(variant: str) -> str | None:
    """The family id of a variant name: what follows `family-` with one trailing `-c<number>` or `-<number>` removed; None for a name that is not a family's
    (`exam-...`). ValueError for a name that has no id left."""
    if not variant.startswith(FAMILY_PREFIX):
        return None
    family_id = _JOB_SUFFIX.sub("", variant[len(FAMILY_PREFIX):], count=1)
    if not family_id:
        raise ValueError(f"the variant name {variant!r} has no family id")
    return family_id


# ------------------------------------------------------------------ the sentences

def _day(entry: dict, key: str = "measured") -> str:
    """The day an entry was measured, from its `measured` (an ISO time with an offset) or from `values_measured` or `patches_measured`, which say when its screen and its research
    nights ran: the date as the entry writes it."""
    return entry[key][:10]


def _why_value(entry: dict, item: dict, outcome: str, judged: list) -> str:
    """`v was slower in <campaign> (<day>, u2 -8.7 %)`: the change quoted is that of the workload that decided the outcome, the largest of the ones that were slower for `slower`,
    of all the judged ones for `none`."""
    decisive = [workload for workload in judged if item["verdicts"][workload] == stats.SLOWER] if outcome == SLOWER else judged
    change = _largest_change(item["change_pct"], decisive)
    detail = f", {change}" if change else ""
    return f"{item['name']} {_did(outcome, 1)} in {entry['campaign']} ({_day(entry, 'values_measured')}{detail})"


def _why_family(entry: dict, names: list, outcome: str) -> str:
    return f"{_list(names)} {_did(outcome, len(names))} in {entry['campaign']} ({_day(entry, 'patches_measured')})"


def _did(outcome: str, count: int) -> str:
    if outcome in (FASTER, SLOWER):
        return ("was " if count == 1 else "were ") + outcome
    return "made no difference"


def _hint(entry: dict, reasons: list) -> str:
    return (f"{entry['campaign']} ({_day(entry)}) is stale for this campaign because {_list(reasons)}; "
            f"it found {_list(_better(entry, patches=True)) if _better(entry, patches=True) else 'nothing faster'}.")


def _faster_elsewhere(entry: dict, item: dict, workloads: list) -> str:
    """The hint of a value that would have been left out but was faster on a workload that this campaign does not judge: it is made, and the gain is said."""
    gains = [f"{workload} {_signed(item['change_pct'][workload])} %" if item["change_pct"].get(workload) is not None else workload for workload in workloads]
    return (f"{item['name']} was faster in {entry['campaign']} ({_day(entry, 'values_measured')}) on {_list(gains)}, which this screen does not judge, so it is not left out "
            f"whatever it did on the others.")


def _base_hint(entry: dict, reasons: list) -> str:
    better = _better(entry, patches=False)
    return f"{entry['campaign']} ({_day(entry)}) does not judge the values of this campaign because {_list(reasons)}; it found {_list(better) if better else 'nothing faster'}."


def _better(entry: dict, patches: bool) -> list:
    """What an entry found faster, as phrases: each value `faster` or `mixed` with its largest gain among the workloads that were faster, and with `patches` each variant too."""
    found = []
    for item in entry["values"]:
        if item["outcome"] in BETTER:
            gain = _largest_gain(item)
            found.append(f"{item['name']} {item['outcome']}" + (f" ({gain})" if gain else ""))
    if patches:
        found += [f"{item['name']} {item['outcome']}" for item in entry["patches"] if item["outcome"] in BETTER]
    return found


def _largest_change(change_pct: dict, workloads: list) -> str | None:
    """`u2 -8.7 %`: the workload of `workloads` with the change of the largest size (the first by name when two are as large) and its change; None when none has one."""
    known = {workload: change_pct[workload] for workload in workloads if change_pct.get(workload) is not None}
    if not known:
        return None
    workload = max(sorted(known), key=lambda name: abs(known[name]))
    return f"{workload} {_signed(known[workload])} %"


def _gain_of(item: dict) -> tuple | None:
    """(the workload that was faster with the largest gain, that gain in percent); None when none that was faster has one."""
    gains = {workload: pct for workload, pct in item["change_pct"].items() if pct is not None and pct > 0 and item["verdicts"].get(workload) == stats.FASTER}
    if not gains:
        return None
    workload = max(sorted(gains), key=gains.__getitem__)
    return workload, gains[workload]


def _largest_gain(item: dict) -> str | None:
    """`u2 +9.5 %`: the gain of `_gain_of` in words, None without one."""
    gain = _gain_of(item)
    return None if gain is None else f"{gain[0]} {_signed(gain[1])} %"


def _signed(pct: float) -> str:
    """One decimal and a sign; a change that rounds to zero has none."""
    rounded = round(pct, 1) + 0.0  # + 0.0: -0.0 becomes 0.0
    return "0.0" if rounded == 0 else f"{rounded:+.1f}"


def _list(items: list) -> str:
    """`a`, `a and b`, `a, b and c`."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------ what an entry has to be

def _is_count(number) -> bool:
    return isinstance(number, int) and not isinstance(number, bool) and number > 0


def _is_count_or_zero(number) -> bool:
    return isinstance(number, int) and not isinstance(number, bool) and number >= 0


def _check(entry, position: int | None) -> None:
    """ValueError, naming the campaign (or the position of the entry in the recipe when it has none), unless `entry` has every part that the advice reads and
    each outcome is one of `OUTCOMES`."""
    campaign = entry.get("campaign") if isinstance(entry, dict) else None
    if isinstance(campaign, str) and campaign:
        who = f"the recipe entry of {campaign}"
    else:
        who = "an entry of the recipe" if position is None else f"entry {position} of the recipe"

    def bad(why: str):
        raise ValueError(f"{who} is malformed: {why}")

    if not isinstance(entry, dict):
        bad("it is not an object")
    if not isinstance(campaign, str) or not campaign:
        bad("it has no campaign")
    for key in ("measured", "card", "format"):
        if not isinstance(entry.get(key), str) or not entry[key]:
            bad(f"`{key}` is not a text")
    for key in ("measured", "values_measured", "patches_measured", "cures_measured"):
        if key not in entry or (entry[key] is None and key == "measured"):
            bad(f"`{key}` is missing")
        if entry[key] is not None:
            try:
                cookbook.moment_of(entry[key], f"`{key}`")
            except cookbook.CookbookError as error:
                bad(str(error))
    for key in ("context", "weights_bytes"):
        if not _is_count(entry.get(key)):
            bad(f"`{key}` is not a positive integer: {entry.get(key)!r}")
    for key in ("build", "traits"):
        if key not in entry or not (entry[key] is None or isinstance(entry[key], dict)):
            bad(f"`{key}` is neither an object nor null")
    base = entry.get("base", _UNSET)
    if base is _UNSET or not (base is None or (isinstance(base, dict) and set(base) == set(cookbook.BASE_KEYS) and isinstance(base["env"], dict) and isinstance(base["flags"], list)
                                              and (base["ram_share"] is None or (isinstance(base["ram_share"], (int, float)) and not isinstance(base["ram_share"], bool))))):
        bad("`base` is neither null nor the facts of a base arm (drafter, spec, kv_type, env, flags and ram_share)")
    gaps = entry.get("base_gap_pct")
    if not isinstance(gaps, dict) or not all(gap is None or (isinstance(gap, (int, float)) and not isinstance(gap, bool) and math.isfinite(gap)) for gap in gaps.values()):
        bad("`base_gap_pct` is not a table of percentages by workload")
    for key in ("values", "patches"):
        if not isinstance(entry.get(key), list):
            bad(f"`{key}` is not a list")
    for key, listed in (("values_measured", entry["values"]), ("patches_measured", entry["patches"])):
        if (entry[key] is None) != (not listed):
            bad(f"`{key}` is null exactly when there are no {key.split('_')[0]}")
    names = set()
    for item in entry["values"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            bad(f"a value has no name: {item!r}")
        if item["name"] in names:
            bad(f"the value {item['name']} is there twice")
        names.add(item["name"])
        _check_outcome(item, "value", bad)
        verdicts = item.get("verdicts")
        if not isinstance(verdicts, dict) or not verdicts or not all(isinstance(workload, str) and word in cookbook.WORDS for workload, word in verdicts.items()):
            bad(f"the verdicts of the value {item['name']} are not a word of {', '.join(cookbook.WORDS)} for each workload")
        if not isinstance(item.get("change"), dict):
            bad(f"the value {item['name']} has no change (the object of the knob catalog)")
        change_pct = item.get("change_pct")
        if not isinstance(change_pct, dict) or not all(
                pct is None or (isinstance(pct, (int, float)) and not isinstance(pct, bool) and math.isfinite(pct)) for pct in change_pct.values()):
            bad(f"`change_pct` of the value {item['name']} is not a table of numbers by workload")
    for item in entry["patches"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            bad(f"a patch has no name: {item!r}")
        _check_outcome(item, "patch", bad)
        _family_or_bad(item["name"], bad)


def _check_outcome(item: dict, kind: str, bad) -> None:
    if item.get("outcome") not in OUTCOMES or not isinstance(item.get("outcome"), str):
        bad(f"the outcome of the {kind} {item['name']} is {item.get('outcome')!r}, not one of {', '.join(OUTCOMES)}")


def _family_or_bad(name: str, bad) -> None:
    try:
        _family_of(name)
    except ValueError as error:
        bad(str(error))


def _near(intake: dict, engine: str, repo: str, traits: dict | None) -> list:
    """`[(how near the campaign is, an entry)]` of every recipe of `engine` with the memory placement of the intake's row: 2 for the intake's own architecture, 1 for another one whose model has the same `traits`
    (`cookbook.traits_of`; traits that are not known, on either side, are the same as nothing), 0 for the others. [] for an engine that the intake has no row for. CookbookError for a recipe that cannot be read."""
    try:
        key = cookbook.key_of(intake, engine)
    except cookbook.CookbookError:
        return []
    return [(2 if found["arch"] == key["arch"] else 1 if traits is not None and entry["traits"] == traits else 0, entry)
            for found, listed in cookbook.recipes(repo) if (found["engine"], found["memory"]) == (key["engine"], key["memory"]) for entry in listed]


def _value_of(item: dict) -> str | None:
    """The value of a cure or of a tried item, in words (`spec=5`, `--promote 8`), None for a kind of cure that has none: a patch is in the engine or not. A tried item names every value that was tried: `spec=3/7`."""
    if item["key"].partition(" ")[0] not in ("arm", "make", "simulate"):
        return None
    return " ".join(words(item["change"])) if item.get("change") else item["cure"].partition(" (")[0]


def _judged_again(value: str | None, later: str | None) -> bool:
    """Whether a later word about a cure, on the value `later`, is about the value `value` too."""
    ours, theirs = (value or "").split(), (later or "").split()
    return len(ours) == len(theirs) and all(one.rpartition("=")[0] == other.rpartition("=")[0] and one.rpartition("=")[2] in other.rpartition("=")[2].split("/") for one, other in zip(ours, theirs))


def _cure_words(intake: dict, engine: str, repo: str, traits: dict | None) -> dict:
    """`{the key of a cure: [(the entry, "cure" or "tried", the cure or the tried item, whether the entry is of a model like this one)]}`: the words of the recipes about each cure of `engine` with the memory placement of the
    intake's row, one for each value that was judged, the one that stands over the others last. The word of the intake's own architecture stands over that of an architecture whose model has the same `traits`, and that over
    the others' (`_near`; the first two are the models like this one), and within each the newest (a cure's by `cures_measured`, a tried one's by the time of its exploration) over the older, a cure that a series judged and a
    cure that explorations saw nothing in alike. {} for an engine that the intake has no row for. CookbookError for a recipe that cannot be read."""
    ranked = []
    for near, entry in _near(intake, engine, repo, traits):
        ranked += [((near, moment_of(entry["cures_measured"])), entry, "cure", cure) for cure in entry["cures"]]
        ranked += [((near, moment_of(item["at"])), entry, "tried", item) for item in entry["tried"]]
    found: dict = {}
    for rank, entry, kind, item in sorted(ranked, key=lambda word: word[0]):
        held = [word for word in found.get(item["key"], []) if not _judged_again(_value_of(word[2]), _value_of(item))]
        found[item["key"]] = held + [(entry, kind, item, rank[0] > 0)]
    return found


def _one_word(held: list) -> tuple:
    """The word about a cure whatever its value, from those about each of its values (`_cure_words`): the one that stands over the others, but one that saw no gain in another value leaves it to a series that called this one
    faster. What won at `spec=5` is not lost because somebody tried `spec=3` after it (`cookbook._last_word` is the same rule inside one campaign)."""
    return next((word for word in reversed(held) if word[1] == "cure" and word[2]["outcome"] == FASTER), held[-1])


def cures_that_worked(intake: dict, engine: str, repo: str, traits: dict | None = None) -> dict:
    """`{the key of a cure (`cookbook.cure_key`): a sentence}` of the cures that a series called faster, and slower nowhere, on `engine` with the memory placement of the intake's row: what the loop of `improve`
    tries first. The word about a cure is the newest of the recipe of the intake's own architecture, then of the architectures whose model has the same `traits` (`cookbook.traits_of`), then of the others
    (`_cure_words`, `_one_word`); a cure that was faster and was then seen to give nothing at the same value is no longer here. Nothing else is compared: the cures of another build, card or size change the order of the tries and leave
    nothing out, and every try is measured. {} for an engine that the intake has no row for. CookbookError for a recipe file that cannot be read."""
    found = {name: _one_word(held) for name, held in _cure_words(intake, engine, repo, traits).items()}
    return {name: _why_cure(entry, item) for name, (entry, kind, item, _) in found.items() if kind == "cure" and item["outcome"] == FASTER}


def cures_tried(intake: dict, engine: str, repo: str, traits: dict | None = None) -> dict:
    """`{the key of a cure: a sentence}` of the cures whose word (`_one_word`) is an exploration that saw nothing in them or found them worse: what the loop of `improve` tries after the others of
    its kind. It is no verdict (one arm cannot say `slower`) and leaves nothing out: only the order changes, and every try is measured. {} for an engine that the intake has no row for."""
    found = {name: _one_word(held) for name, held in _cure_words(intake, engine, repo, traits).items()}
    return {name: _why_tried(entry, item) for name, (entry, kind, item, _) in found.items() if kind == "tried"}


def seeds(intake: dict, engine: str, repo: str, traits: dict | None) -> list:
    """What the loop of `improve` tries first though no finding asks for it: `[{"key", "change", "class", "what", "why"}]` of the cures whose word (`_one_word`) is a series that called them faster on a model like
    this one (its architecture, or the same `traits`) and whose change another model can be given, the largest gain first. A cure whose word is the campaign's own is none: its own loop measured it, and went on from
    there. [] for an engine that the intake has no row for. CookbookError for a recipe file that cannot be read."""
    won = [(entry, item) for entry, kind, item, alike in map(_one_word, _cure_words(intake, engine, repo, traits).values())
           if alike and kind == "cure" and item["outcome"] == FASTER and item["change"] is not None and entry["campaign"] != intake.get("slug")]
    won.sort(key=lambda found: -(_gain_of(found[1]) or ("", 0.0))[1])  # one that has no figure is the last
    return [{"key": item["key"], "change": item["change"], "class": item["class"], "what": "what a series called faster in %s" % entry["campaign"], "why": _why_cure(entry, item)} for entry, item in won]


def lost(intake: dict, engine: str, repo: str, traits: dict | None, build: dict | None, workloads: list, now: dict | None = None) -> list:
    """What a series called slower, `[{"settings", "why", "skips"}]`, to a loop that judges on `workloads`: the settings (`changes.settings`) of the cures whose newest word of the nearest models (the last of `_cure_words`) is a series of that cure alone (no other cure
    was in its arm) that was slower on one of them, in its decode or in the reading of its prompt, and faster nowhere, and whose change another model can be given. One is enough, because a loop keeps nothing that is slower
    anywhere; a loss on other workloads alone says nothing of these. With `skips` the loop of `improve` leaves the value out: the entry is of a model like this one (its architecture, the same `traits`, or the campaign
    itself) and is fresh for the campaign by the rule of a knob's value (`stale`: build, card, format, context and a like size; `build` is the build of `engine` that the campaign measures, `cookbook.build_of`). Without it the
    entry shares the build and the card alone and `why` says what differs: the cure goes to the end of the order and is still tried. A loss on another build or card, or on one that is not known, is not here. An exploration's
    `worse` is none: one arm is no verdict. Neither is a loss under other conditions than those of `now` (`opened`; None: not known). CookbookError for a recipe file, or an intake, that cannot be read."""
    found = []
    for *_, (entry, kind, item, _) in _cure_words(intake, engine, repo, traits).values():
        if kind != "cure" or item["outcome"] != SLOWER or item["with"] or item["change"] is None or build is None or entry["build"] != build or item["key"] in opened(entry, now or {}):
            continue
        judged = {cell: word for cell, word in item["verdicts"].items() if cell.removesuffix(stats.READ_SUFFIX) in workloads}
        if stats.SLOWER not in judged.values():
            continue
        try:
            subject = subject_of(intake, engine, build, traits=traits)
            reasons = stale(entry, subject)
        except ValueError as error:
            raise cookbook.CookbookError(str(error)) from None
        if entry["card"] == subject.card:
            found.append({"settings": settings(item["change"]), "why": _why_cure(entry, {**item, "verdicts": judged}) + (", but " + _list(reasons) if reasons else ""), "skips": not reasons})
    return found


def families_that_won(intake: dict, engine: str, repo: str, traits: dict | None) -> dict:
    """`{family id: a sentence}` of the patch families of which a series called a variant faster on a model like this one (its architecture, or the same `traits`), with the memory placement of the intake's row: what a
    research night makes first. The newest entry that has the family says it, and the own architecture's stands over the others'. {} for an engine that the intake has no row for. CookbookError for a recipe file
    that cannot be read."""
    judged = [((near, moment_of(entry["patches_measured"])), entry) for near, entry in _near(intake, engine, repo, traits) if near and entry["patches"]]
    words = {family_id: (entry, items) for _, entry in sorted(judged, key=lambda found: found[0]) for family_id, items in _variants_of(entry).items()}  # the last of a family stands
    return {family_id: _why_family(entry, names, FASTER) for family_id, (entry, items) in words.items() if (names := [item["name"] for item in items if item["outcome"] == FASTER])}


def _why_cure(entry: dict, cure: dict) -> str:
    """`v` was faster in <campaign> (<day>, cc +15.8 %)`, or slower: the change quoted is the largest of the workloads that decided it."""
    change = _largest_gain(cure) if cure["outcome"] == FASTER else _largest_change(cure["change_pct"], [workload for workload, word in cure["verdicts"].items() if word == stats.SLOWER])
    return "`%s` was %s in %s (%s%s)%s" % (cure["cure"], cure["outcome"], entry["campaign"], _day(entry, "cures_measured"), ", " + change if change else "",
                                          ", together with %s" % _list(cure["with"]) if cure["with"] else "")


def _why_tried(entry: dict, item: dict) -> str:
    change = _largest_change(item["change_pct"], list(item["change_pct"]))
    return "`%s` %s in %s (%s%s)%s" % (item["cure"], "was worse" if item["says"] == "worse" else "gave nothing", entry["campaign"], item["at"][:10], ", " + change if change else "",
                                      ", together with %s" % _list(item["with"]) if item["with"] else "")


def ask(intake: dict, engine: str, repo: str, traits: dict | None, workloads: list | None = None, base=None, changes: dict | None = None, at_fill=None, by_ram=None, config: dict | None = None) -> tuple:
    """(the recipe's key, its `Advice`) for a campaign's intake.json and one engine, from the recipes of the repository `repo`, for a campaign whose model has the `traits` of `overgear.cookbook.traits_of` and that judges `workloads` on the base arm
    `base` (the facts of `overgear.cookbook.base_facts`, or a function that makes them: it is called only when there is an entry to compare, because the facts of a base arm cost a
    launch plan); `changes`, `at_fill` and `by_ram` are those of `advise`, and the launcher's `config` gives the conditions of this PC (`conditions.now`; None: nothing is opened). The key is None when the intake names no recipe for the engine (a row with no config), and the advice is None
    when the recipe has no entry or no file: asking never refuses for a recipe that is not there. CookbookError for a recipe file that cannot be read (not UTF-8 text, not JSON,
    not a recipe) and for one that cannot be judged, with the message that says what is wrong."""
    try:
        key = cookbook.key_of(intake, engine)
        cookbook.path_of(key)
    except cookbook.CookbookError:
        return None, None
    try:
        entries = cookbook.read(key, repo)
    except cookbook.CookbookError:
        raise
    except ValueError as error:
        raise cookbook.CookbookError(str(error)) from None
    if not entries:
        return key, None
    facts = base() if callable(base) else base  # what it raises is the caller's: it is not the recipe's fault
    try:
        return key, advise(entries, dataclasses.replace(subject_of(intake, engine, cookbook.build_of(engine), facts, traits), now=conditions.now(config, intake, engine) if config else {}), workloads, changes, at_fill, by_ram)
    except cookbook.CookbookError:
        raise
    except ValueError as error:
        raise cookbook.CookbookError(str(error)) from None
