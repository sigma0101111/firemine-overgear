"""`findings`: what the profile of an engine says is slow, how far each part is from its floor, and which cures to try.

A **part** is a share of a decode step, or of the reading of a prompt, that the profile times (`parts`). A part with bytes has a **floor**: the bytes that it must read over a bandwidth that
`overgear.machine` measured on this machine (the card's memory for what the card reads, the RAM for what the CPU's experts read), and `room_ms` is its time less its floor. A floor is stated only
when its bytes and its bandwidth are known; a part that is within `bound_share` of its floor is *bound by the memory* and closed unless fewer bytes go through it; and a part that is faster than its
floor has figures that cannot be right (the bytes are wrong, or a cache served them, or the profile and the machine's figures belong to other runs): it is reported as that, with no room, and never as
"no room". The bytes come from the header of the model's file (`tensor_groups`: the tensors of the trunk read once whatever the number of rows of a pass, the output head, one expert, the MTP
block) and from what the profile counted.

A **finding** is a rule over the profile, the machine and the intake (`ask`): it has a figure, a threshold, the words that say what it found, and the **cures** that the table of the engine
(`overgear/findings/<engine>.json`) names, in order. No rule and no sentence states a cause that no figure shows: what is only worth a try says that it is a try.

**The reader.** What the parts are and what the rules read is of one kind of engine: the table names its `reader` (`READERS`), and nothing here asks which engine it is. `overgear.nemofindings` reads
the step timers and the kernel recorder of strata-nemochonk, `overgear.llamafindings` the graph logger of llama.cpp on Vulkan; their docstrings say their parts and their rules. An engine that is
built from the same source as another has the other's table (`{"engine", "same_as"}`), and every engine that has no table of its own has the plain one (`plain.json`; `overgear.plainfindings`): no part and no floor, only tries.

A cure is one of:

- `arm`: a change of the start that an exploration arm gives: `extra_args` (words of the engine's command line), `options` (start options of the launcher, which the matrix plans the memory for),
  `env` (variables of the engine), and `config_patch` and `extra_argv` as a knob of the catalog writes them; `{"row_delta": n}` as an option's value is the start's value and n, `{"row": key}` what is known of the start beside its options (`findbase.Reader.row`: the larger steps for a prompt, the room for an expert cache). With `knob` the cure is a knob of `overgear/knobs`:
  its `value` by name, some `values` of it that differ in one setting (a ladder), or without either the numbers of its ladder from the start's on, up (`towards` `beyond`, the default) or down (`below`); its class and its sentence of the numerics are the
  knob's (a table may write a field for the knob's name: the rule of the finding then says which it is), and it is left out, with a note, when the knob does not apply to the start (`knobs.applicable`). With `above` (the name of an option that it sets) it is offered only to a start whose value of that option is lower: what pays for a
  larger micro-batch buys nothing for a start that has one as large. `ladder` is `{"flag" | "option" | "env": name, "values": [...]}` when a setting has a few values worth trying.
  `exact` is the class of the change as the knobs have it (`bitwise` or `rounding`: `changes` is refused), and `numerics` the knob's sentence when no gate can judge it;
- `make` (a file that overgear makes, which a later `arm` names: `{draft_vocab}`), `simulate` (a search that needs no card, then an arm), `port` (a patch that this repository has, for another engine or
  for this one, to be carried as a code job: it is in the cure only when the file is there), `patch` (a code job, with the figures in its words; with `family` it is the job of that family of
  `overgear.families`, with `faster` true the kernel bench of its job fails when no shape is faster), `upstream` (a night of the merged commits of the engine's own upstream that name the operations `about`, joined
  by commas: `overgear.scout`; the table of a family whose code is a stranger's has none) and `words` (what only a person can do).

An `arm` that the start already runs, and a `make` whose file the engine already reads, are left out; a ladder begins after the value that the start has. **The campaign's model, quantization, context
and K/V type are fixed**: a table whose cure sets one of them is refused (`load_table`).

`FINDINGS.json` and `FINDINGS.md` are written in the campaign's `findings/`; `scripts/overgear findings <slug>` makes them.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re

from overgear import changes, cli, counters, cpukernels, enginetable, flags as flags_module, fsio, knobs, llamafindings, machine, nemofindings, paths, plainfindings, trees
from overgear.campaign import Campaign, CampaignError
from overgear.common import markdown_table
from overgear.findbase import FindingsError, Reader, ranked, rounded, tensor_groups

FINDINGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "findings")
# The repository: where the patches that a `port` cure names are.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINDINGS_FILE, FINDINGS_MD_FILE = "FINDINGS.json", "FINDINGS.md"
# The readers that a table can name, and the keys that every table has.
READERS: dict[str, type[Reader]] = {"nemochonk": nemofindings.NemochonkReader, "llama": llamafindings.LlamaReader, "plain": plainfindings.PlainReader}
# The table of an engine that has none of its own.
PLAIN = "plain"
RULES = {name: rule for found in READERS.values() for name, rule in found.RULES.items()}
TABLE_KEYS = ("engine", "reader", "section", "thresholds", "groups", "not_a_speed_switch", "switch_parts", "findings")
# What no cure may set: the context and the place of the weights that the campaign's contract and the matrix decide. The K/V type is refused with any other key of a `config_patch` (`changes.normal`).
FIXED_OPTIONS = ("max_context", "kv")
BEYOND, BELOW = "beyond", "below"
FIELD = re.compile(r"\{\w+\}")  # a word of a cure that is a field of the finding, whole
# The direction of a finding that has no threshold: its figure says what the cures are a try for, and without a cure it is none.
TRIAL = "trial"

ERRORS = (FindingsError, machine.MachineError, CampaignError, OSError)


# ------------------------------------------------------------------ the table

def _table_of(engine: str) -> str:
    """The name of the file that holds the table of `engine`: its own, or `PLAIN` for an engine of the launcher (`overgear.enginetable`) that has none. The plain table is no engine's name."""
    return PLAIN if engine in enginetable.ENGINES and not os.path.exists(os.path.join(FINDINGS_DIR, engine + ".json")) else engine


def _read_table(engine: str) -> dict:
    """The table in the file `<engine>.json`, as it is written."""
    path = os.path.join(FINDINGS_DIR, engine + ".json")
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        raise FindingsError("no table of findings for %s: %s does not exist (the engines that have one: %s)" % (
            engine, path, ", ".join(sorted(name[:-5] for name in os.listdir(FINDINGS_DIR) if name.endswith(".json") and name != PLAIN + ".json")))) from None
    except (OSError, ValueError) as error:
        raise FindingsError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None


def digest(engine: str) -> str:
    """The sha256 of the table that `load_table` reads for `engine` (of the one that it is the same as): a loop that finished on another table has something new to look for. FindingsError as `load_table`."""
    own = _table_of(engine)
    name = _read_table(own).get("same_as", own)
    with open(os.path.join(FINDINGS_DIR, name + ".json"), "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def load_table(engine: str) -> dict:
    """The table of findings of `engine` (`overgear/findings/<engine>.json`, the one that it says it is the same as, or `plain.json` for an engine that has none), checked: its keys and those of its reader, its rules, and its cures (`_check_cure`).
    FindingsError for a name that is no engine's and for a table that cannot be used."""
    if engine == PLAIN:
        raise FindingsError("no table of findings for %s: it is the table of the engines that have none, and the name of no engine" % engine)
    own = _table_of(engine)
    path, table = os.path.join(FINDINGS_DIR, own + ".json"), {**_read_table(own), "engine": engine}
    if "same_as" in table:
        table = {**_read_table(table["same_as"]), "engine": engine}
    for key in TABLE_KEYS:
        if key not in table:
            raise FindingsError("%s has no `%s`" % (path, key))
    if table["reader"] not in READERS:
        raise FindingsError("%s names the reader %s, which overgear does not have (%s)" % (path, table["reader"], ", ".join(READERS)))
    reader_ = READERS[table["reader"]]
    for key in reader_.TABLE_KEYS:
        if key not in table:
            raise FindingsError("%s has no `%s`" % (path, key))
    for finding in table["findings"]:
        if finding["rule"] not in reader_.RULES:
            raise FindingsError("%s: the finding %s names the rule %s, which its reader does not have (%s)" % (path, finding["id"], finding["rule"], ", ".join(reader_.RULES)))
        for cure in finding["cures"]:
            if cure["kind"] == "upstream" and engine in trees.REVIEWED_FAMILIES:
                raise FindingsError("%s: the finding %s has an upstream cure, and the code of %s is a stranger's: only the user lets a commit of it be built" % (path, finding["id"], engine))
            if cure["kind"] == "arm":
                _check_cure("%s: the finding %s" % (path, finding["id"]), cure, engine, reader_.CLASSED)
    return table


def _check_cure(where: str, cure: dict, engine: str, classed: bool) -> None:
    """FindingsError, beginning with `where`, for an `arm` cure that no arm of the engine could be, that sets what the campaign fixes, whose ladder does not begin at the value that the cure sets, or, where
    the reader wants it (`classed`), that does not say whether the engine's arithmetic changes."""
    if FIELD.fullmatch(str(cure.get("knob"))):  # the rule says which knob it is: `_of_knob` checks the one it gets
        return
    if "knob" in cure:
        knob = _knob(where, cure, engine)
        named = [cure["value"]] if "value" in cure else cure.get("values")
        made = [value["change"] for value in knobs.every_value(knob) if named is None or value["name"] in named]
        if len(made) < len(named or [1]) or (named is None and not knob.get("ladder")) or cure.get("towards", BEYOND) not in (BEYOND, BELOW):
            raise FindingsError("%s has a cure of the knob %s that names neither a value of it nor a way along its ladder" % (where, cure["knob"]))
        if "values" in cure and _ladder_of(made, engine) is None:
            raise FindingsError("%s has a cure of the knob %s whose values %s do not differ in one setting" % (where, cure["knob"], ", ".join(named)))
        exact = knob["exact"]
    else:
        made, exact = [cure], cure.get("exact")
        if exact is None and classed:
            raise FindingsError("%s has a cure (%s) that does not say its class (`exact`: bitwise or rounding)" % (where, cure["what"]))
    if exact is not None and exact not in ("bitwise", "rounding"):
        raise FindingsError("%s has a cure (%s) of the class %s: a cure changes no answer on purpose" % (where, cure["what"], exact))
    for found in made:
        try:
            change = changes.normal(found, engine)
        except changes.ChangeError as error:
            raise FindingsError("%s: %s" % (where, error)) from None
        fixed = [name for name in change.get("options") or {} if name in FIXED_OPTIONS]
        if fixed:
            raise FindingsError("%s has a cure that sets %s, which the campaign fixes" % (where, ", ".join(fixed)))
    if "above" in cure and any(not isinstance((changes.normal(found, engine).get("options") or {}).get(cure["above"]), int) for found in made):
        raise FindingsError("%s has a cure (%s) that is for a start below its value of %s, and does not set it" % (where, cure["what"], cure["above"]))
    ladder = cure.get("ladder")
    if ladder is None:
        return
    try:
        first = changes.settings(change).get(changes.axis(ladder)[1]) if ladder.get("values") else None
    except changes.ChangeError:
        first = None
    if first is None or (first[0] if isinstance(first, tuple) and len(first) == 1 else first) != ladder["values"][0]:
        raise FindingsError("%s has a cure whose ladder %s does not begin at the value that the cure gives the setting" % (where, json.dumps(ladder)))


def _ladder_of(made: list, engine: str) -> dict | None:
    """The ladder of the changes `made` (those of some values of a knob, in order) along the one setting that they give different values; None when they differ in another way."""
    found = [changes.normal(change, engine) for change in made]
    sets = [changes.settings(change) for change in found]
    differ = [name for name in sets[0] if any(each.get(name) != sets[0][name] for each in sets)]
    if len(differ) != 1 or any(set(each) != set(sets[0]) for each in sets):
        return None
    name = differ[0]
    kind = "option" if name in (found[0].get("options") or {}) else "env" if name in (found[0].get("env") or {}) else "flag"
    return {kind: name, "values": [" ".join(each[name]) if kind == "flag" else each[name] for each in sets]}


def _knob(where: str, cure: dict, engine: str) -> dict:
    found = next((knob for knob in knobs.load(engine) if knob["id"] == cure["knob"]), None) if engine in knobs.ENGINES else None
    if found is None:
        # an engine that shares another's table may lack a knob of it: the cure is then offered by nobody
        found = next((knob for knob in knobs.load() if knob["id"] == cure["knob"]), None)
    if found is None:
        raise FindingsError("%s names the knob %s, which the catalog does not have" % (where, cure["knob"]))
    return found


# ------------------------------------------------------------------ parts

def reader(profile: dict, machine_facts: dict, intake: dict, groups: dict | None = None, table: dict | None = None, flags: dict | None = None) -> Reader:
    """The reader of the profile that its engine's table names; the table and the model's bytes (`tensor_groups`) are read when they are not given."""
    table = table or load_table(profile["engine"])
    groups = groups or tensor_groups(intake["model"]["path"], table)
    return READERS[table["reader"]](profile, machine_facts, intake, groups, table, flags)


def parts(profile: dict, machine_facts: dict, intake: dict, groups: dict | None = None, table: dict | None = None) -> list:
    """The parts of a decode step and of the reading of a prompt with their floors: `[{"part", "view", "ms", "floor_ms", "bytes", "by", "flops", "flops_max", "tflops_max", "room_ms", "room_share",
    "bound", "error"}]`, and `cut_by` for a part whose milliseconds are in other parts too (their names), the largest `room_share` (the room over the time of the part's view) first, a part with no floor, or with an `error`, after those that have one. `view` says what the time is of:
    `timers` and `card` (a decode step by the engine's step timers and by the kernel recorder), `graph` (a decode step by the graph logger of llama.cpp) or `read` (a chunk of a prompt). `by` is
    `ram`, `vram`, `matrix`, `launches` or None: what the floor is of. `groups` are the model's bytes and flops (`tensor_groups`, read from the intake's file when not given); `profile` is PROFILE.json,
    `machine_facts` the machine file's, `intake` the campaign's intake.json. FindingsError for a profile that was written before its reader's figures were."""
    return ranked(reader(profile, machine_facts, intake, groups, table).parts())


# ------------------------------------------------------------------ cures

class _Fields(dict):
    """The fields of a sentence: a name that is not one stays as it was written, `{draft_vocab}` for the file that a `make` cure writes."""

    def __missing__(self, key: str) -> str:
        return "{%s}" % key


def _said(value, fields: dict):
    """The value with the fields said in every text of it."""
    if isinstance(value, str):
        return value.format_map(_Fields(fields))
    if isinstance(value, list):
        return [_said(each, fields) for each in value]
    if isinstance(value, dict):
        return {key: _said(each, fields) for key, each in value.items()}
    return value


def _after_the_start(cure: dict, start: dict) -> dict:
    """An `arm` with a `ladder` as it is for an engine that started with one of its values: the values after that one, and the arm at the first of these. At the last value there is none (`ladder` None), and
    the arm is at that value: held when its other settings are."""
    ladder = cure["ladder"]
    values, now = ladder["values"], changes.value_in(start, ladder)
    if now not in values:
        return cure
    left = values[values.index(now) + 1:]
    return {**changes.at(cure, ladder, left[0] if left else values[-1]), "ladder": {**ladder, "values": left} if left else None}


def _of_knob(cure: dict, ctx: Reader) -> dict | None:
    """The `arm` that a cure which names a knob is for this start (the knob's change, its class, its sentence of the numerics and, along a ladder, the numbers after the start's), None when the knob does not
    apply to the start (a note says why) or has no number left."""
    knob = _knob("the table of %s" % ctx.engine, cure, ctx.engine)
    options, row = ctx.start["options"], ctx.row()
    why = knobs.applicable(knob, ctx.engine, ctx.intake, row)
    if why:
        ctx.notes.append("the cure `%s` is not offered: the knob %s does not apply to this start (%s)" % (cure["what"], knob["id"], why))
        return None
    found = {key: value for key, value in cure.items() if key not in ("knob", "value", "values", "towards")}
    found.update(exact=knob["exact"], numerics=knob["numerics"])
    by_name = {value["name"]: value["change"] for value in knobs.every_value(knob)}
    if "value" in cure:
        return {**found, **by_name[cure["value"]]}
    if "values" in cure:
        made = [by_name[name] for name in cure["values"]]
        return {**found, **made[0], "ladder": _ladder_of(made, ctx.engine)}
    now = knobs.ladder_number(knob, {"engine": ctx.engine, "options": options, "env": ctx.start["env"]}, row, None)
    kind, name = knobs.ladder_axis(knob["ladder"])
    numbers = sorted({knobs._axis_value(value["change"], knob["ladder"], ctx.engine) for value in knobs.every_value(knob)})
    left = [number for number in numbers if now is None or number > now] if cure.get("towards", BEYOND) == BEYOND else [number for number in reversed(numbers) if now is None or number < now]
    if not left:
        return None
    values = [str(number) for number in left] if kind == "env" else left
    return {**found, **knobs.ladder_value(knob, left[0], ctx.engine)["change"], "ladder": {kind: name, "values": values}}


def _resolved(cure: dict, ctx) -> dict | None:
    """An `arm` as it is for this start: its change in one form (`changes.normal`), a `row_delta` added to the start's value, a `row` what the start says under that key (its knob asks for it: `requires`); None when the start
    has no such number."""
    change = changes.normal(cure, ctx.engine)
    for name, value in (change.get("options") or {}).items():
        if isinstance(value, dict) and "row" in value:
            change["options"][name] = ctx.row()[value["row"]]
        elif isinstance(value, dict):
            now = ctx.start["options"].get(name)
            if not isinstance(now, int) or now + value["row_delta"] < 0:
                return None
            change["options"][name] = now + value["row_delta"]
    return {**{key: value for key, value in cure.items() if key not in ("options", "extra_args", "extra_argv", "env", "config_patch")}, **change}


def _arm(cure: dict, ctx) -> dict | None:
    """An `arm` of the table for this start, None when it is not offered: the knob does not apply, the start has it already or has as much of what it would raise (`above`), or no value of its ladder is left."""
    above = cure.pop("above", None)
    if "knob" in cure:
        cure = _of_knob(cure, ctx)
        if cure is None:
            return None
    if set(cure) & {"options", "extra_argv", "env", "config_patch"}:
        cure = _resolved(cure, ctx)
        if cure is None:
            return None
    if above is not None and cure["options"][above] <= (ctx.start["options"].get(above) or 0):
        return None
    if cure.get("ladder"):
        cure = _after_the_start(cure, ctx.start)
    return None if changes.held(cure, ctx.start) else cure


def _cures(cures: list, fields: dict, ctx, repo: str) -> list:
    """The cures of a finding as they are for this engine and this profile: the table's, with the fields said, in the table's order, less an `arm` that is not offered (`_arm`), a `make`
    whose flag the start has and a `port` whose patch is not in the repository, and a cure with a `when` whose field the finding does not have true. A value of a ladder whose field the finding does not have
    is left out."""
    resolved = []
    for cure in cures:
        cure = _said(copy.deepcopy(cure), fields)
        when = cure.pop("when", None)  # a field of the finding that has to be true for the cure to be offered
        if when and not fields.get(when):
            continue
        if cure.get("ladder"):
            cure["ladder"]["values"] = [value for value in cure["ladder"]["values"] if not (isinstance(value, str) and FIELD.fullmatch(value))]
        if cure["kind"] == "arm":
            cure = _arm(cure, ctx)
            if cure is None:
                continue
        if cure["kind"] == "make" and cure.get("unless_flag") in ctx.start["flags"]:
            continue
        if cure["kind"] == "port":
            directory = os.path.join(repo, cure.pop("patches"))
            match = cure.pop("match")
            found = sorted(name for name in os.listdir(directory) if match in name and name.endswith(".patch")) if os.path.isdir(directory) else []
            if not found:
                continue
            cure["patch"] = os.path.join(os.path.relpath(directory, repo), found[0])
        resolved.append(cure)
    return resolved


def ask(profile: dict, machine_facts: dict, intake: dict, groups: dict | None = None, flags: dict | None = None, repo: str = REPO, table: dict | None = None,
        notes: list | None = None, drafting: dict | None = None, steps: str | None = None, cache_room: int | None = None) -> list:
    """The findings of a profile, in the order of the table: `[{"id", "part", "workload", "value", "min", "direction", "says", "cures"}]`. `value` is the figure the rule measured and `min`
    its threshold, `direction` says on which side of it the finding is (`over`: the figure is at or over it, `under`: it is under it; `trial`: there is no threshold, the figure only says what the cure is a try for). A hit can give its own `min` and `direction` when a rule has two figures;
    `own_floor` is there, and true, when the rule compared what it names with a floor of its own: that the whole `part` is near its floor says nothing of it then.
    `says` is the table's sentence with the numbers filled in and `cures` the table's, `Cure` dicts in order (`_cures`). `flags` is the engine's FLAGS.json (`overgear.flags`) for the `unused-switch` finding, None for none;
    `groups` the model's bytes (`tensor_groups`), read from the intake's file when not given; `repo` is where the patches of the `port` cures are; `drafting` what one draft more costs (`drafting_of`), None when it
    is not known; `steps` the larger steps for a prompt that fit in the buffers of the start ("" for none, None when nobody measured them: `findbase.Reader`); `cache_room` the MiB of the expert cache that fits in the place of its layers on the card. What a rule could not judge is appended to `notes` when it is given. The profile's section is the table's `section` of PROFILE.json."""
    table = table or load_table(profile["engine"])
    ctx = reader(profile, machine_facts, intake, groups, table, flags)
    ctx.drafting, ctx.steps, ctx.cache_room = drafting, steps, cache_room
    found = []
    for entry in table["findings"]:
        for hit in ctx.RULES[entry["rule"]](ctx, entry):
            fields = {**ctx.fields(), "value": hit["value"], **hit["fields"]}
            cures = _cures(entry["cures"], fields, ctx, repo)
            direction = hit.get("direction", entry["direction"])
            if direction == TRIAL and not cures:
                continue  # it says only that something is worth a try, and nothing is left to try
            found.append({"id": entry["id"], "part": hit.get("part", entry["part"]), "workload": hit.get("workload"), "value": rounded(hit["value"], 3) if isinstance(hit["value"], float) else hit["value"],
                          "min": hit.get("min", entry["min"]), "direction": direction, "says": _said(entry["says"], fields), "cures": cures, **({"own_floor": True} if hit.get("own_floor") else {})})
    if notes is not None:
        notes.extend(ctx.notes)
    return found


def drafting_of(campaign: Campaign, profile: dict, table: dict) -> dict | None:
    """What one draft more costs on the start of the profile, by the arms that the campaign ran with its engine (`counters.draft_cost`): the `drafting` of `ask`. None for an engine that the reader `llama` does not
    read, and when the arms do not say it."""
    if table["reader"] != "llama":
        return None
    from overgear import clues  # it imports this module

    arms = [(name, record) for name, record in clues.arm_records(campaign) if record["engine"] == profile["engine"]]
    return counters.draft_cost(arms, profile[table["section"]].get("start"))


# ------------------------------------------------------------------ the files

def _cure_text(cure: dict) -> str:
    kind = cure["kind"]
    if kind == "arm":
        return "arm: `%s` (%s)%s" % (" ".join(changes.words(cure)), cure["what"], ", then %s" % ", ".join(str(value) for value in cure["ladder"]["values"][1:]) if cure.get("ladder") and len(cure["ladder"]["values"]) > 1 else "")
    if kind == "port":
        return "port: `%s` (%s)" % (cure["patch"], cure["what"])
    if kind == "simulate":
        return "simulate: %s (`%s`)" % (cure["what"], cure["command"])
    if kind == "make":
        return "make: %s (`%s`, writes `%s`)" % (cure["what"], cure["command"], cure["file"])
    if kind == "words":
        return "by hand: %s" % cure["says"]
    if kind == "upstream":
        return "upstream: %s" % cure["what"]
    return "patch: %s%s" % (cure["what"], " (the job of the family `%s`)" % cure["family"] if cure.get("family") else "")


# How the figure of a finding stands to its threshold, by its `direction`.
_STANDS = {"over": "The figure is %s, at or over %s.", "under": "The figure is %s, under %s."}


def markdown(doc: dict) -> str:
    """FINDINGS.md: the parts with their floors, then each finding with its cures."""
    lines = ["# Findings for %s (%s)" % (doc["slug"], doc["engine"]), "",
             "Machine %s measured %s: RAM %s GB/s, card %s GB/s, matrix units %s TFLOP/s." % (doc["machine"]["key"][:12], doc["machine"]["at"], doc["machine"]["ram_gbps"], doc["machine"]["vram_gbps"],
                                                                                              doc["machine"]["matrix_tflops"]), "",
             "## Parts of a decode step and of a prompt chunk, and their floors", "",
             "A floor is the bytes a part must read over a bandwidth measured on this machine, or its flops over the rate of the card's matrix units, the larger of the two (`by` says which); a part "
             "within 15 % of it is bound, and one faster than it has figures that cannot be right. The parts of the views `timers`, `card` and `graph` are a decode step's, those of `read` a prompt "
             "chunk's. `GFLOP` is what the part did (the least, then the most where the card's share is not known) and `TFLOP/s` the most that it did a second.", ""]
    rows = [(each["part"], each["view"], each["ms"], "-" if each["floor_ms"] is None else each["floor_ms"], "-" if each["bytes"] is None else "%.0f MB" % (each["bytes"] / 1e6),
             "-" if each["flops_max"] is None else "%.0f" % (each["flops_max"] / 1e9) if each["flops"] == each["flops_max"] else "%s-%.0f" % ("?" if each["flops"] is None else "%.0f" % (each["flops"] / 1e9), each["flops_max"] / 1e9),
             "-" if each["tflops_max"] is None else each["tflops_max"], each["by"] or "-", "-" if each["room_ms"] is None else each["room_ms"],
             "bound" if each["bound"] else each["error"] or "") for each in doc["parts"]]
    lines += markdown_table(["Part", "View", "ms", "Floor ms", "Bytes", "GFLOP", "TFLOP/s", "By", "Room ms", "Note"], rows)
    if not doc["parts"]:
        lines += ["No part has a time: the profile has no decode step that can be trusted."]
    lines += ["", "## Findings", ""]
    if not doc["findings"]:
        lines += ["None: no rule of the table fired."]
    for number, found in enumerate(doc["findings"], 1):
        where = " on %s" % found["workload"] if found["workload"] else ""
        lines += ["### %d. %s%s (%s)" % (number, found["id"], where, found["part"]), "", found["says"], "",
                  _STANDS[found["direction"]] % (found["value"], found["min"]) if found["direction"] in _STANDS else "The figure is %s; it has no threshold: the cures are a try." % found["value"]]
        lines += ["", "Cures, in order:", ""] + (["%d. %s" % (index, _cure_text(cure)) for index, cure in enumerate(found["cures"], 1)] or ["None that has not been done already."])
        lines += [""]
    if doc["notes"]:
        lines += ["## Notes", ""] + ["- " + note for note in doc["notes"]] + [""]
    return "\n".join(lines)


def make(campaign: Campaign, machine_facts: dict, root: str | None = None) -> dict:
    """The findings of the campaign: read `profile/PROFILE.json`, `intake.json`, for llama.cpp the arms that say what a draft costs (`drafting_of`) and, when the campaign's
    `engines/flags/<engine>/FLAGS.json` is there, the engine's unused switches; write `findings/FINDINGS.json` and `FINDINGS.md` in the dossier and return the document `{"slug", "engine", "machine", "parts",
    "findings", "notes"}`. FindingsError without a profile of the engine's section, or without a table for the engine."""
    slug = campaign.state["slug"]
    profile_path = os.path.join(campaign.dir, "profile", "PROFILE.json")
    try:
        with open(profile_path, encoding="utf-8") as stream:
            profile = json.load(stream)
        with open(os.path.join(campaign.dir, "intake.json"), encoding="utf-8") as stream:
            intake = json.load(stream)
    except FileNotFoundError as error:
        raise FindingsError("%s does not exist: `scripts/overgear profile-report %s` (and `intake`) make what the findings are read from" % (error.filename, slug)) from None
    except (OSError, ValueError) as error:
        raise FindingsError("cannot read %s: %s" % (getattr(error, "filename", None) or profile_path, getattr(error, "strerror", None) or error)) from None
    table = load_table(profile["engine"])
    if table["section"] not in profile:
        raise FindingsError("%s has no `%s` section: the profile is not of the kind that the findings of %s read" % (profile_path, table["section"], profile["engine"]))
    notes: list = []
    flags_path = flags_module.files_of(profile["engine"], campaign)[0]
    flags_doc = None
    try:
        with open(flags_path, encoding="utf-8") as stream:
            flags_doc = json.load(stream)
    except FileNotFoundError:
        notes.append("no list of the engine's switches (%s): the `unused-switch` finding was not judged (`scripts/overgear flags %s --campaign %s` makes it)" % (flags_path, profile["engine"], slug))
    except (OSError, ValueError) as error:
        notes.append("%s cannot be read (%s): the `unused-switch` finding was not judged" % (flags_path, error))
    groups = tensor_groups(intake["model"]["path"], table)
    if table["reader"] == "llama":
        machine_facts = {**machine_facts, "cpu_kernels": cpukernels.of_profile(profile, table, intake["model"]["path"])}
    ctx = reader(profile, machine_facts, intake, groups, table, flags_doc)
    found_parts = ranked(ctx.parts())
    doc = {"slug": slug, "engine": profile["engine"],
           "machine": {"key": machine.key_sha(machine_facts["key"]), "at": machine_facts.get("at"), "ram_gbps": machine.ram_gbps(machine_facts, ctx.threads()),
                       "vram_gbps": machine_facts.get("vram_read_gbps"), "pcie_gbps": machine_facts.get("pcie_h2d_gbps"), "matrix_tflops": machine_facts.get("matrix_tflops")},
           "parts": found_parts, "findings": ask(profile, machine_facts, intake, groups, flags_doc, table=table, notes=notes, drafting=drafting_of(campaign, profile, table)), "notes": notes}
    doc["notes"] = list(dict.fromkeys(ctx.notes + notes))
    directory = os.path.join(campaign.dir, "findings")
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(os.path.join(directory, FINDINGS_FILE), doc)
    fsio.write_text(os.path.join(directory, FINDINGS_MD_FILE), markdown(doc))
    campaign.journal("findings", "%d findings: %s\nfile: %s" % (len(doc["findings"]), ", ".join(each["id"] for each in doc["findings"]) or "none", os.path.join(directory, FINDINGS_FILE)))
    return doc


# ------------------------------------------------------------------ the command

def _cmd_findings(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    facts = machine.facts(args.root, measure=False)
    doc = make(campaign, facts)
    print(markdown(doc))
    for name in (FINDINGS_FILE, FINDINGS_MD_FILE):
        print("file: %s" % os.path.join(campaign.dir, "findings", name))
    return 0


def register(subparsers) -> None:
    command = cli.add_command(subparsers, "findings", "what the profile says is slow, the parts' floors on this machine and the cures to try, from PROFILE.json (no GPU)", cli.guarded(_cmd_findings, ERRORS))
    command.add_argument("slug")
    command.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
