"""`families`: the costs a profile names, turned into patch jobs for the brain.

The profile phase writes `<campaign>/profile/PROFILE.json`: for llama.cpp the decode graph's nodes and the share of each op of its time, for Strata the
GPU stages of a decode window and what each takes. A **family** is one kind of change that goes after one such cost: it says which figure of the profile it acts
on and from what size (`acts_on`), what to ask of the driver in words that carry the profile's own numbers (`goal`), where to look (`files_hint`), how overgear
judges the result (`checks`, one of them a took-effect check that fails on the unchanged tree) and on which workloads the result is measured. The families of
an engine are the table `overgear/families/<engine>.json`, `{"families": [...]}` as the knob catalog is `{"knobs": [...]}`; `load` reads and checks it.

`applicable` says which families a campaign's profile asks for (a family applies when its figure is at or over its `min`), and `make` makes of them the
patch jobs of one batch, the work of a research night: each is a `patch` job of the profile's engine family on the pin and every patch of firemine
(`code.new`), with a speed series of the job's variant against the base variant of the same job (`batch.speed_entry`, asking for the numerics of a faster
variant), in the campaign that was profiled. The pieces that a scouted job also needs (the engine's family and flavour, the refusal of `llama-hip`, the check
of the speed arm) are `overgear.scout`'s.

A figure, and a field of a goal, is a dotted path in PROFILE.json (`strata.stages.0.share`: a number in a path indexes a list) or a rule of this module
(`RULES`: what the profile says in another form, as the share of the decode graph outside the matrix products). The text of a family, its goal, its files and its
checks, may hold `{{name}}`: the built-in fields `figure` and `threshold` (percentages), `model_id` (the model the profile is of), and the family's `fields`.

A night starts from what the last one learned. The recipe of the campaign's intake and the profile's engine (`overgear.cookbook`) holds what finished campaigns measured on
the same architecture, engine and memory placement, and `overgear.cookbook_advice.advise` says from it which families are known to be slower here (`skip_families`: the
id of the family and why: every variant that was tried was slower) and what the hints say: what a stale entry found, and that a family made no difference (a series cannot see a
change of less than 3 %, and the largest single patch is worth less, so `none` never leaves a family out). The listing marks a skipped family with its reason and prints the hints;
`make` without names leaves it out and says so, says the hints, refuses a night in which every family that applies is left out, and makes a family that is named whatever the recipe says. A family of which a series
called a variant faster on a model like this one (its architecture, or the same traits: `recipe_winners`) is listed and made before the others, with the campaign that says it. The recipe replaces no measurement and
`--no-recipe` ignores it: nothing is left out, and the order is the table's. A family is known to the recipe by the name of the job that measured it: the job is labelled `family-<id>` and its series is
`family-<id>-<job>`, and the cookbook takes the id back by removing a trailing `-c<number>` or `-<number>`."""

from __future__ import annotations

import json
import os
import re
import shlex
from decimal import ROUND_HALF_UP, Decimal

from firemine import config as firemine_config
from overgear import batch, checks, cli, code, cookbook, cookbook_advice, drivers, enginetable, findings, llamafindings, machine, numerics, paths, profile, scout, shaderbench, trees, workloads
from overgear.campaign import Campaign
from overgear.common import is_number as _is_number

# The tables: next to this module, in the repository. A test points it at a temporary directory.
FAMILIES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "families")
# The engines that have a table, and the section of PROFILE.json that holds their figures.
SECTIONS = {name: enginetable.FAMILIES[engine.family].server for name, engine in enginetable.ENGINES.items() if engine.experiments == name}
ENGINES = tuple(SECTIONS)
# An engine whose families are another's: the other llama.cpp builds have the same Vulkan backend, with the same files and the same logger, and their jobs are made on their own trees.
TABLE_OF = {name: engine.experiments for name, engine in enginetable.ENGINES.items() if engine.experiments not in (None, name)}
FAMILY_KEYS = ("id", "engine", "what", "acts_on", "goal", "fields", "files_hint", "checks", "workloads")
# Keys a family may leave out: `no_numerics` (default none) is the sentence that says why the numerics of the family's variant would measure nothing (the change touches only what the
# drafter reads), and the entry the family makes skips them with it (`batch.speed_entry`'s `no_numerics`); `exact` (default false) says that its change must not move one number of what the engine computes (a launch count, a fusion that is exact).
# The job it makes keeps it (`code.new`'s `exact`), and the numerics of that job pass only when the arm reproduces the base bit for bit (`kl.gate`'s `exact`), not when it
# stays within the limits that a change which moves numbers has.
OPTIONAL_KEYS = ("exact", "no_numerics")
ACTS_KEYS = ("figure", "min")
# The fields of every family: its figure and its threshold as percentages, and the model the profile is of.
BUILTIN = ("figure", "threshold", "model_id")
_ID = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
_FIELD = re.compile(r"\{\{(\w+)\}\}")


class FamilyError(ValueError):
    pass


ERRORS = scout.ERRORS + (FamilyError, cookbook.CookbookError)


class _Unmeasured(Exception):
    """A rule has nothing to read in the profile: the figure is not known."""


# ------------------------------------------------------------------ reading a profile

class Reading:
    """A campaign's profile: `doc` is its PROFILE.json, `intake` its intake.json (read when a field needs the model) and `facts` this machine's figures (`overgear.machine`, read when a figure needs a
    bandwidth and they were not given)."""

    def __init__(self, campaign: Campaign, doc: dict, facts: dict | None = None):
        self.campaign = campaign
        self.doc = doc
        self._facts = facts
        self._intake: dict | None = None

    @property
    def facts(self) -> dict:
        if self._facts is None:
            self._facts = machine.facts(measure=False)
        return self._facts

    @property
    def slug(self) -> str:
        return self.campaign.state["slug"]

    @property
    def engine(self) -> str:
        return self.doc["engine"]

    @property
    def intake(self) -> dict:
        if self._intake is None:
            path = os.path.join(self.campaign.dir, "intake.json")
            try:
                with open(path, encoding="utf-8") as stream:
                    data = json.load(stream)
            except OSError:
                raise FamilyError(f"campaign {self.slug} has no intake.json ({path}): the model of a profile is the intake's") from None
            except ValueError as error:
                raise FamilyError(f"cannot read {path}: {error}") from None
            model = data.get("model") if isinstance(data, dict) else None
            if not isinstance(model, dict) or not isinstance(model.get("id"), str) or not isinstance(model.get("arch"), str):
                raise FamilyError(f"{path} names no model with an id and an architecture")
            self._intake = data
        return self._intake

    @property
    def model_id(self) -> str:
        return self.intake["model"]["id"]


def read(campaign: Campaign) -> Reading:
    """The campaign's profile (`profile/PROFILE.json`, which `profile-report` writes); FamilyError when it is not there or not readable."""
    path = profile.report_files(campaign)[0]
    slug = campaign.state["slug"]
    try:
        with open(path, encoding="utf-8") as stream:
            doc = json.load(stream)
    except FileNotFoundError:
        raise FamilyError(f"campaign {slug} has no profile/PROFILE.json: run `scripts/overgear profile-report {slug}` (the profile phase) first") from None
    except (OSError, ValueError) as error:
        raise FamilyError(f"cannot read {path}: {getattr(error, 'strerror', None) or error}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("engine"), str):
        raise FamilyError(f"{path} is not a profile: it names no engine")
    return Reading(campaign, doc)


def _get(doc, path: str):
    """The value at the dotted `path` of `doc` (a key of an object, an index of a list), or None where there is none."""
    for part in path.split("."):
        if isinstance(doc, dict):
            doc = doc.get(part)
        elif isinstance(doc, list) and part.isdigit() and int(part) < len(doc):
            doc = doc[int(part)]
        else:
            return None
    return doc


def _percent(share) -> str:
    """`41.5 %` of a share that PROFILE.json holds to four digits, rounded half up on those digits (binary floats would give 41.4 for 0.4145)."""
    return "%s %%" % (Decimal(repr(float(share))) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP)


# ------------------------------------------------------------------ the rules

# The Vulkan perf logger names a matrix product that has one column `MUL_MAT_VEC` and an expert product of one token `MUL_MAT_ID_VEC`
# (`vk_perf_logger::get_node_fusion_name`), and a fusion group by its first node: `MUL_MAT_ID_MUL MUL_MAT_ID_VEC ...` is an expert mat-vec that also multiplies.
# `profile.split_name` gives the op of the group, so these are the ops that count as MUL_MAT, MUL_MAT_ID and FLASH_ATTN_EXT.
MATRIX_OPS = {"MUL_MAT": ("MUL_MAT", "MUL_MAT_VEC"), "MUL_MAT_ID": ("MUL_MAT_ID", "MUL_MAT_ID_VEC"), "FLASH_ATTN_EXT": ("FLASH_ATTN_EXT",)}
HEAVY_OPS = tuple(op for ops in MATRIX_OPS.values() for op in ops)
LISTED = 5  # the ops, the entries and the stages a goal names


def _decode(reading: Reading) -> dict:
    decode = (reading.doc.get("llama") or {}).get("decode")
    if not decode:
        raise _Unmeasured("the profile has no steady decode graph (its logs held none)")
    return decode


def other_ops_share(reading: Reading):
    """The share of the decode graph's time outside MUL_MAT, MUL_MAT_ID and FLASH_ATTN_EXT."""
    return round(sum(share for op, share in _decode(reading)["by_op"].items() if op not in HEAVY_OPS), 4)


def mul_mat_id_share(reading: Reading):
    """The share of the decode graph's time of MUL_MAT_ID: the expert products, one token or several."""
    by_op = _decode(reading)["by_op"]
    return round(sum(by_op.get(op, 0.0) for op in MATRIX_OPS["MUL_MAT_ID"]), 4)


def _dense_part(reading: Reading) -> dict:
    """The part `matrix products` of the profile (`overgear.findings.parts`): its time in a decode step and the least that its bytes need at the card's bandwidth."""
    _decode(reading)
    try:
        found = findings.parts(reading.doc, reading.facts, reading.intake)
    except findings.ERRORS + (FamilyError, KeyError) as error:
        raise _Unmeasured(f"the bytes of the dense products are not known: {error}") from None
    part = next((each for each in found if each["part"] == "matrix products"), None)
    if part is None or part["room_share"] is None:
        raise _Unmeasured("the dense products have no floor (the machine's bandwidth is not measured: `scripts/overgear machine`, or their bytes are not known)")
    return part


def dense_products_room(reading: Reading):
    """The share of a decode step that the products of the dense weights and the output head take over what their bytes need at the card's bandwidth. A step that the card runs in splits has none: the
    time of its nodes holds the card's waits for the CPU's part."""
    if "splits" in (reading.doc.get("llama") or {}):
        raise _Unmeasured("the step runs in splits, so the time of a product is not its kernel's alone")
    return _dense_part(reading)["room_share"]


def dense_products(reading: Reading) -> str:
    """The rate of those products, in a sentence: `the dense products read 4471 MB in 5.63 ms of a step, 794 GB/s, and the card's memory gives 771 GB/s.`"""
    part = _dense_part(reading)
    return "the products of the weights that are no experts, with the output head, read %.0f MB in %.2f ms of a step, %.0f GB/s, and the card's memory gives %.0f GB/s to a program that only reads it." % (
        part["bytes"] / 1e6, part["ms"], part["bytes"] / part["ms"] / 1e6, reading.facts["vram_read_gbps"])


def other_ops(reading: Reading) -> str:
    """The five largest ops of the decode graph outside MUL_MAT, MUL_MAT_ID and FLASH_ATTN_EXT, one `- <op>: <share>` line each, the largest first."""
    ranked = [(op, share) for op, share in _decode(reading)["by_op"].items() if op not in HEAVY_OPS]  # by_op is sorted, the largest first
    return "\n".join(f"- {op}: {_percent(share)}" for op, share in ranked[:LISTED])


def fused_groups(reading: Reading) -> str:
    """The fusions the decode graph has already, with the number of groups of each: `RMS_NORM_MUL 154, MULTI_ADD 52`."""
    fused = _decode(reading)["fused"]
    return ", ".join(f"{name} {count}" for name, count in fused.items()) or "none"


def _entries(reading: Reading, op: str) -> str:
    found = [entry for entry in _decode(reading)["top"] if profile.split_name(entry["name"])[1] in MATRIX_OPS[op]]
    if not found:
        return f"(none of the largest entries of the graph is a {op}: read the shapes from the model)"
    return "\n".join(f"- {entry['name']}: {entry['count']} nodes, {_percent(entry['share'])}" for entry in found[:LISTED])


def mul_mat_id_entries(reading: Reading) -> str:
    """The largest entries of the decode graph that are MUL_MAT_ID nodes (at most five of the 15 PROFILE.json keeps), `- <name>: <count> nodes, <share>` each."""
    return _entries(reading, "MUL_MAT_ID")


def mul_mat_entries(reading: Reading) -> str:
    """The same of the products that are no experts'."""
    return _entries(reading, "MUL_MAT")


def mul_mat_shapes(reading: Reading) -> str:
    """Those products as `overgear.shaderbench` reads them, `type:m:n:k:count` separated by commas: all the entries that PROFILE.json keeps whose type is one of weights."""
    found = []
    for entry in _decode(reading)["top"]:
        shape = shaderbench.SHAPE.search(entry["name"]) if profile.split_name(entry["name"])[1] in MATRIX_OPS["MUL_MAT"] else None
        if shape and shaderbench.is_weights(shape.group(1)):
            found.append(":".join(shape.groups() + (str(entry["count"]),)))
    if not found:
        raise _Unmeasured("none of the largest entries of the graph is a product by a matrix of weights")
    return ",".join(found)


def _deep(reading: Reading) -> dict:
    """The attention of a step at the longest text of the profile against its floor (`llamafindings.deep_attention`)."""
    found = llamafindings.deep_attention({**(reading.doc.get("llama") or {}), "decode": _decode(reading)}, reading.facts)
    if found is None:
        raise _Unmeasured("the attention of a step has no floor: the profile's log holds none at one length, the step runs in splits, or the machine's figures are not measured (`scripts/overgear machine`)")
    return found


def attention_room(reading: Reading):
    """The share of a decode step at the longest text of the profile that the attention takes over its floor."""
    return round(_deep(reading)["room"], 4)


def attention(reading: Reading) -> str:
    """That attention, in a sentence."""
    found = _deep(reading)
    return "with %d cells of the K/V cache in use the attention takes %.2f of the %.1f ms of a step (%s), with K/V in %s, and %.2f ms of them are over what its reads and its products need at the card's rates." % (
        found["cells"], found["ms"], found["step_ms"], _percent(found["share"]), found["kv"], found["room_ms"])


def _attention_nodes(reading: Reading) -> list[tuple]:
    """`(the node's name, its numbers, its count)` of the attention of the step at the longest text."""
    return [(each["name"], profile.ATTENTION.search(each["name"]).groups(), each["count"]) for each in _decode(reading)["attention"]["entries"]]


def attention_entries(reading: Reading) -> str:
    """Those nodes, `- <name>: <count> nodes` each."""
    return "\n".join("- %s: %d nodes" % (name, count) for name, _, count in _attention_nodes(reading)) if _deep(reading) else ""


def attention_shapes(reading: Reading) -> str:
    """The same as `overgear.attentionbench` reads them, `type:head:heads:kv_heads:tokens:cells:count` separated by commas."""
    kind = _deep(reading)["kv"]
    return ",".join(":".join((kind, head, heads, kv_heads, tokens, cells, str(count))) for _, (head, tokens, heads, _, cells, kv_heads), count in _attention_nodes(reading))


def _draft_head(reading: Reading) -> dict:
    """What the drafts of the MTP head read of the LM head, for a model whose build has the draft vocabulary and no patch that makes this architecture draft among it (`llamafindings.draft_head`)."""
    try:
        found = llamafindings.draft_head(findings.reader(reading.doc, reading.facts, reading.intake))
    except findings.ERRORS + (FamilyError, KeyError) as error:
        raise _Unmeasured(f"what a draft reads of the LM head is not known: {error}") from None
    if found is None or found["reads"] or not found["patched"] or found["list"] is None:
        raise _Unmeasured("no patch would make a draft read less of the LM head: the model drafts with no MTP head, or among a list already, or it has no list to draft among (`scripts/overgear drafters`), or the build does not say what it reads")
    return found


def draft_head_room(reading: Reading):
    """The share of a decode step that the drafts take to read the whole LM head at the card's bandwidth: a list leaves a few percent of it."""
    return round(_draft_head(reading)["step_share"], 4)


def draft_head(reading: Reading) -> str:
    """That reading, in a sentence."""
    found = _draft_head(reading)
    return "a draft reads %.0f MB, %.0f MB of them the LM head, whose rows are all the tokens of the vocabulary, for one token. The %.1f drafts of a step take at least %.2f ms for the head." % (
        found["total"] / 1e6, found["head"] / 1e6, found["drafts"], found["ms"])


def draft_list(reading: Reading) -> str:
    """The name of the list that the drafts would choose among."""
    return os.path.basename(_draft_head(reading)["list"])


def arch(reading: Reading) -> str:
    """`general.architecture` of the model, as the intake read it."""
    return reading.intake["model"]["arch"]


def _work_stages(reading: Reading) -> list[dict]:
    """The GPU stages of the profile that are work, the largest first (`strata.stages` is sorted by time): not the waits (`waitA`, `waitB`, `waitCPU`: the GPU
    waiting for the host's plan and copies and the CPU experts, a time that no launch saves)."""
    stages = [stage for stage in (reading.doc.get("strata") or {}).get("stages") or [] if not stage["name"].startswith("wait")]
    if not stages:
        raise _Unmeasured("the profile has no GPU stage that is work")
    return stages


def largest_work_stage_share(reading: Reading):
    """The share of the largest GPU stage that is work, not a wait, of the stages' total time."""
    return _work_stages(reading)[0]["share"]


def largest_stages(reading: Reading) -> str:
    """The five largest GPU stages of the decode window that are work, `- <kind> <name>: <ms> ms per window, <share>` each."""
    return "\n".join(f"- {stage['kind']} {stage['name']}: {stage['ms']:g} ms per window, {_percent(stage['share'])}" for stage in _work_stages(reading)[:LISTED])


def _run_config(reading: Reading) -> dict:
    """The run config the launcher wrote for the profile's `stages` arm (`<campaign>/series/profile/arms/<arm>-stages/state/run/strata-q4-<model>.json`): the
    engine's own command line, as the profile ran it."""
    suffix = profile.COMPANIONS[reading.engine][-1][0]
    path = os.path.join(reading.campaign.dir, "series", profile.PROFILE_SID, "arms", f"{reading.doc['arm']}-{suffix}", "state", "run",
                        f"{reading.engine}-{reading.model_id}.json")
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as error:
        raise FamilyError(f"the run config of the profile's arm {reading.doc['arm']}-{suffix} is not there ({path}: {getattr(error, 'strerror', None) or error}): "
                          "the check of this family runs the engine as the profile ran it") from None
    if not isinstance(data.get("args"), list) or not isinstance(data.get("env"), dict):
        raise FamilyError(f"{path} is not a run config: it has no args and env")
    return data


def engine_args(reading: Reading) -> str:
    """The engine's arguments of the profile's run config, quoted for a shell."""
    return shlex.join(str(word) for word in _run_config(reading)["args"])


def engine_env(reading: Reading) -> str:
    """The engine's variables of the profile's run config, `NAME=value` words quoted for a shell, without the profile's own loggers (`profile.COMPANIONS`)."""
    loggers = {name for _, variables in profile.COMPANIONS[reading.engine] for name in variables}
    return shlex.join(f"{name}={value}" for name, value in _run_config(reading)["env"].items() if name not in loggers)


def reproducible_env(reading: Reading) -> str:
    """The variables of the reproducible mode of engines/README.md that `overgear.numerics` lays under every strata-q4 run (`numerics.REPRODUCIBLE_ENV`), as
    `NAME=value` words quoted for a shell: put after the profile's own, so that they win."""
    return shlex.join(f"{name}={value}" for name, value in numerics.REPRODUCIBLE_ENV.items())


def reproducible_args(reading: Reading) -> str:
    """The flags of the reproducible mode (`numerics.REPRODUCIBLE_ARGS`: no prompt cache, no adaptive swaps, no PCIe share), quoted for a shell: put after the
    profile's own arguments, because the engine takes the last of a repeated flag."""
    return shlex.join(numerics.REPRODUCIBLE_ARGS)


RULES = {rule.__name__: rule for rule in (other_ops_share, mul_mat_id_share, dense_products_room, largest_work_stage_share, other_ops, fused_groups, dense_products, mul_mat_id_entries, mul_mat_entries, mul_mat_shapes, attention_room, attention, attention_entries, attention_shapes, draft_head_room, draft_head,
                                          draft_list, arch, largest_stages,
                                          engine_args, engine_env, reproducible_env, reproducible_args)}


def resolve(name: str, reading: Reading):
    """The value of a rule or of a dotted path of PROFILE.json (None when the path leads nowhere). `_Unmeasured` is the rule's way of saying there is nothing to read."""
    return RULES[name](reading) if name in RULES else _get(reading.doc, name)


def _text(value) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, float):
        return "%g" % value
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


# ------------------------------------------------------------------ the tables

def _where(found: dict, number: int, file_name: str) -> str:
    return found["id"] if isinstance(found.get("id"), str) and _ID.fullmatch(found["id"]) else f"family {number} of {file_name}"


def _fail(where: str, message: str) -> FamilyError:
    return FamilyError(f"{where}: {message}")


def _non_empty(where: str, key: str, value) -> None:
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, f"{key} must be a non-empty string, not {value!r}")


def _source(where: str, label: str, name, engine: str) -> None:
    """A figure or a field names a rule of `RULES` or a dotted path under the engine's section of PROFILE.json."""
    section = SECTIONS[engine]
    if isinstance(name, str) and name in RULES:
        return
    if not isinstance(name, str) or "." not in name:
        raise _fail(where, f"{label}: {name!r} is neither a rule ({', '.join(RULES)}) nor a dotted path of PROFILE.json")
    if name.split(".")[0] != section or not all(name.split(".")):
        raise _fail(where, f"{label}: the path {name!r} must start with `{section}.` (the section of {engine} in PROFILE.json) and have no empty part")


def names_of(found: dict) -> set:
    """The fields the text of a family may use: the built-in ones and its own."""
    return set(BUILTIN) | set(found["fields"])


def _strings(value):
    """Every string of a goal, a file name or a check (nested lists and objects too)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for each in value.values():
            yield from _strings(each)
    elif isinstance(value, list):
        for each in value:
            yield from _strings(each)


def fill(value, values: dict):
    """`value` (a string, a list, an object, any depth) with each `{{name}}` of its strings replaced by `values[name]`: a copy."""
    if isinstance(value, str):
        return _FIELD.sub(lambda found: str(values[found.group(1)]), value)
    if isinstance(value, dict):
        return {key: fill(each, values) for key, each in value.items()}
    if isinstance(value, list):
        return [fill(each, values) for each in value]
    return value


def _used(found: dict) -> set:
    return {name for text in _strings([found["goal"], found["files_hint"], found["checks"]]) for name in _FIELD.findall(text)}


def validate(found, number: int, file_name: str, engine: str) -> dict:
    """The family `found` (the `number`th of the file `file_name`, a file of `engine`), checked: exactly the keys of `FAMILY_KEYS`, the figure and the fields real
    ones, every `{{name}}` of the goal, the files and the checks a field, every field used, the checks valid once filled (one of them a took-effect check, the names
    unique) and the workloads real speed ones. FamilyError, naming the family, for anything else."""
    if not isinstance(found, dict):
        raise FamilyError(f"{file_name}: family {number} is not an object")
    where = _where(found, number, file_name)
    for key in found:
        if key not in FAMILY_KEYS + OPTIONAL_KEYS:
            raise _fail(where, f"unknown key {key!r}; the keys are {', '.join(FAMILY_KEYS)}, and optionally {', '.join(OPTIONAL_KEYS)}")
    for key in FAMILY_KEYS:
        if key not in found:
            raise _fail(where, f"needs the key {key!r}")
    if not isinstance(found["id"], str) or not _ID.fullmatch(found["id"]):
        raise _fail(where, f"id {found['id']!r} is not an id (lowercase words joined by single dashes)")
    if not isinstance(found.get("exact", False), bool):
        raise _fail(where, f"exact must be true or false, not {found['exact']!r}")
    if "no_numerics" in found and not (isinstance(found["no_numerics"], str) and found["no_numerics"].strip()):
        raise _fail(where, f"no_numerics must be a sentence that says why the numerics would measure nothing, not {found['no_numerics']!r}")
    if found["engine"] != engine:
        raise _fail(where, f"engine {found['engine']!r} is not that of its file, {engine}")
    for key in ("what", "goal"):
        _non_empty(where, key, found[key])
    acts = found["acts_on"]
    if not isinstance(acts, dict):
        raise _fail(where, f"acts_on must be an object {{figure, min}}, not {acts!r}")
    for key in acts:
        if key not in ACTS_KEYS:
            raise _fail(where, f"acts_on: unknown key {key!r}; its keys are {', '.join(ACTS_KEYS)}")
    for key in ACTS_KEYS:
        if key not in acts:
            raise _fail(where, f"acts_on needs the key {key!r}")
    _source(where, "acts_on.figure", acts["figure"], engine)
    if not _is_number(acts["min"]):
        raise _fail(where, f"acts_on.min must be a number, not {acts['min']!r}")
    if not 0 < acts["min"] <= 1:
        raise _fail(where, f"acts_on.min must be a number above 0 and at most 1 (a share of the profile), not {acts['min']!r}")
    fields = found["fields"]
    if not isinstance(fields, dict) or not all(isinstance(name, str) and re.fullmatch(r"\w+", name) for name in fields):
        raise _fail(where, f"fields must be an object from a name (letters, digits and underscore) to a rule or a dotted path, not {fields!r}")
    for name, source in fields.items():
        if name in BUILTIN:
            raise _fail(where, f"field {name!r} is a built-in field ({', '.join(BUILTIN)}): it needs no entry")
        _source(where, f"field {name!r}", source, engine)
    files = found["files_hint"]
    if not isinstance(files, list) or not files or not all(isinstance(name, str) and name for name in files):
        raise _fail(where, f"files_hint must be a list of one or more file names, not {files!r}")
    for name in files:
        if files.count(name) > 1:
            raise _fail(where, f"files_hint names {name!r} twice")
    if not isinstance(found["checks"], list) or not found["checks"]:
        raise _fail(where, "checks must be a list of one or more checks")
    known = names_of(found)
    for label, text in [("goal", found["goal"]), ("files_hint", files)] + [(f"check {check.get('name')!r}", check) for check in found["checks"]
                                                                        if isinstance(check, dict)]:
        for name in sorted({name for string in _strings(text) for name in _FIELD.findall(string)} - known):
            raise _fail(where, f"{label}: the field {name!r} is not defined (the fields are {', '.join(sorted(known))})")
    for name in sorted(set(fields) - _used(found)):
        raise _fail(where, f"field {name!r} is used by no text of the family (its goal, files and checks): remove it")
    dummy = {name: "x" for name in known}
    try:
        valid = [checks.validate(fill(check, dummy)) for check in found["checks"]]
        names = [check["name"] for check in valid]
        for name in sorted(set(names)):
            if names.count(name) > 1:
                raise _fail(where, f"two checks are named {name!r}")
        checks.require_took_effect(valid)
    except checks.CheckError as error:
        raise _fail(where, str(error)) from None
    names = found["workloads"]
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise _fail(where, f"workloads must be a list of one or more workload names, not {names!r}")
    for name in names:
        if name not in workloads.WORKLOADS:
            raise _fail(where, f"workload {name!r} does not exist (the workloads are {', '.join(workloads.WORKLOADS)})")
        if workloads.WORKLOADS[name].kind == workloads.PROBE:
            raise _fail(where, f"workload {name!r} is the exactness probe: it has no speed to judge")
    if len(set(names)) != len(names):
        raise _fail(where, f"workloads names one twice: {', '.join(names)}")
    return found


def _read_file(engine: str) -> list[dict]:
    file_name = engine + ".json"
    path = os.path.join(FAMILIES_DIR, file_name)
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except OSError as error:
        raise FamilyError(f"{file_name}: cannot be read: {error.strerror or error}") from None
    except ValueError as error:
        raise FamilyError(f"{file_name}: not JSON: {error}") from None
    if not isinstance(data, dict):
        raise FamilyError(f"{file_name}: must be an object, {{\"families\": [...]}}")
    if not isinstance(data.get("families"), list):
        raise FamilyError(f"{file_name}: needs a list under 'families'")
    if set(data) != {"families"}:
        raise FamilyError(f"{file_name}: unknown key {', '.join(sorted(set(data) - {'families'}))}")
    return [validate(found, number, file_name, engine) for number, found in enumerate(data["families"], 1)]


def load(engine: str | None = None) -> list[dict]:
    """The families of the shipped tables, validated, in the order of the files (`ENGINES`) and of each table; with `engine`, the ones of that engine: none
    for an engine that has no table. FamilyError for an engine that is none of the launcher's, a table that is wrong, an id in two tables."""
    if engine is not None:
        try:
            scout.engine_family(engine)
        except scout.ScoutError as error:
            raise FamilyError(str(error)) from None
        engine = TABLE_OF.get(engine, engine)
    found: list[dict] = []
    owners: dict[str, str] = {}
    for name in (ENGINES if engine is None else [each for each in ENGINES if each == engine]):
        for entry in _read_file(name):
            if entry["id"] in owners:
                raise FamilyError(f"id {entry['id']!r} is in two places: {owners[entry['id']]} and {name}.json")
            owners[entry["id"]] = name + ".json"
            found.append(entry)
    return found


# ------------------------------------------------------------------ what a profile asks for

def _row(found: dict, reading: Reading) -> dict:
    """The family with `value` (its figure in the profile, or None), `applies` and, for a figure that is not known, `why`."""
    figure, why = found["acts_on"]["figure"], None
    try:
        value = resolve(figure, reading)
    except _Unmeasured as error:
        value, why = None, str(error)
    if value is None and why is None:
        why = f"PROFILE.json has no {figure}"
    if value is not None and not _is_number(value):
        raise FamilyError(f"{found['id']}: the figure {figure} is {value!r} in the profile, not a number")
    return {**found, "value": value, "applies": value is not None and value >= found["acts_on"]["min"], "why": why}


def rows(reading: Reading, won: dict | None = None) -> list[dict]:
    """Every family of the profile's engine with its figure, `applies` and `why` (see `_row`), in the table's order; those that `won` names (`recipe_winners`) first, each with its reason as `won` (None for the
    others)."""
    won = won or {}
    return sorted(({**_row(found, reading), "won": won.get(found["id"])} for found in load(reading.engine)), key=lambda row: row["won"] is None)


def figures(campaign: Campaign) -> list[dict]:
    """The families of the engine of the campaign's profile, each with the figure the profile gives it: `value` (a share, None when the profile does not have
    it), `applies` (at or over `acts_on.min`) and `why` (what is missing, for a value that is None). FamilyError when the campaign has no profile."""
    return rows(read(campaign))


def applicable(campaign: Campaign) -> list[dict]:
    """The families that the campaign's profile asks for: those of `figures` that apply."""
    return [row for row in figures(campaign) if row["applies"]]


def render(found: dict, reading: Reading) -> dict:
    """What a job of the family needs, with every field filled from the profile: `{"goal", "files_hint", "checks", "values"}`. The checks are the table's,
    not yet validated by `code.new`. FamilyError when the profile or the campaign lacks what a field reads (the intake, the profile arm's run config)."""
    row = _row(found, reading)
    if row["value"] is None:
        raise FamilyError(f"{found['id']}: the profile has no figure for it ({row['why']})")
    values = {"figure": _percent(row["value"]), "threshold": _percent(found["acts_on"]["min"]), "model_id": reading.model_id}
    for name, source in found["fields"].items():
        try:
            values[name] = _text(resolve(source, reading))
        except _Unmeasured as error:
            raise FamilyError(f"{found['id']}: field {name!r} cannot be filled: {error}") from None
    return {"goal": fill(found["goal"], values), "files_hint": fill(found["files_hint"], values), "checks": fill(found["checks"], values), "values": values}


# ------------------------------------------------------------------ what the recipe says

def recipe_advice(reading: Reading) -> cookbook_advice.Advice | None:
    """What the recipe of the campaign's intake and the profile's engine says to this campaign (`overgear.cookbook_advice.ask`), or None when there is nothing to say: the campaign
    has no readable intake, or its recipe has no entry. A recipe that cannot be used is the cookbook's `CookbookError`: the command refuses with its message, and `--no-recipe` does
    without it."""
    try:
        intake = reading.intake
    except FamilyError:
        return None
    config = firemine_config.load()
    return cookbook_advice.ask(intake, reading.engine, trees.REPO_ROOT, cookbook.traits_of(reading.campaign, config["data_dir"]), config=config)[1]


def recipe_winners(reading: Reading) -> dict:
    """`{family id: why}` of the families of which a series called a variant faster on a model like the campaign's (`overgear.cookbook_advice.families_that_won`: its architecture, or the same traits, with the memory
    placement of the intake's row): they are listed and made first. {} for a campaign that has no readable intake. A recipe that cannot be used is the cookbook's `CookbookError`."""
    try:
        intake = reading.intake
    except FamilyError:
        return {}
    traits = cookbook.traits_of(reading.campaign, firemine_config.load()["data_dir"])
    return cookbook_advice.families_that_won(intake, reading.engine, trees.REPO_ROOT, traits)


# ------------------------------------------------------------------ the jobs

def _choose(all_rows: list[dict], ids: list[str] | None, reading: Reading, note, skipped: dict | None = None) -> tuple[list[dict], dict]:
    """(the families to make, those the recipe left out as `{id: reason}`): those named by `ids` (each must exist for the engine and apply; the recipe does not leave
    them out, and says so), else those that apply and that `skipped` (`{id: reason}`) does not name. FamilyError otherwise, naming the figures, and when every family that
    applies is one that `skipped` names, naming the reasons."""
    engine, slug = reading.engine, reading.slug
    skipped = skipped or {}
    if ids is not None:
        if not ids:
            raise FamilyError("--only names no family")
        by_id = {row["id"]: row for row in all_rows}
        for name in ids:
            if ids.count(name) > 1:
                raise FamilyError(f"--only names {name} twice")
            if name not in by_id:
                raise FamilyError(f"no family {name!r} for {engine}: its families are {', '.join(by_id) or 'none'}")
        for name in ids:
            row = by_id[name]
            if row["value"] is None:
                raise FamilyError(f"{name} cannot be made: the profile has no figure for it ({row['why']})")
            if not row["applies"]:
                raise FamilyError(f"{name} acts from {_percent(row['acts_on']['min'])} and the profile has {_percent(row['value'])}: it is not made below its threshold")
        for name in ids:
            if name in skipped:
                note(f"  {name} is named, so it is made, though the recipe skips it: {skipped[name]}")
        return [by_id[name] for name in ids], {}
    chosen = [row for row in all_rows if row["applies"]]
    if not chosen:
        if not all_rows:
            raise FamilyError(f"no family applies to the profile of {slug} ({engine}): the engine has no families")
        raise FamilyError(f"no family applies to the profile of {slug} ({engine}): " + "; ".join(
            f"{row['id']} {_percent(row['value'])}, needs {_percent(row['acts_on']['min'])}" if row["value"] is not None else f"{row['id']} not measured ({row['why']})"
            for row in all_rows))
    left_out = {row["id"]: skipped[row["id"]] for row in chosen if row["id"] in skipped}
    if len(left_out) == len(chosen):
        raise FamilyError(f"the recipe skips every family that applies to the profile of {slug} ({engine}): " + "; ".join(f"{name}: {why}" for name, why in left_out.items())
                          + ". Make one anyway by naming it with --only, or make them all with --no-recipe")
    for row in all_rows:
        if not row["applies"]:
            note(f"  {row['id']} left out: {_percent(row['value']) if row['value'] is not None else 'not measured'} of {_percent(row['acts_on']['min'])}, "
                 "below its threshold")
    for name, why in left_out.items():
        note(f"  {name} left out by the recipe: {why}")
    return [row for row in chosen if row["id"] not in left_out], left_out


def _job(row: dict, text: dict, engine: str, doing: str, label: str, order: list[str] | None = None) -> dict:
    """The `patch` job (`code.new`) of the family `row` with its rendered `text`, on the pin and every patch of firemine of the engine's family."""
    family = scout.engine_family(engine)
    return code.new(kind="patch", family=family, flavour=scout.flavour_of(engine, doing), patches=scout.patches(family), goal=text["goal"], checks=text["checks"], files_hint=text["files_hint"],
                    label=label, drivers=order, exact=row.get("exact", False))


def make_one(reading: Reading, family_id: str, label: str, why: str, use_recipe: bool = True) -> str:
    """The id of the job of one family for a profile that something else judged (`overgear.improve`: a finding of the same profile asks for it, so the family's own threshold is not looked at), labelled `label`, with
    `why`, what was found, at the end of its goal. No batch and no series: the caller says when it runs. FamilyError for a family that the engine does not have, one that the recipe of earlier campaigns skips
    (`recipe_advice`; not asked without `use_recipe`), and a profile that lacks what the goal reads."""
    found = next((each for each in load(reading.engine) if each["id"] == family_id), None)
    if found is None:
        raise FamilyError(f"no family {family_id!r} for {reading.engine}: its families are {', '.join(each['id'] for each in load(reading.engine)) or 'none'}")
    advice = recipe_advice(reading) if use_recipe else None
    if advice is not None and family_id in advice.skip_families:
        raise FamilyError(f"the recipe skips the family {family_id}: {advice.skip_families[family_id]}")
    text = render(found, reading)
    return _job(found, {**text, "goal": text["goal"] + "\n\n" + why}, reading.engine, "improve", label)["id"]


def make(campaign_slug: str, ids: list[str] | None = None, budget_minutes: int = batch.DEFAULT_BUDGET_MINUTES, driver: str | None = None, note=print,
         use_recipe: bool = True) -> str:
    """Makes a batch of the families that the profile of the campaign `campaign_slug` asks for and returns its id (`scripts/overgear batch run <id>` runs it).
    Each family, those named in `ids` or else every one that applies (`applicable`), becomes a `patch` job of the engine's family on the pin and every patch of
    firemine (`overgear.scout.patches`), with the family's goal, checks and files filled from the profile (`render`) and the label `family-<id>`. Each job has a
    speed entry of the batch: the A-B-B-A of its variant against the base variant of the same pin and patches, on the family's workloads, as the series
    `family-<id>-<job>` of the campaign that was profiled, with the model of its intake, the engine of its profile and the campaign's context (and, when the model is installed on
    that engine, the whole of its installed start's options and its `config_patch`: `overgear.scout.start_options`, `overgear.scout.start_patch`), asking for the numerics of a faster variant (`batch.speed_entry`). `llama-hip` is refused as scouting for it is (`overgear.scout.flavour_of`). `driver` (`local` or `claude`,
    `drivers.only`) is the one driver of every job and, for `local`, leaves Claude no attempt in the batch: a night with no Claude; None leaves the
    configuration's order (`["local"]` by default) and cap.

    Without `ids` the families that the recipe skips (`recipe_advice`: every variant of the family was slower in the newest entry that has it) are left out, each said with its
    reason in `note` and in the campaign's diary, those that won on a model like this one (`recipe_winners`) are made first, each said in `note`, and the recipe's hints are said there too; with `ids` every family
    named is made, in that order, and one that the recipe skips is said. FamilyError when the recipe skips every family that applies. `use_recipe` false (`--no-recipe`)
    does not read the recipe: every family that applies is made, in the table's order.

    Everything is checked before anything is made: the budget, the campaign and its profile and intake, the recipe, the engine, the families asked for, the model, the
    speed arm and every goal and check (a field that cannot be filled, as a missing run config, refuses here); then the jobs are made, then the batch. A failure after
    the first job leaves the jobs as they are. The network and the GPU are not used."""
    batch.check_budget(budget_minutes)
    found = Campaign.open(paths.campaign_root(), campaign_slug)
    reading = read(found)
    engine = reading.engine
    flavour = scout.flavour_of(engine, "families")
    advice, won = (recipe_advice(reading), recipe_winners(reading)) if use_recipe else (None, {})  # not even read without `use_recipe`
    chosen, left_out = _choose(rows(reading, won), ids, reading, note, dict(advice.skip_families) if advice else {})
    for row in chosen if ids is None else []:  # those that are named are made in the order they are named
        if row["won"]:
            note(f"  {row['id']} put first by the recipe: {row['won']}")
    for hint in advice.hints if advice else []:
        note(f"  recipe: {hint}")
    order, claude_attempts = drivers.only(driver, len(chosen))
    model_id, context = reading.model_id, found.state["invariants"]["context"]
    config = firemine_config.load()
    scout._registered(config, model_id)  # a mistyped id is refused before the launcher's matrix is asked
    start = scout.installed_start(config, model_id)  # the one reading of how the launcher starts the model, `bumpfinal.model_plan`'s and `scout.make`'s too
    options, patch = scout.start_options(start, engine, context), scout.start_patch(start, engine)
    rendered = [render(row, reading) for row in chosen]
    for row in chosen:
        scout.check_speed_arm(model_id, engine, options, patch, row["workloads"])
    note(f"making {len(chosen)} patch jobs of the profile of {campaign_slug} for {model_id} on {engine}")
    jobs: list[str] = []
    for row, text in zip(chosen, rendered):
        job = _job(row, text, engine, "families", "family-" + row["id"], order)
        jobs.append(job["id"])
        note(f"  {row['id']} ({_percent(row['value'])} of {_percent(row['acts_on']['min'])}) -> job {job['id']}")
    speed = [batch.speed_entry(job_id, campaign_slug, f"family-{row['id']}-{job_id}", code.base_variant_id(code.load(job_id)["tree"], flavour), model_id, engine, options,
                               row["workloads"], config_patch=patch, numerics=True, no_numerics=row.get("no_numerics"))
             for row, job_id in zip(chosen, jobs)]
    batch_id = batch.new(jobs, speed, budget_minutes, claude_attempts=claude_attempts)
    found.journal("families", f"batch {batch_id}: " + ", ".join(f"{row['id']} -> job {job_id}" for row, job_id in zip(chosen, jobs))
                  + (f"; left out by the recipe: {', '.join(left_out)}" if left_out else ""))
    return batch_id


# ------------------------------------------------------------------ the command

def listing(campaign: Campaign, use_recipe: bool = True) -> str:
    """What the command prints: the profile, and for each family of its engine the figure, the threshold and whether it applies, with what the family does. A family
    that the recipe skips (`recipe_advice`) is marked, with the recipe's reason under what it does, those that won on a model like this one (`recipe_winners`) come first, and the recipe's hints (what a stale entry
    found) are the last lines.
    `use_recipe` false (`--no-recipe`) prints it as it is without a recipe."""
    reading = read(campaign)
    advice, won = (recipe_advice(reading), recipe_winners(reading)) if use_recipe else (None, {})
    all_rows = rows(reading, won)
    skipped = advice.skip_families if advice else {}
    lines = [f"profile of {reading.doc.get('arm')} ({reading.engine}) in {reading.slug}: "
             + (f"{len(all_rows)} {'family' if len(all_rows) == 1 else 'families'} of this engine" if all_rows else "no family for this engine")]
    for row in all_rows:
        if row["value"] is None:
            lines.append(f"  {row['id']:<20} not measured: {row['why']}")
        else:
            verdict = "applies" if row["applies"] else "below its threshold"
            if row["applies"] and row["id"] in skipped:
                verdict += ", skipped by the recipe"
            lines.append(f"  {row['id']:<20} {_percent(row['value'])} of {_percent(row['acts_on']['min'])}: {verdict}")
        lines.append(f"    {row['what']}")
        if row["won"]:
            lines.append(f"    the recipe puts it first: {row['won']}")
        if row["id"] in skipped:
            lines.append(f"    the recipe skips it: {skipped[row['id']]}")
    for hint in advice.hints if advice else []:
        lines.append(f"  recipe: {hint}")
    return "\n".join(lines) + "\n"


def made_summary(campaign_slug: str, batch_id: str) -> str:
    """What `--make` prints after its notes: the batch, a line for each job and the command that runs it."""
    found = batch.Batch.open(batch_id).read()
    first = found["speed"][0]["spec"]
    lines = [f"batch {batch_id}: {len(found['codes'])} patch jobs, each measured on {first['model_id']} ({first['engine']}, context "
             f"{first['options']['max_context']}) in the campaign {campaign_slug}"]
    for entry in found["speed"]:
        lines.append(f"  {entry['code']} {code.load(entry['code'])['label']}, series {entry['sid']} on {', '.join(entry['spec']['workloads'])}")
    lines.append(f"to run it: scripts/overgear batch run {batch_id}")
    return "\n".join(lines) + "\n"


def _cmd_families(args) -> int:
    if not args.make and (args.only is not None or args.budget_minutes is not None or args.driver is not None):
        raise FamilyError("--only, --budget-minutes and --driver are for --make")
    found = Campaign.open(paths.campaign_root(), args.slug)
    if not args.make:
        print(listing(found, not args.no_recipe), end="")
        return 0
    ids = None if args.only is None else [name.strip() for name in args.only.split(",") if name.strip()]
    batch_id = make(args.slug, ids, batch.DEFAULT_BUDGET_MINUTES if args.budget_minutes is None else args.budget_minutes, args.driver, note=print,
                    use_recipe=not args.no_recipe)
    print(made_summary(args.slug, batch_id), end="")
    return 0


def register(subparsers) -> None:
    command = cli.add_command(subparsers, "families", "the costs of a campaign's profile that a code job can go after: list them, make patch jobs and a batch of them",
                              cli.guarded(_cmd_families, ERRORS))
    command.add_argument("slug", help="the campaign whose profile (profile/PROFILE.json) is read")
    command.add_argument("--make", action="store_true", help="make a patch job of each family that applies, and one batch of them (no network, no GPU)")
    command.add_argument("--only", metavar="ID,...", help="with --make: only these families (each must apply)")
    command.add_argument("--budget-minutes", type=int, metavar="N", help="with --make: the time one run of the batch may take (default %d)" % batch.DEFAULT_BUDGET_MINUTES)
    command.add_argument("--no-recipe", action="store_true", help="leave the recipe of the cookbook out: list and make every family that applies, as if no campaign had tried "
                                                                  "one before (the listing then marks no family, puts none first and prints no hint; --make does not leave one out)")
    command.add_argument("--driver", choices=drivers.DRIVERS, help="with --make: the one driver that makes every attempt of the jobs, and `local` gives Claude no attempt "
                                                                  "in the batch (default: the configuration's order, else local alone)")
