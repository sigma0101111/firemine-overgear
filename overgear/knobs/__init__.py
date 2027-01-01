"""The knob catalog: the changes overgear may make to a base arm, each with its exactness class and what is known of it.

A knob is data (`llama.json`, `strata-q4.json`, `strata-inkling.json`, `strata-nemochonk.json` in this directory, read and checked by `load`). Each of its
values is one arm: the base arm with the value's `change` laid over it (`arm_specs`). `overgear/docs/KNOBS.md` is the catalog as a document,
made by `markdown` (`scripts/overgear knobs --markdown`) and never edited by hand.

A knob is `{"id", "engines", "what", "cost", "exact", "evidence", "numerics", "requires", "excludes", "values", "history", "source"}` and, when it has them, `"acts_at_fill": true`,
`"depends_on_ram": true`, `"memory_lever": true` and a `"ladder"`:

- `acts_at_fill` (a boolean; absent means false) says that the knob acts at a filled context: the K/V type, the micro-batches and the prefill chunk show at a long context and not on
  the prompts of 75 to 100 tokens that `u2` and `u5` send, so a verdict on those says nothing of them. The cookbook (`overgear.cookbook_advice`) leaves a value of such a knob out only
  when the entry judged it on `w4` or `cc` too; the reason is in the knob's `cost`;
- `depends_on_ram` (a boolean; absent means false) says that what the knob does depends on how much of the experts the host holds (the threads, the lazy loading, the experts on the
  CPU, their read-ahead and their cache): the cookbook speaks for such a value only for a campaign whose share of the layers with their experts in RAM is within 10 points of the
  entry's. A knob that requires `experts_on_cpu` or `readahead` has it (`validate` says so);
- `memory_lever` (a boolean; absent means false) says that the knob changes no computation of a token: it only changes how much memory the engine asks for (the draft context's micro-batch), so
  its arm can be faster only through what the matrix then plans with the memory it frees. The screen makes such an arm only when the matrix's row for it differs from the base's in the
  placement (`screen._arm_problem`); on a base whose plan does not move, the arm would be the base against the base;
- `ladder` says which number the knob's values step along, so that a report can name the next values to try when the fastest arm of the knob is at the end of its list: `{"option": name}` (a
  whole-number start option), `{"env": name}` (a variable of a whole number) or `{"extra_arg": flag}` (the number after a flag in the `extra_args` of a Strata engine's section of the
  configuration: `--promote N`, which no start option sets), `"default"` (the value of a base that does not set it, when no row says), and `"below"` and `"beyond"`, the values to try after the
  lowest and the highest one (`ladder_next`; a side with nothing past it may be `[]`). Every value of the knob sets that number and differs from the others in nothing else (`validate`), and `ladder_number` reads
  the number that an arm runs: for a flag, the one after its last place in the configuration's `extra_args` and then the arm's `config_patch` (the engine keeps the last of a repeated flag), the default when the
  flag is nowhere. A number that the ladder names and no value of the catalog sets is an arm all the same, named `<knob id><number>`: the change of the knob's values with that number in it (`ladder_value`: what
  else they set stays, `--elastic 1` beside `--kv-init N`), which `screen --again` makes;

- `exact` is one of `CLASSES`: `bitwise` (the answers are the base's, token for token), `rounding` (the same model computed in another
  order or place: the greedy text may part from the base's at a near-tie) or `changes` (the answers change on purpose);
  `evidence` says how that class is known (measured or inferred, and where);
- `numerics` is `"kl"` when the KL gate can judge the knob, else a sentence that says why it cannot. For llama.cpp the reference tool must express it
  (`_KL_OPTIONS`, `-fa`, a K/V type, environment variables); for strata-q4 every change can be judged, because the engine follows the base's own text
  (`overgear.numerics`, teacher forcing in the engine); strata-inkling's engine has no such switch, so its sentence says so;
- `requires` and `excludes` name predicates of `PREDICATES`, which read the intake and the base's matrix row (`applicable`);
- a value is `{"name", "change"}`; `name` is the arm's name, and `change` has any of `options` (start options of the adapter, checked
  against its `OPTIONS`; an integer one may be `{"row_delta": d}`, the base's value plus `d`, for a change that is relative to the plan by its name: the layers one more or one fewer than
  the matrix's; one of text may be `{"row": key}`, what the base row says under another key, for a value that is measured of each model: the steps of `overgear steps`), `extra_argv` (appended; llama.cpp only; never a flag that a start option sets: `OPTION_FLAGS`, `validate` refuses it, because the adapter writes the option's flag itself, the matrix
  planned its value, and the engine keeps the last of a repeated flag),
  `env` (merged; a null removes a variable) and `config_patch` (deep-merged with `arms.patch_config`; in a llama.cpp knob the key
  `<engine>` under `llama` stands for the base's engine). A Strata knob has no `extra_argv` (it reaches upstream's Python server, not the
  engine: `arms.check_additions`), puts engine flags and engine variables in `config_patch`, and a variable that the server itself reads in
  `env` (`STRATA_INKLING_SHARED_PREFIX`).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import re
from collections.abc import Callable

from firemine import dflash2
from firemine.engines import inkling, llama, strata_nemochonk, strata_q4
from overgear import arms, cli, logs, numerics, trees
from overgear.common import is_int as _is_int

CLASSES = ("bitwise", "rounding", "changes")
# The three things a ladder's number can be: a start option, an environment variable, or the number after a flag in a Strata engine's `extra_args`.
LADDER_KINDS = ("option", "env", "extra_arg")
FILES = ("llama.json", "strata-q4.json", "strata-inkling.json", "strata-nemochonk.json")
# The adapters whose OPTIONS a knob's options are checked against. There is no `strata` entry: the engine has had no model since 2026-12-05,
# and a catalog nobody can run is dead data.
ADAPTERS = {**dict.fromkeys(trees.LLAMA_ENGINES, llama.LlamaAdapter), "strata-q4": strata_q4.StrataQ4Adapter, "strata-inkling": inkling.InklingAdapter,
            "strata-nemochonk": strata_nemochonk.StrataNemochonkAdapter}
ENGINES = tuple(ADAPTERS)

_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
_FIELDS = ("id", "engines", "what", "cost", "exact", "evidence", "numerics", "requires", "excludes", "values", "history", "source")
_OPTIONAL = ("acts_at_fill", "depends_on_ram", "memory_lever", "ladder")  # fields a knob may leave out
_TEXTS = ("what", "cost", "evidence", "numerics", "history", "source")
_CHANGE_KEYS = ("options", "extra_argv", "env", "config_patch")
_ID = re.compile(r"[a-z][a-z0-9_]*")
_WHOLE = re.compile(r"[0-9]+")
_SCREEN_NAMES = re.compile(r"base\d*")  # the screen's own arms are `base1` and `base2`
KL = "kl"
# What the reference tool of the KL gate can express: the K/V type, flash attention, ubatch, experts on the CPU, the expert cache (its size and the share of its
# misses that the CPU computes: `ref_tool --moe-cache-mib` and `--moe-cache-cpu-share`) and environment variables. A change outside these cannot be judged by KL, whatever its class.
# `load_mode` (`-lm`) is among them because it only says where the host weights live (pinned or mapped), not what is computed: the arm's command line carries it whenever the
# matrix plans a cache, so `numerics.ref_args` must not compare it (it is not one of `_MAPPED`'s words; see the report of the wave).
# `short_ubatch` is an environment variable of the libllama that the tool runs (`numerics.tool_env`), and an arm with it is scored on one long prompt more, whose batches are those steps (`numerics.long_prompt`).
_KL_OPTIONS = ("ubatch", "short_ubatch", "cpu_moe_layers", "moe_cache_mib", "moe_cache_cpu_share", "load_mode")
_KL_FLAGS = ("-fa", "--flash-attn", "on", "off", "auto")
_KL_PATCH_KEYS = ("kv_type", "env")
# The flags of llama-server that a start option of the adapter sets, and the option (`overgear.arms.OPTION_FLAGS`, which `arms.REFUSED_LLAMA_FLAGS` refuses in an arm). A catalog value
# never writes one in `extra_argv`: the adapter writes the option's flag itself from the matrix's plan, `extra_argv` comes after it and llama.cpp keeps the last of a repeated flag,
# so the flag would replace what the matrix planned and skip what the adapter refuses (`moe_cache_mib` on a build whose server does not take the flag). `validate` is the catalog's own check.
OPTION_FLAGS = arms.OPTION_FLAGS
# The start options that say where the weights and the batches go: the placement that the matrix plans, which the screen compares between an arm and its base (`screen._arm_problem`).
PLACEMENT = ("max_context", "gpu_layers", "cpu_moe_layers", "ubatch", "moe_cache_mib", "load_mode", "moe_cache_cpu_share", "threads")
# The sentence of a knob's `numerics` that says the drafts are verified by the target, so that no gate is needed: the screen counts such a survivor as cleared.
DRAFTS_VERIFIED = "KL does not apply: the target verifies every draft"


class KnobError(ValueError):
    """The catalog is wrong, or a knob cannot be applied as asked."""


# ------------------------------------------------------------------ the predicates

def _model(intake: dict, key: str) -> bool:
    return bool((intake.get("model") or {}).get(key))


# Each predicate reads the intake (`intake.json`) and the base's matrix row config, to which `applicable` adds `engine`. The row is the
# matrix's `config` for the base arm plus `kv_type`, the K/V type the arm's target runs with (the configured one with the arm's patch).
PREDICATES: dict[str, Callable[[dict, dict], bool]] = {
    "mtp": lambda intake, row: _model(intake, "mtp"),
    "moe": lambda intake, row: _model(intake, "moe"),
    "experts_on_cpu": lambda intake, row: (row.get("cpu_moe_layers") or 0) > 0,
    "dflash2": lambda intake, row: row.get("drafter") in dflash2.KINDS,
    "drafts": lambda intake, row: (row.get("spec") or 0) > 0,
    "draft_vocab": lambda intake, row: bool(row.get("draft_vocab")),
    "readahead": lambda intake, row: bool(row.get("expert_readahead")),
    "short_ubatch": lambda intake, row: bool(row.get("short_ubatch")),
    "resident": lambda intake, row: bool(row.get("resident_experts")),
    "arena": lambda intake, row: not row.get("resident_experts"),
    "vulkan": lambda intake, row: trees.LLAMA_ENGINES.get(row.get("engine"), (None, None))[1] == "vulkan",
    "hip": lambda intake, row: trees.LLAMA_ENGINES.get(row.get("engine"), (None, None))[1] == "hip",
    "cache": lambda intake, row: bool(row.get("moe_cache_mib")),
    "cache_room": lambda intake, row: bool(row.get("cache_room_mib")),
    "pinned": lambda intake, row: row.get("load_mode") == "none",
    "kv_f16_only": lambda intake, row: bool(row.get("kv_f16_only")),
    "steps_unused": lambda intake, row: bool(row.get("measured_steps")) and not row.get("short_ubatch"),
}
PREDICATE_TEXT = {
    "mtp": "the model's file holds an MTP head (`model.mtp` of the intake)",
    "moe": "the model is a mixture of experts (`model.moe` of the intake)",
    "experts_on_cpu": "the base row keeps the experts of some layers in host RAM (`cpu_moe_layers` above 0)",
    "dflash2": "the base row drafts with a drafter file (`drafter` is `dflash2` or `dspark`)",
    "drafts": "the base row drafts at all (`spec` above 0)",
    "draft_vocab": "the base row has a draft vocabulary (`draft_vocab` names a list file)",
    "readahead": "the base row reads its experts ahead (`expert_readahead` is true)",
    "short_ubatch": "the base row reads a prompt in larger steps while the context in use is short (`short_ubatch` names the steps)",
    "resident": "the strata-q4 row keeps its experts resident in RAM (`resident_experts` is set)",
    "arena": "the strata-q4 row does not (`resident_experts` is not set)",
    "vulkan": "the engine is a Vulkan build of llama.cpp (`llama-vulkan`, `llama-next-vulkan` or `llama-fm-vulkan`)",
    "hip": "the engine is a HIP build of llama.cpp (`llama-hip`, `llama-next-hip` or `llama-fm-hip`)",
    "cache": "the base row has an expert cache in VRAM (`moe_cache_mib` above 0: the matrix planned one for it, or the base arm asks for one)",
    "cache_room": "the layers that the base row keeps on the card with their experts leave, when they go, the room of an expert cache that is of use (`cache_room_mib` of the base row, by the matrix's plan for one)",
    "pinned": "the base row loads its host experts into pinned memory (`load_mode` is `none`)",
    "kv_f16_only": "llama.cpp cannot quantize the K/V cache of the model, whose heads are not whole blocks of 32 values: the cache is f16 whatever is configured (`kv_f16_only` of the base row)",
    "steps_unused": "larger steps for a prompt were measured for this start (`overgear steps`: `measured_steps` of the base row) and the row does not use them",
}


# ------------------------------------------------------------------ the checks

def _fail(where: str, message: str) -> KnobError:
    return KnobError("%s: %s" % (where, message))


def _check_options(where: str, options, engines: list) -> None:
    if not isinstance(options, dict) or not options:
        raise _fail(where, "options must be a non-empty object")
    for key, value in options.items():
        for engine in engines:
            if key not in ADAPTERS[engine].OPTIONS:
                raise _fail(where, "option %r is not an option of %s (it has %s)" % (key, engine, ", ".join(ADAPTERS[engine].OPTIONS)))
        kind = ADAPTERS[engines[0]].OPTIONS[key]
        if isinstance(value, dict) and set(value) == {"row"}:
            if kind not in (str, int) or not isinstance(value["row"], str):
                raise _fail(where, "option %r: row names a key of the base row, for an option of text or a whole number" % key)
        elif isinstance(value, dict):
            if set(value) != {"row_delta"}:
                raise _fail(where, "option %r: an object must be {\"row_delta\": n} or {\"row\": key}" % key)
            if kind is not int:
                raise _fail(where, "option %r: row_delta is for a whole-number option" % key)
            if not _is_int(value["row_delta"]):
                raise _fail(where, "option %r: row_delta must be a whole number" % key)
        elif kind is int and not _is_int(value):
            raise _fail(where, "option %r must be a whole number" % key)
        elif kind is float and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise _fail(where, "option %r must be a number" % key)
        elif kind is str and not isinstance(value, str):
            raise _fail(where, "option %r must be a string" % key)
        elif kind is bool and not isinstance(value, bool):
            raise _fail(where, "option %r must be true or false" % key)


def _check_patch(where: str, node: dict, family: str, path: tuple = ()) -> None:
    for key, value in node.items():
        here = ".".join(path + (key,))
        if value is None:
            raise _fail(where, "config_patch holds a null at %s: the merge of two patches would drop it, so a catalog patch has none" % here)
        if key == "<engine>" and not (path == ("llama",) and family == "llama"):
            raise _fail(where, "<engine> stands for the arm's engine, directly under llama, in a llama.cpp knob (found at %s)" % here)
        if isinstance(value, dict):
            _check_patch(where, value, family, path + (key,))


def _check_change(where: str, name: str, change, engines: list, family: str) -> None:
    where = "%s: value %r" % (where, name)
    if not isinstance(change, dict) or not change:
        raise _fail(where, "change is empty (it must be an object with options, extra_argv, env or config_patch)")
    for key in change:
        if key not in _CHANGE_KEYS:
            raise _fail(where, "unknown key %s of change (it has %s)" % (key, ", ".join(_CHANGE_KEYS)))
    if "extra_argv" in change and family == "strata":
        raise _fail(where, "extra_argv reaches the Strata server, not the engine: use config_patch")
    if "options" in change:
        _check_options(where, change["options"], engines)
    if "extra_argv" in change and not (isinstance(change["extra_argv"], list) and change["extra_argv"] and
                                       all(isinstance(word, str) for word in change["extra_argv"])):
        raise _fail(where, "extra_argv must be a list of strings")
    if family == "llama":
        engine_patch = [section.get("extra_args", []) for section in (change.get("config_patch", {}).get("llama") or {}).values() if isinstance(section, dict)]
        for word in list(change.get("extra_argv", [])) + [word for words in engine_patch if isinstance(words, list) for word in words]:
            option = OPTION_FLAGS.get(arms._spelling(word.split("=", 1)[0] if word.startswith("--") else word))
            if option:
                raise _fail(where, "%s is the start option %s: write the option in `options` (the adapter writes the flag itself from the matrix's plan, and llama.cpp "
                                   "keeps the last of a repeated flag, so the flag would replace the plan)" % (word, option))
    if "env" in change and not (isinstance(change["env"], dict) and change["env"] and all(
            isinstance(key, str) and (value is None or isinstance(value, str)) for key, value in change["env"].items())):
        raise _fail(where, "env must map names to strings or null")
    if "config_patch" in change:
        if not isinstance(change["config_patch"], dict) or not change["config_patch"]:
            raise _fail(where, "config_patch must be a non-empty object")
        _check_patch(where, change["config_patch"], family)


def _kl_expressible(change: dict) -> bool:
    """Whether the reference tool of the KL gate can run an arm with this change (`_KL_OPTIONS`, flash attention, the K/V type, env)."""
    if set(change.get("options", {})) - set(_KL_OPTIONS):
        return False
    if set(change.get("extra_argv", [])) - set(_KL_FLAGS):
        return False
    patch = change.get("config_patch", {})
    return set(patch) <= {"llama"} and all(set(section) == {"<engine>"} and set(body) <= set(_KL_PATCH_KEYS)
                                           for section in patch.values() for body in section.values())


def ladder_axis(ladder: dict) -> tuple:
    """(`"option"`, `"env"` or `"extra_arg"`, the name) of the number a ladder steps along."""
    kind = next(kind for kind in LADDER_KINDS if kind in ladder)
    return kind, ladder[kind]


def _section(tree, engine: str) -> dict:
    """The section of `engine` in `tree`, a launcher configuration or an arm's `config_patch` (`arms.config_path`): {} when it has none."""
    node = tree
    for key in arms.config_path(engine):
        node = node.get(key) if isinstance(node, dict) else None
    return node if isinstance(node, dict) else {}


def _extra_args(tree, engine: str) -> list:
    """The words of the `extra_args` that `tree` (a configuration or a `config_patch`) has in the section of `engine`; none when it has no list of them."""
    words = _section(tree, engine).get("extra_args")
    return [word for word in words if isinstance(word, str)] if isinstance(words, list) else []


def _flag_number(words: list, flag: str) -> tuple:
    """(whether `flag` is among `words`, the whole number that follows its last place; None when nothing follows it or what follows is not a whole number). The engine takes the last of a
    repeated flag, so the last place is the one that counts."""
    places = [index for index, word in enumerate(words) if word == flag]
    if not places:
        return False, None
    follows = words[places[-1] + 1] if places[-1] + 1 < len(words) else None
    return True, int(follows) if follows is not None and _WHOLE.fullmatch(follows) else None


def _axis_value(change: dict, ladder: dict, engine: str):
    """The number a value's change sets along the ladder's axis, None when it sets none that is a plain whole number."""
    kind, name = ladder_axis(ladder)
    if kind == "extra_arg":
        return _flag_number(_extra_args(change.get("config_patch"), engine), name)[1]
    found = change.get("options" if kind == "option" else "env", {}).get(name)
    if kind == "env" and isinstance(found, str) and _WHOLE.fullmatch(found):
        return int(found)
    return found if kind == "option" and _is_int(found) else None


def _at_number(change: dict, ladder: dict, engine: str, number: int) -> dict:
    """The change of a value of the knob with the number that it sets along the ladder's axis made `number`; everything else that it sets stays, and the change that is given is not changed."""
    kind, name = ladder_axis(ladder)
    found = copy.deepcopy(change)
    if kind == "option":
        found["options"][name] = number
    elif kind == "env":
        found["env"][name] = str(number)
    else:
        words = _section(found["config_patch"], engine)["extra_args"]
        words[max(index for index, word in enumerate(words) if word == name) + 1] = str(number)  # of a repeated flag the engine reads the last
    return found


def _ladder_names(found: dict) -> list:
    """`[(number, arm name)]` of the numbers of the knob's ladder (`below`, then `beyond`) that no value of the catalog sets: the arms that only the ladder makes, named `<knob id><number>`."""
    ladder = found.get("ladder")
    if not ladder:
        return []
    have = {_axis_value(value["change"], ladder, found["engines"][0]) for value in found["values"]}
    return [(number, "%s%d" % (found["id"], number)) for side in ("below", "beyond") for number in ladder.get(side, []) if number not in have]


def _check_ladder(found: dict) -> None:
    """KnobError unless the knob's `ladder` is `{"option": name | "env": name | "extra_arg": flag, ["default": n], ["below": [n...]], ["beyond": [n...]]}` with `below` or `beyond` and a
    number past an end, over a whole-number option of every engine of the knob, over an environment variable, or over a flag of the one Strata engine's `extra_args`, and every value of the
    knob sets that number plainly (no `row_delta`) and differs from the others in it alone: the arm of a number that no value sets is their change with that number, and two values that differ in more would be two
    such arms. A number of the ladder names an arm, `<knob id><number>`, which no other value of the knob has under another number."""
    where, ladder, engines, values = "knob %r" % found["id"], found["ladder"], found["engines"], found["values"]
    allowed = {*LADDER_KINDS, "default", "below", "beyond"}
    if not isinstance(ladder, dict) or len(set(ladder) & set(LADDER_KINDS)) != 1 or set(ladder) - allowed or not (set(ladder) & {"below", "beyond"}):
        raise _fail(where, "ladder must be an object with an `option`, an `env` or an `extra_arg`, and `below` or `beyond` (and `default`), and nothing else")
    kind, name = ladder_axis(ladder)
    if kind == "extra_arg":
        if not isinstance(name, str) or not name.startswith("-") or len(name) < 2:
            raise _fail(where, "ladder extra_arg must be a flag (a word that starts with `-`)")
        if len(engines) != 1 or logs.family(engines[0]) != "strata":
            raise _fail(where, "an extra_arg ladder is for one Strata engine: its flags reach the engine through the `extra_args` of the engine's section of the configuration "
                               "(llama.cpp's are start options and variables)")
    elif not isinstance(name, str) or not name:
        raise _fail(where, "ladder %s must be a name" % kind)
    if kind == "option":
        for engine in engines:
            if ADAPTERS[engine].OPTIONS.get(name) is not int:
                raise _fail(where, "ladder option %r is not a whole-number option of %s" % (name, engine))
    for field in ("default", "below", "beyond"):
        if field in ladder:
            numbers = [ladder[field]] if field == "default" else ladder[field]
            if not isinstance(numbers, list) or not all(_is_int(number) and number > 0 for number in numbers):
                raise _fail(where, "ladder %s must be positive whole numbers" % field)
    if not (ladder.get("below") or ladder.get("beyond")):
        raise _fail(where, "ladder names no number past either end (`below` or `beyond` holds some)")
    for value in values:
        if _axis_value(value["change"], ladder, engines[0]) is None:
            raise _fail(where, "value %r does not set the ladder's %s %s to a whole number" % (value["name"], kind, name))
    for value in values[1:]:
        if _at_number(value["change"], ladder, engines[0], 0) != _at_number(values[0]["change"], ladder, engines[0], 0):
            raise _fail(where, "values %r and %r differ in more than the ladder's %s %s: a number of the ladder that no value sets would be two arms" % (values[0]["name"], value["name"], kind, name))
    for value in values:
        for number, made in _ladder_names(found):
            if value["name"] == made:
                raise _fail(where, "ladder number %d would be the arm %r, which is a value of the knob that sets %s" % (number, made, _axis_value(value["change"], ladder, engines[0])))


def validate(found) -> None:
    """Raise KnobError, naming the knob, unless `found` is a well-formed knob: its fields, its class, its predicates, its engines (of one
    family), its values (arm names that are not the screen's own), the options of every value against the adapters' `OPTIONS`, and
    `numerics` ("kl" only for a rounding or changes knob that the reference tool can express, or for a strata-q4 one). Uniqueness across knobs is `read_files`."""
    if not isinstance(found, dict):
        raise KnobError("a knob must be an object, got %s" % type(found).__name__)
    where = "knob %r" % found.get("id")
    for field in _FIELDS:
        if field not in found:
            raise _fail(where, "missing field %s" % field)
    for field in found:
        if field not in _FIELDS and field not in _OPTIONAL:
            raise _fail(where, "unknown field %s" % field)
    for field in ("acts_at_fill", "depends_on_ram", "memory_lever"):
        if field in found and not isinstance(found[field], bool):
            raise _fail(where, "%s must be true or false, not %r" % (field, found[field]))
    if not isinstance(found["id"], str) or not _ID.fullmatch(found["id"]):
        raise _fail(where, "id must be lowercase letters, digits and underscores, starting with a letter")
    for field in _TEXTS:
        if not isinstance(found[field], str) or not found[field].strip():
            raise _fail(where, "%s must be a non-empty string" % field)
    engines = found["engines"]
    if not isinstance(engines, list) or not engines or not all(isinstance(engine, str) for engine in engines):
        raise _fail(where, "engines must be a non-empty list of engine names")
    for engine in engines:
        if engine not in ENGINES:
            raise _fail(where, "engine %r is not one of %s" % (engine, ", ".join(ENGINES)))
    families = {logs.family(engine) for engine in engines}
    if len(families) != 1:
        raise _fail(where, "engines must be of one family (llama.cpp or Strata): their changes are made differently")
    if found["exact"] not in CLASSES:
        raise _fail(where, "exact %r is not one of %s" % (found["exact"], ", ".join(CLASSES)))
    for field in ("requires", "excludes"):
        if not isinstance(found[field], list):
            raise _fail(where, "%s must be a list of predicate names" % field)
        for name in found[field]:
            if name not in PREDICATES:
                raise _fail(where, "%s %r is not a predicate (one of %s)" % (field, name, ", ".join(PREDICATES)))
    if set(found["requires"]) & {"experts_on_cpu", "readahead"} and not found.get("depends_on_ram"):
        raise _fail(where, "a knob that needs experts on the CPU depends on them: set depends_on_ram")
    values = found["values"]
    if not isinstance(values, list) or not values:
        raise _fail(where, "values must be a non-empty list")
    for value in values:
        if not isinstance(value, dict) or set(value) != {"name", "change"}:
            raise _fail(where, "a value is an object with name and change only, got %r" % (value,))
        name = value["name"]
        if not isinstance(name, str) or not arms._NAME.fullmatch(name) or _SCREEN_NAMES.fullmatch(name):
            raise _fail(where, "value %r is not an arm name (letters, digits, '.', '_' and '-', not starting with a dot, and not base, base1, "
                               "base2: those are the screen's own arms)" % (name,))
        _check_change(where, name, value["change"], engines, next(iter(families)))
    if "ladder" in found:
        _check_ladder(found)
    if found["numerics"] == KL:
        if found["exact"] == "bitwise":
            raise _fail(where, "numerics 'kl' is for a rounding or changes knob: a bitwise class is decided by the exactness probe")
        if next(iter(families)) == "strata":
            if engines != [numerics.STRATA_ENGINE]:
                raise _fail(where, "numerics 'kl' is built for strata-q4 only: strata-inkling's engine has no STRATA_FOLLOW, so write the sentence that says why")
        else:
            for value in values:
                if not _kl_expressible(value["change"]):
                    raise _fail(where, "value %r: the reference tool cannot express it (K/V type, flash attention, ubatch, experts on the CPU and "
                                       "environment variables only), so numerics cannot be 'kl': write the sentence that says why" % value["name"])


# ------------------------------------------------------------------ the files

def read_files(paths: list) -> dict[str, list]:
    """The knobs of each catalog file, by the file's name, in file and catalog order; every knob validated and the ids and the value
    names unique across all the files. KnobError, naming the file, for anything else."""
    catalogs, ids, names, seen = {}, {}, {}, []
    for path in paths:
        name = os.path.basename(path)
        try:
            with open(path, encoding="utf-8") as stream:
                catalog = json.load(stream)
        except OSError as error:
            raise KnobError("%s: cannot be read: %s" % (name, error.strerror or error)) from None
        except ValueError as error:
            raise KnobError("%s: not JSON: %s" % (name, error)) from None
        if not isinstance(catalog, dict):
            raise KnobError("%s: must be an object, {\"knobs\": [...]}" % name)
        if not isinstance(catalog.get("knobs"), list):
            raise KnobError("%s: needs a list under 'knobs'" % name)
        if set(catalog) != {"knobs"}:
            raise KnobError("%s: unknown key %s" % (name, ", ".join(sorted(set(catalog) - {"knobs"}))))
        for index, found in enumerate(catalog["knobs"]):
            if not isinstance(found, dict):
                raise KnobError("%s: knob %d is not an object" % (name, index))
            try:
                validate(found)
            except KnobError as error:
                raise KnobError("%s: %s" % (name, error)) from None
            if found["id"] in ids:
                raise KnobError("%s: knob id %r is in two places: %s and %s" % (name, found["id"], ids[found["id"]], name))
            ids[found["id"]] = name
            for value in found["values"]:
                if value["name"] in names:
                    raise KnobError("%s: value name %r is in two places: knob %r and knob %r"
                                    % (name, value["name"], names[value["name"]], found["id"]))
                names[value["name"]] = found["id"]
            seen.append((name, found))
        catalogs[name] = catalog["knobs"]
    _check_made_names(seen)
    return catalogs


def _check_made_names(seen: list) -> None:
    """KnobError, naming the file, when an arm that only a ladder makes (`_ladder_names`) is named like a value or a ladder arm of another knob of the same engine: the two could be in one screen,
    and an arm's name says which one it is. `seen` is `[(file name, knob)]` in catalog order. A knob of another engine may use the name again: it is never screened with this one."""
    for index, (name, found) in enumerate(seen):
        for _, made in _ladder_names(found):
            for other_index, (_, other) in enumerate(seen):
                if other_index == index or not set(found["engines"]) & set(other["engines"]):
                    continue
                if made in [value["name"] for value in other["values"]] or (other_index < index and made in [other_made for _, other_made in _ladder_names(other)]):
                    first, second = sorted((index, other_index))
                    raise KnobError("%s: value name %r is in two places: knob %r and knob %r" % (seen[second][0], made, seen[first][1]["id"], seen[second][1]["id"]))


def _shipped() -> dict[str, list]:
    return read_files([os.path.join(_DIRECTORY, name) for name in FILES])


def load(engine: str | None = None) -> list[dict]:
    """The knobs of the shipped catalog, validated, in catalog order; with `engine`, the ones that list it. KnobError for a catalog that
    is wrong or an engine that has none."""
    if engine is not None and engine not in ENGINES:
        raise KnobError("engine %r is not one of %s" % (engine, ", ".join(ENGINES)))
    return [found for knob_list in _shipped().values() for found in knob_list if engine is None or engine in found["engines"]]


# ------------------------------------------------------------------ what applies and what it makes

def applicable(found: dict, engine: str, intake: dict, row_config: dict) -> str | None:
    """None when the knob applies to a base arm of `engine` whose model is `intake` (`intake.json`) and whose matrix row is `row_config`;
    else why not, in a few words (`needs mtp`, `not with dflash2`, `not for llama-hip (it is for llama-vulkan)`). The row is not changed."""
    if engine not in found["engines"]:
        return "not for %s (it is for %s)" % (engine, ", ".join(found["engines"]))
    row = {**row_config, "engine": engine}
    for name in found["requires"]:
        if not PREDICATES[name](intake, row):
            return "needs " + name
    for name in found["excludes"]:
        if PREDICATES[name](intake, row):
            return "not with " + name
    return None


def _effective(row_config: dict, options: dict) -> dict:
    """The options a start has: the row's that are set, the arm's on top; a null of the arm is dropped, as the adapter drops it."""
    return {**{key: value for key, value in row_config.items() if value is not None},
            **{key: value for key, value in options.items() if value is not None}}


def _substitute(node, engine: str):
    """`node` with the key `<engine>` of every object named `engine`."""
    if isinstance(node, dict):
        return {(engine if key == "<engine>" else key): _substitute(value, engine) for key, value in node.items()}
    return node


def _resolved(where: str, options: dict, effective_base: dict) -> dict | None:
    """The options of a change with each `{"row_delta": d}` made the base's value plus d, and each `{"row": key}` what the row says under that key; None when one comes out below zero (there is
    no such count: nothing to try) and when the row says nothing there."""
    resolved = {}
    for key, value in options.items():
        if isinstance(value, dict) and "row" in value:
            value = effective_base.get(value["row"])
            if not value:
                return None
        elif isinstance(value, dict):
            current = effective_base.get(key)
            if not _is_int(current):
                raise _fail(where, "the row has no %s to add %+d to" % (key, value["row_delta"]))
            value = current + value["row_delta"]
            if value < 0:
                return None
        resolved[key] = value
    return resolved


def _is_the_rows_kv_type(patch: dict | None, engine: str, row_config: dict) -> bool:
    """Whether `patch` only sets the K/V type the row already has: the arm would be the base. The K/V type is a key of the engine's section
    of the configuration (`llama.<engine>`, `strata_q4`, ...: `arms.config_path`)."""
    kv_type = row_config.get("kv_type")
    if not patch or kv_type is None:
        return False
    only = {"kv_type": kv_type}
    for key in reversed(arms.config_path(engine)):
        only = {key: only}
    return patch == only


def every_value(found: dict) -> list[dict]:
    """Every arm the knob can make, as the catalog writes a value (`{"name", "change"}`): its own `values`, and then the value that its ladder gives (`ladder_value`) to each number that
    no value of the knob sets. A reader that wants the change of an arm by its name takes it from here: `screen --again` makes arms such as `promote16`, and no value of the file has them."""
    return list(found["values"]) + [ladder_value(found, number, found["engines"][0]) for number, _ in _ladder_names(found)]


def value_names(found: dict) -> list[str]:
    """The names of the arms the knob can make: its values, and then one for each number of its ladder that no value sets (`every_value`)."""
    return [value["name"] for value in every_value(found)]


def ladder_value(found: dict, number: int, engine: str) -> dict:
    """The value (`{"name", "change"}`) that the knob's ladder gives to `number`, as a value of the catalog is written: named `<knob id><number>`, and the change of the knob's own values with that number in the place
    of theirs (the start option, the variable as a string, or the word after the flag in the `extra_args` of the section of `engine`). What else the values set, the number may depend on: strata-nemochonk reads
    `--kv-init` only with `--elastic 1`. KnobError for a knob with no ladder."""
    ladder = found.get("ladder")
    if not ladder:
        raise KnobError("knob %r has no ladder to make the number %d of" % (found["id"], number))
    return {"name": "%s%d" % (found["id"], number), "change": _at_number(found["values"][0]["change"], ladder, engine, number)}


def laid(base: arms.ArmSpec, change: dict, row_config: dict, where: str) -> arms.ArmSpec | None:
    """`base` with the `change` of a value of the catalog laid over it. Options are merged, `extra_argv` is appended, `env` merged (a null stays: the arm's env applies it last), `config_patch` deep-merged into the
    base's with `arms.patch_config`, and the `<engine>` key of a patch is the base's engine. `{"row_delta": d}` is the base's value of the option (the arm's own, else the row's `row_config`) plus d, `{"row": key}` what
    the row says under the key. None for a change that makes no arm: a count comes out below zero, or the row says nothing under the key. `where` names the value in a KnobError. `base` is not changed."""
    resolved = _resolved(where, change.get("options", {}), _effective(row_config, base.options))
    if resolved is None:
        return None
    patch = _substitute(change.get("config_patch"), base.engine)
    return dataclasses.replace(
        base, options={**base.options, **resolved}, extra_argv=list(base.extra_argv) + list(change.get("extra_argv", [])), env={**base.env, **change.get("env", {})}, workloads=list(base.workloads),
        draft_route=copy.deepcopy(base.draft_route), config_patch=arms.patch_config(copy.deepcopy(base.config_patch or {}), patch) if patch else copy.deepcopy(base.config_patch))


def arm_specs(base: arms.ArmSpec, found: dict, row_config: dict, config: dict | None = None, beyond: tuple | list = ()) -> list[arms.ArmSpec]:
    """One arm for each value of the knob: `base` with the value's change laid over it (`laid`), named as the value. A value that makes no arm is left out: one whose options leave the effective options as they are, one that
    only sets the K/V type the row already has, one that sets a flag ladder's flag to the number the base runs already (`config` is the launcher's
    configuration, which holds the flag's first words: laid over it, the arm would say the flag twice and start what the base starts), and one with a count below zero.
    `beyond` are numbers of the knob's ladder that the catalog has no value for: each is made as `ladder_value` gives it (`screen --again` names the ones its report asked for), unless
    a value of the catalog sets it. `base` is not changed."""
    if base.engine not in found["engines"]:
        raise KnobError("knob %r is for %s, not for %s" % (found["id"], ", ".join(found["engines"]), base.engine))
    effective_base = _effective(row_config, base.options)
    ladder = found.get("ladder")
    values = list(found["values"])
    if beyond:
        taken = {_axis_value(value["change"], ladder, base.engine) for value in values} if ladder else set()
        values += [ladder_value(found, number, base.engine) for number in beyond if number not in taken]
    held = None  # the number a flag ladder's base runs: a value that sets it is the base
    if ladder and "extra_arg" in ladder:
        held = ladder_number(found, {"engine": base.engine, "options": base.options, "env": base.env, "config_patch": base.config_patch}, row_config, config)
    specs = []
    for value in values:
        where = "knob %r: value %r" % (found["id"], value["name"])
        change = value["change"]
        spec = laid(base, change, row_config, where)
        if spec is None:
            continue
        if held is not None and _axis_value(change, ladder, base.engine) == held:
            continue
        patch = _substitute(change.get("config_patch"), base.engine)
        differs = _effective(row_config, spec.options) != effective_base or bool(change.get("extra_argv")) or \
            bool(change.get("env")) or (bool(patch) and not _is_the_rows_kv_type(patch, base.engine, row_config))
        if not differs:
            continue
        specs.append(dataclasses.replace(spec, name=value["name"]))
    return specs


def ladder_number(found: dict, arm: dict, row: dict, config: dict | None) -> int | None:
    """The number that `arm` (the fields of an arm, as `arms.ArmSpec` or SERIES.json has them: `engine`, `options`, `env`, `config_patch`) runs along the knob's `ladder`. For an option it
    is the arm's own, else the base row's (`row`: what the matrix planned with the base's options on top); for a variable the arm's `env`; for a flag the whole number after the flag's last
    place in the `extra_args` of the engine's section, the launcher's configuration's (`config`, none when it is not given) and then the arm's `config_patch`: the engine keeps the last of a
    repeated flag, and an arm adds its flag after the configured words. Where the arm and the row say none, the ladder's `default` (None when it has none, and for a flag that is there with
    no whole number after it: nothing says what the engine runs)."""
    ladder = found["ladder"]
    kind, name = ladder_axis(ladder)
    if kind == "option":
        number = (arm.get("options") or {}).get(name)
        number = number if _is_int(number) else row.get(name)
        return number if _is_int(number) else ladder.get("default")
    if kind == "env":
        number = (arm.get("env") or {}).get(name)
        return int(number) if isinstance(number, str) and _WHOLE.fullmatch(number) else ladder.get("default")
    present, number = _flag_number(_extra_args(config, arm["engine"]) + _extra_args(arm.get("config_patch"), arm["engine"]), name)
    return number if present else ladder.get("default")


def ladder_next(found: dict, tried: list, fastest, count: int = 2) -> list[int]:
    """The next values to try along the knob's `ladder` when its fastest arm, whose number is `fastest`, sits at the end of the numbers `tried` (those of its arms and the base's): the
    `count` values of the ladder's `beyond` above the highest number tried, or of its `below` under the lowest, the nearest first. Empty when the knob has no ladder, when `fastest` is not
    one of the numbers tried or is not at an end, and when the ladder has nothing past it."""
    ladder = found.get("ladder")
    if ladder is None or fastest not in tried:
        return []
    if fastest == max(tried):
        return [number for number in sorted(ladder.get("beyond", [])) if number > max(tried)][:count]
    if fastest == min(tried):
        return [number for number in sorted(ladder.get("below", []), reverse=True) if number < min(tried)][:count]
    return []


# ------------------------------------------------------------------ the document

_CLASS_TEXT = {
    "bitwise": "the answers are the base's, token for token and logprob for logprob (the exactness probe, `overgear exact`, must say identical)",
    "rounding": "the same model computed in another order or place: the greedy text may part from the base's at a near-tie token, so the "
                "exactness probe replays the same request history on both sides",
    "changes": "the answers change on purpose (a quantized K/V cache, another scheduling of the adaptive tier): a speed verdict makes it a "
               "candidate, not an adoption, until the KL gate or the user says so",
}
_NUMERICS_TEXT = ("`kl` means the KL gate can judge the knob: the reference tool expresses it (K/V type, flash attention, ubatch, experts on "
                  "the CPU, the expert cache, environment variables). Any other text says why KL does not apply to it.")
_FILL_TEXT = ("**Acts at a filled context** (`acts_at_fill`): the K/V type, the micro-batches and the prefill chunk show at a long context, not on the prompts of 75 to 100 tokens "
              "that `u2` and `u5` send. The recipe of the cookbook (`overgear/recipes/`) leaves a value of such a knob out only when an earlier campaign judged it on `w4` or `cc`, "
              "whatever the verdict of the short prompts was.")
_RAM_TEXT = ("**Depends on the experts in RAM** (`depends_on_ram`): the threads, the lazy loading, the experts on the CPU and their read-ahead and cache do what they do for the experts "
             "that the host holds. The recipe speaks for a value of such a knob only when the share of the layers whose experts live in RAM (`cpu_moe_layers` over the model's layers) of "
             "the entry is within 10 points of the campaign's.")
_LEVER_TEXT = ("**A memory lever** (`memory_lever`): the knob changes no computation of a token, only how much memory the engine asks for (the draft context's micro-batch). Its arm can be "
               "faster only through what the matrix plans with the memory it frees, so `screen` makes it only when the matrix's row for it differs from the base's in the placement "
               "(the context, the layers on the host, the micro-batch, the cache and its load mode, the threads), and leaves it out, with the reason, when the plan does not move.")
_LADDER_TEXT = ("**A ladder** (`ladder`): the number that the values of the knob step along (a start option, a variable, or the number after a flag in the `extra_args` of a Strata engine) and the "
                "values to try next. When the fastest arm of the knob is the highest of the numbers tried, the base's included, `screen-report` names the next values above it (`beyond`); "
                "when it is the lowest, those below it (`below`); `screen --again` makes arms for them, named `<knob id><number>`, in a series of its own.")
_LADDER_WORD = {"option": "Option", "env": "Variable", "extra_arg": "Flag"}
_CHANNELS_TEXT = (
    "**Where an environment variable of a Strata arm goes.** An arm's `env` reaches the Strata Python server, which starts the engine with "
    "its own environment and the run config's `env` laid over it, so the engine sees it too. `config_patch` `<section>.env` reaches only the "
    "engine for `strata` and `strata_q4`, whose adapters write it into the run config's `env`; the `strata_inkling` adapter has no run config "
    "`env`, so there it is part of the environment the server is started with. A variable that the server reads itself "
    "(`STRATA_INKLING_SHARED_PREFIX`) goes in `env`; a variable of the engine goes in `config_patch`, which wins over the arm's `env`. "
    "`extra_argv` reaches the server and never the engine.")
_KV_TEXT = (
    "**The K/V type of a target.** It is a key of the engine's section of the configuration, set by `config_patch` (`llama.<engine>.kv_type`, "
    "`strata_q4.kv_type`, `strata.kv_type`): the adapter and the matrix both read it, and the matrix sizes the K/V cache from it. A Strata engine also "
    "has a start option `kv`, which the matrix does not see, so an arm that sets it is refused (`overgear.arms.check_spec`). A knob changes the type "
    "through `config_patch` only.")
_STRATA_TEXT = ("The `strata` engine (Flash-Next) has had no model since 2026-12-05, when the user deleted it, so there is no catalog for it: "
                "a catalog nobody can run is dead data. What was measured on it, the knobs that gave a gain and the ones that did not, is in "
                "docs/amd-rdna3.md (search for Flash-Next) and in engines/README.md.")


# Switches that were in the catalog and are not, with why: a catalog arm must test what its name says, and these could not. Written here because the knob is gone and its reason
# is not in any data file.
_ABSENT = (
    ("kv_draft", "the draft K/V type under an f16 target (`-ctkd`, `-ctvd`). Every base of this machine has a q4_0 target (the user's configuration), and the launcher already puts the "
                 "draft K/V in the target's type; a draft type other than the target's is refused unless the target is f16 (`overgear.arms.DRAFT_KV_FLAGS`), so on every screen the "
                 "knob was `needs kv_f16` and never made an arm. What was measured is in docs/amd-rdna3.md (\"Second round: the Vulkan queue, the draft K/V, a smaller file\")."),
    ("lazy_off", "`-lzm off`. llama.cpp reads a tensor lazily only when its loader marks it and it is larger than 4 GiB (`llama_lazy_table_min_bytes`: the per-layer tables of deepseek41, "
                 "gemma4, hy_v4_flash and qwen4exp), and every llama.cpp arm reads the whole model file through the page cache before it starts, so decode cannot see lazy reads: 5 of "
                 "5 arms on the five screens of 2026-12 were the base against the base. Where a table is lazy the flag replaces the matrix's plan, which holds none of it in RAM "
                 "(`-lzm off` loads it: 105 GiB for DeepSeek-V4.1-Flash)."),
    ("load_none", "`-lm none`. The matrix plans the load mode with the expert cache (`load_mode` of the row: `none` when the RAM holds the host experts pinned, else `mmap`), so on a "
                  "base with a cache the arm is the base, and on one without a cache the pinned experts are RAM that no gate of the matrix counts for a flag. The start option `load_mode` is "
                  "the way to ask for one (the `memory` gate counts what it pins, with a cache or without), and `moe_cache`, `moe_nocache` and `moe_cache_hip` are the arms of the cache."),
    ("shared_prefix", "strata-inkling's request-slot router with its shared prefix. The server turns it on only for a request that starts with system or developer messages, and every "
                      "body that overgear sends is one user message, so the arm was the base on every workload; Inkling-2-Mini has had no model here since 2026-12-15."),
)


def _code(text) -> str:
    return "`%s`" % text


def _change_text(change: dict) -> str:
    return _code(json.dumps(change, ensure_ascii=False, separators=(", ", ": ")))


def _knob_md(found: dict) -> list[str]:
    lines = ["### %s" % found["id"], "",
             "Engines: %s. Class: **%s**. Numerics: %s." % (", ".join(_code(e) for e in found["engines"]), found["exact"],
                                                           _code(KL) if found["numerics"] == KL else "a sentence (below)"), ""]
    lines += ["- **What.** " + found["what"], "- **Cost it acts on.** " + found["cost"],
              *(["- **Depends on the experts in RAM.** Yes (`depends_on_ram`): the recipe speaks for a value of this knob only for a campaign whose share of layers with their experts in RAM is within 10 points of the entry's."]
                if found.get("depends_on_ram") else []),
              *(["- **Acts at a filled context.** Yes (`acts_at_fill`): the recipe leaves a value of this knob out only when an earlier campaign judged it on `w4` or `cc`."]
                if found.get("acts_at_fill") else []),
              *(["- **A memory lever.** Yes (`memory_lever`): `screen` makes the arm only when the matrix plans another placement with it."] if found.get("memory_lever") else []),
              *(["- **Ladder.** %s %s; values to try past the ends: %s." % (_LADDER_WORD[ladder_axis(found["ladder"])[0]], _code(ladder_axis(found["ladder"])[1]), "; ".join(
                  "%s %s" % (side, ", ".join(str(number) for number in found["ladder"][side])) for side in ("below", "beyond") if found["ladder"].get(side)))]
                if found.get("ladder") else []),
              "- **Why this class.** " + found["evidence"], "- **Numerics.** " + (_code(KL) if found["numerics"] == KL else found["numerics"])]
    if found["requires"]:
        lines.append("- **Needs.** " + ", ".join(_code(name) for name in found["requires"]))
    if found["excludes"]:
        lines.append("- **Not with.** " + ", ".join(_code(name) for name in found["excludes"]))
    lines.append("- **Values** (each is an arm, named as shown):")
    lines += ["  - %s: %s" % (_code(value["name"]), _change_text(value["change"])) for value in found["values"]]
    lines += ["- **History on this machine.** " + found["history"], "- **Source.** " + found["source"], ""]
    return lines


def _table_md(knob_list: list) -> list[str]:
    lines = ["| id | class | numerics | values | needs | not with |", "|---|---|---|---|---|---|"]
    for found in knob_list:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            _code(found["id"]), found["exact"], _code(KL) if found["numerics"] == KL else "sentence",
            ", ".join(_code(v["name"]) for v in found["values"]), ", ".join(found["requires"]) or "", ", ".join(found["excludes"]) or ""))
    return lines + [""]


def _refused_md(table: dict) -> list[str]:
    """The flags (or variables) of `table`, grouped by reason in the order the reasons first appear."""
    reasons: dict[str, list] = {}
    for word, why in table.items():
        reasons.setdefault(why, []).append(word)
    return ["- %s: %s" % (", ".join(_code(word) for word in words), why) for why, words in reasons.items()] + [""]


def markdown(engine: str | None = None) -> str:
    """KNOBS.md: the catalog as a document, the same text for the same catalog. With `engine`, only the knobs that list it."""
    if engine is not None and engine not in ENGINES:
        raise KnobError("engine %r is not one of %s" % (engine, ", ".join(ENGINES)))
    lines = [
        "# Knob catalog", "",
        "This file is generated from the catalog (`overgear/knobs/*.json`) by `scripts/overgear knobs --markdown`. Do not edit it by hand: "
        "`tests/overgear/test_knobs.py` compares it with the text the program generates, so a hand edit fails the tests and is lost at the next "
        "generation. Change the data, then generate it again.", "",
        "A knob is one change to the base arm that overgear can test. Each value of a knob is one arm: the base arm with the value's change "
        "laid over it (`overgear.knobs.arm_specs`), named as the value. A knob applies to a base arm only when its needs hold and its "
        "exclusions do not (`overgear.knobs.applicable`); the predicates read the model's intake and the base's matrix row.", "",
        "## How to read it", "",
        "**Class** (`exact`), how the answers move:", ""]
    lines += ["- **%s**: %s" % (name, _CLASS_TEXT[name]) for name in CLASSES]
    lines += ["", "**Numerics**: " + _NUMERICS_TEXT, "", _FILL_TEXT, "", _RAM_TEXT, "", _LEVER_TEXT, "", _LADDER_TEXT, "", _CHANNELS_TEXT, "", _KV_TEXT, "", "**Predicates** (`needs` and `not with`):", ""]
    lines += ["- %s: %s" % (_code(name), PREDICATE_TEXT[name]) for name in PREDICATES]
    lines += [""]
    for name, knob_list in _shipped().items():
        shown = [found for found in knob_list if engine is None or engine in found["engines"]]
        if not shown:
            continue
        lines += ["## " + name[:-len(".json")], ""] + _table_md(shown)
        for found in shown:
            lines += _knob_md(found)
    lines += ["## strata", "", _STRATA_TEXT, "", "## Left out of the catalog on purpose", "",
              "A switch that a screen arm could not test by its name is not offered: its reason, so that nobody adds it again without the thing that was missing.", ""]
    lines += ["- `%s`: %s" % (name, why) for name, why in _ABSENT] + [""]
    lines += ["## Refused", "",
              "An arm cannot add these; `overgear.arms.check_additions` refuses them before anything starts (REFERENCE.md, Arm files).", "",
              "### llama-server flags (`overgear.arms.REFUSED_LLAMA_FLAGS`)", ""]
    lines += _refused_md(arms.REFUSED_LLAMA_FLAGS)
    lines += ["### Draft K/V flags, refused unless the arm's target K/V type is `f16` (`overgear.arms.DRAFT_KV_FLAGS`)", ""]
    lines += _refused_md(arms.DRAFT_KV_FLAGS)
    lines += ["### Engine flags of Strata, in the `extra_args` of the section (`overgear.arms.REFUSED_STRATA_FLAGS`)", ""]
    lines += _refused_md(arms.REFUSED_STRATA_FLAGS)
    lines += ["### Environment variables, on every engine (`overgear.arms.REFUSED_ENV`)", ""]
    lines += _refused_md(arms.REFUSED_ENV)
    return "\n".join(lines[:-1]) + "\n"


# ------------------------------------------------------------------ the command

def _line(found: dict) -> str:
    needs = "; ".join(filter(None, ["needs " + ", ".join(found["requires"]) if found["requires"] else "",
                                    "not with " + ", ".join(found["excludes"]) if found["excludes"] else ""]))
    return "%s %s %s values: %s%s | %s" % (found["id"], found["exact"], ",".join(found["engines"]), ", ".join(v["name"] for v in found["values"]),
                                          " | " + needs if needs else "", found["what"].split(". ")[0].rstrip("."))


def _cmd_knobs(args: argparse.Namespace) -> int:
    if args.markdown:
        print(markdown(args.engine), end="")
        return 0
    for found in load(args.engine):
        print(_line(found))
    return 0


def register(subparsers) -> None:
    command = cli.add_command(subparsers, "knobs", "print the knob catalog: one line a knob, or the whole document (KNOBS.md) with --markdown",
                              cli.guarded(_cmd_knobs, (KnobError,)))
    command.add_argument("--engine", help="only the knobs of this engine (%s)" % ", ".join(ENGINES))
    command.add_argument("--markdown", action="store_true", help="print KNOBS.md, as generated from the catalog")
