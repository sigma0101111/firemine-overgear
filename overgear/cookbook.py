"""The cookbook: one recipe file for each architecture, engine and memory placement, with what finished campaigns measured there.

The format is in overgear/docs/REFERENCE.md (`### A recipe file`). A recipe says where to start and replaces no measurement.

- `entry_of` reads the dossier of a campaign (`intake.json`, `screen/SCREEN.json`, the series, `adopt/ADOPT.json`) and its hours of the GPU (`overgear.hours`), and makes the entry of one engine; `put` writes
  it into the recipe of its key (`path_of` is where that file is); `read` gives the entries of a recipe back. `every_lesson` makes the entries of every campaign of this machine, `news` says which of them the
  recipes do not have, and `keep` writes those and commits the files, so that no recipe is left changed for the next adoption to refuse: `cookbook learn` and a night that has nothing left to do call them.
  `learn`, `single`, `list` and `show` are the command line (`scripts/overgear cookbook ...`).
- A *value* is an arm of the campaign's screen (one value of one switch of the knob catalog), kept with the change that its arm made, in the words of the catalog when the catalog still gives that (`_change_of_arm`). It is learned only from a screen made on a
  plain base arm (`beyond_plain`, the test `screen` applies to the base it is asked to screen), and with the facts of that base (`base_facts`), so that a campaign with another base
  can tell the value was judged on something else. A *patch* is a series that judged an engine built from a code job's change (a new arm whose variant is a code job's: `c<N>`)
  against another build; the series of a pin, of a bump, of a hand-made variant and of a switch are not patches. A patch is named by its series.
- Both are kept with the outcome the verdicts add up to (`outcome_of`); one with a verdict that is not one of the three words of `overgear.stats` (an arm that failed or was disturbed
  has `not evaluated ...`) is left out, so that the recipe holds only what was decided; a read cell (`<workload>.read`, the prompt reading) that was not evaluated is left out of the
  verdicts and `note` says so (`decided`): the driver pauses the one cold read an arm has in most arms of a ROCm engine, and that must not cost the value what the decode decided. The entry also keeps how far apart the two base arms of the screen were, for each workload
  (the largest gap of its series, when `screen --again` added some): a `none` that the screen could not have seen a gain in is no reason to leave a value out.
- A *cure* is what a series judged of a change to the engine: the series of the loop of `improve` (`improve/IMPROVE.json`: what a finding of the profile asked for, what it gave, the other cures that were in the
  same arm and the series that says so) and any other series outside a phase and outside `improve` whose two sides differ in the patches of the engine variant they run, in a start option, in a variable or in
  a word of the engine's command line, `extra_args` and `extra_argv` alike (`_series_cures`: the Nano campaign's `avx512p` and `decode1`, which the user made by hand). A series with an arm that was off a card with room for the model teaches nothing (`_off_card`). A side that changes several things at once is one cure of several parts, each part an entry with the others' keys in `with`,
  and its words say that nothing tells the parts apart (a series judges the side); what else the arms differ in and no change can say (another context, a flag that is gone, another draft route) is in the words too, because the verdict covers it. The newest series that judged a cure is the
  one, but a value that was no faster leaves the word to another one of the same cure that was (`_last_word`). An exploration is no verdict and is not learned as a cure, and neither is a series whose arm's numerics did not
  pass (`improve`'s proof): a speed that an engine got by computing something else is no speed of the cure. A cure changes the order in which the next loop on the same engine and memory placement tries its own
  (`overgear.cookbook_advice.cures_that_worked`); on a model like the one that was measured it is tried first when it was faster, though nothing asks for it (`seeds`), and left out when it was slower by itself (`lost`).
- A cure keeps the `change` that another model can be given (`overgear.changes`: start options, words of the engine's command line, variables), at the value that the series judged, and the `class` that the loop had for it
  (whether the engine's arithmetic changes, and what the numerics say of it; nothing for a series made by hand). The change is `null` when another model cannot be given it: a cure that is no change of the start alone (a
  patch, a file that was made, rules that were simulated), an option, a variable or a flag that was sized for this model (`OF_THE_MODEL`), a file of this machine, drafts turned off. It is `null` too for the single part of a series made by hand whose sides differ
  in something else as well (another context, a flag that is gone, another engine): the verdict is of all of it, and only the words say so. And it is `null` for a cure that was slower on an engine variant (`_lost_on_a_variant`):
  the `build` of an entry is the launcher's, which that loss does not judge.
- A cure that was *tried* is one that explorations saw nothing in or found worse (`tried`: the tries of `improve` and the explorations of `explore/*/EXPLORE.json`, by their cure's key and words, the word `worse` or `unclear`,
  the figures, the exploration and when). It is no verdict: one arm cannot say `slower`. It only puts the cure later in the order of the next loop on the same engine and memory placement
  (`overgear.cookbook_advice.cures_tried`), never out. A word that the machine withheld, an exploration that failed or could not be compared, a cure that was `better` once and a cure that a series judged are not tried.
- `build` is the engine as its build script stamped it (`firemine.build_stamp`: the family, the pin and the digest of the patch files it was made from). Each arm records the stamp that stood beside the binary when it
  ran (`build_stamp` of `arm.json`): when all the arms on the launcher's build have it and agree, that is the build, also after the engine was built again (`_build_of_arms`), and when two differ the entry says `null`. Arms of
  before that record are asked by their time: the stamp of today is theirs when every arm started after the time it says that content began (`since`, which a rebuild
  with the same content keeps) and no file the engine loads is newer than the stamp (`_stamp_of`), else the engine that was measured is not known and the entry says `null`, but for one that knew it and stands on the same series. The
  repository as it is now is never asked: it may name another pin than the binary was built from.
- The *traits* of an entry (`traits_of`) say what kind of model was measured, for what holds beyond its architecture: whether it has experts, what the launcher drafts with when nothing asks for a drafter and whether some
  of its layers see a sliding window alone. The engine and the place of the weights are no traits: the key of the recipe has them. `null` when they are not known: a model that is not registered any more, or one with no MTP
  head whose campaign skipped the drafters phase. An entry leaves something out only for a model with the same traits, both known (`overgear.cookbook_advice.stale`), and learning a campaign again keeps the traits that its
  model had when it was still there (`entry_of`).
- What an entry closed (`closed`: a value, a cure or a tried one that gave nothing or was slower, a patch that was slower) keeps the conditions of the arms that closed it (`closed_under`, `overgear.conditions`): the disk and its
  speed, the free RAM, what was taken of the card, the queue, the build. Nobody leaves a lever alone for a word that was said under others (`overgear.cookbook_advice.reopened`).
- `singles` are runs that a person made outside a campaign, one for each side: what was compared (in words, and by the key of the cure), the two figures, where they are and the conditions. They are no verdict, so nothing ranks or
  leaves out anything by them; made under other conditions than those of now, they say that the cure is to be measured. `single` writes them, and learning the campaign again keeps them.
- Learning a campaign again replaces its entry, and takes from the old one what can no longer be read: the patches of a variant whose tree is gone, the traits, the build and the single runs. `losses` says what an entry has less than before.
- A screen and a research night are measured at their own times: `values_measured` is the time the newest arm of the screen started, `patches_measured` that of the newest arm of the
  patch series and `cures_measured` that of the newest series of a cure (null when the entry has none of them), with their offset, and `measured` the latest of the three. The entries of a recipe are kept in the order of `measured`,
  oldest first; the advice tells which is newest for the values and for the families by their own times.
- The facts of the base (`base_facts`) of a Strata engine hold its run config's `args` and `env` (what `--config` names), which the server's command line does not say; `ram_share` is
  the share of the model's layers whose experts the host holds, a number that is compared with a tolerance and not for equality."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
from datetime import datetime

from firemine import config as firemine_config, dflash2, llama_arch, registry as firemine_registry
from overgear import arms, cli, code, conditions, fsio, hours, knobs, paths, phases, scout, series, seriesresult, stats, trees, variants
from overgear.campaign import REPORT_STEPS, SERIES_PHASES, Campaign, CampaignError, refuse_under_executor
from overgear.common import now as _now

SUBJECT_CHARS = 52  # what `git format-patch` keeps of a subject in the name of its file
STAMP_COMMITS = 200  # how many commits of the patches `_stamp_patches` looks at
RECIPES_DIR = "overgear/recipes"  # relative to the repository's root
SCHEMA = 3
FASTER, SLOWER, MIXED, NONE = "faster", "slower", "mixed", "none"
VRAM, RAM, DISK = "vram", "ram", "disk"

OUTCOMES = (FASTER, SLOWER, MIXED, NONE)
MEMORIES = (VRAM, RAM, DISK)
# The verdict words an entry keeps: those of `overgear.stats`. Any other word (`not evaluated ...`) is no decision.
WORDS = (stats.FASTER, stats.SLOWER, stats.NO_DIFFERENCE)
# The options of a llama.cpp row that read the experts from the disk.
DISK_OPTIONS = ("expert_readahead", "no_repack")
# The files of a campaign's dossier that the cookbook reads and that other modules write: the screen report (`overgear.screen` writes it and `screen/CANDIDATES.json`, which says the
# row and the base the screen was made on), the report of the drafters (`overgear.drafters`) and the adoption (`overgear.adopt`). A test holds each name to the module's own: a module that imports
# this one cannot be imported here.
SCREEN_FILE = REPORT_STEPS["screen"][0]
CANDIDATES_FILE = "screen/CANDIDATES.json"
DRAFTERS_FILE = "drafters/DRAFTERS.json"
ADOPT_FILE = "adopt/ADOPT.json"
IMPROVE_FILE = "improve/IMPROVE.json"
# What a proof in a series of IMPROVE.json says (`overgear.improve.NOT_PASSED`) when the numerics of the series' arm did not pass: the series teaches nothing.
PROOF_NOT_PASSED = "not passed"
SCREEN_SID, FIRST_BASE = "screen", "base1"
# The file a build script writes beside the build of each backend (`firemine/build_stamp.py`).
STAMP_FILE = "build-stamp.json"
# The series of the dossier that a phase makes, named as the phase (a test holds them to the modules that make them): none of them is a patch. The series of the confirm phase are
# named as the user likes.
PHASE_SERIES = tuple(name for name in SERIES_PHASES if name != "confirm")
# What a gain has to be, in percent, for the verdict of a screen to see it: the minimum relative effect of `overgear.stats`.
MIN_EFFECT_PCT = stats.MIN_REL * 100

KEY_PARTS = ("arch", "engine", "memory")
ENTRY_KEYS = ("campaign", "measured", "values_measured", "patches_measured", "cures_measured", "model", "traits", "weights_bytes", "format", "context", "card", "build", "base", "base_gap_pct",
              "values", "patches", "cures", "tried", "closed_under", "singles", "baseline", "adopted", "phase_minutes")
TRAITS_KEYS = ("moe", "drafter", "swa")
# What the launcher drafts with when nothing asks for a drafter (`firemine.matrix`): the head in the model's file, else a drafter file (DFlash2 or DSpark) that fits and is on disk, else nothing.
DRAFTERS = ("mtp", "dflash2", "dspark", "none")
VALUE_KEYS = ("name", "knob", "change", "verdicts", "change_pct", "outcome")
PATCH_KEYS = ("name", "series", "verdicts", "outcome")
CURE_KEYS = ("cure", "key", "change", "class", "findings", "with", "series", "verdicts", "change_pct", "outcome")
# What a change can be made of (`overgear.changes`), and the class of a cure: whether the engine's arithmetic changes (one of `knobs.CLASSES`) and what the numerics have to say of it.
CHANGE_KEYS = ("options", "extra_args", "env")
CLASS_KEYS = ("exact", "numerics")
# The settings that are the campaign's, were sized for the model or name a file made for it (a drafter is trained for one model): a change that sets one is given to no other model.
OF_THE_MODEL = ("max_context", "gpu_layers", "cpu_moe_layers", "moe_cache_mib", "draft_vocab", "short_ubatch", "LLAMA_UBATCH_SHORT", "drafter", "-ctk", "-ctv", "--cache-type-k", "--cache-type-v", "-c", "--ctx-size")
TRIED_KEYS = ("cure", "key", "with", "says", "change_pct", "source", "at")
SINGLE_KEYS = ("what", "key", "figures", "unit", "source", "at", "under")
# What an exploration says (`overgear.explore`) and the two of its words that a cure that was tried has: it is never `faster` or `slower`, which are the words of a series.
TRIED_WORDS = ("worse", "unclear")
EXPLORE_DIR, EXPLORE_FILE = "explore", "EXPLORE.json"
BUILD_KEYS = ("family", "pin", "patches")
BASE_KEYS = ("drafter", "spec", "kv_type", "env", "flags", "ram_share")
# How far apart (as a share of the model's layers) the experts held in RAM of two campaigns may be for a value of a knob that depends on them to be heard: 10 points.
MAX_RAM_SHARE_GAP = 0.10
# One part of a key: letters, digits, `_` and `.`, joined by single hyphens, so that the file name `<arch>--<engine>--<memory>.json` holds no separator, no space and no `--` of its own.
_PART = re.compile(r"[A-Za-z0-9_.]+(?:-[A-Za-z0-9_.]+)*")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
# A word of a command line that is a number (`-1`), not the next flag.
_NUMBER = re.compile(r"-?[0-9][0-9.]*")


class CookbookError(ValueError):
    pass


class RecipeError(CookbookError):
    """A recipe file of the repository cannot be read: nobody knows what is in it, so nothing may be written in its place."""


def is_flag(word: str) -> bool:
    """Whether a word of a command line is a flag: it begins with `-` and is not a number (`-1` is the value of the flag before it)."""
    return word.startswith("-") and not _NUMBER.fullmatch(word)


def flag_pairs(words: list) -> list:
    """`[(flag, (its values))]` of the words of an engine's command line: a word that begins with `-` and is not a number is a flag, and the words up to the next one are its values."""
    found: list = []
    for word in words:
        if is_flag(word):
            found.append((word, ()))
        elif found:
            found[-1] = (found[-1][0], found[-1][1] + (word,))
    return found


def cure_key(cure: dict) -> str:
    """The name of a cure of `overgear.findings` without its values, which the campaigns share: its kind and, for an arm, the flags, the start options and the variables it sets (a value depends on the model: `--kv-init`), for a
    file to make its name, for a patch of the repository the file, for a search what it searches, for a code job the finding that asks for it, for a search of the engine's upstream the operations that it asks for."""
    kind = cure["kind"]
    if kind == "arm":
        return "arm " + " ".join([word for word in cure.get("extra_args") or [] if is_flag(word)] + list(cure.get("options") or {}) + list(cure.get("env") or {}))
    return "%s %s" % (kind, {"make": lambda: cure["file"].strip("{}"), "port": lambda: os.path.basename(cure["patch"]), "patch": lambda: cure["finding"], "upstream": lambda: cure["about"], "simulate": lambda: cure["what"]}[kind]())


ERRORS = (CookbookError, CampaignError)


# ------------------------------------------------------------------ the key and the build

def memory_of(engine: str, row_config: dict) -> str:
    """`vram`, `ram` or `disk` for an engine and the `config` of its row in intake.json: `disk` when the row reads the experts from the disk (`expert_readahead` or `no_repack`),
    else `ram` for a Strata engine and for a row that puts weights in RAM (`cpu_moe_layers` above 0, or `gpu_layers`, which a row that keeps every layer on the card has as null),
    else `vram`."""
    try:
        family = scout.engine_family(engine)
    except scout.ScoutError as error:
        raise CookbookError(str(error)) from None
    if any(row_config.get(option) for option in DISK_OPTIONS):
        return DISK
    if not trees.is_llama(family) or row_config.get("cpu_moe_layers") or row_config.get("gpu_layers") is not None:
        return RAM
    return VRAM


def key_of(intake: dict, engine: str) -> dict:
    """`{"arch", "engine", "memory"}` of a campaign's intake for one engine. An architecture that overgear wrote (`llama_arch.written`) is one name for models that differ as two architectures do, so its `arch` is
    `<architecture>:<general.basename of the file, in lower case>`: the sizes and the fine-tunes of one model share a recipe, two models share none. CookbookError when the intake has no row with a config for the
    engine, and for a written model whose file does not say its base name."""
    try:
        arch = intake["model"]["arch"]
    except (KeyError, TypeError):
        raise CookbookError("the intake has no model architecture") from None
    if not isinstance(arch, str) or not arch:
        raise CookbookError("the intake's model architecture %r is not a name" % (arch,))
    if llama_arch.written(arch):
        name = intake["model"].get("basename")
        if not isinstance(name, str) or not _PART.fullmatch(name):
            raise CookbookError("the model's file does not say which model it is (general.basename is %r) and overgear wrote %s for more than one: it has no recipe of its own" % (name, arch))
        arch = "%s:%s" % (arch, name.lower())
    rows = intake.get("engines")
    row = rows.get(engine) if isinstance(rows, dict) else None
    config = row.get("config") if isinstance(row, dict) else None
    if not isinstance(config, dict) or not config:
        raise CookbookError("the intake has no row with a config for %s: it is an engine that cannot run this model (or it was not asked)" % engine)
    return {"arch": arch, "engine": engine, "memory": memory_of(engine, config)}


def _locations(engine: str) -> tuple:
    """(the binaries of the build that runs `engine`, its own binary, the stamp beside the build) as paths, from the launcher's configuration. For llama.cpp: every file of the
    directory of `llama-server` (it loads `libllama.so` and `libggml*.so`, and a backend's library is one more file), the server, and the stamp one directory above them (beside `bin/`,
    where `architectures.txt` is). For Strata: the executables of the build (`strata` and `strata-inkling` are built together by one script, so a stamp of the one is the stamp of the
    other), the engine's own, and the stamp beside the `strata` executable; strata-q4 has an executable of its own. KeyError and TypeError for an engine the configuration does not
    name."""
    config = firemine_config.load()
    node = config
    for key in arms.config_path(engine):
        node = node[key]
    if "server_bin" in node:
        server = node["server_bin"]
        with os.scandir(os.path.dirname(server)) as entries:
            files = [entry.path for entry in entries if entry.is_file()]
        return files, server, os.path.join(os.path.dirname(os.path.dirname(server)), STAMP_FILE)
    if scout.engine_family(engine) == "strata":
        executables = [config[section]["exe"] for section in ("strata", "strata_inkling") if isinstance(config.get(section), dict) and "exe" in config[section]]
        return executables, node["exe"], os.path.join(os.path.dirname(config["strata"]["exe"]), STAMP_FILE)
    return [node["exe"]], node["exe"], os.path.join(os.path.dirname(node["exe"]), STAMP_FILE)


def _stamp_of(engine: str) -> tuple | None:
    """(the stamp of the build that runs `engine`, from when that content has been what the build holds as an epoch time), or None when the engine has no stamp: no stamp file beside
    the build, no binary of the engine, an engine the configuration does not name, or any file the engine loads (`_locations`) that is newer than the stamp file (it was made again
    some other way than the build script, which writes the stamp last, so the stamp is of the build before). The time is the stamp's own `since`, which a rebuild with the same
    content keeps (`firemine.build_stamp`), not the modification time of the file. The returned stamp is the pin and the patches digest: the digest of the build script and the versions
    of the tools only decide when the content began (`since`), they are not part of the build an entry names. CookbookError for a stamp that is not `{"pin", "patches", "script",
    "tools", "since"}` (a commit, two sha256, a table of tool names and versions and an ISO time with an offset) and for a configuration that cannot be read."""
    try:
        scout.engine_family(engine)
        loaded, own, path = _locations(engine)
    except scout.ScoutError as error:
        raise CookbookError(str(error)) from None
    except (KeyError, TypeError, OSError):
        return None
    except ValueError as error:  # firemine_config.ConfigError
        raise CookbookError("cannot read the launcher's configuration: %s" % error) from None
    try:
        written = os.stat(path).st_mtime
        made = [os.stat(binary).st_mtime for binary in loaded if os.path.exists(binary)]
        if not os.path.exists(own):
            return None
    except OSError:
        return None
    if not made or max(made) > written:
        return None
    found = _read_json(path, "the build stamp")
    if (not isinstance(found, dict) or set(found) != {"pin", "patches", "script", "tools", "since"} or not isinstance(found["pin"], str) or not _COMMIT.fullmatch(found["pin"])
            or not isinstance(found["patches"], str) or not _DIGEST.fullmatch(found["patches"]) or not isinstance(found["script"], str) or not _DIGEST.fullmatch(found["script"])
            or not isinstance(found["tools"], dict) or not all(isinstance(name, str) and isinstance(version, str) for name, version in found["tools"].items())):
        raise CookbookError("%s is not a build stamp: it is not {pin: 40 hexadecimal digits, patches: a sha256, script: a sha256, tools: names and versions, since: a time}" % path)
    try:
        since = moment_of(found["since"], "the since of %s" % path)
    except CookbookError as error:
        raise CookbookError("%s is not a build stamp: %s" % (path, error)) from None
    return {"pin": found["pin"], "patches": found["patches"]}, since.timestamp()


def build_of(engine: str) -> dict | None:
    """`{"family", "pin", "patches"}` of the build of `engine`: the family of its engines (`scout.engine_family`) and the stamp that its build script wrote beside the binary
    (`firemine.build_stamp`: the pin and the digest of the patch files it was made from). None when the build has no stamp (`_stamp_of`): which build the engine is, is not known then.
    The repository as it is now is not read: it may name another pin than the binary was built from."""
    found = _stamp_of(engine)
    return None if found is None else {"family": scout.engine_family(engine), **found[0]}


# ------------------------------------------------------------------ the files

def _check_part(value, what: str) -> str:
    if not isinstance(value, str) or not _PART.fullmatch(value) or "--" in value:
        raise CookbookError("%s %r cannot be part of a file name: use letters, digits, '_' and '.', joined by single '-'" % (what, value))
    return value


def _check_key(key) -> dict:
    """`key` as the file keeps it: a copy in the order of `KEY_PARTS`. CookbookError for what is not a key, and for a part that is not safe in a file name (it is refused, never rewritten)."""
    if not isinstance(key, dict) or set(key) != set(KEY_PARTS):
        raise CookbookError("a key is {arch, engine, memory}, got %r" % (key,))
    for part in KEY_PARTS:
        named, words = "the key's %s" % part, [key[part]]
        if part == "arch" and isinstance(key[part], str) and llama_arch.written(key[part]):  # `<architecture>:<model>` (`key_of`)
            words = key[part].split(":", 1)
            if len(words) == 1:
                raise CookbookError("%s %r does not say which model it is: `<architecture>:<general.basename>`" % (named, key[part]))
        for word in words:
            _check_part(word, named)
    if key["memory"] not in MEMORIES:
        raise CookbookError("the key's memory %r is none of %s" % (key["memory"], ", ".join(MEMORIES)))
    return {part: key[part] for part in KEY_PARTS}


def stem_of(key: dict) -> str:
    """The name of the recipe of `key` without its extension: `<arch>--<engine>--<memory>`."""
    key = _check_key(key)
    return "--".join(key[part] for part in KEY_PARTS)


def path_of(key: dict) -> str:
    """The path of the recipe of `key` relative to the repository's root: `overgear/recipes/<arch>--<engine>--<memory>.json`. The one place that makes the name: `read`, `put` and
    whoever needs the file (adopt looks at it before it starts) use it. CookbookError for a key that is not one or whose architecture, engine or memory is not safe in a file name."""
    return os.path.join(RECIPES_DIR, stem_of(key) + ".json")


def _is_int(value) -> bool:
    return type(value) is int


def _is_number(value) -> bool:
    return type(value) in (int, float)


def moment_of(text: str, where: str = "a time") -> datetime:
    """The moment of an ISO time with an offset (`2026-12-14T04:07:22+01:00`, an entry's `measured`). CookbookError for text that is not one: a time with no offset is not a moment."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        raise CookbookError("%s must be an ISO time with an offset, like 2026-12-14T04:07:22+01:00: got %r" % (where, text)) from None
    if moment.tzinfo is None:
        raise CookbookError("%s must say its offset from UTC, like 2026-12-14T04:07:22+01:00: got %r" % (where, text))
    return moment


def _object(value, keys: tuple, where: str) -> dict:
    """`value` as an object with exactly `keys`, a copy in their order."""
    if not isinstance(value, dict) or set(value) != set(keys):
        raise CookbookError("%s must be an object with %s" % (where, ", ".join(keys)))
    return {key: value[key] for key in keys}


def _words(value, where: str) -> dict:
    if not isinstance(value, dict) or not value or not all(isinstance(name, str) and word in WORDS for name, word in value.items()):
        raise CookbookError("%s must say a verdict of %s for each workload" % (where, ", ".join(WORDS)))
    return dict(value)


def _check_traits(found, where: str) -> dict | None:
    """`found` as the traits of an entry, a copy in the order of `TRAITS_KEYS`, None for traits that are not known; CookbookError for what is neither."""
    if found is None:
        return None
    traits = _object(found, TRAITS_KEYS, where + ": traits")
    if type(traits["moe"]) is not bool or type(traits["swa"]) is not bool or traits["drafter"] not in DRAFTERS:
        raise CookbookError("%s: traits must be {moe: true or false, drafter: one of %s, swa: true or false}, or null" % (where, ", ".join(DRAFTERS)))
    return traits


def _check_change(found, where: str) -> dict | None:
    """`found` as the change of a cure (`_for_others`), a copy in the order of `CHANGE_KEYS`, None for a cure that has none to give; CookbookError for what is neither."""
    if found is None:
        return None
    kinds = {"options": dict, "extra_args": list, "env": dict}
    if (not isinstance(found, dict) or not found or not all(key in kinds and isinstance(value, kinds[key]) and value for key, value in found.items())
            or not all(isinstance(word, str) for word in found.get("extra_args") or []) or not all(value is None or isinstance(value, str) for value in (found.get("env") or {}).values())):
        raise CookbookError("%s must be {options: {name: value}, extra_args: [text], env: {name: text or null}}, each left out when it is empty, or null" % where)
    return {key: copy.deepcopy(found[key]) for key in CHANGE_KEYS if key in found}


def _check_class(found, where: str) -> dict:
    """`found` as the class of a cure, a copy in the order of `CLASS_KEYS`; CookbookError for what is not one."""
    found = _object(found, CLASS_KEYS, where)
    if found["exact"] not in (None, *knobs.CLASSES) or not (found["numerics"] is None or (isinstance(found["numerics"], str) and found["numerics"])):
        raise CookbookError("%s must be {exact: one of %s, or null, numerics: text or null}" % (where, ", ".join(knobs.CLASSES)))
    return found


def _check_cures(found, where: str) -> list:
    """`found` as the cures of an entry, copies with their keys in the order of `CURE_KEYS`; CookbookError for what is not a list of them."""
    if not isinstance(found, list):
        raise CookbookError("%s: cures must be a list" % where)
    checked = []
    for item in found:
        item = _object(item, CURE_KEYS, where + ": cures")
        texts = [item["cure"], item["key"], item["series"], *(item["findings"] if isinstance(item["findings"], list) else [None]), *(item["with"] if isinstance(item["with"], list) else [None])]
        if not all(isinstance(text, str) and text for text in texts) or item["outcome"] not in OUTCOMES:
            raise CookbookError("%s: a cure has its words, its key, the findings that asked for it (none for a series outside `improve`), the keys of the cures that were with it, its series and an outcome of %s"
                                % (where, ", ".join(OUTCOMES)))
        item["change"] = _check_change(item["change"], "%s: what %s changes" % (where, item["cure"]))
        item["class"] = _check_class(item["class"], "%s: the class of %s" % (where, item["cure"]))
        item["verdicts"] = _words(item["verdicts"], "%s: the verdicts of %s" % (where, item["cure"]))
        if not isinstance(item["change_pct"], dict) or not all(isinstance(name, str) and (change is None or _is_number(change)) for name, change in item["change_pct"].items()):
            raise CookbookError("%s: the change of %s must be a number or null for each workload" % (where, item["cure"]))
        checked.append({**item, "findings": list(item["findings"]), "with": list(item["with"]), "change_pct": dict(item["change_pct"])})
    return checked


def _check_tried(found, where: str) -> list:
    """`found` as the cures that were tried of an entry, copies with their keys in the order of `TRIED_KEYS`; CookbookError for what is not a list of them."""
    if not isinstance(found, list):
        raise CookbookError("%s: tried must be a list" % where)
    checked = []
    for item in found:
        item = _object(item, TRIED_KEYS, where + ": tried")
        texts = [item["cure"], item["key"], item["source"], *(item["with"] if isinstance(item["with"], list) else [None])]
        if not all(isinstance(text, str) and text for text in texts) or item["says"] not in TRIED_WORDS:
            raise CookbookError("%s: a cure that was tried has its words, its key, the keys of the cures that were with it, an exploration and a word of %s" % (where, ", ".join(TRIED_WORDS)))
        moment_of(item["at"] if isinstance(item["at"], str) else "", where + ": the time of " + item["cure"])
        if not isinstance(item["change_pct"], dict) or not all(isinstance(name, str) and (change is None or _is_number(change)) for name, change in item["change_pct"].items()):
            raise CookbookError("%s: the change of %s must be a number or null for each workload" % (where, item["cure"]))
        checked.append({**item, "with": list(item["with"]), "change_pct": dict(item["change_pct"])})
    return checked


def closed(entry: dict) -> dict:
    """`{a lever: the item of it}` of what an entry closed, so that who reads it leaves it alone or puts it after the others: the values that were slower or gave nothing, by their names, the cures of a start that were, by their
    keys, the cures that explorations tried, by theirs, and the patches that were slower, as `patch <name>` (a family is left out for those alone). A cure that no start can have is none: nothing is left out for its word."""
    return {**{item["name"]: item for item in entry["values"] if item["outcome"] in (SLOWER, NONE)}, **{"patch " + item["name"]: item for item in entry["patches"] if item["outcome"] == SLOWER},
            **{item["key"]: item for item in entry["cures"] if item["change"] and item["outcome"] in (SLOWER, NONE)}, **{item["key"]: item for item in entry["tried"]}}


def _check_conditions(found: dict, where: str) -> dict:
    """`found` as conditions that arms ran under (`overgear.conditions`), a copy in their order; CookbookError for what is none of them."""
    texts, numbers = (conditions.DISK, conditions.QUEUE), (conditions.DISK_SPEED, conditions.RAM, conditions.CARD)
    if not isinstance(found, dict) or not found or not set(found) <= set(conditions.MATTERS[DISK]) or not all(isinstance(found[name], str) and found[name] for name in texts if name in found) or not all(
            _is_number(found[name]) for name in numbers if name in found):
        raise CookbookError("%s must be one or more of %s, %s (text), %s (numbers) and %s" % (where, *texts, ", ".join(numbers), conditions.BUILD))
    kept = {name: found[name] for name in conditions.MATTERS[DISK] if name in found}
    if conditions.BUILD in kept:
        kept[conditions.BUILD] = _object(kept[conditions.BUILD], ("pin", "patches"), where + ": build")
    return kept


def _check_closed_under(found, entry: dict, where: str) -> list:
    """`found` as the conditions under which the levers of the entry were closed, copies in the order of their keys; CookbookError for what is not a list of them, and for a lever that the entry did not close or that is there twice."""
    if not isinstance(found, list) or not all(isinstance(group, dict) and isinstance(group.get("levers"), list) and group["levers"] for group in found):
        raise CookbookError("%s: closed_under must be a list of {levers: [name], and the conditions that they were closed under}" % where)
    levers = [name for group in found for name in group["levers"]]
    if len(set(levers)) != len(levers) or not set(levers) <= set(closed(entry)):
        raise CookbookError("%s: closed_under names each lever that the entry closed once, and no other" % where)
    return [{"levers": list(group["levers"]), **_check_conditions({name: each for name, each in group.items() if name != "levers"}, where + ": closed_under")} for group in found]


def _check_singles(found, where: str) -> list:
    """`found` as the single runs of an entry, copies with their keys in the order of `SINGLE_KEYS`; CookbookError for what is not a list of them."""
    if not isinstance(found, list):
        raise CookbookError("%s: singles must be a list" % where)
    checked = []
    for item in found:
        item = _object(item, SINGLE_KEYS, where + ": singles")
        if not all(isinstance(item[name], str) and item[name] for name in ("what", "key", "unit", "source")) or not isinstance(item["figures"], dict) or set(item["figures"]) != {"without", "with"} or not all(
                _is_number(figure) and figure > 0 for figure in item["figures"].values()):
            raise CookbookError("%s: a single run has its words, the key of the cure that it tried, the figures {without, with} and their unit, and where they are" % where)
        moment_of(item["at"] if isinstance(item["at"], str) else "", where + ": the time of " + item["source"])
        checked.append({**item, "figures": {side: item["figures"][side] for side in ("without", "with")}, "under": _check_conditions(item["under"], "%s: the conditions of %s" % (where, item["source"]))})
    return checked


def _check_entry(found, where: str) -> dict:
    """`found` as an entry of a recipe, a copy with its keys in the order of `ENTRY_KEYS`; CookbookError for what is not one (`where` says which)."""
    entry = _object(found, ENTRY_KEYS, where)
    for key in ("campaign", "measured", "model", "format", "card"):
        if not isinstance(entry[key], str) or not entry[key]:
            raise CookbookError("%s: %s must be text" % (where, key))
    moment_of(entry["measured"], where + ": measured")
    entry["traits"] = _check_traits(entry["traits"], where)
    for key in ("weights_bytes", "context"):
        if not _is_int(entry[key]) or entry[key] <= 0:
            raise CookbookError("%s: %s must be a positive integer" % (where, key))
    if entry["build"] is not None:
        entry["build"] = _object(entry["build"], BUILD_KEYS, where + ": build")
        if not all(isinstance(text, str) and text for text in entry["build"].values()):
            raise CookbookError("%s: build must hold text" % where)
    if entry["base"] is not None:
        base = entry["base"] = _object(entry["base"], BASE_KEYS, where + ": base")
        if (not isinstance(base["env"], dict) or not all(isinstance(name, str) and (value is None or isinstance(value, str)) for name, value in base["env"].items())
                or not isinstance(base["flags"], list) or not all(isinstance(flag, str) for flag in base["flags"])
                or any(base[name] is not None and not isinstance(base[name], (str, int, float)) for name in ("drafter", "spec", "kv_type"))
                or not (base["ram_share"] is None or (_is_number(base["ram_share"]) and 0 <= base["ram_share"] <= 1))):
            raise CookbookError("%s: base must be {drafter, spec, kv_type, env: {name: text}, flags: [text], ram_share: a share of 0 to 1 or null}" % where)
        base["env"], base["flags"] = dict(base["env"]), list(base["flags"])
    gaps = entry["base_gap_pct"]
    if not isinstance(gaps, dict) or not all(isinstance(name, str) and (gap is None or _is_number(gap)) for name, gap in gaps.items()):
        raise CookbookError("%s: base_gap_pct must be {workload: percent or null}" % where)
    entry["base_gap_pct"] = dict(gaps)
    for key, keys in (("values", VALUE_KEYS), ("patches", PATCH_KEYS)):
        if not isinstance(entry[key], list):
            raise CookbookError("%s: %s must be a list" % (where, key))
        checked = []
        for item in entry[key]:
            item = _object(item, keys, "%s: %s" % (where, key))
            if not isinstance(item["name"], str) or not item["name"] or item["outcome"] not in OUTCOMES:
                raise CookbookError("%s: a %s has a name and an outcome of %s" % (where, key[:-1], ", ".join(OUTCOMES)))
            item["verdicts"] = _words(item["verdicts"], "%s: the verdicts of %s" % (where, item["name"]))
            if key == "values":
                if not isinstance(item["knob"], str) or not item["knob"]:
                    raise CookbookError("%s: the value %s has no knob" % (where, item["name"]))
                if not isinstance(item["change"], dict) or not item["change"]:
                    raise CookbookError("%s: the change of the value %s must be the object the catalog has for it" % (where, item["name"]))
                item["change"] = json.loads(json.dumps(item["change"]))
                changes = item["change_pct"]
                if not isinstance(changes, dict) or not all(isinstance(name, str) and (change is None or _is_number(change)) for name, change in changes.items()):
                    raise CookbookError("%s: the change of %s must be a number or null for each workload" % (where, item["name"]))
                item["change_pct"] = dict(changes)
            elif not isinstance(item["series"], str) or not item["series"]:
                raise CookbookError("%s: the patch %s has no series" % (where, item["name"]))
            checked.append(item)
        entry[key] = checked
    entry["cures"] = _check_cures(entry["cures"], where)
    entry["tried"] = _check_tried(entry["tried"], where)
    entry["closed_under"] = _check_closed_under(entry["closed_under"], entry, where)
    entry["singles"] = _check_singles(entry["singles"], where)
    times = {}
    for key, listed in (("values_measured", entry["values"]), ("patches_measured", entry["patches"]), ("cures_measured", entry["cures"])):
        if (entry[key] is None) != (not listed):
            raise CookbookError("%s: %s is the time of the newest arm of the %s, and is null exactly when there are none" % (where, key, key.split("_")[0]))
        if entry[key] is not None:
            times[key] = moment_of(entry[key], where + ": " + key)
    if not times or moment_of(entry["measured"], where + ": measured") != max(times.values()):
        raise CookbookError("%s: measured is the latest of values_measured, patches_measured and cures_measured, and an entry has a value, a patch or a cure" % where)
    baseline = entry["baseline"]
    if not isinstance(baseline, dict) or not all(isinstance(engine, str) and isinstance(medians, dict) and all(isinstance(workload, str) and _is_number(median)
                                                                                                               for workload, median in medians.items())
                                                  for engine, medians in baseline.items()):
        raise CookbookError("%s: baseline must be {engine: {workload: median}}" % where)
    entry["baseline"] = {engine: dict(medians) for engine, medians in baseline.items()}
    if entry["adopted"] is not None:
        entry["adopted"] = _object(entry["adopted"], ("engine", "options", "config_patch"), where + ": adopted")
        if (not isinstance(entry["adopted"]["engine"], str) or not isinstance(entry["adopted"]["options"], dict)
                or not (entry["adopted"]["config_patch"] is None or isinstance(entry["adopted"]["config_patch"], dict))):
            raise CookbookError("%s: adopted must be {engine, options, config_patch}, the patch an object or null" % where)
    minutes = entry["phase_minutes"]
    if not isinstance(minutes, dict) or not all(isinstance(phase, str) and _is_number(minute) for phase, minute in minutes.items()):
        raise CookbookError("%s: phase_minutes must be {phase: minutes}" % where)
    entry["phase_minutes"] = dict(minutes)
    return entry


def _load(path: str, key: dict) -> tuple:
    """(the text of the recipe at `path`, its entries in the order of their measurements, oldest first, entries of one moment as they stand), or (None, []) when it is not there.
    CookbookError for a file that is not a recipe, one that is not UTF-8 text too."""
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except FileNotFoundError:
        return None, []
    except OSError as error:
        raise CookbookError("cannot read %s: %s" % (path, error.strerror or error)) from None
    except UnicodeDecodeError as error:
        raise CookbookError("%s is not a recipe: it is not UTF-8 text (%s)" % (path, error)) from None
    try:
        document = json.loads(text)
    except ValueError as error:
        raise CookbookError("%s is not a recipe: not valid JSON (%s)" % (path, error)) from None
    if not isinstance(document, dict) or set(document) != {"schema", "key", "entries"}:
        raise CookbookError("%s is not a recipe: it is not {schema, key, entries}" % path)
    if document["schema"] != SCHEMA:
        raise CookbookError("%s has schema %r, expected %d" % (path, document["schema"], SCHEMA))
    try:
        found = _check_key(document["key"])
    except CookbookError as error:
        raise CookbookError("%s: %s" % (path, error)) from None
    if found != key:
        raise CookbookError("%s holds the recipe of %s, not of %s" % (path, stem_of(found), stem_of(key)))
    if not isinstance(document["entries"], list):
        raise CookbookError("%s is not a recipe: entries is not a list" % path)
    entries = [_check_entry(item, "%s, entry %d" % (path, number)) for number, item in enumerate(document["entries"], 1)]
    names = [item["campaign"] for item in entries]
    if len(set(names)) != len(names):
        raise CookbookError("%s has two entries of one campaign" % path)
    return text, sorted(entries, key=lambda found: moment_of(found["measured"]))


def read(key: dict, repo: str) -> list:
    """The entries of the recipe of `key` in the repository `repo`, in the order of their measurements (`measured`), oldest first; [] when it has none. RecipeError for a file that is
    not a recipe, one that is not UTF-8 text too."""
    key = _check_key(key)
    path = os.path.join(repo, path_of(key))
    try:
        return _load(path, key)[1]
    except CookbookError as error:
        raise RecipeError(str(error)) from None


def entry_in(repo: str, key: dict, campaign: str) -> dict | None:
    """The entry of the campaign (its slug) in the recipe of `key` in the repository `repo`, None without one. RecipeError for a recipe that cannot be read."""
    return next((entry for entry in read(key, repo) if entry["campaign"] == campaign), None)


def put(key: dict, entry: dict, repo: str) -> tuple:
    """Write `entry` into the recipe of `key`, in place of the same campaign's (`entry_of` took from that one what cannot be known any more). Returns (the file's path relative to `repo`, which is `path_of(key)`, its text
    before, None when it was not there).

    The entries stay in the order of their measurements (`measured`), oldest first: the entry that a campaign had is dropped, the new one is put with the others and one of the
    same moment goes after them. The file is written whole or not at all (`fsio.write_json`), indented, its
    keys in a fixed order, a newline at its end. A `put` that raises writes nothing: the key and the entry are checked, and the file that is there read, before anything is
    touched, and a write that fails leaves the old file as it was and removes the directories this call made. CookbookError for all of it."""
    key = _check_key(key)
    entry = _check_entry(entry, "the entry of %s" % (entry.get("campaign") if isinstance(entry, dict) else entry))
    relative = path_of(key)
    path = os.path.join(repo, relative)
    before, entries = _load(path, key)
    entries = sorted([found for found in entries if found["campaign"] != entry["campaign"]] + [entry], key=lambda found: moment_of(found["measured"]))
    directory, made = os.path.dirname(path), []
    while not os.path.isdir(directory):  # the directories this call has to make, the deepest first
        made.append(directory)
        directory = os.path.dirname(directory)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fsio.write_json(path, {"schema": SCHEMA, "key": key, "entries": entries})
    except (OSError, TypeError, ValueError) as error:  # TypeError and ValueError: an adoption whose options JSON cannot hold
        for folder in made:
            try:
                os.rmdir(folder)
            except OSError:
                pass
        raise CookbookError("cannot write %s: %s" % (path, getattr(error, "strerror", None) or error)) from None
    return relative, before


# ------------------------------------------------------------------ what a campaign measured

def _read_json(path: str, what: str):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise CookbookError("%s is missing: %s" % (path, what)) from None
    except OSError as error:
        raise CookbookError("cannot read %s: %s" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise CookbookError("%s is not valid JSON: %s" % (path, error)) from None


def outcome_of(verdicts: dict) -> str | None:
    """`faster` (a workload faster, none slower), `slower`, `mixed` (both) or `none` (no difference on every workload) for the verdict words of a value or a patch; None for
    verdicts that decide nothing: no workload, or a word that is not one of `WORDS`."""
    words = list(verdicts.values())
    if not words or any(word not in WORDS for word in words):
        return None
    faster, slower = stats.FASTER in words, stats.SLOWER in words
    return MIXED if faster and slower else FASTER if faster else SLOWER if slower else NONE


def decided(verdicts: dict, name: str, say=None) -> dict:
    """The verdicts of a value or a patch `name` without its read cells (`<workload>.read`, `stats.READ_SUFFIX`: the prompt reading of a workload) that were not evaluated. Such a cell is
    the usual one on a ROCm engine, where the driver pauses the one cold read an arm has (50 of 59 real arms), and it says nothing of the value: it must not leave out what the other
    workloads decided. A decode cell that was not evaluated stays, and `outcome_of` leaves the value out for it. `say` is called with one sentence for each cell that was left out."""
    found = {}
    for workload, word in verdicts.items():
        if workload.endswith(stats.READ_SUFFIX) and isinstance(word, str) and word.startswith("not evaluated"):
            if say is not None:
                say("%s: the prompt reading %s was not evaluated, and the recipe keeps no verdict of it" % (name, workload))
        else:
            found[workload] = word
    return found


def beyond_plain(base) -> list:
    """What makes `base` more than the plain base arm that a recipe's values are judged against, one phrase for each; [] for a plain base. `base` is the base arm as an `ArmSpec`
    or as the object of its fields (the `base` of `screen/SCREEN.json`): plain is `options` that hold `max_context` alone and no `extra_argv`, `env`, `config_patch`, `variant`,
    `draft_route` and no sampling. The one test of the cookbook and of `screen`, which leaves nothing out of a screen whose base is not plain and learns nothing from one."""
    def get(name: str):
        return base.get(name) if isinstance(base, dict) else getattr(base, name, None)

    options = sorted(name for name in (get("options") or {}) if name != "max_context")
    found = ["options " + ", ".join(options)] if options else []
    found += [phrase for phrase, name in (("extra_argv", "extra_argv"), ("env", "env"), ("a config_patch", "config_patch"), ("a variant", "variant"), ("a draft_route", "draft_route"))
              if get(name)]
    return found + (["sampling"] if get("sampled") else [])


# The flags of an engine's command line that name the model, the port or host it listens on, the alias, the context, the device, or the number of layers and experts that the
# card does not hold (`-m`, `-c`, `--device`, `--n-cpu-moe` are the campaign's, not the base arm's: the entry's `context` and the key's `memory` say them), and the run file of a
# Strata server, which is named for the model. The variables that choose the device.
_UNLIKE_FLAGS = frozenset((
    "-m", "--model", "-md", "--model-draft", "--mmproj", "--alias", "--host", "--port", "--config", "-c", "--ctx-size",
    "--device", "-dev", "--main-gpu", "-mg", "--tensor-split", "-ts", "--split-mode", "-sm",
    "-ngl", "--n-gpu-layers", "--gpu-layers", "--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe",
    # the files of the model that a Strata engine is given (the pack, the trunk, the per-layer embeddings, the expert profile, the MTP layer and its vocabulary) and its context
    "--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--mtp", "--mtp-draft-vocab", "--tokenizer", "--max-context", "--max-ctx", "--ctx"))
_UNLIKE_ENV = frozenset((
    "DRI_PRIME", "GGML_VK_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "MESA_VK_DEVICE_SELECT",
    "VK_LOADER_DRIVERS_SELECT"))


def _flag_facts(words: list, program: bool = True) -> list:
    """The flags of a command line, each with its values as one word `-fa on`, the ones in `_UNLIKE_FLAGS` and (with `program`, which is `argv`) the program and the script it
    runs left out, sorted. A word is a flag when it begins with `-` and is not a number; the words after it up to the next flag are its values, and `--flag=value` is
    `--flag value`. `words` without `program` are the arguments the engine itself is given (the `args` of a Strata run config)."""
    words = list(words[1:] if program else words)
    found, at = [], 0
    while at < len(words):
        name, equals, value = words[at].partition("=")
        if not is_flag(name):
            at += 1  # the script a Strata server runs, before its first flag
            continue
        values, at = ([value] if equals else []), at + 1
        while not equals and at < len(words) and not is_flag(words[at]):
            values.append(words[at])
            at += 1
        if name not in _UNLIKE_FLAGS:
            found.append(" ".join([name] + [os.path.basename(word) if word.startswith("/") else word for word in values]))
    return sorted(found)


def ram_share_of(row: dict, layers) -> float | None:
    """The share of the model's layers whose weights the host holds, from the row of the base arm and the number of layers of the model, rounded to three decimals: the layers whose
    experts are in RAM (`cpu_moe_layers`, for a model with experts) and the layers that the card does not hold (`layers - gpu_layers`, which the matrix sets for a model with none to
    move), the larger of the two; 0.0 for a row that has neither (`screen` drops the options that are null). None when the model's layers are not known. A value of a knob that
    depends on it is heard only from an entry whose share is within `MAX_RAM_SHARE_GAP` of this one's."""
    if not isinstance(layers, int) or isinstance(layers, bool) or layers <= 0:
        return None
    held = row.get("cpu_moe_layers") or 0
    if isinstance(row.get("gpu_layers"), int) and not isinstance(row.get("gpu_layers"), bool):
        held = max(held, layers - row["gpu_layers"])
    return round(min(1.0, max(0, held) / layers), 3)


def base_facts(row: dict, argv: list, env_set: dict, configs: list = (), layers=None) -> dict:
    """What a base arm was judged on, for a recipe to compare with the base of another campaign: the drafter, the draft size and the K/V type of the row it started with (the matrix's
    row for the model, with `kv_type`, as `screen` judges its knobs on it), the flags of its command line (`argv`, `_flag_facts`), the environment it set (`env_set`: a path is its
    file name, the variables that choose the device are left out), and for an engine whose own arguments and variables are in a run config that its server is given (`--config`:
    both Strata engines) the `args` and the `env` of those `configs` too, which are the engine's flags (`--adapt-swaps`, `--expert-cache`, what an arm's `extra_args` add) and
    variables (`STRATA_ROUTE_WIN`): the command line of the server alone would say that two bases are alike when their engines are not. What names the model, the context or the log
    is left out. `ram_share` is the share of the model's layers whose experts the host holds (`ram_share_of`, `layers` those of the model); an engine that is given a run config (both Strata engines) places
    its experts by its own rules, and has none. The same function is applied to the
    `arm.json` and the run config of `base1` once the screen has run and to the launch of the base arm before it runs (`arms.plan_launch`), so that two screens that started alike
    have equal facts."""
    environment = dict(env_set)
    flags = _flag_facts(argv)
    for config in configs:
        if isinstance(config.get("env"), dict):
            environment.update(config["env"])
        if isinstance(config.get("args"), list):
            flags += _flag_facts(config["args"], program=False)
    return {"drafter": row.get("drafter"), "spec": row.get("spec"), "kv_type": row.get("kv_type"),
            "env": {name: (os.path.basename(value) if isinstance(value, str) and value.startswith("/") else value) for name, value in sorted(environment.items()) if name not in _UNLIKE_ENV},
            "flags": sorted(flags), "ram_share": None if configs else ram_share_of(row, layers)}


def _catalog(engine: str) -> dict:
    """`{(knob id, value name): change}` of the knob catalog of `engine`, the arms that only a knob's ladder makes included (`knobs.every_value`: `promote16`, which `screen --again` makes
    and no value of the catalog's files has). CookbookError for an engine with no catalog."""
    try:
        return {(found["id"], value["name"]): value["change"] for found in knobs.load(engine) for value in knobs.every_value(found)}
    except knobs.KnobError as error:
        raise CookbookError(str(error)) from None


def catalog_at_fill(engine: str) -> set:
    """The names of the values of the knob catalog of `engine` whose knob acts at a filled context (`acts_at_fill`: K/V type, micro-batch, prefill chunk): a recipe leaves such a
    value out only on a verdict at `w4` or `cc`. CookbookError for an engine with no catalog."""
    try:
        return {value["name"] for found in knobs.load(engine) if found.get("acts_at_fill") for value in knobs.every_value(found)}
    except knobs.KnobError as error:
        raise CookbookError(str(error)) from None


def catalog_by_ram(engine: str) -> set:
    """The names of the values of the knob catalog of `engine` whose knob depends on how much of the experts the host holds (`depends_on_ram`: the threads, the lazy loading, the
    experts on the CPU and their read-ahead and cache): a recipe speaks for them only for a campaign whose `ram_share` is close. CookbookError for an engine with no catalog."""
    try:
        return {value["name"] for found in knobs.load(engine) if found.get("depends_on_ram") for value in knobs.every_value(found)}
    except knobs.KnobError as error:
        raise CookbookError(str(error)) from None


def catalog_changes(engine: str) -> dict:
    """`{value name: change}` of the knob catalog of `engine` (`overgear.knobs`): what each value does to the base arm, as the catalog writes it (`options`, `extra_argv`, `env`,
    `config_patch`). A recipe keeps the change of each value it judged; a campaign that asks takes the change a value of that name has now, and a value whose change differs from the
    recipe's is another value, whatever its name. CookbookError for an engine with no catalog."""
    return {name: change for (_, name), change in _catalog(engine).items()}


def _facts(intake: dict) -> dict:
    """What the entry keeps of the campaign's intake: the model's name, the bytes of its weights, the GGUF type with the most bytes, the context and the card."""
    try:
        formats = intake["model"]["quant"]["formats"]
        facts = {"model": intake["model"]["name"], "weights_bytes": intake["sizes"]["weights_bytes"],
                 "format": max(formats.items(), key=lambda item: (item[1], item[0]))[0], "context": intake["context"], "card": intake["hardware_key"]}
    except (KeyError, TypeError, AttributeError, ValueError):
        raise CookbookError("the intake does not hold the model's name, quantization formats, weights and context and the card's key") from None
    return facts


def traits_of(campaign: Campaign, data_dir: str) -> dict | None:
    """What kind of model the campaign is of, `{"moe", "drafter", "swa"}`: whether it has experts (`intake.json`), what the launcher drafts with when nothing asks for a drafter (one of `DRAFTERS`, from
    `drafters/DRAFTERS.json`; without that report the MTP head that `intake.json` says it has) and whether some of its layers see a sliding window alone (its header, as the launcher's registry in `data_dir` has it).
    None when that is not known: the registry has no entry of the model's file or cannot read it (a model that was deleted), or the model has no head and the campaign no report of the drafters (the phase was
    skipped: nobody looked for one). CookbookError for a file that cannot be read."""
    try:
        registered = phases._registered(firemine_registry.Registry(data_dir), campaign.state["invariants"]["model"])
    except phases.PhaseError:
        return None
    except (OSError, ValueError) as error:
        raise CookbookError("cannot read the launcher's registry: %s" % error) from None
    if registered is None:
        return None
    intake = _read_json(os.path.join(campaign.dir, "intake.json"), "the model is read from it")
    try:
        moe, head = intake["model"]["moe"], intake["model"]["mtp"]
    except (KeyError, TypeError):
        raise CookbookError("the intake does not say whether the model has experts and an MTP head") from None
    path, file = os.path.join(campaign.dir, DRAFTERS_FILE), None
    if os.path.isfile(path):
        report = _read_json(path, "the report of the drafters phase")
        try:
            head, file = report["mtp"]["head"], report["dflash2"]["drafter"]
        except (KeyError, TypeError):
            raise CookbookError("%s cannot be read as the report of the drafters phase: it does not say whether the model has an MTP head and a drafter file" % path) from None
    elif not head:
        return None
    layers = (registered["descriptor"].get("params") or {}).get("swa_layers")
    return {"moe": moe, "drafter": "mtp" if head else file.get("kind", dflash2.DFLASH2) if file else "none", "swa": 1 in (layers or [])}


def _screen(campaign: Campaign) -> dict | None:
    """The campaign's SCREEN.json, None when it has none."""
    path = os.path.join(campaign.dir, SCREEN_FILE)
    if not os.path.isfile(path):
        return None
    found = _read_json(path, "the screen report")
    if not isinstance(found, dict) or not isinstance(found.get("base"), dict) or not isinstance(found["base"].get("engine"), str) or not isinstance(found.get("arms"), list):
        raise CookbookError("%s cannot be read as a screen report: it has no base engine and arms" % path)
    return found


def _screen_series(screen: dict) -> list:
    """The series that the screen report was made of, whose arms are its values: `screen` and those that `screen --again` added. A report of before `--again` was there names none: it had the first alone."""
    return list(screen.get("series") or [SCREEN_SID])


def _change(medians) -> float | None:
    """The change of a workload in percent, from the medians `{"old", "new"}` of its two sides; None without them."""
    if not isinstance(medians, dict):
        return None
    old, new = medians.get("old"), medians.get("new")
    if not _is_number(old) or not _is_number(new) or old == 0:
        return None
    return round((new - old) / old * 100, 2) + 0.0  # + 0.0: a change that rounds to zero is 0.0, never -0.0


def _screen_arms(campaign: Campaign, screen: dict) -> dict:
    """`{a value of the screen: (the base arm that it was judged against, its own arm, the words about them)}`: the arms as the series of the screen ran them (fields of SERIES.json), and the words of `_off_card` when one of
    them was off a card with room for it, else None."""
    found = {}
    for sid in _screen_series(screen):
        try:
            planned = series.load(campaign, sid)
            by_name = {arm["name"]: arm for arm in planned["arms"]}
            for compare in planned["compare"]:
                away = _off_card(os.path.join(campaign.dir, "series", sid), (*compare["old"], *compare["new"]))
                found.update({name: (by_name[compare["old"][0]], by_name[name], away) for name in compare["new"]})
        except (OSError, ValueError, KeyError):
            continue  # a screen whose series is gone: `_gaps` says so
    return found


def _change_of_arm(listed: dict | None, base: dict, arm: dict, row: dict) -> dict:
    """The change that the arm `arm` of a screen made to its plain base arm `base` (fields of SERIES.json), as the catalog writes a change: `listed`, what the catalog has under the arm's name now (None for nothing), when that
    laid over the base (`knobs.laid`; `row` is the row that the screen was made on) is what the arm ran. Else what the arm ran, spelled out: a knob is edited, or taken away, under the same name, and the verdict of a value
    that ran must not speak for one that nobody measured. {} for an arm that ran what the base ran."""
    def ran(fields: dict) -> dict:
        return {name: fields[name] for name in ("options", "extra_argv", "env", "config_patch") if fields.get(name)}

    try:
        laid = None if listed is None else knobs.laid(arms.ArmSpec(**{"extra_argv": [], "env": {}, **base}), listed, row, "a value of the screen")
    except (knobs.KnobError, arms.ArmError):
        laid = None
    if laid is not None and ran(dataclasses.asdict(laid)) == ran(arm):
        return listed
    change = {**ran(arm), "options": {name: value for name, value in (arm.get("options") or {}).items() if name != "max_context"}}
    return {name: value for name, value in change.items() if value}


def _values(campaign: Campaign, screen: dict, engine: str, note) -> list:
    """The values of a screen report: each arm whose verdicts all are decided (a read cell that was not evaluated is left out of them, `decided`), with the change that it made to the base arm (`_change_of_arm`). An arm whose
    change no series of the screen says is left out, and `note` says so. So is an arm that was off a card with room for it (`_screen_arms`)."""
    path, ran = os.path.join(campaign.dir, SCREEN_FILE), _screen_arms(campaign, screen)
    values, catalog, row = [], _catalog(engine), None
    for arm in screen["arms"]:
        try:
            base, own, away = ran.get(arm["name"], (None, None, None))
            if away:
                note("%s is left out: %s" % (arm["name"], away))
                continue
            verdicts = decided(dict(arm["verdicts"]), arm["name"], note)
            outcome = outcome_of(verdicts)
            if outcome is None:
                continue
            row = _screen_row(campaign) if row is None else row
            change = {} if own is None else _change_of_arm(catalog.get((arm["knob"], arm["name"])), base, own, row)
            if not change:
                note("%s (knob %s) is left out: no series of the screen says what it changed" % (arm["name"], arm["knob"]))
                continue
            values.append({"name": arm["name"], "knob": arm["knob"], "change": change, "verdicts": verdicts,
                           "change_pct": {workload: _change(arm["medians"].get(workload)) for workload in verdicts}, "outcome": outcome})
        except CookbookError:
            raise
        except (KeyError, TypeError, AttributeError, ValueError):
            raise CookbookError("%s cannot be read as a screen report: an arm of it has no name, knob, verdicts and medians" % path) from None
    return values


def _screen_row(campaign: Campaign) -> dict:
    """The row that the screen was made on: `row` of `screen/CANDIDATES.json`, which `screen` writes with the plan."""
    path = os.path.join(campaign.dir, CANDIDATES_FILE)
    candidates = _read_json(path, "the row and the base the screen was made on")
    row = candidates.get("row") if isinstance(candidates, dict) else None
    if not isinstance(row, dict):
        raise CookbookError("%s cannot be read: it has no row" % path)
    return row


def _build_of_arms(engine: str, ran: list, known: dict | None) -> dict | None:
    """The build of `engine` that the arms `ran` (their `arm.json`) were measured on, None when it is not known. An arm that ran no engine variant recorded the stamp of the launcher's build as it was then
    (`build_stamp`), which a build made since does not change: when all of them did and they agree, that is the build. Two stamps are two builds, and an entry has one: it is not known then. Arms that all ran a
    variant, and arms of before the record had the stamp, do not say: the build that stands now is theirs when its content began before the first of them started (`_stamp_of`), else it is `known`: the build that the
    campaign's earlier entry has for the same series, None when it has none."""
    own = [arm for arm in ran if not arm.get("variant")]
    said = [{"pin": arm["build_stamp"].get("pin"), "patches": arm["build_stamp"].get("patches")} for arm in own if isinstance(arm.get("build_stamp"), dict)]
    if any(stamp != said[0] for stamp in said):
        return None
    if said and len(said) == len(own):
        return {"family": scout.engine_family(engine), **said[0]}
    now, times = _stamp_of(engine), [_started(arm) for arm in ran]
    if now is None or not times or None in times or min(times).timestamp() < now[1] or said and said[0] != now[0]:  # an arm with no time may be older than the stamp
        return known
    return {"family": scout.engine_family(engine), **now[0]}


def _run_configs(campaign: Campaign) -> list:
    """The run configs that the engine of `base1` was given (`series/screen/arms/base1/state/run/*.json`: the file the supervisor writes for a Strata engine, and `--config` of
    its server names): JSON objects, by file name; [] when the arm has none."""
    directory = os.path.join(campaign.dir, "series", SCREEN_SID, "arms", FIRST_BASE, "state", "run")
    found = []
    for name in sorted(os.listdir(directory)) if os.path.isdir(directory) else []:
        if name.endswith(".json"):
            config = _read_json(os.path.join(directory, name), "the run config of the engine of %s" % FIRST_BASE)
            if isinstance(config, dict):
                found.append(config)
    return found


def _base_of(campaign: Campaign, engine: str, layers) -> dict:
    """The facts (`cookbook.base_facts`) of the base arm the screen was made on: the row of `screen/CANDIDATES.json`, which `screen` writes with the plan, the command line and the
    environment that `base1` launched (its `arm.json`) and, for an engine given a run config (both Strata engines), that config. CookbookError when the arm has no run config and its
    engine needs one: what the engine ran with is then not known."""
    row = _screen_row(campaign)
    arm = _arm_json(os.path.join(campaign.dir, "series", SCREEN_SID), FIRST_BASE)
    if not isinstance(arm.get("argv"), list) or not isinstance(arm.get("env_set"), dict):
        raise CookbookError("arm %s of the screen of %s has no argv and env_set in its arm.json: what the base launched is not known" % (FIRST_BASE, campaign.state["slug"]))
    configs = _run_configs(campaign)
    if not configs and not trees.is_llama(scout.engine_family(engine)):
        raise CookbookError("arm %s of the screen of %s has no run config in state/run: the arguments and variables of its %s engine are not known" % (FIRST_BASE, campaign.state["slug"], engine))
    return base_facts(row, arm["argv"], arm["env_set"], configs, layers)


def _gaps(campaign: Campaign, sids: list, workloads: list) -> dict:
    """{workload: the gap between the two base arms of the screen, in percent of their mean} for each of `workloads`, from the RESULT.json of each series of the screen, `sids`: every one has base arms of its own, and
    the entry has one gap for all its values, so it is the largest of them (the `old_gap` and the arms of any compare cell of the workload); None for a workload that has none. The gap is what the verdict
    compares a gain with: a screen whose base arms parted by more than the minimum effect could not have seen a gain of that size."""
    gaps = {workload: None for workload in workloads}
    for sid in sids:
        result = _read_json(os.path.join(campaign.dir, "series", sid, "RESULT.json"), "the result of the series %s of the screen, which says how far apart its base arms were" % sid)
        try:
            for cells in result["compare"]:
                for workload, cell in cells.items():
                    old = cell.get("old") if isinstance(cell, dict) else None
                    if workload not in gaps or not isinstance(old, dict) or not _is_number(cell.get("old_gap")):
                        continue  # a cell that was not evaluated (a base arm failed or was disturbed) has no gap
                    medians = [figures.get("median") if isinstance(figures, dict) else None for figures in old.values()]
                    if medians and all(_is_number(median) for median in medians) and statistics.fmean(medians) > 0:
                        gap = round(cell["old_gap"] / statistics.fmean(medians) * 100, 2) + 0.0
                        gaps[workload] = gap if gaps[workload] is None else max(gaps[workload], gap)
        except (KeyError, TypeError, AttributeError):
            raise CookbookError("the result of the series %s of the screen of %s cannot be read: its compare cells are not those of a series" % (sid, campaign.state["slug"])) from None
    return gaps


def _arm_json(directory: str, name: str) -> dict:
    """The `arm.json` of the arm `name` of the series in `directory`; {} for an arm that left none."""
    return _arm_record(os.path.join(directory, "arms", name))


def _arm_record(directory: str) -> dict:
    """The `arm.json` in the directory of an arm or of an exploration; {} when it left none."""
    try:
        found = fsio.read_json(os.path.join(directory, "arm.json"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _off_card(directory: str, names) -> str | None:
    """The words that say which of the arms `names` of the series in `directory` were off a card with room for them (`seriesresult.off_card_arms`), None when none was. A series that overgear judges now gives such an arm no
    word; an older one did, and a written result stays as it is: what it says of these arms teaches nothing."""
    away = seriesresult.off_card_arms({name: _arm_json(directory, name) for name in names})
    return "; ".join("arm %s was %s" % item for item in away.items()) or None


def _started(arm: dict) -> datetime | None:
    """When an arm started, from its `arm.json`, as a moment with an offset (the machine's when the time has none); None for an arm that has no time."""
    try:
        moment = datetime.fromisoformat(arm["started"])
    except (KeyError, TypeError, ValueError):
        return None
    return moment if moment.tzinfo is not None else moment.astimezone()


def _is_code_variant(variant) -> bool:
    """Whether `variant` is the build of a code job (`c<N>`, `code.job_of_variant`): a job whose record is gone still is, its id says so."""
    if not isinstance(variant, str):
        return False
    try:
        return code.job_of_variant(variant) is not None
    except code.CodeError:
        return True


def _unproved(variant: str) -> bool:
    """Whether the code job of `variant` failed a check, or owes one (`code.proved`). Nothing says so of a job whose record is gone."""
    try:
        return not code.proved(code.load(variant))
    except code.CodeError:
        return False


def _patch_series(campaign: Campaign, note=None) -> list:
    """The patch series of the dossier that finished: [(the patch's record, its engine, the names of its arms)], in the order of the series' names. A series is one when a compare
    entry of it judges new arms that ran the variant of a code job (their `arm.json` says so) against arms that ran another build. A series of a phase, one that has not finished, one
    of a switch (no variant, or the same on both sides), of a pin, a bump or a hand-made variant, and one with an undecided verdict are left out. So is a gain of a build that is not proved
    (`_unproved`): the series of a scouted commit runs before its operator test, and a kernel that computes something else can be faster."""
    root = os.path.join(campaign.dir, "series")
    found = []
    for sid in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        directory = os.path.join(root, sid)
        if sid in PHASE_SERIES or not os.path.isfile(os.path.join(directory, "RESULT.json")):
            continue
        try:
            planned = series.load(campaign, sid)
        except (OSError, ValueError):
            continue  # a directory of series/ that is no series (the probes)
        result = _read_json(os.path.join(directory, "RESULT.json"), "the result of series %s" % sid)
        try:
            by_name = {arm["name"]: arm for arm in planned["arms"]}
            for number, compare in enumerate(planned["compare"]):
                new = {_arm_json(directory, name).get("variant") for name in compare["new"]}
                old = {_arm_json(directory, name).get("variant") for name in compare["old"]}
                if len(new) != 1 or not _is_code_variant(next(iter(new))) or next(iter(new)) in old:
                    continue
                away = _off_card(directory, (*compare["old"], *compare["new"]))
                if away:
                    if note is not None:
                        note("series %s: %s: it teaches no patch" % (sid, away))
                    continue
                verdicts = decided({workload: cell["word"] for workload, cell in result["compare"][number].items()}, sid, note)
                outcome = outcome_of(verdicts)
                if outcome is not None and not (outcome in (FASTER, MIXED) and _unproved(next(iter(new)))):
                    found.append(({"name": sid, "series": sid, "verdicts": verdicts, "outcome": outcome}, by_name[compare["new"][0]]["engine"],
                                  list(compare["old"]) + list(compare["new"])))
        except (KeyError, TypeError, IndexError, AttributeError):
            raise CookbookError("series %s cannot be read as a finished comparison: its SERIES.json and RESULT.json do not match" % sid) from None
    return found


def _section_of(arm: dict) -> dict:
    """What an arm of a SERIES.json changes in its engine's section of the launcher's configuration (`config_patch`), {} for nothing."""
    node = arm.get("config_patch") or {}
    for part in arms.config_path(arm["engine"]):
        node = node.get(part) or {}
    return node


def _arm_groups(engine: str) -> list:
    """`[(names, key)]` of what the engine's findings table (`overgear/findings/<engine>.json`) gives together, the largest group first: the flags, the start options and the variables of an `arm` cure with its key
    (`arm --elastic --kv-init`, `arm drafter spec`), the flags of the `arm` that names the file a `make` cure writes with the key of the `make` (`make draft_vocab`), and the flags that a `simulate` cure names in `flags` with its own key. They are the keys that the loop
    of `improve` keeps its cures by (`cure_key`), so that a series made by hand teaches a cure under the key that the loop looks it up by. [] for an engine with no table."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "findings", engine + ".json")
    try:
        with open(path, encoding="utf-8") as handle:
            table = json.load(handle)
        groups = {}
        for rule in table["findings"]:
            made = {cure["file"]: cure for cure in rule["cures"] if cure["kind"] == "make"}
            for cure in rule["cures"]:
                if cure["kind"] == "arm":
                    words = cure.get("extra_args") or []  # a cure that is a start option or a knob has none
                    holder = next((each for name, each in made.items() if any(name in word for word in words)), None)
                    names = tuple([word for word in words if is_flag(word)] + list(cure.get("options") or {}) + list(cure.get("env") or {}))
                    if names:
                        groups[names] = cure_key(holder if holder is not None else cure)
                elif cure["kind"] == "simulate" and cure.get("flags"):
                    groups[tuple(cure["flags"])] = cure_key(cure)
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return sorted(groups.items(), key=lambda item: (-len(item[0]), item[0]))


def _word(word: str) -> str:
    """A word of an engine's command line as a recipe says it: a path (a file of this machine: the draft vocabulary) is its file name, so that no directory of the user's goes into the repository."""
    return os.path.basename(word) if os.path.isabs(word) else word


def _variant_patches(variant) -> dict | None:
    """`{file name: sha256}` of the patches that the tree of the variant `variant` was made with (its `VARIANT.json`: `tree.patches`) and of the commits that a hand put on it since (`_tree_commits`), None for a
    build of the launcher (no variant) and for one whose record is not there or does not say."""
    if not isinstance(variant, str):
        return None
    try:
        with open(os.path.join(variants.variant_dir(variant), "VARIANT.json"), encoding="utf-8") as handle:
            found = json.load(handle)
        return {**{item["name"]: item["sha256"] for item in found["tree"]["patches"]}, **_tree_commits(found["tree"])}
    except (OSError, ValueError, KeyError, TypeError, variants.VariantError, subprocess.SubprocessError):
        return None


def _tree_commits(tree: dict) -> dict:
    """`{file name: digest}` of the commits on the tree of a variant after the one of its patches (`base_commit`): a patch that was tried by hand is a commit there and in no list. The name is that of the file
    in `scripts/*-patches` that holds the same patch (its subject, as `git format-patch` cuts it), with that file's sha256 when the change is the same too; a patch that is not there is named by its subject
    alone, with git's patch id. A record without the field has none; a tree that is gone is a ValueError, because what was put on it is not known."""
    if not tree.get("base_commit"):
        return {}
    if not os.path.isdir(tree["dest"]):
        raise ValueError("the tree %s is gone" % tree["dest"])
    found = {}
    for line in _git("log", "--no-merges", "--format=%H %f", tree["base_commit"] + "..HEAD", where=tree["dest"]).decode().splitlines():
        commit, _, words = line.partition(" ")
        tail, change = words[:SUBJECT_CHARS] + ".patch", _patch_id(_git("show", commit, where=tree["dest"]))
        same = sorted(glob.glob(os.path.join(trees.REPO_ROOT, "scripts", "*-patches", "[0-9][0-9][0-9][0-9]-" + glob.escape(tail))))
        if same:
            with open(same[0], "rb") as handle:
                data = handle.read()
            found[os.path.basename(same[0])] = hashlib.sha256(data).hexdigest() if _patch_id(data) == change else change
        else:
            found[tail] = change
    return found


def _patch_id(patch: bytes) -> str:
    """git's stable id of a patch: the same for a commit and for the file made from it, whatever the line numbers and the message."""
    done = subprocess.run(["git", "patch-id", "--stable"], input=patch, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60, check=True)
    return done.stdout.decode().split(" ")[0]


def _git(*words, where: str | None = None) -> bytes:
    """What git answers in the repository, or in the checkout `where`; ValueError when it does not."""
    done = subprocess.run(["git", "-C", where or trees.REPO_ROOT, *words], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
    if done.returncode:
        raise ValueError("git %s failed" % words[0])
    return done.stdout


def _stamp_patches(stamp) -> dict | None:
    """`{file name: sha256}` of the patches of a build of the launcher, by the stamp that its arm recorded: the stamp has one digest over all of them (`firemine.build_stamp`), and the repository's history
    has the directory `scripts/*-patches` that gives it, newest first. {} for the digest of no patch at all, None without a stamp, and when no commit gives that digest (a build made from files that nobody committed)."""
    wanted = stamp.get("patches") if isinstance(stamp, dict) else None
    if not isinstance(wanted, str):
        return None
    if wanted == hashlib.sha256().hexdigest():
        return {}
    try:
        for commit in _git("log", "--format=%H", "-n", str(STAMP_COMMITS), "--", "scripts/*-patches/*.patch").decode().split():
            directories: dict = {}
            for line in _git("ls-tree", "-r", "-z", commit, "--", "scripts/").decode().split("\0"):
                head, _, name = line.partition("\t")
                if name.endswith(".patch") and os.path.dirname(name).endswith("-patches"):
                    directories.setdefault(os.path.dirname(name), []).append((os.path.basename(name), head.split()[2]))
            for listed in directories.values():
                digest, found = hashlib.sha256(), {}
                for name, blob in sorted(listed):
                    data = _blob(blob)
                    digest.update(name.encode("utf-8") + b"\0" + data + b"\0")
                    found[name] = hashlib.sha256(data).hexdigest()
                if digest.hexdigest() == wanted:
                    return found
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


@functools.lru_cache(maxsize=None)
def _blob(blob: str) -> bytes:
    return _git("cat-file", "blob", blob)


def _settings_of(arm: dict) -> dict:
    """`{"flags": {flag: its values}, "options": {...}, "env": {...}}` of an arm (fields of SERIES.json): what a cure can change of a start (`overgear.changes`). The words that go after the engine's own command line are
    one thing wherever the arm writes them, in its `extra_argv` or in the `extra_args` of its engine's section, and so are the variables of its `env` and of that section. The context is no setting: it is what was asked for."""
    section = _section_of(arm)
    return {"flags": dict(flag_pairs([*(section.get("extra_args") or []), *(arm.get("extra_argv") or [])])), "options": {name: value for name, value in (arm.get("options") or {}).items() if name != "max_context"},
            "env": {**(section.get("env") or {}), **(arm.get("env") or {})}}


def _other_differences(old: dict, new: dict) -> str:
    """What two arms differ in besides their variant and what a cure can change (`_settings_of`), in words: the verdict of a series covers it all, and a cure that left it out would take a gain for what only part of the change did. It
    is what the new arm does not set any more, another context, another value of the launcher's configuration, and another draft route or sampling. '' when they differ in nothing else."""
    found, was, now = [], _settings_of(old), _settings_of(new)
    contexts = [(arm.get("options") or {}).get("max_context") for arm in (old, new)]
    if contexts[0] != contexts[1]:
        found.append("options max_context %s" % contexts[1])
    gone = [name for kind in ("options", "env") for name in sorted(was[kind]) if name not in now[kind] and was[kind][name] is not None] + [flag for flag in was["flags"] if flag not in now["flags"]]

    def rest(arm: dict) -> dict:
        """The arm's `config_patch` without the arguments and the variables of its engine's section, and without what that leaves empty."""
        node = copy.deepcopy(arm.get("config_patch") or {})
        chain = [node]
        for part in arms.config_path(arm["engine"]):
            chain.append(chain[-1].get(part) or {})
        for key in ("extra_args", "env"):
            chain[-1].pop(key, None)
        for level, part in reversed(list(zip(chain, arms.config_path(arm["engine"])))):
            if not level.get(part) and part in level:
                del level[part]
        return node

    if rest(old) != rest(new):
        found.append("config_patch %s" % json.dumps(rest(new), sort_keys=True))
    if (old.get("draft_route"), old.get("sampled")) != (new.get("draft_route"), new.get("sampled")):
        found.append("the draft route or the sampling")
    return ", ".join(found + (["without %s" % " ".join(gone)] if gone else []))


def _for_others(change: dict) -> dict | None:
    """`change` (`overgear.changes`) as a recipe keeps it for another model: its options, the words that it adds to the engine's command line and its variables, each left out when it is empty. None for one that another
    model cannot be given: it sets something of `OF_THE_MODEL`, it turns the drafts off (`spec` 0: every model drafts), or it names a file by its absolute path (a file of this machine, made for this model; and no directory of the user's goes into the repository)."""
    kept = {key: copy.deepcopy(change[key]) for key in CHANGE_KEYS if change.get(key)}
    options, env = kept.get("options") or {}, kept.get("env") or {}
    named = {*options, *env, *(word for word in kept.get("extra_args") or [] if is_flag(word))}
    texts = [text for text in (*(kept.get("extra_args") or []), *options.values(), *env.values()) if isinstance(text, str)]
    if named & set(OF_THE_MODEL) or options.get("spec") == 0 or any(os.path.isabs(part) for text in texts for part in (text, text.partition("=")[2])):
        return None
    return kept or None


def _patches_said(items: list) -> list:
    """The patches that differed in one comparison, as parts of its change (`_arm_change`), from the cures or tried items that the campaign's earlier entry has of it: their keys, and those that they name in `with`."""
    words = {item["key"]: item["cure"].partition(" (")[0] for item in items}
    named = sorted({key for item in items for key in (item["key"], *item["with"]) if key.startswith("port ")})
    return [(key, words.get(key, "patch " + key.removeprefix("port ")), None, {}) for key in named]


def _arm_change(old: dict, new: dict, say, where: str, stamps=(None, None), earlier=lambda: []) -> tuple:
    """(the parts, what else differs) of the change from the arm `old` to the arm `new` (fields of a SERIES.json arm): a part is `(key, words, change, what it sets)`. A patch of the engine variant that only the new arm has, or that it
    lacks, or that has another digest, is a part (`port <file>`, `patch <file> added|removed|changed`); so is a setting of the new arm (`_settings_of`: a word of the engine's command line, a start option, a variable) that the old arm does not have, or
    has with another value, with the settings that one cure of the findings table gives together as one, under the key the loop of `improve` keeps that cure by (`arm --elastic --kv-init`, `arm drafter spec`, `make draft_vocab`, `simulate the rule that
    decides ...`), and any other setting by itself (`arm --promote`, `arm GGML_VK_MAX_NODES_PER_SUBMIT`), its words the setting as the new arm has it. What only the old arm sets is
    left to "what else differs" (`_other_differences`). The change of a part is what another model can be given of it (`_for_others`): None for a part that is no `arm`. What it sets is `changes.settings` of the whole of it, for `_last_word`: it says also what
    `change` cannot (a simulated rule, a file of this machine). `stamps` are the build stamps that the two arms recorded, for a side that ran the launcher's own build. When the patches of a side are not known any more (a clean
    removed the tree that they were read in), the difference in patches is what `earlier` gives: the items that the campaign's earlier entry has of this comparison (`_patches_said`). It is not learned when that has none, and `say` is told."""
    from overgear import changes  # it takes `is_flag` from this module
    parts = []
    if old.get("variant") != new.get("variant"):
        before, after = (_variant_patches(arm["variant"]) if arm.get("variant") else _stamp_patches(stamp) for arm, stamp in zip((old, new), stamps))
        if before is None or after is None:
            parts = _patches_said(earlier())
            if not parts:
                say("%s: the patches of the variant %s are not known here (no VARIANT.json and no commit that say them), so a difference in patches is not learned from it" % (
                    where, " and ".join(str(arm.get("variant") or "of the launcher's own build") for arm, patches in ((old, before), (new, after)) if patches is None)))
        else:
            for name in sorted(set(before) | set(after)):
                if before.get(name) != after.get(name):
                    state = "added" if name not in before else "removed" if name not in after else "changed"
                    parts.append((cure_key({"kind": "port", "patch": name}), "patch %s %s" % (name, state), None, {}))
    was, now = _settings_of(old), _settings_of(new)
    changed = {name: kind for kind in ("flags", "options", "env") for name, value in now[kind].items() if was[kind].get(name) != value}

    def part(names, key: str | None = None) -> tuple:
        change = {"extra_args": [word for name in names if changed[name] == "flags" for word in (name, *now["flags"][name])],
                  **{kind: {name: now[kind][name] for name in names if changed[name] == kind} for kind in ("options", "env")}}
        change = {kind: value for kind, value in change.items() if value}
        key = key or cure_key({"kind": "arm", **change})
        said = {"extra_args": [_word(word) for word in change.get("extra_args") or []], **{kind: {name: _word(str(value)) for name, value in change[kind].items()} for kind in ("options", "env") if kind in change}}
        return key, " ".join(changes.words(said)), _for_others(change) if key.startswith("arm ") else None, changes.settings(change)

    left = list(changed)
    for group, key in _arm_groups(new["engine"]):
        if set(group) <= set(left):
            parts.append(part(group, key))
            left = [name for name in left if name not in group]
    return parts + [part([name]) for name in left], _other_differences(old, new)


def _parts_text(parts: list, other: str, where: str, number: int) -> str:
    """The words of the part `number` of a change made in `where` (`series p8`, `the exploration x`): its own, and in brackets that it is one of several parts that changed together and that nothing tells
    them apart, and what else the arms differ in."""
    notes = []
    if len(parts) > 1:
        notes.append("one of %d parts that changed together in %s: nothing tells the parts apart" % (len(parts), where))
    if other:
        notes.append("the arms differ in %s as well" % other)
    return parts[number][1] + (" (%s)" % "; ".join(notes) if notes else "")


def _side_arm(planned: dict, names: list) -> dict | None:
    """The arm that the arms `names` of a planned series all are (SERIES.json's fields, but their names and workloads), None when they are not all alike."""
    by_name = {arm["name"]: arm for arm in planned["arms"]}
    states = {json.dumps({key: value for key, value in by_name[name].items() if key not in ("name", "workloads")}, sort_keys=True) for name in names}
    return by_name[names[0]] if len(states) == 1 else None


def _cell_change(cell: dict) -> float | None:
    """The change of a workload in percent from the cell of a compare entry of RESULT.json: the mean of the new arms' medians over the mean of the old arms' medians, as `improve` judges it; None without them."""
    sides = []
    for side in ("old", "new"):
        medians = [found["median"] for found in (cell.get(side) or {}).values() if isinstance(found, dict) and _is_number(found.get("median"))]
        sides.append(sum(medians) / len(medians) if medians else None)
    if sides[0] is None or sides[1] is None or sides[0] == 0:
        return None
    return round((sides[1] / sides[0] - 1) * 100, 2) + 0.0


def _series_moment(directory: str, names) -> datetime:
    """When the newest of the arms `names` of a series started, the oldest moment there is when none has a time."""
    found = [moment for moment in (_started(_arm_json(directory, name)) for name in names) if moment is not None]
    return max(found) if found else datetime.min.replace(tzinfo=datetime.now().astimezone().tzinfo)


def _lost_on_a_variant(outcome: str, variant: str | None) -> bool:
    """Whether a series called a cure slower on arms that ran an engine variant. Such a cure has no `change`: the `build` of its entry is the launcher's, and a campaign on that build would leave the value out for a loss that
    it never had there. A gain on a variant keeps its own, because it is a try for another model and no verdict."""
    return outcome == SLOWER and bool(variant)


def _earlier(campaign: Campaign, engine: str, repo: str) -> dict | None:
    """What the recipes of `repo` have of the campaign on `engine`, None when they have nothing, and for an engine that the intake has no row for."""
    try:
        key = key_of(_read_json(os.path.join(campaign.dir, "intake.json"), "the model, the card and the engines are read from it"), engine)
    except CookbookError:
        return None
    return entry_in(repo, key, campaign.state["slug"])


def _series_cures(campaign: Campaign, skip: set, repo: str, note) -> list:
    """The cures that the series of the dossier judged outside `improve`: `[(moment, engine, cure, what it sets)]`, a cure of `CURE_KEYS` with no finding and no class. A series is looked at when it is finished and is no series of a phase
    (`PHASE_SERIES`), none of the loop (`improve-...`, or named in `skip`) and no patch series (its new arms run the variant of a code job: `_patch_series`); a comparison of it is learned when the arms of each
    of its sides are alike, run one engine, and the sides differ in the patches of the engine variant or in what a cure can change of a start: words of the command line, start options, variables (`_arm_change`); `note` says of one that was
    judged and differs in none of them that it teaches nothing. Verdicts that decide nothing teach nothing, and neither
    do those that an older overgear gave to arms that were off a card with room for them (`seriesresult.off_card_arms`): a written result stays as it is, and `note` says it. The patches of a variant whose tree is gone are
    those that the recipes of `repo` have of the same comparison: the same series, verdicts and figures."""
    root = os.path.join(campaign.dir, "series")
    found = []
    for sid in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        directory = os.path.join(root, sid)
        if sid in PHASE_SERIES or sid in skip or sid.startswith("improve-") or not os.path.isfile(os.path.join(directory, "RESULT.json")):
            continue
        try:
            planned = series.load(campaign, sid)
        except (OSError, ValueError):
            continue  # a directory of series/ that is no series (the probes)
        result = _read_json(os.path.join(directory, "RESULT.json"), "the result of series %s" % sid)
        try:
            for number, compare in enumerate(planned["compare"]):
                old, new = _side_arm(planned, compare["old"]), _side_arm(planned, compare["new"])
                if old is None or new is None:
                    note("series %s: the arms of one side differ among themselves, so what the sides differ in is not one change: it teaches no cure" % sid)
                    continue
                if old["engine"] != new["engine"] or (_is_code_variant(new.get("variant")) and new.get("variant") != old.get("variant")):
                    continue  # two engines are no change of one; a variant of a code job is a patch (`_patch_series`)
                away = _off_card(directory, (*compare["old"], *compare["new"]))
                if away:
                    note("series %s: %s: it teaches no cure" % (sid, away))
                    continue
                stamps = [_arm_json(directory, compare[side][0]).get("build_stamp") for side in ("old", "new")]
                verdicts = decided({workload: cell["word"] for workload, cell in result["compare"][number].items()}, sid, note)
                outcome = outcome_of(verdicts)
                if outcome is None:
                    continue
                said = {"series": sid, "verdicts": verdicts, "change_pct": {workload: _cell_change(result["compare"][number][workload]) for workload in verdicts}}

                def earlier() -> list:
                    return [cure for cure in (_earlier(campaign, new["engine"], repo) or {"cures": []})["cures"] if {name: cure[name] for name in said} == said]

                parts, other = _arm_change(old, new, note, "series %s" % sid, stamps, earlier)
                if not parts:
                    note("series %s: %s, and its sides differ in %s: that is no change that a recipe keeps, so it teaches no cure" % (sid, "no difference" if outcome == NONE else outcome, other or "nothing that is known"))
                    continue
                moment = _series_moment(directory, list(compare["old"]) + list(compare["new"]))
                # The verdict is of all that the sides differ in. `with` has the other parts; a setting that is gone, another value of the configuration and another engine are in the words alone, and a single part would pass for the whole change.
                # The same is true of every part when the engines differ in patches that nobody knows.
                unsaid = len(parts) == 1 and bool(other) or old.get("variant") != new.get("variant") and not any(key.startswith("port ") for key, *_ in parts) or _lost_on_a_variant(outcome, old.get("variant"))
                for position, (key, _, change, sets) in enumerate(parts):
                    found.append((moment, new["engine"], {"cure": _parts_text(parts, other, "series " + sid, position), "key": key, "change": None if unsaid else change, "class": dict.fromkeys(CLASS_KEYS),
                                                          "findings": [], "with": [each[0] for each in parts if each[0] != key], **said, "outcome": outcome}, sets))
        except (KeyError, TypeError, IndexError, AttributeError):
            raise CookbookError("series %s cannot be read as a finished comparison: its SERIES.json and RESULT.json do not match" % sid) from None
    return found


def _laid_change(entry: dict) -> dict:
    """The change of a cure that a series of `improve` judged (`entry`, of a round's plan), with its ladder at the value that was best: the one that the series ran."""
    from overgear import changes  # it takes `is_flag` from this module
    change, value = entry["change"], entry["tries"][entry["best"]]["value"]
    return change if value is None else changes.at(change, change["ladder"], value)


def _last_word(words: list) -> dict:
    """The cure that a recipe keeps of one key: `words` has one `(moment, cure, what it sets)` for each series that judged a cure of it. The newest series has the word, but one that judged another value and found no gain leaves it to
    the last that was called faster: what won is what a loop on another model begins with (`cookbook_advice.seeds`)."""
    *earlier, (_, newest, sets) = sorted(words, key=lambda word: word[0])
    later = [sets]
    for _, cure, sets in reversed(earlier) if newest["outcome"] != FASTER else []:
        if cure["outcome"] == FASTER and sets not in later:
            return cure
        later.append(sets)
    return newest


def _cures(campaign: Campaign, repo: str, note=None) -> dict:
    """`{engine: (the cures that series of the dossier judged, the series that judged them)}`: the loop of `improve`'s (`improve/IMPROVE.json`: in the order they were first judged; a series without a verdict teaches nothing) and
    those of the series outside it (`_series_cures`, which reads the campaign's earlier entry in `repo`), one for each key (`_last_word`); a cure's series are named once, in the order of the cures."""
    from overgear import changes  # it takes `is_flag` from this module
    say = note or (lambda text: None)
    found: dict = {}  # engine -> {key: the words about it, as `_last_word` has them}
    judged, latest = set(), None
    path = os.path.join(campaign.dir, IMPROVE_FILE)
    if os.path.isfile(path):
        loop = _read_json(path, "the loop of improve")
        try:
            for round_ in loop["rounds"]:
                planned = {entry["id"]: entry for entry in round_["plan"] or []}
                for done in round_["series"]:
                    judged.add(done["sid"])
                    if done["proof"] is not None and done["proof"]["says"] == PROOF_NOT_PASSED:
                        continue
                    away = _off_card(os.path.join(campaign.dir, "series", done["sid"]), _arm_names(campaign, done["sid"]))
                    if away:
                        say("series %s: %s: it teaches no cure" % (done["sid"], away))
                        continue
                    verdicts = decided(done["verdicts"], done["sid"], say)
                    outcome = outcome_of(verdicts)
                    if outcome is None:
                        continue
                    moment = _series_moment(os.path.join(campaign.dir, "series", done["sid"]), _arm_names(campaign, done["sid"]))
                    latest = moment if latest is None else max(latest, moment)  # a later round is the newer word, whatever the times that its arms say
                    unsaid = _lost_on_a_variant(outcome, round_["base"]["arm"]["variant"])
                    for name in done["cures"]:
                        entry = planned[name]
                        laid = _laid_change(entry)
                        cure = {"cure": entry.get("did") or name.split(" ", 1)[1], "key": entry["key"], "change": _for_others(laid) if entry["kind"] == "arm" and not unsaid else None,
                                "class": {key: entry["cure"].get(key) for key in CLASS_KEYS}, "findings": list(entry["findings"]), "with": [planned[other]["key"] for other in done["cures"] if other != name],
                                "series": done["sid"], "verdicts": verdicts, "change_pct": {workload: done["change_pct"].get(workload) for workload in verdicts}, "outcome": outcome}
                        found.setdefault(loop["engine"], {}).setdefault(entry["key"], []).append((latest, cure, changes.settings(laid)))
        except (KeyError, TypeError, AttributeError, IndexError, ValueError):  # ValueError: a ladder that names no setting (`changes.ChangeError`)
            raise CookbookError("%s cannot be read as a loop of improve: a series of it names no cure of its round, or one whose change at the value that won is not there" % path) from None
    for moment, engine, cure, sets in sorted(_series_cures(campaign, judged, repo, say), key=lambda item: item[0]):
        found.setdefault(engine, {}).setdefault(cure["key"], []).append((moment, cure, sets))
    result = {}
    for engine, held in found.items():
        cures = [_last_word(words) for words in held.values()]
        result[engine] = (cures, list(dict.fromkeys(cure["series"] for cure in cures)))
    return result


def _arm_names(campaign: Campaign, sid: str) -> list:
    """The arms of the series `sid` that ran, by name: without those whose record says that no engine started (`started` null: refused, or not run by the series), which ran on no build, and with those whose
    record does not say when one did."""
    directory = os.path.join(campaign.dir, "series", sid)
    names = sorted(os.listdir(os.path.join(directory, "arms"))) if os.path.isdir(os.path.join(directory, "arms")) else []
    return [name for name in names if _arm_json(directory, name).get("started", "not said") is not None]


def _exploration_figures(cells) -> dict:
    """`{workload: percent}` that an exploration's cells say (`vs_base` is the explored median over the base's, minus 1); a workload with no figure is None."""
    return {workload: round(cell["vs_base"] * 100, 2) + 0.0 if _is_number(cell.get("vs_base")) else None for workload, cell in (cells or {}).items() if isinstance(cell, dict)}


def _tried(campaign: Campaign, engine: str, judged: set, before: dict | None, note) -> list:
    """The cures of `engine` that explorations saw nothing in or found worse and no series judged (`judged`: the keys of the cures of the entry), `TRIED_KEYS`, oldest first, each key once with its newest
    word. Two sources: the tries of the loop of `improve` (its plan entries, each with the cure's own key and words, and `explore/<name>/EXPLORE.json` for when) and the explorations made by hand
    (`explore/*/EXPLORE.json` that the loop did not make: the cure is what their arm differs in from the arm of the series `against` names, `_arm_change`). A word the machine withheld, an exploration that
    failed or could not be compared and a try of a cure that was `better` anywhere are left out: the first three say nothing, and the last is a cure that was seen. The patches of a variant whose tree is gone are those that
    the campaign's earlier entry (`before`, None without one) has of the same exploration."""
    explore_root = os.path.join(campaign.dir, EXPLORE_DIR)

    def exploration(name: str) -> dict | None:
        path = os.path.join(explore_root, name, EXPLORE_FILE)
        return _read_json(path, "the exploration %s" % name) if os.path.isfile(path) else None

    words: dict = {}  # key -> the newest measured word, an item of `TRIED_KEYS`
    better: set = set()

    def keep(key: str, item: dict) -> None:
        if key not in words or moment_of(item["at"]) >= moment_of(words[key]["at"]):
            words[key] = item

    loop_names: set = set()
    loop_path = os.path.join(campaign.dir, IMPROVE_FILE)
    if os.path.isfile(loop_path):
        loop = _read_json(loop_path, "the loop of improve")
        try:
            if loop["engine"] == engine:
                for round_ in loop["rounds"]:
                    for entry in round_["plan"] or []:
                        loop_names.update(each["name"] for each in entry["tries"])
                        if any(each["says"] == "better" for each in entry["tries"]):
                            better.add(entry["key"])
                        measured = [each for each in entry["tries"] if each["says"] in TRIED_WORDS and not each["failed"] and not each["why"]]
                        if not measured:
                            continue
                        last = measured[-1]
                        shown = exploration(last["name"])
                        values = "/".join(str(each["value"]) for each in measured if each["value"] is not None)
                        text, ladder = entry.get("did") or entry["id"].split(" ", 1)[1], "/".join(str(value) for value in (entry["cure"].get("ladder") or {}).get("values") or [])
                        text = text.replace(ladder, values) if ladder and values else text  # the name of a cure has every value of its ladder: what is learned has those that were tried
                        keep(entry["key"], {"cure": text, "key": entry["key"], "with": [], "says": "worse" if any(each["says"] == "worse" for each in measured) else "unclear",
                                            "change_pct": _exploration_figures(last["cells"]), "source": last["name"], "at": (shown or {}).get("at") or round_.get("ended") or round_["started"]})
        except (KeyError, TypeError, AttributeError, IndexError):
            raise CookbookError("%s cannot be read as a loop of improve: its plan entries have no tries" % loop_path) from None
    for name in sorted(os.listdir(explore_root)) if os.path.isdir(explore_root) else []:
        found = exploration(name) if name not in loop_names else None
        if found is None or not isinstance(found.get("arm"), dict) or found["arm"].get("engine") != engine:
            continue
        try:
            sid, base_name = found["against"].split("/", 1)
            planned = series.load(campaign, sid)
            base = next(arm for arm in planned["arms"] if arm["name"] == base_name)
        except (KeyError, ValueError, StopIteration, AttributeError, OSError):
            note("the exploration %s is beside a series that is not there to say what it changed: it is not learned" % name)
            continue
        parts, other = _arm_change(base, found["arm"], note, "the exploration %s" % name, earlier=lambda: [item for item in (before or {"tried": []})["tried"] if item["source"] == name])
        if found["says"] == "better":
            better.update(each[0] for each in parts)
            continue
        if found["says"] not in TRIED_WORDS or found.get("withheld") or found.get("failed") or found.get("incomparable"):
            continue
        for position, (key, *_) in enumerate(parts):
            keep(key, {"cure": _parts_text(parts, other, "the exploration " + name, position), "key": key, "with": [each[0] for each in parts if each[0] != key], "says": found["says"],
                       "change_pct": _exploration_figures(found.get("cells")), "source": name, "at": found["at"]})
    return sorted((item for key, item in words.items() if key not in better and key not in judged), key=lambda item: moment_of(item["at"]))


def _closed_under(campaign: Campaign, engine: str, memory: str, entry: dict, screened_in: list) -> list:
    """The conditions of the arms that closed each lever of the entry (`closed`), those of one series or exploration together, and levers closed under the same ones in one group: `[{"levers": [...], and the conditions}]`. A lever
    of whose arms nothing is known has none. `screened_in` are the series of the screen."""
    in_screen = {name: sid for sid in screened_in for name in _arm_names(campaign, sid)}
    places: dict = {}  # the directories of the arms of a series, or of an exploration -> the levers that they closed
    for lever, item in closed(entry).items():
        sid = item.get("series") or in_screen.get(lever)
        places.setdefault(tuple(os.path.join(campaign.dir, "series", sid, "arms", name) for name in _arm_names(campaign, sid)) if sid else (os.path.join(campaign.dir, EXPLORE_DIR, item.get("source", "")),), []).append(lever)
    groups: list = []
    for ran, levers in places.items():
        under = conditions.of_arms([_arm_record(directory) for directory in ran], memory, entry["weights_bytes"])
        same = next((group for group in groups if {name: each for name, each in group.items() if name != "levers"} == under), None)
        if same:
            same["levers"] += levers
        elif under:
            groups.append({"levers": levers, **under})
    return groups


def _baseline(campaign: Campaign) -> dict:
    """{engine: {workload: median tok/s}} of the baseline sweep's arms that ran and were neither disturbed nor off a card with room for them, {} when the campaign has none."""
    directory = os.path.join(campaign.dir, "series", phases.BASELINE_SID)
    if not os.path.isfile(os.path.join(directory, "RESULT.json")):
        return {}
    result = _read_json(os.path.join(directory, "RESULT.json"), "the baseline's result")
    try:
        planned = series.load(campaign, phases.BASELINE_SID)
        baseline = {}
        for arm in planned["arms"]:
            figures = result["arms"].get(arm["name"])
            if figures is None or figures["failed"] or figures["disturbed"] or figures.get("off_card"):
                continue
            medians = {workload: round(summary["median"], 3) for workload, summary in figures["summary"].items() if _is_number(summary.get("median"))}
            if medians:
                baseline[arm["engine"]] = medians
    except (KeyError, TypeError, AttributeError, OSError, ValueError):
        raise CookbookError("the baseline series of %s cannot be read: its SERIES.json and RESULT.json do not match" % campaign.state["slug"]) from None
    return baseline


def _adopted(campaign: Campaign) -> dict | None:
    """`{"engine", "options", "config_patch"}` that adopt/ADOPT.json says the engine was started with, None without the file: the engine and the options of the start, and the whole configuration change
    that the adopted arm carried (`arm.config_patch`, None when it carried none), of which the start in the registry has only what the launcher's configuration did not hold. An adoption of before the record
    kept `config_patch` (huihui-qwen3-5-4b, 2026-12-10) has none: the arm carried none (`adopt.arm_of` reads it so too)."""
    path = os.path.join(campaign.dir, ADOPT_FILE)
    if not os.path.isfile(path):
        return None
    found = _read_json(path, "the adoption")
    start = found.get("start") if isinstance(found, dict) else None
    if not isinstance(start, dict) or not isinstance(start.get("engine"), str) or not isinstance(start.get("options"), dict):
        raise CookbookError("%s cannot be read as an adoption: it has no start with an engine and options" % path)
    arm = found.get("arm")
    if not isinstance(arm, dict) or not (arm.get("config_patch") is None or isinstance(arm["config_patch"], dict)):
        raise CookbookError("%s cannot be read as an adoption: it has no arm, or one whose config_patch is neither an object nor null" % path)
    return {"engine": start["engine"], "options": start["options"], "config_patch": arm.get("config_patch")}


def _phase_minutes(campaign: Campaign) -> dict:
    """{phase: minutes} that the campaign held the GPU for (`overgear.hours`): its phases, then `improve` and `by hand`."""
    return hours.by_phase(hours.entries(campaign))


def entry_of(campaign: Campaign, engine: str | None = None, adopted: dict | None = None, note=None, repo: str = trees.REPO_ROOT) -> tuple:
    """(key, entry) of what the campaign measured on `engine` (default: the engine of its screen's base). `adopted` is `{"engine", "options", "config_patch"}` of an adoption that is being made,
    with the whole configuration change that the arm carried (None for none), whichever part of it the launcher's configuration holds, so that a recipe does not teach a start that lacks it
    (default: what adopt/ADOPT.json says, None without one). `note` is called with one sentence for each thing the entry leaves out that the caller should hear of (a screen whose
    base arm is not plain, an arm that was off the card); it says nothing when None. CookbookError when there is nothing to learn.

    A baseline alone is nothing to learn from: the campaign needs a screen of `engine` made on a plain base arm (`beyond_plain`), a patch series that ran on it or a cure that a series of `improve`
    judged on it (`_cures`), and one of its values, patches or cures decided. A screen whose base is not plain teaches no value (the patches and the cures are still learned). Without a screen the engine is the
    adopted one, or the one engine of the patch series and the loop; two need `engine`. The baseline is that of every engine the sweep measured. The entry says `measured` the time its newest arm started, and has the
    `build` that those arms ran on when it is known and one (`_build_of_arms`).

    The campaign's earlier entry in the recipes of `repo` says what cannot be read any more and was when that entry was made: the patches of a variant whose tree is gone (`_arm_change`), the single runs (`singles`), the traits of
    a model that was deleted, and the build of the same series when a rebuild took its stamp away. It is asked for nothing that can still be read.
    RecipeError when that recipe cannot be read."""
    say = note or (lambda text: None)
    slug = campaign.state["slug"]
    intake = _read_json(os.path.join(campaign.dir, "intake.json"), "the model, the card and the engines are read from it")
    facts = _facts(intake)
    screen = _screen(campaign)
    patch_series = _patch_series(campaign, say)
    cured = _cures(campaign, repo, say)
    if adopted is None:
        adopted = _adopted(campaign)
    if engine is None:
        engines = sorted({found[1] for found in patch_series} | {name for name, (found, _) in cured.items() if found})
        if screen is not None:
            engine = screen["base"]["engine"]
        elif adopted is not None:
            engine = adopted["engine"]
        elif len(engines) == 1:
            engine = engines[0]
        elif engines:
            raise CookbookError("campaign %s has no screen and its patch series ran on %s: name the engine with --engine" % (slug, ", ".join(engines)))
        else:
            raise CookbookError("campaign %s has no screen and no patch series: a baseline alone is not enough to learn from" % slug)
    key = key_of(intake, engine)
    before = entry_in(repo, key, slug)
    screened = screen is not None and screen["base"]["engine"] == engine
    patched = [found for found in patch_series if found[1] == engine]
    cures, cure_series = cured.get(engine, ([], []))
    if not screened and not patched and not cures:
        raise CookbookError("campaign %s has nothing to learn on %s: a baseline alone is not enough, and %s" % (
            slug, engine, "its screen is of %s and no patch series ran on %s" % (screen["base"]["engine"], engine) if screen is not None else "it has no screen and no patch series"))
    plain = beyond_plain(screen["base"]) if screened else []
    if plain and not patched and not cures:
        raise CookbookError("campaign %s has a screen of %s whose base arm has %s: a recipe judges its values against a plain base arm, so none of this screen is learned, and no patch "
                            "series ran on %s" % (slug, engine, ", ".join(plain), engine))
    if plain:
        say("the screen of %s has a base arm with %s: a recipe judges its values against a plain base arm (options with max_context alone, and nothing else), so no value of this "
            "screen is learned" % (engine, ", ".join(plain)))
    values = _values(campaign, screen, engine, say) if screened and not plain else []
    if not values and not patched and not cures:
        raise CookbookError("campaign %s has a screen of %s, and no value of it was decided (every verdict is `not evaluated`, or the arms were off the card): there is nothing "
                            "to learn" % (slug, engine))
    layers = intake["model"].get("layers") if isinstance(intake.get("model"), dict) else None
    screened_in = _screen_series(screen) if values else []
    base, gaps = (_base_of(campaign, engine, layers), _gaps(campaign, screened_in, list(dict.fromkeys(workload for value in values for workload in value["verdicts"])))) if values else (None, {})
    shown = [_arm_json(os.path.join(campaign.dir, "series", sid), name) for sid in screened_in for name in _arm_names(campaign, sid)]
    judged = [_arm_json(os.path.join(campaign.dir, "series", sid), name) for sid in cure_series for name in _arm_names(campaign, sid)]
    tried = [_arm_json(os.path.join(campaign.dir, "series", found[0]["series"]), name) for found in patched for name in found[2]]
    try:
        data_dir = firemine_config.load()["data_dir"]
    except ValueError as error:  # firemine_config.ConfigError
        raise CookbookError("cannot read the launcher's configuration: %s" % error) from None
    # the screen and the research nights are measured at their own times: a patch night after an old screen does not make the screen new
    moments = {}
    for name, ran, wanted in (("values_measured", shown, values), ("patches_measured", tried, patched), ("cures_measured", judged, cures)):
        timed = [moment for moment in map(_started, ran) if moment is not None]
        moments[name] = None if not wanted else max(timed).isoformat(timespec="seconds") if timed else _now()
    patches = [found[0] for found in patched]

    def stands_on(found: dict) -> tuple:
        """What says which series an entry was made from."""
        return tuple(found[name] for name in moments), *({item["series"] for item in found[name]} for name in ("patches", "cures"))

    same = before is not None and stands_on(before) == stands_on({**moments, "patches": patches, "cures": cures})
    entry = {"campaign": slug, "measured": max((moment_of(moment) for moment in moments.values() if moment is not None)).isoformat(timespec="seconds"), **moments, **facts, "traits": traits_of(campaign, data_dir) or (before or {}).get("traits"),
             "build": _build_of_arms(engine, shown + tried + judged, before["build"] if same else None), "base": base, "base_gap_pct": gaps, "values": values,
             "patches": patches, "cures": cures, "tried": _tried(campaign, engine, {cure["key"] for cure in cures}, before, say), "singles": (before or {"singles": []})["singles"], "baseline": _baseline(campaign), "adopted": adopted,
             "phase_minutes": _phase_minutes(campaign)}
    entry["closed_under"] = _closed_under(campaign, engine, key["memory"], entry, screened_in)
    return key, _check_entry(entry, "the entry of campaign %s" % slug)


# ------------------------------------------------------------------ the command line

def recipes(repo: str) -> list:
    """[(the key, its entries, oldest first)] of every recipe of the repository. CookbookError for a file that is not a recipe."""
    return [(dict(zip(KEY_PARTS, stem.split("--"))), entries) for stem, entries in _recipe_files(repo)]


def _recipe_files(repo: str) -> list:
    """(the stem, the entries) of every recipe of the repository, by stem; a file that is not a recipe, or whose name is not its key's, is a CookbookError."""
    directory = os.path.join(repo, RECIPES_DIR)
    found = []
    for name in sorted(os.listdir(directory)) if os.path.isdir(directory) else []:
        if not name.endswith(".json"):
            continue
        path = os.path.join(directory, name)
        document = _read_json(path, "a recipe")
        try:
            key = _check_key(document["key"])
        except (KeyError, TypeError, CookbookError) as error:
            raise CookbookError("%s is not a recipe: %s" % (path, error if isinstance(error, CookbookError) else "it has no key")) from None
        if os.path.basename(path_of(key)) != name:
            raise CookbookError("%s holds the recipe of %s: the file is named for another key" % (path, stem_of(key)))
        found.append((stem_of(key), _load(path, key)[1]))
    return found


def _names(items: list, outcome: str) -> str:
    return ", ".join(item["name"] for item in items if item["outcome"] == outcome) or "-"


def lessons_of(campaign: Campaign, repo: str, note) -> list:
    """`[(key, entry)]` of everything that the campaign teaches, an entry for each engine that its screen, a patch series or a cure is of (`entry_of`, with the recipes of `repo`); [] for one with a baseline alone. `note` hears what is left out, and why an
    engine teaches nothing."""
    screen, unheard = _screen(campaign), lambda text: None  # `entry_of` says the same sentences
    engines = {screen["base"]["engine"]} if screen is not None else set()
    engines |= {found[1] for found in _patch_series(campaign, unheard)} | {engine for engine, (cures, _) in _cures(campaign, repo, unheard).items() if cures}
    found = []
    for engine in sorted(engines):
        try:
            found.append(entry_of(campaign, engine, note=note, repo=repo))
        except RecipeError:
            raise
        except CookbookError as error:
            note("%s: %s" % (engine, error))
    return found


def every_lesson(repo: str, note) -> list:
    """`[(key, entry)]` of every campaign of this machine (`lessons_of`), in the order of their measurements, oldest first. A folder that is no campaign is passed over; `note` hears of a campaign that cannot be read, and goes on. RecipeError for a recipe of `repo` that cannot be read."""
    root, found = paths.campaign_root(), []
    for slug in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if not os.path.isfile(os.path.join(root, slug, "stato.json")):
            continue
        try:
            found += lessons_of(Campaign.open(root, slug), repo, lambda text, slug=slug: note("%s: %s" % (slug, text)))
        except RecipeError:
            raise
        except ERRORS as error:
            note("%s: %s" % (slug, error))
    return sorted(found, key=lambda lesson: moment_of(lesson[1]["measured"]))


def news(lessons: list, repo: str) -> list:
    """Those of `lessons` that the recipes of `repo` do not have as they are. The minutes on the card are no news: a campaign that goes on has more of them each day, and they teach nothing."""
    found = []
    for key, entry in lessons:
        before, after = entry_in(repo, key, entry["campaign"]), json.loads(json.dumps(entry))
        if before is None or {**after, "phase_minutes": None} != {**before, "phase_minutes": None}:
            found.append((key, entry))
    return found


def losses(lessons: list, repo: str) -> list:
    """A sentence for each of `lessons` that has less than the recipes of `repo` have of the same campaign: the values, the patches, the cures and the tried cures that writing it takes away. A series that was judged since, or one that is
    not trusted any more, can do that, and so can a file of the campaign that is gone: whoever writes the lessons says it."""
    found = []
    for key, entry in lessons:
        before = entry_in(repo, key, entry["campaign"])
        if before is None:
            continue
        words = {cure["key"] for cure in entry["cures"]}
        gone = ["value %s" % item["name"] for item in before["values"] if item["name"] not in {each["name"] for each in entry["values"]}]
        gone += ["patch %s" % item["name"] for item in before["patches"] if item["name"] not in {each["name"] for each in entry["patches"]}]
        gone += ["cure %s" % item["key"] for item in before["cures"] if item["key"] not in words]
        gone += ["tried cure %s" % item["key"] for item in before["tried"] if item["key"] not in words | {each["key"] for each in entry["tried"]}]
        if gone:
            found.append("the entry of %s in %s loses %d: %s" % (entry["campaign"], stem_of(key), len(gone), ", ".join(gone)))
    return found


def keep(lessons: list, repo: str) -> str:
    """Write `lessons` into the recipes of `repo` and commit those files, and nothing else, in one local commit of overgear's own (`adopt._commit`, as an adoption and the closing of a clue do); its hash. A recipe that is changed and not
    committed stops the next adoption that would write it (`adopt._require_clean`), and here too: nothing is written then. A commit that fails leaves every file as it was."""
    from overgear import adopt  # it imports this module
    files = sorted({path_of(key) for key, _ in lessons})
    try:
        for relative in files:
            adopt._require_clean(repo, relative, "recipe")
        was = {relative: adopt._committed(repo, relative) for relative in files}
        try:
            for key, entry in lessons:
                put(key, entry, repo)
            campaigns = sorted({entry["campaign"] for _, entry in lessons})
            return adopt._commit(repo, files, "docs(overgear): what %s taught the recipes" % (campaigns[0] if len(campaigns) == 1 else "%d campaigns" % len(campaigns)))
        except BaseException:
            for relative, text in was.items():
                path = os.path.join(repo, relative)
                if text is not None:
                    fsio.write_text(path, text)
                elif os.path.exists(path):
                    os.unlink(path)
            raise
    except adopt.AdoptError as error:
        raise CookbookError(str(error)) from None


def _say_lesson(key: dict, entry: dict) -> list:
    """What an entry teaches, in lines."""
    build, traits = entry["build"], entry["traits"]
    lines = ["campaign %s, measured %s, %s on %s: %d values, %d patches, %d cures; build %s; traits %s" % (
        entry["campaign"], entry["measured"], entry["model"], key["engine"], len(entry["values"]), len(entry["patches"]), len(entry["cures"]),
        "not known (its arms do not name one build)" if build is None else "%s, pin %s, patches %s" % (build["family"], build["pin"][:12], build["patches"][:12]), traits_text(traits))]
    for outcome in OUTCOMES:
        lines.append("%s: %s" % (outcome, _names(entry["values"], outcome)))
    for outcome in OUTCOMES:
        if any(patch["outcome"] == outcome for patch in entry["patches"]):
            lines.append("patches %s: %s" % (outcome, _names(entry["patches"], outcome)))
    lines += ["cure %s: %s (series %s)%s" % (cure["cure"], cure["outcome"], cure["series"], "" if cure["change"] else ", in words only: it is given to no other model") for cure in entry["cures"]]
    return lines + ["tried %s: %s (exploration %s, no verdict)" % (item["cure"], item["says"], item["source"]) for item in entry["tried"]] + ["closed: %s" % _closed_text(group) for group in entry["closed_under"]]


def _closed_text(group: dict) -> str:
    """A group of `closed_under` in words."""
    return "%s, under %s" % (", ".join(group["levers"]), conditions.text({name: each for name, each in group.items() if name != "levers"}))


def _cmd_single(args) -> int:
    refuse_under_executor("cookbook single")
    given = _check_singles(_read_json(args.file, "the single runs"), args.file)
    found = [(key, entry) for key, entries in recipes(args.repo) for entry in entries if entry["campaign"] == args.slug and args.engine in (None, key["engine"])]
    if len(found) != 1:
        raise CookbookError("%d recipes have an entry of %s%s: single runs go beside what one campaign taught of one engine (`cookbook show %s`)" % (
            len(found), args.slug, " on %s" % args.engine if args.engine else "", args.slug))
    key, entry = found[0]
    sources = {item["source"] for item in given}
    entry = {**entry, "singles": [item for item in entry["singles"] if item["source"] not in sources] + given}
    print("recipe: %s" % os.path.join(args.repo, path_of(key)))
    print("\n".join(_single_lines(given)))
    print("committed: %s (local, not pushed)" % keep([(key, entry)], args.repo))
    return 0


def _cmd_learn(args) -> int:
    if not args.dry_run:
        refuse_under_executor("cookbook learn")
    if args.all == bool(args.slug) or args.all and args.engine:
        raise CookbookError("name one campaign (and its --engine), or --all for every campaign with all its engines")
    notes = []
    lessons = every_lesson(args.repo, notes.append) if args.all else [entry_of(Campaign.open(paths.campaign_root(), args.slug), args.engine, note=notes.append, repo=args.repo)]
    new = news(lessons, args.repo)
    notes += losses(new, args.repo)
    commit = keep(new, args.repo) if new and not args.dry_run else None
    for text in notes:
        print("note: %s" % text)
    named = {(stem_of(key), entry["campaign"]) for key, entry in new}
    for key, entry in lessons:
        print("recipe: %s%s" % (os.path.join(args.repo, path_of(key)), "" if (stem_of(key), entry["campaign"]) in named else " (it has this already)"))
        print("\n".join(_say_lesson(key, entry)))
    print("%d of %d entries are new, in %d recipes%s" % (len(new), len(lessons), len({stem_of(key) for key, _ in new}), "; nothing is written (--dry-run)" if args.dry_run else ""))
    if commit:
        print("committed: %s (local, not pushed)" % commit)
    return 0


def _cmd_list(args) -> int:
    for stem, entries in _recipe_files(args.repo):
        print("%-44s campaigns %d  values %d  patches %d" % (stem, len(entries), sum(len(entry["values"]) for entry in entries), sum(len(entry["patches"]) for entry in entries)))
    return 0


def _table(header: list, rows: list) -> list:
    """The lines of a table with aligned columns."""
    widths = [max(len(str(line[column])) for line in [header] + rows) for column in range(len(header))]
    return ["    " + "  ".join(str(cell).ljust(width) for cell, width in zip(line, widths)).rstrip() for line in [header] + rows]


def _word_text(word: str, change) -> str:
    return word if change is None else "%s (%+.1f %%)" % (word, change)


def traits_text(traits: dict | None) -> str:
    """The traits of a model in words: `dense, no drafter, no window`."""
    return "not known" if traits is None else ", ".join(("moe" if traits["moe"] else "dense", "no drafter" if traits["drafter"] == "none" else traits["drafter"], "window" if traits["swa"] else "no window"))


def _show_entry(entry: dict) -> list:
    from overgear import changes  # it takes `is_flag` from this module
    traits, build, adopted = entry["traits"], entry["build"], entry["adopted"]
    lines = ["  campaign %s, measured %s: %s, %s, context %d, weights %.2f GB" % (entry["campaign"], entry["measured"], entry["model"], entry["format"], entry["context"],
                                                                              entry["weights_bytes"] / 1e9),
             "  traits %s" % traits_text(traits),
             "  screen measured %s, research nights measured %s" % (entry["values_measured"] or "never", entry["patches_measured"] or "never"),
             "  card %s" % entry["card"],
             "  build %s" % ("not known" if build is None else "%s, pin %s, patches %s" % (build["family"], build["pin"][:12], build["patches"][:12])),
             "  base %s" % ("none (no value was learned)" if entry["base"] is None else "drafter %s, spec %s, kv_type %s, env %s, flags %s" % (
                 entry["base"]["drafter"], entry["base"]["spec"], entry["base"]["kv_type"], json.dumps(entry["base"]["env"], sort_keys=True), " ".join(entry["base"]["flags"]) or "none")
             + "; experts in RAM: %s" % ("not a number for this engine" if entry["base"]["ram_share"] is None else "%.0f %% of the layers" % (entry["base"]["ram_share"] * 100))),
             "  base gap %s" % (", ".join("%s %s" % (workload, "unknown" if gap is None else "%.2f %%" % gap) for workload, gap in entry["base_gap_pct"].items()) or "none"),
             "  baseline %s" % ("; ".join("%s: %s" % (engine, ", ".join("%s %s" % (workload, median) for workload, median in medians.items()))
                                           for engine, medians in entry["baseline"].items()) or "none"),
             "  adopted %s" % ("nothing" if adopted is None else "%s %s%s" % (adopted["engine"], json.dumps(adopted["options"], sort_keys=True),
                                                                           "" if adopted["config_patch"] is None else ", with the configuration change %s" % json.dumps(adopted["config_patch"], sort_keys=True))),
             "  minutes %s" % (", ".join("%s %s" % (phase, minutes) for phase, minutes in entry["phase_minutes"].items()) or "none")]
    if entry["values"]:
        workloads = sorted({workload for item in entry["values"] for workload in item["verdicts"]})
        rows = [[item["name"], item["knob"]] + [_word_text(item["verdicts"][workload], item["change_pct"].get(workload)) if workload in item["verdicts"] else "-"
                                                for workload in workloads] + [item["outcome"]] for item in entry["values"]]
        lines += ["  values:"] + _table(["value", "knob"] + workloads + ["outcome"], rows)
    else:
        lines.append("  no values")
    if entry["patches"]:
        workloads = sorted({workload for item in entry["patches"] for workload in item["verdicts"]})
        rows = [[item["name"]] + [item["verdicts"].get(workload, "-") for workload in workloads] + [item["outcome"]] for item in entry["patches"]]
        lines += ["  patches:"] + _table(["series"] + workloads + ["outcome"], rows)
    else:
        lines.append("  no patches")
    if entry["cures"]:
        rows = [[item["cure"], " ".join(changes.words(item["change"])) if item["change"] else "-", item["class"]["exact"] or "-", ", ".join(item["findings"]), ", ".join(item["with"]) or "-", item["series"],
                 ", ".join("%s %s" % (workload, _word_text(word, item["change_pct"].get(workload))) for workload, word in item["verdicts"].items()), item["outcome"]] for item in entry["cures"]]
        lines += ["  cures measured %s" % entry["cures_measured"], "  cures:"] + _table(["cure", "change", "class", "finding", "with", "series", "verdicts", "outcome"], rows)
    if entry["tried"]:
        rows = [[item["cure"], ", ".join(item["with"]) or "-", item["source"], item["at"], ", ".join("%s %s" % (workload, "-" if change is None else "%+.1f %%" % change) for workload, change in item["change_pct"].items()) or "-",
                 item["says"]] for item in entry["tried"]]
        lines += ["  tried (no verdict: one arm each):"] + _table(["cure", "with", "exploration", "at", "change", "word"], rows)
    if entry["closed_under"]:
        lines += ["  closed (tried again when this changes, `overgear.conditions`):"] + ["    " + _closed_text(group) for group in entry["closed_under"]]
    if entry["singles"]:
        lines += ["  single runs (no verdict, one run each side):"] + ["    " + line for line in _single_lines(entry["singles"])]
    return lines


def _single_lines(singles: list) -> list:
    return ["%s: %s -> %s %s (%s, %s; %s)" % (item["what"], item["figures"]["without"], item["figures"]["with"], item["unit"], item["source"], item["at"][:10], conditions.text(item["under"])) for item in singles]


def _cmd_show(args) -> int:
    recipes = _recipe_files(args.repo)
    chosen = [(stem, entries) for stem, entries in recipes if stem == args.name]
    if not chosen:  # not a recipe's key: a campaign's slug, whose entries are in every recipe that has them
        chosen = [(stem, [entry for entry in entries if entry["campaign"] == args.name]) for stem, entries in recipes]
        chosen = [(stem, entries) for stem, entries in chosen if entries]
    if not chosen:
        raise CookbookError("no recipe %r and no campaign of that name in a recipe of %s (`cookbook list` has the recipes)" % (args.name, os.path.join(args.repo, RECIPES_DIR)))
    for stem, entries in chosen:
        print("%s: %d campaign%s" % (stem, len(entries), "" if len(entries) == 1 else "s"))
        for entry in entries:
            print("\n".join(_show_entry(entry)))
    return 0


def _cmd_cookbook(args) -> int:
    return {"learn": _cmd_learn, "single": _cmd_single, "list": _cmd_list, "show": _cmd_show}[args.cookbook_command](args)


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "cookbook", "cookbook: what finished campaigns learned on an architecture, an engine and a memory placement: learn, single, list, show",
                            cli.guarded(_cmd_cookbook, ERRORS))
    actions = group.add_subparsers(dest="cookbook_command", metavar="ACTION", required=True)
    text = ("write what a campaign, or every campaign (--all), measured into the recipes, and commit them: the values of its screen, its patch series and the cures that series judged with what they did, the baseline, the adoption and the "
            "minutes of each phase")
    learn = actions.add_parser("learn", help=text, description=text)
    learn.add_argument("slug", nargs="?")
    learn.add_argument("--all", action="store_true", help="every campaign of this machine, each with every engine that it can teach")
    learn.add_argument("--dry-run", action="store_true", help="say what would be written, and write and commit nothing")
    learn.add_argument("--engine", help="the engine to learn (default: the engine of the screen's base)")
    text = ("put single runs that a person made beside what the campaign taught, and commit the recipe: what was compared, one figure for each side, where the runs are and the conditions that they ran under. They are no verdict: "
            "nothing is ranked or left out by them; `cookbook show` has them, and `outdated` when they were made under other conditions than those of now")
    single = actions.add_parser("single", help=text, description=text)
    single.add_argument("slug")
    single.add_argument("file", help="a JSON list of {what, key: the cure's, figures: {without, with}, unit, source, at, under: {the conditions, as `closed_under` has them}}; one with the source of another takes its place")
    single.add_argument("--engine", help="the engine of the runs, when the campaign taught of more than one")
    text = "list the recipes: key, campaigns, values and patches"
    list_ = actions.add_parser("list", help=text, description=text)
    text = "show a recipe as tables: by its file name without `.json`, or the entries of one campaign in every recipe"
    show = actions.add_parser("show", help=text, description=text)
    show.add_argument("name", help="a recipe's key (`<arch>--<engine>--<memory>`) or a campaign's slug")
    for parser in (learn, single, list_, show):
        parser.add_argument("--repo", default=trees.REPO_ROOT, help=argparse.SUPPRESS)  # the repository the recipes are in, for the tests
