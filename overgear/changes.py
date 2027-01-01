"""`changes`: what a cure of `overgear.findings` changes of an arm, and how it is laid over one.

A **change** is `{"options": {...}, "extra_args": [...], "env": {...}}`, each key left out when it has nothing: start options of the launcher (`ubatch`, `chunk`, `spec`: the matrix plans the memory for
them), words of the engine's own command line and variables of its environment. The last two are laid in the arm's `config_patch`, in the section of its engine, and never in its `extra_argv` or its
`env`: an arm that a loop keeps must be one that a model's start in the registry can hold, its engine, its options and its `config_patch` (`overgear.adopt`). The launcher's configuration stays as it
is: it is of every model that the engine runs. `normal` makes a change of what a knob of the catalog or a finding's table says (`extra_argv`, and a `config_patch` with the section's `extra_args` and
`env`).

A **ladder** is `{"flag" | "option" | "env": name, "values": [...]}`: the values of one setting that are worth trying, in order. `at` is the change at one of them.

`settings` is a change as `{name: value}` (a flag with the tuple of its values, an option, a variable: no name is of two kinds, a flag begins with `-` and a variable is in capitals): two changes that set one name to
different values are alternatives, and one whose every setting the start has is held (`held`). Two variables can be one setting of an engine (`ONE_SETTING`), and so can a word and a start option (`OPTION_WORDS`):
`choices` is a change by what it chooses, with one name for them, and an arm that takes one of them gives the other up (`with_change`).
"""

from __future__ import annotations

import copy
import dataclasses

from overgear import arms
from overgear.cookbook import flag_pairs

KINDS = ("flag", "option", "env")
# Variables that are one setting of an engine, which reads the first that is set and forgets the others (llama.cpp's Vulkan backend: which kernels run the product of a matrix and one token, `mmvq_mode` of
# ggml-vulkan.cpp). Two changes that set two of them are alternatives, and an arm that takes one gives the others up.
ONE_SETTING = (("GGML_VK_DISABLE_MMVQ", "GGML_VK_FORCE_MMVQ"),)
# A word of an engine that is one setting with a start option of the launcher, and the option: strata-nemochonk's depth of the drafts. The option of a start wins over the word, which is the
# configuration's (`firemine.engines.strata_nemochonk.configured_drafts`), so an arm with both would be said to draft at a depth that it does not run.
OPTION_WORDS = {"--mtp-depth": "spec"}


class ChangeError(ValueError):
    """What is written is no change that an arm of the engine can have."""


# ------------------------------------------------------------------ the words of a command line

def start_flags(argv: list) -> dict:
    """`{flag: its value}` of a command line whose first word is the program: the values of a flag as one text, True for a flag with none; the last of a repeated flag, which is the one an engine reads."""
    return {flag: " ".join(values) if values else True for flag, values in flag_pairs(argv[1:])}


def _section(tree: dict | None, engine: str) -> dict:
    """What `tree` (a `config_patch`) has in the section of `engine`, {} for nothing."""
    node = tree or {}
    for key in arms.config_path(engine):
        node = node.get(key) or {}
    return node


def engine_args(spec: arms.ArmSpec) -> list:
    """The words that the arm adds to the engine's command line (`extra_args` of its engine's section in `config_patch`)."""
    return list(_section(spec.config_patch, spec.engine).get("extra_args") or [])


def engine_env(spec: arms.ArmSpec) -> dict:
    """The variables that the arm gives the engine (`env` of its engine's section in `config_patch`)."""
    return dict(_section(spec.config_patch, spec.engine).get("env") or {})


# ------------------------------------------------------------------ a change

def normal(found: dict, engine: str) -> dict:
    """The change that `found` says for an arm of `engine`: its `options`; its `extra_args`, then the words of `extra_argv` and of its `config_patch`'s section; its `env` and that of the section. The key
    `<engine>` of a knob's `config_patch` is the engine. ChangeError for a `config_patch` that sets anything else: the K/V type of a campaign is not a cure's to change."""
    patch = found.get("config_patch") or {}
    path = arms.config_path(engine)
    for key in path:
        if set(patch) - {key, "<engine>"}:
            raise ChangeError("a config_patch of a cure is of the section %s of the configuration and has only its extra_args and its env: %s" % (".".join(path), ", ".join(sorted(patch))))
        patch = patch.get(key, patch.get("<engine>")) or {}
    other = set(patch) - {"extra_args", "env"}
    if other:
        raise ChangeError("a config_patch of a cure has only the extra_args and the env of its engine, not %s" % ", ".join(sorted(other)))
    change = {"options": copy.deepcopy(found.get("options") or {}), "extra_args": [*(found.get("extra_args") or []), *(found.get("extra_argv") or []), *(patch.get("extra_args") or [])],
              "env": {**(found.get("env") or {}), **(patch.get("env") or {})}}
    return {key: value for key, value in change.items() if value}


def settings(change: dict) -> dict:
    """`{name: value}` of everything that the change sets."""
    return {**dict(flag_pairs(change.get("extra_args") or [])), **(change.get("options") or {}), **(change.get("env") or {})}


def _one_setting(variable: str) -> tuple:
    """The variables that are one setting with this one, itself among them."""
    return next((group for group in ONE_SETTING if variable in group), (variable,))


def choices(change: dict) -> dict:
    """`settings` with one name for what is one setting: two changes that give a name different values cannot be in one arm. The value of variables that are one setting says which of them it is, and a word that is
    one with a start option has the option's name and its number."""
    found = {}
    for name, value in settings(change).items():
        if name in OPTION_WORDS:
            said = " ".join(value)
            name, value = OPTION_WORDS[name], int(said) if said.isdecimal() else said
        group = _one_setting(name)
        found[" or ".join(group)] = value if len(group) == 1 else (name, value)
    return found


def words(change: dict, instead: dict | None = None) -> list:
    """The change in words, one setting after another: `--lookup 3`, `ubatch=1024`, `NAME=1`. `instead` gives the text of the value of some names (`N`, for a ladder's)."""
    instead, found = instead or {}, []
    for name, value in settings(change).items():
        if isinstance(value, tuple):
            found += [name, *([instead[name]] if name in instead else value)]
        else:
            found.append("%s=%s" % (name, instead.get(name, value)))
    return found


def axis(ladder: dict) -> tuple:
    """(`flag`, `option` or `env`, the name) of the setting that a ladder steps along."""
    for kind in KINDS:
        if kind in ladder:
            return kind, ladder[kind]
    raise ChangeError("a ladder names a flag, an option or an env")


def at(change: dict, ladder: dict, value) -> dict:
    """The change with the setting of its ladder at `value`; the change that is given is not changed."""
    kind, name = axis(ladder)
    found = copy.deepcopy(change)
    if kind != "flag":
        key = "options" if kind == "option" else "env"
        return {**found, key: {**(found.get(key) or {}), name: value}}
    listed = [word for flag, values in flag_pairs(found.get("extra_args") or []) for word in (flag, *((value,) if flag == name else values))]
    return {**found, "extra_args": listed if name in listed else [*listed, name, value]}


def value_in(start: dict, ladder: dict):
    """The value that a start (`{"flags", "options", "env"}`, each may be missing) has for the setting of a ladder, None when it sets none."""
    kind, name = axis(ladder)
    return (start.get({"flag": "flags", "option": "options", "env": "env"}[kind]) or {}).get(name)


def chosen(start: dict) -> dict:
    """`choices` of everything that a start (`{"flags", "options", "env"}`, each may be missing) has."""
    words_ = [word for flag, value in (start.get("flags") or {}).items() for word in (flag, *(() if value is True else value.split(" ")))]
    return choices({"extra_args": words_, "options": start.get("options") or {}, "env": start.get("env") or {}})


def held(change: dict, start: dict) -> bool:
    """Whether a start has everything that the change sets, with its values (a value of a flag that is still a placeholder, `{draft_vocab}`, is any value). An empty change is held by none."""
    flags, options, env = start.get("flags") or {}, start.get("options") or {}, start.get("env") or {}
    pairs = flag_pairs(change.get("extra_args") or [])
    return bool(settings(change)) and all(flag in flags and (" ".join(values).startswith("{") or flags[flag] == (" ".join(values) if values else True)) for flag, values in pairs) \
        and all(name in options and options[name] == value for name, value in (change.get("options") or {}).items()) and all(env.get(name) == value for name, value in (change.get("env") or {}).items())


# ------------------------------------------------------------------ an arm with a change

def with_args(spec: arms.ArmSpec, words_: list) -> arms.ArmSpec:
    """The arm with `words_` (flags and their values) among its engine's arguments: a flag that the arm has already takes the new value (an engine reads the last of two, and the arm says what
    it runs), the others stay. The arm that is given is not changed."""
    return with_change(spec, {"extra_args": list(words_)})


def with_change(spec: arms.ArmSpec, change: dict) -> arms.ArmSpec:
    """The arm with a change laid over it: a setting that the arm has already takes the new value (a variable takes the place of those that are one setting with it, and a word that of its start option, or the
    option that of the word), the others stay. The arm that is given is not changed."""
    spec = copy.deepcopy(spec)
    options, words_, env = change.get("options") or {}, change.get("extra_args") or [], change.get("env") or {}
    given = {flag for flag, _ in flag_pairs(words_)}
    replaced = {OPTION_WORDS.get(flag) for flag in given}
    spec = dataclasses.replace(spec, options={**{name: value for name, value in spec.options.items() if name not in replaced}, **copy.deepcopy(options)})
    had = flag_pairs(engine_args(spec))
    kept = [(flag, values) for flag, values in had if flag not in given and OPTION_WORDS.get(flag) not in options]
    if not words_ and not env and kept == had:
        return spec
    patch = spec.config_patch or {}
    node = patch
    for key in arms.config_path(spec.engine):
        node = node.setdefault(key, {})
    if words_ or kept != had:
        node["extra_args"] = [word for flag, values in kept for word in (flag, *values)] + list(words_)
    if env:
        gone = {other for name in env for other in _one_setting(name)}
        node["env"] = {**{name: value for name, value in (node.get("env") or {}).items() if name not in gone}, **env}
    return dataclasses.replace(spec, config_patch=patch)


def of_arm(spec: arms.ArmSpec) -> dict:
    """What the arm says besides its context, as a change."""
    return {"options": {name: value for name, value in spec.options.items() if name != "max_context"}, "extra_args": engine_args(spec), "env": engine_env(spec)}
