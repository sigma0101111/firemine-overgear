"""`adaptercheck`: the check of a bump's final job that the launcher's adapters still fit the engine at the new commit.

Run as a check of the job, `python3 -m overgear.adaptercheck <family> <tree> <bin>` (`bumpfinal.adapter_check`), where `<tree>` is the variant's worktree and `<bin>` the directory
of its binaries (`{tree}` and `{bin}` of `overgear.checks`). It reads the launcher's own files and writes nothing: a build that runs is no proof that the launcher can still
start it, because the adapters (`firemine/engines/`) build the command line and the environment of an engine from what the engine accepted at the pin. Exit code 0: it fits; 1:
something the launcher passes is lost (each is a line that names it); 2: a usage error.

- **`strata` and `strata-q4`.** The adapter writes a run configuration for each model it starts (`<state>/run/<engine>-<model id>.json`), and the engine's Python server turns it
  into the arguments and the environment of the engine program: `engine_args(cfg, exe)` and `child_env(cfg, offline=True)` of `terminal/serve/server.py`. For each run
  configuration of the family's engines (`strata-q4`; `strata` and `strata-inkling`: the engine is the longest name that the file's name begins with, followed by `-`, and the rest
  is the model's id) of a model that the launcher's registry lists and whose files exist (the run directory still holds the configurations of models that were deleted: a
  configuration of any other model is skipped, and the line says so) the check runs the server of the pinned checkout (`trees.FAMILIES[family].checkout`, with the exe of the configuration) and the server of the variant's tree (with the same program from
  `<bin>`) in two subprocesses of the launcher's venv python, which write no bytecode, and compares what they say: the arguments flag by flag (a flag and the words that follow it,
  in the order they are given) and the environment variable by variable, with the path of each side's tree taken out of the values. What the variant's server adds is no
  difference: the adapter sets none of it. What the pinned server passes and the variant's does not, or passes with other words, is a failure that names the flag or the variable
  (a flag that was renamed shows as a dropped one). A family with no run configuration to compare fails: nothing was compared, so nothing was shown.
- **`llama`, `llama-next` and `llama-fm`.** The launch argv of each registered llama model whose files exist (the registry's models whose adopted start, `options["start"]`, names an engine of the family, `llama-vulkan` or `llama-hip`, `llama-next-vulkan` or `llama-next-hip`, `llama-fm-vulkan` or `llama-fm-hip`: the engine,
  and the options it was adopted with) is built by the launcher's own adapter (`LlamaAdapter.build_launch`, from the launcher's configuration with the start's `config_patch` laid over it: the KV
  type and the extra arguments of the engine), and every flag in it must be a flag that `<bin>/llama-server --help` lists. So is the argv of a launch with no options of each engine of this family in the
  configuration, which has the flags every start has, so that an engine with no registered model is still checked. And the variant's table of architectures must have an entry
  for the architecture of every registered llama model (`firemine.llama_arch.read`: `src/llama-arch.cpp`, and for `llama-fm` the table of what overgear wrote, `src/models/fm-archs.def`). A DFlash2 drafter's path is never looked for: only the flags are compared.

The registry is read as the launcher last wrote it and never written: `Registry.list()` classifies again a model whose files changed and writes `registry.json` back, which a check of a
variant must not do (`read_registry`). The values of the options and the environment that llama.cpp reads (`LLAMA_MTP_DRAFT_VOCAB_FILE`, `GGML_CPU_MOE_WILLNEED`) are not checked: `--help` lists flags only."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

from firemine import config as firemine_config
from firemine import engines, llama_arch
from firemine import registry as registry_module
from firemine.jsonstore import JsonStore
from overgear import enginetable, trees

FAMILIES = tuple(enginetable.FAMILIES)
FAMILY_ENGINES = {family: enginetable.of_family(family) for family in FAMILIES}
# Every engine name that begins a run configuration's file name (the Strata ones have one), the longest first: `strata-q4-<id>.json` is strata-q4's, not strata's.
_ENGINE_PREFIXES = sorted((engine.name for engine in enginetable.ENGINES.values() if not engine.backend), key=len, reverse=True)
PROBE_TIMEOUT_S = 120.0
# A word of an argv or a help row that names a flag: one or two dashes and a letter (`-1` and `-` are values).
_FLAG = re.compile(r"--?[A-Za-z][A-Za-z0-9._-]*")
# The program of the probe: the server of the tree whose `terminal` directory is the first argument, with the run configuration and the exe it is given; it writes the arguments and the
# environment as the last line of its output, because importing a server may print. It writes no bytecode: the trees are the launcher's checkout and a variant's, not its own.
_PROBE = """
import json, sys
sys.dont_write_bytecode = True
terminal, config_file, exe = sys.argv[1:4]
sys.path.insert(0, terminal)
with open(config_file, encoding="utf-8") as handle:
    cfg = json.load(handle)
from serve import server
print(json.dumps({"args": server.engine_args(cfg, exe, announce=False), "env": server.child_env(cfg, offline=True)}))
"""


class AdapterError(ValueError):
    """Something the check could not find out, as a sentence: the check fails with it."""


# ------------------------------------------------------------------ flags

def argv_flags(argv: list[str]) -> list[str]:
    """The words of an argv (without the program) that name a flag, in order and with repeats: not the values after them."""
    return [word.partition("=")[0] for word in argv if _FLAG.fullmatch(word.partition("=")[0])]


def help_flags(text: str) -> set[str]:
    """The flags that a `--help` text lists: the first column of each row that begins with a flag (`-ngl,  --gpu-layers, --n-gpu-layers N   text`), the flag and its aliases,
    up to the argument's name. A flag that the text of a row only mentions is not listed."""
    found: set[str] = set()
    for line in text.splitlines():
        if not line.lstrip().startswith("-"):
            continue
        for word in re.split(r"[,\s]+", line.strip()):
            if not _FLAG.fullmatch(word):
                break
            found.add(word)
    return found


# ------------------------------------------------------------------ strata

def _groups(argv: list[str]) -> dict[str, list[tuple[str, ...]]]:
    """An argv as `{flag: [the words after each use of it, ...]}`: the words that come before any flag are the group `""`. A flag given twice has two entries, in order. `--flag=value`
    is the flag `--flag` with the word `value` (the same as `--flag value`): a word is split at its first `=`."""
    found: dict[str, list[tuple[str, ...]]] = {}
    name, words = "", []
    for word in [*argv, None]:
        flag, equals, value = (word or "").partition("=")
        if word is None or _FLAG.fullmatch(flag):
            if name or words:
                found.setdefault(name, []).append(tuple(words))
            name, words = flag if word is not None else None, [value] if equals else []
        else:
            words.append(word)
    return found


def _text(words: tuple[str, ...]) -> str:
    return " ".join(words) or "(no value)"


def compare_args(old: list[str], new: list[str]) -> list[str]:
    """What the pinned server's arguments have and the variant's do not: a line for each flag that is not there (dropped, or renamed) and for each flag whose words differ.
    A flag that only `new` has is nothing."""
    problems = []
    after = _groups(new)
    for flag, uses in _groups(old).items():
        name = flag or "the words before the first flag"
        if flag not in after:
            problems.append(f"the flag {name} ({_text(uses[0])}) is passed by the pinned server and not by the new one: dropped or renamed")
        elif after[flag] != uses:
            problems.append(f"the flag {name} changes: the pinned server passes {'; '.join(_text(use) for use in uses)}, the new one {'; '.join(_text(use) for use in after[flag])}")
    return problems


def compare_env(old: dict, new: dict, old_tree: str, new_tree: str) -> list[str]:
    """What the pinned server's environment has and the variant's does not (a variable that is not there, or has another value, once the path of each side's own tree is
    read as the same word); a variable that only `new` has is nothing."""
    problems = []
    for name, value in old.items():
        if name not in new:
            problems.append(f"the variable {name} is set by the pinned server and not by the new one: dropped or renamed")
        elif str(value).replace(old_tree, "<tree>") != str(new[name]).replace(new_tree, "<tree>"):
            problems.append(f"the variable {name} changes: the pinned server sets {value!r}, the new one {new[name]!r}")
    return problems


def run_config_files(run_dir: str, family: str) -> list[str]:
    """The run configurations of the family's engines in `run_dir`, by name: `<engine>-<model id>.json` for the engines of `FAMILY_ENGINES`. An empty list when there is
    no such directory."""
    try:
        names = sorted(os.listdir(run_dir))
    except OSError:
        return []
    found = []
    for name in names:
        engine = next((each for each in _ENGINE_PREFIXES if name.startswith(each + "-")), None)
        if name.endswith(".json") and engine in FAMILY_ENGINES[family]:
            found.append(os.path.join(run_dir, name))
    return found


def run_config_model(name: str) -> str:
    """The id of the model that the run configuration file `name` is of: what follows the engine's name and its `-`, without `.json`."""
    engine = next(each for each in _ENGINE_PREFIXES if name.startswith(each + "-"))
    return name[len(engine) + 1:-len(".json")]


def read_registry(registry_file: str) -> list[dict]:
    """The entries of the launcher's registry (`<data_dir>/registry.json`) as it last wrote them: read only, no lock and no write. `Registry.list()` classifies a model again when its
    files changed and writes the file back (which would also read the model files and change what the launcher holds): a check of a variant does neither. No file is no model.
    `ValueError` for a file that is not the launcher's registry."""
    models = JsonStore(registry_file, registry_module.SCHEMA_VERSION, {"models": []}).read().get("models")
    if not isinstance(models, list) or not all(isinstance(entry, dict) and isinstance(entry.get("id"), str) for entry in models):
        raise ValueError(f"{registry_file} has no list of models")
    return models


def _why_not(entry: dict) -> str | None:
    """Why the launcher cannot start the registry entry's model, or None when it can: a readable descriptor (no error of the classifier) and every file in place."""
    descriptor = entry.get("descriptor")
    if entry.get("error") or not isinstance(descriptor, dict):
        return "the launcher cannot read the model (its registry entry has an error)"
    gone = [path for path in descriptor.get("files") or [entry.get("path")] if not isinstance(path, str) or not os.path.isfile(path)]
    return f"the model's file {gone[0]} is not there" if gone else None


def installed_models(registry_file: str) -> tuple[dict[str, dict], dict[str, str]]:
    """`({id: entry}, {id: why not})` of the registry's models: the first those that the launcher can start (`_why_not`), the second the others, with the reason."""
    found, left = {}, {}
    for entry in read_registry(registry_file):
        why = _why_not(entry)
        if why:
            left[entry["id"]] = why
        else:
            found[entry["id"]] = entry
    return found, left


def _variant_exe(exe: str, bin_dir: str) -> str:
    """The program of the run configuration, `exe`, as the variant has it: the same program in `bin_dir` (strata-inkling's is in the build's `src/inkling2`)."""
    name = os.path.basename(exe)
    return os.path.join(bin_dir, next((engine.exe for engine in enginetable.ENGINES.values() if os.path.basename(engine.exe) == name), name))


def probe(python: str, root: str, config_file: str, exe: str) -> dict:
    """`{"args", "env"}` of the server of the tree `root` for the run configuration and the program, from a subprocess of `python` run in the tree. `AdapterError` for a tree
    with no server and for one that cannot say (the subprocess's last lines of output)."""
    server = os.path.join(root, "terminal", "serve", "server.py")
    if not os.path.isfile(server):
        raise AdapterError(f"{server} is not a file: the tree has no Strata server")
    try:
        done = subprocess.run([python, "-I", "-c", _PROBE, os.path.join(root, "terminal"), config_file, exe], cwd=root, capture_output=True, text=True,
                              errors="replace", stdin=subprocess.DEVNULL, timeout=PROBE_TIMEOUT_S)
    except OSError as error:
        raise AdapterError(f"cannot run {python} for the server {server}: {error.strerror or error}") from None
    except subprocess.TimeoutExpired:
        raise AdapterError(f"the server {server} did not answer in {PROBE_TIMEOUT_S:g} s") from None
    lines = done.stdout.strip().splitlines()
    try:
        if done.returncode == 0 and lines:
            found = json.loads(lines[-1])
            if isinstance(found.get("args"), list) and isinstance(found.get("env"), dict):
                return found
    except ValueError:
        pass
    last = (done.stderr.strip().splitlines() or lines or ["no output"])[-1]
    raise AdapterError(f"the server {server} cannot say what it passes (exit code {done.returncode}): {last}")


def check_strata(family: str, tree: str, bin_dir: str, python: str, run_dir: str, registry_file: str) -> tuple[list[str], list[str], list[str]]:
    """(the problems, what was compared, what was skipped) of a Strata family: the pinned checkout's server against the variant's, for each run configuration of a model that
    `registry_file` lists and whose files exist; the others are skipped (`<file>: why`) and not read."""
    checkout = trees.FAMILIES[family].checkout
    models, unusable = installed_models(registry_file)
    files, skipped = [], []
    for path in run_config_files(run_dir, family):
        name, model = os.path.basename(path), run_config_model(os.path.basename(path))
        if model in models:
            files.append(path)
        else:
            skipped.append(f"{name}: " + (unusable[model] if model in unusable else f"the registry lists no model {model}"))
    if not files:
        return [f"no run configuration of {', '.join(FAMILY_ENGINES[family])} in {run_dir}{' of a model that is registered with its files in place' if skipped else ''}: nothing was "
                "compared, so nothing was shown (start a model of the family once, so that the launcher writes one)"], [], skipped
    problems, compared = [], []
    for path in files:
        name = os.path.basename(path)
        try:
            with open(path, encoding="utf-8") as handle:
                exe = json.load(handle)["exe"]
            if not isinstance(exe, str) or not exe:
                raise ValueError("`exe` is not a program")
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"{name}: cannot be read as a run configuration: {error}")
            continue
        new_exe = _variant_exe(exe, bin_dir)
        if not os.path.isfile(new_exe):
            problems.append(f"{name}: the variant has no {os.path.basename(exe)} at {new_exe}")
            continue
        try:
            old, new = probe(python, checkout, path, exe), probe(python, tree, path, new_exe)
        except AdapterError as error:
            problems.append(f"{name}: {error}")
            continue
        found = compare_args(old["args"], new["args"]) + compare_env(old["env"], new["env"], checkout, tree)
        problems += [f"{name}: {line}" for line in found]
        compared.append(name)
    return problems, compared, skipped


# ------------------------------------------------------------------ llama

def llama_models(registry_file: str, family: str) -> tuple[list[dict], list[str]]:
    """(the registered models that the launcher runs on the llama.cpp of `family`, what was skipped): those whose adopted start (`options["start"]`) names an engine of the family
    (`FAMILY_ENGINES`) and that the launcher can start (`_why_not`: a readable descriptor, the files in place); one whose files are gone is skipped (`model <id>: why`). A model
    of the other llama.cpp is not this build's to check: it runs on the other one."""
    found, skipped = [], []
    for entry in read_registry(registry_file):
        start = (entry.get("options") or {}).get("start")
        if isinstance(start, dict) and start.get("engine") in FAMILY_ENGINES[family]:
            why = _why_not(entry)
            if why:
                skipped.append(f"model {entry['id']}: {why}")
            else:
                found.append(entry)
    return found, skipped


def _start_adapter(config: dict, start: dict):
    """The adapter that the launcher starts the adopted `start` with, as `httpd.App.start_plan` makes it: from `config` with what it does not hold of the start's `config_patch` laid over it. ValueError or
    TypeError for a patch that the launcher refuses."""
    patch = start.get("config_patch")
    firemine_config.engine_patch(start["engine"], patch)
    return engines.from_config(firemine_config.patch_config(config, firemine_config.unheld_patch(config, patch) or {}))[start["engine"]]


def _launch_argv(adapter, model: dict, options: dict) -> list[str]:
    """The launch argv of `adapter` (a `LlamaAdapter`) for the model with the options, without the program. A drafter file is a path the adapter looks for in the models'
    directories: the flags do not depend on it, so a stand-in is given."""
    adapter.draft_model = lambda descriptor, kind: ({"path": "drafter.gguf"}, None)
    return adapter.build_launch(model, adapter.check_options(options), adapter.port_base).argv[1:]


def launches(config: dict, models: list[dict], family: str) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """([(who, the flags of its launch argv)], the problems): for each engine of the family in the configuration, a launch with no options (`<engine>'s own flags`), and for each
    model its own, with the options and the `config_patch` it was adopted with."""
    adapters = {name: adapter for name, adapter in engines.from_config(config).items() if name in FAMILY_ENGINES[family]}
    found, problems = [], []
    model = {"id": "model", "path": "/m/model.gguf", "descriptor": {}}
    for name, adapter in adapters.items():
        found.append((f"the flags every start of {name} has", argv_flags(_launch_argv(adapter, model, {}))))
    for entry in models:
        start = entry["options"]["start"]
        who = f"model {entry['id']} ({start['engine']})"
        if start["engine"] not in adapters:
            problems.append(f"{who}: the configuration has no llama.{start['engine']}")
            continue
        try:
            argv = _launch_argv(_start_adapter(config, start), {"id": entry["id"], "path": entry["path"], "descriptor": entry["descriptor"]}, dict(start.get("options") or {}))
        except (ValueError, TypeError, OSError) as error:
            problems.append(f"{who}: the launcher cannot build its launch ({error})")
            continue
        found.append((who, argv_flags(argv)))
    return found, problems


def _architectures(tree: str) -> tuple[str, set[str]]:
    """(the file of the tree that holds the table of architectures, the names in it): what the build of the tree reads (`llama_arch.read`); `AdapterError` for a file that is not there or names none."""
    try:
        path, names = llama_arch.read(tree)
    except OSError as error:
        raise AdapterError(f"cannot read {error.filename}: {error.strerror or error}") from None
    except ValueError as error:
        raise AdapterError(str(error)) from None
    return os.path.relpath(path, tree), set(names)


def _server_help(bin_dir: str) -> str:
    server = os.path.join(bin_dir, "llama-server")
    try:
        done = subprocess.run([server, "--help"], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=PROBE_TIMEOUT_S)
    except OSError as error:
        raise AdapterError(f"cannot run {server} --help: {error.strerror or error}") from None
    except subprocess.TimeoutExpired:
        raise AdapterError(f"{server} --help did not answer in {PROBE_TIMEOUT_S:g} s") from None
    if done.returncode:
        raise AdapterError(f"{server} --help exited {done.returncode}")
    return done.stdout + done.stderr


def check_llama(tree: str, bin_dir: str, config: dict, registry_file: str, family: str) -> tuple[list[str], list[str], list[str]]:
    """(the problems, what was checked, what was skipped) of the llama.cpp of `family`: every flag of every launch of its engines in `bin_dir`'s `llama-server --help`, and the
    architecture of every registered model that runs on them in the tree's table of architectures (`_architectures`)."""
    models, skipped = llama_models(registry_file, family)
    problems = []
    wanted, refused = launches(config, models, family)
    problems += refused
    try:
        listed = help_flags(_server_help(bin_dir))
    except AdapterError as error:
        return [*problems, str(error)], [], skipped
    missing: dict[str, list[str]] = {}
    for who, flags in wanted:
        for flag in dict.fromkeys(flags):
            if flag not in listed:
                missing.setdefault(flag, []).append(who)
    problems += [f"`llama-server --help` does not list the flag {flag}, which the launcher passes: {'; '.join(who)}" for flag, who in missing.items()]
    try:
        table, names = _architectures(tree)
    except AdapterError as error:
        return [*problems, str(error)], [], skipped
    for entry in models:
        arch = (entry["descriptor"] or {}).get("arch")
        if arch not in names:
            problems.append(f"{table} of the new commit has no entry for the architecture {arch} of model {entry['id']}")
    return problems, [f"{who}: {len(flags)} flags" for who, flags in wanted] + [f"model {entry['id']}: architecture {entry['descriptor'].get('arch')}" for entry in models], skipped


# ------------------------------------------------------------------ the command

def main(argv: list[str] | None = None, config: dict | None = None, run_dir: str | None = None, registry_file: str | None = None) -> int:
    """The check: prints what it found, one line each (`checked ...`, `skipped ...`, the problems), and returns the exit code (0 fits, 1 not). `config` is the launcher's
    configuration (`firemine.config.load`: the venv python of the family, the engines of llama.cpp, the state and the data directories), `run_dir` the directory of the launcher's run
    configurations (`<state_dir>/run`) and `registry_file` the launcher's registry (`<data_dir>/registry.json`): each is the launcher's own when it is not given, and each is read
    only. The arguments of the command line are the family, the variant's tree and the directory of its binaries; a mistake of them is `SystemExit` 2, as argparse has it."""
    parser = argparse.ArgumentParser(prog="python3 -m overgear.adaptercheck", description="check that the launcher's adapters fit the engine of a variant (read only)")
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("tree", help="the variant's worktree ({tree})")
    parser.add_argument("bin", help="the directory of the variant's binaries ({bin})")
    args = parser.parse_args(argv)
    config = firemine_config.load() if config is None else config
    try:
        registry_file = registry_file or os.path.join(config["data_dir"], "registry.json")
        if trees.is_llama(args.family):
            problems, checked, skipped = check_llama(args.tree, args.bin, config, registry_file, args.family)
        else:
            python = config[args.family.replace("-", "_")]["python"]
            problems, checked, skipped = check_strata(args.family, args.tree, args.bin, python, run_dir or os.path.join(config["state_dir"], "run"), registry_file)
    except (OSError, ValueError, KeyError) as error:
        problems, checked, skipped = [f"the check cannot run: {error.__class__.__name__}: {error}"], [], []
    for line in skipped:
        print(f"skipped {line}")
    for line in problems:
        print(line)
    if problems:
        print(f"adapter check of {args.family} FAILED: {len(problems)} problem{'s' if len(problems) != 1 else ''}")
        return 1
    for line in checked:
        print(f"checked {line}")
    print(f"adapter check of {args.family} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
