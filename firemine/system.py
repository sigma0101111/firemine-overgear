"""The system under the engines: its versions, and the engines that an update of it has broken.

An engine is a program linked with the libraries of the day it was built, and for most a Python environment whose packages lie in a folder named after one version of Python. An
update replaces both under it: every file of the engine is still there, so it is built, and its start fails after minutes with the name of a module or of a library. `Health` looks at
each engine without starting it (`EngineAdapter.needs`): its own Python is asked which packages of its list are installed, the loader which libraries of its program it does not find.
The launcher refuses such a start and says in Italian what is missing (`App.engine_problems`; docs/multi-engine.md, "An engine that lost a part").

What was missing while an engine served is no fault: the lists are upstream's, and name what the server never loads. So every good start is recorded in <state>/system.json
(`Health.remember`), with what was there, what was not, and the versions of the system it started on.

`python3 -m firemine.system missing <python> <list>...` asks the same question of an environment that a build script has just made (scripts/build-place.sh).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time

from . import hardware
from .engines.base import executable
from .jsonstore import JsonStore, StoreError

SCHEMA_VERSION = 1
ASK_TIMEOUT_S = 20  # the Python of an engine answers in 0.1 s, the loader in 0.2 s (2026-12-22)
INSTALLED = os.path.join("var", "lib", "pacman", "local")  # under the root: one folder for each package of the system, <name>-<version>-<release>
UPDATING = os.path.join("var", "lib", "pacman", "db.lck")  # under the root: there as long as pacman changes the packages
NAMES = {"kernel": "Linux", "mesa": "Mesa", "rocm": "ROCm", "python": "Python"}
# the versions of Linux on which this card was reported to stop responding (CachyOS, 2026-11-08; the comment of `firmware` in scripts/gpu-stability.sh)
REPORTED_KERNELS = ("7.3.0", "7.3.1")
MAKES = {"comfyui": "delle immagini e dei filmati", "sdcpp": "dei filmati"}  # an engine that no model names by an adopted start is known by what it makes

# What the Python of an engine runs to say what it has of the requirement files it is given: [[the names that are installed], [the names that are not]]. That Python may be another
# version than the launcher's, so the markers are judged there. Nothing is imported and no version is compared. An option, a path and an address name no package, and a line whose
# marker is neither of the two forms that are judged here is skipped: what is not asked refuses no engine.
ASK = r"""
import importlib.metadata, json, operator, re, sys
COMPARE = {"<": operator.lt, "<=": operator.le, "==": operator.eq, "!=": operator.ne, ">=": operator.ge, ">": operator.gt}
found, missing = [], []
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as stream:
        lines = stream.read().replace("\\\n", " ").splitlines()
    for line in lines:
        text, _, marker = re.sub(r"(^|\s)#.*", "", line).partition(";")
        named = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*($|[<>=!~(@\[])", text)
        version = re.fullmatch(r"\s*python_version\s*(<=|>=|==|!=|<|>)\s*[\"'](\d+)\.(\d+)[\"']\s*", marker)
        platform = re.fullmatch(r"\s*sys_platform\s*==\s*[\"'](\w+)[\"']\s*", marker)
        if version:
            wanted = COMPARE[version[1]](sys.version_info[:2], (int(version[2]), int(version[3])))
        else:
            wanted = platform[1] == sys.platform if platform else not marker.strip()
        name = re.sub(r"[-_.]+", "-", named[1]).lower() if named else None
        if not name or not wanted or name in found or name in missing:
            continue
        try:
            importlib.metadata.version(name)
            found.append(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
print(json.dumps([found, missing]))
"""


# ------------------------------------------------------------ the versions

def fingerprint(root: str = "/", rocm_path: str = "/opt/rocm") -> dict:
    """The versions of what every engine stands on, each a string, or None when it is not there."""
    try:
        with open(os.path.join(root, "proc", "sys", "kernel", "osrelease"), encoding="utf-8") as stream:
            kernel = stream.read().strip()
    except OSError:
        kernel = None
    try:
        installed = os.listdir(os.path.join(root, INSTALLED))
    except OSError:
        installed = []
    return {"kernel": kernel, "mesa": _version(installed, "vulkan-radeon"), "rocm": hardware.rocm_version(root, rocm_path), "python": _version(installed, "python")}


def _version(installed: list, package: str) -> str | None:
    """The version of `package` among the folders of the package database, without the epoch (`3:26.2.4`), which only orders the releases of a package."""
    for folder in installed:
        name, *version = folder.rsplit("-", 2)
        if name == package and len(version) == 2:
            return version[0].rpartition(":")[2]
    return None


def changes(before: dict, now: dict) -> list:
    """What the user reads of two fingerprints that differ; a version that is not known in one of them is no change."""
    return ["%s da %s a %s" % (name, before[key], now[key]) for key, name in NAMES.items() if before.get(key) and now.get(key) and before[key] != now[key]]


# ------------------------------------------------------------ the sentences

def _and(words: list) -> str:
    """`a`, `a e b`, `a, b e c`."""
    return " e ".join(filter(None, (", ".join(words[:-1]), words[-1])))


def _first(names: list, other: str, others: str) -> str:
    """Up to three names; of more the first three and how many are left, in the gender of `other` and `others`."""
    left = len(names) - 3
    return _and(names if left <= 0 else names[:3] + [other if left == 1 else "%s %d" % (others, left)])


def whose(engine: str, models: list) -> str:
    """The engine as the user knows it, after "Il motore": by the names of the `models` that start on it, else by what it makes, else by its own name."""
    if engine in MAKES:
        return MAKES[engine]
    if not models:
        return engine
    return "di " + _and(models if len(models) <= 3 else models[:2] + ["altri %d modelli" % (len(models) - 2)])


def sentence(whose: str, problem: dict) -> str:
    """What the user reads of a problem of `Health.problems`."""
    names, one = problem["names"], len(problem["names"]) == 1
    if problem["part"] == "python":
        lost = "manca il suo ambiente Python"
    elif problem["part"] == "packages":
        lost = "al suo ambiente Python " + ("manca il pacchetto " if one else "mancano i pacchetti ") + _first(names, "un altro", "altri")
    else:
        lost = ("manca la libreria " if one else "mancano le librerie ") + _first(names, "un'altra", "altre")
    return "Il motore %s non parte%s: %s." % (whose, " dopo l'aggiornamento" if problem["changed"] else "", lost)


# ------------------------------------------------------------ the look at an engine

def packages(python: str, lists: list, run=subprocess.run) -> tuple | None:
    """(the packages of the requirement files `lists` that the environment of `python` has, those that it lacks), or None when it gives no such answer."""
    try:
        answer = json.loads(run([python, "-I", "-c", ASK, *lists], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=ASK_TIMEOUT_S).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not isinstance(answer, list) or len(answer) != 2 or not all(isinstance(names, list) for names in answer):
        return None
    return tuple(answer)


def libraries(program: str, library_path: str = "", run=subprocess.run) -> list:
    """The libraries that the loader does not find for `program`, with this LD_LIBRARY_PATH: none for a script, nor when `ldd` cannot say."""
    try:
        with open(program, "rb") as stream:
            if stream.read(4) != b"\x7fELF":
                return []
        said = run(["ldd", program], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=ASK_TIMEOUT_S, env={**os.environ, "LD_LIBRARY_PATH": library_path}).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    return list(dict.fromkeys(line.split("=>")[0].strip() for line in said.splitlines() if line.rstrip().endswith("=> not found")))


def _stamp(path: str) -> tuple | None:
    """What is another once the file, or the list of the folder, at `path` has changed."""
    try:
        found = os.stat(path)
    except OSError:
        return None
    return os.path.realpath(path), found.st_ino, found.st_size, found.st_mtime_ns


def _lost(look: dict, start: dict) -> tuple | None:
    """(part, names) that keep an engine from starting, or None: what `look` does not find now, against the record of its last good `start` ({} without one)."""
    without = start.get("missing", [])  # it was ready without them
    if not look["python"] or (not look["found"] and set(look["missing"]) - set(without)):
        return "python", []
    gone = [name for name in look["missing"] if name in start.get("found", [])]
    if gone:
        return "packages", gone
    gone = [name for name in look["libraries"] if name not in without]
    return ("libraries", gone) if gone else None


class Health:
    """Which engines of `adapters` (by name) the system as it is now does not let start, and the record of the last good start of each.

    An engine is looked at again only when something of it has changed: its program, its Python, its lists, the packages of its environment or those of the system, and when an update of
    the system has ended. The looks are shared by every App of the process: overgear makes one for each arm that it judges."""

    _looks: dict = {}  # what was looked at -> (how it was then, what was found)
    _looking = threading.Lock()

    def __init__(self, state_dir: str, adapters: dict, root: str = "/", rocm_path: str = "/opt/rocm", run=subprocess.run):
        self._adapters, self._root, self._rocm_path, self._run = adapters, root, rocm_path, run
        self._store = JsonStore(os.path.join(state_dir, "system.json"), SCHEMA_VERSION, {"engines": {}})

    def problems(self) -> dict:
        """{engine: {"part": "python" | "packages" | "libraries", "names": what is missing of it, "changed": `changes` since its last good start}} of the engines that cannot start.
        `python` is the whole environment, and has no names."""
        started, now, out = self._started(), None, {}
        for engine in self._adapters:
            look, start = self._look(engine), started.get(engine, {})
            lost = _lost(look, start) if look else None
            if lost:
                now = now or fingerprint(self._root, self._rocm_path)
                out[engine] = {"part": lost[0], "names": lost[1], "changed": changes(start, now)}
        return out

    def remember(self, engine: str) -> None:
        """Record that `engine` has become ready on the system as it is now, and what of its needs was there: from here on only that can be lost."""
        look = self._look(engine) or {"found": [], "missing": [], "libraries": []}
        start = {"at": time.time(), **fingerprint(self._root, self._rocm_path), "found": look["found"], "missing": look["missing"] + look["libraries"]}
        with self._store.update() as data:
            data["engines"][engine] = start

    def kernel_news(self) -> str | None:
        """What the user reads while no engine has become ready on the Linux that runs; None when one has, or when none ever has."""
        now = fingerprint(self._root, self._rocm_path)["kernel"]
        kernels = [start["kernel"] for start in sorted(self._started().values(), key=lambda start: start["at"]) if start["kernel"]]
        if now is None or not kernels or now in kernels:
            return None
        return ("Linux è passato da %s a %s. Se la scheda video si blocca, al riavvio scegli il sistema di prima nel menu di avvio, sotto «Snapshots»." % (kernels[-1], now)
                + (" Di questa versione è stato segnalato che blocca questa scheda." if now.split("-")[0] in REPORTED_KERNELS else ""))

    def news(self, alarms: list) -> list:
        """Those of `alarms` (`httpd.App.alarms`) that were not there at the last call, which the file remembers: a restart of the launcher repeats nothing, and one that went away and came back is news again."""
        now = [[alarm["code"], alarm["about"]] for alarm in alarms]
        told = self._store.read().get("told", [])
        if told != now:
            with self._store.update() as data:
                data["told"] = now
        return [alarm for alarm, pair in zip(alarms, now) if pair not in told]

    def _started(self) -> dict:
        """The last good start of each engine; nothing when the record cannot be read, and then a missing package refuses no engine."""
        try:
            return self._store.read()["engines"]
        except (OSError, StoreError):
            return {}

    def _look(self, engine: str) -> dict | None:
        """What is there of the needs of `engine`: {"python": whether it can be executed, "found" and "missing": the packages of its lists, "libraries": those of its program that the
        loader does not find}. None for an engine that is not there, which is not built: it has no program, or, when it has none of its own (ComfyUI), no list of its checkout."""
        adapter = self._adapters[engine]
        needs = adapter.needs()
        if not needs:
            return None
        program, python = needs["program"], needs["python"]
        lists = [path for path in needs["requirements"] if os.path.isfile(path)]
        if not (lists if program is None else executable(program)):
            return None
        # Of the engine's own variables only the one that leads the loader to a library (None removes it): no other is handed on, for nothing here is the engine, and a variable
        # may make any program write (overgear's recorder of a profile is an LD_PRELOAD that empties the record it is given as soon as it is loaded).
        library_path = adapter.env.get("LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH")) or ""
        # The lock of an update too: pacman makes the folder of a package before it unpacks its files, so what a look does not find in between may be there a moment later.
        watched = [path for path in (program, python) if path] + needs["requirements"] + [os.path.join(self._root, path) for path in (INSTALLED, UPDATING)]
        if python:
            watched += sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(os.path.dirname(python))), "lib", "python*", "site-packages")))
        looked_at = (program, python, *needs["requirements"], library_path)
        as_it_is = [_stamp(path) for path in watched]
        with self._looking:
            kept = self._looks.get(looked_at)
            if kept is None or kept[0] != as_it_is:
                runs = python is None or executable(python)
                found, missing = (packages(python, lists, self._run) if python and runs and lists else None) or ([], [])
                look = {"python": runs, "found": found, "missing": missing, "libraries": libraries(program, library_path, self._run) if program else []}
                kept = self._looks[looked_at] = as_it_is, look
            return kept[1]


def main(argv: list | None = None) -> int:
    """Print the packages of the requirement files that a Python does not have, one a line: 0 when it has them all, 1 when it lacks one, 2 when it does not say, and for a mistake in the command line."""
    parser = argparse.ArgumentParser(prog="python3 -m firemine.system", description="Print the packages of the requirement files that a Python does not have, one a line.")
    parser.add_argument("command", choices=["missing"])
    parser.add_argument("python", help="the Python of the environment")
    parser.add_argument("lists", metavar="list", nargs="+", help="a requirements file")
    args = parser.parse_args(argv)
    answer = packages(args.python, args.lists)
    if answer is None:
        print("system: %s does not say which packages it has" % args.python, file=sys.stderr)
        return 2
    for name in answer[1]:
        print(name)
    return 1 if answer[1] else 0


if __name__ == "__main__":
    sys.exit(main())
