"""`variants`: engines built from a tree, the engines an arm may run in place of the pinned ones.

A variant is a tree of `overgear.trees` (the pinned source, firemine's patches and a job's change) built by the family's own build script
(`scripts/build-llama.sh`, `build-llama-next.sh`, `build-llama-fm.sh`, `build-strata.sh`, `build-strata-q4.sh`: `--tree DIR --out DIR`), so that it is built with exactly the flags of
the pinned engine and only the source differs. Its directory holds three things:

- `VARIANT.json`: `id`, `family`, `flavour` (llama.cpp's backend, `null` for Strata), `tree` (what `trees.make_tree` returned),
  `diff_sha256` (the change over the tree's base commit), `build_argv`, `built` (when), `binaries`, `sha256` (the identity below) and `cache`
  (what ccache found in this build: `{"hits", "misses", "other"}`, the compiles that were found in the cache, compiled, and neither; `null` when ccache did not run);
- `build.log`: everything the build script printed;
- `build/`: the build directory. The binaries name it in their RUNPATH, so a variant is built where it stays and is never moved.

`overgear.leftovers` takes the tree and `build/` of a variant that nobody uses any more. The record stays, with `cleaned` (when) and `change`: `CHANGE_FILE`, the file beside it with what the tree changed over
its base commit, or `null` for a variant that had no tree. `load` refuses it.

`binaries` is `server_bin` and `test_backend_ops` (`null` unless the build was asked for tests) for llama.cpp (the families `llama`,
`llama-next` and `llama-fm`: `trees.is_llama`), `exe` (the `strata` or `strata-q4` engine) and `server` (the `terminal/serve/server.py` of the tree) for Strata, and `inkling_exe`
(`strata-inkling`) when the tree is a `strata` one and the build made it: the `strata` family builds the two engines, and the arm takes the one of its engine.

The identity of a variant is what `load` checks before an arm may run it. llama.cpp's executables load `libggml*.so` and `libllama*.so`
through their RUNPATH, so hashing `llama-server` alone could not tell a variant from the pinned build: the identity covers every regular
file of the directory of `server_bin`. Strata's engines link their libraries statically, but they are run by the Python server of the variant's tree
(`arms._apply_variant` takes the tree as the engine's `root`), which rewrites the engine's command line and answers the requests: two variants with one executable and
another `server.py` are two engines. The identity of a Strata variant is therefore `name\\0sha256\\n` lines, sorted, of the `exe`, the `inkling_exe` when the build
made it, and the `server`: the sha256 over the Python files of the tree's `terminal/serve` (`server_sha256`, the digest that an arm's record has as `server_sha256`).
An identity of `binaries` without a `server` is the executable's alone (the launcher's pinned engine, which an arm hashes before it knows a tree); `load` refuses the record of
a Strata variant that names none, because it cannot tell its server from another.

A tree of firemine's own source (`trees.OWN`) has a variant too, so that a job that corrects it is built, checked and refused after an edit as any other. Nothing is compiled there: its build is
`python3 -m overgear.selfcheck compile`, run from this repository (the tree's own copy never judges the tree), its `binaries` are the `tree` and the `commit` it is based on, which are no files,
and its identity is the sha256 of that commit and of `trees.diff`. No arm runs it: it is no engine.

A code job's variant (id `c<N>`) has its tree in `<lab>/code/c<N>/tree` and itself in `<lab>/code/c<N>/variant`, any other one its tree in `<lab>/variants/<id>/tree` and itself
in `<lab>/variants/<id>/variant`: the lab is `paths.lab_root()`. The two layouts are the same on purpose (`tree_dir`, `variant_dir`): ccache hashes a compile with the paths under its base
directory made relative to the build directory, so two trees hit each other's objects only when the build is in the same place relative to the tree, and a base and a job
built in two layouts would never share one. A second build into the same directory keeps `build/`, so it is incremental; its record is removed first, so a build
that fails leaves no `VARIANT.json` that describes binaries it half replaced.

`pinned_stamp` is the same check for the launcher's own build, the one an arm runs when it names no variant: the build script wrote what it was made from beside the build
(`firemine/build_stamp.py`), and an engine whose stamp is missing, older than its files or not the repository's pin and patches is not provably the pin and the patches."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime

from firemine import build_stamp
from overgear import enginetable, fsio, gate, paths, trees
from overgear.fsio import sha256_of as _sha256_of

# llama.cpp's backends: the build script's `--backend`.
FLAVOURS = ("vulkan", "hip")
VARIANT_ID = re.compile(r"[a-z0-9][a-z0-9.-]*")
_CODE_ID = re.compile(r"c[0-9]+")
# How many lines of the build log a failed build puts in its message.
LOG_TAIL_LINES = 40
# Memory a compile job may need (the brain may hold 50 GiB of the 64 while a driver builds).
GIB_PER_JOB = 2
# The programs of a Strata build, as the record of a variant names them (`enginetable.Engine.record_key`).
STRATA_KEYS = tuple(dict.fromkeys(engine.record_key for engine in enginetable.ENGINES.values() if not engine.backend))
# The Python server that runs a Strata engine, in the tree of a variant and in the checkout of the pinned engine. It is code that the engine's behaviour depends on (the prompt it renders, the requests it
# refuses), so a variant names it and its identity covers it: strata-nemochonk's every file of the tree's `terminal/` directory, the others' the server's own (`server_sha256`).
STRATA_SERVER = os.path.join("terminal", "serve", "server.py")
# The file of ccache's own log that a tree build writes beside its binaries (`scripts/build-*.sh --tree`, relative to the build directory).
CCACHE_LOG = "ccache.log"
# What the tree of a cleaned variant changed over its base commit (`git diff --binary`), beside its record: `overgear.leftovers` writes it before the tree goes.
CHANGE_FILE = "change.patch"


class VariantError(ValueError):
    pass


class NotAsPinned(VariantError):
    """The launcher's own build of an engine is not what its build script would make now (`pinned_stamp`). `fault` says how: `unknown` (nothing true says what it was built from), `pin` or `patches`."""

    def __init__(self, text: str, fault: str):
        super().__init__(text)
        self.fault = fault


def _check_id(variant_id) -> str:
    if not isinstance(variant_id, str) or not VARIANT_ID.fullmatch(variant_id):
        raise VariantError(f"variant id {variant_id!r} is not [a-z0-9][a-z0-9.-]*")
    return variant_id


def _home(variant_id: str) -> str:
    """The directory of a variant's tree and of the directory of the variant itself: `<lab>/code/c<N>` for a code job's (`c<N>`), `<lab>/variants/<id>` for any other."""
    _check_id(variant_id)
    lab = paths.lab_root()
    return os.path.join(lab, "code", variant_id) if _CODE_ID.fullmatch(variant_id) else os.path.join(lab, "variants", variant_id)


def variant_dir(variant_id: str) -> str:
    """Where the variant of `variant_id` is (`VARIANT.json`, `build.log`, `build/`): `<home>/variant`, the home being `<lab>/code/c<N>` for a code job's (`c<N>`) and
    `<lab>/variants/<id>` for any other."""
    return os.path.join(_home(variant_id), "variant")


def build_dir(variant_id: str) -> str:
    """The build directory of the variant `variant_id`: where its build script put the objects and the binaries."""
    return os.path.join(variant_dir(variant_id), "build")


def tree_dir(variant_id: str) -> str:
    """Where the tree of the variant of `variant_id` is made: `<home>/tree`, beside `variant/`. The build is then always in `<home>/variant/build`, two directories under the
    home as the tree is one, whichever the variant, which is what lets ccache find the objects of one tree in another's build (the module's text says why)."""
    return os.path.join(_home(variant_id), "tree")


def build_jobs(root: str = "/") -> int:
    """`max(1, min(cores, MemAvailable GiB // 2))`: two GiB per compile job."""
    available = gate.meminfo(root)["mem_available"]
    return max(1, min(os.cpu_count() or 1, available // (GIB_PER_JOB * gate.GIB)))


def _digest_lines(files: dict[str, str]) -> str:
    """sha256 over the sorted `name\\0sha256\\n` lines of `files` (name -> sha256)."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(os.fsencode(name) + b"\0" + files[name].encode("ascii") + b"\n")
    return digest.hexdigest()


def _tree_sha256(directory: str) -> str:
    """sha256 over the sorted `relative path\\0sha256\\n` lines of every file under `directory`, bytecode caches left out."""
    found = {}
    for root, names, files in os.walk(directory):
        names[:] = sorted(name for name in names if name != "__pycache__")
        for name in files:
            if not name.endswith(".pyc"):
                path = os.path.join(root, name)
                found[os.path.relpath(path, directory)] = _sha256_of(path)
    return _digest_lines(found)


def server_sha256(root: str) -> str | None:
    """The sha256 over the `*.py` files of `<root>/terminal/serve` of a Strata tree, the checkout of upstream's Python server or the tree of a variant: the server rewrites the
    engine's command line and answers the requests, so two engines that ran different server code are not one configuration whatever their binaries say. The files of the
    server's own tests (`test_*.py`) and the bytecode caches are left out. `None` for a tree with no such directory or no Python file in it. This is the digest an arm
    records as `server_sha256` (`overgear.arms.server_sha256`), and the one a Strata variant's identity holds."""
    base = os.path.join(root, "terminal", "serve")
    files = {}
    try:
        for folder, folders, names in os.walk(base):
            folders[:] = [name for name in folders if name != "__pycache__"]
            for name in names:
                if name.endswith(".py") and not name.startswith("test_"):
                    path = os.path.join(folder, name)
                    files[os.path.relpath(path, base)] = _sha256_of(path)
    except OSError:
        return None
    return _digest_lines(files) if files else None


def identity(family: str, binaries: dict) -> str:
    """The identity of a built variant, as the module's docstring says. A missing file is an `OSError`, a tree of firemine that is gone a `trees.TreeError`."""
    if trees.is_own(family):
        change = trees.diff(binaries["tree"], binaries["commit"])
        return hashlib.sha256((binaries["commit"] + "\0" + change).encode("utf-8", "surrogateescape")).hexdigest()
    if trees.is_llama(family):
        server = binaries.get("server_bin")
        if not server:
            raise VariantError(f"a {family} variant has no server_bin")
        found = {}
        with os.scandir(os.path.dirname(server)) as entries:
            for entry in entries:
                if entry.is_file():
                    found[entry.name] = _sha256_of(entry.path)
        if os.path.basename(server) not in found:
            raise VariantError(f"{server} is not a file")
        return _digest_lines(found)
    if family == "strata-nemochonk":
        if not binaries.get("exe") or not binaries.get("server"):
            raise VariantError(f"a {family} variant has no exe or no server")
        return _digest_lines({"exe": _sha256_of(binaries["exe"]), "terminal": _tree_sha256(os.path.dirname(os.path.dirname(binaries["server"])))})
    if family in trees.FAMILIES:
        if not binaries.get("exe"):
            raise VariantError(f"a {family} variant has no exe")
        engines = {key: _sha256_of(binaries[key]) for key in STRATA_KEYS if binaries.get(key)}
        if binaries.get("server"):
            found = server_sha256(os.path.dirname(os.path.dirname(os.path.dirname(binaries["server"]))))
            if found is None:
                raise VariantError(f"{binaries['server']} has no Python server around it ({os.path.join('terminal', 'serve')}/*.py)")
            engines["server"] = found
        return engines["exe"] if len(engines) == 1 else _digest_lines(engines)
    raise VariantError(f"unknown engine family {family!r}")


def _binaries(family: str, directory: str, tests: bool, tree: dict) -> dict:
    """Where the build script leaves the binaries of `family` in `<directory>/build`; the ones it must have made are checked by `build`. A Strata family's
    are its executables and the `server.py` of the tree that was built (the Python server runs from the tree, not from the build); firemine's own are no files (`trees.OWN`)."""
    if trees.is_own(family):
        return {"tree": tree["dest"], "commit": tree["base_commit"]}
    build = os.path.join(directory, "build")
    if trees.is_llama(family):
        return {"server_bin": os.path.join(build, "bin", "llama-server"),
                "test_backend_ops": os.path.join(build, "bin", "test-backend-ops") if tests else None}
    engines = [enginetable.ENGINES[name] for name in enginetable.of_family(family)]
    found = {"exe": os.path.join(build, engines[0].exe if engines else "strata")}  # a family that the table does not have is one that a test made up
    if engines:
        found["server"] = os.path.join(tree["dest"], STRATA_SERVER)
    for engine in engines[1:]:
        if os.path.isfile(os.path.join(build, engine.exe)):
            found[engine.record_key] = os.path.join(build, engine.exe)
    return found


def cache_counts(path: str) -> dict | None:
    """What ccache's own log of a build says (`CCACHE_STATSLOG`, `<build>/ccache.log`: a line `# <source file>` for each compile and then the counters ccache raised for it): `{"hits",
    "misses", "other"}`, the compiles that were found in the cache (`direct_cache_hit` or `preprocessed_cache_hit`), those that were compiled and stored (`cache_miss`) and the rest
    (a call ccache could not cache, such as a link). `None` when there is no log: ccache was not there, or the build script is not one of the family's."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    records, current = [], None
    for line in lines:
        if line.startswith("# "):
            current = set()
            records.append(current)
        elif current is not None and line.strip():
            current.add(line.strip())
    hits = sum(1 for counters in records if counters & {"direct_cache_hit", "preprocessed_cache_hit"})
    misses = sum(1 for counters in records if not counters & {"direct_cache_hit", "preprocessed_cache_hit"} and "cache_miss" in counters)
    return {"hits": hits, "misses": misses, "other": len(records) - hits - misses}


def _log_tail(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return "\n".join(handle.read().splitlines()[-LOG_TAIL_LINES:])
    except OSError as error:
        return f"(no log: {error})"


def build(family: str, tree: dict, variant_id: str, flavour: str | None, tests: bool, note=print, out_dir: str | None = None,
          root: str = "/", run=subprocess.run) -> dict:
    """Builds `tree` (what `trees.make_tree` returned) as variant `variant_id` of `family`, writes its `VARIANT.json` and returns it.
    `flavour` is llama.cpp's backend (`vulkan` or `hip`) and `None` for Strata; `tests` also builds `test-backend-ops` (llama.cpp) or the
    parity programs (Strata); a tree of firemine has the tests of its change run whatever it says. The directory is `out_dir` when given (a code job's `<job dir>/variant`),
    else `variant_dir(variant_id)`.
    `root` is where /proc/meminfo is read from (the number of jobs). `run` starts the build script and waits for it: it is called as `subprocess.run`
    is (`run(argv, cwd=..., stdin=..., stdout=..., stderr=...)`) and returns an object with `returncode`. The default, `subprocess.run`, has no timeout
    and stops nothing but its child; a caller that must bound the build or stop its whole process group passes its own (`overgear.code` does). An
    `OSError` of `run` is a failed build, any other exception goes to the caller. A failed build is a `VariantError` with the last lines of the log; a
    tree that is gone is a `trees.TreeError`. The record's `cache` is what the build script's ccache log says (`cache_counts`): a cache that stops hitting shows
    there, and the line `note` is given."""
    _check_id(variant_id)
    fam = trees.FAMILIES.get(family)
    if fam is None and not trees.is_own(family):
        raise VariantError(f"unknown engine family {family!r}; the families are {', '.join(trees.FAMILIES)}")
    if tree.get("family") != family:
        raise VariantError(f"the tree is a {tree.get('family')!r} tree, not a {family!r} one: the family of a variant is its tree's")
    if trees.is_llama(family):
        if flavour not in FLAVOURS:
            raise VariantError(f"a {family} variant needs a flavour, one of {', '.join(FLAVOURS)}, not {flavour!r}")
    elif flavour is not None:
        raise VariantError(f"a {family} variant has no flavour, only llama.cpp does (got {flavour!r})")
    trees.check_tree(tree["dest"], tree["base_commit"])
    diff_sha256 = hashlib.sha256(trees.diff(tree["dest"], tree["base_commit"]).encode("utf-8", "surrogateescape")).hexdigest()

    directory = os.path.abspath(out_dir if out_dir is not None else variant_dir(variant_id))
    record = os.path.join(directory, "VARIANT.json")
    log = os.path.join(directory, "build.log")
    os.makedirs(directory, exist_ok=True)
    if os.path.lexists(record):
        os.unlink(record)
    out = os.path.join(directory, "build")
    if trees.is_own(family):
        script = "selfcheck"
        argv = [sys.executable, "-m", "overgear.selfcheck", "compile", "--tree", tree["dest"], "--commit", tree["base_commit"], "--out", out]
    else:
        script = os.path.basename(fam.build_script)
        argv = [fam.build_script, "--tree", tree["dest"], "--out", out]
        if flavour:
            argv += ["--backend", flavour]
        if tests:
            argv.append("--tests")
        argv += ["--jobs", str(build_jobs(root))]
    note(f"building variant {variant_id}: {' '.join(argv)}")
    try:
        with open(log, "wb") as handle:
            done = run(argv, cwd=trees.REPO_ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
    except OSError as error:
        raise VariantError(f"cannot run {argv[0]}: {error}") from None
    if done.returncode:
        raise VariantError(f"the build of variant {variant_id} failed ({script} exited {done.returncode}); "
                           f"the last {LOG_TAIL_LINES} lines of {log}:\n{_log_tail(log)}")

    binaries = _binaries(family, directory, tests, tree)
    for path in () if trees.is_own(family) else binaries.values():
        if path and not os.path.isfile(path):
            raise VariantError(f"the build of variant {variant_id} succeeded but left no {os.path.basename(path)} ({path})")
    result = {"id": variant_id, "family": family, "flavour": flavour, "tree": tree, "diff_sha256": diff_sha256, "build_argv": argv,
              "built": datetime.now().astimezone().isoformat(timespec="seconds"), "binaries": binaries,
              "sha256": identity(family, binaries), "cache": cache_counts(os.path.join(out, CCACHE_LOG))}
    fsio.write_json(record, result)
    cache = result["cache"]
    note(f"variant {variant_id} built in {directory}: {result['sha256'][:12]}"
         + (f", ccache {cache['hits']} hits and {cache['misses']} misses" if cache else "" if trees.is_own(family) else ", no ccache log"))
    return result


def load(variant_id: str) -> dict:
    """The `VARIANT.json` of `variant_id`, after checking that the binaries are still the ones that were built (`identity` against
    `sha256`)."""
    record = os.path.join(variant_dir(variant_id), "VARIANT.json")
    try:
        with open(record, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise VariantError(f"no variant {variant_id} ({record} does not exist)") from None
    except (OSError, ValueError) as error:
        raise VariantError(f"variant {variant_id}: cannot read {record}: {error}") from None
    if not isinstance(data, dict) or data.get("id") != variant_id:
        raise VariantError(f"{record} is not the record of variant {variant_id}")
    if data.get("cleaned"):
        change = f" its change is in {os.path.join(variant_dir(variant_id), data['change'])}," if data.get("change") else ""
        raise VariantError(f"variant {variant_id} was cleaned on {data['cleaned'][:10]}:{change} build it again")
    family, binaries, recorded = data.get("family"), data.get("binaries"), data.get("sha256")
    needed = ("tree", "commit") if trees.is_own(family) else ("server_bin",) if trees.is_llama(family) else ("exe",)
    if (not isinstance(family, str) or not (family in trees.FAMILIES or trees.is_own(family)) or not isinstance(binaries, dict)
            or not all(isinstance(binaries.get(key), str) for key in needed) or not isinstance(recorded, str)):
        raise VariantError(f"{record} does not describe a built {family!r} variant")
    if family in enginetable.with_server(enginetable.STRATA) and not isinstance(binaries.get("server"), str):
        raise VariantError(f"variant {variant_id} does not name its server in {record}: it was built before the identity of a Strata variant covered the Python server of its tree, "
                           "so two variants with one executable and another server.py could not be told apart; build it again")
    try:
        found = identity(family, binaries)
    except (OSError, VariantError, trees.TreeError):
        found = None
    if found != recorded:
        raise VariantError(f"variant {variant_id} changed since it was built")
    return data


# ------------------------------------------------------------------ the launcher's own build

_DIGEST = re.compile(r"[0-9a-f]{64}")


def _family_of(engine: str) -> tuple:
    """(the family, llama.cpp's backend or `None`) of an engine that the launcher builds with a script of the repository."""
    found = enginetable.ENGINES.get(engine)
    if found is None:
        raise VariantError(f"{engine!r} is not an engine that a build script of this repository builds (the engines are {', '.join(enginetable.ENGINES)})")
    return found.family, found.backend


def pinned_stamp(engine: str, executable: str) -> dict:
    """The build stamp (`firemine/build_stamp.py`) of the launcher's own build of `engine`, whose executable is `executable` (`server_bin` of a llama.cpp engine, the `exe` of
    a Strata one), after it has been checked to be true. The engine an arm runs when it names no variant is the pinned one, and nothing but this stamp says what it was built from:
    the build script writes it beside the build when a build is done. `VariantError`, in a sentence that ends with the command that builds it again, when the build has no stamp (a build
    from before the scripts wrote them, or a build that failed), when a file of the build is newer than the stamp (the build was made again some other way than the script, which
    writes the stamp last), when the stamp's pin is not the `PIN=` of the family's build script or its patches are not the digest of the files that the family's patch directory holds
    now (the repository was changed after the build). The stamp is returned: `pin`, `patches`, `script`, `tools`, `since`."""
    family, flavour = _family_of(engine)
    fam = trees.FAMILIES[family]
    rebuild = f"scripts/{os.path.basename(fam.build_script)}" + (f" --backend {flavour}" if flavour else "")
    if trees.is_llama(family):
        folder = os.path.dirname(executable)
        build = os.path.dirname(folder)
        files = [entry.path for entry in os.scandir(folder) if entry.is_file()] if os.path.isdir(folder) else []
    else:
        build = executable
        for _ in enginetable.ENGINES[engine].exe.split("/"):
            build = os.path.dirname(build)
        files = [path for path in (*(os.path.join(build, enginetable.ENGINES[name].exe) for name in enginetable.of_family(family)), executable) if os.path.isfile(path)]
    path = os.path.join(build, build_stamp.STAMP_FILE)
    who = f"the {engine} build in {build}"
    try:
        written = os.stat(path).st_mtime
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        raise NotAsPinned(f"{who} has no build stamp ({path}): it was not made by {os.path.basename(fam.build_script)} (or its build failed), so it is not provable what it was "
                           f"built from; run {rebuild}", "unknown") from None
    if (not isinstance(found, dict) or set(found) != {"pin", "patches", "script", "tools", "since"} or not isinstance(found["pin"], str) or not trees.COMMIT.fullmatch(found["pin"])
            or not all(isinstance(found[key], str) and _DIGEST.fullmatch(found[key]) for key in ("patches", "script"))):
        raise NotAsPinned(f"{path} is not a build stamp ({{pin, patches, script, tools, since}} as firemine/build_stamp.py writes it); run {rebuild}", "unknown")
    newer = sorted(name for name in files if os.stat(name).st_mtime > written)
    if newer:
        raise NotAsPinned(f"{who} was made again after the script stamped it ({os.path.basename(newer[0])} is newer than {path}), so what the stamp says is not what runs; run {rebuild}", "unknown")
    try:
        now = build_stamp.stamp(fam.build_script, fam.patch_dir)
    except build_stamp.StampError as error:
        raise VariantError(f"cannot read what {os.path.basename(fam.build_script)} builds now: {error}") from None
    if found["pin"] != now["pin"]:
        raise NotAsPinned(f"{who} was built at {found['pin'][:12]}, and {os.path.basename(fam.build_script)} pins {now['pin'][:12]} now; run {rebuild}", "pin")
    if found["patches"] != now["patches"]:
        raise NotAsPinned(f"{who} was built with other patches than {os.path.basename(fam.patch_dir)} holds now (the stamp has {found['patches'][:12]}, the files {now['patches'][:12]}); run {rebuild}", "patches")
    return found
