"""`scout`: the commits of an engine's upstream since firemine's pin that may make the engine faster on this machine.

The pin of a family (`trees.pin`) and its upstream (`trees.upstream`) are the `PIN=` and `UPSTREAM=` lines of its build script. The family's checkout
is shallow, holds one commit and is reset by the build script, so nothing here reads its history or fetches into it: the history is read from a
mirror of the scout's own, `<lab>/upstream/<mirror>.git` (`trees.mirror_name`: the family's name, or the one mirror of the llama.cpp families, which have one upstream),
a bare clone without blobs (`git clone --bare --filter=blob:none`, fetched again, with its tags, by every scout). Git fetches the blobs a diff needs, a few at a time, when it first needs them: that is the one use of the network besides the
clone and the fetch, and it is in this command only.

The commits are the first-parent line from the pin to the head of the branch, oldest first (`candidates`). A merge is not a cherry-pick, so it is not
a candidate, and it is not left out either: every merge of the range is listed apart (`merges`), with whether it touches a watched path, because a pin
bump (`bump.py`, `scripts/overgear bump new <family>`) brings it and the commits that follow it may conflict until then. Any other commit that cannot be a candidate is left out with its reason, in this
order: a revert of a commit of the same range; a subject that matches the table's `skip_subjects`; no file in a watched path, or only files of
`skip_paths` among them; more watched files, outside `skip_paths`, or more lines of them than the table allows; a commit that a later one of the range reverts; a change that no
build that jobs are made for compiles (`not_built` of the table); a commit that an earlier scout made a job of at this pin (`measured_commits`); with `--about`, a commit that names none of the operations
asked for (`names`); and, with `--max`, any beyond the first N. What is left is tried on one tree of
the pin and every patch of firemine (`apply_check`: `git apply --check`, which changes nothing, and which leaves upstream's own `CLAUDE.md` and
`AGENTS.md` out, as the tree has hidden them): it applies, or it conflicts, and the files it conflicts on are named. A scout is
`<lab>/scouts/s<N>/SCOUT.json` and `SCOUT.md` (`run`).

The table of a family, `overgear/scout/<family>.json` (`table`), says what the scout looks at: `branch`, `paths` (globs: `*` stays inside a directory,
`**` does not; for llama.cpp the file `src/models/<arch>.cpp` of every registered architecture is added, when it exists at the pin), `skip_paths`,
`skip_subjects` (regular expressions, case ignored), `max_files`, `max_lines`; and what a job made from a candidate is judged by: its `checks` and
the `workloads` of its speed series; `check_paths` names, for a check that is not a proof that the change took effect, the globs of the files whose change it can tell anything of
(`test-backend-ops` tests ggml's operators: a commit of `src/` alone cannot change its answer, and the check costs four minutes of the GPU); `after_faster` names the checks that a job
may owe until its series says faster (`late` of `code.new`: every job of three nights passed that test, and most were not faster; `let_wait` gives the jobs of a batch that has not begun the table's word of today); `drafter_paths` are the globs of the files that
only the drafter reads (`ref_tool` scores the target model, so the numerics of a commit that changes nothing else would measure nothing and `make` makes its entry skip them with the reason:
`drafter_only`); `about` gives the words by which a commit names an operation of the engine's profile; `not_built` says which files a llama.cpp
build of each flavour does not compile (a commit that changes only such files is of no use to a job of that flavour). Every git command runs as `trees` runs them: the fixed options, an environment without a `GIT_*` of the caller's.

`make` turns the candidates of a scout into code jobs and one batch (a research night): each candidate is a `port` job, a clean one driverless, with the checks
of the table, and each job has a speed series of the job's variant against its base variant on the workloads of the table. A merge is never made into a job: a
pin bump (`bump`) brings it, and a candidate that changes only files that the build of the job's flavour does not compile (`not_built` of the table) is skipped
and recorded. `make` reads the patches from the scout's mirror as it is (`change(..., offline=True)`), so it runs no network."""

from __future__ import annotations

import fcntl
import functools
import json
import os
import re
import shutil
import subprocess

from firemine import cli as firemine_cli
from firemine import config as firemine_config
from firemine import httpd
from firemine.registry import Registry
from overgear import arms, batch, campaign, checks, cli, code, drivers, enginetable, fsio, paths, phases, trees, variants, workloads
from overgear.common import now as _now, positive as _positive

# The tables: next to this module, in the repository. A test points it at a temporary directory.
TABLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scout")
UPSTREAM_DIR, SCOUTS_DIR = "upstream", "scouts"
SCOUT_FILE, REPORT_FILE = "SCOUT.json", "SCOUT.md"
TABLE_KEYS = ("branch", "paths", "skip_paths", "skip_subjects", "max_files", "max_lines", "not_built", "checks", "check_paths", "after_faster", "drafter_paths", "about", "workloads")
SCOUT_KEYS = ("id", "family", "pin", "upstream", "branch", "head", "fetched", "watched", "about", "label", "candidates", "merges", "left_out")
# The keys `make` adds to SCOUT.json: the code job of each candidate it made one for (by commit), the candidates it made none for because the build of the
# jobs does not compile them, and the batch of those jobs.
MAKE_KEYS = ("jobs", "skipped", "batch")
DEFAULT_MAX = 20
# The builds that jobs are made for: the Vulkan build of llama.cpp (`flavour_of` refuses a job of the HIP builds until their checks exist). A commit that this build does not compile is
# of no use to a job, whatever another build does with it, so the scout leaves it out; a Strata family has one build.
MADE_FLAVOURS = ("vulkan",)
# `make`: the most jobs of a batch. The context of the speed series, when none is asked for, is the one the launcher starts the model at (`installed_start`).
DEFAULT_JOBS = 8
_SCOUT_ID = re.compile(r"s[0-9]+")
_SHA = re.compile(r"[0-9a-f]{40}")
_JOB_LABEL = re.compile(r"scout-(s[0-9]+)-([0-9a-f]{7})")
_ARCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_OPERATION = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]*")
_REVERTED = re.compile(r"This reverts commit ([0-9a-f]{40})")
_REVERT_SUBJECT = re.compile(r'^Revert "(.*)"(?: \(#\d+\))?$')
# A transfer slower than 1000 bytes a second for five minutes is a failed one: a scout that hangs on a dead connection helps nobody.
_NETWORK = ["-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=300"]
_RECORD, _FIELD = "\x1e", "\x1f"
_LOG_FORMAT = "%x1e%H%x1f%P%x1f%cI%x1f%s%x1f%b%x1f"
# What `git apply --check` says of a file it cannot change (the messages are English: `trees` sets LC_ALL=C).
_APPLY_ERRORS = (re.compile(r"^error: patch failed: (.+):\d+$"),
                 re.compile(r"^error: (.+?): (?:patch does not apply|No such file or directory|already exists in working directory|"
                            r"does not exist in working directory|does not exist in index|already exists in index|does not match index)$"),
                 re.compile(r"^error: (?:binary patch does not apply to|the patch applies to) '(.+?)'"))


class ScoutError(ValueError):
    pass


class MirrorError(ScoutError):
    """The upstream could not be read over the network: another day it can be, and nothing is known of its commits."""


ERRORS = batch.ERRORS + (ScoutError, trees.TreeError, phases.PhaseError)


# ------------------------------------------------------------------ git

def _run(cwd: str, *args: str, text: str | None = None, offline: bool = False) -> subprocess.CompletedProcess:
    """`git -C cwd args`, text in and out byte for byte (`trees.run_exact`). Nothing is asked of a terminal; `offline` also
    forbids the fetch of an object that a blobless mirror lacks (`GIT_NO_LAZY_FETCH`): a command that needs one fails."""
    env = trees._environment()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if offline:
        env["GIT_NO_LAZY_FETCH"] = "1"
    return trees.run_exact([*trees._GIT, *_NETWORK, "-C", cwd, *args], env, text, stdin=subprocess.DEVNULL)


def _git(cwd: str, *args: str, text: str | None = None, offline: bool = False) -> str:
    done = _run(cwd, *args, text=text, offline=offline)
    if done.returncode:
        raise (MirrorError if args[0] in ("clone", "fetch") or "from promisor remote" in done.stderr else ScoutError)(f"git {' '.join(args)} failed in {cwd}: {(done.stderr or done.stdout).strip()}")
    return done.stdout


def _ok(cwd: str, *args: str) -> bool:
    return _run(cwd, *args).returncode == 0


def _text(value: str) -> str:
    """Text that JSON can hold: what is not UTF-8 in a subject or a path is replaced."""
    return value.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


# ------------------------------------------------------------------ the tables

@functools.lru_cache(maxsize=None)
def _glob(pattern: str) -> re.Pattern:
    out, at = [], 0
    while at < len(pattern):
        if pattern.startswith("**/", at):
            out.append("(?:.*/)?")
            at += 3
        elif pattern.startswith("**", at):
            out.append(".*")
            at += 2
        elif pattern[at] == "*":
            out.append("[^/]*")
            at += 1
        elif pattern[at] == "?":
            out.append("[^/]")
            at += 1
        else:
            out.append(re.escape(pattern[at]))
            at += 1
    return re.compile("".join(out))


def matches(path: str, patterns: list[str]) -> bool:
    """Whether `path` matches one of the globs: `*` and `?` stay inside a directory, `**` crosses them (`**/` is any number of directories,
    none included)."""
    return any(_glob(pattern).fullmatch(path) for pattern in patterns)


def _texts(table: dict, key: str, where: str, empty: bool) -> list[str]:
    value = table[key]
    if not isinstance(value, list) or (not value and not empty) or not all(isinstance(item, str) and item for item in value):
        raise ScoutError(f"{where}: {key} must be a list of {'' if empty else 'one or more '}non-empty strings, not {value!r}")
    return value


def table(family: str) -> dict:
    """The table of the family (`overgear/scout/<family>.json`), read and checked: exactly the keys of `TABLE_KEYS`, the checks valid
    (`overgear.checks.validate`, one at least that can fail, the names unique) and the workloads real ones."""
    path = os.path.join(TABLES_DIR, family + ".json")
    if "/" in family or not os.path.isfile(path):
        raise ScoutError(f"no table for the family {family!r}: {path} is not a file")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        raise ScoutError(f"cannot read {path}: {error}") from None
    if not isinstance(data, dict):
        raise ScoutError(f"{path} must hold one JSON object (the table), not {type(data).__name__}")
    for key in TABLE_KEYS:
        if key not in data:
            raise ScoutError(f"{path} has no key {key!r}")
    for key in data:
        if key not in TABLE_KEYS:
            raise ScoutError(f"{path} has the unknown key {key!r}; its keys are {', '.join(TABLE_KEYS)}")
    if not isinstance(data["branch"], str) or not data["branch"]:
        raise ScoutError(f"{path}: branch must be a branch name, not {data['branch']!r}")
    _texts(data, "paths", path, empty=False)
    _texts(data, "skip_paths", path, empty=True)
    for pattern in _texts(data, "skip_subjects", path, empty=True):
        try:
            re.compile(pattern)
        except re.error as error:
            raise ScoutError(f"{path}: skip_subjects {pattern!r} is not a regular expression: {error}") from None
    for key in ("max_files", "max_lines"):
        if not isinstance(data[key], int) or isinstance(data[key], bool) or data[key] < 1:
            raise ScoutError(f"{path}: {key} must be a whole number of 1 or more, not {data[key]!r}")
    if not isinstance(data["not_built"], dict):
        raise ScoutError(f"{path}: not_built must be an object from a flavour to the globs of the files that flavour's build does not compile, "
                         f"not {data['not_built']!r}")
    for flavour in data["not_built"]:
        if flavour not in variants.FLAVOURS:
            raise ScoutError(f"{path}: not_built names the flavour {flavour!r}; the flavours are {', '.join(variants.FLAVOURS)}")
        _texts(data["not_built"], flavour, f"{path}: not_built", empty=False)
    if not isinstance(data["checks"], list):
        raise ScoutError(f"{path}: checks must be a list of checks, not {data['checks']!r}")
    try:
        found = [checks.validate(check) for check in data["checks"]]
        checks.require_took_effect(found)
    except checks.CheckError as error:
        raise ScoutError(f"{path}: {error}") from None
    names = [check["name"] for check in found]
    if len(set(names)) != len(names):
        raise ScoutError(f"{path}: two checks have one name ({', '.join(names)})")
    if not isinstance(data["check_paths"], dict):
        raise ScoutError(f"{path}: check_paths must be an object from the name of a check to the globs of the files it is run for, not {data['check_paths']!r}")
    for name in data["check_paths"]:
        if name not in names:
            raise ScoutError(f"{path}: check_paths names the check {name!r}, which the table does not have ({', '.join(names)})")
        if next(check for check in found if check["name"] == name)["took_effect"]:
            raise ScoutError(f"{path}: check_paths names the check {name!r}, a took-effect check: it proves that the change took effect and runs for every candidate")
        _texts(data["check_paths"], name, f"{path}: check_paths", empty=False)
    may_wait = [check["name"] for check in found if not check["took_effect"]]
    late = _texts(data, "after_faster", path, empty=True)
    if len(set(late)) != len(late) or any(name not in may_wait for name in late):
        raise ScoutError(f"{path}: after_faster must be a list without repeats of names of the table's checks, none of them a took-effect check ({', '.join(may_wait) or 'the table has no other'}), not {late!r}")
    _texts(data, "drafter_paths", path, empty=True)
    if not isinstance(data["about"], dict):
        raise ScoutError(f"{path}: about must be an object from the name of an operation to the regular expressions of the words that name it, not {data['about']!r}")
    for name in data["about"]:
        for pattern in _texts(data["about"], name, f"{path}: about", empty=False):
            try:
                re.compile(pattern)
            except re.error as error:
                raise ScoutError(f"{path}: about {name}: {pattern!r} is not a regular expression: {error}") from None
    for name in _texts(data, "workloads", path, empty=False):
        if name not in workloads.WORKLOADS:
            raise ScoutError(f"{path}: workload {name!r} does not exist (the workloads are {', '.join(workloads.WORKLOADS)})")
    return data


def registered_architectures(config: dict) -> list[str]:
    """`general.architecture` of every model of the launcher's registry, once each, sorted."""
    found = set()
    for entry in Registry(config["data_dir"]).list():
        arch = (entry.get("descriptor") or {}).get("arch")
        if isinstance(arch, str) and arch and not entry.get("error"):
            found.add(arch)
    return sorted(found)


# ------------------------------------------------------------------ the mirror

def mirror_path(family: str) -> str:
    """`<lab>/upstream/<name>.git`, the family's mirror: the llama.cpp families share one, which holds the tags of every pin of theirs."""
    return os.path.join(paths.lab_root(), UPSTREAM_DIR, trees.mirror_name(family) + ".git")


def branch(mirror: str, wanted: str) -> str:
    """`wanted` when the mirror has that branch, else the default branch of the upstream (the mirror's `HEAD`, which the clone set)."""
    if _ok(mirror, "rev-parse", "--verify", "--quiet", f"refs/heads/{wanted}^{{commit}}"):
        return wanted
    done = _run(mirror, "symbolic-ref", "--quiet", "--short", "HEAD")
    default = done.stdout.strip() if done.returncode == 0 else ""
    if default and _ok(mirror, "rev-parse", "--verify", "--quiet", f"refs/heads/{default}^{{commit}}"):
        return default
    raise ScoutError(f"the mirror {mirror} has no branch {wanted!r} and no default branch: remove it and scout again")


def mirror(family: str, note=print, branches=()) -> str:
    """The family's mirror, `<lab>/upstream/<family>.git`, up to date: cloned (`--bare --filter=blob:none`) the first time, then fetched, with its
    tags (`git fetch --prune`, the branch forced). The upstream is the `UPSTREAM=` of the family's build script: a mirror that was made from another
    one follows the script. `branches` are other branches of the upstream that the caller is about to read (a `bump new <family> --to <branch>`): each is fetched too,
    forced, because the mirror holds the others as they were when it was cloned, and a bump to such a branch would build that old commit under the branch's name; a name
    that is no branch of the upstream (a tag, a commit) is left to the tags and the mirror's objects. Returns the path."""
    url = trees.upstream(family)
    wanted = table(family)["branch"]
    path = mirror_path(family)
    if not os.path.isdir(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        note(f"cloning {url} into {path}: a mirror without file contents, the first time takes a few minutes")
        _git(os.path.dirname(path), "clone", "--bare", "--filter=blob:none", "--", url, path)
        return path
    if _git(path, "config", "remote.origin.url").strip() != url:
        note(f"the upstream of {family} is now {url}: the mirror follows it")
        _git(path, "remote", "set-url", "origin", url)
    name = branch(path, wanted)
    note(f"fetching {url} (branch {name}) into {path}")
    _git(path, "fetch", "--prune", "--tags", "origin", f"+refs/heads/{name}:refs/heads/{name}")
    for other in dict.fromkeys(branches):
        if other != name:
            _fetch_other_branch(path, other, note)
    return path


def _fetch_other_branch(path: str, name: str, note) -> None:
    """`name`, a branch of the upstream that is not the table's, fetched into the mirror and forced; nothing when the upstream has no such branch (`name` may be a tag or a commit:
    the caller finds it by what it is). A `ScoutError` for a name that git would read as an option or as a range, and for a fetch that fails for another reason."""
    if not _BRANCH.fullmatch(name) or ".." in name or name.endswith(("/", ".lock")):
        raise ScoutError(f"{name!r} cannot be a branch name (letters, digits, '.', '_', '-' and '/', not starting with '-')")
    done = _run(path, "fetch", "origin", f"+refs/heads/{name}:refs/heads/{name}")
    if done.returncode == 0:
        note(f"fetched the branch {name} too")
    elif "couldn't find remote ref" in done.stderr:
        note(f"{name} is no branch of the upstream: it is read as a tag or a commit")
    else:
        raise MirrorError(f"git fetch origin {name} failed in {path}: {(done.stderr or done.stdout).strip()}")


def _check_pin(mirror: str, pin: str, name: str) -> None:
    if not _ok(mirror, "merge-base", "--is-ancestor", pin, f"refs/heads/{name}"):
        raise ScoutError(f"the pin {pin[:12]} is not in the history of {name} in {mirror}: the scout lists the commits that follow the pin on that branch "
                         f"(name the branch the pin is on in overgear/scout/<family>.json)")


# ------------------------------------------------------------------ the candidates

def _flavours(family: str) -> tuple:
    """The builds that jobs of the family are made for: `MADE_FLAVOURS` for llama.cpp, `(None,)` (one build, which compiles everything watched) for a Strata family."""
    return MADE_FLAVOURS if trees.is_llama(family) else (None,)


def _left_out_for(job_id: str, start: dict) -> str | None:
    """Why the runner left the `start` (`model_id`, `engine`, `options` and `config_patch`, as a speed entry's `spec` has them) out of the measurements of the job: it runs nothing of what the commit changed
    (`batch._Run.leaves_out`). None when it did not. Another model is another start, and so is the same with other options (its K/V cache in another type): it may run it. A drafter's file that was changed since is not seen,
    as for a commit that was measured with the old one."""
    return next((entry["why"] for entry in batch.entries_of(job_id) if entry.get("never_runs") and {key: entry["spec"][key] for key in start} == start), None)


def _only_explored(job_id: str) -> str | None:
    """Why no series of the job was run, when all that was measured of it is one arm beside the base arms of another job's series (`screened`, `batch._Run.screened`). None for a job that has a series, or no measurement yet."""
    entries = batch.entries_of(job_id)
    return entries[-1]["why"] if entries and all(entry["state"] == "screened" for entry in entries) else None


def measured_commits(family: str, pin: str, start: dict | None = None) -> dict[str, dict]:
    """The commits of `family` that a code job of the lab was made of at `pin` and that nothing has refused, by their first 7 digits: `{"scout": the scout, "job": the code job, "state": the
    job's state, `gone` for a job whose files were deleted}`, with the `owed` checks of a job that owes any and, for a job that no series was run of, why (`screened`). Two places say it: the `jobs` of the `SCOUT.json` files of the family at that pin, and the labels `scout-<id>-<sha7>` of the code
    jobs (a `make` that failed after it made its jobs wrote no `jobs`), but for those of a scout that has a `label` and no batch: a loop was killed in the middle of its `make`, and nothing runs them. A job that the runner `refused` (its base did not build, a check could not run on it) measured nothing and is not
    here, unless it was refused because the `start` that is asked about runs nothing of what the commit changed (`_left_out_for`; then with the `why`): the commit is open for every other start. One that passed, failed or is still to
    run is here, before a refused one of the same commit: the speed series of a commit that is measured stays what it was, and the next scout lists the commits after it. The pin is part of
    the key: another pin is another base, and a commit measured on it is measured again."""
    made: dict[str, list[dict]] = {}
    left: set = set()  # the scouts that a loop began and left
    root = scouts_root()
    for name in sorted(os.listdir(root), key=lambda each: (len(each), each)) if os.path.isdir(root) else []:
        try:
            data = read(name)
        except ScoutError:
            continue
        if data.get("label") and not data.get("batch"):
            left.add(name)
        if data.get("family") == family and data.get("pin") == pin and isinstance(data.get("jobs"), dict):
            for sha, job_id in data["jobs"].items():
                made.setdefault(sha[:7], []).append({"scout": name, "job": job_id})
    jobs_root = code.code_root()
    for job_id in sorted(os.listdir(jobs_root), key=lambda each: (len(each), each)) if os.path.isdir(jobs_root) else []:
        try:
            job = code.load(job_id)
        except code.CodeError:
            continue
        label = _JOB_LABEL.fullmatch(job.get("label") or "")
        if label and label.group(1) not in left and job.get("family") == family and (job.get("tree") or {}).get("pin") == pin:
            made.setdefault(label.group(2), []).append({"scout": label.group(1), "job": job_id})
    found: dict[str, dict] = {}
    for sha7, jobs in made.items():
        for info in jobs:
            try:
                job = code.load(info["job"])
            except code.CodeError:
                found[sha7] = {**info, "state": "gone"}
                break
            if job["state"] != "refused":
                why = _only_explored(info["job"])
                found[sha7] = {**info, "state": job["state"], **({"owed": code.owed(job)} if code.owed(job) else {}), **({"screened": why} if why else {})}
                break
            why = _left_out_for(info["job"], start) if start is not None else None
            if why:
                found.setdefault(sha7, {**info, "state": "refused", "why": why})
    return found


def measured_as(sha: str, measured: dict | None) -> dict | None:
    """What `measured_commits` knows of the commit `sha` (40 digits), or None."""
    return (measured or {}).get(sha[:7])


# The states of a job that has run to its end (`gone`: its files were cleaned away, the record stays): its commit is measured. A job in another state (`new` and `ready` in a batch that
# has not run, `attempting` and `built` in one that runs) has not measured anything yet; a scout still counts it, so that two scouts made before the batch runs do not make the same
# jobs twice, and says what it is (`made_words`): a batch that was never run, or was given up, leaves the commit out of every scout until `--again` makes it anew.
RAN = ("passed", "failed", "escaped", "gone")


def made_words(found: dict) -> str:
    """How a report says what became of a commit that a job was made of (`measured_commits`): `measured already: <the scout, the job and its state>, and the way to measure it again` for a
    job that ran to its end, and for one that did not (`RAN`) that it was only made into a job, and which batch runs it. One that the start runs nothing of was left out, with the reason. One that had one arm beside another job's base and no series was
    looked at and not measured: no verdict was given of it."""
    made = f"{found['scout']} made the job {found['job']} of it ({code.state_words(found)}), at this pin"
    if found["state"] == "refused":
        return f"left out for this start already: {made}, and {found['why']}; `scout make --again` makes it again"
    if found.get("screened"):
        return f"looked at already, without a series: {made}, and {found['screened']}; `scout make --again` makes it again"
    if found["state"] in RAN:
        return f"measured already: {made}; `scout make --again` measures it again"
    try:
        batch_id = read(found["scout"]).get("batch")
    except ScoutError:
        batch_id = None
    runs = f"`scripts/overgear batch run {batch_id}` runs it" if batch_id else f"no batch of {found['scout']} holds it"
    return f"made into a job already and not measured yet: {made}; {runs}, and `scout make --again` makes it again (when that batch is given up)"


def _architectures(family: str, architectures) -> list[str]:
    """The architectures whose model files are watched: for llama.cpp those given, or (`None`) those of the registered models; none for another family."""
    if not trees.is_llama(family):
        return []
    if architectures is None:
        return registered_architectures(firemine_config.load())
    return sorted(set(architectures))


def watched(family: str, mirror: str, table: dict, pin: str, architectures=None) -> list[str]:
    """The globs the scout watches: the table's `paths` and, for llama.cpp, `src/models/<arch>.cpp` of each architecture whose file exists at the pin.
    `architectures` None reads the registry (`registered_architectures`); a list is used as it is."""
    found = list(table["paths"])
    for arch in _architectures(family, architectures):
        path = f"src/models/{arch}.cpp"
        if _ARCH.fullmatch(arch) and _git(mirror, "ls-tree", "--name-only", pin, "--", path).strip():
            found.append(path)
    return found


def _history(mirror: str, pin: str, name: str) -> list[dict]:
    """The first-parent commits of `<pin>..<branch>`, oldest first, with their files, the lines they changed and, in `lines`, the lines each file changed (a merge: what it brought over
    its first parent). Git fetches the blobs a count needs."""
    out = _git(mirror, "log", "--first-parent", "--diff-merges=first-parent", "--reverse", "--numstat", "--no-renames", "--no-color", "--no-show-signature",
               f"--format={_LOG_FORMAT}", f"{pin}..refs/heads/{name}", "--")
    commits = []
    for record in out.split(_RECORD)[1:]:
        sha, parents, date, subject, body, rest = record.split(_FIELD, 5)
        files, added, removed, lines = [], 0, 0, {}
        for line in rest.splitlines():
            if line.strip():
                plus, minus, path = line.split("\t", 2)
                files.append(_text(trees._unquote(path)))
                lines[files[-1]] = (int(plus) if plus != "-" else 0) + (int(minus) if minus != "-" else 0)  # a binary file counts in the files, not in the lines
                added += int(plus) if plus != "-" else 0
                removed += int(minus) if minus != "-" else 0
        commits.append({"sha": sha, "parents": parents.split(), "date": date, "subject": _text(subject), "body": body, "files": files,
                        "added": added, "removed": removed, "lines": lines})
    return commits


def _reverts(commits: list[dict]) -> tuple[dict, dict]:
    """(`reverted_by`, `reverts`): for each commit of the range that a later commit of the range reverts, the reverting one, and the other way
    round. A revert is told by the line `This reverts commit <sha>` that `git revert` writes, or by a subject `Revert "<subject>"` (with or without
    the ` (#N)` of its own pull request) of a commit of the range: both ways are in use, and GitHub's button writes the second."""
    position = {commit["sha"]: at for at, commit in enumerate(commits)}
    latest: dict[str, str] = {}  # subject -> the last commit with it, so far
    reverted_by, reverts = {}, {}
    for at, commit in enumerate(commits):
        if len(commit["parents"]) <= 1:
            target = None
            found = _REVERTED.search(commit["body"])
            if found and position.get(found.group(1), at) < at:
                target = found.group(1)
            elif (subject := _REVERT_SUBJECT.match(commit["subject"])) and subject.group(1) in latest:
                target = latest[subject.group(1)]
            if target:
                reverts[commit["sha"]] = target
                reverted_by.setdefault(target, commit["sha"])
        latest[commit["subject"]] = commit["sha"]
    return reverted_by, reverts


def names(entry: dict, table: dict, about: list[str]) -> bool:
    """Whether the commit `entry` names one of the operations `about`: its subject, or one of its watched files (`entry["counted"]`), has a word of the table's `about` for it, whatever the case; an operation that the
    table does not have is looked for by its own name, with `_` or a space between its parts."""
    words = [pattern for name in about for pattern in table["about"].get(name) or ["[_ ]".join(map(re.escape, name.split("_")))]]
    return any(re.search(word, text, re.IGNORECASE) for word in words for text in [entry["subject"], *entry["counted"]])


def _classify(mirror: str, table: dict, pin: str, patterns: list[str], limit: int | None, flavours: tuple = (None,), measured: dict | None = None, about: list[str] | None = None
              ) -> tuple[list[dict], list[dict], list[dict]]:
    """(kept, left out, merges) of the first-parent commits from `pin` to the table's branch, oldest first; `patterns` are the watched globs, `flavours` the builds that jobs are
    made for (`MADE_FLAVOURS` for llama.cpp, `(None,)` for a Strata family) and `measured` what `measured_commits` found: a commit that no build compiles, and one that was measured
    already, are left out before the limit counts; with `about`, so is any that names none of these operations (`names`). The caps `max_files` and `max_lines` count the files that are watched and not in `skip_paths`, and the lines they changed:
    the tests, the documents and the files of other directories of a commit are no cost of porting its change."""
    name = branch(mirror, table["branch"])
    _check_pin(mirror, pin, name)
    commits = _history(mirror, pin, name)
    reverted_by, reverts = _reverts(commits)
    subjects = [re.compile(pattern, re.IGNORECASE) for pattern in table["skip_subjects"]]
    kept, left, merges = [], [], []
    for commit in commits:
        entry = {key: commit[key] for key in ("sha", "subject", "date", "files", "added", "removed")}
        watched_files = [path for path in commit["files"] if matches(path, patterns)]
        counted = [path for path in watched_files if not matches(path, table["skip_paths"])]
        lines = sum(commit["lines"][path] for path in counted)
        if len(commit["parents"]) > 1:
            # Not a cherry-pick, so not a candidate; not left out either: a pin bump brings it. `watched` is what `candidates` asks of a commit's files.
            merges.append(dict(entry, watched=bool(counted)))
            continue
        if commit["sha"] in reverts:
            why = f"reverts {reverts[commit['sha']][:12]}"
        elif skipped := next((pattern for pattern in subjects if pattern.search(commit["subject"])), None):
            why = f"its subject matches skip_subjects ({skipped.pattern})"
        elif not watched_files:
            why = "touches no watched path"
        elif not counted:
            why = "the only watched files it touches are in skip_paths (docs, markdown, CI, tests)"
        elif len(counted) > table["max_files"]:
            why = f"over max_files: {len(counted)} watched files (limit {table['max_files']})"
        elif lines > table["max_lines"]:
            why = f"over max_lines: {lines} lines of the watched files (limit {table['max_lines']})"
        elif commit["sha"] in reverted_by:
            why = f"reverted by {reverted_by[commit['sha']][:12]}"
        elif (unbuilt := [not_compiled(entry, table, flavour) for flavour in flavours]) and all(unbuilt):
            why = f"no build that jobs are made for compiles it: {unbuilt[0]}"
        elif (found := measured_as(commit["sha"], measured)) is not None:
            why = made_words(found)
        elif about and not names(dict(entry, counted=counted), table, about):
            why = f"does not name {', '.join(about)}"
        elif limit is not None and len(kept) >= limit:
            why = f"beyond --max {limit}"
        else:
            kept.append(entry)
            continue
        left.append(dict(entry, why=why))
    return kept, left, merges


def candidates(family: str, mirror: str, table: dict, pin: str, architectures=None, limit: int | None = None, measured: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(kept, left out): the first-parent commits from `pin` to the table's branch that are not merges, oldest first, each `{"sha", "subject", "date",
    "files", "added", "removed"}`, a left-out one with its `why` as well. `limit` keeps the oldest `limit` candidates and leaves the rest out, after the commits that no build
    compiles and the ones in `measured` (`measured_commits`: none by default) have been left out for their own reasons: a scout does not list again what an earlier one made jobs of.
    `architectures` None reads the registry, as `watched` does. A `ScoutError` when the pin is not in the history of the branch."""
    return _classify(mirror, table, pin, watched(family, mirror, table, pin, architectures), limit, _flavours(family), measured)[:2]


def merges(family: str, mirror: str, table: dict, pin: str, architectures=None) -> list[dict]:
    """The merges of the same range, oldest first, each `{"sha", "subject", "date", "files", "added", "removed", "watched"}`: the files and lines are the
    merge's diff against its first parent (`git diff --numstat <sha>^1 <sha>`), and `watched` says whether one of its files is in a watched path
    and not in `skip_paths`."""
    return _classify(mirror, table, pin, watched(family, mirror, table, pin, architectures), None, _flavours(family))[2]


# ------------------------------------------------------------------ trying the candidates on a tree

def change(family: str, sha: str, offline: bool = False) -> str:
    """The commit as a patch (`git show --format= --binary`), read from the family's mirror: what `trees.apply_change` and `git apply` take. Git fetches the
    file contents the mirror lacks from the upstream, unless `offline` (`make`): then a mirror that lacks one is an error."""
    if not _SHA.fullmatch(sha):
        raise ScoutError(f"{sha!r} is not a commit id (40 hexadecimal digits)")
    return _git(mirror_path(family), "show", "--format=", "--binary", "--no-color", "--no-show-signature", "--no-ext-diff", "--no-textconv", "--src-prefix=a/",
                "--dst-prefix=b/", sha, offline=offline)


def _failed_files(report: str) -> list[str]:
    found = []
    for line in report.splitlines():
        for pattern in _APPLY_ERRORS:
            hit = pattern.match(line)
            if hit:
                path = _text(trees._unquote(hit.group(1)))
                if path not in found:
                    found.append(path)
                break
    return found


def apply_check(family: str, kept: list[dict], tree: dict) -> None:
    """Adds `"apply"` (`clean` or `conflict`) and `"conflict_files"` (the files git cannot change, in the order it names them; none for a clean one)
    to each candidate of `kept`: `git apply --check` of its patch (`change`) on the tree, which is a `trees.make_tree` of the family, the pin with
    every patch of firemine. The tree is not changed."""
    for entry in kept:
        done = _run(tree["dest"], "apply", "--check", "--whitespace=nowarn", *trees.AGENT_EXCLUDES, "-", text=change(family, entry["sha"]))  # as `trees.apply_change` leaves them out of the job
        entry["apply"] = "clean" if done.returncode == 0 else "conflict"
        entry["conflict_files"] = [] if done.returncode == 0 else _failed_files(done.stderr)


def patches(family: str) -> list[str]:
    """The names of every patch of firemine for the family, in the order its build script applies them."""
    return sorted(name for name in os.listdir(trees._family(family).patch_dir) if name.endswith(".patch"))


# ------------------------------------------------------------------ a scout

def scouts_root() -> str:
    return os.path.join(paths.lab_root(), SCOUTS_DIR)


def scout_dir(scout_id: str) -> str:
    if not isinstance(scout_id, str) or not _SCOUT_ID.fullmatch(scout_id):
        raise ScoutError(f"no scout {scout_id!r} (the ids of scouts look like s1, s2, ...)")
    return os.path.join(scouts_root(), scout_id)


def _make_scout_dir() -> str:
    """A new `<lab>/scouts/s<N>` (the next number after the highest), made under a lock so that two calls never get the same one."""
    root = scouts_root()
    os.makedirs(root, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        numbers = [int(name[1:]) for name in os.listdir(root) if _SCOUT_ID.fullmatch(name)]
        directory = os.path.join(root, "s%d" % (max(numbers, default=0) + 1))
        os.mkdir(directory)
        return directory
    finally:
        os.close(fd)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _counts(data: dict) -> str:
    kept = data["candidates"]
    return (f"{len(kept)} candidates ({sum(entry['apply'] == 'clean' for entry in kept)} apply clean, "
            f"{sum(entry['apply'] == 'conflict' for entry in kept)} conflict), {len(data['left_out'])} left out; "
            f"merges: {len(data['merges'])}, touching watched paths: {sum(entry['watched'] for entry in data['merges'])}")


def _pull_requests_line(family: str) -> str:
    """The last sentence of `SCOUT.md` and of `summary`: the scout reads the merged commits of one branch, so an open pull request is not in it (the native engine for Mistral 5 Nano was an
    open pull request), and `scripts/overgear prscout <family>` is where they are. The newest report of the family (`overgear.prscout.latest`, which asks no network) is named when there
    is one."""
    from overgear import prscout  # prscout reads the scout's tables, so it imports this module: the import is made when it is needed
    newest = prscout.latest(family)
    where = (f"the newest report of it for this family is `{newest}` (`{os.path.join(prscout.report_dir(newest), prscout.REPORT_FILE)}`)" if newest
             else "there is no report of it for this family yet")
    return f"Open pull requests are not listed here (the scout reads the merged commits of one branch): `scripts/overgear prscout {family}` lists them, and {where}."


def _markdown(data: dict) -> str:
    lines = [f"# Scout {data['id']}: {data['family']}", "",
             f"Upstream {data['upstream']}, branch `{data['branch']}`, fetched {data['fetched']}. The pin is `{data['pin'][:12]}`, the head `{data['head'][:12]}`.",
             f"The first-parent commits after the pin: {_counts(data)}.", "", "Watched paths: " + ", ".join(f"`{path}`" for path in data["watched"]), "",
             *([f"Only the commits that name one of these operations: {', '.join(data['about'])}.", ""] if data.get("about") else []),
             "## Candidates", ""]
    if data["candidates"]:
        lines += ["| commit | date | subject | files | lines | on the tree of the pin and firemine's patches |", "|---|---|---|---|---|---|"]
        for entry in data["candidates"]:
            where = "applies clean" if entry["apply"] == "clean" else "conflict: " + ", ".join(f"`{path}`" for path in entry["conflict_files"])
            lines.append(f"| `{entry['sha'][:12]}` | {entry['date'][:10]} | {_cell(entry['subject'])} | {len(entry['files'])} | +{entry['added']} -{entry['removed']} | {_cell(where)} |")
    else:
        lines.append("None.")
    on_watched = [entry for entry in data["merges"] if entry["watched"]]
    lines += ["", "## Merges", "",
              f"{len(data['merges'])} merges lie on the first-parent line between the pin and the head, and {len(on_watched)} of them touch watched paths. A merge is "
              "not a cherry-pick, so it is not a candidate; a pin bump brings every merge, with the rest of the range (`scripts/overgear bump new "
              f"{data['family']}` makes one, and `bump adopt` moves the pin), and a candidate that follows one of them may conflict with the tree of the pin until then. "
              "The lines are the merge's diff against its first parent.", ""]
    if on_watched:
        lines += ["| commit | date | subject | files | lines |", "|---|---|---|---|---|"]
        lines += [f"| `{entry['sha'][:12]}` | {entry['date'][:10]} | {_cell(entry['subject'])} | {len(entry['files'])} | +{entry['added']} -{entry['removed']} |"
                  for entry in on_watched]
    else:
        lines.append("None touches a watched path.")
    if data.get("batch"):
        by_sha = {entry["sha"]: entry for entry in data["candidates"]}
        lines += ["", "## Jobs", "", f"The batch `{data['batch']}` (`scripts/overgear batch run {data['batch']}`) has these code jobs, each judged by the checks of the table and "
                                     "measured against the base variant of the pin and firemine's patches:", "",
                  "| commit | job | subject |", "|---|---|---|"]
        lines += [f"| `{sha[:12]}` | {job_id} | {_cell(by_sha[sha]['subject'])} |" for sha, job_id in data["jobs"].items()]
        if data["skipped"]:
            lines += ["", "No job was made of these candidates (the build of the jobs does not compile them, or a job was made of them before):", "", "| commit | subject | why |", "|---|---|---|"]
            lines += [f"| `{entry['sha'][:12]}` | {_cell(by_sha[entry['sha']]['subject'])} | {_cell(entry['why'])} |" for entry in data["skipped"]]
    lines += ["", "## Left out", ""]
    if data["left_out"]:
        lines += ["| commit | subject | why |", "|---|---|---|"]
        lines += [f"| `{entry['sha'][:12]}` | {_cell(entry['subject'])} | {_cell(entry['why'])} |" for entry in data["left_out"]]
    else:
        lines.append("None.")
    review = _review_sentence(data["family"], [entry["sha"] for entry in data["candidates"]])
    lines += (["", review] if review else []) + ["", _pull_requests_line(data["family"])]
    return "\n".join(lines) + "\n"


def run(family: str, max_candidates: int | None = None, note=print, architectures=None, about: list[str] | None = None, label: str | None = None) -> str:
    """Scouts the family: updates its mirror, lists the candidates since the pin (at most `max_candidates` of them, the oldest that no earlier scout made a job of and that the builds compile;
    the rest are left out) and the merges, tries each candidate on a scratch tree of the pin and firemine's patches, writes `<lab>/scouts/s<N>/SCOUT.json` and `SCOUT.md`, removes the
    tree and returns the id. `architectures` None (the default) reads the registered models' architectures for llama.cpp, whose model files `src/models/<arch>.cpp`
    are then watched; a list is used as it is (a test, or a caller that has read them). The globs that were watched are recorded in SCOUT.json. With
    `about`, names of operations of the engine's profile, only a commit that names one of them is a candidate (`names`); `label` is whatever the caller finds the scout again by. Both are recorded. A scout
    that fails leaves no directory."""
    if about is not None and (not about or not all(isinstance(name, str) and _OPERATION.fullmatch(name) for name in about)):
        raise ScoutError(f"--about takes names of operations as a profile has them (MUL_MAT,FLASH_ATTN_EXT), not {','.join(map(str, about))!r}")
    if max_candidates is not None and (not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or max_candidates < 1):
        raise ScoutError(f"--max must be a whole number of 1 or more, not {max_candidates!r}")
    pin = trees.pin(family)
    url = trees.upstream(family)
    found = table(family)
    path = mirror(family, note)
    fetched = _now()
    name = branch(path, found["branch"])
    head = _git(path, "rev-parse", f"refs/heads/{name}").strip()
    note(f"the {family} pin {pin[:12]}, the head of {name} {head[:12]}: listing the commits between")
    patterns = watched(family, path, found, pin, architectures)
    measured = measured_commits(family, pin)
    kept, left, merged = _classify(path, found, pin, patterns, max_candidates, _flavours(family), measured, about)
    directory = _make_scout_dir()
    try:
        if kept:
            note(f"{len(kept)} candidates: trying each on a tree of the pin and firemine's patches")
            tree = trees.make_tree(family, os.path.join(directory, "tree"), patches(family))
            try:
                apply_check(family, kept, tree)
            finally:
                trees.remove_tree(tree["dest"])
        data = {"id": os.path.basename(directory), "family": family, "pin": pin, "upstream": url, "branch": name, "head": head, "fetched": fetched,
                "watched": patterns, "about": about, "label": label, "candidates": kept, "merges": merged, "left_out": left}
        fsio.write_json(os.path.join(directory, SCOUT_FILE), data)
        fsio.write_text(os.path.join(directory, REPORT_FILE), _markdown(data))
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return data["id"]


def read(scout_id: str) -> dict:
    """The scout's SCOUT.json."""
    try:
        with open(os.path.join(scout_dir(scout_id), SCOUT_FILE), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        raise ScoutError(f"cannot read the scout {scout_id}: {error}") from None


def summary(scout_id: str) -> str:
    """What the command prints: the scout's numbers, one line for each candidate and where the report is."""
    directory = scout_dir(scout_id)
    data = read(scout_id)
    lines = [f"scout {data['id']}: {data['family']}, pin {data['pin'][:12]} -> head {data['head'][:12]} on {data['branch']} ({data['upstream']})", _counts(data)]
    for entry in data["candidates"]:
        lines.append(f"  {entry['sha'][:12]} {entry['apply']:8} +{entry['added']} -{entry['removed']} in {len(entry['files'])} files  {entry['subject']}")
    lines.append(f"written: {os.path.join(directory, REPORT_FILE)}")
    review = _review_sentence(data["family"], [entry["sha"] for entry in data["candidates"]])
    lines += ([review] if review else []) + [_pull_requests_line(data["family"])]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ jobs from a scout

def engine_family(engine: str) -> str:
    """The family (`trees.FAMILIES`) whose build an engine runs, as `overgear.enginetable` says it (no prefix does: `llama-next-vulkan` begins with `llama-` and is not the first family's); a `ScoutError` for an
    engine that none of them runs."""
    if engine in enginetable.ENGINES:
        return enginetable.ENGINES[engine].family
    raise ScoutError(f"no family of engines runs {engine!r}: the families are {', '.join(trees.FAMILIES)}")


def _registered(config: dict, model_id: str) -> dict:
    entry = Registry(config["data_dir"]).get(model_id)
    if entry is None or not entry.get("descriptor") or entry.get("error"):
        raise ScoutError(f"no registered model {model_id!r} that the registry can read: register it first (the launcher's model list)")
    return entry


def usable_engines(config: dict, model_id: str, context: int, root: str = "/") -> tuple[list[str], str | None]:
    """(the engines of language models that can run the registered model at `context`, the engine the launcher would choose among all of them or None): what
    the launcher's matrix says on this machine, as `phases.baseline` reads it (the memory the launcher's own engine holds is counted free), with the K/V types of `config`: who asks for a
    model's start lays the `config_patch` of the start over it, as `httpd.App.start_plan` does. A `ScoutError` for a model that is not registered, for a configuration that no adapter is made
    from and when no engine can run it. `root` is the sysfs and procfs the machine is read from, a test's fake one."""
    entry = _registered(config, model_id)
    try:
        app = firemine_cli.local_app(config)
    except (ValueError, TypeError) as error:  # a patch is checked for what it changes (`installed_start`), its values by the adapters
        raise ScoutError(f"the launcher refuses the configuration of the start of {model_id}: {error}") from None
    reading, judge_memory = phases._planning_machine(config, root)
    decision = app.decide(entry["descriptor"], reading, context, None)
    try:
        usable = phases._engines(phases._language_rows(decision), None, model_id, context, judge_memory)[0]
    except phases.PhaseError as error:
        raise ScoutError(str(error)) from None
    return usable, decision["choice"]


def installed_start(config: dict, model_id: str) -> dict:
    """The start that the launcher makes of the registered model, `{"engine", "options", "config_patch", "context", "where"}`: its adopted start (`options["start"]` of its registry entry,
    `Registry.set_start`: the engine and the whole of the options that overgear adopted for it, among them `max_context`, the drafter, the batch size and the layers on the CPU) when it
    has one, else the start the launcher makes of it as it is (`httpd.App.start_plan` with no engine and no options: the matrix's choice and the context of its row, as a model that was
    registered before overgear adopted anything is started, and the options are then the context alone; the RAM that the launcher's own engine holds is counted free, as a series is
    planned). `config_patch` is what the launcher lays over its configuration for that start (the arguments and the variables of its engine): the part of the adopted start's that `config`
    does not hold (`arms.unheld_patch`), None for none. `context` is the options' `max_context`, whatever it is (a caller that needs a whole number of tokens says so in its own words), and
    `where` says in words which of the two starts it was read from. A series that measures the model at another start than this one measures a configuration that nobody runs: strata-q4 runs
    at 1,048,576 tokens, where half the K/V is spilled and the experts that stay in the VRAM are fewer. Nothing is written: reading the start adopts none. A `ScoutError` for a model that is
    not registered, whose adopted start is not an engine with options, and whose start the launcher would refuse (with its words: free the memory and run again)."""
    entry = _registered(config, model_id)
    start = (entry.get("options") or {}).get("start")
    if start is None:
        reading, _ = phases._planning_machine(config, "/")
        try:
            plan = firemine_cli.local_app(config).start_plan(entry, None, None, reading)
        except httpd.ApiError as error:
            raise ScoutError(f"model {model_id} has no adopted start, and the launcher would not start it as it is: {error.message}") from None
        context = plan["config"].get("max_context")
        return {"engine": plan["engine"], "options": {"max_context": context}, "config_patch": None, "context": context,
                "where": "the start that the launcher makes of it (the row of the matrix's choice)"}
    if isinstance(start, dict) and isinstance(start.get("engine"), str):
        options = dict(start["options"]) if isinstance(start.get("options"), dict) else {}
        patch = start.get("config_patch")
        try:
            firemine_config.engine_patch(start["engine"], patch)
        except firemine_config.ConfigError as error:
            raise ScoutError(f"model {model_id} has an adopted start that the launcher refuses: {error}") from None
        return {"engine": start["engine"], "options": options, "config_patch": arms.unheld_patch(config, patch), "context": options.get("max_context"),
                "where": "its adopted start (`max_context` of `options.start.options`)"}
    raise ScoutError(f"model {model_id} has an adopted start that is not an engine and its options (`options.start` in the registry): {start!r}")


def flavour_of(engine: str, doing: str, detail: str = "") -> str | None:
    """The flavour of the code jobs of an engine: `vulkan` for llama.cpp, None for a Strata engine (`engine_family` refuses an engine that none runs). A job for
    a HIP engine (`llama-hip`, `llama-next-hip`, `llama-fm-hip`) is refused for now: the checks of the tables name the Vulkan backend (`backend-ops` runs `test-backend-ops -b Vulkan0`),
    so a HIP job would fail them for a reason that is not the change's. `doing` names the command that refuses (`scouting`, `families`), `detail` is added to the message."""
    if trees.LLAMA_ENGINES.get(engine, (None, None))[1] == "hip":
        raise ScoutError(f"{doing} for {engine} is not built: its backend-ops check would need the ROCm backend, which the table does not name{detail}")
    return "vulkan" if trees.is_llama(engine_family(engine)) else None


def check_speed_arm(model_id: str, engine: str, options: dict, config_patch: dict | None, workloads: list[str]) -> None:
    """A `ScoutError` when the arm of a speed series of `model_id` on `engine` with the start `options`, the start's `config_patch` and the `workloads` would be refused when its series is
    made (`overgear.arms.check_spec`): said before any job is made."""
    try:
        arms.check_spec(arms.ArmSpec(name="old", model_id=model_id, engine=engine, options=dict(options), extra_argv=[], env={}, workloads=list(workloads),
                                     config_patch=config_patch, variant=None))
    except arms.ArmError as error:
        raise ScoutError(f"the speed series of the jobs would be refused: {error}") from None


def drafter_only(entry: dict, found: dict) -> str | None:
    """Why the numerics of a job made of the candidate `entry` would measure nothing, None when they would: every file that the commit changes outside `skip_paths` is one of the
    table's `drafter_paths`, the files that only the drafter reads. `ref_tool` scores the target model and nothing else, so the arm's answers are the base's bit for bit (the MTP head
    of c13, 3.4 minutes of the GPU). A commit that changes any other file keeps its numerics: a name that is only usually the drafter's is a guess that skips what matters."""
    changed = [path for path in entry["files"] if not matches(path, found["skip_paths"])]
    if not changed or not all(matches(path, found["drafter_paths"]) for path in changed):
        return None
    return (f"the commit changes only {', '.join(changed)}, which only the drafter reads: ref_tool scores the target model, so its numerics would be the base's bit for bit and "
            "measure nothing")


def start_options(start: dict, engine: str, context: int) -> dict:
    """The options of the speed series of a model on `engine` at `context`: the whole of the installed start's options (`installed_start`: the drafter, the batch size, the layers on the CPU
    and the rest that was adopted) when `engine` is the engine of that start, else the context alone (the options of another engine's start mean nothing to it). A series that measures a
    model without the drafter that it runs with measures a configuration that nobody runs, A and B alike; `max_context` is `context` whatever the start's is (a `--context` that differs is
    the asking)."""
    return {**start["options"], "max_context": context} if start["engine"] == engine else {"max_context": context}


def start_patch(start: dict, engine: str) -> dict | None:
    """The `config_patch` of the speed series of a model on `engine`: the installed start's (`installed_start`) when `engine` is the engine of that start, for the reason of `start_options`, else None: a patch
    changes the section of its own engine and no other."""
    return start["config_patch"] if start["engine"] == engine else None


def _review_sentence(family: str, shas: list[str]) -> str | None:
    """The sentence that says which of `shas` have a review row, for a family whose code is a stranger's (`trees.REVIEWED_FAMILIES`); None for any other."""
    if family not in trees.REVIEWED_FAMILIES:
        return None
    if not shas:
        return None
    pending, where = trees.unreviewed(family, shas), trees.review_where(family)
    if len(pending) == len(shas):
        return f"None of these commits has a row in the table of reviewed pins of `{where}`: `scout make` refuses them until it has (the code of a pull request is built and run only from a reviewed commit)."
    return (f"Not reviewed (no row in the table of reviewed pins of `{where}`, so `scout make` refuses them): {', '.join(f'`{sha[:12]}`' for sha in pending) or 'none'}; "
            f"reviewed: {', '.join(f'`{sha[:12]}`' for sha in shas if sha not in pending)}.")


def require_review(family: str, chosen: list[dict]) -> None:
    """`ScoutError` when `family`'s code is a stranger's (`trees.REVIEWED_FAMILIES`) and a commit of `chosen` has no row in the table of reviewed pins of its README: a scouted commit
    becomes a port job whose `--tree` build compiles it and whose checks run it on the card, and the rule (AGENTS.md, the README) is that a pull request's code is built and run only from a
    commit whose static review is a row there, and so is the pin the jobs' trees are based on (`code.new` asks for its row too, and would refuse the first job after `make` had begun). The
    message says what the user has to do. Nothing is made by the caller before this."""
    pending = trees.unreviewed(family, [*(entry["sha"] for entry in chosen), trees.pin(family)])
    if not pending:
        return
    where = trees.review_where(family)
    raise ScoutError(f"{family}'s code is a stranger's (an open pull request's), and `make` builds and runs a commit only when its static review is a row of the table of reviewed pins in {where} "
                     f"(AGENTS.md): {', '.join(sha[:12] for sha in pending)} {'has' if len(pending) == 1 else 'have'} none, so no job is made. Ask the user whether that exact commit may be reviewed; "
                     "with the yes, read its difference against the last reviewed pin (the build files first, then every place that opens files, sockets, processes, the environment and dynamic "
                     "libraries), write the row (the full 40-digit hash, the date, what was read) and make again")


def checks_for(entry: dict, found: dict) -> list[dict]:
    """The checks of the table that a job made of the candidate `entry` is judged by: all of them, except the ones that `check_paths` ties to files that the commit does not change (a file
    of `skip_paths` is no change that counts: a test case added to `tests/` does not make `test-backend-ops` a check of the commit)."""
    changed = [path for path in entry["files"] if not matches(path, found["skip_paths"])]
    return [check for check in found["checks"] if check["name"] not in found["check_paths"] or any(matches(path, found["check_paths"][check["name"]]) for path in changed)]


def late_of(judged_by: list[dict], found: dict) -> list[str]:
    """The names of the checks `judged_by` of a job that may wait for its series (`late` of `code.new`): those that the table names in `after_faster`."""
    return [check["name"] for check in judged_by if check["name"] in found["after_faster"]]


def _check_make(max_jobs, context, budget_minutes) -> None:
    if not isinstance(max_jobs, int) or isinstance(max_jobs, bool) or max_jobs < 1:
        raise ScoutError(f"--max must be a whole number of 1 or more, not {max_jobs!r}")
    if context is not None and (not isinstance(context, int) or isinstance(context, bool) or context < 1):
        raise ScoutError(f"the context must be a whole number of tokens, 1 or more, not {context!r}")
    batch.check_budget(budget_minutes)


def not_compiled(entry: dict, found: dict, flavour: str | None) -> str | None:
    """Why the build of `flavour` does not compile the candidate, else None: every file of the commit that is not in the table's `skip_paths` (a document builds
    nothing) is one that the table's `not_built` names for the flavour. None for no flavour: a Strata build compiles everything the scout watches."""
    patterns = found["not_built"].get(flavour, [])
    relevant = [path for path in entry["files"] if not matches(path, found["skip_paths"])]
    if patterns and relevant and all(matches(path, patterns) for path in relevant):
        return (f"every file it changes is of a backend that the {flavour} build does not compile ({', '.join(relevant[:3])}"
                f"{', ...' if len(relevant) > 3 else ''})")
    return None


def _pick(data: dict, found: dict, flavour: str | None, conflicts: bool, max_jobs: int, measured: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(the candidates that become jobs, the ones that are skipped as `{"sha", "why"}`): the candidates that the build of the flavour does not compile (`not_compiled`) and the ones
    that a job was made of already (`measured`, `measured_commits`: a scout made after this one may have made it, or the start runs nothing of it) are skipped, all of them, before `max_jobs` counts; of the others the
    clean ones come first and then, with `conflicts`, the ones that conflict, each in the scout's order, `max_jobs` at most."""
    kept = data["candidates"]
    built, skipped = [], []
    for entry in kept:
        known = measured_as(entry["sha"], measured)
        why = not_compiled(entry, found, flavour) or (made_words(known) if known is not None else None)
        if why:
            skipped.append({"sha": entry["sha"], "why": why})
        else:
            built.append(entry)
    chosen = [entry for entry in built if entry["apply"] == "clean"]
    if conflicts:
        chosen += [entry for entry in built if entry["apply"] == "conflict"]
    if not chosen:
        if not kept:
            why = "the scout found none"
        elif not built:
            why = f"all {len(kept)} candidates are of backends the {flavour} build does not compile or were made into jobs already ({skipped[0]['why']})"
        else:
            why = f"none of its {len(built)} candidates applies clean, and --no-conflicts leaves the conflicting ones out"
        raise ScoutError(f"scout {data['id']} has no candidate to make a job of: {why}")
    return chosen[:max_jobs], skipped


def _named(data: dict, commits: list[str]) -> list[dict]:
    """The candidates of a scout that `commits` name (the first 7 digits or more of each), in the scout's order. ScoutError for a name of none, with why the scout left that commit out when it did."""
    for name in commits:
        if not re.fullmatch("[0-9a-f]{7,40}", name):
            raise ScoutError(f"--commit takes the first 7 digits or more of a commit, not {name!r}")
        if not any(entry["sha"].startswith(name) for entry in data["candidates"]):
            left = next((entry["why"] for entry in data["left_out"] if entry["sha"].startswith(name)), None)
            raise ScoutError(f"{name} is no candidate of scout {data['id']}" + (f": it was left out ({left})" if left else ""))
    return [entry for entry in data["candidates"] if any(entry["sha"].startswith(name) for name in commits)]


def make(scout_id: str, model_id: str, context: int | None = None, max_jobs: int = DEFAULT_JOBS, conflicts: bool = True, budget_minutes: int = batch.DEFAULT_BUDGET_MINUTES,
         driver: str | None = None, note=print, again: bool = False, commits: list[str] | None = None) -> str:
    """Makes a batch of the scout's candidates and returns its id (`scripts/overgear batch run <id>` runs it, `batch.run`). The candidates that apply clean
    come first and then, unless `conflicts` is false, the ones that conflict, each in the scout's order, up to `max_jobs` (a merge is never one: a pin bump
    brings it). Each becomes a `port` job of the scout's family on the pin and every patch of firemine (`patches`): the change is the commit's patch,
    the goal says which commit, the checks are the table's (`table`, less the ones that `check_paths` ties to files the commit does not change: `checks_for`), `files_hint` the commit's files, `label` `scout-<id>-<sha7>`; a clean one is driverless, a
    conflict is the driver's task. Each job has a speed series of its variant against the base variant of the same pin and patches on the table's workloads and,
    when that series says faster, the numerics of its variant against the same base (`batch.speed_entry`'s `numerics`: the KL gate of phase 9, which strata-inkling and strata
    do not have, so their entries record `skipped`), in the campaign `scout-<id>-<model id>` (`phases.campaign_for_model`, which hashes the model's file: minutes) at `context` (None: the one the launcher starts the model at, `installed_start`) on the
    engine of the family that the launcher runs the model on (`usable_engines`, asked with the `config_patch` of that start, as the series run: its choice when that is of the family, else the first that can); a model whose
    engine is a HIP one (`llama-hip`, `llama-next-hip`, `llama-fm-hip`) is refused, as scouting for it is not built. `driver` (`local` or `claude`, `drivers.only`) is the one driver of every job and, for `local`, leaves
    Claude no attempt in the batch: a night with no Claude; None leaves the configuration's order (`["local"]` by default) and cap. A candidate that the build of the job's flavour does not compile (`not_compiled`: llama.cpp changes of other backends' files) is skipped and recorded, and so is one that a job
    was made of already at this pin (`measured_commits`), unless `again`: a night does not measure a commit twice, and a second scout of the same pin lists the ones after it. A job that was refused because the same start
    runs nothing of its commit counts as one; for another model or another start the commit is made into a job. The scout's
    `commits` names the candidates that become jobs (`_named`), and None leaves the choice to the order.
    SCOUT.json gains `jobs` (commit -> code job), `skipped` (`{"sha", "why"}` of each candidate that got no job for one of those reasons) and `batch`, and SCOUT.md lists them.

    Everything is checked before anything is made: the arguments, the scout (a pin that is the family's now, no batch yet), the model and its engine, the
    campaign's name, the mirror, the speed arm and every patch (each is read from the mirror); then the jobs are made, then the campaign, then the batch. A failure after the jobs leaves them
    (and the scout as it was); a campaign that was made stays, and is refused by the next `make`, which must be told to use another: remove it. The
    network is never used: the patches are read from the mirror that the scout left."""
    _check_make(max_jobs, context, budget_minutes)
    data = read(scout_id)
    family = data["family"]
    if commits is not None:
        data["candidates"] = _named(data, commits)
    if data.get("batch"):
        raise ScoutError(f"scout {scout_id} has the batch {data['batch']} already: scout {family} again to make another")
    if data["pin"] != trees.pin(family):
        raise ScoutError(f"the pin of {family} is now {trees.pin(family)[:12]} and scout {scout_id} was made at {data['pin'][:12]}: scout {family} again")
    if not os.path.isdir(mirror_path(family)):
        raise ScoutError(f"the mirror {mirror_path(family)} is gone: run `scripts/overgear scout {family}` again")
    found = table(family)
    config = firemine_config.load()
    _registered(config, model_id)  # a mistyped id is refused before the launcher's matrix is asked
    start = installed_start(config, model_id)  # the one reading of how the launcher starts the model: its engine, the whole of its options (`start_options`) and its patch (`start_patch`)
    if context is None:
        context = start["context"]
        if isinstance(context, bool) or not isinstance(context, int) or context < 1:
            raise ScoutError(f"model {model_id} has no context in {start['where']}, a whole number of tokens, not {context!r}: name one with --context")
        note(f"the speed series run at context {context}, the one the launcher starts {model_id} at (--context measures another)")
    usable, preferred = usable_engines(arms.patch_config(config, start["config_patch"] or {}), model_id, context)
    mine = [engine for engine in usable if engine_family(engine) == family]
    if not mine:
        raise ScoutError(f"{model_id} runs on {', '.join(usable)} at context {context}, and none of them is an engine of the {family} family "
                         f"(scout {scout_id} is of {family}): scout the family of the engine it runs on")
    engine = start["engine"] if start["engine"] in mine else preferred if preferred in mine else mine[0]
    flavour = flavour_of(engine, "scouting", f" ({model_id} would be measured on {engine}: the engine it is installed on, or the launcher's choice, or the first engine of the family that can run it)")
    options, patch = start_options(start, engine, context), start_patch(start, engine)
    measured = None if again else measured_commits(family, data["pin"], {"model_id": model_id, "engine": engine, "options": options, "config_patch": patch})
    chosen, skipped = _pick(data, found, flavour, conflicts, max_jobs, measured)
    require_review(family, chosen)
    order, claude_attempts = drivers.only(driver, len(chosen))
    slug = f"scout-{scout_id}-{model_id}"
    campaign._check_slug(slug)
    if os.path.exists(os.path.join(paths.campaign_root(), slug)):
        raise ScoutError(f"the campaign {slug} exists (a `make` that failed after it made the campaign left it): remove {os.path.join(paths.campaign_root(), slug)}")
    check_speed_arm(model_id, engine, options, patch, found["workloads"])

    changes = {entry["sha"]: change(family, entry["sha"], offline=True) for entry in chosen}  # every patch is read before the first job is made
    names = patches(family)
    jobs: dict[str, str] = {}
    for entry in skipped:
        note(f"  {entry['sha'][:7]} skipped: {entry['why']}")
    note(f"making {len(chosen)} port jobs of scout {scout_id} ({sum(entry['apply'] == 'clean' for entry in chosen)} clean) for {model_id} on {engine}")
    for entry in chosen:
        sha, short = entry["sha"], entry["sha"][:7]
        judged_by = checks_for(entry, found)
        job = code.new(kind="port", family=family, flavour=flavour, patches=names,
                       goal=f"Port upstream commit {short} ({entry['subject']}) onto the pinned tree, which already has firemine's patches",
                       checks=judged_by, late=late_of(judged_by, found), files_hint=list(entry["files"]), change=changes[sha],
                       label=f"scout-{scout_id}-{short}", drivers=order, commits=[sha])
        jobs[sha] = job["id"]
        note(f"  {short} -> job {job['id']} ({'driverless' if job['driverless'] else 'a conflict: the driver ports it'})")
    phases.campaign_for_model(config, model_id, context, slug, note)
    by_sha = {entry["sha"]: entry for entry in chosen}
    speed = [batch.speed_entry(job_id, slug, f"scout-{sha[:7]}", code.base_variant_id(code.load(job_id)["tree"], flavour), model_id, engine, options, found["workloads"],
                               config_patch=patch, numerics=True, no_numerics=drafter_only(by_sha[sha], found))
             for sha, job_id in jobs.items()]
    batch_id = batch.new(list(jobs.values()), speed, budget_minutes, claude_attempts=claude_attempts)
    data = read(scout_id)  # with every candidate, not only the ones that were named
    data.update(jobs=jobs, skipped=skipped, batch=batch_id)
    fsio.write_json(os.path.join(scout_dir(scout_id), SCOUT_FILE), data)
    fsio.write_text(os.path.join(scout_dir(scout_id), REPORT_FILE), _markdown(data))
    return batch_id


def let_wait(scout_id: str, note=print) -> dict[str, list[str]]:
    """Gives the jobs of the scout's batch the `late` that the table of today has for their checks (`late_of`), and returns it by the job's id. A batch waits for its night for days and the table can change meanwhile, but its
    jobs are not made anew: a scout that has a batch is not made again, a new scout leaves their commits out (`measured_commits`), and the loop and the night go on with the batch that they know by its name. ScoutError for a
    scout with no batch, and once the batch or one of its jobs has begun: what has run is judged as it was made. The batch's journal says what was changed."""
    data = read(scout_id)
    batch_id = data.get("batch")
    if not batch_id:
        raise ScoutError(f"scout {scout_id} has no batch: `scripts/overgear scout make {scout_id} --model <id>` makes its jobs by the table of today")
    found, made, made_of = table(data["family"]), batch.Batch.open(batch_id), [code.load(job_id) for job_id in data["jobs"].values()]
    if made.read()["state"] != "new" or any(job["state"] != "new" for job in made_of):
        raise ScoutError(f"batch {batch_id} of scout {scout_id} has begun: its jobs keep the order of the checks that they were made with")
    for job in made_of:
        job["late"] = late_of(job["checks"], found)
        code.save(job)
        says = f"waits with {', '.join(job['late'])} until its series says faster" if job["late"] else "has every check before its series"
        made.journal("checks", f"{job['id']} {says}")
        note(f"batch {batch_id} of scout {scout_id}: {job['id']} {says}")
    return {job["id"]: job["late"] for job in made_of}


def made_summary(scout_id: str) -> str:
    """What `make` prints: the batch, a line for each job, the campaign of the speed series and the command that runs the batch."""
    data = read(scout_id)
    batch_id = data["batch"]
    first = batch.Batch.open(batch_id).read()["speed"][0]
    lines = [f"scout {scout_id}: {len(data['jobs'])} jobs in batch {batch_id}, each measured on {first['spec']['model_id']} ({first['spec']['engine']}, context "
             f"{first['spec']['options']['max_context']}) in the campaign {first['campaign']}"]
    by_sha = {entry["sha"]: entry for entry in data["candidates"]}
    for sha, job_id in data["jobs"].items():
        how = "driverless" if code.load(job_id)["driverless"] else "for the brain"
        lines.append(f"  {sha[:12]} {job_id} {how}  {by_sha[sha]['subject']}")
    for entry in data["skipped"]:
        lines.append(f"  skipped {entry['sha'][:12]}  {by_sha[entry['sha']]['subject']}: {entry['why']}")
    lines.append(f"to run it: scripts/overgear batch run {batch_id}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the command

def _cmd_scout(args) -> int:
    if args.scout_command == "make":
        make(args.scout, args.model, args.context, args.max, not args.no_conflicts, args.budget_minutes, args.driver, note=print, again=args.again, commits=args.commit)
        print(made_summary(args.scout), end="")
        return 0
    if args.scout_command == "late":
        let_wait(args.scout)
        return 0
    scout_id = run(args.scout_command, args.max, note=print, about=None if args.about is None else [name.strip() for name in args.about.split(",")])
    print(summary(scout_id), end="")
    return 0


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "scout", "the upstream commits of an engine since firemine's pin that may make it faster here: list them (the only command "
                                                 "that uses the network), make jobs and a batch of them", cli.guarded(_cmd_scout, ERRORS))
    actions = group.add_subparsers(dest="scout_command", metavar="ACTION", required=True)
    for family in sorted(trees.FAMILIES):
        text = f"list the commits of the upstream of {family} since firemine's pin, and try each on a tree of the pin and firemine's patches"
        action = actions.add_parser(family, help=text, description=text)
        action.add_argument("--max", type=_positive, default=DEFAULT_MAX, metavar="N",
                            help="the most candidates to list, the oldest first; the rest are left out with a reason (default %(default)d)")
        action.add_argument("--about", metavar="OP[,OP...]", help="only the commits that name one of these operations of the engine's profile (MUL_MAT, FLASH_ATTN_EXT): in the subject or in the name of a watched file")
    text = "make the jobs and the batch of a scout's candidates (no network): scouts are s1, s2, ..."
    make_ = actions.add_parser("make", help=text, description=text)
    make_.add_argument("scout", metavar="sN", help="the scout's id")
    make_.add_argument("--model", required=True, metavar="ID", help="the registered model its speed series measure: it must run on an engine of the scout's family")
    make_.add_argument("--context", type=_positive, metavar="N", help="the context of the speed series (default: the one the launcher starts the model at)")
    make_.add_argument("--max", type=_positive, default=DEFAULT_JOBS, metavar="N", help="the most jobs, the clean candidates first (default %(default)d)")
    make_.add_argument("--commit", action="append", metavar="SHA", help="make jobs of this candidate alone (its first 7 digits or more; repeat it for more)")
    make_.add_argument("--no-conflicts", action="store_true", help="make jobs of the candidates that apply clean only")
    make_.add_argument("--again", action="store_true", help="make jobs of the candidates that a job was made of already at this pin too (default: they are skipped)")
    make_.add_argument("--budget-minutes", type=int, default=batch.DEFAULT_BUDGET_MINUTES, metavar="N",
                       help="the time one run of the batch may take (default %(default)d)")
    make_.add_argument("--driver", choices=drivers.DRIVERS, help="the one driver that makes every attempt of the jobs, and `local` gives Claude no attempt in the "
                                                                "batch (default: the configuration's order, else local alone)")
    text = "let the jobs of a scout's batch that has not begun wait for their series with the checks that the table of today names in after_faster (no network)"
    late = actions.add_parser("late", help=text, description=text)
    late.add_argument("scout", metavar="sN", help="the scout's id")
