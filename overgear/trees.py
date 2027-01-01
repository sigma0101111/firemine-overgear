"""`trees`: worktrees of the pinned engine checkouts, the places where a code job changes an engine.

Each engine family has a checkout under the cache directory (`CACHE=${XDG_CACHE_HOME:-~/.cache}/firemine`: `llama.cpp-upstream`,
`llama.cpp-next`, `llama.cpp-fm`, `strata`, `strata-q4`, `strata-nemochonk`), made by its build script (`scripts/build-llama.sh`, `build-llama-next.sh`, `build-llama-fm.sh`,
`build-strata.sh`, `build-strata-q4.sh`, `build-strata-nemochonk.sh`). A checkout is shallow, is at one commit, the pin (`PIN=<sha>` in the script), and holds firemine's patches
(`scripts/llama-patches`, `llama-next-patches`, `llama-fm-patches`, `strata-patches`, `strata-q4-patches`, `strata-nemochonk-patches`) as uncommitted changes. A worktree of it at the pin is
therefore the unpatched pin: `make_tree` applies the patches again, in the worktree, and commits the result as one commit, `overgear base`. A
job's change is then `diff(dest, base_commit)`, and a variant is that base plus the change, built in a directory of its own
(`scripts/build-*.sh --tree DIR --out DIR`).

Three families are llama.cpp: `llama` (the launcher's own build, with its patches: `llama-vulkan` and `llama-hip`), `llama-next` (a second build at a
newer tag, with patches of its own: `llama-next-vulkan` and `llama-next-hip`) and `llama-fm` (that tag with the architectures that overgear writes: `llama-fm-vulkan` and
`llama-fm-hip`). `LLAMA_ENGINES` is the one table of which family and which backend runs a llama.cpp engine, and `is_llama` the one test of a family; no other place tests an
engine's name by its prefix. The three families have one mirror of the upstream (`Family.mirror`, see `overgear.scout`), because they have one upstream.
`llama-fm` stays at its release (`is_frozen`): the patches are overgear's own, written against the interface that the model files have there, so no bump moves its pin.

Upstream's own agent rules (every tracked `CLAUDE.md` and `AGENTS.md`) are hidden in the tree, after the base commit: marked skip-worktree
and removed from the disk, so a headless driver never reads rules written for another project and `diff` never shows them as deleted.

The worktrees belong to the repository they were made from, their `source`: the family's checkout, or a repository of the lab (the scout's
mirror, `<lab>/upstream/<family>.git`, which holds the whole history of the upstream, the commits that follow the pin among them). A pin that moves
leaves them alive: the build script makes the new checkout in the other one of the two folders that its name can lead to, and never deletes the `.git`
of either (`scripts/build-place.sh`). A tree at the commit that is about to become the pin is made from the mirror, because no checkout has that
commit yet. The patches are read from the family's patch directory, or from another
one, the `patch_dir` of a bump that has replayed them on its new commit.

firemine's own source is the tree of a code job too (`OWN`, `make_own_tree`), for a job that corrects overgear or the launcher: a worktree of this repository at a commit
of it. It is no engine family: it has no checkout, no pin of a build script and no patches, so no commit is made on it, and its `AGENTS.md` stays, because it is this project's.

`make_tree`, `make_own_tree` and `remove_tree` work only strictly inside `paths.lab_root()` (symbolic links resolved): a path anywhere else, the lab root
itself, a checkout, a directory that holds a checkout, is a `TreeError` before any git command or any deletion. `remove_tree` deletes a
directory itself only when it is not a git checkout and not a worktree that git still knows.

Every git command runs with a fixed environment (no `GIT_*` variable of the caller, English messages, the author and the committer
`overgear <overgear@localhost>` and `COMMIT_DATE` for the time), no hook, no signature and no automatic gc or maintenance: the checkouts are shared with the build scripts. The fixed time
makes the `overgear base` commit a function of its pin and its patches, so that two trees of one source have one commit, which the builds print into their version
strings (Strata's `ggml-version.h`, llama.cpp's `build-info.cpp`): the compile of those files is the same, and a compiler cache finds the object of one tree in the other's build."""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
from dataclasses import dataclass

from overgear import enginetable, paths

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO_ROOT, "scripts")
BASE_SUBJECT = "overgear base"
AUTHOR = ("overgear", "overgear@localhost")
# The time of every commit that overgear makes in a tree of the lab (`git commit`, `git am`), whenever it is made. A commit in the user's repository has the time of now (`adopt._commit` takes this one out).
COMMIT_DATE = "2000-01-01T00:00:00+0000"
# Upstream's agent rules, by file name, wherever they are in the tree.
AGENT_FILES = ("CLAUDE.md", "AGENTS.md")
# What tells `git apply` to leave them out of a change (`apply_change`, and the scout's check of a candidate): no tree has them, so a commit that edits one beside its sources would not apply, and one that adds
# one would put it where a headless driver reads it.
AGENT_EXCLUDES = tuple(option for name in AGENT_FILES for option in (f"--exclude={name}", f"--exclude=*/{name}"))
_PIN = re.compile(r"(?m)^PIN=([0-9a-f]{40})(?:\s|$)")
# A commit, as the build scripts write the pin: 40 lowercase hexadecimal digits.
COMMIT = re.compile(r"[0-9a-f]{40}")
_UPSTREAM = re.compile(r"(?m)^UPSTREAM=(\S+)(?:\s|$)")
_REJECT = re.compile(r"(?m)^Applying patch (.+) with \d+ rejects?\.\.\.$")
_QUOTED_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}
# Never from the user's configuration: a signature, a hook, a gc or a diff prefix of theirs must not change what a tree is.
_GIT = ["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "-c", "gc.auto=0", "-c", "maintenance.auto=false",
        "-c", "core.quotepath=false", "-c", "core.autocrlf=false"]


class TreeError(ValueError):
    pass


@dataclass(frozen=True)
class Family:
    name: str
    checkout: str
    build_script: str
    patch_dir: str
    # The name of the scout's mirror of the family's upstream (`<lab>/upstream/<mirror>.git`): None is the family's own name. Families of one upstream share one.
    mirror: str | None = None


# The families that are llama.cpp, and which family and backend (`vulkan` or `hip`) runs each engine of it. These tables and the three below are read from `overgear.enginetable`, which describes each engine once.
LLAMA_FAMILIES = enginetable.with_server(enginetable.LLAMA)
LLAMA_ENGINES = {engine.name: (engine.family, engine.backend) for engine in enginetable.ENGINES.values() if engine.backend}
# The families whose pin never moves: what they carry is overgear's own, made for the release they are at. No bump of one is made (`overgear.bump`) and none is proposed (`overgear.enginecheck`).
FROZEN_FAMILIES = enginetable.that_move(enginetable.NEVER)


# firemine's own source, as the `family` of a tree and of what is made from it: a name of its own, never in `FAMILIES`, which is the table of the engines.
OWN = "firemine"


def is_own(family: str | None) -> bool:
    """Whether the family is firemine's own source (`OWN`), and no engine."""
    return family == OWN


def is_llama(family: str) -> bool:
    """Whether the family is one of llama.cpp (`LLAMA_FAMILIES`): it has a Vulkan and a HIP build, a flavour in every job, and `server_bin` for a binary."""
    return family in LLAMA_FAMILIES


def is_frozen(family: str) -> bool:
    """Whether the family stays at the pin of its build script (`FROZEN_FAMILIES`), whatever its upstream does."""
    return family in FROZEN_FAMILIES


def _families(env=None) -> dict[str, Family]:
    # The checkouts are in `firemine/` of the cache directory, the parent of the campaign root (the same rule as the build scripts).
    cache = os.path.dirname(paths.campaign_root(env))
    return {made.name: Family(made.name, os.path.join(cache, made.checkout), os.path.join(SCRIPTS, made.script), os.path.join(SCRIPTS, made.patches), made.mirror) for made in enginetable.FAMILIES.values()}


FAMILIES: dict[str, Family] = _families()


# The families whose code is a stranger's (the open pull request that `strata-nemochonk` builds): a commit of one is built and run only when the table of reviewed pins in the README of
# the family's patch directory has a dated row for it (`reviewed`: the rule that `scripts/build-<family>.sh` applies to a `PIN=`, AGENTS.md and that README). A `--tree` build of the
# script does not look at the table, so what makes a tree of such a commit (a scouted port job) has to: `overgear.scout` where the commits are scouted, and `overgear.code` where a port job
# is made (`code.new` names the commits it carries) and where its tree is built (`code.review_problem`).
REVIEWED_FAMILIES = enginetable.that_move(enginetable.BY_REVIEW)
REVIEW_FILE = "README.md"
# The shell's `grep -Eq "^\| $PIN \| [0-9]{4}-[0-9]{2}-[0-9]{2} \|"` of `scripts/build-strata-nemochonk.sh`, as a regular expression with the commit in place of `$PIN`.
_REVIEW_ROW = r"^\| {sha} \| [0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}} \|"


def _family(name: str) -> Family:
    try:
        return FAMILIES[name]
    except KeyError:
        raise TreeError(f"unknown engine family {name!r}; the families are {', '.join(FAMILIES)}") from None


def review_file(family: str) -> str:
    """The README of the family's patch directory, whose table of reviewed pins is the review record (`REVIEWED_FAMILIES`)."""
    return os.path.join(_family(family).patch_dir, REVIEW_FILE)


def review_where(family: str) -> str:
    """The README with the family's table of reviewed pins, as a refusal names it: relative to the repository when it is in it."""
    path = review_file(family)
    return os.path.relpath(path, REPO_ROOT) if path.startswith(REPO_ROOT + os.sep) else path


def unreviewed(family: str, shas: list[str]) -> list[str]:
    """The commits among `shas` (40 digits each) that `family`'s review table has no dated row for: none for a family that is not one of `REVIEWED_FAMILIES`, all of them when the
    README cannot be read (a review that cannot be found is no review). This is the one reader of the table in Python: the build script has its own check of a `PIN=`, the same
    pattern (a test compares the two)."""
    if family not in REVIEWED_FAMILIES:
        return []
    try:
        with open(review_file(family), encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return list(shas)
    return [sha for sha in shas if not (COMMIT.fullmatch(sha) and re.search(_REVIEW_ROW.format(sha=sha), text, re.MULTILINE))]


def mirror_name(family: str) -> str:
    """The name of the family's mirror in the lab (`<lab>/upstream/<name>.git`, `overgear.scout.mirror_path`): the family's `mirror`, else its own name."""
    return _family(family).mirror or family


def _environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["LC_ALL"] = "C"
    env.update(GIT_AUTHOR_NAME=AUTHOR[0], GIT_AUTHOR_EMAIL=AUTHOR[1], GIT_COMMITTER_NAME=AUTHOR[0], GIT_COMMITTER_EMAIL=AUTHOR[1],
               GIT_AUTHOR_DATE=COMMIT_DATE, GIT_COMMITTER_DATE=COMMIT_DATE)
    return env


def run_exact(argv: list[str], env: dict[str, str], text: str | None = None, stdin=None) -> subprocess.CompletedProcess:
    """`argv` run to its end, `text` (else `stdin`) as its input and its output captured, as text that is byte for byte what went in and came out: bytes that are not UTF-8 are surrogate escapes, and every
    carriage return stays. The text mode of `subprocess` turns a CRLF and a lone CR of the output into a line feed, and a diff read so applies to no file that has them (upstream's sources have some)."""
    source = {"stdin": stdin} if text is None else {"input": text.encode("utf-8", "surrogateescape")}
    done = subprocess.run(argv, capture_output=True, env=env, **source)
    return subprocess.CompletedProcess(argv, done.returncode, done.stdout.decode("utf-8", "surrogateescape"), done.stderr.decode("utf-8", "surrogateescape"))


def _run(cwd: str, *args: str, text: str | None = None) -> subprocess.CompletedProcess:
    """`git -C cwd args`, text in and out byte for byte (`run_exact`), so that a diff round-trips; the caller looks at the return code."""
    return run_exact([*_GIT, "-C", cwd, *args], _environment(), text)


def _git(cwd: str, *args: str, text: str | None = None) -> str:
    done = _run(cwd, *args, text=text)
    if done.returncode:
        raise TreeError(f"git {' '.join(args)} failed in {cwd}: {(done.stderr or done.stdout).strip()}")
    return done.stdout


def commit_date(commit: str) -> str | None:
    """When the commit of this repository was made, as an ISO time; None for one that it does not have."""
    done = _run(REPO_ROOT, "log", "-1", "--no-show-signature", "--format=%cI", commit)
    return None if done.returncode else done.stdout.strip()


def pin(family: str) -> str:
    """The `PIN=` of the family's build script."""
    script = _family(family).build_script
    with open(script, encoding="utf-8") as handle:
        found = _PIN.search(handle.read())
    if not found:
        raise TreeError(f"no PIN=<40 hex digits> line in {script}")
    return found.group(1)


_SCRIPT_PIN = pin  # `make_tree` has a parameter of the same name, so it uses this binding: a test that patches `trees.pin` does not steer it (write the script's `PIN=`)


def upstream(family: str) -> str:
    """The `UPSTREAM=` of the family's build script: where its pin is fetched from, and where the scout reads the history after it."""
    script = _family(family).build_script
    with open(script, encoding="utf-8") as handle:
        found = _UPSTREAM.search(handle.read())
    if not found:
        raise TreeError(f"no UPSTREAM=<url> line in {script}")
    return found.group(1)


def _check_in_lab(path: str, purpose: str = "trees are made and removed only there") -> None:
    """`TreeError` unless `path` is strictly inside the lab root (both with symbolic links resolved); `purpose` says why it has to be."""
    lab = os.path.realpath(paths.lab_root())
    if not os.path.realpath(path).startswith(lab + os.sep):
        raise TreeError(f"{path} is not inside the lab {lab}: {purpose}")


def _check_source(source: str) -> None:
    """`TreeError` unless `source`, which is not the family's checkout, is strictly inside the lab and is a git repository of its own: a bare one, or a
    working tree whose `.git` is its git directory. A worktree of another repository, or a directory inside one, would register the new tree in a
    repository that is not the one named (the launcher's checkout, say)."""
    _check_in_lab(source, "a tree is made only from the family's checkout or from a repository of the lab (the scout's mirror)")
    done = _run(source, "rev-parse", "--absolute-git-dir")
    home = os.path.realpath(done.stdout.strip()) if done.returncode == 0 and done.stdout.strip() else None
    if home not in (os.path.realpath(source), os.path.realpath(os.path.join(source, ".git"))):
        raise TreeError(f"{source} is not a git repository of its own (a bare one, or one whose .git is a directory): a worktree of another repository "
                        "and a directory inside one are refused, because the tree would be registered there")


def _agent_files(dest: str) -> list[str]:
    names = _git(dest, "ls-files", "-z").split("\0")
    return [name for name in names if name and os.path.basename(name) in AGENT_FILES]


def patch_files(patch_dir: str, names: list[str]) -> list[dict]:
    """`[{"name", "sha256", "path"}]` of the named patch files of `patch_dir`, in the given order. A name that is not a plain file name, or that is
    not a file of `patch_dir`, is a `TreeError`."""
    files = []
    for name in names:
        path = os.path.join(patch_dir, name)
        if os.path.basename(name) != name or not os.path.isfile(path):
            raise TreeError(f"patch {name!r} is not a file of {patch_dir}")
        with open(path, "rb") as handle:
            files.append({"name": name, "sha256": hashlib.sha256(handle.read()).hexdigest(), "path": path})
    return files


def make_tree(family: str, dest: str, patches: list[str], pin: str | None = None, source: str | None = None, patch_dir: str | None = None) -> dict:
    """A worktree of `source` at the commit `pin`, at `dest`, with the named `patches` of `patch_dir` applied in the given order and committed as
    `overgear base`. `pin` is 40 hexadecimal digits (`None`: the `PIN=` of the family's build script). `source` is a git repository of the lab (the
    scout's mirror, with the whole history) or the family's checkout (`None`): the checkout holds one commit, so it is the source only at its own pin,
    and `HEAD` must be the commit asked for, else it is a `TreeError`. `patch_dir` is the directory the patches are read from (`None`: the family's).
    A patch that does not apply, a `dest` that exists, a commit the source does not have and a `dest` or a `source` that is not strictly inside the lab
    (the checkout excepted) are a `TreeError`; nothing is left behind when one fails after the tree is begun. Returns the tree: `family`, `pin`,
    `patches` (each `name` and `sha256`), `base_commit`, `dest`, and `source` and `patch_dir`, as absolute paths, which a job keeps to make the same tree again."""
    fam = _family(family)
    pinned = _SCRIPT_PIN(family) if pin is None else pin
    if not (isinstance(pinned, str) and COMMIT.fullmatch(pinned)):
        raise TreeError(f"a tree is made at a commit of 40 hexadecimal digits, not {pinned!r}")
    dest = os.path.abspath(dest)
    _check_in_lab(dest)
    patch_dir = fam.patch_dir if patch_dir is None else os.path.abspath(patch_dir)
    files = patch_files(patch_dir, patches)
    if os.path.lexists(dest):
        raise TreeError(f"{dest} exists")
    repository = fam.checkout if source is None else os.path.abspath(source)
    if os.path.realpath(repository) == os.path.realpath(fam.checkout):
        head = _run(fam.checkout, "rev-parse", "HEAD")
        if head.returncode or head.stdout.strip() != pinned:
            found = head.stderr.strip() if head.returncode else f"HEAD is {head.stdout.strip()}"
            if pin is None:
                raise TreeError(f"checkout {fam.checkout} is not at the pin {pinned} of {fam.build_script} ({found}): run the build script to fetch it")
            raise TreeError(f"checkout {fam.checkout} is not at {pinned} ({found}): a checkout holds only its own pin, so another commit is made "
                            "from a repository of the lab")
    else:
        _check_source(repository)
    try:
        _git(repository, "worktree", "add", "--detach", dest, pinned)
        for entry in files:
            done = _run(dest, "apply", "--whitespace=nowarn", entry["path"])
            if done.returncode:
                raise TreeError(f"patch {entry['name']} does not apply to the {family} commit {pinned[:12]}: {done.stderr.strip()}")
        _git(dest, "add", "-A")
        _git(dest, "commit", "-q", "--allow-empty", "--no-verify", "-m", BASE_SUBJECT)
        base_commit = _git(dest, "rev-parse", "HEAD").strip()
        for name in _agent_files(dest):
            _git(dest, "update-index", "--skip-worktree", "--", name)
            os.remove(os.path.join(dest, name))
    except BaseException:
        try:
            remove_tree(dest)
        except TreeError:
            pass  # the error to report is the one that made the tree fail
        raise
    return {"family": family, "pin": pinned, "patches": [{"name": e["name"], "sha256": e["sha256"]} for e in files],
            "base_commit": base_commit, "dest": dest, "source": repository, "patch_dir": patch_dir}


def make_own_tree(dest: str, commit: str | None = None) -> dict:
    """A worktree of this repository at `dest`, at `commit` (40 hexadecimal digits; `None`: its `HEAD`): firemine's own source as the tree of a code job. The commit is the base as it is: there is
    no patch to apply on it, so no `overgear base`, and `AGENTS.md` is in the tree, because its rules are this project's. What is not committed in the repository is not in the tree. A `dest` that
    exists or is not strictly inside the lab and a commit that the repository does not have are a `TreeError`, with nothing left behind. Returns the keys of `make_tree`."""
    dest = os.path.abspath(dest)
    _check_in_lab(dest)
    if os.path.lexists(dest):
        raise TreeError(f"{dest} exists")
    commit = _git(REPO_ROOT, "rev-parse", "HEAD").strip() if commit is None else commit
    if not COMMIT.fullmatch(commit):
        raise TreeError(f"a tree is made at a commit of 40 hexadecimal digits, not {commit!r}")
    try:
        _git(REPO_ROOT, "worktree", "add", "--detach", dest, commit)
    except BaseException:
        try:
            remove_tree(dest)
        except TreeError:
            pass  # the error to report is the one that made the tree fail
        raise
    return {"family": OWN, "pin": commit, "patches": [], "base_commit": commit, "dest": dest, "source": REPO_ROOT, "patch_dir": None}


def stale(tree: dict) -> str | None:
    """Why `tree` (what `make_tree` returned, or the `tree` of a variant or a job) is not what a tree of its family made now would be, as a sentence, or `None` when it is: the
    `PIN=` of the family's build script is another commit than the tree's, or a patch that the tree was made with is not a file of the family's patch directory any more, or
    is another file (a different sha256). A bump that was adopted, or a patch that was edited, makes the trees and the variants made before it stale: a result that
    compares the tree's build with one made now compares two sources. `TreeError` for a tree of a family that does not exist."""
    fam = _family(tree["family"])
    now = _SCRIPT_PIN(tree["family"])
    if tree["pin"] != now:
        return f"it was made at {tree['pin'][:12]} and {os.path.basename(fam.build_script)} pins {now[:12]} now"
    for entry in tree["patches"]:
        try:
            found = patch_files(fam.patch_dir, [entry["name"]])[0]
        except TreeError:
            return f"its patch {entry['name']} is not a file of {os.path.basename(fam.patch_dir)} any more"
        if found["sha256"] != entry["sha256"]:
            return f"its patch {entry['name']} is not the file it was made with ({entry['sha256'][:12]}): {os.path.basename(fam.patch_dir)} has {found['sha256'][:12]}"
    return None


def _unquote(name: str) -> str:
    """A path as git prints it when it holds a quote, a backslash or a control character: in double quotes, C escapes."""
    if len(name) < 2 or not (name[0] == name[-1] == '"'):
        return name
    out, body, i = bytearray(), name[1:-1], 0
    while i < len(body):
        char = body[i]
        if char != "\\" or i + 1 == len(body):
            out += char.encode("utf-8", "surrogateescape")
            i += 1
        elif body[i + 1] in "01234567":
            digits = re.match(r"[0-7]{1,3}", body[i + 1:]).group()
            out.append(int(digits, 8) & 255)
            i += 1 + len(digits)
        else:
            out.append(_QUOTED_ESCAPES.get(body[i + 1], ord(body[i + 1]) & 255))
            i += 2
    return out.decode("utf-8", "surrogateescape")


def apply_change(dest: str, patch_text: str) -> dict:
    """`git apply --reject` of `patch_text` in the tree, what it does to upstream's agent files left out (`AGENT_EXCLUDES`: the tree has none, and the scout calls a commit clean without them). `clean` is that git
    accepted every hunk of the rest; `rejected` are the paths of the `.rej` files this call wrote (what applied stays applied: git does not undo it); `report` is what git said."""
    dest = os.path.abspath(dest)
    done = _run(dest, "apply", "--reject", "--whitespace=nowarn", *AGENT_EXCLUDES, "-", text=patch_text)
    rejected = []
    for found in _REJECT.finditer(done.stderr):
        path = os.path.join(dest, _unquote(found.group(1)) + ".rej")
        if os.path.isfile(path) and path not in rejected:
            rejected.append(path)
    return {"clean": done.returncode == 0, "rejected": rejected, "report": (done.stdout + done.stderr).strip()}


def files_of(repo: str, commit: str, dest: str) -> None:
    """Put the files of the commit of `repo` in the new directory `dest`, which is no repository."""
    packed = _git(repo, "archive", commit).encode("utf-8", "surrogateescape")
    with tarfile.open(fileobj=io.BytesIO(packed)) as files:
        files.extractall(dest, filter="data")


def diff(dest: str, base_commit: str) -> str:
    """`git diff --binary` of the working tree against `base_commit`, new files included (they are marked with `git add -N` first, the
    ignored ones are not), upstream's hidden agent files left out. It applies to a tree at the same base with `apply_change`."""
    dest = os.path.abspath(dest)
    new = _git(dest, "ls-files", "-z", "--others", "--exclude-standard")
    if new:
        _git(dest, "add", "-N", "--pathspec-from-file=-", "--pathspec-file-nul", text=new)
    return _git(dest, "diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/", base_commit)


def check_tree(dest: str, base_commit: str) -> None:
    """Raises `TreeError` when the tree is not there any more: its directory or its `.git` link is missing, or git cannot find
    `base_commit` in it (the repository that it was made from is not there any more)."""
    dest = os.path.abspath(dest)
    ok = (os.path.isdir(dest) and os.path.lexists(os.path.join(dest, ".git"))
          and _run(dest, "cat-file", "-e", f"{base_commit}^{{commit}}").returncode == 0)
    if not ok:
        raise TreeError(f"tree {dest} is gone (its directory, or the repository that it was made from)")


def _gitdir_of(link: str) -> str:
    """The directory a `.git` file points to (`gitdir: <path>`, relative to the file's directory when it is not absolute)."""
    try:
        with open(link, encoding="utf-8", errors="surrogateescape") as handle:
            first = handle.readline().rstrip("\r\n")
    except OSError as error:
        raise TreeError(f"cannot read {link}: {error}: the directory is left as it is") from error
    if not first.startswith("gitdir: ") or not first[len("gitdir: "):]:
        raise TreeError(f"{link} is not a git link (no 'gitdir: <path>' line): the directory is left as it is")
    return os.path.join(os.path.dirname(link), first[len("gitdir: "):])


def _git_knows(link: str) -> bool:
    """Whether git still knows the tree whose `.git` file is `link`: the directory it points to is there, and is this tree's. Git keeps one for each
    tree, with the path of the tree's `.git` in the file `gitdir`; a checkout that was made again gives its own trees the names of the old ones."""
    directory = _gitdir_of(link)
    try:
        with open(os.path.join(directory, "gitdir"), encoding="utf-8", errors="surrogateescape") as handle:
            known = os.path.join(directory, handle.read().rstrip("\r\n"))
    except OSError:
        return os.path.exists(directory)  # no worktree's directory (a main working tree, a submodule): git says so
    return os.path.exists(known) and os.path.samefile(known, link)


def remove_tree(dest: str) -> None:
    """`git worktree remove --force` of the tree at `dest`, which must be strictly inside the lab root. The directory is deleted by this
    function only when it has no `.git`, or its `.git` file points to a directory that does not exist any more (the repository that it was
    made from is gone). When git cannot remove a worktree that it still knows (a locked one, the main working tree of a repository
    whose git directory is elsewhere), when `.git` is a directory (a checkout, with its uncommitted work), when `dest` is a symbolic
    link or its `.git` is not a git link: `TreeError`, and nothing is deleted. Quiet when there is no such directory. A `.git` file that
    points to the directory of another tree points to nothing of its own: git does not know its tree any more (`_git_knows`)."""
    dest = os.path.abspath(dest)
    _check_in_lab(dest)
    if not os.path.lexists(dest):
        return
    if os.path.islink(dest):
        raise TreeError(f"{dest} is a symbolic link: remove_tree does not delete it")
    link = os.path.join(dest, ".git")
    if os.path.isdir(link):
        raise TreeError(f"{dest} is a git checkout, not a worktree that make_tree made: remove_tree does not delete it")
    if os.path.lexists(link):
        if _git_knows(link):
            done = _run(dest, "worktree", "remove", "--force", dest)
            if done.returncode:
                raise TreeError(f"git does not remove the worktree {dest}, which is left as it is: {done.stderr.strip()}")
            return
    try:
        shutil.rmtree(dest)
    except OSError as error:
        raise TreeError(f"cannot delete {dest}: {error}") from error
