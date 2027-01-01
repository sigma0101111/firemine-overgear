"""`bumpreplay`: firemine's patches on the commit that a bump moves to, one after the other (`replay`), and the `port` code job of one that conflicts (`port_job`, `take_port`).

The replay makes a scratch tree, `<dossier>/replay`, at the new commit and goes through the patches in the order the build script applies them, each on what
the ones before it left. A patch has one of three answers, and the answer is git's, the build scripts' own: `git apply --check`, with the context exactly as
the patch has it (a patch that would need a fuzz, or a three-way merge, is no patch that applies); a patch that does not apply but applies in reverse
(`git apply -R --check`) is a change that upstream has made itself, and it is dropped (`upstream`); a patch that does neither, a patch that upstream has only
in part among them, is a `conflict`, and the replay stops there, because a later patch may depend on the one that conflicts. A patch that applies is committed
with its own author, date and message (`git am`), and written to `<dossier>/patches/<name>` as the commit has it (`git format-patch`: the same `From:`,
`Date:` and `Subject:`, without the stale `[PATCH n/m]` counts, and a diff that is what the new commit needs). The patches of `scripts/*-patches` are never written.

The replay can be
broken off anywhere and made again: it trusts the scratch tree only when it holds exactly the patches the record says it holds, as commits on top of one
`overgear base` commit, and nothing uncommitted; else it makes the tree again from the new commit and the files of `patches/`.

A patch that conflicts becomes a `port` code job (`port_job`): its base is the new commit with the patches replayed so far, in order (`code.new`'s `base`, a
tree made from the mirror), its change is the patch as firemine has it, and its checks are the family table's. A batch of that one job runs here (`run`), and
the verdict is taken (`take_port`): a job that passed is the patch, written to `patches/` with the original's header (`ported`); a job that ended with no change, after a session that
ended with the exit code 0 and left a note, says that the new commit has the change when its tree is its base (`upstream`) and that it has the rest when its tree is the hunks that applied
when the job was made, which are then the port (`ported`); any other end fails the bump.
The replay then goes on with the patches after it, on the tree that holds the port."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile

from overgear import bumpfile, code, drivers, scout, trees

# What `git format-patch` is told, so that nothing of the user's configuration is in the file: no counts, no signature, no `From:` of the committer, the usual prefixes.
_FORMAT_PATCH = ["format-patch", "-1", "--stdout", "--no-signature", "--no-numbered", "--subject-prefix=PATCH", "--no-from", "--no-notes", "--no-cover-letter",
                 "--src-prefix=a/", "--dst-prefix=b/"]


# ------------------------------------------------------------------ the replay

def _in_step(dest: str, pin_to: str, applied: int) -> bool:
    """Whether the scratch tree at `dest` is as the record says: a worktree whose history above `pin_to` is one `overgear base` commit and one commit for each of
    the `applied` patches, with nothing uncommitted and no `git am` left half done."""
    if not os.path.lexists(os.path.join(dest, ".git")):
        return False
    commits = trees._run(dest, "rev-list", "--count", f"{pin_to}..HEAD")
    changes = trees._run(dest, "status", "--porcelain", "--untracked-files=all")
    home = trees._run(dest, "rev-parse", "--absolute-git-dir")
    return (commits.returncode == 0 and commits.stdout.strip() == str(1 + applied) and changes.returncode == 0 and not changes.stdout.strip()
            and home.returncode == 0 and not os.path.exists(os.path.join(home.stdout.strip(), "rebase-apply")))


def _commit_file(tree: str, path: str, name: str) -> None:
    """Applies the patch file `path` to the tree and commits it with the author, the date and the message the file has (`git am`: no fuzz, no three-way merge,
    carriage returns kept). A file that git cannot take is a `BumpError`, and the tree is as it was."""
    done = trees._run(tree, "am", "--no-3way", "--keep-cr", "--whitespace=nowarn", "--quiet", path)
    if done.returncode:
        trees._run(tree, "am", "--abort")
        raise bumpfile.BumpError(f"{name} is not the output of git format-patch (or git could not commit it): {(done.stderr or done.stdout).strip()}")


def _lay_file(tree: str, path: str, name: str) -> None:
    """Applies one of today's patches to the tree of a carry as the build script does, and commits it. A patch of firemine need not be the output of `git format-patch` for the build, and nothing is made of its header here."""
    for words in (("apply", "--index", "--whitespace=nowarn", path), ("commit", "-q", "--allow-empty", "--no-verify", "-m", name)):
        bumpfile._git(tree, *words)


def _save_output(cwd: str, path: str, *args: str) -> None:
    """What `git args` prints in `cwd`, as the file `path`, whole or not at all. Git writes the file: a patch is bytes, not text, and an encoding that is not UTF-8 stays what it is."""
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".write.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            done = subprocess.run([*trees._GIT, "-C", cwd, *args], stdout=handle, stderr=subprocess.PIPE, env=trees._environment())
            if done.returncode:
                raise bumpfile.BumpError(f"git {args[0]} failed in {cwd}: {done.stderr.decode('utf-8', 'replace').strip()}")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _export(tree: str, commit: str, path: str) -> None:
    """`git format-patch` of `commit` as the file `path`."""
    _save_output(tree, path, *_FORMAT_PATCH, commit)


def _replay_tree(data: dict, note) -> str:
    """The scratch tree `<dossier>/replay`, as the record says it is. A tree that is not (a replay broken off between a commit and the record, a change made by
    hand) or is gone (removed by `trees.remove_tree` or deleted by hand) is made again: the new commit, then the files of `patches/` of the patches that are applied, in order."""
    dossier = bumpfile.bump_dir(data["id"])
    dest, patches = os.path.join(dossier, bumpfile.REPLAY_DIR), os.path.join(dossier, bumpfile.PATCHES_DIR)
    applied = [entry["name"] for entry in data["patches"] if entry["status"] in bumpfile.APPLIED]
    if os.path.lexists(dest):
        if _in_step(dest, data["pin_to"], len(applied)):
            return dest
        note(f"the scratch tree of bump {data['id']} is not what its record says (a replay was broken off, or the tree was changed): making it again")
        trees.remove_tree(dest)
    # A tree deleted by hand (`rm -rf`) is still registered in the mirror, and git refuses a new worktree at its path; `prune` drops only the registrations whose
    # directory is gone, and uses no network.
    bumpfile._git(bumpfile._source(data), "worktree", "prune")
    trees.make_tree(data["family"], dest, [], pin=data["pin_to"], source=bumpfile._source(data), patch_dir=patches)
    for name in applied:
        path = os.path.join(patches, name)
        if not os.path.isfile(path):
            raise bumpfile.BumpError(f"the record of bump {data['id']} counts {name} among the patches that apply, and {path} is not there")
        (_lay_file if data["carry"] and not bumpfile._is_carried(data, name) else _commit_file)(dest, path, name)
    return dest


def _conflict_why(stderr: str) -> str:
    files = scout._failed_files(stderr)
    if files:
        return "does not apply to " + ", ".join(files) + " (`git apply --check`: a hunk does not find its context in the new commit)"
    return "does not apply: " + (stderr.strip().splitlines() or ["git gave no reason"])[0]


def _check_original(entry: dict, path: str) -> None:
    """`BumpError` unless the file `path` of firemine's patch is the file the bump recorded for `entry` (its `sha256`): a patch that was edited after the bump was made would be
    replayed, ported or adopted in the form it had before, or in no form that was ever measured."""
    with open(path, "rb") as handle:
        found = hashlib.sha256(handle.read()).hexdigest()
    if found != entry["sha256"]:
        raise bumpfile.BumpError(f"patch {entry['name']} is not the file that the bump was made with ({entry['sha256'][:12]}): {os.path.dirname(path)} has {found[:12]}, so it was edited after the bump "
                        "was made; make the bump again")


def replay(bump_id: str, note=print) -> str:
    """Replays the patches that are `pending`, in order, on the scratch tree, and returns the state: `replayed` when none is left, `conflict` at the first patch
    that conflicts (its status is `conflict`, the rest stay `pending`). A patch that applies is committed and written to `patches/` (`clean`); one that applies in
    reverse is dropped (`upstream`, no file). A bump with a `conflict` patch is left as it is: the caller settles the patch (`ported`, `upstream`), and replays again.
    A second call goes on from the first pending patch on the same tree, which is made again (`_replay_tree`) when it is gone or is not what the record says. Of a carry, a patch of today is laid and its file copied as it
    is, and the carried one ends the bump (`failed`) when the engine has it already; so does a patch of today that does not apply, which the engine in use cannot have been built with."""
    data = bumpfile.load(bump_id)
    if data["state"] not in bumpfile.REPLAY_STATES:
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: only a bump that is replaying, in conflict or replayed is replayed")
    entries = data["patches"]
    stopped = next((entry for entry in entries if entry["status"] == "conflict"), None)
    pending = [entry for entry in entries if entry["status"] == "pending"]
    if stopped or not pending:
        state = "conflict" if stopped else "replayed"
        if data["state"] != state:
            data["state"] = state
            bumpfile.save(data)
        note(f"bump {bump_id}: patch {stopped['name']} conflicts" if stopped else f"bump {bump_id}: every patch has an answer")
        return state
    if data["state"] != "replaying":
        data["state"] = "replaying"
        bumpfile.save(data)
    tree = _replay_tree(data, note)
    for entry in pending:
        name = entry["name"]
        original, carried = bumpfile._original(data, name), bumpfile._is_carried(data, name)
        if not os.path.isfile(original):
            raise bumpfile.BumpError(f"patch {name} is not a file of {os.path.dirname(original)} any more: make the bump again")
        _check_original(entry, original)
        if carried and trees._run(tree, "apply", "-R", "--check", "--whitespace=nowarn", original).returncode == 0:
            entry["status"], entry["why"] = "upstream", "the patch applies in reverse (`git apply -R --check`) to the engine of today"
            data.update(state="failed", why="the engine has this change already")
            note(f"patch {name}: {data['why']}")
            bumpfile.save(data)
            return "failed"
        forward = trees._run(tree, "apply", "--check", "--whitespace=nowarn", original)
        if data["carry"] and not carried:
            if forward.returncode:
                data.update(state="failed", why=f"the patch of today {name} does not apply to the pin: {_conflict_why(forward.stderr)}")
                bumpfile.save(data)
                return "failed"
            _lay_file(tree, original, name)
            shutil.copyfile(original, os.path.join(bumpfile.bump_dir(bump_id), bumpfile.PATCHES_DIR, name))
            entry["status"] = "clean"
        elif forward.returncode == 0:
            _commit_file(tree, original, name)
            _export(tree, "HEAD", os.path.join(bumpfile.bump_dir(bump_id), bumpfile.PATCHES_DIR, name))
            entry["status"] = "clean"
        elif trees._run(tree, "apply", "-R", "--check", "--whitespace=nowarn", original).returncode == 0:
            entry["status"], entry["why"] = "upstream", "upstream has this change: the patch applies in reverse (`git apply -R --check`), so it is dropped"
        else:
            entry["status"], entry["why"] = "conflict", _conflict_why(forward.stderr)
            data["state"] = "conflict"
        note(f"patch {name}: {entry['status']}")
        bumpfile.save(data)
        if entry["status"] == "conflict":
            return "conflict"
    data["state"] = "replayed"
    bumpfile.save(data)
    return "replayed"


# ------------------------------------------------------------------ the port jobs

def _conflict(data: dict) -> dict:
    """The entry of the patch that conflicts: the first one, because the replay stops there."""
    entry = next((each for each in data["patches"] if each["status"] == "conflict"), None)
    if entry is None:
        raise bumpfile.BumpError(f"bump {data['id']} has no patch in conflict (it is {data['state']})")
    return entry


def _read_patch(data: dict, name: str, entry: dict | None = None) -> str:
    """The text of the patch `name` as it was before the bump (`_original`), with its line ends as they are: the change of a port job, which `code.new` keeps
    as a text. Given the bump's `entry` of the patch, the file must be the one the bump recorded (`_check_original`)."""
    path = bumpfile._original(data, name)
    try:
        if entry is not None:
            _check_original(entry, path)
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read()
    except OSError as error:
        raise bumpfile.BumpError(f"cannot read the patch {name}: {error.strerror or error}") from None
    except UnicodeDecodeError:
        raise bumpfile.BumpError(f"the patch {path} is not UTF-8 text: a port job takes the change as text") from None


def _subject(text: str, name: str) -> str:
    """The subject of a patch as its header says it, folded lines joined and the `[PATCH n/m]` prefix cut off; `name` for a patch with none."""
    found = re.search(r"^Subject: (.*(?:\n .*)*)", text.partition("\n\n")[0], flags=re.M)
    line = " ".join(part.strip() for part in found.group(1).split("\n")) if found else ""
    return re.sub(r"^\[PATCH[^\]]*\]\s*", "", line) or name


def _patch_files(text: str) -> list[str]:
    """The files a patch changes, in the order it names them, each once: the job's `files_hint`."""
    found: list[str] = []
    for path in re.findall(r"^diff --git a/\S+ b/(\S+)$", text, flags=re.M):
        if path not in found:
            found.append(path)
    return found


def _mail_header(text: str, name: str) -> str:
    """What comes before the diff of a patch file: the `From` line, `From:`, `Date:`, `Subject:` and the message, up to the line `---` that ends it (or the first
    diff when there is none). A file with no diff is a `BumpError`."""
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.rstrip("\r\n") == "---" or line.startswith("diff --git "):
            return "".join(lines[:index])
    raise bumpfile.BumpError(f"{name} has no diff: it is not the output of git format-patch")


def _goal(data: dict, name: str, text: str) -> str:
    if data["carry"]:
        return (f"Port the change `{_subject(text, name)}` to {data['family']} as it is today ({data['pin_to'][:12]}, with every patch of firemine already on it). The job {data['carry']['job']} made it beside other "
                "patches or on an older version, where it measured faster; the hunks that do not apply are in the task. Put the change where the code of today has it, keep all of it and what it is for, and add nothing else.")
    return (f"Port firemine's patch {name} ({_subject(text, name)}) to {data['family']} {data['ref']} ({data['pin_to'][:12]}). The tree is that upstream commit with "
            "the patches of firemine that come before this one already on it; the hunks of the patch that do not apply are in the task. Put the change where the new "
            "code has it, and keep what it is for. If the new commit already has the whole change, in this form or in another, undo the hunks of the patch that applied, leave "
            "the tree as it was at the start, and say in the note you end with where the new commit has the change: a session that ends cleanly with a tree equal to its base and that note "
            "says that upstream has the change, and the bump drops the patch (a tree equal to its base with no note is no answer, and the bump fails). If the new commit has the "
            "change only in part, keep every hunk that is still needed, the ones that applied among them, and port the rest: undo a hunk only when the new commit has it. If the hunks that "
            "applied are all that is still needed (the new commit has the rest), leave the tree as the task gave it to you, change nothing, and say in the note you end with where the new "
            "commit has the rest: a session that ends cleanly with the tree as it was given and that note says that those hunks are the port, and the bump takes the hunks that applied as "
            "the patch (the same tree with no note is no answer, and the bump fails).")


def port_job(bump_id: str, driver: str | None = None) -> str:
    """Makes the `port` code job of the patch that conflicts and returns its id (`c<N>`), recorded as the patch's `job` and in `jobs`. The job's base is the new
    commit with the patches replayed so far, in order (`code.new`'s `base`: a tree of the mirror, with the files of `patches/`); its change is the patch as firemine
    has it, its goal says which patch and where it goes, its checks are the family's table's (`scout.table`), its files are those of the patch, and its label is
    `bump-<id>-<patch>`. llama's job is the Vulkan flavour: the HIP build of the bump is the final job's to check. `driver` (`local`, `claude`) is the job's whole
    order, `None` the configuration's. A patch that has a job already is refused."""
    data = bumpfile.load(bump_id)
    if data["state"] not in bumpfile.REPLAY_STATES:
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: no job is made for it")
    entry = _conflict(data)
    name = entry["name"]
    if entry.get("job"):
        raise bumpfile.BumpError(f"patch {name} has the job {entry['job']} already")
    family = data["family"]
    text = _read_patch(data, name, entry)
    order, _ = drivers.only(driver, 1)
    job = code.new(kind="port", family=family, flavour=data["carry"]["flavour"] if data["carry"] else "vulkan" if trees.is_llama(family) else None,
                   patches=[each["name"] for each in data["patches"] if each["status"] in bumpfile.APPLIED], goal=_goal(data, name, text),
                   checks=scout.table(family)["checks"], files_hint=_patch_files(text), change=text, label=f"bump-{bump_id}-{name}", drivers=order, carries=data["carry"] and data["carry"]["job"],
                   base={"pin": data["pin_to"], "source": bumpfile._source(data), "patch_dir": os.path.join(bumpfile.bump_dir(bump_id), bumpfile.PATCHES_DIR)})
    entry["job"] = job["id"]
    data["jobs"].append(job["id"])
    bumpfile.save(data)
    return job["id"]


def _done_note(code_id: str, n: int) -> str | None:
    """What the driver said about attempt `n` of the job (`OVERGEAR_DONE.md`, the first 400 characters on one line): the one evidence of why a session left the tree as it
    was. `None` for an attempt that left no note, or an empty one."""
    try:
        with open(os.path.join(code.job_dir(code_id), "attempts", str(n), code.DONE_FILE), encoding="utf-8", errors="replace") as handle:
            text = " ".join(handle.read().split())
    except OSError:
        return None
    return ("the driver's note: " + ((text[:400] + "...") if len(text) > 400 else text)) if text else None


def _unchanged(job: dict) -> str | None:
    """What a job that ended with no change has in its tree beyond its base: the diff of the tree against its base (`""` when the tree is the base, which is what a session leaves that undid
    the hunks `new` applied; the hunks that applied when the job was made when it left the tree as it was given: `code._judge` calls that `no change` too). `None` for a job whose last attempt
    did not fail with `no change`, and for a tree that is gone, which is no answer."""
    attempts = job["attempts"]
    if not attempts or attempts[-1]["outcome"] != "failed" or attempts[-1]["why"] != "no change":
        return None
    try:
        return trees.diff(job["tree"]["dest"], job["tree"]["base_commit"])
    except trees.TreeError:
        return None


def _evidence_lacking(job: dict) -> str | None:
    """Why a job that ended with no change does not say that the new commit has the change, or `None` when it does. A tree equal to its base is also what a session leaves that
    crashed, that the brain or Claude Code failed to run, or that did nothing, so it is no evidence by itself: the last attempt's session must have ended with the exit code 0
    and left a note (`OVERGEAR_DONE.md`) that says what it found. A patch is dropped on that evidence only."""
    n = job["attempts"][-1]["n"]
    path = os.path.join(code.job_dir(job["id"]), "attempts", str(n), "result.json")
    try:
        with open(path, encoding="utf-8") as handle:
            exit_code = json.load(handle)["exit"]
    except (OSError, ValueError, KeyError, TypeError):
        return f"attempt {n} left no readable result in {path}, so its exit code is not known"
    if exit_code != 0:
        return f"the session of attempt {n} ended with " + (f"the exit code {exit_code}" if isinstance(exit_code, int) else "no exit code")
    if _done_note(job["id"], n) is None:
        return f"the session of attempt {n} left no note (OVERGEAR_DONE.md) or an empty one"
    return None


def _write_port(data: dict, name: str, text: str, note) -> None:
    """The port `text` (a job's diff against its base) as `patches/<name>`: committed on the scratch tree with the original's author, date and message (an mbox of the original's header
    and the diff, taken by `git am`), then written as the other patches are (`git format-patch`), so that the tree goes on with the port in it."""
    dossier = bumpfile.bump_dir(data["id"])
    tree = _replay_tree(data, note)
    header = _mail_header(_read_patch(data, name, next(entry for entry in data["patches"] if entry["name"] == name)), name)
    fd, mbox = tempfile.mkstemp(dir=dossier, prefix=".port.", suffix=".mbox")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="surrogateescape", newline="") as handle:
            handle.write(header + "---\n\n" + text)
        _commit_file(tree, mbox, name)
    finally:
        if os.path.exists(mbox):
            os.unlink(mbox)
    _export(tree, "HEAD", os.path.join(dossier, bumpfile.PATCHES_DIR, name))


def take_port(bump_id: str, code_id: str, note=print) -> str:
    """Takes the verdict of the port job `code_id` of the patch that conflicts, and returns the bump's state. `passed`: the job's diff becomes `patches/<name>` with the
    original's header (`_write_port`) and the patch is `ported`. `failed` with no change (`_unchanged`), whose last attempt's session ended with the exit code 0 and left a note
    (`_evidence_lacking`: without that evidence the same trees are what a crashed or idle session leaves, and the bump is `failed` instead, as a patch must never be dropped or
    shortened on no evidence; with it the patch is still marked `unproven`, because the note is the only evidence there is: `adoptable` asks for git's proof or the user's words): when the tree is the base, the new commit has the change, and the patch is `upstream` (dropped, no file), with the driver's note as evidence; when the tree
    is not (the hunks that applied when the job was made, which the session kept and added nothing to), the new commit has the rest, and those hunks are the port: the patch is `ported`
    with that diff. Any other end (`failed`, `refused`, `escaped`, or a port that does not apply to the scratch tree): the bump is `failed`, with the job's `why`. In the first cases the
    bump is `replaying` again, for `replay` to go on with the patches after the patch. A job with no verdict yet, a job that is not the patch's, and a job made on another base than
    the bump's now are `BumpError`s with nothing changed."""
    data = bumpfile.load(bump_id)
    if data["state"] not in bumpfile.REPLAY_STATES:
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: no port job is taken")
    entry = _conflict(data)
    name = entry["name"]
    if entry.get("job") != code_id:
        raise bumpfile.BumpError(f"{code_id} is not the job of {name} (its job is {entry.get('job')})")
    job = code.load(code_id)
    applied = [each["name"] for each in data["patches"] if each["status"] in bumpfile.APPLIED]
    if job["tree"]["pin"] != data["pin_to"] or [patch["name"] for patch in job["tree"]["patches"]] != applied:
        raise bumpfile.BumpError(f"job {code_id} was made on the commit {job['tree']['pin'][:12]} with the patches {', '.join(patch['name'] for patch in job['tree']['patches']) or 'none'}, "
                        f"and the bump is at {data['pin_to'][:12]} with {', '.join(applied) or 'none'}: the record of the bump was changed after the job was made, and no command makes the job of a patch "
                        f"again (`port_job` refuses a patch that has one), so make the bump again (`scripts/overgear bump new {data['family']} --to {data['ref']}`)")
    kept = _unchanged(job) if job["state"] == "failed" and not data["carry"] else None  # a carried change is kept whole or given up: a note is no reason to cut it
    port, how = None, None
    if job["state"] == "passed":
        port, how = trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]), "passed"
        entry_why = f"ported by job {code_id} (it did not apply: {entry.get('why') or 'no reason recorded'})"
    elif kept is not None and kept.strip() and _evidence_lacking(job) is None:
        port, how = kept, "ended with no change after the hunks that applied"
        entry_why = (f"ported by job {code_id} from the hunks of the patch that applied (it did not apply whole: {entry.get('why') or 'no reason recorded'}): the job ended with no change, "
                     f"so the new commit has the rest ({_done_note(code_id, job['attempts'][-1]['n'])})")
    if port is not None:
        try:
            if not port.strip():
                raise bumpfile.BumpError(f"job {code_id} passed with no change in its tree: there is nothing to write as {name}")
            _write_port(data, name, port, note)
        except bumpfile.BumpError as error:
            data.update(state="failed", why=f"the port of {name} (job {code_id}) {how}, and it cannot be taken: {error}")
            bumpfile.save(data)
            return "failed"
        entry["status"], entry["why"] = "ported", entry_why
        entry["unproven"] = how != "passed"  # a port whose job passed its checks was tried; one made of the hunks that applied rests on the driver's note
    elif kept is not None and not kept.strip():
        lacking = _evidence_lacking(job)
        if lacking:
            data.update(state="failed", why=f"the port job {code_id} of {name} ended with no change and a tree equal to its base, and nothing says that the new commit has the change "
                                            f"({lacking}): the patch is not dropped, because a session that failed leaves that tree too")
            bumpfile.save(data)
            return "failed"
        entry["status"] = "upstream"
        entry["unproven"] = True  # `replay`'s own `upstream` is git's proof (the patch applies in reverse); this one is a local model's word
        entry["why"] = (f"the new commit has this change: the port job {code_id} ended with no change and a tree equal to its base, so the patch is dropped "
                        f"({_done_note(code_id, job['attempts'][-1]['n'])})")
    elif job["state"] in ("failed", "refused", "escaped"):
        data.update(state="failed", why=f"the port job {code_id} of {name} is {job['state']}: {job['why']}")
        bumpfile.save(data)
        return "failed"
    else:
        raise bumpfile.BumpError(f"job {code_id} is {job['state']}: it has no verdict yet")
    note(f"patch {name}: {entry['status']} (job {code_id})")
    data.update(state="replaying", why=None)
    bumpfile.save(data)
    return "replaying"


# ------------------------------------------------------------------ repair

def _next_number(data: dict) -> int:
    """The number of the next repair patch: one above the highest number among the names of the bump's patches, the dropped ones too, because a repair that took the number of a dropped
    patch would be named by that patch's row in the README tables (`bumpdocs._row_patches`)."""
    number = max((int(entry["name"][:4]) for entry in data["patches"] if re.match(r"\d{4}-", entry["name"])), default=0) + 1
    if number > 9999:
        raise bumpfile.BumpError(f"the patches of bump {data['id']} are numbered up to {number - 1}: a repair patch has no number of four digits left")
    return number
