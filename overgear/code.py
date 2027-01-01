"""`code`: code jobs, the places where a headless driver changes an engine's source and overgear builds and judges the result.

A code job is one directory, `<lab>/code/c<N>/` (`paths.lab_root()`): `JOB.json` (the state of the job), `TASK.md` (what the driver reads),
`tree/` (a worktree of the family's checkout, or of the scout's mirror at another commit for a pin bump: `new`'s `base`; made by `trees.make_tree`), `attempts/<n>/` (the driver's log, its diff, its result), and
`variant/` (the build of the tree, `variants.build` with the job's id as the variant id). The files are in REFERENCE.md.

A job may change firemine itself and no engine (`trees.OWN`, the kind `overgear-fix`, `drivers.OWN_KIND`): it is made from a clue that a campaign raised, whose evidence is in `evidence/`, and its tree is a
worktree of this repository. Every attempt of it is of its kind (the task is `overgear-fix.md`, with the last failure in it), and its change may touch nothing of `codejudge.FROZEN_OWN`: what raises a clue, what runs
and judges the job, what a verdict is made from. A change that passed is carried to another commit as a `port` with no driver.

The life of a job, by its `state`: `new` (made, not yet prechecked); `ready` (the runner has tried every check on the unchanged base, the took-effect
ones failing there and the others passing there, and a driver may make an attempt); `attempting` (a driver's session is running); `built` (the attempt
left a change that builds, the checks are still to run); `passed`; `failed`; `refused` (the runner's precheck: no check can fail, or a check fails on
the base and so no variant can pass it, or the base does not build); `escaped` (a session changed something outside
the tree). A check that its maker let wait for the speed series of the job (`late`) may be missing when the job passes: the job owes it then (`owed`), and it is `proved`, which is what its change
needs to go anywhere, only when that check passed too (`record_owed`); one that fails ends the job. This module makes the jobs, runs one attempt and records the checks; the batch runner owns the order, the checks that need
the GPU and the choice of the driver, and calls `attempt`, `record_checks` and `next_driver`. A clean `port` is `driverless`: no driver is asked, the
runner calls `build_driverless`, which builds it as attempt 1 with no driver and sets `built`.

An attempt is one fresh session of a driver (`overgear.drivers.session`) on the job's `TASK.md`. After it overgear, not the driver, checks:

1. the firemine repository and the family's checkout are as they were (the output of `git status --porcelain` and a digest of
   `git diff HEAD`), and so is the scout's mirror when the job's tree is a worktree of it (its refs, its `HEAD` and its worktrees: a pin bump's job): a session that changed any of them
   is `escaped`, which ends the job, because it did what it was told it could not do;
2. a `fix` session that wrote `CHECK-BROKEN: <why>` in its `OVERGEAR_DONE.md` says that the failure is the check's own, and one of an `overgear-fix` job, from the first on, that the clue is no defect: the
   job is `refused` with its words;
3. the diff of the tree against its base is not one that an earlier attempt of the job had (`result.json` keeps `diff_sha256`: the same diff gets the same verdict, so
   no session, build or GPU turn is spent again, and the job is `failed`; but a session that was cut at its limit of turns gave no answer: its attempt is a failed one like any other, and
   the next is told what the earlier one failed on), is not empty, and for a driver's attempt on a `port` job it is not the diff that `new` left after it
   applied the change (`applied_diff_sha256`: the clean hunks are in the tree from the start, so a session that did nothing would otherwise build the partial port), unless the machine ended the
   build or the checks of that very diff (a driverless port that nothing has judged: the session was right to leave it, and it is built and checked again); a `port` made with
   no change at all (an empty `change`, which `new` allows for an order with no driver) is built as its base is, and its empty diff is no `no change`;
4. the diff removes or changes no line of code of what judges the change (`codejudge._judge_edits`: `tests/`, the parity programs and tests of Strata, the CPU backend of llama.cpp, the
   `add_test` lines): the judges are built from the session's own tree, and the session may add to them and not edit them; else `the change edits a test`, before any build.
   A change to firemine itself that touches a frozen file is failed before that (`codejudge._put_back_frozen`), and what it adds to a test that is there may not turn it off or cut it short (`codejudge._python_edits`);
5. the tree builds (`variants.build`, tests included).

A failed attempt, and a built one whose checks fail (`record_checks`), is a `fix` attempt of the same job for the next session: `TASK.md` is
written again (whole or not at all) from `fix.md` with the last 60 lines of what failed (and, for a `port` job, the paths of `CHANGE.patch` and
`CONFLICTS.md`, which `new` saved because the first task, which held the rejected hunks, is gone), and the job is `ready` while some driver of its
order has attempts left (`drivers.ATTEMPTS` each), else `failed`. It is `failed` at once when the runner knows that no attempt can pass what failed (`record_checks`' `over`). The tree is not reset: the next session starts from what the last one left (but for a frozen file, which is put back: by the judge, or before
the next session when the attempt was not judged).
A driverless build that the machine ended (a check that timed out, a SIGKILL) is no session's to repair: the job is `ready`, with its task and its tree as they were, for overgear to build it once more
(`overgears_turn`, `MACHINE_RETRIES`), and only when the machine ends that one too does it go to its drivers as above.
A job that ended `failed` may be made again, once, for a model that has not worked on it (`again`): each attempt names the model that its session ran on.

Both long processes are bounded here, because the default `run` of `variants.build` has no timeout and stops only its child: a session runs in a
process group of its own and `SESSION_TIMEOUT_S` ends it, a build (`build` gives `variants.build` a bounded `run`) runs in a group of its own and
`BUILD_TIMEOUT_S` ends it. A group is stopped with `arms.stop_group`, on a timeout and on every other way out, an interrupt included. A session's group is not all of
it: Claude Code starts its Bash commands in groups of their own, and a `scripts/overgear code build` that a session left in the background would go on compiling into the job's
`variant/build`. So the session also runs in a systemd scope of its own (`containment`; a token in its environment where no user manager runs), which is stopped with it on every
way out and by `recover` after an overgear that was killed.

An interrupted attempt looks at the repositories again before it re-raises, and counts against its driver, unless the caller says it does not (`attempt`'s
`counts`: the batch runner, when `batch pause` or the end of its window stopped the session, which is no attempt of the driver): that one is `paused`.
A session that makes the same call again and again is stopped (`overgear.repeats`) and its attempt `repeats itself`: that says nothing of the work, so the attempt of a local model is given back, and the next session
finds what was repeated at the end of its task. A model that has done so `MAX_REPEATS` times on a job makes no more attempts on it (`worn_out`): the batch runner gives the job to the next brain.
An overgear that was killed cannot look again: `attempt` records the snapshot
and the process groups in `result.json` while the attempt runs, and `recover` uses them to mend a job left `attempting`. A job that becomes
`escaped` loses its `variant/VARIANT.json` (`set_state`)."""

from __future__ import annotations

import fcntl
import contextlib
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from firemine import config as firemine_config
from overgear import arms, cli, codejudge, fsio, gate, jobs, paths, powerlog, repeats, selfcheck, trees, variants
from overgear import checks as _checks
from overgear import drivers as _drivers
from overgear import kernel as _kernel
from overgear.common import now as _now

STATES = ("new", "ready", "attempting", "built", "passed", "failed", "refused", "escaped")
CODE_DIR = "code"
JOB_FILE, TASK_FILE, DONE_FILE = "JOB.json", "TASK.md", "OVERGEAR_DONE.md"
# What a `port` job keeps beside its task, for every attempt: the whole change as a patch, and the hunks that did not apply.
CHANGE_FILE, CONFLICTS_FILE = "CHANGE.patch", "CONFLICTS.md"
# What a job keeps of its checks, to be read: `<job>/checks/<name>/` holds the check's script and the sources that it names (`sources`).
CHECKS_DIR = "checks"
# The evidence of the clue that a job on firemine itself is made from, `<job>/evidence/<name>`: a session reads only its job's directory.
EVIDENCE_DIR = "evidence"
TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
# A session that has not ended after this long, and a build that has not, are stopped (the whole process group) and the attempt fails.
SESSION_TIMEOUT_S = 7200
BUILD_TIMEOUT_S = 3600
# What a failure puts in the next task: the last lines of a log, and at most this many characters of them (a line of a build can be huge).
TAIL_LINES = 60
TAIL_CHARS = 8000
# `TASK.md` is passed to the driver as the argument of `-p`, and Linux refuses one argument of more than 128 KiB.
MAX_TASK_BYTES = 100_000
# The outcome of an attempt whose session made the same call again and again and was stopped (`overgear.repeats`), and how many of them a model makes on a job before the job is another model's (`worn_out`).
REPEATS = "repeats itself"
MAX_REPEATS = 2
# The outcomes of an attempt that is no verdict on the job's work: the task of the next attempt is still the first one (after a repetition, with what was repeated), and nothing is judged by them.
NO_VERDICT = ("interrupted", "paused", REPEATS)
# A failed attempt that the machine ended and not the diff (`machine` of its `result.json`) is no verdict on its diff either (`_earlier_verdict`): a build or a check that was killed by
# SIGKILL (the memory guard, the OOM killer) or SIGTERM (`machine_signal`), or ran out of time. A session that reads `timed out` and changes nothing leaves the diff for the check to run on again; a
# program that crashed on its own (SIGSEGV, SIGABRT) or exited with its own code says something of the diff.
MACHINE_SIGNALS = (-9, -15)
_BUILD_END = re.compile(r"timed out after|exited (-?\d+)\b")
# How many builds of a `driverless` job that the machine ended overgear makes again itself (`overgears_turn`) before a driver is asked: a session that is told to repair a commit that nothing has judged edits it,
# and what is measured under the commit's name has to be the commit. A change that hangs the card itself ends the second one too.
MACHINE_RETRIES = 1
KEYS = ("kind", "family", "flavour", "patches", "goal", "checks", "late", "files_hint", "change", "label", "drivers", "exact", "commits", "carries")
_CODE_ID = re.compile(r"c[0-9]+")
_FIELD = re.compile(r"\{\{(\w+)\}\}")
_FENCE = "````"
_FROM_A_CLUE = "an %s job is made from a clue: scripts/overgear clues fix <id>" % _drivers.OWN_KIND


class CodeError(ValueError):
    pass


# ------------------------------------------------------------------ the job's files

def code_root() -> str:
    return os.path.join(paths.lab_root(), CODE_DIR)


def job_dir(code_id: str) -> str:
    if not isinstance(code_id, str) or not _CODE_ID.fullmatch(code_id):
        raise CodeError("no code job %r (the ids look like c1, c2, ...)" % (code_id,))
    return os.path.join(code_root(), code_id)


def load(code_id: str) -> dict:
    """The job's `JOB.json`."""
    path = os.path.join(job_dir(code_id), JOB_FILE)
    try:
        with open(path, encoding="utf-8") as handle:
            job = json.load(handle)
    except FileNotFoundError:
        raise CodeError("no code job %s (%s does not exist)" % (code_id, path)) from None
    except (OSError, ValueError) as error:
        raise CodeError("code job %s: cannot read %s: %s" % (code_id, path, error)) from None
    if not isinstance(job, dict) or job.get("id") != code_id:
        raise CodeError("%s is not the record of code job %s" % (path, code_id))
    return job


def job_of_variant(variant_id: str) -> dict | None:
    """The code job whose build the variant `variant_id` is (a job's variant has the job's id: `c<N>`), or `None` for any other variant. `CodeError`
    for an id that looks like a job's and is no job."""
    return load(variant_id) if isinstance(variant_id, str) and _CODE_ID.fullmatch(variant_id) else None


def save(job: dict) -> None:
    """Writes the whole job file, under a lock on the job's directory."""
    directory = job_dir(job["id"])
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        fsio.write_json(os.path.join(directory, JOB_FILE), job)
    finally:
        os.close(fd)


def set_state(job: dict, state: str, why: str | None = None) -> None:
    """The job's state (and `why`, the reason a failure, a refusal or an escape gives; `None` otherwise), saved. A job that becomes `escaped`
    loses its `variant/VARIANT.json`."""
    if state not in STATES:
        raise CodeError("unknown state %r; the states are %s" % (state, ", ".join(STATES)))
    job["state"] = state
    job["why"] = why
    if state == "escaped":  # nothing may measure the change of a session that left its tree: `variants.load` finds no record
        job["variant"] = None
        try:
            os.unlink(os.path.join(job_dir(job["id"]), "variant", "VARIANT.json"))
        except FileNotFoundError:
            pass
    save(job)


def owed(job: dict) -> list[str]:
    """The checks of the job that were not run before it `passed`, because they may wait for its series (`late`): none for a job that was made before there were such checks."""
    return job.get("owed") or []


def proved(job: dict) -> bool:
    """Whether every check of the job passed: it is `passed` and owes none. Its change is carried, landed or built on only then."""
    return job["state"] == "passed" and not owed(job)


def state_words(job: dict) -> str:
    """The state of the job for a reader: `passed (check backend-ops not run)` for one that owes a check, never `passed` alone."""
    if job["state"] != "passed" or not owed(job):
        return job["state"]
    return "passed (%s %s not run)" % ("check" if len(owed(job)) == 1 else "checks", ", ".join(owed(job)))


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _tail(path: str) -> str:
    """The last `TAIL_LINES` lines of a log, at most `TAIL_CHARS` characters of them."""
    try:
        text = "\n".join(_read_text(path).splitlines()[-TAIL_LINES:])
    except OSError as error:
        return "(no log: %s)" % error
    return text[-TAIL_CHARS:]


# ------------------------------------------------------------------ the task

def base_variant_id(tree: dict, flavour: str | None) -> str:
    """The id of the variant that is the job's base unchanged, `<family>-<flavour or x>-<12 hex>`: the digest is over the pin and the base
    patches in order (name and sha256), so the jobs that start from the same base share one variant."""
    digest = hashlib.sha256()
    digest.update(tree["pin"].encode("ascii") + b"\n")
    for patch in tree["patches"]:
        digest.update(patch["name"].encode("utf-8") + b"\0" + patch["sha256"].encode("ascii") + b"\n")
    return "%s-%s-%s" % (tree["family"], flavour or "x", digest.hexdigest()[:12])


def _describe_check(check: dict, directory: str) -> str:
    expect = check["expect"]
    found = ["exit code %d" % expect["exit"]]
    if "stdout_matches" in expect:
        found.append("an output that matches `%s`" % expect["stdout_matches"])
    if "count" in expect:
        count = expect["count"]
        bounds = ["at least %d" % count["min"]] if "min" in count else []
        bounds += ["at most %d" % count["max"]] if "max" in count else []
        found.append("`%s` matching %s times in the output" % (count["pattern"], " and ".join(bounds)))
    text = "- `%s`: `%s` must give %s." % (check["name"], shlex.join(check["argv"]), " and ".join(found))
    if check["took_effect"]:
        text += " It fails on the unchanged tree: it is the proof that your change took effect."
    if check["gpu"]:
        text += " It needs the GPU, so overgear runs it later, not you."
    files = os.path.join(directory, CHECKS_DIR, check["name"])
    if os.path.isdir(files):
        text += " Its script and the sources of its programs are in `%s`: read them when it fails, they are what runs." % files
    return text


def _render(template: str, values: dict) -> str:
    text = _read_text(os.path.join(TEMPLATES, template + ".md"))
    return _FIELD.sub(lambda found: str(values[found.group(1)]), text)


def _port_note(job: dict) -> str:
    """The section of a `fix` task that points a port job's session to the change and to the hunks that did not apply (the first task, the `port`
    one, had them in its text; a later task has only what failed). Empty for any other job."""
    if job["kind"] != "port":
        return ""
    directory = job_dir(job["id"])
    return ("## The change you are porting\n\nThis job ports a change onto this tree. The hunks that did not apply are in `%s`, each with the file it "
            "belongs to, and the whole change, as a patch, is in `%s`. Read them again before you edit: the change is what the tree has to end up doing.\n\n"
            % (os.path.join(directory, CONFLICTS_FILE), os.path.join(directory, CHANGE_FILE)))


def _bump_note(job: dict) -> str:
    """The sentence of `port.md` that says what the tree is when the job is a pin bump's (its base is a commit of another source than the family's checkout:
    `new`'s `base`): not firemine's pin, and only the patches that come before the change in firemine's list. Empty for any other job."""
    tree = job["tree"]
    if trees.is_own(job["family"]) or os.path.realpath(tree["source"]) == os.path.realpath(trees.FAMILIES[job["family"]].checkout):
        return ""
    return (" Here the commit is not firemine's pin but a newer upstream commit (%s) that a pin bump is moving to, and \"firemine's patches\" are the ones that come "
            "before the change you port in firemine's list: they are already in the tree, as they applied to that commit or as earlier jobs of the bump ported them, "
            "and the change you port is the next one." % tree["pin"][:12])


def _kernels_note(job: dict) -> str:
    """The sentence of the tasks' last section that asks for the `Kernels:` line, when a check of the job reads what the session named (`{kernels}`): empty for any other job."""
    if not any("{kernels}" in word for check in job["checks"] for word in check["argv"]):
        return ""
    return (" If your change touches a kernel, or changes which kernels run, end it with a line `Kernels: name, name` that names every one of them (the name of the "
            "`__global__` function, or of the function that launches it), and `Kernels: none` when it touches none: a check that runs the tests of the kernels (`parity`) "
            "holds the change to that list, and a name that no test that ran mentions fails it.")


def _bench_note(job: dict) -> str:
    """The section of a `patch` or `fix` task that tells the driver that a kernel can be timed alone, when a check of the job is the kernel bench (`overgear.kernel.check_of`): where to write the
    bench, what to make it from (the header and the example are copied to the job's `checks/kernel-bench/`, the only place it can read them), that it may not run it, what overgear does with it and
    what the check judges. Ends with a blank line, so that the next heading follows it. Empty for any other job."""
    if not any(check["name"] == _kernel.CHECK_NAME for check in job["checks"]):
        return ""
    files = os.path.join(job_dir(job["id"]), CHECKS_DIR, _kernel.CHECK_NAME)
    if any(check["name"] == _kernel.CHECK_NAME and _kernel.FASTER in check["argv"] for check in job["checks"]):
        cases, time_ = "three", ("And when the new kernel is faster nowhere: the check fails when no shape takes %d %% less time than the old kernel with the same results. That is no speed of the engine, because a kernel "
                                 "alone is none: a series of the whole engine gives that word after your job passed." % _kernel.MIN_GAIN_PERCENT)
    else:
        cases, time_ = "two", "It never judges a time, because a kernel alone is no speed of the engine."
    return ("## The kernel bench\n\n"
            "overgear can time a kernel alone, the old one against the new one, and compare both outputs with a reference in double precision, before any engine runs with it. If your change is a "
            "kernel (a `__global__` function), write its bench at `%s/%s`: a HIP program made from `%s` as `%s` is. It holds the old kernel (copy its code into the bench before you change it: the library that the bench "
            "links is the tree's, and has the new one) and the new one (call the engine's own), the shapes that the goal names for the part, and the reference computed on the CPU in double precision; it "
            "prints one JSON line for each shape. You may run no program, "
            "so you do not run it: after your build overgear builds it with the tree's own objects and runs it on the card, and the check `%s` writes `KERNEL.json` (the old time and the new one at each "
            "shape, and their distances from the reference) beside its log. The check fails in %s cases. At a shape where the new kernel gives other results than the reference allows (a "
            "distance over twice the old kernel's and over the tolerance that your bench says, which counts for %d %% of the largest |reference| at most, or a distance that is not finite). "
            "And at a shape that is a wrong bench: the old kernel's distance from the reference is %d %% of the largest |reference| or more, or is not finite, so your copy of the old kernel "
            "or your reference is not the engine's computation, and nothing is judged there. %s Leave no bench when "
            "your change is no kernel.\n\n"
            % (job["tree"]["dest"], _kernel.BENCH_FILE, os.path.join(files, _kernel.HEADER), os.path.join(files, "kernbench-example.hip"), _kernel.CHECK_NAME,
               cases, round(100 * _kernel.TOLERANCE_CAP), round(100 * _kernel.OLD_FAR), time_))


def _judges_note(job: dict) -> str:
    """What the tasks' rule on tests says after the tests. For a llama.cpp family, what else judges a change (`codejudge._JUDGE_LLAMA`), and so may only gain lines: nothing in the file's name says that
    it is a test (the judges of another family are all tests and parity programs). For a `port`, the lines that `codejudge._judge_edits` takes as the commit's own, without which the task forbids what
    the change does there, and what it takes from nobody: a whole file that is deleted or renamed, as the tree has it once such a change is applied."""
    words = ""
    if trees.is_llama(job["family"]):
        words = " or of the CPU backend (`ggml/src/ggml-cpu/`: the other backends are compared with it, so its files only gain lines, and a line that is there stays as it is and where it is)"
    if job["kind"] == "port":
        words += (", unless the change you port (`%s`) itself removes, changes or moves that line (then it goes as that change says; but a whole file of these is never deleted or renamed, "
                  "even where that change does it: put the old file back as it was)" % CHANGE_FILE)
    return words


def _evidence_note(job: dict) -> str:
    """The files of the clue's evidence, a line each, for the task of a job on firemine itself."""
    directory = os.path.join(job_dir(job["id"]), EVIDENCE_DIR)
    names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
    return "\n".join("- `%s`" % os.path.join(directory, name) for name in names) or "- (none: what the goal says is all that is known)"


def _frozen_note() -> str:
    """`codejudge.FROZEN_OWN`, a line for each kind of file."""
    return "\n".join("- %s: %s" % (what, ", ".join("`%s`" % name for name in names)) for what, names in codejudge.FROZEN_OWN.items())


def _task(job: dict, template: str, attempt: int, conflicts: str = "", failure: str = "") -> str:
    """`TASK.md` from the `template` (one of `drivers.KINDS`). `overgear-fix` is the task of the first attempt too, which has no `failure`: it gets the section that tells it with its heading."""
    directory = job_dir(job["id"])
    if failure and template == _drivers.OWN_KIND:
        failure = "## What went wrong\n\n%s\n\n" % failure
    overgear = os.path.join(trees.REPO_ROOT, "scripts", "overgear")
    hints = "\n".join("- `%s`" % hint for hint in job["files_hint"]) or "- (none named: look for them in the tree)"
    text = _render(template, {
        "conflicts_file": os.path.join(directory, CONFLICTS_FILE), "change_file": os.path.join(directory, CHANGE_FILE), "port": _port_note(job), "bump": _bump_note(job), "judges": _judges_note(job),
        "id": job["id"], "family": job["family"], "goal": job["goal"].strip(), "tree": job["tree"]["dest"], "job_dir": directory, "kernels": _kernels_note(job), "bench": _bench_note(job),
        "files": hints, "build": "%s code build %s" % (overgear, job["id"]), "diff": "%s code diff %s" % (overgear, job["id"]),
        "checks": "\n".join(_describe_check(check, directory) for check in job["checks"]), "done": os.path.join(directory, DONE_FILE),
        "attempt": attempt, "conflicts": conflicts, "failure": failure, "clue": job.get("clue"), "commit": job["tree"]["pin"][:12], "evidence": _evidence_note(job), "frozen": _frozen_note()})
    if len(text.encode("utf-8")) > MAX_TASK_BYTES:
        raise CodeError("the task of job %s is %d bytes, more than the %d a prompt may be: shorten the goal or the change"
                        % (job["id"], len(text.encode("utf-8")), MAX_TASK_BYTES))
    return text


def _write_task(job: dict, text: str) -> None:
    """`TASK.md`, whole or not at all: a session that starts, or a reader, never finds half of a task."""
    fsio.write_text(os.path.join(job_dir(job["id"]), TASK_FILE), text)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def _conflicts(tree: str, applied: dict) -> str:
    """What `apply_change` could not apply, for `TASK.md`: what git said and each `.rej` file's text with its path in the tree. The `.rej`
    files are deleted, so that they never enter the diff."""
    parts = ["What git said:", _FENCE, applied["report"], _FENCE]
    for path in applied["rejected"]:
        parts += ["", "Rejected hunks of `%s`:" % os.path.relpath(path[:-len(".rej")], tree), _FENCE, _read_text(path).rstrip("\n"), _FENCE]
        os.unlink(path)
    return "\n".join(parts)


# ------------------------------------------------------------------ new

def _check_base(base, own: bool) -> None:
    """Refuses a `base` that is not `{"pin", "source", "patch_dir"}`: a commit of 40 hexadecimal digits and two directories that exist. That the source
    is a repository of the lab is `trees.make_tree`'s to refuse. The base of a job on firemine itself (`own`) is `{"pin"}`, a commit of this repository and nothing else."""
    places = () if own else ("source", "patch_dir")
    if not isinstance(base, dict) or set(base) != {"pin", *places}:
        raise CodeError("base must be null or an object with %s, not %r" % ("the key pin alone" if own else "the keys pin, source and patch_dir", base))
    if not (isinstance(base["pin"], str) and trees.COMMIT.fullmatch(base["pin"])):
        raise CodeError("base.pin must be a commit of 40 hexadecimal digits, not %r" % (base["pin"],))
    for key in places:
        if not (isinstance(base[key], str) and os.path.isdir(base[key])):
            raise CodeError("base.%s must be a directory that exists, not %r" % (key, base[key]))


def _review_refusal(family: str, commits: list[str], pin: str) -> str | None:
    """Why a port job of `family` that carries `commits` on the base commit `pin` may not be made or built, as a sentence, else None. For a family whose code is a stranger's
    (`trees.REVIEWED_FAMILIES`: an open pull request) the job names the upstream commits it carries and each of them, and the commit its tree is based on, has a dated row in the
    table of reviewed pins of the family's README (`trees.unreviewed`): a `--tree` build compiles the tree and its checks run it on the card, and the rule (AGENTS.md, that README) is
    that code of a pull request is built and run only from a commit whose static review is recorded there. None for any other family."""
    if family not in trees.REVIEWED_FAMILIES:
        return None
    where = trees.review_where(family)
    if not commits:
        return ("a port job of %s must name the upstream commits it carries (`commits`): %s's code is a stranger's (an open pull request's), and a tree of it is built, and its tests "
                "run on the card, only for a commit whose static review is a row of the table of reviewed pins in %s (AGENTS.md)" % (family, family, where))
    pending = trees.unreviewed(family, [*commits, pin])
    if pending:
        return ("%s's code is a stranger's (an open pull request's), and a tree of it is built, and its tests run on the card, only for a commit whose static review is a row of the "
                "table of reviewed pins in %s (AGENTS.md): %s %s none. Ask the user whether that exact commit may be reviewed; with the yes, read its difference against the last "
                "reviewed pin and write the row (the full 40-digit hash, the date, what was read)"
                % (family, where, ", ".join(sha[:12] for sha in dict.fromkeys(pending)), "has" if len(set(pending)) == 1 else "have"))
    return None


def carries_problem(family: str, carries: str, pin: str) -> str | None:
    """Why the change of the job `carries` may not be built on the commit `pin` of `family`, as a sentence, else None. The carried change is firemine's own, so for a family whose code is a stranger's
    (`trees.REVIEWED_FAMILIES`) what needs a dated row in the table of reviewed pins is the commit it is built on, and each upstream commit that the job names, or a job whose change it carries itself."""
    commits, seen = [], set()
    while carries and carries not in seen:
        seen.add(carries)
        job = load(carries)
        commits += job.get("commits") or []
        carries = job.get("carries")
    pending = list(dict.fromkeys(trees.unreviewed(family, [pin, *commits])))
    if not pending:
        return None
    return ("%s's code is a stranger's (an open pull request's), and a change is carried only onto a commit, and from commits, whose static review is a row of the table of reviewed pins in %s "
            "(AGENTS.md): %s %s none" % (family, trees.review_where(family), ", ".join(sha[:12] for sha in pending), "has" if len(pending) == 1 else "have"))


def change_of(job: dict) -> str:
    """The change of a job as text: what its tree has over its base, or what `clean` kept of it when the tree is gone. CodeError when neither can be read, and when the tree is not what was built and judged."""
    try:
        record = json.loads(_read_text(os.path.join(job_dir(job["id"]), "variant", "VARIANT.json")))
    except (OSError, ValueError):
        record = {}
    try:
        text = trees.diff(job["tree"]["dest"], job["tree"]["base_commit"])
    except trees.TreeError as error:
        if not record.get("change"):
            raise CodeError("the change of job %s cannot be read: %s" % (job["id"], error)) from None
        path = os.path.join(job_dir(job["id"]), "variant", record["change"])
        try:
            with open(path, encoding="utf-8", errors="surrogateescape", newline="") as handle:
                text = handle.read()
        except OSError as gone:
            raise CodeError("the change of job %s cannot be read: %s: %s" % (job["id"], path, gone.strerror or gone)) from None
    if record.get("diff_sha256") not in (None, _digest(text)):
        raise CodeError("the tree of job %s is not what was built and judged: it was changed since" % job["id"])
    return text


def _changed_lines(text: str) -> dict:
    """What a diff does, whatever the numbers of its lines: for each file (its two names) how it changes and the lines that it adds and removes, in order."""
    return {(each["path"], each["old"]): (each["new"], each["deleted"], each["renamed"], each["binary"], each["added"], each["removed"]) for each in codejudge._diff_files(text)}


def files_of(job: dict) -> list[str]:
    """The files that the change that a `port` was given names, each by its old name too when it has another."""
    return sorted({name for key in _changed_lines(_read_text(os.path.join(job_dir(job["id"]), CHANGE_FILE))) for name in key if name})


def ported_otherwise(job: dict) -> list[str]:
    """The files of the change that a `port` was given in which its tree does not add and remove the lines of the change, whatever their numbers: what a session wrote in another way, put in another file or left out."""
    given, made = _changed_lines(_read_text(os.path.join(job_dir(job["id"]), CHANGE_FILE))), _changed_lines(change_of(job))
    return sorted({key[0] for key in given if made.get(key) != given[key]})


def _check_carries(kind, family, change, base, commits, carries) -> None:
    """Refuses a job that says that it carries the change of the job `carries` and does not: it is no `port`, it names commits of its own, that job is none of the family or did not pass every check (`proved`), or `change` does not add and
    remove exactly the lines of that job's, file by file. And, for a family whose code is a stranger's, a commit with no review row (`carries_problem`)."""
    if kind != "port":
        raise CodeError("only a port job carries the change of another (a %s job writes its own code)" % kind)
    if commits:
        raise CodeError("a job that carries the change of %s names no commits of its own: those of that job count" % carries)
    job = load(carries)
    if job["family"] != family or not proved(job):
        raise CodeError("job %s is %s, of %s: a job of %s carries only the change of one of its own family that passed" % (carries, state_words(job), job["family"], family))
    theirs, ours = _changed_lines(change_of(job)), _changed_lines(change or "")
    if any(each[3] for each in theirs.values()):
        raise CodeError("the change of job %s has a binary file, whose content nobody can hold a carried change to" % carries)
    if not theirs or ours != theirs:
        apart = sorted({key[0] for key in {*ours, *theirs} if ours.get(key) != theirs.get(key)})
        raise CodeError("the change is not the one of job %s: %s" % (carries, "it differs in " + ", ".join(apart) if apart else "that job changed nothing"))
    problem = carries_problem(family, carries, base["pin"] if base is not None else trees.pin(family))
    if problem:
        raise CodeError(problem)


def review_problem(job: dict) -> str | None:
    """Why the tree of the job may not be built, as a sentence, else None (`_review_refusal`; `carries_problem` for a job that carries the change of another): a `port` job of a family whose code is a stranger's
    whose record names no commit, or a commit (or a base) that the table of reviewed pins has no row for, now. The record is read as it is, so a row that was taken out of the table after the job was made refuses
    it too. A `patch` or `fix` job is code that a session writes itself, not the pull request's, and no check can see what a driver has put in it: feeding it the fork's diff is
    forbidden to a driver (RULES.md)."""
    if job["kind"] != "port":
        return None
    if job.get("carries"):
        return carries_problem(job["family"], job["carries"], job["tree"]["pin"])
    return _review_refusal(job["family"], job.get("commits") or [], job["tree"]["pin"])


def _check_commits(kind, family, change, base, commits, carries=None) -> list[str]:
    """The `commits` of a job as a list (none: empty), refused when they are not upstream commits of 40 hexadecimal digits without repeats, when the job is not a `port`, or, for a family
    whose code is a stranger's (`_review_refusal`), when the job names none or a commit or its base has no review row, or when its `change` is not the patch of exactly these commits as the
    scout's mirror has them (`scout.change`: a hand-made job with the diff of an unreviewed commit would otherwise carry it under a reviewed commit's name). A job that `carries` the change of
    another is held to that job's change instead (`_check_carries`)."""
    commits = [] if commits is None else commits
    if not isinstance(commits, list) or not all(isinstance(sha, str) and trees.COMMIT.fullmatch(sha) for sha in commits) or len(set(commits)) != len(commits):
        raise CodeError("commits must be a list without repeats of upstream commits of 40 hexadecimal digits each, not %r" % (commits,))
    if commits and kind != "port":
        raise CodeError("only a port job carries commits (a %s job writes its own code)" % kind)
    if carries is not None:
        _check_carries(kind, family, change, base, commits, carries)
        return commits
    if kind == "port" and family in trees.REVIEWED_FAMILIES:
        why = _review_refusal(family, commits, base["pin"] if base is not None else trees.pin(family))
        if why:
            raise CodeError(why)
        from overgear import scout  # here, not at the top: `scout` imports this module
        try:
            patch = "".join(scout.change(family, sha, offline=True) for sha in commits)
        except scout.ScoutError as error:
            raise CodeError("the change of a port job of %s is held to the commits it names, and their patches cannot be read from the scout's mirror (scout %s again, with the "
                            "network, to fetch them): %s" % (family, family, error)) from None
        if change != patch:
            raise CodeError("the change of this port job is not the patch of the commits it names (%s) as the scout's mirror has them: %s's code is a stranger's, and a change that is "
                            "not a reviewed commit's own patch is code that was not reviewed" % (", ".join(sha[:12] for sha in commits), family))
    return commits


def _check_own(kind, family, patches, drivers, clue, evidence) -> None:
    """Refuses what a job on firemine itself cannot be made of: another kind than `overgear-fix` (but for the `port` with no driver, which carries a change that passed), no clue, patches, an evidence that is
    not files. And, for the job of an engine, that kind, a clue and an evidence."""
    if not trees.is_own(family):
        if kind == _drivers.OWN_KIND:
            raise CodeError("an %s job changes firemine itself: its family is %s, not %r" % (kind, trees.OWN, family))
        if clue is not None or evidence is not None:
            raise CodeError("only a job that changes firemine itself has a clue and its evidence, not one of the family %s" % family)
        return
    if kind != _drivers.OWN_KIND and not (kind == "port" and drivers == []):
        raise CodeError("firemine itself is changed by an %s job, or by a port that no driver works on (`drivers=[]`), not by a %s job" % (_drivers.OWN_KIND, kind))
    if not (isinstance(clue, str) and clue.strip()):
        raise CodeError(_FROM_A_CLUE)
    if patches:
        raise CodeError("the tree of firemine itself is a commit as it is: it takes no patches, not %r" % (patches,))
    named = evidence if isinstance(evidence, dict) else {None: evidence}
    if evidence is not None and not all(isinstance(name, str) and name == os.path.basename(name) and name not in ("", ".", "..") and isinstance(text, str) for name, text in named.items()):
        raise CodeError("evidence must be an object of plain file names and their texts, not %r" % (evidence,))


def _check_arguments(kind, family, flavour, patches, goal, checks, files_hint, change, label, drivers, base, exact, commits, clue, evidence, carries=None, late=None) -> tuple[list[dict], list[str]]:
    """Refuses what a job cannot be made of, before anything is made; returns the validated checks and the commits (`_check_commits`)."""
    own = trees.is_own(family)
    if kind not in _drivers.KINDS:
        raise CodeError("unknown kind %r; the kinds are %s" % (kind, ", ".join(_drivers.KINDS)))
    if family not in trees.FAMILIES and not own:
        raise CodeError("unknown engine family %r; the families are %s" % (family, ", ".join(trees.FAMILIES)))
    _check_own(kind, family, patches, drivers, clue, evidence)
    if trees.is_llama(family):
        if flavour not in variants.FLAVOURS:
            raise CodeError("a %s job needs a flavour, one of %s, not %r" % (family, ", ".join(variants.FLAVOURS), flavour))
    elif flavour is not None:
        raise CodeError("a %s job has no flavour, only llama.cpp does (got %r)" % (family, flavour))
    if not isinstance(patches, list) or not all(isinstance(name, str) for name in patches):
        raise CodeError("patches must be a list of patch file names, not %r" % (patches,))
    if not isinstance(goal, str) or not goal.strip():
        raise CodeError("a job needs a goal: what the driver is to do")
    if not isinstance(files_hint, list) or not all(isinstance(name, str) for name in files_hint):
        raise CodeError("files_hint must be a list of paths, not %r" % (files_hint,))
    if label is not None and not isinstance(label, str):
        raise CodeError("label must be a string, not %r" % (label,))
    if not isinstance(exact, bool):
        raise CodeError("exact must be true or false, not %r" % (exact,))
    if kind == "port" and not (isinstance(change, str) and (change.strip() or (change == "" and drivers == []))):
        raise CodeError("a port job needs the change to port: a patch as text (an empty change is the job of an order with no driver, `drivers=[]`: nothing to port, and nobody to port it)")
    if kind != "port" and change is not None:
        raise CodeError("only a port job has a change (a %s job has the goal)" % kind)
    if base is not None:
        _check_base(base, own)
    if drivers is not None:
        if not isinstance(drivers, list) or any(driver not in _drivers.DRIVERS for driver in drivers) or len(set(drivers)) != len(drivers):
            raise CodeError("drivers must be a list without repeats of %s (an empty one: no driver works on the job), not %r" % (", ".join(_drivers.DRIVERS), drivers))
    if not isinstance(checks, list) or not checks:
        raise CodeError("a job needs checks: a list of checks, at least one that can fail")
    valid = [_checks.validate(check) for check in checks]
    names = [check["name"] for check in valid]
    for name in sorted(set(names)):
        if names.count(name) > 1:
            raise CodeError("two checks are named %r: the names of a job's checks are unique" % name)
    _checks.require_took_effect(valid)
    may_wait = [check["name"] for check in valid if not check["took_effect"]]
    if late is not None and (not isinstance(late, list) or any(name not in may_wait for name in late) or len(set(late)) != len(late)):
        raise CodeError("late must be a list without repeats of names of the job's checks, none of them a took_effect check (%s), not %r" % (", ".join(may_wait) or "the job has no other", late))
    return valid, _check_commits(kind, family, change, base, commits, carries)


def _make_job_dir() -> str:
    """A new `<lab>/code/c<N>` (the next number after the highest), made under a lock so that two calls never get the same one."""
    root = code_root()
    os.makedirs(root, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        numbers = [int(name[1:]) for name in os.listdir(root) if _CODE_ID.fullmatch(name)]
        directory = os.path.join(root, "c%d" % (max(numbers, default=0) + 1))
        os.mkdir(directory)
        return directory
    finally:
        os.close(fd)


def _check_files(directory: str, checks: list[dict]) -> None:
    """`<job>/checks/<name>/` for each check that has a script (`sh -c <script>`: `script.sh`) or names `sources` (copied from the repository, a file or a directory): a
    driver reads only its job's directory, and a check that fails for its own reasons (a tool that does not compile, a marker that is not in the build) is something it
    must be able to see. A source that is not in the repository is a `CodeError`."""
    for check in checks:
        target = os.path.join(directory, CHECKS_DIR, check["name"])
        if check["argv"][:2] == ["sh", "-c"] and len(check["argv"]) > 2:
            os.makedirs(target, exist_ok=True)
            fsio.write_text(os.path.join(target, "script.sh"), check["argv"][2] + "\n")
        for path in check.get("sources", []):
            source = os.path.join(trees.REPO_ROOT, path)
            destination = os.path.join(target, os.path.basename(path))
            if os.path.isdir(source):
                shutil.copytree(source, destination, dirs_exist_ok=True)
            elif os.path.isfile(source):
                os.makedirs(target, exist_ok=True)
                shutil.copyfile(source, destination)
            else:
                raise CodeError("check %s names the source %s, which is not in the repository (%s)" % (check["name"], path, trees.REPO_ROOT))


def _discard(directory: str) -> None:
    """What a `new` that failed leaves: nothing."""
    try:
        trees.remove_tree(os.path.join(directory, "tree"))
    except trees.TreeError:
        pass  # the error to report is the one that made the job fail
    shutil.rmtree(directory, ignore_errors=True)


def new(kind: str, family: str, flavour: str | None, patches: list[str], goal: str, checks: list[dict], files_hint: list[str],
        change: str | None = None, label: str | None = None, drivers: list[str] | None = None, base: dict | None = None, exact: bool = False,
        commits: list[str] | None = None, clue: str | None = None, evidence: dict[str, str] | None = None, again_of: str | None = None,
        brain: str | None = None, carries: str | None = None, late: list[str] | None = None) -> dict:
    """Makes a code job and returns its `JOB.json`. `patches` are the names of the patches that make the base (`trees.make_tree`): files of the family's patch
    directory when `base` is `None`, else of `base["patch_dir"]`. `base` is `None`: the base is the family's checkout at its pin. Else it is `{"pin": <40 hex
    digits>, "source": <repository of the lab>, "patch_dir": <directory>}`: the base is that commit of that repository (a pin bump's new commit, from the
    scout's mirror) with those patches, and the job's `tree` keeps the three, which the runner makes the job's base from.
    A `port` applies `change` (a patch as text): when every hunk applies the job is `driverless`, else the rejected hunks are in `TASK.md`
    for the driver. Every port keeps the change as `CHANGE.patch` and the rejected hunks as `CONFLICTS.md` in the job's directory, which the tasks of
    its later attempts point to, and records the digest of the tree's diff as the apply left it (`applied_diff_sha256`). `checks` are validated, their names are unique, and one of them has `took_effect`: a job that no check can fail is refused
    before anything is made. `late` names those of them that may wait for the speed series of the job (`overgear.batch`: a check that takes minutes of the GPU, of a change that is seldom faster): the job passes
    without them and then `owes` them, and nothing is done with its change until they passed (`proved`). `drivers` replaces the configured order for this job (`None`: `config["overgear"]["drivers"]`, else the default). An empty list is an order
    with no driver in it: a `driverless` job of it is built as it is, and a build or a check that fails ends it `failed`, with no `fix` task and no session ever run on its tree
    (a bump's final job, whose tree must be what the patch files say). A `port` with an empty `change` (`""`) is allowed for such an order and no other: there is nothing to apply, so
    the job is `driverless` with its tree equal to its base, and it is built as that base is (a bump whose every patch is upstream's: the final job is the bare new commit).
    `exact` says that the change promises to move no number the engine computes (a family's `exact`: fewer kernel launches, bit for bit): the job keeps it, and the numerics of its
    variant (`overgear.batch`) pass only when the arm reproduces the base bit for bit. `commits` are the upstream commits (40 hexadecimal digits each) that a `port` carries, and
    the job records them. For a family whose code is a stranger's (`trees.REVIEWED_FAMILIES`) a `port` must name them, each (and the commit its tree is based on) must have a row in the
    family's table of reviewed pins, and its `change` must be exactly their patch as the scout's mirror has them, else `CodeError` with nothing made (`_check_commits`): the scout names
    the commit it ports, and a hand-made job of the fork's diff is refused where it enters, as `build` refuses its tree again (`review_problem`).
    A job on firemine itself (the family `trees.OWN`, which has no flavour and no patches) is of the kind `overgear-fix`, or the `port` with `drivers=[]` that carries a change that passed once to another commit.
    Its tree is this repository at its `HEAD`, or at the commit of a `base` that is `{"pin": <40 hex digits>}`. `clue` is the id of the clue that it is made from, which the job keeps, and `evidence` is what
    is known of it, a text for each plain file name, written to the job's `evidence/` where the session reads it. A job of an engine has neither. `again_of` is the failed job that this one makes
    again and `brain` the registered model that it is made for, which the job keeps (`again` gives them, and nobody else).
    `carries` is the `proved` job of the same family whose change a `port` has (`bump new --carry`): `change` has to add and remove the lines of that job's change, file by file, whatever their numbers, and the job
    names no `commits` of its own (`_check_carries`)."""
    valid, commits = _check_arguments(kind, family, flavour, patches, goal, checks, files_hint, change, label, drivers, base, exact, commits, clue, evidence, carries, late)
    directory = _make_job_dir()
    code_id = os.path.basename(directory)
    try:
        destination = os.path.join(directory, "tree")
        tree = trees.make_own_tree(destination, (base or {}).get("pin")) if trees.is_own(family) else trees.make_tree(family, destination, patches, **(base or {}))
        conflicts, driverless, applied_diff = "", False, None
        if kind == "port":
            applied = trees.apply_change(tree["dest"], change) if change else {"clean": True, "rejected": [], "report": ""}  # no change: nothing for git to read
            driverless = applied["clean"]
            conflicts = ("Every hunk of the change applied." if change else "The change is empty: there was nothing to apply.") if driverless else _conflicts(tree["dest"], applied)
            # What the job's attempts keep (a later task does not repeat the hunks), and the tree as the apply left it: a session that leaves
            # it so has changed nothing (`_judge`).
            fsio.write_text(os.path.join(directory, CHANGE_FILE), change)
            fsio.write_text(os.path.join(directory, CONFLICTS_FILE), conflicts)
            applied_diff = _digest(trees.diff(tree["dest"], tree["base_commit"]))
        job = {"id": code_id, "kind": kind, "family": family, "flavour": flavour, "label": label, "clue": clue, "again_of": again_of, "brain": brain, "tree": tree, "goal": goal,
               "checks": valid, "late": list(late or []), "files_hint": list(files_hint), "commits": commits, "carries": carries, "drivers": list(drivers) if drivers is not None else None, "driverless": driverless, "exact": exact,
               "applied_diff_sha256": applied_diff, "state": "new", "why": None, "owed": [], "attempts": [], "drivers_used": {}, "base_variant": None, "variant": None}
        os.makedirs(os.path.join(directory, "attempts"))
        _check_files(directory, valid)
        for name, text in (evidence or {}).items():
            os.makedirs(os.path.join(directory, EVIDENCE_DIR), exist_ok=True)
            fsio.write_text(os.path.join(directory, EVIDENCE_DIR, name), text)
        _write_task(job, _task(job, kind, 1, conflicts=conflicts, failure="No attempt has run yet: the goal above is what failed." if kind == "fix" else ""))
        save(job)  # last: the job exists once its file does
    except BaseException:
        _discard(directory)
        raise
    return job


def _made_again(code_id: str) -> str | None:
    """The job that `again` made of the job `code_id`, None when there is none."""
    for name in sorted(filter(_CODE_ID.fullmatch, os.listdir(code_root())), key=lambda name: int(name[1:])):
        with contextlib.suppress(CodeError):  # a job that is being made has no record yet
            if load(name).get("again_of") == code_id:
                return name
    return None


def _attempt_of(job: dict, brain: str) -> int | None:
    """The number of the first attempt of the job whose session ran on the model `brain`, None when there is none. An attempt that a pause stopped was given back to its driver, so it is
    none. One that was recorded before the attempts named their model counts as made by the brain that the configuration gives to the job's kind today."""
    for each in job["attempts"]:
        if each["outcome"] == "paused":
            continue
        if "model" in each:
            model = each["model"]
        else:
            model = _drivers.brain(firemine_config.load(), job["kind"]) if each["driver"] == "local" else None
        if model == brain:
            return each["n"]
    return None


def again(code_id: str, brain: str) -> dict:
    """Makes the `failed` job `code_id` once more, for the registered model `brain`, which has not worked on it, and returns the new `JOB.json` (its `again_of` is the first job, its
    `brain` the model). What is asked and what judges it are the first one's: the kind, the family, the goal, the checks and those that may wait, the files, the change of a `port`, the clue and its evidence. The
    tree is of today: the family's pin with every patch of firemine, or this repository at its `HEAD`; a base that the first job had of its own (a pin bump's commit, an exam's older
    patches) is not carried over. Its one driver is `local`, which runs the brain that its batch is given (`batch.new(brain=...)`): the `brain` of the job.

    Refuses (CodeError), with nothing made: a job that is not `failed` (a `refused` one has a check that cannot judge, an `escaped` one touched what it must not); a `port` that no driver
    works on; a job that was made again from another, or was made again already (a finding gets two brains); a `brain` that the launcher cannot start (`drivers.startable`), which would use up
    the second try; and a job on which `brain` made an attempt (`_attempt_of`)."""
    job = load(code_id)
    if job["state"] != "failed":
        raise CodeError("job %s is %s, not failed: only a job that failed is made again" % (code_id, job["state"]))
    if job["kind"] == "port" and job["drivers"] == []:
        raise CodeError("job %s carries a change that no driver works on: there is nothing in it for another brain" % code_id)
    if job.get("again_of"):
        raise CodeError("job %s was made again from %s already: a finding gets two brains, not three" % (code_id, job["again_of"]))
    second = _made_again(code_id)
    if second:
        raise CodeError("job %s was made again already, as %s: a finding gets two brains, not three" % (code_id, second))
    if not _drivers.startable(firemine_config.load(), brain):
        raise CodeError("the brain %s is no registered model whose file is on the disk; `scripts/firemine models` lists them" % brain)
    n = _attempt_of(job, brain)
    if n:
        raise CodeError("%s made attempt %d of job %s: a job is made again for another brain" % (brain, n, code_id))
    from overgear import scout  # here, not at the top: `scout` imports this module
    directory = job_dir(code_id)
    kept = os.path.join(directory, EVIDENCE_DIR)
    return new(job["kind"], job["family"], job["flavour"], [] if trees.is_own(job["family"]) else scout.patches(job["family"]), job["goal"], job["checks"], job["files_hint"],
               change=selfcheck._text(os.path.join(directory, CHANGE_FILE)) if job["kind"] == "port" else None, label=job["label"] + "-again" if job["label"] else None, drivers=["local"],
               exact=job.get("exact", False), commits=job.get("commits"), carries=job.get("carries"), clue=job.get("clue"), late=job.get("late"),
               evidence={name: selfcheck._text(os.path.join(kept, name)) for name in sorted(os.listdir(kept))} if os.path.isdir(kept) else None, again_of=code_id, brain=brain)


# ------------------------------------------------------------------ build

def bounded_run(on_start=None, step: str | None = None):
    """The `run` that `variants.build` starts the build script with: in a session of its own, for at most `BUILD_TIMEOUT_S` (`subprocess.
    TimeoutExpired` after that), and the whole group is stopped on every way out, an interrupt included (`subprocess.run` stops only the
    child). `on_start(pgid)` is told the group's id once it runs. `step` names the build for the load log: it is kept as a step of the CPU
    (`powerlog.watching`, `gpu=False`) while the script runs, and a step that the machine went off with is refused before the script starts
    (`powerlog.PowerOffError`). None for a build that is inside another step already (`improve` builds under the GPU lock, which is its own step). What a session edited runs in a build, so the script
    stands behind a wall that hides the user's credentials (`selfcheck.without_keys`): `selfcheck.SelfcheckError` when the machine cannot make it, before the script starts."""
    def run(argv, **kwargs):
        wall = selfcheck.without_keys()
        with powerlog.watching(step, gpu=False) if step else contextlib.nullcontext():
            proc = subprocess.Popen([*wall, *argv], start_new_session=True, **kwargs)
            try:
                if on_start:
                    on_start(proc.pid)
                return subprocess.CompletedProcess(argv, selfcheck.exit_code(proc.wait(timeout=BUILD_TIMEOUT_S)))
            finally:
                arms.stop_group(proc, arms.KILL_GRACE_S)
    return run


def _check_tree(job: dict) -> None:
    """`trees.check_tree` of the job's tree. The `TreeError` of one that `clean` took (`overgear.leftovers`), also when that removal was cut, says so, and where what it changed is."""
    try:
        trees.check_tree(job["tree"]["dest"], job["tree"]["base_commit"])
    except trees.TreeError:
        directory = os.path.join(job_dir(job["id"]), "variant")
        try:
            record = json.loads(_read_text(os.path.join(directory, "VARIANT.json")))
        except (OSError, ValueError):
            record = {}
        # A tree that has its link to the repository was made again since, or the removal was cut before it took it: it is gone as any other.
        if not record.get("change") or os.path.lexists(os.path.join(job["tree"]["dest"], ".git")):
            raise
        raise trees.TreeError("job %s was cleaned%s: its tree is gone, and what it changed is in %s"
                              % (job["id"], " on " + record["cleaned"][:10] if record.get("cleaned") else "", os.path.join(directory, record["change"]))) from None


def build_step(code_id: str) -> str:
    """The step that the load log and the record of a power-off name for the build of the job `code_id`."""
    return "code build %s" % code_id


def build(code_id: str, note=print, on_start=None) -> dict:
    """Builds the job's tree into `<job dir>/variant` as variant `code_id`, tests included, and returns its `VARIANT.json`. A build that fails
    or takes longer than `BUILD_TIMEOUT_S` is a `variants.VariantError`, a tree that is gone a `trees.TreeError`. A `port` job of a family whose code is a stranger's whose record
    names no reviewed commit (`review_problem`) is a `CodeError` before anything is built. `on_start(pgid)` is told the
    process group of the build script when it starts. It does not touch `JOB.json`: the driver runs it while an attempt, which owns the
    file, is running."""
    job = load(code_id)
    problem = review_problem(job)
    if problem:
        raise CodeError("job %s: %s" % (code_id, problem))
    _check_tree(job)
    directory = os.path.join(job_dir(code_id), "variant")
    try:
        return variants.build(job["family"], job["tree"], code_id, job["flavour"], True, note=note, out_dir=directory, run=bounded_run(on_start, build_step(code_id)))
    except subprocess.TimeoutExpired:
        log = os.path.join(directory, "build.log")
        raise variants.VariantError("the build of variant %s timed out after %g s; the last lines of %s:\n%s"
                                    % (code_id, BUILD_TIMEOUT_S, log, _tail(log))) from None


# ------------------------------------------------------------------ the session

# The variable that every process of a session carries (the session's environment is inherited by whatever it starts), when no systemd user manager gives the
# session a control group of its own: its value is this session's alone, and the sweep (`_sweep`) finds by it what the session left running.
SESSION_VARIABLE = "OVERGEAR_SESSION"
# How long `_stop_scope` and `_sweep` give what they stopped to end, once for SIGTERM and again for SIGKILL.
SCOPE_POLL_S = 0.05
SYSTEMCTL_TIMEOUT_S = 30.0


def own_unit(cgroup_file: str = "/proc/self/cgroup") -> str | None:
    """The unit of the user's systemd manager that this process runs in (the `overgear-<slug>-<job>-<time>.scope` of a batch that `overgear.jobs` started, or the scope of
    the terminal or editor a batch was started from): the last part of its control group when that is a `.scope` or a `.service` under `user@<uid>.service`. None for a process of
    the login session (the system manager's: a user manager cannot depend on one), or when there is none."""
    try:
        with open(cgroup_file, encoding="utf-8") as stream:
            lines = stream.read().strip().splitlines()
    except OSError:
        return None
    path = lines[-1].split(":", 2)[-1] if lines else ""
    name = os.path.basename(path)
    return name if re.search(r"/user@\d+\.service/", path) and name.endswith((".scope", ".service")) else None


def containment(code_id: str, n: int, cgroup_file: str = "/proc/self/cgroup") -> dict:
    """What keeps the processes of attempt `n` of job `code_id` together, so that stopping the session stops everything it started: Claude Code starts its Bash shells in
    process groups of their own (`detached`), so the group of the session does not hold the `scripts/overgear code build` that a session runs in the background. `words` is what goes
    in front of the session's command to give it a control group of its own (`jobs.own_scope`: a transient systemd scope `overgear-code-<id>-a<n>-<time>`, whose members are every
    process the session starts, however it detaches); it is empty where no systemd user manager runs, and then `token` is the value of `SESSION_VARIABLE` in the session's
    environment, which `_sweep` looks for. `scope` is the scope's name, else None (and `token` None when there is a scope).

    The scope is bound to the unit that this process runs in (`own_unit`: `BindsTo=` and `After=`, as `firemine.supervisor.own_scope` binds an engine to the launcher's service):
    a scope of its own would otherwise outlive a batch that was killed (SIGKILL, the OOM killer), whose job `overgear.jobs` stops by its scope when it finds the job lost, and the
    session would go on, editing the tree and building, until `recover` came to it. A scope stops when its last process is gone, so the unit of a killed batch stops, and the
    session's scope with it."""
    words = jobs.own_scope("code", "%s-a%d" % (code_id, n))
    unit = next((word[len("--unit="):] + ".scope" for word in words if word.startswith("--unit=")), None)
    parent = own_unit(cgroup_file) if words else None
    if parent:
        words = [*words[:-1], "-p", "BindsTo=" + parent, "-p", "After=" + parent, "--"]
    return {"words": words, "scope": unit, "token": None if unit else "%s-a%d-%d" % (code_id, n, time.time_ns())}


def _systemctl(*args: str) -> subprocess.CompletedProcess | None:
    """`systemctl --user <args>`, its output captured; None where there is no `systemctl` or it does not answer in `SYSTEMCTL_TIMEOUT_S`."""
    tool = shutil.which("systemctl")
    if tool is None:
        return None
    try:
        return subprocess.run([tool, "--user", *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=SYSTEMCTL_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def _scope_active(unit: str) -> bool:
    """Whether the systemd scope `unit` still has processes (it is `active`, or going down). A scope that is gone, or no manager to ask, is not."""
    found = _systemctl("is-active", unit)
    return found is not None and found.stdout.strip() in ("active", "activating", "deactivating")


def _stop_scope(unit: str, grace_s: float) -> str:
    """Stops every process of the scope `unit`: SIGTERM to all of them, SIGKILL after `grace_s` seconds when some are still there. `"gone"` when the scope was not
    active (nothing was sent), `"stopped"` when it was and is no more; `CodeError` when it is still active after the SIGKILL."""
    if not _scope_active(unit):
        return "gone"
    for number, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, arms.KILL_GRACE_S)):
        _systemctl("kill", "--signal=%d" % number, unit)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and _scope_active(unit):
            time.sleep(SCOPE_POLL_S)
        if not _scope_active(unit):
            return "stopped"
    raise CodeError("the scope %s still has processes after SIGKILL: stop it by hand (systemctl --user stop %s)" % (unit, unit))


def _tagged(token: str) -> list[int]:
    """The processes (not this one) whose environment holds `SESSION_VARIABLE=<token>`: what a session started inherits it. Only the user's processes can be read."""
    needle = b"\0%s=%s\0" % (SESSION_VARIABLE.encode("ascii"), token.encode("utf-8"))
    found = []
    for name in os.listdir("/proc"):
        if name.isdigit() and int(name) != os.getpid():
            try:
                with open("/proc/%s/environ" % name, "rb") as stream:
                    if needle in b"\0" + stream.read() + b"\0" and gate.alive(int(name)):
                        found.append(int(name))
            except OSError:
                continue
    return found


def _sweep(token: str, grace_s: float) -> str:
    """Stops every process that carries `token` (`_tagged`): SIGTERM, SIGKILL after `grace_s` seconds. `"gone"` when none was there, `"stopped"` otherwise;
    `CodeError` for one that survives SIGKILL. The way a session's leftovers are found where no systemd user manager gives it a scope."""
    left = _tagged(token)
    if not left:
        return "gone"
    for number, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, arms.KILL_GRACE_S)):
        for pid in left:
            try:
                os.kill(pid, number)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and any(gate.alive(pid) for pid in left):
            time.sleep(SCOPE_POLL_S)
        left = [pid for pid in left if gate.alive(pid)] + [pid for pid in _tagged(token) if pid not in left]
        if not left:
            return "stopped"
    raise CodeError("the processes %s of a session are still there after SIGKILL" % ", ".join(map(str, left)))


def _stop_leftovers(entry: dict, grace_s: float) -> str:
    """What a session left behind, by what `containment` recorded for it (`scope`, or `token`): `"gone"` or `"stopped"`, as `_stop_scope` and `_sweep` say."""
    return _stop_scope(entry["scope"], grace_s) if entry.get("scope") else _sweep(entry["token"], grace_s) if entry.get("token") else "gone"


def _run_session(argv: list[str], env: dict, cwd: str, log_path: str, on_start=None, timeout_s: float | None = None, contain: dict | None = None) -> int:
    """The default runner: the session in a process group of its own, its output in `log_path`, no stdin. `subprocess.TimeoutExpired` after
    `timeout_s` (`SESSION_TIMEOUT_S` when it is `None`). The group is stopped on every way out: a member left running would go on editing the tree.
    `on_start(pgid)` is told the group's id once the session runs. A Claude Code session is followed while it runs, and `repeats.Repeats` when it makes the same call again and again.

    `contain` (what `containment` returns) is the session's whole reach: the session starts in the control group it names (`words` in front of its command), or
    carries its `token` in its environment where there is none, and on every way out whatever is left in it, the commands that the session started in groups of their own
    included, is stopped too (`_stop_leftovers`): Claude Code's Bash tool runs a command `detached`, so stopping the session's own group would leave a
    `scripts/overgear code build` compiling into the job's `variant/build` beside the next work of the machine."""
    contain = contain or {"words": [], "scope": None, "token": None}
    if contain["words"]:
        env = {**env, "XDG_RUNTIME_DIR": env.get("XDG_RUNTIME_DIR") or jobs.user_runtime_dir() or ""}
    elif contain["token"]:
        env = {**env, SESSION_VARIABLE: contain["token"]}
    argv = repeats.named(argv)
    with open(log_path, "wb") as log:
        proc = subprocess.Popen([*contain["words"], *argv], env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if on_start:
                on_start(proc.pid)
            return repeats.wait(proc, argv, env, SESSION_TIMEOUT_S if timeout_s is None else timeout_s)
        finally:
            arms.stop_group(proc, arms.KILL_GRACE_S)
            _stop_leftovers(contain, arms.KILL_GRACE_S)


def _git_output(repository: str, *args: str) -> bytes:
    """What `git <args>` prints in `repository`, read as the state of it: a repository that git cannot read is a `CodeError`, because a session that could not be checked
    must not pass as one that was."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")} | {"LC_ALL": "C"}
    done = subprocess.run(["git", "-C", repository, "--no-optional-locks", *args], capture_output=True, env=env)
    if done.returncode:
        raise CodeError("cannot read the state of %s, so a session could not be checked: git %s said %s"
                        % (repository, args[0], done.stderr.decode("utf-8", "replace").strip()))
    return done.stdout


def _git_state(repository: str) -> dict:
    """What a repository holds that is not committed: `git status --porcelain` (which files) and a digest of `git diff HEAD` (what is in the
    files that were already changed, which the status shows the same before and after an edit)."""
    status = _git_output(repository, "status", "--porcelain=v1")
    diff = _git_output(repository, "diff", "HEAD", "--binary", "--no-color")
    return {"files": sorted(status.decode("utf-8", "replace").splitlines()), "digest": hashlib.sha256(diff).hexdigest()}


def _mirror_state(repository: str) -> dict:
    """What a session could change in the repository that the job's tree is a worktree of when it is not the family's checkout (the scout's mirror: a bare clone, which has no
    working tree to compare): `files` holds a line for every ref with the object it is at (`ref <name> <sha>`), the ref its `HEAD` names (`HEAD <ref>`) and every worktree
    of it by path (`worktree <path>`, the job's own tree among them). The commits that a session makes in its own tree move that tree's `HEAD`, which is none of these."""
    refs = _git_output(repository, "for-each-ref", "--format=ref %(refname) %(objectname)")
    head = _git_output(repository, "rev-parse", "--symbolic-full-name", "HEAD")
    worktrees = _git_output(repository, "worktree", "list", "--porcelain")
    lines = refs.decode("utf-8", "replace").splitlines() + ["HEAD " + head.decode("utf-8", "replace").strip()]
    lines += [line for line in worktrees.decode("utf-8", "replace").splitlines() if line.startswith("worktree ")]
    return {"files": sorted(lines)}


def _snapshot(job: dict) -> dict:
    """The repositories whose state tells that a session did something outside its tree, by name: the firemine repository, the family's checkout and, for a job whose tree is
    a worktree of another repository (a pin bump's, of the scout's mirror), that one. The checkout of a job on firemine itself is the firemine repository."""
    family = job["family"]
    if trees.is_own(family):
        return {"firemine": _git_state(trees.REPO_ROOT)}
    checkout = trees.FAMILIES[family].checkout
    found = {"firemine": _git_state(trees.REPO_ROOT), "%s checkout" % family: _git_state(checkout)}
    source = job["tree"]["source"]
    if os.path.realpath(source) != os.path.realpath(checkout):
        found["%s mirror" % family] = _mirror_state(source)
    return found


def _escaped(before: dict, after: dict) -> str | None:
    """Why the session was outside its tree, when it was: which repository changed and how."""
    why = []
    for where in before:
        if before[where] == after[where]:
            continue
        old, new_ = set(before[where]["files"]), set(after[where]["files"])
        files = sorted(old ^ new_)[:10]
        why.append("%s changed: %s" % (where, "; ".join(files) if files else "the contents of files that were already changed"))
    return "a session changed files outside its tree (%s)" % " and ".join(why) if why else None


# ------------------------------------------------------------------ an attempt

def _order(job: dict, config: dict) -> list[str]:
    return job["drivers"] if job["drivers"] is not None else _drivers.order(job["kind"], config)


def worn_out(job: dict, model: str) -> bool:
    """Whether the sessions of `model` repeated themselves `MAX_REPEATS` times on the job: another model is asked for it."""
    return sum(each["outcome"] == REPEATS and each.get("model") == model for each in job["attempts"]) >= MAX_REPEATS


def next_driver(job: dict, config: dict, claude_left: int, local: bool = True) -> str | None:
    """The driver that makes the job's next attempt: the first of its order (`job["drivers"]`, else `drivers.order`) that has made fewer than
    `drivers.ATTEMPTS` attempts on it, and, for `claude`, only while `claude_left` (what the batch may still ask of it) is above 0, and for `local` only while
    some model can still make it (`local`; not when each is `worn_out`). `None` when the job has no driver left."""
    for driver in _order(job, config):
        if job["drivers_used"].get(driver, 0) >= _drivers.ATTEMPTS or (driver == "claude" and claude_left <= 0) or (driver == "local" and not local):
            continue
        return driver
    return None


def _attempt_dir(code_id: str, n: int) -> str:
    return os.path.join(job_dir(code_id), "attempts", str(n))


def _result_path(code_id: str, n: int) -> str:
    return os.path.join(_attempt_dir(code_id, n), "result.json")


def _save_result(code_id: str, result: dict) -> None:
    fsio.write_json(_result_path(code_id, result["n"]), result)


def _write_result(job: dict, result: dict) -> None:
    _save_result(job["id"], result)
    job["attempts"][result["n"] - 1].update(outcome=result["outcome"], why=result["why"])


def _record_process(code_id: str, result: dict, name: str, pgid: int, contain: dict | None = None) -> None:
    """The process group of the session or of the build is in `result.json` while it runs, with the start time of its leader: `recover` stops
    it, and only when it is still that process, after an overgear that was killed. A session's record also names what holds the rest of it (`scope`, or the `token`
    of its environment: `containment`), which `recover` stops after the group."""
    result["processes"][name] = {"pgid": pgid, "start_ticks": gate.start_ticks(pgid), **({"scope": contain["scope"], "token": contain["token"]} if contain else {})}
    _save_result(code_id, result)


def _later_kind(job: dict) -> str:
    """The kind of the attempts after the first: `fix`, whose task is the failure. A change to firemine itself stays what it is, with its own task and its turns."""
    return job["kind"] if job["kind"] == _drivers.OWN_KIND else "fix"


def _new_result(job: dict, driver: str | None) -> dict:
    """The record of the next attempt. Its task is the job's kind while no attempt has had a verdict (an interrupted or a paused one has none: the
    task file is still the first) and for an attempt with no driver, `_later_kind` after."""
    n = len(job["attempts"]) + 1
    first = driver is None or all(each["outcome"] in NO_VERDICT for each in job["attempts"])
    return {"n": n, "driver": driver, "model": None, "kind": job["kind"] if first else _later_kind(job), "started": _now(), "finished": None, "seconds": None, "exit": None,
            "outcome": None, "why": None, "log": os.path.join(_attempt_dir(job["id"], n), "driver.log") if driver else None, "build_log": None,
            "tail": None, "checks": [], "before": None, "processes": {"session": None, "build": None}, "recovered": None, "max_turns_reached": False, "done": None,
            "diff_sha256": None, "judge_touched": [], "machine": False}


def _open(job: dict, result: dict, config: dict | None) -> None:
    """The attempt starts: it counts against its driver (a driverless build has none), the job's order is kept, the tree is about to change (no
    build describes it), and the attempt's record is on the disk before anything runs."""
    driver = result["driver"]
    if driver is not None:
        if job["drivers"] is None:
            job["drivers"] = _order(job, config)  # the order that applied stays the job's own
        job["drivers_used"][driver] = job["drivers_used"].get(driver, 0) + 1
    job["attempts"].append({"n": result["n"], "driver": driver, "model": result["model"], "outcome": "running", "why": None})
    job["variant"] = None
    os.makedirs(_attempt_dir(job["id"], result["n"]), exist_ok=True)
    _save_result(job["id"], result)


def _failure_text(result: dict, tails: list[str]) -> str:
    who = "driver %s" % result["driver"] if result["driver"] else "overgear, with no driver"
    cut = ["", "The session was cut at its limit of turns (`--max-turns`) and wrote no %s: spend the next one on the edit, read only what the failure names, and do not "
           "look for files that this task does not give you (they are refused, and a refusal costs a turn too)." % _drivers.DONE_FILE] if result.get("max_turns_reached") else []
    ended = ["", "The machine ended it (its time ran out, or it was killed, as when the memory is full), so nothing has judged the change. Look in the change for what can hang or take the memory; when there is nothing, "
             "leave the tree as it is and say so in %s: overgear then builds and checks it again as it is." % _drivers.DONE_FILE] if result.get("machine") else []
    return "\n".join(["Attempt %d (%s) failed: %s" % (result["n"], who, result["why"]), *cut, *ended] + sum((["", _FENCE, tail, _FENCE] for tail in tails), []))


def _fail(job: dict, result: dict, why: str, tails: list[str], machine: bool = False) -> dict:
    """The attempt failed: it is recorded, and the job is `ready` with a `fix` task when some driver has attempts left, else `failed`. `machine` says that the machine ended it and the diff
    did not (`machine_signal`, a time that ran out): its diff has then no verdict (`_earlier_verdict`), and a driverless build is overgear's to make again (`overgears_turn`)."""
    result.update(outcome="failed", why=why, tail="\n".join(tails), machine=machine)
    _write_result(job, result)
    _back(job, result, tails)
    return result


def _back(job: dict, result: dict, tails: list[str]) -> None:
    if overgears_turn(job):  # the machine ended a driverless build: it is built once more as it is, and no task is written for a repair
        set_state(job, "ready")
        return
    if not _goes_on(job, result):
        return
    _write_task(job, _task(job, _later_kind(job), result["n"] + 1, failure=_failure_text(result, tails)))
    set_state(job, "ready")


def _goes_on(job: dict, result: dict) -> bool:
    """Whether some driver of the job has attempts left after `result`; when none has, the job is `failed`. A job whose order is not yet fixed (a driverless build failed, no driver has been asked) has every driver's."""
    if job["drivers"] is None or any(job["drivers_used"].get(driver, 0) < _drivers.ATTEMPTS for driver in job["drivers"]):
        return True
    set_state(job, "failed", "no driver has attempts left; the last attempt: %s" % result["why"])
    return False


def _give_back(job: dict, driver: str | None) -> None:
    """The attempt that `_open` counted against `driver` is none of its attempts: as if it had not been made."""
    if driver is not None:
        job["drivers_used"][driver] -= 1
        if not job["drivers_used"][driver]:
            del job["drivers_used"][driver]


def _repeated(job: dict, result: dict, found: repeats.Repeats, outside: str | None) -> dict:
    """The session repeated itself and was stopped: nothing has judged the work, and the job is `ready` with what was repeated at the end of its task, unless the session was outside its tree. The attempt of a local model
    is given back, because `worn_out` bounds those; one of `claude` counts, as each of them is paid for."""
    if outside:
        return _escape(job, result, outside)
    result.update(outcome=REPEATS, why=str(found))
    if result["driver"] == "local":
        _give_back(job, "local")
    _write_result(job, result)
    if _goes_on(job, result):
        _write_task(job, repeats.with_told(_read_text(os.path.join(job_dir(job["id"]), TASK_FILE)), found))
        set_state(job, "ready")
    return result


def _lost(job: dict, result: dict, why: str) -> dict:
    """The tree is gone (`trees.check_tree`): no attempt can go on, so the job is `failed` whatever attempts are left."""
    result.update(outcome="failed", why=why, finished=_now(), seconds=0.0)
    _write_result(job, result)
    set_state(job, "failed", why)
    return result


def _escape(job: dict, result: dict, why: str) -> dict:
    """The session changed what was outside its tree: the job ends (and `set_state` removes the variant: nothing may measure the change)."""
    result.update(outcome="escaped", why=why)
    _write_result(job, result)
    set_state(job, "escaped", why)
    return result


def _interrupted(job: dict, result: dict, why: str, counts: bool = True) -> dict:
    """The attempt did not end: the batch was stopped, an error left it, or overgear was killed and `recover` found it. The groups are stopped by
    now. What the session may have done outside its tree is looked at all the same (as well as it can be: a repository that git cannot read now
    is not a reason to hide the interrupt): `escaped` if something changed, else the attempt is `interrupted`, counts against its driver, and the job is
    `ready` (a driverless build that was interrupted: `new` again). With `counts` false (a pause, or a run whose time ended: the session was not stopped by a
    failure of its own) the attempt is `paused` and is given back: the driver has made one attempt fewer."""
    try:
        outside = _escaped(result["before"], _snapshot(job)) if result["before"] else None
    except (CodeError, OSError):
        outside = None
    result.update(finished=_now(), processes={"session": None, "build": None})
    if outside:
        return _escape(job, result, outside)
    if counts:
        result.update(outcome="interrupted", why=why)
    else:
        result.update(outcome="paused", why=why)
        _give_back(job, result["driver"])
    _write_result(job, result)
    set_state(job, "ready" if result["driver"] else "new")
    return result


def attempt(code_id: str, driver: str, config: dict, runner=None, note=print, timeout_s: float | None = None, counts=lambda: True) -> dict:
    """One attempt of `driver` on the job (state `ready`): a session on `TASK.md`, then the checks of this module's docstring. Returns the
    attempt's `result.json`; the job is `built` (its checks are for the runner), `ready` or `failed` (the attempt failed), or `escaped`.

    `runner(argv, env, cwd, log_path) -> int` starts the session and returns its exit code: the default (`_run_session`) also records the
    session's process group in `result.json` for `recover`, and ends the session after `timeout_s` seconds (`SESSION_TIMEOUT_S` when it is `None`:
    the batch runner gives the time its budget has left when that is less); it may raise `subprocess.TimeoutExpired` for a session that was
    stopped for its length and `repeats.Repeats` for one that was stopped because it repeated itself (the attempt `repeats itself`, and the job is `ready`). A `runner` of the caller's own is not given the limit and keeps its own. Attempt 1 uses the job's kind, every later one that of `_later_kind` (its template and its `--max-turns`); an interrupted attempt does not
    count as a first one. A refusal to make the attempt (the job is not `ready`, the driver has no attempts left or cannot run) is a
    `CodeError` or `drivers.DriverError` with nothing changed.

    An interrupt (KeyboardInterrupt, SystemExit) or an error inside stops the session's group, looks at the repositories and re-raises: the
    attempt is `interrupted` (it counts against its driver) and the job `ready`, or `escaped`. `counts()` is asked then, once, and when it is false the
    attempt is `paused` instead: it is not counted against its driver (the batch runner says so for a pause and for the end of its window) and, like an
    interrupted one, it has no verdict. A SIGTERM is such an interrupt only while the caller
    has installed `jobs.sigterm_unwinds()` (a batch run by `python3 -m overgear` as a job has); without it the process dies on the signal,
    leaves the job `attempting` and `recover` is what mends it."""
    job = load(code_id)
    if job["state"] != "ready":
        raise CodeError("job %s is %s, not ready: no attempt can start" % (code_id, job["state"]))
    if driver not in _drivers.DRIVERS:
        raise CodeError("unknown driver %r; the drivers are %s" % (driver, ", ".join(_drivers.DRIVERS)))
    if job["drivers_used"].get(driver, 0) >= _drivers.ATTEMPTS:
        raise CodeError("driver %s has made its %d attempts on job %s" % (driver, _drivers.ATTEMPTS, code_id))
    powerlog.guard(build_step(code_id))  # a build that the machine went off with is refused before a session is paid for, not after it
    selfcheck.without_keys()  # and so is one that could not be walled: nothing is built then, and the driver would have lost an attempt
    result = _new_result(job, driver)
    limit = SESSION_TIMEOUT_S if timeout_s is None else timeout_s
    contain = containment(code_id, result["n"])
    runner = runner or functools.partial(_run_session, on_start=lambda pgid: _record_process(code_id, result, "session", pgid, contain), timeout_s=limit, contain=contain)
    tree = job["tree"]
    try:
        trees.check_tree(tree["dest"], tree["base_commit"])
    except trees.TreeError as error:
        _open(job, result, config)
        return _lost(job, result, str(error))
    # A refusal here (no brain, no Claude Code, a repository git cannot read) leaves the job as it was: nothing is saved yet.
    result["model"] = _drivers.brain(config, job["kind"]) if driver == "local" else _drivers.claude_model(config)  # the job's kind: `result`'s is `fix` from the second attempt on
    argv, env, cwd = _drivers.session(driver, result["kind"], _read_text(os.path.join(job_dir(code_id), TASK_FILE)), tree["dest"], code_id, config, model=result["model"])
    result["before"] = _snapshot(job)
    _open(job, result, config)
    set_state(job, "attempting")
    started = time.monotonic()
    try:
        _attempt(job, result, (argv, env, cwd), runner, note, limit)
    except BaseException as error:
        _interrupted(job, result, repr(error), counts())
        raise
    result.update(seconds=round(time.monotonic() - started, 3), processes={"session": None, "build": None})
    _save_result(code_id, result)
    return result


# What Claude Code prints when a session used all its turns, and what a fix session writes in `OVERGEAR_DONE.md` when the failure is the check's own.
_MAX_TURNS = re.compile(r"Reached max turns \((\d+)\)")
_CHECK_BROKEN = re.compile(r"(?im)^[\s>*_-]*CHECK-BROKEN[\s*_]*:\s*(\S.*)$")
_KERNELS_LINE = re.compile(r"(?im)^[\s>*_-]*Kernels[\s*_]*:\s*(.*)$")
KERNELS_FILE = _checks.KERNELS_FILE


def _max_turns(log: str | None) -> bool:
    """Whether the session's log ends with Claude Code's `Reached max turns (N)`: the session was cut at its `--max-turns` and wrote no summary. Only the end of the log is read."""
    if not log:
        return False
    try:
        with open(log, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 4096))
            return bool(_MAX_TURNS.search(stream.read().decode("utf-8", "replace")))
    except OSError:
        return False


def declared_kernels(text: str) -> list[str]:
    """The kernels that a session names on the `Kernels:` line of its `OVERGEAR_DONE.md` (a comma-separated list; `none` for a change that launches no kernel): the first
    identifier of each item, in order, once. Empty for a file with no such line."""
    found = _KERNELS_LINE.search(text)
    names: list[str] = []
    for item in re.split(r"[,;]", found.group(1) if found else ""):
        word = re.match(r"[\s`*_]*([A-Za-z_][A-Za-z0-9_]*)", item)
        if word and word.group(1).lower() != "none" and word.group(1) not in names:
            names.append(word.group(1))
    return names


def _attempt(job: dict, result: dict, session: tuple, runner, note, limit: float) -> dict:
    code_id, directory = job["id"], _attempt_dir(job["id"], result["n"])
    note("code job %s, attempt %d: driver %s as a %s task, log %s" % (code_id, result["n"], result["driver"], result["kind"], result["log"]))
    if trees.is_own(job["family"]):  # the last attempt may have ended before `_judge` came to them (its time ran out, it was stopped): this one would fail for what it did not do
        try:
            trees.diff(job["tree"]["dest"], job["tree"]["base_commit"])  # it marks the new files
            left = codejudge._put_back_frozen(job)
        except trees.TreeError as error:
            result["model"] = job["attempts"][-1]["model"] = None  # no session was started: the job can be made again for it (`again`)
            return _lost(job, result, str(error))
        if left:
            note("code job %s: put back as they were, after an attempt that was not judged: %s" % (code_id, ", ".join(left)))
    ended, cut, repeated = None, False, None
    try:
        result["exit"] = runner(*session, result["log"])
    except subprocess.TimeoutExpired:
        ended, cut = "timed out after %g s" % limit, limit < SESSION_TIMEOUT_S
    except repeats.Repeats as error:
        repeated = error
    except OSError as error:
        ended = "cannot start the session: %s" % (error.strerror or error)
        result["model"] = job["attempts"][-1]["model"] = None  # as above
    result["finished"] = _now()
    result["max_turns_reached"] = _max_turns(result["log"])
    done = os.path.join(job_dir(code_id), DONE_FILE)
    if os.path.isfile(done):
        result["done"] = shutil.move(done, os.path.join(directory, DONE_FILE))  # the next session starts without the last one's
    if cut:  # its caller had less time left than a session has: nobody judged what it did, so it is no attempt of its driver
        return _interrupted(job, result, "the time that its run had left (%g s) ended before the session did" % limit, counts=False)
    outside = _escaped(result["before"], _snapshot(job))
    if repeated:
        return _repeated(job, result, repeated, outside)
    return _judge(job, result, ended, outside, note)


def _bare(job: dict) -> bool:
    """Whether the job was made with no change at all (a `port` whose `change` was empty, which `new` allows for an order with no driver): its tree is its base and building it
    as it is is the whole job, so an empty diff is no `no change`. A change file that cannot be read is no such job."""
    if job["kind"] != "port" or not job["driverless"] or job["drivers"] != []:
        return False
    try:
        return not _read_text(os.path.join(job_dir(job["id"]), CHANGE_FILE)).strip()
    except OSError:
        return False


def _read_result(code_id: str, n: int) -> dict:
    """The `result.json` of attempt `n` of the job, `{}` when it cannot be read."""
    try:
        with open(_result_path(code_id, n), encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return {}


def _same_diff(job: dict, result: dict) -> list[dict]:
    """The `result.json` of each earlier attempt of the job whose diff is the diff of this attempt, in order."""
    earlier = [_read_result(job["id"], each["n"]) for each in job["attempts"] if each["n"] < result["n"]]
    return [each for each in earlier if each.get("diff_sha256") and each["diff_sha256"] == result["diff_sha256"]]


def _earlier_verdict(same: list[dict]) -> tuple[int, str] | None:
    """`(n, why)` of the first of the earlier attempts with this attempt's diff (`_same_diff`) that was judged, else None: a later session that leaves the tree as an
    earlier one did gets the verdict that one got, and no build, no check and no GPU turn can give another. An attempt that the machine ended (`machine`) was not judged: the
    diff gets its build and its checks again."""
    return next(((each["n"], each["why"] or each["outcome"]) for each in same if each["outcome"] not in NO_VERDICT and not each.get("machine")), None)


def _write_kernels(job: dict, result: dict) -> None:
    """`KERNELS.txt` in the job's directory: the kernels this attempt's `OVERGEAR_DONE.md` names, one a line (empty when it names none or there is no summary). The check
    placeholder `{kernels}` reads it, and a check of kernels (`parity`) holds the attempt to what it says."""
    names = declared_kernels(_read_text(result["done"])) if result["done"] else []
    fsio.write_text(os.path.join(job_dir(job["id"]), KERNELS_FILE), "".join(name + "\n" for name in names))


def machine_signal(exit_code: int | None, check: dict | None = None) -> int | None:
    """The signal by which the machine ended the program that gave `exit_code`, None when it ended in any other way: one of `MACHINE_SIGNALS`, or 128 plus the signal, with which a shell ends when the program that it
    waited for was killed and was not its last (`set -e; ./prog; true`). An exit code that `check` names itself (`expect.exit`, `base_exit`) is one that it was written to give, and no kill."""
    if check and exit_code in (check.get("expect", {}).get("exit"), check.get("base_exit")):
        return None
    return next((-code for code in MACHINE_SIGNALS if exit_code in (code, 128 - code)), None)


def machine_ended(error: variants.VariantError) -> bool:
    """Whether the machine ended the build that failed with `error` (it was killed, or its time ran out), so that nothing is known of the tree: the first line of the error says how the build script
    ended, and what follows is the end of its log, which may say anything."""
    end = _BUILD_END.search(str(error).split("\n")[0])
    return end is not None and (end[1] is None or machine_signal(int(end[1])) is not None)


def _judge(job: dict, result: dict, ended: str | None, outside: str | None, note) -> dict:
    """What overgear decides after the work: the diff (kept in `diff.patch`), then `escaped`, a session that did not end well, a session that says the check is broken, a diff
    that an earlier attempt had (the job ends: nothing new can be learned; but not when the session was cut at its limit of turns, before it could answer), no change, a frozen file or an
    edit of what judges the change, and last the build."""
    code_id, directory, own = job["id"], _attempt_dir(job["id"], result["n"]), trees.is_own(job["family"])
    try:
        if own:  # a file that git ignores is in no diff: a test that reads one would pass here and fail where the change lands
            trees._git(job["tree"]["dest"], "clean", "-fdqX")
        text = trees.diff(job["tree"]["dest"], job["tree"]["base_commit"])
    except trees.TreeError as error:
        return _lost(job, result, str(error))
    with open(os.path.join(directory, "diff.patch"), "w", encoding="utf-8", errors="surrogateescape") as handle:
        handle.write(text)
    if outside:
        return _escape(job, result, outside)
    session_tail = _tail(result["log"]) if result["log"] else ""
    if ended:
        return _fail(job, result, ended, [session_tail])
    problem = review_problem(job)
    if problem:  # nothing of this tree is built or run: the job ends refused, as for a check that is broken
        result.update(outcome="refused", why=problem)
        _write_result(job, result)
        set_state(job, "refused", problem)
        return result
    result["diff_sha256"] = _digest(text)
    broken = _CHECK_BROKEN.search(_read_text(result["done"])) if result["done"] and result["kind"] in ("fix", _drivers.OWN_KIND) else None
    if broken:
        said = "that the clue is no defect, or that a check is broken" if result["kind"] == _drivers.OWN_KIND else "a check is broken"
        result.update(outcome="refused", why="the session says %s: %s" % (said, broken.group(1).strip()))
        _write_result(job, result)
        set_state(job, "refused", result["why"])
        return result
    same = _same_diff(job, result)
    earlier = _earlier_verdict(same)
    if earlier and result["max_turns_reached"]:  # what there is to repair is still what that attempt left, so the next task says that
        n, why = earlier
        return _fail(job, result, "cut at its limit of turns with the diff of attempt %d" % n, ["Attempt %d failed: %s\n%s" % (n, why, _read_result(code_id, n).get("tail") or "")])
    if earlier:
        result.update(outcome="failed", why="no change since attempt %d: the diff is the one that attempt had, which ended %s" % earlier)
        _write_result(job, result)
        set_state(job, "failed", result["why"])
        return result
    # Nothing, or only what `new` applied: unless the machine ended the build or the checks of what `new` applied, which are then to be made again whoever left the tree so.
    if (not text.strip() and not _bare(job)) or (result["driver"] is not None and result["diff_sha256"] == job["applied_diff_sha256"] and not any(each.get("machine") for each in same)):
        said = "The session changed nothing in the tree (exit code %s). The end of its log:\n%s" % (result["exit"], session_tail) if result["log"] \
            else "The change left the tree as it was."
        return _fail(job, result, "no change", [said])
    frozen = codejudge._put_back_frozen(job) if own else []
    if frozen:
        return _fail(job, result, "the change touches files that no job may: %s" % ", ".join(frozen[:codejudge.EVIDENCE_LINES]),
                     ["overgear has put these back as they were, and left the rest of your change in the tree:\n- " + "\n- ".join("`%s`" % path for path in frozen[:TAIL_LINES])])
    result["judge_touched"], edits = codejudge._judge_edits(job, text)
    if edits:
        return _fail(job, result, "the change edits a test", ["The change edits what judges it, and overgear does not accept that. Add a case or a test program if you need one; "
                                                               "do not remove or change what is there. Put these back as they were:\n- " + "\n- ".join(edits)])
    _write_kernels(job, result)
    log = os.path.join(job_dir(code_id), "variant", "build.log")
    try:
        built = build(code_id, note=note, on_start=lambda pgid: _record_process(code_id, result, "build", pgid))
    except (variants.VariantError, trees.TreeError) as error:
        if os.path.isfile(log):
            result["build_log"] = shutil.copyfile(log, os.path.join(directory, "build.log"))
        return _fail(job, result, str(error).split("\n")[0], [_tail(log)], machine=machine_ended(error))
    result["build_log"] = shutil.copyfile(log, os.path.join(directory, "build.log"))
    result.update(outcome="built", why=None)
    _write_result(job, result)
    job["variant"] = built["id"]
    set_state(job, "built")
    return result


def overgears_turn(job: dict) -> bool:
    """Whether the next attempt of the job is overgear's own build of the change as `new` applied it (`build_driverless`) and no driver's: the job is `driverless` and nothing has judged its diff. An interrupted or a
    paused attempt has no verdict, and a build that the machine ended (`machine` of its `result.json`) has none either: it is made again, `MACHINE_RETRIES` times."""
    judged = [each for each in job["attempts"] if each["outcome"] not in NO_VERDICT]
    return job["driverless"] and len(judged) <= MACHINE_RETRIES and all(each["driver"] is None and _read_result(job["id"], each["n"]).get("machine") for each in judged)


def build_driverless(code_id: str, note=print) -> dict:
    """Builds a `driverless` job (a `port` whose change applied cleanly) without a driver: the batch runner calls it, after the took-effect check
    has failed on the base, instead of an attempt. It is attempt 1 (and the one after it when the machine ended that one: `overgears_turn`), with `driver` `null`: it counts against no driver, the tree is built as it
    is, and the job is `built` for `record_checks` as after any attempt (a failed check then leaves it `ready` for a `fix` attempt by the
    job's drivers; a failed build does the same). Only a driverless job in `new` (or `ready`) that has had no verdict is accepted: a
    `CodeError` otherwise, with nothing changed. An interrupt leaves it `new`, and `recover` does the same after a kill."""
    job = load(code_id)
    if not job["driverless"]:
        raise CodeError("job %s is not driverless: its change did not apply cleanly, so a driver makes its attempts" % code_id)
    if job["state"] not in ("new", "ready") or not overgears_turn(job):
        raise CodeError("job %s is %s with %d attempts: only a driverless job that has not been built can be built without a driver"
                        % (code_id, job["state"], len(job["attempts"])))
    powerlog.guard(build_step(code_id))  # nothing is changed for a build that is refused
    selfcheck.without_keys()
    result = _new_result(job, None)
    try:
        trees.check_tree(job["tree"]["dest"], job["tree"]["base_commit"])
    except trees.TreeError as error:
        _open(job, result, None)
        return _lost(job, result, str(error))
    result["before"] = _snapshot(job)
    _open(job, result, None)
    set_state(job, "attempting")
    started = time.monotonic()
    try:
        result["finished"] = _now()
        _judge(job, result, None, None, note)
    except BaseException as error:
        _interrupted(job, result, repr(error))
        raise
    result.update(seconds=round(time.monotonic() - started, 3), processes={"session": None, "build": None})
    _save_result(code_id, result)
    return result


def _recovered(name: str, entry: dict) -> str:
    """What `recover` found of one recorded process: the group's (`gate.stop_leftover`: `gone`, `not ours` or `stopped`), and for a session, what else of it was
    still running (`_stop_leftovers`), which makes the whole `stopped` even when the session's own group was long gone: a command it started in a group of its
    own outlives it. A group whose id is another process' now is left alone, and so is everything of the session: the record is not about that process."""
    found = gate.stop_leftover({"arm": name, **entry}, grace_s=arms.KILL_GRACE_S)
    if found == "not ours":
        return found
    return "stopped" if _stop_leftovers(entry, arms.KILL_GRACE_S) == "stopped" else found


def recover(code_id: str) -> dict:
    """Mends a job that an overgear which was killed (SIGKILL, the OOM killer, a reboot) left `attempting`: the runner calls it on resume. The
    process groups that `result.json` recorded (the session's, the build's) are stopped when they are still there and still the same
    process (`gate.stop_leftover`: the start time of the leader is compared first; a group that is gone, or whose id another process uses now, is
    left alone), the repositories are compared with the snapshot taken before the session, and the attempt is `interrupted` and the job
    `ready` (`new` for a driverless build), or `escaped`. What each recorded group was found is in the result's `recovered`. A
    `CodeError` for a job that is not `attempting`; `gate.GateError` when a member survives SIGKILL."""
    job = load(code_id)
    if job["state"] != "attempting":
        raise CodeError("job %s is %s, not attempting: there is nothing to recover" % (code_id, job["state"]))
    path = _result_path(code_id, len(job["attempts"]))
    try:
        with open(path, encoding="utf-8") as handle:
            result = json.load(handle)
    except (OSError, ValueError) as error:
        raise CodeError("job %s: cannot read the running attempt's %s: %s" % (code_id, path, error)) from None
    result["recovered"] = {name: _recovered(name, entry) for name, entry in result["processes"].items() if entry}
    found = ", ".join("the %s's group: %s" % item for item in result["recovered"].items())
    return _interrupted(job, result, "overgear was stopped before the attempt ended" + ("; " + found if found else ""))


# ------------------------------------------------------------------ the checks

def _named_results(results) -> list[str]:
    """The names of the checks that `results` (what `checks.run` returned for each) are of, sorted."""
    if not isinstance(results, list) or not all(isinstance(each, dict) and isinstance(each.get("name"), str) for each in results):
        raise CodeError("results must be a list of the dicts that checks.run returns")
    return sorted(each["name"] for each in results)


def check_ended_by_machine(check: dict, result: dict) -> bool:
    """Whether the machine ended the run of `check` that gave `result`, and not what it checks: it was killed (`machine_signal`), or its time ran out."""
    return bool(machine_signal(result.get("exit"), check)) or (result.get("exit") is None and str(result.get("why") or "").startswith("timed out after"))


def _machine_ended_all(job: dict, failed: list[dict]) -> bool:
    """Whether the machine ended every one of the `failed` results of the job's checks: nothing has judged its diff then."""
    defined = {check["name"]: check for check in job["checks"]}
    return all(check_ended_by_machine(defined[each["name"]], each) for each in failed)


def _checks_failed(failed: list[dict]) -> str:
    return "checks failed: %s" % ", ".join(each["name"] for each in failed)


def _last_result(job: dict) -> dict:
    """The `result.json` of the job's last attempt."""
    with open(_result_path(job["id"], len(job["attempts"])), encoding="utf-8") as handle:
        return json.load(handle)


def record_checks(code_id: str, results: list[dict], over: str | None = None) -> dict:
    """The verdicts of the job's checks on the built attempt (what `checks.run` returned for each, one per check of the job; a check of its `late` may be missing). All passed:
    the job is `passed`, and owes the late checks that were not run (`owed`; `record_owed` takes them). Else the attempt fails with the log tail of each failed check, and the job is `ready` for a `fix` attempt, or
    `failed` when no driver has attempts left. `over` is why no attempt can pass what failed, when the caller knows it: the job is then `failed` with it, and no driver works on it any more (`drivers` is `[]`), neither
    here nor for another brain (`again`). Returns the attempt's `result.json`."""
    job = load(code_id)
    if job["state"] != "built":
        raise CodeError("job %s is %s, not built: there is no attempt to record checks for" % (code_id, job["state"]))
    named = _named_results(results)
    wanted = sorted(check["name"] for check in job["checks"])
    left = [name for name in job.get("late") or [] if name not in named]
    if sorted(named + left) != wanted:
        raise CodeError("the results are for the checks %s, the job's are %s" % (", ".join(named) or "(none)", ", ".join(wanted)))
    result = _last_result(job)
    result["checks"] = results
    failed = [each for each in results if not each.get("passed")]
    if not failed:
        result.update(outcome="passed", why=None)
        _write_result(job, result)
        job["owed"] = left
        set_state(job, "passed")
        return result
    defined = {check["name"]: check for check in job["checks"]}
    tails = ["Check %s: %s\n%s%s" % (each["name"], each.get("why") or "failed", _tail(each["log"]) if each.get("log") else "(no log)", _measured_note(defined[each["name"]], each))
             for each in failed]
    if over is not None:
        job["drivers"] = []
    result = _fail(job, result, _checks_failed(failed) + (": " + over if over is not None else ""), tails, machine=_machine_ended_all(job, failed))
    if over is not None:
        set_state(job, "failed", result["why"])  # in the place of `no driver has attempts left`
    return result


def record_owed(code_id: str, results: list[dict]) -> dict:
    """The verdicts of the checks that a passed job owes (`owed`), run on the build that its series measured: one result for each. All passed: the job owes nothing more and is `proved`. Else its last attempt failed and the
    job is `failed`, whatever attempts its drivers have left: what another attempt made would be another build, which no series has measured. Returns the attempt's `result.json`."""
    job = load(code_id)
    if job["state"] != "passed" or not owed(job):
        raise CodeError("job %s is %s, and owes no check" % (code_id, job["state"]))
    named = _named_results(results)
    if named != sorted(owed(job)):
        raise CodeError("the results are for the checks %s, job %s owes %s" % (", ".join(named) or "(none)", code_id, ", ".join(owed(job))))
    result = _last_result(job)
    result["checks"] += results
    failed = [each for each in results if not each.get("passed")]
    if failed:
        result.update(outcome="failed", why=_checks_failed(failed), machine=_machine_ended_all(job, failed))
    _write_result(job, result)
    job["owed"] = []
    set_state(job, "failed" if failed else "passed", result["why"])
    return result


def _measured_note(check: dict, result: dict) -> str:
    """A line for the next session when a check that has to print its measurement (`base_stdout_matches`) did not: the unchanged tree gives the same output when the
    check's own tools failed, so nothing in this run says that the change is at fault."""
    problem = _checks.measure_problem(check, result) if result.get("log") else None
    if problem is None:
        return ""
    return ("\n(The output above holds no measurement: the pattern `%s` that a run which measures matches is not in it. Look at what the check printed before its comparison: "
            "when its own tools failed (a program it builds, a tool it calls) the same happens on the unchanged tree and no edit of yours can fix it. Then write "
            "`CHECK-BROKEN: <why>` in %s and stop.)" % (check["base_stdout_matches"], _drivers.DONE_FILE))


# ------------------------------------------------------------------ the command

ERRORS = (CodeError, trees.TreeError, variants.VariantError, selfcheck.SelfcheckError, _drivers.DriverError, _checks.CheckError)


def _arguments(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as error:
        raise CodeError("cannot read %s: %s" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise CodeError("%s is not valid JSON: %s" % (path, error)) from None
    if not isinstance(data, dict):
        raise CodeError("%s must hold a JSON object of the arguments of code.new" % path)
    if data.get("kind") == _drivers.OWN_KIND or data.get("family") == trees.OWN:
        raise CodeError(_FROM_A_CLUE)
    for key in data:
        if key not in KEYS:
            raise CodeError("%s has the unknown key %r; the keys are %s" % (path, key, ", ".join(KEYS)))
    for key in ("kind", "family", "goal", "checks"):
        if key not in data:
            raise CodeError("%s needs the key %r" % (path, key))
    return {"flavour": None, "patches": [], "files_hint": [], **data}


def _cmd_new(args) -> int:
    job = new(**_arguments(args.arguments))
    print("code job %s made: %s" % (job["id"], job_dir(job["id"])))
    print("state: %s%s" % (job["state"], ", driverless: the change applied cleanly" if job["driverless"] else ""))
    return 0


def _cmd_build(args) -> int:
    started = time.time()
    with jobs.sigterm_unwinds():  # a SIGTERM to this tool (the session was stopped) must reach the build's group
        try:
            build(args.id)
        except (variants.VariantError, trees.TreeError) as error:
            log = os.path.join(job_dir(args.id), "variant", "build.log")
            if isinstance(error, variants.VariantError) and os.path.isfile(log) and os.stat(log).st_mtime >= started:
                print("overgear: %s" % str(error).split("\n")[0], file=sys.stderr)
                print("the last %d lines of %s:\n%s" % (TAIL_LINES, log, "\n".join(_read_text(log).splitlines()[-TAIL_LINES:])))
            else:
                print("overgear: %s" % error, file=sys.stderr)
            return 1
    return 0


def _cmd_diff(args) -> int:
    job = load(args.id)
    _check_tree(job)
    sys.stdout.write(trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]))
    return 0


def _cmd_show(args) -> int:
    job = load(args.id)
    print("%s: %s (%s, %s%s)%s" % (job["id"], state_words(job), job["kind"], job["family"], "-" + job["flavour"] if job["flavour"] else "",
                                   ": " + job["label"] if job["label"] else ""))
    if job["why"]:
        print("why: %s" % job["why"])
    print("goal: %s" % job["goal"].strip().splitlines()[0])
    try:
        _check_tree(job)
        print("tree %s: healthy" % job["tree"]["dest"])
    except trees.TreeError as error:
        print(error)
    print("drivers: %s; attempts made: %s" % ((", ".join(job["drivers"]) or "none") if job["drivers"] is not None else "from the configuration",
                                              ", ".join("%s %d" % item for item in job["drivers_used"].items()) or "none"))
    for each in job["attempts"]:
        print("attempt %d (%s): %s%s" % (each["n"], each["driver"] or "no driver", each["outcome"], ": " + each["why"] if each["why"] else ""))
    print("variant: %s" % (job["variant"] or "none"))
    return 0


def _cmd_code(args) -> int:
    return {"new": _cmd_new, "build": _cmd_build, "diff": _cmd_diff, "show": _cmd_show}[args.code_command](args)


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "code", "code jobs: new, build, diff, show", cli.guarded(_cmd_code, ERRORS))
    actions = group.add_subparsers(dest="code_command", metavar="ACTION", required=True)
    new_ = actions.add_parser("new", help="make a code job from a JSON file of the arguments of overgear.code.new",
                              description="make a code job from a JSON file of the arguments of overgear.code.new")
    new_.add_argument("arguments", metavar="args.json", help="a JSON object: kind, family, goal, checks, and optionally flavour, patches, files_hint, change, label, drivers")
    for name, text in (("build", "build the job's tree (the driver's tool): the errors are printed, exit code 1 when it does not build"),
                       ("diff", "print the job's change: the tree against its base"),
                       ("show", "print the job's state, its attempts and whether its tree is still there")):
        action = actions.add_parser(name, help=text, description=text)
        action.add_argument("id", help="the job's id: c1, c2, ...")
