"""`bump`: the pin bump of an engine: how one begins (`new`), and the command.

A family's pin is the `PIN=` of its build script, and its patches are the files of its patch directory (`trees.FAMILIES`). A bump moves the pin to a newer
commit of the upstream, and every patch of firemine has to follow: a bump makes the target, keeps what it finds in a dossier
(`<lab>/bumps/p<N>/`) and carries the patches over. It uses the network only to fetch the scout's mirror (`scout.mirror`, a bare clone
without file contents, `<lab>/upstream/<family>.git`) and, through git, for the file contents that a tree of the mirror needs. It moves no pin and touches
neither the launcher's checkout nor a build script: every tree of a bump is made from the mirror, inside the lab, because the checkout has only the pin of
today.

The modules, in the order in which a bump goes through them, each of which imports only from those before it:

- `bumpfile`: the target, the dossier and its report, the models on the engine;
- `bumpreplay`: the patches on the new commit, and the port job of one that conflicts;
- `bumpjudge`: the reasons against an adoption;
- `bumpfinal`: the last batch, its repair, and `run`;
- `bumpdocs`: the texts that an adoption writes;
- `bumpadopt`: `adopt`, `commit`, `undo`.

A change that a code job made to an engine, and that measured faster, reaches the launcher the same way (`new(carry=<job>)`, a carry): it is a bump that moves no pin and has one patch more, `CARRY.patch` of
its dossier, after those of today. Nothing is fetched: the trees come from the family's checkout, whose `HEAD` is the pin. Today's patches are laid as they are and copied, so the adoption adds one file and
changes none; the final measures the engine of today with the patch against the engine of today; and a carry ends `failed` unless a model is faster with it (`_carry_reasons`), none slower and none at a loss.
No words of the user's take the place of a result there, and one that does not build is not repaired: nothing depends on it.

An engine that no model uses moves too: a family of llama.cpp with no patch of firemine's and no registered model on it that could be measured (`split_models`) is run with no model. Its final batch builds and
checks the new commit and measures nothing, and every record says so (`NOT_MEASURED`). A model that comes onto the engine before the build is done and that the old version reads too stops the adoption, because the
engine would move under it with nothing measured, and the undo is open. One that only the new version reads is there because the names had changed place when an adoption stopped: it stops the undo, which would take
the engine from it, and the adoption goes on, also when there is a model of each kind (`split_models`). So no model closes both ways."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import re
import shutil
import sys
import tempfile

from overgear import batch, bumpadopt, bumpfile, bumpfinal, bumpjudge, bumpreplay, campaign, cli, code, drivers, jobs, scout, trees, variants
from overgear.common import now as _now

CARRY_AUTHOR = "overgear <overgear@localhost>"
SUBJECT_CHARS = 100


# ------------------------------------------------------------------ the dossier

def _make_bump_dir() -> str:
    """A new `<lab>/bumps/p<N>` (the next number after the highest), made under a lock so that two calls never get the same one."""
    root = bumpfile.bumps_root()
    os.makedirs(root, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        numbers = [int(name[1:]) for name in os.listdir(root) if bumpfile._BUMP_ID.fullmatch(name)]
        directory = os.path.join(root, "p%d" % (max(numbers, default=0) + 1))
        os.mkdir(directory)
        return directory
    finally:
        os.close(fd)


def _carry_proof(job: dict) -> dict:
    """What says that the change of the code job is worth a place in the launcher, `{"batch", "campaign", "sid", "model", "says", "numerics"}`: a finished speed entry of the job, in any batch, whose series keeps the
    change (`batch.series_problem`) and whose numerics `passed`, or was `skipped` because the entry's maker said that there is nothing in it to measure (`no_numerics`). BumpError, with the reasons, for a job that is not
    `code.proved` (it did not pass, or it owes a check) or has no such entry: a numerics that is `not settled`, or that nobody can make, is no pass."""
    if not code.proved(job):
        raise bumpfile.BumpError(f"job {job['id']} is {code.state_words(job)}: only a change that passed its checks is carried")
    reasons = []
    for entry in batch.entries_of(job["id"]):
        made, model = entry.get("numerics"), entry["spec"]["model_id"]
        where = f"{model} (series {entry['sid']} of {entry['campaign']})"
        problem = f"the entry is {entry['state']}" if entry["state"] != "done" else batch.series_problem(entry)
        if problem is None and not isinstance(made, dict):
            problem = "its numerics was not made"
        if problem is None and made["state"] != "passed" and not (made["state"] == "skipped" and entry.get("no_numerics") and made["why"] == entry["no_numerics"]):
            problem = f"its numerics is {made['state']} ({made['why']})"
        if problem is None:
            says = "; ".join(line.strip() for line in bumpjudge._series_lines(entry) if bumpjudge._VERDICT_LINE.fullmatch(line))
            return {"batch": entry["batch"], "campaign": entry["campaign"], "sid": entry["sid"], "model": model, "says": says,
                    "numerics": made["state"] + (f" ({made['why']})" if made["state"] == "skipped" else "")}
        reasons.append(f"{where}: {problem}")
    raise bumpfile.BumpError(f"the change of job {job['id']} is not carried: " + ("; ".join(reasons) or "it was never measured (no batch has a series of it)"))


def _carry_subject(goal: str, code_id: str) -> str:
    """The subject of a carried patch: the one of the upstream commit that a scout's goal has in brackets, else the first sentence of the goal up to its first `:`; at most `SUBJECT_CHARS` characters, cut at a word."""
    found = re.match(r"Port upstream commit [0-9a-f]+ \((.*)\) onto ", goal, flags=re.S)
    text = found.group(1) if found else re.split(r":|\.(?:\s|$)|\n", goal.strip(), maxsplit=1)[0]
    text = re.sub(r"^(?:\[[^\]]*\]\s*)+", "", " ".join(text.split()))  # `git am` takes what is in square brackets at the start for the mark of a series
    if len(text) > SUBJECT_CHARS:
        text = text[:SUBJECT_CHARS + 1].rpartition(" ")[0] or text[:SUBJECT_CHARS]
    return text.strip() or f"the change of job {code_id}"


def _git_patch_name(directory: str, subject: str, number: int) -> str:
    """The name that `git format-patch --start-number <number>` gives the patch of a commit with this subject, asked of git in a repository of one empty commit that is gone afterwards."""
    with tempfile.TemporaryDirectory(dir=directory, prefix=".name.") as scratch:
        bumpfile._git(scratch, "init", "-q")
        bumpfile._git(scratch, "commit", "-q", "--allow-empty", "--no-verify", "-m", subject)
        return os.path.basename(bumpfile._git(scratch, "format-patch", "-1", "--always", "--no-cover-letter", "--no-numbered", "--suffix=.patch", "--start-number", str(number)).stdout.strip())


def _carry_text(job: dict, bump_id: str, subject: str, proof: dict, change: str) -> str:
    """The carried change as an mbox that `git am` takes: overgear's, dated now, with the job, the words of the series and the numerics in its message, and the job's diff."""
    return (f"From {'0' * 40} Mon Sep 17 00:00:00 2001\nFrom: {CARRY_AUTHOR}\nDate: {_now()}\nSubject: [PATCH] {subject}\n\n"
            f"The change of the code job {job['id']}, carried into the engine by overgear bump {bump_id}.\n\n"
            f"Series {proof['sid']} of the campaign {proof['campaign']} on {proof['model']}: {proof['says']}.\nNumerics: {proof['numerics']}.\n---\n\n{change}")


def _new_carry(family: str, code_id: str, note) -> str:
    """`new` for a carry: everything is asked before the dossier is made, and nothing uses the network."""
    if trees.is_frozen(family):
        raise bumpfile.BumpError(f"the family {family} takes no carried change: its patches are overgear's own and are judged by themselves; the families are "
                        f"{', '.join(name for name in trees.FAMILIES if not trees.is_frozen(name))}")
    job = code.load(code_id)
    if job["family"] != family:
        raise bumpfile.BumpError(f"job {code_id} changes {job['family']}, not {family}: name its family")
    proof, pin = _carry_proof(job), trees.pin(family)
    if problem := code.carries_problem(family, code_id, pin):
        raise bumpfile.BumpError(problem)
    change = code.change_of(job)
    if not change.strip():
        raise bumpfile.BumpError(f"job {code_id} passed with no change in its tree: there is nothing to carry")
    checkout, script = trees._family(family).checkout, trees._family(family).build_script
    dated = trees._run(checkout, "log", "-1", "--no-show-signature", "--format=%H %cI", "HEAD")
    head, _, date = dated.stdout.strip().partition(" ")
    if dated.returncode or head != pin:
        raise bumpfile.BumpError(f"the checkout {checkout} is not at the pin {pin[:12]} of {family} ({(dated.stderr.strip() if dated.returncode else head[:12])}): run {script}, and carry the change then")
    originals = trees.patch_files(trees._family(family).patch_dir, scout.patches(family))
    directory = _make_bump_dir()
    bump_id = os.path.basename(directory)
    try:
        os.mkdir(os.path.join(directory, bumpfile.PATCHES_DIR))
        entries = [{"name": found["name"], "status": "pending", "sha256": found["sha256"]} for found in originals]
        subject = _carry_subject(job["goal"], code_id)
        name = _git_patch_name(directory, subject, bumpreplay._next_number({"id": bump_id, "patches": entries}))
        path = os.path.join(directory, bumpfile.CARRY_FILE)
        with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as handle:
            handle.write(_carry_text(job, bump_id, subject, proof, change))
        with open(path, "rb") as handle:
            entries.append({"name": name, "status": "pending", "sha256": hashlib.sha256(handle.read()).hexdigest()})
        bumpfile.save({"id": bump_id, "family": family, "pin_from": pin, "pin_to": pin, "ref": pin[:12], "date": date, "created": _now(), "patches": entries, "jobs": [], "final": None, "finals_failed": [],
              "batch": None, "adopt": None, "undo": None, "state": "replaying", "why": None,
              "carry": {"job": code_id, "patch": name, "flavour": job["flavour"], "proof": proof}})
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    note(f"bump {bump_id} made: {directory}")
    bumpreplay.replay(bump_id, note)
    return bump_id


def new(family: str, to: str | None = None, for_arch: str | None = None, note=print, carry: str | None = None) -> str:
    """Makes a bump of `family`: fetches the mirror (the network; a `to` that is a branch of the upstream is fetched too, so that its head is the upstream's now and not the one the mirror
    was cloned at), resolves the target (`resolve`), makes the dossier `<lab>/bumps/p<N>/` with a pending patch for
    each patch of firemine (its `sha256` is that of the file as it is now, which `replay`, `bumpreplay.port_job` and `adopt` hold the file to), and replays them (`replay`). Returns the bump's id; a replay that ends in a conflict is no failure, the state says it. Nothing is made
    for a target that is refused. `carry` is a code job in place of a target: its change becomes one patch more on the pin of today, and nothing is fetched (`_new_carry`)."""
    if carry is not None:
        if to is not None or for_arch is not None:
            raise bumpfile.BumpError("a carry moves no pin: give the job alone, or a target")
        return _new_carry(family, carry, note)
    bumpfile._check_arguments(family, to, for_arch)
    mirror = scout.mirror(family, note, branches=[to] if to else [])
    found = bumpfile.resolve(family, mirror, to, for_arch)
    names = scout.patches(family)
    originals = trees.patch_files(trees._family(family).patch_dir, names)
    directory = _make_bump_dir()
    bump_id = os.path.basename(directory)
    try:
        os.mkdir(os.path.join(directory, bumpfile.PATCHES_DIR))
        bumpfile.save({"id": bump_id, "family": family, "pin_from": trees.pin(family), "pin_to": found["sha"], "ref": found["ref"], "date": found["date"], "created": _now(),
              "patches": [{"name": found["name"], "status": "pending", "sha256": found["sha256"]} for found in originals], "jobs": [], "final": None, "finals_failed": [], "batch": None, "adopt": None,
              "undo": None, "state": "replaying", "why": None, "carry": None})
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    note(f"bump {bump_id} made: {directory}")
    bumpreplay.replay(bump_id, note)
    return bump_id


# ------------------------------------------------------------------ the command

def summary(bump_id: str) -> str:
    """What `bump new` and `bump show` print: the bump, its state, a line for each patch, and where its files are."""
    data = bumpfile.load(bump_id)
    lines = [f"bump {bump_id}: {data['family']} {data['pin_from'][:12]} with {data['carry']['patch']} (the change of job {data['carry']['job']}): {data['state']}" if data["carry"] else
             f"bump {bump_id}: {data['family']} {data['pin_from'][:12]} -> {data['ref']} ({data['pin_to'][:12]}, {data['date'][:10]}): {data['state']}"]
    if data["why"]:
        lines.append(f"why: {data['why']}")
    for entry in data["patches"]:
        lines.append(f"  {entry['name']}: {entry['status']}" + (f" (job {entry['job']})" if entry.get("job") else "") + (f": {entry['why']}" if entry.get("why") else ""))
    final = data["final"]
    if final is not None:
        lines.append(f"final: batch {final['batch']}; " + ", ".join(f"{name} job {code_id} {bumpfile._job_state(code_id)}" for name, code_id in final["jobs"].items()))
        if bumpfile._measured_none(final):
            lines.append(f"  series and numerics {bumpfile.NOT_MEASURED}")
        for model, found in final["series"].items():
            lines.append(f"  {model}:")
            lines += [f"    {line}" for line in found]
            lines += [f"    {line}" for line in bumpfile._estimate_lines(final["cells"].get(model))]
            measured = final["numerics"].get(model)
            lines.append("    numerics " + (measured["state"] + (f": {measured['why']}" if measured["why"] else "") if measured else "not recorded"))
    for each in data["finals_failed"]:
        lines.append(f"final put aside: batch {each['batch']}; " + ", ".join(f"{name} job {code_id} {bumpfile._job_state(code_id)}"
                                                                          + (f", repaired by job {each['repairs'][name]['job']}" if name in (each.get("repairs") or {}) else "")
                                                                          for name, code_id in each["jobs"].items()))
    adoption = data["adopt"]
    if adoption is not None:
        lines.append(f"adopt: steps done {', '.join(adoption['steps']) or 'none'}; " + ("" if data["carry"] else f"{len(adoption['mentions'])} lines name {adoption['ref_from']}, {len(adoption['reread'])} data to read again; ")
                     + (f"commit {adoption['commit']}" if adoption["commit"] else "not committed"))
    undone = data["undo"]
    if undone is not None:
        lines.append(f"undo: steps done {', '.join(undone['steps']) or 'none'}; {bumpfile._undo_words(undone)}; {'commit ' + undone['commit'] if undone['commit'] else 'no commit'}")
    directory = bumpfile.bump_dir(bump_id)
    lines.append(f"dossier: {directory}")
    lines.append(f"report: {os.path.join(directory, bumpfile.REPORT_FILE)}")
    return "\n".join(lines) + "\n"


def _submit_run(args) -> str:
    """`bump run`: checks what `run` would refuse (so that the job does not fail at its first line) and starts the job `bump-run` for the bump; returns the job's id."""
    models = bumpfinal._models_of(args.id, args.models)
    bumpfinal._check_run(args.id, models, args.driver, args.budget_minutes)
    if bumpfile._locked(os.path.join(bumpfile.bump_dir(args.id), bumpfinal.RUN_LOCK)):  # the job would be refused at its first line, after it was made
        raise bumpfile.BumpError(bumpfinal._run_refusal(args.id))
    argv = ["bump-run", args.id]
    for model in models:
        argv += ["--model", model]
    argv += (["--driver", args.driver] if args.driver else []) + ["--budget-minutes", str(args.budget_minutes)]
    return jobs.submit(bumpfinal._Dossier(args.id), argv)


def _repair_argv(args) -> list[str]:
    return (["bump-repair", args.id] + (["--flavour", args.flavour] if args.flavour else []) + (["--driver", args.driver] if args.driver else [])
            + ["--budget-minutes", str(args.budget_minutes)])


def _submit_repair(args) -> str:
    """`bump repair`: checks what `repair` would refuse (so that the job does not fail at its first line) and starts the job `bump-repair` for the bump; returns the job's id."""
    bumpfinal._check_repair(args.id, args.flavour, args.driver, args.budget_minutes)
    if bumpfile._locked(os.path.join(bumpfile.bump_dir(args.id), bumpfinal.RUN_LOCK)):  # the job would be refused at its first line, after it was made
        raise bumpfile.BumpError(bumpfinal._run_refusal(args.id))
    return jobs.submit(bumpfinal._Dossier(args.id), _repair_argv(args))


def _cmd_bump(args) -> int:
    campaign.refuse_under_executor("bump")  # the first line: not even `show` is the executor's, and no subcommand makes a dossier or a job before it
    if args.bump_command == "repair":
        job_id = _submit_repair(args)
        print(f"job {job_id} started: overgear {' '.join(_repair_argv(args))}")
        print(f"log: {os.path.join(bumpfile.bump_dir(args.id), 'jobs', job_id + '.log')}")
        print(f"next: scripts/overgear bump wait {args.id} {job_id}")
        return 0
    if args.bump_command == "run":
        job_id = _submit_run(args)
        print(f"job {job_id} started: overgear bump-run {args.id}")
        print(f"log: {os.path.join(bumpfile.bump_dir(args.id), 'jobs', job_id + '.log')}")
        print(f"next: scripts/overgear bump wait {args.id} {job_id}")
        return 0
    if args.bump_command == "wait":
        bumpfile.load(args.id)  # a bump that does not exist is refused by name, before the job's file is looked for
        return jobs.wait(bumpfinal._Dossier(args.id), args.job, args.max_minutes, command="bump wait")
    if args.bump_command == "adopt":
        bumpadopt.adopt(args.id, args.numerics_skipped_ok, note=print, probes=[tuple(probe) for probe in args.probes or []], drops_ok=args.drops_ok, loss_ok=args.loss_ok)
        print(summary(args.id), end="")
        print(f"next: {'' if bumpfile.load(args.id)['carry'] else 'rewrite the lines that BUMP.md lists, then '}scripts/overgear bump commit {args.id}")
        return 0
    if args.bump_command == "commit":
        sha = bumpadopt.commit(args.id)
        print(f"bump {args.id}: committed {sha} (local, not pushed)")
        return 0
    if args.bump_command == "undo":
        bumpadopt.undo(args.id, args.why, note=print)
        print(summary(args.id), end="")
        return 0
    bump_id = new(args.family, args.to, args.for_arch, note=print, carry=args.carry) if args.bump_command == "new" else args.id
    print(summary(bump_id), end="")
    return 0


def _cmd_bump_run(args) -> int:
    campaign.refuse_under_executor("bump")  # the job of `bump run` is the same call of Claude's: the executor may not start it by its own name either
    state = bumpfinal.run(args.id, args.models, args.driver, args.budget_minutes, note=print)
    print(summary(args.id), end="")
    if state == "failed":
        data = bumpfile.load(args.id)
        if data["carry"] and data["final"] is not None:
            print(f"bump {args.id}: the change is not carried: {data['why']}")
            return bumpfinal.NOT_KEPT_CODE
        print(f"overgear: bump {args.id} failed: {data['why']}", file=sys.stderr)
        return 1
    print(f"next: scripts/overgear bump show {args.id}")
    return {"replayed": 0, "conflict": batch.STOPPED_CODE, "stopped": batch.STOPPED_CODE}[state]


def _cmd_bump_repair(args) -> int:
    campaign.refuse_under_executor("bump")  # the job of `bump repair`, as `bump-run` above
    state = bumpfinal.repair(args.id, args.flavour, args.driver, args.budget_minutes, note=print)
    print(summary(args.id), end="")
    if state == "failed":
        print(f"overgear: the repair of bump {args.id} failed: {bumpfile.load(args.id)['why']}", file=sys.stderr)
        return 1
    if state == "stopped":
        return batch.STOPPED_CODE
    models = " ".join(f"--model {model}" for model in bumpfile._final_models(bumpfile.load(args.id)["finals_failed"][-1]))
    print(f"next: scripts/overgear bump run {args.id} {models}")
    return 0


def _repair_arguments(parser) -> None:
    parser.add_argument("id", help="the bump's id: p1, p2, ...")
    parser.add_argument("--flavour", choices=variants.FLAVOURS, help="llama.cpp only: the build whose final job failed (a Strata family has one build, and no flavour)")
    parser.add_argument("--driver", choices=drivers.DRIVERS, help="the one driver that makes every attempt of the repair job, and `local` gives Claude no attempt "
                                                                   "(default: the configuration's order, else local alone)")
    parser.add_argument("--budget-minutes", type=int, default=batch.DEFAULT_BUDGET_MINUTES, metavar="N",
                        help="the time one run of the repair job's batch may take (default %(default)d)")


def _run_arguments(parser) -> None:
    parser.add_argument("id", help="the bump's id: p1, p2, ...")
    parser.add_argument("--model", action="append", dest="models", default=[], metavar="ID",
                        help="a registered model the series of the bump's final job measure; repeatable, each once; none for an engine with no patch of firemine's that no model runs on, or for a carry: the model it was measured on, "
                             "the brain and the chat's are then the ones, when they run on that engine")
    parser.add_argument("--driver", choices=drivers.DRIVERS, help="the one driver that makes every attempt of the port jobs, and `local` gives Claude no attempt "
                                                                   "(default: the configuration's order, else local alone)")
    parser.add_argument("--budget-minutes", type=int, default=batch.DEFAULT_BUDGET_MINUTES, metavar="N",
                        help="the time one run of a port job's batch may take (default %(default)d)")


REPAIR_EXIT_CODES = (f"exit code 0: the repair is in the record (a repair patch, or the series passed as it is) and `bump run` makes a new final batch. {batch.STOPPED_CODE}: the repair job's batch stopped "
                     "before the job had a verdict (the time budget, a pause, a brain that was loaded): `bump repair` again goes on with the same job, after `batch resume <bM>` for a pause. 1: an "
                     "error (a message on stderr), or the repair job did not pass.")
EXIT_CODES = (f"exit code 0: every patch has an answer and the final batch is done. {batch.STOPPED_CODE}: the run stopped at a port job, or at the final batch, that has no "
              "verdict yet (the time budget, a pause, a brain that was loaded): `bump run` again goes on, after `batch resume <bM>` for a pause. "
              f"{bumpfinal.NOT_KEPT_CODE}: a carried change was measured and is given up (the reasons are printed): a result. 1: an error (a message on stderr), or the bump failed.")


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "bump", "the pin bump of an engine: make one (the upstream commit to move to, firemine's patches replayed on it), run it (port the "
                                                "conflicts) and show it", cli.guarded(_cmd_bump, bumpfile.ERRORS))
    actions = group.add_subparsers(dest="bump_command", metavar="ACTION", required=True)
    text = "make a bump: fetch the upstream, pick the commit to move the pin to, replay firemine's patches on it (uses the network; moves no pin)"
    new_ = actions.add_parser("new", help=text, description=text)
    new_.add_argument("family", choices=sorted(trees.FAMILIES))
    target = new_.add_mutually_exclusive_group()
    target.add_argument("--to", metavar="REF", help="a tag, a branch or a commit of the upstream that descends from the pin (default: the newest tag of the family's pattern)")
    target.add_argument("--for-arch", metavar="ARCH", help="llama and llama-next only: the oldest tag whose src/llama-arch.cpp names the architecture")
    target.add_argument("--carry", metavar="JOB", help="the code job (c1, c2, ...) whose change passed and measured faster: it becomes one patch more on the pin of today, which stays (no network)")
    text = "take a bump through its replay: port the patches that conflict (a job and a batch of its own each) and go on with the patches after them, as a detached job"
    _run_arguments(actions.add_parser("run", help=text, description=text))
    text = ("print the log of a job that `bump run` started as it arrives, then its end, and return the job's exit code (124: still running after the time given, the job keeps "
            "running; call it again)")
    wait_ = actions.add_parser("wait", help=text, description=text)
    wait_.add_argument("id", help="the bump's id: p1, p2, ...")
    wait_.add_argument("job", help="the job's id, as `bump run` prints it: j1, j2, ...")
    wait_.add_argument("--max-minutes", type=float, default=jobs.DEFAULT_MAX_MINUTES, help="give up after this long and return 124, the job keeps running (default %(default)g)")
    text = "print a bump: its state, the answer for each patch and where its files are"
    show = actions.add_parser("show", help=text, description=text)
    show.add_argument("id", help="the bump's id: p1, p2, ...")
    text = ("adopt a bump that was run and measured: move the pin of the build script, replace the patch files and their table, run the real build script, write the record and "
            "list what still names the old version; commits nothing (`commit` does)")
    adopt_ = actions.add_parser("adopt", help=text, description=text)
    adopt_.add_argument("id", help="the bump's id: p1, p2, ...")
    adopt_.add_argument("--probe", nargs=3, action="append", dest="probes", metavar=("SLUG", "<sid>/<arm>", "<sid>/<arm>"),
                        help="llama.cpp only, for a model whose numerics was skipped because a header changed and no ref_tool compiles against it: the campaign and two arms that ran the x3 probe (`probe`), the pinned "
                             "build and the final job's variant, whose answers must be identical; repeatable, one for each such model")
    adopt_.add_argument("--numerics-skipped-ok", metavar="WORDS", help="the user's words that accept a numerics that was skipped, for every model that has one")
    adopt_.add_argument("--drops-ok", metavar="WORDS", help="the user's words that accept a patch that was dropped, or cut down to the hunks that applied, on a port job's note alone, when "
                                                            "the original does not apply in reverse to the final tree (a patch that does is accepted without words)")
    adopt_.add_argument("--loss-ok", metavar="WORDS", help="the user's words that accept a series cell that says `no difference measured` while the new commit is more than 1 %% below the "
                                                           "pinned engine or every new arm is below every old arm")
    text = ("repair the final job of a build that failed: a port job on the new commit with the whole series, whose change becomes the patch `<NNNN>-repair-<build>.patch`; the final batch "
            "that failed is put aside and `bump run` makes a new one from the whole series; as a detached job")
    _repair_arguments(actions.add_parser("repair", help=text, description=text))
    text = "make the one local commit of an adopted bump: the files the adoption wrote and the files of BUMP.md's lists that the driver changed, and nothing else"
    commit_ = actions.add_parser("commit", help=text, description=text)
    commit_.add_argument("id", help="the bump's id: p1, p2, ...")
    text = ("take an adoption back, committed or not: the old pin, patch files and patch table, the engine of before (its build is still there: no compile; else the script builds the old pin), "
            "and, for a committed one, a record and one local commit")
    undo_ = actions.add_parser("undo", help=text, description=text)
    undo_.add_argument("id", help="the bump's id: p1, p2, ...")
    undo_.add_argument("--why", metavar="WORDS", help="why it is taken back: the words that the record keeps")
    text = "the job of `bump run`: take the bump through its replay in this process"
    job = cli.add_command(subparsers, "bump-run", text, cli.guarded(_cmd_bump_run, bumpfile.ERRORS))
    job.epilog, job.formatter_class = EXIT_CODES, argparse.RawDescriptionHelpFormatter
    _run_arguments(job)
    text = "the job of `bump repair`: repair the final job of a build that failed, in this process"
    job = cli.add_command(subparsers, "bump-repair", text, cli.guarded(_cmd_bump_repair, bumpfile.ERRORS))
    job.epilog, job.formatter_class = REPAIR_EXIT_CODES, argparse.RawDescriptionHelpFormatter
    _repair_arguments(job)
