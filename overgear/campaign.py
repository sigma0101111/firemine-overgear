"""Campaign dossier: one directory per model under the campaign root, holding three files.

- stato.json: machine state (schema, invariants X/Y/Z and the model's files, the ten phases, job ids, the best configuration so far, the files of the
  repository that the campaign made or changed, the hours of the GPU that it took);
- PIANO.md: the plan the driver writes, one heading per phase; `plan_note` adds a line under one of them, which is how `upgrade` writes what it decides;
- DIARIO.md: the journal; overgear appends to it when it changes the state, the driver appends its notes.

The phases run in a fixed order. A phase is started, then closed by a written decision or by a skip with a
written reason; the next phase refuses to start while an earlier one is open. Methods that change the phase table, the job
list, the recorded files or the hours (start_phase, decide, skip, add_job, record_files, add_hold) re-read stato.json under a lock first, so a
Campaign object kept across a long wait cannot overwrite what another process wrote meanwhile. save() writes self.state as it
is: a caller that changes the state directly (best) re-opens the campaign first.

A phase is closed only when nothing of it is in flight: `decide` and `skip` refuse while a job of the campaign runs, while a series of the running
phase has no result (and was not dropped: `drop_series`), and, for `adopt`, while an adoption that was cut or that another process is making has not come to
its end (`unfinished_adoption`); `decide` also while the report of its phase is not written, unless the caller gives
`force`, a reason, which the journal keeps with what it overrode. The series of a phase are the ones that exist at its end and did not exist when it
started (`start_phase` lists the series then), so a series of an earlier phase that nobody finished is not the running phase's to finish. The commands
that only Claude may give (`new`, `decide`, `skip`, `reopen`, `drop-series`, and in their own modules `adopt`, `bump`, `fetch`, `mend`, `memfit`, `steps`, `arch new`, `arch run`, `arch land`, `upgrade`, `clean`, `pause`, `resume`, `brain set`, `clues close`, `clues land`, `clues undo`, `cookbook learn`, `review`, `night` and `ncnumerics --again`) are refused in a process
that `exec` started (`refuse_under_executor`): the headless executor may run `scripts/overgear`, and the text of its brief is not what stops it.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import sys

from firemine import config as firemine_config
from firemine import gguf
from overgear import cli, fsio, paths, workloads
from overgear.common import now as _now

SCHEMA = 1

PHASES = ("intake", "quality", "engines", "drafters", "baseline", "profile", "screen", "confirm", "numerics", "adopt")

# Phases whose command is not built yet, with the number of the plan that builds it: next_step tells the driver to skip them with this reason. None is left: every phase maps to `scripts/overgear <phase> <slug>` or to its entry of COMMAND_LINES.
NOT_BUILT: dict[str, int] = {}

# The phases that run a series (series.py): a running one whose series has no RESULT.json is not ready for its decision, and
# `next_step` tells how to finish the series.
SERIES_PHASES = ("baseline", "profile", "screen", "confirm")

# The phases that end in a report: the file the report writes (relative to the dossier) and the command that writes it ({slug} is the
# campaign's). A running phase whose series has its result and whose report file is missing is not ready for its decision: `next_step`
# names the report command. The report of numerics is made at the end of its own job (`numerics-run`), so its step is that job: it is named when
# the job ended before the report was written (an error, a kill), and it continues from the files it has.
REPORT_STEPS: dict[str, tuple[str, str]] = {"profile": ("profile/PROFILE.json", "profile-report {slug}"),
                                            "screen": ("screen/SCREEN.json", "screen-report {slug}"),
                                            "numerics": ("numerics/NUMERICS.json", "run {slug} -- numerics-run {slug}")}

# The phases that `reopen` sets back to running after their decision, so that their command makes the report again, each with the phase that reads their report (a decided
# `adopt` was made from it and is not made again) and why this one may be made again: a later phase measured something on what every other phase decided (the model's
# engines, a series of arms, a numerics report), and making that phase again would leave those measurements about another thing. Nothing was measured on what `intake` and
# `quality` decided: the intake reads the same model file again (`phases.intake` refuses a file that is not the one recorded) and judges the launcher's engines as they are now, and
# `quality` writes a report that only `adopt` reads.
REOPENABLE = {"intake": ("adopt", "its command reads the same model file again (a changed file is refused) and judges the launcher's engines as they are now, and it replaces no measurement"),
              "quality": ("adopt", "its report is read by `adopt` only: nothing was measured on what it decided"),
              "screen": ("confirm", "its command `screen --again` adds a series to the ones it made and takes nothing of them back: the arms that a `confirm` was made from are all still in its report")}

# The file that a series that was given up has in its directory (`drop_series`): the series is not finished and nobody finishes it.
DROPPED = "DROPPED.json"

# What `adopt` leaves in the dossier (relative to it): its report, written once the model is adopted, and the file of the adoption that is being made, which is there from before the launcher calibrates until the report is
# written or everything is as it was, so that a file that no process answers for is of an adoption that was cut (`Campaign.unfinished_adoption`). The names are `overgear.adopt`'s (`report_files`, `PREVIOUS_FILE`),
# written here again because it imports this module; a test holds them equal.
ADOPTED_FILE, ADOPTING_FILE = "adopt/ADOPT.json", "adopt/PREVIOUS.json"

# The command that adopts an arm in the place of the start that the launcher has, for a campaign that has adopted: `adopt` refuses while an engine runs, and a request between the two commands would load it again.
ADOPT_AGAIN = "scripts/firemine stop && scripts/overgear adopt {slug} --again --arm {arm}"

# What `next_step` says, in place of a command, of a campaign that the user stopped (`Campaign.stopped`): a driver that followed a command would take the card that he has just asked for.
STOPPED = "stopped by the user (overgear pause, {at}): start nothing and end here; it goes on when they press Continua"

# The environment variable that makes a process a job: the path of its job file (jobs.py sets it; `next_step` reads it to
# leave the job it runs in out of the jobs it waits for).
ENV_JOB = "OVERGEAR_JOB"

# The environment variable that `exec` puts in the process of the headless executor, and so in every command and job it starts (a job inherits its parent's environment): a
# command that only Claude may give refuses when it is set (`refuse_under_executor`).
ENV_EXECUTOR = "OVERGEAR_EXECUTOR"

# The environment variable of the session of a works check (`overgear.brain`): a word made for that session alone. `status` without a name prints it on its first line, so that an answer that has it is of
# a model that ran the command.
ENV_WORKS_WORD = "OVERGEAR_WORKS_WORD"

# The phases that a campaign's engine may check with a command of its own: the phase, and for it the file that says the campaign planned that command (the dossier's), the report it
# makes and the job that makes it. strata-nemochonk's numerics is `ncnumerics` (`overgear.ncnumerics`), which makes no `numerics/NUMERICS.json`: its record is the phase's report.
OWN_REPORTS = {"numerics": ("engine-numerics/PLAN.json", "engine-numerics/ENGINE-NUMERICS.json", "run {slug} -- ncnumerics-run {slug}")}

# The phases that `reopen` sets back to running too, for a campaign whose check is its engine's own (`OWN_REPORTS`: its plan file is in the dossier), each with the phase that reads their
# report and why this one may be made again. The engine's own check measures nothing that a later phase was measured on: the only phase after numerics, `adopt`, reads its record, and
# the record is made again by `ncnumerics <slug> --arm <arm.json> --again "<why>"`, which moves the old one aside.
OWN_REOPENABLE = {"numerics": ("adopt", "its check is the engine's own, whose record only `adopt` reads: nothing was measured on it, and `ncnumerics --again` moves the old record aside and makes it again")}

# The phases whose command is another one when the campaign's arm runs an engine that has a command of its own for them, `next` prints it in place of COMMAND_LINES': the engine, the
# command line, and the command line of a phase that `reopen` set back to running (its plan exists, and only `--again` plans over it). `overgear.ncnumerics.ENGINE` is the engine.
OWN_COMMAND_LINES = {"numerics": ("strata-nemochonk", "ncnumerics {slug} --arm <arm.json>", "ncnumerics {slug} --arm <arm.json> --again \"<why>\"")}

# The command that adds a series to a screen (`screen --again`), with the knobs {knobs} that the screen's report names past the end of their ladders (`next_arms` of SCREEN.json): `next` prints it
# in place of `decide` while the report names some, and for a screen that `reopen` set back to running it prints it with the placeholder `<knobs>` (`REOPENED_COMMAND_LINES`).
AGAIN_COMMAND = "screen {slug} --base <arm.json> --again <word> --knobs {knobs}"

# The phases whose command is another one once `reopen` has set them back to running: the first command of `screen` refuses a series that exists, and a decided screen is reopened to add one.
REOPENED_COMMAND_LINES = {"screen": AGAIN_COMMAND}

# The phases whose command takes more than the campaign's name, as next_step prints them, and `quality`, whose command `refusals` prints too ({slug} is the campaign's, {workloads} the
# workloads of a confirm for the campaign's context, `workloads.confirm_set`: the user's own prose and code prompts (`u2`, `u5`), `w1`, the prompt that the launcher's calibration asks
# at an adoption and is compared with, and `w4` when the context holds it).
COMMAND_LINES = {"quality": "quality {slug}",
                 "profile": "profile {slug} --arm <arm.json>",
                 "screen": "screen {slug} --base <arm.json>",
                 "confirm": "confirm {slug} <sid> --old <arm.json> --new <arm.json> --workloads <{workloads}>",
                 "numerics": "numerics {slug} --base <arm.json> --arm <arm.json>",
                 "adopt": "adopt {slug} --arm <arm.json>"}

_OPEN = ("pending", "running")
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Directories of the campaign root that are not campaigns: the code jobs' trees (`paths.lab_root`), the duels (`duel.DUELS_DIR`) and the register of the clues (`clues.DIRECTORY`).
RESERVED_SLUGS = ("lab", "duels", "clues")
# What `record_files` keeps of each file of the model, in this order.
FILE_KEYS = ("path", "size", "mtime_ns", "sha256")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CampaignError(ValueError):
    pass


ERRORS = (CampaignError,)


def refuse_under_executor(command: str, env=None) -> None:
    """Refuse (CampaignError) the command `command` in a process that the headless executor of `exec` started: its environment has ENV_EXECUTOR, which every
    command and job of the executor inherits. The commands that only Claude gives (`new`, `decide`, `skip`, `reopen`, `drop-series`, `adopt`, `bump`, `fetch`, `mend`, `memfit`, `steps`, `arch new`, `arch run`, `arch land`, `upgrade`, `clean`, `pause`, `resume`, `brain set`,
    `clues close`, `clues land`, `clues undo`, `cookbook learn`, `review`, `night`, and `ncnumerics` with `--again`) call this first: the executor may run `scripts/overgear`, and the brief that tells it not to is text."""
    if (os.environ if env is None else env).get(ENV_EXECUTOR):
        raise CampaignError(f"{command} is a call of Claude's: the executor of `exec` may not run it (the brief says so, and {ENV_EXECUTOR} is set in its "
                            f"environment); write a note (scripts/overgear note <slug> \"...\") and stop")


def slug_from_path(model_path: str) -> str:
    """The file stem lowercased, runs of other characters turned into '-', the -00001-of-0000N shard suffix dropped."""
    stem = os.path.splitext(os.path.basename(model_path))[0]
    stem = re.sub(r"-\d+-of-\d+$", "", stem)
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    if not slug:
        raise CampaignError(f"cannot make a slug from {model_path!r}: give one with --slug")
    return slug


def _check_slug(slug: str) -> str:
    if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
        raise CampaignError(f"bad slug {slug!r}: use lowercase letters and digits separated by single '-'")
    if slug in RESERVED_SLUGS:
        raise CampaignError(f"slug {slug!r} is reserved: the campaign root keeps {', '.join(RESERVED_SLUGS)} for other things")
    return slug


def _check_phase(name: str) -> str:
    if name not in PHASES:
        raise CampaignError(f"unknown phase {name!r}; the phases are {', '.join(PHASES)}")
    return name


def _required(text: str, what: str) -> str:
    text = text.strip() if isinstance(text, str) else ""
    if not text:
        raise CampaignError(f"{what} is empty")
    return text


def _check_files(files) -> list:
    """`files` as `record_files` keeps it: a copy with the keys in the order of `FILE_KEYS`, after the check that it is a non-empty
    list of entries that hold exactly those keys."""
    if not isinstance(files, list) or not files:
        raise CampaignError(f"files must be a non-empty list, got {files!r}")
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != set(FILE_KEYS):
            raise CampaignError(f"files: every entry holds exactly {', '.join(FILE_KEYS)}, got {entry!r}")
        if not isinstance(entry["path"], str) or not entry["path"]:
            raise CampaignError(f"files: path must be a file name, got {entry['path']!r}")
        for key in ("size", "mtime_ns"):
            if type(entry[key]) is not int or entry[key] < 0:
                raise CampaignError(f"files: {key} of {entry['path']} must be a non-negative integer, got {entry[key]!r}")
        if not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"]):
            raise CampaignError(f"files: sha256 of {entry['path']} must be 64 lowercase hexadecimal digits, got {entry['sha256']!r}")
    return [{key: entry[key] for key in FILE_KEYS} for entry in files]


def _load(directory: str) -> dict:
    path = os.path.join(directory, "stato.json")
    try:
        with open(path, encoding="utf-8") as handle:
            state = json.load(handle)
    except FileNotFoundError:
        raise CampaignError(f"{path} is missing") from None
    except ValueError as error:
        raise CampaignError(f"{path} is not valid JSON: {error}") from None
    if not isinstance(state, dict):
        raise CampaignError(f"{path} is not a JSON object")
    if state.get("schema") != SCHEMA:
        raise CampaignError(f"{path} has schema {state.get('schema')!r}, expected {SCHEMA}")
    state.setdefault("repo_files", [])  # a dossier made before the key existed: it has none
    state.setdefault("hours", [])
    return state


class Campaign:
    def __init__(self, directory: str, state: dict):
        self.dir = directory
        self.state = state

    @classmethod
    def create(cls, root: str, model_path: str, quant: str, context: int, slug: str | None = None) -> Campaign:
        """Make the dossier for one model at one quantization and one context (the invariants of every arm)."""
        quant = _required(quant, "quantization")
        if type(context) is not int or context <= 0:
            raise CampaignError(f"context must be a positive integer, got {context!r}")
        model_path = os.path.abspath(model_path)
        slug = _check_slug(slug_from_path(model_path) if slug is None else slug)
        directory = os.path.join(root, slug)
        os.makedirs(root, exist_ok=True)
        try:
            os.mkdir(directory)
        except FileExistsError:
            raise CampaignError(f"campaign {slug!r} exists: {directory}") from None
        state = {
            "schema": SCHEMA,
            "slug": slug,
            "model_path": model_path,
            "invariants": {"model": model_path, "quant": quant, "context": context, "files": None},
            "created": _now(),
            "phases": {name: {"status": "pending", "decision": None, "skip_reason": None} for name in PHASES},
            "jobs": [],
            "best": {},
            "repo_files": [],
            "hours": [],
        }
        campaign = cls(directory, state)
        campaign.save()
        with open(os.path.join(directory, "PIANO.md"), "x", encoding="utf-8") as handle:
            handle.write(f"# PIANO {slug}\n" + "".join(f"\n## {name}\n" for name in PHASES))
        with open(os.path.join(directory, "DIARIO.md"), "x", encoding="utf-8") as handle:
            handle.write(f"# DIARIO {slug}\n\n")
        campaign.journal("created", f"{model_path}\nquantization {quant}, context {context}")
        return campaign

    @classmethod
    def open(cls, root: str, slug: str) -> Campaign:
        directory = os.path.join(root, _check_slug(slug))
        if not os.path.isdir(directory):
            raise CampaignError(f"no campaign {slug!r} in {root}")
        return cls(directory, _load(directory))

    def save(self) -> None:
        """Write stato.json whole (fsio.write_json)."""
        fsio.write_json(os.path.join(self.dir, "stato.json"), self.state)

    @contextlib.contextmanager
    def _transaction(self):
        """Lock the dossier, refresh self.state from disk, and save it when the block ends without an error."""
        fd = os.open(self.dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            latest = _load(self.dir)
            self.state.clear()
            self.state.update(latest)
            yield
            self.save()
        finally:
            os.close(fd)

    def journal(self, kind: str, text: str) -> None:
        kind = kind.strip()
        if not kind or "\n" in kind:
            raise CampaignError(f"journal kind must be one non-empty line, got {kind!r}")
        with open(os.path.join(self.dir, "DIARIO.md"), "a", encoding="utf-8") as handle:
            handle.write(f"## {_now()} {kind}\n{text.rstrip(chr(10))}\n")

    def plan_note(self, phase: str, text: str) -> None:
        """Write `text` in PIANO.md, on one line, as the last item under the heading of `phase`. Whatever else is there stays, and a text that the phase has already is not written again: a program that was cut between its
        note and its decision writes both once more. A heading that somebody took away comes back at the end."""
        _check_phase(phase)
        path, heading, item = os.path.join(self.dir, "PIANO.md"), f"## {phase}", "- " + " ".join(_required(text, "note").split())
        with self._transaction():
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().rstrip("\n").split("\n")
            if heading not in lines:
                lines += ["", heading]
            start = lines.index(heading) + 1
            end = next((at for at in range(start, len(lines)) if lines[at].startswith("## ")), len(lines))
            if item in lines[start:end]:
                return
            while end > start and not lines[end - 1].strip():
                end -= 1
            fsio.write_text(path, "\n".join([*lines[:end], item, *lines[end:]]) + "\n")

    def _status(self, phase: str) -> str:
        return self.state["phases"][phase]["status"]

    def _require_earlier_closed(self, phase: str) -> None:
        for earlier in PHASES[: PHASES.index(phase)]:
            if self._status(earlier) in _OPEN:
                raise CampaignError(f"{earlier} has no decision ({self._status(earlier)}); next: {self.next_step()}")

    def _refuse_start(self, name: str) -> bool:
        """Raise CampaignError when `name` cannot start now (it is closed, or an earlier phase is open: a running phase too, because `reopen` can set an earlier phase back to running
        under it, and the old record and decision of that phase would be used by this one); return whether it is running already. Called with the lock held."""
        status = self._status(name)
        if status in ("done", "skipped"):
            raise CampaignError(f"{name} is {status}")
        self._require_earlier_closed(name)
        return status == "running"

    def require_startable(self, name: str) -> None:
        """Raise the CampaignError that `start_phase(name)` would raise now, and change nothing: for a command that does long work
        before it starts its phase (the intake hashes the model first), so that it does not do it for a phase that refuses."""
        _check_phase(name)
        with self._transaction():
            self._refuse_start(name)

    def start_phase(self, name: str) -> None:
        """Start the phase `name`: it is running, and a phase that runs a series (`SERIES_PHASES`) lists in `series_before` the series that exist now (the ones of the
        earlier phases), so that `_open_series` can tell the series that this phase makes from them. Starting a running phase changes nothing."""
        _check_phase(name)
        with self._transaction():
            if self._refuse_start(name):
                return
            self.state["phases"][name]["status"] = "running"
            if name in SERIES_PHASES:
                self.state["phases"][name]["series_before"] = self._series_ids()
        self.journal("phase", f"{name} started")

    def _report(self, phase: str) -> tuple | None:
        """(the report file, the command that makes it) of `phase`: `REPORT_STEPS`', or the engine's own (`OWN_REPORTS`) once the campaign planned the check of its engine's own; None
        for a phase with no report."""
        own = OWN_REPORTS.get(phase)
        if own and os.path.exists(os.path.join(self.dir, own[0])):
            return own[1], own[2]
        return REPORT_STEPS.get(phase)

    def _closing_problem(self, phase: str, decision: bool) -> str | None:
        """What stops `phase` from being closed now, as a sentence with the way out, or None when nothing does: a job of the campaign that runs, for `adopt` an adoption that has not come to its
        end (`unfinished_adoption`; both are said when both hold), an earlier phase that is open again (`reopen`), a series of the phase that has no result and was not dropped, and for a decision
        (`decision`) the report of the phase that is not written yet. Called with the lock held."""
        slug = self.state["slug"]
        job_id = self._running_job()
        running = f"job {job_id} still runs: scripts/overgear wait {slug} {job_id}" if job_id else None
        unfinished = self.unfinished_adoption() if phase == "adopt" else None
        if running or unfinished:  # before the rest, and the one beside the other: a reason that forces past another problem would close the phase over the adoption with nobody told
            return "; and ".join(filter(None, (running, unfinished)))
        for earlier in PHASES[: PHASES.index(phase)]:  # an earlier phase that `reopen` set back to running: what this phase would close was made from its old report
            if self._status(earlier) in _OPEN:
                return f"{earlier} has no decision ({self._status(earlier)}) and {phase} is made from it; next: {self.next_step()}"
        if phase in SERIES_PHASES:
            started, fresh = self._open_series(phase)
            if started or fresh:
                sid = max(started)[1] if started else fresh[0]
                return (f"series {sid} of {phase} has no result: finish it ({self._unfinished_series(phase)}) or give it up "
                        f'(scripts/overgear drop-series {slug} {sid} "<why>")')
        if decision and self.state["phases"][phase].get("reopened"):
            return f"{phase} was reopened and its report is still the old one: scripts/overgear {self._command(phase)}"
        report = self._report(phase)
        if decision and report and not os.path.exists(os.path.join(self.dir, report[0])):
            return f"{phase} has no report ({report[0]}): scripts/overgear {report[1].format(slug=slug)}"
        return None

    def closing_problem(self, phase: str, decision: bool = True) -> str | None:
        """What would stop `phase` from being closed now (`_closing_problem`), asked with the dossier locked and nothing changed: for a command that does long work before it decides its
        phase (`adopt` calibrates and commits first), so that it does not do that work for a decision that `decide` would refuse."""
        _check_phase(phase)
        with self._transaction():
            return self._closing_problem(phase, decision)

    def _adopting(self) -> str | None:
        """That another process is adopting now, as a sentence: the one that ADOPTING_FILE names, while it lives (its pid and its start time, as a job's). None when there is no such file, when
        that process is gone, and when the file cannot be read, which is nobody's who could be waited for."""
        from overgear import jobs  # here: jobs imports this module for `Campaign`

        kept = self._read_json(*ADOPTING_FILE.split("/"))
        try:
            living = kept["pid"] != os.getpid() and jobs._running(kept)
        except (KeyError, TypeError):
            return None
        return f"the adoption is being made by another process (pid {kept['pid']}): wait for it to end" if living else None

    def unfinished_adoption(self) -> str | None:
        """What the campaign has of an adoption in flight, as a sentence with the way out, None when it has nothing: `adopt` keeps ADOPTING_FILE from before the launcher calibrates until its report is written or
        everything is as it was, so the file is there while another process adopts (`_adopting`) and after an adoption that was cut. A kill and the machine going off run no rollback: the launcher then has
        the start that the model had, or the new one, measured, with its record and its commit made or not, and only the next `adopt` makes the one or the other whole. A phase that is
        closed was closed over this sentence by a person (`force`, which the journal keeps), who has nothing more to be told; not when the adoption took the place of another (`_adopting_again`), which begins with the phase closed."""
        again = self._adopting_again()
        if not again and (self._status("adopt") not in _OPEN or not os.path.exists(os.path.join(self.dir, ADOPTING_FILE))):
            return None
        return self._adopting() or ("the adoption was cut before its end (a kill, or the machine went off); the launcher starts the model with the start that it had, or with the new one if the adoption had it measured "
                                    f"and written already: run {again or 'scripts/overgear ' + self._command('adopt')}, which carries the adoption to its end")

    def _adopting_again(self) -> str | None:
        """The command of the adoption that takes the place of another (`adopt --again`) and that ADOPTING_FILE says is under way or was cut, None when the file is not there or is of a first one."""
        kept = self._read_json(*ADOPTING_FILE.split("/"))
        return ADOPT_AGAIN.format(slug=self.state["slug"], arm=kept["arm"]) if isinstance(kept, dict) and kept.get("again") is True and isinstance(kept.get("arm"), str) else None

    def _closing_note(self, phase: str, decision: bool, force: str | None) -> str | None:
        """None when `phase` may be closed; the note for the journal when `force` (a reason) overrides what stops it; CampaignError when something stops it and
        `force` is None. Called with the lock held."""
        problem = self._closing_problem(phase, decision)
        if problem is None:
            return None
        if force is None:
            raise CampaignError(f"{phase} cannot be closed now: {problem}; to close it all the same, give --force \"<why>\" (the journal keeps it)")
        return f"forced past: {problem}\nreason: {force}"

    def decide(self, phase: str, text: str, force: str | None = None) -> None:
        """Close a running phase with the driver's decision. It is refused while a job of the campaign runs, while a series of the phase is unfinished, while
        an adoption has not come to its end (`unfinished_adoption`) and while the report of the phase is missing (`_closing_problem`), unless `force` gives the
        reason to close it all the same; the journal keeps the reason and what it overrode."""
        _check_phase(phase)
        text = _required(text, "decision")
        force = None if force is None else _required(force, "force reason")
        with self._transaction():
            status = self._status(phase)
            if status == "pending":
                raise CampaignError(f"{phase} has not started; next: {self.next_step()}")
            if status != "running":
                raise CampaignError(f"{phase} is {status}")
            forced = self._closing_note(phase, True, force)
            entry = self.state["phases"][phase]
            entry["decision"] = text
            entry["status"] = "done"
            entry.pop("reopened", None)
        self.journal("decision", f"{phase}: {text}" + (f"\n{forced}" if forced else ""))

    def skip(self, phase: str, reason: str, force: str | None = None) -> None:
        """Close a phase that is not run, with the reason written down. A skipped phase counts as done. It is refused while a job of the campaign runs, while a
        series of the phase is unfinished and while an adoption has not come to its end, unless `force` gives the reason to close it all the same (`decide`)."""
        _check_phase(phase)
        reason = _required(reason, "reason")
        force = None if force is None else _required(force, "force reason")
        with self._transaction():
            status = self._status(phase)
            if status not in _OPEN:
                raise CampaignError(f"{phase} is {status}")
            self._require_earlier_closed(phase)
            forced = self._closing_note(phase, False, force)
            entry = self.state["phases"][phase]
            entry["skip_reason"] = reason
            entry["status"] = "skipped"
            entry.pop("reopened", None)
        self.journal("skip", f"{phase}: {reason}" + (f"\n{forced}" if forced else ""))

    def reopen(self, phase: str, why: str) -> None:
        """Set a phase that is `done` back to `running`, so that its command makes its report again and `decide` closes it as it always does. The phase is `REOPENABLE` (the others
        were measured on: a sentence says so and names the ones that are), it is not `skipped`, `pending` or `running` already, no job of the campaign runs, and the phase that reads
        its report is not `done` (an adoption is not made again). The phase keeps a mark, `reopened` (`why` and when), until its command has made the report (`report_made`): `next`
        prints the command again and `decide` refuses meanwhile. The journal keeps `why` and the decision that was closed, which `stato.json` no longer holds."""
        _check_phase(phase)
        why = _required(why, "reason")
        with self._transaction():
            status = self._status(phase)
            if status != "done":
                raise CampaignError(f"{phase} is {status}: only a phase that is done can be reopened")
            rule = self._reopen_rule(phase)
            if rule is None:
                raise CampaignError(f"{phase} cannot be reopened: a later phase was measured on what it decided; the phases that can be made again are "
                                    + "; ".join(f"{name} ({reason})" for name, (_, reason) in {**REOPENABLE, **OWN_REOPENABLE}.items())
                                    + f"; {', '.join(OWN_REOPENABLE)} only for a campaign whose check is its engine's own ({', '.join(OWN_REPORTS[name][0] for name in OWN_REOPENABLE)} is in its dossier)")
            reader = rule[0]
            if self._status(reader) == "done":
                raise CampaignError(f"{phase} cannot be reopened: {reader} is done, and its record was made from the report of {phase}")
            job_id = self._running_job()
            if job_id:
                raise CampaignError(f"{phase} cannot be reopened now: job {job_id} still runs: scripts/overgear wait {self.state['slug']} {job_id}")
            entry = self.state["phases"][phase]
            closed = entry["decision"]
            entry["status"], entry["decision"], entry["reopened"] = "running", None, {"why": why, "at": _now()}
        self.journal("reopen", f"{phase}: {why}\nthe decision that was closed: {closed}")

    def _reopen_rule(self, phase: str) -> tuple | None:
        """(the phase that reads the report of `phase`, why it may be made again) for a phase that `reopen` accepts, else None: the phases of `REOPENABLE`, and those of
        `OWN_REOPENABLE` once the campaign planned the check of its engine's own (`OWN_REPORTS`)."""
        if phase in REOPENABLE:
            return REOPENABLE[phase]
        own = OWN_REPORTS.get(phase)
        if phase in OWN_REOPENABLE and own and os.path.exists(os.path.join(self.dir, own[0])):
            return OWN_REOPENABLE[phase]
        return None

    def stopped(self) -> str | None:
        """That the user stopped a job of this campaign and did not let it go on yet, as a sentence (`STOPPED`): `overgear pause` names the job in PAUSED.json and `overgear resume` takes it out again. None when
        that file names none of the campaign's jobs."""
        from overgear import jobs  # here: jobs imports this module for `Campaign`

        paused, dossier = jobs.paused(), os.path.relpath(self.dir, paths.campaign_root())
        return STOPPED.format(at=paused["at"]) if any(work["dossier"] == dossier for work in paused["works"]) else None

    def running_job(self) -> str | None:
        """The id of the newest job of the campaign that still runs (`_running_job`), None when none does: for a command that moves what a job reads. The dossier is read again first."""
        with self._transaction():
            return self._running_job()

    def phase_status(self, phase: str) -> str:
        """The status of `phase` as the dossier says it now (the file is read again under the lock, as every method that changes a phase does)."""
        _check_phase(phase)
        with self._transaction():
            return self._status(phase)

    def report_made(self, phase: str) -> None:
        """The command of a reopened `phase` has written its report again, or has put the old one away (`ncnumerics --again` and `screen --again`, whose jobs make the new one): the mark that `reopen` left is
        taken off, and `decide` no longer waits for it. A phase that was not reopened is left as it is."""
        _check_phase(phase)
        with self._transaction():
            self.state["phases"][phase].pop("reopened", None)

    def _read_json(self, *names: str):
        """The JSON of a file of the dossier, None when it is not there or cannot be read."""
        try:
            with open(os.path.join(self.dir, *names), encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return None

    def _arm_engine(self) -> str | None:
        """The engine of the arm that this campaign will adopt, as the dossier says it before `adopt` is given the arm: the new arms of the newest finished series of its confirm (the
        series that did not exist when the phase started, `series_before`), else the engine that the intake chose (`intake.json`, `choice`: the baseline's own arm is adopted when
        nothing was confirmed). None when the dossier says neither, or says two."""
        confirm = self.state["phases"]["confirm"]
        if confirm["status"] in ("running", "done") and "series_before" in confirm:
            newest = None
            for sid in self._series_ids():
                if sid in confirm["series_before"]:
                    continue
                result = os.path.join(self.dir, "series", sid, "RESULT.json")
                planned = self._read_json("series", sid, "SERIES.json")
                if os.path.isfile(result) and isinstance(planned, dict) and planned.get("kind") == "abba" and (newest is None or os.stat(result).st_mtime_ns > newest[0]):
                    newest = (os.stat(result).st_mtime_ns, planned)
            if newest is not None:
                try:
                    new = {name for entry in newest[1]["compare"] for name in entry["new"]}
                    found = {arm["engine"] for arm in newest[1]["arms"] if arm["name"] in new}
                except (KeyError, TypeError):
                    found = set()
                return found.pop() if len(found) == 1 else None
        intake = self._read_json("intake.json")
        choice = intake.get("choice") if isinstance(intake, dict) else None
        return choice if isinstance(choice, str) else None

    def _command(self, phase: str) -> str:
        """The command line of `phase` as `next_step` prints it, without `scripts/overgear `: the engine's own (`OWN_COMMAND_LINES`) for a campaign whose arm runs an engine that has one, with
        `--again` once the phase was set back by `reopen` (its plan is there, and `ncnumerics` refuses to plan over it), else the one of `COMMAND_LINES`."""
        own = OWN_COMMAND_LINES.get(phase)
        template = COMMAND_LINES.get(phase, "{name} {slug}")
        if own and self._arm_engine() == own[0]:
            template = own[2] if self.state["phases"][phase].get("reopened") else own[1]
        if phase in REOPENED_COMMAND_LINES and self.state["phases"][phase].get("reopened"):
            template = REOPENED_COMMAND_LINES[phase]
        return template.format(name=phase, slug=self.state["slug"], knobs="<knobs>", workloads=",".join(workloads.confirm_set(self.state["invariants"]["context"])))

    def add_job(self, job_id: str) -> None:
        """List a detached job (jobs.submit) in stato.json, from the file as it is now: two submits at once keep both."""
        job_id = _required(job_id, "job id")
        with self._transaction():
            self.state["jobs"].append(job_id)

    def add_hold(self, entry: dict) -> None:
        """Add a hold of the GPU that is over to `hours`, the ledger of `overgear.hours` (which makes the entry), from the file as it is now."""
        with self._transaction():
            self.state["hours"].append(entry)

    def record_files(self, files: list[dict]) -> None:
        """Record the files of the model as the intake found them, in `invariants["files"]`: for each file, in shard order, its
        `path`, `size`, `mtime_ns` and `sha256` (`phases.hash_files` makes the list). A second call replaces the first. Every arm
        compares the files with this record before it starts (`arms.check_invariants`); until it is written they are `None`
        and every arm is refused."""
        files = _check_files(files)
        with self._transaction():
            self.state["invariants"]["files"] = files
        total = sum(entry["size"] for entry in files)
        self.journal("files", f"{len(files)} file{'' if len(files) == 1 else 's'}, {total} bytes")

    def add_repo_file(self, path: str) -> None:
        """List a file of the repository (`path`, relative to its root: `firemine/mtp_vocab/<name>.txt`) that this campaign made or changed, in
        `repo_files`, from the file as it is now. `adopt` commits these files with its record and nothing else of the repository. A path listed
        twice stays once; a path that is absolute or leaves the repository is refused."""
        path = _required(path, "repo file")
        normal = os.path.normpath(path)
        if os.path.isabs(normal) or normal == ".." or normal.startswith(".." + os.sep) or normal == ".":
            raise CampaignError(f"repo file {path!r} must be a path inside the repository, relative to its root")
        with self._transaction():
            if normal not in self.state["repo_files"]:
                self.state["repo_files"].append(normal)

    def _running_job(self) -> str | None:
        """The newest job of stato.json whose job file (jobs.py writes it) says it still runs, else None. A file that is missing
        or unreadable is no job that runs, and neither is the job this process is (a command that runs as a job asks what comes
        after it, not what to wait for). The file is read as every reader reads it (`jobs.current`): a file that says `running` for a process that is
        gone (killed with SIGKILL by the memory guard or oomd, or by a reboot) is recorded as failed there and then, and is no job that runs: `next` said `wait` to
        the duel `nano2` of 2026-12-18 for hours after its job was killed."""
        from overgear import jobs  # here: jobs imports this module for `Campaign`

        own = os.path.abspath(os.environ.get(ENV_JOB, "")) if os.environ.get(ENV_JOB) else None
        for job_id in reversed(self.state["jobs"]):
            path = os.path.join(self.dir, "jobs", job_id + ".json")
            if os.path.abspath(path) == own:
                continue
            try:
                if jobs.current(path, job_id).get("state") == "running":
                    return job_id
            except (OSError, ValueError, KeyError, TypeError, AttributeError):  # JobError is a ValueError; a file without the keys of a job is no job
                continue
        return None

    def _series_ids(self) -> list:
        """The names of the series of this campaign, sorted: the directories of `series/` that hold a SERIES.json (`series/probes/` and the like do not)."""
        root = os.path.join(self.dir, "series")
        try:
            names = sorted(os.listdir(root))
        except OSError:
            return []
        return [sid for sid in names if os.path.isfile(os.path.join(root, sid, "SERIES.json"))]

    def _open_series(self, phase: str) -> tuple:
        """(the started ones as (mtime of progress.json, sid), the ones that never started as sids) among the series of `phase` that have no RESULT.json and were not
        dropped (DROPPED.json). The series of a phase are the ones that did not exist when it started (`start_phase` lists them in `series_before`); a phase that has not started has
        none of its own (the series that exist are the earlier phases'), and a running phase of a series without the list is a `stato.json` that `start_phase` did not write."""
        entry = self.state["phases"][phase]
        if entry["status"] == "pending":
            return [], []
        if "series_before" not in entry:
            raise CampaignError(f"{os.path.join(self.dir, 'stato.json')} lists no `series_before` for {phase}, which is {entry['status']}: `start_phase` writes it when a phase that runs a series starts")
        before = entry["series_before"]
        started, fresh = [], []
        for sid in self._series_ids():
            directory = os.path.join(self.dir, "series", sid)
            if sid in before or any(os.path.exists(os.path.join(directory, name)) for name in ("RESULT.json", DROPPED)):
                continue
            progress = os.path.join(directory, "progress.json")
            if os.path.exists(progress):
                started.append((os.stat(progress).st_mtime, sid))
            else:
                fresh.append(sid)
        return started, fresh

    def _unfinished_series(self, phase: str) -> str | None:
        """The command that finishes the series of `phase` that has no RESULT.json and was not dropped, else None: `series resume` for the newest one that has
        started (it has `progress.json`: a job that ended with an error, or was lost, left it half way), else `series run` for one that never started. Called when
        no job runs: nothing is making the result."""
        started, fresh = self._open_series(phase)
        slug = self.state["slug"]
        if started:
            return f"scripts/overgear run {slug} -- series resume {slug} {max(started)[1]}"
        if fresh:
            return f"scripts/overgear run {slug} -- series run {slug} {fresh[0]}"
        return None

    def drop_series(self, sid: str, reason: str, force: str | None = None) -> None:
        """Give up the series `sid`, with the reason written down: DROPPED.json in its directory, which `_open_series` skips, so that `next` no longer asks to
        finish it and a decision no longer waits for it. A series that has its result, or was dropped already, is refused; so is one while a job of the campaign
        runs (it could be the job that runs it), unless `force` gives the reason (`decide`). The series stays on the disk, with its arms."""
        reason = _required(reason, "reason")
        force = None if force is None else _required(force, "force reason")
        if not isinstance(sid, str) or sid != os.path.basename(sid) or sid in ("", ".", ".."):
            raise CampaignError(f"bad series name {sid!r}")
        with self._transaction():
            directory = os.path.join(self.dir, "series", sid)
            if sid not in self._series_ids():
                raise CampaignError(f"no series {sid!r} in campaign {self.state['slug']}: {directory}")
            if os.path.exists(os.path.join(directory, "RESULT.json")):
                raise CampaignError(f"series {sid} has its result: there is nothing to give up")
            if os.path.exists(os.path.join(directory, DROPPED)):
                raise CampaignError(f"series {sid} was dropped already: {directory}")
            job_id = self._running_job()
            if job_id and force is None:
                raise CampaignError(f"job {job_id} still runs and may be running series {sid}: scripts/overgear wait {self.state['slug']} {job_id}; "
                                    f'to drop it all the same, give --force "<why>"')
            fsio.write_json(os.path.join(directory, DROPPED), {"sid": sid, "reason": reason, "dropped": _now(), "forced": force})
        self.journal("drop-series", f"{sid}: {reason}" + (f"\nforced past: job {job_id} still runs\nreason: {force}" if job_id and force else ""))

    def _again(self, phase: str) -> str | None:
        """The command that makes arms for the next numbers of the knobs that the report of a screen names (`next_arms` of `screen/SCREEN.json`: the fastest arm of a knob was the last of the
        numbers tried), `screen --again`, with their knobs; None for another phase and for a report that names none. `decide` is not refused meanwhile: the driver may close the phase with the
        reason the numbers are not run."""
        if phase != "screen":
            return None
        found = self._read_json(*REPORT_STEPS[phase][0].split("/"))
        items = found.get("next_arms") if isinstance(found, dict) else None
        knobs = [item["knob"] for item in items if isinstance(item, dict) and isinstance(item.get("knob"), str)] if isinstance(items, list) else []
        return "scripts/overgear " + AGAIN_COMMAND.format(slug=self.state["slug"], knobs=",".join(knobs)) if knobs else None

    def next_step(self) -> str:
        """The command the procedure expects next, as one line: for the first phase that is neither done nor skipped, then, once the model is adopted, for one real tool call of it (`_works_step`). A running
        phase waits for its decision, or for the job that still runs (a decision before its numbers exist would mean nothing), or for its
        series to finish, or, when it ends in a report (`REPORT_STEPS`), for the report. `adopt` closes its own phase: one that is running failed, was cut or is under way in another process, and it is
        run again until its report says that the model is adopted (`decide` is not refused after a failure, which put everything back: a person may have finished it by hand).
        When every phase is closed it is the loop that makes the adopted arm faster (`_improve_step`). Of a campaign that the user stopped it is no command, but the sentence of `stopped`."""
        stopped = self.stopped()
        if stopped:
            return stopped
        slug = self.state["slug"]
        for name in PHASES:
            status = self._status(name)
            if status in ("done", "skipped"):
                continue
            if status == "running":
                job_id = self._running_job()
                if job_id:
                    return f"scripts/overgear wait {slug} {job_id}"
                unfinished = self._unfinished_series(name) if name in SERIES_PHASES else None
                if unfinished:  # the job ended (an error, a kill, a reboot) before the series had its result: a decision would rest on nothing
                    return unfinished
                if self.state["phases"][name].get("reopened"):  # `reopen` set it back so that its command makes the report again
                    return "scripts/overgear " + self._command(name)
                report = self._report(name)
                if report and not os.path.exists(os.path.join(self.dir, report[0])):  # the series has its result, the report is not written
                    return "scripts/overgear " + report[1].format(slug=slug)
                again = self._again(name)
                if again:  # the fastest arm of a knob was the last number it tried: its next numbers are still to be run
                    return again
                if name == "adopt" and (self.unfinished_adoption() or not os.path.exists(os.path.join(self.dir, ADOPTED_FILE))):  # nothing was adopted yet, and a decision would say that something was
                    return self._adopting() or "scripts/overgear " + self._command(name)
                return f'scripts/overgear decide {slug} {name} "<what you decided>"'
            if name in NOT_BUILT:
                return f'scripts/overgear skip {slug} {name} "not built yet (plan {NOT_BUILT[name]})"'
            return "scripts/overgear " + self._command(name)
        return self._works_step() or self._improve_step() or "campaign complete: every phase is done or skipped"

    def _works_step(self) -> str | None:
        """One real tool call of the adopted model after every adoption: `brain check`, or the wait for it. None when nothing was adopted, while an adoption in its place is under way or was cut (`_improve_step` names it), when the launcher cannot start the model any more (its file is gone), and once
        a check has judged it since the adoption, whatever it found: it says whether the model can drive overgear, and is no condition of the adoption. A check that judged nothing is asked for again."""
        from overgear import brain, drivers  # here: brain imports exams, which imports this module

        adopted = self._read_json(*ADOPTED_FILE.split("/")) if self._status("adopt") == "done" and not self._adopting_again() else None
        model = (adopted.get("arm") or {}).get("model_id") if isinstance(adopted, dict) else None
        if not model:
            return None
        try:
            if not drivers.startable(firemine_config.load(), model) or brain.judged_since(model, os.path.getmtime(os.path.join(self.dir, ADOPTED_FILE))):
                return None
            check = brain.under_check(model)
        except (ValueError, OSError) as error:  # the launcher's configuration, or its list of models
            raise CampaignError(str(error)) from None
        if check:
            return "scripts/overgear brain wait %s %s" % check
        job_id = self._running_job()  # it has the card: the check would wait for it
        return f"scripts/overgear wait {self.state['slug']} {job_id}" if job_id else f"scripts/overgear brain check {model}"

    def _improve_step(self) -> str | None:
        """What goes on after the adoption: the loop that makes the adopted arm faster (`overgear.improve`), and the adoption of what it kept; None when there is nothing of them to do. An adoption of that kind that is under way or was cut
        comes before all. Then the campaign adopted an arm: every engine has a table of findings (`findings.load_table`), its own or the plain one. A run of the loop that its budget ended, that was killed, or that needs
        only the restart of the PC (a clock limit is missing, the card does not answer) goes on. Once the last run finished or was stopped (by a person, or at a power-off, which a person's flag passes) it is what it kept
        (`improve.next_adoption`), and after it a loop that finished is offered once more when it has something new to look for (`improve.looks_again`), or when what it closed was closed under other conditions (`improve.reopened`); one that was stopped is not."""
        again = self._adopting_again()
        if again:
            return self._adopting() or again
        adopted = self._read_json(*ADOPTED_FILE.split("/")) if self._status("adopt") == "done" else None
        engine = (adopted.get("start") or {}).get("engine") if isinstance(adopted, dict) else None
        if not engine:
            return None
        slug, job_id = self.state["slug"], self._running_job()
        if job_id:
            return f"scripts/overgear wait {slug} {job_id}"
        found = self._read_json("improve", "IMPROVE.json")
        last = found["runs"][-1] if isinstance(found, dict) and found.get("runs") else {}
        if not last.get("finished") and not last.get("stopped"):
            return f"scripts/overgear improve {slug}"
        from overgear import improve  # here: improve imports this module

        try:
            return improve.next_adoption(self) or (f"scripts/overgear improve {slug}" if last.get("finished") and (improve.looks_again(found, engine) or improve.reopened(self, engine, firemine_config.load())) else None)
        except improve.ERRORS as error:  # the launcher's configuration or its registry cannot be read
            raise CampaignError(f"what the loop of {slug} kept cannot be looked at: {error}") from None


def _open_clues(slug: str | None = None, blocking_only: bool = False) -> list:
    """The open entries of the register of the clues (`clues.open_clues`). CampaignError for a register that cannot be read."""
    from overgear import clues  # here: clues imports this module for `Campaign`

    try:
        return clues.open_clues(clues.register_path(), slug, blocking_only)
    except clues.CluesError as error:
        raise CampaignError(str(error)) from None


def _clues_despite(despite: list, model_path: str) -> list:
    """The open clues that a campaign of the model at `model_path` would meet, each with the user's words that let it go past: `[(the entry, his words), ...]` from `despite`, `[[an id, the words], ...]`. A clue of
    one architecture is met by the models of that architecture only (`clues.stops`; the file's header says which it is). CampaignError while one is open that `despite` does not name, with what it says and the ways
    out; for words that are empty; and for an id that stops nothing here: the user's word is about a clue that is there."""
    from overgear import clues  # here: clues imports this module for `Campaign`

    arch, stopping, words = gguf.read_architecture(model_path), _open_clues(blocking_only=True), {name: " ".join(said.split()) for name, said in despite}
    met = [entry for entry in stopping if clues.stops(entry) in (clues.EVERY, arch)]
    for name, said in words.items():
        if name not in [entry["id"] for entry in met]:
            raise CampaignError(f"--despite {name}: no open clue of that id stops this campaign (scripts/overgear clues list --open)")
        if not said:
            raise CampaignError(f"--despite {name} takes the user's own words, got none")
    left = [entry for entry in met if entry["id"] not in words]
    if left:
        name = left[0]["id"] if len(left) == 1 else "<id>"
        raise CampaignError(f"a campaign of this model would meet {'this open clue' if len(left) == 1 else 'these open clues'} again: "
                            + "; ".join(f"{entry['id']} ({entry['kind']}, seen in {', '.join(entry['seen'])}): {entry['says']}" for entry in left)
                            + f". Three ways out: the commit that fixed it (scripts/overgear clues close {name} --commit <sha>), the user's word that it is no defect (scripts/overgear clues close {name} "
                            f"--not-a-defect \"<the user's words>\"), the user's word that the campaign is made all the same (scripts/overgear new ... --despite {name} \"<the user's words>\"). The last two are the user's to say: tell them "
                            "what the clue says and ask, never write the words yourself")
    if arch is None and len(met) < len(stopping):
        print(f"overgear: the header of {model_path} does not say its architecture, so the open clues of one architecture ({len(stopping) - len(met)}) were not compared with it "
              "(scripts/overgear clues list --open)", file=sys.stderr)
    return [(entry, words[entry["id"]]) for entry in met]


def _cmd_new(args) -> int:
    refuse_under_executor("new")
    passed = _clues_despite(args.despite, args.model_path)
    campaign = Campaign.create(paths.campaign_root(), args.model_path, args.quant, args.context, args.slug)
    if passed:
        campaign.journal("despite", "made on the user's word while these clues are open:\n"
                         + "\n".join(f"{entry['id']} ({entry['kind']}): {entry['says']}\nthe user's words: {said}" for entry, said in passed))
    invariants = campaign.state["invariants"]
    print(f"created {campaign.dir}")
    print(f"model {invariants['model']}, quantization {invariants['quant']}, context {invariants['context']}")
    print(f"next: {campaign.next_step()}")
    return 0


def _open_phase(directory: str) -> str:
    """Where the campaign in `directory` is, from its stato.json alone: its first phase that is not closed. A file that cannot be read is said, and stops nothing."""
    try:
        phases = _load(directory)["phases"]
        return next((f"{name} {phases[name]['status']}" for name in PHASES if phases[name]["status"] not in ("done", "skipped")), "every phase is closed")
    except (CampaignError, OSError, KeyError, TypeError) as error:
        return f"its state cannot be read: {error}"


def _status_of_all() -> int:
    """`status` without a name: the word of a works check when there is one, then a line for each campaign. The root holds other things too (the lab, the duels): a campaign has a stato.json."""
    root = paths.campaign_root()
    found = [name for name in sorted(os.listdir(root)) if os.path.isfile(os.path.join(root, name, "stato.json"))] if os.path.isdir(root) else []
    if os.environ.get(ENV_WORKS_WORD):
        print(os.environ[ENV_WORKS_WORD])
    for name in found:
        print(f"{name}: {_open_phase(os.path.join(root, name))}")
    if not found:
        print(f"no campaign under {root}")
    return 0


def _cmd_status(args) -> int:
    if args.slug is None:
        return _status_of_all()
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    state = campaign.state
    invariants = state["invariants"]
    print(f"campaign {state['slug']}: {campaign.dir}")
    print(f"model {invariants['model']}, quantization {invariants['quant']}, context {invariants['context']}")
    for name in PHASES:
        phase = state["phases"][name]
        detail = phase["decision"] or phase["skip_reason"] or ("reopened: %s" % phase["reopened"]["why"] if phase.get("reopened") else (campaign.unfinished_adoption() if name == "adopt" else None) or "")
        print(f"  {name:<9} {phase['status']:<8} {' '.join(detail.split())}".rstrip())
    print(f"jobs: {len(state['jobs'])}")
    print(f"next: {campaign.next_step()}")
    return 0


def _cmd_decide(args) -> int:
    refuse_under_executor("decide")
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    campaign.decide(args.phase, " ".join(args.text), args.force)
    print(f"decided {args.phase}")
    print(f"next: {campaign.next_step()}")
    return 0


def _cmd_skip(args) -> int:
    refuse_under_executor("skip")
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    _check_phase(args.phase)
    if args.phase == "intake" and campaign.state["invariants"]["files"] is None:
        # the intake is what records the model's files, and every arm is refused until it has: with the phase skipped, `intake` refuses to run too, and nothing else
        # records them, so the campaign could never run an arm
        raise CampaignError(f"intake cannot be skipped: it records the files of the model, and every arm is refused until they are recorded "
                            f"(scripts/overgear intake {campaign.state['slug']})")
    campaign.skip(args.phase, " ".join(args.reason), args.force)
    print(f"skipped {args.phase}")
    print(f"next: {campaign.next_step()}")
    return 0


def _cmd_reopen(args) -> int:
    refuse_under_executor("reopen")
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    campaign.reopen(args.phase, " ".join(args.why))
    print(f"reopened {args.phase}")
    print(f"next: {campaign.next_step()}")
    return 0


def _cmd_drop_series(args) -> int:
    refuse_under_executor("drop-series")
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    campaign.drop_series(args.sid, " ".join(args.reason), args.force)
    print(f"dropped series {args.sid}")
    print(f"next: {campaign.next_step()}")
    return 0


def _cmd_next(args) -> int:
    """The open clues of the campaign go to stderr (`clues.told`: those that stop new campaigns in full, the others as one line), with a line that says that this one goes on, and so does what an adoption that
    has not come to its end left (`Campaign.unfinished_adoption`): stdout is the one command that a driver runs. Of a campaign that the user stopped the sentence that says so is all: the
    others say that the campaign goes on, and with which command."""
    from overgear import clues  # here: clues imports this module for `Campaign`

    campaign = Campaign.open(paths.campaign_root(), args.slug)
    stopped = campaign.stopped()
    if stopped:
        print(stopped)
        return 0
    try:
        opened = _open_clues(args.slug)
        for line in [*clues.told(opened, args.slug), "clues: this campaign goes on: its next step is below"] if opened else []:
            print(line, file=sys.stderr)
    except CampaignError as error:  # the next command does not depend on the register
        print(f"overgear: {error}", file=sys.stderr)
    line, unfinished = campaign.next_step(), campaign.unfinished_adoption()
    if unfinished and unfinished != line:  # of an adoption that another process makes the line is that sentence
        print(f"adopt: {unfinished}", file=sys.stderr)
    print(line)
    return 0


def register(subparsers) -> None:
    new = cli.add_command(
        subparsers, "new", "create the dossier of a model: its file, quantization and context", cli.guarded(_cmd_new, ERRORS)
    )
    new.add_argument("model_path", metavar="model-path", help="the model file; its stem makes the slug")
    new.add_argument("--quant", required=True, help="quantization to install, kept by every arm: the name of the header's general.file_type (Q8_0) or "
                                                    "the quantization word of the file's name (UD-IQ1_S), either one")
    new.add_argument("--context", required=True, type=int, help="context in tokens, kept by every arm")
    new.add_argument("--slug", help="campaign name (default: from the file name)")
    new.add_argument("--despite", action="append", nargs=2, default=[], metavar=("CLUE-ID", "WORDS"),
                     help="the user's own words that the campaign is made although this clue is open (`clues list --open`), kept in the journal; once for each clue")

    status = cli.add_command(
        subparsers, "status", "show the invariants, the phases and the next command of a campaign, or where each campaign is", cli.guarded(_cmd_status, ERRORS)
    )
    status.add_argument("slug", nargs="?", help="the campaign (default: one line for each)")

    decide = cli.add_command(
        subparsers, "decide", "close a running phase with a written decision", cli.guarded(_cmd_decide, ERRORS)
    )
    decide.add_argument("slug")
    decide.add_argument("phase", help="one of: " + ", ".join(PHASES))
    decide.add_argument("text", nargs="+", help="the decision")
    decide.add_argument("--force", metavar="WHY", help="close the phase although a job runs, a series of it is unfinished, its report is missing or its adoption was cut: the "
                                                       "reason, which the journal keeps with what it overrode")

    skip = cli.add_command(
        subparsers, "skip", "close a phase without running it, with a written reason", cli.guarded(_cmd_skip, ERRORS)
    )
    skip.add_argument("slug")
    skip.add_argument("phase", help="one of: " + ", ".join(PHASES))
    skip.add_argument("reason", nargs="+", help="why the phase is not run")
    skip.add_argument("--force", metavar="WHY", help="close the phase although a job runs, a series of it is unfinished or its adoption was cut: the reason, which the "
                                                     "journal keeps with what it overrode")

    reopen = cli.add_command(
        subparsers, "reopen", "set a done phase back to running so that its command makes its report again (" + ", ".join(REOPENABLE) + ", and " + ", ".join(OWN_REOPENABLE)
        + " of an engine's own check), with the reason", cli.guarded(_cmd_reopen, ERRORS)
    )
    reopen.add_argument("slug")
    reopen.add_argument("phase", help="one of: " + ", ".join(REOPENABLE) + ", " + ", ".join(OWN_REOPENABLE) + " (only for a campaign whose check is its engine's own)")
    reopen.add_argument("why", nargs="+", help="why the report is made again")

    drop = cli.add_command(
        subparsers, "drop-series", "give up a series that nobody finishes, with the reason: `next` stops asking for it", cli.guarded(_cmd_drop_series, ERRORS)
    )
    drop.add_argument("slug")
    drop.add_argument("sid", help="the series to give up (it stays on the disk)")
    drop.add_argument("reason", nargs="+", help="why nobody finishes it")
    drop.add_argument("--force", metavar="WHY", help="give it up although a job runs (which may be running it): the reason")

    next_ = cli.add_command(
        subparsers, "next", "print the command the procedure expects next", cli.guarded(_cmd_next, ERRORS)
    )
    next_.add_argument("slug")
