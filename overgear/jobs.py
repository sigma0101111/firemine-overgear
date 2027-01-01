"""Detached jobs: a command that outlives the call that started it, with a job file that says how it is going.

`submit` starts `python3 -m overgear <argv>` in a session and a systemd scope of its own (`own_scope`), its output in `<campaign>/jobs/<id>.log`, and writes
`<id>.json` beside it: `{"id", "argv", "pid", "pid_start", "pgid", "scope", "boot_id", "state", "started", "log", "status"}` (`scope` is the unit's name, null where no
user manager runs; `boot_id` is the boot the job began in: a job that still says `running`, or was recorded as lost, in another boot's file is what `overgear.powerlog` takes for
something that was under way when that boot ended), then, when it ends, `"finished"` and `"exit_code"`. `state` is `running`, `done` (exit code 0) or `failed`. The job writes its own end:
`python3 -m overgear` runs the command under `tracked`, which also turns SIGTERM into an exit (143), so that a
`kill -TERM -<pgid>` unwinds the command and the engine of its arm is stopped. Before it writes the end, a job that ran arms for a campaign has the clues that they left looked for, in a process of its own
(`overgear.clues.after_job`), and after it the user is told on his desktop that a long one has ended (`ENDS`), unless he stopped it: nothing of that changes the job's file or its exit code. `status` is one line of what the job is doing
now (`set_status`: "waiting for the GPU lock"). `wait` prints the log as it arrives and returns the exit code of the job, or
124 after `max_minutes`, with the job still running.

A job that was killed with SIGKILL cannot write its end: whoever reads its file (`current`: `wait`, and `Campaign._running_job`, which
`next` asks) sees its process gone with the state still `running` and records it as failed, with no exit code and with the last write of its log as its end (`_last_sign`), and stops its scope, so that what the job
left running (the ids server of a duel, an arm's engine) goes with it; `wait` returns 1. A process is the job's only while it has the start time recorded in
`pid_start` (field 22 of `/proc/<pid>/stat`, in clock ticks since boot): after a reboot the pid may belong to another process, which
is no longer the job, so a job whose pid is alive with another start time is gone too.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from datetime import datetime

from firemine import notice
from firemine.supervisor import CARD_STUCK
from overgear import cli, confine, fsio, gate, paths, powerlog
from overgear.campaign import ENV_JOB, Campaign, CampaignError  # ENV_JOB: the path of a job's own job file, in its environment
from overgear.common import now as _now

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TIMEOUT_CODE = 124
INTERRUPT_CODE = 130
TERM_CODE = 128 + signal.SIGTERM
LOST_CODE = 1
DEFAULT_MAX_MINUTES = 30.0
# Between two looks at the log and the job file.
POLL_S = 0.2
# A process that is gone while its file still says "running" may be writing its end: look once more after this.
LOST_GRACE_S = 0.5
# How long the stop of a lost job's scope may take to be asked of systemd (`--no-block`: the stop itself goes on in the background).
STOP_SCOPE_S = 20.0
# How a run of the loop says that an installed clock limit is missing (`firemine.limits.sentence`).
_NO_LIMIT = re.compile(r"contro gli spegnimenti, non (?:è attivo|sono attivi) ")


def _loop_ended(folder: str, code: int) -> str:
    """The sentence for an `improve-run` that ended with 0, which it does also when a power-off, a stop or the end of its time ended it: the last run of its IMPROVE.json says which. One that only a restart of the PC
    lets go on (the card does not answer, a clock limit is missing) is told with the sentence that says so, whatever was left of its time."""
    from overgear import improve  # here: improve imports this module

    runs = (improve.load(os.path.join(folder, improve.IMPROVE_DIR)) or {"runs": []})["runs"]
    why = runs[-1].get("why") or "" if runs else ""
    if not runs or runs[-1]["finished"]:
        how = "è finita"
    elif why == CARD_STUCK or _NO_LIMIT.search(why):
        return "La ricerca di velocità su %s si è fermata. %s" % (os.path.basename(folder), why)
    elif runs[-1]["stopped"] or runs[-1]["spent_s"] < runs[-1]["budget_minutes"] * 60:
        how = "si è fermata prima della fine"
    else:
        how = "ha usato tutto il suo tempo"
    return "La ricerca di velocità su %s %s." % (os.path.basename(folder), how)


def _brain_checked(folder: str, code: int) -> str | None:
    """The sentence for a `brain-run` that ended with 0. One that only tried the model (`brain check`) made it nothing: its BRAIN.json has no moment of the switch. Nor is it the brain when another one was chosen during its
    exams, which `why` says then."""
    check = _read(os.path.join(folder, "BRAIN.json"))
    return "Il modello scelto è il motore di overgear." if check["switched_at"] and not check["why"] else None


def _runner_fell(folder: str, code: int) -> str | None:
    """The sentence for an `upgrade-run`, whose upgrade tells how it ended itself. When its record still says `running` the runner fell before it could; not when another process has the upgrade: this job was refused it."""
    from overgear import upgrade, upgradereport  # here: they import this module

    made = upgrade.Upgrade(folder)
    with contextlib.suppress(upgrade._Held), made.only_one():
        doc = made.read()
        if doc["state"] == "running":
            return "%s si è fermato per un errore del programma (codice %d): ci riprova da solo una volta." % (upgradereport.title(doc), code)
    return None


def _night_ended(folder: str, code: int) -> str | None:
    """The sentence for a `night-run`: a night tells its own end, unless an error ended it."""
    return "Il lavoro di overgear da solo si è fermato per un errore (codice %d)." % code if code else None


def _mended(folder: str, code: int) -> str | None:
    """The sentence for a `mend`: the one of its record (`overgear.mend`), when the repair came to its end."""
    with contextlib.suppress(JobError):
        record = _read(os.path.join(folder, "MEND.json"))
        if record["state"] == ("failed" if code else "done"):
            return record["says"]
    return "La riparazione di un motore si è fermata per un errore (codice %d)." % code if code else None


# What the user reads on his desktop when a long job ends (`tracked`), by the first word of its command and then by its exit code; None is every code with no sentence of its own, 4 is
# `batch.STOPPED_CODE`, 5 a model that did not pass. A job of another kind tells nothing. A sentence can be a function of the dossier's folder and the exit code, which gives it whole, or None when nothing is to be told.
ENDS = {
    "improve-run": {0: _loop_ended, None: "La ricerca di velocità su %(dossier)s si è fermata per un errore (codice %(code)d)."},
    "batch": {0: "I lavori sul codice dei motori (%(dossier)s) sono finiti.", 4: "I lavori sul codice dei motori (%(dossier)s) si sono fermati prima della fine.",
              None: "I lavori sul codice dei motori (%(dossier)s) si sono fermati per un errore (codice %(code)d)."},
    "bump-run": {0: "Il motore più nuovo (%(dossier)s) è stato misurato.", None: "Il passaggio al motore più nuovo (%(dossier)s) si è fermato (codice %(code)d)."},
    "brain-run": {0: _brain_checked, 5: "Il motore di overgear resta quello di prima: il modello scelto non ha superato la prova.", None: "La prova del motore di overgear non è stata fatta: riprova."},
    "upgrade-run": {None: _runner_fell},
    "night-run": {None: _night_ended},
    "mend": {None: _mended},
}
# The sentence that asks him to restart the PC (`firemine.supervisor.CARD_STUCK`, `series.CARD_MAYBE_STUCK`, `improve.CARD_MAYBE_WRONG`), and in how many of the last lines of a job's log it is looked for: he reads it with the
# end of the job, because only he can do it and nothing else goes on until he does.
_RESTART = re.compile(r"(?:Forse la|La) scheda video [^:\n]*: riavvia il PC\.")
LAST_LINES = 12
# The codes of a job that he stopped himself, of which he is told nothing: Ctrl-C, a SIGTERM and `batch.PAUSED_CODE`. A pause also ends jobs with other codes (`_paused`).
HE_STOPPED_IT = (INTERRUPT_CODE, TERM_CODE, 6)


_JOB_ID = re.compile(r"j[0-9]+")


class JobError(ValueError):
    pass


def _read(path: str, job_id: str | None = None) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise JobError("no job %r (%s is missing)" % (job_id or os.path.basename(path), path)) from None
    except ValueError as error:
        raise JobError("%s is not valid JSON: %s" % (path, error)) from None
    if not isinstance(data, dict):
        raise JobError("%s is not a JSON object" % path)
    return data


def _update(path: str, changes: dict) -> dict:
    """Merge `changes` into the job file, under a lock on the jobs directory: the job and the process that started it write
    the same file, each only its own keys, and neither may lose the other's."""
    fd = os.open(os.path.dirname(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data = _read(path)
        data.update(changes)
        fsio.write_json(path, data)
        return data
    finally:
        os.close(fd)


def _job_path(campaign: Campaign, job_id: str) -> str:
    if not _JOB_ID.fullmatch(job_id):
        raise JobError("no job %r (the ids look like j1, j2, ...)" % job_id)
    return os.path.join(campaign.dir, "jobs", job_id + ".json")


def _new_file(directory: str) -> tuple:
    """(id, path) of a job file that did not exist: j1, j2, ... made with O_EXCL, so that two submits never get the same id."""
    os.makedirs(directory, exist_ok=True)
    number = 1
    while True:
        job_id = "j%d" % number
        path = os.path.join(directory, job_id + ".json")
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
        except FileExistsError:
            number += 1
            continue
        return job_id, path


# ------------------------------------------------------------------ the process that starts a job

def user_runtime_dir() -> str | None:
    """The directory of this user's systemd manager (`$XDG_RUNTIME_DIR`, else `/run/user/<uid>`) when the manager listens there, else None."""
    runtime = os.environ.get("XDG_RUNTIME_DIR") or "/run/user/%d" % os.getuid()
    return runtime if os.path.exists(os.path.join(runtime, "systemd", "private")) else None


def own_scope(slug: str, job_id: str) -> list:
    """The words in front of a job's command that give it a control group of its own, `overgear-<slug>-<job>-<number>.scope`: systemd-oomd kills a whole
    group when the memory runs out, and a job in the group of the terminal or editor that started it takes that with it (2026-12-18: the user's
    editor, its session and the job). `systemd-run --scope` becomes the command, so the pid, its start time and its session stay. Empty where no
    systemd user manager runs: the job then shares its caller's group. `systemd-run --user` finds the manager by `$XDG_RUNTIME_DIR` and fails
    without it (a job started from cron, a system unit, `sudo -u` or `env -i` has none): `submit` gives the job's environment the directory that this
    function looked in.

    The scope has `MemorySwapMax=0`: nothing of a job goes to swap. An arm starts its engine inside this group, and with zram and a swappiness of 150 the
    kernel moved 9.6 GiB of strata-nemochonk's experts to swap during the baseline of 2026-12-19 and read 8.9 GiB of them back, while the same engine
    started by the launcher, whose engine scopes have no swap, had none there. Weights in swap are read at the swap's speed, so an arm with them measures
    the swap; a job that does not fit the RAM is to be stopped by the guard or the kernel, not swapped."""
    tool = shutil.which("systemd-run")
    if tool is None or user_runtime_dir() is None:
        return []
    return [tool, "--user", "--scope", "--quiet", "--collect", "--unit=overgear-%s-%s-%d" % (slug, job_id, time.time_ns()), "-p", "MemorySwapMax=0", "--"]


def submit(campaign: Campaign, argv: list[str]) -> str:
    """Start `python3 -m overgear <argv>` detached and return its job id. The job runs in the caller's directory, with the
    repository on its path (and not a directory of the caller's that happens to hold an `overgear` package)."""
    argv = [str(word) for word in argv]
    if not argv:
        raise JobError("no command to run")
    job_id, path = _new_file(os.path.join(campaign.dir, "jobs"))
    log_path = os.path.join(os.path.dirname(path), job_id + ".log")
    scope = own_scope(campaign.state["slug"], job_id)
    unit = next((word[len("--unit="):] + ".scope" for word in scope if word.startswith("--unit=")), None)
    fsio.write_json(path, {"id": job_id, "argv": argv, "pid": None, "pid_start": None, "pgid": None, "scope": unit, "boot_id": powerlog.boot_id(), "state": "running", "started": _now(),
                           "log": log_path, "status": None})
    env = dict(os.environ)
    if scope:
        env.setdefault("XDG_RUNTIME_DIR", user_runtime_dir())  # `systemd-run --user` fails without it: the first word of the job
    env[ENV_JOB] = path
    env["PYTHONPATH"] = os.pathsep.join(part for part in (REPO_ROOT, env.get("PYTHONPATH")) if part)
    env["PYTHONSAFEPATH"] = "1"  # the working directory stays off sys.path: the repository's overgear is the one that runs
    with open(log_path, "ab") as log:
        try:
            proc = subprocess.Popen([*scope, sys.executable, "-u", "-m", "overgear", *argv], stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, env=env, start_new_session=True)
        except OSError as error:
            _update(path, {"state": "failed", "exit_code": None, "finished": _now(), "note": "cannot start: %s" % error})
            raise JobError("cannot start job %s: %s" % (job_id, error)) from error
    threading.Thread(target=proc.wait, name="overgear-reap-" + job_id, daemon=True).start()  # no zombie while this process lives
    _update(path, {"pid": proc.pid, "pid_start": gate.start_ticks(proc.pid), "pgid": proc.pid})  # start_new_session: the job leads its own group
    campaign.add_job(job_id)
    campaign.journal("job", "job %s started (pid %d): overgear %s\nlog %s" % (job_id, proc.pid, " ".join(argv), log_path))
    return job_id


class _LogTail:
    """The lines a log gained since the last call, printed whole: the last, unfinished line waits for its newline."""

    def __init__(self, path: str):
        self.path = path
        self.offset = 0
        self.partial = b""

    def print(self, last: bool = False) -> None:
        try:
            with open(self.path, "rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except FileNotFoundError:
            return
        self.offset += len(data)
        lines = (self.partial + data).split(b"\n")
        self.partial = lines.pop()
        if last and self.partial:
            lines.append(self.partial)
            self.partial = b""
        for line in lines:
            print(line.decode("utf-8", errors="replace"), flush=True)


def _running(job: dict) -> bool:
    """Whether the process of the job still runs: its pid is alive and is the process that was started (same start time)."""
    return job["pid"] is not None and gate.alive(job["pid"]) and gate.start_ticks(job["pid"]) == job["pid_start"]


def _stop_scope(job: dict) -> None:
    """Stop the systemd scope of a job that is gone, so that what it left running in it (the ids server and the reference tool of a duel, the engine of an
    arm) is stopped with it: a process that nobody follows holds the RAM and the GPU, and the job file is all that remembers it. A scope that is
    already gone, or no user manager, is no error."""
    tool = shutil.which("systemctl")
    if job.get("scope") and tool:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run([tool, "--user", "stop", "--no-block", job["scope"]], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=STOP_SCOPE_S, check=False)


def _last_sign(path: str, job: dict) -> str:
    """When the job of the file `path`, which was killed, ended: the last write of its log, or its start when that is later or the log is not there. The moment at which somebody reads its file can be hours
    later, and `finished` is what a job of before the load log is counted to (`overgear.hours`)."""
    started = datetime.fromisoformat(job["started"])
    try:
        return max(started, datetime.fromtimestamp(os.stat(path.removesuffix(".json") + ".log").st_mtime).astimezone()).isoformat(timespec="seconds")
    except OSError:
        return job["started"]


def _lost(path: str, job: dict) -> dict:
    """The job file of a job whose process is gone while it still says "running": looked at again after a moment (the end
    may be being written), then recorded as failed, and its scope stopped."""
    time.sleep(LOST_GRACE_S)
    job = _read(path)
    if job["state"] == "running" and not _running(job):
        job = _update(path, {"state": "failed", "exit_code": None, "finished": _last_sign(path, job), "status": None,
                             "note": "%s (killed?)" % powerlog.LOST_NOTE})
        _stop_scope(job)
        confine.give_back()
    return job


def current(path: str, job_id: str | None = None) -> dict:
    """The job file at `path` as the job is now: the one way to read whether a job runs. A file that says `running` for a process that is gone (killed with
    SIGKILL by the memory guard or oomd, or by a reboot; the duel `nano2` of 2026-12-18 stayed `running` for hours) is recorded as failed first
    (`_lost`), so that no reader goes on believing it: `wait`, and `Campaign._running_job`, which `next` asks."""
    job = _read(path, job_id)
    if job["state"] == "running" and not _running(job):
        job = _lost(path, job)
    return job


def wait(campaign: Campaign, job_id: str, max_minutes: float, command: str = "wait") -> int:
    """Print the log of the job as it arrives until it ends, then its end; return its exit code. After `max_minutes` return
    124 and leave the job running. `command` is the overgear command that waits for this kind of job, which the 124 line tells to run again
    (`wait` for a campaign's; a study that is not one, `duel`, has its own). `campaign` is anything with the `dir` and `state["slug"]` of one."""
    path = _job_path(campaign, job_id)
    job = _read(path, job_id)
    tail = _LogTail(job["log"])
    deadline = time.monotonic() + max_minutes * 60
    while True:
        job = current(path, job_id)
        if job["state"] != "running":
            tail.print(last=True)
            code = job.get("exit_code")
            what = "exit code %d" % code if isinstance(code, int) else job.get("note", "no exit code")
            print("job %s %s: %s" % (job_id, job["state"], what), flush=True)
            return code if isinstance(code, int) else LOST_CODE
        tail.print()
        if time.monotonic() >= deadline:
            print("overgear wait: job %s is still running after %g minutes (pid %d, %s); it keeps running.\n"
                  "wait again: scripts/overgear %s %s %s" % (job_id, max_minutes, job["pid"], job.get("status") or "no status",
                                                            command, campaign.state["slug"], job_id), flush=True)
            return TIMEOUT_CODE
        time.sleep(POLL_S)


# ------------------------------------------------------------------ the process that is a job

def set_status(text: str | None) -> None:
    """Write what this process is doing into its job file (None clears it). A process that is not a job has no file: no-op."""
    path = os.environ.get(ENV_JOB)
    if path:
        try:
            _update(path, {"status": text})
        except (OSError, JobError):
            pass  # advice, not a result


def _on_sigterm(signum, frame) -> None:
    raise SystemExit(TERM_CODE)


@contextlib.contextmanager
def sigterm_unwinds() -> Iterator[None]:
    """While the block runs, SIGTERM raises SystemExit(143) in the main thread: the code underneath unwinds, so the engine of
    its arm is stopped and the lock and the reservation are let go, instead of the process dying with them held."""
    previous = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _exit_code(code) -> int:
    """The exit status of a SystemExit: None is 0, a number is itself, a message is printed by Python and is 1."""
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def _in_a_line(error: Exception) -> str:
    return " ".join(("%s: %s" % (type(error).__name__, error)).split())


def paused_file() -> str:
    """`<lab>/PAUSED.json`: what the last press of `overgear pause` stopped, for `overgear resume` (`overgear.pause` writes it)."""
    return os.path.join(paths.lab_root(), "PAUSED.json")


def paused() -> dict:
    """The content of PAUSED.json, `{"at", "works": [{"dossier", "argv"}], "batches": [{"id", "own"}], "upgrades": [ids]}`, with `resumed` once he pressed `Continua` and something could not start; one with nothing in it when there is none."""
    try:
        return _read(paused_file())
    except JobError:
        return {"at": None, "works": [], "batches": [], "upgrades": []}


def work_of(path: str, job: dict) -> dict:
    """The job of the file `path` as PAUSED.json names it: its dossier, a folder from the campaign root, and its words."""
    return {"dossier": os.path.relpath(os.path.dirname(os.path.dirname(path)), paths.campaign_root()), "argv": job["argv"]}


def _paused(path: str, job: dict) -> bool:
    """Whether a pause ended the job: PAUSED.json names it, and it began before the last press. What began later is told, although an old record has the same words."""
    record = paused()
    return work_of(path, job) in record["works"] and datetime.fromisoformat(job["started"]) <= datetime.fromisoformat(record["at"])


def _restart(job: dict) -> str:
    """The sentence of the end of the job's log that asks for a restart of the PC, with a blank before it; empty when there is none, or no log."""
    try:
        with open(job["log"], "rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 65536))
            end = log.read().decode("utf-8", errors="replace").splitlines()[-LAST_LINES:]
    except (KeyError, OSError):
        return ""
    asked = _RESTART.search("\n".join(end))
    return " " + asked.group() if asked else ""


def _tell_end(path: str, code: int) -> None:
    """Tell the user on his desktop how the job of the file `path` ended (`ENDS`), and that he has to restart the PC when its log ends with that (`_restart`), unless he stopped it."""
    job = _read(path)
    ends = ENDS.get((job.get("argv") or [None])[0])
    if not ends or code in HE_STOPPED_IT or _paused(path, job):
        return
    folder = os.path.dirname(os.path.dirname(path))
    said = ends.get(code, ends[None])
    text = said(folder, code) if callable(said) else said % {"dossier": os.path.basename(folder), "code": code}
    if text:
        restart = _restart(job)
        notice.tell("overgear", text if restart.strip() in text else text + restart)


def tracked(main, argv: list | None = None) -> int:
    """Run `main(argv)`; when this process is a job (ENV_JOB), record its end in the job file and let SIGTERM unwind it.

    Returns the exit code; SystemExit and KeyboardInterrupt are raised again after their code is recorded; any other exception
    is printed as Python would, is code 1 and is a clue of its own (`clues.job_error`). The code is the command's own: the clues of the job (`clues.after_job`) are looked for once it is known, the user is told
    (`_tell_end`) once it is recorded, and what goes wrong there is one line in the log, a SIGTERM there unwinds what is left after the end is recorded."""
    path = os.environ.get(ENV_JOB)
    if not path:
        return main(argv)
    code = 1
    with sigterm_unwinds():
        try:
            try:
                code = main(argv)
            except SystemExit as stop:
                code = _exit_code(stop.code)
                raise
            except KeyboardInterrupt:
                code = INTERRUPT_CODE
                raise
            except Exception as error:
                traceback.print_exc()
                code = 1
                try:
                    from overgear import clues  # here, as below

                    clues.job_error(path, error)
                except Exception as wrong:
                    print("overgear: the clue of the job's error was not written: %s" % _in_a_line(wrong), file=sys.stderr)
            return code
        finally:
            try:
                from overgear import clues  # here: clues reads what the modules that start jobs wrote, and they import this one

                clues.after_job(path, code)
            except Exception as error:
                print("overgear: the check of the job's clues failed: %s" % _in_a_line(error), file=sys.stderr)
            finally:
                try:
                    _update(path, {"state": "done" if code == 0 else "failed", "exit_code": code, "finished": _now(), "status": None})
                except (OSError, JobError) as error:
                    print("overgear: cannot record the end of the job in %s: %s" % (path, error), file=sys.stderr)
                try:
                    _tell_end(path, code)
                except Exception as error:
                    print("overgear: the end of the job could not be told: %s" % _in_a_line(error), file=sys.stderr)


# ------------------------------------------------------------------ commands

ERRORS = (JobError, CampaignError)


def announce(campaign: Campaign, job_id: str, command: str = "wait") -> None:
    """Print what `submit` started and the command that waits for it: the three lines that every command that starts a job (`run`,
    `baseline`, `confirm`) ends with, the last one the `next:` line of the command. `command` is as for `wait`."""
    job = _read(_job_path(campaign, job_id), job_id)
    print("job %s started (pid %d): overgear %s" % (job_id, job["pid"], " ".join(job["argv"])))
    print("log: %s" % job["log"])
    print("next: scripts/overgear %s %s %s" % (command, campaign.state["slug"], job_id))


def _cmd_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    command = list(args.command)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise JobError("no command: write `scripts/overgear run %s -- <command...>`" % args.slug)
    if command[0] not in cli.COMMANDS:
        known = sorted(name for name in cli.COMMANDS if not name.startswith("selftest-"))
        raise JobError("unknown command %r: a job runs an overgear command (%s)" % (command[0], ", ".join(known)))
    announce(campaign, submit(campaign, command))
    return 0


def _cmd_wait(args) -> int:
    return wait(Campaign.open(paths.campaign_root(), args.slug), args.job, args.max_minutes)


def _cmd_selftest_sleep(args) -> int:
    print("selftest-sleep: sleeping %g s" % args.seconds)  # no flush: the job's `python3 -u` is what puts it in the log at once
    time.sleep(args.seconds)
    print("selftest-sleep: slept")
    return args.exit_code


def register(subparsers) -> None:
    run = cli.add_command(subparsers, "run", "start any overgear command as a detached job and print its job id",
                          cli.guarded(_cmd_run, ERRORS))
    run.add_argument("slug")
    run.add_argument("command", nargs=argparse.REMAINDER, help="after --: the overgear command and its arguments")

    wait_ = cli.add_command(subparsers, "wait", "print the log of a job as it arrives and return its exit code (124: still running)",
                            cli.guarded(_cmd_wait, ERRORS))
    wait_.add_argument("slug")
    wait_.add_argument("job")
    wait_.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES,
                       help="give up after this long and return 124, the job keeps running (default %(default)g)")

    # for the tests of the jobs only: no help= keeps it out of the list of commands
    sleep = subparsers.add_parser("selftest-sleep", description="sleep, then exit with the given code (tests of the jobs)")
    sleep.set_defaults(run=_cmd_selftest_sleep)
    sleep.add_argument("seconds", type=float)
    sleep.add_argument("--exit-code", type=int, default=0)
    cli.COMMANDS["selftest-sleep"] = _cmd_selftest_sleep
