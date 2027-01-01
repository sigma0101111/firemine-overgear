"""`mend`: an engine that does not start after an update of the system, or that is not there, is made again (plan 9f, task 4).

An update replaces Python and the libraries under the engines, and the launcher says which part of which engine is lost (`firemine.system`, `App.broken_engines`). Each part of each engine is made by
one of the scripts that built it: the Python environment by `--python` of the script that owns it (`ENVIRONMENTS`), the program by `--again` (`PROGRAMS`). The script makes the part in the folder that
is not in use and leads the name to it at the end (`scripts/build-place.sh`), so a repair that fails, or is stopped, replaces nothing. ComfyUI and stable-diffusion.cpp have one folder, which their scripts work in: it is
copied first (`_in_place`), and put back when the script does not end well.

`mend [<engine>]` answers at once: it looks, submits the job `mend --here` in the dossier `<lab>/mend` and says what will happen. The job, or `mend --here` at a terminal or as a step of an upgrade,
does the work: it waits for the launcher (an engine that is up and has a part in common with this one, a calibration, a picture that is made), for the lab (a batch, the adoption of a bump), then for the GPU lock, because
a build loads every core and nothing may be replaced beside a measurement; it runs the script; and it asks the launcher's look again, which is what decides. No launcher and no engine is stopped or started, and no
reservation is made: the other models answer meanwhile.

`<lab>/mend/MEND.json` is what a page shows: one record, of the engine that is being mended or was mended last (of several, one that could not be), written whole at each change. `read` gives it as it
is now, for its process may be gone. The sentences are the user's: they are Italian, and the last line that the command prints is one of them.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import NamedTuple

from firemine import cli as firemine_cli, config as firemine_config, limits, opencode, system
from firemine.jsonstore import StoreError
from overgear import arms, batch, campaign, cli, enginetable, fsio, gate, jobs, launcher, paths, powerlog, series

# What is run for a lost part: a script of `scripts/` and its words. A language engine has them from its family (`enginetable`), so one that is added there is mended too.
_MADE = {name: enginetable.FAMILIES[engine.family] for name, engine in enginetable.ENGINES.items()}
# The parts `libraries` (of the program) and `build` (the engine is not there). These are all the engines of the launcher.
PROGRAMS = {**{name: [family.script, *(["--backend", enginetable.ENGINES[name].backend] if enginetable.ENGINES[name].backend else []), "--again"] for name, family in _MADE.items()},
            "comfyui": ["build-comfyui.sh"], "sdcpp": ["build-sdcpp.sh"]}
# The parts `python` and `packages`, of the environment that the engine's server runs in: two families can share one (`enginetable.Family.environment`).
ENVIRONMENTS = {**{name: [enginetable.FAMILIES[family.environment].script, "--python"] for name, family in _MADE.items() if family.environment}, "comfyui": ["build-comfyui.sh"]}
# What the copy of a folder is called while a script works in the folder itself, and while the copy is made.
KEPT, HALF_KEPT = ".before", ".before.new"

HOLDER = "the repair of "  # what the holder of the lab writes in its lock, before the engine (`overgear.pause` tells a repair from an installation by it)
MEND_FILE, RUN_LOCK = "MEND.json", "RUN.lock"
UNDER_WAY = ("waits", "mending")
# How long a repair asks for the lab and for the launcher, and how often it asks for them and for a clock limit that is missing, in seconds.
LAB_WAIT_S = 12 * 3600
POLL_S = 60.0
# How much of the end of a script's output is read for the cause of a failure, in bytes.
LOG_END = 16 << 10
# What says that the network is not there, or broke off in the middle of a download, in English (`_Repair._run` asks for it): the system's words, then git's, pip's and uv's.
NO_NETWORK = ("Temporary failure in name resolution", "Connection refused", "Network is unreachable",
              "Could not resolve host", "Could not connect to server", "RPC failed; curl",
              "NameResolutionError", "NewConnectionError", "ConnectTimeoutError", "incomplete-download",
              "client error (Connect)", "operation timed out", "network timeout", "error reading a body from connection")
NO_ROOM = "No space left on device"
# What the build scripts say of a package of the system that they need.
LACKS = re.compile(r"^error: .*\(sudo pacman -S ([\w.+@-]+)\)$", re.MULTILINE)

SOON = "Tra poco sistemo il motore %s."
# What the user reads while a repair waits, by what it waits for (`on` of the record): the work of overgear, a model that is up on an engine that has a part in common with this one, other work of the card.
WAITS = {"overgear": "Il motore %s aspetta: overgear sta misurando, e lo sistema appena ha finito.",
         "model": "Il motore %s aspetta: il modello acceso ne usa una parte, e lo sistemo appena lo fermi.",
         "card": "Il motore %s aspetta: la scheda video sta lavorando, e lo sistemo appena ha finito."}
MENDING = "Sto sistemando il motore %s: ci vogliono alcuni minuti, e intanto il resto funziona. Il modello torna da solo quando è pronto."
MENDED = "Il motore %s è di nuovo a posto."
NOTHING = "Nessun motore da sistemare."
STOPPED = "La riparazione è ferma: premi Continua."
CUT = "la riparazione si è fermata prima della fine"
WENT_OFF = "il PC si è spento mentre lavorava: premi Sistema adesso per riprovare"
# Why a repair failed that waited for the same thing until `LAB_WAIT_S` was over.
TWELVE_HOURS = {"overgear": "overgear ha usato la scheda video per dodici ore: premi Ferma, poi di nuovo Sistema adesso",
                "model": "il modello acceso lo ha usato per dodici ore: fermalo, poi premi di nuovo Sistema adesso",
                "card": "la scheda video ha lavorato per dodici ore: quando ha finito premi di nuovo Sistema adesso"}


class MendError(ValueError):
    pass


class Running(MendError):
    """Another repair waits or runs. The sentence is the user's as it is (`italian`)."""

    def __init__(self, record: dict | None):
        super().__init__("una riparazione è già in corso" + (": " + record["says"] if record and record["state"] in UNDER_WAY else ""))
        self.italian = str(self)


class _LabBusy(Exception):
    """Another process holds the lab; the words are the ones that it wrote."""


ERRORS = (MendError, campaign.CampaignError, jobs.JobError, firemine_config.ConfigError, StoreError)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def mend_dir() -> str:
    """The dossier of the repairs: the record, the output of the scripts and the jobs."""
    return os.path.join(paths.lab_root(), "mend")


# ------------------------------------------------------------------ what is broken

def _absent(engine: str, models: list) -> dict:
    whose = system.whose(engine, models)
    return {"engine": engine, "whose": whose, "part": "build", "names": [], "text": "Il motore %s non è installato." % whose}


def broken(config: dict) -> list[dict]:
    """The engines that do not start and that a registered model starts on, as the launcher's `App.broken_engines` gives them, then those that are not built at all, with the part `build`."""
    app = firemine_cli.local_app(config)
    lost, built = app.broken_engines(), app.builds()
    named = {each["engine"] for each in lost}
    return lost + [_absent(engine, models) for engine, models in app.engines_of_models().items() if engine not in named and not built[engine]]


def _lost(config: dict, engine: str) -> dict | None:
    """What keeps this engine from starting now, as `broken` says it, also when no model starts on it; None when nothing does."""
    app = firemine_cli.local_app(config)
    problem, models = app.engine_problems().get(engine), app.engines_of_models().get(engine, [])
    if problem:
        whose = system.whose(engine, models)
        return {"engine": engine, "whose": whose, "part": problem["part"], "names": problem["names"], "text": system.sentence(whose, problem)}
    return None if app.builds().get(engine) else _absent(engine, models)


def _to_mend(config: dict, engine: str | None) -> list[dict]:
    if engine is None:
        return broken(config)
    lost = _lost(config, engine)
    return [lost] if lost else []


def _check_name(engine: str | None) -> None:
    if engine is not None and engine not in PROGRAMS:
        raise MendError("no engine is named %r; the engines are %s" % (engine, ", ".join(PROGRAMS)))


# ------------------------------------------------------------------ the record

def _read() -> dict | None:
    try:
        with open(os.path.join(mend_dir(), MEND_FILE), encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return None


def _write(record: dict) -> None:
    fsio.write_json(os.path.join(mend_dir(), MEND_FILE), record)


def _record(lost: dict, process: dict) -> dict:
    """The record of a repair that begins, by this process or by the job of this job file."""
    return {**{key: lost[key] for key in ("engine", "whose", "part", "names")}, "state": "waits", "on": None, "says": SOON % lost["whose"], "why": None, "log": None, "job": process["id"],
            **{key: process[key] for key in ("pid", "pid_start", "boot_id")}, "started": _now(), "finished": None}


def _own_job() -> str | None:
    """The id of this process's job when that is a repair's (`<lab>/mend/jobs/<id>.json`). An upgrade that mends an engine as one of its steps is a job of another folder."""
    folder, name = os.path.split(os.environ.get(campaign.ENV_JOB) or "")
    return os.path.splitext(name)[0] if folder == os.path.join(mend_dir(), "jobs") else None


def _this_process() -> dict:
    return {"id": _own_job(), "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), "boot_id": powerlog.boot_id()}


def _lives(record: dict) -> bool:
    return record["boot_id"] == powerlog.boot_id() and gate.alive(record["pid"]) and gate.start_ticks(record["pid"]) == record["pid_start"]


def _failure(whose: str, why: str, *more: str) -> str:
    return " ".join(["Non sono riuscito a sistemare il motore %s: %s." % (whose, why), *more, "Il sistema di prima è nel menu di avvio, sotto «Snapshots»."])


def read() -> dict | None:
    """The record of the last repair as it is now, None when there is none. One that says `waits` or `mending` lives as long as its process, wherever its job is: when that is gone the repair is
    `failed`; after another start of the PC it is so only when it was `mending`, for nothing had begun while it waited, and the engine still has its button (None). Nothing is written."""
    record = _read()
    if record is None or record["state"] not in UNDER_WAY or _lives(record):
        return record
    record = _read()  # its end may have been written since
    if record["state"] not in UNDER_WAY:
        return record
    here = record["boot_id"] == powerlog.boot_id()
    if not here and record["state"] == "waits":
        return None
    why = CUT if here else WENT_OFF
    return {**record, "state": "failed", "on": None, "why": why, "says": _failure(record["whose"], why)}


@contextlib.contextmanager
def _one_repair(wait: bool) -> Iterator[None]:
    """Hold `<lab>/mend/RUN.lock` for the body of the `with`. The command holds it until its job's record is written, and the job, which waits for it (`wait`), to its end. Any other is refused while
    it is held, and in the moment between the two, when the record names a process that lives (`Running`)."""
    os.makedirs(mend_dir(), exist_ok=True)
    with open(os.path.join(mend_dir(), RUN_LOCK), "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Running(read()) from None
        record = None if wait else read()
        if record and record["state"] in UNDER_WAY:
            raise Running(record)
        yield


# ------------------------------------------------------------------ one repair

def _words(engine: str, part: str) -> list[str]:
    """The script that makes this part of the engine again, with its options."""
    return (ENVIRONMENTS if part in ("python", "packages") else PROGRAMS)[engine]


def _scripts_of(engine: str) -> set[str]:
    """The files of the scripts that make the parts of this engine."""
    return {words[engine][0] for words in (PROGRAMS, ENVIRONMENTS) if engine in words}


def _in_place(config: dict, engine: str) -> list[str]:
    """The folders of the engine that its scripts work in although they are in use, where the scripts have them and not the links that may lead there; none for an engine with a second folder."""
    made = firemine_config.defaults()["comfyui"]
    folders = {"comfyui": [made["root"], os.path.dirname(os.path.dirname(made["python"]))],
               "sdcpp": [os.path.join(os.path.dirname(paths.campaign_root()), "stable-diffusion.cpp"), os.path.join(config["repo_root"], "build-sdcpp")]}
    return [os.path.realpath(folder) for folder in folders.get(engine, [])]


def _put_back(folders: list[str]) -> None:
    """Each folder as it was when its copy was made; one that has no whole copy stays. The copy takes its name in one step, so a put-back that is cut is made whole by the next one."""
    for folder in folders:
        shutil.rmtree(folder + HALF_KEPT, ignore_errors=True)
        if os.path.isdir(folder + KEPT):
            if os.path.lexists(folder):
                shutil.rmtree(folder)
            os.rename(folder + KEPT, folder)


def _forget(folders: list[str]) -> None:
    """The script ended well: the copies go. Each is no copy any more before its first file goes, or half of it would be put back after a cut."""
    for folder in folders:
        if os.path.isdir(folder + KEPT):
            os.rename(folder + KEPT, folder + HALF_KEPT)
            shutil.rmtree(folder + HALF_KEPT)


def _why(log: str, begins: int) -> str:
    """Why the last script failed, as the user reads it after a colon, by the end of its output, which begins at this byte of the log."""
    with open(log, "rb") as stream:
        stream.seek(max(begins, os.path.getsize(log) - LOG_END))
        end = stream.read().decode("utf-8", errors="replace")
    lacks = LACKS.search(end)
    if lacks:
        return "manca %s del sistema (sudo pacman -S %s)" % (lacks[1], lacks[1])
    if NO_ROOM in end:
        return "il disco è pieno"
    if any(words in end for words in NO_NETWORK):
        return "non riesco a scaricare i pacchetti, controlla la connessione"
    return "la costruzione non è riuscita, i dettagli sono in %s" % log


def _works(config: dict) -> str | None:
    """The name of the first model that a chat can be opened with now, None when there is none. One whose adopted start is refused is none (`provider_entry` leaves out a broken engine, not one that is
    not there)."""
    with contextlib.suppress(StoreError):
        views = [view for view in firemine_cli.local_app(config).models() if not (view["start"] or {}).get("error")]
        return next((model["name"] for model in opencode.provider_entry(config, views)["models"].values()), None)
    return None


@contextlib.contextmanager
def _power_off_let_go(one: bool) -> Iterator[None]:
    """With `one`, the hold in the body has the word that lets a power-off go (`powerlog.ENV_FLAG`), and nothing after it has."""
    if one:
        os.environ[powerlog.ENV_FLAG] = "1"
    try:
        yield
    finally:
        if one:
            os.environ.pop(powerlog.ENV_FLAG)


class _Script(NamedTuple):
    """A build script that has run in this `mend`: its words, and the log that has its output from the byte `begins` on."""
    words: list
    log: str
    begins: int
    ended_well: bool


class _Repair:
    """The repair of one engine by this process: the record, which is written at each change, and the output of the scripts. `scripts` are those that have run in this `mend`, also for the engines
    before this one: two engines can have one in common, and none runs twice."""

    def __init__(self, config: dict, lost: dict, note: Callable[[str], object], scripts: list[_Script]):
        self.config, self.engine, self.note, self.scripts = config, lost["engine"], note, scripts
        self.record = _record(lost, _this_process())
        self.log = os.path.join(mend_dir(), "%s-%s.log" % (datetime.now().strftime("%Y-%m-%dT%H%M%S"), self.engine))

    def _becomes(self, state: str, says: str, on: str | None = None, **more) -> None:
        """Write the record when something of it is new, and say the sentence when that is: `waits` is asked again each minute."""
        before = dict(self.record)
        self.record.update(state=state, says=says, on=on, **more)
        if self.record != before:
            if state not in UNDER_WAY:
                self.record["finished"] = _now()
            _write(self.record)
        if says != before["says"]:
            self.note(says)

    def _failed(self, why: str, **more) -> bool:
        works = _works(self.config)
        # the script of its program, or any that makes its environment, ended well: something that was there is another now
        program, environment = PROGRAMS[self.engine], ENVIRONMENTS.get(self.engine, [None])[0]
        replaced = any(script.ended_well and (script.words == program or script.words[0] == environment) for script in self.scripts)
        self._becomes("failed", _failure(self.record["whose"], why, *([] if replaced else ["Niente è stato sostituito."]), *(["%s funziona." % works] if works else [])), why=why, **more)
        return False

    def _in_vain(self, script: _Script) -> bool:
        """The script of a part has run, and the part is lost all the same."""
        return self._failed(_why(script.log, script.begins), log=script.log)

    def _has_run(self, part: str) -> _Script | None:
        """The script of this part when it has run already, for this engine or for one before it."""
        return next((script for script in self.scripts if script.words == _words(self.engine, part)), None)

    def run(self) -> bool:
        """Mend the engine as soon as nothing measures and nobody uses it, and say how it ended; whether the engine starts now. Nothing is held while this asks again for the launcher, for the lab or for a clock limit,
        and nothing is waited for when the script of its part has run for an engine before it and left this one broken."""
        script = self._has_run(self.record["part"])
        if script:
            return self._in_vain(script)
        _write(self.record)
        self.note(self.record["says"])
        let_go, until = False, time.monotonic() + LAB_WAIT_S
        while True:
            try:
                on, status = self._launcher_uses(), "waiting for the launcher"  # before the locks, or they would be taken and let go each minute
                if not on:
                    with _power_off_let_go(let_go), batch.hold_lab(HOLDER + self.engine, _LabBusy), series.gpu_lock(self._heard, "mend " + self.engine):
                        on = self._launcher_uses()  # the wait for them may have been long
                        if not on:
                            return self._work()
            except _LabBusy as busy:
                on, status = "overgear", "waiting for the lab: %s" % batch.holder_words(str(busy))
            except powerlog.LimitsError as error:  # no flag passes it, and it is no failure: the user restarts the PC
                self._wait_for_the_limits(str(error))
                until = time.monotonic() + LAB_WAIT_S
                continue
            except powerlog.PowerOffError:
                if let_go or powerlog.repeated() or limits.missing() != []:
                    return self._failed(WENT_OFF)
                let_go = True
                continue
            if time.monotonic() >= until:
                return self._failed(TWELVE_HOURS[on])
            jobs.set_status(status)
            self._becomes("waits", WAITS[on] % self.record["whose"], on)
            time.sleep(POLL_S)

    def _launcher_uses(self) -> str | None:
        """What at the launcher this repair waits for: a `model` whose engine has a script in common with this one, the `card` that works there, or None. A model that is only up on another engine is not in the way: the
        build runs below it (`_run`), and the user can talk to it meanwhile."""
        up, works = launcher.at_work(launcher.launcher_url(self.config), self.config.get("api_key"))
        if works:
            return "card"
        return "model" if up in PROGRAMS and _scripts_of(up) & _scripts_of(self.engine) else None

    def _heard(self, text: str) -> None:
        """What the hold of the card says: that it waits is said to the user in their words, the rest as it is."""
        if text == gate.LOCK_WAIT_NOTE:
            self._becomes("waits", WAITS["overgear"] % self.record["whose"], "overgear")
        else:
            self.note(text)

    def _wait_for_the_limits(self, lacking: str | None) -> None:
        jobs.set_status("waiting for a clock limit against the power-offs")
        while lacking:
            self._becomes("waits", lacking, "limits")
            time.sleep(POLL_S)
            lacking = limits.sentence()

    def _work(self) -> bool:
        """Under both locks: the script of the part that is lost, then the launcher's look again. That names one part at a time, so an update that broke two is mended by two scripts; a part that is
        still lost after its script is a failure."""
        while lost := _lost(self.config, self.engine):
            script = self._has_run(lost["part"])
            if script:
                return self._in_vain(script)
            self._becomes("mending", MENDING % self.record["whose"], part=lost["part"], names=lost["names"], log=self.log)
            script = self._run(_words(self.engine, lost["part"]))
            if not script.ended_well:
                return self._in_vain(script)
        self._becomes("done", MENDED % self.record["whose"])
        return True

    def _run(self, words: list[str]) -> _Script:
        """Run the script. Its output goes to the log, in English whatever the user's language is: the cause of a failure is looked for in it (`_why`). The folders that it works in although they are in use are copied
        before, and put back unless it ends well, also when this process is told to stop meanwhile."""
        repository, folders = self.config["repo_root"], _in_place(self.config, self.engine)
        with open(self.log, "ab") as log:
            log.write(("$ %s\n" % " ".join(words)).encode())
            log.flush()
            begins, ended_well = log.tell(), False
            try:
                _put_back(folders)  # of a repair that was killed
                ended_well = all(self._keep(folder, log) for folder in folders) and self._call(["nice", "-n", "15", os.path.join(repository, "scripts", words[0]), *words[1:]], log, cwd=repository)
            finally:
                if not ended_well:
                    _put_back(folders)
            _forget(folders)
        self.scripts.append(_Script(words, self.log, begins, ended_well))
        return self.scripts[-1]

    def _keep(self, folder: str, log) -> bool:
        """Copy the folder beside itself; whether the copy is whole, or there is nothing to copy. On btrfs the two share their blocks: it takes seconds and no room."""
        if not os.path.isdir(folder):
            return True
        if not self._call(["cp", "-a", "--reflink=auto", "--", folder, folder + HALF_KEPT], log):
            return False
        os.rename(folder + HALF_KEPT, folder + KEPT)
        return True

    @staticmethod
    def _call(argv: list[str], log, cwd: str | None = None) -> bool:
        """Whether the program ends with 0. It has a session of its own, so when this process is told to stop nothing of it stays behind."""
        try:
            program = subprocess.Popen(argv, cwd=cwd, env={**os.environ, "LC_ALL": "C.UTF-8"}, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            log.write(("cannot start: %s\n" % error).encode())
            return False
        try:
            return program.wait() == 0
        finally:
            arms.stop_group(program, arms.KILL_GRACE_S)


# ------------------------------------------------------------------ mend

def _nothing(config: dict, note: Callable[[str], object]) -> int:
    """Nothing is to be mended. A record that still says that its engine waits, is stopped or failed, while it starts now, is ended."""
    record = _read()
    if record and record["state"] != "done" and _lost(config, record["engine"]) is None:
        _write({**record, "state": "done", "on": None, "says": MENDED % record["whose"], "why": None, "finished": _now()})
    note(NOTHING)
    return 0


def _mend(config: dict, engine: str | None, note: Callable[[str], object]) -> int:
    tried, scripts, last, failed = set(), [], None, None
    while lost := next((each for each in _to_mend(config, engine) if each["engine"] not in tried), None):
        tried.add(lost["engine"])
        last = _Repair(config, lost, note, scripts)
        if not last.run():
            failed = last
    if last is None:
        return _nothing(config, note)
    if failed and failed is not last:
        _write(failed.record)  # the page shows one record: the one of what does not start
    return 1 if failed else 0


def _stop(note: Callable[[str], object]) -> None:
    """This process was told to stop: the repair that it was making, or was going to make, is `stopped`."""
    record, here = _read(), _this_process()
    if record and record["state"] in UNDER_WAY and all(record[key] == here[key] for key in ("pid", "pid_start", "boot_id")):
        _write({**record, "state": "stopped", "on": None, "says": STOPPED, "why": None, "finished": _now()})
        note(STOPPED)


def mend(engine: str | None = None, note: Callable[[str], object] = print) -> int:
    """Mend the engine of this name, or every engine of `broken`, one after the other, in this process. What is broken is looked at again before each one, so an environment that two engines share is
    made once, and a script that ran in vain for one is not run again for the other. 0 when all of them start now, 1 when one does not. MendError for a name that is no engine's, and while another
    repair waits or runs, unless this process is a repair's own job, which waits for the command that submitted it. SIGTERM and Ctrl-C end it with the record `stopped`."""
    campaign.refuse_under_executor("mend")
    _check_name(engine)
    config = firemine_config.load()
    with jobs.sigterm_unwinds():
        try:
            with _one_repair(wait=_own_job() is not None):
                return _mend(config, engine, note)
        except (SystemExit, KeyboardInterrupt):
            _stop(note)
            raise


# ------------------------------------------------------------------ the command

class _Dossier:
    """The dossier as `jobs.submit` wants a campaign: `dir`, `state["slug"]` and the two calls that it makes, for which a repair has nothing to record."""

    def __init__(self):
        self.dir = mend_dir()
        self.state = {"slug": "mend"}

    def add_job(self, job_id: str) -> None:
        pass

    def journal(self, kind: str, text: str) -> None:
        pass


def _cmd_mend(args) -> int:
    if args.here:
        return mend(args.engine)
    campaign.refuse_under_executor("mend")
    _check_name(args.engine)
    config = firemine_config.load()
    with _one_repair(wait=False):
        found = _to_mend(config, args.engine)
        if not found:
            return _nothing(config, print)
        job_id = jobs.submit(_Dossier(), ["mend", "--here", *(["--", args.engine] if args.engine else [])])
        with open(os.path.join(mend_dir(), "jobs", job_id + ".json"), encoding="utf-8") as stream:
            job = json.load(stream)
        record = _record(found[0], job)
        _write(record)
    print("log: %s" % job["log"])
    print(record["says"])
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = cli.add_command(subparsers, "mend", "make the lost part of an engine again beside the old one: the engine that is named, or every one that a registered model starts on",
                             cli.guarded(_cmd_mend, ERRORS))
    parser.add_argument("engine", nargs="?", help="the engine (llama-vulkan, strata-q4, ...); without it, every broken engine that a registered model starts on")
    parser.add_argument("--here", action="store_true", help="do the work in this process, instead of in a job")
