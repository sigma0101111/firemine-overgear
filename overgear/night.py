"""`overgear night`: overgear works alone through what waits, and writes the page of the morning.

`night` makes `<lab>/nights/n<N>/` and starts its job, `night-run`. The job (`Runner`) asks `nightwork.waiting` for the first thing that waits, does it, writes the record (`NIGHT.json`) and the page (`NIGHT.md`,
`overgear.nightpage`), and asks again, because a loop leaves an arm to adopt and a repair moves the repository. What it starts are the commands that a person would type, each a child with a process group of its own
(`upgrade.Hands`), and the jobs that those leave. It ends when nothing waits, when no step fits into the minutes that are left, when something is in the way (`in_the_way`), and after a repair that landed: its process holds
the modules of before. A night with nothing left to do writes what the campaigns taught into the recipes and commits them (`cookbook.keep`), then looks for the engines of others (`strangers.refresh`).

`night --due` is the line of the daily service: it makes a night when one is `due`, goes on with one that was cut, and says nothing otherwise. `night --undo <night> <step>` takes back what a step did to the repository.

`stop` ends the night that runs, for `overgear pause` and for an upgrade that begins. It says why in `STOP.json` and sends a SIGTERM: the night stops its child by its kind (a batch is paused, that of a carry too, an adoption and a landing are
waited for, any other is told to end) and keeps its record, so that nothing that was measured is lost. A SIGTERM with no such file is the PC that goes off: the night stays `running`, and `--due` goes on with it.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta

from firemine import config as firemine_config
from firemine import limits, notice
from firemine.registry import Registry
from firemine.supervisor import CARD_STUCK
from overgear import archs, batch, brain, bumpadopt, bumpfile, cli, cluefix, clues, code, codejudge, cookbook, fsio, gate, improve, jobs, launcher, nightpage, nightwork, numerics, paths, pause, powerlog, review, series, settle, stats, strangers, trees, upgrade, upgradearch
from overgear.campaign import ADOPTED_FILE, Campaign, refuse_under_executor
from overgear.common import say as _say
from overgear.nightwork import BROKEN, NOT_FASTER, NOT_PASSED, Night, NightError, waiting  # noqa: F401  (`waiting` is asked for here)

DEFAULT_MINUTES = 240
STOP_FILE, HELD_FILE = "STOP.json", "HELD.json"
MIN_STEP = 30  # minutes: no step begins with less
FOR_REPAIRS = 60  # minutes that the rows of `SPARING` leave while a clue has a next step
SPARING = ("loop", "jobs", "again")
IN_THE_WINDOW = ("carry", "batch", "jobs", "again", "repair")  # what waits for the hours that he gave to overgear
BETWEEN_H = 20  # hours from the beginning of a night to that of the next
HOURS = tuple(datetime.strptime(text, "%H:%M").time() for text in ("01:00", "05:00"))  # those of a night when he gave none
DAILY = datetime.strptime("02:00", "%H:%M").time()  # when `overgear-continue.timer` runs
TIMER = "overgear-night-due"
RESULTS = (series.NOT_EVALUATED_CODE, numerics.NOT_PASSED_CODE)  # exit codes that are results: a cell that was not evaluated, not passed
INSTALL = "c'è un modello da installare"
NOTHING, NO_UNDO = "Niente da provare adesso.", "Non c'è niente da togliere."
WORKING = "overgear sta già lavorando: premi Ferma, oppure aspetta che finisca."
TWICE = "Il PC si è spento due volte in 24 ore: non lavoro più da solo finché non premi «Cerca più velocità adesso»."
UNKNOWN = "Il PC si è spento da solo, e non so se i limiti contro gli spegnimenti sono attivi: non lavoro più da solo finché non premi «Cerca più velocità adesso»."

_LOG = re.compile(r"^log: (.+/jobs/j[0-9]+)\.log$", re.MULTILINE)  # `jobs.announce`
_MADE = re.compile(r"^batch (b[0-9]+) made: ", re.MULTILINE)  # `batch new`
_BUMP = re.compile(r"^bump (p[0-9]+) made: ", re.MULTILINE)  # `bump new`
TAKEN_OUT = "Sono tornato al motore di prima: vale dal prossimo avvio del modello."

ERRORS = tuple(dict.fromkeys((NightError, *pause.ERRORS, *clues.ERRORS, *improve.ERRORS, *brain.ERRORS, *bumpfile.ERRORS, firemine_config.ConfigError)))


# ------------------------------------------------------------------ the hands

class Hands(upgrade.Hands):
    """What a night does on the machine; the tests give it other hands."""

    def install(self, asked: dict) -> str:
        """Make the upgrade that is asked and start its job, which ends this night; its name."""
        made = upgrade.make(asked)
        jobs.submit(made, ["upgrade-run", made.state["slug"]])
        return made.state["slug"]

    def look_around(self, models: list[str]) -> list[str]:
        """Look on the network, once a week, for the engines that others run the models on; a line for each look."""
        return strangers.refresh(models)

    def learn(self) -> list[str]:
        """Write what the campaigns measured into the recipes and commit those files (`cookbook.keep`), so that no recipe is left changed for the next adoption to refuse; a line for what was written, and one for each entry that has less
        than before (`cookbook.losses`)."""
        new = cookbook.news(cookbook.every_lesson(trees.REPO_ROOT, lambda text: None), trees.REPO_ROOT)
        if not new:
            return []
        gone = cookbook.losses(new, trees.REPO_ROOT)
        return ["%s in %d recipes, commit %s" % (", ".join(dict.fromkeys(entry["campaign"] for _, entry in new)), len({cookbook.stem_of(key) for key, _ in new}), cookbook.keep(new, trees.REPO_ROOT)), *gone]

    def free(self, config: dict, reason: str) -> bool:
        """Hold the card once and let it go, as every measurement does: the picture, the clip or the calibration that is at work on it ends first, then the engine of his chat is stopped. False when the launcher does not answer."""
        with gate.gpu_lock(paths.gpu_lock_path(), self.note), \
                launcher.reservation(launcher.launcher_url(config), "overgear", reason, note=self.note, api_key=config.get("api_key"), on_busy=self.note) as hold:
            return hold is not None

    def timer(self, opens: datetime) -> None:
        """Have systemd run `night --due` once at `opens`. It refuses a second timer of that name, and one is enough."""
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["systemd-run", "--user", "--unit", TIMER, "-p", "KillMode=process", "--on-calendar", opens.strftime("%Y-%m-%d %H:%M:%S"), os.path.join(trees.REPO_ROOT, "scripts", "overgear"), "night", "--due"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=jobs.STOP_SCOPE_S, check=False)


# ------------------------------------------------------------------ what keeps a night out

def _installing() -> str | None:
    """The upgrade that is being made now, None when there is none; one that asks, waits or is paused is none."""
    for made in upgrade._every():
        with contextlib.suppress(upgrade.UpgradeError):
            if made.read()["state"] == "running":
                return made.state["slug"]
    return None


def in_the_way(config: dict) -> str | None:
    """Why no step may begin now, as the page says it; None when nothing is in the way."""
    if _installing():
        return INSTALL
    status = launcher._status(launcher.launcher_url(config), config.get("api_key"))
    if status is None:
        return "firemine non risponde"
    if upgrade.missing_limits():
        return limits.sentence()
    return CARD_STUCK if (status.get("engine") or {}).get("state") == "stuck" else None


def _mending() -> bool:
    """Whether the repair of an engine works, or waits for its turn: its record says so, and the process that it names lives. One that waits for the user to stop a model may do so until the morning, and holds nothing."""
    try:
        record = jobs._read(os.path.join(paths.lab_root(), "mend", "MEND.json"))
        return record["state"] in ("waits", "mending") and record["on"] != "model" and record["boot_id"] == powerlog.boot_id() and jobs._running(record)
    except (jobs.JobError, KeyError):
        return False


def _others() -> list[dict]:
    """The jobs that run beside which no night starts. The repair of an engine and the check of a brain are none: the daily service may have started them a moment ago, and the night waits for them."""
    return [job for job in pause._running() if job["argv"][0] != "brain-run" and job["dossier"] != os.path.join("lab", "mend")]


def refuse(config: dict) -> None:
    """NightError when no night may start now, with the sentence that he reads."""
    installing = _installing()
    if installing:
        raise NightError("upgrade %s is being made; a night starts when nothing else runs" % installing, "Sto già installando un modello: prima finisco quello.")
    stopped = jobs.paused()
    if stopped["at"] and not stopped.get("resumed"):
        raise NightError("overgear is paused; scripts/overgear resume goes on", "overgear è fermo: premi prima Continua.")
    for job in _others():
        raise NightError("%s is running: a night starts when nothing else does" % job["dossier"], WORKING)
    if upgrade.missing_limits():
        raise NightError("a clock limit against the power-offs is not in force; restart the PC with the normal entry of the boot menu", limits.sentence())


def _after_power_offs() -> tuple[str | None, bool]:
    """(why overgear does not work by itself after what the record of the power-offs says, whether the night needs the word that lets one start go). One power-off is let go by the program while the limits are in force, as
    for an upgrade (`overgear.again`); his press is his word for any."""
    if not powerlog.standing()["pending"]:
        return None, False
    if os.environ.get(powerlog.ENV_FLAG):
        return None, True
    if powerlog.repeated():
        return TWICE, False
    return (UNKNOWN, False) if upgrade.missing_limits() is None else (None, True)


def _in_his_hours(config: dict, now: datetime) -> bool:
    return batch.in_window(batch.window(config) or HOURS, now.time())


def due(config: dict, now: datetime) -> bool:
    """Whether the daily service makes a night at `now`: in his hours, or from one to five when he gave none, when none began in the last `BETWEEN_H` hours and nothing keeps it out."""
    nights = nightwork.every()
    if not _in_his_hours(config, now) or nights and now.astimezone() - datetime.fromisoformat(nights[-1][1]["started"]) < timedelta(hours=BETWEEN_H):
        return False
    try:
        refuse(config)
    except NightError:
        return False
    return _after_power_offs()[0] is None


def _can_be_done(config: dict, items: list[dict], now: datetime) -> list[dict]:
    """Those of `items` that a night may do now: not what is left alone after two nights, and outside his hours nothing that would wait for them."""
    out, span = nightwork.left_out(nightwork.every()), batch.window(config)
    shut = span is not None and not batch.in_window(span, now.time())
    return [item for item in items if item["key"] not in out and not (shut and item["kind"] in IN_THE_WINDOW)]


# ------------------------------------------------------------------ the runner

class Runner:
    """One run of a night, in the process of its job. `hands` acts, `clock` is what the minutes are counted on."""

    def __init__(self, night: Night, config: dict, hands: Hands, clock: Callable[[], float] = time.monotonic, note: Callable[[str], None] = print):
        self.night, self.config, self.hands, self.clock, self.note = night, config, hands, clock, note
        self.doc: dict = {}
        self.step: dict | None = None  # the one that is made now
        self.asked = self.whole = False  # whether it was told to stop, and whether what it does now is finished first
        self.since = clock()

    def run(self) -> dict:
        """Work until nothing is left that fits, and return the record. A night that has ended is left as it is; one that was cut or paused goes on with the minutes that it had left."""
        for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
            del os.environ[name]
        with self.night.only_one(), self._signals():
            self.doc = self.night.read()
            if self.doc["state"] not in ("running", "paused"):
                return self.doc
            self.since = self.clock()
            try:
                self._take_up()
                self._end(*self._work())
            except SystemExit:
                if not self.asked:
                    raise
                self.whole = True
                self._cut()
                raise
            except Exception:
                self._close("stopped", "un errore del programma")
                raise
            return self.doc

    # ---- its stop

    @contextlib.contextmanager
    def _signals(self) -> Iterator[None]:
        """A SIGTERM ends the work here, but what is `whole`, which is finished first. Python lets a signal cut the main thread alone."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = signal.signal(signal.SIGTERM, self._told)
        try:
            yield
        finally:
            signal.signal(signal.SIGTERM, previous)

    def _told(self, signum, frame) -> None:
        self.asked = True
        self._look()

    def _look(self) -> None:
        if self.asked and not self.whole:
            raise SystemExit(jobs.TERM_CODE)

    @contextlib.contextmanager
    def _uncut(self) -> Iterator[None]:
        before, self.whole = self.whole, True
        try:
            yield
        finally:
            self.whole = before
        self._look()

    def _cut(self) -> None:
        """Bring what works for the night to its end, and write how the night stands."""
        self._stop_child()
        if self.step and self.step["ended"] is None:
            self.step.update(state="stopped" if self.step["state"] == "running" else self.step["state"], ended=nightwork._now())
        asked = _stop_of(self.night)
        if self.doc["state"] != "running":  # it had ended by itself
            return
        if asked is None:  # the PC goes off: `--due` goes on with it
            self._write()
        else:
            self._close("stopped" if asked["why"] else "paused", asked["why"])

    def _stop_child(self) -> None:
        child = self.doc["child"]
        if child:
            self.night.journal("stop", "%s: %s" % (shlex.join(child["argv"]), _ended(child)))
            self.doc["child"] = None

    def _take_up(self) -> None:
        """What a run does first: a child that a night left when it was killed is ended, and the step that was cut may be made again."""
        with self._uncut():
            if os.path.exists(os.path.join(self.night.dir, STOP_FILE)):  # it was told to stop before it could hear it
                self.asked = True
            self._stop_child()
            for step in self.doc["steps"]:
                if step["state"] == "running":
                    step.update(state="stopped", ended=nightwork._now())
            self.doc.update(state="running", why=None, ended=None)
            self._write()

    # ---- the record

    def _write(self) -> None:
        now = self.clock()
        self.doc["spent_s"], self.since = round(self.doc["spent_s"] + now - self.since, 1), now
        self.night.write(self.doc)
        fsio.write_text(os.path.join(self.night.dir, nightwork.PAGE_FILE), nightpage.page(self.doc))

    def _left(self) -> int:
        """The whole minutes that are left."""
        return int(self.doc["minutes"] - (self.doc["spent_s"] + self.clock() - self.since) / 60)

    def _people(self) -> None:
        """What waits for a person now. The page is no less for a list that cannot be made."""
        try:
            self.doc["people"] = nightwork.for_a_person(self.config)
        except Exception:
            self.night.journal("people", traceback.format_exc())

    def _close(self, state: str, why: str | None) -> None:
        self.doc.update(state=state, why=why, child=None, ended=nightwork._now())
        self._write()

    def _end(self, state: str, why: str | None) -> None:
        """The end that the night came to by itself, told once on his desktop."""
        with self._uncut():
            before = next((doc["people"] for _, doc in reversed(nightwork.every()) if doc["id"] != self.doc["id"]), [])
            self._people()
            if self.doc["steps"]:
                self.doc["says"] = nightpage.notice(self.doc, before)
            self._close(state, why)
            if self.doc["says"]:
                notice.tell("overgear", self.doc["says"])
        self.note(self.doc["says"] or NOTHING)

    # ---- the work

    def _work(self) -> tuple[str, str | None]:
        """Do what waits, the first thing first; how the night ends, and why when it was stopped."""
        while True:
            if not self._wait_for_the_others():
                return "stopped", "un altro lavoro di overgear non è finito in tempo"
            item = self._next()
            if item is None:
                self._look_back()
                self._look_around()
                return "done", None
            why = in_the_way(self.config)
            if why:
                return "stopped", why
            if self._do(item):
                return "done", None

    def _look_back(self) -> None:
        """What the campaigns taught goes into the recipes when nothing waits any more: no adoption of this night can meet a recipe that is changed and not committed. It is no step, because it measures nothing and changes no start; it is not cut,
        because it writes files and commits them."""
        with self._uncut():
            try:
                for line in self.hands.learn():
                    self.night.journal("cookbook", line)
            except Exception:
                self.night.journal("cookbook", traceback.format_exc())

    def _look_around(self) -> None:
        """What a night does when nothing waits any more; it is no step, because it measures and changes nothing, and what it finds is on the page for a person."""
        try:
            for line in self.hands.look_around(nightwork.chat_models(self.config)):
                self.night.journal("strangers", line)
        except Exception:
            self.night.journal("strangers", traceback.format_exc())

    def _wait_for_the_others(self) -> bool:
        """Wait, on the minutes of the night, for the repair of an engine and for the check of a brain; False when they took them all."""
        while _mending() or any(job["argv"][0] == "brain-run" for job in pause._running()):
            if self._left() < MIN_STEP:
                return False
            jobs.set_status("waits for the repair of an engine or the check of a brain")
            time.sleep(upgrade.POLL_S)
        return True

    def _next(self) -> dict | None:
        """The first thing that waits, was not done tonight and fits into the minutes that are left, with its own (`minutes`)."""
        done = {step["key"] for step in self.doc["steps"] if step["state"] in ("done", "failed")} | {"batch:" + step["batch"] for step in self.doc["steps"] if step["batch"] and step["state"] != "stopped"}
        items = [item for item in _can_be_done(self.config, waiting(self.config), batch._wall()) if item["key"] not in done]
        repairs = any(item["kind"] == "repair" for item in items)
        for item in items:
            left, span = self._left(), batch.window(self.config)
            if span and item["kind"] in IN_THE_WINDOW:
                left = min(left, int(batch._window_left(span, batch._wall()) // 60))  # a batch would sleep until the next one opens
            left -= FOR_REPAIRS if repairs and item["kind"] in SPARING else 0
            if left >= MIN_STEP or item["kind"] == "check" or item.get("stage") in (nightwork.READ, nightwork.LAND):
                return {**item, "minutes": left}
        return None

    def _do(self, item: dict) -> bool:
        """Make one step; whether it ends the night. What goes wrong in it is the step's, and the night goes on."""
        head = trees._git(trees.REPO_ROOT, "rev-parse", "HEAD")
        self.step = {"kind": item["kind"], "what": item["what"], "key": item["key"], "argv": None, "job": None, "batch": None, "bump": None, "state": "running", "says": item["says"], "result": None, "reason": None, "faster": [],
                     "began": nightwork._now(), "ended": None, "undo": None, "undone": None}
        with self._uncut():
            self.doc["steps"].append(self.step)
            self._write()
            self.night.journal("step", "%s: %s" % (item["key"], item["what"]))
        jobs.set_status(item["key"])
        try:
            getattr(self, "_" + item["kind"])(item)
        except Exception:
            self.night.journal("failed", traceback.format_exc())
            self._fails()
        with self._uncut():
            if self.step["state"] == "running":
                self.step["state"] = "done"
            self.step["ended"] = nightwork._now()
            self.night.journal(self.step["state"], "%s: %s" % (item["key"], self.step["result"] or self.step["reason"]))
            self._people()
            self._write()
        # a landing whose clue could not be closed has moved the source of overgear all the same
        return item.get("stage") == nightwork.LAND and trees._git(trees.REPO_ROOT, "rev-parse", "HEAD") != head

    def _fails(self, reason: str = BROKEN) -> None:
        self.step.update(state="failed", reason=reason)

    # ---- the commands

    def _child(self, argv: list, pgid: int, job: str | None = None) -> None:
        self.doc["child"] = {"argv": argv, "pgid": pgid, "start_ticks": gate.start_ticks(pgid), "job": job}
        self._write()

    def _command(self, argv: list) -> tuple[int, str]:
        """(exit code, what it printed) of a command: `scripts/overgear <argv>`, or a script of the repository when `argv` begins with one. A command that starts a job is not cut before the job is known; what is long is: a
        review and a build."""
        script = argv[0].startswith("scripts/")
        self._look()
        self.night.journal("command", shlex.join(argv))
        self.step["argv"] = list(argv)

        def started(pgid: int) -> None:
            self._child(list(argv), pgid)
            if script or argv[0] == "review":
                self.whole = False
                self._look()

        with self._uncut():
            code_, text = (self.hands.script if script else self.hands.command)(argv, started)
            self.whole = True
            self.doc["child"] = None
        return code_, text

    def _starts(self, argv: list) -> tuple[int, str]:
        """(exit code, what was printed) of a command and, when it started a job, of that job: the night waits for it."""
        with self._uncut():
            code_, text = self._command(argv)
            found = _LOG.findall(text)
            if code_ or not found:
                return code_, text
            path = found[-1] + ".json"
            job = jobs._read(path)
            self.step["job"] = path
            self._child(job["argv"], job["pgid"], path)
        dossier = types.SimpleNamespace(dir=os.path.dirname(os.path.dirname(path)), state={"slug": os.path.basename(os.path.dirname(os.path.dirname(path)))})
        code_ = self.hands.wait(dossier, job["id"])
        self.doc["child"] = None
        self.night.journal("job", "%s: exit code %d" % (path, code_))
        return code_, text

    # ---- one hand for each kind

    def _adopt(self, item: dict) -> None:
        """What the numbers of the start still need, one command after the other as the campaign names them, then the adoption."""
        made, ran = Campaign.open(paths.campaign_root(), item["what"]), []
        while (words := nightwork.adoption(made)) and words not in ran:
            ran.append(words)
            if words[:2] != ["scripts/overgear", "adopt"]:
                ended = self._starts(words[1:] if words[0] == "scripts/overgear" else words)[0]
                if ended not in (0, *RESULTS):
                    return self._fails()
                continue
            for _ in range(upgrade.ADOPT_TRIES):  # his chat starts its engine again with the first word that he writes
                if not self.hands.free(self.config, "night %s: adopt" % self.doc["id"]):
                    return self._fails()
                with self._uncut():  # a stop waits for it, and what came of it is written before the night ends
                    code_, text = self._command([*words[1:], "--not-loaded"])  # the night goes on with something else
                    if not code_:
                        self.step.update(state="done", result=nightpage.FASTER, faster=_figures(made, self.config))
                        return None
                if settle.BUSY not in text:
                    break
            return self._fails()
        if words:  # the same command again: it changed nothing
            return self._fails()
        stands = improve.standing(made, self.config)  # the numbers did not pass, or they did and the series against the start that he has gives no reason to change it
        self.step["result"] = NOT_FASTER if stands and stands["enough"] else NOT_PASSED
        return None

    def _check(self, item: dict) -> None:
        ended = self._starts(["brain", "check", item["what"]])[0]
        words = {0: "sa lavorare da solo", 5: "resta solo per la chat", 1: nightpage.NOT_ENDED}  # 1 judged nothing: the next night asks again
        if ended not in words:
            return self._fails()
        self.step["result"] = words[ended]
        return None

    def _official(self, item: dict) -> None:
        """An upgrade to the official engine is begun. It goes on without the night, which ends for it as for any installation."""
        with self._uncut():
            name = self.hands.install(upgradearch.asks(archs.Arch.open(item["what"]), item["entry"], self.config))
            self.night.journal("official", "upgrade %s is made for the job %s" % (name, item["what"]))
            self.step.update(state="done", result=nightpage.BEGUN)

    def _carry(self, item: dict) -> None:
        """The change becomes one patch more of its engine: `bump new --carry`, `bump run`, `bump adopt` and `bump commit`, from the step that is missing."""
        name = item["bump"]
        if name is None:
            ended, text = self._command(["bump", "new", item["family"], "--carry", item["what"]])
            made = _BUMP.search(text)
            if ended or not made:
                return self._fails()
            name = made.group(1)
        self.step["bump"] = name
        data = bumpfile.load(name)
        if data["state"] in bumpfile.REPLAY_STATES:
            if item["lift"]:
                batch.lift(nightwork.batch_of(data))
            before = _bump_states(data)
            ended = self._starts(["bump", "run", name, "--budget-minutes", str(item["minutes"])])[0]
            data = bumpfile.load(name)
            if ended == batch.STOPPED_CODE:
                held = nightwork.batch_of(data)
                found = batch.Batch.open(held).read() if held else {"state": None}
                if found["state"] == "paused" or held and batch.out_of_minutes(found) or _bump_states(data) != before:
                    self.step["result"] = nightpage.NOT_ENDED
                    return None
                return self._fails()
            if ended and data["state"] != "failed":
                return self._fails()
        if data["state"] == "failed":
            self.step["result"] = _not_carried(data)
            return None
        with self._uncut():  # as for an adoption; and an adoption with no commit would stop the install that a night is stopped for
            if data["state"] != "adopted" and self._command(["bump", "adopt", name])[0] or self._command(["bump", "commit", name])[0]:
                return self._fails()
            self.step.update(state="done", undo=["bump", name], result=nightpage.FASTER, faster=_carried_figures(data, self.config))
        return None

    def _loop(self, item: dict) -> None:
        made = Campaign.open(paths.campaign_root(), item["what"])
        directory = os.path.join(made.dir, improve.IMPROVE_DIR)
        runs, before = (improve.load(directory) or {"runs": []})["runs"], _kept(made, self.config)
        spent = math.ceil(runs[-1]["spent_s"] / 60) if runs and not runs[-1]["ended"] else 0  # the loop takes that run up and counts them against the new budget
        ended = self._starts(["improve", item["what"], "--budget-minutes", str(item["minutes"] + spent)])[0]
        if ended:
            return self._fails()
        runs = (improve.load(directory) or {"runs": []})["runs"]
        self.step["result"] = nightpage.FASTER if _kept(made, self.config) != before else nightpage.NO_DIFFERENCE if runs and runs[-1]["finished"] else nightpage.NOT_ENDED
        return None

    def _jobs(self, item: dict) -> None:
        if item.get("refused"):
            self.night.journal("refused", item["refused"])
            return self._fails()
        ended, text = self._command(["batch", "new", "--codes", ",".join(item["what"].split()), "--budget-minutes", str(item["minutes"])])
        made = _MADE.search(text)
        if ended or not made:
            return self._fails()
        return self._runs(made.group(1), item["minutes"])

    def _again(self, item: dict) -> None:
        with self._uncut():
            made = code.again(item["what"], item["brain"])
            entry = improve.speed_of(item["what"])  # the loop's plan names the first job alone
            speed = {**entry, "code": made["id"], "sid": "speed-" + made["id"], "old_variant": code.base_variant_id(made["tree"], made["flavour"])}
            for key in ("state", "why"):
                speed.pop(key, None)
            self.step["batch"] = batch.new([made["id"]], [speed], item["minutes"], brain=item["brain"])
        self._runs(self.step["batch"], item["minutes"])

    def _batch(self, item: dict) -> None:
        if item["lift"]:
            batch.lift(item["what"])
        self._runs(item["what"], item["minutes"])

    def _runs(self, batch_id: str, minutes: int) -> None:
        """Run the batch for these minutes, and say what came of it. One that stopped where it stood, for a check that does not end or a card that is not free, stops tomorrow with the same words: the step fails."""
        self.step["batch"] = batch_id
        found = batch.Batch.open(batch_id)
        before = _states(found.read())
        ended = self._starts(["batch", "run", batch_id, "--budget-minutes", str(minutes)])[0]
        data = found.read()
        if ended == batch.STOPPED_CODE and (batch.out_of_minutes(data) or _states(data) != before) or ended == batch.PAUSED_CODE:
            self.step["result"] = nightpage.NOT_ENDED
        elif ended not in (0, *RESULTS):
            self._fails()
        else:
            self.step["result"] = _outcome(data)

    def _repair(self, item: dict) -> None:
        getattr(self, "_repair_" + item["stage"])(item)

    def _repair_fix(self, item: dict, *more: str) -> None:
        if self._command(["clues", "fix", item["what"], *more, "--budget-minutes", str(item["minutes"])])[0]:
            return self._fails()
        entry = clues._open_entry(clues.register_path(), item["what"])[1]
        if cluefix.job_of(entry)["state"] in batch.FINISHED:  # a carried change that does not apply: a new job is the next step
            self.step.update(batch=entry["fix"]["batch"], result=NOT_PASSED)
            return None
        return self._runs(entry["fix"]["batch"], item["minutes"])

    def _repair_carry(self, item: dict) -> None:
        self._repair_fix(item, "--carry", item["job"])

    def _repair_redo(self, item: dict) -> None:
        self._repair_fix(item, "--again", review.words_of(cluefix.reading_of(code.load(item["job"]))["findings"]))

    def _repair_again(self, item: dict) -> None:
        with self._uncut():
            made = code.again(item["job"], item["brain"])
            self.step["batch"] = batch.new([made["id"]], [], item["minutes"], brain=item["brain"])
            path = clues.register_path()
            with clues._locked(path):
                register, entry = clues._find(path, item["what"])
                entry["fix"] = {"code": made["id"], "at": nightwork._now(), "batch": self.step["batch"]}
                clues._write(path, fsio.write_json, register)
        self._runs(self.step["batch"], item["minutes"])

    def _repair_review(self, item: dict) -> None:
        ended = self._command(["review", item["job"]])[0]
        if ended not in (0, *RESULTS):
            return self._fails()
        self.step["result"] = NOT_PASSED if ended else "pronta, manca solo di metterla al suo posto"
        return None

    def _repair_land(self, item: dict) -> None:
        change = cluefix._passed_change(item["job"])[2]
        what = jobs._read(os.path.join(code.job_dir(item["job"]), cluefix.REVIEW_DIR, cluefix.REVIEW_FILE))["what"].rstrip(".") + "."
        launcher_too = any((file["path"] or file["old"] or "").startswith("firemine/") for file in codejudge._diff_files(change))
        with self._uncut():  # as for an adoption: the way back is in the record of the step
            if self._command(["clues", "land", item["job"], "--by-review"])[0]:
                return self._fails()
            self.step.update(state="done", undo=["clues", item["what"]], result="fatta", says=what[:1].upper() + what[1:] + (" " + nightpage.RESTART if launcher_too else ""))
        return None


# ------------------------------------------------------------------ what came of a step

def _kept(made: Campaign, config: dict) -> list:
    """The series that kept each winner of the campaign's loop since its start."""
    found = improve.standing(made, config)
    return found["series"] if found else []


def _states(data: dict) -> tuple:
    """How far the jobs and the series of a batch are."""
    return [code.load(name)["state"] for name in data["codes"]], [(entry["state"], repr(entry["numerics"])) for entry in data["speed"]]


def _cells(campaign: str, sid: str) -> dict[str, dict]:
    """The cells of the series that were judged, by their workload; {} for one with no result."""
    try:
        compared = jobs._read(os.path.join(paths.campaign_root(), campaign, "series", sid, "RESULT.json"))["compare"]
    except (jobs.JobError, KeyError):
        return {}
    return {workload: cell for cells in compared for workload, cell in cells.items()}


def _outcome(data: dict) -> str:
    """What the page says of a batch: the verdict of its series, else why its jobs came to nothing."""
    words = {cell["word"].split(" (")[0] for entry in data["speed"] if entry["state"] == "done" for cell in _cells(entry["campaign"], entry["sid"]).values()}
    for word, says in ((stats.FASTER, nightpage.FASTER), (stats.SLOWER, nightpage.SLOWER), (stats.NO_DIFFERENCE, nightpage.NO_DIFFERENCE)):
        if word in words:
            return says
    made = [code.load(name) for name in data["codes"]]
    failed = next((job for job in made if job["state"] in batch.FINISHED and job["state"] != "passed"), None)
    if failed:
        return nightwork.reason_of(failed)
    return nightpage.NOT_ENDED if data["speed"] or any(job["state"] != "passed" for job in made) else "pronta, da rileggere"


def _bump_states(data: dict) -> tuple:
    """How far a bump is: its patches, the batch that it is at, and what that one has done."""
    held = nightwork.batch_of(data)
    return data["state"], [entry["status"] for entry in data["patches"]], held, _states(batch.Batch.open(held).read()) if held else None


def _final_cells(data: dict) -> list[tuple[str, dict]]:
    """Each model that the final batch of a bump measured, with the cells of its series."""
    return [(entry["spec"]["model_id"], _cells(entry["campaign"], entry["sid"])) for entry in batch.Batch.open(data["final"]["batch"]).read()["speed"]]


def _not_carried(data: dict) -> str:
    """What the page says of a change that did not get into the engine."""
    if data["final"] is None:  # the engine has it already, or it does not fit on it
        return nightpage.NO_DIFFERENCE if any(entry["status"] == "upstream" for entry in data["patches"]) else NOT_PASSED
    words = {cell["word"].split(" (")[0] for _, cells in _final_cells(data) for cell in cells.values()}
    if stats.SLOWER in words:
        return nightpage.SLOWER
    if stats.NO_DIFFERENCE in words and stats.FASTER not in words:
        return nightpage.NO_DIFFERENCE
    failed = next((job for job in map(code.load, data["final"]["jobs"].values()) if job["state"] in batch.FINISHED and job["state"] != "passed"), None)
    return nightwork.reason_of(failed) if failed else NOT_PASSED


def _carried_figures(data: dict, config: dict) -> list[dict]:
    """What a carry made faster, of each model that its final measured."""
    return [each for model, cells in _final_cells(data) for each in _faster(model, cells, config)]


def _figures(made: Campaign, config: dict) -> list[dict]:
    """What the adoption that the campaign has now made faster."""
    adopted = jobs._read(os.path.join(made.dir, *ADOPTED_FILE.split("/")))
    return _faster(adopted["arm"]["model_id"], _cells(made.state["slug"], adopted["launch"]["sid"]), config)


def _faster(model: str, cells: dict, config: dict) -> list[dict]:
    """The workloads that a series called faster, with the median of each side's arms."""
    name, found = (Registry(config["data_dir"]).get(model) or {}).get("name") or model, []
    for workload, cell in cells.items():
        sides = [[arm["median"] for arm in cell[side].values() if arm] for side in ("new", "old")]
        if cell["word"].split(" (")[0] == stats.FASTER and all(sides):
            new, old = (stats.median(side) for side in sides)
            read = workload.endswith(stats.READ_SUFFIX)
            found.append({"model": name, "workload": "lettura di " + workload.removesuffix(stats.READ_SUFFIX) if read else workload, "tok_s": new, "before": old})
    return found


# ------------------------------------------------------------------ the end of one that runs

def _stop_of(night: Night) -> dict | None:
    """What `stop` asked of the night, taken away once it is read; None when nobody asked."""
    path = os.path.join(night.dir, STOP_FILE)
    try:
        asked = jobs._read(path)
    except jobs.JobError:
        return None
    os.unlink(path)
    return asked


def _whole(argv: list) -> bool:
    """Whether what works for a night is finished and never cut: an adoption, and a repair that enters the repository."""
    return pause.adopts(argv) or argv[:2] == ["clues", "land"]


def _ended(child: dict) -> str:
    """Bring a child to its end by its kind, and say how it came to it. A batch is asked and not signalled: an attempt that a signal cuts counts against its driver."""
    argv, limit = child["argv"], upgrade.STOP_S
    if _whole(argv):
        limit = math.inf
    elif argv[:2] == ["batch", "run"]:
        with contextlib.suppress(batch.BatchError):  # it is done
            batch.pause(argv[2])
    elif argv[:1] == ["bump-run"] and batch._BATCH_ID.fullmatch(held := pause._holder() or ""):  # beside a night no other batch runs; between two of its batches nothing is lost with a signal
        with contextlib.suppress(batch.BatchError):
            batch.pause(held)
    else:
        limit = 0.0
    end = time.monotonic() + limit
    while upgrade._alive(child) and time.monotonic() < end:
        time.sleep(jobs.POLL_S)
    said = gate.stop_leftover(child, grace_s=upgrade.STOP_S)
    if child["job"]:
        with contextlib.suppress(jobs.JobError):
            jobs.current(child["job"])
    return said


def _living() -> list[tuple[Night, dict]]:
    """The nights whose job runs, each with its job. No other job is looked at: for the file of one that is gone the look waits (`jobs.LOST_GRACE_S`), and an upgrade asks this before its first step."""
    return [(Night(os.path.join(paths.campaign_root(), job["dossier"])), job) for job in pause._running(os.path.join("lab", "nights", ""))]


def stop(why: str | None, note: Callable[[str], None]) -> bool:
    """End the night that runs, and return when it has ended; False when none did. With no `why` it is paused, and `resume` goes on with it; else it is over, and the page says why. What adopts is waited for."""
    found = _living()
    for night, job in found:
        fsio.write_json(os.path.join(night.dir, STOP_FILE), {"why": why, "at": nightwork._now()})
        with contextlib.suppress(ProcessLookupError):
            os.killpg(job["pgid"], signal.SIGTERM)
        told, since = False, time.monotonic()
        while jobs.current(job["path"])["state"] == "running":
            child = night.read()["child"]
            if child and _whole(child["argv"]):
                since = time.monotonic()
                if not told:
                    told = True
                    note("overgear finisce l'installazione in corso, poi si ferma.")
            elif time.monotonic() - since > upgrade.STOP_S * 2 + pause.SCOPE_S:  # its child has the first, the kill of it the second
                jobs._stop_scope(job)
                since = time.monotonic()
            time.sleep(jobs.POLL_S)
        _close_cut(night, "stopped" if why else "paused", why)
    return bool(found)


def _close_cut(night: Night, state: str, why: str | None) -> None:
    """Close the record of a night whose process is gone and that says that it runs: it was killed, or told to stop before it could hear it."""
    try:
        with night.only_one():
            runner = Runner(night, {}, Hands(night.printed))
            runner.doc = night.read()
            _stop_of(night)
            if runner.doc["state"] == "running":
                runner._stop_child()
                for step in runner.doc["steps"]:
                    if step["state"] == "running":
                        step.update(state="stopped", ended=nightwork._now())
                runner._close(state, why)
    except NightError:  # somebody goes on with it already
        pass


# ------------------------------------------------------------------ the commands

def _start(night: Night) -> str:
    return jobs.submit(night, ["night-run", night.state["slug"]])


def _held(says: str | None) -> None:
    """Keep, for the pages, why overgear does not work by itself; None when it does."""
    path = os.path.join(nightwork.nights_root(), HELD_FILE)
    if says:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fsio.write_json(path, {"at": nightwork._now(), "says": says})
    else:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


def _begin(config: dict, minutes: int) -> str | None:
    """Make a night and start it, when something waits that it may do now; the id of its job. The caller has asked whether it may start."""
    if not _can_be_done(config, waiting(config), batch._wall()):
        return None
    if _after_power_offs()[1]:
        os.environ[powerlog.ENV_FLAG] = "1"  # the job has it, and the first hold of the card uses it up
    night = nightwork.make(minutes)
    job_id = _start(night)
    _held(None)
    jobs.announce(night, job_id, command="night --wait")
    return job_id


def _make(minutes: int) -> int:
    config = firemine_config.load()
    if minutes < MIN_STEP:
        raise NightError("a night has %d minutes or more, not %d; no step begins with less" % (MIN_STEP, minutes))
    with pause.only_one():
        powerlog.examine()
        refuse(config)
        says = _after_power_offs()[0]
        if says:
            raise NightError("the machine went off twice in a day, or nobody can say whether its clock limits are in force; scripts/overgear %s night lets one start go" % powerlog.FLAG, says)
        _say("Comincio: lavoro da solo per %d minuti al massimo." % minutes if _begin(config, minutes) else NOTHING)
    return 0


def _window_timer(config: dict, now: datetime, hands: Hands) -> None:
    """The daily run would never fall into hours of the day: one more is asked for when they open before it."""
    span = batch.window(config)
    if span and not batch.in_window(span, now.time()):
        daily, opens = datetime.combine(now.date(), DAILY), batch._opens(span, now)
        if opens < daily + timedelta(days=daily <= now):
            hands.timer(opens)


def go_on(config: dict, now: datetime, hands: Hands) -> None:
    """What the daily service does: a night that was cut goes on in his hours and is closed outside them, and a new one is made when it is `due`. The caller holds `pause.only_one`."""
    powerlog.examine()
    _window_timer(config, now, hands)
    says, flag = _after_power_offs()
    _held(says)
    nights = nightwork.every()
    cut = nights[-1][0] if nights and nights[-1][1]["state"] == "running" and not _living() else None
    if cut and not _in_his_hours(config, now):
        return _close_cut(cut, "stopped", "il PC si è spento o è stato riavviato")
    if cut:
        try:
            refuse(config)
        except NightError:
            return None
        if says is None:
            if flag:
                os.environ[powerlog.ENV_FLAG] = "1"
            _start(cut)
        return None
    if due(config, now):
        _begin(config, DEFAULT_MINUTES)
    return None


def _due() -> int:
    """`--due`: exit code 0 whatever came of it, because the next line of the service runs all the same."""
    with contextlib.suppress(pause.PauseError):  # a press is under way, and everything is left to it
        with pause.only_one():
            try:
                go_on(firemine_config.load(), batch._wall(), Hands(_say))
            except ERRORS as error:
                print("overgear: %s" % error, file=sys.stderr)
    return 0


def _undo_carry(name: str, note: Callable[[str], None]) -> None:
    """Take the patch of a carry out of its engine; one that somebody took out with the command is only noted."""
    if bumpfile.load(name)["state"] != "undone":
        bumpadopt.undo(name, why="the user took it back", note=note)
    note(TAKEN_OUT)


def undo(night_id: str, number: int, note: Callable[[str], None] = _say) -> None:
    """Take back what the step `number` (the first is 1) of a night did to the repository, a repair or a change to an engine, and write the page again. NightError when there is nothing of it to take back, and while something of overgear's runs."""
    night = Night.open(night_id)
    for job in pause._running():
        raise NightError("%s is running; stop it (scripts/overgear pause), or try again when it has ended" % job["dossier"], cluefix.BUSY_IT)
    with night.only_one():
        doc = night.read()
        step = doc["steps"][number - 1] if 1 <= number <= len(doc["steps"]) else None
        if not step or not step["undo"] or step["undone"]:
            raise NightError("step %d of night %s has nothing to take back; its page names what it did" % (number, night_id), NO_UNDO)
        what, name = step["undo"]
        said: list = []
        {"clues": lambda: cluefix.undo(clues.register_path(), name, trees.REPO_ROOT, clues._now(), said.append), "bump": lambda: _undo_carry(name, said.append)}[what]()
        step["undone"] = nightwork._now()
        night.write(doc)
        fsio.write_text(os.path.join(night.dir, nightwork.PAGE_FILE), nightpage.page(doc))
        for line in said:  # the last one is his
            note(line)


def _list() -> None:
    """Print what waits for a night, in its order, and what is left alone. Nothing is started, written or fetched."""
    config = firemine_config.load()
    items = waiting(config, network=False)
    can, left = [item["key"] for item in _can_be_done(config, items, batch._wall())], nightwork.left_alone()
    for item in items:
        print("%s %s: %s%s" % (item["kind"], item["what"], item["says"], "" if item["key"] in can else " (not now: it failed in two nights, or it waits for the user's hours)"))
    if not items:
        print("nothing waits")
    for what, entry in left.items():
        print("left alone since %s: %s: %s (scripts/overgear night --take %s)" % (entry["at"][:10], what, entry["why"], what))


def _cmd_night(args) -> int:
    refuse_under_executor("night")
    if args.leave:
        nightwork.leave(*args.leave)
    if args.take:
        nightwork.take(args.take)
    if args.list or args.leave or args.take:
        _list()
        return 0
    if args.undo:
        if not args.undo[1].isdecimal():
            raise NightError("%r is no step of a night; the first is 1" % args.undo[1], NO_UNDO)
        undo(args.undo[0], int(args.undo[1]))
        return 0
    if args.wait:
        return jobs.wait(Night.open(args.wait[0]), args.wait[1], jobs.DEFAULT_MAX_MINUTES, command="night --wait")
    return _due() if args.due else _make(args.minutes)


def _cmd_run(args) -> int:
    night = Night.open(args.id)
    Runner(night, firemine_config.load(), Hands(night.printed), note=_say).run()
    return 0


def register(subparsers) -> None:
    parser = cli.add_command(subparsers, "night", "work alone through what waits (what a loop kept, batches, loops, code jobs, repairs) and write the page of the morning", cli.guarded(_cmd_night, ERRORS))
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--minutes", type=int, default=DEFAULT_MINUTES, help="how long it works at most (default %(default)d)")
    what.add_argument("--list", action="store_true", help="print what waits for a night and what is left alone; start nothing")
    what.add_argument("--leave", nargs=2, metavar=("WHAT", "WHY"), help="take a batch, a code job, a clue, or a campaign with all that is made for it, out of the nights until --take")
    what.add_argument("--take", metavar="WHAT", help="give back to the nights what --leave took out")
    what.add_argument("--due", action="store_true", help="what the daily service runs: make a night when it is time for one, or go on with one that was cut; else nothing")
    what.add_argument("--undo", nargs=2, metavar=("NIGHT", "STEP"), help="take back the repair or the change to an engine that a step of a night (n3, and 1 for the first) put into the repository")
    what.add_argument("--wait", nargs=2, metavar=("NIGHT", "JOB"), help="print the log of the job of a night until it ends")
    run = cli.add_command(subparsers, "night-run", "the job of `night`: do what waits, one thing after the other", cli.guarded(_cmd_run, ERRORS))
    run.add_argument("id")
