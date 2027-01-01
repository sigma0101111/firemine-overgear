"""What overgear does on this PC, and what is wrong with it, for the pages of the launcher's two web servers: its state, read from the files that its jobs write, and the presses that start `scripts/overgear`
(docs/multi-engine.md, "What overgear does").

The launcher never imports overgear. The places of the files, their fields and the names of the jobs are written here again, and tests/overgear/test_link.py holds them to overgear's.
Reading the state starts no program: an arm of a measurement begins only while the machine is idle, and a page that started one every few seconds would mark the arms as disturbed.
"""
from __future__ import annotations

import contextlib
import datetime
import glob
import json
import math
import os
import re
import signal
import subprocess
import threading
import time
import unicodedata

from . import supervisor

# Under the campaign root: the job files of every dossier (`overgear.paths.job_files`), the adoptions under way or cut (`overgear.adopt`) and the record of what a pause stopped
JOB_FILES = tuple(os.path.join(place, "jobs", "*.json") for place in ("*", "duels/*", "lab/batches/*", "lab/bumps/*", "lab/finds/*", "lab/upgrades/*", "lab/brains/*", "lab/nights/*", "lab/mend"))
ADOPTIONS = "*/adopt/PREVIOUS.json"
PAUSED = "lab/PAUSED.json"
MEND = "lab/mend/MEND.json"  # the repair of an engine, the last one
UPGRADES = "lab/upgrades/u*/UPGRADE.json"
NIGHTS = "lab/nights/n*/NIGHT.json"
NIGHT_HELD = "lab/nights/HELD.json"  # why overgear does not work alone, when it does not
OPEN = ("running", "asks", "paused", "waits")  # the states of an upgrade that has not ended (`overgear.upgrade.STATES`)
TAKEN = ("running", "asks", "paused")  # beside one of these no other model is added
# The kind of a work is the first word of its job's command; an adoption is `adopt`. The words are what the user reads.
KINDS = {
    "series": "confronto delle velocità",
    "improve-run": "ricerca di velocità",
    "duel-run": "confronto fra i file del modello",
    "refusals-run": "conta dei rifiuti",
    "numerics-run": "controllo che le risposte non cambino",
    "ncnumerics-run": "controllo che le risposte non cambino",
    "drafters-vocab-run": "preparazione delle bozze",
    "probe-run": "prova di un'impostazione",
    "explore-run": "prova di un'impostazione",
    "same-run": "prova di un'impostazione",
    "experts": "prova di un'impostazione",
    "kernel-run": "misura di un'operazione della scheda",
    "batch": "lavori sul codice dei motori",
    "bump-run": "passaggio a un motore più nuovo",
    "bump-repair": "passaggio a un motore più nuovo",
    "adopt": "installazione del modello",
    "upgrade-run": "aggiunta di un modello",
    "brain-run": "prova del motore di overgear",
    "night-run": "miglioramenti",
    "mend": "riparazione del motore",
}
ACTIONS = ("pause", "resume", "add", "answer", "brain", "mend", "night", "undo")
MEND_SHOWN_S = {"done": 600, "failed": 86400, "stopped": 86400}  # for how long after its end a repair is shown
MEND_GONE = "Non sono riuscito a sistemare il motore %s: la riparazione si è fermata prima della fine."
MEND_OFF = "Non sono riuscito a sistemare il motore %s: il PC si è spento mentre lavorava: premi Sistema adesso per riprovare."
SAYS_MAX = 400
PAGE_MAX = 20000  # characters of the page of a night
UNDO_S = 14 * 86400  # for how long what a night put into the program can be taken back with a press
WORDS_MAX = 200
QUANT = re.compile(r"[A-Za-z0-9_]{2,24}")
CONTEXTS = range(1024, 1048576 + 1)
ADD_STOP_S = 20.0  # what the search of an `add` may take to end once a `pause` asked for it, before it is killed


class LinkError(ValueError):
    """A press that is refused: the `status` and the `code` to answer with."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


def campaign_root() -> str:
    """`overgear.paths.campaign_root`: a relative XDG_CACHE_HOME is ignored there, while the launcher's own folders (config.py) take it."""
    cache = os.environ.get("XDG_CACHE_HOME", "")
    if not os.path.isabs(cache):
        cache = os.path.join(os.environ.get("HOME") or os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "firemine", "overgear")


def _boot_id():
    """The id of this boot, as overgear writes it in a job's file; None when it cannot be read."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as stream:
            return stream.read().strip().lower()
    except OSError:
        return None


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _age(at) -> float:
    """The seconds since this time of a file; infinity for one that says no time."""
    try:
        return time.time() - datetime.datetime.fromisoformat(at).timestamp()
    except (TypeError, ValueError):
        return math.inf


def _lives(record: dict) -> bool:
    """Whether the process that the file names still runs. Its number alone proves nothing: after a kill or a restart the file stays as it was, and the number goes to another process."""
    return isinstance(record.get("pid"), int) and supervisor.process_alive(record["pid"], record.get("pid_start"))


def _work(kind: str, path: str, since) -> dict:
    return {"kind": kind, "name": path.split(os.sep)[-3], "says": KINDS.get(kind, "lavoro «%s»" % kind), "since": since}


def _kind(job: dict) -> str:
    return str((job.get("argv") or [""])[0])


def _adopts(child) -> bool:
    """Whether the command that works for an upgrade (`child` of its record) is one that is finished and never cut (`overgear.pause.adopts`)."""
    argv = child.get("argv") if isinstance(child, dict) else None
    return isinstance(argv, list) and (argv[:1] == ["adopt"] or argv[:1] == ["bump"] and argv[1:2] in (["adopt"], ["commit"], ["undo"]))


def _add(body: dict) -> tuple:
    """The words of the model that `add` is asked for, and the command that adds it. The words are one argument, after `--`: whatever they are, no option of the program and nothing for a shell."""
    words, quant, context, brain = (body.get(name) for name in ("words", "quant", "context", "brain"))
    words = words.strip() if isinstance(words, str) else ""
    if not 1 <= len(words) <= WORDS_MAX or any(unicodedata.category(letter) in ("Cc", "Cs") for letter in words):
        raise LinkError(400, "bad_request", "words is the name of the model, 1 to %d characters, none of them a control character" % WORDS_MAX)
    if quant is not None and not (isinstance(quant, str) and QUANT.fullmatch(quant)):
        raise LinkError(400, "bad_request", "quant is 2 to 24 letters, digits and underscores")
    if context is not None and (type(context) is not int or context not in CONTEXTS):
        raise LinkError(400, "bad_request", "context is a whole number from %d to %d" % (CONTEXTS[0], CONTEXTS[-1]))
    if brain is not None and not isinstance(brain, bool):
        raise LinkError(400, "bad_request", "brain is true or false")
    return words, ["upgrade", *(["--quant", quant] if quant else []), *(["--context", str(context)] if context else []), *(["--brain"] if brain else []), "--", words]


def _undo(body: dict) -> list:
    """The command that takes back what a step of a night did, from the `night` and the `step` of the body."""
    night, step = body.get("night"), body.get("step")
    if not isinstance(night, str) or not re.fullmatch(r"n[0-9]+", night, re.ASCII) or type(step) is not int or step < 1:
        raise LinkError(400, "bad_request", "night is the id of a night (n3) and step a whole number from 1")
    return ["night", "--undo", night, str(step)]


class Link:
    """One per launcher (`httpd.App.overgear`). `reservation` gives the GPU reservation as /api/status shows it, `registered` tells whether a model has this id, `alarms` gives what is wrong with this PC
    (`httpd.App.alarms`), `log` writes a line in the launcher's log. Making one reads no file: overgear and the local commands make an `App` too."""

    def __init__(self, config: dict, log, reservation, registered, alarms):
        self.program = os.path.join(config["repo_root"], "scripts", "overgear")
        self.root = campaign_root()
        self._repo, self._log, self._reservation, self._registered, self._alarms = config["repo_root"], log, reservation, registered, alarms
        self._output = os.path.join(config["state_dir"], "logs", "overgear-press.log")
        self._lock = threading.Lock()  # over the five that follow
        self._files = {}  # path: (time and size, what it holds), as last read
        self._press = None  # the last press, as `state` gives it
        self._process = None  # its program, until `_follow` has seen its end
        self._later = None  # what kills the search that a `pause` ends, when it does not end by itself
        self._output_from = 0  # where the output of that press begins in the file

    def state(self) -> dict:
        """What `GET /api/overgear` answers: `{"works": [{"kind", "name", "says", "since"}], "paused", "reserved", "upgrades": [...], "press": {"action", "at", "running", "code", "says"} | null,
        "alarms": [{"code", "about", "text", "mend"}], "mend": {"engine", "state", "says"} | null,
        "night": {"id", "state", "says", "text", "undo"} | null}`.

        `works`, the first begun first, are the jobs and the adoptions whose process runs, each by the name of its dossier; while the runner of an upgrade lives it is the only one, by the name of the
        model that is added, and an `adopt` for as long as it installs. `paused` is when `overgear pause` stopped what `overgear resume` takes up again. `reserved` is why overgear holds the GPU when
        no work says it (a command that somebody started by hand). `upgrades`, the newest first, are the records of the upgrades that have not ended, and that of the newest of all when it has;
        each has `alive`: its runner lives, or a press runs. `press` is the last press since the launcher started: `at` is when it was made and, once its program has ended, when that ended; `code` is
        the program's exit code, null for one that never started; `says` is the last line that it wrote; an `add` has the `words` of its model too. `alarms` are what is wrong with this PC, and `mend` is the repair of an
        engine (`_mend`). `night` is the last time that overgear worked alone (`_night`)."""
        held, alarms = self._reservation(), self._alarms()
        with self._lock:
            works, upgrades = self._works()
            mend, night = self._mend(), self._night()
            paused = self._read(os.path.join(self.root, PAUSED)).get("at")
            press = self._press and {**self._press, "says": self._last_line() if self._press["running"] else self._press["says"]}
        return {"works": works, "paused": paused, "reserved": held["reason"] if held and held["by"] == "overgear" and not works else None, "upgrades": upgrades, "press": press,
                "alarms": alarms, "mend": mend, "night": night}

    def press(self, action: str, body: dict) -> dict:
        """Start the program of a press for a page and give back the state at once, with it under way: `scripts/overgear pause` or `resume`, for which `body` has nothing, `upgrade` for `add`
        (`{"words", "quant", "context", "brain"}`) and `answer` (`{"upgrade", "ask", "answer"}`), `brain set` for `brain` (`{"model"}`), `mend` (`{"engine"}`) for an engine that an
        alarm names, `night` with nothing, and `night --undo` for `undo` (`{"night", "step"}`): the press is his word for one start after a power-off. LinkError for an action that there is not, for a body that
        the action does not take, for what is no longer so, and while the program of another press runs, from whichever page it came. A `pause` is not kept out by an `add`: it ends its search first."""
        if action not in ACTIONS:
            raise LinkError(404, "not_found", "overgear takes no press %r" % action)
        press = {"action": action, "at": _now(), "running": True, "code": None, "says": None}
        argv = [action]
        if action == "add":
            press["words"], argv = _add(body)
        elif action == "brain":
            if not isinstance(body.get("model"), str) or not self._registered(body["model"]):
                raise LinkError(404, "unknown_model", "no registered model %r" % (body.get("model"),))
            argv = ["brain", "set", "--", body["model"]]
        elif action == "mend":
            engine = body.get("engine")
            if engine not in [alarm["about"] for alarm in self._alarms() if alarm["mend"]]:
                raise LinkError(404, "not_broken", "no engine %r is broken" % (engine,))
            argv = ["--after-power-off", "mend", "--", engine]
        elif action == "night":
            argv = ["--after-power-off", "night"]
        elif action == "undo":
            argv = _undo(body)
        with self._lock:
            if self._press and self._press["running"]:
                if (action, self._press["action"]) != ("pause", "add") or self._process is None:
                    raise LinkError(409, "overgear_busy", "overgear is still at the last press (%s)" % self._press["action"])
                self._press = press  # `_follow` starts it when the search has ended
                self._signal(self._process, signal.SIGTERM)
                self._later = threading.Timer(ADD_STOP_S, self._kill, (self._process,))
                self._later.daemon = True
                self._later.start()
            else:
                if action == "add" and any(doc["state"] in TAKEN for doc in self._records()):
                    raise LinkError(409, "upgrade_open", "one model at a time: another one is being added")
                if action == "answer":
                    argv = self._answer(body)
                self._press = press
                self._start([self.program, *argv])
        return self.state()

    def _answer(self, body: dict) -> list:
        """The command that gives the answer of `body` to the question that is open now. LinkError for a question that is not, and for a number that it does not have."""
        upgrade, asked, number = body.get("upgrade"), body.get("ask"), body.get("answer")
        ask = next((doc.get("ask") for doc in self._records() if doc["id"] == upgrade), None)
        if not isinstance(ask, dict) or not isinstance(asked, str) or ask.get("id") != asked:
            raise LinkError(409, "question_changed", "the open question is another one")
        if type(number) is not int or not 1 <= number <= len(ask.get("answers") or []):
            raise LinkError(400, "no_such_answer", "the question %s has no answer %r" % (asked, number))
        return ["upgrade", "--answer", upgrade, asked, str(number)]

    # ------------------------------------------------------------ the files

    def _read(self, path: str) -> dict:
        """The JSON object in the file; {} when there is none: no such file, or one that is not whole yet. It is read again only when its time or its size changed."""
        try:
            stat = os.stat(path)
        except OSError:
            return {}
        seen = (stat.st_mtime_ns, stat.st_size)
        if self._files.get(path, (None,))[0] != seen:
            try:
                with open(path, encoding="utf-8") as stream:
                    holds = json.load(stream)
            except (OSError, ValueError):
                holds = None
            self._files[path] = (seen, holds if isinstance(holds, dict) else {})
        return self._files[path][1]

    def _found(self, pattern: str) -> list:
        """(path, what it holds) of the files under the campaign root that `pattern` names."""
        return [(path, self._read(path)) for path in glob.glob(os.path.join(glob.escape(self.root), pattern))]

    def _records(self) -> list:
        """The records of the upgrades, the newest first, each with its `id`. A file that is no record, or not whole yet, is left out."""
        found = [(int(name[1:]), {**doc, "id": name}) for name, doc in ((path.split(os.sep)[-2], doc) for path, doc in self._found(UPGRADES))
                 if re.fullmatch(r"u[1-9][0-9]*", name) and isinstance(doc.get("state"), str)]
        return [doc for _, doc in sorted(found, key=lambda each: each[0], reverse=True)]

    def _mend(self) -> dict | None:
        """The repair of an engine as a page shows it, from the record that it keeps: while it waits or works, and for MEND_SHOWN_S after its end; None otherwise. One that says it is under way is judged as
        `overgear.mend.read` does, by the process that it names and by no job file, for the repair that an upgrade makes has none: when that is gone it failed, but for one that only waited when the PC went off."""
        record = self._read(os.path.join(self.root, MEND))
        engine, state, says = (record.get(name) for name in ("engine", "state", "says"))
        if state in ("waits", "mending"):
            here = record.get("boot_id") == _boot_id()
            if here and _lives(record):
                return {"engine": engine, "state": state, "says": says}
            if not here and state == "waits":
                return None
            state, says = "failed", (MEND_GONE if here else MEND_OFF) % (record.get("whose") or engine)
        shown = MEND_SHOWN_S.get(state)
        return {"engine": engine, "state": state, "says": says} if shown and _age(record.get("finished") or record.get("started")) < shown else None

    def _night(self) -> dict | None:
        """The last night in which overgear worked alone, as a page shows it: `says` is what it does or how it ended, or why no night begins, `text` its page, and `undo` what any night of the last two weeks put into the program
        and a press takes back, `[{"night", "step", "says"}]`, the newest first. None when there was none."""
        nights = sorted(((int(path.split(os.sep)[-2][1:]), path, doc) for path, doc in self._found(NIGHTS) if re.fullmatch(r"n[1-9][0-9]*", path.split(os.sep)[-2]) and isinstance(doc.get("steps"), list)), key=lambda each: each[0], reverse=True)
        held = self._read(os.path.join(self.root, NIGHT_HELD)).get("says")
        if not nights:
            return {"id": None, "state": None, "says": held, "text": "", "undo": []} if held else None
        number, path, doc = nights[0]
        undo = [{"night": "n%d" % night, "step": place, "says": step["says"]} for night, _, each in nights for place, step in reversed(list(enumerate(each["steps"], 1)))
                if step.get("undo") and not step.get("undone") and _age(step.get("ended")) < UNDO_S]
        try:
            with open(os.path.join(os.path.dirname(path), "NIGHT.md"), encoding="utf-8", errors="replace") as stream:
                text = stream.read(PAGE_MAX)
        except OSError:
            text = ""
        return {"id": "n%d" % number, "state": doc.get("state"), "says": held or self._doing(doc) or doc.get("says"), "text": text, "undo": undo}

    @staticmethod
    def _doing(doc: dict) -> str | None:
        """The words of the step that a night is at."""
        last = (doc.get("steps") or [{}])[-1]
        return last.get("says") if doc.get("state") == "running" and last.get("state") == "running" else None

    def _works(self) -> tuple:
        """The `works` and the `upgrades` of `state`."""
        boot, records = _boot_id(), self._records()
        jobs = [(path, job) for pattern in JOB_FILES for path, job in self._found(pattern) if job.get("state") == "running" and job.get("boot_id") == boot and _lives(job)]
        works = [_work(_kind(job), path, job.get("started")) for path, job in jobs]
        works += [_work("adopt", path, adoption.get("at")) for path, adoption in self._found(ADOPTIONS) if _lives(adoption)]
        for work in works:
            if work["kind"] == "mend":  # every repair has the same dossier: it is named by the engine
                work["name"] = self._read(os.path.join(self.root, MEND)).get("whose") or work["name"]
        runners = {work["name"]: work for work in works if work["kind"] == "upgrade-run"}
        pressed = bool(self._press and self._press["running"])
        upgrades = [{**doc, "alive": pressed or doc["id"] in runners} for number, doc in enumerate(records) if number == 0 or doc["state"] in OPEN]
        for doc in records:
            if doc["id"] in runners:  # what works for it are its own children, and what he knows is the name that he typed
                asked = doc["asked"] if isinstance(doc.get("asked"), dict) else {}
                runners[doc["id"]].update(name=asked.get("words") or asked.get("campaign") or doc["id"], **({"kind": "adopt"} if _adopts(doc.get("child")) else {}))
        alone = [work for work in works if work["kind"] == "night-run"]
        for work in alone:  # so are those of a night
            work["name"] = self._doing(self._read(os.path.join(self.root, "lab", "nights", work["name"], "NIGHT.json"))) or "guardo che cosa si può fare"
        return sorted(runners.values() or alone or works, key=lambda work: work["since"] or ""), upgrades

    # ------------------------------------------------------------ the program of a press

    def _start(self, argv: list) -> None:
        """Start the program of the press just made, in a session of its own. The variables of whatever started the launcher stay out: with a driver's, overgear refuses the command. Its output is
        not buffered, or the error of a program that fails would come in the file before the lines that it printed earlier, and the last line would not be the error. `FIREMINE_PRESS_LOG` tells the
        program that a page reads that last line, and where the rest is."""
        env = {name: value for name, value in os.environ.items() if not name.startswith(("ANTHROPIC_", "OVERGEAR_"))}
        env.update(PYTHONUNBUFFERED="1", FIREMINE_PRESS_LOG=self._output)
        try:
            os.makedirs(os.path.dirname(self._output), exist_ok=True)
            with open(self._output, "ab") as output:
                self._output_from = output.tell()
                process = subprocess.Popen(argv, cwd=self._repo, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            self._ended(None, "non riesco ad avviare %s: %s" % (self.program, error.strerror or error))
            return
        self._process = process
        threading.Thread(target=self._follow, args=(process, self._press), name="overgear-press", daemon=True).start()

    def _follow(self, process, press: dict) -> None:
        """See the program of `press` to its end; when a `pause` has taken its place meanwhile, start that. The process is waited for and left as it is until the lock is held, so that `_signal` never
        meets a number that is another process's by then."""
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        with self._lock:
            code, self._process = process.wait(), None
            if self._press is press:
                self._ended(code, self._last_line())
                return
            self._later.cancel()
            self._log("overgear %s: stopped by a press of %s: exit code %d" % (press["action"], self._press["action"], code))
            self._start([self.program, self._press["action"]])

    @staticmethod
    def _signal(process, number: int) -> None:
        """Signal the program and what it started, the search of an `add` being a process of its own. The caller holds the lock, and `_follow` has not seen the end."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, number)

    def _kill(self, process) -> None:
        with self._lock:
            if self._process is process:
                self._signal(process, signal.SIGKILL)

    def _ended(self, code, says) -> None:
        self._press.update(at=_now(), running=False, code=code, says=says)
        self._log("overgear %s: %s: %s" % (self._press["action"], "not started" if code is None else "exit code %d" % code, says or "no output"))

    def _last_line(self):
        """The last line with something in it that the program of this press wrote; None before the first."""
        try:
            with open(self._output, "rb") as output:
                output.seek(self._output_from)
                lines = [line.strip() for line in output.read().decode("utf-8", "replace").splitlines() if line.strip()]
        except OSError:
            return None
        return lines[-1].removeprefix("overgear: ")[:SAYS_MAX] if lines else None
