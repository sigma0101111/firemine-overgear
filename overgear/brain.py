"""The brain of overgear: the registered model that writes the code of its code jobs, and that the launcher's Claude Code page starts with (`claude_code.model` of firemine's configuration). `brain` shows it,
`brain check <model>` tries a model, `brain set [<model>]` makes it the brain once it has driven a tool.

A run is the job `brain-run` and its record, `<lab>/brains/r<N>/BRAIN.json`, which is written at every step: a run that was cut goes on from it and makes no step twice.

1. **The works check** (`works_check`). The launcher loads the model, and a headless Claude Code session on it is asked to run `scripts/overgear status` and to repeat what it prints. The first line of
   that is a word made for this session alone (`campaign.ENV_WORKS_WORD`), so a model that makes the output up does not know it. A model that fails (`kept`) changes nothing. What is no doing of the
   model (the launcher is down, something else has the GPU, somebody stopped its engine) judges nothing: the run is `stopped`, and asked for again.
2. **The switch** (`_switch`), the one place that writes `claude_code.model`: the page and every session that starts from now on are on the model. The code jobs are not yet: `overgear.local_models`
   keeps each kind on the model that it had.
3. **The exams** (`overgear.exams`), in a batch with a job of its own. They take hours, which is why they do not hold the switch back. A run of the same exam files that the model has finished already is
   not made again; without one, the exams whose record is old are verified again first, and those files are committed.
4. **The kinds** (`_give_the_kinds`). A kind whose exams the model passed leaves `local_models`, so that the brain drives it. Any other stays with the model that it had.

One run at a time (`<lab>/brains/RUN.lock`), and none is begun beside another work of the lab. The works check holds the lab itself (`batch.hold_lab`): a batch that began meanwhile would load its own
brain over the model.

The records are read afterwards too: they say which models can take the place of a brain that does not start (`passed`, for a batch), and whether a model was tried since it was adopted (`judged_since` and
`under_check`, for `next`)."""

from __future__ import annotations

import contextlib
import fcntl
import functools
import glob
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import time
from collections.abc import Iterator
from datetime import datetime

from firemine import config as firemine_config
from firemine import opencode, supervisor
from firemine.registry import Registry
from overgear import adopt, batch, cli, code, drivers, exams, find, fsio, handoff, jobs, launcher, paths, powerlog, repeats, series, trees
from overgear.campaign import ADOPTED_FILE, ENV_EXECUTOR, ENV_JOB, ENV_WORKS_WORD, refuse_under_executor
from overgear.common import now as _now, say as _say

BRAINS_DIR, BRAIN_FILE, RUN_LOCK = "brains", "BRAIN.json", "RUN.lock"
# The states that a run ends in. In any other one (`checking`, `examining`, `stopped`) it is gone on with (`--resume`), a run that was killed included.
OVER = ("done", "kept")
# The exit code of `brain-run` when the model failed the works check, as `quality` and the numerics have one for "not passed".
KEPT_CODE = 5
_BRAIN_ID = re.compile(r"r[0-9]+")

# ---- the works check
WORKS_TIMEOUT_S = 1800.0
WORKS_TRIES = 2
# How often a session that something else took the GPU from, or whose engine somebody stopped, is made again, before the check gives up.
LOST_TRIES = 3
# The first load waits until this long after its job began. The session in which `brain set` was typed is usually the old brain, whose last request goes out right after the command returned: it would load
# the old brain over the model.
SETTLE_S = 60.0
MAX_TURNS = 10
PROMPT = "Run `scripts/overgear status` with your Bash tool, once. Then answer with the whole output of the command, copied as it is, and nothing else."
# Why the launcher did not load the model when that is no doing of the model, in the user's words, by the code of its answer.
WHYS = {"not_reachable": "il launcher non risponde", "engine_timeout": "il launcher non ha risposto in tempo", "gpu_reserved": "la scheda video è prenotata da un altro lavoro",
        "bench_running": "il launcher sta misurando un modello", "media_running": "si stanno creando immagini o video", "engine_busy": "il motore sta rispondendo a un'altra richiesta",
        "no_eligible_engine": "nessun motore di questo PC può farlo partire adesso", "engine_not_runnable": "nessun motore di questo PC può farlo partire adesso",
        "card_stuck": "la scheda video non risponde: riavvia il PC"}
NO_MEMORY = "la memoria del PC non bastava: chiudi gli altri programmi"

# ---- the exams
EXAMS_BUDGET_MINUTES = 1440
EXAMS_SUBJECT = "test(overgear): exams verified again"


class BrainError(ValueError):
    """What stops a run or a command. `why` says it to the user, who reads no English, in the few words that go between the brackets of a sentence."""

    def __init__(self, message: str, why: str | None = None):
        super().__init__(message)
        self.why = why

    @property
    def italian(self) -> str | None:
        """`why` as a sentence, for the page whose button gave the command."""
        return self.why and "%s%s." % (self.why[0].upper(), self.why[1:])


class BusyError(BrainError):
    """Another run of this module, or another work of the lab, is under way."""

    italian = "overgear sta misurando: premi Ferma, o riprova quando ha finito."


class UnknownModel(BrainError):
    """The words name no registered model that drives a tool: none at all, one for pictures, one whose file is gone."""

    italian = "Non conosco questo modello."


ERRORS = tuple(dict.fromkeys((BrainError, *exams.ERRORS, *adopt.ERRORS, OSError)))


def _sleep(seconds: float) -> None:
    """The waits of this module; the tests put their own in its place."""
    time.sleep(seconds)


# ------------------------------------------------------------------ the record

def brains_root() -> str:
    return os.path.join(paths.lab_root(), BRAINS_DIR)


def _dossier(brain_id: str) -> find.Find:
    """What `jobs` asks of a campaign: a folder and its name, which is what the dossier of a find is."""
    return find.Find(os.path.join(brains_root(), brain_id), brain_id)


def load(brain_id: str) -> dict:
    """BRAIN.json of the run; BrainError when there is no such run."""
    if not _BRAIN_ID.fullmatch(brain_id):
        raise BrainError("no brain run %r (the ids look like r1, r2, ...)" % brain_id, "non c'è nessuna prova con questo nome")
    path = os.path.join(brains_root(), brain_id, BRAIN_FILE)
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError) as error:
        raise BrainError("no brain run %s: %s cannot be read (%s)" % (brain_id, path, getattr(error, "strerror", None) or error), "non c'è nessuna prova con questo nome") from None


def _save(record: dict) -> None:
    fsio.write_json(os.path.join(brains_root(), record["id"], BRAIN_FILE), record)


def new(model_id: str, config: dict) -> str:
    """Make the record of a run on the registered model `model_id` (`resolve` gives the id) and return the run's id, `r<N>`. It starts nothing."""
    os.makedirs(brains_root(), exist_ok=True)
    while True:
        brain_id = "r%d" % (max((int(name[1:]) for name in os.listdir(brains_root()) if _BRAIN_ID.fullmatch(name)), default=0) + 1)
        with contextlib.suppress(FileExistsError):  # another command took the number at the same moment
            os.mkdir(os.path.join(brains_root(), brain_id))
            break
    _save({"id": brain_id, "model": model_id, "file": None, "engine": None, "old": firemine_config.brain(config), "state": "checking", "works": None, "switched_at": None, "exams_run": None,
           "left_out": None, "kinds": {}, "commit": None, "why": None})
    return brain_id


def _records() -> Iterator[dict]:
    """The records of the runs, the newest first. A run that has none to read is passed over."""
    names = os.listdir(brains_root()) if os.path.isdir(brains_root()) else []
    for n in sorted((int(name[1:]) for name in names if _BRAIN_ID.fullmatch(name)), reverse=True):
        try:
            record = load("r%d" % n)
        except BrainError:
            continue
        yield record


@contextlib.contextmanager
def _only_one(brain_id: str | None = None) -> Iterator[None]:
    """Hold `RUN.lock` for the body of the `with`, with the run's id in it (None: a command that only looks); BusyError while another process holds it. The system lets it go however the process ends."""
    os.makedirs(brains_root(), exist_ok=True)
    with open(os.path.join(brains_root(), RUN_LOCK), "a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            raise BusyError("brain run %s is under way: one model is checked at a time; wait until it has ended" % handle.read().strip(), "sto già provando un altro modello") from None
        if brain_id:
            handle.seek(0)
            handle.truncate()
            handle.write(brain_id)
            handle.flush()
        yield


def _lab_is_busy(running: str) -> BusyError:
    """The refusal while the lab is held by another process, `running` being what that wrote in the lock."""
    return BusyError("%s is being run by another process%s; ask again when it has ended" % (batch.holder_words(running), batch._look_at(running)),
                     "overgear sta facendo un altro lavoro")


def _refuse_a_held_lab(own: str | None = None) -> None:
    """BusyError while another process holds the lab, before a call whose own refusal has no words for the user. `own` is a holder that is no reason to refuse."""
    os.makedirs(batch.batch_root(), exist_ok=True)
    running = batch._holder()
    if running and running != own:
        raise _lab_is_busy(running)


# ------------------------------------------------------------------ which model

_LISTED = "; `scripts/firemine models` lists them"


def _plain(text: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", text.lower()))


def _unfit(entry: dict, config: dict) -> UnknownModel | None:
    """What refuses the model of the registry's `entry` as the brain, None when it can be. Whether an engine reads its architecture is the launcher's to say, when it loads it."""
    if (entry.get("descriptor") or {}).get("media"):
        return UnknownModel("%s is a model for pictures or videos, and drives no tool%s" % (entry["id"], _LISTED), "è un modello per immagini o video")
    if not drivers.startable(config, entry["id"]):
        return UnknownModel("the file of %s is not on the disk any more, or cannot be read%s" % (entry["id"], _LISTED), "il suo file non c'è più, o non si legge")
    return None


def _last_adopted() -> str:
    """The model of the newest `adopt/ADOPT.json` of the campaigns."""
    found = glob.glob(os.path.join(glob.escape(paths.campaign_root()), "*", ADOPTED_FILE))
    if not found:
        raise BrainError("no model was adopted yet; name one: `scripts/overgear brain set <model>`", "overgear non ha ancora installato nessun modello: scegline uno")
    return adopt._read_json(max(found, key=os.path.getmtime), "the report of an adoption")["arm"]["model_id"]


def resolve(words: str | None, config: dict) -> str:
    """The id of the registered model that `words` name: its id, its name, or a part of either that only one model has. Capitals, spaces and signs do not count, and a part begins where a word begins (`5b` is no
    part of `95b`). None is the model that was adopted last. UnknownModel for words that name none that can be the brain, BrainError for those that name several."""
    words = _last_adopted() if words is None else words
    wanted = _plain(words)
    part = re.compile(r"(?<![a-z0-9])" + re.escape(wanted))
    named = [(entry, [_plain(entry[key]) for key in ("id", "name")]) for entry in Registry(config["data_dir"]).list()]
    found = [entry for entry, names in named if wanted in names] or [entry for entry, names in named if wanted and any(map(part.search, names))]
    fit = [entry["id"] for entry in found if _unfit(entry, config) is None]
    if len(fit) == 1:
        return fit[0]
    if fit:
        raise BrainError("%r is a part of %d models: %s; name one of them whole" % (words, len(fit), ", ".join(fit)), "più di un modello ha questo nome (%s): scrivilo intero" % ", ".join(fit))
    raise _unfit(found[0], config) if found else UnknownModel("no registered model is called %r%s" % (words, _LISTED), "non è tra i modelli del launcher")


def _model_of(kind: str, config: dict) -> str | None:
    """The model that the local driver runs a job of `kind` on, None when there is no brain to run it on."""
    try:
        return drivers.brain(config, kind)
    except drivers.DriverError:
        return None


def current(config: dict) -> dict:
    """The brain and what drives each kind: `{"model": id | None, "there": whether it can be started, "kinds": {kind: {"model", "run", "passed", "good", "counted"}}}`, the last three from the newest exams of that
    model that still hold (`exams.latest`), with 0 counted and no `run` when there are none."""
    model, runs, kinds = firemine_config.brain(config), {}, {}
    for kind in drivers.KINDS:
        local = _model_of(kind, config)
        if local is None:
            continue
        if local not in runs:
            runs[local] = exams.latest(local, config)
        graded = exams.passed_kinds(runs[local]).get(exams.judged_by(kind)) if runs[local] else None
        kinds[kind] = {"model": local, "run": runs[local] if graded else None, **(graded or {"passed": False, "good": 0, "counted": 0})}
    return {"model": model, "there": drivers.startable(config, model), "kinds": kinds}


# ------------------------------------------------------------------ the works check

def _new_log(directory: str) -> str:
    """A log that no session has written yet: the directory can hold the checks of several models."""
    n = 1
    while os.path.exists(os.path.join(directory, "works-%d.log" % n)):
        n += 1
    return os.path.join(directory, "works-%d.log" % n)


def _load(model_id: str, config: dict) -> None:
    """Have the launcher's engine serve the model; `launcher.LauncherError` when it does not. A reservation is one at once: the request would wait behind it for as long as it stands."""
    url, key = launcher.launcher_url(config), config.get("api_key")
    held = launcher.gpu_reservation(url, key)
    if held:
        raise launcher.LauncherError(503, "gpu_reserved", "the GPU is reserved (%s)" % (held.get("reason") or held.get("by")))
    launcher.load_model(url, key, model_id, launcher.load_wait_s(config))


def _session(model_id: str, log: str, runner) -> str | None:
    """Have one session run the command: None when what it printed has the word, else why it is no pass, in Italian. The session may run that one command and use no other tool."""
    word = secrets.token_hex(8)
    argv = [handoff.FIREMINE, "claude", "--model", model_id, handoff.NO_SKIP_PERMISSIONS, "--", handoff.EXECUTOR_MODE, "--allowedTools=Bash(scripts/overgear status:*)",
            "-p", PROMPT, "--max-turns", str(MAX_TURNS)]
    env = {**drivers._local_environment(), ENV_WORKS_WORD: word, ENV_EXECUTOR: "1"}
    env.pop(ENV_JOB, None)  # it names this job's own file, and a command of the session would write there
    try:
        ended = runner(argv, env, trees.REPO_ROOT, log)
    except subprocess.TimeoutExpired:
        return "la sessione di prova non è finita in %d minuti" % (WORKS_TIMEOUT_S / 60)
    except repeats.Repeats as error:
        return "la sessione di prova %s" % error.italian
    if ended != 0:
        return "la sessione di prova è finita con un errore (codice %d)" % ended
    with open(log, encoding="utf-8", errors="replace") as stream:
        return None if word in stream.read() else "la sua risposta non riporta quello che il comando ha scritto"


def _told_to_stop(engine: dict) -> bool:
    """Whether somebody else than the launcher told the engine of its status, which `failed`, to stop. The launcher knows it (`Supervisor.told_to_stop`) and its status does not say it, so it is worked out from how the
    process ended. When the launcher ended the engine itself, for a start that was no good, `error` begins with the launcher's reason and not with that end."""
    end, serving = engine.get("exit") or {}, engine.get("ready_at") is not None
    returncode = -signal.Signals[end["signal"]] if end.get("signal") in signal.Signals.__members__ else end.get("code")
    by_itself = "%s %s" % (engine.get("engine"), supervisor.exit_reason(end, "while serving" if serving else "while loading"))
    return (returncode in supervisor.STOP_EXIT_CODES or (returncode == 0 and serving)) and (engine.get("error") or "").partition("\n")[0] == by_itself


def _not_its_doing(model_id: str, engine: dict | None, own: tuple) -> tuple[str, str] | None:
    """Why what has just failed says nothing of the model, in English and in the user's words, by the engine of the launcher's status (`launcher._engine_status`). None when it does: the engine is the model's, in
    one of the states `own`, and nobody told it to stop."""
    if engine is None:
        return "the launcher does not answer any more", "il launcher si è fermato"
    if engine.get("model_id") not in (None, model_id):
        return "another model was on the GPU", "qualcos'altro ha usato la scheda video"
    if engine.get("state") not in own or _told_to_stop(engine):
        return "its engine was stopped", "il suo motore è stato fermato"
    return None


def _no_memory_left(engine: dict) -> bool:
    """Whether the launcher's memory guard, or the kernel, ended the engine of its status: other programs held what it needed, and a later start of the same model can become ready."""
    return (engine.get("error") or "").startswith(supervisor.GUARD_STOPPED) or ((engine.get("exit") or {}).get("oom_kill") or 0) > 0


def works_check(model_id: str, config: dict, directory: str, runner=None, note=print) -> dict:
    """Whether the registered model drives a tool: `{"passed", "why": None or the reason in Italian, "log": the log of the session that says it, "seconds", "engine": the one that ran it, None when none did}`. It writes the logs `works-<n>.log` in `directory` and
    nothing else, and `runner` starts a session (None: `code._run_session`, for `WORKS_TIMEOUT_S`).

    The GPU lock is held throughout, without a reservation at the launcher, which would refuse the load, and the model is stopped at the end unless it was up before (`launcher.guest`). A model whose engine does not start has failed; so has one that failed `WORKS_TRIES` sessions, those under
    which its engine ended included. The launcher's status says whose doing a failure is (`_not_its_doing`): `launch_failed` is its answer to a load that somebody stopped too. A session that failed while another
    model was on the card, or after somebody stopped the engine or the launcher, counts for nothing and is made again, `LOST_TRIES` times. BrainError when nothing can be judged: any other answer of the launcher, a
    load that was stopped, or that the memory of the PC did not hold, a card that is taken each time, no Claude Code."""
    program = opencode.find_claude_code(config)
    if not program or not shutil.which(program):  # the configuration can name one that is not there any more
        raise BrainError("Claude Code is not installed (npm install -g @anthropic-ai/claude-code): no session can be made", "Claude Code non è installato")
    runner = runner or functools.partial(code._run_session, timeout_s=WORKS_TIMEOUT_S)
    where = launcher.launcher_url(config), config.get("api_key")
    with series.gpu_lock(note, "the works check of %s" % model_id), launcher.guest(*where, (model_id,), note):
        begun, failed, lost = time.monotonic(), 0, 0
        while True:
            log = _new_log(directory)
            try:
                _load(model_id, config)
            except launcher.LauncherError as error:
                if error.code != "launch_failed":
                    raise BrainError("%s could not be loaded: %s" % (model_id, error), WHYS.get(error.code, "il launcher non l'ha caricato (%s)" % error.code)) from None
                engine = launcher._engine_status(*where)
                other = _not_its_doing(model_id, engine, ("failed",))
                if other:
                    raise BrainError("%s could not be loaded, and %s: %s" % (model_id, other[0], error), other[1]) from None
                if _no_memory_left(engine):
                    raise BrainError("%s could not be loaded, and the machine had no memory left: %s" % (model_id, engine["error"].partition("\n")[0]), NO_MEMORY)
                fsio.write_text(log, "\n".join([str(error), *(engine.get("error") or "").splitlines()[1:]]) + "\n")  # the answer has the first line of the engine's end
                why, failed = "il suo motore non parte", WORKS_TRIES
            else:
                why = _session(model_id, log, runner)
                if why:
                    engine = launcher._engine_status(*where)
                    other = _not_its_doing(model_id, engine, ("ready", "failed", "starting"))  # starting: a request of the session came after the engine had ended
                    if other:
                        lost += 1
                        if lost > LOST_TRIES:
                            raise BrainError("%s after each of %d sessions of %s" % (other[0], lost, model_id), "%s ogni volta" % other[1])
                        note("%s%s: rifaccio la prova." % (other[1][0].upper(), other[1][1:]))
                        continue
                    if engine["state"] != "ready":
                        why = "il suo motore si è chiuso durante la prova"
                        ended = engine.get("error") if engine["state"] == "failed" else "it is starting again, and %s says how it ended" % engine.get("log_file")
                        with open(log, "a", encoding="utf-8") as stream:
                            stream.write("\nthe engine of %s ended: %s\n" % (model_id, ended))
                    failed += 1
            if why is None or failed >= WORKS_TRIES:
                engine = launcher._engine_status(*where) or {}
                return {"passed": why is None, "why": why, "log": log, "seconds": round(time.monotonic() - begun, 1), "engine": engine.get("engine") if engine.get("model_id") == model_id else None}
            note("Non è riuscita (%s): la rifaccio una volta." % why)


def _file_of(path: str) -> dict:
    """The file as BRAIN.json keeps it: a check says something of that file alone."""
    found = os.stat(path)
    return {"path": path, "bytes": found.st_size, "mtime_ns": found.st_mtime_ns}


def _as_checked(record: dict, config: dict) -> bool:
    """Whether the model of a run is still what its works check judged: the launcher can start it, its file is the same one, and the start adopted for it is of the same engine, which may have been built again
    since. With no start adopted the launcher chooses the engine."""
    if not drivers.startable(config, record["model"]):
        return False
    entry = Registry(config["data_dir"]).get(record["model"])
    start = entry["options"].get("start")
    return record["file"] == _file_of(entry["path"]) and (start is None or start["engine"] == record["engine"])


def passed(config: dict) -> list[str]:
    """The models that can take the place of a brain that does not start: those that passed their newest works check and are still what it judged (`_as_checked`), the one checked last first. A check that was not
    made says nothing of its model."""
    newest: dict = {}
    for record in _records():
        if record["works"]:
            newest.setdefault(record["model"], record)
    return [model for model, record in newest.items() if record["works"]["passed"] and _as_checked(record, config)]


def judged_since(model_id: str, moment: float) -> bool:
    """Whether a works check has judged the model after `moment` (seconds since the epoch), whatever it found. The time of a check is that of its log: BRAIN.json is written again until the exams end, hours
    later."""
    logs = [record["works"]["log"] for record in _records() if record["model"] == model_id and record["works"]]
    return any(os.path.isfile(log) and os.path.getmtime(log) > moment for log in logs)


def under_check(model_id: str) -> tuple[str, str] | None:
    """(the run, its job) of the works check of the model that is being made now, None when there is none."""
    for record in _records():
        job = _job_of(_dossier(record["id"])) if record["model"] == model_id and not record["works"] else None
        if job:
            return record["id"], job
    return None


# ------------------------------------------------------------------ a run

def _settle() -> None:
    """Wait until `SETTLE_S` after the job of this process began; not at all in a process that is no job, or in one that has worked for longer (an upgrade)."""
    path = os.environ.get(ENV_JOB)
    if path:
        left = SETTLE_S - (datetime.now().astimezone() - datetime.fromisoformat(jobs._read(path)["started"])).total_seconds()
        if left > 0:
            _sleep(min(left, SETTLE_S))


def _check(record: dict, config: dict, note) -> None:
    """The works check of the run's model, with what it was made of: the file (a check says something of that one only) and the engine that served it."""
    model = resolve(record["model"], config)  # its file can be gone since the run was made
    note("Provo %s: lo carico e gli faccio usare uno strumento." % model)
    with batch.hold_lab("the works check of %s" % model, _lab_is_busy):
        _settle()
        file = _file_of(Registry(config["data_dir"]).get(model)["path"])
        works = works_check(model, config, os.path.join(brains_root(), record["id"]), note=note)
    record.update(engine=works.pop("engine"), works=works, file=file)
    _save(record)


def _switch(record: dict, config: dict, note) -> None:
    """Make the model the brain. It passed the works check of this very run, and this is the only place that writes `claude_code.model`.

    Every kind of code job stays on the model that it had, until the exams say otherwise: `local_models` names it, unless that is the model itself or one that cannot be started any more. The start options of
    the old brain go with it, because they are that model's alone."""
    model = record["model"]
    now = firemine_config.load(file_path=config["config_file"])
    before = firemine_config.brain(now)
    drivers.local_models(now)  # a section that cannot be read is refused before anything is written
    had = {kind: _model_of(kind, now) for kind in drivers.KINDS}
    stay = {kind: local for kind, local in had.items() if local != model and drivers.startable(now, local)}
    changes: dict = {"claude_code": {"model": model}, "overgear": {"local_models": {kind: stay.get(kind) for kind in drivers.KINDS} if stay else None}}
    options = None
    if before != model:
        record["old"] = before  # a run that was cut right after the write finds the model here, and knows the old brain already
        options = (now.get("overgear") or {}).get("brain_options")
        changes["overgear"]["brain_options"] = None
    firemine_config.write(config["config_file"], changes)
    if firemine_config.brain(now) != model:
        raise BrainError("%s does not name %s as the brain after it was written" % (config["config_file"], model), "la configurazione non è cambiata")
    record.update(switched_at=_now(), state="examining")
    _save(record)
    if record["old"] == model:
        note("Il cervello di overgear è già %s, e la prova di funzionamento è riuscita." % model)
        return
    back = "; per tornare indietro: scripts/overgear brain set %s" % record["old"] if drivers.startable(now, record["old"]) else ""
    note("Il cervello di overgear è %s. Le prossime sessioni partono con lui%s." % (model, back))
    if options is not None:
        options = json.dumps(options, ensure_ascii=False)
        note("Ho tolto le opzioni di avvio del cervello di prima (brain_options), che valevano solo per %s: %s." % (record["old"], options))


def _examine(record: dict, config: dict, note) -> None:
    """Have the model do the exams that can run, or take the ones that it has done, and wait for their batch. With no exam that can run the record has no `exams_run`."""
    model, gone_on = record["model"], bool(record["exams_run"])

    def made(run_id: str) -> None:
        record.update(exams_run=run_id, left_out=exams.load_run(run_id)["left_out"])
        _save(record)

    if not gone_on:
        done = exams.latest(model, config)
        if done:
            note("%s ha già fatto queste prove (%s)." % (model, done))
            made(done)
    if not record["exams_run"]:
        _refuse_a_held_lab()
        note("Preparo le prove di %s." % model)
        files = exams.refresh(config, note)
        if files:
            record["commit"] = adopt._commit(trees.REPO_ROOT, files, EXAMS_SUBJECT)
            _save(record)
        ready, record["left_out"] = exams.usable(config)
        if not ready:
            return
        note("%s fa le prove, che durano ore: fino ad allora i lavori sul codice restano ai modelli di prima." % model)
        exams.start("local", None, config, note=note, budget_minutes=EXAMS_BUDGET_MINUTES, model=model, usable_only=True, made=made)
    _wait_for(batch.Batch.open(exams.load_run(record["exams_run"])["batch"]), gone_on)


def _job_of(dossier: batch.Batch | find.Find) -> str | None:
    """The job of the batch, or of the run, that runs now, None when none does."""
    for path in glob.glob(os.path.join(glob.escape(dossier.dir), "jobs", "*.json")):
        if jobs.current(path)["state"] == "running":
            return os.path.basename(path)[:-len(".json")]
    return None


def _wait_for(exam_batch: batch.Batch, gone_on: bool) -> None:
    """Wait until the batch of the exams is done; BrainError when it ends before that. It has a job of its own, which can outlive this one.

    A batch that has stopped is run again, once: when this run is gone on with and the batch had stopped before, or had been asked to; and when its pause was taken back and nobody runs it (`paused`, with no file
    `PAUSE`). A pause that is asked for while this waits stops the run too."""
    pause = os.path.join(exam_batch.dir, batch.PAUSE_FILE)
    jobs.set_status("waits for the exams, batch %s" % exam_batch.id)
    job = _job_of(exam_batch)
    again, resumed = gone_on and (job is None or os.path.exists(pause)), False
    while True:
        if job:
            jobs.wait(exam_batch.named(), job, math.inf, command="batch wait")
        elif batch._holder() == exam_batch.id:  # it runs in no job: somebody typed it
            _sleep(jobs.POLL_S)
        else:
            data = exam_batch.read()
            if data["state"] == "done":
                return
            paused = data["state"] == "paused"
            if resumed or not (again or (paused and not os.path.exists(pause))):
                raise BrainError("batch %s, the exams of the model, is %s%s" % (exam_batch.id, data["state"], ": %s" % data["why"] if data["why"] else ""),
                                 "sono in pausa" if paused else "il gruppo %s non è arrivato in fondo" % exam_batch.id)
            resumed = True
            _refuse_a_held_lab()
            batch.resume(exam_batch.id)
        job = _job_of(exam_batch)


def _score(graded: dict) -> str:
    return "%d %s su %d" % (graded["good"], "prova" if graded["good"] == 1 else "prove", graded["counted"])


def _give_the_kinds(record: dict, config: dict, note) -> None:
    """Take out of `local_models` each kind whose exams the model passed (`exams.passed_kinds`; `exams.judged_by` says whose exams judge a kind that has none), and close the run. When the brain is another one
    by now nothing is taken out: those kinds would go to a model that passed nothing."""
    model = record["model"]
    now = firemine_config.load(file_path=config["config_file"])
    brain, own = firemine_config.brain(now), drivers.local_models(now)
    graded = exams.passed_kinds(record["exams_run"]) if record["exams_run"] else {}
    judged = {kind: graded.get(exams.judged_by(kind), {"passed": False, "good": 0, "counted": 0}) for kind in drivers.KINDS}
    if brain == model:
        stay = {kind: local for kind, local in own.items() if not judged[kind]["passed"]}
        firemine_config.write(config["config_file"], {"overgear": {"local_models": {kind: stay.get(kind) for kind in own} if stay else None}})
        now = firemine_config.load(file_path=config["config_file"])
    record.update(state="done", why=None if brain == model else "il cervello è stato cambiato durante le prove: adesso è %s" % (brain or "nessuno"),
                  kinds={kind: {**judged[kind], "local": _model_of(kind, now)} for kind in drivers.KINDS})
    _save(record)
    if brain != model:
        note("Il cervello di overgear adesso è %s, scelto mentre %s faceva le prove: nessun tipo di lavoro cambia modello." % (brain or "nessuno", model))
        return
    for kind, each in record["kinds"].items():
        said = _score(each) if each["counted"] else "nessuna prova eseguibile"
        if each["local"] == model:
            note("%s: %s (%s%s)" % (kind, model, said, "" if each["passed"] else ", nessun altro modello locale"))
        else:
            note("%s: resta %s (%s)" % (kind, each["local"], said))


def _still(record: dict) -> str:
    """What is said of the brain when the model did not become it."""
    return "il cervello resta %s" % record["old"] if record["old"] else "overgear resta senza cervello"


def _stopped(record: dict, config: dict, error: Exception, check_only: bool, note) -> None:
    """Close the run on an error that judges nothing, with the words that go on with it or ask for it again. A refusal after a power-off names the flag that lets one start go (`powerlog.sentence`), and so do
    they."""
    note(str(error))
    flag = powerlog.FLAG + " " if powerlog.FLAG in str(error) else ""
    known = getattr(error, "why", None) or WHYS.get(getattr(error, "code", None))
    if isinstance(error, powerlog.LimitsError):
        known = "manca un limite contro gli spegnimenti"  # the line above says which one, and the way back
    why = "il PC si è spento da solo durante un lavoro come questo" if flag else known or "errore del programma (%s)" % error
    record.update(state="stopped", why=why)
    model, passed, brain = record["model"], bool(record["works"]) and record["works"]["passed"], firemine_config.brain(config)
    if not passed:
        record["old"] = brain
    _save(record)
    resume = "Per continuare: scripts/overgear %sbrain set --resume %s." % (flag, record["id"])
    if record["switched_at"] and brain != model:
        note("Le prove di %s si sono fermate (%s). Il cervello di overgear adesso è %s. %s" % (model, why, brain or "nessuno", resume))
    elif record["switched_at"]:
        note("Il cervello di overgear è %s, ma le sue prove si sono fermate (%s): i lavori sul codice restano ai modelli di prima. %s" % (model, why, resume))
    elif passed:
        note("%s ha superato la prova di funzionamento, ma %s (%s). %s" % (model, _still(record), why, resume))
    else:
        note("La prova di %s non è stata fatta (%s): %s. Riprova con scripts/overgear %sbrain %s %s." % (model, why, _still(record), flag, "check" if check_only else "set", model))


def run(brain_id: str, config: dict, note=print, check_only: bool = False) -> dict:
    """Make the run `brain_id`, or go on with it from where it is, and return its record: `done`, `kept` (the model failed the works check, and nothing changed) or `stopped` (`why` says what stopped it).
    With `check_only` it ends after the works check, and changes nothing either way. `config` is the launcher's configuration (`firemine.config.load`), `note` gets the sentences for the user, in Italian.

    It runs in this process, the job `brain-run` or an upgrade, whose `ANTHROPIC_*` variables are taken out first. A run that is over is returned as it is. BusyError while another one is under way. SIGTERM unwinds, and
    leaves the state that the run is gone on with from."""
    for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
        del os.environ[name]
    with jobs.sigterm_unwinds(), _only_one(brain_id):
        record = load(brain_id)
        if record["state"] in OVER:
            return record
        try:
            record.update(state="examining" if record["switched_at"] else "checking", why=None)
            _save(record)
            if not record["works"]:
                _check(record, config, note)
            model, works = record["model"], record["works"]
            if not works["passed"] or check_only:
                record.update(state="done" if works["passed"] else "kept", why=works["why"], old=firemine_config.brain(config))
                _save(record)
                failed = "non ha superato la prova di funzionamento (%s). Registro: %s." % (works["why"], works["log"])
                still = _still(record)
                if works["passed"]:
                    note("%s ha superato la prova di funzionamento: sa usare uno strumento. %s%s." % (model, still[0].upper(), still[1:]))
                elif record["old"] == model:
                    note("Il cervello resta %s, ma %s" % (model, failed))
                else:
                    note("%s%s: %s %s" % (still[0].upper(), still[1:], model, failed))
                return record
            if not record["switched_at"]:
                _switch(record, config, note)
            _examine(record, config, note)
            _give_the_kinds(record, config, note)
        except (*ERRORS, powerlog.PowerOffError) as error:
            _stopped(record, config, error, check_only, note)
        return record


# ------------------------------------------------------------------ commands

def _refuse_while_busy(own: str | None = None) -> None:
    """BusyError while another run or another work of the lab is under way, for a command that is about to start a job. `own` is the batch of the run's own exams, which is what the job waits for."""
    with _only_one():  # let go again at once: the job takes it
        pass
    _refuse_a_held_lab(own)


def _begin(brain_id: str, check_only: bool) -> int:
    dossier = _dossier(brain_id)
    jobs.announce(dossier, jobs.submit(dossier, ["brain-run", brain_id, *(["--check"] if check_only else [])]), command="brain wait")
    return 0


def _show() -> int:
    now = current(firemine_config.load())
    if now["model"] is None:
        print("Overgear non ha un cervello: sceglilo con scripts/overgear brain set <modello>.")
    elif now["there"]:
        print("Il cervello di overgear è %s." % now["model"])
    else:
        print("Il cervello di overgear è %s, ma il suo file non c'è più: scegline un altro con scripts/overgear brain set <modello>." % now["model"])
    for kind, each in now["kinds"].items():
        print("%s: %s (%s)" % (kind, each["model"], "%s, %s" % (_score(each), each["run"]) if each["run"] else "nessuna prova"))
    return 0


def _set(args) -> int:
    refuse_under_executor("brain set")
    config = firemine_config.load()
    if args.resume and args.model:
        raise BrainError("a run that is gone on with has its model: name a model or `--resume`, not both", "scegli un modello, oppure riprendi una prova")
    if args.resume:
        record = load(args.resume)
        if record["state"] in OVER:
            raise BrainError("brain run %s is over (%s): `scripts/overgear brain set <model>` begins a new one" % (args.resume, record["state"]), "questa prova è già finita")
        _refuse_while_busy(exams.load_run(record["exams_run"])["batch"] if record["exams_run"] else None)
        return _begin(args.resume, False)
    drivers.local_models(config)  # the switch would be refused, after the check
    model = resolve(" ".join(args.model) if args.model else None, config)
    _refuse_while_busy()
    return _begin(new(model, config), False)


def _cmd_brain(args) -> int:
    if args.brain_command == "set":
        return _set(args)
    if args.brain_command == "check":
        config = firemine_config.load()
        model = resolve(" ".join(args.model), config)
        _refuse_while_busy()
        return _begin(new(model, config), True)
    if args.brain_command == "wait":
        load(args.id)
        return jobs.wait(_dossier(args.id), args.job, args.max_minutes, command="brain wait")
    return _show()


def _cmd_brain_run(args) -> int:
    if not args.check:
        refuse_under_executor("brain set")
    state = run(args.id, firemine_config.load(), _say, args.check)["state"]
    return {"done": 0, "kept": KEPT_CODE}.get(state, 1)


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "brain", "the model that drives overgear: show it, try one, choose one", cli.guarded(_cmd_brain, ERRORS))
    actions = group.add_subparsers(dest="brain_command", metavar="ACTION")
    says = "its id, or a part of its id or name that only one registered model has"
    check = actions.add_parser("check", help="have a model drive a tool, and change nothing", description="Have a model drive a tool in a headless session, as a job. Nothing is changed.")
    check.add_argument("model", nargs="+", help=says)
    set_ = actions.add_parser("set", help="make a model the brain, once it has driven a tool",
                              description="Have a model drive a tool, make it the brain when it did, then give it the kinds of code job whose exams it passes. It runs as a job; a model that fails the first "
                                          "check changes nothing.")
    set_.add_argument("model", nargs="*", help=says + " (default: the model that was adopted last)")
    set_.add_argument("--resume", metavar="RUN", help="go on with a run that stopped (r1, r2, ...)")
    wait = actions.add_parser("wait", help="wait for the job of a run and print its log", description="Print the log of the job until it ends, and return its exit code.")
    wait.add_argument("id", help="the run: r1, r2, ...")
    wait.add_argument("job", help="the job: j1, j2, ...")
    wait.add_argument("--max-minutes", type=float, default=jobs.DEFAULT_MAX_MINUTES)
    run_ = cli.add_command(subparsers, "brain-run", "the job of `brain set` and `brain check`: check a model, switch to it, give it the kinds that it passes", cli.guarded(_cmd_brain_run, ERRORS))
    run_.add_argument("id")
    run_.add_argument("--check", action="store_true", help="end after the works check, and change nothing")
