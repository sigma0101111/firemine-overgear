"""`batch`: the runner that takes code jobs from a task to a verdict, turn by turn.

A batch is a list of code jobs (`overgear.code`) and, for some of them, a speed series to run once the job has passed. It is one directory,
`<lab>/batches/b<N>/` (`paths.lab_root()`): `BATCH.json` (below and in REFERENCE.md), `DIARIO.md` (the journal, as a campaign's) and `jobs/` (the
detached job that runs it). `batch run <id>` starts that job; the runner in it, `run`, alternates two kinds of turn on the one GPU of this machine:

- a **GPU turn**: the GPU lock and the launcher's reservation are taken once (`series.hold_gpu`), and every check that needs the GPU runs inside
  them, one after the other: the checks of the jobs that are `new` that need the GPU (on the unchanged base: a took-effect check must FAIL there, which is what
  makes it proof that a change took effect, and every other check must PASS there, or no variant could pass it; a job none of whose checks can fail is
  `refused`, and so is one with a check that cannot pass), the checks of the jobs that are `built`, but for those that wait for the series of their job (below), and every speed
  series that is waiting (`series.run(..., held=<the turn's reservation>)`: the series asks the launcher for nothing and takes no lock, because its caller holds both, and sees when the launcher drops the reservation).
  Before each check that runs (not for a result on the base that is already there), each series and each numerics the launcher is asked which model it serves: the reservation stopped the brain, so a brain that is loaded means
  that someone started it again, and then nothing runs, the turn ends and the batch is `stopped` (`BRAIN_LOADED`). After each check the launcher is asked whether it held the reservation to the end, before
  anything is recorded of it (`_Run.check_hold`): a check that shared the card with a model that a request loaded is made again by the next run;
- a **brain turn**, under the GPU lock alone: every job that is `ready` gets one attempt after the other, by the driver `code.next_driver` names, until something waits for a GPU turn and each has had one, or the turn has run `BRAIN_TURN_MINUTES` while a job is
  `built` and waits for its GPU checks: it ends before the next attempt, the GPU turn runs, and the attempts go on after it (a night that gave every job
  its attempt first could end with built jobs never checked). When that is `local` the launcher loads the
  model of the job's kind first (`drivers.brain`: the one of `config["overgear"]["local_models"]`, else the brain, `claude_code.model`; the batch's own `brain` for every kind, when it
  has one), by `launcher.load_model`: one request that names it, as Claude Code's first one does, so that the launcher's own switch stops another model, waits for a
  reservation or a benchmark, and starts it; a `claude` attempt needs no engine. A model that does not start (`BRAIN_FAULTS`) gives its turn, for the rest of the run, to the next one that drove a tool when it was
  checked (`brain.passed`), except in a batch that names its brain. A model whose sessions repeated themselves twice on a job (`code.worn_out`) gives it to the next one too, is asked last for the others for the rest of the run,
  and the job is `failed` when no other can take it. The jobs of the model that is loaded are attempted first (`_Run.take`). With `config["overgear"]["brain_options"]`
  the runner starts `claude_code.model` itself, with those options (`launcher.start_model`: a drafter that wins on code, say). At the end of the turn, before the lock is let go, it stops the model that it had the launcher
  load, with options or without (`_Run.release_brain`): whoever waits for the lock finds the card free, and the user's chat loads the model with the launcher's own options. The attempts that Claude makes
  are counted in `claude_used`, and past `claude_cap` (what `config["overgear"]["claude_attempts"]` allows one batch) no job gets another.

The work that needs no GPU is done outside a turn, between them, under the GPU lock too, because it takes every core and nothing may be measured beside it (`_Run.settle`, `_Run.alone`): the base variant of a job is built (`<lab>/variants/<id>`, shared by
the jobs of the same base) and the checks that do not need the GPU run on it, as in the turn (`_Run.precheck`; each distinct check runs once per build of the
base, `_Run.on_base`); a `driverless` job is built (`code.build_driverless`);
the checks of a job that has none that need the GPU run right after its attempt. A job's checks run together, because `code.record_checks`
takes the verdict of every one, but for those of its `late` when an entry of the batch asks for its numerics (`_Run.waits`): the operator test of a scouted commit takes four minutes of the card, on the base and on each
job, and most commits are not faster. The job passes without them and owes them (`code.owed`), and they run after its series (`_Run.run_owed`), on the base and then on the job, when that says `faster` on a workload and
`slower` on none (`says_faster`), before its numerics: one that fails there ends the job, its entry is `skipped`, and no numerics is made. A job whose series says anything else keeps owing them, and nothing is done with
a change that owes a check (`code.proved`). Each check is given the job's base variant (`{base_bin}` of `overgear.checks`, which is `{bin}` for a took-effect check that runs on the
base). A speed series is made (`make_speed_series`) when its code job is `passed`, and its entry is `skipped` when the
job ends any other way. A scouted commit (a job with `commits`) that passed is looked at once more before that (`_Run.leaves_out`): when all that it changes is shaders that the start of the series never runs
on this card, for a kind of card that it is not or for weights that no file of the start has (`reach.never_runs`), the entry is `skipped` with that reason and its series is not made, and the job is `refused` when it has no
entry of another kind. Whatever cannot be learned is a doubt, and a doubt is measured. A scouted commit that does not reach the compiled code at all, though the tree has all of it that the build compiles, is `failed` at its
first attempt, driverless or not: no session could make its check pass (`_Run.never_reaches`).

The order of an iteration: settle, then a GPU turn when there is work for one (every pending check that waits for no series before any series), else a brain turn when a job is `ready`; the batch is `done` when every job is
`passed`, `failed`, `refused` or `escaped` and every series is run or skipped. The time budget (`budget_minutes` of BATCH.json, counted from the start
of each `run`) is looked at before each unit of work (a check set, an attempt with the checks that follow it, a build, a series), never inside one: a series is not cut.
A session is bounded by it: it lasts at most `min(code.SESSION_TIMEOUT_S, what the budget has left)` (`session_seconds`), and none starts with less than `MIN_SESSION_S` left
(the batch stops, and the brain is not loaded for it). Whatever
stops the runner (the budget, a loaded brain, an error, SIGTERM) leaves the files as they are and the batch `stopped`, and a second `run` goes on from the
states of the jobs: a check set that was running is run again, an attempt that a kill left (`attempting`) is mended first (`code.recover`).

The user uses the GPU by day, so a batch gives it back when asked and keeps to the night when told (`pause`, `resume`, `window`). A watcher thread of the
runner (`_Run.watch`) looks every `PAUSE_POLL_S` for the file `PAUSE` in the batch's directory (`batch pause` writes it) and, when the configuration has a window
(`config["overgear"]["window"]`), for its end; on either it records the cause and signals the runner's main thread with SIGTERM, which `jobs.sigterm_unwinds`
turns into the unwinding that already stops everything the runner started (the session's group, a check, an arm's engine) and releases the reservation and the
lock. `go` then reads the cause: a pause leaves the batch `paused` (`PAUSED_CODE`), the end of the window leaves it `waiting` in the same process until the
next window opens, and the attempt whose session was stopped is `paused` and does not count against its driver (`code.attempt`'s `counts`). Outside the window no
unit of work starts, and no session starts in its last `MIN_SESSION_S` (it would be cut at the end and thrown away: `_Run.wait_for_window` with `session`). The time spent waiting is not taken from the budget (`waiting_s` of BATCH.json). A SIGTERM from anyone else has no cause and is what it was:
the batch is `stopped` and the process exits 143.

The runner measures, it is not driven: it removes every `ANTHROPIC_*` variable from its own environment first (a batch that the user starts from
`firemine claude` inherits the brain's), so that `handoff.refuse_own_driver` does not refuse a series on the model that is the brain. The sessions it
starts get their environment from `overgear.drivers`. One runner at a time in the lab: `<lab>/batches/RUN.lock` is held for the whole run, and holds the id of the
batch that runs (a second batch is refused with it; the adoption of a pin bump holds it too, with its own words, `bumpadopt.adopt`: the build script replaces the engine that a batch measures). The groups of what the runner starts for no attempt (a check, the build of a base variant) are in `RUNNING.json` of the batch
while they run (`_Run.tracked`), and a `run` stops the one an earlier, killed runner left (`_Run.stop_recorded`, first of all), as `code.recover` does for an attempt.

A speed entry (`speed_entry` makes one, for an exam, a scouted job, a family job or a job of the loop, `improve.speed_of`) is `{"code", "exam", "campaign", "sid", "old_variant", "spec", "numerics", "state"}`: when the job
`code` has passed, an A-B-B-A of the engine of the variant `old_variant` against the job's own (variant `code`) is made in the campaign `campaign` with the name `sid`, on the model and the workloads of
`spec`, and run in the next GPU turn (or in the same one). `state` is `waiting` (the job has not passed), `created` (the series exists, not finished),
`done` or `skipped` (the job did not pass, or failed a check that it owed after its series, or the series was refused, or it stopped for what no later turn changes: `why`; a series that stops for the state of the machine stops the batch and stays `created`)
or `screened` (one arm of the job's variant beside the base arms of an earlier series of the batch was better on no workload, so no series was run, and no verdict was given: `_Run.screened`). A series that was cut after some of its arms and is gone on with more than its rule `verdict.max_arm_gap_minutes` later has them put aside and runs all four again (`_Run.put_aside_stale`).

An entry with `"numerics": true` also gets the numerics of its variant (`overgear.numerics`: the KL and top-1 gate against the CPU reference) when its series is `done` and says
`faster` on a primary workload (`stats.PRIMARY_WORKLOADS`: `u2` or `u5`) or on a prompt reading (`stats.READ_SUFFIX`), as PROCEDURE.md's decision rule says, and `slower` on none (`_Run.run_numerics`); one with `"numerics": "always"` (a pin bump's final job: the pin moves the whole engine, so what the
series says is no reason to leave the numerics out) has them whenever its series is `done`, whatever it says. The plan `numerics-<code id>` of the entry's campaign, with the base `old_variant` and
the arm the job's variant, is made and run in the same GPU turn, inside the hold the turn took (`numerics.run(held=<the turn's reservation>)`; for strata-nemochonk the trial `<code id>` of `ncnumerics`), and the entry's `numerics` becomes the
record `{"state", "why", "dir"}`: `passed` (the gate passes), `failed` (it does not, or the run stopped: `why` says which) or `skipped` (it was not measured: the series
gave no reason to, the job did not pass a check that it owed, the plan was refused, or no series was run). Neither a failed nor a refused numerics stops the batch. A numerics that a kill, a pause or the end of
the budget left is still `true` (or `"always"`) on a `done` entry, and the next run goes on with it."""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timedelta
from datetime import time as clock_time

from firemine import config as firemine_config
from firemine import notice
from overgear import arms, checks, cli, code, drivers, explore, fsio, gate, handoff, hours, jobs, launcher, ncnumerics, numerics, paths, powerlog, reach, rules, same, series, seriesresult, stats, trees, variants
from overgear.campaign import Campaign, CampaignError
from overgear.common import now as _now, say as _say

BATCH_DIR = "batches"
BATCH_FILE, JOURNAL_FILE, RUN_LOCK, RUNNING_FILE = "BATCH.json", "DIARIO.md", "RUN.lock", "RUNNING.json"
# The file in a base variant's directory that holds what its checks did on it (`_Run.on_base`): one run of each distinct check per build of the base.
PRECHECK_FILE = "PRECHECK.json"
STATES = ("new", "running", "waiting", "paused", "done", "stopped")
SPEED_STATES = ("waiting", "created", "done", "skipped", "screened")
# The states of a speed entry that no series is run for any more.
ENDED = ("done", "skipped", "screened")
# The states of a job that nothing more is done to.
FINISHED = ("passed", "failed", "refused", "escaped")
DEFAULT_BUDGET_MINUTES = 480
# A brain turn that has run this long ends before its next attempt when a built job waits for its checks on the GPU.
BRAIN_TURN_MINUTES = 60
# No session starts with less of the budget than this left: it would be cut before it could do anything.
MIN_SESSION_S = 300.0
# The exit code of `batch run` when the batch stopped before every job was settled (the budget, a loaded brain): `batch run` again goes on.
STOPPED_CODE = 4
# The exit code of `batch run` when the batch was paused (`batch pause`): `batch resume` goes on.
PAUSED_CODE = 6
# The file in the batch's directory that `batch pause` writes and `batch resume` removes.
PAUSE_FILE = "PAUSE"
# How often the runner's watcher looks for the file and for the end of the window, and how often a batch outside its window looks at the clock again.
PAUSE_POLL_S = 5.0
WINDOW_POLL_S = 30.0
BRAIN_LOADED = "the brain is loaded during a GPU turn"
# The codes of a `launcher.LauncherError` that say that the model itself does not start (`_Run.cannot_start`), so that another takes its turn (`_Run.load_brain`). Any other is of the card, the launcher or the options.
BRAIN_FAULTS = ("launch_failed", "engine_not_runnable", "no_eligible_engine", "unknown_model")
# The code of the `launcher.LauncherError` that `launcher.check_held` raises when the launcher no longer holds the reservation of the turn.
RESERVATION_LOST = "reservation_lost"
# How the `why` of a batch begins whose run used its minutes (`out_of_minutes`): every other stop is something else.
MINUTES_ENDED = "the time budget of "
# Why the watcher stopped the runner.
_PAUSE, _WINDOW = "pause", "window"
_HHMM = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
# What asks the engine of a Vulkan build which card it sees, and computes nothing: the operator test prints a line for each card before it looks for the backend it was asked for, and ends when there is none of that name.
# It needs the card in so far as it must be the launcher's (`gpu`), and is no check of the job.
CARD_QUESTION = {"name": "matrix-cores", "argv": ["{bin}/test-backend-ops", "test", "-b", "none"], "gpu": True, "timeout_s": 120, "expect": {"exit": 1}}
# What keeps the runner from learning whether a start runs what a commit changed (`_Run.why_never`): a build or a model file that cannot be read, a start that would be refused. The job is then measured.
DOUBTS = (ValueError, OSError, arms.ArmError, gate.GateError)
# How a job's `why` begins when the runner refused it because the base variant is not there to try the checks on (the build of the base failed or
# timed out): a fact about the machine and the pin, not about the job's checks or its driver.
BASE_NOT_BUILT = "the base variant is not there to try the checks on: "
SPEED_KEYS = ("code", "exam", "campaign", "sid", "old_variant", "spec")
# The keys of a speed entry that may be absent: `numerics` (false) is true when the entry asks for the numerics of its variant after a series that is faster and not slower,
# `NUMERICS_ALWAYS` when it asks for them whatever the series says, and the runner's record of it once it is made (`numerics_record`); `no_numerics` is the sentence that says why the
# numerics of this variant would measure nothing (it changes only what the drafter reads: `ref_tool` scores the target model), which makes the runner skip them with it.
SPEED_OPTIONAL = ("numerics", "no_numerics")
NUMERICS_ALWAYS = "always"
SPEC_KEYS = ("model_id", "engine", "options", "config_patch", "workloads")
# What the series says when `max_start_failures` arms in a row did not get their engine started (`series._StartFailures`): the batch stops for it the first time, the state of the
# machine being a suspect, and skips the series the second time (`MAX_START_STOPS`): a variant whose engine does not start with the model, or a card that is broken, is not mended by a
# run of the batch, and the entries after it never ran.
START_FAILURE = "did not get their engine started"
MAX_START_STOPS = 2
_BATCH_ID = re.compile(r"b[0-9]+")


class BatchError(ValueError):
    pass


class _Stop(Exception):
    """The runner stops for a reason that is not an error: the batch is `stopped` with it and `run` returns `STOPPED_CODE`."""


def _clock() -> float:
    return time.monotonic()


def _wall() -> datetime:
    """The local time, naive: what the window is read against. A test replaces it."""
    return datetime.now()


def _epoch() -> float:
    """The time of the system clock in seconds since the epoch: what `series`'s `progress.json` records of each arm. A test replaces it."""
    return time.time()


def _sleep(seconds: float) -> None:
    """The wait of a batch outside its window. A test replaces it, with the clocks."""
    time.sleep(seconds)


# ------------------------------------------------------------------ the window

def window(config: dict) -> tuple[clock_time, clock_time] | None:
    """The hours in which a batch may work, `config["overgear"]["window"]` (`{"start": "HH:MM", "end": "HH:MM"}`, local time, 24 hours) as `(start, end)`,
    or None when the key is absent: the batch runs at any hour. The window is `start` up to, not including, `end`, and may span midnight (`22:00` to
    `07:00`). BatchError for what is not a window, and for one that starts where it ends."""
    given = drivers._section(config).get("window")
    if given is None:
        return None
    where = 'config["overgear"]["window"]'
    if not isinstance(given, dict):
        raise BatchError('%s is %r: it must be an object {"start": "HH:MM", "end": "HH:MM"}' % (where, given))
    if sorted(given) != ["end", "start"]:
        raise BatchError("%s needs the keys start and end, and no other (it has %s)" % (where, ", ".join(sorted(given)) or "none"))
    moments = []
    for key in ("start", "end"):
        text = given[key]
        if not isinstance(text, str) or not _HHMM.fullmatch(text):
            raise BatchError("%s: %s is %r: it must be a time of the day as HH:MM, 24 hours (07:30, 22:00)" % (where, key, text))
        moments.append(clock_time(int(text[:2]), int(text[3:])))
    if moments[0] == moments[1]:
        raise BatchError("%s starts where it ends (%s): a window is a span of the day, so give it two different times (for no window leave the key out)"
                         % (where, given["start"]))
    return moments[0], moments[1]


def in_window(span: tuple[clock_time, clock_time], moment: clock_time) -> bool:
    """Whether `moment` is inside the window `span` (`window`): from its start up to, not including, its end, across midnight when the end is the earlier."""
    start, end = span
    return start <= moment < end if start < end else moment >= start or moment < end


def _opens(span: tuple[clock_time, clock_time], now: datetime) -> datetime:
    """When the window `span` next opens after `now`."""
    today = datetime.combine(now.date(), span[0])
    return today if today > now else today + timedelta(days=1)


def _window_left(span: tuple[clock_time, clock_time], now: datetime) -> float:
    """The seconds from `now`, which is inside the window `span`, to the end of that window."""
    end = datetime.combine(now.date(), span[1])
    if end <= now:
        end += timedelta(days=1)
    return (end - now).total_seconds()


def _hours(span: tuple[clock_time, clock_time]) -> str:
    return "%s to %s" % (span[0].strftime("%H:%M"), span[1].strftime("%H:%M"))


# ------------------------------------------------------------------ the dossier

def batch_root() -> str:
    return os.path.join(paths.lab_root(), BATCH_DIR)


class Batch:
    """The dossier of a batch, with what `jobs.submit` and `jobs.wait` ask of a campaign: `dir` (its jobs are in `jobs/`), `state["slug"]` (its name:
    `lab-batch-<id>`, which no campaign has), `add_job` and `journal`; `read` and `write` are `BATCH.json`."""

    def __init__(self, directory: str):
        self.dir = os.path.abspath(directory)
        self.id = os.path.basename(self.dir)
        self.state = {"slug": "lab-batch-%s" % self.id, "invariants": {"model": None}}

    @classmethod
    def open(cls, batch_id: str) -> Batch:
        """The batch `batch_id`: BatchError when there is none."""
        if not isinstance(batch_id, str) or not _BATCH_ID.fullmatch(batch_id):
            raise BatchError("no batch %r (the ids look like b1, b2, ...)" % (batch_id,))
        found = cls(os.path.join(batch_root(), batch_id))
        if not os.path.isfile(os.path.join(found.dir, BATCH_FILE)):
            raise BatchError("no batch %s (%s does not exist)" % (batch_id, os.path.join(found.dir, BATCH_FILE)))
        return found

    def add_job(self, job_id: str) -> None:
        """A campaign lists its jobs in `stato.json`; a batch's are the files of `jobs/`, so there is nothing to list."""

    def journal(self, kind: str, text: str) -> None:
        """Append `## <ISO time> <kind>` and `text` to `DIARIO.md`, as a campaign's journal does."""
        with open(os.path.join(self.dir, JOURNAL_FILE), "a", encoding="utf-8") as stream:
            stream.write("## %s %s\n%s\n" % (_now(), kind, text.rstrip("\n")))

    def read(self) -> dict:
        path = os.path.join(self.dir, BATCH_FILE)
        try:
            with open(path, encoding="utf-8") as stream:
                data = json.load(stream)
        except (OSError, ValueError) as error:
            raise BatchError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None
        if not isinstance(data, dict) or data.get("id") != self.id:
            raise BatchError("%s is not the record of batch %s" % (path, self.id))
        return data

    def write(self, data: dict) -> None:
        fsio.write_json(os.path.join(self.dir, BATCH_FILE), data)

    def named(self) -> types.SimpleNamespace:
        """The dossier as `jobs.wait` and `jobs.announce` print it into the command that waits (`scripts/overgear batch wait <id> <job>`): the id, not
        the slug."""
        return types.SimpleNamespace(dir=self.dir, state={"slug": self.id})


def _make_batch_dir() -> str:
    """A new `<lab>/batches/b<N>` (the next number after the highest), made under a lock so that two calls never get the same one."""
    root = batch_root()
    os.makedirs(root, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        numbers = [int(name[1:]) for name in os.listdir(root) if _BATCH_ID.fullmatch(name)]
        directory = os.path.join(root, "b%d" % (max(numbers, default=0) + 1))
        os.mkdir(directory)
        return directory
    finally:
        os.close(fd)


# ------------------------------------------------------------------ the speed series

def _speed_arms(entry: dict) -> tuple:
    """(the two arms, the compare list) of a speed entry's A-B-B-A: `old` runs the engine of `old_variant` (null: the pinned engine), `new` the engine
    of the job's own variant (its id is the job's)."""
    spec = entry["spec"]

    def arm(name: str, variant: str | None) -> arms.ArmSpec:
        return arms.ArmSpec(name=name, model_id=spec["model_id"], engine=spec["engine"], options=copy.deepcopy(spec["options"]), extra_argv=[], env={},
                            workloads=list(spec["workloads"]), config_patch=copy.deepcopy(spec["config_patch"]), variant=variant)

    return [arm("old", entry["old_variant"]), arm("new", entry["code"])], [{"old": ["old"], "new": ["new"], "workloads": list(spec["workloads"])}]


def speed_entry(code_id: str, campaign: str, sid: str, old_variant: str | None, model_id: str, engine: str, options: dict, workloads: list[str],
                exam: str | None = None, config_patch: dict | None = None, numerics: bool | str = False, no_numerics: str | None = None) -> dict:
    """The speed entry of a code job (`SPEED_KEYS` and `SPEED_OPTIONAL`; `new` makes it `waiting`): the A-B-B-A of the engine of `old_variant` (None: the pinned
    engine) against the job's own, on the model `model_id` and the engine `engine` with the start `options` (the context is the campaign's, so the caller
    names it in `max_context`) and the `workloads`, in the campaign `campaign` as the series `sid`. `exam` is the id of the exam the job answers
    (None for a job that is none), `config_patch` the arms' patch of the launcher's configuration and `numerics` whether the variant also gets its numerics: `True` when its
    series is faster and not slower, `NUMERICS_ALWAYS` whatever the series says, `False` never (the module's docstring). `no_numerics` is why the numerics of this variant
    would measure nothing (a sentence; the caller knows the files the change touches): the runner skips them with it, whatever `numerics` says. The entry keeps copies of what it is given."""
    entry = {"code": code_id, "exam": exam, "campaign": campaign, "sid": sid, "old_variant": old_variant,
             "spec": {"model_id": model_id, "engine": engine, "options": copy.deepcopy(options), "config_patch": copy.deepcopy(config_patch), "workloads": list(workloads)},
             "numerics": numerics}
    if no_numerics is not None:
        entry["no_numerics"] = no_numerics
    return entry


def entries_of(code_id: str) -> list[dict]:
    """The speed entries of a code job in every batch of the lab, the oldest batch first, each as BATCH.json has it with the batch's id under `batch`."""
    root = batch_root()
    found = sorted((name for name in os.listdir(root) if _BATCH_ID.fullmatch(name)), key=lambda name: int(name[1:])) if os.path.isdir(root) else []
    return [{**entry, "batch": name} for name in found if os.path.isfile(os.path.join(root, name, "BATCH.json"))  # one that `new` is making has none yet
            for entry in Batch.open(name).read()["speed"] if entry["code"] == code_id]


def numerics_name(entry: dict) -> str:
    """The name of the entry's numerics plan in its campaign (`numerics.write_plan`'s `name`): `numerics-<code id>`."""
    return "numerics-%s" % entry["code"]


def numerics_dir(entry: dict) -> str:
    """The directory of the entry's numerics: the plan `numerics_name` of its campaign, or the trial that is named after the job of `ncnumerics`, the check of strata-nemochonk."""
    campaign_dir = os.path.join(paths.campaign_root(), entry["campaign"])
    return ncnumerics.directory_of(campaign_dir, entry["code"]) if entry["spec"]["engine"] == ncnumerics.ENGINE else os.path.join(campaign_dir, numerics_name(entry))


def numerics_record(entry: dict, state: str, why: str | None) -> dict:
    """What an entry's `numerics` becomes once it is made: `{"state": "passed" | "failed" | "skipped", "why": the reason or None, "dir": the plan's directory}`
    (`dir` is where its files are or would be: a numerics that was skipped before its plan has none)."""
    return {"state": state, "why": why, "dir": numerics_dir(entry)}


def numerics_arms(entry: dict) -> tuple:
    """(base, arm): the `ArmSpec`s of the entry's numerics. `base` (named `base`) runs the entry's `old_variant` (None: the pinned build), the same variant the series'
    `old` arm runs, and `arm` (named after the job) the job's own variant; both on the series' model, engine, options and `config_patch`, with the placeholder workloads
    that numerics takes (it runs none)."""
    (old, new), _ = _speed_arms(entry)
    return (dataclasses.replace(old, name="base", workloads=list(numerics.PLACEHOLDER_WORKLOADS)),
            dataclasses.replace(new, name=entry["code"], workloads=list(numerics.PLACEHOLDER_WORKLOADS)))


def make_speed_series(entry: dict) -> None:
    """Make the A-B-B-A of a speed entry, in the entry's campaign under the entry's `sid` (`series.create`, the default rules). The entry's code job
    must be `passed`: BatchError otherwise, with nothing made. The state of the entry is the caller's."""
    state = code.load(entry["code"])["state"]
    if state != "passed":
        raise BatchError("the speed series %s of job %s cannot be made: the job is %s, not passed" % (entry["sid"], entry["code"], state))
    campaign = Campaign.open(paths.campaign_root(), entry["campaign"])
    arm_list, compare = _speed_arms(entry)
    series.create(campaign, entry["sid"], "abba", arm_list, compare, {})


def _check_speed(entry, codes: list[str], taken: set) -> dict:
    """The speed entry, validated, as BATCH.json keeps it (`state` waiting): BatchError for what the batch cannot be made of, and for what
    `series.check` would refuse of its series when it is made."""
    if not isinstance(entry, dict):
        raise BatchError("a speed entry is a dict, not %s" % type(entry).__name__)
    unknown = sorted(set(entry) - set(SPEED_KEYS) - set(SPEED_OPTIONAL))
    if unknown:
        raise BatchError("speed entry %r: unknown key %s (the keys are %s, and optionally %s)" % (entry.get("sid"), ", ".join(unknown), ", ".join(SPEED_KEYS),
                                                                                             ", ".join(SPEED_OPTIONAL)))
    missing = [key for key in SPEED_KEYS if key not in entry]
    if missing:
        raise BatchError("speed entry %r: needs the keys %s" % (entry.get("sid"), ", ".join(missing)))
    where = "speed entry %r" % (entry["sid"],)
    if entry["code"] not in codes:
        raise BatchError("%s: its code job %r is not one of the batch's (%s)" % (where, entry["code"], ", ".join(codes)))
    for key in ("campaign", "sid"):
        if not isinstance(entry[key], str) or not entry[key]:
            raise BatchError("%s: %s must be a non-empty string" % (where, key))
    for key in ("exam", "old_variant"):
        if entry[key] is not None and not isinstance(entry[key], str):
            raise BatchError("%s: %s must be a string or null" % (where, key))
    spec = entry["spec"]
    if not isinstance(spec, dict) or sorted(spec) != sorted(SPEC_KEYS):
        raise BatchError("%s: spec must be an object with the keys %s" % (where, ", ".join(SPEC_KEYS)))
    for key in ("model_id", "engine"):
        if not isinstance(spec[key], str) or not spec[key]:
            raise BatchError("%s: spec.%s must be a non-empty string" % (where, key))
    if not isinstance(spec["options"], dict) or not isinstance(spec["config_patch"], (dict, type(None))):
        raise BatchError("%s: spec.options must be an object and spec.config_patch an object or null" % where)
    if not isinstance(spec["workloads"], list) or not spec["workloads"] or not all(isinstance(name, str) for name in spec["workloads"]):
        raise BatchError("%s: spec.workloads must be a non-empty list of workload names" % where)
    asked = entry.get("numerics", False)
    if not (isinstance(asked, bool) or asked == NUMERICS_ALWAYS):  # a record of the runner is not what a batch is made with
        raise BatchError('%s: numerics must be true, false or "%s", not %r' % (where, NUMERICS_ALWAYS, asked))
    if "no_numerics" in entry and not (isinstance(entry["no_numerics"], str) and entry["no_numerics"].strip()):
        raise BatchError("%s: no_numerics must be a sentence that says why the numerics would measure nothing, not %r" % (where, entry["no_numerics"]))
    if (entry["campaign"], entry["sid"]) in taken:
        raise BatchError("%s: campaign %s has this series name twice in the batch" % (where, entry["campaign"]))
    taken.add((entry["campaign"], entry["sid"]))
    campaign = Campaign.open(paths.campaign_root(), entry["campaign"])  # CampaignError for one that does not exist
    if not drivers.startable(firemine_config.load(), spec["model_id"]):
        raise BatchError("%s: %s is no registered model whose file is on the disk; `scripts/firemine models` lists them" % (where, spec["model_id"]))
    arm_list, compare = _speed_arms(entry)
    series.check(campaign, entry["sid"], "abba", arm_list, compare)
    return {**copy.deepcopy(entry), "numerics": entry.get("numerics", False), "state": "waiting", "why": None}


def refusal(code_id: str, entry: dict) -> str | None:
    """The sentence with which `new` refuses the speed entry in a batch of the job `code_id` alone, None when it takes it. Nothing is made: `new` is all or nothing, and who has many jobs asks first."""
    try:
        _check_speed(entry, [code_id], set())
    except ERRORS as error:
        return str(error)
    return None


def check_budget(budget_minutes) -> None:
    """BatchError unless `budget_minutes` is a whole number of minutes, 1 or more (a bool is not one)."""
    if isinstance(budget_minutes, bool) or not isinstance(budget_minutes, int) or budget_minutes < 1:
        raise BatchError("the time budget is a whole number of minutes, 1 or more, not %r" % (budget_minutes,))


def new(codes: list[str], speed: list[dict], budget_minutes: int, claude_attempts: int | None = None, brain: str | None = None) -> str:
    """Make a batch of the code jobs `codes` and return its id, `b<N>`. `speed` is the list of its speed entries (`SPEED_KEYS`, in the module's
    docstring), `budget_minutes` the time one `run` may take, `claude_attempts` how many attempts Claude may make in the whole batch (None:
    `config["overgear"]["claude_attempts"]` of firemine's configuration, else the default 2), `brain` the registered model that every `local` session of the
    batch runs on, whatever the configuration names when it runs (None: the configuration's, by the job's kind). Everything is checked first, so that a refused batch
    leaves nothing: a job that does not exist (`code.CodeError`), a repeated one, an entry whose series the campaign would refuse, a brain that cannot be started."""
    if not isinstance(codes, list) or not codes or not all(isinstance(each, str) for each in codes):
        raise BatchError("a batch needs a list of code job ids, not %r" % (codes,))
    if len(set(codes)) != len(codes):
        raise BatchError("a code job is named twice in %s" % ", ".join(codes))
    for code_id in codes:
        code.load(code_id)
    check_budget(budget_minutes)
    if claude_attempts is None:
        claude_attempts = drivers.claude_attempts(firemine_config.load())
    elif isinstance(claude_attempts, bool) or not isinstance(claude_attempts, int) or claude_attempts < 0:
        raise BatchError("the attempts Claude may make are a whole number, 0 or more, not %r" % (claude_attempts,))
    if brain is not None and not drivers.startable(firemine_config.load(), brain):
        raise BatchError("the brain %s is no registered model whose file is on the disk; `scripts/firemine models` lists them" % brain)
    taken: set = set()
    entries = [_check_speed(entry, codes, taken) for entry in speed]
    directory = _make_batch_dir()
    batch = Batch(directory)
    batch.write({"id": batch.id, "created": _now(), "codes": list(codes), "speed": entries, "budget_minutes": budget_minutes, "brain": brain, "claude_cap": claude_attempts,
                 "claude_used": 0, "turns": [], "waiting_s": 0.0, "state": "new", "why": None})
    batch.journal("created", "batch %s: %d code jobs (%s), %d speed series, %d minutes, Claude may make %d attempts%s"
                  % (batch.id, len(codes), " ".join(codes), len(entries), budget_minutes, claude_attempts, ", the brain is %s" % brain if brain else ""))
    return batch.id


def out_of_minutes(data: dict) -> bool:
    """Whether the batch (its BATCH.json) stopped because the minutes of its run ended, and not for a check that did not finish on the base, a card that is not free or a model that somebody loaded."""
    return data["state"] == "stopped" and (data["why"] or "").startswith(MINUTES_ENDED)


# ------------------------------------------------------------------ the runner

def holder_words(running: str) -> str:
    """How the holder of the lab's `RUN.lock` is named in a sentence, from what it wrote in the file: a batch's id as `batch <id>`, any other words as they are (a pin bump's
    adoption holds the lock too), and a holder that wrote nothing as `another batch`."""
    if not running:
        return "another batch"
    return "batch " + running if _BATCH_ID.fullmatch(running) else running


def _look_at(running: str) -> str:
    """The pointer that follows the name of a holder that is a batch (the other holders have no dossier of the lab's to look at)."""
    return " (look at `scripts/overgear batch show %s`)" % running if _BATCH_ID.fullmatch(running) else ""


@contextlib.contextmanager
def hold_lab(holder: str, refusal):
    """Hold the lab's `RUN.lock` (`<lab>/batches/RUN.lock`) for the body of the `with`, with `holder` written in it (a batch's id, or the words that name what else holds the lab), or
    raise `refusal(running)` (an exception) when another process holds it, `running` being the words that holder wrote. The lab runs one holder at a time: two batch runners
    would make two attempts on one job, or take the one GPU and the one launcher in turns that cut into each other, and the build script of a pin bump's adoption replaces the engine
    that a runner measures. The system lets the lock go when the process ends, a kill included, and a process that the holder starts does not keep it (the file is not inherited)."""
    os.makedirs(batch_root(), exist_ok=True)
    with open(os.path.join(batch_root(), RUN_LOCK), "a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            raise refusal(handle.read().strip()) from None
        handle.seek(0)
        handle.truncate()
        handle.write(holder)
        handle.flush()
        yield


def _one_runner(batch: Batch):
    """Hold the lab's `RUN.lock` for the body of the `with` (`hold_lab`, which holds the id of the batch that runs), or raise BatchError when another process holds it: the lab runs one
    batch at a time."""
    return hold_lab(batch.id, lambda running: BatchError(
        "%s is being run by another process: the lab runs one batch at a time, so batch %s waits for it%s" % (holder_words(running), batch.id, _look_at(running))))


def _check_key(check: dict) -> str:
    """The sha256 of the check as `checks.validate` returns it (its canonical JSON: sorted keys, no spaces): what a result on the base is filed under.
    Everything that changes what runs is in it (the name too, which is the log's and `{out}`'s); the placeholders are the check's as written, not
    filled, because `{out}` is a directory of the job that runs it."""
    return hashlib.sha256(json.dumps(check, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _read_prechecks(path: str, build: dict) -> dict:
    """The results `PRECHECK.json` holds for this build of the base (`_check_key` -> what `checks.run` gave): none when the file is not there, is not a
    record of this build (`sha256` and `built` of the base's `VARIANT.json`) or cannot be read. It is a cache: what it cannot give is run again."""
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        if data["build"] == build and isinstance(data["results"], dict):
            return data["results"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}


def asks_numerics(entry: dict) -> bool:
    """Whether the entry asks for its numerics and has not got them: `numerics` is `true` or `NUMERICS_ALWAYS`, not `false` and not a record."""
    return entry.get("numerics") is True or entry.get("numerics") == NUMERICS_ALWAYS


def series_words(entry: dict) -> dict[str, str]:
    """The word of each cell of the entry's series, by its workload, without its parenthesis (as in `not evaluated (...)`). BatchError when its RESULT.json cannot be read."""
    path = os.path.join(paths.campaign_root(), entry["campaign"], "series", entry["sid"], "RESULT.json")
    try:
        with open(path, encoding="utf-8") as stream:
            cells = json.load(stream)["compare"][0]
        return {name: str(cell["word"]).split(" (")[0] for name, cell in cells.items()}
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise BatchError("the series has no readable RESULT.json (%s: %s)" % (path, getattr(error, "strerror", None) or error)) from None


def series_problem(entry: dict) -> str | None:
    """Why the series of the entry does not keep the change of its job, None when it does: its RESULT.json says `faster` on a primary workload
    (`stats.PRIMARY_WORKLOADS`) or on a prompt reading (a `<workload>.read` cell) and `slower` on none. A `faster` on another
    workload alone (`w4`'s decode, the brain's own requests) is no reason: the decision rule keeps a change for `u2`, `u5` or a reading. The words are those of every cell of the entry (`series_words`), `stats.decision_problem` decides."""
    try:
        return stats.decision_problem(series_words(entry))
    except BatchError as error:
        return str(error)


def says_faster(entry: dict) -> bool:
    """Whether the series of the entry says `faster` on some workload, `w4` alone included, and `slower` on none: the pages call its job faster then, so the checks that it owes are run, whether or not the
    decision rule keeps the change (`series_problem`)."""
    try:
        words = series_words(entry).values()
    except BatchError:
        return False
    return stats.FASTER in words and stats.SLOWER not in words


def _numerics_due(entry: dict) -> bool:
    """Whether the entry's numerics is still to be made: its series is run (`done`) and the entry still asks for it (`asks_numerics`)."""
    return entry["state"] == "done" and asks_numerics(entry)


def _numerics_text(entry: dict) -> str:
    """What `describe` adds to the line of an entry about its numerics: `; numerics <state>[: <why>]` for a record, `; numerics not run yet` for one that is due."""
    found = entry.get("numerics")
    if isinstance(found, dict):
        return "; numerics %s%s" % (found["state"], ": " + found["why"] if found["why"] else "")
    return "; numerics not run yet" if _numerics_due(entry) else ""


def _its_own_engine_failed(directory: str) -> bool:
    """Whether the arms of the A-B-B-A in `directory` whose engine never became ready (`_never_started`) are all of the variant that is judged, and none of the base's: the card started the base's engine, so it may be
    the variant that does not start."""
    try:
        with open(os.path.join(directory, "SERIES.json"), encoding="utf-8") as stream:
            compared = json.load(stream)["compare"][0]
        failed = {side: [name for name in compared[side] if _never_started(directory, name)] for side in ("old", "new")}
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return False
    return bool(failed["new"]) and not failed["old"]


def _never_started(directory: str, name: str) -> bool:
    """Whether the arm `name` of the series in `directory` is one whose engine never became ready (`arms.engine_start_failed` of the `failed` of its `arm.json`): it ran nothing, so it
    is not an arm of the comparison that can have been run too long ago."""
    try:
        with open(os.path.join(directory, "arms", name, "arm.json"), encoding="utf-8") as stream:
            return arms.engine_start_failed(json.load(stream).get("failed"))
    except (OSError, ValueError, AttributeError):
        return False


def stale_arms(directory: str, now: float) -> tuple[list[str], str] | None:
    """(the names of the arms that ran, why they are no use) for the A-B-B-A of `directory` (a `<campaign>/series/<sid>`) that was cut after some of its arms, when `now` (seconds
    since the epoch) is more than the series' rule `verdict.max_arm_gap_minutes` (the frozen `RULES.json`, as the verdict's own cell reads it: `rules.check`) after the last of them
    ended, or two of them ran that far apart; None for any other series: a sweep, one that has run all its arms or none, one whose arms are close to each other and to `now`. An arm
    counts when its `arm.json` is there (`progress.json` lists it, or the process ended between the two: its times are then those of the file, `series._times`); its times are `progress.json`'s `timing`
    (`{"start", "end"}`, seconds since the epoch). OSError, ValueError (`rules.RulesError` is one: the rules changed after the first arm) , KeyError or TypeError for files that cannot be read. An arm whose engine never started (`_never_started`) has not run: it is not counted, neither for the gaps nor to put aside (a series whose arms cannot
    start stops at `max_start_failures` and is gone on with from its files, and arms that were put aside with the ones that ran were run again, did not start again, and stopped it
    again, with no end). An arm that is still to be run again after a disturbance (`series.run_again`) has not run either: its only run is in `disturbed/`, or was on its way there, whatever `progress.json` lists, or
    it is that of the last arm, which `series.resume` puts aside first (`series.due_again`). So the series that lacks nothing but the second run of its last arm is one that was cut. Such an arm is named with those
    that ran, because its run is of their comparison, and the time that the run took is no wait (`seriesresult.at_work`)."""
    with open(os.path.join(directory, "SERIES.json"), encoding="utf-8") as stream:
        found = json.load(stream)
    if found["kind"] != "abba":
        return None
    with open(os.path.join(directory, "progress.json"), encoding="utf-8") as stream:
        progress = json.load(stream)
    arm_dirs = {name: os.path.join(directory, "arms", name) for name in found["order"]}
    have = [name for name, arm_dir in arm_dirs.items() if os.path.isfile(os.path.join(arm_dir, "arm.json"))]

    def when(name: str) -> tuple[float, float]:
        timing = progress.get("timing", {}).get(name)
        path = os.path.join(arm_dirs[name], "arm.json")
        return (timing["start"], timing["end"]) if isinstance(timing, dict) else series._times(path, series._read(path))

    first_runs = {name: (record["start"], record["end"]) for name, arm_dir in arm_dirs.items() if (record := arms.kept_disturbed(arm_dir))}
    again = [name for name in first_runs if name not in have or not os.path.isfile(os.path.join(arm_dirs[name], arms.DISTURBED_DIR, "arm.json"))]  # `arm.json` is moved last: until then it is the first run's
    ran = [name for name in found["order"] if name not in again and (name in have or name in progress.get("finished", [])) and not _never_started(directory, name)]
    if not ran:
        return None
    frozen = rules.check(os.path.join(directory, "RULES.json"))
    last = have[-1] if have else None
    if last in ran and series.due_again(arm_dirs[last], series._read(os.path.join(arm_dirs[last], "arm.json")), progress.get("disturbed", {}).get(last), frozen):
        ran.remove(last)
        again.append(last)
        first_runs[last] = when(last)
    if not ran or len(ran) == len(found["order"]):
        return None
    moments = seriesresult.at_work([(*when(name), name) for name in ran], [(*times, "the first run of %s" % name) for name, times in first_runs.items()])
    gaps = [(later[0] - earlier[1], "%s and %s ran %d minutes apart" % (earlier[2], later[2], (later[0] - earlier[1]) // 60)) for earlier, later in zip(moments, moments[1:])]
    last = max(end for _, end, _ in moments)
    gaps.append((now - last, "the last arm that ran ended %d minutes ago" % ((now - last) // 60)))
    longest = max(gaps, key=lambda gap: gap[0])
    limit = frozen["verdict"]["max_arm_gap_minutes"]
    if longest[0] <= limit * 60:
        return None
    names = [name for name in found["order"] if name in ran or name in again]
    return names, "an A-B-B-A is one back-to-back comparison, and %s, more than the %d minutes it may wait" % (longest[1], limit)


class _Run:
    """One `run` of a batch: its state, its configuration and its clock."""

    def __init__(self, batch: Batch, config: dict, root: str, note, runner):
        self.data = batch.read()
        if self.data.get("brain"):  # a batch that was made before there was the key has none
            config = drivers.with_brain(config, self.data["brain"])
        self.batch, self.config, self.root, self.note, self.runner = batch, config, root, note, runner
        self.url = launcher.launcher_url(config)
        self.api_key = config.get("api_key")
        self.deadline = 0.0
        self.in_attempt = False  # an attempt is one unit with the checks that follow it: the budget is not looked at between them
        self.span = window(config)  # BatchError for a window that is none, before the run does anything
        self.brain_options = drivers.brain_options(config)  # DriverError for options that are not an object, likewise
        drivers.local_models(config)  # and for one that names a kind there is not: `drivers.brain` would say so at the first brain turn, hours later
        # `ours`: the models that this brain turn had the launcher load, with `brain_options` or without, one of which may be up: `release_brain` stops it. With a start it is the turn's when the launcher accepts it, not before.
        # `started` is the brain when it is up with `brain_options`, and `unapplied` whether this turn said that it used a brain without them.
        self.ours: set[str] = set()
        self.started: str | None = None
        self.unapplied = False
        self.unable: dict[str, str] = {}  # the models that did not start in this run, each with the launcher's words: none is asked for again (`brains`)
        self.worn: set[str] = set()  # the models that a job was taken from in this run because they repeated themselves on it (`code.worn_out`): the others are asked first
        # The reservation that the GPU turn in progress holds (`series.hold_gpu` yields it; None between turns, and when there is no launcher): what the series and the numerics
        # of the turn are handed (`held`), and what `held` asks between the steps whether the launcher still holds (`launcher.check_held`).
        self.hold: launcher.Hold | None = None
        # The watcher (`watch`): `cause` is why it, or `stop_if_paused`, stopped the runner (None: nobody did); `waiting` is true while the runner looks
        # at the window itself; `guard` makes the recording of a cause and its signal, and the end of the watcher, one step each; `over` ends the watcher.
        self.cause: str | None = None
        self.waiting = False
        self.guard = threading.RLock()
        self.over = threading.Event()
        self.watcher: threading.Thread | None = None
        self.thread = 0  # the runner's own thread, which the watcher signals

    # ---- the file, the journal, the budget

    def save(self) -> None:
        self.batch.write(self.data)

    def say(self, text: str) -> None:
        self.note("batch %s: %s" % (self.batch.id, text))

    def journal(self, text: str) -> None:
        self.batch.journal("batch", text)
        self.say(text)

    def check_budget(self) -> None:
        if not self.in_attempt and _clock() >= self.deadline:
            raise _Stop(MINUTES_ENDED + "%d minutes is used" % self.data["budget_minutes"])

    # ---- the user's pause and the window

    def pause_file(self) -> str:
        return os.path.join(self.batch.dir, PAUSE_FILE)

    def request(self, cause: str) -> bool:
        """Record why the runner is to stop, unless a cause is recorded already (a signal for it is on its way); whether this call recorded it."""
        with self.guard:
            if self.over.is_set() or self.cause is not None:
                return False
            self.cause = cause
            return True

    def asked(self) -> str | None:
        """What stops the runner now: the `PAUSE` file, or the end of the window. While the runner waits for the window (`waiting`) it looks at the window
        itself, so only a pause counts then."""
        if os.path.exists(self.pause_file()):
            return _PAUSE
        if self.span is not None and not self.waiting and not in_window(self.span, _wall().time()):
            return _WINDOW
        return None

    def watch(self) -> None:
        """The watcher thread: every `PAUSE_POLL_S`, when the runner is to stop (`asked`), record the cause and signal the runner's main thread with SIGTERM,
        which `jobs.sigterm_unwinds` turns into a SystemExit in it, so that the unwinding of a SIGTERM stops the session, the check or the arm's engine,
        and lets the reservation and the lock go. The signal goes to the thread, not to the process, so that a call that blocks in it (a wait for a child, a
        read from an engine) is interrupted. One signal for one cause: nothing more is sent until `go` has taken the cause.

        The watcher blocks SIGTERM in its own thread: a SIGTERM that someone sends to the process (the user, a shutdown) must be delivered to the main
        thread, whose blocking call it interrupts, and the kernel may give a signal that is addressed to the process to any thread that does not block it.
        Nothing the watcher meets ends it: an error in a look is journaled once and the next look is made (a signal that could not be sent is not taken as
        sent), because a batch whose watcher is gone would run on with no pause and no window."""
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        told: set = set()
        while not self.over.wait(PAUSE_POLL_S):
            try:
                with self.guard:  # the cause and its signal are one step: `stop_watching` and the handler in `go` see both or neither
                    cause = self.asked()
                    if cause is not None and self.request(cause):
                        try:
                            signal.pthread_kill(self.thread, signal.SIGTERM)
                        except BaseException:
                            self.cause = None  # nothing was sent: the next look asks again
                            raise
            except Exception as error:
                text = "%s: %s" % (type(error).__name__, error)
                if text not in told:
                    told.add(text)
                    try:
                        self.journal("the watcher could not look for a pause or for the window's end (%s): it looks again in %g s" % (text, PAUSE_POLL_S))
                    except Exception:
                        pass  # the journal is advice here; the next look is what matters

    def check_watcher(self) -> None:
        """BatchError when the watcher thread has ended (it ends only on a bug): the batch stops with that `why` instead of running on with no pause and
        no window to enforce."""
        if not self.watcher.is_alive():
            raise BatchError("the batch's watcher thread has ended: nothing would stop the batch when the user pauses it or its window ends, so it stops here")

    def stop_watching(self) -> None:
        """The watcher sends nothing from now on, and has ended: the last thing a run does before it writes how it ended."""
        with self.guard:
            self.over.set()
        if self.watcher is not None:
            self.watcher.join(PAUSE_POLL_S + 5)

    def stop_if_paused(self) -> None:
        """Between two units of work the runner does not wait for the watcher: a `PAUSE` file that is there stops it now, the way the watcher's signal
        would (a SystemExit with the cause recorded), so that a batch that is paused before it starts does nothing."""
        if os.path.exists(self.pause_file()) and self.request(_PAUSE):
            raise SystemExit(jobs.TERM_CODE)

    def window_open(self, session: bool = False) -> bool:
        """Whether the window is open (no window: always). With `session` it must stay open for `MIN_SESSION_S` more: a session that started in the last minutes
        of it would be cut before it could do anything, and be thrown away (the budget's rule for a session, `session_seconds`)."""
        if self.span is None:
            return True
        now = _wall()
        return in_window(self.span, now.time()) and (not session or _window_left(self.span, now) >= MIN_SESSION_S)

    def wait_for_window(self, session: bool = False) -> None:
        """Return when the window is open (at once without one), for a session (`session`: `window_open`) when one is about to start. Outside it nothing runs
        and nothing is held: the batch is `waiting`, with the window and the moment it opens as `why`, and looks at the clock every `WINDOW_POLL_S` (and at the
        `PAUSE` file). A session that is about to start in the last `MIN_SESSION_S` of the window waits for the next window the same way. The time waited is
        not taken from the budget (its end moves by as much) and is added to `waiting_s`, however the wait ends."""
        if self.span is None:
            return
        started = None
        self.waiting = True
        try:
            while not self.window_open(session):
                if started is None:
                    now = _wall()
                    started, opens = _clock(), _opens(self.span, now)
                    when = opens.strftime("%Y-%m-%d %H:%M")
                    if in_window(self.span, now.time()):  # only a session waits inside the window
                        why = ("the window %s ends in %d minutes, less than the %d minutes that a session needs: the batch waits, holding nothing, and goes on "
                               "when the next window opens at %s" % (_hours(self.span), _window_left(self.span, now) // 60, MIN_SESSION_S // 60, when))
                        said = "the window %s ends in %d minutes: no session starts, and the batch waits for the next window, which opens at %s" % (
                            _hours(self.span), _window_left(self.span, now) // 60, when)
                    else:
                        why = "outside the window %s: the batch waits, holding nothing, and goes on when it opens at %s" % (_hours(self.span), when)
                        said = "waiting for the window %s: it opens at %s" % (_hours(self.span), when)
                    self.data.update(state="waiting", why=why)
                    self.save()
                    self.journal(said)
                self.stop_if_paused()
                _sleep(WINDOW_POLL_S)
        finally:
            self.waiting = False
            if started is not None:
                waited = _clock() - started
                self.deadline += waited
                self.data["waiting_s"] = round(self.data["waiting_s"] + waited, 3)
        if started is not None:
            self.data.update(state="running", why=None)
            self.save()
            self.journal("the window %s is open: waited %d minutes, which the budget does not count" % (_hours(self.span), round(waited / 60)))

    def guard_brain(self) -> None:
        """Nothing runs on the GPU while the brain is loaded: the reservation stopped it, so it was started again."""
        model = launcher.ready_model(self.url, self.api_key)
        if model is not None:
            raise _Stop("%s (the launcher serves %s): no check and no series was run after it was seen, and the turn ends" % (BRAIN_LOADED, model))

    def check_hold(self) -> None:
        """Asked after a check of the turn has run (or a numerics has failed) and before anything is made of its result: the launcher says now whether it held the reservation to the end (`launcher.confirm`; the renewal
        thread asks it every 40 s only), and `LauncherError` (`reservation_lost`), which ends the turn, when it did not. What ran may then have shared the card with a model that a request loaded, and failed for the
        memory that was gone: it is no verdict on the job or on the base, and the next run makes it again."""
        launcher.confirm(self.hold)
        launcher.check_held(self.hold)

    def job(self, code_id: str) -> dict:
        return code.load(code_id)

    # ---- the processes that the runner starts and does not own an attempt for

    @contextlib.contextmanager
    def tracked(self, what: str):
        """What a check or a base build starts runs in a group of its own that outlives a runner that is killed (SIGKILL, the OOM killer, a reboot), and
        a `llama-server` of a check holds the card for as long. So the group is recorded in `RUNNING.json` of the batch as soon as it runs (`what`, its
        id and the start time of its leader), and the file is removed when it is over, however it ended. Yields `on_start(pgid)`, which the process
        runners (`checks.run`, `code.bounded_run`) call. An attempt's session and build are recorded in its own `result.json`."""
        path = os.path.join(self.batch.dir, RUNNING_FILE)

        def on_start(pgid: int) -> None:
            fsio.write_json(path, {"what": what, "pgid": pgid, "start_ticks": gate.start_ticks(pgid)})

        try:
            yield on_start
        finally:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    def stop_recorded(self) -> None:
        """The first thing a run does: the group that an earlier run, killed, left recorded is stopped when it is still there and still that process
        (`gate.stop_leftover`: the leader's start time is compared first, so a group that is gone, or whose id another process has now, is not signalled)."""
        path = os.path.join(self.batch.dir, RUNNING_FILE)
        try:
            with open(path, encoding="utf-8") as stream:
                entry = json.load(stream)
            what, pgid, ticks = entry["what"], entry["pgid"], entry["start_ticks"]
            if not isinstance(what, str) or isinstance(pgid, bool) or not isinstance(pgid, int) or isinstance(ticks, bool) or not isinstance(ticks, int):
                raise ValueError("a record is {what: text, pgid: number, start_ticks: number}")
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise BatchError("cannot read %s: %s: look at what an earlier run left, and delete the file when nothing of it is still running"
                             % (path, getattr(error, "strerror", None) or error)) from None
        try:
            found = gate.stop_leftover({"arm": what, "pgid": pgid, "start_ticks": ticks}, grace_s=arms.KILL_GRACE_S)
        except ValueError as error:  # a group that is not a child's: 0, 1, a negative number, the runner's own
            raise BatchError("%s names the process group %d, which is not one overgear started: %s" % (path, pgid, error)) from None
        os.unlink(path)
        self.journal("the earlier run was killed while it ran %s (process group %d): %s" % (what, pgid, found))

    def jobs_in(self, *states: str) -> list[dict]:
        return [job for job in map(code.load, self.data["codes"]) if job["state"] in states]

    # ---- what is left to do

    def finished(self) -> bool:
        return (all(job["state"] in FINISHED for job in map(code.load, self.data["codes"]))
                and all(entry["state"] in ENDED and not _numerics_due(entry) for entry in self.data["speed"]))

    def waits(self, job: dict) -> list[str]:
        """The checks of the job that wait for its series: those of its `late`, when this batch has a speed entry of it that asks for the numerics, which is what runs them (`run_numerics`). Without one they are checks as
        the others: the job would pass and owe them for good."""
        return (job.get("late") or []) if any(entry["code"] == job["id"] and asks_numerics(entry) for entry in self.data["speed"]) else []

    def first_checks(self, job: dict) -> list[dict]:
        """The checks of the job that run before its series: all but those that wait for it (`waits`)."""
        waiting = self.waits(job)
        return [check for check in job["checks"] if check["name"] not in waiting]

    def needs_gpu(self, job: dict) -> bool:
        return any(check["gpu"] for check in self.first_checks(job))

    def gpu_pending(self) -> bool:
        return (any(self.needs_gpu(job) for job in self.jobs_in("new", "built"))
                or any(entry["state"] == "created" or _numerics_due(entry) for entry in self.data["speed"]))

    def brain_pending(self) -> bool:
        return bool(self.jobs_in("ready"))

    # ---- work that needs no GPU

    def settle(self) -> None:
        for code_id in self.data["codes"]:
            self.settle_job(code_id)
        self.settle_speed(held=False)

    def alone(self):
        """The GPU lock, for the builds and the checks that run outside a turn: they take every core, and nothing is measured beside them."""
        return gate.gpu_lock(paths.gpu_lock_path(), series._status_note(self.note))

    def settle_job(self, code_id: str, held: bool = False) -> None:
        """Everything that can be done to a job without the GPU, until what is left waits for a turn. `held` is true inside a brain turn, which has the GPU lock."""
        alone = contextlib.nullcontext if held else self.alone
        job = self.job(code_id)
        if job["state"] == "attempting":  # an overgear that was killed left it: its session is stopped, the attempt is interrupted
            result = code.recover(code_id)
            self.journal("job %s was attempting when an earlier run was killed: %s" % (code_id, result["why"]))
            job = self.job(code_id)
        if job["state"] == "new":
            with alone():
                self.precheck(job, inside=False)
            job = self.job(code_id)
        while True:
            if job["state"] == "ready" and code.overgears_turn(job):  # a driverless job: built, and built again when the machine ended its build or its checks, before the brain's turn can take it
                self.check_budget()
                with alone():
                    jobs.set_status("batch %s: building the driverless job %s" % (self.batch.id, code_id))
                    code.build_driverless(code_id, note=self.note)
                self.journal("job %s (driverless) is %s" % (code_id, self.job(code_id)["state"]))
            elif job["state"] == "built" and not self.needs_gpu(job):
                with alone():
                    self.run_checks(job, inside=False)
            else:
                return
            job = self.job(code_id)

    def settle_speed(self, held: bool) -> None:
        for entry in self.data["speed"]:
            self.settle_entry(entry, held)

    def settle_entry(self, entry: dict, held: bool) -> None:
        """The series of the entry is made when its job has passed, and its start may run what the commit of the job changed (`leaves_out`). The entry is `skipped` when the job ended any other way, also after the series was
        made: a check that it owed failed after the series of another entry. `held` is true inside a turn, of the GPU or of the brain, which has the GPU lock: whoever takes it again waits for itself."""
        if entry["state"] not in ("waiting", "created"):
            return
        job = self.job(entry["code"])
        if job["state"] in FINISHED and job["state"] != "passed":
            self.skip(entry, "the code job %s is %s" % (entry["code"], job["state"]))
        elif job["state"] == "passed" and entry["state"] == "waiting" and not self.leaves_out(entry, job, held):
            self.create_series(entry)

    def leaves_out(self, entry: dict, job: dict, held: bool) -> bool:
        """Whether the entry of a scouted commit whose job passed is `skipped`, with `never_runs`, because its start runs nothing of what the commit changed (`why_never`). The job is `refused` too when every other entry that
        it has, in any batch, was skipped for that: nobody measured it then, and the commit is open for every other start (`scout.measured_commits`). It is `refused` first, so that a run that is cut here leaves an entry
        that waits and not a job that nothing measures and that counts as measured."""
        why = self.why_never(entry, job, held)
        if why is None:
            return False
        others = [each for each in entries_of(job["id"]) if (each["batch"], each["campaign"], each["sid"]) != (self.batch.id, entry["campaign"], entry["sid"])]
        if all(each.get("never_runs") for each in others):
            self.refuse(job, why)
        entry["never_runs"] = True
        self.skip(entry, why)
        return True

    def why_never(self, entry: dict, job: dict, held: bool) -> str | None:
        """Why the start of the entry runs nothing of what the commit of the job changed, None when it may: the commit changes files of shaders alone (`reach.makes_only_shaders`), its build differs from the base's in shaders
        alone, and each of them is for a card that this one is not or for weights that no file of the start has (`reach.never_runs`). What cannot be learned (`DOUBTS`) goes to the journal, and the start is measured: a
        commit that would have helped and is left out costs more than one that is measured for nothing."""
        if not job.get("commits"):
            return None
        try:
            if not reach.makes_only_shaders(code.files_of(job)):
                return None
            base = self.base_variant(job, build=False)
            changed = reach.compare(variants.build_dir(job["variant"] or job["id"]), variants.build_dir(base["id"]))
            if changed.other or not changed.shaders:
                return None
            cores = self.matrix_cores(job, base, held) if any(map(reach.needs_matrix_2, changed.shaders)) else None
            why = reach.never_runs(changed.shaders, arms.weight_types(_speed_arms(entry)[0][0], self.config, self.root), cores)
        except DOUBTS as error:
            self.journal("job %s: whether the model runs what the commit changed is not known, so it is measured: %s" % (job["id"], error))
            return None
        return why and "the model runs nothing of what the commit changed: of the %d shaders that differ in its build, %s" % (len(changed.shaders), why)

    def matrix_cores(self, job: dict, base: dict, held: bool) -> str:
        """What the engine of the unchanged `base` says of the matrix cores of the launcher's card (`CARD_QUESTION`, `reach.matrix_cores`). It is asked each time: an update of the driver can change the answer. A
        `ReachError` when it does not say it."""
        with contextlib.nullcontext() if held else self.alone(), self.tracked("the question to the card for job %s" % job["id"]) as on_start:
            asked = checks.run(CARD_QUESTION, base, self.config, os.path.join(code.job_dir(job["id"]), "card"), on_start=on_start)
        with open(asked["log"], encoding="utf-8", errors="replace") as stream:
            cores = reach.matrix_cores(stream.read())
        if cores is None:
            raise reach.ReachError("the engine does not say what matrix cores the card has (%s)" % asked["log"])
        return cores

    def skip(self, entry: dict, why: str) -> None:
        self.give_up(entry, why, "no speed series was run: %s" % why)

    def give_up(self, entry: dict, why: str, no_numerics: str) -> None:
        """The entry is `skipped` for `why`, and its numerics with it, for `no_numerics`: nothing says that its variant is faster, or nothing may be done with it."""
        entry.update(state="skipped", why=why)
        if asks_numerics(entry):
            entry["numerics"] = numerics_record(entry, "skipped", no_numerics)
        self.save()
        self.journal("speed series %s of job %s skipped: %s" % (entry["sid"], entry["code"], why))

    def create_series(self, entry: dict) -> None:
        campaign = Campaign.open(paths.campaign_root(), entry["campaign"])
        if not os.path.isfile(series.series_file(campaign, entry["sid"])):  # an earlier run may have made it and been stopped before it wrote this
            try:
                make_speed_series(entry)
            except (series.SeriesError, arms.ArmError, CampaignError) as error:
                return self.skip(entry, "the series was refused: %s" % error)
        entry["state"] = "created"
        self.save()
        self.journal("speed series %s made in campaign %s for job %s" % (entry["sid"], entry["campaign"], entry["code"]))

    # ---- the took-effect check on the base

    def base_variant(self, job: dict, build: bool) -> dict:
        """The variant that is the job's base unchanged, built once for every job that has the same base (`code.base_variant_id`): a worktree of the
        commit the job was made at (the pin, or the new commit of a pin bump) with the base patches, made in the lab and built in its own directory. `build` False only loads it (a GPU turn builds nothing)."""
        base_id = code.base_variant_id(job["tree"], job["flavour"])
        try:
            found = variants.load(base_id)
        except variants.VariantError:
            if not build:
                raise
            found = self.build_base(job, base_id)
        if job["base_variant"] != base_id:
            job["base_variant"] = base_id
            code.save(job)
        return found

    def build_base(self, job: dict, base_id: str) -> dict:
        """Builds the base variant `base_id` of the job, from what the job recorded of its tree: the commit (`pin`), the repository it is made from (`source`:
        the family's checkout, or the scout's mirror for a pin bump) and the directory and digest of each base patch. A patch file that is gone, or is not the one the job
        was made with, is a `trees.TreeError` with nothing made, which `precheck` turns into the refusal of that job alone: a base built from a patch that changed
        since would be filed under the id of the old one, and the batch's other jobs have nothing to do with it. The base of a job that changes firemine itself is
        this repository at that commit, wherever its `HEAD` is by now."""
        self.check_budget()
        recorded = job["tree"]["patches"]
        for patch, found in zip(recorded, trees.patch_files(job["tree"]["patch_dir"], [patch["name"] for patch in recorded])):
            if found["sha256"] != patch["sha256"]:
                raise trees.TreeError("patch %s is not the one job %s was made with (sha256 %s, now %s in %s): the base of the job cannot be made again, and a job made now "
                                      "has the patch as it is" % (patch["name"], job["id"], patch["sha256"][:12], found["sha256"][:12], job["tree"]["patch_dir"]))
        step = "batch build of base variant %s" % base_id
        powerlog.guard(step)  # a build that the machine went off with is refused before its tree is made again
        jobs.set_status("batch %s: building the base variant %s" % (self.batch.id, base_id))
        destination = variants.tree_dir(base_id)  # beside the variant, as a code job's tree is: ccache finds the objects of one tree in another's build only in the same layout
        trees.remove_tree(destination)  # what an earlier build that did not finish left
        if trees.is_own(job["family"]):
            tree = trees.make_own_tree(destination, job["tree"]["pin"])
        else:
            tree = trees.make_tree(job["family"], destination, [patch["name"] for patch in recorded], pin=job["tree"]["pin"], source=job["tree"]["source"],
                                   patch_dir=job["tree"]["patch_dir"])
        try:
            with self.tracked("the build of the base variant %s" % base_id) as on_start:
                return variants.build(job["family"], tree, base_id, job["flavour"], True, note=self.note, root=self.root, run=code.bounded_run(on_start, step))
        except subprocess.TimeoutExpired:
            raise variants.VariantError("the build of the base variant %s timed out after %g s" % (base_id, code.BUILD_TIMEOUT_S)) from None

    def refuse(self, job: dict, why: str) -> None:
        code.set_state(job, "refused", why)
        self.journal("job %s refused: %s" % (job["id"], why))

    def on_base(self, job: dict, check: dict, base: dict, inside: bool, sure: bool = True) -> dict:
        """What `check` does on the unchanged `base` (the result `checks.run` gives): the one that an earlier run of this check on this build of the base
        left in `PRECHECK.json` of the base's directory when its log is still there, else a run now, which is then written there. A scout batch has up to
        eight jobs on one base, and a check like `test-backend-ops` takes minutes: each distinct check (`_check_key`) runs once per build of the base (its
        `sha256` and the time it was `built`, so a rebuilt base starts again). What did not run (a `CheckError`, a command that could not be started) is
        not kept: nothing was learned, and what stopped it may be mended before the next job. What did not finish (it was stopped at its timeout, or killed, `code.machine_signal`: the OOM
        killer, a memory guard) is not kept either, and it stops the batch (`_Stop`) with every job as it was: a hang of the card or a busy machine says nothing about the jobs, a result that was kept would
        refuse every job of the base, in this batch and in the next, for good, and the jobs refused one by one would each wait the whole timeout. `inside` is a GPU turn:
        the brain is looked for first, and not at all for a result that is already there, and a result of a check that lost the reservation while it ran is no result (`check_hold`). `sure` is False on a card that
        may be what is broken (`run_owed`): what an earlier run left is of the card of then, so it is forgotten and the check runs now, and a result that is not a pass is not kept."""
        path = os.path.join(variants.variant_dir(base["id"]), PRECHECK_FILE)
        build = {"sha256": base["sha256"], "built": base.get("built")}
        key = _check_key(check)
        kept = _read_prechecks(path, build)
        if not sure and kept.pop(key, None) is not None:
            fsio.write_json(path, {"build": build, "results": kept})
        found = kept.get(key)
        if isinstance(found, dict) and isinstance(found.get("log"), str) and os.path.isfile(found["log"]):
            self.journal("job %s: check %s on the base %s: the result of the run that made it is used (%s)" % (job["id"], check["name"], base["id"], found["log"]))
            return found
        if inside:
            self.guard_brain()
        kind = "took-effect check" if check["took_effect"] else "check"
        jobs.set_status("batch %s: the %s %s of %s on the base" % (self.batch.id, kind, check["name"], job["id"]))
        with self.tracked("the %s %s of %s on the base" % (kind, check["name"], job["id"])) as on_start:
            result = checks.run(check, base, self.config, os.path.join(code.job_dir(job["id"]), "precheck"), on_start=on_start, base_variant=base)
        if inside:
            self.check_hold()
        killed = code.machine_signal(result["exit"], check)
        if killed or (result["exit"] is None and result["seconds"] > 0):
            raise _Stop("the %s %s of job %s did not finish on the base %s (%s; its log is %s): nothing is kept of it and no job is refused for it, so that the next run asks "
                        "again (a card that hung, a machine that was busy or out of memory); a check that is only slow needs a longer `timeout_s`, which is a key of the check in the job's `JOB.json` (`checks`) or a new job"
                        % (kind, check["name"], job["id"], base["id"], "killed by signal %d" % killed if killed else result["why"], result["log"]))
        if result["exit"] is not None and (sure or result["passed"]):  # a command that ran to its end: a fact about this build of the base and this check
            kept[key] = result
            fsio.write_json(path, {"build": build, "results": kept})
        return result

    @staticmethod
    def base_value(check: dict, base: dict) -> str | None:
        """The number that `check` measured on this build of the `base` (its `base_value`, taken from the log of the run that `PRECHECK.json` keeps), None when the check names none or
        the base has no such run or no such line now: the check then measures the base itself. Every attempt of a job runs the check on its variant, and every job of a batch on the
        same base: the base is measured once."""
        if "base_value" not in check:
            return None
        found = _read_prechecks(os.path.join(variants.variant_dir(base["id"]), PRECHECK_FILE), {"sha256": base["sha256"], "built": base.get("built")}).get(_check_key(check))
        return checks.base_value_of(check, found) if isinstance(found, dict) else None

    def base_problem(self, job: dict, check: dict, base: dict, inside: bool, sure: bool = True) -> str | None:
        """None when `check` does on the unchanged base what its kind needs, else the job's reason to be refused, whole. A took-effect check must fail there
        (with the exit code `base_exit` names, when it names one: a failure of another kind, a tool of the check that does not build, proves nothing about the
        change), and every other check must pass there: a check that fails on the unchanged base cannot be passed by a variant whose change is about
        something else, and the brain would spend its attempts on it. That it fails there is a clue too (`tell_base_error`), unless the card may be to blame (`sure` False, `on_base`)."""
        proof = check["took_effect"]
        refusal = "no check that can fail: " if proof else "no check can pass: "
        name = check["name"]
        try:
            result = self.on_base(job, check, base, inside, sure)
        except checks.CheckError as error:
            return refusal + "check %s cannot run on the base: %s" % (name, error)
        if not proof:
            if result["passed"]:
                return None
            if result["exit"] is None:
                return refusal + "check %s did not finish on the base (%s), so no variant can pass it" % (name, result["why"])
            if sure:
                self.tell_base_error(job, result)
            return refusal + "check %s fails on the unchanged base (%s; %s), so no variant can pass it" % (name, result["why"], result["log"])
        if result["passed"]:
            return refusal + "check %s passes on the unchanged base (%s), so it cannot show that a change took effect" % (name, result["log"])
        if result["exit"] is None:
            return refusal + "check %s did not finish on the base (%s), so it did not fail as a check on the unchanged base must" % (name, result["why"])
        if "base_exit" in check and result["exit"] != check["base_exit"]:
            return (refusal + "check %s exited %d on the base, expected %d (%s), so it did not fail the way that shows a change took effect"
                    % (name, result["exit"], check["base_exit"], result["log"]))
        unmeasured = checks.measure_problem(check, result)
        return refusal + unmeasured if unmeasured else None

    def tell_base_error(self, job: dict, result: dict) -> None:
        """A check that every change must pass and that fails on the unchanged base is a clue (`clues.base_error`): it refuses every job of the family that has it, and none of them can mend it (c20 and c21 were refused
        so on 2026-12-21, and nobody was told). The clue is about the program in use, so the base must be at the family's pin: the new commit of a pin bump raises none, and the bump's record has the job that was refused.
        firemine's own source has no pin: a job of it is made at the commit in use, may wait for days, and says something of the code of that commit alone, so its clue is of no later time. What goes wrong with the clue is a line of the journal, and the job is refused all the same."""
        try:
            from overgear import clues  # here: clues reads what a batch wrote, and imports this module

            own = trees.is_own(job["family"])
            if own or job["tree"]["pin"] == trees.pin(job["family"]):
                clues.base_error(job["family"], job["id"], result, self.journal, trees.commit_date(job["tree"]["pin"]) if own else None)
        except Exception as error:
            self.journal("the clue of check %s was not written: %s" % (result["name"], jobs._in_a_line(error)))

    def precheck(self, job: dict, inside: bool) -> None:
        """Every check of the job is tried on the unchanged base before a driver works on it: outside a turn the ones that do not need the GPU, inside it
        the ones that do. A took-effect check must fail there (`base_problem`), every other check must pass there, and a job none of whose checks can fail is
        refused. The job is `ready` (and built next, when it is `driverless`) when the last of them has done what it must, `refused` when one has not, or when
        a base that does not build gives it nothing to be judged against. Each distinct check runs once per build of the base (`on_base`). A check that waits for the series of the job (`waits`) is tried on the base when
        it is run on the job (`run_owed`)."""
        self.check_budget()
        if not any(check["took_effect"] for check in job["checks"]):  # `code.new` refuses it; a job file written by hand may not
            return self.refuse(job, "no check that can fail: none of its checks has took_effect")
        try:
            base = self.base_variant(job, build=not inside)
        except (variants.VariantError, trees.TreeError) as error:
            return self.refuse(job, BASE_NOT_BUILT + str(error).split("\n")[0])
        for check in self.first_checks(job):
            if check["gpu"] != inside:
                continue
            problem = self.base_problem(job, check, base, inside)
            if problem:
                return self.refuse(job, problem)
        if inside or not self.needs_gpu(job):
            code.set_state(job, "ready")
            waiting = self.waits(job)
            self.journal("job %s: its checks do on the base %s what they must (the took-effect ones fail, the others pass)%s: ready"
                         % (job["id"], job["base_variant"], "; %s waits for a series that says faster" % ", ".join(waiting) if waiting else ""))

    # ---- the checks of a built job

    def run_checks(self, job: dict, inside: bool) -> None:
        """Every check of the built job, in order, but those that wait for its series (`waits`), and their verdicts to `code.record_checks`. Inside a turn the brain is looked for before each, and the reservation after each
        (`check_hold`): when it was lost nothing is recorded, and the job is still `built` for the next run."""
        self.check_budget()
        variant = self.variant_of(job)
        if variant is None:
            return
        try:
            base, gone = self.base_variant(job, build=False), None  # built for the took-effect checks, before the attempt
        except (variants.VariantError, trees.TreeError) as error:
            base, gone = None, str(error).split("\n")[0]  # only a check that names `{base_bin}` needs it: it fails with this
        results = []
        for check in self.first_checks(job):
            if base is None and checks.uses_base_bin(check):
                results.append({"name": check["name"], "passed": False, "exit": None, "seconds": 0.0, "log": None,
                                "why": "{base_bin}: the base variant %s cannot be used: %s" % (code.base_variant_id(job["tree"], job["flavour"]), gone)})
                continue
            results.append(self.run_check(job, check, variant, base, inside))
        result = code.record_checks(job["id"], results, self.never_reaches(job, results))
        self.journal("job %s: attempt %d %s%s" % (job["id"], result["n"], result["outcome"], ": " + result["why"] if result["why"] else ""))

    @staticmethod
    def never_reaches(job: dict, results: list[dict]) -> str | None:
        """Why no other attempt can pass the check that the change reached the compiled code (`overgear.reach`), None when one may: the job is of a scouted commit, the check found the base's code in its build, and the tree has
        all of the commit but for files that this build does not compile (the scout's table: `skip_paths`, and `not_built` of the flavour). What failed is then the commit, not the port of it, and a session that is
        asked to make the check pass can only write what is not the commit's (c44, a CUDA commit). In doubt the job goes on: the port may have left something out."""
        from overgear import scout  # here: scout imports this module

        asks = {check["name"] for check in job["checks"] if "overgear.reach" in check["argv"]}
        if not job.get("commits") or not any(result["name"] in asks and result["exit"] == reach.NOT_CHANGED for result in results):
            return None
        try:
            found = scout.table(job["family"])
            missing = [path for path in code.ported_otherwise(job) if not scout.matches(path, found["skip_paths"] + found["not_built"].get(job["flavour"], []))]
        except (scout.ScoutError, code.CodeError, OSError):
            return None
        return None if missing else "the tree has all of the commit that this build compiles, and the compiled code is the base's, so no port of the commit can pass"

    def variant_of(self, job: dict) -> dict | None:
        """The build of the job's attempt. None when it cannot be used, and the job is `failed` for it."""
        try:
            return variants.load(job["variant"] or job["id"])
        except variants.VariantError as error:
            code.set_state(job, "failed", "the variant of the attempt cannot be used: %s" % str(error).split("\n")[0])
            self.journal("job %s failed: %s" % (job["id"], job["why"]))
            return None

    def run_check(self, job: dict, check: dict, variant: dict, base: dict | None, inside: bool) -> dict:
        """What `check` does on the build of the job's attempt (the result `checks.run` gives)."""
        if inside:
            self.guard_brain()
        jobs.set_status("batch %s: check %s of %s" % (self.batch.id, check["name"], job["id"]))
        try:
            with self.tracked("the check %s of %s" % (check["name"], job["id"])) as on_start:
                result = checks.run(check, variant, self.config, os.path.join(code.job_dir(job["id"]), "attempts", str(len(job["attempts"])), "checks"), on_start=on_start, base_variant=base,
                                    base_value=self.base_value(check, base) if base is not None else None)
        except checks.CheckError as error:  # a placeholder the variant cannot fill: the check failed, and says why
            result = {"name": check["name"], "passed": False, "exit": None, "seconds": 0.0, "log": None, "why": str(error)}
        if inside:
            self.check_hold()
        return result

    def run_owed(self, job: dict, sure: bool = True) -> None:
        """The checks that the passed job owes (`code.owed`), inside the GPU turn, on the build that its series measured: each on the unchanged base first, as `precheck` tries the others (`base_problem`: the job is `refused`
        when it does not do there what it must), then on the job, and the verdicts to `code.record_owed`. One that the machine ended on the job is run once more (`code.MACHINE_RETRIES`): nothing has judged the change then.
        `sure` is False after engines that did not start: the base is asked again, whatever an earlier job left of it (`on_base`), and one that fails the check says that the card is broken, not that the check or the job is.
        The batch stops (`_Stop`) and nothing is kept of it."""
        try:
            base = self.base_variant(job, build=False)
        except (variants.VariantError, trees.TreeError) as error:
            return self.refuse(job, BASE_NOT_BUILT + str(error).split("\n")[0])
        variant = self.variant_of(job)
        if variant is None:
            return
        results = []
        for check in (each for each in job["checks"] if each["name"] in code.owed(job)):
            problem = self.base_problem(job, check, base, True, sure)
            if problem and not sure:
                raise _Stop("engines of the series of job %s did not start, and the base does not pass check %s on this card now (%s): the card or its driver is broken, and nothing is said of the job"
                            % (job["id"], check["name"], problem))
            if problem:
                return self.refuse(job, problem)
            for _ in range(1 + code.MACHINE_RETRIES):
                result = self.run_check(job, check, variant, base, True)
                if not code.check_ended_by_machine(check, result):
                    break
            results.append(result)
            self.journal("check %s of job %s: %s" % (check["name"], job["id"], "passed" if result["passed"] else "failed: %s; %s" % (result["why"], result["log"])))
        result = code.record_owed(job["id"], results)
        self.journal("job %s, after its series: %s%s" % (job["id"], result["outcome"], ": " + result["why"] if result["why"] else ""))

    # ---- the series

    def put_aside_stale(self, campaign: Campaign, entry: dict, directory: str) -> None:
        """An A-B-B-A that was cut (a pause, the end of a window) after some of its arms, and is gone on with more than its rule `verdict.max_arm_gap_minutes` later, has its arms that ran
        put aside and runs all four again: arms that ran hours apart are two sessions of the machine (the four arms of a series are one hold, run back to back, so that a drift of the
        card's clock, the temperature or the page cache falls on both sides alike; a real series ran two arms at 17:58 and the other two at 20:44), and judged as a back-to-back
        series the drift between them reads as a gain or a loss of the change. The arms go to `<series>/stale-<n>/arms/<name>` with the part of `progress.json` that listed them (`stale-<n>/progress.json`), the
        series' own `progress.json` forgets them, and the campaign's journal and the batch's say which and why. A sweep is no comparison of arms in a hold, a series with
        all its arms run is judged as it ran, and a series whose files cannot be read is left to `series.resume`, which says what is wrong."""
        try:
            stale = stale_arms(directory, _epoch())
        except (OSError, ValueError, KeyError, TypeError):
            return
        if stale is None:
            return
        names, why = stale
        with series._one_runner(directory, entry["sid"], campaign.state["slug"]):  # no other process is running the series while its arms are moved
            progress = series._read(os.path.join(directory, "progress.json"))
            number = 1
            while os.path.exists(os.path.join(directory, "stale-%d" % number)):
                number += 1
            aside = os.path.join(directory, "stale-%d" % number)
            os.makedirs(os.path.join(aside, "arms"))
            fsio.write_json(os.path.join(aside, "progress.json"), {"finished": [name for name in progress.get("finished", []) if name in names],
                                                                    "timing": {name: moment for name, moment in progress.get("timing", {}).items() if name in names},
                                                                    "disturbed": {name: sample for name, sample in progress.get("disturbed", {}).items() if name in names},
                                                                    "repeated": {name: kept for name, kept in progress.get("repeated", {}).items() if name in names},
                                                                    "why": why})
            progress["finished"] = [name for name in progress.get("finished", []) if name not in names]
            progress["timing"] = {name: moment for name, moment in progress.get("timing", {}).items() if name not in names}
            progress["repeated"] = {name: kept for name, kept in progress.get("repeated", {}).items() if name not in names}
            # A kill can end this between any two steps, and what it leaves has to be found stale by the next run. So the series' file forgets the arms before the first is moved: those that are left are then told by
            # their own files, where a list of four would be a series that ran whole, with a result that is not there. Their marks stay until the last is moved: a mark can be all that says that the last arm is
            # still to be run again. And the last arm goes first: left alone with the `disturbed/` of a first run it would count as one that did not run, and that run as the first of its next one.
            fsio.write_json(os.path.join(directory, "progress.json"), progress)
            for name in reversed(names):
                if os.path.isdir(os.path.join(directory, "arms", name)):
                    os.rename(os.path.join(directory, "arms", name), os.path.join(aside, "arms", name))
            progress["disturbed"] = {name: sample for name, sample in progress.get("disturbed", {}).items() if name not in names}
            fsio.write_json(os.path.join(directory, "progress.json"), progress)
        text = "series %s: %s; its arms %s are put aside in %s and the four run again" % (entry["sid"], why, " ".join(names), aside)
        campaign.journal("series", text)
        self.journal(text)

    def run_series(self, entry: dict) -> None:
        """The series of a speed entry, inside the GPU turn: `series.run` (`series.resume` when it was started and stopped) with `held=` the turn's reservation (`self.hold`; `True` when there is no launcher). A series that stops for
        what no later turn changes (`rules.RulesError`, `arms.InvariantError`, `handoff.HandoffError`) is `skipped` with its reason; one that stops for the state of the
        machine (a card that is not free, a series that another process runs, a gate that cannot read the machine, an engine that an update of the system broke) stops the batch (`_Stop`) with the entry as it was, `created`:
        its job passed, and a series that was lost to a few minutes of a busy card is the night's work lost for good. Engines of the variant alone that do not start (`_its_own_engine_failed`), of a job that owes a check, are
        asked about first (`gives_up`): a check that fails ends the job, its entry is `skipped` and the batch goes on. A series that was given up (`drop-series`, `series.DroppedError`) is
        `skipped` with the reason that was written down, and the batch goes on to the next entry."""
        self.check_budget()
        self.guard_brain()
        campaign = Campaign.open(paths.campaign_root(), entry["campaign"])
        directory = os.path.join(campaign.dir, "series", entry["sid"])
        started = os.path.exists(os.path.join(directory, "progress.json"))
        jobs.set_status("batch %s: series %s of %s" % (self.batch.id, entry["sid"], entry["campaign"]))
        try:
            series._refuse_dropped(directory, entry["sid"])  # before the arms of a given-up series are put aside or run
            if started:
                self.put_aside_stale(campaign, entry, directory)
            elif self.screened(entry, campaign):
                return
            with hours.counted("series %s of %s" % (entry["sid"], entry["campaign"]), entry["campaign"], self.note):  # the hold is the turn's, which is no campaign's
                (series.resume if started else series.run)(campaign, entry["sid"], self.config, root=self.root, note=self.note, held=self.hold or True)
        except series.DroppedError as error:  # `drop-series` gave it up: no later run changes that, and the batch must not stop at it for good
            return self.skip(entry, str(error))  # "series <sid> was dropped: <the reason that `drop-series` was given>"
        except (rules.RulesError, arms.InvariantError, handoff.HandoffError) as error:  # what no later turn changes: the rules were edited, the model file is another, a model drives it
            return self.skip(entry, "the series stopped: %s" % error)
        except (series.SeriesError, arms.ArmError, gate.GateError) as error:  # the state of the machine: the card is not free, the disk cannot be read
            if START_FAILURE in str(error) and self.gives_up(entry, directory, error):
                return
            raise _Stop("the series %s of %s stopped for the state of the machine (%s): it is not skipped, its job passed and the series goes on from its files when "
                        "`batch run %s` is run again" % (entry["sid"], entry["campaign"], error, self.batch.id)) from error
        entry["state"] = "done"
        self.save()
        self.journal("speed series %s of campaign %s is run: %s" % (entry["sid"], entry["campaign"], os.path.join(directory, "RESULT.md")))

    def base_pair(self, entry: dict, campaign: Campaign) -> str | None:
        """The base arm `<sid>/<arm>` that the arm of the entry can be explored beside: of the newest series of this batch on the same start (`campaign`, `old_variant` and `spec`), when both of its base arms ran whole, were
        not disturbed and are not apart (`explore.apart`), and the machine is still the one that they ran on (`explore.why_no_base`). None when there is none: the entry's own series then makes the next pair."""
        found = []
        for each in self.data["speed"]:
            directory = os.path.join(campaign.dir, "series", each["sid"])
            if each["state"] == "done" and all(each[key] == entry[key] for key in ("campaign", "old_variant", "spec")):
                with contextlib.suppress(OSError):
                    found.append((os.stat(os.path.join(directory, "RESULT.json")).st_mtime_ns, each["sid"], directory))
        vram_used = None
        for _, sid, directory in sorted(found, reverse=True):
            try:
                with open(os.path.join(directory, "RESULT.json"), encoding="utf-8") as stream:
                    ran = json.load(stream)["arms"]
                with open(os.path.join(directory, "SERIES.json"), encoding="utf-8") as stream:
                    names = json.load(stream)["compare"][0]["old"]
                if len(names) < 2 or any(ran[name]["failed"] or ran[name]["disturbed"] or ran[name].get("off_card") for name in names):
                    continue
                against = "%s/%s" % (sid, names[0])
                why = explore.apart(explore.load_base(campaign, against, entry["spec"]["workloads"]), entry["spec"]["workloads"])
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                why = "its files cannot be read (%s)" % error
            if why is None:
                vram_used = explore.vram_of_others(campaign, self.root, self.note) if vram_used is None else vram_used
                why = "; ".join(explore.why_no_base(campaign, against, entry["spec"]["workloads"], self.root, vram_used))
                if not why:
                    return against
            self.journal("series %s is no base for %s: %s" % (sid, entry["sid"], why))
        return None

    def screened(self, entry: dict, campaign: Campaign) -> bool:
        """Whether the entry ends without its series (`screened`): one arm of its variant was run beside the base arms of an earlier series of the batch (`base_pair`), and no workload of it was `better`
        (`explore.run`, the exploration `screen-<sid>` of the campaign). Its series is given up with that reason, the entry keeps it, and the job stays `passed` and owes what it owed. False when the series is to be run:
        there is no pair, a workload was better, or the arm has no word that counts (it failed, was disturbed, or is not to be compared). An exam and an entry that has its numerics whatever the series says need the words
        of a series, and are never screened."""
        if entry["exam"] is not None or entry.get("numerics") == NUMERICS_ALWAYS:
            return False
        against = self.base_pair(entry, campaign)
        if against is None:
            return False
        name, arm = "screen-" + entry["sid"], dataclasses.asdict(_speed_arms(entry)[0][1])
        try:
            with hours.counted("explore %s of %s" % (name, entry["campaign"]), entry["campaign"], self.note):
                found = explore.run(campaign, self.config, arm, against, list(entry["spec"]["workloads"]), name, root=self.root, note=self.note, held=self.hold or True)
        except (explore.ExploreError, same.SameError, arms.ArmError) as error:  # not the machine's state, which stops the series too: the series says what is wrong with the arm
            self.journal("job %s cannot be explored beside %s, so its series is run: %s" % (entry["code"], against, error))
            return False
        cells = {workload: cell for workload, cell in found["cells"].items() if "vs_base" in cell}
        words = ", ".join("%s %+.1f %%" % (workload, cell["vs_base"] * 100) for workload, cell in cells.items())
        better = [workload for workload, cell in cells.items() if cell["says"] == explore.BETTER]
        doubt = found["failed"] or found["withheld"] or "; ".join(found["incomparable"]) or (None if cells else "it has no figure")
        if doubt or better:
            self.journal("job %s beside %s (%s): its series is run, because %s" % (entry["code"], against, words or "no figure", doubt or "%s may be faster" % ", ".join(better)))
            return False
        why = "one arm of it beside the base arms of %s was not faster on any workload (%s): no series was run" % (against, words)
        campaign.drop_series(entry["sid"], why, force="the batch %s holds the GPU, and it is the one that runs the series" % self.batch.id)
        entry.update(state="screened", why=why)
        if asks_numerics(entry):
            entry["numerics"] = numerics_record(entry, "skipped", why)
        self.save()
        self.journal("speed series %s of job %s is not run: %s" % (entry["sid"], entry["code"], why))
        return True

    def gives_up(self, entry: dict, directory: str, error: Exception) -> bool:
        """Whether the entry, whose series stopped with `error` because the engines of its arms did not start, is `skipped`: at once when it is the job's own fault (a check that it owes fails, `run_owed`), and the second
        time in any case (`MAX_START_STOPS`), with both reasons: it is no state of the machine then. The stop is counted before the check is asked, because the check can stop the batch too (the base does not pass it on
        this card, or hangs): not counted, the batch would stop at this entry at every run, and the entries after it would never run."""
        stops = entry.setdefault("start_stops", [])
        stops.append(str(error))
        self.save()
        last = len(stops) >= MAX_START_STOPS
        job, unasked = self.job(entry["code"]), ""
        if code.owed(job) and _its_own_engine_failed(directory):
            try:
                self.run_owed(job, sure=False)
            except _Stop as stop:
                if not last:
                    raise
                unasked = "; nothing is known of the check that the job owes: %s" % stop
            job = self.job(entry["code"])
            if job["state"] != "passed":
                self.skip(entry, "the code job %s is %s: %s (it was asked after its series stopped: %s)" % (job["id"], job["state"], job["why"], error))
                return True
        if last:
            self.skip(entry, "the series was stopped %d times because its arms' engines did not start (%s): the variant does not start with this model, or the card or its driver is broken, and every run of the batch would "
                             "only repeat it; the arms that ran are in %s%s" % (len(stops), "; then ".join(stops), directory, unasked))
        return last

    # ---- the numerics of a faster variant

    def series_verdict(self, entry: dict) -> str | None:
        """Why the entry's series gives no reason to measure the numerics of its variant, None when it does (`series_problem`)."""
        return series_problem(entry)

    def record_numerics(self, entry: dict, state: str, why: str | None) -> None:
        entry["numerics"] = numerics_record(entry, state, why)
        self.save()
        self.journal("numerics of job %s (series %s of %s): %s%s" % (entry["code"], entry["sid"], entry["campaign"], state, ": " + why if why else ""))

    def prove(self, entry: dict, campaign: Campaign) -> dict:
        """The record of a variant of strata-nemochonk against the CPU reference (`ncnumerics.prove`, the trial named after the job), inside the hold of the turn. The arm is written in the batch's directory."""
        arm_file = os.path.join(self.batch.dir, entry["code"] + ".arm.json")
        fsio.write_json(arm_file, dataclasses.asdict(numerics_arms(entry)[1]))
        return ncnumerics.prove(campaign, self.config, arm_file, entry["code"], self.root, self.note, held=self.hold or True)

    def made_numerics(self, entry: dict, campaign: Campaign, name: str, make) -> dict | None:
        """What `make`, the run of the entry's numerics, returns; None when it ended without a judgement, which is then recorded: `failed` for a run that stopped, `skipped` for a check whose plan was refused (`ncnumerics.prove`
        plans and runs: it left no plan). A lost reservation is raised and the state of the machine is a `_Stop`: the entry stays due."""
        try:
            with hours.counted("numerics of %s" % entry["campaign"], entry["campaign"], self.note):
                return make()
        except launcher.LauncherError as error:
            if error.code == RESERVATION_LOST:  # the turn's reservation went: the numerics did not fail, the turn ends and the next goes on from the files
                raise
            self.record_numerics(entry, "failed", "the run stopped: %s" % error)
        except (series.SeriesError, gate.GateError) as error:  # the card is not free: the state of the machine, not a failure of the variant; the entry stays due
            raise _Stop("the numerics %s of %s stopped for the state of the machine (%s): they are not recorded as failed, and they go on from their files when "
                        "`batch run %s` is run again" % (name, entry["campaign"], error, self.batch.id)) from error
        except (*ncnumerics.ERRORS, OSError) as error:
            self.check_hold()  # a step that shared the card with a model that a request loaded failed for the memory: the entry stays due, as for a check
            if os.path.isfile(os.path.join(campaign.dir, name, numerics.PLAN_FILE)):
                self.record_numerics(entry, "failed", "the run stopped: %s" % error)
            else:
                self.record_numerics(entry, "skipped", "the plan was refused: %s" % error)
        return None

    def run_numerics(self, entry: dict) -> None:
        """The numerics of a speed entry whose series is `done`, inside the GPU turn (`numerics.run(held=self.hold or True)`: the turn's reservation and lock are the run's): the
        plan `numerics_name` of its campaign (made unless an earlier run made it: it goes on from the files) and then the run. It is `skipped` when the series does not
        say `faster` on a primary workload or a prompt reading or says `slower` on one (`series_verdict`: not looked at for an entry that asks for the numerics `NUMERICS_ALWAYS`), or the plan is refused;
        `failed` when the run stops or the gate does not pass; `passed` otherwise. A variant of strata-nemochonk has the check of its engine instead, against the CPU reference (`prove`). The entry records which and why, and the batch goes on whatever it is. What stops the runner itself (SIGTERM, a pause, the budget, a loaded brain)
        is not recorded: the entry stays due, and the next run makes the numerics from its files. So does the state of the machine (`series.SeriesError`, `gate.GateError`: the card
        is not free, an update of the system broke the engine): the batch stops (`_Stop`) and the numerics are recorded neither as failed nor, when they could not be planned for it, as skipped.
        The checks that the job owes come first (`run_owed`), when the series is a reason for the numerics or says faster at all (`says_faster`): a job that does not pass them has its entry `skipped`, whatever its series says."""
        self.check_budget()
        self.guard_brain()
        why = None if entry.get("numerics") == NUMERICS_ALWAYS else self.series_verdict(entry)
        job = self.job(entry["code"])
        if code.owed(job) and (why is None or says_faster(entry)):
            self.run_owed(job)
            job = self.job(entry["code"])
        if job["state"] != "passed":
            gone = "the code job %s is %s after its series: %s" % (job["id"], job["state"], job["why"])
            return self.give_up(entry, gone, gone)
        self.check_budget()  # again: a check takes minutes
        if entry.get("no_numerics"):  # the entry's maker knows that nothing the target computes was changed: the numerics would be the base's bit for bit
            return self.record_numerics(entry, "skipped", entry["no_numerics"])
        if why:
            return self.record_numerics(entry, "skipped", why)
        campaign = Campaign.open(paths.campaign_root(), entry["campaign"])
        name = os.path.basename(numerics_dir(entry))
        if entry["spec"]["engine"] == ncnumerics.ENGINE:
            jobs.set_status("batch %s: numerics %s of %s" % (self.batch.id, name, entry["campaign"]))
            found = self.made_numerics(entry, campaign, name, lambda: self.prove(entry, campaign))
            if found is not None:
                self.record_numerics(entry, "passed" if found["passed"] else "failed", None if found["passed"] else "; ".join(found["why"]) or "the record gives no reason")
            return
        jobs.set_status("batch %s: numerics %s of %s" % (self.batch.id, name, entry["campaign"]))
        if not os.path.isfile(os.path.join(campaign.dir, name, numerics.PLAN_FILE)):
            base, arm = numerics_arms(entry)
            try:
                numerics.write_plan(campaign, self.config, base, [arm], None, self.root, name)
            except gate.GateError as error:  # the machine's, an engine that an update of the system broke (`arms.EngineBroken`): the entry stays due
                raise _Stop("the numerics %s of %s stopped for the state of the machine (%s): they are not recorded as skipped, and they are planned when `batch run %s` is run again"
                            % (name, entry["campaign"], error, self.batch.id)) from error
            except (*numerics.ERRORS, OSError) as error:
                return self.record_numerics(entry, "skipped", "the plan was refused: %s" % error)
        found = self.made_numerics(entry, campaign, name, lambda: numerics.run(campaign, self.config, root=self.root, note=self.note, name=name, held=self.hold or True))
        if found is None:
            return
        gate_ = found["arms"][entry["code"]]
        if gate_["pass"] and code.load(entry["code"]).get("exact") and not self.bitwise(gate_):
            return self.record_numerics(entry, "failed", "not exact: the job promises that no number moves, and the arm is %s (mean KL20 %.4g, max %.4g); the gate passed it only "
                                                         "against the limits that a change that moves numbers has" % (str(gate_.get("bitwise") or "n/a"), gate_["arm"]["mean"],
                                                                                                                     gate_["arm"]["max"]))
        self.record_numerics(entry, "passed" if gate_["pass"] else "failed", None if gate_["pass"] else numerics.verdict_text(gate_))

    @staticmethod
    def bitwise(gate_: dict) -> bool:
        """Whether the arm of a gate reproduced its baseline bit for bit: `kl.gate`'s `exact` is true (the baseline was exactly 0 and the arm's mean and maximum KL20 are 0 with
        every argmax the baseline's) and the expert caches held one number of experts: `not comparable` is no proof, and neither is an `exact` whose word says that the number of
        experts was not found in the log (`numerics.bitwise_word`), which engines/README.md makes a condition of a bitwise claim."""
        word = str(gate_.get("bitwise"))
        return gate_.get("exact") is True and not word.startswith("not comparable") and "not found in the log" not in word

    # ---- the turns

    def begin(self, kind: str) -> dict:
        turn = {"kind": kind, "start": _now(), "end": None}
        self.data["turns"].append(turn)
        self.save()
        self.journal("%s turn %d starts" % (kind, len(self.data["turns"])))
        return turn

    def end(self, turn: dict) -> None:
        turn["end"] = _now()
        self.save()

    def refused(self, error: powerlog.PowerOffError) -> str:
        """Why the batch stops when a hold is refused, with the command that goes on: with the person's flag after a power-off, without it while a clock limit is missing, which the flag does not pass."""
        if isinstance(error, powerlog.LimitsError):
            why, flag = str(error), ""
        else:
            why, flag = "%s." % error, powerlog.FLAG + " "
        return "%s The batch goes on, from its files, with `scripts/overgear %sbatch resume %s`" % (why, flag, self.batch.id)

    def gpu_turn(self) -> None:
        turn = self.begin("gpu")
        try:
            try:
                self.gpu_steps()
            except powerlog.PowerOffError as error:  # the machine went off with this batch's turn under way (or twice within a day), or lacks a clock limit: no turn is begun again by the batch itself
                raise _Stop(self.refused(error)) from error
            except launcher.LauncherError as error:
                if error.code != RESERVATION_LOST:
                    raise
                raise _Stop("the launcher dropped the GPU reservation of the turn while it ran (%s): nothing more is run under it, what ran after the loss is not trusted (a series' arm "
                            "is DISTURBED, a check or a numerics run is made again), and `batch resume %s` goes on from the files with a new reservation"
                            % (error, self.batch.id)) from error
        finally:
            self.hold = None
            self.end(turn)

    def gpu_steps(self) -> None:
        """The steps of a GPU turn, inside the reservation and the lock: the checks that need the GPU, then each series with the checks that waited for it and its numerics. The reservation is asked about
        between the steps (`launcher.check_held`): a reservation that the launcher dropped while the runner lived lets it load a model beside the step that runs, and the
        steps stop there."""
        with series.hold_gpu(self.config, "batch %s" % self.batch.id, self.note) as hold:
            self.hold = hold
            for job in self.jobs_in("new"):
                if self.needs_gpu(job):
                    launcher.check_held(hold)
                    self.precheck(job, inside=True)
            for job in self.jobs_in("built"):
                if self.needs_gpu(job):
                    launcher.check_held(hold)
                    self.run_checks(job, inside=True)
            launcher.check_held(hold)
            for entry in self.data["speed"]:
                self.settle_entry(entry, held=True)  # a job that passed just now has its series made, to run in this hold, and one that failed after the series of another entry has no other
                if entry["state"] == "created":
                    launcher.check_held(hold)
                    self.run_series(entry)
                if _numerics_due(entry):
                    launcher.check_held(hold)
                    self.run_numerics(entry)

    def built_for_gpu(self) -> list[dict]:
        """The jobs whose attempt built and whose checks wait for a GPU turn, those that owe a check and wait for their series included."""
        to_run = {entry["code"] for entry in self.data["speed"] if entry["state"] in ("waiting", "created")}
        return [job for job in self.jobs_in("built", "passed") if (self.needs_gpu(job) if job["state"] == "built" else code.owed(job) and job["id"] in to_run)]

    def session_seconds(self) -> float:
        """What a session may last: `code.SESSION_TIMEOUT_S`, or what the budget has left when that is less. `_Stop` when it is less than
        `MIN_SESSION_S`: a session cut that early could do nothing. One that is cut by what the budget has left is `paused` and is no attempt of its driver (`code.attempt`)."""
        left = self.deadline - _clock()
        if left < MIN_SESSION_S:
            raise _Stop(MINUTES_ENDED + "%d minutes has less than %d minutes left: no session starts" % (self.data["budget_minutes"], MIN_SESSION_S // 60))
        return min(float(code.SESSION_TIMEOUT_S), left)

    def brain_turn(self) -> None:
        """One attempt after the other, under the GPU lock and with no reservation, which would refuse the load of the brain. The brain is stopped before the lock is let go (`release_brain`): what waits for the lock may
        start an engine of its own. The jobs that are `ready` again when the last one has had its attempt go on in the same turn, unless something waits for a GPU turn: another turn would load the brain again."""
        self.wait_for_window(session=True)  # before the lock: a batch that waits holds nothing
        turn = self.begin("brain")
        self.unapplied = False
        try:
            with series.gpu_lock(self.note, "batch %s" % self.batch.id):
                try:
                    self.attempts()
                finally:
                    self.release_brain()
        finally:
            self.end(turn)

    def ready_now(self) -> list[dict]:
        """The jobs that wait for an attempt, none while something waits for a GPU turn. Asked inside a brain turn."""
        self.settle_speed(held=True)
        return [] if self.gpu_pending() else self.jobs_in("ready")

    def attempts(self) -> None:
        started, ready = _clock(), []
        while ready := ready or self.ready_now():
            self.check_budget()
            waiting = self.built_for_gpu()
            if waiting and _clock() - started >= BRAIN_TURN_MINUTES * 60:  # attempts go on only so long while built jobs wait for their checks
                self.journal("brain turn %d ends before the next attempt: %d job%s built and waiting for its GPU checks after %d minutes"
                             % (len(self.data["turns"]), len(waiting), "" if len(waiting) == 1 else "s", (_clock() - started) // 60))
                break
            job = self.job(self.take(ready)["id"])
            driver = self.driver_of(job)
            if driver is None:
                worn = job["attempts"] and job["attempts"][-1]["outcome"] == code.REPEATS
                code.set_state(job, "failed", "no driver can make another attempt (Claude may make %d attempts in this batch, and has made %d)%s"
                               % (self.data["claude_cap"], self.data["claude_used"], "; the last session repeats itself: %s" % job["attempts"][-1]["why"] if worn else ""))
                self.journal("job %s failed: %s" % (job["id"], job["why"]))
                continue
            if not self.window_open(session=True):  # the last minutes of the window: the session would be cut at its end, and thrown away
                break
            self.session_seconds()  # no brain is loaded for a session that the budget would not let start
            model = self.load_brain(job) if driver == "local" else None
            if driver == "local" and model is None:
                ready.insert(0, job)  # what is left of the brains repeats itself on it: `driver_of` says who has it now
                continue
            self.attempt(job, driver, model)

    def driver_of(self, job: dict) -> str | None:
        """The driver of the job's next attempt, within what the batch may still ask of Claude. The local one has no more of a job on which every model that can still be asked for repeated itself."""
        local = True
        with contextlib.suppress(drivers.DriverError):  # no brain is set: `load_brain` says so, as it does when none starts
            local = not self.brains(job["kind"]) or self.first_brain(job) is not None
        return code.next_driver(job, self.config, self.data["claude_cap"] - self.data["claude_used"], local)

    def take(self, ready: list[dict]) -> dict:
        """Takes the job of the next attempt out of `ready`: the first whose session runs on the model that is loaded, because a load takes minutes (142 to 156 s), else the first
        of all. With nothing loaded the first one of the model that has `brain_options` comes before them: it can be started with them only while no other model is up
        (`use_what_runs`). The launcher is asked only when the jobs that are left run on more than one model."""
        models = []
        for job in ready:
            model = None
            with contextlib.suppress(drivers.DriverError):  # no brain is set: `load_brain` says so at that job's turn
                if self.driver_of(job) == "local":
                    model = self.first_brain(job)
            models.append(model)
        first = None
        if len(set(models) - {None}) > 1:
            first = launcher.running_model(self.url, self.api_key) or next((model for model in models if model and self.options_of(model)), None)
        return ready.pop(models.index(first) if first and first in models else 0)

    def options_of(self, model: str) -> dict | None:
        """The options that the batch starts `model` with: `brain_options` are those of the model that `claude_code.model` names, and the launcher refuses them for another."""
        return self.brain_options if model == (self.config.get("claude_code") or {}).get("model") else None

    def brains(self, kind: str) -> list[str]:
        """The models that an attempt on a job of `kind` can run on, in the order in which they are asked for: the kind's own (`drivers.brain`), then those that drove a tool when they were checked (`brain.passed`), without
        the ones that did not start in this run, and last the ones that a job was taken from in this run because they repeated themselves on it. A batch that names its brain has that one alone: the exams of a model are for
        no other to answer."""
        from overgear import brain  # here: brain imports exams, which imports this module

        others = [] if self.data.get("brain") else brain.passed(self.config)
        able = [model for model in dict.fromkeys((drivers.brain(self.config, kind), *others)) if model not in self.unable]
        return sorted(able, key=self.worn.__contains__)

    def first_brain(self, job: dict) -> str | None:
        """The first of `brains` that is not worn out on the job, None when each is."""
        return next((model for model in self.brains(job["kind"]) if not code.worn_out(job, model)), None)

    def load_brain(self, job: dict) -> str | None:
        """Have the launcher serve a model for the next attempt on `job`, and return its id: the first of `brains` that starts, without those that are `code.worn_out` on it. For each that did not (`BRAIN_FAULTS`) the journal and a notice say once, to
        the user, which one goes on in its place; the configuration stays as it is. None when those that are left are all worn out on this job: they can do the others. With none left the batch stops with the launcher's words, and so it does for what says nothing of the model (the GPU is reserved by
        another command for longer than the request waits, a benchmark runs, the options are refused, somebody stopped the load, no answer)."""
        failed, cause = [], None
        for model in self.brains(job["kind"]):
            if code.worn_out(job, model):
                self.worn.add(model)
                continue
            try:
                self.load(model)
            except launcher.LauncherError as error:
                options = self.options_of(model)
                said = "the brain %s could not be %s for the attempts of batch %s: %s" % (model, "started with %s" % json.dumps(options) if options else "loaded", self.batch.id, error)
                if not self.cannot_start(model, error):
                    raise BatchError("; ".join((*self.unable.values(), said))) from error
                self.unable[model], cause = said, error
                failed.append(model)
                continue
            for each in failed:
                sentence = "Il motore di overgear %s non parte: i lavori sul codice vanno avanti con %s." % (each, model)
                self.journal("%s (%s)" % (sentence, self.unable[each]))
                notice.tell("overgear", sentence)
            return model
        if self.brains(job["kind"]):
            for model in failed:
                self.journal(self.unable[model])
            return None
        raise BatchError("; ".join(self.unable.values())) from cause

    def cannot_start(self, model: str, error: launcher.LauncherError) -> bool:
        """Whether the refusal says that `model` itself does not start (`BRAIN_FAULTS`). `launch_failed` is the launcher's answer for a load that somebody stopped too (the button of the page, `firemine stop`, a restart of
        the launcher, the reservation of another command during a start of `start_brain`), and for an engine that a signal from outside ended: the launcher's status says which (`brain._not_its_doing`)."""
        from overgear import brain  # here: brain imports exams, which imports this module

        if error.code not in BRAIN_FAULTS:
            return False
        return error.code != "launch_failed" or brain._not_its_doing(model, launcher._engine_status(self.url, self.api_key), ("failed",)) is None

    def load(self, model: str) -> None:
        """Ask the launcher for `model` (`launcher.load_model`), or, when it has options of the batch's (`options_of`), start it with them (`start_brain`). `launcher.LauncherError` when the launcher does not serve it."""
        wait_s = launcher.load_wait_s(self.config)
        jobs.set_status("batch %s: loading the brain %s" % (self.batch.id, model))
        if self.options_of(model):  # an empty object starts nothing of its own
            self.start_brain(model, wait_s)
            return
        if launcher.running_model(self.url, self.api_key) != model:  # one that is up is not loaded again, and is still whoever's it was
            self.ours.add(model)
        launcher.load_model(self.url, self.api_key, model, wait_s=wait_s)
        self.ours &= {model}  # what the turn had loaded before has given its place to this model: the same one, loaded later, is somebody else's
        self.started = None

    def start_brain(self, brain: str, wait_s: float) -> None:
        """Make the launcher's engine run `brain` with `brain_options`. The batch stops no engine that it did not start, and it does not wait for one either.
        A brain that is up and that this run started is used as it is. A brain that is up and that this run did not start (the user's chat, a run that was
        killed) is used as it is too, with the launcher's own options, which the launcher does not report. Another model that is up is replaced through the
        launcher's own `/v1` switch (`launcher.load_model`, as without `brain_options`), and the brain that comes of it is the launcher's, with its options. The
        journal says once in each brain turn that `brain_options` were not applied, and why; the next GPU turn's reservation stops that engine, and the brain turn
        after it starts the brain with the options. With nothing up the start goes to the launcher, which refuses it `engine_busy` while an engine is stopping
        (asked again until `wait_s` is over, and the other model that a request of the user's loads in the meantime is handled as above). The engine is the run's
        from the launcher's yes (`on_accepted`), not before: a refused or interrupted start has stopped nothing of the user's."""
        if self.use_what_runs(brain, wait_s):
            return
        self.ours, self.started = set(), None  # nothing is up; the next start is the turn's from the launcher's yes

        def accepted() -> None:
            self.ours, self.started = {brain}, brain

        launcher.start_model(self.url, self.api_key, brain, self.brain_options, wait_s=wait_s, on_accepted=accepted, on_busy=lambda: self.use_what_runs(brain, wait_s))

    def use_what_runs(self, brain: str, wait_s: float) -> bool:
        """Whether an engine is up that the sessions can use without a start of the batch's: the brain (as the launcher started it), or another model, which
        the launcher's own switch replaces by the brain. False when no engine is starting or ready."""
        running = launcher.running_model(self.url, self.api_key)
        if running is None:
            return False
        if running == brain:
            if self.started != brain and not self.unapplied:
                self.unapplied = True
                self.journal("the brain %s is already loaded and the batch did not start it: `brain_options` were not applied, and the sessions use it as the launcher "
                             "started it, because the batch stops no engine that it did not start" % brain)
            return True
        whose = "which this batch asked the launcher for" if running in self.ours else "and the batch did not start it"
        if not self.unapplied:
            self.unapplied = True
            self.journal("the model %s is loaded, %s: the brain %s is loaded through the launcher's own switch, with the launcher's options, and `brain_options` were not applied"
                         % (running, whose, brain))
        self.ours.add(brain)
        launcher.load_model(self.url, self.api_key, brain, wait_s=wait_s)
        self.ours, self.started = {brain}, None
        return True

    def release_brain(self) -> None:
        """Stop the model that this turn had the launcher load, if it is still up: the card is free for whoever takes the lock next, and the user's next request loads the model with the launcher's own options. Called at the
        end of each brain turn, and at every end of a run for a turn that a signal cut in here. A brain that is down already, one that the turn found up, and another model that somebody loaded meanwhile are not stopped; a launcher
        that cannot stop it is said in the journal, and the run ends as it did. The requests that the brain serves finish first, the user's among them, except when a pause, the end of the window or a SIGTERM ends the turn: whoever sent it does not wait."""
        if not self.ours:
            return
        cut = not isinstance(sys.exception(), (Exception, type(None)))
        brain = launcher.running_model(self.url, self.api_key)
        if brain in self.ours and launcher.put_out(self.url, self.api_key, brain, self.journal, at_once=cut):
            self.journal("the brain %s that the batch had loaded is stopped: the card is free for whoever has the GPU lock next" % brain)
        self.ours, self.started = set(), None  # not before: an interrupt in the stop (a SIGTERM) leaves it for the release that ends the run

    def attempt(self, job: dict, driver: str, model: str | None) -> None:
        """One attempt of `driver` on the job, with the checks after it that need no GPU. `model` is the one that is up for a `local` attempt (`load_brain`), and the session names it: the launcher loads what a request names."""
        before = job["drivers_used"].get("claude", 0)
        config, by = (drivers.with_brain(self.config, model), "%s on %s" % (driver, model)) if model else (self.config, driver)
        jobs.set_status("batch %s: attempt of %s by %s" % (self.batch.id, job["id"], by))
        self.in_attempt = True
        try:
            try:
                result = code.attempt(job["id"], driver, config, runner=self.runner, note=self.note, timeout_s=self.session_seconds(),
                                      counts=lambda: self.cause is None)  # a session that a pause or the window's end stopped is no attempt of its driver
            finally:
                made = self.job(job["id"])["drivers_used"].get("claude", 0) - before  # an interrupted attempt counts, as it does against its driver
                if made:
                    self.data["claude_used"] += made
                    self.save()
            self.journal("job %s: attempt %d by %s %s%s" % (job["id"], result["n"], by, result["outcome"], ": " + result["why"] if result["why"] else ""))
            if result["outcome"] == code.REPEATS:
                self.journal("La sessione di %s sul lavoro %s ripeteva sempre la stessa azione, senza andare avanti, ed è stata fermata. Non è un giudizio sul lavoro: %s"
                             % (model or "Claude", job["id"], self.after_a_repetition(job["id"], model)))
            self.settle_job(job["id"], held=True)  # the checks that need no GPU: part of the attempt, so that the budget does not cut between them
        finally:
            self.in_attempt = False

    def after_a_repetition(self, code_id: str, model: str | None) -> str:
        """What becomes of a job whose session on `model` (None: Claude's) repeated itself, in the user's words."""
        job = self.job(code_id)
        driver = self.driver_of(job) if job["state"] == "ready" else None
        if driver is None:
            return "nessun altro può provarci."
        if model is None or not code.worn_out(job, model):
            return "ci riprova un'altra sessione, che sa che cosa veniva ripetuto."
        return "è la seconda volta, e il lavoro passa a %s." % (self.first_brain(job) if driver == "local" else "Claude")

    # ---- the run

    def go(self) -> int:
        if threading.current_thread() is not threading.main_thread() or not callable(signal.getsignal(signal.SIGTERM)):
            # the watcher's signal is a SystemExit only in the main thread and only with `jobs.sigterm_unwinds`, which `run` installs; otherwise it would kill the process
            raise BatchError("the batch runner runs in the main thread, under `jobs.sigterm_unwinds()` (`overgear.batch.run` does both): its pause is a SIGTERM")
        data = self.data
        data.update(state="running", why=None)
        self.save()
        self.deadline = _clock() + data["budget_minutes"] * 60
        self.journal("run starts: %d code jobs, %d speed series, %d minutes, Claude has made %d of %d attempts%s"
                     % (len(data["codes"]), len(data["speed"]), data["budget_minutes"], data["claude_used"], data["claude_cap"],
                        "" if self.span is None else ", window %s" % _hours(self.span)))
        try:
            self.stop_recorded()  # before the watcher: its SystemExit would end the run here, outside the loop that reads the cause
            self.thread = threading.get_ident()
            self.watcher = threading.Thread(target=self.watch, name="overgear-watcher-" + self.batch.id, daemon=True)
            self.watcher.start()
            while True:
                try:
                    self.check_watcher()
                    self.wait_for_window()
                    self.stop_if_paused()
                    self.settle()
                    if self.finished():
                        self.stop_watching()  # in the try: a signal that was sent a moment ago is handled like any other
                        break
                    self.check_budget()
                    if self.gpu_pending():
                        self.gpu_turn()
                    elif self.brain_pending():
                        self.brain_turn()
                    else:
                        raise BatchError("batch %s is not finished and has nothing to run: look at `scripts/overgear batch show %s`" % (self.batch.id, self.batch.id))
                except SystemExit:  # SIGTERM unwinds as one: the watcher's, with its cause recorded, or someone else's, with none
                    with self.guard:
                        cause, self.cause = self.cause, None
                        self.waiting = cause == _WINDOW  # the runner looks at the window itself from here: the watcher does not stop it twice
                        if cause != _WINDOW:
                            self.over.set()  # a pause, or a SIGTERM that is not the watcher's: the run ends, and nothing more is sent
                    if cause == _PAUSE:
                        return self.paused()
                    if cause != _WINDOW:
                        raise
                    self.journal("the window %s has ended: what was running is stopped, and the batch waits for the next one" % _hours(self.span))
            data.update(state="done", why=None)
            self.save()
            self.journal("done: %s" % self.summary())
            return 0
        except _Stop as stop:
            return self.stopped(str(stop))
        except powerlog.PowerOffError as error:  # a build or an attempt that is refused outside the GPU turn (the turn's own refusal is a `_Stop` above): the batch ends with the sentence, not a traceback
            return self.stopped(self.refused(error))
        except BaseException as error:  # Ctrl-C, SIGTERM, an error: the files say where it was, and a second run goes on from them
            try:
                self.stopped(type(error).__name__ + (": %s" % error if str(error) else ""))
            except OSError:
                pass
            raise
        finally:
            self.stop_watching()  # first: nothing signals the runner while the brain is stopped
            self.release_brain()

    def paused(self) -> int:
        self.stop_watching()
        self.data.update(state="paused", why="paused by `batch pause`: `scripts/overgear batch resume %s` goes on" % self.batch.id)
        self.save()
        self.journal("paused: the session, the check or the arm that ran is stopped and the GPU is let go; `scripts/overgear batch resume %s` goes on" % self.batch.id)
        return PAUSED_CODE

    def stopped(self, why: str) -> int:
        self.stop_watching()
        self.data.update(state="stopped", why=why)
        self.save()
        self.journal("stopped: %s" % why)
        return STOPPED_CODE

    def summary(self) -> str:
        counts: dict = {}
        for job in map(code.load, self.data["codes"]):
            counts[code.state_words(job)] = counts.get(code.state_words(job), 0) + 1
        return ", ".join("%d %s" % (number, state) for state, number in sorted(counts.items()))


def run(batch_id: str, config: dict, root: str = "/", note=print, runner=None, budget_minutes: int | None = None) -> int:
    """Run the batch until every job has a verdict, the time budget is used or something stops it; return 0 when it is `done`, `STOPPED_CODE` when it is
    `stopped` (the budget, a loaded brain) and `PAUSED_CODE` when it is `paused`. An error or an interrupt is raised again after the batch is marked
    `stopped`. A second `run` of the same batch goes on from the states on disk (the module's docstring). `config` is the launcher's configuration
    (`firemine.config.load`), `root` the root of the sysfs and procfs the gates read, `note` where the log goes, `runner` the session runner of
    `code.attempt` (None: a real session), `budget_minutes` the minutes of this run, written in BATCH.json in the place of those that it has (None: those).

    The runner is not driven by a model while it measures, so every `ANTHROPIC_*` variable is removed from this process's environment first. SIGTERM
    unwinds (`jobs.sigterm_unwinds`): the reservation and the lock are released, and `code.attempt` stops its session's group. A pause (`PAUSE_FILE`)
    is that too, with a cause that `go` reads: the batch is `paused` and `run` returns `PAUSED_CODE`; the end of the window (`window`) is the same stop,
    after which the batch waits for the next window in this process and goes on."""
    for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
        del os.environ[name]
    batch = Batch.open(batch_id)
    if budget_minutes is not None:
        check_budget(budget_minutes)
    with jobs.sigterm_unwinds(), _one_runner(batch):
        if budget_minutes is not None:
            batch.write({**batch.read(), "budget_minutes": budget_minutes})
        return _Run(batch, config, root, note, runner).go()


# ------------------------------------------------------------------ pause and resume

def _holder() -> str | None:
    """What the process that holds the lab's `RUN.lock` wrote in it (a batch's id; `another batch` when it wrote nothing), or None when nobody holds it."""
    with open(os.path.join(batch_root(), RUN_LOCK), "a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            return handle.read().strip() or "another batch"
    return None  # closing the file let the lock go again


def pause(batch_id: str) -> None:
    """Ask the runner of the batch to give the GPU back: write `PAUSE` in the batch's directory (the runner's watcher looks for it every `PAUSE_POLL_S`).
    Nothing is waited for: `batch show` says `paused` when the runner has stopped. A batch that nobody runs keeps its next run from starting. BatchError
    for a batch that does not exist and for one that is `done`."""
    found = Batch.open(batch_id)
    if found.read()["state"] == "done":
        raise BatchError("batch %s is done: there is nothing to pause" % batch_id)
    fsio.write_text(os.path.join(found.dir, PAUSE_FILE), _now() + "\n")
    found.journal("batch", "pause requested: the runner stops what it started and lets the GPU go within %g s of its next look" % PAUSE_POLL_S)


def lift(batch_id: str) -> None:
    """Take the pause back and start nothing: remove `PAUSE`, so that whoever runs the batch next goes on. BatchError for a batch that does not exist."""
    found = Batch.open(batch_id)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(os.path.join(found.dir, PAUSE_FILE))
    found.journal("batch", "resumed: the pause is taken back, and the next run goes on from the states of the jobs")


def resume(batch_id: str) -> str:
    """Take the pause back (`lift`) and go on: start the runner as a detached job (`batch run`'s), whose id is returned. BatchError for a batch
    that does not exist or is `done`, and while a runner holds the lab's `RUN.lock` (the pause has not taken effect yet, or another batch runs), with nothing
    changed."""
    found = Batch.open(batch_id)
    if found.read()["state"] == "done":
        raise BatchError("batch %s is done: there is nothing to resume" % batch_id)
    running = _holder()
    if running:
        raise BatchError("%s is being run by another process: wait until it has stopped%s, then resume batch %s" % (holder_words(running), _look_at(running), batch_id))
    lift(batch_id)
    return jobs.submit(found, ["batch", "run", batch_id, "--here"])


# ------------------------------------------------------------------ commands

ERRORS = series.ERRORS + code.ERRORS + (BatchError,)


def describe(batch: Batch) -> list[str]:
    """The lines `show` prints: the batch's state, the budget and Claude's share, one line per job and per speed series, the turns."""
    data = batch.read()
    lines = ["%s: %s%s (%s)" % (data["id"], data["state"], ": " + data["why"] if data["why"] else "", batch.dir),
             "budget: %d minutes per run; Claude has made %d of %d attempts" % (data["budget_minutes"], data["claude_used"], data["claude_cap"])]
    if data["waiting_s"]:
        lines.append("waited for the window: %d minutes in all" % round(data["waiting_s"] / 60))
    for code_id in data["codes"]:
        job = code.load(code_id)
        lines.append("job %s: %s%s%s" % (code_id, code.state_words(job), " (%s)" % job["label"] if job["label"] else "", ": " + job["why"] if job["why"] else ""))
    for entry in data["speed"]:
        lines.append("series %s of %s, for job %s: %s%s%s" % (entry["sid"], entry["campaign"], entry["code"], entry["state"],
                                                            ": " + entry["why"] if entry["why"] else "", _numerics_text(entry)))
    lines.append("turns: %s" % (" ".join("%s%s" % (turn["kind"], "" if turn["end"] else "(running)") for turn in data["turns"]) or "none"))
    return lines


def _cmd_new(args) -> int:
    codes = [code_id for code_id in args.codes.split(",") if code_id]
    from overgear import improve  # it imports this module

    try:
        speed = {code_id: improve.speed_of(code_id) for code_id in codes}
    except improve.ImproveError as error:  # the file of a loop that cannot be read
        raise BatchError(str(error)) from None
    batch = Batch.open(new(codes, [entry for entry in speed.values() if entry is not None], args.budget_minutes))
    print("batch %s made: %s" % (batch.id, batch.dir))
    for code_id, entry in speed.items():
        print("no speed: no loop made %s" % code_id if entry is None else "speed: %s on %s, series %s (%s)" % (code_id, entry["campaign"], entry["sid"], " ".join(entry["spec"]["workloads"])))
    print("next: scripts/overgear batch run %s" % batch.id)
    return 0


def _cmd_run(args) -> int:
    batch = Batch.open(args.id)
    if args.budget_minutes is not None:
        check_budget(args.budget_minutes)
    if not args.here:
        job_id = jobs.submit(batch, ["batch", "run", args.id, "--here"] + ([] if args.budget_minutes is None else ["--budget-minutes", str(args.budget_minutes)]) + (["--root", args.root] if args.root != "/" else []))
        jobs.announce(batch.named(), job_id, command="batch wait")
        return 0
    result = run(args.id, firemine_config.load(), root=args.root, note=_say, budget_minutes=args.budget_minutes)
    for line in describe(batch):
        print(line)
    print("next: scripts/overgear batch %s %s" % ({0: "show", PAUSED_CODE: "resume"}.get(result, "run"), args.id))
    return result


def _cmd_wait(args) -> int:
    return jobs.wait(Batch.open(args.id).named(), args.job, args.max_minutes, command="batch wait")


def _cmd_show(args) -> int:
    for line in describe(Batch.open(args.id)):
        print(line)
    return 0


def _cmd_pause(args) -> int:
    pause(args.id)
    print("batch %s: pause requested: the runner stops what it started and gives the GPU back within a few seconds (%g s between its looks, then the time its "
          "processes take to stop); a batch that is not running starts no more until it is resumed" % (args.id, PAUSE_POLL_S))
    print("next: scripts/overgear batch show %s (it says paused when the runner has stopped), then scripts/overgear batch resume %s" % (args.id, args.id))
    return 0


def _cmd_resume(args) -> int:
    found = Batch.open(args.id)
    job_id = resume(args.id)
    jobs.announce(found.named(), job_id, command="batch wait")
    return 0


def _cmd_batch(args) -> int:
    return {"new": _cmd_new, "run": _cmd_run, "wait": _cmd_wait, "show": _cmd_show, "pause": _cmd_pause,
            "resume": _cmd_resume}[args.batch_command](args)


EXIT_CODES = ("exit code 0: the batch is done. %d: it stopped before every job had a verdict (the time budget, a brain that was loaded during a GPU "
              "turn); `batch run` again goes on. %d: it was paused (`batch pause`); `batch resume` goes on. 1: an error (a message on stderr); `batch run` "
              "again goes on. 143: stopped by SIGTERM." % (STOPPED_CODE, PAUSED_CODE))


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "batch", "batches of code jobs: new, run, wait, show, pause, resume", cli.guarded(_cmd_batch, ERRORS))
    actions = group.add_subparsers(dest="batch_command", metavar="ACTION", required=True)

    new_ = actions.add_parser("new", help="make a batch of code jobs", description="make a batch of code jobs")
    new_.add_argument("--codes", required=True, metavar="c1,c2", help="the ids of the code jobs, comma-separated")
    new_.add_argument("--budget-minutes", type=int, default=DEFAULT_BUDGET_MINUTES,
                      help="the time one run may take; no unit of work starts after it (default %(default)d)")

    run_ = actions.add_parser("run", help="run a batch as a detached job (--here: in this process)", description="run a batch as a detached job",
                              epilog=EXIT_CODES, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_.add_argument("id", help="the batch's id: b1, b2, ...")
    run_.add_argument("--here", action="store_true", help="run in this process, not as a job: what the job itself does")
    run_.add_argument("--budget-minutes", type=int, metavar="N", help="the minutes of this run, kept for the next ones too (default: those that the batch has)")
    run_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    wait_ = actions.add_parser("wait", help="print the log of a job of a batch as it arrives and return its exit code (124: still running)",
                               description="print the log of a job of a batch as it arrives and return its exit code (124: still running)")
    wait_.add_argument("id")
    wait_.add_argument("job")
    wait_.add_argument("--max-minutes", type=float, default=jobs.DEFAULT_MAX_MINUTES,
                       help="give up after this long and return 124, the job keeps running (default %(default)g)")

    show = actions.add_parser("show", help="print a batch's state, its jobs, its series and its turns", description="print a batch's state, its jobs, its series and its turns")
    show.add_argument("id")

    pause_ = actions.add_parser("pause", help="ask a batch's runner to stop and give the GPU back",
                                description="ask a batch's runner to stop what it started and give the GPU back; resume goes on")
    pause_.add_argument("id")

    resume_ = actions.add_parser("resume", help="take a pause back and run the batch again as a detached job",
                                 description="take a pause back and run the batch again as a detached job")
    resume_.add_argument("id")
