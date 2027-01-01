"""Calibration: measure every runnable engine of one model once, then keep the fastest.

The launcher chooses between engines by measured decode speed (matrix._decide). A model that more
than one engine can run is measured the first time it is started: each engine in turn is started,
run through the quick benchmark suite and stopped. An engine that does not start or yields no
measurement, and that no update of the system broke, is recorded as failed for this model and machine in <data>/calibration.json and is
left out of the choice until a forced calibration tries it again. An engine that was told to stop
(the Stop button, the launcher's own end, the PC turned off), or that hangs on a card that does not
answer, has not failed: nothing is recorded of it, and the calibration ends there.

A calibration can be given the start to measure (`start`: an engine, its options and its
`config_patch`), which is how overgear's `adopt` measures a start before it writes it in the
registry. That start alone is measured, whatever was measured before, and nothing is started after
it. Until the registry has that start for the model, the measurement is not the model's own, and
each reader of a calibration's results tells the two apart:
- `matrix.evaluate`, which chooses the engine and whose rows the Control Center shows (the measured
  speed, the engines still to be measured), reads the records of bench.json through `ModelRecords`:
  the record of a given start names it (`launch.start`), and is left out while the registry has
  another one;
- the job's own `choice` is what the launcher chooses once the registry has that start, or null when
  the start could not be measured;
- `failures`, the matrix's `calibration` gate, never hears of a given start that fails: only the job
  says it;
- the page's list of benchmarks (`GET /api/bench`) is a history, and has them all;
- `adopt` (overgear/adopt.py, `_quick_record`) takes the record that names the start it asked for,
  and no other.
"""
from __future__ import annotations

import os
import threading
import time
import uuid

from . import benchdb as benchdb_module
from .jsonstore import JsonStore
from .supervisor import ACTIVE_STATES, CARD_STUCK

SCHEMA_VERSION = 1
SUITE = "quick"
ENGINE_STOPPED = "engine_stopped"  # the error code of a step whose engine was told to stop, which is no failure of the engine
NOT_STARTED = "not_started"  # of one whose start the launcher refused, after it was planned: what other programs use of the card left too little of it (`httpd.App.start_engine`), which says nothing of the engine either


class CalibrationError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ModelRecords:
    """The benchmark records as the matrix asks for them (`latest`), without those of a start that was given to a
    calibration and that the registry does not have for the model now. With `start`, as they will be read once the
    registry has that one."""

    def __init__(self, benchdb, registry, start=None):
        self._benchdb = benchdb
        self._registry = registry
        self._start = start

    def latest(self, model_id: str, engine: str, hardware_key: str, suite: str):
        """`BenchDB.latest` of the model's own records."""
        wanted = {"model_id": model_id, "engine": engine, "hardware_key": hardware_key, "suite": suite}
        for record in self._benchdb.records():  # the newest first
            if all(record.get(key) == value for key, value in wanted.items()) \
                    and benchdb_module._decode_median(record) is not None and self.own(record):
                return record
        return None

    def own(self, record: dict) -> bool:
        """Whether `record` is of a start that the model has now."""
        given = (record.get("launch") or {}).get("start")
        if given is None:
            return True
        adopted = self._start or ((self._registry.get(record["model_id"]) or {}).get("options") or {}).get("start")
        return adopted is not None and {"config_patch": None, **adopted} == given  # the registry's may lack the key


class Calibrator:
    def __init__(self, app, data_dir: str, poll_s: float = 0.5):
        self.app = app
        self.poll_s = poll_s
        self._store = JsonStore(os.path.join(data_dir, "calibration.json"), SCHEMA_VERSION, {"failures": {}}, good=True)
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._job = None

    # ------------------------------------------------------------ recorded failures

    @staticmethod
    def _key(model_id: str, hardware_key: str) -> str:
        return "%s\n%s" % (model_id, hardware_key)

    def failed(self, model_id: str, hardware_key: str) -> dict:
        """engine -> {"error", "at"}: why it did not run, and when, for this model on this machine."""
        return self._store.read()["failures"].get(self._key(model_id, hardware_key), {})

    def failures(self, model_id: str, hardware_key: str) -> dict:
        """engine -> why it did not run."""
        return {engine: entry["error"] for engine, entry in self.failed(model_id, hardware_key).items()}

    def _record_failure(self, key: str, engine: str, error: str) -> None:
        with self._store.update() as data:
            data["failures"].setdefault(key, {})[engine] = {"error": error, "at": time.time()}

    def _forget(self, key: str, engines=None) -> None:
        with self._store.update() as data:
            if engines is None:
                data["failures"].pop(key, None)
            else:
                for engine in engines:
                    data["failures"].get(key, {}).pop(engine, None)

    # ------------------------------------------------------------ job

    def job(self):
        with self._lock:
            return None if self._job is None else {**self._job, "engines": [dict(s) for s in self._job["engines"]]}

    def running(self) -> bool:
        with self._lock:
            return bool(self._job) and self._job["state"] == "running"

    def cancel(self) -> None:
        if self.running():
            self._cancel.set()

    def start(self, model_id: str, then_start: bool = True, force: bool = False, engines=None, start=None) -> dict:
        """Measure the engines of `model_id` that have no measurement yet (all of them with
        `force`), then start the fastest one unless `then_start` is false. `engines` limits the
        calibration, and what `force` forgets, to those engines. `start` ({"engine", "options",
        "config_patch"}, checked by `App.calibrate`) is measured in the place of all of them; the
        job says it (`start`, null for the model's own)."""
        app = self.app
        entry = app.registry.get(model_id)
        if entry is None or not entry.get("descriptor") or entry.get("error"):
            raise CalibrationError("unknown_model", "no usable registered model %r" % model_id)
        with self._lock:
            if self._job and self._job["state"] == "running":
                raise CalibrationError("calibration_running", "a calibration is already running")
            state = app.supervisor.status()["state"]
            if state == "stuck":
                raise CalibrationError("card_stuck", CARD_STUCK)
            if state in ACTIVE_STATES:
                raise CalibrationError("engine_busy", "an engine is running; stop it first")
            hardware = app.decision_hardware()  # as a start of each engine is judged: what other programs hold and do not use can be moved off the card
            key = self._key(model_id, app.hardware_key(hardware))
            if start is not None:
                plan, then_start = [start["engine"]], False
            else:
                if force:
                    self._forget(key, engines)
                rows = app.decide(entry["descriptor"], hardware)["engines"]
                plan = [name for name, row in rows.items() if row["runnable"] and (force or not row["measured"])
                        and (engines is None or name in engines)]
            self._cancel.clear()
            self._job = {"id": uuid.uuid4().hex[:12], "model_id": model_id, "state": "running", "start": start,
                         "then_start": bool(then_start), "started_at": time.time(), "finished_at": None,
                         "engines": [{"engine": name, "state": "pending", "decode_tok_s": None, "error": None}
                                     for name in plan],
                         "choice": None, "error": None}
        threading.Thread(target=self._run, args=(model_id, key, start), daemon=True, name="calibrate").start()
        return self.job()

    def _step(self, index: int, **changes) -> None:
        with self._lock:
            self._job["engines"][index].update(changes)

    def _finish(self, **changes) -> None:
        with self._lock:
            self._job.update(finished_at=time.time(), **changes)

    def _run(self, model_id: str, key: str, start) -> None:
        app = self.app
        try:
            for index, step in enumerate(self.job()["engines"]):
                if self._cancel.is_set():
                    break
                try:
                    self._step(index, state="measured", decode_tok_s=self._measure(model_id, index, step["engine"], start))
                    if app.supervisor.status()["state"] == "stuck":  # at the stop that ended its measure: no other engine is started on this card
                        self._finish(state="failed", error=CARD_STUCK)
                        return
                except CalibrationError as error:
                    if app.supervisor.status()["state"] == "stuck":  # whatever the engine failed at, the card is the reason
                        error = CalibrationError("card_stuck", CARD_STUCK)
                    self._step(index, state="failed", error=str(error))
                    if self._cancel.is_set():
                        break
                    if error.code in (ENGINE_STOPPED, "card_stuck"):  # the next engine would only be stopped in its turn, or refused
                        self._finish(state="failed", error=str(error))
                        return
                    if start is not None:  # it says nothing of the engine's other starts, and nothing was measured to choose by
                        self._finish(state="done")
                        return
                    if error.code != NOT_STARTED and step["engine"] not in app.engine_problems():  # an update of the system broke it since the plan: it is measured once it is repaired
                        self._record_failure(key, step["engine"], str(error))
            if self._cancel.is_set():
                self._finish(state="failed", error="stopped before every engine was measured")
                return
            decision = app.decide(app.registry.get(model_id)["descriptor"], app.decision_hardware(), start=start)
            choice = decision["choice"]
            if choice and not decision["engines"][choice]["runnable"]:  # the matrix names an engine that is not built when none that is ran
                choice = None
            if self.job()["then_start"] and choice:
                app.start_engine(model_id, None, {})
            self._finish(state="done", choice=choice)
        except Exception as error:  # reported through the job; the thread never dies silently
            self._finish(state="failed", error=str(error))

    def _measure(self, model_id: str, index: int, engine: str, start) -> float:
        """Start `engine` (with `start` when one was given, else as the model starts), run the quick suite,
        stop it; the median decode speed."""
        app, supervisor = self.app, self.app.supervisor
        self._step(index, state="loading")
        try:
            try:
                app.start_engine(model_id, engine, {}, start)
            except Exception as error:
                refused = getattr(error, "status", 500) < 500  # an `httpd.ApiError` for the start, and no engine was run
                raise CalibrationError(NOT_STARTED if refused else "engine_failed", str(error)) from error
            supervisor.wait_for(("ready", "failed", "stopped", "stuck"), supervisor.start_timeout_s + supervisor.stop_wait_s)
            if supervisor.status()["state"] != "ready":
                raise self._engine_ended()
            self._step(index, state="measuring")
            app.bench.start(SUITE, app.bench_context())
            while True:
                bench_job = app.bench.job()
                if not bench_job or bench_job["state"] != "running":
                    break
                time.sleep(self.poll_s)
            if not bench_job or bench_job["state"] != "done":
                # an engine that ended during the suite says why itself; its requests fail before its process is gone
                if supervisor.wait_for(("failed", "stopped"), supervisor.stop_grace_s):
                    raise self._engine_ended()
                raise CalibrationError("bench_failed", (bench_job or {}).get("error") or "the benchmark gave no result")
            median = ((bench_job["record"]["summary"].get("decode_tok_s") or {}).get("median"))
            if median is None:
                raise CalibrationError("bench_failed", "the benchmark measured no decode speed")
            return median
        finally:
            supervisor.stop(wait=True, timeout=supervisor.stop_wait_s)

    def _engine_ended(self) -> CalibrationError:
        """Why the engine that was being measured runs no more: ENGINE_STOPPED when the launcher stopped it or it was
        told to stop from outside (Supervisor.told_to_stop), else `engine_failed` with the first and the last line
        of its error."""
        supervisor = self.app.supervisor
        status = supervisor.status()
        lines = (status.get("error") or "the engine did not become ready").splitlines()
        if status["state"] == "stopped" or supervisor.told_to_stop():
            how = " (%s)" % lines[0] if status.get("error") else ""
            return CalibrationError(ENGINE_STOPPED, "the engine was stopped before it was measured" + how)
        return CalibrationError("engine_failed", "; ".join([lines[0]] + lines[-1:] if len(lines) > 1 else lines))
