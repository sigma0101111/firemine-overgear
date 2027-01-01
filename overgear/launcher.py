"""Client of the launcher's GPU reservation (firemine/httpd.py: POST /api/gpu/reserve, /renew, /release).

An overgear command that runs while the launcher's engine is up (the local model that drives Claude Code) hands the GPU
over first: the launcher stops its engine and makes the model's next request wait, instead of fail, until the command
releases the GPU. `reservation` is that hand-over as a context manager; without a launcher the command goes on with the
GPU lock alone (gate.gpu_lock) and says so. The hand-over can be lost while the command lives (the launcher restarted without it, or dropped it
after a holder that said nothing for 900 s): the id that `reservation` yields (`Hold`) says so, `lost` and `check_held` read it, and what the
command measured meanwhile is not to be trusted.

The client also makes the launcher's engine serve a model: `load_model` the way Claude Code does (one `/v1` request that names it, so the launcher loads
the model with its own options) and `start_model` with options of the caller's (`POST /api/engine/start`), which `stop_engine` ends (`wait_while_stopping` waits for a stop that
someone else began). Whoever has it load a model holds the GPU lock and leaves the card free when it lets go of it (`guest`, `put_out`). And it has the launcher measure a model with a start that the registry does not have (yet), `calibrate` (`POST /api/calibrate`).
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator

from firemine.mediajobs import ACTIVE as MEDIA_RUNS
from firemine.supervisor import ACTIVE_STATES, CARD_STUCK

# The launcher answers a reservation after it has stopped its engine, which waits first for the /v1 requests in flight (at most
# 120 s) and for a load in progress (at most engine_start_timeout_s, 1800 s), and then for the stop (about 45 s; at most 105 s,
# `supervisor.stop_wait_s`: 15 s to end by itself, and 60 s after its SIGKILL an engine is `stuck`). Renewals and releases answer at once.
RESERVE_TIMEOUT_S = 2100.0
CALL_TIMEOUT_S = 30.0
# How long, and how often, a reservation is asked again while the launcher runs a benchmark, a calibration or a picture.
BUSY_WAIT_S = 3600.0
BUSY_POLL_S = 5.0
# How long `reservation` waits for its renewal thread to end after the work.
RENEWER_JOIN_S = 5.0
# How often a renewal that failed is tried again, until it works or the launcher says the reservation is gone: a renewal that fails once and is not
# tried again for a third of the ttl leaves the reservation to run out of time (the launcher stalls under memory pressure; the next answer is late).
RENEW_RETRY_S = 5.0
# How long `load_model` waits for the launcher to answer its request. The launcher answers after it has loaded the model (it gives up on a load after
# `engine_start_timeout_s` of its configuration, 1800 s) and has stopped the engine that ran: `load_wait_s` is that and `LOAD_MARGIN_S`, `LOAD_WAIT_S`
# when the configuration does not say.
LOAD_WAIT_S = 2100.0
LOAD_MARGIN_S = 300.0
# How often `start_model` asks the launcher again while it is busy and looks whether the engine it started is ready, and how often `stop_engine` and
# `wait_while_stopping` look whether the engine is down.
LOAD_POLL_S = 5.0
# How long `stop_engine` and `wait_while_stopping` wait for the engine to be down: the launcher gives it `engine_stop_grace_s` (15 s) to end and says that it is `stuck` 60 s after
# its SIGKILL, and the stop that a reservation makes took about 45 s in the field.
STOP_WAIT_S = 120.0
DRAIN_WAIT_S = 180.0  # how long the launcher may take to answer that a model was let go: it waits 120 s for the requests in flight (`firemine.httpd.GPU_DRAIN_S`)
# How long `calibrate` waits for the launcher's calibration to end, and how often it looks: the launcher starts the engine, runs the quick suite and stops it, and gives
# a start up after `engine_start_timeout_s` (1800 s).
CALIBRATE_WAIT_S = 4 * 3600.0
CALIBRATE_POLL_S = 2.0
# The refusals of `POST /api/engine/start` that pass by themselves: an engine that is starting or stopping (`engine_busy`), a benchmark or a calibration
# (`bench_running`), a reservation of the GPU (`gpu_reserved`: 409 from this route, 503 from a `/v1` request). Any other refusal is for the caller.
BUSY_CODES = ("engine_busy", "bench_running", "gpu_reserved")

# How long `_reserve` asks a launcher that it has found there (an answer, or a request taken and cut) and that then refuses the connection, before it takes it for
# gone: the service was down for 1 to 6 s at its restarts, and the new launcher runs again, by itself, the clip that the old one was making: the GPU lock alone
# would put the work beside it.
RESTART_WAIT_S = 60.0

NOT_REACHABLE = "launcher not reachable: GPU lock only"
NO_ROUTE = "launcher has no /api/gpu/reserve: GPU lock only"
RESERVED = "GPU reserved at the launcher: its engine is stopped"
RELEASED = "GPU released at the launcher"


class Hold(str):
    """The id of a reservation that stands, which also says whether it still does. `lost` is set by the renewal thread when the launcher answers a
    renewal that it holds no such reservation (it was dropped, or the launcher restarted without it): from then on a model may have been loaded beside
    what the holder measures. `why` is the sentence for the log and the record. Where a plain id is wanted (the `reservation` of a request) it is one."""

    def __new__(cls, rid: str):
        hold = super().__new__(cls, rid)
        hold.lost = threading.Event()
        hold.why = None
        hold.ask = None  # a question to the launcher that `confirm` makes (set by `reservation`): none for a `Hold` that nothing renews
        return hold


def lost(rid) -> str | None:
    """Why the reservation `rid` (what `reservation` yielded) is lost, else None: it stands, or `rid` is None (no launcher: the GPU lock alone)."""
    return rid.why if isinstance(rid, Hold) and rid.lost.is_set() else None


def confirm(rid) -> str | None:
    """Why the reservation `rid` is lost, else None, after asking the launcher now: one renewal, whose 404 `unknown_reservation` is the loss (`lost` says what the renewal thread
    found at its last turn, which comes every third of the ttl: 40 s of a drop that nobody has seen). A work that ends a step of its own (an arm) asks here, so that a reservation
    that was dropped while the step ran marks that step and not the next one. A launcher that does not answer is no loss (the thread says it, and asks again). None for a plain
    id, for no launcher, and for a reservation that the launcher holds."""
    if isinstance(rid, Hold) and rid.ask is not None and not rid.lost.is_set():
        rid.ask()
    return lost(rid)


def check_held(rid) -> None:
    """`LauncherError` (409 `reservation_lost`) when the reservation `rid` is lost: a command whose work cannot be told apart from a measurement that
    shared the GPU (a duel, the numerics, a probe) calls this between its steps and stops, instead of going on beside whatever the launcher loaded."""
    why = lost(rid)
    if why:
        raise LauncherError(409, "reservation_lost", why)


class LauncherError(RuntimeError):
    """The launcher refused a reservation in a way waiting does not fix (a wrong API key, a bad request, a stuck engine),
    or stayed busy for longer than the caller waits. `job` is the calibration job that the launcher ended `failed` (the error `calibration_failed` of
    `calibrate`: its steps say how far it came), None for any other error."""

    def __init__(self, status: int, code: str, message: str, job: dict | None = None):
        super().__init__("launcher answered %d %s: %s" % (status, code, message))
        self.status, self.code, self.job = status, code, job


def launcher_url(config: dict) -> str:
    """The address of the launcher a firemine config (firemine.config.load) names, as `firemine` itself reaches it."""
    host = "127.0.0.1" if config["host"] in ("0.0.0.0", "::", "") else config["host"]
    if ":" in host:
        host = "[%s]" % host
    return "http://%s:%d" % (host, config["port"])


def _exchange(request: urllib.request.Request, api_key: str | None, timeout: float) -> tuple:
    """(status, payload) of a request to the launcher; an error status is returned, not raised. OSError when it does not answer."""
    if api_key:
        request.add_header("Authorization", "Bearer " + api_key)
    try:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as error:
            with error:
                status, raw = error.code, error.read()
    except http.client.HTTPException as error:  # something else listens on that port, or the launcher ended in the middle of its answer
        raise OSError("not an HTTP answer: %s" % error) from error
    try:
        payload = json.loads(raw) if raw else None
    except ValueError:
        payload = None
    return status, payload


def _post(base_url: str, path: str, body: dict, api_key: str | None, timeout: float) -> tuple:
    """(status, payload) of a POST to the launcher (see `_exchange`)."""
    request = urllib.request.Request(base_url + path, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json"})
    return _exchange(request, api_key, timeout)


def _get(base_url: str, path: str, api_key: str | None) -> dict | None:
    """The object of a GET of the launcher, or None: the launcher does not answer, answers an error status, or answers something else."""
    try:
        status, payload = _exchange(urllib.request.Request(base_url + path, method="GET"), api_key, CALL_TIMEOUT_S)
    except OSError:
        return None
    return payload if status == 200 and isinstance(payload, dict) else None


def _status(base_url: str, api_key: str | None) -> dict | None:
    """The object of the launcher's `GET /api/status`, or None (`_get`)."""
    return _get(base_url, "/api/status", api_key)


def _engine_status(base_url: str, api_key: str | None) -> dict | None:
    """The `engine` object of the launcher's `GET /api/status`, or None: the launcher does not answer, answers an error status, or
    answers something else."""
    engine = (_status(base_url, api_key) or {}).get("engine")
    return engine if isinstance(engine, dict) else None


def gpu_reservation(base_url: str, api_key: str | None) -> dict | None:
    """The reservation that stands at the launcher (`GET /api/status`: `gpu_reservation`, `{"by", "reason", "since", "expires"}`), or None: none stands, or the
    launcher does not answer or answers something else (the caller's next request says that itself). A command that holds the GPU lock alone looks at this
    between its requests: a reservation made while it works stops the launcher's engine, and the next request waits behind it."""
    held = (_status(base_url, api_key) or {}).get("gpu_reservation")
    return held if isinstance(held, dict) else None


def at_work(base_url: str, api_key: str | None) -> tuple[str | None, bool]:
    """(the engine that is up at the launcher, None for none; whether the card works there), for whoever replaces the files of an engine and loads every core with a build. The card works while an engine starts
    or stops, while a calibration, a benchmark, a picture or a clip is made, and while a reservation stands; a model that is only up, and answers when it is asked, is no such work. (None, False) for a launcher that does
    not answer: it has no engine."""
    def state(holder, name: str):
        inner = (holder or {}).get(name)
        return inner.get("state") if isinstance(inner, dict) else None

    status = _status(base_url, api_key)
    if status is None:
        return None, False
    up = state(status, "engine") in ACTIVE_STATES
    works = (state(status, "engine") in ("starting", "stopping") or state(status, "calibration") == "running" or isinstance(status.get("gpu_reservation"), dict)
             or state(_get(base_url, "/api/bench/job", api_key), "job") == "running" or state(_get(base_url, "/api/media/jobs", api_key), "job") in MEDIA_RUNS)
    return status["engine"].get("engine") if up else None, works


def _timed_out(error: OSError) -> bool:
    """Whether `error`, raised by a request, is the launcher not answering in the time given (and not the launcher being absent)."""
    return isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)


def _cut(error: OSError) -> bool:
    """Whether `error`, raised by a request, is a connection that the launcher took and dropped before its whole answer, as one that is stopped meanwhile does: unlike a
    refused connection, it says that a launcher was there."""
    causes = (error, getattr(error, "reason", None), error.__cause__)  # urllib's URLError has the first as its reason, `_exchange` as the cause
    return any(isinstance(cause, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, http.client.IncompleteRead)) for cause in causes)


def ready_model(base_url: str, api_key: str | None) -> str | None:
    """The registered id of the model the launcher's engine serves now (`GET /api/status`: `engine.state` ready and its
    `model_id`), or None: no engine is ready, or the launcher does not answer or answers something else. The engine that a
    reservation stopped stays stopped until a `/v1` request loads a model again, so after a series nothing may be ready."""
    engine = _engine_status(base_url, api_key)
    if engine and engine.get("state") == "ready" and isinstance(engine.get("model_id"), str) and engine["model_id"]:
        return engine["model_id"]
    return None


def load_wait_s(config: dict) -> float:
    """How long to wait for the launcher's answer to a request that loads a model: `engine_start_timeout_s` of the launcher's configuration and
    `LOAD_MARGIN_S`, else `LOAD_WAIT_S`."""
    timeout = config.get("engine_start_timeout_s")
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0:
        return float(timeout) + LOAD_MARGIN_S
    return LOAD_WAIT_S


def load_model(base_url: str, api_key: str | None, model_id: str, wait_s: float | None = None) -> None:
    """Make the launcher's engine serve registered model `model_id`, the way Claude Code does: one `POST /v1/chat/completions` that names it (one
    token of `.`), so that the launcher's own switch loads it: it stops the model that runs, waits while the GPU is reserved or a benchmark runs, and
    starts the model, and it answers when the model has served the request. A model that is ready is not asked for (`GET /api/status` says).
    `wait_s` (default `LOAD_WAIT_S`, read when called; `load_wait_s` of a configuration) is how long to wait for the answer. `LauncherError` when the
    launcher does not answer (`not_reachable`), refuses (its own status and code: 503 `gpu_reserved`, 409 `bench_running`, a model it cannot load), or
    does not answer in time (`engine_timeout`)."""
    wait_s = LOAD_WAIT_S if wait_s is None else wait_s
    if ready_model(base_url, api_key) == model_id:
        return
    body = {"model": model_id, "messages": [{"role": "user", "content": "."}], "max_tokens": 1}
    try:
        status, payload = _post(base_url, "/v1/chat/completions", body, api_key, wait_s)
    except OSError as error:
        if _timed_out(error):
            raise LauncherError(200, "engine_timeout", "the launcher did not answer the request for %s in %g s (it loads the model before it answers)"
                                % (model_id, wait_s)) from None
        raise LauncherError(0, "not_reachable", "the launcher at %s does not answer (is it running?): %s cannot be loaded: %s"
                            % (base_url, model_id, error)) from None
    if status != 200:
        raise _error_of(status, payload)


def running_model(base_url: str, api_key: str | None) -> str | None:
    """The registered id of the model whose engine starts or runs now (`GET /api/status`: `engine.state` starting or ready and its `model_id`), or None:
    no engine is running, it is stopping, or the launcher does not answer. `ready_model` leaves out an engine that is still loading."""
    engine = _engine_status(base_url, api_key)
    if engine and engine.get("state") in ("starting", "ready") and isinstance(engine.get("model_id"), str) and engine["model_id"]:
        return engine["model_id"]
    return None


def start_model(base_url: str, api_key: str | None, model_id: str, options: dict, wait_s: float | None = None,
                on_accepted: Callable[[], None] | None = None, on_busy: Callable[[], bool] | None = None, rid: str | None = None) -> None:
    """Start registered model `model_id` with start `options` (`POST /api/engine/start`: the launcher chooses the engine, and checks the options: 400
    `bad_options` for one it refuses, such as a drafter that cannot run for this model), and return when `GET /api/status` says that model is ready.
    A `/v1` request cannot carry options, which is why this is a start of its own.

    The start is refused while an engine is starting, ready or stopping (409 `engine_busy`), while a benchmark or a calibration runs (`bench_running`) and
    while the GPU is reserved (`gpu_reserved`): `BUSY_CODES`. The launcher is asked again every `LOAD_POLL_S` for as long as it says one of them, so that the
    engine that a stop is ending, or another command's hold, does not fail the call. An engine that is ready with another model, or with this one started
    otherwise, is not the launcher's to replace here: it answers `engine_busy` until someone stops it, and the call is refused when `wait_s` is over.
    `rid` is the reservation of the GPU that the caller holds (`reservation`), None for none: while one stands the launcher takes a start from its holder alone, and
    from him also beside the pictures and clips that wait in its queue, which refuse anybody else (409 `media_running`).

    `on_accepted()` is called once, when the launcher has accepted the start (202): from then on an engine that the caller asked for is starting, and it is
    the caller's to stop whatever becomes of the wait (a load that fails, runs out of time or is interrupted). It is not called for a refusal, nor for the
    busy answers that come before the launcher says yes.

    `on_busy()` is called after each busy refusal, before the call asks again: when it returns true the caller has no need of this start any more (the
    engine that made the launcher busy serves what the caller wanted, or the caller took it another way) and the call returns at once, having started and
    waited for nothing; `on_accepted` is not called then.

    `wait_s` (default `LOAD_WAIT_S`, read when called; `load_wait_s` of a configuration) is how long the whole call may take, the asking again and the load.
    `LauncherError` when the launcher does not answer (`not_reachable`), refuses (its own status and code), is busy for the whole wait (the last
    refusal), does not load the model (`launch_failed`, with the engine's own first line), finds that the card does not answer (`card_stuck`, which says
    nothing of the model), serves another model by then (`engine_changed`) or is not ready in time (`engine_timeout`)."""
    wait_s = LOAD_WAIT_S if wait_s is None else wait_s
    deadline = time.monotonic() + wait_s
    body = {"model_id": model_id, "options": options, **({} if rid is None else {"reservation": rid})}
    while True:
        try:
            status, payload = _post(base_url, "/api/engine/start", body, api_key, max(deadline - time.monotonic(), CALL_TIMEOUT_S))
        except OSError as error:
            if _timed_out(error):
                raise LauncherError(200, "engine_timeout", "the launcher did not answer the start of %s in %g s" % (model_id, wait_s)) from None
            raise LauncherError(0, "not_reachable", "the launcher at %s does not answer (is it running?): %s cannot be started: %s"
                                % (base_url, model_id, error)) from None
        if status in (200, 202):
            if on_accepted:
                on_accepted()
            break
        refusal = _error_of(status, payload)
        if refusal.code not in BUSY_CODES:
            raise refusal
        if on_busy and on_busy():
            return
        if time.monotonic() >= deadline:
            raise refusal
        time.sleep(LOAD_POLL_S)
    last = "starting"
    while True:
        engine = _engine_status(base_url, api_key)
        if engine is not None:
            state, serving = engine.get("state"), engine.get("model_id")
            if isinstance(serving, str) and serving and serving != model_id:
                raise LauncherError(200, "engine_changed", "the launcher serves %s, not %s: another start took the engine's place" % (serving, model_id))
            if state == "ready":
                return
            if state == "stuck":
                raise LauncherError(503, "card_stuck", CARD_STUCK)
            if state != "starting":
                reason = str(engine.get("error") or "").strip().splitlines()
                raise LauncherError(502, "launch_failed", "%s did not load: %s" % (model_id, reason[0] if reason else "the engine is %s" % state))
            last = state
        if time.monotonic() >= deadline:
            raise LauncherError(200, "engine_timeout", "%s is still %s after %g s: the launcher did not make it ready in time" % (model_id, last, wait_s))
        time.sleep(LOAD_POLL_S)


def _calibration_step(step: dict) -> str | None:
    """The line that says what a step of the launcher's calibration job is doing, None for a step that has not begun."""
    state = step.get("state")
    if state == "measured":
        speed = step.get("decode_tok_s")
        return "calibration: %s measured%s" % (step.get("engine"), ", %.1f tok/s" % speed if isinstance(speed, (int, float)) and not isinstance(speed, bool) else "")
    if state == "failed":
        return "calibration: %s failed: %s" % (step.get("engine"), step.get("error") or "no reason given")
    return "calibration: %s %s" % (step.get("engine"), state) if state != "pending" else None


def calibrate(base_url: str, api_key: str | None, model_id: str, start: dict, wait_s: float | None = None, poll_s: float | None = None,
              note: Callable[[str], None] | None = None, rid: str | None = None) -> dict:
    """Have the launcher measure registered model `model_id` with `start`, `{"engine", "options", "config_patch"}` as the registry holds one (`POST /api/calibrate`: its engine is started
    with it, whatever start the registry has for the model, run through the quick suite and stopped), and return the finished job (`GET /api/calibrate/job`: `id`, `model_id`, `start`,
    `state` done, `engines` with the one engine's `state`, `decode_tok_s` and `error`, `choice`). Nothing is started after it, a failure is in the job alone, and the launcher takes the
    measurement for the model's own once the registry has that start for it. `rid` is the reservation of the GPU that the caller holds (`reservation`), None for none: while one stands the launcher
    calibrates for its holder alone.

    The launcher is asked again every `poll_s` (default `CALIBRATE_POLL_S`) for at most `wait_s` (default `CALIBRATE_WAIT_S`; both read when called). `note(...)` says each
    step of the job as it changes. `LauncherError` when the launcher does not answer (`not_reachable`), refuses (its own status and code: 400 `invalid_start` for a start that the
    model cannot be started with now; 409 `engine_busy` while an engine runs, `gpu_reserved`, `calibration_running`; 404 `unknown_model`), answers something that is no job
    (`bad_answer`), shows another job than ours (`calibration_lost`: a calibration of another command replaced it), ends the job `failed` (`calibration_failed`, with its own words; the
    error's `job` is the failed job) or is not done in time (`engine_timeout`)."""
    wait_s = CALIBRATE_WAIT_S if wait_s is None else wait_s
    poll_s = CALIBRATE_POLL_S if poll_s is None else poll_s
    say = note or (lambda text: None)

    def reach(call):
        try:
            return call()
        except OSError as error:
            raise LauncherError(0, "not_reachable", "the launcher at %s does not answer (is it running?): %s cannot be calibrated: %s" % (base_url, model_id, error)) from None

    body = {"model_id": model_id, "start": start, **({} if rid is None else {"reservation": rid})}
    status, payload = reach(lambda: _post(base_url, "/api/calibrate", body, api_key, CALL_TIMEOUT_S))
    if status not in (200, 202):
        raise _error_of(status, payload)
    job = payload.get("job") if isinstance(payload, dict) else None
    if not isinstance(job, dict) or not isinstance(job.get("id"), str) or not job["id"]:
        raise LauncherError(status, "bad_answer", "the launcher's answer to the calibration of %s has no job: %s" % (model_id, json.dumps(payload)[:200]))
    job_id, deadline, shown = job["id"], time.monotonic() + wait_s, {}
    while True:
        for step in job.get("engines") or []:
            if shown.get(step.get("engine")) != step.get("state"):
                shown[step.get("engine")] = step.get("state")
                line = _calibration_step(step)
                if line:
                    say(line)
        if job.get("state") != "running":
            break
        if time.monotonic() >= deadline:
            raise LauncherError(200, "engine_timeout", "the calibration of %s is still running after %g s" % (model_id, wait_s))
        time.sleep(poll_s)
        status, payload = reach(lambda: _exchange(urllib.request.Request(base_url + "/api/calibrate/job", method="GET"), api_key, CALL_TIMEOUT_S))
        if status != 200:
            raise _error_of(status, payload)
        job = payload.get("job") if isinstance(payload, dict) else None
        if not isinstance(job, dict) or job.get("id") != job_id:
            raise LauncherError(200, "calibration_lost", "the launcher's calibration job is not %s any more (a calibration of another command replaced it)" % job_id)
    if job["state"] != "done":
        raise LauncherError(502, "calibration_failed", "the calibration of %s failed: %s" % (model_id, job.get("error") or "no reason given"), job)
    return job


def stop_engine(base_url: str, api_key: str | None) -> None:
    """Stop the launcher's engine (`POST /api/engine/stop`, which also ends a calibration that runs) and return when `GET /api/status` says none is
    starting, ready or stopping, for at most `STOP_WAIT_S` (read when called): the launcher answers the stop at once, and a model that is asked for
    before the engine's group has gone is refused `engine_busy`. An engine that is not running is left as it is. A picture or a clip that the engine was making
    goes back to the launcher's queue, which goes on by itself once nobody has used the engine for 30 s: this is a program's stop, without the `hold_queue` of a
    person's, whom the queue waits for. `LauncherError` when the launcher does not answer (`not_reachable`), refuses, or the engine is not down in time
    (`engine_timeout`)."""
    try:
        status, payload = _post(base_url, "/api/engine/stop", {}, api_key, CALL_TIMEOUT_S)
    except OSError as error:
        raise LauncherError(0, "not_reachable", "the launcher at %s does not answer (is it running?): the engine cannot be stopped: %s"
                            % (base_url, error)) from None
    if status not in (200, 202):
        raise _error_of(status, payload)
    deadline = time.monotonic() + STOP_WAIT_S
    last = "unknown"
    while True:
        engine = _engine_status(base_url, api_key)
        if engine is not None:
            last = str(engine.get("state"))
            if last == "stuck":  # not down: it holds the card until the PC is restarted, and no wait ends it
                raise LauncherError(503, "card_stuck", CARD_STUCK)
            if last not in ("starting", "ready", "stopping"):
                return
        if time.monotonic() >= deadline:
            raise LauncherError(200, "engine_timeout", "the engine is still %s %g s after the launcher was asked to stop it" % (last, STOP_WAIT_S))
        time.sleep(LOAD_POLL_S)


def _let_go(base_url: str, api_key: str | None, model_id: str) -> None:
    """Have the launcher stop the engine of `model_id` once the /v1 requests that it serves have finished (`POST /api/engine/stop {"model_id": ...}`: the user may be talking to it), and return when it is down. An engine that has
    taken its place stays. `LauncherError` as `stop_engine`'s."""
    try:
        status, payload = _post(base_url, "/api/engine/stop", {"model_id": model_id}, api_key, DRAIN_WAIT_S)
    except OSError as error:
        raise LauncherError(0, "not_reachable", "the launcher at %s does not answer (is it running?): %s cannot be stopped: %s" % (base_url, model_id, error)) from None
    if status not in (200, 202):
        raise _error_of(status, payload)
    wait_while_stopping(base_url, api_key)
    if (_engine_status(base_url, api_key) or {}).get("state") == "stuck":
        raise LauncherError(503, "card_stuck", CARD_STUCK)


def put_out(base_url: str, api_key: str | None, model_id: str, note: Callable[[str], None], at_once: bool = False) -> bool:
    """Stop the launcher's engine when it is `model_id` that it loads or serves, and return when it is down: for whoever had the launcher load that model under the GPU lock, before the lock is let go, because
    the next holder may start an engine of its own. Another model is somebody else's by then, and stays. The requests that it serves finish first, except `at_once`, for a process that is being stopped itself and has no such time.
    A stop that fails is said through `note` and fails nothing. Whether an engine was stopped."""
    try:
        if running_model(base_url, api_key) != model_id:
            return False
        if at_once:
            stop_engine(base_url, api_key)
        else:
            _let_go(base_url, api_key, model_id)
        return running_model(base_url, api_key) != model_id
    except LauncherError as error:
        note("%s could not be stopped (%s): it stays on the card until someone stops it" % (model_id, error))
        return False


@contextlib.contextmanager
def guest(base_url: str, api_key: str | None, models: Iterable[str], note: Callable[[str], None]) -> Iterator[None]:
    """The body has the launcher load one or more of `models`, under the GPU lock: at its end the one that is up is put out (`put_out`), unless it was up before. `models` is read at the end, so the body may add to it."""
    before, cut = running_model(base_url, api_key), False
    try:
        yield
    except BaseException as error:
        cut = not isinstance(error, Exception)  # a SIGTERM or a Ctrl-C: whoever sent it does not wait for somebody's answer to end
        raise
    finally:
        found = running_model(base_url, api_key)
        if found != before and found in models:
            put_out(base_url, api_key, found, note, at_once=cut)


def wait_while_stopping(base_url: str, api_key: str | None, note: Callable[[str], None] | None = None) -> None:
    """Return when the launcher's engine is not `stopping`, for at most `STOP_WAIT_S` (read when called). `scripts/firemine stop` answers at once, with the engine
    `stopping` until its group is gone, and the launcher counts a stopping engine as one that runs (409 `engine_busy` to a calibration): a command typed right
    after it, in the same shell call, would be refused for a stop that is under way. An engine that is starting or ready is left as it is (the request that comes
    next says it is busy), as is a launcher that does not answer (the request says that too). `note(...)` says it once when it has to wait. `LauncherError`
    (`engine_timeout`) when the engine is still stopping in time."""
    deadline, said = time.monotonic() + STOP_WAIT_S, False
    while True:
        engine = _engine_status(base_url, api_key)
        if engine is None or engine.get("state") != "stopping":
            return
        if note and not said:
            note("the launcher's engine is stopping: waiting for it to be down")
            said = True
        if time.monotonic() >= deadline:
            raise LauncherError(200, "engine_timeout", "the launcher's engine is still stopping %g s after it was asked to stop" % STOP_WAIT_S)
        time.sleep(LOAD_POLL_S)


def engine_pid(base_url: str, api_key: str | None) -> int | None:
    """The process id of the launcher's engine (`GET /api/status`: `engine.pid`, which the launcher gives while the engine starts or runs),
    or None: no engine runs, or the launcher does not answer or answers something else. It is the engine whose RAM a reservation gives
    back (`hardware.with_engine_ram`)."""
    engine = _engine_status(base_url, api_key)
    pid = engine.get("pid") if engine else None
    return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None


def _error_of(status: int, payload) -> LauncherError:
    error = payload.get("error") if isinstance(payload, dict) else None
    error = error if isinstance(error, dict) else {}
    return LauncherError(status, str(error.get("code") or "http_%d" % status), str(error.get("message") or "no message"))


def _reserve(base_url: str, body: dict, api_key, say, wait_s: float, poll_s: float, on_busy):
    """The reservation id, or None when there is no launcher to reserve with. Asks again while the launcher is busy;
    `on_busy(code)` is called once, at the first busy answer, with the launcher's error code. A launcher that was there (it answered, or it took the
    request and was stopped before the answer: `_cut`) and then is not is restarting: it is asked again for `RESTART_WAIT_S` before it counts as not there."""
    deadline = time.monotonic() + wait_s
    told = False
    back_by = None  # until when a launcher that was there is asked again; None before it is seen
    away = False
    while True:
        try:
            status, payload = _post(base_url, "/api/gpu/reserve", body, api_key, RESERVE_TIMEOUT_S)
        except OSError as error:
            if _timed_out(error):  # the launcher is there and has not answered: it may be stopping its engine, or have granted it already. Going on without a hold lets the next model load beside the work
                raise LauncherError(200, "engine_timeout", "the launcher at %s did not answer the reservation of the GPU in %g s: the work does not "
                                    "go on without it" % (base_url, RESERVE_TIMEOUT_S)) from None
            if back_by is None and _cut(error):
                back_by = time.monotonic() + RESTART_WAIT_S + poll_s
            if back_by is not None and time.monotonic() < back_by:
                if not away:
                    say("the launcher was there and does not answer now (%s): it is restarting, asking again for up to %g s" % (error, RESTART_WAIT_S))
                    away = True
                time.sleep(min(poll_s, 1.0))
                continue
            say(NOT_REACHABLE)
            return None
        back_by, away = time.monotonic() + RESTART_WAIT_S + poll_s, False
        if status == 200 and isinstance(payload, dict) and payload.get("id"):
            return payload["id"]
        if status == 404:
            say(NO_ROUTE)
            return None
        error = _error_of(status, payload)
        if status != 409 or time.monotonic() >= deadline:
            raise error
        if not told:
            say("launcher busy (%s): waiting to reserve the GPU" % error.code)
            if on_busy:
                on_busy(error.code)
            told = True
        time.sleep(poll_s)


def _renew_once(base_url: str, hold: Hold, api_key) -> tuple:
    """`(problem, gone)` of one renewal of `hold`: `problem` is None when the launcher renewed it, else what went wrong (it did not answer, or answered an error); `gone` is true
    when the launcher says it holds no such reservation (404 `unknown_reservation`)."""
    try:
        status, payload = _post(base_url, "/api/gpu/renew", {"id": str(hold)}, api_key, CALL_TIMEOUT_S)
        if status != 200:
            error = _error_of(status, payload)
            return str(error), status == 404 and error.code == "unknown_reservation"
    except OSError as error:
        return str(error), False
    return None, False


def _lose(hold: Hold, problem: str, say) -> None:
    """`hold` is lost: the launcher said it holds no such reservation (`problem` is its answer). Said once, by whoever finds it first."""
    if hold.lost.is_set():
        return
    hold.why = ("the launcher holds no GPU reservation for this command any more (%s): it was dropped or the launcher restarted, and the model "
                "that the next request names may be loaded beside the work" % problem)
    hold.lost.set()
    say("GPU reservation LOST: %s" % hold.why)


def _renew(base_url: str, hold: Hold, api_key, say, stop: threading.Event, every_s: float) -> None:
    """Renew `hold` every `every_s` until `stop` is set, or the launcher says it holds no such reservation (404: `hold.lost` is set, with `why`, and
    the thread ends: there is nothing left to renew). A renewal that fails otherwise (the launcher does not answer, or answers an error) is said
    when it begins and when it works again, and tried again every `RENEW_RETRY_S`: the reservation lasts a ttl past its last renewal."""
    # A SIGTERM sent to the process must reach the main thread, whose blocking call it interrupts (`jobs.sigterm_unwinds`): the kernel may give a signal
    # addressed to the process to any thread that does not block it, and this thread lives for the whole hold.
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    failing_since, wait_s = None, every_s
    while not stop.wait(wait_s):
        problem, gone = _renew_once(base_url, hold, api_key)
        if gone:
            _lose(hold, problem, say)
            return
        if problem and failing_since is None:
            failing_since = time.monotonic()
            say("GPU reservation not renewed: %s (asking again every %g s)" % (problem, min(RENEW_RETRY_S, every_s)))
        elif not problem and failing_since is not None:
            say("GPU reservation renewed again after %d s" % (time.monotonic() - failing_since))
            failing_since = None
        wait_s = min(RENEW_RETRY_S, every_s) if problem else every_s


@contextlib.contextmanager
def reservation(base_url: str | None, by: str, reason: str, ttl_s: int = 120, note: Callable[[str], None] | None = None,
                api_key: str | None = None, wait_s: float | None = None, poll_s: float | None = None,
                on_busy: Callable[[str], None] | None = None) -> Iterator[Hold | None]:
    """Hold the GPU for `by` while the body runs; yields the reservation id (a `Hold`, which is a str), or None when the launcher is not there.

    The launcher stops its engine and makes requests for a model wait until the body ends. The reservation names this process, so that the
    launcher ends it when the process is gone, and keeps it while the process runs even when a renewal is late. A daemon thread renews the
    reservation every ttl/3 (and again every `RENEW_RETRY_S` while a renewal fails); the exit releases it, also when the body raises. A
    reservation that the launcher no longer holds (its answer to a renewal) is not given back by itself: the `Hold` says so (`lost(rid)`,
    `check_held(rid)`), and the body decides what became of its work.
    `note(...)` says when the GPU is reserved, when it is lost and when it is released, so that the job's log shows the hand-over. `base_url` None, a
    launcher that refuses the connection (one that was there a moment before is asked again for `RESTART_WAIT_S`: it is restarting) and one without the route yield
    None and write `note(...)` instead: the GPU lock alone then keeps the measurement apart from other overgear jobs. A launcher that does not answer the reservation in time is a `LauncherError` (`engine_timeout`):
    it is there, and may hold the GPU for this command already. A launcher busy with a benchmark, a calibration or a picture, or reserved by
    another command, is asked again every `poll_s` (default BUSY_POLL_S), for `wait_s` (default BUSY_WAIT_S; both read when called); then
    LauncherError, as for any other refusal. `on_busy(code)` is called once, at the first busy answer: the caller says there that it is waiting.
    `api_key` is the launcher's, if it has one."""
    say = note or (lambda text: None)
    rid = None
    if base_url is None:
        say(NOT_REACHABLE)
    else:
        rid = _reserve(base_url, {"by": by, "reason": reason, "ttl_s": ttl_s, "pid": os.getpid()}, api_key, say,
                       BUSY_WAIT_S if wait_s is None else wait_s, BUSY_POLL_S if poll_s is None else poll_s, on_busy)
    if rid is None:
        yield None
        return
    rid = Hold(rid)

    def ask() -> None:  # what `confirm` does: one renewal now, and the loss if the launcher says it holds none
        problem, gone = _renew_once(base_url, rid, api_key)
        if gone:
            _lose(rid, problem, say)

    rid.ask = ask
    stop = threading.Event()
    renewer = threading.Thread(target=_renew, args=(base_url, rid, api_key, say, stop, ttl_s / 3), daemon=True,
                               name="gpu-reservation-renew")
    try:  # everything after the grant is inside: a note that fails (or a SIGTERM unwinding here) still releases
        say(RESERVED)
        renewer.start()
        yield rid
    finally:
        stop.set()
        if renewer.is_alive():  # not started when `say` failed
            renewer.join(RENEWER_JOIN_S)
        if not rid.lost.is_set():  # the launcher has none to release otherwise; the loss was said when it was found
            try:
                status, _ = _post(base_url, "/api/gpu/release", {"id": str(rid)}, api_key, CALL_TIMEOUT_S)
                problem = None if status in (200, 204) else "answered %d" % status
            except OSError as error:
                problem = str(error)
            if problem:  # the launcher drops it at its ttl
                say("GPU reservation not released (%s): it ends by itself within %d s" % (problem, ttl_s))
            else:
                say(RELEASED)
