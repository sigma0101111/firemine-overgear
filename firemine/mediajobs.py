"""Image and video generation jobs: a queue, run one at a time through the `comfyui` or `sdcpp` engine, with a history of
the results.

A job (POST /api/media/jobs) names a registered image or video model and the settings media.py allows for its family. It
is checked when it is sent and waits at the end of the queue (state `waiting`, at most QUEUE_MAX). One worker thread takes
the waiting jobs in the order they came; a job that fails or is stopped does not stop the queue.

No job fails because its engine cannot start (`EngineUnavailable`): one whose model lacks memory now, or whose media engine
did not come up or lost a part to an update of the system, keeps its place and its images and is tried again (`_waits`), and
the first waiting job that nothing of its own keeps goes ahead of it meanwhile (`_next`). An engine that did not come up is tried next with another of its models, when one
waits: the file of one model may be what stops it. The queue yields to a reservation of the GPU (overgear's, which has
priority): it starts no job while one stands, was asked for while a job ran, or ended moments ago. It yields to a program
that stops the engine too, until nobody uses the engine any more, and goes on by itself after either (`_hold`). It waits for
its user, until `resume_queue`, after a person stopped the engine (the page, `firemine stop`), when the computer went off or
the launcher was killed with jobs in the queue (`_held`), and when no waiting job can go, as its engine, or its engine with its
model, did not come up START_TRIES times (`_stuck`). docs/multi-engine.md ("Jobs") has the states and their transitions in two tables.

For each job it makes that model the running one (App.switch_model: the language model is stopped first, one engine at a time), queues the
family's workflow on ComfyUI's HTTP API, follows ComfyUI's WebSocket messages for the stage, the sampling step and each
node's time, fetches the finished file through /view and keeps it with its settings and timings in the history:

    <data_dir>/media/history.json     newest first: prompt, settings, seed, file, timings, peak VRAM
    <data_dir>/media/files/<id>.<ext> the pictures (PNG) and clips (MP4)
    <data_dir>/media/queue.json       the job that runs and the waiting ones, in order (`resume` takes them up), the failed
                                      ones nobody has dismissed, what waits for the user, and whether the launcher closed it
    <data_dir>/media/queue/<id>-<slot>.<ext>   their reference images, until the job leaves the queue

ComfyUI writes its own copy under <state_dir>/comfyui/output; the job removes it once the history holds the file.
The peak VRAM is the GPU's own reading (sysfs mem_info_vram_used) sampled every second while the job runs, so it
counts everything on the card, the desktop included; `idle_vram_mib` is the same reading when the engine was ready.
The queue survives a restart of the launcher (overgear may hold the GPU for hours at night, and the queue waits): every
change of it is written to queue.json, and `firemine serve` takes it up before it serves (`resume`), the job that was
running back in its place in the queue. A launcher that stops closes the queue first (`close`): the running job stays in
queue.json as running while its engine is stopped, no other job starts, and the file is marked `clean`. Without that mark
the computer went off, or the launcher was killed: the queue then waits for the user, whether or not a job was running, as
the step from an idle to a full card has switched this machine off before.
"""
from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import select
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.parse

from . import hardware as hardware_module, media, supervisor
from .engines.base import LOOPBACK
from .jsonstore import JsonStore, StoreError

SCHEMA_VERSION = 1
QUEUE_SCHEMA_VERSION = 1
JOB_ID = re.compile(r"^[0-9a-f]{16}$")
IMAGE_EXTENSION = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}  # a waiting job's reference images
FILE_NAME = re.compile(r"^[0-9a-f]{16}\.(png|mp4|webm|webp|jpg)$")
MIME = {".png": "image/png", ".mp4": "video/mp4", ".webm": "video/webm", ".webp": "image/webp", ".jpg": "image/jpeg"}
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
POLL_S = 1.0
# An engine obeys a stop only between two steps, and a step of a long clip lasts minutes (MiniMax-H3 at 10 s: over 3).
# A job still running this long after "Ferma" is ended by stopping its engine; the next job starts it again.
CANCEL_GRACE_S = 10.0
HISTORY_WAIT_S = 120.0  # how long a finished ComfyUI run may take to appear in /history
QUEUE_MAX = 100  # jobs waiting at most: a further one is refused (queue_full)
KEEP_FINISHED = 200  # finished jobs remembered for GET /api/media/jobs/<id>; the history keeps every result
WAITING = "waiting"
ACTIVE = ("loading", "queued", "running", "saving")
FINISHED = ("done", "failed", "cancelled")
PAUSE_POLL_S = 1.0  # how often a queue that yields the GPU looks at it again
# A reservation refused because a job ran (409 media_running) keeps the queue from starting another job until it is
# granted (`reservation_granted`), or until its holder has not asked again for this long (overgear asks every 5 s while
# it waits)
RESERVE_ASKED_S = 30.0
# After a reservation ends, however it ends (App.reservation_ended), the queue waits this long before it starts a job: a
# series of overgear's reserves again within a second, and a clip started in between would keep it out for the clip's
# minutes. Also when no job waited while it stood
RESERVE_GRACE_S = 10.0
# An engine that another program stopped has not failed its job: a stop sent to the launcher (`firemine bench`, overgear's
# count, scripts/tune-comfyui.py), or one from outside it (Supervisor.told_to_stop: systemd ending its scope, a kill). The
# job goes back to the queue, which starts none until nobody has used the engine for this long: the program may start an
# engine of its own, and a launcher whose engine systemd stopped is likely being stopped too
TOLD_TO_STOP_WAIT_S = 30.0
# A job whose engine could not start (EngineUnavailable) is tried again after this long, but only until this many starts in a
# row have failed (launch_failed), as each stops the engine that runs, the chat's model among them. The same number holds for a
# model and for a media engine: starts that failed with one model keep the jobs of that model alone for the user, and every job
# of the engine only when they were with at least two of its models (`MediaJobs._keep`)
ENGINE_RETRY_S = 60.0
START_TRIES = 3
KEEP_FAILED = 30  # failed jobs kept for the page until they are dismissed: the last ones (the page asks for them every second)
# How long a job whose connection to its engine broke waits for the supervisor to find the engine gone, beyond the
# supervisor's own wait for the engine's other processes (stop_grace_s)
ENGINE_GONE_WAIT_S = 5.0
# sd-server's job stages -> the page's (mediajobs stages: load, encode, sample, decode, audio, save)
SDCPP_STAGES = {"preparing": "load", "conditioning": "encode", "vae_encode": "encode", "sampling": "sample",
                "vae_decode": "decode", "audio_decode": "audio", "encoding": "save"}
SDCPP_TYPES = {"video/webm": ".webm", "image/webp": ".webp", "image/png": ".png"}


def record_stage(job: dict, changes: dict, now: float) -> None:
    """Keep the job's `timeline` for the page's list of steps: an entry, with its time from the job's start (`t`), each
    time the stage changes, and one per sampling pass. A pass is a step count that starts again (LTX-2.5's second
    stage); a sampling entry keeps the pass's last step and its step count."""
    stage = changes.get("stage")
    if not stage:
        return
    timeline = job.setdefault("timeline", [])
    step, steps = changes.get("step"), changes.get("steps")
    last = timeline[-1] if timeline else None
    restarted = (stage == "sample" and last is not None and last["stage"] == "sample" and isinstance(step, int)
                 and isinstance(last.get("step"), int) and (step < last["step"] or bool(steps and last.get("steps")
                                                                                       and steps != last["steps"])))
    if last is None or last["stage"] != stage or restarted:
        entry = {"stage": stage, "t": round(now - job["created_at"], 1)}
        if stage == "sample":
            entry["pass"] = 1 + sum(1 for item in timeline if item["stage"] == "sample")
        timeline.append(entry)
        last = entry
    if stage == "sample" and isinstance(step, int):
        last["step"] = step
        if steps:
            last["steps"] = steps


class NodeTimes:
    """`timings.nodes` of a ComfyUI run: each node in the order it ran, with its class from the workflow and its seconds,
    from its `executing` message to the next message that ends it (the next node's `executing`, `execution_success`, an
    error or an interruption); first the nodes ComfyUI took from its cache (`execution_cached`), with 0 s and `cached`.
    The node that runs has `s` null."""

    ENDS = ("executing", "execution_success", "execution_error", "execution_interrupted")

    def __init__(self, graph: dict):
        self.graph = graph
        self.nodes = []
        self.since = 0.0

    def _entry(self, node, seconds, **extra) -> dict:
        return {"node": str(node), "class": (self.graph.get(str(node)) or {}).get("class_type"), "s": seconds, **extra}

    def see(self, kind: str, data: dict, now: float) -> bool:
        """Take one message of the run (`now`: time.monotonic() when it arrived); True when the list changed."""
        changed = False
        if kind in self.ENDS and self.nodes and self.nodes[-1]["s"] is None:
            self.nodes[-1]["s"] = round(now - self.since, 1)
            changed = True
        if kind == "execution_cached":
            self.nodes += [self._entry(node, 0.0, cached=True) for node in data.get("nodes") or []]
            changed = True
        elif kind == "executing" and data.get("node") is not None:
            self.nodes.append(self._entry(data["node"], None))
            self.since = now
            changed = True
        return changed


class MediaError(RuntimeError):
    def __init__(self, code: str, message: str, engine_exit=None):
        super().__init__(message)
        self.code = code
        self.engine_exit = engine_exit  # engine_stopped: the supervisor's record of how the engine ended, for the job


class Yield(Exception):
    """A job that had not loaded its engine yet gives the GPU up (`MediaJobs._gone`), or whose engine was stopped at the
    launcher (`MediaJobs.engine_stop_asked`): it goes back to its place in the queue."""


class EngineUnavailable(Exception):
    """The running job's engine cannot start now, for a reason that is not the job's. Either its model lacks memory (`gates`:
    the gates of the matrix that refuse it, all of kind `resource`), or its media engine does not start: `code` engine_busy (the
    engine before is still stopping), card_stuck (it never ends: the card does not answer), launch_failed (it did not come up, or
    is not built) or the launcher's refusal of an engine that lost a part to an update of the system (`params.problem`, whose
    sentence is the message). The job goes back to its place in the queue, which passes it over until it is tried again
    (`MediaJobs._waits`)."""

    def __init__(self, code: str, message: str, gates=()):
        super().__init__(message)
        self.code = code
        self.gates = list(gates)


class ToldToStop(Exception):
    """The running job's engine was told to stop from outside the launcher (Supervisor.told_to_stop): the job goes back
    to its place in the queue, `restarted` one more, and the queue waits TOLD_TO_STOP_WAIT_S."""


# ---------------------------------------------------------------- ComfyUI's HTTP and WebSocket API

def _request(port: int, method: str, path: str, body=None, timeout: float = 30.0) -> tuple:
    """(status, raw body) of one request to ComfyUI on loopback; OSError when it does not answer."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Host": "%s:%d" % (LOOPBACK, port)}
        if data is not None:
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=data, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    except http.client.HTTPException as error:
        raise OSError(str(error)) from error
    finally:
        connection.close()


def _upload_image(port: int, stem: str, mime: str, data: bytes) -> str:
    """Put one reference image into ComfyUI's input folder (POST /upload/image, multipart) and return the name its
    LoadImage node reads."""
    name = stem + {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[mime]
    boundary = secrets.token_hex(16)
    body = b"".join([
        b"--%s\r\nContent-Disposition: form-data; name=\"image\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n"
        % (boundary.encode(), name.encode(), mime.encode()), data,
        b"\r\n--%s\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--%s--\r\n"
        % (boundary.encode(), boundary.encode())])
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=60)
    try:
        connection.request("POST", "/upload/image", body=body, headers={
            "Host": "%s:%d" % (LOOPBACK, port), "Content-Type": "multipart/form-data; boundary=" + boundary})
        response = connection.getresponse()
        reply = _json(response.read()) or {}
    except http.client.HTTPException as error:
        raise OSError(str(error)) from error
    finally:
        connection.close()
    if response.status != 200 or not reply.get("name"):
        raise MediaError("workflow_refused", "ComfyUI did not take the reference image (HTTP %d)" % response.status)
    return reply["name"]


def _json(raw: bytes):
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None


class WebSocket:
    """The client side of RFC 6455, enough for ComfyUI's /ws: text frames in, pings answered, binary frames (previews,
    which the launcher turns off) skipped."""

    def __init__(self, port: int, path: str, timeout: float = 10.0):
        self.sock = socket.create_connection((LOOPBACK, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        self.sock.sendall(("GET %s HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n"
                           % (path, LOOPBACK, port, key)).encode("ascii"))
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk or len(head) > 65536:
                raise ConnectionError("the WebSocket handshake failed")
            head += chunk
        header, self.buffer = head.split(b"\r\n\r\n", 1)
        lines = header.decode("latin-1").split("\r\n")
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        fields = {name.strip().lower(): value.strip() for name, _, value in (l.partition(":") for l in lines[1:])}
        if " 101 " not in lines[0] + " " or fields.get("sec-websocket-accept") != accept:
            raise ConnectionError("the server refused the WebSocket: %s" % lines[0])

    def _read(self, count: int) -> bytes:
        while len(self.buffer) < count:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("the WebSocket closed")
            self.buffer += chunk
        out, self.buffer = self.buffer[:count], self.buffer[count:]
        return out

    def send(self, opcode: int, payload: bytes = b"") -> None:
        mask = os.urandom(4)
        size = len(payload)
        head = bytes([0x80 | opcode]) + (bytes([0x80 | size]) if size < 126 else
                                         bytes([0x80 | 126]) + struct.pack(">H", size) if size < 65536 else
                                         bytes([0x80 | 127]) + struct.pack(">Q", size))
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def recv(self, wait: float):
        """The next text message, or None when nothing arrives within `wait` seconds (or only a binary frame did)."""
        if not self.buffer and not select.select([self.sock], [], [], wait)[0]:
            return None
        message, kind = b"", None
        while True:
            first, second = self._read(2)
            opcode, size = first & 0x0F, second & 0x7F
            if size == 126:
                size = struct.unpack(">H", self._read(2))[0]
            elif size == 127:
                size = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if second & 0x80 else None
            payload = self._read(size)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 8:
                raise ConnectionError("the WebSocket closed")
            if opcode == 9:
                self.send(10, payload)
                continue
            if opcode == 10:
                continue
            if opcode in (1, 2):
                kind, message = opcode, payload
            else:
                message += payload  # a continuation
            if first & 0x80:
                return message.decode("utf-8", "replace") if kind == 1 else None

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.send(8)
        with contextlib.suppress(OSError):
            self.sock.close()


# ---------------------------------------------------------------- jobs

class MediaJobs:
    """The queue, the running job and the history. `app` is httpd.App: its registry, supervisor, adapters and switch_model.
    One worker thread, started with the first job, takes the waiting jobs in the order they came and runs each to its end."""

    def __init__(self, app, data_dir: str, gpu: int = 0):
        self.app = app
        self.root = os.path.join(data_dir, "media")
        self.files_dir = os.path.join(self.root, "files")
        self.gpu = gpu
        self._store = JsonStore(os.path.join(self.root, "history.json"), SCHEMA_VERSION, {"items": []})
        # the queue across a restart (`_save`, `resume`): the jobs with their settings, the images as files in queue_dir.
        # At most QUEUE_MAX + 1 jobs of at most six images of REFERENCE_MAX_BYTES each
        self._queue_store = JsonStore(os.path.join(self.root, "queue.json"), QUEUE_SCHEMA_VERSION, {"jobs": [], "failed": [], "held": None, "clean": False})
        self.queue_dir = os.path.join(self.root, "queue")
        self._saving = threading.Lock()  # one write of queue.json at a time, each of the queue as it was when it began
        self._dirty = False  # the last write of queue.json failed: the worker writes it again at every look (`_serve`)
        # ids of jobs that left the queue whose images wait for a write of queue.json without them (`_save` removes them)
        self._doomed = set()
        self._closed = False  # the launcher stops (`close`): no job starts, queue.json and the images stay as they are
        # guards everything below down to `_failed`: the worker thread changes it as jobs start and end, and the HTTP threads change it with
        # a new job, a cancel, a stop of the engine, a resume and a dismissal, at any moment of a job (while its engine is being tried too)
        self._lock = threading.Lock()
        self._added = threading.Condition(self._lock)  # the worker waits on it for a job
        self._jobs = {}  # id -> job: the waiting ones, the running one and the last KEEP_FINISHED finished, in the order they came
        self._queue = []  # the ids of the waiting jobs, in the order they came: one that goes back takes its own place again (`_requeue`)
        # id -> (its checked params, whose reference images are {mime, file} in queue_dir; its registry entry), while it
        # waits or runs
        self._work = {}
        self._current = None  # the id of the job the worker runs, or ran last
        self._before = None  # the id of the job that ran before it: the last that ran again when the current one yields
        self._worker = None
        self._asked = None  # (by, time.monotonic()) of the last reservation refused because a job ran, until one is granted
        # time.monotonic() when another program stopped the engine (`engine_stop_asked` without `hold`, ToldToStop), then when the engine was last
        # used; None once nobody has used it for TOLD_TO_STOP_WAIT_S (`_hold`), after `resume_queue`, or with an empty queue
        self._told = None
        # what waits for the user, {code, by, message, owner: True}, until `resume_queue` or an empty queue; in queue.json too
        self._held = None
        self._stop_asked = False  # the running job's engine was stopped at the launcher (`engine_stop_asked`): the job goes back to the queue
        # what keeps single jobs from starting, by `_wait_keys` (`_keep`): a media engine that did not start (for the jobs of every model it
        # runs), a model that lacked memory or that its engine did not start with. {until (time.monotonic(), infinity when only `resume_queue`
        # ends it), tries (the model of each start that failed, in a row), paused (what the views show)}. One whose time is over stays until its
        # jobs are tried again; dropped when the engine is ready for the model, by `resume_queue`, and with its last job
        self._waits = {}
        self._failed = []  # ids of the failed jobs that nobody has dismissed, oldest first (at most KEEP_FAILED)
        self._yielded = False  # the running job gave the GPU up before its engine loaded
        self._cancel = threading.Event()  # the running job's stop; cleared when the worker takes the next job
        self._cancel_at = 0.0
        self._peak = self._idle = None  # VRAM readings of the running job
        # the LoRA files the running engine has loaded: (its started_at, sorted paths) since its last job here.
        # ComfyUI keeps a LoRA-patched model after a job; on a warm engine the switch from a LoRA clip to a plain one
        # met SDMA page faults and ComfyUI died (docs/amd-rdna3.md), so a different set restarts the engine
        self._engine_loras = (None, [])

    # ------------------------------------------------------------ views

    def _view(self, job: dict, hold=None) -> dict:
        """What the API shows of a job (the caller holds the lock): `position` in the queue while it waits (1 = the first)
        and `paused`, what keeps it from starting, if anything: what holds the queue (`hold`, that is `_hold`, which the caller
        asked before it took the lock), else what keeps this job alone, while others may go ahead of it (`_wait`);
        `elapsed_s` once it has started; `stopping` while it runs and has been told to stop (an engine obeys between two
        steps)."""
        out = copy.deepcopy(job)
        waiting = job["state"] == WAITING
        out["position"] = self._queue.index(job["id"]) + 1 if waiting else None
        out["paused"] = copy.deepcopy(hold or (self._wait(job["id"]) or {}).get("paused")) if waiting else None
        out["stopping"] = job["id"] == self._current and job["state"] in ACTIVE and self._cancel.is_set()
        out["elapsed_s"] = (None if out["created_at"] is None
                            else round((out["finished_at"] or time.time()) - out["created_at"], 1))
        return out

    def job(self, job_id=None):
        """Job `job_id` (waiting, running, or among the last KEEP_FINISHED finished), or None; without an id, the job that
        runs or the last that ran."""
        hold = self._hold()  # now, not the worker's last look: a refusal or a release shows at once
        with self._lock:
            job = self._jobs.get(self._current if job_id is None else job_id)
            return None if job is None else self._view(job, hold)

    def overview(self) -> dict:
        """GET /api/media/jobs: the job that runs or the last that ran, the waiting jobs in order, what keeps the queue
        from starting any of them (`paused`: {code, by, message}, with `owner` true when only `resume_queue` ends it; or
        None), as it is now (`_hold`, `_stuck`), and the `failed` jobs that nobody has dismissed (`dismiss`), oldest first."""
        hold = self._hold()
        with self._lock:
            current = self._jobs.get(self._current)
            return {"job": None if current is None else self._view(current, hold),
                    "queue": [self._view(self._jobs[job_id], hold) for job_id in self._queue],
                    "paused": copy.deepcopy(hold or self._stuck()) if self._queue else None,
                    "failed": [self._view(self._jobs[job_id]) for job_id in self._failed]}

    def _running(self):
        """The job that runs (loads its engine, generates or saves), or None (the caller holds the lock)."""
        current = self._jobs.get(self._current)
        return current if current is not None and current["state"] in ACTIVE else None

    def running_model(self):
        """The model of the job that runs, or None. App.reserve_gpu refuses a reservation only then: the waiting jobs yield
        to it."""
        with self._lock:
            current = self._running()
            return None if current is None else current["model_id"]

    def close(self) -> None:
        """The launcher stops (`firemine serve`'s `finally`, before the supervisor stops the engine): from now on the worker
        starts no job, and queue.json and the queued images are no longer written or removed. The job that runs ends
        `engine_stopped` here when its engine is stopped, but queue.json keeps it as running, so the next launcher puts it
        back in the queue (`resume`, `restarted` one more). A write in progress is waited for; the last one marks
        the file `clean`: without the mark the next launcher does not start the queue by itself (`resume`)."""
        with self._saving:
            with self._added:
                self._closed = True
                held = bool(self._work)
                self._added.notify_all()
            if held:
                try:
                    with self._queue_store.update() as data:
                        data["clean"] = True
                except (OSError, StoreError) as error:
                    self._log("the media queue %s was not marked as closed: %s; the next launcher waits for the user before "
                              "it goes on" % (self._queue_store.path, error))

    def engine_stop_asked(self, hold: bool) -> bool:
        """The engine is stopped at the launcher (POST /api/engine/stop, before the supervisor's stop). Whoever does it wants the
        card: the job that runs goes back to its place in the queue instead of failing, and the queue does not start the engine
        again at once. With `hold` a person asks (the page's button, `firemine stop`): the queue, also one whose jobs only wait,
        starts none until `resume_queue`. Without it a program does (`firemine bench`, overgear's count), and nobody would
        press anything: the queue goes on by itself once the engine is not used any more (`_told`). Returns whether the queue now
        waits for the user; nothing changes when no job runs or waits."""
        with self._lock:
            running = self._running() is not None
            if self._closed or not (running or self._queue):
                return False
            self._stop_asked = running
            if hold:
                self._held = _owner_hold("engine_stop_asked", "the engine was stopped for its user: the queue starts no job until it is "
                                         "resumed, and the one that ran, if any, is back in its place")
            else:
                self._told = time.monotonic()
        if hold:
            self._save()
        return hold

    def resume_queue(self) -> dict:
        """The user lets the queue go on (POST /api/media/jobs/resume): what waited for him ends, the wait that follows a
        program's stop too (`_told`), and every engine that could not start is tried again now. Returns the overview."""
        with self._added:
            self._held = self._told = None
            self._waits.clear()
            self._added.notify_all()
        self._save()
        return self.overview()

    def dismiss(self, job_id=None) -> None:
        """Take failed job `job_id` (or, without an id, every one) off the list of the overview; raises MediaError not_found
        for one that is not on it."""
        with self._lock:
            if job_id is not None and job_id not in self._failed:
                raise MediaError("not_found", "no failed job %s: it may have been dismissed already" % job_id)
            self._failed = [] if job_id is None else [kept for kept in self._failed if kept != job_id]
            self._forget()
        self._save()

    def reservation_granted(self) -> None:
        """App.reserve_gpu granted a reservation: the refusal the queue kept (`reservation_refused`) is answered."""
        with self._lock:
            self._asked = None

    def reservation_refused(self, by: str) -> None:
        """App.reserve_gpu refused `by` because a job runs: the queue starts no other job until the reservation is granted,
        or until `by` has not asked again for RESERVE_ASKED_S."""
        with self._lock:
            self._asked = (by, time.monotonic())

    def busy_model(self):
        """The model the jobs keep the engine for: the running job's, else that of the next one to start (`_next`), also while
        the queue yields to a reservation or a benchmark (`_hold`). None when no job runs or waits, while no waiting one can go
        (the queue waits for the user, for memory, for an engine that did not start), which may last for hours and must not
        keep the chat's model out, and once a stop has taken the engine from the jobs: the program that sent it may start its own
        at once (`_told`). App.switch_model and POST /api/engine/start refuse another model while there is one, so that a /v1
        request or a start does not switch the engine away under a job or between two queued ones."""
        with self._lock:
            current = self._running()
            if current is not None:
                return None if self._stop_asked else current["model_id"]
            if self._held is not None or self._told is not None or self._stuck() is not None:
                return None
            following = self._next()
            return None if following is None else self._jobs[following]["model_id"]

    def history(self) -> list:
        return self._store.read()["items"]

    def remove(self, item_id: str) -> bool:
        with self._store.update() as data:
            kept = [item for item in data["items"] if item["id"] != item_id]
            gone = [item for item in data["items"] if item["id"] == item_id]
            data["items"] = kept
        for item in gone:
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(self.files_dir, item["file"]))
        return bool(gone)

    def file_path(self, name: str):
        """The path of a result file by its name in the history, or None (no traversal: a fixed name pattern)."""
        if not FILE_NAME.fullmatch(name):
            return None
        path = os.path.join(self.files_dir, name)
        return path if os.path.isfile(path) else None

    # ------------------------------------------------------------ actions

    def _model(self, model_id: str) -> tuple:
        """(registry entry, its media part) of a usable registered image or video model; raises MediaError unknown_model or
        not_a_media_model."""
        entry = self.app.registry.get(model_id)
        if entry is None or not entry.get("descriptor") or entry.get("error"):
            raise MediaError("unknown_model", "no usable registered model %r" % model_id)
        info = entry["descriptor"].get("media")
        if not info:
            raise MediaError("not_a_media_model", "%s is a language model, not an image or video model" % model_id)
        return entry, info

    def submit(self, model_id: str, raw: dict) -> dict:
        """Check the request and put its job at the end of the queue, on disk too (`_save`); raises MediaError
        (unknown_model, not_a_media_model, bad_params, queue_full, storage_failed: its images could not be written)."""
        entry, info = self._model(model_id)
        try:
            params = media.check_params(info["family"], raw, media.model_files(entry))
        except media.ParamsError as error:
            raise MediaError("bad_params", str(error)) from error
        if params["seed"] is None:
            params["seed"] = secrets.randbelow(media.SEED_MAX)
        self._check_room()  # before its images are written
        hold = self._hold()  # for the view
        job_id = secrets.token_hex(8)
        try:
            stored = self._keep_images(job_id, params)
        except OSError as error:  # a full disk: the job cannot be kept
            raise MediaError("storage_failed", "the job's reference images could not be written to %s: %s"
                             % (self.queue_dir, error.strerror or error)) from error
        try:
            with self._lock:
                self._check_room()
                job = {"id": job_id, "kind": info["kind"], "model_id": model_id,
                       "model_name": entry["name"], "family": info["family"], "params": media.public_params(params),
                       "state": WAITING, "stage": None, "step": None, "steps": None, "message": None, "error": None,
                       "engine_exit": None, "restarted": 0, "submitted_at": time.time(), "created_at": None,
                       "finished_at": None, "item": None, "timeline": [], "nodes": []}
                self._jobs[job_id] = job
                self._queue.append(job_id)
                self._work[job_id] = (stored, entry)  # the images in files; the job view and the history keep none
                self._start_worker()
                self._added.notify()
                view = self._view(job, hold)
        except MediaError:
            _remove_job_files(self.queue_dir, job_id)
            raise
        self._save()
        return view

    def _check_room(self) -> None:
        if len(self._queue) >= QUEUE_MAX:
            raise MediaError("queue_full", "%d jobs are waiting already; send this one when the queue is shorter"
                             % len(self._queue))

    def _start_worker(self) -> None:
        """The worker thread, unless it runs (the caller holds the lock)."""
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._serve, daemon=True, name="media-jobs")
            self._worker.start()

    def cancel(self, job_id=None, everything: bool = False):
        """Stop jobs and return the view of the one concerned. Without arguments: the running job, and the queue stays.
        With `job_id`: that job; a waiting one leaves the queue (`cancelled`), the running one stops. With `everything`:
        every waiting job and the running one. The running job is interrupted in its engine (ComfyUI's /interrupt for its
        prompt, sd-server's job /cancel) within a second; one still waiting for its engine stops once it is loaded. It
        leaves queue.json at once, so that one whose engine does not obey does not come back after a restart.
        Raises MediaError not_found for an id the launcher does not know."""
        with self._lock:
            if job_id is not None and job_id not in self._jobs:
                raise MediaError("not_found", "no job %s: it may have finished too long ago, or before the launcher started"
                                 % job_id)
            if everything:
                dropped = list(self._queue)
            else:
                dropped = [job_id] if job_id in self._queue else []
            for waiting in dropped:
                self._queue.remove(waiting)
                self._work.pop(waiting, None)
                self._doomed.add(waiting)
                self._jobs[waiting].update(state="cancelled", finished_at=time.time(), message="cancelled",
                                           error="removed from the queue")
            current = self._running()
            stopping = current is not None and job_id in (None, current["id"])
            if stopping:
                if not self._cancel.is_set():
                    self._cancel_at = time.time()
                self._cancel.set()
            self._forget()
            shown = self._jobs.get(self._current if job_id is None else job_id)
            shown = None if shown is None else self._view(shown)
        if dropped or stopping:
            self._save()
        return shown

    # ------------------------------------------------------------ the queue on disk

    def _keep_images(self, job_id: str, params: dict) -> dict:
        """The job's params with each reference image written to queue_dir as `<id>-<slot>.<ext>` (fsynced: the machine
        has lost power before) and named there as {mime, file}; queue.json holds no image."""
        images = params.get("reference_images")
        if not images:
            return params
        os.makedirs(self.queue_dir, exist_ok=True)
        kept = []
        try:
            for index, value in enumerate(images):
                if value is None:
                    kept.append(None)
                    continue
                mime, data = media.decode_image(value)
                name = "%s-%d%s" % (job_id, index + 1, IMAGE_EXTENSION[mime])
                temporary = os.path.join(self.queue_dir, "." + name + ".part")
                with open(temporary, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, os.path.join(self.queue_dir, name))
                kept.append({"mime": mime, "file": name})
        except BaseException:
            _remove_job_files(self.queue_dir, job_id)
            _remove_job_files(self.queue_dir, "." + job_id)
            raise
        return {**params, "reference_images": kept}

    def _load_images(self, params: dict) -> dict:
        """The params a job runs with: its reference images read back from queue_dir as data URLs."""
        images = params.get("reference_images")
        if not images:
            return params
        loaded = []
        for value in images:
            if value is None:
                loaded.append(None)
                continue
            with open(os.path.join(self.queue_dir, value["file"]), "rb") as stream:
                loaded.append("data:%s;base64,%s" % (value["mime"], base64.b64encode(stream.read()).decode("ascii")))
        return {**params, "reference_images": loaded}

    def _save(self) -> None:
        """Write the queue to queue.json, atomically: the job that runs (unless it was told to stop) and the waiting ones, in the
        order they came, each with its params (the images as file names) and `wait`, what only the user ends for it, if anything
        (its engine, or its model, used up its tries: `_keep`); the failed ones to show, what the queue waits for the user for
        (`_held`), and no `clean` mark (`close` sets it); then remove the images of the jobs that left it (`_doomed`), only now that
        the file no longer names them. Called after every change of the queue, outside the lock. A write that fails (a full disk) is
        logged once and leaves `_dirty`: the worker writes again at every look until one succeeds. Nothing is written once the
        launcher stops (`close`)."""
        with self._saving:
            with self._lock:
                if self._closed:
                    return
                jobs = []
                for job_id, job in self._jobs.items():
                    if job_id in self._work and not (job_id == self._current and self._cancel.is_set()):
                        paused = (self._wait(job_id) or {"paused": {}})["paused"]
                        jobs.append(copy.deepcopy({"job": job, "params": self._work[job_id][0], "wait": paused if paused.get("owner") else None}))
                failed = [copy.deepcopy(self._jobs[job_id]) for job_id in self._failed]
                held = copy.deepcopy(self._held)
                doomed = set(self._doomed)
            try:
                with self._queue_store.update() as data:
                    data.update(jobs=jobs, failed=failed, held=held, clean=False)
            except (OSError, StoreError) as error:
                with self._added:
                    if not self._dirty:
                        self._log("the media queue was not written to %s: %s; written again at every look of the queue"
                                  % (self._queue_store.path, error))
                    self._dirty = True
                    self._added.notify_all()
                return
            for job_id in doomed:
                _remove_job_files(self.queue_dir, job_id)
            with self._lock:
                self._doomed -= doomed
                if self._dirty:
                    self._log("the media queue was written to %s again" % self._queue_store.path)
                self._dirty = False

    def _log(self, text: str) -> None:
        self.app.log(text)

    def _lost_image(self, job_id: str, params: dict):
        """The first reference image of a job read from queue.json that is not the file `_keep_images` wrote for it
        (`<id>-<slot><ext>` in queue_dir, of a known type) or no longer exists, as text; None when every one is there."""
        images = params.get("reference_images") or []
        if not isinstance(images, list):
            return repr(images)[:80]
        for slot, value in enumerate(images):
            if value is None:
                continue
            if not isinstance(value, dict) or value.get("mime") not in IMAGE_EXTENSION \
                    or value.get("file") != "%s-%d%s" % (job_id, slot + 1, IMAGE_EXTENSION[value["mime"]]):
                return repr(value)[:80]
            if not os.path.isfile(os.path.join(self.queue_dir, value["file"])):
                return value["file"]
        return None

    def resume(self) -> None:
        """Take up the queue the launcher before this one left in queue.json; `firemine serve` calls it once, before it
        serves. The jobs come back in their order with their ids, settings, images and submitted_at, the one that
        was running in its place too, `waiting`, with `restarted` one more, and the files of its run
        removed (ComfyUI's input and output, a part of its result). A job whose model is no longer a registered image or
        video model fails (unknown_model, not_a_media_model) instead of blocking the queue; one the history already holds
        (the launcher stopped between the history and the queue's write) is done; one whose reference images are not the
        files `_keep_images` wrote for it, or are gone, fails (images_lost: a name from the file is never opened, so none
        points outside the queue's folder). A record of a job that had ended is left out. The failed jobs that nobody has
        dismissed come back too, with those that fail here. A file with jobs and no `clean` mark (`close`) was left by a
        computer that went off or a launcher that was killed, with a job running or not: the queue starts nothing by itself
        then (`_held`, code `interrupted`), and one that waited for the user still does, as does an engine, or a model, that had
        used up its tries (`wait` of its jobs). A queue.json that cannot be read is set aside with its images (`_set_aside`), and the
        queue starts empty."""
        path = self._queue_store.path
        aside = False
        try:
            data = self._queue_store.read()
            records, failed, held, clean = data["jobs"], data["failed"], data["held"], data["clean"] is True
            if not isinstance(records, list) or not isinstance(failed, list):
                raise StoreError("its jobs are not a list")
        except (OSError, StoreError, KeyError) as error:
            self._set_aside(error)
            records, failed, held, clean, aside = [], [], None, True, True
        try:
            done = {item["id"]: item for item in self.history()}
        except (OSError, StoreError, KeyError, TypeError):
            done = {}
        for job in failed:
            if isinstance(job, dict) and isinstance(job.get("id"), str) and JOB_ID.fullmatch(job["id"]) and job.get("state") == "failed" \
                    and "created_at" in job and "finished_at" in job and job["id"] not in self._jobs:
                self._jobs[job["id"]] = job
                self._failed.append(job["id"])
        now, resumed, restarted = time.time(), [], 0
        for record in records:
            try:
                job, params = dict(record["job"]), dict(record["params"])
                if not isinstance(job["id"], str) or not JOB_ID.fullmatch(job["id"]) or job["id"] in self._jobs:
                    raise ValueError("a bad or repeated id %r" % job["id"])
                if not isinstance(job["model_id"], str):
                    raise ValueError("a bad model id %r" % job["model_id"])
                running, restarts = job["state"] in ACTIVE, int(job["restarted"])
                job.update(stage=None, step=None, steps=None, timeline=[], nodes=[], message=None, error=None,
                           engine_exit=None, created_at=None, finished_at=None, item=None)
            except (KeyError, TypeError, ValueError) as error:
                self._log("a job of the media queue %s could not be read (%s): left out" % (path, error))
                continue
            if job["state"] in FINISHED:  # it ended; a write of the file without it did not follow
                continue
            if job["id"] in done:  # finished: its result is in the history
                item = done[job["id"]]
                job.update(state="done", item=item, finished_at=item.get("created_at"))
                self._jobs[job["id"]] = job
                continue
            if running:
                job["restarted"] = restarts + 1
                restarted += 1
                comfyui = self.app.adapters.get("comfyui")
                if comfyui is not None:
                    _remove_job_files(comfyui.work_dir("input"), job["id"])
                    _remove_job_files(comfyui.work_dir("output", "firemine"), job["id"])
                _remove_job_files(self.files_dir, job["id"])  # a result the history does not hold
                _remove_job_files(self.files_dir, "." + job["id"])  # a part of one
            try:
                entry, _ = self._model(job["model_id"])
                lost = self._lost_image(job["id"], params)
                if lost:
                    raise MediaError("images_lost", "its reference image %s is gone" % lost)
            except MediaError as error:
                job.update(state="failed", finished_at=now, message=error.code,
                           error="%s, when the launcher took up the queue after a restart" % error)
                self._jobs[job["id"]] = job
                self._failed.append(job["id"])
                self._log_failed(job)
                continue
            job["state"] = WAITING
            self._jobs[job["id"]] = job
            resumed.append((job["id"], params, entry))
            if isinstance(record.get("wait"), dict):
                engine, model = _wait_keys(entry)
                self._waits[model if record["wait"].get("model_id") else engine] = {"until": math.inf, "tries": [], "paused": record["wait"]}
        with self._lock:
            for job_id, params, entry in resumed:
                self._queue.append(job_id)
                self._work[job_id] = (params, entry)
            if resumed and not clean:
                self._held = _owner_hold("interrupted", "the computer went off or the launcher was killed with jobs in the queue: "
                                         "it starts none of them by itself")
            elif resumed and isinstance(held, dict) and {"code", "by", "message"} <= held.keys():
                self._held = held
        kept = {job_id for job_id, _, _ in resumed}
        with contextlib.suppress(OSError):
            left = [name for name in os.listdir(self.queue_dir) if name.lstrip(".")[:16] not in kept]  # the images of jobs that left the queue,
            if aside or os.path.exists(path + ".bad"):  # or of a file set aside, now or before, that a full disk kept here: never removed
                self._move_images(left)
            else:
                for name in left:
                    with contextlib.suppress(OSError):
                        os.unlink(os.path.join(self.queue_dir, name))
        self._save()  # the file as the queue now is; if it fails, the worker writes it again
        with self._added:
            if self._queue or self._dirty:
                self._start_worker()
                self._added.notify()
        if records:
            self._log("the media queue was taken up after a restart: %d jobs wait, %d of them were running; %d of %s did not "
                      "come back (done, failed or unreadable)" % (len(resumed), restarted, len(records) - len(resumed), path))

    def _set_aside(self, error: Exception) -> None:
        """A queue.json that cannot be read (damaged, or of a launcher that wrote another one): it is kept as queue.json.bad, and
        the reference images of its jobs are moved from queue/ to queue.bad/, as what the user had sent is nowhere else. The
        launcher's log says where they are; nothing removes them, and those that a full disk leaves in queue/ are moved by a later
        start (`resume`)."""
        path, images = self._queue_store.path, []
        with contextlib.suppress(OSError):
            os.replace(path, path + ".bad")
        with contextlib.suppress(OSError):
            images = os.listdir(self.queue_dir)
        moved = self._move_images(images)
        self._log("the media queue %s could not be read (%s): the queue starts empty; the file is kept as %s.bad%s%s"
                  % (path, "it has no %s" % error if isinstance(error, KeyError) else error, path,
                     ", and the reference images of its jobs (%d) are in %s.bad" % (moved, self.queue_dir) if moved else "",
                     "; %d more stay in %s until a later start can move them" % (len(images) - moved, self.queue_dir) if moved < len(images) else ""))

    def _move_images(self, names: list) -> int:
        """Move these files of queue/ to queue.bad/; returns how many went (a full disk may stop some)."""
        folder, moved = self.queue_dir + ".bad", 0
        for name in names:
            with contextlib.suppress(OSError):
                os.makedirs(folder, exist_ok=True)
                os.replace(os.path.join(self.queue_dir, name), os.path.join(folder, name))
                moved += 1
        return moved

    # ------------------------------------------------------------ the worker

    def _serve(self) -> None:
        """The waiting jobs, one at a time: always the first, in the order they came, that nothing of its own keeps
        (`_next`); none while the queue is held (`_hold`), and none once the launcher stops (`close`). A write of queue.json
        that failed is tried again at every look."""
        while True:
            with self._added:
                self._added.wait_for(lambda: self._closed or self._queue or self._dirty)
                if self._closed:
                    return
                dirty = self._dirty
            if dirty:
                self._save()
            hold = self._hold()  # outside the lock: it asks the launcher
            with self._added:
                if self._closed:
                    return
                job_id = self._next() if hold is None else None
                if job_id is None:
                    self._added.wait(PAUSE_POLL_S)  # a new job wakes it earlier; a failed write is tried again after it
                    continue
                self._queue.remove(job_id)
                params, entry = self._work[job_id]
                self._cancel.clear()
                self._yielded = self._stop_asked = False
                self._before, self._current = self._current, job_id
                self._jobs[job_id].update(state="loading", created_at=time.time(), timeline=[{"stage": "start", "t": 0.0}])
                job = copy.deepcopy(self._jobs[job_id])
            self._save()  # it runs: a restart puts it back in its place
            job["params"] = params
            self._run(job, entry)

    def _hold(self):
        """What keeps the queue from starting any job, as {code, by, message}, or None. First what waits for the user, with
        `owner` true (`_held`): `engine_stop_asked`, `interrupted`. Then a reservation of the GPU (`gpu_reserved`, `by` its
        holder), a benchmark or a calibration (`bench_running`), an engine that another program stopped, until nobody has used
        it for TOLD_TO_STOP_WAIT_S (`engine_told_to_stop`), a reservation that ended less than RESERVE_GRACE_S ago
        (`gpu_released`, `by` its former holder) and one refused less than RESERVE_ASKED_S ago because a job ran and not granted
        since (`gpu_asked`). What keeps single jobs is not here (`_wait`): one that goes ahead of them asks this as it loads."""
        busy = self.app._gpu_busy()  # (code, message) of a reservation, a benchmark or a calibration, or None
        held = self.app.gpu_reservation()
        ended = self.app.reservation_ended()
        used = self.app.engine_last_used() if self._told is not None else None  # asked only then, and before the lock: it asks the supervisor
        now = time.monotonic()
        with self._lock:
            if self._told is not None:  # counted from the last use: the program that stopped the engine, or somebody else, worked with one
                self._told = max(self._told, used or 0.0)
                if now - self._told >= TOLD_TO_STOP_WAIT_S:
                    self._told = None
            if self._held is not None:
                return copy.deepcopy(self._held)
            if busy is not None:
                return {"code": busy[0], "by": held["by"] if held is not None else None, "message": busy[1]}
            if self._told is not None:
                return {"code": "engine_told_to_stop", "by": None,
                        "message": "another program stopped the engine (a stop sent to the launcher, systemd, a kill): the queue goes on "
                                   "once nobody has used the engine for %.0f s" % TOLD_TO_STOP_WAIT_S}
            if ended is not None and now - ended[1] < RESERVE_GRACE_S:
                return {"code": "gpu_released", "by": ended[0],
                        "message": "the GPU was reserved by %s until a moment ago: the queue waits %.0f s, in case it "
                                   "reserves it again" % (ended[0], RESERVE_GRACE_S)}
            if self._asked is not None and now - self._asked[1] < RESERVE_ASKED_S:
                return {"code": "gpu_asked", "by": self._asked[0],
                        "message": "%s asked to reserve the GPU while a job ran" % self._asked[0]}
            return None

    def _wait(self, job_id: str):
        """What keeps job `job_id` alone from starting (`_waits`: its media engine that did not start, or its model, which lacks
        memory or does not start), the longer of the two when there are both, the engine's when they end together; None when nothing
        does (the caller holds the lock)."""
        waits = [self._waits[key] for key in _wait_keys(self._work[job_id][1]) if key in self._waits]
        return max(waits, key=lambda wait: wait["until"], default=None)

    def _next(self):
        """The id of the job to start next: the first waiting one, in the order they came, that nothing of its own keeps now
        (the caller holds the lock). One that was passed over is the first again when its time is over, so it is tried between two
        jobs of the others. When its media engine did not come up the last time, the engine's next try is the first job of another of
        its models, if one can go: one that has not failed, else the one tried the longest ago. None when no job waits or all are kept."""
        now, ready = time.monotonic(), []
        for job_id in self._queue:
            wait = self._wait(job_id)
            if wait is None or wait["until"] <= now:
                ready.append((job_id, *_wait_keys(self._work[job_id][1])))
        if not ready:
            return None
        first, engine, _ = ready[0]
        if engine not in self._waits:
            return first
        # a model that failed has a wait, over by now: the oldest try is the one that ended first
        return min((one for one in ready if one[1] == engine), key=lambda one: self._waits.get(one[2], {"until": 0.0})["until"])[0]

    def _stuck(self):
        """What the queue as a whole waits for when no job runs and each waiting one is kept by a wait of its own, one whose time is
        over too, as it is tried within a second (the caller holds the lock): a `paused` (`engine_unavailable`), or None. It is the
        first of those waits that ends by itself; when there is none, as every engine they need, or the engine with their model, did
        not start START_TRIES times, the first job's, with `owner` true."""
        waits = [self._wait(job_id) for job_id in self._queue]
        if not waits or None in waits or self._running() is not None:
            return None
        paused = [wait["paused"] for wait in waits]
        return next((one for one in paused if not one.get("owner")), paused[0])

    def _keep(self, job: dict, error: EngineUnavailable) -> None:
        """The engine of `job` could not start: its jobs are passed over for ENGINE_RETRY_S (the caller holds the lock). For want of
        memory, the jobs of its model, for as long as it lasts: nothing was started. For a media engine that does not start, the
        jobs of every model it runs; a start that failed is also one of this model's, whose file may be what stops the engine (sd-server
        reads its headers first): once the engine comes up with another model (`_next`), only this model's jobs go on waiting. After
        START_TRIES starts in a row that failed (each stops the engine that runs) a model is not tried again until `resume_queue`. The
        engine neither, but only when they were with at least two of its models: those of one model alone say nothing of the engine,
        and a job of another model that comes later, or that lacked memory until then, is still tried."""
        engine, model = _wait_keys(self._work[job["id"]][1])
        failed, now = error.code == "launch_failed", time.monotonic()
        keys = [model] if error.gates else [engine, model] if failed else [engine]
        for key in keys:
            tries = self._waits.get(key, {"tries": []})["tries"] + ([job["model_id"]] if failed else [])
            alone = " with this model" if failed and key == model else ""
            more = {"reason": str(error), "gates": error.gates, "model_id": job["model_id"] if key == model else None}
            if len(tries) < START_TRIES or (key == engine and len(set(tries)) < 2):
                until = now + ENGINE_RETRY_S
                paused = {"code": "engine_unavailable", "by": None,
                          "message": "the engine could not start%s, tried again every %.0f s: %s" % (alone, ENGINE_RETRY_S, error), **more}
            else:
                until = math.inf
                paused = _owner_hold("engine_unavailable", "the engine did not start %d times%s: %s" % (len(tries), alone, error), **more)
            self._waits[key] = {"until": until, "tries": tries, "paused": paused}

    def _gone(self) -> bool:
        """App.switch_model's `gone`, asked before it loads and at every look while the GPU is busy: True ends its wait. The
        job was stopped, or the queue is held (`_hold`) or was a moment ago: then the job yields and goes back to the queue."""
        if self._cancel.is_set():
            return True
        self._yielded = self._stop_asked or self._hold() is not None
        return self._yielded

    def _requeue(self, job: dict, told: bool = False, unavailable=None) -> None:
        """The job waits again, as it was before it started, in its own place: the head of the queue, unless it had gone ahead
        of others. With `told`, one whose engine was told to stop from outside, with `restarted` one more, and the queue waits
        (`_hold`); with `unavailable`, the EngineUnavailable of one whose engine could not start, it is passed over for a while
        (`_keep`). One stopped after its last look at the stop (`_generate`) ends cancelled instead: decided under the lock that
        `cancel` takes, so no stop is lost and "stop everything" leaves nothing queued."""
        with self._lock:
            stopped = self._cancel.is_set()
            if not stopped:
                waiting = self._jobs[job["id"]]
                waiting.update(state=WAITING, created_at=None, timeline=[], stage=None, step=None, steps=None, nodes=[])
                if told:
                    waiting.update(restarted=waiting["restarted"] + 1, engine_exit=None)
                    self._told = time.monotonic()
                if unavailable is not None:
                    self._keep(job, unavailable)
                self._queue = [job_id for job_id in self._jobs if job_id in self._queue or job_id == job["id"]]  # `_jobs`: as they came
                self._current = self._before
        if stopped:
            self._finish("cancelled", error="stopped before it started", message="cancelled")
        else:
            self._save()

    def _forget(self) -> None:
        """Keep the last KEEP_FINISHED finished jobs, the last two that ran and the failed ones to show; with no job left to
        run, nothing waits for the user any more, or for the program that stopped the engine, and a wait goes with the last
        job it kept (the caller holds the lock)."""
        if not self._queue and self._running() is None:
            self._held = self._told = None
        needed = {key for _, entry in self._work.values() for key in _wait_keys(entry)}
        for key in [key for key in self._waits if key not in needed]:
            del self._waits[key]
        finished = [job_id for job_id, job in self._jobs.items()
                    if job["state"] in FINISHED and job_id not in (self._current, self._before) and job_id not in self._failed]
        for job_id in finished[:max(0, len(finished) - KEEP_FINISHED)]:
            del self._jobs[job_id]

    def _update(self, **changes) -> None:
        with self._lock:
            job = self._jobs.get(self._current)
            if job is not None:
                record_stage(job, changes, time.time())
                job.update(changes)

    def _finish(self, state: str, **changes) -> None:
        """The running job ends: its final state and its leaving the queue under one hold of the lock (a save made by
        another thread sees both or neither), then queue.json without it, then its images (`_save`). One that failed stays
        in the overview until it is dismissed, and has a line in the launcher's log: the next job may take its place on the
        page within a second."""
        now = time.time()
        changes = {"state": state, "finished_at": now, **changes}
        with self._lock:
            job = self._jobs.get(self._current)
            if job is not None:
                record_stage(job, changes, now)
                job.update(changes)
                if state == "failed" and not self._closed:  # a launcher that stops ends its job's engine: queue.json keeps the job
                    self._failed = [*self._failed, job["id"]][-KEEP_FAILED:]
                    self._log_failed(job)
            self._work.pop(self._current, None)
            self._doomed.add(self._current)
            self._forget()
        self._save()

    def _log_failed(self, job: dict) -> None:
        self._log("media job %s failed (%s, %r): %s: %s" % (job["id"], job["model_id"], str((job.get("params") or {}).get("prompt"))[:60],
                                                            job["message"], job["error"]))

    def _vram(self):
        """The launcher's GPU's used VRAM now, from the same reading as /api/hardware."""
        return (hardware_module.select_gpu(self.app.hardware_fn(), self.gpu) or {}).get("vram_used_mib")

    def _run(self, job: dict, entry: dict) -> None:
        try:
            job["params"] = self._load_images(job["params"])
            self._generate(job, entry)
        except Yield:
            self._requeue(job)
        except ToldToStop:
            self._requeue(job, told=True)
        except EngineUnavailable as error:
            self._requeue(job, unavailable=error)
        except MediaError as error:
            self._finish("cancelled" if error.code == "cancelled" else "failed", error=str(error), message=error.code,
                         engine_exit=error.engine_exit)
        except Exception as error:  # an engine that died, a broken reply: the job fails, the launcher keeps serving
            self._finish("failed", error="%s: %s" % (type(error).__name__, error), message="internal_error")

    def _generate(self, job: dict, entry: dict) -> None:
        started = job["created_at"]
        info = entry["descriptor"]["media"]
        loras = media.job_loras(job["family"], media.model_files(entry), job["params"])
        status = self.app.supervisor.status()
        if status.get("model_id") == job["model_id"] and status.get("state") == "ready" and \
                self._engine_loras[0] == status.get("started_at") and self._engine_loras[1] != loras:
            self.app.supervisor.stop(wait=True, timeout=self.app.supervisor.stop_wait_s)
        loaded_here = self.app.supervisor.status().get("model_id") != job["model_id"] or \
            self.app.supervisor.status().get("state") != "ready"
        try:
            self.app.switch_model(job["model_id"], gone=self._gone)
        except Exception as error:  # ApiError from the launcher (launch_failed), or ClientGone when `_gone` ended the wait
            if self._cancel.is_set():
                raise MediaError("cancelled", "stopped before it started") from error
            if self._yielded or self._stop_asked:
                raise Yield() from error
            code, text = getattr(error, "code", "launch_failed"), getattr(error, "message", str(error))
            broken = getattr(error, "params", {}).get("problem")  # App.start_plan: what an update of the system took from under the engine
            if broken:  # nothing was started, and a repair or the end of the update brings it back: the jobs wait for that as for the memory
                raise EngineUnavailable(code, broken["text"]) from error
            lacking = getattr(error, "params", {}).get("resource")  # App.start_plan: what the machine lacks now, for a model it can run
            if lacking:
                raise EngineUnavailable(code, "; ".join(gate["message"] for gate in lacking), lacking) from error
            if code in ("launch_failed", "engine_busy", "card_stuck"):
                raise EngineUnavailable(code, text) from error
            adapter = self.app.adapters.get(info["engine"])
            if code in ("no_eligible_engine", "engine_not_runnable") and (adapter is None or not adapter.is_built()):  # its build script may be at work
                raise EngineUnavailable("launch_failed", "the %s engine is not built" % info["engine"]) from error
            raise MediaError(code, text) from error
        ready = time.time()
        if self._cancel.is_set():
            raise MediaError("cancelled", "stopped before it started")
        status = self.app.supervisor.status()
        if self._stop_asked:  # the stop came between the end of the engine before and the start of this one
            if status.get("model_id") == job["model_id"]:  # not the engine that the program has started since
                self.app.supervisor.stop(wait=True, timeout=self.app.supervisor.stop_wait_s)
            raise Yield()
        if status.get("engine") != info["engine"] or status.get("state") != "ready":
            raise EngineUnavailable("launch_failed", "the %s engine came up and did not stay: %s"
                                    % (info["engine"], (status.get("error") or "it is %s" % status.get("state")).splitlines()[0]))
        with self._lock:  # what kept the jobs of this model and of this engine is over
            for key in _wait_keys(entry):
                self._waits.pop(key, None)
        self._engine_loras = (status.get("started_at"), loras)
        self._peak = self._idle = self._vram()
        run = self._run_comfyui if info["engine"] == "comfyui" else self._run_sdcpp
        try:
            body, extension, queued, timings = run(status["port"], job, entry)
        except OSError as error:  # the connection to the engine broke: it died, or is dying
            raise self._engine_gone(error) from error
        self._update(state="saving", stage="save", step=None, steps=None)
        os.makedirs(self.files_dir, exist_ok=True)
        if extension == ".webm":  # sd-server's WebM holds PCM audio, which Firefox and Safari do not play
            body, extension = _to_mp4(body, self.files_dir, job["id"]) or (body, extension)
        name = job["id"] + extension
        temporary = os.path.join(self.files_dir, "." + name + ".part")
        with open(temporary, "wb") as stream:
            stream.write(body)
        os.replace(temporary, os.path.join(self.files_dir, name))
        done = time.time()
        item = {"id": job["id"], "kind": job["kind"], "model_id": job["model_id"], "model_name": job["model_name"],
                "family": job["family"], "label": info["label"], "engine": info["engine"],
                "audio": bool(info.get("audio") and (info.get("files") or {}).get("audio_vae")
                              and job["params"].get("sound", 1)),
                "prompt": job["params"]["prompt"],
                "params": {k: v for k, v in media.public_params(job["params"]).items() if k != "prompt"},
                "file": name, "mime": MIME[extension], "bytes": len(body), "created_at": done,
                "timings": {"total_s": round(done - started, 1), "load_s": round(ready - started, 1),
                            "generate_s": round(done - queued, 1), **timings},
                "engine_loaded": loaded_here, "peak_vram_mib": self._peak, "idle_vram_mib": self._idle}
        with self._store.update() as data:
            data["items"].insert(0, item)
        self._finish("done", stage=None, item=item)

    def _watch(self) -> None:
        """Once a second while an engine works: the VRAM reading for the peak, and whether the engine still runs."""
        vram = self._vram()
        if vram is not None and (self._peak is None or vram > self._peak):
            self._peak = vram
        if self._cancel.is_set() and time.time() - self._cancel_at > CANCEL_GRACE_S:
            self.app.supervisor.stop(wait=True, timeout=self.app.supervisor.stop_wait_s)
            raise MediaError("cancelled", "stopped with its engine")
        status = self.app.supervisor.status()
        if self._stop_asked or status.get("state") != "ready":
            raise self._engine_ended(status)

    def _engine_ended(self, status: dict) -> Exception:
        """What a job whose engine is no longer ready raises: Yield when it was stopped at the launcher (`engine_stop_asked`:
        whatever the state is now, as a program that stopped it may have started an engine of its own since),
        ToldToStop for an engine told to stop from outside the launcher (Supervisor.told_to_stop), else engine_stopped with
        how it ended (`_stopped`)."""
        if self._stop_asked:
            return Yield()
        if status.get("state") == "failed" and self.app.supervisor.told_to_stop():
            return ToldToStop()
        return _stopped(status)

    def _engine_gone(self, error: OSError) -> Exception:
        """The error of a job whose connection to its engine broke (ComfyUI's WebSocket closed, a refused request): once
        the supervisor finds the engine gone, engine_stopped with its reason; cancelled when the job was stopped; else
        generation_failed with the broken connection."""
        deadline = time.monotonic() + self.app.supervisor.stop_grace_s + ENGINE_GONE_WAIT_S
        while True:
            if self._cancel.is_set():
                return MediaError("cancelled", "stopped")
            status = self.app.supervisor.status()
            if self._stop_asked or status.get("state") != "ready":
                return self._engine_ended(status)
            if time.monotonic() >= deadline:
                return MediaError("generation_failed", "the connection to the engine broke: %s: %s"
                                  % (type(error).__name__, error))
            time.sleep(0.2)

    # ------------------------------------------------------------ ComfyUI: a workflow, its WebSocket, /view

    def _run_comfyui(self, port: int, job: dict, entry: dict) -> tuple:
        adapter = self.app.adapters["comfyui"]
        try:
            return self._comfyui_job(port, job, entry, adapter)
        finally:  # whatever the end: the job's reference images and slot latents, and ComfyUI's copy of the result
            _remove_job_files(adapter.work_dir("input"), job["id"])
            _remove_job_files(adapter.work_dir("output", "firemine"), job["id"])

    def _comfyui_job(self, port: int, job: dict, entry: dict, adapter) -> tuple:
        # reference images go to ComfyUI's input folder first; the workflow's LoadImage nodes name them
        images = {}
        for index, value in enumerate(job["params"].get("reference_images") or []):
            if value is not None:
                images[index] = _upload_image(port, "%s-%d" % (job["id"], index + 1), *media.decode_image(value))
        # LTX-2.5's subjects: each one's slot embedding as a .latent file beside the images (LoadLatent reads it)
        files = media.model_files(entry)
        latents = {}
        for index, data in media.reference_latents(job["family"], files, job["params"]).items():
            latents[index] = "%s-%d.latent" % (job["id"], index + 1)
            os.makedirs(adapter.work_dir("input"), exist_ok=True)
            with open(adapter.work_dir("input", latents[index]), "wb") as stream:
                stream.write(data)
        graph = media.build_workflow(job["family"], files, job["params"], "firemine/" + job["id"], images, latents)
        client = secrets.token_hex(8)
        socket_ = WebSocket(port, "/ws?clientId=" + client)
        try:
            self._update(state="queued")
            code, raw = _request(port, "POST", "/prompt", {"prompt": graph, "client_id": client})
            reply = _json(raw) or {}
            if code != 200 or not reply.get("prompt_id"):
                raise MediaError("workflow_refused", _comfy_error(reply) or "ComfyUI answered %d" % code)
            prompt_id = reply["prompt_id"]
            queued = time.time()
            stages = media.FAMILIES[job["family"]]["stages"]
            times = NodeTimes(graph)
            outcome = None
            while outcome is None:
                if self._cancel.is_set():  # this prompt only: a stop must not reach the next job's
                    with contextlib.suppress(OSError):
                        _request(port, "POST", "/interrupt", {"prompt_id": prompt_id}, timeout=5)
                text = socket_.recv(POLL_S)
                if text is None:
                    self._watch()
                    continue
                self._watch()
                message = _json(text.encode("utf-8")) or {}
                data = message.get("data") or {}
                if data.get("prompt_id") not in (None, prompt_id):
                    continue
                kind = message.get("type")
                if times.see(kind, data, time.monotonic()):
                    self._update(nodes=copy.deepcopy(times.nodes))
                if kind == "executing" and data.get("node") is not None:
                    self._update(state="running", stage=stages.get(str(data["node"])), step=None, steps=None)
                elif kind == "progress":
                    stage = stages.get(str(data.get("node")))
                    self._update(state="running", stage=stage or "sample", step=data.get("value"),
                                 steps=data.get("max"))
                elif kind == "execution_success" or (kind == "executing" and data.get("node") is None):
                    outcome = "done"
                elif kind == "execution_error":
                    raise MediaError("generation_failed", "%s: %s" % (data.get("node_type"),
                                                                      data.get("exception_message", "").strip()))
                elif kind == "execution_interrupted":
                    raise MediaError("cancelled", "stopped")
        finally:
            socket_.close()
        # ComfyUI reports success from inside the run and records the history only after it, once it has freed
        # memory (seconds when models are moved off the GPU): wait for the entry
        deadline = time.time() + HISTORY_WAIT_S
        while True:
            code, raw = _request(port, "GET", "/history/" + urllib.parse.quote(prompt_id))
            entry = (_json(raw) or {}).get(prompt_id) if code == 200 else None
            if entry is not None or time.time() > deadline:
                break
            self._watch()
            time.sleep(0.2)
        outputs = (entry or {}).get("outputs") or {}
        produced = [f for node in outputs.values() for value in node.values() if isinstance(value, list)
                    for f in value if isinstance(f, dict) and f.get("filename") and f.get("type") == "output"]
        if not produced:
            raise MediaError("no_output", "ComfyUI finished without a file")
        found = produced[0]
        extension = os.path.splitext(found["filename"])[1].lower()
        if extension not in MIME:
            raise MediaError("no_output", "ComfyUI wrote %s, which the page cannot show" % found["filename"])
        query = urllib.parse.urlencode({"filename": found["filename"], "subfolder": found.get("subfolder", ""),
                                        "type": "output"})
        code, body = _request(port, "GET", "/view?" + query, timeout=120)
        if code != 200 or not body:
            raise MediaError("no_output", "ComfyUI did not hand over %s (HTTP %d)" % (found["filename"], code))
        return body, extension, queued, {"nodes": times.nodes}

    # ------------------------------------------------------------ sd-server: its native job API

    def _run_sdcpp(self, port: int, job: dict, entry: dict) -> tuple:
        self._update(state="queued")
        code, raw = _request(port, "POST", "/sdcpp/v1/vid_gen", media.build_sdcpp_request(job["family"], job["params"]))
        reply = _json(raw) or {}
        if code != 202 or not reply.get("id"):
            raise MediaError("workflow_refused", _sdcpp_error(reply) or "sd-server answered %d" % code)
        path = "/sdcpp/v1/jobs/" + urllib.parse.quote(reply["id"])
        queued = time.time()
        cancelled = False
        while True:
            if self._cancel.is_set() and not cancelled:
                with contextlib.suppress(OSError):
                    _request(port, "POST", path + "/cancel", {}, timeout=5)
                cancelled = True
            time.sleep(POLL_S)
            self._watch()
            code, raw = _request(port, "GET", path, timeout=120)
            state = _json(raw) or {}
            status = state.get("status")
            progress = state.get("progress") or {}
            if code != 200:
                raise MediaError("generation_failed", "sd-server lost the job (HTTP %d)" % code)
            if status == "generating":
                counted = progress.get("unit") == "steps"
                self._update(state="running", stage=SDCPP_STAGES.get(progress.get("stage")),
                             step=progress.get("completed") if counted else None,
                             steps=progress.get("total") if counted else None)
            elif status == "completed":
                result = state.get("result") or {}
                extension = SDCPP_TYPES.get(result.get("mime_type"))
                if not extension or not result.get("b64_json"):
                    raise MediaError("no_output", "sd-server finished without a file the page can show (%s)"
                                     % result.get("mime_type"))
                return base64.b64decode(result["b64_json"]), extension, queued, {}
            elif status == "failed":
                raise MediaError("generation_failed", _sdcpp_error(state) or "sd-server failed")
            elif status == "cancelled":
                raise MediaError("cancelled", "stopped")


def _comfy_error(reply: dict) -> str:
    """ComfyUI's reason for refusing a workflow: its error and the first node error."""
    error = reply.get("error") or {}
    text = (error.get("message") or "") if isinstance(error, dict) else str(error)
    for node, details in (reply.get("node_errors") or {}).items():
        for problem in (details or {}).get("errors") or []:
            return "%s (node %s %s: %s)" % (text, node, details.get("class_type"), problem.get("details") or
                                            problem.get("message"))
    return text


def _sdcpp_error(reply: dict) -> str:
    error = reply.get("error")
    return ((error.get("message") or error.get("code") or "") if isinstance(error, dict) else str(error or ""))


def _to_mp4(body: bytes, directory: str, stem: str):
    """(H.264 + AAC MP4 bytes, ".mp4") from a WebM with ffmpeg on the CPU, or None without ffmpeg or when it fails
    (the WebM is kept then: Chrome plays it, with its PCM sound)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    source, target = (os.path.join(directory, ".%s.%s" % (stem, ext)) for ext in ("webm", "mp4"))
    try:
        with open(source, "wb") as stream:
            stream.write(body)
        done = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", source, "-c:v", "libx264",
                               "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                               "-movflags", "+faststart", target], capture_output=True, timeout=900)
        if done.returncode != 0:
            return None
        with open(target, "rb") as stream:
            return stream.read(), ".mp4"
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        for path in (source, target):
            with contextlib.suppress(OSError):
                os.unlink(path)


def _remove_job_files(folder: str, job_id: str) -> None:
    """The files a job left in one of ComfyUI's folders, all named from its id: the reference images (`<id>-<slot>.png`,
    also one whose upload failed halfway), the slot latents (`<id>-<slot>.latent`) and ComfyUI's copy of the result
    (`<id>_00001_.mp4` under output/firemine)."""
    with contextlib.suppress(OSError):
        for name in os.listdir(folder):
            if name.startswith(job_id) and os.path.isfile(os.path.join(folder, name)):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(folder, name))


def _wait_keys(entry: dict) -> tuple:
    """The keys of `MediaJobs._waits` that concern a job of registry entry `entry`: its media engine's and its model's."""
    return ("engine", entry["descriptor"]["media"]["engine"]), ("model", entry["id"])


def _owner_hold(code: str, message: str, **more) -> dict:
    """A `paused` that only the user ends (MediaJobs.resume_queue)."""
    return {"code": code, "by": None, "message": message, "owner": True, **more}


def _stopped(status: dict) -> MediaError:
    """engine_stopped for an engine the supervisor no longer has ready. Once the supervisor has seen the process end, how
    it ended (`status["exit"]`, said by `supervisor.exit_reason`: `the engine was killed by SIGKILL while generating: out
    of memory, ...`), and the record in the job's `engine_exit` for the page; a stop the launcher was asked for says so.
    Before the end is seen (`stopping`), its state."""
    end, state = status.get("exit"), status.get("state")
    if state in ("stopping", "stopped"):
        how = "was stopped while generating" + (" (it %s)" % supervisor.exit_reason(end) if end else "")
    elif end:
        how = supervisor.exit_reason(end, "while generating")
    else:
        how = "stopped while generating: %s" % ((status.get("error") or "").split("\n", 1)[0] or "it is %s" % state)
    return MediaError("engine_stopped", "the engine " + how, engine_exit=end)
