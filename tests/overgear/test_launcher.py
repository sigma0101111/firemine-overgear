import contextlib
import http.client
import http.server
import json
import os
import socket
import threading
import time
import unittest
import urllib.error
from unittest import mock

from firemine.supervisor import CARD_STUCK
from overgear import launcher

from . import fast
from .test_checks import blocks_sigterm


class FakeLauncher:
    """A tiny HTTP server that records every POST as (path, body, Authorization header), and every GET as (path, None, header), and
    answers by `answer(path, n)`, where n counts the calls to that path (`answer(path, n, body)` with `with_body`, the request's JSON body, None for a
    GET). `answer` returns (status, payload), the payload as JSON or, given as bytes, as it is; with a status of None the connection is dropped without an answer, as by a launcher that is stopped then."""

    def __init__(self, answer=None, with_body: bool = False):
        self.calls = []
        self.records = []
        self.counts = {}
        outer = self
        answer = answer or (lambda path, n: (200, {"id": "r1", "expires": time.time() + 120}) if path != "/api/gpu/release"
                            else (204, None))

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.respond(None)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.respond(json.loads(self.rfile.read(length) or b"{}"))

            def respond(self, body):
                outer.calls.append(self.path)
                outer.records.append((self.path, body, self.headers.get("Authorization")))
                outer.counts[self.path] = outer.counts.get(self.path, 0) + 1
                status, payload = answer(self.path, outer.counts[self.path], *([body] if with_body else []))
                if status is None:
                    self.close_connection = True
                    return
                raw = payload if isinstance(payload, bytes) else b"" if payload is None else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def refused_url() -> str:
    """The address of a port nothing listens on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return "http://127.0.0.1:%d" % sock.getsockname()[1]


class LauncherUrlTest(unittest.TestCase):
    def test_the_url_of_the_configured_launcher(self):
        self.assertEqual(launcher.launcher_url({"host": "127.0.0.1", "port": 8080}), "http://127.0.0.1:8080")
        self.assertEqual(launcher.launcher_url({"host": "0.0.0.0", "port": 8080}), "http://127.0.0.1:8080")
        self.assertEqual(launcher.launcher_url({"host": "", "port": 9}), "http://127.0.0.1:9")
        self.assertEqual(launcher.launcher_url({"host": "::", "port": 9}), "http://127.0.0.1:9")
        self.assertEqual(launcher.launcher_url({"host": "::1", "port": 9}), "http://[::1]:9")
        self.assertEqual(launcher.launcher_url({"host": "box.lan", "port": 9}), "http://box.lan:9")


class ReadyModelTest(unittest.TestCase):
    """`ready_model`: the id the launcher's `GET /api/status` says its ready engine serves, else None."""

    def status(self, engine, code=200):
        fake = FakeLauncher(lambda path, n: (code, {"version": "x", "engine": engine, "gpu_reservation": None}))
        self.addCleanup(fake.close)
        return fake

    def test_a_ready_engine_gives_its_model(self):
        fake = self.status({"state": "ready", "model_id": "chat-q8", "engine": "strata-q4"})
        self.assertEqual(launcher.ready_model(fake.url, None), "chat-q8")
        self.assertEqual(fake.records, [("/api/status", None, None)])

    def test_the_api_key_is_sent(self):
        fake = self.status({"state": "ready", "model_id": "chat-q8"})
        launcher.ready_model(fake.url, "sesame")
        self.assertEqual(fake.records[0][2], "Bearer sesame")

    def test_an_engine_that_is_not_ready_gives_none(self):
        for state in ("stopped", "starting", "loading", "failed"):
            with self.subTest(state=state):
                fake = self.status({"state": state, "model_id": "chat-q8"})
                self.assertIsNone(launcher.ready_model(fake.url, None))

    def test_a_ready_engine_without_a_model_gives_none(self):
        for model_id in (None, ""):
            with self.subTest(model_id=model_id):
                self.assertIsNone(launcher.ready_model(self.status({"state": "ready", "model_id": model_id}).url, None))

    def test_an_error_status_or_a_strange_answer_gives_none(self):
        self.assertIsNone(launcher.ready_model(self.status({"state": "ready", "model_id": "chat-q8"}, code=401).url, None))
        for payload in (None, [], {"engine": None}, {"engine": "ready"}):
            with self.subTest(payload=payload):
                fake = FakeLauncher(lambda path, n, payload=payload: (200, payload))
                self.addCleanup(fake.close)
                self.assertIsNone(launcher.ready_model(fake.url, None))

    def test_a_launcher_that_does_not_answer_gives_none(self):
        self.assertIsNone(launcher.ready_model(refused_url(), None))


class AtWorkTest(unittest.TestCase):
    """`at_work`: the engine whose files the launcher uses now, and whether the card works there."""

    def at_work(self, status=None, bench=None, media=None, code=200, key=None):
        answers = {"/api/status": {"engine": {"state": "stopped", "engine": None}, "calibration": None, "gpu_reservation": None, **(status or {})}, "/api/bench/job": {"job": bench},
                   "/api/media/jobs": {"job": media, "queue": [], "paused": None, "failed": []}}
        self.fake = FakeLauncher(lambda path, n: (code, answers[path]))
        self.addCleanup(self.fake.close)
        return launcher.at_work(self.fake.url, key)

    def test_an_engine_that_is_up_uses_its_files_and_the_card_works_while_it_comes_and_goes(self):
        for state, answer in (("stopped", (None, False)), ("failed", (None, False)), ("starting", ("strata-q4", True)), ("ready", ("strata-q4", False)), ("stopping", ("strata-q4", True)),
                              ("stuck", ("strata-q4", False))):  # a stuck one ends with the PC: nobody waits for the card because of it
            with self.subTest(state=state):
                self.assertEqual(self.at_work({"engine": {"state": state, "engine": "strata-q4"}}), answer)

    def test_a_measurement_a_picture_and_a_reservation_are_work_of_the_card(self):
        self.assertEqual(self.at_work({"calibration": {"state": "running"}}), (None, True))
        self.assertEqual(self.at_work({"gpu_reservation": {"by": "overgear", "reason": "series s1"}}), (None, True))
        self.assertEqual(self.at_work(bench={"state": "running"}), (None, True))
        for state in ("loading", "queued", "running", "saving"):
            self.assertEqual(self.at_work({"engine": {"state": "ready", "engine": "comfyui"}}, media={"state": state}), ("comfyui", True))
        done = {"state": "done"}
        self.assertEqual(self.at_work({"calibration": done}, bench=done, media=done), (None, False))
        self.assertEqual(self.at_work(media={"state": "waiting"}), (None, False))

    def test_the_api_key_is_sent(self):
        self.at_work(key="sesame")
        self.assertEqual([(path, key) for path, _, key in self.fake.records], [(path, "Bearer sesame") for path in ("/api/status", "/api/bench/job", "/api/media/jobs")])

    def test_a_launcher_that_does_not_answer_or_says_something_else_uses_nothing(self):
        self.assertEqual(launcher.at_work(refused_url(), None), (None, False))
        self.assertEqual(self.at_work({"engine": {"state": "ready", "engine": "strata-q4"}}, code=500), (None, False))
        for payload in (None, [], {}, {"engine": "strata", "calibration": [], "gpu_reservation": "x", "job": 3}):
            with self.subTest(payload=payload):
                fake = FakeLauncher(lambda path, n, payload=payload: (200, payload))
                self.addCleanup(fake.close)
                self.assertEqual(launcher.at_work(fake.url, None), (None, False))


class GpuReservationTest(unittest.TestCase):
    """`gpu_reservation`: the reservation that the launcher's `GET /api/status` shows, else None."""

    HELD = {"by": "overgear", "reason": "series s1 of m2", "since": 1.0, "expires": 2.0}

    def status(self, payload, code=200):
        fake = FakeLauncher(lambda path, n: (code, payload))
        self.addCleanup(fake.close)
        return fake

    def test_a_reservation_that_stands_is_given_whole(self):
        fake = self.status({"engine": {"state": "stopped"}, "gpu_reservation": self.HELD})
        self.assertEqual(launcher.gpu_reservation(fake.url, None), self.HELD)
        self.assertEqual(fake.records, [("/api/status", None, None)])

    def test_the_api_key_is_sent(self):
        fake = self.status({"gpu_reservation": self.HELD})
        launcher.gpu_reservation(fake.url, "sesame")
        self.assertEqual(fake.records[0][2], "Bearer sesame")

    def test_no_reservation_gives_none(self):
        self.assertIsNone(launcher.gpu_reservation(self.status({"engine": {}, "gpu_reservation": None}).url, None))
        self.assertIsNone(launcher.gpu_reservation(self.status({"engine": {}}).url, None))

    def test_an_error_status_a_strange_answer_or_no_launcher_gives_none(self):
        self.assertIsNone(launcher.gpu_reservation(self.status({"gpu_reservation": self.HELD}, code=401).url, None))
        for payload in (None, [], {"gpu_reservation": "overgear"}, {"gpu_reservation": [self.HELD]}):
            with self.subTest(payload=payload):
                self.assertIsNone(launcher.gpu_reservation(self.status(payload).url, None))
        self.assertIsNone(launcher.gpu_reservation(refused_url(), None))


class EnginePidTest(unittest.TestCase):
    """`engine_pid`: the process id the launcher's `GET /api/status` gives its engine, else None."""

    def status(self, engine, code=200):
        fake = FakeLauncher(lambda path, n: (code, {"version": "x", "engine": engine, "gpu_reservation": None}))
        self.addCleanup(fake.close)
        return fake

    def test_an_engine_that_runs_gives_its_pid(self):
        for state in ("starting", "ready"):
            with self.subTest(state=state):
                fake = self.status({"state": state, "model_id": "chat-q8", "pid": 4242})
                self.assertEqual(launcher.engine_pid(fake.url, None), 4242)
                self.assertEqual(fake.records, [("/api/status", None, None)])

    def test_the_api_key_is_sent(self):
        fake = self.status({"state": "ready", "pid": 4242})
        launcher.engine_pid(fake.url, "sesame")
        self.assertEqual(fake.records[0][2], "Bearer sesame")

    def test_no_engine_a_pid_that_is_not_a_process_id_or_a_strange_answer_gives_none(self):
        for engine in ({"state": "stopped", "pid": None}, {"state": "ready", "pid": 0}, {"state": "ready", "pid": True},
                       {"state": "ready", "pid": "42"}, {"state": "ready"}, None, "ready"):
            with self.subTest(engine=engine):
                self.assertIsNone(launcher.engine_pid(self.status(engine).url, None))
        self.assertIsNone(launcher.engine_pid(self.status({"state": "ready", "pid": 4242}, code=401).url, None))

    def test_a_launcher_that_does_not_answer_gives_none(self):
        self.assertIsNone(launcher.engine_pid(refused_url(), None))


class LoadModelTest(unittest.TestCase):
    """`load_model`: one `/v1/chat/completions` request that names the model, as Claude Code's first request does, so that the launcher's own switch
    (stop what runs, wait for a reservation or a benchmark, start the model) loads it; the answer comes when the model has served the request."""

    def serve(self, answer):
        fake = FakeLauncher(answer)
        self.addCleanup(fake.close)
        for name, value in fast.LAUNCHER.items():
            patch = mock.patch.object(launcher, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        return fake

    @staticmethod
    def status(engine):
        return 200, {"version": "x", "engine": engine, "gpu_reservation": None}

    @staticmethod
    def served(path, n):
        return 200, {"id": "c1", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "."}}]}

    def stopped_then(self, reply):
        """A launcher whose engine is stopped (or serves `other-q8`) and that answers the request to load by `reply`."""
        return lambda path, n: reply(path, n) if path == "/v1/chat/completions" else self.status({"state": "stopped", "model_id": None})

    def test_load_model_asks_for_one_token_of_the_model_the_way_claude_code_does(self):
        fake = self.serve(self.stopped_then(self.served))
        self.assertIsNone(launcher.load_model(fake.url, "sesame", "brain-q8"))
        self.assertEqual(fake.records[0], ("/api/status", None, "Bearer sesame"))  # what is loaded now
        self.assertEqual(fake.records[1], ("/v1/chat/completions", {"model": "brain-q8", "messages": [{"role": "user", "content": "."}], "max_tokens": 1},
                                           "Bearer sesame"))
        self.assertEqual(fake.calls, ["/api/status", "/v1/chat/completions"])  # nothing is started or stopped by this client

    def test_no_api_key_sends_no_authorization(self):
        fake = self.serve(self.stopped_then(self.served))
        launcher.load_model(fake.url, None, "brain-q8")
        self.assertEqual([record[2] for record in fake.records], [None, None])

    def test_a_model_that_is_ready_is_not_asked_for_again(self):
        fake = self.serve(lambda path, n: self.status({"state": "ready", "model_id": "brain-q8"}))
        launcher.load_model(fake.url, None, "brain-q8")
        self.assertEqual(fake.calls, ["/api/status"])

    def test_another_model_that_is_ready_is_the_launchers_to_switch(self):
        """The launcher's `switch_model` stops the other model: this client only names the one it wants."""
        def answer(path, n):
            return self.served(path, n) if path == "/v1/chat/completions" else self.status({"state": "ready", "model_id": "other-q8"})

        fake = self.serve(answer)
        launcher.load_model(fake.url, None, "brain-q8")
        self.assertEqual(fake.calls, ["/api/status", "/v1/chat/completions"])

    def test_a_refusal_is_a_launcher_error_with_the_launchers_code_and_message(self):
        for status, code, message in ((503, "gpu_reserved", "the GPU is reserved by overgear: series s1"), (409, "bench_running", "a benchmark is running"),
                                      (400, "not_a_language_model", "x is an image or video model"), (500, "engine_failed", "out of memory")):
            with self.subTest(code=code):
                fake = self.serve(self.stopped_then(lambda path, n: (status, {"error": {"code": code, "message": message}})))
                with self.assertRaises(launcher.LauncherError) as caught:
                    launcher.load_model(fake.url, None, "brain-q8")
                self.assertEqual((caught.exception.status, caught.exception.code), (status, code))
                self.assertIn(message, str(caught.exception))

    def test_a_request_that_takes_longer_than_the_wait_is_a_timeout(self):
        sock = socket.socket()  # a launcher that takes the request and never answers (a load that hangs)
        self.addCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        url = "http://127.0.0.1:%d" % sock.getsockname()[1]
        with mock.patch.object(launcher, "ready_model", return_value=None):
            with self.assertRaises(launcher.LauncherError) as caught:
                launcher.load_model(url, None, "brain-q8", wait_s=0.3)
        self.assertEqual(caught.exception.code, "engine_timeout")
        self.assertIn("brain-q8", str(caught.exception))

    def test_a_launcher_that_does_not_answer_is_a_launcher_error(self):
        with self.assertRaisesRegex(launcher.LauncherError, "does not answer"):
            launcher.load_model(refused_url(), None, "brain-q8")

    def test_an_answer_that_is_cut_in_the_middle_is_a_launcher_that_does_not_answer(self):
        """One that is ended while it answers (a restart refuses the load that it cuts, and ends): the headers came, and the body did not."""
        def serve(server, line):
            for _ in range(3):  # what `ready_model` asks, then `load_model`
                with server.accept()[0] as connection:
                    connection.sendall(b"HTTP/1.1 %s\r\nContent-Length: 99\r\n\r\n" % line)
                    connection.shutdown(socket.SHUT_WR)
                    while connection.recv(1 << 16):  # a request that is left unread would reset the connection
                        pass

        for line in (b"200 OK", b"502 Bad Gateway"):
            with self.subTest(line=line), socket.create_server(("127.0.0.1", 0)) as server:
                threading.Thread(target=serve, args=(server, line), daemon=True).start()
                url = "http://127.0.0.1:%d" % server.getsockname()[1]
                self.assertIsNone(launcher.ready_model(url, None))
                with self.assertRaises(launcher.LauncherError) as caught:
                    launcher.load_model(url, None, "brain-q8", wait_s=10.0)
                self.assertEqual(caught.exception.code, "not_reachable")

    def test_the_wait_is_the_launchers_start_timeout_and_a_margin(self):
        self.assertEqual(launcher.load_wait_s({"engine_start_timeout_s": 1800.0}), 1800.0 + launcher.LOAD_MARGIN_S)
        self.assertEqual(launcher.load_wait_s({"engine_start_timeout_s": 600}), 600.0 + launcher.LOAD_MARGIN_S)
        for config in ({}, {"engine_start_timeout_s": None}, {"engine_start_timeout_s": "soon"}, {"engine_start_timeout_s": 0}, {"engine_start_timeout_s": True}):
            self.assertEqual(launcher.load_wait_s(config), launcher.LOAD_WAIT_S)

    def test_the_real_waits_cover_the_launchers_load(self):
        """The defaults (this test patches none): the request is answered after the load, which the launcher gives up on after 1800 s."""
        self.assertGreaterEqual(launcher.LOAD_WAIT_S, 1800.0 + launcher.LOAD_MARGIN_S)
        self.assertEqual((launcher.LOAD_WAIT_S, launcher.LOAD_MARGIN_S), (2100.0, 300.0))


class EngineApi:
    """The launcher's engine API as a client sees it (`FakeLauncher(api.answer, with_body=True)`): `POST /api/engine/start {model_id, options}` answers 202
    while an engine is `stopped`, and 409 `engine_busy` while one is starting, ready or stopping; the answers of `refusals`, (status, code) pairs, come
    first and are given one each. `GET /api/status` shows the engine: `starting` for `loading` reads, then `ready` with the model and a `pid` (or
    `failed` with `fail` as its error, or `stopped` when `fail` is the empty string). `POST /api/engine/stop` answers 202 and the engine is `stopping`
    for `stopping` reads, then `stopped`. `started` is the body of every accepted start."""

    def __init__(self, refusals=(), loading: int = 0, stopping: int = 0, fail: str | None = None, state: dict | None = None):
        self.refusals, self.loading, self.stopping, self.fail = list(refusals), loading, stopping, fail
        self.engine = state or {"state": "stopped", "model_id": None}
        self.reads = 0  # status reads since the engine began to start or stop
        self.started: list = []

    def answer(self, path: str, n: int, body) -> tuple:
        if path == "/api/engine/start":
            if self.refusals:
                status, code = self.refusals.pop(0)
                return status, {"error": {"code": code, "message": "no start now (%s)" % code}}
            if self.engine["state"] == "stopping":
                self.step()  # an engine that stops is gone after a while, whether or not anyone looks at the status
            if self.engine["state"] in ("starting", "ready", "stopping"):
                return 409, {"error": {"code": "engine_busy", "message": "%s is %s; stop it first" % (self.engine.get("engine"), self.engine["state"])}}
            self.started.append(body)
            self.engine, self.reads = {"state": "starting", "model_id": body["model_id"], "engine": "strata-q4", "pid": 4242, "options": body["options"]}, 0
            return 202, {"engine": "strata-q4", "state": "starting", "model_id": body["model_id"]}
        if path == "/api/engine/stop":
            if self.engine["state"] in ("starting", "ready") and body.get("model_id") in (None, self.engine["model_id"]):
                self.engine = {**self.engine, "state": "stopping"}
                self.reads = 0
            return 202, {"state": self.engine["state"]}
        if path == "/api/status":
            self.step()
            return 200, {"version": "x", "engine": dict(self.engine), "gpu_reservation": None}
        return 404, {"error": {"code": "not_found", "message": "no such endpoint"}}

    def step(self) -> None:
        """One read of the status: an engine that is starting or stopping gets one step nearer to ready, failed or stopped."""
        if self.engine["state"] == "starting":
            self.reads += 1
            if self.reads > self.loading:
                if self.fail is None:
                    self.engine = {**self.engine, "state": "ready"}
                else:
                    self.engine = {"state": "failed" if self.fail else "stopped", "model_id": self.engine["model_id"], "error": self.fail or None}
        elif self.engine["state"] == "stopping":
            self.reads += 1
            if self.reads > self.stopping:
                self.engine = {"state": "stopped", "model_id": None}


class StartModelBase(unittest.TestCase):
    def serve(self, api: EngineApi) -> FakeLauncher:
        fake = FakeLauncher(api.answer, with_body=True)
        self.addCleanup(fake.close)
        for name, value in fast.LAUNCHER.items():
            patch = mock.patch.object(launcher, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        return fake


class StartModelTest(StartModelBase):
    """`start_model`: `POST /api/engine/start` with the model and the options, asked again while the launcher is busy, then a wait until `GET /api/status`
    says the model is ready. The launcher's `/v1` switch is not used: the options of a start are the only way to choose a drafter."""

    def test_start_model_sends_the_options_and_waits_for_ready(self):
        api = EngineApi(loading=2)
        fake = self.serve(api)
        self.assertIsNone(launcher.start_model(fake.url, "sesame", "brain-q8", {"drafter": "dflash2"}))
        self.assertEqual(fake.records[0], ("/api/engine/start", {"model_id": "brain-q8", "options": {"drafter": "dflash2"}}, "Bearer sesame"))
        self.assertEqual(fake.calls, ["/api/engine/start", "/api/status", "/api/status", "/api/status"])  # starting, starting, ready
        self.assertEqual([record[2] for record in fake.records], ["Bearer sesame"] * 4)
        self.assertEqual((api.engine["state"], api.engine["model_id"], api.engine["options"]), ("ready", "brain-q8", {"drafter": "dflash2"}))
        self.assertEqual(launcher.ready_model(fake.url, None), "brain-q8")

    def test_the_start_is_the_callers_from_the_launchers_yes(self):
        """`on_accepted` is called once, when the launcher has accepted the start (the engine is then the caller's to stop) and before the wait for ready; not
        for a refusal or for the busy answers that come before it, and still for a load that then fails or runs out of time."""
        for kwargs, error, expected_calls in ((dict(), None, ["/api/engine/start"] * 3 + [None]),
                                              (dict(loading=1, fail="out of memory"), "launch_failed", ["/api/engine/start"] * 3 + [None]),
                                              (dict(loading=10 ** 6), "engine_timeout", ["/api/engine/start"] * 3 + [None])):
            with self.subTest(error=error):
                api = EngineApi(refusals=[(409, "engine_busy"), (409, "gpu_reserved")], **kwargs)
                fake = self.serve(api)
                at_acceptance = []
                try:
                    launcher.start_model(fake.url, None, "brain-q8", {"drafter": "dflash2"}, wait_s=0.5,
                                         on_accepted=lambda: at_acceptance.append(list(fake.calls)))
                except launcher.LauncherError as caught:
                    self.assertEqual(caught.code, error)
                self.assertEqual(at_acceptance, [["/api/engine/start"] * 3])  # three starts asked, the third accepted, and no status read yet
        fake = self.serve(EngineApi(refusals=[(400, "bad_options")]))
        called = []
        with self.assertRaises(launcher.LauncherError):
            launcher.start_model(fake.url, None, "brain-q8", {}, on_accepted=lambda: called.append(1))
        self.assertEqual(called, [])

    def test_no_api_key_sends_no_authorization_and_no_options_are_an_empty_object(self):
        fake = self.serve(EngineApi())
        launcher.start_model(fake.url, None, "brain-q8", {})
        self.assertEqual(fake.records[0], ("/api/engine/start", {"model_id": "brain-q8", "options": {}}, None))
        self.assertEqual([record[2] for record in fake.records], [None, None])

    def test_the_holder_of_a_reservation_names_it_in_every_ask(self):
        """The launcher takes a start from nobody else while the GPU is reserved. With no `rid` the body says nothing of one (the tests above)."""
        fake = self.serve(EngineApi(refusals=[(409, "engine_busy")]))
        launcher.start_model(fake.url, None, "brain-q8", {}, rid=launcher.Hold("r1"))
        self.assertEqual([record[1] for record in fake.records[:2]], [{"model_id": "brain-q8", "options": {}, "reservation": "r1"}] * 2)

    def test_start_model_retries_while_busy(self):
        """The launcher is busy for a moment in more than one way: an engine that is still stopping or starting (409 `engine_busy`), a benchmark or a
        calibration (`bench_running`), a reservation of the GPU (`gpu_reserved`, which `POST /api/engine/start` answers 409 and a `/v1` request 503)."""
        refusals = [(409, "engine_busy"), (409, "bench_running"), (409, "gpu_reserved"), (503, "gpu_reserved")]
        api = EngineApi(refusals=refusals)
        fake = self.serve(api)
        launcher.start_model(fake.url, None, "brain-q8", {"drafter": "dflash2"})
        self.assertEqual(fake.calls, ["/api/engine/start"] * 5 + ["/api/status"])
        self.assertEqual(api.started, [{"model_id": "brain-q8", "options": {"drafter": "dflash2"}}])  # one start, whatever the refusals were

    def test_an_engine_that_is_stopping_is_waited_for(self):
        """The real launcher's own `engine_busy`: the engine that was stopped a moment ago is `stopping` until its group is gone."""
        api = EngineApi(state={"state": "stopping", "model_id": "brain-q8", "engine": "strata-q4"}, stopping=3)
        fake = self.serve(api)
        launcher.start_model(fake.url, None, "brain-q8", {})
        self.assertEqual(fake.calls, ["/api/engine/start"] * 4 + ["/api/status"])  # three refusals while it stopped, the start, then ready
        self.assertEqual(api.engine["state"], "ready")

    def test_a_refusal_that_waiting_does_not_fix_is_raised_at_once(self):
        for status, code in ((400, "bad_options"), (400, "engine_not_runnable"), (400, "no_eligible_engine"), (404, "unknown_model"),
                             (404, "unknown_reservation"), (401, "unauthorized"), (500, "launch_failed")):
            with self.subTest(code=code):
                fake = self.serve(EngineApi(refusals=[(status, code)]))
                with self.assertRaises(launcher.LauncherError) as caught:
                    launcher.start_model(fake.url, None, "brain-q8", {"drafter": "dflash2"})
                self.assertEqual((caught.exception.status, caught.exception.code), (status, code))
                self.assertIn("no start now (%s)" % code, str(caught.exception))
                self.assertEqual(fake.calls, ["/api/engine/start"])

    def test_a_launcher_that_stays_busy_longer_than_the_wait_is_a_launcher_error_with_its_words(self):
        for status, code in ((409, "engine_busy"), (409, "bench_running"), (409, "gpu_reserved"), (503, "gpu_reserved")):
            with self.subTest(code=code, status=status):
                fake = self.serve(EngineApi(refusals=[(status, code)] * 1000))
                with self.assertRaises(launcher.LauncherError) as caught:
                    launcher.start_model(fake.url, None, "brain-q8", {}, wait_s=0.3)
                self.assertEqual((caught.exception.status, caught.exception.code), (status, code))
                self.assertGreater(len(fake.calls), 2)  # it asked again, every LOAD_POLL_S, until the wait was over
                self.assertLess(len(fake.calls), 30)

    def test_an_engine_that_is_not_ready_in_time_is_a_timeout(self):
        fake = self.serve(EngineApi(loading=10 ** 6))
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.start_model(fake.url, None, "brain-q8", {}, wait_s=0.3)
        self.assertEqual(caught.exception.code, "engine_timeout")
        self.assertIn("brain-q8", str(caught.exception))
        self.assertIn("starting", str(caught.exception))

    def test_the_wait_is_one_for_the_busy_answers_and_the_load_together(self):
        """`wait_s` is how long the whole call may take, not each part: a launcher that is busy for most of it leaves the load what is left."""
        api = EngineApi(refusals=[(409, "engine_busy")] * 10, loading=10 ** 6)
        fake = self.serve(api)
        began = time.monotonic()
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.start_model(fake.url, None, "brain-q8", {}, wait_s=0.8)
        self.assertEqual(caught.exception.code, "engine_timeout")
        self.assertLess(time.monotonic() - began, 1.1)  # 0.5 s of refusals and a load that had 0.8 s of its own would take 1.3 s

    def test_an_engine_that_fails_to_load_is_a_launcher_error_with_the_engines_words(self):
        fake = self.serve(EngineApi(loading=1, fail="out of memory\nsecond line"))
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.start_model(fake.url, None, "brain-q8", {})
        self.assertEqual(caught.exception.code, "launch_failed")
        self.assertIn("brain-q8 did not load: out of memory", str(caught.exception))
        self.assertNotIn("second line", str(caught.exception))

    def test_the_caller_that_needs_no_start_any_more_ends_the_asking(self):
        """`on_busy` is called after each busy refusal and before the next ask: when it says true, the call returns having started nothing, called
        `on_accepted` for nothing and waited for nothing; a refusal that waiting does not fix does not reach it."""
        api = EngineApi(refusals=[(409, "engine_busy")] * 1000)
        fake = self.serve(api)
        asked, accepted = [], []

        def another_model_is_up():
            asked.append(len(fake.calls))
            return len(asked) == 3

        self.assertIsNone(launcher.start_model(fake.url, None, "brain-q8", {}, on_accepted=lambda: accepted.append(1), on_busy=another_model_is_up))
        self.assertEqual((asked, accepted, api.started), ([1, 2, 3], [], []))
        self.assertEqual(fake.calls, ["/api/engine/start"] * 3)  # no wait for the status of a start that was never made
        fake = self.serve(EngineApi(refusals=[(400, "bad_options")]))
        with self.assertRaises(launcher.LauncherError):
            launcher.start_model(fake.url, None, "brain-q8", {}, on_busy=lambda: self.fail("a refusal for the caller is not busy"))

    def test_an_engine_that_stops_while_it_loads_is_a_launcher_error(self):
        fake = self.serve(EngineApi(loading=1, fail=""))
        with self.assertRaisesRegex(launcher.LauncherError, "brain-q8 did not load: the engine is stopped"):
            launcher.start_model(fake.url, None, "brain-q8", {})

    def test_a_start_that_ends_stuck_is_no_failure_of_the_model(self):
        """The engine hangs on a card that does not answer, which `launch_failed` would lay on the model. A start that finds the card so is refused with the same code, and is not asked for again."""
        begun, refused = EngineApi(), EngineApi(refusals=[(503, "card_stuck")])
        stuck = {"state": "stuck", "model_id": "brain-q8", "error": CARD_STUCK}
        for api, calls in ((begun, ["/api/engine/start", "/api/status"]), (refused, ["/api/engine/start"])):
            fake = self.serve(api)
            with self.subTest(calls=calls), self.assertRaises(launcher.LauncherError) as caught:
                launcher.start_model(fake.url, None, "brain-q8", {}, on_accepted=lambda: setattr(begun, "engine", stuck))
            self.assertEqual((caught.exception.status, caught.exception.code, fake.calls), (503, "card_stuck", calls))

    def test_another_model_in_the_engine_is_a_launcher_error_not_a_wait(self):
        """Someone else started a model between the launcher's answer and the look: waiting would not make it the brain."""
        api = EngineApi()
        original = api.answer

        def answer(path, n, body):
            reply = original(path, n, body)
            if path == "/api/status":
                api.engine = {"state": "ready", "model_id": "other-q8", "engine": "strata-q4", "pid": 1}
                return 200, {"version": "x", "engine": dict(api.engine), "gpu_reservation": None}
            return reply

        fake = FakeLauncher(answer, with_body=True)
        self.addCleanup(fake.close)
        with mock.patch.object(launcher, "LOAD_POLL_S", 0.05):
            with self.assertRaisesRegex(launcher.LauncherError, "the launcher serves other-q8, not brain-q8") as caught:
                launcher.start_model(fake.url, None, "brain-q8", {}, wait_s=5.0)
        self.assertEqual(caught.exception.code, "engine_changed")

    def test_a_launcher_that_does_not_answer_is_a_launcher_error(self):
        with self.assertRaisesRegex(launcher.LauncherError, "does not answer") as caught:
            launcher.start_model(refused_url(), None, "brain-q8", {})
        self.assertEqual(caught.exception.code, "not_reachable")

    def test_the_real_poll_and_the_default_wait(self):
        """The defaults (this test patches none): the launcher is asked again every few seconds, and a load is waited for as long as `load_model`'s."""
        self.assertEqual(launcher.LOAD_POLL_S, 5.0)
        self.assertEqual(launcher.LOAD_WAIT_S, 2100.0)


class StopEngineTest(StartModelBase):
    """`stop_engine`: `POST /api/engine/stop`, then a wait until `GET /api/status` says no engine is starting, ready or stopping."""

    def test_stop_engine_stops_the_engine_and_waits_until_it_is_down(self):
        api = EngineApi(state={"state": "ready", "model_id": "brain-q8", "engine": "strata-q4", "pid": 7}, stopping=2)
        fake = self.serve(api)
        self.assertIsNone(launcher.stop_engine(fake.url, "sesame"))
        self.assertEqual(fake.records[0], ("/api/engine/stop", {}, "Bearer sesame"))
        self.assertEqual(fake.calls, ["/api/engine/stop", "/api/status", "/api/status", "/api/status"])  # stopping, stopping, stopped
        self.assertEqual(api.engine["state"], "stopped")

    def test_an_engine_that_is_down_is_not_waited_for(self):
        fake = self.serve(EngineApi())
        launcher.stop_engine(fake.url, None)
        self.assertEqual(fake.calls, ["/api/engine/stop", "/api/status"])
        self.assertEqual([record[2] for record in fake.records], [None, None])

    def test_an_engine_that_failed_is_down_too(self):
        fake = self.serve(EngineApi(state={"state": "failed", "model_id": "brain-q8", "error": "boom"}))
        launcher.stop_engine(fake.url, None)
        self.assertEqual(fake.calls, ["/api/engine/stop", "/api/status"])

    def test_a_stuck_engine_is_not_down(self):
        """It holds the card until the PC is restarted: a caller that took it for down would start the next model beside it."""
        fake = self.serve(EngineApi(state={"state": "stuck", "model_id": "brain-q8", "error": CARD_STUCK}))
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.stop_engine(fake.url, None)
        self.assertEqual((caught.exception.status, caught.exception.code, fake.calls), (503, "card_stuck", ["/api/engine/stop", "/api/status"]))
        self.assertIn(CARD_STUCK, str(caught.exception))

    def test_an_engine_that_does_not_stop_in_time_is_a_timeout(self):
        fake = self.serve(EngineApi(state={"state": "ready", "model_id": "brain-q8", "engine": "strata-q4"}, stopping=10 ** 6))
        with mock.patch.object(launcher, "STOP_WAIT_S", 0.3):
            with self.assertRaises(launcher.LauncherError) as caught:
                launcher.stop_engine(fake.url, None)
        self.assertEqual(caught.exception.code, "engine_timeout")
        self.assertIn("stopping", str(caught.exception))

    def test_a_refusal_is_a_launcher_error(self):
        fake = FakeLauncher(lambda path, n: (401, {"error": {"code": "unauthorized", "message": "wrong key"}}))
        self.addCleanup(fake.close)
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.stop_engine(fake.url, "wrong")
        self.assertEqual((caught.exception.status, caught.exception.code), (401, "unauthorized"))
        self.assertEqual(fake.calls, ["/api/engine/stop"])

    def test_a_launcher_that_does_not_answer_is_a_launcher_error(self):
        with self.assertRaisesRegex(launcher.LauncherError, "does not answer") as caught:
            launcher.stop_engine(refused_url(), None)
        self.assertEqual(caught.exception.code, "not_reachable")

    def test_put_out_stops_that_model_alone(self):
        for engine, stopped in (({"state": "ready", "model_id": "brain-q8"}, True), ({"state": "starting", "model_id": "brain-q8"}, True), ({"state": "ready", "model_id": "other-q8"}, False),
                                ({"state": "stopped", "model_id": None}, False)):
            with self.subTest(engine=engine):
                fake, said = self.serve(EngineApi(state=engine)), []
                launcher.put_out(fake.url, "sesame", "brain-q8", said.append)
                self.assertEqual(("/api/engine/stop" in fake.calls, said), (stopped, []))

    def test_what_somebody_asks_of_it_is_answered_first_unless_there_is_no_time(self):
        """The user may be talking to the model that overgear loaded: the launcher lets his answer end when the stop names the model."""
        for at_once, body in ((False, {"model_id": "brain-q8"}), (True, {})):
            with self.subTest(at_once=at_once):
                api = EngineApi(state={"state": "ready", "model_id": "brain-q8"}, stopping=2)
                fake = self.serve(api)
                self.assertTrue(launcher.put_out(fake.url, None, "brain-q8", self.fail, at_once=at_once))
                self.assertEqual((next(record for record in fake.records if record[0] == "/api/engine/stop")[1], api.engine["state"]), (body, "stopped"))
        for error, body in ((None, {"model_id": "one"}), (KeyError(), {"model_id": "one"}), (SystemExit(143), {}), (KeyboardInterrupt(), {})):  # who sent the last two does not wait
            with self.subTest(error=error):
                api = EngineApi()
                fake = self.serve(api)
                with contextlib.suppress(KeyError, SystemExit, KeyboardInterrupt), launcher.guest(fake.url, None, {"one"}, self.fail):
                    api.engine = {"state": "ready", "model_id": "one"}
                    if error:
                        raise error
                self.assertEqual(next(record for record in fake.records if record[0] == "/api/engine/stop")[1], body)

    def test_a_model_that_takes_its_place_meanwhile_stays_and_a_stuck_card_is_said(self):
        for after, stopped, says in (({"state": "ready", "model_id": "other-q8"}, True, []), ({"state": "stuck", "model_id": "brain-q8"}, True, ["brain-q8 could not be stopped (launcher answered 503 card_stuck: %s): "
                                                                                                                                          "it stays on the card until someone stops it" % CARD_STUCK])):
            with self.subTest(after=after):
                api, said = EngineApi(state={"state": "ready", "model_id": "brain-q8"}), []
                answer = api.answer

                def taken(path, n, body, api=api, answer=answer, after=after):
                    if path == "/api/engine/stop":
                        api.engine = after
                        return 202, {"state": after["state"]}
                    return answer(path, n, body)

                api.answer = taken
                fake = self.serve(api)
                launcher.put_out(fake.url, None, "brain-q8", said.append)
                self.assertEqual((said, fake.calls.count("/api/engine/stop"), api.engine), (says, 1, after))

    def test_a_stop_that_fails_is_said_and_raises_nothing(self):
        said = []
        with mock.patch.object(launcher, "running_model", return_value="brain-q8"), mock.patch.object(launcher, "_let_go", side_effect=launcher.LauncherError(500, "stop_failed", "its group did not end")):
            launcher.put_out("http://127.0.0.1:1", None, "brain-q8", said.append)
        self.assertEqual(said, ["brain-q8 could not be stopped (launcher answered 500 stop_failed: its group did not end): it stays on the card until someone stops it"])

    def test_a_guest_is_put_out_at_the_end_unless_it_was_up_before(self):
        """Whoever takes the GPU lock next may start an engine of its own."""
        down, one, two = {"state": "stopped", "model_id": None}, {"state": "ready", "model_id": "one"}, {"state": "ready", "model_id": "two"}
        for before, after, stopped in ((down, one, True), (two, one, True), (one, one, False), (down, two, False), (down, down, False)):
            for error in (None, KeyError("the body")):
                with self.subTest(before=before, after=after, error=error):
                    api = EngineApi(state=before)
                    fake = self.serve(api)
                    with contextlib.suppress(KeyError), launcher.guest(fake.url, None, ("one", "three"), self.fail):
                        api.engine = after
                        if error:
                            raise error
                    self.assertEqual("/api/engine/stop" in fake.calls, stopped)

    def test_the_real_wait_covers_the_launchers_stop(self):
        """The launcher gives an engine `engine_stop_grace_s` (15 s) to end, and a reservation's stop took about 45 s in the field."""
        self.assertGreaterEqual(launcher.STOP_WAIT_S, 90.0)


class WaitWhileStoppingTest(StartModelBase):
    """`wait_while_stopping`: looks at `GET /api/status` until the engine is not `stopping`, and asks nothing to stop: a stop that is under way (`scripts/firemine stop`
    answers at once) is waited for, an engine that runs or does not run is left as it is."""

    def test_a_stop_that_is_under_way_is_waited_for(self):
        api = EngineApi(state={"state": "stopping", "model_id": "brain-q8", "engine": "strata-q4", "pid": 7}, stopping=2)
        fake = self.serve(api)
        said = []
        self.assertIsNone(launcher.wait_while_stopping(fake.url, "sesame", said.append))
        self.assertEqual(fake.calls, ["/api/status", "/api/status", "/api/status"])  # stopping, stopping, stopped
        self.assertEqual({record[2] for record in fake.records}, {"Bearer sesame"})
        self.assertEqual(api.engine["state"], "stopped")
        self.assertEqual(said, ["the launcher's engine is stopping: waiting for it to be down"])

    def test_an_engine_that_is_not_stopping_is_left_as_it_is(self):
        for engine in ({"state": "ready", "model_id": "brain-q8"}, {"state": "starting", "model_id": "brain-q8"}, {"state": "stopped", "model_id": None},
                       {"state": "failed", "model_id": "brain-q8", "error": "boom"}):
            with self.subTest(state=engine["state"]):
                fake = self.serve(EngineApi(state=engine))
                said = []
                launcher.wait_while_stopping(fake.url, None, said.append)
                self.assertEqual((fake.calls, said), (["/api/status"], []))

    def test_a_launcher_that_does_not_answer_or_has_no_status_is_the_next_requests_to_report(self):
        launcher.wait_while_stopping(refused_url(), None)
        fake = FakeLauncher(lambda path, n: (404, {"error": {"code": "no_route", "message": path}}))
        self.addCleanup(fake.close)
        launcher.wait_while_stopping(fake.url, None)
        self.assertEqual(fake.calls, ["/api/status"])

    def test_an_engine_that_stays_stopping_is_a_timeout(self):
        fake = self.serve(EngineApi(state={"state": "stopping", "model_id": "brain-q8", "engine": "strata-q4"}, stopping=10 ** 6))
        with mock.patch.object(launcher, "STOP_WAIT_S", 0.3):
            with self.assertRaises(launcher.LauncherError) as caught:
                launcher.wait_while_stopping(fake.url, None)
        self.assertEqual(caught.exception.code, "engine_timeout")
        self.assertIn("still stopping", str(caught.exception))


class RunningModelTest(unittest.TestCase):
    """`running_model`: the id of the model whose engine is starting or ready, which `ready_model` leaves out while it starts."""

    def status(self, engine):
        fake = FakeLauncher(lambda path, n: (200, {"version": "x", "engine": engine, "gpu_reservation": None}))
        self.addCleanup(fake.close)
        return fake

    def test_a_starting_or_ready_engine_gives_its_model(self):
        for state in ("starting", "ready"):
            with self.subTest(state=state):
                fake = self.status({"state": state, "model_id": "brain-q8"})
                self.assertEqual(launcher.running_model(fake.url, "sesame"), "brain-q8")
                self.assertEqual(fake.records, [("/api/status", None, "Bearer sesame")])

    def test_an_engine_that_is_not_running_gives_none(self):
        for engine in ({"state": "stopped", "model_id": None}, {"state": "stopping", "model_id": "brain-q8"}, {"state": "failed", "model_id": "brain-q8"},
                       {"state": "ready", "model_id": ""}, {"state": "ready"}, None, "ready"):
            with self.subTest(engine=engine):
                self.assertIsNone(launcher.running_model(self.status(engine).url, None))

    def test_a_launcher_that_does_not_answer_gives_none(self):
        self.assertIsNone(launcher.running_model(refused_url(), None))


class ReservationClientTest(unittest.TestCase):
    def serve(self, answer=None):
        fake = FakeLauncher(answer)
        self.addCleanup(fake.close)
        return fake

    def test_the_renewer_leaves_sigterm_to_the_main_thread(self):
        """The renewer lives for the whole hold: a SIGTERM sent to the process must not be given to it, because it would not interrupt the main thread's
        blocking call (`jobs.sigterm_unwinds`)."""
        fake = self.serve()
        with launcher.reservation(fake.url, "overgear", "t"):
            renewers = [thread for thread in threading.enumerate() if thread.name == "gpu-reservation-renew"]
            self.assertEqual(len(renewers), 1)
            self.assertTrue(blocks_sigterm(renewers[0]))
        self.assertFalse(blocks_sigterm(threading.main_thread()))  # the main thread is the one that takes it

    def test_unreachable_launcher_yields_none_and_notes(self):
        notes = []
        with launcher.reservation(refused_url(), "overgear", "t", note=notes.append) as rid:
            self.assertIsNone(rid)
        self.assertEqual(notes, ["launcher not reachable: GPU lock only"])

    def test_no_launcher_address_yields_none_and_notes(self):
        notes = []
        with launcher.reservation(None, "overgear", "t", note=notes.append) as rid:
            self.assertIsNone(rid)
        self.assertEqual(notes, ["launcher not reachable: GPU lock only"])

    def test_404_route_yields_none(self):  # a launcher older than the reservation API
        fake = self.serve(lambda path, n: (404, {"error": {"code": "not_found", "message": "no such endpoint"}}))
        notes = []
        with launcher.reservation(fake.url, "overgear", "t", note=notes.append) as rid:
            self.assertIsNone(rid)
        self.assertEqual(notes, ["launcher has no /api/gpu/reserve: GPU lock only"])
        self.assertEqual(fake.calls, ["/api/gpu/reserve"])  # nothing to release

    def test_no_note_function_is_silent(self):
        with launcher.reservation(refused_url(), "overgear", "t") as rid:
            self.assertIsNone(rid)

    def test_reserve_sends_who_why_and_ttl_and_release_sends_the_id(self):
        fake = self.serve()
        with launcher.reservation(fake.url, "overgear", "series s1", ttl_s=90) as rid:
            self.assertEqual(rid, "r1")
        self.assertEqual(fake.records[0], ("/api/gpu/reserve", {"by": "overgear", "reason": "series s1", "ttl_s": 90, "pid": os.getpid()}, None))
        self.assertEqual(fake.records[-1], ("/api/gpu/release", {"id": "r1"}, None))

    def test_the_job_log_says_when_the_gpu_is_reserved_and_when_it_is_released(self):
        fake = self.serve()
        notes = []
        with launcher.reservation(fake.url, "overgear", "t", note=notes.append):
            notes.append("body")
        self.assertEqual(notes, ["GPU reserved at the launcher: its engine is stopped", "body", "GPU released at the launcher"])

    def test_the_release_is_said_after_an_error_too(self):
        fake = self.serve()
        notes = []
        with self.assertRaises(RuntimeError):
            with launcher.reservation(fake.url, "overgear", "t", note=notes.append):
                raise RuntimeError("boom")
        self.assertEqual(notes, ["GPU reserved at the launcher: its engine is stopped", "GPU released at the launcher"])

    def test_a_note_that_fails_when_the_gpu_is_reserved_still_releases_it(self):
        fake = self.serve()
        notes = []

        def note(text):
            notes.append(text)
            if text == launcher.RESERVED:
                raise OSError("job log is gone")

        with self.assertRaises(OSError):
            with launcher.reservation(fake.url, "overgear", "t", note=note):
                self.fail("the body ran")
        self.assertEqual(fake.calls, ["/api/gpu/reserve", "/api/gpu/release"])  # no renewal thread was started, the GPU was given back
        self.assertEqual(fake.records[-1], ("/api/gpu/release", {"id": "r1"}, None))
        self.assertEqual(notes, ["GPU reserved at the launcher: its engine is stopped", "GPU released at the launcher"])

    def test_a_release_the_launcher_refused_is_not_said_released(self):
        fake = self.serve(lambda path, n: (404, {"error": {"code": "unknown_reservation", "message": "gone"}})
                          if path == "/api/gpu/release" else (200, {"id": "r1", "expires": 0.0}))
        notes = []
        with launcher.reservation(fake.url, "overgear", "t", ttl_s=90, note=notes.append):
            pass
        self.assertEqual(notes, ["GPU reserved at the launcher: its engine is stopped",
                                 "GPU reservation not released (answered 404): it ends by itself within 90 s"])

    def test_no_reservation_says_neither_reserved_nor_released(self):
        notes = []
        with launcher.reservation(refused_url(), "overgear", "t", note=notes.append):
            pass
        with launcher.reservation(None, "overgear", "t", note=notes.append):
            pass
        self.assertEqual(notes, ["launcher not reachable: GPU lock only"] * 2)

    def test_the_api_key_goes_as_a_bearer_token(self):
        fake = self.serve()
        with launcher.reservation(fake.url, "overgear", "t", api_key="secret"):
            pass
        self.assertEqual({record[2] for record in fake.records}, {"Bearer secret"})

    def test_release_on_exception(self):
        fake = self.serve()
        with self.assertRaises(RuntimeError):
            with launcher.reservation(fake.url, "overgear", "t"):
                raise RuntimeError("boom")
        self.assertEqual(fake.calls[-1], "/api/gpu/release")

    def test_a_daemon_thread_renews_every_third_of_the_ttl(self):
        fake = self.serve()
        with launcher.reservation(fake.url, "overgear", "t", ttl_s=1) as rid:
            time.sleep(1.2)
        renewals = [record for record in fake.records if record[0] == "/api/gpu/renew"]
        self.assertGreaterEqual(len(renewals), 2)
        self.assertEqual({json.dumps(record[1]) for record in renewals}, {json.dumps({"id": rid})})
        count = len(fake.calls)
        time.sleep(0.6)
        self.assertEqual(len(fake.calls), count)  # no renewal after the release

    GONE = {"error": {"code": "unknown_reservation", "message": "gone"}}

    def test_a_reservation_the_launcher_no_longer_holds_is_lost_and_the_body_can_see_it(self):
        """A renewal that the launcher answers 404 means it dropped the reservation (or restarted without it) while the holder lives: the launcher then loads the
        next model that a request names, beside the work. The body is told at the next renewal, not at the end, and the arm that ran is not trusted."""
        fake = self.serve(lambda path, n: {"/api/gpu/renew": (404, self.GONE)}.get(path, (200, {"id": "r1", "expires": 0.0})))
        notes = []
        with launcher.reservation(fake.url, "overgear", "t", ttl_s=1, note=notes.append) as rid:
            self.assertEqual(rid, "r1")
            self.assertIsNone(launcher.lost(rid))  # until the launcher says otherwise
            self.assertTrue(rid.lost.wait(5))
            self.assertIn("holds no GPU reservation for this command any more", launcher.lost(rid))
            with self.assertRaises(launcher.LauncherError) as raised:
                launcher.check_held(rid)
            self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
        self.assertEqual([note for note in notes if "LOST" in note], ["GPU reservation LOST: " + launcher.lost(rid)])
        self.assertEqual(fake.calls.count("/api/gpu/renew"), 1)  # nothing left to renew
        self.assertNotIn("/api/gpu/release", fake.calls)  # nor to release
        self.assertNotIn("not released", " ".join(notes))

    def test_a_reservation_that_stands_is_not_lost_and_a_missing_one_is_never_lost(self):
        fake = self.serve()
        with launcher.reservation(fake.url, "overgear", "t") as rid:
            self.assertIsNone(launcher.lost(rid))
            launcher.check_held(rid)
        for held in (None, "a-plain-id"):  # no launcher, or an id that did not come from `reservation`
            self.assertIsNone(launcher.lost(held))
            launcher.check_held(held)

    def test_the_id_of_a_hold_is_a_plain_string_for_the_requests_that_carry_it(self):
        fake = self.serve()
        with launcher.reservation(fake.url, "overgear", "t") as rid:
            self.assertIsInstance(rid, str)
            self.assertEqual(json.dumps({"reservation": rid}), '{"reservation": "r1"}')

    def test_a_renewal_that_fails_is_said_when_it_begins_and_when_it_works_again_and_is_tried_again_soon(self):
        """The launcher that stalls answers a renewal late or not at all: the next try must not wait a third of the ttl, which would let the ttl run out."""
        fake = self.serve(lambda path, n: (503, {"error": {"code": "busy", "message": "stalled"}}) if path == "/api/gpu/renew" and n <= 3
                          else (200, {"id": "r1", "expires": 0.0}))
        notes = []
        with mock.patch.object(launcher, "RENEW_RETRY_S", 0.05):
            with launcher.reservation(fake.url, "overgear", "t", ttl_s=1, note=notes.append) as rid:
                deadline = time.monotonic() + 5
                while not any("renewed again" in note for note in notes) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertIsNone(launcher.lost(rid))
        renewals = fake.calls.count("/api/gpu/renew")
        self.assertGreaterEqual(renewals, 4)  # three failures, three tries 0.05 s apart (not 0.33 s), then it works
        said = [note for note in notes if note.startswith("GPU reservation")]
        self.assertRegex(said[0], r"^GPU reservation not renewed: launcher answered 503 busy: stalled \(asking again every 0\.05 s\)$")
        self.assertRegex(said[1], r"^GPU reservation renewed again after \d+ s$")
        self.assertEqual(len(said), 2, said)  # said when it began and when it ended, not for every try

    def test_a_reserve_the_launcher_does_not_answer_in_time_is_an_error_not_a_launcher_that_is_not_there(self):
        """A launcher that is there and slow may be stopping its engine, or have granted the reservation already: going on without one lets the next
        model load beside the work. Only a launcher that refuses the connection is "not reachable"."""
        fake = self.serve(lambda path, n: (time.sleep(1.0), (200, {"id": "r1", "expires": 0.0}))[1])
        notes = []
        with mock.patch.object(launcher, "RESERVE_TIMEOUT_S", 0.2):
            with self.assertRaises(launcher.LauncherError) as raised:
                with launcher.reservation(fake.url, "overgear", "t", note=notes.append):
                    self.fail("the body ran without a reservation")
        self.assertEqual((raised.exception.status, raised.exception.code), (200, "engine_timeout"))
        self.assertEqual(notes, [])  # not "launcher not reachable: GPU lock only"

    def test_a_busy_launcher_is_waited_for(self):
        fake = self.serve(lambda path, n: (409, {"error": {"code": "bench_running", "message": "a benchmark is running"}})
                          if path == "/api/gpu/reserve" and n < 3 else (200, {"id": "r2", "expires": 0.0}))
        notes = []
        with launcher.reservation(fake.url, "overgear", "t", note=notes.append, poll_s=0.05) as rid:
            self.assertEqual(rid, "r2")
        self.assertEqual(fake.counts["/api/gpu/reserve"], 3)
        self.assertEqual(notes, ["launcher busy (bench_running): waiting to reserve the GPU",
                                 "GPU reserved at the launcher: its engine is stopped", "GPU released at the launcher"])

    def test_a_launcher_that_answered_and_then_refuses_the_connection_is_restarting_and_is_asked_again(self):
        """The service is restarted while a clip runs and overgear waits for the card: the launcher answers 409, is down for some seconds, and the new one
        runs the clip again by itself. Before, the first refused connection meant "no launcher", and the work went on beside the clip."""
        fake = self.serve(lambda path, n: (409, {"error": {"code": "media_running", "message": "a clip is being made"}}) if path == "/api/gpu/reserve" and n < 3
                          else (200, {"id": "r2", "expires": 0.0}))
        asked, post = [], launcher._post

        def restarting(base_url, path, *args):  # the second and the third ask find nobody at the port
            asked.append(path)
            if asked.count("/api/gpu/reserve") in (2, 3):
                raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
            return post(base_url, path, *args)

        notes = []
        with mock.patch.object(launcher, "_post", restarting), launcher.reservation(fake.url, "overgear", "t", note=notes.append, poll_s=0.05) as rid:
            self.assertEqual(rid, "r2")
        self.assertNotIn(launcher.NOT_REACHABLE, notes)
        self.assertEqual(len([note for note in notes if "it is restarting" in note]), 1, notes)

    def test_a_restart_that_cuts_the_first_request_is_waited_for_too(self):
        """The launcher is stopped while it holds overgear's first request: the connection is dropped with no answer, then refused. Before, only a launcher that had answered
        counted as one that was there: "launcher not reachable: GPU lock only", and the work went on beside the clip that the new launcher takes up."""
        fake = self.serve(lambda path, n: (None, None) if path == "/api/gpu/reserve" and n == 1 else (200, {"id": "r2", "expires": 0.0}))
        asked, post = [], launcher._post

        def restarting(base_url, path, *args):  # the second and the third ask find nobody at the port
            asked.append(path)
            if asked.count("/api/gpu/reserve") in (2, 3):
                raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
            return post(base_url, path, *args)

        notes = []
        with mock.patch.object(launcher, "_post", restarting), launcher.reservation(fake.url, "overgear", "t", note=notes.append, poll_s=0.05) as rid:
            self.assertEqual(rid, "r2")
        self.assertNotIn(launcher.NOT_REACHABLE, notes)
        self.assertEqual(len([note for note in notes if "it is restarting" in note]), 1, notes)

    def test_only_a_connection_that_was_taken_and_dropped_says_that_a_launcher_was_there(self):
        def exchanged(error):  # as `_exchange` raises what is not an answer
            wrapped = OSError("not an HTTP answer: %s" % error)
            wrapped.__cause__ = error
            return wrapped

        for error, there in ((ConnectionResetError(104, "reset"), True), (urllib.error.URLError(ConnectionResetError(104, "reset")), True),
                             (urllib.error.URLError(BrokenPipeError(32, "broken pipe")), True), (exchanged(http.client.RemoteDisconnected("closed")), True),
                             (exchanged(http.client.IncompleteRead(b"{")), True), (urllib.error.URLError(ConnectionRefusedError(111, "refused")), False),
                             (urllib.error.URLError(socket.gaierror(-2, "Name or service not known")), False), (exchanged(http.client.BadStatusLine("SSH-2.0")), False)):
            with self.subTest(error=repr(error)):
                self.assertEqual(launcher._cut(error), there)

    def test_a_launcher_that_answered_and_does_not_come_back_is_given_up(self):
        answers = iter([(409, {"error": {"code": "media_running", "message": "a clip is being made"}})])

        def gone(base_url, path, *args):
            try:
                return next(answers)
            except StopIteration:
                raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")) from None

        notes = []
        with mock.patch.object(launcher, "_post", gone), mock.patch.object(launcher, "RESTART_WAIT_S", 0.3):
            with launcher.reservation("http://127.0.0.1:9", "overgear", "t", note=notes.append, poll_s=0.05) as rid:
                self.assertIsNone(rid)
        self.assertEqual(notes[-1], launcher.NOT_REACHABLE)

    def test_on_busy_is_called_once_with_the_code_of_the_first_busy_answer(self):
        fake = self.serve(lambda path, n: (409, {"error": {"code": "gpu_reserved", "message": "reserved by someone"}})
                          if path == "/api/gpu/reserve" and n < 4 else (200, {"id": "r2", "expires": 0.0}))
        busy = []
        with launcher.reservation(fake.url, "overgear", "t", poll_s=0.05, on_busy=busy.append) as rid:
            self.assertEqual(rid, "r2")
        self.assertEqual(fake.counts["/api/gpu/reserve"], 4)
        self.assertEqual(busy, ["gpu_reserved"])

    def test_on_busy_is_not_called_when_the_launcher_is_free_or_not_there(self):
        fake = self.serve()
        busy = []
        with launcher.reservation(fake.url, "overgear", "t", on_busy=busy.append):
            pass
        with launcher.reservation(refused_url(), "overgear", "t", on_busy=busy.append):
            pass
        self.assertEqual(busy, [])

    def test_the_waits_default_to_the_module_constants_as_they_are_when_called(self):
        fake = self.serve(lambda path, n: (409, {"error": {"code": "media_running", "message": "a clip is being made"}}))
        with mock.patch.object(launcher, "BUSY_WAIT_S", 0.2), mock.patch.object(launcher, "BUSY_POLL_S", 0.05):
            with self.assertRaises(launcher.LauncherError):
                with launcher.reservation(fake.url, "overgear", "t"):
                    self.fail("the body must not run")
        self.assertGreaterEqual(fake.counts["/api/gpu/reserve"], 3)  # asked again every 0.05 s for 0.2 s, not once per 5 s

    def test_a_launcher_that_stays_busy_is_an_error(self):
        fake = self.serve(lambda path, n: (409, {"error": {"code": "media_running", "message": "a clip is being made"}}))
        with self.assertRaises(launcher.LauncherError) as caught:
            with launcher.reservation(fake.url, "overgear", "t", wait_s=0.2, poll_s=0.05):
                self.fail("the body must not run")
        self.assertEqual((caught.exception.status, caught.exception.code), (409, "media_running"))

    def test_any_other_refusal_is_an_error(self):
        fake = self.serve(lambda path, n: (401, {"error": {"code": "unauthorized", "message": "missing or invalid API key"}}))
        with self.assertRaises(launcher.LauncherError) as caught:
            with launcher.reservation(fake.url, "overgear", "t"):
                self.fail("the body must not run")
        self.assertEqual((caught.exception.status, caught.exception.code), (401, "unauthorized"))


class CalibrateTest(unittest.TestCase):
    """`calibrate`: `POST /api/calibrate` with the start to measure, then `GET /api/calibrate/job` until the job is no longer running; the finished job."""

    START = {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": None}

    @classmethod
    def job(cls, state="running", engines=(), choice=None, error=None, id="c1") -> dict:
        return {"id": id, "model_id": "chat-q8", "state": state, "start": cls.START, "then_start": False, "started_at": 1.0, "finished_at": None if state == "running" else 2.0,
                "engines": list(engines), "choice": choice, "error": error}

    def serve(self, *jobs, post=None):
        """A launcher that answers the POST with `post` (default 202 and the first job) and each GET of the job with the next of `jobs` (the last again and again)."""
        def answer(path, n, body):
            if path == "/api/calibrate":
                return post or (202, {"job": jobs[0]})
            return 200, {"job": jobs[min(n, len(jobs) - 1)]}

        fake = FakeLauncher(answer, with_body=True)
        self.addCleanup(fake.close)
        return fake

    def test_a_finished_job_is_returned_after_the_launcher_was_asked_to_measure_the_start(self):
        done = self.job("done", [{"engine": "llama-vulkan", "state": "measured", "decode_tok_s": 101.5, "error": None}], choice="llama-vulkan")
        fake = self.serve(self.job(), self.job(), done)
        found = launcher.calibrate(fake.url, "sesame", "chat-q8", self.START, poll_s=0.01)
        self.assertEqual(found, done)
        self.assertEqual(fake.records[0], ("/api/calibrate", {"model_id": "chat-q8", "start": self.START}, "Bearer sesame"))
        self.assertEqual([path for path, _, _ in fake.records[1:]], ["/api/calibrate/job"] * 2)
        self.assertEqual({key for _, _, key in fake.records}, {"Bearer sesame"})

    def test_the_reservation_that_the_caller_holds_is_sent_with_the_start(self):
        fake = self.serve(self.job("done"))
        launcher.calibrate(fake.url, None, "chat-q8", self.START, rid="r1")
        self.assertEqual(fake.records, [("/api/calibrate", {"model_id": "chat-q8", "start": self.START, "reservation": "r1"}, None)])

    def test_a_job_that_is_already_finished_is_not_polled(self):
        fake = self.serve(self.job("done"))
        launcher.calibrate(fake.url, None, "chat-q8", self.START, poll_s=0.01)
        self.assertEqual(fake.calls, ["/api/calibrate"])

    def test_the_steps_are_said_as_they_change(self):
        step = {"engine": "llama-vulkan", "state": "loading", "decode_tok_s": None, "error": None}
        measured = {**step, "state": "measured", "decode_tok_s": 101.5}
        failed = {"engine": "llama-hip", "state": "failed", "decode_tok_s": None, "error": "no build"}
        fake = self.serve(self.job(engines=[step]), self.job(engines=[step]), self.job(engines=[measured, failed]), self.job("done", [measured, failed], "llama-vulkan"))
        notes = []
        launcher.calibrate(fake.url, None, "chat-q8", self.START, poll_s=0.01, note=notes.append)
        self.assertEqual(notes, ["calibration: llama-vulkan loading", "calibration: llama-vulkan measured, 101.5 tok/s", "calibration: llama-hip failed: no build"])

    def test_a_job_that_failed_is_an_error_with_the_launchers_words(self):
        fake = self.serve(self.job("failed", error="stopped before every engine was measured"))
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.calibrate(fake.url, None, "chat-q8", self.START, poll_s=0.01)
        self.assertEqual(caught.exception.code, "calibration_failed")
        self.assertIn("stopped before every engine was measured", str(caught.exception))

    def test_a_job_that_failed_is_in_the_error_with_its_steps_and_no_other_error_has_one(self):
        """The steps of a failed job say how far the measurement came: `adopt` keeps the job in the dossier, so the error carries it."""
        steps = [{"engine": "llama-vulkan", "state": "failed", "decode_tok_s": None, "error": "the engine was stopped before it was measured"}]
        failed = self.job("failed", engines=steps, error="the engine was stopped before it was measured")
        fake = self.serve(failed)
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.calibrate(fake.url, None, "chat-q8", self.START, poll_s=0.01)
        self.assertEqual((caught.exception.code, caught.exception.job), ("calibration_failed", failed))
        for status, code in ((409, "engine_busy"), (404, "unknown_model")):
            with self.subTest(code=code):
                refused = self.serve(self.job(), post=(status, {"error": {"code": code, "message": "no"}}))
                with self.assertRaises(launcher.LauncherError) as caught:
                    launcher.calibrate(refused.url, None, "chat-q8", self.START, poll_s=0.01)
                self.assertIsNone(caught.exception.job)
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.calibrate(refused_url(), None, "chat-q8", self.START, poll_s=0.01)
        self.assertIsNone(caught.exception.job)

    def test_a_refusal_is_an_error_with_its_status_and_code(self):
        for status, code in ((409, "engine_busy"), (409, "gpu_reserved"), (409, "calibration_running"), (400, "invalid_start"), (404, "unknown_model"), (401, "unauthorized")):
            with self.subTest(code=code):
                fake = self.serve(self.job(), post=(status, {"error": {"code": code, "message": "no"}}))
                with self.assertRaises(launcher.LauncherError) as caught:
                    launcher.calibrate(fake.url, None, "chat-q8", self.START, poll_s=0.01)
                self.assertEqual((caught.exception.status, caught.exception.code), (status, code))
                self.assertEqual(fake.calls, ["/api/calibrate"])

    def test_a_launcher_that_does_not_answer_is_not_reachable(self):
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.calibrate(refused_url(), None, "chat-q8", self.START, poll_s=0.01)
        self.assertEqual((caught.exception.status, caught.exception.code), (0, "not_reachable"))

    def test_an_answer_that_is_no_job_is_an_error(self):
        for payload in (None, {}, {"job": None}, {"job": {"state": "running"}}):
            with self.subTest(payload=payload):
                fake = self.serve(self.job(), post=(202, payload))
                with self.assertRaises(launcher.LauncherError) as caught:
                    launcher.calibrate(fake.url, None, "chat-q8", self.START, poll_s=0.01)
                self.assertEqual(caught.exception.code, "bad_answer")

    def test_another_job_in_the_launcher_is_an_error(self):
        """The launcher keeps one calibration job: a newer one (another command's) replaces ours, and what it says is not our calibration."""
        fake = self.serve(self.job(), self.job("done", id="c2"))
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.calibrate(fake.url, None, "chat-q8", self.START, poll_s=0.01)
        self.assertEqual(caught.exception.code, "calibration_lost")

    def test_a_job_that_runs_for_longer_than_the_wait_is_an_error(self):
        fake = self.serve(self.job())
        with self.assertRaises(launcher.LauncherError) as caught:
            launcher.calibrate(fake.url, None, "chat-q8", self.START, wait_s=0.2, poll_s=0.05)
        self.assertEqual(caught.exception.code, "engine_timeout")
        self.assertGreaterEqual(fake.counts["/api/calibrate/job"], 2)

    def test_the_waits_default_to_the_module_constants_as_they_are_when_called(self):
        fake = self.serve(self.job())
        with mock.patch.object(launcher, "CALIBRATE_WAIT_S", 0.2), mock.patch.object(launcher, "CALIBRATE_POLL_S", 0.05):
            with self.assertRaises(launcher.LauncherError):
                launcher.calibrate(fake.url, None, "chat-q8", self.START)
        self.assertGreaterEqual(fake.counts["/api/calibrate/job"], 2)


if __name__ == "__main__":
    unittest.main()
