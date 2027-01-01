import base64
import contextlib
import copy
import http.client
import io
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from unittest import mock

from firemine import benchdb, classify, cli, config, engines, httpd, limits, media, opencode, registry, supervisor, system
from firemine.engines.comfyui import ComfyuiAdapter
from firemine.engines.llama import LlamaAdapter

from . import fixtures, helpers, ports
from .test_media import qwen_image_set

limits_sentence = limits.sentence  # `ServerTest` puts a stand-in in its place


class ServerTest(unittest.TestCase):
    """A launcher on a free port with fake engines and fake hardware."""

    api_key = None
    allowed_hosts = ()
    fake_args = ("--fake-chunks", "5", "--fake-chunk-delay-s", "0.2")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"),
                           "port": 0, "api_key": self.api_key, "allowed_hosts": list(self.allowed_hosts)},
                          env={}, file_path=os.path.join(self.dir, "none.json"))
        self.gui = os.path.join(self.dir, "gui")
        os.makedirs(self.gui)
        for name, text in (("index.html", "<!doctype html><title>Control Center</title>"),
                           ("app.js", "console.log(1)"), (".hidden", "secret")):
            with open(os.path.join(self.gui, name), "w") as stream:
                stream.write(text)
        with open(os.path.join(self.dir, "outside.txt"), "w") as stream:
            stream.write("outside")
        os.symlink(os.path.join(self.dir, "outside.txt"), os.path.join(self.gui, "link.txt"))
        self.supervisor = supervisor.Supervisor(cfg["state_dir"], helpers.patient(20), 2, 0.1)
        adapters = {"llama-vulkan": helpers.llama_adapter(self.dir, *self.fake_args),
                    "strata": helpers.strata_adapter(self.dir, *self.fake_args)}
        self.hardware = fixtures.fake_hardware()
        self.app = httpd.App(cfg, registry.Registry(cfg["data_dir"]), benchdb.BenchDB(cfg["data_dir"]),
                             self.supervisor, adapters, lambda: self.hardware, gui_dir=self.gui)
        self.log_stream = self.app.log_stream = io.StringIO()  # the launcher's log: what `firemine serve` writes to stderr
        # a test never reads the campaigns of the machine it runs on, and never stops its jobs: a press starts this file, which a test that presses writes
        self.app.overgear.root, self.app.overgear.program = os.path.join(self.dir, "campaigns"), os.path.join(self.dir, "overgear")
        # nor does it read which clock limits this machine has: a test of the alarms says it
        reading = mock.patch.object(httpd.limits, "sentence", return_value=None)
        self.limits = reading.start()
        self.addCleanup(reading.stop)
        self.server = httpd.make_server(self.app, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def log_lines(self):
        """The lines the launcher has written to its log so far, without their date and time."""
        lines = self.log_stream.getvalue().splitlines()
        for line in lines:
            self.assertRegex(line, r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d firemine: ")
        return [line.split(" firemine: ", 1)[1] for line in lines]

    def tearDown(self):
        self.app.remote.stop()
        self.supervisor.stop(wait=True)
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None, connection=None):
        conn = connection or http.client.HTTPConnection("127.0.0.1", self.port, timeout=helpers.patient(20))
        data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
        sent = {"Host": "127.0.0.1:%d" % self.port, **(headers or {})}
        if data is not None:
            sent.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=sent)
        response = conn.getresponse()
        raw = response.read()
        if connection is None:
            conn.close()
        try:
            payload = json.loads(raw) if raw else None
        except ValueError:
            payload = raw
        return response.status, payload, response

    def error_code(self, payload):
        return payload["error"]["code"]

    def register_dense(self):
        status, payload, _ = self.request("POST", "/api/models", {"path": fixtures.dense_gguf(self.dir)})
        self.assertEqual(status, 201, payload)
        return payload["model"]

    def start_engine(self, model_id, engine=None):
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model_id, "engine": engine})
        self.assertEqual(status, 202, payload)
        self.assertTrue(self.supervisor.wait_for(("ready", "failed"), helpers.patient(20)))
        self.assertEqual(self.supervisor.status()["state"], "ready", self.supervisor.status())


class StaticAndSecurityTest(ServerTest):
    allowed_hosts = ("box.lan",)

    def test_health_and_index(self):
        self.assertEqual(self.request("GET", "/health")[:2], (200, {"ok": True}))
        status, body, response = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Control Center", body)
        self.assertEqual(response.getheader("X-Content-Type-Options"), "nosniff")
        self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy"))
        status, _, response = self.request("GET", "/gui/app.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", response.getheader("Content-Type"))

    def test_another_apps_service_worker_is_removed(self):
        for path in ("/sw.js", "/service-worker.js"):
            status, payload, response = self.request("GET", path)
            self.assertEqual((status, response.getheader("Content-Type")), (200, "application/javascript; charset=utf-8"))
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            self.assertIn(b"registration.unregister()", payload)

    def test_static_path_traversal(self):
        for path in ("/gui/../outside.txt", "/gui/%2e%2e/outside.txt", "/gui/.hidden", "/gui/link.txt",
                     "/gui//etc/passwd", "/gui/%2fetc%2fpasswd", "/gui/sub/../../outside.txt", "/gui/",
                     "/gui/..%5coutside.txt", "/etc/passwd", "/outside.txt"):
            status, payload, _ = self.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertEqual(self.error_code(payload), "not_found")

    def test_host_header(self):
        status, payload, _ = self.request("GET", "/api/status", headers={"Host": "evil.example:%d" % self.port})
        self.assertEqual((status, self.error_code(payload)), (403, "forbidden_host"))
        for host in ("localhost:%d" % self.port, "[::1]:%d" % self.port, "box.lan:%d" % self.port):
            self.assertEqual(self.request("GET", "/api/status", headers={"Host": host})[0], 200, host)

    def test_origin_on_state_changing_requests(self):
        status, payload, _ = self.request("POST", "/api/classify", {"path": "/nonexistent"},
                                          {"Origin": "http://evil.example"})
        self.assertEqual((status, self.error_code(payload)), (403, "forbidden_origin"))
        own = "http://127.0.0.1:%d" % self.port
        status, payload, _ = self.request("POST", "/api/classify", {"path": "/nonexistent"}, {"Origin": own})
        self.assertEqual((status, self.error_code(payload)), (400, "path_not_found"))
        self.assertEqual(self.request("GET", "/api/status", headers={"Origin": "http://evil.example"})[0], 200)
        status, payload, _ = self.request("DELETE", "/api/models/x", headers={"Origin": "null"})
        self.assertEqual(status, 403)

    def test_routing_errors(self):
        self.assertEqual(self.error_code(self.request("GET", "/api/nothing")[1]), "not_found")
        status, payload, _ = self.request("PUT", "/api/models", {"path": "x"})
        self.assertEqual((status, self.error_code(payload)), (405, "method_not_allowed"))
        status, payload, _ = self.request("POST", "/api/classify", b"{not json")
        self.assertEqual((status, self.error_code(payload)), (400, "bad_json"))
        status, payload, _ = self.request("POST", "/api/classify", {"nopath": 1})
        self.assertEqual((status, self.error_code(payload)), (400, "bad_request"))


class ConnectionReuseTest(ServerTest):
    """A connection is used again only after a request that was read to its end: what is left of a body would be read as the next request on it."""

    def exchange(self, *requests):
        """([status of each answer], the answers, whether the launcher ended the connection) for `requests`, each (head without its Host line, body), sent at once."""
        host = "Host: 127.0.0.1:%d\r\n\r\n" % self.port
        answers, closed = helpers.raw_exchange(self.port, "".join(head + host + body for head, body in requests).encode())
        return [int(answer.split(b" ", 2)[1]) for answer in answers], answers, closed

    def test_an_answer_given_with_the_body_unread_ends_the_connection(self):
        """A client that streams its body (chunked) is refused 411, and its next request on the same connection was read from the middle of that body: `400 Bad request syntax ('10')`."""
        self.start_engine(self.register_dense()["id"])
        for what, head, left, status in (
                ("a chunked body", "POST /v1/messages HTTP/1.1\r\nTransfer-Encoding: chunked\r\n", '10\r\n{"model": "none"}\r\n0\r\n\r\n', 411),
                ("a body over the limit", "POST /api/classify HTTP/1.1\r\nContent-Length: 2000000\r\n", "{}", 413),
                ("a length that is no number", "POST /api/classify HTTP/1.1\r\nContent-Length: five\r\n", "12345", 400),
                ("two lengths", "POST /api/classify HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 5\r\n", "12345", 400),
                ("another site's request", "POST /api/classify HTTP/1.1\r\nOrigin: http://evil.example\r\nContent-Length: 5\r\n", "12345", 403),
                ("a GET with a body", "GET /health HTTP/1.1\r\nContent-Length: 5\r\n", "12345", 200),
                ("a DELETE with a body", "DELETE /api/models/none HTTP/1.1\r\nContent-Length: 5\r\n", "12345", 404),
                ("a forwarded GET with a body", "GET /v1/models HTTP/1.1\r\nContent-Length: 5\r\n", "12345", 200)):
            with self.subTest(what):
                statuses, answers, closed = self.exchange((head, left), ("GET /health HTTP/1.1\r\n", ""))
                self.assertEqual((statuses, closed), ([status], True), answers)
                self.assertIn(b"\r\nConnection: close\r\n", answers[0])  # and the client is told

    def test_a_connection_whose_bodies_were_read_is_kept(self):
        body = json.dumps({"path": "/nonexistent"})
        refused = ("POST /api/classify HTTP/1.1\r\nContent-Length: %d\r\n" % len(body), body)
        statuses, answers, closed = self.exchange(refused, refused, ("GET /health HTTP/1.1\r\nContent-Length: 0\r\n", ""),
                                                  ("GET /health HTTP/1.1\r\nConnection: close\r\n", ""))
        self.assertEqual((statuses, closed), ([400, 400, 200, 200], True), answers)
        for answer in answers[:3]:
            self.assertNotIn(b"Connection: close", answer)


class ApiKeyTest(ServerTest):
    api_key = "s3cret"

    def test_key_required_for_api_and_proxy(self):
        self.assertEqual(self.request("GET", "/api/status")[0], 401)
        self.assertEqual(self.request("GET", "/v1/models")[0], 401)
        self.assertEqual(self.request("GET", "/api/status", headers={"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(self.request("GET", "/api/status", headers={"Authorization": "Bearer s3cret"})[0], 200)
        self.assertEqual(self.request("GET", "/api/status", headers={"x-api-key": "s3cret"})[0], 200)
        self.assertEqual(self.request("GET", "/health")[0], 200)
        self.assertEqual(self.request("GET", "/")[0], 200)

    def test_key_is_not_forwarded_to_the_engine(self):
        model = self.register_dense_with_key()
        self.start_engine_with_key(model["id"])
        status, payload, _ = self.request("GET", "/v1/echo", headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(status, 200)
        self.assertNotIn("Authorization", payload["headers"])

    def register_dense_with_key(self):
        path = fixtures.dense_gguf(self.dir)
        status, payload, _ = self.request("POST", "/api/models", {"path": path}, {"x-api-key": "s3cret"})
        self.assertEqual(status, 201)
        return payload["model"]

    def start_engine_with_key(self, model_id):
        status, _, _ = self.request("POST", "/api/engine/start", {"model_id": model_id}, {"x-api-key": "s3cret"})
        self.assertEqual(status, 202)
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))


class ModelApiTest(ServerTest):
    def test_register_list_classify_remove(self):
        model = self.register_dense()
        self.assertEqual(model["arch"], "llama")
        self.assertEqual(model["decision"]["choice"], "llama-vulkan")
        self.assertGreater(model["total_bytes"], 10e9)
        status, payload, _ = self.request("POST", "/api/models", {"path": model["path"]})
        self.assertEqual((status, self.error_code(payload)), (409, "already_registered"))
        models = self.request("GET", "/api/models")[1]["models"]
        self.assertEqual([m["id"] for m in models], [model["id"]])
        status, payload, _ = self.request("POST", "/api/classify", {"path": model["path"]})
        self.assertEqual(status, 200)
        self.assertEqual(payload["descriptor"]["id"], model["id"])
        self.assertEqual(payload["decision"]["basis"], "only-eligible")
        matrix_view = self.request("GET", "/api/matrix")[1]
        self.assertEqual(len(matrix_view["rows"]), 1)
        self.assertEqual(matrix_view["hardware"]["gpus"][0]["gfx"], "gfx1201")
        self.assertTrue(matrix_view["constants"])
        self.assertEqual(self.request("DELETE", "/api/models/" + model["id"])[0], 204)
        self.assertEqual(self.request("DELETE", "/api/models/" + model["id"])[0], 404)

    def test_a_decision_reads_the_figures_of_its_model(self):
        model = self.register_dense()
        self.assertEqual(model["decision"]["engines"]["llama-vulkan"]["engine_vram"]["from"], "formula")
        figures = {"kv_bytes": 2.0, "ubatch": 512, "draft_ubatch": None, "drafter": None, "context_bytes_per_token": 1000.0, "beside_weights_bytes": 1 << 30,
                   "holds": {"context": 131072, "vram_bytes": 0}, "of": model["id"], "build": "sha", "at": "2026-12-22T09:00:00+01:00"}
        self.app.registry.set_measured(model["id"], "llama-vulkan", figures)
        listed = self.request("GET", "/api/models")[1]["models"][0]
        held = listed["decision"]["engines"]["llama-vulkan"]["engine_vram"]
        self.assertEqual((held["from"], held["context_bytes_per_token"]), ("measured", 1000.0))
        self.assertEqual(listed["options"], model["options"])  # they are no start option
        descriptor = self.app.registry.get(model["id"])["descriptor"]
        asked = lambda **more: self.app.decide(descriptor, self.hardware, **more)["engines"]["llama-vulkan"]["engine_vram"]  # noqa: E731
        self.assertEqual(asked()["from"], "measured")
        self.assertEqual(asked(measured={})["from"], "formula")  # figures that are given are taken as they are, none too
        self.assertEqual(asked(measured={"llama-vulkan": {**figures, "context_bytes_per_token": 2000.0}})["context_bytes_per_token"], 2000.0)
        # a file that is not registered has none
        self.assertEqual(self.app.decide({**descriptor, "id": "another"}, self.hardware)["engines"]["llama-vulkan"]["engine_vram"]["from"], "formula")

    def test_a_decision_reads_the_measured_steps_of_its_model(self):
        model, figures = self.register_dense(), {"steps": [[1024, 4096]], "context": 131072, "kv_bytes": 2.0, "ubatch": 512, "experts_on_host": True}
        self.app.registry.set_steps(model["id"], "llama-vulkan", figures)
        descriptor = self.app.registry.get(model["id"])["descriptor"]
        for asked, found in ((descriptor, {"llama-vulkan": [figures]}), ({**descriptor, "id": "another"}, {})):
            with mock.patch.object(httpd.matrix, "evaluate") as evaluate:
                self.app.decide(asked, self.hardware)
            self.assertEqual(evaluate.call_args.args[4]["llama_steps"], found)

    def test_adopted_steps_are_those_measured_of_the_start_that_is_made(self):
        """The buffers that a start reserves follow from its context, its micro-batch and its K/V type: the steps that were adopted with another one would need larger ones."""
        model, adopted = self.register_dense()["id"], "1024:65536,2048:16384"
        registry, kv_bytes = self.app.registry, self.app.adapters["llama-vulkan"].kv_bytes_for(self.app.registry.get(model)["descriptor"])
        measured = lambda steps, **more: registry.set_steps(model, "llama-vulkan", {"steps": steps, "context": 65536, "kv_bytes": kv_bytes, "ubatch": 512, "experts_on_host": False, "build": "sha", **more})  # noqa: E731
        start = lambda **asked: self.app.start_plan(registry.get(model), None, asked, self.hardware)["config"]["short_ubatch"]  # noqa: E731
        registry.set_start(model, {"engine": "llama-vulkan", "options": {"max_context": 65536, "short_ubatch": adopted}})
        self.assertEqual(start(), "")  # nobody measured a start like it
        measured([[1024, 65536], [2048, 16384]])
        self.assertEqual(start(), adopted)
        self.assertEqual(start(max_context=131072), adopted)  # it reserves no less
        self.assertEqual((start(max_context=32768), start(ubatch=256)), ("", ""))
        measured([[1024, 8192]], context=32768)
        self.assertEqual((start(max_context=32768), start()), ("1024:8192", adopted))
        measured([[1024, 49152]], build="the engine built again")
        self.assertEqual(start(), "1024:49152")
        measured([])
        self.assertEqual(start(), "")
        self.assertEqual(start(short_ubatch="1024:4096"), "1024:4096")  # what a request asks for is the request's
        registry.set_start(model, {"engine": "llama-vulkan", "options": {"max_context": 65536}})
        measured([[1024, 65536]])
        self.assertNotIn("short_ubatch", self.app.start_plan(registry.get(model), None, {}, self.hardware)["config"])  # measured, and adopted by nobody

    def test_files_that_are_not_models_are_refused(self):
        other = os.path.join(self.dir, "model.safetensors")
        with open(other, "wb") as stream:
            stream.write(b"\0" * 64)
        status, payload, _ = self.request("POST", "/api/models", {"path": other})
        self.assertEqual((status, self.error_code(payload)), (400, "unknown_format"))
        cv = fixtures.write_gguf(os.path.join(self.dir, "cv.gguf"), {"general.architecture": "controlvector"}, [])
        status, payload, _ = self.request("POST", "/api/models", {"path": cv})
        self.assertEqual((status, self.error_code(payload)), (400, "auxiliary_gguf"))
        drafter = fixtures.dflash2_gguf(self.dir)  # a DFlash2 drafter is no model either
        status, payload, _ = self.request("POST", "/api/models", {"path": drafter})
        self.assertEqual((status, self.error_code(payload)), (400, "auxiliary_gguf"))

    def test_too_little_vram_still_registers(self):
        self.hardware = fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096)
        model = self.register_dense()
        row = model["decision"]["engines"]["llama-vulkan"]
        self.assertTrue(row["supported"])
        self.assertFalse(row["eligible"])
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"]})
        self.assertEqual((status, self.error_code(payload)), (400, "no_eligible_engine"))

    def test_broken_registry_answers_500(self):
        os.makedirs(self.app.config["data_dir"], exist_ok=True)
        with open(os.path.join(self.app.config["data_dir"], "registry.json"), "w") as stream:
            stream.write("{broken")
        with contextlib.redirect_stderr(io.StringIO()):
            status, payload, _ = self.request("GET", "/api/models")
        self.assertEqual((status, self.error_code(payload)), (500, "internal_error"))
        self.assertIn("registry.json", payload["error"]["message"])
        self.assertEqual(self.request("GET", "/api/status")[0], 200)  # still serving

    def test_hardware_and_status(self):
        # the machine's readings, the GPU the engines run on, and no engine holding RAM
        self.assertEqual(self.request("GET", "/api/hardware")[1], {**self.hardware, "gpu": 0, "engine_ram_mib": None, "engine_vram_elsewhere_mib": None})
        status = self.request("GET", "/api/status")[1]
        self.assertEqual(status["engine"]["state"], "stopped")
        self.assertEqual(status["builds"], {"llama-vulkan": True, "strata": True})
        self.assertIn("version", status)
        self.assertEqual(status["origin"], httpd.project_address(config.REPO_ROOT))
        self.assertTrue(status["origin"])

    def test_the_address_of_the_original_project_is_the_one_of_the_notice(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(httpd.project_address(root))
            for text, address in (("Required Notice: This is firemine, with overgear. The original project is at https://example.org/firemine\n", "https://example.org/firemine"), ("Another notice.\n", None)):
                with open(os.path.join(root, "NOTICE"), "w", encoding="utf-8") as stream:
                    stream.write("firemine and overgear\n\n" + text)
                self.assertEqual(httpd.project_address(root), address)


class LlamaPairsTest(ServerTest):
    """A launcher whose six llama.cpp engines are the three pairs of the default configuration, each on its own build directory whose
    bin/ holds the fake engine (the second pair unpatched and deferring to the first, the third unpatched)."""

    def setUp(self):
        super().setUp()
        pair = {"llama-vulkan": {}, "llama-hip": {}, "llama-next-vulkan": {"patched": False, "defer_to": ("llama-vulkan", "llama-hip")},
                "llama-next-hip": {"patched": False, "defer_to": ("llama-vulkan", "llama-hip")},
                "llama-fm-vulkan": {"patched": False}, "llama-fm-hip": {"patched": False}}
        self.app.adapters = {name: self.build(name, **kwargs) for name, kwargs in pair.items()}

    def build(self, name, architectures=None, **kwargs):
        """An adapter of a llama.cpp build whose bin/ holds the fake engine, with `architectures` (a list) written beside it when given."""
        bin_dir = os.path.join(self.dir, "builds", name, "bin")
        os.makedirs(bin_dir)
        adapter = LlamaAdapter(name, fixtures.engine_wrapper(bin_dir, "llama-server", "llama"), port_base=ports.port_base(name), **kwargs)
        self.write_list(name, architectures)
        return adapter

    def write_list(self, name, architectures):
        path = os.path.join(self.dir, "builds", name, "architectures.txt")
        if architectures is None:
            if os.path.exists(path):
                os.remove(path)
            return
        with open(path, "w") as stream:
            stream.write("".join(arch + "\n" for arch in architectures))

    def decide(self, arch):
        path = fixtures.write_gguf(os.path.join(self.dir, "%s.gguf" % arch), {"general.architecture": arch, "%s.block_count" % arch: 2},
                                   [("token_embd.weight", (64, 1000), "Q8_0")])
        return self.app.decide(classify.classify(path), self.hardware)


class LlamaBuildsDecisionTest(LlamaPairsTest):
    """The decision asks each llama.cpp build what it reads, at every call: the architecture gate follows the files the build scripts
    write (architectures.txt beside bin/), and the second pair defers to the first (docs/multi-engine.md, "llama-next")."""

    def test_the_decision_follows_the_lists_the_builds_have(self):
        # the pinned build before it was rebuilt has no list (Review Focus 3): its engines run what they ran, and the second pair defers
        self.write_list("llama-next-vulkan", ["llama", "nemochonk"])
        self.write_list("llama-next-hip", ["llama", "nemochonk"])
        decision = self.decide("nemochonk")
        self.assertEqual(decision["choice"], "llama-vulkan")
        for name in ("llama-vulkan", "llama-hip"):
            self.assertEqual([w["code"] for w in decision["engines"][name]["warnings"]], ["architecture_unchecked"])
        for name in ("llama-next-vulkan", "llama-next-hip"):
            self.assertEqual(decision["engines"][name]["gates"][0]["params"], {"arch": "nemochonk", "read_by": ["llama-vulkan", "llama-hip"]})
            self.assertFalse(decision["engines"][name]["eligible"])
        # the build script writes the list beside it: the old pair does not read nemochonk, the new pair does, and the next call sees it
        self.write_list("llama-vulkan", ["llama", "qwen35"])
        self.write_list("llama-hip", ["llama", "qwen35"])
        decision = self.decide("nemochonk")
        self.assertEqual((decision["choice"], decision["calibration"]["pending"]), ("llama-next-vulkan", ["llama-next-vulkan", "llama-next-hip"]))
        for name in ("llama-vulkan", "llama-hip"):
            self.assertFalse(decision["engines"][name]["eligible"])
            self.assertIn("llama-next-vulkan and llama-next-hip read it", decision["engines"][name]["gates"][0]["message"])
        # a model both read stays with the engines that have the patches
        decision = self.decide("qwen35")
        self.assertEqual(decision["choice"], "llama-vulkan")
        self.assertEqual([n for n, row in decision["engines"].items() if row["eligible"]], ["llama-vulkan", "llama-hip"])

    def test_a_written_model_goes_to_its_family_with_or_without_lists(self):
        """An engine with no list is assumed to read what it read, which is never a name that overgear gave (docs/multi-engine.md, "llama-fm")."""
        for listed in (False, True):
            with self.subTest(listed=listed):
                for name, architectures in (("llama-vulkan", ["llama"]), ("llama-hip", ["llama"]), ("llama-next-vulkan", ["llama", "nemochonk"]), ("llama-next-hip", ["llama", "nemochonk"]),
                                            ("llama-fm-vulkan", ["fm-composed"]), ("llama-fm-hip", ["fm-composed"])):
                    self.write_list(name, architectures if listed else None)
                decision = self.decide("fm-composed")
                self.assertEqual(decision["choice"], "llama-fm-vulkan")
                self.assertEqual([name for name, row in decision["engines"].items() if row["eligible"]], ["llama-fm-vulkan", "llama-fm-hip"])
                self.assertEqual([name for name, row in self.decide("llama")["engines"].items() if row["eligible"]], ["llama-vulkan", "llama-hip"])


class LlamaNextServiceTest(LlamaPairsTest):
    """What the launcher shows and asks of the second pair: its builds in /api/status, and Claude Code's effort in the vocabulary of the
    chat template of the model that answers (a template raises an exception for a word that it does not know)."""

    PAIRS = ("llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip", "llama-fm-vulkan", "llama-fm-hip")

    def test_the_status_lists_the_builds_of_every_pair(self):
        self.assertEqual(self.request("GET", "/api/status")[1]["builds"], {name: True for name in self.PAIRS})
        os.remove(self.app.adapters["llama-next-hip"].server_bin)
        self.assertEqual(self.request("GET", "/api/status")[1]["builds"]["llama-next-hip"], False)

    def test_the_default_configuration_puts_every_pair_in_the_status(self):
        # the adapters the launcher makes of its own configuration, built or not on this machine
        self.app.adapters = engines.from_config(self.app.config)
        builds = self.request("GET", "/api/status")[1]["builds"]
        self.assertLessEqual(set(self.PAIRS), set(builds))
        self.assertTrue(all(isinstance(builds[name], bool) for name in self.PAIRS))

    def register(self, path):
        status, payload, _ = self.request("POST", "/api/models", {"path": path})
        self.assertEqual(status, 201, payload)
        return payload["model"]["id"]

    def effort(self, model, asked):
        """(output_config.effort, chat_template_kwargs) that the engine got for a /v1/messages request that names `model` and `asked` as its effort."""
        status, payload, _ = self.request("POST", "/v1/messages", {"model": model, "max_tokens": 8, "output_config": {"effort": asked},
                                                                   "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, payload)
        return payload["body"]["output_config"]["effort"], payload["body"].get("chat_template_kwargs")

    def test_the_effort_is_in_the_vocabulary_of_the_model_that_answers(self):
        for name in ("llama-vulkan", "llama-hip"):
            self.write_list(name, ["llama", "qwen35"])
        for name in ("llama-next-vulkan", "llama-next-hip"):
            self.write_list(name, ["llama", "qwen35", "nemochonk"])
        nano = self.register(fixtures.nemochonk_gguf(self.dir, **{"tokenizer.chat_template": fixtures.chat_template("nemochonk")}))
        muse = self.register(fixtures.dense_gguf(self.dir, **{"tokenizer.chat_template": fixtures.chat_template("muse-glimmer")}))
        # a request that names the model loads it first; the second pair answers for Mistral 5 Nano, and Claude Code's own model ids,
        # which are no registered model, go to whatever runs
        self.assertEqual(self.effort(nano, "medium"), ("high", {"reasoning_effort": "high"}))
        self.assertEqual(self.supervisor.status()["engine"], "llama-next-vulkan")
        self.assertEqual(self.effort("claude-sonnet-4-5", "xhigh"), ("max", {"reasoning_effort": "max"}))
        self.assertEqual(self.effort("claude-sonnet-4-5", "low"), ("low", {"reasoning_effort": "low"}))
        # a model that both pairs read stays on the pinned pair, and the words are its own template's
        self.assertEqual(self.effort(muse, "high"), ("high", {"reasoning_effort": "high"}))
        self.assertEqual(self.supervisor.status()["engine"], "llama-vulkan")
        self.assertEqual(self.effort("claude-sonnet-4-5", "medium"), ("medium", {"reasoning_effort": "medium"}))
        self.assertEqual(self.effort("claude-sonnet-4-5", "max"), ("xhigh", {"reasoning_effort": "xhigh"}))
        # no effort asked: nothing is sent, whatever answers
        status, payload, _ = self.request("POST", "/v1/messages", {"model": muse, "messages": []})
        self.assertNotIn("chat_template_kwargs", payload["body"])
        # a template that lists no word: the request goes on as Claude Code wrote it
        silent = self.register(fixtures.small_gguf(self.dir, **{"tokenizer.chat_template": "{{ messages }}"}))
        self.assertEqual(self.effort(silent, "max"), ("max", None))

    def test_the_served_model_is_looked_up_for_a_request_that_names_an_effort_only(self):
        dense = self.register(fixtures.dense_gguf(self.dir, **{"tokenizer.chat_template": fixtures.chat_template("nemochonk")}))
        asked = []
        real = self.app.served_efforts
        with mock.patch.object(self.app, "served_efforts", side_effect=lambda: asked.append(1) or real()):
            messages = [{"role": "user", "content": "hi"}]
            for path, request in (("/v1/chat/completions", {"model": dense, "messages": messages, "output_config": {"effort": "low"}}),
                                  ("/v1/chat/completions", {"model": dense, "messages": messages}),
                                  ("/v1/messages", {"model": dense, "messages": messages}),
                                  ("/v1/messages", {"model": dense, "messages": messages, "output_config": {}})):
                self.assertEqual(self.request("POST", path, request)[0], 200, path)
            self.assertEqual(asked, [], "no effort asked for: the registry is not read again")
            self.assertEqual(self.effort(dense, "medium"), ("high", {"reasoning_effort": "high"}))
            self.assertEqual(asked, [1])


class EngineKeysTest(ServerTest):
    """The launcher's proxy keeps the engine's own settings out of a request (`proxy.without_engine_keys`): the fake engine answers with the body it
    got, for a llama.cpp engine and for a Strata one alike."""

    def test_a_top_level_strata_key_never_reaches_the_engine(self):
        """The proxy does not look at which engine answers (`proxy.without_engine_keys` is the same for llama.cpp and Strata), so the fake llama.cpp engine stands
        for them all here; the unit tests of `proxy` have the cases of the body."""
        model = self.register_dense()["id"]
        self.start_engine(model)
        for path in ("/v1/messages", "/v1/echo"):  # the two paths whose JSON body the fake engine answers with
            asked = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "strata_hy4_images"}],
                     "strata_hy4_images": ["a b", "c"], "strata_other": {"a": 1}, "temperature": 0}
            status, payload, _ = self.request("POST", path, asked)
            self.assertEqual(status, 200, (path, payload))
            self.assertEqual(payload["body"], {key: value for key, value in asked.items() if not key.startswith("strata_")}, path)
        self.assertIn("/v1 request to /v1/echo: dropped the keys 'strata_hy4_images', 'strata_other', which only the launcher may set for the engine",
                      self.log_lines())

    def test_a_body_that_is_not_json_reaches_the_engine_as_it_came(self):
        model = self.register_dense()["id"]
        self.start_engine(model)
        sent = []
        real = httpd.proxy.forward

        def recording(handler, headers, body, port, gone):
            sent.append(body)
            return real(handler, headers, body, port, gone)

        raw = b'not json: "strata_hy4_images": ["a"]'
        with mock.patch.object(httpd.proxy, "forward", side_effect=recording), contextlib.redirect_stderr(io.StringIO()):
            self.request("POST", "/v1/echo", raw, headers={"Content-Type": "text/plain"})
        self.assertEqual(sent, [raw])
        self.assertEqual([line for line in self.log_lines() if "dropped" in line], [])


class EngineApiTest(ServerTest):
    def test_start_proxy_stop(self):
        model = self.register_dense()
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"],
                                                                         "options": {"max_context": 8192}})
        self.assertEqual(status, 202)
        self.assertEqual(payload["state"], "starting")
        self.assertEqual(payload["argv"][payload["argv"].index("-c") + 1], "8192")
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"]})
        self.assertEqual((status, self.error_code(payload)), (409, "engine_busy"))
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        status = self.request("GET", "/api/status")[1]["engine"]
        self.assertEqual((status["state"], status["engine"], status["model_id"]), ("ready", "llama-vulkan", model["id"]))
        self.assertEqual(self.request("GET", "/v1/models")[1]["data"][0]["id"], "fake-model")
        reading = self.request("GET", "/api/hardware")[1]
        self.assertGreater(reading["engine_ram_mib"], 0)  # the running engine's RAM
        self.assertIsNone(reading["engine_vram_elsewhere_mib"])  # the fake engine has nothing on a card
        with mock.patch.object(httpd.hardware_module, "process_card_memory", return_value={"short": 912 << 20}) as asked:
            self.assertEqual(self.request("GET", "/api/hardware")[1]["engine_vram_elsewhere_mib"], 912)
        asked.assert_called_once_with(self.supervisor.status()["pid"], self.hardware["gpus"][0]["pci"])
        logs = self.request("GET", "/api/engine/logs?tail=3")[1]["lines"]
        self.assertLessEqual(len(logs), 3)
        status, payload, _ = self.request("DELETE", "/api/models/" + model["id"])
        self.assertEqual((status, self.error_code(payload)), (409, "model_running"))
        self.assertEqual(self.request("POST", "/api/engine/stop", {})[0], 202)
        self.assertTrue(self.supervisor.wait_for(("stopped",), helpers.patient(10)))
        status, payload, _ = self.request("GET", "/v1/models")
        self.assertEqual((status, self.error_code(payload)), (503, "no_engine"))

    def test_strata_takes_a_longer_context_as_asked(self):
        # only llama.cpp and strata-q4 make their row for a start option's context (and refuse one the card cannot hold); the other
        # engines get the number merged into the matrix's suggestion, as before
        helpers.strata_model(self.dir)
        status, payload, _ = self.request("POST", "/api/models", {"path": os.path.join(self.dir, "F.gguf")})
        self.assertEqual(status, 201, payload)
        model = payload["model"]
        self.assertLess(model["decision"]["engines"]["strata"]["config"]["max_context"], 1 << 20)
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"], "engine": "strata",
                                                                         "options": {"max_context": 1 << 20}})
        self.assertEqual(status, 202, payload)
        self.assertEqual(payload["state"], "starting")
        self.assertIn("--config", payload["argv"])
        with open(self.app.adapters["strata"].config_path(model["id"])) as stream:
            args = json.load(stream)["args"]
        self.assertEqual(args[args.index("--max-context") + 1], str(1 << 20))

    def test_request_errors(self):
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": "nope"})
        self.assertEqual((status, self.error_code(payload)), (404, "unknown_model"))
        model = self.register_dense()
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"],
                                                                         "options": {"max_context": "big"}})
        self.assertEqual((status, self.error_code(payload)), (400, "bad_options"))
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"], "engine": "strata"})
        self.assertEqual((status, self.error_code(payload)), (400, "engine_not_runnable"))
        # llama.cpp's drafter, with the engine named (the matrix's own choice for a model is not always llama.cpp, and another engine
        # refuses the option with another message): a value it does not know, a DFlash2 drafter this model has none of, and an MTP head it
        # does not have
        for options, message in (({"drafter": "eagle"}, "drafter must be one of"), ({"drafter": "dflash2"}, "no DFlash2 drafter fits"),
                                 ({"drafter": "mtp"}, "MTP head")):
            status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"], "engine": "llama-vulkan",
                                                                             "options": options})
            self.assertEqual((status, self.error_code(payload)), (400, "bad_options"), options)
            self.assertIn(message, payload["error"]["message"], options)
        # an engine that has no such option
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"], "engine": "strata",
                                                                         "options": {"drafter": "dflash2"}})
        self.assertEqual((status, self.error_code(payload)), (400, "bad_options"))
        self.assertIn("unknown strata option 'drafter'", payload["error"]["message"])
        # zero is no context and no batch: it would drop the flag and leave llama.cpp its own (the model's, 1,048,576 tokens)
        for options in ({"max_context": 0}, {"ubatch": 0}):
            status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": model["id"], "options": options})
            self.assertEqual((status, self.error_code(payload)), (400, "bad_options"), options)
        self.assertEqual(self.request("GET", "/api/status")[1]["engine"]["state"], "stopped")

    def test_proxy_headers(self):
        self.start_engine(self.register_dense()["id"])
        own = "http://127.0.0.1:%d" % self.port
        status, payload, _ = self.request("POST", "/v1/echo", {"x": 1}, {"Origin": own, "Referer": own + "/",
                                                                          "X-Custom": "kept"})
        self.assertEqual(status, 200)
        headers = {k.lower(): v for k, v in payload["headers"].items()}
        self.assertEqual(headers["host"], "127.0.0.1:%d" % self.supervisor.ready_port())
        self.assertNotIn("origin", headers)
        self.assertNotIn("referer", headers)
        self.assertEqual(headers["x-custom"], "kept")
        self.assertEqual(payload["body"], {"x": 1})
        status, payload, _ = self.request("POST", "/v1/chat/completions", {"stream": False}, {"Origin": "http://evil"})
        self.assertEqual(status, 403)

    def test_sse_is_relayed_chunk_by_chunk(self):
        self.start_engine(self.register_dense()["id"])
        self.assert_streams()

    def test_strata_close_delimited_stream(self):
        path = fixtures.qwen4exp_gguf(self.dir, name="F.gguf")
        fixtures.make_pack(os.path.join(self.dir, "F.pack"))
        status, payload, _ = self.request("POST", "/api/models", {"path": path})
        self.assertEqual(status, 201, payload)
        self.assertTrue(payload["model"]["decision"]["engines"]["strata"]["runnable"])
        self.start_engine(payload["model"]["id"])
        self.assertEqual(self.supervisor.status()["engine"], "strata")
        self.assert_streams()

    def assert_streams(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=helpers.patient(20))
        body = json.dumps({"model": "fake-model", "stream": True, "messages": []})
        connection.request("POST", "/v1/chat/completions", body=body,
                           headers={"Host": "127.0.0.1:%d" % self.port, "Content-Type": "application/json"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Transfer-Encoding"), "chunked")
        arrivals, events = [], []
        while True:
            line = response.readline()
            if not line:
                break
            if line.startswith(b"data:"):
                arrivals.append(time.monotonic())
                events.append(line[5:].strip())
        self.assertEqual(events[-1], b"[DONE]")
        self.assertEqual(json.loads(events[0])["choices"][0]["delta"], {"reasoning_content": "t0 "})
        self.assertGreater(arrivals[-1] - arrivals[0], 0.6)  # 5 chunks 0.2 s apart arrive as they are made
        # the chunked framing left the connection usable
        connection.request("GET", "/v1/models", headers={"Host": "127.0.0.1:%d" % self.port})
        self.assertEqual(connection.getresponse().status, 200)
        connection.close()


class TwoModelsTest(ServerTest):
    """A launcher whose engine serves one of two registered models."""

    def setUp(self):
        super().setUp()
        self.running = self.register_dense()["id"]
        status, payload, _ = self.request("POST", "/api/models", {"path": fixtures.dense_gguf(self.dir, "other.gguf")})
        self.assertEqual(status, 201, payload)
        self.other = payload["model"]
        self.start_engine(self.running)

    def ask_for_the_other(self):
        return self.request("POST", "/v1/chat/completions", {"model": self.other["id"], "messages": [{"role": "user", "content": "hi"}]})

    def small_machine_while(self, there):
        """The RAM as the system shows it to the launcher: little of it is available while `there()`, and enough for the other model after."""
        self.app.hardware_fn = lambda: fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096 if there() else 104096)


class BrokenEngineTest(ServerTest):
    """An engine that lost a part of what it needs (`system.Health`). `break_strata` takes the Python of `strata` away, as an update of the system does."""

    def setUp(self):
        super().setUp()
        helpers.strata_model(self.dir)
        self.model = self.register("F.gguf")

    def register(self, name):
        status, payload, _ = self.request("POST", "/api/models", {"path": os.path.join(self.dir, name)})
        self.assertEqual(status, 201, payload)
        return payload["model"]["id"]

    def break_strata(self):
        os.remove(self.app.adapters["strata"].python)

    def adopt(self, model_id, engine, **options):
        self.app.registry.set_start(model_id, {"engine": engine, "options": options})

    def offered(self):
        """The models that opencode, `firemine claude` and the page of Claude Code choose from, in their order."""
        return self.request("GET", "/api/opencode")[1]["entry"]["models"]

    def test_a_start_of_a_broken_engine_is_refused_with_the_sentence(self):
        self.break_strata()
        for adopted, whose in ((False, "strata"), (True, "di F")):
            with self.subTest(adopted=adopted):
                if adopted:
                    self.adopt(self.model, "strata")
                problem = {"part": "python", "names": [], "changed": [], "text": "Il motore %s non parte: manca il suo ambiente Python." % whose}
                self.assertEqual(self.app.engine_problems(), {"strata": problem})
                status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": self.model, "engine": "strata"})
                self.assertEqual((status, self.error_code(payload)), (400, "engine_not_runnable"), payload)
                self.assertTrue(payload["error"]["message"].endswith(": " + problem["text"]), payload)
                self.assertEqual(payload["error"]["params"], {"engine": "strata", "resource": None, "problem": problem})  # not for want of memory; a job of the media queue waits for the repair all the same
        self.assertEqual(self.supervisor.status()["state"], "stopped")
        view = self.request("GET", "/api/models")[1]["models"][0]
        self.assertEqual((view["start"]["engine"], view["start"]["max_context"], view["start"]["problem"]), ("strata", None, problem))
        self.assertEqual([w["message"] for w in view["decision"]["engines"]["strata"]["warnings"] if w["code"] == "engine_broken"], [problem["text"]])
        self.adopt(self.model, "llama-vulkan", max_context=1 << 30)
        start = self.request("GET", "/api/models")[1]["models"][0]["start"]
        self.assertIn("does not fit", start["error"])
        self.assertIsNone(start["problem"])  # refused for something else

    def test_an_engine_whose_files_are_all_there_is_refused_for_the_library_it_lost(self):
        """It is built, and that was all that the launcher looked at."""
        self.adopt(self.model, "llama-vulkan")
        lost = {"part": "libraries", "names": ["libvulkan.so.1"], "changed": ["Mesa da 26.2.4 a 26.3.0"]}
        with mock.patch.object(self.app.health, "problems", return_value={"llama-vulkan": lost}):
            self.assertTrue(self.app.builds()["llama-vulkan"])
            status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": self.model})
        self.assertEqual((status, self.error_code(payload)), (400, "engine_not_runnable"), payload)
        self.assertTrue(payload["error"]["message"].endswith(": Il motore di F non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1."), payload)

    def test_a_registry_that_cannot_be_read_leaves_the_engine_its_own_name(self):
        """`firemine serve` looks at the engines when it starts: a cut file is not the engine's trouble, and must not end the launcher there."""
        self.adopt(self.model, "strata")
        self.break_strata()
        with open(os.path.join(self.app.config["data_dir"], "registry.json"), "w") as stream:
            stream.write('{"models": [{"id"')
        self.assertEqual(self.app.engine_problems()["strata"]["text"], "Il motore strata non parte: manca il suo ambiente Python.")

    def test_a_good_start_is_remembered(self):
        self.supervisor.on_ready = self.app.health.remember  # as `firemine serve` sets it
        self.start_engine(self.register_dense()["id"])
        path = os.path.join(self.app.config["state_dir"], "system.json")
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(path)))
        with open(path) as stream:
            started = json.load(stream)["engines"]
        self.assertEqual(list(started), ["llama-vulkan"])
        self.assertLess(abs(started["llama-vulkan"].pop("at") - time.time()), helpers.patient(20))
        self.assertEqual(started["llama-vulkan"], {**system.fingerprint(rocm_path=self.app.config["rocm_path"]), "missing": [], "found": []})
        self.assertIsNone(self.app.health.kernel_news())

    def test_a_model_on_a_broken_engine_is_not_offered_and_the_chat_opens_with_the_longest_and_fastest(self):
        """The brain's engine is broken: the chat opened with the first of the registry, half as long and seven times slower than the best of the others."""
        self.adopt(self.model, "strata", max_context=1 << 20)
        short, slow, fast = (self.register(os.path.basename(fixtures.dense_gguf(self.dir, name + ".gguf"))) for name in ("short", "slow", "fast"))
        for model_id, context, tok_s in ((short, 8192, 200.0), (slow, 65536, 13.0), (fast, 65536, 96.0)):
            self.adopt(model_id, "llama-vulkan", max_context=context)
            self.app.benchdb.add({"id": model_id, "created_at": 1.0, "model_id": model_id, "engine": "llama-vulkan", "hardware_key": self.app.hardware_key(self.hardware), "suite": "quick",
                                  "summary": {"decode_tok_s": {"median": tok_s, "p10": tok_s, "p90": tok_s, "n": 3}}})
        config = {**self.app.config, "claude_code": {"model": self.model}}
        self.assertEqual(list(self.offered()), [self.model, fast, slow, short])
        self.assertEqual(opencode.default_model(config, self.offered(), None), self.model)
        self.break_strata()
        self.assertEqual({name: model["limit"]["context"] for name, model in self.offered().items()}, {fast: 65536, slow: 65536, short: 8192})
        self.assertEqual(list(self.offered()), [fast, slow, short])
        self.assertEqual(opencode.default_model(config, self.offered(), None), fast)
        self.assertEqual(opencode.default_model(config, self.offered(), slow), slow)  # one that is ready costs no load

    def test_a_model_with_no_adopted_start_is_offered_while_an_engine_of_it_starts(self):
        self.break_strata()
        self.assertEqual(list(self.offered()), [self.model])  # llama.cpp reads it too
        del self.app.adapters["llama-vulkan"]
        self.assertEqual(self.request("GET", "/api/models")[1]["models"][0]["decision"]["choice"], "strata")  # the only one that could
        self.assertEqual(list(self.offered()), [])

    def test_the_model_that_runs_stays_in_the_chat_though_its_engine_could_not_start_again(self):
        """The system was updated under it. It still answers, and once another model has taken its place it could not come back: the chat goes on with it, as the brain, and as the
        one that is ready when the brain cannot start."""
        brain = self.register(os.path.basename(fixtures.qwen4exp_gguf(self.dir, name="G.gguf")))
        fixtures.make_pack(os.path.join(self.dir, "G.pack"))
        other = self.register_dense()["id"]
        for model_id, engine, context in ((brain, "strata", 1 << 20), (other, "llama-vulkan", 262144), (self.model, "strata", 131072)):
            self.adopt(model_id, engine, max_context=context)
        # `firemine opencode` makes an App of its own, which has no engine: it reads in the launcher's state folder which one runs
        command = httpd.App(self.app.config, self.app.registry, self.app.benchdb, cli.RunningEngine(self.app.config["state_dir"]), self.app.adapters, lambda: self.hardware)

        def offered():
            """What the page offers and what the command writes: the same models, in the same order, each with its context."""
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.cmd_opencode(command, cli.build_parser().parse_args(["opencode", "--print"])), 0)
            written = json.loads(out.getvalue())["provider"]["firemine"]["models"]
            self.assertEqual(list(written.items()), list(self.offered().items()))
            return written

        self.start_engine(self.model)
        self.break_strata()
        models = offered()
        self.assertEqual([(model_id, model["limit"]["context"]) for model_id, model in models.items()], [(other, 262144), (self.model, 131072)])  # the context that it was started with
        for named in (self.model, brain):
            self.assertEqual(opencode.default_model({**self.app.config, "claude_code": {"model": named}}, models, self.model), self.model)
        self.supervisor.stop(wait=True)
        self.assertEqual(list(offered()), [other])

    def test_the_model_that_runs_has_the_context_of_its_own_engine(self):
        """Its adopted start may name none, and the matrix has passed on to another engine, which has its own."""
        def context(**options):
            rows = {"strata": {"config": {"max_context": 1 << 20}}, "llama-vulkan": {"config": {"max_context": 65536}}}
            view = {"id": "m", "name": "M", "options": {"start": {"engine": "strata", "options": options}}, "decision": {"choice": "llama-vulkan", "engines": rows},
                    "start": {"engine": "strata", "max_context": None, "error": "refused", "problem": {"part": "python"}}}
            self.assertEqual(opencode.provider_entry(self.app.config, [view])["models"], {})
            return opencode.provider_entry(self.app.config, [view], "m")["models"]["m"]["limit"]["context"]

        self.assertEqual((context(), context(max_context=131072)), (1 << 20, 131072))

    def test_the_broken_engines_are_those_that_a_model_starts_on(self):
        """The alarms of the page and a repair go by them: an engine that nobody uses is no loss, and one that the matrix passes over is, though its model starts on another."""
        root = os.path.join(self.dir, "comfyui")
        os.makedirs(root)
        open(os.path.join(root, "requirements.txt"), "w").close()
        self.app.adapters["comfyui"] = ComfyuiAdapter(os.path.join(root, "gone", "python"), root, self.app.config["state_dir"])
        self.register_dense()
        self.assertEqual(self.app.engines_of_models(), {"strata": ["F"], "llama-vulkan": ["dense"]})
        self.assertEqual((list(self.app.engine_problems()), self.app.broken_engines()), (["comfyui"], []))
        self.break_strata()
        lost = {"engine": "strata", "whose": "di F", "part": "python", "names": [], "text": "Il motore di F non parte: manca il suo ambiente Python."}
        self.assertEqual(self.request("GET", "/api/models")[1]["models"][0]["decision"]["choice"], "llama-vulkan")
        self.assertEqual((self.app.engines_of_models(), self.app.broken_engines()), ({"strata": ["F"], "llama-vulkan": ["dense"]}, [lost]))
        self.adopt(self.model, "llama-vulkan")
        self.assertEqual((self.app.engines_of_models(), self.app.broken_engines()), ({"llama-vulkan": ["F", "dense"]}, []))
        self.adopt(self.model, "strata")
        self.assertEqual(self.app.broken_engines(), [lost])
        self.request("POST", "/api/models", {"path": qwen_image_set(os.path.join(self.dir, "pictures"))})
        self.assertEqual([(engine["engine"], engine["whose"]) for engine in self.app.broken_engines()], [("strata", "di F"), ("comfyui", "delle immagini e dei filmati")])
        os.remove(self.app.adapters["strata"].exe)  # not there at all: no engine that lost a part, and still the one that the model starts on
        self.assertEqual((list(self.app.engines_of_models()), [engine["engine"] for engine in self.app.broken_engines()]), (["strata", "llama-vulkan", "comfyui"], ["comfyui"]))


class AlarmTest(ServerTest):
    """What is wrong with the card, an engine or a file, as the page shows it (`App.alarms`), and the notice of each. The machine is a made-up root, whose Linux `linux` says."""

    LIMIT = "Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo (adesso: nessun limite)."
    STUCK = "La scheda video non risponde: riavvia il PC."
    BROKEN = "Il motore di F non parte: manca il suo ambiente Python."

    def setUp(self):
        super().setUp()
        self.app.root = os.path.join(self.dir, "root")
        repository = os.path.join(self.dir, "repository")  # one whose overgear can mend an engine
        os.makedirs(os.path.join(repository, "overgear"))
        open(os.path.join(repository, "overgear", "mend.py"), "w").close()
        self.app.config["repo_root"] = repository
        self.linux("7.2.9-2-cachyos")
        self.app.health = self.health()
        self.app.health.remember("llama-vulkan")
        helpers.strata_model(self.dir)
        status, payload, _ = self.request("POST", "/api/models", {"path": os.path.join(self.dir, "F.gguf")})
        self.assertEqual(status, 201, payload)
        self.app.registry.set_start(payload["model"]["id"], {"engine": "strata", "options": {}})

    def health(self):
        return system.Health(self.app.config["state_dir"], self.app.adapters, self.app.root, self.app.config["rocm_path"])

    def linux(self, release):
        path = os.path.join(self.app.root, "proc", "sys", "kernel")
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "osrelease"), "w") as stream:
            stream.write(release + "\n")

    def python(self, there: bool):
        """The Python of `strata` is `there`, or an update of the system has taken it away."""
        python = self.app.adapters["strata"].python
        os.rename(*((python + ".gone", python) if there else (python, python + ".gone")))

    def told(self, app=None) -> list:
        """The notices of one look at the alarms."""
        with mock.patch.object(httpd.notice, "tell") as tell:
            (app or self.app).tell_alarms()
        self.assertTrue(all(call.args[0] == "firemine" and call.args[2] == self.app.config["state_dir"] for call in tell.call_args_list))
        return [call.args[1] for call in tell.call_args_list]

    def test_the_alarms_are_in_this_order_and_say_these_sentences(self):
        self.linux("7.2.10-1-cachyos")
        self.python(False)
        self.limits.return_value = self.LIMIT
        says = "Le misure di velocità erano rovinate: uso la copia del 22/12 alle 08:00. Il file rovinato è /x/bench.json.broken-1."
        item = {"file": "/x/bench.json", "broken": "/x/bench.json.broken-1", "copy_at": 1.0, "at": time.time() - 86000, "says": says}
        self.app.recovered = [item, {**item, "broken": "/x/old", "at": time.time() - 86500}]  # the second is of more than a day ago
        with mock.patch.object(self.supervisor, "status", return_value={**self.supervisor.status(), "state": "stuck", "engine": "llama-vulkan"}):
            alarms = self.app.alarms()
            self.assertEqual(self.request("GET", "/api/overgear")[1]["alarms"], alarms)
        self.assertEqual(alarms, [
            {"code": "card_stuck", "about": "llama-vulkan", "text": self.STUCK, "mend": False},
            {"code": "limits_missing", "about": "", "text": self.LIMIT + " Finché manca, overgear non usa la scheda video.", "mend": False},
            {"code": "engine_broken", "about": "strata", "text": self.BROKEN, "mend": True},
            {"code": "file_recovered", "about": "/x/bench.json.broken-1", "text": says, "mend": False},
            {"code": "kernel_new", "about": "7.2.10-1-cachyos", "text": "Linux è passato da 7.2.9-2-cachyos a 7.2.10-1-cachyos. Se la scheda video si blocca, al riavvio scegli il sistema di prima nel menu di avvio, "
             "sotto «Snapshots».", "mend": False}])

    def test_a_sound_machine_has_no_alarm(self):
        self.limits.side_effect = limits_sentence  # the real one: this machine has no gpu-stability.conf
        self.assertEqual(self.app.alarms(), [])
        self.limits.assert_called_once_with(self.app.root)
        os.remove(self.app.adapters["strata"].exe)  # not built, which is no part that was lost
        self.assertEqual((self.app.builds()["strata"], self.app.alarms(), self.app.status()["broken"]), (False, [], []))

    def test_the_limits_are_read_once_a_minute(self):
        self.limits.return_value = self.LIMIT
        with mock.patch.object(httpd, "time", SkippedTime()) as clock:
            for skipped, reads in ((0, 1), (59, 1), (2, 2), (30, 2)):
                clock.now += skipped
                self.assertEqual([alarm["code"] for alarm in self.app.alarms()], ["limits_missing"])
                self.assertEqual(self.limits.call_count, reads)

    def test_the_status_names_the_broken_engines(self):
        self.assertEqual(self.request("GET", "/api/status")[1]["broken"], [])
        self.python(False)
        self.assertEqual(self.request("GET", "/api/status")[1]["broken"], ["strata"])
        with mock.patch.object(self.app.health, "problems", return_value={"strata": {}, "comfyui": {}}):
            self.assertEqual(self.app.status()["broken"], ["comfyui", "strata"])

    def test_an_alarm_is_told_once_also_after_a_restart(self):
        self.assertEqual(self.told(), [])
        self.limits.return_value, self.app._limits = self.LIMIT, None
        whole = self.LIMIT + " Finché manca, overgear non usa la scheda video."
        self.assertEqual(self.told(), [whole])
        self.assertEqual(self.told(), [])
        again = httpd.App(self.app.config, self.app.registry, self.app.benchdb, self.supervisor, self.app.adapters, lambda: self.hardware, root=self.app.root)
        self.assertEqual(self.told(again), [])
        self.limits.return_value = None
        again._limits = None  # a minute later
        self.assertEqual(self.told(again), [])
        self.limits.return_value = self.LIMIT
        again._limits = None
        self.assertEqual(self.told(again), [whole])
        again.health.remember("strata")  # a good start leaves what was told as it is
        self.assertEqual(self.told(again), [])

    def test_no_press_mends_where_overgear_cannot(self):
        """The button starts `overgear mend`: without that command he would read that a press mends the engine, and the press would do nothing."""
        self.python(False)
        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(self.app.config, {"repo_root": empty}):
            self.assertEqual([alarm["mend"] for alarm in self.app.alarms()], [False])
            self.assertEqual(self.told(), [self.BROKEN])
            os.makedirs(os.path.join(empty, "overgear"))
            open(os.path.join(empty, "overgear", "mend.py"), "w").close()
            self.assertEqual([alarm["mend"] for alarm in self.app.alarms()], [True])

    def test_the_notice_of_a_broken_engine_names_the_button(self):
        self.python(False)
        self.assertEqual(self.told(), [self.BROKEN + " Nella pagina di firemine c'è «Sistema adesso»."])
        self.python(True)
        self.assertEqual(self.told(), [])
        self.python(False)
        self.assertEqual(len(self.told()), 1)  # broken again

    def test_a_round_that_fails_is_written_down_and_the_next_one_tells(self):
        """`firemine serve` looks again every minute, in a thread of its own, until it ends."""
        self.python(False)
        stop, looks = threading.Event(), []

        def look():
            looks.append(1)
            if len(looks) == 1:
                raise OSError("no disk")
            stop.set()

        with mock.patch.object(httpd, "TELL_EVERY_S", 0.01), mock.patch.object(self.app, "tell_alarms", side_effect=look):
            self.app.keep_telling(stop)
        self.assertEqual((len(looks), self.log_lines()), (2, ["the alarms could not be told: no disk"]))


class RefusedSwitchTest(TwoModelsTest):
    """A `/v1` request that names a model which cannot start is refused before anything is stopped: the running engine, and its prompt cache, stay."""

    def assert_refused(self, status, code):
        before = self.supervisor.status()
        answered, payload, _ = self.ask_for_the_other()
        self.assertEqual((answered, self.error_code(payload)), (status, code), payload)
        now = self.supervisor.status()
        self.assertEqual((now["state"], now["model_id"], now["pid"]), ("ready", self.running, before["pid"]))
        self.assertRegex(self.log_lines()[-1], r"^load of %s: failed after \d+\.\d s: " % re.escape(self.other["id"]))  # the log still says so
        self.assertEqual([line for line in self.log_lines() if " stops for " in line], [])

    def test_a_model_whose_files_are_gone(self):
        os.unlink(self.other["path"])  # deleted, and still registered
        self.assert_refused(404, "unknown_model")

    def test_a_model_no_engine_can_run_now(self):
        self.hardware = fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096)
        self.assert_refused(400, "no_eligible_engine")

    def test_an_adopted_start_that_is_refused(self):
        self.app.registry.set_start(self.other["id"], {"engine": "llama-vulkan", "options": {"no_such_option": 1}})
        self.assert_refused(400, "bad_options")

    def test_the_memory_of_the_engine_that_will_stop_does_not_count_against_the_next_model(self):
        """The check comes while the running engine still holds its memory, so it counts that memory as free: a model that fits once the engine has stopped is loaded, not refused."""
        self.small_machine_while(lambda: self.supervisor.status()["model_id"] == self.running and self.supervisor.status()["pid"] is not None)
        with mock.patch.object(httpd.hardware_module, "process_ram_mib", return_value=100000):
            status, payload, _ = self.ask_for_the_other()
        self.assertEqual(status, 200, payload)
        self.assertEqual(self.supervisor.status()["model_id"], self.other["id"])


class SwitchWhileStoppingTest(TwoModelsTest):
    fake_args = ("--fake-ignore-term",)  # an engine that takes the whole grace of a stop (2 s here) to end

    def test_a_model_asked_for_while_the_engine_stops_is_judged_when_it_has_stopped(self):
        """There is no engine to keep, and what it holds of the RAM cannot be told while it ends: judged on that machine, a model that fits would be refused."""
        self.supervisor.stop()  # `firemine stop`, which does not wait
        self.assertEqual(self.supervisor.status()["state"], "stopping")
        self.small_machine_while(lambda: self.supervisor.status()["state"] == "stopping")

        def stop(wait=False, timeout=None):  # a stop that waits ends when the engine does, whoever told it to
            if wait:
                self.supervisor.wait_for(("stopped", "failed"), timeout)
            return self.supervisor.status()

        with mock.patch.object(self.supervisor, "stop", side_effect=stop), mock.patch.object(httpd.hardware_module, "process_ram_mib", return_value=None):
            status, payload, _ = self.ask_for_the_other()
        self.assertEqual(status, 200, payload)
        self.assertEqual(self.supervisor.status()["model_id"], self.other["id"])


class StuckCardTest(TwoModelsTest):
    """The card does not answer: a process of the engine outlives its SIGKILL (`helpers.lose_the_kill`), and only a restart of the PC gives the card back. Nothing takes the card, and nobody waits for it."""

    fake_args = ("--fake-ignore-term",)

    def setUp(self):
        self.lost = helpers.lose_the_kill(self)
        super().setUp()
        self.supervisor.stop_grace_s = 0.3

    def tearDown(self):
        self.assertTrue(helpers.end_engine(self.supervisor), self.supervisor.status())
        super().tearDown()

    def reserve(self):
        return self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "series s1", "pid": os.getpid()})

    def assert_card_stuck(self, answer):
        status, payload, _ = answer
        self.assertEqual((status, payload["error"]["code"], payload["error"]["message"]), (503, "card_stuck", "La scheda video non risponde: riavvia il PC."))
        self.assertEqual((self.supervisor.status()["state"], self.app.gpu_reservation(), os.path.exists(self.app._reservation_path())), ("stuck", None, False))

    def test_nothing_is_loaded_reserved_or_calibrated_on_a_card_that_does_not_answer(self):
        self.assertEqual(self.supervisor.stop(wait=True, timeout=helpers.patient(20))["state"], "stuck")
        with mock.patch.object(self.app, "_refuse_stuck_card"):  # the engine was still stopping when the start looked
            self.assert_card_stuck(self.request("POST", "/api/engine/start", {"model_id": self.other["id"]}))
        self.hardware = fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096)  # what hangs holds its memory: that no model fits beside it is not what the person must read
        it_waits = AssertionError("it waits")
        with mock.patch.object(self.supervisor, "wait_for", side_effect=it_waits), mock.patch.object(self.app._drained, "wait_for", side_effect=it_waits), \
                mock.patch.object(self.app, "_gpu_busy", return_value=("bench_running", "a benchmark is running", "b1")), mock.patch.dict(self.app.config, engine_start_timeout_s=0):
            for ask in (lambda: self.request("POST", "/api/engine/start", {"model_id": self.other["id"]}), self.ask_for_the_other, self.reserve,
                        lambda: self.request("POST", "/api/calibrate", {"model_id": self.other["id"]})):
                self.assert_card_stuck(ask())
        self.assertIsNone(self.app.calibrator.job())
        self.assertEqual(len(self.lost), 1)  # and the engine is told nothing again

    def test_a_reservation_whose_stop_ends_so_is_refused(self):
        self.assert_card_stuck(self.reserve())

    def test_a_load_whose_stop_ends_so_is_refused(self):
        self.assert_card_stuck(self.ask_for_the_other())
        self.assertRegex(self.log_lines()[-1], r"^load of %s: failed after \d+\.\d s: La scheda video non risponde: riavvia il PC\.$" % re.escape(self.other["id"]))

    def test_a_calibration_on_a_card_that_hangs_records_no_engine_as_failed(self):
        """The first of two engines hangs in its start, after requests that failed, or when it was measured and is stopped. The card is the reason: the other one is not started, and none is written down as one that
        does not run, which would keep it out of the choice, its adopted start included, until somebody forces a calibration."""
        self.assertTrue(helpers.end_engine(self.supervisor))
        self.app.adapters["llama-hip"] = helpers.llama_adapter(self.dir, flavour="llama-hip")
        self.app.calibrator.poll_s = 0.02
        self.app.calibrator._record_failure("another model\nthis machine", "llama-hip", "no device")
        with open(os.path.join(self.dir, "data", "calibration.json"), "rb") as stream:
            recorded = stream.read()
        works, fails = self.app.bench, httpd.bench.BenchRunner(self.app.benchdb, mock.Mock(side_effect=OSError("connection refused")))
        hangs, waits = ("failed", supervisor.CARD_STUCK), ("pending", None)
        # a start that is no good is one whose port another process holds: it is seen when the engine answers, and by then no SIGTERM ends it
        for holder, runner, steps in (("process 1 (another)", works, [hangs, waits]), (None, fails, [hangs, waits]), (None, works, [("measured", None), waits])):
            with self.subTest(holder=holder, steps=steps), mock.patch.object(supervisor, "foreign_listener", return_value=holder), mock.patch.object(self.app, "bench", runner), \
                    mock.patch.object(self.app, "start_engine", wraps=self.app.start_engine) as start:
                self.app.calibrate(self.other["id"], True, False)
                self.assertTrue(helpers.wait_until(lambda: not self.app.calibrator.running(), helpers.patient(30)))
                job = self.app.calibrator.job()
                self.assertEqual((job["state"], job["error"], [(step["state"], step["error"]) for step in job["engines"]]), ("failed", supervisor.CARD_STUCK, steps))
                self.assertEqual((start.call_count, self.supervisor.status()["state"]), (1, "stuck"))
                with open(os.path.join(self.dir, "data", "calibration.json"), "rb") as stream:
                    self.assertEqual(stream.read(), recorded)
                self.assertEqual(len(self.app.benchdb.records()), [step[0] for step in steps].count("measured"))  # a speed that it has measured stays
                self.assertTrue(helpers.end_engine(self.supervisor), self.supervisor.status())

    def test_a_load_whose_start_ends_so_is_no_failure_of_the_model(self):
        self.assertTrue(helpers.end_engine(self.supervisor))
        with mock.patch.object(supervisor, "foreign_listener", return_value="process 1 (another)"):  # the start is no good, which is seen when the engine answers: by then no SIGTERM ends it
            self.assert_card_stuck(self.ask_for_the_other())


class PatchedStartTest(ServerTest):
    """The adopted start of a model can hold a `config_patch`: the arguments of its engine that a campaign measured (docs/multi-engine.md, "Adopted start options"). They are laid over the configuration for
    that start alone: the configuration, the other models of the engine and the other engines stay as they are."""

    WORDS = {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}

    def setUp(self):
        super().setUp()
        # the adapter of a patched start is made from the configuration: the fakes are named there, and nothing that this machine may have built
        nemochonk, llama = helpers.nemochonk_adapter(self.dir), helpers.llama_adapter(self.dir, flavour="llama-hip")
        self.config = self.app.config
        self.config["strata"]["exe"] = ""
        for section in ("strata_inkling", "strata_q4", "comfyui", "sdcpp"):
            del self.config[section]
        self.config["llama"] = {"llama-hip": {"server_bin": llama.server_bin, "port_base": llama.port_base, "kv_type": "q4_0", "extra_args": [], "env": {}}}
        self.configure(**{key: getattr(nemochonk, key) for key in ("exe", "python", "root", "port_base")})
        self.hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=56 * 1024)
        self.model, self.other = (self.register(fixtures.nemochonk_gguf(self.dir, name)) for name in ("adopted.gguf", "other.gguf"))

    def configure(self, **keys):
        """The launcher as it is once `keys` are in its configuration of strata-nemochonk."""
        self.config["strata_nemochonk"].update(keys)
        self.app.adapters = engines.from_config(self.config)
        self.app.health = system.Health(self.config["state_dir"], self.app.adapters)

    def register(self, path):
        status, payload, _ = self.request("POST", "/api/models", {"path": path})
        self.assertEqual(status, 201, payload)
        return payload["model"]["id"]

    def adopt(self, patch, engine="strata-nemochonk", **options):
        self.app.registry.set_start(self.model, {"engine": engine, "options": options, "config_patch": patch})

    def engine_args(self, model_id, engine=None):
        """What a start of the model puts on the engine's command line, from the run configuration that it writes."""
        self.start_engine(model_id, engine)
        self.supervisor.stop(wait=True)
        with open(self.app.adapters["strata-nemochonk"].config_path(model_id)) as stream:
            return json.load(stream)["args"]

    def listed(self):
        """The models of `GET /api/models`, by id."""
        status, payload, _ = self.request("GET", "/api/models")
        self.assertEqual(status, 200, payload)
        return {model["id"]: model for model in payload["models"]}

    def test_a_start_with_a_patch_starts_its_engine_with_the_words(self):
        plain = self.engine_args(self.model)
        self.adopt(self.WORDS)
        for engine in (None, "strata-nemochonk"):  # a calibration names the engine
            with self.subTest(engine=engine):
                self.assertEqual(self.engine_args(self.model, engine), plain + ["--promote", "8"])

    def test_another_model_of_the_engine_starts_without_them(self):
        plain, before = self.engine_args(self.other), copy.deepcopy(self.config)
        self.adopt(self.WORDS)
        self.assertIn("--promote", self.engine_args(self.model))
        self.assertEqual(self.engine_args(self.other), plain)
        self.assertEqual((self.app.config, self.app.adapters["strata-nemochonk"].extra_args), (before, []))

    def test_a_request_for_another_engine_ignores_the_patch(self):
        self.adopt(self.WORDS)
        self.start_engine(self.model, "llama-hip")
        status = self.supervisor.status()
        self.assertEqual((status["engine"], "--promote" in status["argv"]), ("llama-hip", False))

    def test_the_row_is_made_with_the_patched_kv_type(self):
        """f16 takes 64 bytes for 32 values of the K/V cache, and the configuration's q4_0 takes 18: the card holds fewer tokens. That is the context of the start, its limit, and what the clients are told."""
        self.model = self.register(fixtures.swa_gguf(self.dir))
        self.hardware = fixtures.fake_hardware(vram_mib=2304)  # the file has a few megabytes: the context takes the card

        def start(patch, **options):
            self.adopt(patch, "llama-hip", **options)
            return self.listed()[self.model]["start"]

        f16 = {"llama": {"llama-hip": {"kv_type": "f16"}}}
        plain, patched = start(None)["max_context"], start(f16)["max_context"]
        self.assertLess(patched, plain)
        self.start_engine(self.model)
        argv = self.supervisor.status()["argv"]
        self.assertEqual((argv[argv.index("-c") + 1], "-ctk" in argv), (str(patched), False))
        self.assertEqual(start(None, max_context=plain), {"engine": "llama-hip", "max_context": plain})
        self.assertIn("max_context %d does not fit" % plain, start(f16, max_context=plain)["error"])
        self.assertEqual(start(f16, max_context=patched), {"engine": "llama-hip", "max_context": patched})

    def test_the_engine_is_looked_at_as_the_patch_starts_it(self):
        """The patch leads the loader to other libraries: one that they alone have is not missing, and one that they do not have is, whatever the launcher's own engine finds."""
        for lacks, status_code, code in ((lambda path: path != "/opt/mine/lib", 202, None), (lambda path: path == "/opt/mine/lib", 400, "engine_not_runnable")):
            with self.subTest(status_code=status_code), mock.patch.object(system.Health, "_looks", {}), \
                    mock.patch.object(system, "libraries", lambda program, library_path="", run=None: ["libmine.so.1"] if program.endswith("llama-hip") and lacks(library_path) else []):
                self.adopt({"llama": {"llama-hip": {"env": {"LD_LIBRARY_PATH": "/opt/mine/lib"}}}}, "llama-hip")
                self.assertEqual(self.model in self.request("GET", "/api/opencode")[1]["entry"]["models"], code is None)
                status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": self.model})
                self.supervisor.stop(wait=True)
                self.assertEqual((status, (payload.get("error") or {}).get("code")), (status_code, code), payload)
                if code:  # what the readers of a refusal go by: the queue of the pictures, the page
                    self.assertEqual(payload["error"]["params"]["problem"]["names"], ["libmine.so.1"])

    def test_a_held_patch_is_laid_once(self):
        """The user put the same words in the configuration since: every start of the engine has them, and this one does not say them twice."""
        self.configure(extra_args=["--promote", "8"])
        plain = self.engine_args(self.model)
        self.adopt(self.WORDS)
        self.assertEqual(self.engine_args(self.model), plain)
        self.assertEqual(plain.count("--promote"), 1)

    def test_a_patch_held_in_part_lays_the_rest(self):
        self.configure(extra_args=["--promote", "8"])
        self.adopt({"strata_nemochonk": {**self.WORDS["strata_nemochonk"], "cpu_threads": 5}})
        args = self.engine_args(self.model)
        self.assertEqual((args.count("--promote"), args[args.index("--cpu-threads") + 1]), (1, "5"))

    def test_a_start_without_the_key_is_as_before(self):
        entry = self.app.registry.get(self.model)
        plain = self.app.start_plan(entry, "strata-nemochonk", {"max_context": 262144}, self.hardware)
        self.assertIs(plain["adapter"], self.app.adapters["strata-nemochonk"])
        for start in ({}, {"config_patch": None}, {"config_patch": {}}):
            with self.subTest(start=start):
                entry["options"]["start"] = {"engine": "strata-nemochonk", "options": {"max_context": 262144}, **start}
                self.assertEqual(self.app.start_plan(entry, None, {}, self.hardware), plain)

    def test_a_start_that_a_calibration_is_given_has_its_own_patch(self):
        """overgear's `adopt` has the start measured before the registry has it: what is measured is its words, and not those of the start that the model has."""
        plain = self.engine_args(self.model)
        self.adopt({"strata_nemochonk": {"cpu_threads": 5}})
        own = self.engine_args(self.model)
        self.app.calibrate(self.model, False, False, start={"engine": "strata-nemochonk", "options": {}, "config_patch": self.WORDS})
        self.assertTrue(helpers.wait_until(lambda: not self.app.calibrator.running(), 60))
        self.assertEqual([step["state"] for step in self.app.calibrator.job()["engines"]], ["measured"], self.app.calibrator.job())
        with open(self.app.adapters["strata-nemochonk"].config_path(self.model)) as stream:
            self.assertEqual(json.load(stream)["args"], plain + ["--promote", "8"])
        self.assertNotEqual(own, plain)
        self.assertEqual(self.engine_args(self.model), own)  # and a start of the model is what it was

    def test_a_patch_of_another_section_is_refused(self):
        for patch, why in (({"strata_q4": {"spec": 2}}, "config_patch key 'strata_q4' is refused: it is the configuration of another engine"),
                           ({**self.WORDS, "gpu": 1}, "config_patch key 'gpu' is refused: it changes the device"),
                           ({"strata_nemochonk": {"exe": "/tmp/engine"}}, "config_patch key 'strata_nemochonk.exe' is refused: it changes a path"),
                           ({"strata_nemochonk": {"extra_args": "--promote 8"}}, "strata_nemochonk.extra_args must be a list of strings")):
            with self.subTest(patch=patch):
                self.adopt(patch)
                status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": self.model})
                self.assertEqual((status, self.error_code(payload)), (400, "bad_options"), payload)
                self.assertIn(why, payload["error"]["message"])
        self.assertEqual(self.supervisor.status()["state"], "stopped")

    def test_one_bad_start_leaves_the_other_models_listed(self):
        """The pages ask for every model at once: whatever refuses a patch, its own model alone is without a start, and says why."""
        other = self.listed()[self.other]
        for engine, patch, why in (("strata-nemochonk", {"strata_q4": {"spec": 2}}, "another engine"),
                                   ("strata-nemochonk", {"strata_nemochonk": {"kv_type": ["q8_0"]}}, "strata_nemochonk.kv_type is a str, the patch gives a list"),
                                   ("strata-nemochonk", {"strata_nemochonk": {"kv_type": "f16"}}, "strata_nemochonk kv_type must be one of"),
                                   ("strata", {"strata": {"pcie_frac": "half"}}, "config_patch")):  # the adapter compares it with a number: a TypeError
            with self.subTest(patch=patch):
                self.adopt(patch, engine)
                listed = self.listed()
                self.assertEqual(listed[self.other], other)
                start = listed[self.model]["start"]
                self.assertEqual((start["engine"], start["max_context"]), (engine, None))
                self.assertIn(why, start["error"])


class QuietEngine:
    """An engine at work on a long prompt: it takes one request, answers `said` and then nothing until `say`, and notes when its client, the launcher, hangs up."""

    def __init__(self, said: bytes = b""):
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.asked, self.hung_up = threading.Event(), threading.Event()
        self.connection = None
        threading.Thread(target=self.serve, args=(said,), daemon=True).start()

    def serve(self, said):
        self.connection, _ = self.listener.accept()
        self.connection.recv(65536)
        self.connection.sendall(said)
        self.asked.set()
        with contextlib.suppress(OSError):  # a reset is a hang-up too
            while self.connection.recv(65536):
                pass
        self.hung_up.set()

    def say(self, data: bytes) -> None:
        self.connection.sendall(data)

    def close(self) -> None:
        self.listener.close()
        if self.connection is not None:
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)
            self.connection.close()

    def reset(self) -> None:
        """What the kernel does with the connection of a process that is killed before it has read all it was sent."""
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        self.connection.shutdown(socket.SHUT_RD)  # the launcher does not see this: it ends the `recv` of `serve`, which keeps the connection open
        self.hung_up.wait(helpers.patient(20))
        self.connection.close()


class ForwardedRequestTest(ServerTest):
    """A forwarded request ends when its client leaves. The engines see a hang-up on their own connection, which is the launcher's, so it is the launcher that has to hang up."""

    STARTED = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\nb\r\ndata: one\n\n\r\n"  # llama-server's stream
    STARTED_1_0 = b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: one\n\n"  # Strata's: it ends with the connection
    WHOLE = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"

    def ask(self, engine, then=b""):
        """A client whose request the launcher has forwarded to `engine`; `then` is what it sends right after it."""
        self.addCleanup(engine.close)
        ready = mock.patch.object(self.supervisor, "ready_port", return_value=engine.port)
        ready.start()
        self.addCleanup(ready.stop)
        client = socket.create_connection(("127.0.0.1", self.port), timeout=helpers.patient(20))
        self.addCleanup(client.close)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s%s"
                       % (self.port, len(body), body, then))
        self.assertTrue(engine.asked.wait(helpers.patient(20)))
        return client

    def test_a_client_that_leaves_ends_the_request_at_the_engine(self):
        for what, said in (("before the first header: a prompt that is read, an answer that is not streamed", b""),
                           ("in the middle of a stream", self.STARTED), ("in the middle of a stream of Strata's", self.STARTED_1_0)):
            with self.subTest(what), contextlib.redirect_stderr(io.StringIO()) as printed:
                engine = QuietEngine(said)
                client = self.ask(engine)
                if said:
                    self.assertIn(b"200", client.recv(65536))
                self.assertEqual(self.app._inflight, 1)
                client.close()
                self.assertTrue(engine.hung_up.wait(helpers.patient(20)), "the engine still works for nobody")
                self.assertTrue(helpers.wait_until(lambda: self.app._inflight == 0, 20))  # a reservation or a switch no longer waits for it
                time.sleep(0.2)  # what the handler has to say of it, it says after the count
                self.assertEqual(printed.getvalue(), "")
        self.assertEqual(self.log_lines(), [])  # as a write that fails for a client that left: no event of the launcher

    def test_an_engine_that_closes_a_stream_before_its_end_is_one_line_of_the_log(self):
        """It died, or it was stopped while it answered: a traceback of thirty lines said it as if the launcher were broken."""
        for what, cut, error in (("its end of the connection", QuietEngine.close, "IncompleteRead(0 bytes read)"), ("a reset", QuietEngine.reset, "[Errno 104] Connection reset by peer")):
            with self.subTest(what), contextlib.redirect_stderr(io.StringIO()) as printed:
                engine = QuietEngine(self.STARTED)
                client = self.ask(engine)
                cut(engine)
                answer = b""
                while piece := client.recv(65536):  # to the end of the connection, which comes after the line
                    answer += piece
                self.assertTrue(answer.endswith(b"\r\ndata: one\n\n\r\n"), answer)  # what came, and no last chunk: the client can tell that it is not the whole
                self.assertEqual(printed.getvalue(), "")
                self.assertEqual(self.log_lines()[-1:], ["POST /v1/chat/completions cut: the engine closed the stream before its end (%s)" % error])
        self.assertEqual(len(self.log_lines()), 2)

    def test_a_client_that_waits_is_served_however_long_the_engine_is_silent(self):
        """Also one that has sent its next request already: its connection has something to read, and it has not left."""
        for what, then, statuses in (("one request", b"", 1), ("and the next one behind it", b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", 2)):
            with self.subTest(what):
                engine = QuietEngine()
                client = self.ask(engine, then)
                time.sleep(1.6)  # three looks at the client
                self.assertFalse(engine.hung_up.is_set())
                engine.say(self.WHOLE)
                answer = b""
                while answer.count(b"HTTP/1.1 200") < statuses or not answer.endswith(b"}"):
                    piece = client.recv(65536)
                    self.assertTrue(piece, answer)
                    answer += piece
                self.assertIn(b"\r\n\r\n{}", answer)

    def test_an_engine_that_hangs_up_without_an_answer_is_a_502(self):
        engine = QuietEngine()
        client = self.ask(engine)
        engine.close()
        answer = b""
        while b"backend_unavailable" not in answer:  # the head and the body are two writes: one read may end between them
            piece = client.recv(65536)
            self.assertTrue(piece, answer)
            answer += piece
        self.assertTrue(answer.startswith(b"HTTP/1.1 502 "), answer)


class MediaRequestTest(ServerTest):
    """The body of a picture or clip job carries its reference images: up to 12 MB each, nine for the family with the most slots."""

    def test_the_images_of_a_job_are_read_whole(self):
        image = "data:image/jpeg;base64," + "A" * (3 << 20)
        params = {"prompt": "immagine 1 e immagine 2 su una spiaggia", "reference_images": [image, image, None, image]}
        with mock.patch.object(self.app.media, "submit", side_effect=lambda model_id, given: {"id": "j1", "same": given == params}) as submit:
            status, payload, _ = self.request("POST", "/api/media/jobs", {"model_id": "m", "params": params})
        self.assertEqual((status, payload), (202, {"job": {"id": "j1", "same": True}}))
        self.assertEqual(submit.call_args.args[0], "m")

    def test_the_limits_of_the_bodies(self):
        most = max(len(family.get("references") or ()) for family in media.FAMILIES.values()) * media.REFERENCE_MAX_BYTES * 4 // 3
        self.assertGreater(httpd.MAX_MEDIA_BODY, most)  # every slot of the family with the most, filled to the limit an image has
        for path, length in (("/api/media/jobs", httpd.MAX_MEDIA_BODY + 1), ("/api/classify", httpd.MAX_API_BODY + 1)):  # the other routes keep theirs
            answers, _ = helpers.raw_exchange(self.port, ("POST %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Length: %d\r\n\r\n" % (path, self.port, length)).encode())
            self.assertEqual([answer.split(b" ", 2)[1] for answer in answers], [b"413"], path)


class BenchApiTest(ServerTest):
    fake_args = ("--fake-chunks", "6", "--fake-chunk-delay-s", "0.01")

    def test_bench_job_and_records(self):
        status, payload, _ = self.request("POST", "/api/bench", {"suite": "quick"})
        self.assertEqual((status, self.error_code(payload)), (409, "no_engine"))
        model = self.register_dense()
        self.start_engine(model["id"])
        status, payload, _ = self.request("POST", "/api/bench", {"suite": "nope"})
        self.assertEqual((status, self.error_code(payload)), (400, "unknown_suite"))
        status, payload, _ = self.request("POST", "/api/bench", {"suite": "quick"})
        self.assertEqual(status, 202)
        self.assertEqual(payload["job"]["state"], "running")
        status, payload, _ = self.request("GET", "/v1/models")
        self.assertEqual((status, self.error_code(payload)), (409, "bench_running"))
        def job():
            return self.request("GET", "/api/bench/job")[1]["job"]

        self.assertTrue(helpers.wait_until(lambda: job()["state"] != "running", 30))
        job = job()
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(job["progress"]["done"], job["progress"]["total"])
        records = self.request("GET", "/api/bench")[1]["records"]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual((record["model_id"], record["engine"], record["suite"]), (model["id"], "llama-vulkan", "quick"))
        self.assertEqual(record["summary"]["decode_tok_s"]["n"], 3)
        self.assertEqual(record["hardware_key"], "AMD Radeon AI PRO R9700|gfx1201|32624 MiB|128 GiB")
        self.assertIn("-c", record["launch"]["argv"])
        self.assertEqual(record["conditions"]["warmup_runs"], 1)
        self.assertEqual(record["exceptions"], [])
        decision = self.request("GET", "/api/models")[1]["models"][0]["decision"]
        self.assertIsNotNone(decision["engines"]["llama-vulkan"]["measured"])


class SkippedTime:
    """A stand-in for the module `time` in one module: `sleep` passes at once, and what was set for a moment (`at`: seconds from the start) happens when the clock gets there."""

    time, strftime = staticmethod(time.time), staticmethod(time.strftime)

    def __init__(self):
        self.now, self.events = 0.0, []

    def at(self, moment: float, call, *args) -> None:
        self.events.append((moment, call, args))

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        while self.events and self.events[0][0] <= self.now:
            _, call, args = self.events.pop(0)
            call(*args)


class GpuReservationTest(ServerTest):
    """A client (overgear) reserves the GPU: the engine stops, loads wait, and the holder's jobs still run."""

    fake_args = ("--fake-chunks", "6", "--fake-chunk-delay-s", "0.01")

    def setUp(self):
        super().setUp()
        self.model_id = self.register_dense()["id"]
        self.start_engine(self.model_id)

    def reserve(self, **body):
        return self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "series s1", **body})

    def reservation(self):
        return self.request("GET", "/api/status")[1]["gpu_reservation"]

    def switch_in_background(self):
        """switch_model(self.model_id) on a thread; returns the event it sets when the model is ready and the errors it met."""
        started, errors = threading.Event(), []

        def run():
            try:
                self.app.switch_model(self.model_id)
            except httpd.ApiError as error:
                errors.append(error)
            started.set()

        threading.Thread(target=run, daemon=True).start()
        return started, errors

    def test_reserve_stops_engine_and_blocks_switch_until_release(self):
        rid = self.reserve()[1]["id"]
        self.assertEqual(self.request("GET", "/api/status")[1]["engine"]["state"], "stopped")
        started, errors = self.switch_in_background()
        time.sleep(1.5)
        self.assertFalse(started.is_set())
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": rid})[0], 204)
        self.assertTrue(started.wait(helpers.patient(20)))
        self.assertEqual(errors, [])
        self.assertEqual(self.supervisor.status()["state"], "ready")

    def test_reserve_answers_with_id_and_expiry_and_status_names_the_holder(self):
        before = time.time()
        status, payload, _ = self.reserve(ttl_s=60)
        self.assertEqual(status, 200)
        self.assertTrue(payload["id"])
        self.assertTrue(before + 59.9 < payload["expires"] < time.time() + 60.1, payload)  # sixty seconds from the grant, which came between the two looks at the clock
        view = self.reservation()
        self.assertEqual((view["by"], view["reason"]), ("overgear", "series s1"))
        self.assertNotIn(payload["id"], json.dumps(view))  # the id is the holder's, not every reader's

    def test_second_reserve_is_409(self):
        self.reserve()
        status, payload, _ = self.request("POST", "/api/gpu/reserve", {"by": "b", "reason": "y"})
        self.assertEqual((status, self.error_code(payload)), (409, "gpu_reserved"))

    def test_reserve_is_refused_while_a_job_runs(self):
        busy = ((mock.patch.object(self.app.media, "running_model", return_value="some-model"), "media_running"),
                (mock.patch.object(self.app.calibrator, "running", return_value=True), "bench_running"),
                (mock.patch.object(self.app.bench, "job", return_value={"state": "running"}), "bench_running"))
        for patch, code in busy:
            with patch:
                status, payload, _ = self.reserve()
            self.assertEqual((status, self.error_code(payload)), (409, code))
        self.assertIsNone(self.reservation())
        self.assertEqual(self.supervisor.status()["state"], "ready")  # a refused reserve leaves the engine alone

    def test_a_reserve_that_cannot_stop_the_engine_is_refused(self):
        with mock.patch.object(self.supervisor, "stop", return_value={"state": "stopping"}):
            status, payload, _ = self.reserve()
        self.assertEqual((status, self.error_code(payload)), (502, "stop_failed"))
        self.assertIsNone(self.reservation())

    def test_a_slow_stop_does_not_use_up_the_ttl(self):
        real_stop, seen, clock = self.supervisor.stop, [], SkippedTime()

        def slow_stop(**kwargs):
            clock.sleep(1.5)  # longer than the ttl: the reservation must stand until the engine is stopped
            seen.append(self.app.gpu_reservation())
            return real_stop(**kwargs)

        with mock.patch.object(httpd, "time", clock):
            with mock.patch.object(self.supervisor, "stop", side_effect=slow_stop):
                self.reserve(ttl_s=1)
            self.assertIsNotNone(seen[0])
            self.assertIsNotNone(self.reservation())  # and its ttl starts when the engine is stopped

    def test_reservation_expires(self):
        self.reserve(ttl_s=1)
        time.sleep(1.5)
        self.assertIsNone(self.reservation())

    def test_a_holder_that_runs_keeps_the_gpu_when_its_renewal_is_late(self):
        """The launcher that stalls under memory pressure (2026-12-18) answers a renewal after the ttl: the reservation of a holder that runs must not
        end there, or the next model that a request names loads at once, beside the measurement (it did, within a second)."""
        rid = self.reserve(ttl_s=1, pid=os.getpid())[1]["id"]
        started, errors = self.switch_in_background()  # the driver's next request
        time.sleep(2.2)  # twice the ttl without a renewal
        self.assertIsNotNone(self.reservation())
        self.assertFalse(started.is_set())
        self.assertEqual(self.supervisor.status()["state"], "stopped")
        self.assertEqual(self.request("POST", "/api/gpu/renew", {"id": rid})[0], 200)  # the late renewal is welcome
        self.assertIsNotNone(self.reservation())
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": rid})[0], 204)
        self.assertTrue(started.wait(helpers.patient(20)))
        self.assertEqual(errors, [])
        lines = self.log_lines()
        self.assertRegex(lines[1], r"^GPU reservation of overgear \(series s1\) is not renewed for 1 s: its holder \(process %d\) runs, so the GPU "
                                   r"stays reserved for up to 900 s more$" % os.getpid())
        self.assertRegex(lines[2], r"^GPU reservation of overgear \(series s1\) renewed again after \d+ s without a renewal$")

    def test_a_holder_that_runs_but_never_renews_loses_the_gpu_after_the_silent_limit(self):
        clock = SkippedTime()
        with mock.patch.object(httpd, "time", clock):
            self.reserve(ttl_s=60, pid=os.getpid())
            clock.sleep(60 + httpd.GPU_RESERVE_SILENT_S - 1)
            self.assertIsNotNone(self.reservation())  # past the ttl, inside the limit
            clock.sleep(1)
            self.assertIsNone(self.reservation())
        self.assertEqual(self.log_lines()[-1], "GPU reservation of overgear (series s1) expired: not renewed for 960 s")

    def test_a_holder_that_is_gone_ends_the_reservation_at_once_not_after_the_ttl(self):
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
        self.addCleanup(holder.kill)
        rid = self.reserve(ttl_s=3600, pid=holder.pid)[1]["id"]
        self.assertIsNotNone(self.reservation())
        holder.kill()
        holder.wait()
        self.assertIsNone(self.reservation())
        self.assertEqual(self.request("POST", "/api/gpu/renew", {"id": rid})[0], 404)
        self.assertEqual(self.log_lines()[-1], "GPU reservation of overgear (series s1) ended: its holder (process %d) is gone" % holder.pid)

    def test_a_holder_without_a_process_is_dropped_at_its_ttl_as_before(self):
        self.reserve(ttl_s=1)
        time.sleep(1.5)
        self.assertIsNone(self.reservation())
        self.assertEqual(self.log_lines()[-1], "GPU reservation of overgear (series s1) expired: not renewed for 1 s")

    def test_a_reserve_for_a_process_that_does_not_run_or_is_no_pid_is_400(self):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        for pid in (gone.pid, 0, -5, True, "12", 1.5):
            status, payload, _ = self.reserve(pid=pid)
            self.assertEqual((status, self.error_code(payload)), (400, "bad_request"), pid)
        self.assertIsNone(self.reservation())
        self.assertEqual(self.supervisor.status()["state"], "ready")

    def launcher_restarted(self):
        """A second launcher over the state of the first (the first one is not stopped: a crash leaves nothing to stop)."""
        log = io.StringIO()
        with contextlib.redirect_stderr(log):  # the launcher's log is the stderr it starts with: what it says while it starts is the first lines
            app = httpd.App(self.app.config, self.app.registry, self.app.benchdb, supervisor.Supervisor(self.app.config["state_dir"], helpers.patient(20), 2, 0.1),
                            self.app.adapters, lambda: self.hardware, gui_dir=self.gui)
            app.restore_reservation()  # as `firemine serve` does (cli.cmd_serve)
        app.log_stream = log
        return app

    def test_an_app_that_is_not_the_launcher_leaves_the_reservation_alone(self):
        """A local command (`firemine models`) and overgear make an App of their own for a decision: it is not the launcher, it says nothing of the reservation and deletes nothing."""
        self.reserve(ttl_s=60, pid=os.getpid())
        path = os.path.join(self.app.config["state_dir"], "run", "gpu-reservation.json")
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            app = httpd.App(self.app.config, self.app.registry, self.app.benchdb, None, self.app.adapters, lambda: self.hardware, gui_dir=self.gui)
        self.assertEqual((log.getvalue(), app.gpu_reservation()), ("", None))
        self.assertTrue(os.path.exists(path))

    def test_a_launcher_that_restarts_takes_up_the_reservation_of_a_holder_that_runs(self):
        """A reservation lives in the launcher's memory: one that restarts (a crash, an out-of-memory kill, the service's own restart) forgot it, and the
        first request of the driver loaded a model beside the holder's measurement."""
        rid = self.reserve(ttl_s=60, pid=os.getpid())[1]["id"]
        again = self.launcher_restarted()
        view = again.gpu_reservation()
        self.assertEqual((view["by"], view["reason"]), ("overgear", "series s1"))
        self.assertEqual(again.renew_gpu(rid)["id"], rid)  # the holder's id still renews it
        self.assertRegex(again.log_stream.getvalue(), r"GPU reservation of overgear \(series s1\) taken up again after a restart of the launcher: "
                                                      r"its holder \(process %d\) runs" % os.getpid())
        again.release_gpu(rid)
        self.assertIsNone(self.launcher_restarted().gpu_reservation())  # released: nothing is left to take up
        self.assertFalse(os.path.exists(os.path.join(self.app.config["state_dir"], "run", "gpu-reservation.json")))

    def test_a_reservation_whose_holder_is_gone_is_not_taken_up_after_a_restart(self):
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
        self.addCleanup(holder.kill)
        self.reserve(ttl_s=60, pid=holder.pid)
        holder.kill()
        holder.wait()
        self.assertIsNone(self.launcher_restarted().gpu_reservation())
        self.assertFalse(os.path.exists(os.path.join(self.app.config["state_dir"], "run", "gpu-reservation.json")))

    def test_a_holder_without_a_process_leaves_nothing_for_a_restart(self):
        self.reserve(ttl_s=60)
        self.assertFalse(os.path.exists(os.path.join(self.app.config["state_dir"], "run", "gpu-reservation.json")))

    def test_the_file_of_a_reservation_is_private_and_a_broken_one_is_dropped(self):
        self.reserve(ttl_s=60, pid=os.getpid())
        path = os.path.join(self.app.config["state_dir"], "run", "gpu-reservation.json")
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)  # it holds the id that renews the hold
        with open(path, "w") as stream:
            stream.write("{not json")
        self.assertIsNone(self.launcher_restarted().gpu_reservation())
        self.assertFalse(os.path.exists(path))

    def test_renew_extends_by_the_ttl(self):
        clock = SkippedTime()
        with mock.patch.object(httpd, "time", clock):
            rid = self.reserve(ttl_s=2)[1]["id"]
            for _ in range(2):
                clock.sleep(1.2)
                status, payload, _ = self.request("POST", "/api/gpu/renew", {"id": rid})
                self.assertEqual((status, payload["id"]), (200, rid))
            self.assertIsNotNone(self.reservation())  # 2.4 s after a 2 s reservation: only the renewals kept it

    def test_unknown_or_expired_ids_are_404(self):
        self.assertEqual(self.error_code(self.request("POST", "/api/gpu/renew", {"id": "nope"})[1]), "unknown_reservation")
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": "nope"})[0], 404)
        rid = self.reserve(ttl_s=1)[1]["id"]
        time.sleep(1.5)
        self.assertEqual(self.request("POST", "/api/gpu/renew", {"id": rid})[0], 404)
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": rid})[0], 404)

    def test_bad_bodies_are_400(self):
        for body in ({"reason": "x"}, {"by": "", "reason": "x"}, {"by": "a", "reason": 3}, {"by": "a", "reason": "x", "ttl_s": 0},
                     {"by": "a", "reason": "x", "ttl_s": True}, {"by": "a", "reason": "x", "ttl_s": 10 ** 6}):
            status, payload, _ = self.request("POST", "/api/gpu/reserve", body)
            self.assertEqual((status, self.error_code(payload)), (400, "bad_request"), body)
        self.assertEqual(self.request("POST", "/api/gpu/release", {})[0], 400)
        self.assertIsNone(self.reservation())

    def test_switch_model_waits_for_a_reservation_for_as_long_as_it_stands_not_for_the_start_timeout(self):
        rid = self.reserve()[1]["id"]
        self.app.config["engine_start_timeout_s"] = 1.0  # a hold may last two hours: this is the wait of a benchmark, not of a hold
        started, errors = self.switch_in_background()
        time.sleep(2.5)
        self.assertFalse(started.is_set())
        self.request("POST", "/api/gpu/release", {"id": rid})
        self.assertTrue(started.wait(helpers.patient(20)))
        self.assertEqual(errors, [])

    def test_a_model_that_the_holder_began_before_it_let_the_card_go_is_not_begun_again(self):
        """overgear's `adopt` starts its model while it holds the card, and lets go at once: both can happen while a request that waits looks at what keeps the card."""
        self.supervisor.stop(wait=True)
        look, begun = self.app._gpu_busy, []

        def meanwhile():
            if not begun:
                begun.append(self.app.start_engine(self.model_id, None, {})["pid"])
            return look()

        with mock.patch.object(self.app, "_gpu_busy", side_effect=meanwhile):
            self.app.switch_model(self.model_id)
        status = self.supervisor.status()
        self.assertEqual((status["state"], [status["pid"]]), ("ready", begun))

    def test_switch_model_gives_up_with_503_after_the_longest_hold(self):
        self.reserve()
        with mock.patch.object(httpd, "GPU_RESERVE_WAIT_MAX_S", 1.2):
            started, errors = self.switch_in_background()
            self.assertTrue(started.wait(helpers.patient(20)))
        self.assertEqual([(e.status, e.code) for e in errors], [(503, "gpu_reserved")])

    def waited_for(self, *spans):
        """What `switch_model` gives, (seconds, None) or (None, the code of its refusal), when what keeps the GPU is, one after the other with no moment between them, `spans`:
        (seconds, "hold") for a reservation of its own, (seconds, "job") for a calibration of its own. The clock is httpd's alone: hours pass in no time."""
        clock, held = SkippedTime(), {"job": None}

        def begins(number, kind):
            self.app._reservation = None if kind != "hold" else {"id": "h%d" % number, "by": "overgear", "reason": "series s1", "ttl_s": 60, "since": 0.0, "pid": None,
                                                                 "pid_start": None, "late": False, "granted": 0.0, "deadline": float("inf")}
            held["job"] = {"id": "c%d" % number, "state": "running"} if kind == "job" else None

        at = 0.0
        for number, (seconds, kind) in enumerate([*spans, (0.0, None)]):
            clock.at(at, begins, number, kind)
            at += seconds
        clock.sleep(0)
        self.supervisor.stop(wait=True)
        with mock.patch.object(httpd, "time", clock), mock.patch.object(httpd, "GPU_WAIT_POLL_S", 10.0), mock.patch.object(self.app, "_load_model"), \
                mock.patch.object(self.app.calibrator, "running", side_effect=lambda: held["job"] is not None), \
                mock.patch.object(self.app.calibrator, "job", side_effect=lambda: held["job"]):
            try:
                return self.app.switch_model(self.model_id), None
            except httpd.ApiError as error:
                self.assertEqual(error.status, 503)
                return None, error.code
            finally:
                self.app._reservation = None

    def test_every_hold_and_every_job_has_the_whole_wait(self):
        """overgear releases a hold and makes the next one in the same second, and a calibration may follow a hold: the limit is of what the request waits for, not of all it has waited for. A request sent
        at the start of a chain of holds of eleven minutes got a 503 after 7,800 s, which no hold came near."""
        self.assertEqual(self.waited_for((7200, "hold"), (7200, "hold"), (7200, "hold")), (21600.0, None))
        self.assertEqual(self.waited_for((2000, "hold"), (1700, "job"), (1700, "job"), (7200, "hold")), (12600.0, None))
        self.assertEqual(self.waited_for((8000, "hold")), (None, "gpu_reserved"))  # one that stands past the longest hold
        self.assertEqual(self.waited_for((2000, "hold"), (1900, "job")), (None, "bench_running"))  # past engine_start_timeout_s, 1800 s

    def test_switch_model_gives_up_with_503_after_the_start_timeout_while_a_benchmark_runs(self):
        self.supervisor.stop(wait=True)
        self.app.config["engine_start_timeout_s"] = 1.2
        with mock.patch.object(self.app.calibrator, "running", return_value=True):
            started, errors = self.switch_in_background()
            self.assertTrue(started.wait(helpers.patient(20)))
        self.assertEqual([(e.status, e.code) for e in errors], [(503, "bench_running")])

    def test_switch_model_waits_for_a_calibration_instead_of_failing(self):
        self.supervisor.stop(wait=True)
        busy = [True]
        with mock.patch.object(self.app.calibrator, "running", side_effect=lambda: busy[0]):
            started, errors = self.switch_in_background()
            time.sleep(1.5)
            self.assertFalse(started.is_set())
            busy[0] = False
            self.assertTrue(started.wait(helpers.patient(20)))
        self.assertEqual(errors, [])

    def test_a_v1_request_waits_during_a_reservation_and_is_served_after(self):
        rid = self.reserve()[1]["id"]
        answers = []
        body = {"model": self.model_id, "messages": [{"role": "user", "content": "hi"}]}
        thread = threading.Thread(target=lambda: answers.append(self.request("POST", "/v1/chat/completions", body)[0]), daemon=True)
        thread.start()
        time.sleep(1.5)
        self.assertEqual(answers, [])
        self.request("POST", "/api/gpu/release", {"id": rid})
        thread.join(helpers.patient(20))
        self.assertEqual(answers, [200])

    # ---- what the launcher writes to its log (App.log)

    def test_the_launcher_log_says_who_reserved_what_it_stopped_and_how_long_it_held(self):
        asked = time.monotonic()
        rid = self.reserve()[1]["id"]
        self.assertRegex(self.log_lines()[-1], r"^GPU reserved by overgear \(series s1\): /v1 requests: 0 drained in \d+\.\d s, 0 cut; "
                         r"engine stopped: %s on llama-vulkan$" % re.escape(self.model_id))
        self.assertEqual(len(self.log_lines()), 1)
        self.request("POST", "/api/gpu/renew", {"id": rid})
        self.assertEqual(len(self.log_lines()), 1)  # a renewal is not an event
        time.sleep(0.6)
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": rid})[0], 204)
        lines = self.log_lines()
        self.assertEqual(len(lines), 2)
        held = float(re.fullmatch(r"GPU released by overgear \(series s1\): held (\d+\.\d) s", lines[1]).group(1))
        self.assertGreaterEqual(held, 0.6)
        self.assertLessEqual(held, time.monotonic() - asked + 0.1)  # from the grant, and the log has tenths of a second

    def test_a_reservation_with_no_engine_running_says_none_stopped(self):
        self.supervisor.stop(wait=True)
        self.reserve()
        self.assertTrue(self.log_lines()[-1].endswith("engine stopped: none"), self.log_lines())

    def test_a_refused_reserve_writes_nothing(self):
        self.reserve()
        self.assertEqual(self.reserve()[0], 409)
        with mock.patch.object(self.app.calibrator, "running", return_value=True):
            self.assertEqual(self.reserve()[0], 409)
        self.assertEqual(len(self.log_lines()), 1)

    def test_a_reserve_that_cannot_stop_the_engine_writes_nothing(self):
        with mock.patch.object(self.supervisor, "stop", return_value={"state": "stopping"}):
            self.assertEqual(self.reserve()[0], 502)
        self.assertEqual(self.log_lines(), [])

    def test_the_launcher_log_says_once_that_a_reservation_expired(self):
        rid = self.reserve(ttl_s=1)[1]["id"]
        time.sleep(1.5)
        for _ in range(3):
            self.reservation()  # every look at the status finds it gone, only the first one drops it
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": rid})[0], 404)
        self.assertEqual(self.log_lines()[1:], ["GPU reservation of overgear (series s1) expired: not renewed for 1 s"])

    def test_a_log_line_is_one_line_whatever_the_reason(self):
        self.reserve(reason="series\ns1\tof  x")
        lines = self.log_stream.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIn("GPU reserved by overgear (series s1 of x): ", lines[0])

    def test_a_log_that_cannot_be_written_does_not_fail_the_reservation(self):
        self.log_stream.close()
        rid = self.reserve()[1]["id"]
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": rid})[0], 204)

    def test_the_launcher_log_says_how_a_model_that_waited_for_a_reservation_loaded(self):
        rid = self.reserve()[1]["id"]
        started, errors = self.switch_in_background()
        time.sleep(1.5)
        self.assertEqual(len(self.log_lines()), 1)  # a request that waits writes nothing until it is let in
        self.request("POST", "/api/gpu/release", {"id": rid})
        self.assertTrue(started.wait(helpers.patient(20)))
        self.assertEqual(errors, [])
        waited, ready = [float(x) for x in re.fullmatch(
            r"load of %s on llama-vulkan: waited (\d+\.\d) s for the GPU \(gpu_reserved\), ready after (\d+\.\d) s"
            % re.escape(self.model_id), self.log_lines()[-1]).groups()]
        self.assertGreaterEqual(waited, 1.4)
        self.assertGreater(ready, 0)

    def test_the_launcher_log_says_a_load_that_waited_for_nothing_without_a_wait_and_not_the_fast_path(self):
        self.app.switch_model(self.model_id)  # already ready
        self.assertEqual(self.log_lines(), [])
        self.supervisor.stop(wait=True)
        self.assertEqual(self.app.switch_model(self.model_id), 0.0)
        self.assertEqual(len(self.log_lines()), 1)
        self.assertRegex(self.log_lines()[0], r"^load of %s on llama-vulkan: ready after \d+\.\d s$" % re.escape(self.model_id))
        self.app.switch_model(self.model_id)
        self.assertEqual(len(self.log_lines()), 1)

    def test_the_launcher_log_says_how_a_load_failed(self):
        self.supervisor.stop(wait=True)
        refusal = httpd.ApiError(400, "engine_not_runnable", "llama-vulkan cannot run it:\nno GPU")
        with mock.patch.object(self.app, "start_engine", side_effect=refusal):
            with self.assertRaises(httpd.ApiError):
                self.app.switch_model(self.model_id)
        self.assertRegex(self.log_lines()[-1], r"^load of %s: failed after \d+\.\d s: llama-vulkan cannot run it: no GPU$"
                         % re.escape(self.model_id))
        with mock.patch.object(self.app, "start_engine", return_value={"engine": "llama-vulkan"}), \
                mock.patch.object(self.supervisor, "wait_for", return_value=True):
            with self.assertRaises(httpd.ApiError) as caught:
                self.app.switch_model(self.model_id)
        self.assertEqual(caught.exception.code, "launch_failed")
        self.assertRegex(self.log_lines()[-1], r"^load of %s on llama-vulkan: failed after \d+\.\d s: %s did not load: "
                         % (re.escape(self.model_id), re.escape(self.model_id)))

    def test_the_launcher_log_says_a_load_that_waited_for_a_benchmark(self):
        self.supervisor.stop(wait=True)
        busy = [True]
        with mock.patch.object(self.app.calibrator, "running", side_effect=lambda: busy[0]):
            started, errors = self.switch_in_background()
            time.sleep(1.2)
            busy[0] = False
            self.assertTrue(started.wait(helpers.patient(20)))
        self.assertRegex(self.log_lines()[-1], r"^load of %s on llama-vulkan: waited \d+\.\d s for the GPU \(bench_running\), ready after "
                         % re.escape(self.model_id))

    def test_the_launcher_log_says_a_v1_request_that_waited_for_a_reservation_once_it_is_let_in(self):
        body = {"model": self.model_id, "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.request("POST", "/v1/chat/completions", body)[0], 200)
        self.assertEqual(self.log_lines(), [])  # served at once: nothing to say
        rid = self.reserve()[1]["id"]
        answers = []
        thread = threading.Thread(target=lambda: answers.append(self.request("POST", "/v1/chat/completions", body)[0]), daemon=True)
        thread.start()
        time.sleep(1.5)
        self.assertEqual(len(self.log_lines()), 1)  # only the reservation: the request is still waiting
        self.request("POST", "/api/gpu/release", {"id": rid})
        thread.join(helpers.patient(20))
        self.assertEqual(answers, [200])
        load, let_in = self.log_lines()[-2:]
        self.assertRegex(load, r"^load of %s on llama-vulkan: waited " % re.escape(self.model_id))
        waited = float(re.fullmatch(r"/v1 request for %s let in after waiting (\d+\.\d) s for the GPU" % re.escape(self.model_id),
                                    let_in).group(1))
        self.assertGreaterEqual(waited, 1.4)

    def test_a_request_that_finds_the_reservation_after_its_model_is_ready_says_how_long_it_waited_here(self):
        started, looks = threading.Event(), []

        def request():
            with mock.patch.object(self.app, "ensure_model", side_effect=lambda *args: looks.append(args) or 0.0), mock.patch.object(httpd, "GPU_WAIT_POLL_S", 0.05):
                with self.app.serving(self.model_id):
                    started.set()

        rid = self.reserve()[1]["id"]
        thread = threading.Thread(target=request, daemon=True)
        thread.start()
        self.assertTrue(helpers.wait_until(lambda: len(looks) > 5, 20))
        self.assertFalse(started.is_set())
        self.request("POST", "/api/gpu/release", {"id": rid})
        thread.join(helpers.patient(20))
        self.assertTrue(started.is_set())
        waited = float(re.fullmatch(r"/v1 request for %s let in after waiting (\d+\.\d+) s for the GPU" % re.escape(self.model_id),
                                    self.log_lines()[-1]).group(1))
        self.assertAlmostEqual(waited, 0.05 * (len(looks) - 1), delta=0.06)  # it looks every GPU_WAIT_POLL_S, and the log has tenths of a second

    def test_a_log_line_that_fails_in_a_way_nobody_expected_leaves_no_request_counted(self):
        with mock.patch.object(self.app, "ensure_model", return_value=0.5), \
                mock.patch.object(self.app, "log", side_effect=AttributeError("no log stream")):  # not an OSError or a ValueError
            with self.assertRaises(AttributeError):
                with self.app.serving(self.model_id):
                    self.fail("the request was let in")
        self.assertEqual(self.app._inflight, 0)  # a reservation would wait the whole drain time for a request that is gone

    def test_other_launcher_jobs_need_the_holders_id(self):
        rid = self.reserve()[1]["id"]
        for path, body in (("/api/engine/start", {"model_id": self.model_id}), ("/api/bench", {"suite": "quick"}),
                           ("/api/calibrate", {"model_id": self.model_id, "start": False})):
            status, payload, _ = self.request("POST", path, body)
            self.assertEqual((status, self.error_code(payload)), (409, "gpu_reserved"), path)
            status, payload, _ = self.request("POST", path, {**body, "reservation": "someone-else"})
            self.assertEqual((status, self.error_code(payload)), (409, "gpu_reserved"), path)
        self.assertEqual(self.supervisor.status()["state"], "stopped")
        self.request("POST", "/api/gpu/release", {"id": rid})
        status, payload, _ = self.request("POST", "/api/bench", {"suite": "quick", "reservation": rid})
        self.assertEqual((status, self.error_code(payload)), (404, "unknown_reservation"))  # an id that stands for nothing

    def test_a_calibration_runs_under_the_holders_id_and_leaves_the_engine_stopped(self):
        rid = self.reserve()[1]["id"]
        status, payload, _ = self.request("POST", "/api/calibrate", {"model_id": self.model_id, "reservation": rid})
        self.assertEqual((status, self.error_code(payload)), (400, "bad_request"))  # start defaults to true: not under a reservation
        status, payload, _ = self.request("POST", "/api/calibrate", {"model_id": self.model_id, "start": False, "reservation": rid})
        self.assertEqual(status, 202, payload)
        self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/calibrate/job")[1]["job"]["state"] != "running", 60))
        job = self.request("GET", "/api/calibrate/job")[1]["job"]
        self.assertEqual((job["state"], [step["state"] for step in job["engines"]]), ("done", ["measured"]), job)
        self.assertEqual(self.supervisor.status()["state"], "stopped")
        self.assertIsNotNone(self.reservation())

    def test_an_engine_and_a_bench_run_under_the_holders_id(self):
        rid = self.reserve()[1]["id"]
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": self.model_id, "reservation": rid})
        self.assertEqual(status, 202, payload)
        self.assertTrue(self.supervisor.wait_for(("ready", "failed"), helpers.patient(20)))
        status, payload, _ = self.request("POST", "/api/bench", {"suite": "quick", "reservation": rid})
        self.assertEqual(status, 202, payload)
        self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/bench/job")[1]["job"]["state"] != "running", 60))
        self.assertEqual(self.request("GET", "/api/bench/job")[1]["job"]["state"], "done")
        self.assertIsNotNone(self.reservation())


class CalibrationRouteTest(ServerTest):
    """`start` of `POST /api/calibrate`: whether to start the engine that is chosen, or, as an object, the start to measure in the place of the model's own (test_calibrate.py says what comes of it)."""

    fake_args = ("--fake-chunks", "3", "--fake-chunk-delay-s", "0.01")
    START = {"engine": "llama-vulkan", "options": {"max_context": 8192}}

    def setUp(self):
        super().setUp()
        self.model_id = self.register_dense()["id"]

    def calibrate(self, **body):
        return self.request("POST", "/api/calibrate", {"model_id": self.model_id, **body})[:2]

    def test_it_is_a_boolean_or_the_start_to_measure(self):
        given = {**self.START, "config_patch": None}  # the job and the record say the three keys, whichever the request had
        for start, said, then_start, state in ((False, None, False, "stopped"), (self.START, given, False, "stopped"), ({**given}, given, False, "stopped"), (True, None, True, "ready")):
            with self.subTest(start=start):
                status, payload = self.calibrate(start=start)
                self.assertEqual((status, payload["job"].get("start"), payload["job"]["then_start"]), (202, said, then_start), payload)
                self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/calibrate/job")[1]["job"]["state"] != "running", 60))
                job = self.request("GET", "/api/calibrate/job")[1]["job"]
                self.assertEqual((job["state"], job["start"]), ("done", said), job)
                self.assertTrue(self.supervisor.wait_for((state,), helpers.patient(20)), self.supervisor.status())
        records = self.request("GET", "/api/bench")[1]["records"]  # the page's list of the benchmarks, a history: it has those of a given start too, which name it
        self.assertEqual([record["launch"].get("start") for record in reversed(records)], [None, given, given])  # the last calibration measured nothing: the engine has its measurement

    def test_what_is_neither_is_refused(self):
        for start in ("yes", 1, 0, None, [], ["llama-vulkan"]):
            with self.subTest(start=start):
                status, payload = self.calibrate(start=start)
                self.assertEqual((status, self.error_code(payload)), (400, "bad_request"), payload)
        for beside in ({"force": True}, {"force": False}, {"engines": ["llama-vulkan"]}):  # the start is always measured, and names its engine
            with self.subTest(beside=beside):
                status, payload = self.calibrate(start=self.START, **beside)
                self.assertEqual((status, self.error_code(payload)), (400, "bad_request"), payload)
        self.assertIsNone(self.app.calibrator.job())

    def test_an_object_that_is_no_start_is_refused_with_what_one_is(self):
        for start in ({}, {"engine": "llama-vulkan"}, {**self.START, "engine": 1}, {**self.START, "options": []}, {**self.START, "config_patch": []}, {**self.START, "env": {}}):
            with self.subTest(start=start):
                status, payload = self.calibrate(start=start)
                self.assertEqual((status, self.error_code(payload)), (400, "invalid_start"), payload)
                self.assertIn('a start is {"engine": str, "options": object, "config_patch"?: object or null}', payload["error"]["message"])
        status, payload = self.calibrate(model_id="nobody", start=self.START)
        self.assertEqual((status, self.error_code(payload)), (404, "unknown_model"), payload)  # as for every start
        self.assertIsNone(self.app.calibrator.job())

    def test_a_start_to_measure_runs_under_a_reservation(self):
        """It starts nothing after it, as a calibration with `start` false."""
        rid = self.app.reserve_gpu("a test", "a start is measured", 600)["id"]
        self.assertEqual((self.calibrate(start=self.START)[0], self.calibrate(start=self.START, reservation=rid)[0]), (409, 202))
        self.assertTrue(helpers.wait_until(lambda: not self.app.calibrator.running(), 60))
        self.assertEqual((self.app.calibrator.job()["state"], self.supervisor.status()["state"]), ("done", "stopped"))
        self.app.release_gpu(rid)


class HeldCardTest(ServerTest):
    """While a program holds the GPU, its engine fills the card and the RAM. A model is judged as if that engine were gone, because that is the machine a request for the model gets: it waits for the end of
    the reservation. Judged on the card as it is, Mistral 5 Nano was "not runnable" during a series: `firemine claude` refused it, the pages and opencode's list lost it."""

    def setUp(self):
        super().setUp()
        self.app.adapters = {"strata-nemochonk": helpers.nemochonk_adapter(self.dir)}
        self.hardware = self.machine(40, 56 * 1024)
        status, payload, _ = self.request("POST", "/api/models", {"path": fixtures.nemochonk_gguf(self.dir)})
        self.assertEqual((status, payload["model"]["decision"]["choice"]), (201, "strata-nemochonk"), payload)
        self.model = payload["model"]["id"]
        self.free = self.request("GET", "/api/models")[1]  # what the launcher says of it with the card free
        self.held = {}  # pid -> (MiB of VRAM, MiB of RAM) that the process and its children hold
        for name, place in (("process_vram_mib", 0), ("process_ram_mib", 1)):
            patch = mock.patch.object(httpd.hardware_module, name, side_effect=lambda pid, *args, place=place, **kwargs: self.held.get(pid, (0, 0))[place])
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def machine(vram_used_mib, ram_available_mib):
        return fixtures.fake_hardware(vram_mib=24560, ram_available_mib=ram_available_mib, vram_used_mib=vram_used_mib)

    def reserve(self, **holder):
        status, payload, _ = self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "series s1", **holder})
        self.assertEqual(status, 200, payload)
        return payload["id"]

    def offered(self):
        """The models that `firemine claude`, the page of Claude Code and opencode choose from."""
        return list(self.request("GET", "/api/opencode")[1]["entry"]["models"])

    def test_a_model_is_judged_as_if_the_engine_of_the_holder_were_gone(self):
        rid = self.reserve(pid=os.getpid())
        self.hardware = self.machine(24200, 8 * 1024)  # the holder's arm runs: 24,160 MiB of the card and 48 GiB of RAM
        self.held[os.getpid()] = (24160, 48 * 1024)
        self.assertEqual(self.request("GET", "/api/models")[1], self.free)
        self.assertEqual(self.offered(), [self.model])
        self.assertIsNone(self.request("GET", "/api/hardware")[1]["engine_ram_mib"])  # the machine's readings are shown as they are
        self.assertEqual(self.request("GET", "/api/hardware")[1]["gpus"][0]["vram_used_mib"], 24200)
        # the hold ends: what fills the card now is some other program, and counts
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": rid})[0], 204)
        self.assertIsNone(self.request("GET", "/api/models")[1]["models"][0]["decision"]["choice"])
        self.assertEqual(self.offered(), [])

    def test_a_holder_that_named_no_process_leaves_the_cards_use_unknown(self):
        """A `curl` holds the GPU: which part of the card's memory is its engine's cannot be told, so none of it is taken for the desktop's."""
        self.reserve()
        self.hardware = self.machine(24200, 56 * 1024)
        self.assertEqual(self.offered(), [self.model])
        self.assertIsNone(self.app.decision_hardware()["gpus"][0]["vram_used_mib"])

    def test_an_engine_the_launcher_runs_for_the_holder_is_taken_off_too(self):
        self.reserve(pid=os.getpid())
        self.hardware = self.machine(24200, 8 * 1024)
        self.held.update({4242: (10000, 28 * 1024), os.getpid(): (14160, 20 * 1024)})
        with mock.patch.object(self.supervisor, "status", return_value={**self.supervisor.status(), "pid": 4242}):
            reading = self.app.decision_hardware()
        self.assertEqual((reading["gpus"][0]["vram_used_mib"], reading["ram_available_mib"]), (40, 56 * 1024))


class CardRoomTest(ServerTest):
    """A start that the card has room for only without what other programs hold of it and do not use: that is moved off first (`cardroom.Room`, made up here: `left` is what the programs hold after it, in MiB)."""

    TOTAL, DESKTOP = 2560, 1500

    def setUp(self):
        super().setUp()
        self.app.root = fixtures.fake_sysfs(os.path.join(self.dir, "machine"))  # no program of this PC is looked at
        held = mock.patch.object(httpd.hardware_module, "card_holders", side_effect=lambda *args: [{"name": "code", "vram_mib": self.hardware["gpus"][0]["vram_used_mib"]}])
        held.start()
        self.addCleanup(held.stop)
        self.hardware = self.machine(0)
        self.model = self.request("POST", "/api/models", {"path": fixtures.swa_gguf(self.dir)})[1]["model"]["id"]  # a file of a few megabytes: the context takes the card
        self.whole = self.context()
        self.hardware = self.machine(self.DESKTOP)
        self.made, self.left, self.done, self.meanwhile = [], 100, True, lambda: None
        self.app.room = self

    def machine(self, vram_used_mib):
        return fixtures.fake_hardware(vram_mib=self.TOTAL, vram_used_mib=vram_used_mib)

    def make(self, pci):
        self.made.append(pci)
        self.meanwhile()
        self.hardware = self.machine(self.left)
        return {"done": self.done, "before_mib": self.DESKTOP, "after_mib": self.left, "seconds": 3.1, "ended": "what is left is in use"}

    def row(self):
        return self.request("GET", "/api/models")[1]["models"][0]["decision"]["engines"]["llama-vulkan"]

    def context(self):
        return self.row()["config"].get("max_context")

    def start(self, **options):
        status, payload, _ = self.request("POST", "/api/engine/start", {"model_id": self.model, "options": options})
        if status == 202:
            self.assertTrue(self.supervisor.wait_for(("ready", "failed"), helpers.patient(20)))
            argv = self.supervisor.status()["argv"]
            return status, int(argv[argv.index("-c") + 1])
        return status, payload["error"]

    def test_a_start_that_needs_the_room_has_it_made_and_begins_whole(self):
        self.assertIn("makes_room", [warning["code"] for warning in self.row()["warnings"]])
        self.assertEqual((self.context(), self.made), (self.whole, []))  # a look moves nothing
        self.assertEqual(self.start(), (202, self.whole))
        self.assertEqual(self.made, ["0000:03:00.0"])
        self.assertIn("room on the card for %s: 1500 MiB in use before, 100 after, in 3.1 s (what is left is in use)" % self.model, self.log_lines())

    def test_a_start_that_has_its_room_touches_nothing(self):
        self.hardware = self.machine(100)
        self.assertEqual(self.start(), (202, self.whole))
        self.assertEqual(self.made, [])

    def test_what_is_in_use_is_not_counted_the_second_time(self):
        self.left = self.DESKTOP
        for done, words in ((True, "other programs use 1500 MiB of the card (the most: code 1500 MiB), and what they did not use was moved to the PC's memory"), (False, "other programs hold 1500 MiB of the card (the most: code 1500 MiB)")):
            self.done = done
            status, error = self.start(max_context=self.whole)
            self.assertEqual(status, 400, error)
            self.assertIn(words + ";", error["message"])
        self.assertEqual((len(self.made), self.supervisor.status()["state"]), (2, "stopped"))

    def test_a_calibration_that_finds_the_card_in_use_records_no_failure_of_the_engine(self):
        def measured():
            self.app.calibrate(self.model, False, True)
            helpers.wait_until(lambda: self.app.calibrator.job()["state"] != "running")
            return self.app.calibrator.job()["engines"][0]["state"], self.app.calibrator.failures(self.model, self.app.hardware_key(self.hardware))
        self.left = self.DESKTOP
        self.assertEqual(measured(), ("failed", {}))
        self.left = 100
        self.assertEqual(measured(), ("measured", {}))

    def test_an_app_that_makes_no_room_counts_it_as_taken(self):
        self.app.room = None
        self.assertNotIn("makes_room", [warning["code"] for warning in self.row()["warnings"]])
        self.assertEqual(self.start(max_context=self.whole)[0], 400)

    def test_an_adopted_start_says_that_it_makes_room(self):
        self.app.registry.set_start(self.model, {"engine": "llama-vulkan", "options": {"max_context": self.whole}, "config_patch": None})
        start = lambda: self.request("GET", "/api/models")[1]["models"][0]["start"]  # noqa: E731
        self.assertEqual(start(), {"engine": "llama-vulkan", "max_context": self.whole, "makes_room": True})
        self.hardware = self.machine(100)
        self.assertEqual(start(), {"engine": "llama-vulkan", "max_context": self.whole})

    def test_no_room_is_made_beside_an_engine(self):
        other = self.request("POST", "/api/models", {"path": fixtures.small_gguf(self.dir)})[1]["model"]["id"]
        self.hardware = self.machine(100)
        self.start_engine(other)
        self.hardware = self.machine(self.DESKTOP)
        with mock.patch.object(httpd.hardware_module, "process_vram_mib", return_value=0):
            status, error = self.start()
        self.assertEqual((status, error["code"], self.made), (409, "engine_busy", []))

    def test_a_reservation_that_comes_meanwhile_has_the_card(self):
        self.meanwhile = lambda: self.app.reserve_gpu("overgear", "series s1", 60)
        status, error = self.start()
        self.assertEqual((status, error["code"], self.supervisor.status()["state"]), (409, "gpu_reserved", "stopped"))

    def test_a_card_that_does_not_answer_the_helper_starts_nothing(self):
        def hangs():
            raise httpd.cardroom.Stuck("process 4242 hangs in the driver")
        self.meanwhile = hangs
        status, error = self.start()
        self.assertEqual((status, error["code"], error["message"]), (503, "card_stuck", supervisor.CARD_STUCK))
        self.assertIn("room on the card for %s: process 4242 hangs in the driver" % self.model, self.log_lines())


class GpuReservationDrainTest(ServerTest):
    """A /v1 stream in flight is not cut by a reservation: the reservation waits for it, and a request that comes meanwhile waits for
    the end of the reservation (the driver of overgear reserves while its own request is still being answered)."""

    @property
    def fake_args(self):  # a stream of about 3 s, or one that stops after its first chunk while the file is there
        return ("--fake-chunks", "10", "--fake-chunk-delay-s", "0.3", "--fake-hold-file", os.path.join(self.dir, "held"))

    def setUp(self):
        super().setUp()
        self.model_id = self.register_dense()["id"]
        self.start_engine(self.model_id)

    def stream_in_background(self):
        """A streamed /v1 request on a thread, once its first event is here: (the thread, the results). `results` gets (events received,
        whether [DONE] came, the time it ended)."""
        results, events = [], []

        def run():
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=helpers.patient(20))
            body = json.dumps({"model": self.model_id, "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            try:
                connection.request("POST", "/v1/chat/completions", body=body,
                                   headers={"Host": "127.0.0.1:%d" % self.port, "Content-Type": "application/json"})
                response = connection.getresponse()
                while True:
                    line = response.readline()
                    if not line:
                        break
                    if line.startswith(b"data:"):
                        events.append(line[5:].strip())
            except (OSError, http.client.HTTPException):
                pass  # cut: the events received so far are the result
            finally:
                connection.close()
            results.append((len(events), bool(events) and events[-1] == b"[DONE]", time.monotonic()))

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.assertTrue(helpers.wait_until(lambda: events or results, 20))
        return thread, results

    def reserve_in_background(self):
        """POST /api/gpu/reserve on a thread: (the thread, the results). `results` gets (status, payload, the time it answered)."""
        results = []

        def run():
            status, payload, _ = self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "series s1"})
            results.append((status, payload, time.monotonic()))

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, results

    def test_a_stream_in_flight_finishes_before_the_engine_stops_and_the_next_request_waits(self):
        stream, streamed = self.stream_in_background()
        reserving, reserved = self.reserve_in_background()
        self.assertTrue(helpers.wait_until(lambda: self.app._reservation, 20))
        self.assertEqual(reserved, [])  # the reservation waits for the stream
        self.assertEqual(self.supervisor.status()["state"], "ready")
        answers = []
        body = {"model": self.model_id, "messages": [{"role": "user", "content": "again"}]}
        follower = threading.Thread(target=lambda: answers.append((self.request("POST", "/v1/chat/completions", body)[0], time.monotonic())),
                                    daemon=True)
        follower.start()  # a request that begins once the reservation stands waits, instead of being served by the engine to be stopped
        stream.join(helpers.patient(20))
        reserving.join(helpers.patient(20))
        self.assertEqual(streamed[0][:2], (12, True))  # 10 chunks, the finish chunk and [DONE]: nothing was cut
        self.assertEqual(reserved[0][0], 200)
        self.assertGreaterEqual(reserved[0][2], streamed[0][2])  # the engine was stopped after the stream ended
        self.assertEqual(self.supervisor.status()["state"], "stopped")
        time.sleep(1.5)
        self.assertEqual(answers, [])  # held while the reservation stands
        self.request("POST", "/api/gpu/release", {"id": reserved[0][1]["id"]})
        follower.join(helpers.patient(20))
        self.assertEqual([status for status, _ in answers], [200])  # loaded again and served
        self.assertEqual(self.supervisor.status()["state"], "ready")
        reserved, released, load, let_in = self.log_lines()  # the launcher's log tells the whole hand-over, in this order
        drained = re.fullmatch(r"GPU reserved by overgear \(series s1\): /v1 requests: 1 drained in (\d+\.\d) s, 0 cut; "
                               r"engine stopped: %s on llama-vulkan" % re.escape(self.model_id), reserved)
        self.assertGreaterEqual(float(drained.group(1)), 1.0)  # the reservation waited for the rest of the stream
        self.assertRegex(released, r"^GPU released by overgear \(series s1\): held \d+\.\d s$")
        self.assertRegex(load, r"^load of %s on llama-vulkan: waited \d+\.\d s for the GPU \(gpu_reserved\), ready after " % re.escape(self.model_id))
        self.assertRegex(let_in, r"^/v1 request for %s let in after waiting \d+\.\d s for the GPU$" % re.escape(self.model_id))

    def test_a_program_that_is_done_with_a_model_cuts_nobodys_answer(self):
        """overgear loads the user's own chat model as its brain, and he may be talking to it when the turn ends."""
        stop = lambda model_id: self.request("POST", "/api/engine/stop", {"model_id": model_id})  # noqa: E731
        stream, streamed = self.stream_in_background()
        self.assertEqual(stop("another")[:2], (202, {**self.supervisor.status(), "queue_held": False}))  # not the one that is up: it stays
        self.assertEqual(self.supervisor.status()["state"], "ready")
        self.assertEqual(stop(self.model_id)[0], 202)
        answered = time.monotonic()
        stream.join(helpers.patient(20))
        self.assertEqual(streamed[0][:2], (12, True))
        self.assertGreaterEqual(answered, streamed[0][2] - 0.5)
        self.assertTrue(helpers.wait_until(lambda: self.supervisor.status()["state"] == "stopped", 20))
        self.assertRegex(self.log_lines()[0], r"^%s stops for a program that is done with it: /v1 requests: 1 finished first in \d+\.\d s, 0 cut$" % re.escape(self.model_id))
        self.assertEqual(stop(self.model_id)[1]["state"], "stopped")  # nothing is up
        for body in ({"model_id": ""}, {"model_id": 1}, {"model_id": self.model_id, "hold_queue": True}):
            with self.subTest(body=body):
                self.assertEqual(self.request("POST", "/api/engine/stop", body)[0], 400)

    def test_a_program_that_is_done_with_a_model_leaves_the_one_that_is_being_loaded(self):
        with mock.patch.object(httpd, "LET_GO_WAIT_S", 0.1), self.app._switch:  # a load holds the switch
            self.assertEqual(self.app.let_go(self.model_id)["state"], self.supervisor.status()["state"])

    def test_a_stream_that_outlasts_the_drain_is_cut_and_the_reservation_goes_on(self):
        open(os.path.join(self.dir, "held"), "w").close()  # it outlasts the drain however slow the machine is
        stream, streamed = self.stream_in_background()
        with mock.patch.object(httpd, "GPU_DRAIN_S", 0.5):
            status, payload, _ = self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "series s1"})
            self.assertEqual(status, 200)
            self.assertEqual(self.supervisor.status()["state"], "stopped")
            stream.join(helpers.patient(20))
        self.assertFalse(streamed[0][1])  # cut: no [DONE]
        cut, line = sorted(self.log_lines(), key=lambda text: text.startswith("GPU reserved by "))  # two threads write them, in either order
        self.assertRegex(cut, r"^POST /v1/chat/completions cut: the engine closed the stream before its end \(")
        self.assertRegex(line, r"^GPU reserved by overgear \(series s1\): /v1 requests: 0 drained in \d+\.\d s, 1 cut; engine stopped: %s on llama-vulkan$" % re.escape(self.model_id))
        self.assertGreaterEqual(float(re.search(r"in (\d+\.\d) s", line).group(1)), 0.5)  # not before it had the whole GPU_DRAIN_S to end in

    def test_a_request_for_another_model_waits_for_the_stream_in_flight_instead_of_cutting_it(self):
        """The refusal count and the driver each name their own model: a request for another model stopped the engine under the stream in flight at
        once (2026-12-18: 5 chunks of 30 got through). A reservation has waited for the requests in flight since it was made; a switch does now too."""
        other = self.request("POST", "/api/models", {"path": fixtures.dense_gguf(self.dir, "other.gguf")})[1]["model"]["id"]
        self.assertNotEqual(other, self.model_id)
        stream, streamed = self.stream_in_background()
        status, payload, _ = self.request("POST", "/v1/chat/completions", {"model": other, "max_tokens": 1,
                                                                            "messages": [{"role": "user", "content": "."}]})
        stream.join(helpers.patient(20))
        self.assertEqual(status, 200, payload)
        self.assertEqual(streamed[0][:2], (12, True))  # 10 chunks, the finish chunk and [DONE]: nothing was cut
        self.assertEqual(self.supervisor.status()["model_id"], other)  # and the other model was loaded, after it
        stops, load = self.log_lines()[:2]
        self.assertRegex(stops, r"^%s stops for %s: /v1 requests: 1 finished first in (\d+\.\d) s, 0 cut$" % (re.escape(self.model_id), re.escape(other)))
        self.assertGreaterEqual(float(re.search(r"in (\d+\.\d) s", stops).group(1)), 1.0)  # it waited for the rest of the stream
        self.assertRegex(load, r"^load of %s on llama-vulkan: ready after " % re.escape(other))

    def test_a_request_whose_client_has_gone_while_it_waited_for_the_gpu_is_dropped_not_served(self):
        """Claude Code gives up a request after its own timeout and sends it again: the abandoned one stayed in the launcher's wait, and was loaded for and
        forwarded to the single-slot engine when the hold ended (serve.log 2026-12-08 23:16:27: four requests let in at the same second)."""
        rid = self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "series s1"})[1]["id"]
        body = json.dumps({"model": self.model_id, "messages": [{"role": "user", "content": "hi"}]}).encode()
        client = socket.create_connection(("127.0.0.1", self.port), timeout=helpers.patient(20))
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                       % (self.port, len(body), body))
        time.sleep(1.5)  # the request is held, a look every GPU_WAIT_POLL_S
        client.close()
        dropped = "POST /v1/chat/completions dropped: its client closed the connection while the request waited for the GPU"
        self.assertTrue(helpers.wait_until(lambda: dropped in self.log_lines(), 20), self.log_lines())
        self.request("POST", "/api/gpu/release", {"id": rid})
        time.sleep(2.0)  # long enough for the abandoned request to load the model, which it did
        self.assertEqual(self.supervisor.status()["state"], "stopped")
        self.assertEqual([line for line in self.log_lines() if "load of" in line], [])

    def test_a_request_without_a_model_is_refused_while_the_gpu_is_reserved(self):
        self.assertEqual(self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "series s1"})[0], 200)
        status, payload, _ = self.request("GET", "/v1/models")
        self.assertEqual((status, self.error_code(payload)), (503, "gpu_reserved"))

    def test_the_count_of_requests_in_flight_returns_to_zero(self):
        def drained() -> bool:
            return helpers.wait_until(lambda: self.app._inflight == 0, 20)  # the handler leaves `serving` a moment after the client read the last byte

        stream, _ = self.stream_in_background()
        stream.join(helpers.patient(20))
        self.assertTrue(drained())
        self.request("POST", "/v1/chat/completions", {"model": self.model_id, "messages": []})
        self.assertTrue(drained())
        self.request("POST", "/v1/chat/completions", {"model": self.model_id, "messages": []}, headers={"Origin": "http://evil"})  # refused
        self.assertTrue(drained())

class OpencodeApiTest(ServerTest):
    """The folder chooser and "open opencode here", with a fake terminal and a fake opencode."""

    VERSION_2 = '[ "$1" = --version ] && { echo "opencode v2.2.0"; exit 0; }\n'  # what opencode 2 says it is

    def setUp(self):
        super().setUp()
        self.opened = os.path.join(self.dir, "opened.txt")
        self.program = self.script("opencode", self.VERSION_2 + 'printf "%%s\\n" "$PWD" "$@" "$OPENCODE_CONFIG_CONTENT" '
                                   '> %s.part && mv %s.part %s' % (self.opened, self.opened, self.opened))
        self.terminal = self.script("term", 'exec "$@"')
        self.app.config["opencode"] = {"bin": self.program, "terminal": [self.terminal]}
        self.project = os.path.join(self.dir, "work", "project")
        for name in ("src", "Docs", ".git"):
            os.makedirs(os.path.join(self.project, name))
        open(os.path.join(self.project, "notes.txt"), "w").close()
        patch = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": os.path.join(self.dir, "xdg"),  # opencode's own file
                                             "XDG_DATA_HOME": os.path.join(self.dir, "xdg-data")})  # its sessions
        patch.start()
        self.addCleanup(patch.stop)

    def script(self, name, body):
        path = os.path.join(self.dir, name)
        with open(path, "w") as stream:
            stream.write("#!/bin/sh\n%s\n" % body)
        os.chmod(path, 0o755)
        return path

    def folders(self, path=None):
        return self.request("GET", "/api/folders" + ("?path=" + urllib.parse.quote(path) if path is not None else ""))

    def test_folder_chooser(self):
        status, payload, _ = self.folders(self.project)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["folders"], ["Docs", "src"])  # no hidden folders, no files
        self.assertEqual((payload["path"], payload["parent"]), (self.project, os.path.dirname(self.project)))
        self.assertEqual(self.folders("/")[1]["parent"], None)
        status, payload, _ = self.folders()  # opencode was never opened: the home folder
        self.assertEqual((status, payload["path"]), (200, payload["home"]))
        for wrong in ("work/project", os.path.join(self.project, "notes.txt"), os.path.join(self.dir, "missing")):
            status, payload, _ = self.folders(wrong)
            self.assertEqual((status, self.error_code(payload)), (400, "not_a_folder"), wrong)

    def test_open_in_a_folder(self):
        model = self.register_dense()
        # a terminal that starts its windows from an environment of its own: the model has to be in the command
        self.app.config["opencode"]["terminal"] = [self.script("term", 'exec env -i PATH="$PATH" "$@"')]
        status, payload, _ = self.request("POST", "/api/opencode/open", {"path": self.project + "/", "model": model["id"]})
        self.assertEqual(status, 202, payload)
        self.assertEqual(payload, {"path": self.project, "model": model["id"], "terminal": "term"})
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
        with open(self.opened) as stream:  # started in the folder, on a server of its own, on the model
            lines = stream.read().split("\n")
        self.assertEqual(lines[:2], [self.project, "--standalone"])
        self.assertEqual(json.loads(lines[2]), {"model": "firemine/" + model["id"]})
        state = self.request("GET", "/api/opencode")[1]
        self.assertTrue(state["installed"])  # opening wrote the provider entry: opencode lists the model
        self.assertEqual((state["program"], state["terminal"], state["recent"]), (self.program, "term", [self.project]))
        with open(state["path"]) as stream:
            self.assertIn(model["id"], json.load(stream)["provider"]["firemine"]["models"])
        self.assertEqual(self.folders()[1]["path"], self.project)  # the chooser starts where opencode was last opened
        os.unlink(self.opened)
        other = os.path.join(self.project, "src")
        self.assertEqual(self.request("POST", "/api/opencode/open", {"path": other})[0], 202)  # the model is optional
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
        with open(self.opened) as stream:  # no model: opencode's own choice
            self.assertEqual(stream.read().split("\n")[:3], [other, "--standalone", ""])
        self.assertEqual(self.request("GET", "/api/opencode")[1]["recent"], [other, self.project])

    def test_open_claude_code(self):
        model = self.register_dense()
        claude = self.script("claude", 'printf "%%s\\n" "$PWD" "$ANTHROPIC_BASE_URL" "$ANTHROPIC_AUTH_TOKEN" '
                             '"$ANTHROPIC_MODEL" "$ANTHROPIC_DEFAULT_HAIKU_MODEL" "$CLAUDE_CODE_ATTRIBUTION_HEADER" "$CLAUDE_CODE_MAX_CONTEXT_TOKENS" '
                             '> %s.part && mv %s.part %s' % (self.opened, self.opened, self.opened))
        self.app.config["claude_code"] = {"bin": claude}
        # a terminal that starts its windows from an environment of its own: the settings have to be in the command
        self.app.config["opencode"]["terminal"] = [self.script("term", 'exec env -i PATH="$PATH" "$@"')]
        status, payload, _ = self.request("POST", "/api/claude-code/open", {"path": self.project, "model": model["id"]})
        self.assertEqual((status, payload), (202, {"path": self.project, "model": model["id"], "terminal": "term"}))
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
        with open(self.opened) as stream:  # in the folder, on this launcher's /v1/messages, with the model for every role
            lines = stream.read().split("\n")[:7]
        context = self.request("GET", "/api/opencode")[1]["entry"]["models"][model["id"]]["limit"]["context"]
        self.assertEqual(lines, [self.project, "http://127.0.0.1:%d" % self.app.config["port"], "firemine", model["id"],
                                 model["id"], "0", str(context)])  # the window opencode gets
        os.unlink(self.opened)
        self.assertEqual(self.request("POST", "/api/claude-code/open", {"path": self.project})[0], 202)  # no model: the first
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
        with open(self.opened) as stream:
            self.assertEqual(stream.read().split("\n")[3], model["id"])
        self.assertEqual(self.request("GET", "/api/opencode")[1]["recent"], [self.project])
        for body, code in (({"path": self.project, "model": "nope"}, "unknown_model"), ({"model": "x"}, "bad_request")):
            status, payload, _ = self.request("POST", "/api/claude-code/open", body)
            self.assertEqual(self.error_code(payload), code)
        self.app.config["claude_code"] = {"bin": os.path.join(self.dir, "missing")}
        status, payload, _ = self.request("POST", "/api/claude-code/open", {"path": self.project})
        self.assertEqual((status, self.error_code(payload)), (409, "claude_code_missing"))

    def test_open_claude_code_takes_the_brain(self):
        """`claude_code.model` is the model of the button when none is named, before the ready model and the first runnable
        one; one that is not runnable is skipped, and a model named in the request beats it."""
        first = self.register_dense()
        status, payload, _ = self.request("POST", "/api/models", {"path": fixtures.dense_gguf(self.dir, name="brain.gguf", title="brain")})
        self.assertEqual(status, 201, payload)
        brain = payload["model"]
        self.assertNotEqual(first["id"], brain["id"])
        self.assertEqual(next(iter(self.request("GET", "/api/opencode")[1]["entry"]["models"])), first["id"])  # the first runnable
        claude = self.script("claude", 'printf "%%s\\n" "$ANTHROPIC_MODEL" > %s.part && mv %s.part %s' % (self.opened, self.opened, self.opened))
        self.app.config["opencode"]["terminal"] = [self.script("term", 'exec "$@"')]

        def opened_on(body, brain_id):
            self.app.config["claude_code"] = {"bin": claude, "model": brain_id}
            status, payload, _ = self.request("POST", "/api/claude-code/open", {"path": self.project, **body})
            self.assertEqual(status, 202, payload)
            self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
            with open(self.opened) as stream:
                seen = stream.read().split("\n")[0]
            os.unlink(self.opened)
            self.assertEqual(payload["model"], seen)  # the reply names the model the window started on
            return seen

        self.assertEqual(opened_on({}, brain["id"]), brain["id"])  # no model: the brain
        self.assertEqual(opened_on({"model": None}, brain["id"]), brain["id"])
        self.assertEqual(opened_on({"model": first["id"]}, brain["id"]), first["id"])  # a model asked for wins
        self.assertEqual(opened_on({}, None), first["id"])  # no brain: the first runnable
        self.assertEqual(opened_on({}, "nope"), first["id"])  # a brain that is not a registered model: skipped
        self.start_engine(brain["id"])
        self.assertEqual(opened_on({}, None), brain["id"])  # no brain: the ready one
        self.assertEqual(opened_on({}, first["id"]), first["id"])  # the brain, over the ready one

    def test_claude_code_is_not_a_child_of_the_launchers_session(self):
        """A launcher started from inside Claude Code inherits that session's variables; CLAUDE_CODE_CHILD_SESSION would
        turn the new Claude Code's transcript saving off. Neither the window nor the page's sessions get them."""
        model = self.register_dense()
        claude = self.script("claude", 'printf "%%s\\n" "[$CLAUDE_CODE_CHILD_SESSION]" "[$CLAUDECODE]" "[$CLAUDE_CODE_SESSION_ID]" '
                             '"$CLAUDE_CODE_MAX_CONTEXT_TOKENS" "$KEEP_ME" > %s.part && mv %s.part %s' % (self.opened, self.opened, self.opened))
        self.app.config["claude_code"] = {"bin": claude}
        self.app.config["opencode"]["terminal"] = [self.script("term", 'exec "$@"')]  # the launcher's own environment
        parent = {"CLAUDE_CODE_CHILD_SESSION": "1", "CLAUDECODE": "1", "CLAUDE_CODE_SESSION_ID": "abc", "KEEP_ME": "yes"}
        with mock.patch.dict(os.environ, parent):
            self.assertEqual(self.request("POST", "/api/claude-code/open", {"path": self.project, "model": model["id"]})[0], 202)
            self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
            env = opencode.claude_code_process_environment("http://x", model["id"], "t", 4096)
        with open(self.opened) as stream:
            lines = stream.read().split("\n")[:5]
        context = self.request("GET", "/api/opencode")[1]["entry"]["models"][model["id"]]["limit"]["context"]
        self.assertEqual(lines, ["[]", "[]", "[]", str(context), "yes"])
        self.assertEqual([name for name in parent if name in env], ["KEEP_ME"])
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "4096")  # the launcher's own settings stay

    def test_claude_code_runs_light_and_optionally_without_permission_questions(self):
        """No user settings, plugins or MCP servers in a session on a local model; claude_code.skip_permissions adds
        --dangerously-skip-permissions."""
        model = self.register_dense()
        claude = self.script("claude", 'printf "%%s\\n" "$@" > %s.part && mv %s.part %s' % (self.opened, self.opened, self.opened))
        self.app.config["opencode"]["terminal"] = [self.script("term", 'exec "$@"')]
        for skip in (False, True):
            self.app.config["claude_code"] = {"bin": claude, "skip_permissions": skip}
            self.assertEqual(self.request("POST", "/api/claude-code/open", {"path": self.project, "model": model["id"]})[0], 202)
            self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
            with open(self.opened) as stream:
                args = stream.read().split("\n")
            os.unlink(self.opened)
            self.assertEqual(args[:3], ["--strict-mcp-config", "--setting-sources", "project,local"])
            self.assertIn("--disallowedTools=Agent,Workflow", args)  # no subagents
            self.assertEqual("--dangerously-skip-permissions" in args, skip)
            self.assertIn("--settings", args)  # the status line
        self.assertEqual(opencode.claude_code_flags(True)[-1], "--dangerously-skip-permissions")

    def test_a_running_engine_leaves_its_model_runnable(self):
        """MemAvailable falls by what the running engine holds; the matrix adds it back, or a Strata engine that pins
        the experts would leave its own model "not runnable" (and opencode's and Claude Code's context with it)."""
        model = self.register_dense()
        reading = self.app.hardware_fn()
        with mock.patch.object(httpd.hardware_module, "card_holders", return_value=[{"name": "code", "vram_mib": 90}]) as named:
            first, *others = self.app.decision_hardware()["gpus"]  # no engine
        self.assertEqual([first, *others], [{**reading["gpus"][0], "holders": [{"name": "code", "vram_mib": 90}]}, *reading["gpus"][1:]])
        self.assertEqual(named.call_args.args[2], (None, None))
        self.start_engine(model["id"])
        with mock.patch.object(httpd.hardware_module, "process_ram_mib", return_value=30000) as held:
            seen = self.app.decision_hardware()
        held.assert_called_once_with(self.supervisor.status()["pid"], file_backed=False)
        self.assertEqual(seen["ram_available_mib"], reading["ram_available_mib"] + 30000)

    def test_engine_args_include_the_run_file(self):
        """Strata's server takes the engine's flags from its run file (--config FILE): the status line reads them."""
        path = os.path.join(self.dir, "run.json")
        with open(path, "w") as stream:
            json.dump({"args": ["--max-context", 524288, "--control-vector-scaled", "r.gguf:1.0"]}, stream)
        argv = ["python", "-m", "serve.server", "--config", path, "--port", "1"]
        self.assertEqual(httpd.App.engine_args(argv), argv + ["--max-context", "524288", "--control-vector-scaled", "r.gguf:1.0"])
        self.assertEqual(httpd.App.engine_args(["llama-server", "-c", "4096"]), ["llama-server", "-c", "4096"])
        self.assertEqual(httpd.App.engine_args(["x", "--config", os.path.join(self.dir, "missing")])[-1], os.path.join(self.dir, "missing"))

    def test_speed_reads_the_engine_log_of_the_run_file(self):
        """Strata's server logs "[strata] done"; the engine logs its per-request line in the log its run file names."""
        model = self.register_dense()
        self.start_engine(model["id"])
        engine_log = os.path.join(self.dir, "engine.log")
        with open(engine_log, "w") as stream:
            stream.write("strata serve: prompt 30375 tokens = 16384 reused + 13991 read in 7000 ms (1998.7 tok/s), "
                         "495 generated in 5000 ms (99.0 tok/s), drafts accepted 244 of 395, 2 checkpoints\n")
        run = os.path.join(self.dir, "run.json")
        with open(run, "w") as stream:
            json.dump({"args": ["--max-context", 524288], "log": engine_log}, stream)
        status = {**self.supervisor.status(), "argv": ["python", "-m", "serve.server", "--config", run]}
        with mock.patch.object(self.supervisor, "status", return_value=status):
            view = self.request("GET", "/api/speed")[1]
        self.assertEqual((view["context"], view["prompt_tokens"], view["reused"], view["drafts"]), (524288, 30375, 16384, [244, 395]))

    def test_speed_is_the_current_starts_not_that_of_a_start_before_it(self):
        """Both logs go on from one start to the next: the launcher's, and the one Strata's engine writes. Until the first request of the start that runs there is no speed to show."""
        model = self.register_dense()
        self.start_engine(model["id"])
        done = "[strata] done: 128 tokens in 1 s (120.3 tok/s) (stop, cancel=False), expert cache 97.3% hit\n"
        served = "strata serve: prompt 300 tokens = 100 reused + 200 read in 100 ms (2000.0 tok/s), 128 generated in 1064 ms (120.3 tok/s), drafts accepted 60 of 90\n"
        log, engine_log, run = (os.path.join(self.dir, name) for name in ("server.log", "engine.log", "run.json"))
        with open(run, "w") as stream:
            json.dump({"args": [], "log": engine_log}, stream)
        status = {**self.supervisor.status(), "argv": ["python", "-m", "serve.server", "--config", run], "log_file": log}

        def write(path, *lines):
            with open(path, "a") as stream:
                stream.write("".join(lines))

        def speed():
            with mock.patch.object(self.supervisor, "status", return_value=status):
                view = self.request("GET", "/api/speed")[1]
            return [view[key] for key in ("tok_s", "tokens", "prompt_tok_s", "prompt_tokens", "reused", "drafts")]

        def start(moment):
            write(log, "=== memory before the start: MemFree 1 MiB\n", "=== %s start: python server.py --config %s | oom_score_adj 1000\n" % (moment, run))
            write(engine_log, "[strata] %s engine started: strata --serve\n" % moment)

        start("2026-12-21 12:59:23")
        write(log, done)
        write(engine_log, served)
        self.assertEqual(speed(), [120.3, 128, 2000.0, 300, 100, [60, 90]])
        start("2026-12-21 13:37:25")
        self.assertEqual(speed(), [None] * 6)
        write(log, done.replace("120.3", "99.9"))
        write(engine_log, served.replace("2000.0", "1500.0"))
        self.assertEqual(speed(), [99.9, 128, 1500.0, 300, 100, [60, 90]])
        # a start that has written more than is read of a log: its first line is out of sight, and all of what is read is its own
        write(log, "x" * 300000 + "\n", done)
        self.assertEqual(speed()[0], 120.3)

    def test_speed_names_the_context_of_a_nemochonk_start(self):
        """strata-nemochonk's flag is `--ctx`, in the run file that its server reads."""
        self.start_engine(self.register_dense()["id"])
        path = fixtures.nemochonk_gguf(self.dir)
        model = {"id": "nano", "path": path, "descriptor": classify.classify(path)}
        launch = helpers.nemochonk_adapter(self.dir).build_launch(model, {"max_context": 1048576, "chunk": 2048}, 1)
        for name, text in launch.files.items():
            os.makedirs(os.path.dirname(name), exist_ok=True)
            with open(name, "w") as stream:
                stream.write(text)
        with mock.patch.object(self.supervisor, "status", return_value={**self.supervisor.status(), "argv": launch.argv}):
            self.assertEqual(self.request("GET", "/api/speed")[1]["context"], 1048576)

    def test_open_does_not_wait_for_the_window(self):
        """Neither for a terminal that stays until its window closes nor for one that forks and returns at once."""
        # the window is open until the test removes its folder, or for as long as a request may take: a test run that is killed removes nothing, and nobody else would ever close it
        window = 'echo "$PWD" > %s; n=0; while [ -d %s ] && [ $n -lt %d ]; do sleep 0.1; n=$((n+1)); done' % (self.opened, self.dir, 10 * helpers.patient(20))
        self.app.config["opencode"]["bin"] = self.script("slow-opencode", self.VERSION_2 + window)
        for name, body in (("staying-term", 'exec "$@"'), ("forking-term", '"$@" &')):
            self.app.config["opencode"]["terminal"] = [self.script(name, body)]
            status, payload, _ = self.request("POST", "/api/opencode/open", {"path": self.project})  # answered while the window is open
            self.assertEqual((status, payload["terminal"]), (202, name))
            self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.opened), 10))
            os.unlink(self.opened)

    def test_open_errors(self):
        def code(body):
            status, payload, _ = self.request("POST", "/api/opencode/open", body)
            return status, self.error_code(payload)

        self.assertEqual(code({}), (400, "bad_request"))
        self.assertEqual(code({"path": self.project, "model": 3}), (400, "bad_request"))
        self.assertEqual(code({"path": os.path.join(self.project, "notes.txt")}), (400, "not_a_folder"))
        self.assertEqual(code({"path": self.project, "model": "not-registered"}), (404, "unknown_model"))
        self.app.config["opencode"]["terminal"] = [self.script("broken-term", "echo no display >&2; exit 3")]
        real = subprocess.Popen.wait  # the launcher looks for half a second whether the terminal fails: a loaded machine may take longer to start it
        with mock.patch.object(subprocess.Popen, "wait", lambda process, timeout=None: real(process, timeout and helpers.patient(20))):
            self.assertEqual(code({"path": self.project}), (500, "terminal_failed"))
        self.app.config["opencode"]["terminal"] = []
        with mock.patch.object(opencode, "TERMINALS", ()):
            self.assertEqual(code({"path": self.project}), (409, "no_terminal"))
        self.app.config["opencode"]["terminal"] = [self.terminal]
        self.app.config["opencode"]["bin"] = self.script("opencode-1", "echo 1.19.5")  # opencode 1: a bare version
        self.assertEqual(code({"path": self.project}), (409, "opencode_too_old"))
        self.app.config["opencode"]["bin"] = self.script("opencode-2.0.16", 'echo "opencode v2.0.16"')  # no links yet
        self.assertEqual(code({"path": self.project}), (409, "opencode_too_old"))
        self.app.config["opencode"]["bin"] = os.path.join(self.dir, "not-installed")
        self.assertEqual(code({"path": self.project}), (409, "opencode_missing"))
        self.assertFalse(os.path.exists(self.opened))
        self.assertEqual(self.request("GET", "/api/opencode")[1]["recent"], [])

    def fake_opencode(self, name, before=""):
        """opencode 2 as a fake (fake_opencode.py), started by a script named `name` after the shell lines `before`."""
        return self.script(name, '%sexec "%s" "%s" "$@"' % (before, sys.executable, fixtures.FAKE_OPENCODE))

    def remote_setup(self):
        """opencode's server and cloudflared as fakes: the API behind the run's password, a tunnel that names its address."""
        tunnel = self.script("cloudflared", 'echo "INF |  https://quiet-fake-tunnel-words.trycloudflare.com  |" >&2; '
                                            'echo "$@" > %s; sleep 0.5; echo "INF Registered tunnel connection" >&2; '
                                            'exec sleep 3600' % os.path.join(self.dir, "tunnel.txt"))
        self.app.config["opencode"] = {"bin": self.fake_opencode("opencode-server"), "terminal": [self.terminal],
                                       "remote_port": ports.port_base("other"), "cloudflared": tunnel}
        self.app.remote.ready_s = self.app.remote.tunnel_s = helpers.patient(10)
        self.names = [False, False, True]  # the tunnel's name is known to the world at the third asking
        self.app.remote.name_known = lambda host: self.names.pop(0) if len(self.names) > 1 else self.names[0]

    def call(self, remote, method, path, body=None, password=None, headers=None):
        """One request to the run's server on this computer: (status, JSON or None, headers)."""
        url = urllib.parse.urlsplit(remote["local_address"])
        headers = dict(headers or {})
        if password is not None:
            headers["Authorization"] = "Basic " + base64.b64encode(("opencode:" + password).encode()).decode()
        connection = http.client.HTTPConnection(url.hostname, url.port, timeout=helpers.patient(5))
        try:
            connection.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
            response = connection.getresponse()
            raw = response.read()
            return response.status, json.loads(raw) if raw else None, response.headers
        finally:
            connection.close()

    def sessions(self, remote):
        """The user's sessions, the latest first: [(folder, launcher's mark, id)]."""
        status, listed, _ = self.call(remote, "GET", "/api/session", password=remote["password"])
        self.assertEqual(status, 200)
        return [(s["location"]["directory"], s.get("metadata") == opencode.SESSION_MARK, s["id"]) for s in listed["data"]]

    def make_session(self, remote, body):
        status, made, _ = self.call(remote, "POST", "/api/session", body, password=remote["password"])
        self.assertEqual(status, 200, made)
        return made["data"]["id"]

    def link(self, here):
        status, made, _ = self.request("POST", "/api/opencode/remote/link", {"here": here})
        self.assertEqual(status, 200, made)
        self.assertEqual(made["expires_in"], 300)
        return made["link"]

    def open_link(self, remote, link):
        """A browser opening `link`: (status, where it is sent)."""
        status, _, headers = self.call(remote, "GET", urllib.parse.urlsplit(link).path, headers={"Accept": "text/html"})
        return status, headers.get("Location")

    def test_graphical_interface_on_this_computer(self):
        self.remote_setup()
        self.assertEqual(self.request("GET", "/api/opencode/remote")[1], {"running": False})
        status, payload, _ = self.request("POST", "/api/opencode/remote/link", {"here": True})
        self.assertEqual((status, self.error_code(payload)), (409, "remote_not_running"))
        status, remote, _ = self.request("POST", "/api/opencode/remote", {"path": self.project})
        self.assertEqual(status, 202, remote)
        self.assertEqual((remote["running"], remote["path"], remote["access"], remote["address"]),
                         (True, self.project, "local", None))
        self.assertNotIn("username", remote)  # opencode's form asks for the password alone
        self.assertGreaterEqual(len(remote["password"]), 20)
        self.assertEqual(self.call(remote, "GET", "/api/info")[0], 401)  # nothing without the password
        self.assertEqual(self.call(remote, "GET", "/api/info", password="wrong")[0], 401)
        self.assertEqual(self.call(remote, "GET", "/api/info", password=remote["password"])[0], 200)
        self.assertEqual(self.sessions(remote), [(self.project, True, mock.ANY)])  # the page lands in the folder
        link = self.link(here=True)
        self.assertTrue(link.startswith(remote["local_address"] + "auth/connect/"), link)
        self.assertEqual(self.open_link(remote, link), (302, "/"))  # signs a browser in
        self.assertEqual(self.open_link(remote, link)[0], 401)  # once
        self.assertNotEqual(self.link(here=False), link)  # a new link every time; for another device the same address
        self.assertEqual(self.request("GET", "/api/opencode/remote")[1], remote)
        state = self.request("GET", "/api/opencode")[1]
        self.assertEqual((state["installed"], state["recent"]), (True, [self.project]))  # models listed, folder kept
        status, payload, _ = self.request("POST", "/api/opencode/remote", {"path": self.project})
        self.assertEqual((status, self.error_code(payload)), (409, "remote_running"))
        used = self.sessions(remote)[0][2]
        self.assertEqual(self.call(remote, "POST", "/api/session/%s/message" % used, {"text": "hi"},
                                   password=remote["password"])[0], 200)  # someone writes in it
        self.assertEqual(self.request("DELETE", "/api/opencode/remote")[1], {"running": False})
        with self.assertRaises(OSError):
            self.call(remote, "GET", "/api/info", password=remote["password"])  # stopped with the run
        again = self.request("POST", "/api/opencode/remote", {"path": self.project, "access": "lan"})[1]
        self.assertNotEqual(again["password"], remote["password"])  # a new password for every run
        self.assertTrue(again["address"] is None or again["address"].endswith(again["local_address"].split(":")[-1]))
        self.assertEqual(self.sessions(again), [(self.project, True, mock.ANY), (self.project, True, used)])
        empty = self.sessions(again)[0][2]
        mark = opencode.SESSION_MARK
        kept = {  # what the next start must leave alone
            "not the launcher's": self.make_session(again, {}),
            "in another folder": self.make_session(again, {"metadata": mark, "location": {"directory": self.dir}}),
            "renamed": self.make_session(again, {"metadata": mark}),
            "with a subagent's session": self.make_session(again, {"metadata": mark}),
        }
        kept["the subagent's, marked too"] = self.make_session(again, {"parentID": kept["with a subagent's session"]})
        self.assertEqual(self.call(again, "PATCH", "/api/session/" + kept["renamed"], {"title": "mine"},
                                   password=again["password"])[0], 204)
        self.request("DELETE", "/api/opencode/remote")
        third = self.request("POST", "/api/opencode/remote", {"path": self.project})[1]
        ids = [entry[2] for entry in self.sessions(third)]
        self.assertNotIn(empty, ids)  # the run before's session went: nobody touched it
        self.assertNotIn(ids[0], [empty, used, *kept.values()])  # a new one for this run, first
        for name, session in [("written in", used), *kept.items()]:
            self.assertIn(session, ids, name)
        self.assertEqual(len(ids), 7)

    def test_graphical_interface_with_a_public_address(self):
        self.remote_setup()
        status, remote, _ = self.request("POST", "/api/opencode/remote", {"path": self.project, "access": "public"})
        self.assertEqual(status, 202, remote)
        self.assertEqual(remote["address"], "https://quiet-fake-tunnel-words.trycloudflare.com/")
        self.assertEqual(self.names, [True])  # the address was given out only once its name was known
        with open(os.path.join(self.dir, "tunnel.txt")) as stream:  # the tunnel leads to the server on loopback
            self.assertEqual(stream.read().split(), ["tunnel", "--no-autoupdate", "--url", remote["local_address"][:-1]])
        phone, here = self.link(here=False), self.link(here=True)  # the phone's link goes through the tunnel
        self.assertTrue(phone.startswith(remote["address"] + "auth/connect/"), phone)
        self.assertTrue(here.startswith(remote["local_address"] + "auth/connect/"), here)
        self.assertEqual(self.open_link(remote, phone), (302, "/"))
        tunnel = self.app.remote._tunnel
        self.assertIsNone(tunnel.poll())
        self.request("DELETE", "/api/opencode/remote")
        self.assertIsNotNone(tunnel.poll())  # the tunnel ends with the run

    def test_graphical_interface_errors(self):
        self.remote_setup()

        def code(body):
            status, payload, _ = self.request("POST", "/api/opencode/remote", body)
            return status, self.error_code(payload)

        self.assertEqual(code({"path": self.project, "access": "everywhere"}), (400, "bad_request"))
        self.assertEqual(code({"path": os.path.join(self.dir, "missing")}), (400, "not_a_folder"))
        self.app.config["opencode"]["cloudflared"] = os.path.join(self.dir, "not-installed")
        self.assertEqual(code({"path": self.project, "access": "public"}), (409, "cloudflared_missing"))
        self.app.config["opencode"]["cloudflared"] = self.script("dead-tunnel", "echo no network >&2; exit 1")
        self.assertEqual(code({"path": self.project, "access": "public"}), (500, "remote_failed"))
        self.assertEqual(self.request("GET", "/api/opencode/remote")[1], {"running": False})  # its server went too
        self.app.config["opencode"]["bin"] = self.script("dead-opencode", self.VERSION_2 + "echo broken >&2; exit 2")
        self.assertEqual(code({"path": self.project}), (500, "remote_failed"))
        self.app.config["opencode"]["bin"] = self.fake_opencode("deaf-opencode", self.VERSION_2 + "OPENCODE_PASSWORD=x ")
        started = time.monotonic()
        self.assertEqual(code({"path": self.project}), (500, "remote_failed"))  # a server that refuses the password
        self.assertLess(time.monotonic() - started, self.app.remote.ready_s)  # says so at once, and not at the end of its wait
        self.app.config["opencode"]["bin"] = self.script("opencode-1", "echo 1.19.5")
        self.assertEqual(code({"path": self.project}), (409, "opencode_too_old"))
        self.app.config["opencode"]["bin"] = os.path.join(self.dir, "not-installed")
        self.assertEqual(code({"path": self.project}), (409, "opencode_missing"))

    def test_a_public_name_that_is_late_is_given_out_and_said_to_be_late(self):
        """On 2026-12-22 Cloudflare took more than three minutes to publish the name of a new tunnel. The project opens here all the same, and the page says that the phone has to wait."""
        self.remote_setup()
        self.names, self.app.remote.tunnel_s = [False], 1.5
        status, remote, _ = self.request("POST", "/api/opencode/remote", {"path": self.project, "access": "public"})
        self.assertEqual((status, remote["address"], remote["name_late"]), (202, "https://quiet-fake-tunnel-words.trycloudflare.com/", True))
        self.assertTrue(self.link(here=True).startswith(remote["local_address"]))
        self.assertIs(self.request("GET", "/api/opencode/remote")[1]["name_late"], True)
        self.names = [True]
        self.assertIs(self.request("GET", "/api/opencode/remote")[1]["name_late"], False)
        self.names = [False]
        self.assertIs(self.request("GET", "/api/opencode/remote")[1]["name_late"], False)  # found once: not asked for again

    def other_computer(self):
        """ssh as a fake: it records its arguments and runs the remote command here with `there` as the home, as the
        other computer would; a login (-fN) leaves a mark, and without it ssh fails where it may not ask (BatchMode)."""
        self.there = os.path.join(self.dir, "there")  # the other computer's home, with opencode installed
        self.seen = os.path.join(self.dir, "seen")
        for folder in (os.path.join(".local", "bin"), "my project", "Work", ".cache"):
            os.makedirs(os.path.join(self.there, folder))
        self.there_opencode = os.path.join(self.there, ".local", "bin", "opencode")  # opencode 2, `serve` the fake one
        with open(self.there_opencode, "w") as stream:
            stream.write('#!/bin/sh\n%s[ "$1" = serve ] && exec "%s" "%s" "$@"\n'
                         'printf "%%s\\n" "$PWD" "$@" > %s.cwd; printf "%%s" "$OPENCODE_CONFIG_CONTENT" > %s.json\n'
                         % (self.VERSION_2, sys.executable, fixtures.FAKE_OPENCODE, self.seen, self.seen))
        os.chmod(self.there_opencode, 0o755)
        # -L is not forwarded: the remote command's last word, the port there, becomes the local one instead
        self.app.config["opencode"]["ssh"] = self.script("ssh", """mark=%s.login
for last; do :; done
case " $* " in
  *" -O check "*) [ -f "$mark" ]; exit $? ;;
  *" -O cancel "*) exit 0 ;;
  *" -fN "*) touch "$mark"; exit 0 ;;
  *"BatchMode=yes"*) [ -f "$mark" ] || { echo "Permission denied (publickey,password)." >&2; exit 255; } ;;
esac
printf "%%s\\n" "$@" > %s.args
while [ $# -gt 0 ]; do
  if [ "$1" = -L ]; then here=${2#*:}; here=${here%%%%:*}; last="${last%% *} $here"; fi
  shift
done
HOME=%s PATH=/usr/bin:/bin exec sh -c "$last"
""" % (self.seen, self.seen, self.there))

    def test_open_on_another_computer(self):
        model = self.register_dense()
        self.other_computer()
        status, payload, _ = self.request("POST", "/api/opencode/ssh", {
            "target": "ada@192.168.1.50", "port": 2222, "path": "~/my project", "model": model["id"]})
        self.assertEqual(status, 202, payload)
        tunnel = payload["tunnel_port"]
        self.assertEqual(payload, {"target": "ada@192.168.1.50", "port": 2222, "path": "~/my project",
                                   "model": model["id"], "terminal": "term", "tunnel_port": tunnel})
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.seen + ".json"), 10))
        with open(self.seen + ".args") as stream:
            arguments = stream.read().split("\n")
        sockets = os.path.join(self.app.config["state_dir"], "ssh", "%C")  # the login is shared with the folder chooser
        self.assertEqual(arguments[:15], [
            "-t", "-o", "ExitOnForwardFailure=yes", "-R", "%d:127.0.0.1:%d" % (tunnel, self.app.config["port"]),
            "-o", "ControlMaster=auto", "-o", "ControlPath=" + sockets, "-o", "ControlPersist=900",
            "-p", "2222", "--", "ada@192.168.1.50"])
        with open(self.seen + ".cwd") as stream:  # opencode ran in the folder there, on a server of its own
            self.assertEqual(stream.read().split("\n")[:3], [os.path.join(self.there, "my project"), "--standalone", ""])
        with open(self.seen + ".json") as stream:  # with this launcher as its provider, through the connection
            there = json.load(stream)
        provider = there["provider"]["firemine"]
        self.assertEqual(provider["options"]["baseURL"], "http://127.0.0.1:%d/v1" % tunnel)
        self.assertIn(model["id"], provider["models"])
        self.assertEqual(there["model"], "firemine/" + model["id"])  # on the model
        self.assertEqual(self.request("GET", "/api/opencode")[1]["ssh_recent"],
                         [{"target": "ada@192.168.1.50", "port": 2222, "path": "~/my project"}])
        self.assertFalse(self.request("GET", "/api/opencode")[1]["installed"])  # nothing written to opencode's file here
        os.unlink(self.seen + ".cwd")
        window = os.path.join(self.dir, "window.txt")
        self.app.config["opencode"]["terminal"] = [self.script("logging-term", 'exec "$@" > %s 2>&1' % window)]
        with open(self.there_opencode, "w") as stream:
            stream.write("#!/bin/sh\necho 1.18.35\n")  # opencode 1 there
        def shown():
            with contextlib.suppress(FileNotFoundError), open(window) as stream:
                return stream.read()
            return ""

        with mock.patch.dict(os.environ, {"SHELL": "/bin/sh"}):  # the shell the window is left with ends at once
            self.assertEqual(self.request("POST", "/api/opencode/ssh", {"target": "ada@192.168.1.50",
                                                                        "path": "~/my project"})[0], 202)
            self.assertTrue(helpers.wait_until(lambda: "v2/install" in shown(), 10))
        self.assertIn("older than 2.0.17", shown())  # the window says what to install, and opencode 1 is not started
        self.assertFalse(os.path.exists(self.seen + ".cwd"))

        def code(body):
            status, payload, _ = self.request("POST", "/api/opencode/ssh", body)
            return status, self.error_code(payload)

        for wrong in ({"target": "-oProxyCommand=id", "path": "/p"}, {"target": "a b", "path": "/p"},
                      {"target": "host", "path": ""}, {"target": "host", "path": "/p", "port": 70000},
                      {"target": "host", "path": "/p", "port": "22"}, {"path": "/p"}):
            self.assertEqual(code(wrong), (400, "bad_request"), wrong)
        self.assertEqual(code({"target": "host", "path": "/p", "model": "not-registered"}), (404, "unknown_model"))
        self.app.config["opencode"]["ssh"] = os.path.join(self.dir, "not-installed")
        self.assertEqual(code({"target": "host", "path": "/p"}), (409, "ssh_missing"))

    def test_folder_chooser_on_another_computer(self):
        self.other_computer()

        def folders(path="", target="ada@192.168.1.50", port=2222):
            status, payload, _ = self.request("POST", "/api/opencode/ssh/folders", {"target": target, "port": port, "path": path})
            return status, payload

        status, payload = folders()  # no login yet, and the launcher's ssh may not ask for a password
        self.assertEqual((status, self.error_code(payload)), (409, "ssh_not_connected"))
        login = {"target": "ada@192.168.1.50", "port": 2222}
        status, payload, _ = self.request("POST", "/api/opencode/ssh/login", login)
        self.assertEqual((status, payload), (202, {**login, "connected": False, "terminal": "term"}))  # asked in a terminal
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.seen + ".login"), 10))
        self.assertEqual(folders(), (200, {"path": self.there, "parent": os.path.dirname(self.there), "home": self.there,
                                           "folders": ["my project", "Work"]}))  # no hidden folders
        self.assertEqual(folders("~/my project")[1],
                         {"path": os.path.join(self.there, "my project"), "parent": self.there, "home": self.there,
                          "folders": []})
        status, payload = folders("/no/such/folder")
        self.assertEqual((status, self.error_code(payload)), (400, "not_a_folder"))
        status, payload, _ = self.request("POST", "/api/opencode/ssh/login", login)
        self.assertEqual((status, payload), (202, {**login, "connected": True}))  # a login is open: no second terminal
        for wrong in ({"target": "-oProxyCommand=id"}, {"target": "a b"}, {"target": "host", "port": "2222"}, {"target": ""}, {"path": 3}, {"path": "a\nb"}):
            self.assertEqual(folders(**wrong)[0], 400, wrong)
        status, payload, _ = self.request("POST", "/api/opencode/ssh/login", {"target": "host", "port": 0})
        self.assertEqual((status, self.error_code(payload)), (400, "bad_request"))

    def test_no_other_site_can_make_this_computer_open_an_ssh_connection(self):
        """The route runs `ssh` toward the computer it is given. As a GET any page open in the browser could ask for it (`<img src=...>`): only a request that changes something has its Origin checked."""
        self.other_computer()
        open(self.seen + ".login", "w").close()  # a login is open: ssh would run
        computer = {"target": "ada@192.168.1.50", "port": 2222, "path": ""}
        status, payload, _ = self.request("GET", "/api/opencode/ssh/folders?" + urllib.parse.urlencode(computer))
        self.assertEqual((status, self.error_code(payload)), (405, "method_not_allowed"))
        status, payload, _ = self.request("POST", "/api/opencode/ssh/folders", computer, {"Origin": "http://evil.example"})
        self.assertEqual((status, self.error_code(payload)), (403, "forbidden_origin"))
        self.assertFalse(os.path.exists(self.seen + ".args"))  # ssh was not started
        self.assertEqual(self.request("POST", "/api/opencode/ssh/folders", computer)[0], 200)
        self.assertTrue(os.path.exists(self.seen + ".args"))

    def test_graphical_interface_on_another_computer(self):
        self.remote_setup()
        self.other_computer()
        project = {"path": "~/my project", "target": "ada@192.168.1.50", "port": 2222}

        def start(**changes):
            status, payload, _ = self.request("POST", "/api/opencode/remote", {**project, **changes})
            return status, payload

        status, payload = start()  # no login to that computer yet
        self.assertEqual((status, self.error_code(payload)), (409, "ssh_not_connected"))
        self.request("POST", "/api/opencode/ssh/login", {"target": project["target"], "port": 2222})
        self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.seen + ".login"), 10))
        status, remote = start()
        self.assertEqual(status, 202, remote)
        self.assertEqual((remote["target"], remote["path"], remote["access"], remote["address"]),
                         ("ada@192.168.1.50", "~/my project", "local", None))
        with open(self.seen + ".args") as stream:  # through the open login, never asking, with both forwards
            arguments = stream.read().split("\n")
        self.assertIn("BatchMode=yes", arguments)
        self.assertIn("ControlMaster=no", arguments)
        forward = arguments[arguments.index("-L") + 1]
        self.assertTrue(forward.startswith("127.0.0.1:%s:127.0.0.1:" % remote["local_address"].rstrip("/").split(":")[-1]))
        self.assertTrue(arguments[arguments.index("-R") + 1].endswith(":127.0.0.1:%d" % self.app.config["port"]))
        self.assertNotIn(remote["password"], " ".join(arguments))  # the password goes on standard input
        self.assertEqual(self.call(remote, "GET", "/api/info")[0], 401)
        self.assertEqual(self.sessions(remote), [(os.path.join(self.there, "my project"), True, mock.ANY)])  # there
        self.assertEqual(self.open_link(remote, self.link(here=True)), (302, "/"))
        self.assertEqual(self.request("GET", "/api/opencode")[1]["ssh_recent"], [project])
        self.request("DELETE", "/api/opencode/remote")
        with self.assertRaises(OSError):
            self.call(remote, "GET", "/api/info", password=remote["password"])  # the server there ended with the page
        status, payload = start(path="/no/such/folder")
        self.assertEqual((status, self.error_code(payload)), (400, "not_a_folder"))
        with open(self.there_opencode, "w") as stream:
            stream.write('#!/bin/sh\necho "opencode v2.0.16"\n')  # an opencode 2 without sign-in links there
        status, payload = start()
        self.assertEqual((status, self.error_code(payload)), (409, "opencode_too_old"))
        os.unlink(self.there_opencode)
        status, payload = start()
        self.assertEqual((status, self.error_code(payload)), (409, "opencode_not_there"))
        self.assertEqual(start(target="a b")[0], 400)
        self.assertEqual(self.request("GET", "/api/opencode/remote")[1], {"running": False})

    def test_install_opencode_on_another_computer(self):
        self.other_computer()
        computer = {"target": "ada@192.168.1.50", "port": 2222}
        with mock.patch.object(opencode, "INSTALL_THERE", 'echo "installer ran in $HOME"'):  # not the real installer
            status, payload, _ = self.request("POST", "/api/opencode/ssh/install", computer)
            self.assertEqual((status, self.error_code(payload)), (409, "ssh_not_connected"))
            self.request("POST", "/api/opencode/ssh/login", computer)
            self.assertTrue(helpers.wait_until(lambda: os.path.exists(self.seen + ".login"), 10))
            status, payload, _ = self.request("POST", "/api/opencode/ssh/install", computer)
            self.assertEqual((status, payload), (200, {**computer, "ok": True, "output": "installer ran in " + self.there}))
        with mock.patch.object(opencode, "INSTALL_THERE", "echo no network; exit 7"):
            payload = self.request("POST", "/api/opencode/ssh/install", computer)[1]
            self.assertEqual((payload["ok"], payload["output"]), (False, "no network"))
        self.assertEqual(self.request("POST", "/api/opencode/ssh/install", {"target": "-x"})[0], 400)

    def test_program_and_terminal_lookup(self):
        bin_dir = os.path.join(self.dir, "bin")
        os.makedirs(bin_dir)
        for name in ("opencode", "fake-term"):
            os.symlink(self.program, os.path.join(bin_dir, name))
        env = {"PATH": bin_dir}
        self.assertEqual(opencode.find_program({}, env), os.path.join(bin_dir, "opencode"))
        self.assertEqual(opencode.find_program({"opencode": {"bin": "/opt/oc"}}, env), "/opt/oc")
        with mock.patch.object(opencode, "TERMINALS", (("absent-term", ()), ("fake-term", ("-e",)))):
            self.assertEqual(opencode.find_terminal({}, env), [os.path.join(bin_dir, "fake-term"), "-e"])
            self.assertEqual(opencode.find_terminal({"opencode": {"terminal": ["my-term", "--"]}}, env), ["my-term", "--"])
        with mock.patch.object(opencode, "TERMINALS", (("absent-term", ()),)):
            self.assertIsNone(opencode.find_terminal({}, env))


if __name__ == "__main__":
    unittest.main()
