import argparse
import contextlib
import fcntl
import http.server
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest import mock

from firemine import calibrate, cli
from firemine.engines import base, llama, strata_q4
from firemine.supervisor import CARD_STUCK, free_port, launcher_slice, start_ticks

from . import fixtures, helpers, ports

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.base = ["--config", os.path.join(self.dir, "none.json"), "--data-dir", os.path.join(self.dir, "data"),
                     "--state-dir", os.path.join(self.dir, "state")]

    def tearDown(self):
        self.threads_end()
        self.tmp.cleanup()

    @staticmethod
    def threads_end():
        """The thread with which `serve` tells what is wrong writes in the state directory: it ends its round before the directory goes."""
        for thread in threading.enumerate():
            if thread.name == "alarms":
                thread.join(20)

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(self.base + list(args))
        return code, out.getvalue(), err.getvalue()

    def test_help_runs_as_a_module(self):
        result = subprocess.run([sys.executable, "-m", "firemine", "--help"], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        for command in ("serve", "classify", "add", "remove", "models", "matrix", "start", "stop", "status", "bench", "report"):
            self.assertIn(command, result.stdout)

    def test_the_variables_of_a_build_are_told_for_a_start_by_hand(self):
        with mock.patch.object(cli.engines, "vulkan_device_of", return_value="pci-0000_03_00_0!"):
            self.assertEqual(self.run_cli("engine-env", "llama-vulkan"), (0, "DRI_PRIME=pci-0000_03_00_0!\nGGML_VK_ALLOW_GRAPHICS_QUEUE=1\n", ""))
            self.assertEqual(self.run_cli("engine-env", "llama-hip"), (0, "", ""))
        with mock.patch.object(llama.LlamaAdapter, "build_env", return_value={"A": "1", "Z": None}):  # what the configuration removes is an option of `env`, which takes those first
            told = self.run_cli("engine-env", "llama-vulkan")[1].split()
        self.assertEqual(told, ["--unset=Z", "A=1"])
        self.assertEqual(subprocess.run(["env", *told, "sh", "-c", "echo $A${Z-gone}"], env={**os.environ, "Z": "z"}, capture_output=True, text=True).stdout, "1gone\n")

    def test_start_takes_llama_cpps_drafter(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["start", "m-1", "--engine", "llama-vulkan", "--drafter", "dflash2"]).drafter, "dflash2")
        self.assertIsNone(parser.parse_args(["start", "m-1"]).drafter)
        sent = []
        args = parser.parse_args(["start", "m-1", "--context", "8192", "--drafter", "mtp"])
        with mock.patch.object(cli, "call", side_effect=lambda config, method, path, body=None: sent.append(body) or (202, {"state": "starting",
                               "engine": "llama-vulkan", "model_id": "m-1", "port": 1, "builds": {}, "version": "x"})):
            with contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_start({"port": 1}, args)
        self.assertEqual(sent[0], {"model_id": "m-1", "engine": None, "options": {"max_context": 8192, "drafter": "mtp"}})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["start", "m-1", "--drafter", "off"])

    def test_start_takes_the_expert_cache_options(self):
        parser = cli.build_parser()
        sent = []
        args = parser.parse_args(["start", "m-1", "--engine", "llama-next-hip", "--context", "1048576", "--moe-cache-mib", "8000",
                                  "--moe-cache-cpu-share", "0.9", "--load-mode", "none", "--threads", "14", "--draft-ubatch", "128"])
        with mock.patch.object(cli, "call", side_effect=lambda config, method, path, body=None: sent.append(body) or (202, {"state": "starting",
                               "engine": "llama-next-hip", "model_id": "m-1", "port": 1, "builds": {}, "version": "x"})):
            with contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_start({"port": 1}, args)
        self.assertEqual(sent[0], {"model_id": "m-1", "engine": "llama-next-hip", "options": {
            "max_context": 1048576, "moe_cache_mib": 8000, "moe_cache_cpu_share": 0.9, "load_mode": "none", "threads": 14, "draft_ubatch": 128}})
        # what is not given is not sent, so that the row's own value stands; a 0 is a value (no cache)
        sent.clear()
        with mock.patch.object(cli, "call", side_effect=lambda config, method, path, body=None: sent.append(body) or (202, {"state": "starting",
                               "engine": "llama-next-hip", "model_id": "m-1", "port": 1, "builds": {}, "version": "x"})):
            with contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_start({"port": 1}, parser.parse_args(["start", "m-1", "--moe-cache-mib", "0"]))
                cli.cmd_start({"port": 1}, parser.parse_args(["start", "m-1"]))
        self.assertEqual([body["options"] for body in sent if body], [{"moe_cache_mib": 0}, {}])
        for bad in (["--load-mode", "auto"], ["--moe-cache-mib", "many"], ["--moe-cache-cpu-share", "x"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["start", "m-1"] + bad)

    def test_start_takes_the_options_of_strata_nemochonk(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["start", "m-1", "--engine", "strata-nemochonk"]).engine, "strata-nemochonk")
        self.assertEqual(parser.parse_args(["calibrate", "m-1", "--engine", "strata-nemochonk"]).engine, ["strata-nemochonk"])
        sent = []
        reply = (202, {"state": "starting", "engine": "strata-nemochonk", "model_id": "m-1", "port": 1, "builds": {}, "version": "x"})
        with mock.patch.object(cli, "call", side_effect=lambda config, method, path, body=None: sent.append(body) or reply):
            with contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_start({"port": 1}, parser.parse_args(["start", "m-1", "--engine", "strata-nemochonk", "--context", "262144", "--spec", "0",
                                                              "--cpu-threads", "16", "--chunk", "2048", "--expert-profile", "off"]))
                cli.cmd_start({"port": 1}, parser.parse_args(["start", "m-1", "--spec", "0"]))  # a 0 is a value (no drafts)
        self.assertEqual([body["options"] for body in sent if body],
                         [{"max_context": 262144, "spec": 0, "cpu_threads": 16, "chunk": 2048, "expert_profile": "off"}, {"spec": 0}])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["start", "m-1", "--spec", "many"])

    def test_one_list_of_drafters_serves_the_command_and_the_engines_that_take_one(self):
        start = [action for action in cli.build_parser()._subparsers._group_actions[0].choices["start"]._actions if action.dest == "drafter"][0]
        self.assertEqual(tuple(start.choices), base.DRAFTERS)
        self.assertIs(llama.DRAFTERS, base.DRAFTERS)  # a drafter added to one is added to the other and to the command, or to none
        self.assertEqual(strata_q4.DRAFTERS, base.DRAFTERS[:2])  # it has no DSpark drafter, and refuses it

    def test_start_and_calibrate_take_the_engines_of_the_second_pair(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["start", "m-1", "--engine", "llama-next-vulkan"]).engine, "llama-next-vulkan")
        self.assertEqual(parser.parse_args(["calibrate", "m-1", "--engine", "llama-next-hip", "--engine", "llama-hip"]).engine,
                         ["llama-next-hip", "llama-hip"])

    def test_the_calibration_progress_lines_align_for_the_longest_engine_name(self):
        steps = [{"engine": "llama-vulkan", "state": "failed", "decode_tok_s": None, "error": "did not start"},
                 {"engine": "llama-next-vulkan", "state": "measured", "decode_tok_s": 71.25, "error": None},
                 {"engine": "strata-inkling", "state": "pending", "decode_tok_s": None, "error": None}]
        job = {"state": "done", "choice": "llama-next-vulkan", "error": None, "engines": steps}
        out = io.StringIO()
        with mock.patch.object(cli, "call", return_value=(200, {"job": job})), contextlib.redirect_stdout(out):
            code = cli.cmd_calibrate({}, argparse.Namespace(id="m-1", force=False, no_start=True, engine=None))
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual([line.split()[0] for line in lines[:3]], ["llama-vulkan", "llama-next-vulkan", "strata-inkling"])
        self.assertEqual({line.index(word) for line, word in zip(lines, ("failed", "measured", "pending"))}, {2 + len("llama-next-vulkan") + 1})
        self.assertIn("71.2 tok/s", lines[1])
        self.assertEqual(lines[3], "fastest: llama-next-vulkan")

    def test_a_calibration_in_which_no_engine_ran_says_where_to_look_and_how_to_try_again(self):
        for steps in ([{"engine": "llama-vulkan", "state": "failed", "decode_tok_s": None, "error": "no Vulkan driver"}], []):  # none: it failed in an earlier one, and is not tried again
            with self.subTest(steps=steps):
                job, out = {"state": "done", "choice": None, "error": None, "engines": steps}, io.StringIO()
                with mock.patch.object(cli, "call", return_value=(200, {"job": job})), contextlib.redirect_stdout(out):
                    code = cli.cmd_calibrate({"state_dir": "/s"}, argparse.Namespace(id="m-1", force=False, no_start=True, engine=None))
                self.assertEqual((code, out.getvalue().splitlines()[len(steps):]), (1, [
                    "fastest: no engine ran", "  the engines' own words: /s/logs", "  to try again: scripts/firemine calibrate m-1 --force"]))

    def test_wrapper_script(self):
        wrapper = os.path.join(REPO, "scripts", "firemine")
        result = subprocess.run([wrapper, "--version"], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(result.returncode, 0)
        self.assertIn("firemine", result.stdout)

    def test_classify_text_and_json(self):
        path = fixtures.qwen4exp_gguf(self.dir, name="F.gguf")
        code, out, _ = self.run_cli("classify", path)  # this machine's own hardware: no assumption about RAM
        self.assertEqual(code, 0)
        self.assertIn("choice: ", out)
        self.assertIn("llama-hip: ", out)
        self.assertIn("[ok] expert_quant", out)
        code, out, _ = self.run_cli("classify", "--json", path)
        self.assertEqual(json.loads(out)["descriptor"]["arch"], "qwen4exp")

    def test_classify_rejection(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "mmproj-x.gguf"), {"general.architecture": "clip"}, [])
        code, _, err = self.run_cli("classify", path)
        self.assertEqual(code, 2)
        self.assertIn("vision_projector", err)

    def test_add_models_matrix_remove(self):
        path = fixtures.dense_gguf(self.dir, "m.gguf")
        code, out, _ = self.run_cli("add", path)
        self.assertEqual(code, 0)
        model_id = out.split()[1]
        self.assertIn(model_id, self.run_cli("models")[1])
        self.assertIn(model_id, self.run_cli("matrix")[1])
        self.assertEqual(json.loads(self.run_cli("models", "--json")[1])["models"][0]["id"], model_id)
        self.assertEqual(self.run_cli("add", path)[0], 2)  # already registered
        self.assertEqual(self.run_cli("remove", model_id)[0], 0)
        self.assertEqual(self.run_cli("remove", model_id)[0], 1)

    def no_engine(self) -> dict:
        """The variables that lead every engine nowhere: `serve` says which engine of this computer is broken before it says where it serves, and a test must not hang on that."""
        return {variable: os.path.join(self.dir, "not-built") for variable, (key, _) in cli.config_module._ENV.items() if key[-1] in ("exe", "python", "root", "server_bin")}

    def test_serve_lock_and_sigterm(self):
        port = free_port(ports.port_base("other"))
        argv = [sys.executable, "-m", "firemine", "serve", "--port", str(port)] + self.base
        server = subprocess.Popen(argv, cwd=REPO, env={**os.environ, **self.no_engine()}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            self.assertIn("Control Center: http://127.0.0.1:%d/" % port, server.stdout.readline())
            code, out, _ = self.run_cli("status", "--port", str(port))
            self.assertEqual(code, 0)
            self.assertIn("engine: stopped", out)
            second = subprocess.run(argv[:5] + [str(free_port(ports.port_base("other") + 10))] + self.base, cwd=REPO, capture_output=True,
                                    text=True, timeout=30)
            self.assertEqual(second.returncode, 1)
            self.assertIn("already drives GPU 0", second.stderr)
            server.send_signal(signal.SIGTERM)
            self.assertEqual(server.wait(timeout=10), 128 + signal.SIGTERM)
        finally:
            server.kill()
            server.wait()
            server.stdout.close()

    def reservation_of(self, pid, ticks) -> str:
        """The record of a GPU reservation that a launcher before left (`run/gpu-reservation.json`), its holder being process `pid`; returns its path."""
        run = os.path.join(self.dir, "state", "run")
        os.makedirs(run, exist_ok=True)
        path = os.path.join(run, "gpu-reservation.json")
        with open(path, "w") as stream:
            json.dump({"id": "r1", "by": "overgear", "reason": "series s1", "ttl_s": 60, "since": 0.0, "pid": pid, "pid_start": ticks}, stream)
        return path

    def test_a_local_command_neither_takes_up_a_reservation_nor_deletes_it(self):
        """During a series `firemine models` said on stderr that the reservation was "taken up again after a restart of the launcher": no launcher had restarted."""
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        for pid, ticks in ((os.getpid(), start_ticks(os.getpid())), (gone.pid, 1)):
            path = self.reservation_of(pid, ticks)
            code, _, err = self.run_cli("models")
            self.assertEqual((code, err), (0, ""))
            self.assertTrue(os.path.exists(path))  # it is the launcher's to drop

    def test_serve_takes_up_the_reservation_of_a_holder_that_runs(self):
        self.reservation_of(os.getpid(), start_ticks(os.getpid()))
        port = free_port(ports.port_base("other"))
        server = subprocess.Popen([sys.executable, "-m", "firemine", "serve", "--port", str(port)] + self.base, cwd=REPO, env={**os.environ, **self.no_engine()},
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            self.assertIn("GPU reservation of overgear (series s1) taken up again after a restart of the launcher", server.stdout.readline())
            self.assertIn("Control Center: ", server.stdout.readline())
            with urllib.request.urlopen("http://127.0.0.1:%d/api/status" % port, timeout=20) as answer:
                self.assertEqual(json.load(answer)["gpu_reservation"]["by"], "overgear")
        finally:
            server.terminate()
            server.wait(timeout=30)
            server.stdout.close()

    def fake_machine(self) -> str:
        """The root of a machine the launcher can be told to read (`FIREMINE_ROOT`): the card and the processes of `fixtures.fake_sysfs`, a card of 32 GiB with 1.2 GiB in use and the RAM of
        a computer with 1 GiB of it available. A model of a few kilobytes needs the card only, so what the real machine holds (an engine of 47 GiB of RAM and most of the card's memory) decides nothing."""
        root = fixtures.fake_sysfs(os.path.join(self.dir, "machine"), display=False)
        with open(os.path.join(root, "proc", "meminfo"), "w") as stream:
            stream.write("MemTotal:       131072000 kB\nMemFree:  1000 kB\nMemAvailable:   1048576 kB\n"
                         "Cached:   4194304 kB\nAnonPages:  2097152 kB\nSwapCached:  0 kB\nSwapTotal:  8388608 kB\nSwapFree:  7340032 kB\n")
        return root

    def hold(self, root, vram_mib, ram_mib):
        """The fake machine `root` once an engine holds `vram_mib` more of its card and `ram_mib` of the RAM that was available."""
        with open(os.path.join(root, "sys", "devices", "pci0000:00", "0000:03:00.0", "mem_info_vram_used"), "w") as stream:
            stream.write("%d\n" % ((1200 + vram_mib) << 20))
        path = os.path.join(root, "proc", "meminfo")
        with open(path) as stream:
            text = stream.read()
        with open(path, "w") as stream:
            stream.write(text.replace("MemAvailable:   1048576 kB", "MemAvailable:   %d kB" % (1048576 - ram_mib * 1024)))

    def test_the_local_commands_decide_as_if_the_engine_that_runs_had_stopped(self):
        """While the launcher's engine holds the card, `firemine opencode` counted its memory as another program's: it wrote into the user's opencode configuration
        a list without the models that do not fit beside it, the running one first, and with shorter contexts. So it was while overgear measured on the card."""
        path = fixtures.dense_gguf(self.dir)  # 15 GB of weights on a card of 32
        not_built = os.path.join(self.dir, "not-built")
        machine = self.fake_machine()
        environment = {cli.ROOT_VARIABLE: machine, "FIREMINE_LLAMA_VULKAN_SERVER": fixtures.engine_wrapper(self.dir, "llama-server", "llama"),
                       "FIREMINE_LLAMA_HIP_SERVER": not_built, "FIREMINE_LLAMA_NEXT_VULKAN_SERVER": not_built, "FIREMINE_LLAMA_NEXT_HIP_SERVER": not_built}
        run_dir = os.path.join(self.dir, "state", "run")
        os.makedirs(run_dir)
        engine = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.addCleanup(lambda: (engine.kill(), engine.wait()))

        def entry():
            with mock.patch.dict(os.environ, environment), mock.patch.object(cli.hardware, "process_ram_mib", return_value=900), \
                    mock.patch.object(cli.hardware, "process_vram_mib", return_value=26000):
                code, out, err = self.run_cli("opencode", "--print")
            self.assertEqual(code, 0, err)
            return json.loads(out)["provider"]["firemine"]["models"]

        with mock.patch.dict(os.environ, environment):
            self.assertEqual(self.run_cli("add", path)[0], 0)
        free = entry()
        self.assertEqual(len(free), 1)
        self.hold(machine, 26000, 900)
        taken = entry()  # nothing says whose memory it is: another program's, which stays
        self.assertNotEqual(taken, free)
        records = {"engine.json": {"pid": engine.pid, "start_ticks": start_ticks(engine.pid), "engine": "llama-vulkan", "model_id": "m", "port": 1},
                   "gpu-reservation.json": {"id": "0" * 16, "by": "overgear", "reason": "series", "ttl_s": 120, "since": 0.0, "pid": engine.pid, "pid_start": start_ticks(engine.pid)}}
        for name, record in records.items():
            began = "start_ticks" if name == "engine.json" else "pid_start"
            for found, expected in ((record, free), ({**record, began: 1}, taken), ({**record, "pid": None}, taken), ({}, taken), ([], taken), (None, taken)):
                with self.subTest(record=name, found=found):  # what a launcher that is gone left behind is nobody's: its process id may be another program's now
                    with open(os.path.join(run_dir, name), "w") as stream:
                        stream.write("{" if found is None else json.dumps(found))
                    self.assertEqual(entry(), expected)
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(run_dir, name))

    def test_the_server_names_the_broken_engines_when_it_starts(self):
        """They are looked at once before the port is bound, so that no request waits for that; the journal of the service then says why a model does not start."""
        with open(os.path.join(self.dir, "none.json"), "w") as stream:
            json.dump({"claude_code": {"web": False}}, stream)
        program = os.path.join(self.dir, "strata")
        with open(program, "w") as stream:
            stream.write("#!/bin/sh\n")
        os.chmod(program, 0o755)  # it is there, and the Python of both leads nowhere
        environment = {**self.no_engine(), cli.ROOT_VARIABLE: self.fake_machine(), "FIREMINE_STRATA_EXE": program, "FIREMINE_STRATA_Q4_EXE": program}
        apps, said = [], []

        def make_server(app, *args, **kwargs):
            apps.append(app)
            said.extend(sys.stderr.getvalue().splitlines())
            raise SystemExit(0)

        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        with mock.patch.dict(os.environ, environment), mock.patch.object(cli.httpd, "make_server", make_server):
            model = self.run_cli("add", fixtures.small_gguf(self.dir))[1].split()[1]
            cli.Registry(os.path.join(self.dir, "data")).set_start(model, {"engine": "strata-q4", "options": {}})
            with self.assertRaises(SystemExit):
                self.run_cli("serve", "--port", "1")
        self.assertEqual(said, ["firemine: Il motore strata non parte: manca il suo ambiente Python.", "firemine: Il motore di small non parte: manca il suo ambiente Python."])
        apps[0].supervisor.on_ready("strata")  # from here on each good start is kept, with the versions of the machine that the launcher was told to read
        with open(os.path.join(apps[0].config["state_dir"], "system.json")) as stream:
            self.assertIsNone(json.load(stream)["engines"]["strata"]["kernel"])

    def test_a_launcher_that_stops_records_no_failure_of_the_engine_it_was_calibrating(self):
        """`systemctl --user restart firemine-serve` in the middle of a calibration: the engine ends because the launcher stops it, and was recorded as one that does
        not run on this machine whenever the calibration saw it end before the process was gone."""
        with open(os.path.join(self.dir, "none.json"), "w") as stream:
            json.dump({"claude_code": {"web": False}}, stream)
        not_built = os.path.join(self.dir, "not-built")
        environment = {cli.ROOT_VARIABLE: self.fake_machine(), "FIREMINE_LLAMA_HIP_SERVER": not_built, "FIREMINE_LLAMA_NEXT_VULKAN_SERVER": not_built,
                       "FIREMINE_LLAMA_NEXT_HIP_SERVER": not_built,
                       "FIREMINE_LLAMA_VULKAN_SERVER": fixtures.engine_wrapper(self.dir, "llama-server", "llama", "--fake-load-s", "60")}
        apps = []

        class Server:
            """The launcher's HTTP server, until the launcher is told to stop: a calibration begins, and its engine is loading."""

            def serve_forever(server):
                app = apps[0]
                app.calibrate(app.register(fixtures.small_gguf(self.dir), {})["id"], False, False)
                self.assertTrue(helpers.wait_until(lambda: app.supervisor.status()["pid"], 20), app.calibrator.job())
                raise SystemExit(128 + signal.SIGTERM)

            def server_close(server):
                pass

        shutdown = cli.Supervisor.shutdown

        def seen_by_the_calibration(supervisor):
            shutdown(supervisor)
            self.assertTrue(helpers.wait_until(lambda: not apps[0].calibrator.running(), 30))

        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        with mock.patch.dict(os.environ, environment), mock.patch.object(cli.httpd, "make_server", lambda app, *args, **kwargs: apps.append(app) or Server()), \
                mock.patch.object(cli.Supervisor, "shutdown", seen_by_the_calibration), self.assertRaises(SystemExit):
            self.run_cli("serve", "--port", "1")
        job = apps[0].calibrator.job()
        self.assertEqual((job["state"], [step["state"] for step in job["engines"]]), ("failed", ["failed"]), job)
        self.assertEqual(job["error"], "stopped before every engine was measured")  # cancelled before the engine was stopped, whatever its end looks like
        self.assertEqual(apps[0].calibrator.failures(job["model_id"], apps[0].hardware_key(apps[0].hardware_fn())), {})

    def bench(self, *states, running="m-1", queue=(), paused=None):
        """(the calls that `firemine bench m-1` makes to a launcher whose engine has the model `running` and goes through `states`, with `queue` as its waiting pictures
        and clips and `paused` as what keeps them; what it prints)."""
        states, asked, out = iter(states), [], io.StringIO()

        def call(config, method, path, body=None):
            asked.append((path, body))
            if path == "/api/status":
                return 200, {"engine": {"state": next(states), "model_id": running, "error": None}}
            if path == "/api/media/jobs":
                return 200, {"job": None, "queue": list(queue), "paused": paused, "failed": []}
            if path == "/api/bench":
                return 202, {"job": {"state": "done", "record": {"workloads": [], "exceptions": []}}}
            return 202, {}

        with mock.patch.object(cli, "call", call), mock.patch.object(cli.time, "sleep"), contextlib.redirect_stdout(out):
            self.assertEqual(cli.cmd_bench({"engine_stop_grace_s": 1, "engine_start_timeout_s": 1}, argparse.Namespace(id="m-1", suite="quick")), 0)
        return asked, out.getvalue()

    def test_bench_waits_for_an_engine_that_is_still_stopping(self):
        """`firemine stop` and then `firemine bench ID`: the start was asked for while the engine was still ending, and refused with `engine_busy`."""
        paths = [path for path, _ in self.bench("stopping", "stopping", "stopped", "ready")[0]]
        self.assertEqual([path for path in paths[:paths.index("/api/engine/start")] if path != "/api/media/jobs"][-1], "/api/status")
        self.assertEqual(paths.count("/api/status"), 4)  # the start is asked for once the engine is `stopped`, the benchmark once the new one is `ready`

    def test_bench_does_not_hold_the_queue_of_pictures_and_clips_and_says_that_some_wait(self):
        """Its stop is a program's: the queue goes on by itself after the benchmark. Before, it waited for a press of "Riprendi", and nothing on the terminal said so."""
        told, owner = ({"code": code, "by": None, "message": "x", "owner": owner} for code, owner in (("engine_told_to_stop", False), ("interrupted", True)))
        asked, printed = self.bench("ready", "stopped", "ready", running="ltx", queue=({"id": "1"}, {"id": "2"}), paused=told)
        self.assertIn(("/api/engine/stop", {}), asked)
        self.assertIn("2 pictures or clips wait in the queue: it goes on by itself once the benchmark is over", printed)
        self.assertNotIn("wait in the queue", self.bench("ready", "stopped", "ready", running="ltx")[1])
        self.assertNotIn("by itself", self.bench("ready", "stopped", "ready", running="ltx", queue=({"id": "1"},), paused=owner)[1])  # it waited for its user before

    def test_stop_is_a_person_s_and_says_when_the_queue_waits(self):
        engine = {"state": "stopping", "engine": "comfyui", "model_id": "m-1", "port": 1}
        for held in (True, False):
            sent = []

            def call(config, method, path, body=None):
                sent.append((path, body))
                return 202, {"version": "x", "builds": {}, **engine, "queue_held": held}

            with self.subTest(held=held), mock.patch.object(cli, "call", call):
                code, printed, _ = self.run_cli("stop")
                self.assertEqual((code, sent[0]), (0, ("/api/engine/stop", {"hold_queue": True})))
                self.assertEqual("the queue of pictures and clips waits: it goes on with Riprendi" in printed, held)

    def test_start_bench_stop_through_a_running_launcher(self):
        port = free_port(ports.port_base("other"))
        # the launcher's engines run in its own slice, which stays when they end: stopped at the end, as no launcher serves on that port then
        self.addCleanup(subprocess.run, ["systemctl", "--user", "stop", launcher_slice(port)], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, check=False)
        wrapper = fixtures.engine_wrapper(self.dir, "llama-server", "llama", "--fake-chunk-delay-s", "0.01")
        env = {**os.environ, **self.no_engine(), "FIREMINE_LLAMA_VULKAN_SERVER": wrapper, "FIREMINE_PORT": str(port), "FIREMINE_ROOT": self.fake_machine()}  # one runnable engine
        path = fixtures.small_gguf(self.dir)
        with open(self.base[1], "w") as stream:  # its engine looks for a port in this process's block, not from llama.cpp's real base
            json.dump({"llama": {"llama-vulkan": {"port_base": ports.port_base("llama-vulkan")}}}, stream)
        server = subprocess.Popen([sys.executable, "-m", "firemine", "serve"] + self.base, cwd=REPO, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def run(*args):
            return subprocess.run([sys.executable, "-m", "firemine", *args] + self.base, cwd=REPO, env=env,
                                  capture_output=True, text=True, timeout=120)

        try:
            self.assertIn("Control Center", server.stdout.readline())
            with urllib.request.urlopen("http://127.0.0.1:%d/api/hardware" % port, timeout=20) as answer:  # the launcher reads the fake machine, not this one
                seen = json.load(answer)
            self.assertEqual((seen["ram_available_mib"], seen["gpus"][0]["vram_total_mib"], seen["gpus"][0]["vram_used_mib"]), (1024, 32624, 1200))
            model_id = run("add", path).stdout.split()[1]
            started = run("start", model_id, "--wait")
            self.assertEqual(started.returncode, 0, started.stdout + started.stderr)
            self.assertIn("engine: ready llama-vulkan " + model_id, started.stdout)
            benched = run("bench", "--suite", "quick")
            self.assertEqual(benched.returncode, 0, benched.stdout + benched.stderr)
            self.assertIn("decode-128   decode tok/s median", benched.stdout)
            stopped = run("stop")
            self.assertEqual(stopped.returncode, 0)
            self.assertIn("engine: stopping", stopped.stdout)
        finally:
            server.terminate()
            server.wait(timeout=30)
            server.stdout.close()

    def cut_files(self) -> dict:
        """The four files that the launcher cannot work without, each cut in the middle as a power-off leaves one, with its last good copy beside it: what each held, by path."""
        settings, data = self.base[1], os.path.join(self.dir, "data")
        cli.config_module.write(settings, {"claude_code": {"web": False}, "port": 1})  # nobody listens there: a command that a defect lets through must not reach the user's launcher at the default port
        self.assertEqual(self.run_cli("add", fixtures.small_gguf(self.dir))[0], 0)
        cli.BenchDB(data).add({"id": "r1", "created_at": 1})
        calibrate.Calibrator(None, data)._record_failure("m\nk", "llama-hip", "no device")
        held = {}
        for path in (settings, *(os.path.join(data, name) for name in ("registry.json", "bench.json", "calibration.json"))):
            copied = time.mktime((2026, 12, 21, 14, 5, 0, 0, 0, -1))
            os.utime(path + ".good", (copied, copied))
            with open(path, "r+b") as stream:
                held[path] = stream.read()
                stream.truncate(len(held[path]) // 2)
        return held

    def serve(self) -> tuple:
        """`firemine serve` until its port is bound and it begins to serve: (its App, the lines of its error output that are about a copy)."""
        served, err = [], io.StringIO()

        class Server:
            def serve_forever(server):
                raise KeyboardInterrupt

            def server_close(server):
                pass

        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        with mock.patch.object(cli.httpd, "make_server", lambda app, *args, **kwargs: served.append(app) or Server()), contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main([*self.base, "serve", "--port", "1"]), 0)
        return served[0], [line for line in err.getvalue().splitlines() if "copia" in line]

    def test_serve_starts_from_the_copies_and_says_so(self):
        """A power-off that had cut the configuration ended `serve`, and systemd gave it up after five tries."""
        held = self.cut_files()
        app, said = self.serve()
        self.assertEqual([item["file"] for item in app.recovered], list(held))
        first_words = ("Le impostazioni erano rovinate", "L'elenco dei modelli era rovinato", "Le misure di velocità erano rovinate", "Le prove dei motori erano rovinate")
        for (path, whole), item, words in zip(held.items(), app.recovered, first_words):
            self.assertEqual(item["says"], "%s: uso la copia del 21/12 alle 14:05. Il file rovinato è %s." % (words, item["broken"]))
            self.assertEqual(sorted(item), ["at", "broken", "copy_at", "file", "says"])
            self.assertAlmostEqual(item["at"], time.time(), delta=60)
            with open(path, "rb") as now, open(item["broken"], "rb") as broken:
                self.assertEqual((now.read(), broken.read()), (whole, whole[:len(whole) // 2]))
        self.assertEqual(said, ["firemine: " + item["says"] for item in app.recovered])
        self.assertIs(app.config["claude_code"]["web"], False)  # the settings were made whole before they were read
        self.assertEqual((len(app.registry.list()), len(app.benchdb.records())), (1, 1))
        app, said = self.serve()
        self.assertEqual((app.recovered, said), ([], []))

    def test_serve_keeps_what_was_edited_by_hand_and_is_read_well(self):
        settings = self.base[1]
        for port in (9000, 9001):
            with open(settings, "w") as stream:
                json.dump({"claude_code": {"web": False}, "port": port}, stream)
            self.serve()
            with open(settings, "rb") as stream, open(settings + ".good", "rb") as copy:
                self.assertEqual(stream.read(), copy.read())

    def test_serve_copies_each_file_while_no_other_program_can_write_it(self):
        """A write between the reading of the file and the move of its copy left the older text in the copy, over the one that the write had made of the newer."""
        files, made, beside = self.cut_files(), [], cli.jsonstore.beside
        for path, whole in files.items():
            with open(path, "wb") as stream:
                stream.write(whole + b"\n")  # edited by hand: this start makes its copy

        def making(path, data, mode):
            if path.endswith(".good"):
                with open(path.removesuffix(".good") + ".lock", "a") as lock, self.assertRaises(BlockingIOError, msg=path):  # every program that writes the file takes it first
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                made.append(path)
            return beside(path, data, mode)

        with mock.patch.object(cli.jsonstore, "beside", making):
            self.serve()
        self.assertEqual(made, [path + ".good" for path in files])

    def test_no_other_command_touches_a_cut_file(self):
        """They end with the error of before, and leave the file to the launcher: it may be running, with the whole of it in its memory."""
        held = self.cut_files()
        there = {name: sorted(os.listdir(os.path.join(self.dir, name))) for name in (".", "data")}
        for name, commands in (("none.json", (("models",), ("status",), ("stop",))), ("registry.json", (("models",), ("matrix",), ("opencode", "--print")))):
            for command in commands:
                with self.subTest(command=command, cut=name):
                    code, _, err = self.run_cli(*command)
                    self.assertEqual((code, err.count("\n"), name in err), (1, 1, True), err)
            if name == "none.json":
                with open(self.base[1], "wb") as stream:  # whole again, so that the commands reach the registry
                    stream.write(held[self.base[1]])
        self.assertEqual({name: sorted(os.listdir(os.path.join(self.dir, name))) for name in there}, there)
        for path, whole in list(held.items())[1:]:
            self.assertEqual(os.path.getsize(path), len(whole) // 2)

    def test_start_and_bench_wait_until_the_card_is_said_not_to_answer(self):
        """A start that hangs is given up after 1800 s, gets its SIGKILL 15 s later, and is `stuck` 60 s after that. An engine that `bench` stops first, to measure another model, is `stuck` after 75 s."""
        started, benched = "error: " + CARD_STUCK, "firemine: the engine did not become ready: " + CARD_STUCK
        for command, serves, hangs_s, sentence in ((("start", "m-1", "--wait"), None, 1875, started), (("bench", "m-1"), None, 1875, benched), (("bench", "m-1"), "m-0", 75, "firemine: refused: " + CARD_STUCK)):
            clock, asked = [0.0], []

            def call(config, method, path, body=None):
                engine = {"engine": "llama-vulkan", "model_id": serves or "m-1", "port": 1, "error": None, "state": "ready" if serves else "stopped"}
                if asked:
                    engine.update({"state": "stuck", "error": CARD_STUCK} if clock[0] - asked[0][0] >= hangs_s else {"state": asked[0][1]})
                if method == "POST":
                    if engine["state"] == "stuck":
                        raise cli.CliError("refused: " + CARD_STUCK)
                    self.assertEqual(asked, [], engine)  # nothing is asked of a launcher whose engine has not ended
                    asked.append((clock[0], "stopping" if path.endswith("/stop") else "starting"))
                return 200, {"version": "x", "builds": {}, "engine": engine, "paused": None} if method == "GET" else engine  # its status, and its queue of pictures, which nothing keeps

            time_ = mock.Mock(monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds))
            with self.subTest(command=command, serves=serves), mock.patch.object(cli, "call", call), mock.patch.object(cli, "time", time_):
                code, out, err = self.run_cli(*command)
                self.assertEqual((code, (out + err).splitlines()[-1]), (1, sentence))
                self.assertLess(clock[0], hangs_s + 5)

    def test_claude_starts_claude_code_on_a_model(self):
        models = {"a": {"limit": {"context": 1000}}, "b": {"limit": {"context": 524288}}}
        engine = {"state": "stopped", "model_id": None}

        def fake_call(config, method, path, body=None):
            return 200, ({"entry": {"models": models}} if path == "/api/opencode" else {"engine": engine})

        config = {"host": "0.0.0.0", "port": 8080, "api_key": None, "claude_code": {"bin": "/bin/echo"}}
        with mock.patch.object(cli, "call", fake_call), mock.patch.object(cli.os, "execvpe") as execute:
            for model_args, ready, chosen in ((["--model", "b"], None, "b"), ([], None, "a"), ([], "b", "b")):
                engine.update(state="ready" if ready else "stopped", model_id=ready)
                args = cli.build_parser().parse_args(["claude", *model_args, "--", "-p", "hi"])
                with contextlib.redirect_stderr(io.StringIO()):
                    cli.cmd_claude(config, args)
                program, argv, env = execute.call_args.args
                self.assertEqual((program, argv), ("/bin/echo", ["/bin/echo", *cli.opencode.claude_code_arguments(False), "-p", "hi"]))
                self.assertEqual(argv[1:4], ["--strict-mcp-config", "--setting-sources", "project,local"])  # a light session
                self.assertIn("--settings", argv)  # the status line with the speed, for this run only
                self.assertEqual((env["ANTHROPIC_MODEL"], env["ANTHROPIC_BASE_URL"], env["ANTHROPIC_AUTH_TOKEN"]),
                                 (chosen, "http://127.0.0.1:8080", "firemine"))
                self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], str(models[chosen]["limit"]["context"]))
            args = cli.build_parser().parse_args(["claude", "--model", "zzz"])
            with self.assertRaises(cli.CliError):
                cli.cmd_claude(config, args)

    def claude_on(self, models, config, ready=None, argv=()):
        """The model `firemine claude` starts Claude Code on, and what it wrote to stderr, with the registered `models`,
        `ready` the model the engine runs (None: stopped), and `config["claude_code"]["model"]` as the test sets it."""
        engine = {"state": "ready" if ready else "stopped", "model_id": ready}

        def fake_call(_, method, path, body=None):
            return 200, ({"entry": {"models": models}} if path == "/api/opencode" else {"engine": engine})

        config = {"host": "127.0.0.1", "port": 8080, "api_key": None, **config}
        stderr = io.StringIO()
        with mock.patch.object(cli, "call", fake_call), mock.patch.object(cli.os, "execvpe") as execute, \
                contextlib.redirect_stderr(stderr):
            cli.cmd_claude(config, cli.build_parser().parse_args(["claude", *argv, "--", "-p", "hi"]))
        env = execute.call_args.args[2]
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], str(models[env["ANTHROPIC_MODEL"]]["limit"]["context"]))
        return env["ANTHROPIC_MODEL"], stderr.getvalue()

    BRAINS = {"a": {"limit": {"context": 1000}}, "b": {"limit": {"context": 524288}}, "c": {"limit": {"context": 4096}}}

    def test_claude_takes_the_configured_brain(self):
        """`claude_code.model`, a runnable registered model, is the default of `firemine claude`: before the ready model
        and before the first one."""
        config = {"claude_code": {"bin": "/bin/echo", "model": "c"}}
        for ready in (None, "a", "b", "c"):
            model, stderr = self.claude_on(self.BRAINS, config, ready)
            self.assertEqual(model, "c", ready)
            self.assertNotIn("claude_code.model", stderr)

    def test_claude_ignores_a_brain_that_is_not_runnable(self):
        """A brain no engine can run (or that is not registered) is said on stderr, and the rule of before applies: the
        ready model, else the first runnable one."""
        config = {"claude_code": {"bin": "/bin/echo", "model": "zzz"}}
        for ready, chosen in ((None, "a"), ("b", "b"), ("gone", "a")):
            model, stderr = self.claude_on(self.BRAINS, config, ready)
            self.assertEqual(model, chosen, ready)
            self.assertIn("firemine: claude_code.model zzz is not a runnable registered model", stderr)
        # no brain, or an empty one: nothing to say
        for config in ({"claude_code": {"bin": "/bin/echo"}}, {"claude_code": {"bin": "/bin/echo", "model": None}}):
            self.assertEqual(self.claude_on(self.BRAINS, config, "b"), ("b", "firemine: Claude Code on b\n"))

    def test_claude_takes_the_brain_that_the_file_names_now(self):
        """The brain is the one key of the configuration that is read when it is used: a command whose configuration was loaded before a switch starts on the new one."""
        config = {"config_file": os.path.join(self.dir, "none.json"), "claude_code": {"bin": "/bin/echo", "model": "a"}}
        self.assertEqual(self.claude_on(self.BRAINS, config, "b")[0], "a")  # no such file: what was loaded
        cli.config_module.write(config["config_file"], {"claude_code": {"model": "c"}})
        self.assertEqual(self.claude_on(self.BRAINS, config, "b"), ("c", "firemine: Claude Code on c\n"))
        cli.config_module.write(config["config_file"], {"claude_code": {"model": "zzz"}})
        model, stderr = self.claude_on(self.BRAINS, config, "b")
        self.assertEqual(model, "b")
        self.assertIn("firemine: claude_code.model zzz is not a runnable registered model", stderr)

    def test_an_explicit_model_beats_the_brain(self):
        """`--model` names the model of that run, a runnable brain or not, and then the brain is not mentioned."""
        for brain in ("c", "zzz"):
            config = {"claude_code": {"bin": "/bin/echo", "model": brain}}
            model, stderr = self.claude_on(self.BRAINS, config, "b", ["--model", "a"])
            self.assertEqual(model, "a")
            self.assertNotIn("claude_code.model", stderr)

    def test_claude_adds_skip_permissions_only_when_configured_and_not_refused(self):
        """`claude_code.skip_permissions` adds --dangerously-skip-permissions; `--no-skip-permissions` keeps it out of one run
        (a headless run whose --allowedTools list must hold: `--allowedTools` denies nothing under the skip flag)."""
        models = {"a": {"limit": {"context": 1000}}}

        def fake_call(config, method, path, body=None):
            return 200, ({"entry": {"models": models}} if path == "/api/opencode" else {"engine": {"state": "stopped", "model_id": None}})

        skip = "--dangerously-skip-permissions"
        with mock.patch.object(cli, "call", fake_call), mock.patch.object(cli.os, "execvpe") as execute:
            for configured, extra, skipped in ((True, [], True), (True, ["--no-skip-permissions"], False),
                                               (False, [], False), (False, ["--no-skip-permissions"], False)):
                config = {"host": "127.0.0.1", "port": 8080, "api_key": None,
                          "claude_code": {"bin": "/bin/echo", "skip_permissions": configured}}
                args = cli.build_parser().parse_args(["claude", *extra, "--", "-p", "hi"])
                with contextlib.redirect_stderr(io.StringIO()):
                    cli.cmd_claude(config, args)
                argv = execute.call_args.args[1]
                self.assertEqual(skip in argv, skipped, (configured, extra))
                self.assertEqual(argv[-2:], ["-p", "hi"], (configured, extra))

    def test_claude_turns_the_memory_off_only_when_asked(self):
        """`--no-memory` sets Claude Code's own switch for that run; without it the user's session keeps its memory, even when this process was started from a session that has none."""
        models = {"a": {"limit": {"context": 1000}}}

        def fake_call(config, method, path, body=None):
            return 200, ({"entry": {"models": models}} if path == "/api/opencode" else {"engine": {"state": "stopped", "model_id": None}})

        config = {"host": "127.0.0.1", "port": 8080, "api_key": None, "claude_code": {"bin": "/bin/echo"}}
        for parent in ({}, {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}, {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "0"}):
            for extra, value in ([], None), (["--no-memory"], "1"):
                with self.subTest(parent=parent, extra=extra), mock.patch.object(cli, "call", fake_call), mock.patch.object(cli.os, "execvpe") as execute, \
                        mock.patch.dict(os.environ, parent), contextlib.redirect_stderr(io.StringIO()):
                    cli.cmd_claude(config, cli.build_parser().parse_args(["claude", *extra, "--", "-p", "hi"]))
                    _program, argv, env = execute.call_args.args
                    self.assertEqual(env.get("CLAUDE_CODE_DISABLE_AUTO_MEMORY"), value)
                    self.assertEqual(argv, ["/bin/echo", *cli.opencode.claude_code_arguments(False), "-p", "hi"])

    def test_remote_commands_without_a_launcher(self):
        # a port nobody listens on, so a launcher running on this machine's 8080 does not answer the test
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with open(os.path.join(self.dir, "none.json"), "w") as f:
            json.dump({"port": port}, f)
        code, _, err = self.run_cli("status")
        self.assertEqual(code, 1)
        self.assertIn("start it with `scripts/firemine serve` in another terminal", err)

    def test_serve_says_which_port_is_taken_and_how_to_give_another(self):
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            port = other.getsockname()[1]
            with mock.patch.dict(os.environ, self.no_engine()), mock.patch.object(cli.signal, "signal"):
                code, out, err = self.run_cli("serve", "--port", str(port))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("another program uses port %d: give firemine another one with `export FIREMINE_PORT=%d` in each terminal" % (port, port + 10), err)

    def test_another_program_on_the_port_is_told_from_the_launcher(self):
        """llama-server's own port is 8080 too: its answers are JSON, and a web server's are not."""
        for status, body in ((404, b'{"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}}'), (404, b"<html>not here</html>"), (200, b"<html>hello</html>"), (404, b"[]")):
            class Other(http.server.BaseHTTPRequestHandler):
                def do_POST(self):
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, *words):
                    pass

            with self.subTest(status=status, body=body), http.server.HTTPServer(("127.0.0.1", 0), Other) as server:
                threading.Thread(target=server.handle_request, daemon=True).start()
                port = server.server_address[1]
                code, _, err = self.run_cli("calibrate", "m-1", "--port", str(port))
                self.assertEqual((code, err), (1, "firemine: port %d answers, but not as firemine's launcher: another program is there. Start `scripts/firemine serve` on another port, "
                                                  "with `export FIREMINE_PORT=%d` in each terminal\n" % (port, port + 10)))


if __name__ == "__main__":
    unittest.main()
