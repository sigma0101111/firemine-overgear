import ast
import contextlib
import errno
import http.client
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from firemine import calibrate, httpd, mediajobs, supervisor
from firemine.engines import LlamaAdapter

from . import fixtures, helpers, ports


class SupervisorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.state = os.path.join(self.dir, "state")
        self.supervisor = supervisor.Supervisor(self.state, start_timeout_s=helpers.patient(20), stop_grace_s=2, poll_interval_s=0.1)
        self.model = helpers.llama_model(self.dir)

    def tearDown(self):
        self.supervisor.stop(wait=True)
        self.tmp.cleanup()

    def start(self, adapter, options=None):
        return self.supervisor.start(adapter, self.model, options or {})

    def die_while_serving(self):
        """Wait for the engine (`--fake-die-at-chunk 1`) to be ready, and send it the request in whose answer it dies."""
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)), self.supervisor.status())
        connection = http.client.HTTPConnection("127.0.0.1", self.supervisor.ready_port(), timeout=helpers.patient(15))
        self.addCleanup(connection.close)
        connection.request("POST", "/v1/chat/completions", body='{"stream": true}')
        with self.assertRaises(http.client.IncompleteRead):
            connection.getresponse().read()

    def test_start_ready_stop(self):
        status = self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "0.5"), {"max_context": 4096})
        self.assertEqual(status["state"], "starting")
        self.assertEqual(status["engine"], "llama-vulkan")
        self.assertEqual(status["argv"][status["argv"].index("-c") + 1], "4096")
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)))
        status = self.supervisor.status()
        self.assertIsInstance(status["pid"], int)
        self.assertEqual(self.supervisor.ready_port(), status["port"])
        self.assertTrue(os.path.isfile(os.path.join(self.state, "run", "engine.json")))
        self.assertTrue(helpers.wait_until(lambda: any("ready on port" in line for line in self.supervisor.logs())))
        with open(status["log_file"]) as stream:
            self.assertIn("loading the model", stream.read())
        stopped = self.supervisor.stop(wait=True)
        self.assertEqual(stopped["state"], "stopped")
        self.assertIsNone(stopped["error"])
        self.assertIsNone(stopped["pid"])
        # how it ended is kept, a stop's too: SIGTERM to the group; no scope, so the OOM killer's count is unknown
        self.assertEqual(self.end(stopped), {"code": None, "signal": "SIGTERM", "oom_kill": None})
        self.assertRegex(self.supervisor.logs()[-1], r"^=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d end: llama-vulkan was killed by SIGTERM$")
        self.assertFalse(helpers.alive(status["pid"]))
        self.assertFalse(os.path.exists(os.path.join(self.state, "run", "engine.json")))

    def test_a_ready_engine_is_told_once_and_an_error_of_the_listener_leaves_it_ready(self):
        told = []

        def listener(engine):
            states = []
            asker = threading.Thread(target=lambda: states.append(self.supervisor.status()["state"]), daemon=True)  # another thread, as a request for the status is
            asker.start()
            asker.join(timeout=helpers.patient(5))
            told.append((engine, list(states)))  # answered while the listener is at work: the lock is free
            raise RuntimeError("no room on the disk")

        self.supervisor.on_ready = listener
        self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "0.2"))
        said = "=== on_ready failed: RuntimeError: no room on the disk"
        self.assertTrue(helpers.wait_until(lambda: said in self.supervisor.logs()), self.supervisor.logs())
        time.sleep(0.5)  # the thread that watches the engine looks five times more
        status = self.supervisor.status()
        self.assertEqual((status["state"], status["error"], told), ("ready", None, [("llama-vulkan", ["ready"])]))
        self.assertEqual(self.supervisor.logs().count(said), 1)
        self.supervisor.stop(wait=True)
        self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "10", "--fake-die-after-s", "0.3"))
        self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)))
        stopped = helpers.llama_adapter(self.dir)
        stopped.is_ready = lambda port, timeout: self.supervisor.stop() and True  # a stop that comes while the engine gives its first answer
        self.start(stopped)
        self.assertTrue(self.supervisor.wait_for(("stopped",), helpers.patient(15)))
        self.assertEqual(len(told), 1)  # neither has served: no good start

    def test_the_memory_at_the_start_is_logged_for_every_start(self):
        """What the machine had when an engine began, from /proc/meminfo, in MiB: the record the 2026-12-06 failed starts lacked."""
        reading = {"ram_free_mib": 310, "ram_available_mib": 9465, "ram_cached_mib": 12288, "ram_anon_mib": 41000, "swap_used_mib": 2170}
        with mock.patch.object(supervisor.hardware, "memory", return_value=reading):
            self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "0.2"))
        lines = [line for line in self.supervisor.logs() if line.startswith("=== ")]
        self.assertEqual(lines[0], "=== memory before the start: MemFree 310 MiB, MemAvailable 9465 MiB, Cached 12288 MiB, AnonPages 41000 MiB, "
                                   "swap in use 2170 MiB")
        self.assertIn(" start: ", lines[1])
        self.assertEqual(len(lines), 2)  # a start that drops no page cache says nothing of it
        self.assertEqual(supervisor.memory_line({}), "MemFree unknown, MemAvailable unknown, Cached unknown, AnonPages unknown, swap in use unknown")
        self.assertEqual(supervisor.memory_line({**reading, "swap_used_mib": 0}).rsplit(", ", 1)[1], "swap in use 0 MiB")

    def test_the_adapters_notes_are_logged_before_the_start_line(self):
        """LaunchSpec.notes: what an adapter left out of a start and why (ComfyUI: TunableOp without a table that serves)."""
        adapter = helpers.llama_adapter(self.dir, "--fake-load-s", "0.2")
        build = adapter.build_launch

        def with_note(*args):
            spec = build(*args)
            spec.notes = ["PyTorch TunableOp off for qwen_image21: no table"]
            return spec

        with mock.patch.object(adapter, "build_launch", with_note):
            self.start(adapter)
        lines = [line for line in self.supervisor.logs() if line.startswith("=== ")]
        self.assertEqual(lines[1], "=== PyTorch TunableOp off for qwen_image21: no table")
        self.assertIn(" start: ", lines[2])

    def test_slow_loading_engine_stays_starting(self):
        self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "3"))
        time.sleep(1.0)
        self.assertEqual(self.supervisor.status()["state"], "starting")
        self.assertIsNone(self.supervisor.ready_port())
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)))

    def test_one_engine_at_a_time(self):
        self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "5"))
        with self.assertRaises(supervisor.EngineBusy):
            self.start(helpers.llama_adapter(self.dir))

    def test_engine_dying_while_loading_is_captured(self):
        self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "10", "--fake-die-after-s", "0.5"))
        self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)))
        status = self.supervisor.status()
        self.assertEqual(self.end(status), {"code": 3, "signal": None, "oom_kill": None})
        self.assertLess(abs(status["exit"]["at"] - time.time()), 10)
        self.assertTrue(status["error"].startswith("llama-vulkan exited with code 3 while loading\n"), status["error"])
        self.assertIn("simulated engine crash", status["error"])
        self.assertNotIn(" end: ", status["error"])  # the log's own lines are not the engine's last words
        self.assertTrue(any(line.endswith(" end: llama-vulkan exited with code 3") for line in self.supervisor.logs()))
        self.assertIsNone(status["port"])

    @staticmethod
    def end(status):
        """`status["exit"]` without the time it was seen."""
        return {key: value for key, value in status["exit"].items() if key != "at"}

    def test_an_engine_killed_by_a_signal_is_failed_with_the_signals_name(self):
        """A crash is a signal, not an exit code: the job that saw "the engine stopped" can say which (a ComfyUI that crashed, 2026-12-21)."""
        for name, phase, fake in (("SIGSEGV", "loading", ("--fake-load-s", "10", "--fake-die-after-s", "0.5")), ("SIGABRT", "serving", ("--fake-die-at-chunk", "1"))):
            with self.subTest(signal=name):
                self.start(helpers.llama_adapter(self.dir, *fake, "--fake-signal", name))
                if phase == "serving":
                    self.die_while_serving()
                self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)))
                status = self.supervisor.status()
                self.assertEqual(self.end(status), {"code": None, "signal": name, "oom_kill": None})
                self.assertTrue(status["error"].startswith("llama-vulkan was killed by %s while %s\n" % (name, phase)), status["error"])
                self.assertTrue(any(line.endswith(" end: llama-vulkan was killed by " + name) for line in self.supervisor.logs()))

    def test_how_the_engine_ended_is_kept_until_the_next_start(self):
        self.start(helpers.llama_adapter(self.dir, "--fake-die-after-s", "0.3"))
        self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)))
        time.sleep(0.3)
        self.assertEqual(self.end(self.supervisor.status()), {"code": 3, "signal": None, "oom_kill": None})
        self.assertEqual(self.supervisor.stop()["exit"]["code"], 3)  # a stop of nothing changes nothing
        self.assertIsNone(self.start(helpers.llama_adapter(self.dir))["exit"])
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)))
        self.assertIsNone(self.supervisor.status()["exit"])

    def test_engine_dying_after_ready(self):
        self.start(helpers.llama_adapter(self.dir, "--fake-die-at-chunk", "1"))
        self.die_while_serving()
        self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)))
        self.assertIn("while serving", self.supervisor.status()["error"])
        self.start(helpers.llama_adapter(self.dir))  # a failed engine does not block the next start
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)))

    def test_sigterm_ignored_escalates_to_sigkill(self):
        self.supervisor.stop_grace_s = 1.0
        status = self.start(helpers.llama_adapter(self.dir, "--fake-ignore-term"))
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)))
        started = time.monotonic()
        self.assertEqual(self.supervisor.stop(wait=True, timeout=10)["state"], "stopped")
        self.assertLess(time.monotonic() - started, 6)
        self.assertFalse(helpers.alive(status["pid"]))

    def test_a_stop_that_waits_waits_for_the_stop_already_under_way(self):
        """`firemine stop` answers at once; a reservation of the GPU, or a request that names another model, then stops the engine too and waits. It was told
        `stopping` after 0 seconds, which its callers read as an engine that did not end in time (502 `stop_failed`, 409 `engine_busy`)."""
        self.supervisor.stop_grace_s = 1.0
        status = self.start(helpers.llama_adapter(self.dir, "--fake-ignore-term"))  # it ends at the SIGKILL, one second after the stop
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)))
        self.assertEqual(self.supervisor.stop()["state"], "stopping")
        self.assertEqual(self.supervisor.stop()["state"], "stopping")  # a stop that does not wait still answers at once
        self.assertEqual(self.supervisor.stop(wait=True, timeout=0.1)["state"], "stopping")  # and one that waits, no longer than it was told
        stopped = self.supervisor.stop(wait=True, timeout=10)
        self.assertEqual((stopped["state"], stopped["error"]), ("stopped", None))
        self.assertFalse(helpers.alive(status["pid"]))

    def ended(self, adapter, sent=None, serving=False):
        """(the exit code, or minus the signal that killed it, `told_to_stop`) of an engine that ended while it loaded, or once it was `serving`: at the signal
        `sent`, which this test and not the supervisor sends it, or by itself."""
        self.start(adapter)
        if serving:
            self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)), self.supervisor.status())
        elif sent is not None:
            self.assertTrue(helpers.wait_until(lambda: any("loading the model" in line for line in self.supervisor.logs())))
        if sent is not None:
            os.kill(self.supervisor.status()["pid"], sent)
        self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)), self.supervisor.status())
        end = self.supervisor.status()["exit"]
        return -signal.Signals[end["signal"]] if end["signal"] else end["code"], self.supervisor.told_to_stop()

    def shell_engine(self, script):
        """An adapter whose engine is the shell script `script`; `"$FAKE" "$@"` in it is the fake llama-server with the engine's own arguments."""
        adapter = helpers.llama_adapter(self.dir)
        with open(adapter.server_bin, "w") as stream:
            stream.write("#!/bin/sh\nfake() { '%s' '%s' --fake-mode llama \"$@\"; }\n%s\n" % (sys.executable, fixtures.FAKE_ENGINE, script))
        return adapter

    def test_an_engine_told_to_stop_from_outside_is_told_from_one_that_failed(self):
        """systemd ends the engine's scope before the launcher's service when the PC is turned off: the engine ends while the launcher, which nobody has told
        to stop yet, looks on. That says nothing of whether the engine runs here, unlike an engine that crashed, was killed for its memory or was too slow."""
        loading = helpers.llama_adapter(self.dir, "--fake-load-s", "30")
        for sent, told in ((signal.SIGTERM, True), (signal.SIGINT, True), (signal.SIGHUP, True), (signal.SIGKILL, False)):
            if signal.getsignal(sent) == signal.SIG_IGN:
                continue  # these tests run in the background of a shell, or under nohup: what they start ignores the signal too
            with self.subTest(sent=sent.name):
                self.assertEqual(self.ended(loading, sent), (-sent, told))
        self.assertEqual(self.ended(helpers.llama_adapter(self.dir), signal.SIGTERM, serving=True), (-signal.SIGTERM, True))
        # once it is loaded a real engine ends in order when it is told to: exit code 0, which none gives by itself while it serves
        in_order = self.shell_engine("trap 'exit 0' TERM; fake \"$@\" & wait")
        self.assertEqual(self.ended(in_order, signal.SIGTERM, serving=True), (0, True))
        self.assertEqual(self.ended(self.shell_engine("exit 0")), (0, False))  # it never served: a build that prints something and leaves
        self.assertEqual(self.ended(helpers.llama_adapter(self.dir, "--fake-load-s", "30", "--fake-die-after-s", "0.2")), (3, False))
        self.supervisor.start_timeout_s = 1.0  # the SIGTERM of the supervisor itself is a verdict on the start, not somebody's wish
        self.assertEqual(self.ended(helpers.llama_adapter(self.dir, "--fake-load-s", "30")), (-signal.SIGTERM, False))
        self.supervisor.start_timeout_s = helpers.patient(20)
        self.start(helpers.llama_adapter(self.dir))  # the next start is a new engine, of which nothing was said
        self.assertFalse(self.supervisor.told_to_stop())

    def test_stop_reaches_the_whole_process_group(self):
        pid_file = os.path.join(self.dir, "child.pid")
        adapter = helpers.strata_adapter(self.dir, "--fake-child-pid-file", pid_file)
        self.supervisor.start(adapter, helpers.strata_model(self.dir), {})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(15)))
        with open(pid_file) as stream:
            child = int(stream.read())
        self.assertTrue(helpers.alive(child))
        self.supervisor.stop(wait=True)
        self.assertTrue(helpers.wait_until(lambda: not helpers.alive(child), 5))

    def test_crash_does_not_leave_children(self):
        pid_file = os.path.join(self.dir, "child.pid")
        adapter = helpers.strata_adapter(self.dir, "--fake-child-pid-file", pid_file, "--fake-die-after-s", "1")
        self.supervisor.start(adapter, helpers.strata_model(self.dir), {})
        self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)))
        with open(pid_file) as stream:
            child = int(stream.read())
        self.assertTrue(helpers.wait_until(lambda: not helpers.alive(child), 5))

    def test_start_timeout(self):
        self.supervisor.start_timeout_s = 1.0
        self.start(helpers.llama_adapter(self.dir, "--fake-load-s", "60"))
        self.assertTrue(self.supervisor.wait_for(("failed",), helpers.patient(15)))
        self.assertIn("not ready after 1 s", self.supervisor.status()["error"])

    def test_missing_binary(self):
        with self.assertRaises(OSError):
            self.start(LlamaAdapter("llama-vulkan", os.path.join(self.dir, "nope")))
        status = self.supervisor.status()
        self.assertEqual(status["state"], "failed")
        self.assertIn("cannot start", status["error"])

    def test_reap_stale_engine(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        os.makedirs(os.path.join(self.state, "run"), exist_ok=True)
        with open(os.path.join(self.state, "run", "engine.json"), "w") as stream:
            ticks = supervisor.start_ticks(process.pid)
            json.dump({"pid": process.pid, "start_ticks": ticks, "engine": "llama-vulkan"}, stream)
        note = self.supervisor.reap_stale()
        self.assertIn("left running by a previous launcher", note)
        process.wait(timeout=5)
        self.assertIsNone(self.supervisor.reap_stale())

    def test_reap_ignores_a_reused_pid(self):
        os.makedirs(os.path.join(self.state, "run"), exist_ok=True)
        with open(os.path.join(self.state, "run", "engine.json"), "w") as stream:
            json.dump({"pid": os.getpid(), "start_ticks": -1, "engine": "llama-vulkan"}, stream)
        self.assertIsNone(self.supervisor.reap_stale())  # not our engine: left alone


class StuckTest(unittest.TestCase):
    """An engine that outlives the SIGKILL of its group (`helpers.lose_the_kill`), and ends when the test kills it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.state = os.path.join(self.dir, "state")
        self.run_file = os.path.join(self.state, "run", "engine.json")
        self.child_file = os.path.join(self.dir, "child.pid")
        self.model = helpers.llama_model(self.dir)
        self.lost = helpers.lose_the_kill(self)
        self.supervisor = self.supervise()

    def supervise(self):
        """A launcher's supervisor on this state folder; what it leaves running is killed at the end of the test."""
        launcher = supervisor.Supervisor(self.state, start_timeout_s=helpers.patient(20), stop_grace_s=0.3, poll_interval_s=0.05)
        self.addCleanup(lambda: self.assertTrue(helpers.end_engine(launcher), launcher.status()))
        return launcher

    def start(self, *fake) -> int:
        return self.supervisor.start(helpers.llama_adapter(self.dir, "--fake-ignore-term", *fake), self.model, {})["pid"]

    def start_with_a_child(self) -> tuple:
        """(the server's pid, its child's): Strata's server leads the group, and the engine that computes on the card is its child."""
        server = self.start("--fake-child-pid-file", self.child_file)
        self.wait("ready")
        with open(self.child_file) as stream:
            child = int(stream.read())
        self.addCleanup(helpers.kill, child)
        return server, child

    def wait(self, state, launcher=None) -> dict:
        launcher = launcher or self.supervisor
        self.assertTrue(launcher.wait_for((state,), helpers.patient(15)), launcher.status())
        return launcher.status()

    def stuck(self) -> int:
        """An engine that was serving, was stopped and is stuck; its pid."""
        pid = self.start()
        self.wait("ready")
        self.assertEqual(self.supervisor.stop()["state"], "stopping")
        self.wait("stuck")
        return pid

    def test_a_process_that_outlives_the_kill_is_stuck_and_stopped_when_it_ends_late(self):
        pid = self.stuck()
        status = self.supervisor.status()
        self.assertEqual([status[key] for key in ("engine", "model_id", "pid", "error")], ["llama-vulkan", self.model["id"], pid, "La scheda video non risponde: riavvia il PC."])
        self.assertIn("stuck", supervisor.ACTIVE_STATES)
        self.assertRegex(self.supervisor.logs()[-1], r"^=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d stuck: 0 s after the SIGKILL of the engine's group these processes live: %d \(.+\)$" % pid)
        self.assertTrue(os.path.isfile(self.run_file))
        helpers.kill(pid)
        status = self.wait("stopped")  # by itself, however late
        self.assertEqual((status["pid"], status["error"], os.path.exists(self.run_file)), (None, None, False))
        self.supervisor.start(helpers.llama_adapter(self.dir), self.model, {})  # and the card is free for the next
        self.wait("ready")
        self.assertEqual(self.supervisor.stop(wait=True)["state"], "stopped")
        self.assertEqual(self.lost, [pid])

    def test_an_engine_whose_child_outlives_the_kill_is_stuck_though_its_server_ended(self):
        for stopped in (True, False):  # the server ends at a stop, or by itself while it serves
            with self.subTest(stopped=stopped):
                server, child = self.start_with_a_child()
                if stopped:
                    self.supervisor.stop()
                helpers.kill(server)
                self.assertEqual(self.wait("stuck")["pid"], server)
                self.assertIn("these processes live: %d (" % child, self.supervisor.logs()[-1])
                helpers.kill(child)
                status = self.wait("stopped" if stopped else "failed")
                self.assertEqual(status["error"] and status["error"].splitlines()[0], None if stopped else "llama-vulkan was killed by SIGKILL while serving")

    def test_a_group_that_a_stop_is_ending_gets_no_second_grace(self):
        """The end of the server began the stop anew for its children, and nobody looked for `stuck` in that second grace: it could come after `stop_wait_s`, when who waited had gone on."""
        for late in (False, True):  # the server ends within the grace, or after the SIGKILL
            with self.subTest(late=late):
                self.lost.clear()
                self.supervisor = self.supervise()
                server, child = self.start_with_a_child()
                self.supervisor.stop()
                self.supervisor.stop_grace_s = 3600  # what a second one would last
                if late:
                    self.assertTrue(helpers.wait_until(lambda: self.lost))
                helpers.kill(server)
                self.wait("stuck")
                self.assertEqual(self.lost, [server])
                helpers.kill(child)
                self.wait("stopped")

    def test_a_start_that_was_no_good_and_hangs_ends_failed_with_its_reason(self):
        with mock.patch.object(supervisor, "foreign_listener", return_value="process 1 (another)"):  # judged when it answers, not after a time: by then no SIGTERM ends it
            pid = self.start()
            self.assertEqual(self.wait("stuck")["error"], supervisor.CARD_STUCK)
        helpers.kill(pid)
        status = self.wait("failed")
        self.assertRegex(status["error"], r"^port \d+ answers, but process 1 \(another\) holds it, not the engine this start began\n")
        self.assertEqual(self.lost, [pid])  # judged once: it is not stopped again at every look

    def test_a_stop_of_a_stuck_engine_answers_at_once(self):
        pid = self.start()
        self.wait("ready")
        began = time.monotonic()
        self.assertEqual(self.supervisor.stop(wait=True, timeout=helpers.patient(20))["state"], "stuck")
        self.assertLess(time.monotonic() - began, helpers.patient(20))  # one that waits ends there: no wait would free the card
        with mock.patch.object(self.supervisor, "wait_for", side_effect=AssertionError("it waited")):
            self.assertEqual(self.supervisor.stop(wait=True)["state"], "stuck")
        self.assertEqual(self.lost, [pid])  # and it is told nothing again
        helpers.kill(pid)
        self.wait("stopped")

    def test_a_second_engine_is_not_started_beside_a_stuck_one(self):
        pid = self.stuck()
        with self.assertRaises(supervisor.CardStuck) as raised:
            self.start()
        self.assertEqual(str(raised.exception), supervisor.CARD_STUCK)
        self.assertIsInstance(raised.exception, supervisor.EngineBusy)
        self.assertEqual((self.supervisor.status()["state"], self.supervisor.status()["pid"]), ("stuck", pid))

    def leave(self) -> subprocess.Popen:
        """A process that the launcher before this one left running with a record of it, and that no SIGTERM ends."""
        process = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(flush=True); time.sleep(600)"], start_new_session=True,
                                   stdout=subprocess.PIPE)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        process.stdout.readline()
        process.stdout.close()
        os.makedirs(os.path.dirname(self.run_file), exist_ok=True)
        with open(self.run_file, "w") as stream:
            json.dump({"pid": process.pid, "start_ticks": supervisor.start_ticks(process.pid), "engine": "strata", "model_id": "big", "port": 1}, stream)
        return process

    def test_reap_keeps_the_record_of_a_process_that_lives(self):
        process = self.leave()
        with mock.patch.object(supervisor, "STUCK_AFTER_S", 3600):  # one that needs some seconds to end is no reason to restart the PC
            self.assertEqual(self.supervisor.reap_stale(), "strata (pid %d), left running by a previous launcher, got its SIGKILL and has not ended yet" % process.pid)
            status = self.supervisor.status()
            self.assertEqual([status[key] for key in ("state", "engine", "model_id", "pid", "error")], ["stopping", "strata", "big", process.pid, None])
        status = self.wait("stuck")
        self.assertEqual([status[key] for key in ("engine", "model_id", "pid", "error")], ["strata", "big", process.pid, supervisor.CARD_STUCK])
        with open(self.run_file) as stream:
            self.assertEqual(json.load(stream)["pid"], process.pid)
        with self.assertRaises(supervisor.CardStuck):
            self.start()
        helpers.kill(process.pid)
        self.assertEqual(self.wait("stopped")["pid"], None)
        self.assertFalse(os.path.exists(self.run_file))

    def test_the_child_that_the_launcher_before_left_hanging_is_found_though_its_server_ended(self):
        server, child = self.start_with_a_child()
        self.supervisor.stop()
        helpers.kill(server)
        self.wait("stuck")
        after = self.supervise()  # a restart of the launcher, which does not free the card
        self.assertIsNotNone(after.reap_stale())
        self.assertEqual(self.wait("stuck", after)["pid"], server)
        helpers.kill(child)
        self.wait("stopped", after)

    def test_a_leader_that_nobody_collected_is_no_member(self):
        process = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        self.addCleanup(process.wait)
        self.assertTrue(helpers.wait_until(lambda: not helpers.alive(process.pid)))  # a zombie until this test collects it
        os.killpg(process.pid, 0)  # for the kernel the group is still there
        self.assertEqual(list(supervisor._members(process.pid)), [])

    def test_a_process_whose_main_thread_ended_is_a_member_while_another_thread_lives(self):
        """What a killed engine looks like whose worker thread waits in the driver: `<defunct>`, and it holds the card."""
        process = subprocess.Popen([sys.executable, "-c", "import ctypes, threading, time; threading.Thread(target=time.sleep, args=(600,)).start(); ctypes.CDLL(None).syscall(60, 0)"], start_new_session=True)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.assertTrue(helpers.wait_until(lambda: not helpers.alive(process.pid)))
        self.assertEqual([pid for pid, _, _ in supervisor._members(process.pid)], [process.pid])


class StopWaitTest(unittest.TestCase):
    def test_the_wait_for_a_stop_is_longer_than_the_time_to_stuck(self):
        """As shipped, with nothing patched. A caller whose wait ends before `stuck` can come takes a card that does not answer for an engine that is late, and never says `card_stuck`."""
        launcher = supervisor.Supervisor("no folder is made")
        self.assertGreater(launcher.stop_wait_s, launcher.stop_grace_s + supervisor.STUCK_AFTER_S)
        waits = []
        for module in (httpd, calibrate, mediajobs):
            with open(module.__file__, encoding="utf-8") as stream:
                calls = [node for node in ast.walk(ast.parse(stream.read())) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "stop"]
            given = [{word.arg: ast.unparse(word.value) for word in call.keywords} for call in calls]
            waits += [words["timeout"].rsplit(".", 1)[-1] for words in given if words.get("wait") == "True"]
        self.assertEqual(waits, ["stop_wait_s"] * 6)


class EngineProtectionTest(unittest.TestCase):
    """An engine that pins most of the RAM must be the first to go when the RAM runs out (2026-12-18: systemd-oomd killed the user's editor).
    The kernel's OOM killer goes by `oom_score_adj`, and systemd-oomd kills a whole control group, so the engine gets the highest score and,
    from the launcher, a control group of its own: a kill of the engine is not a kill of the launcher that shares its service."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.state = os.path.join(self.dir, "state")
        self.model = helpers.llama_model(self.dir)
        self.supervisors = []

    def tearDown(self):
        for run in self.supervisors:
            run.stop(wait=True)
        self.tmp.cleanup()

    def supervise(self, **kwargs):
        run = supervisor.Supervisor(self.state, start_timeout_s=helpers.patient(20), stop_grace_s=2, poll_interval_s=0.1, **kwargs)
        self.supervisors.append(run)
        return run

    def cgroup(self, pid):
        with open("/proc/%d/cgroup" % pid) as stream:
            return stream.read().strip()

    @staticmethod
    def start_line(run):
        """The log line that records the start: the engine's command line, its environment, its scope and its score."""
        return next(line for line in run.logs() if line.startswith("=== ") and " start: " in line and "memory" not in line)

    def test_the_engine_has_the_highest_oom_score(self):
        run = self.supervise()
        run.start(helpers.llama_adapter(self.dir, "--fake-load-s", "0.2"), self.model, {})
        self.assertTrue(run.wait_for(("ready",), helpers.patient(15)))
        pid = run.status()["pid"]
        with open("/proc/%d/oom_score_adj" % pid) as stream:
            self.assertEqual(int(stream.read()), supervisor.ENGINE_OOM_SCORE_ADJ)
        self.assertEqual(supervisor.ENGINE_OOM_SCORE_ADJ, 1000)  # the kernel's highest: the engine is chosen before any process that has less

    def test_the_engines_children_inherit_it(self):
        pid_file = os.path.join(self.dir, "child.pid")
        run = self.supervise()
        run.start(helpers.strata_adapter(self.dir, "--fake-child-pid-file", pid_file), helpers.strata_model(self.dir), {})
        self.assertTrue(run.wait_for(("ready",), helpers.patient(15)))
        with open(pid_file) as stream:
            child = int(stream.read())
        with open("/proc/%d/oom_score_adj" % child) as stream:
            self.assertEqual(int(stream.read()), supervisor.ENGINE_OOM_SCORE_ADJ)

    @staticmethod
    def core_row(pid):
        """The soft and hard core file size limits of process `pid`, as the kernel shows them (`/proc/<pid>/limits`)."""
        with open("/proc/%d/limits" % pid) as stream:
            return next(line.split()[4:6] for line in stream if line.startswith("Max core file size"))

    def test_the_engine_and_its_children_write_no_core(self):
        """A crashed ComfyUI handed a 45 GB core to systemd-coredump for 8 to 10 minutes (2026-12-21): the engine and every process it starts have a
        core limit of 0, soft and hard, which they see themselves, and the launcher keeps its own."""
        own = resource.getrlimit(resource.RLIMIT_CORE)
        pid_file = os.path.join(self.dir, "child.pid")
        run = self.supervise()
        run.start(helpers.strata_adapter(self.dir, "--fake-child-pid-file", pid_file), helpers.strata_model(self.dir), {})
        self.assertTrue(run.wait_for(("ready",), helpers.patient(15)))
        self.assertTrue(helpers.wait_until(lambda: any(line.startswith("child core limit") for line in run.logs())))
        self.assertIn("core limit: soft 0, hard 0", run.logs())
        self.assertIn("child core limit: soft 0, hard 0", run.logs())
        with open(pid_file) as stream:
            child = int(stream.read())
        self.assertEqual(self.core_row(run.status()["pid"]), ["0", "0"])
        self.assertEqual(self.core_row(child), ["0", "0"])
        self.assertIn("oom_score_adj 1000, RLIMIT_CORE 0", self.start_line(run))
        self.assertEqual(resource.getrlimit(resource.RLIMIT_CORE), own)
        self.assertEqual(supervisor.ENGINE_CORE_LIMIT, 0)

    def test_the_start_line_says_a_score_and_a_core_limit_that_could_not_be_set(self):
        """A failed prlimit leaves the engine with the launcher's core limit (unlimited in a shell): the start line says so instead of RLIMIT_CORE 0."""
        run = self.supervise()
        with mock.patch.object(supervisor, "no_core_dumps", return_value=False), mock.patch.object(supervisor, "raise_oom_score", return_value=False), \
                mock.patch.object(supervisor.resource, "getrlimit", return_value=(resource.RLIM_INFINITY, resource.RLIM_INFINITY)):
            run.start(helpers.llama_adapter(self.dir, "--fake-load-s", "0.2"), self.model, {})
        self.assertTrue(run.wait_for(("ready",), helpers.patient(15)))
        line = self.start_line(run)
        self.assertIn("oom_score_adj NOT raised to 1000 (the launcher's: %s), " % supervisor.own_oom_score(), line)
        self.assertTrue(line.endswith("RLIMIT_CORE NOT set to 0 (the launcher's: soft unlimited, hard unlimited)"), line)
        self.assertNotIn("RLIMIT_CORE 0", line)

    def test_a_process_that_is_gone_gets_no_core_limit_and_no_error(self):
        process = subprocess.Popen([sys.executable, "-c", "pass"])
        process.wait()
        self.assertFalse(supervisor.no_core_dumps(process.pid))

    def test_raising_the_score_never_lowers_it_and_a_process_that_is_gone_is_no_error(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with open("/proc/%d/oom_score_adj" % process.pid, "w") as stream:
                stream.write("1000\n")
            self.assertTrue(supervisor.raise_oom_score(process.pid, 500))  # already above: left as it is, which a process may not lower anyway
            with open("/proc/%d/oom_score_adj" % process.pid) as stream:
                self.assertEqual(int(stream.read()), 1000)
        finally:
            process.kill()
            process.wait()
        self.assertFalse(supervisor.raise_oom_score(process.pid))

    def test_a_score_that_may_not_be_written_during_the_engines_exec_is_written_a_moment_later(self):
        """The engine kept the launcher's score, and the kernel would have killed something else before it (2 of 3,000 starts on a loaded machine)."""
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        for refused, wait_s, raised in ((3, 60, True), (10 ** 9, 0.05, False)):  # the second: a file that nobody lets it write is given up
            left = [refused]

            def in_its_exec(path, *args, **kwargs):
                left[0] -= 1
                if left[0] >= 0:
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
                return open(path, *args, **kwargs)

            with self.subTest(refused=refused), mock.patch.object(supervisor, "open", in_its_exec, create=True), mock.patch.object(supervisor, "OOM_SCORE_WAIT_S", wait_s):
                self.assertIs(supervisor.raise_oom_score(process.pid), raised)
                with open("/proc/%d/oom_score_adj" % process.pid) as stream:
                    self.assertEqual(int(stream.read()), 1000)  # of the first of the two

    def cgroup_file(self, text):
        path = os.path.join(self.dir, "cgroup-%d" % len(os.listdir(self.dir)))
        with open(path, "w") as stream:
            stream.write(text)
        return path

    def test_the_words_that_give_an_engine_a_scope_of_its_own(self):
        shell = self.cgroup_file("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-code-1234.scope\n")
        service = self.cgroup_file("0::/user.slice/user-1000.slice/user@1000.service/app.slice/firemine-serve.service\n")
        with mock.patch.object(supervisor.shutil, "which", return_value="/usr/bin/systemd-run"), \
                mock.patch.object(supervisor.os.path, "exists", return_value=True), mock.patch.object(supervisor.time, "time_ns", return_value=77):
            # a launcher that runs in no service (a terminal, the desktop icon): nothing to bind the scope to
            self.assertEqual(supervisor.own_scope("llama-next-hip", "firemine-8080.slice", shell), [
                "/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit=firemine-engine-llama-next-hip-77", "--slice=firemine-8080.slice",
                "-p", "MemorySwapMax=0", "--"])
            # the launcher's own service: the engine's scope stops with it, so that a launcher that crashes does not leave an engine holding the GPU
            self.assertEqual(supervisor.own_scope("llama-next-hip", "firemine-8080.slice", service), [
                "/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit=firemine-engine-llama-next-hip-77", "--slice=firemine-8080.slice",
                "-p", "MemorySwapMax=0", "-p", "BindsTo=firemine-serve.service", "-p", "Before=firemine-serve.service", "--"])
            self.assertEqual(supervisor.own_scope("x", "firemine-8080.slice", os.path.join(self.dir, "nowhere"))[-1], "--")  # no control group to read: no binding
        self.assertEqual(supervisor.own_service(service), "firemine-serve.service")
        self.assertIsNone(supervisor.own_service(shell))
        self.assertIsNone(supervisor.own_service(self.cgroup_file("")))
        # no systemd-run, or no user manager to ask: the engine shares the launcher's group, as before
        with mock.patch.object(supervisor.shutil, "which", return_value=None):
            self.assertEqual(supervisor.own_scope("llama-next-hip", "firemine-8080.slice", service), [])
        with mock.patch.object(supervisor.shutil, "which", return_value="/usr/bin/systemd-run"), \
                mock.patch.object(supervisor.os.path, "exists", return_value=False):
            self.assertEqual(supervisor.own_scope("llama-next-hip", "firemine-8080.slice", service), [])

    def own_slice(self):
        """A slice of this test process's own, inside the engines' slice as a launcher's: the OOM kills of the other launchers and of the test runs
        beside this one are not counted in it. Stopped at the end: the slices of finished runs would stay until the user's session ends."""
        name = "firemine-test%d.slice" % os.getpid()
        self.addCleanup(subprocess.run, ["systemctl", "--user", "stop", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return name

    def test_an_engine_runs_in_a_control_group_of_its_own_and_stops_and_logs_as_before(self):
        if not supervisor.own_scope("probe", "firemine-probe.slice"):
            self.skipTest("no systemd user manager here")
        name = self.own_slice()
        run = self.supervise(engine_slice=name)
        adapter = helpers.llama_adapter(self.dir, "--fake-load-s", "0.3")
        status = run.start(adapter, self.model, {"max_context": 4096})
        # what the launcher records and the log shows is the engine's own command line, not the words in front of it
        self.assertEqual(status["argv"][0], adapter.server_bin)
        self.assertNotIn("systemd-run", " ".join(status["argv"]))
        self.assertTrue(run.wait_for(("ready",), helpers.patient(20)), run.status())
        pid = run.status()["pid"]
        # in this launcher's slice inside the engines' slice, whose memory.events is the one the launcher reads
        self.assertRegex(self.cgroup(pid), r"^0::/user\.slice/user-%d\.slice/user@%d\.service/firemine\.slice/firemine-test%d\.slice/firemine-engine-llama-vulkan-\d+\.scope$"
                         % (os.getuid(), os.getuid(), os.getpid()))
        self.assertEqual(os.path.dirname(supervisor.engine_slice_events(name)), "/sys/fs/cgroup" + os.path.dirname(self.cgroup(pid)[len("0::"):]))
        self.assertIsInstance(supervisor.oom_kills(supervisor.engine_slice_events(name)), int)
        with open("/proc/%d/cmdline" % pid, "rb") as stream:  # systemd-run became the engine: the same process, which the run file's start time names
            self.assertIn(b"fake_engine", stream.read())
        with open(os.path.join(self.state, "run", "engine.json")) as stream:
            record = json.load(stream)
        self.assertEqual((record["pid"], record["start_ticks"]), (pid, supervisor.start_ticks(pid)))
        with open("/proc/%d/oom_score_adj" % pid) as stream:
            self.assertEqual(int(stream.read()), 1000)
        self.assertTrue(helpers.wait_until(lambda: any("ready on port" in line for line in run.logs())))  # the engine's output still reaches the log
        start_line = self.start_line(run)
        self.assertIn("scope firemine-engine-llama-vulkan-", start_line)
        self.assertIn("oom_score_adj 1000, RLIMIT_CORE 0", start_line)
        self.assertIn("core limit: soft 0, hard 0", run.logs())  # the limit holds in the scope: systemd-run became the engine with it
        self.assertEqual(self.core_row(pid), ["0", "0"])
        stopped = run.stop(wait=True)
        self.assertEqual((stopped["state"], stopped["error"]), ("stopped", None))
        # read from the slice after systemd removed the scope: a count, not unknown, and none of another launcher's kills
        self.assertEqual({key: stopped["exit"][key] for key in ("signal", "oom_kill")}, {"signal": "SIGTERM", "oom_kill": 0})
        self.assertFalse(helpers.alive(pid))
        self.assertFalse(os.path.exists(os.path.join(self.state, "run", "engine.json")))

    def test_without_the_option_the_engine_stays_in_the_launchers_group(self):
        run = self.supervise()
        run.start(helpers.llama_adapter(self.dir, "--fake-load-s", "0.2"), self.model, {})
        self.assertTrue(run.wait_for(("ready",), helpers.patient(15)))
        pid = run.status()["pid"]
        self.assertEqual(self.cgroup(pid), self.cgroup(os.getpid()))
        self.assertNotIn("scope", self.start_line(run))
        self.assertIn("oom_score_adj 1000", self.start_line(run))

    def events(self, kills=None):
        """A slice's memory.events with `kills` OOM kills (None: no file, a slice that no scope has made yet), and its path."""
        path = os.path.join(self.dir, "memory.events")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        if kills is not None:
            with open(path, "w") as stream:
                stream.write("low 0\nhigh 0\nmax 0\noom %d\noom_kill %d\noom_group_kill 0\n" % (kills, kills))
        return path

    def start_in_a_scope(self, run, events, *fake):
        """A start that takes the words of a scope (`env --`, which runs the engine as it is) and reads the OOM kills from `events`."""
        with mock.patch.object(supervisor, "own_scope", return_value=["env", "--"]), mock.patch.object(supervisor, "engine_slice_events", return_value=events):
            run.start(helpers.llama_adapter(self.dir, *fake), self.model, {})
        self.assertTrue(run.wait_for(("ready",), helpers.patient(15)))
        return run.status()["pid"]

    def test_an_oom_kill_in_the_engines_scope_is_how_it_ended(self):
        """The kernel's OOM killer sends SIGKILL, which alone says nothing: the slice of the engines' scopes counted one more kill while the engine ran."""
        run = self.supervise(engine_slice="firemine-test.slice")
        pid = self.start_in_a_scope(run, self.events(2))  # 2: kills of engines before this one
        self.events(3)
        os.kill(pid, signal.SIGKILL)
        self.assertTrue(run.wait_for(("failed",), helpers.patient(15)))
        status = run.status()
        self.assertEqual({key: value for key, value in status["exit"].items() if key != "at"}, {"code": None, "signal": "SIGKILL", "oom_kill": 1})
        self.assertTrue(status["error"].startswith("llama-vulkan was killed by SIGKILL while serving: out of memory, the kernel's OOM killer killed 1 process of "
                                                   "its scope (oom_kill in memory.events)"), status["error"])
        self.assertTrue(any(line.endswith(" end: llama-vulkan was killed by SIGKILL: out of memory, the kernel's OOM killer killed 1 process of its scope "
                                          "(oom_kill in memory.events)") for line in run.logs()))

    def test_a_slice_that_the_engines_scope_made_counts_from_0_and_one_that_cannot_be_read_counts_nothing(self):
        run = self.supervise(engine_slice="firemine-test.slice")
        for before, after, expected in ((None, 2, 2), (0, 0, 0), (1, None, None)):
            with self.subTest(before=before, after=after):
                pid = self.start_in_a_scope(run, self.events(before))
                self.events(after)
                os.kill(pid, signal.SIGKILL)
                self.assertTrue(run.wait_for(("failed",), helpers.patient(15)))
                status = run.status()
                self.assertEqual((status["exit"]["signal"], status["exit"]["oom_kill"]), ("SIGKILL", expected))
                self.assertEqual("out of memory" in status["error"], bool(expected))

    def test_an_engine_without_a_scope_reads_no_slice(self):
        run = self.supervise(engine_slice="firemine-test.slice")
        with mock.patch.object(supervisor, "own_scope", return_value=[]), mock.patch.object(supervisor, "engine_slice_events") as events:
            run.start(helpers.llama_adapter(self.dir), self.model, {})
        self.assertTrue(run.wait_for(("ready",), helpers.patient(15)))
        self.assertIsNone(run.stop(wait=True)["exit"]["oom_kill"])
        events.assert_not_called()

    def test_reading_the_oom_kills_of_a_memory_events_file(self):
        self.assertEqual(supervisor.oom_kills(self.events(4)), 4)
        self.assertIsNone(supervisor.oom_kills(self.events(None)))
        path = self.events(0)
        with open(path, "w") as stream:
            stream.write("low 0\nhigh 0\n")  # no oom_kill: a kernel without it
        self.assertIsNone(supervisor.oom_kills(path))
        uid = os.getuid()
        self.assertEqual(supervisor.launcher_slice(8080), "firemine-8080.slice")
        self.assertEqual(supervisor.engine_slice_events(supervisor.launcher_slice(8080)),
                         "/sys/fs/cgroup/user.slice/user-%d.slice/user@%d.service/firemine.slice/firemine-8080.slice/memory.events" % (uid, uid))
        self.assertEqual(supervisor.slice_path("firemine.slice"), "firemine.slice")

    def test_the_words_that_say_how_an_engine_ended(self):
        self.assertEqual(supervisor.exit_record(3, None, 12.34567), {"code": 3, "signal": None, "oom_kill": None, "at": 12.346})
        self.assertEqual(supervisor.exit_record(-11, 0, 1.0), {"code": None, "signal": "SIGSEGV", "oom_kill": 0, "at": 1.0})
        self.assertEqual(supervisor.exit_record(-40, None, 1.0)["signal"], "signal 40")  # a real-time signal has no name
        self.assertEqual(supervisor.exit_reason(supervisor.exit_record(3, 0, 0)), "exited with code 3")
        self.assertEqual(supervisor.exit_reason(supervisor.exit_record(-6, None, 0), "while loading"), "was killed by SIGABRT while loading")
        self.assertEqual(supervisor.exit_reason(supervisor.exit_record(-9, 2, 0), "while generating"),
                         "was killed by SIGKILL while generating: out of memory, the kernel's OOM killer killed 2 processes of its scope (oom_kill in memory.events)")
        # a server whose engine child the OOM killer took exits with a code of its own: the kill is still said
        self.assertEqual(supervisor.exit_reason(supervisor.exit_record(1, 1, 0)),
                         "exited with code 1: out of memory, the kernel's OOM killer killed 1 process of its scope (oom_kill in memory.events)")

    def test_a_scope_that_cannot_be_made_is_a_failed_start_with_its_message(self):
        run = self.supervise(engine_slice="firemine-test.slice")
        with mock.patch.object(supervisor, "own_scope", return_value=["sh", "-c", "echo 'Failed to connect to bus' >&2; exit 1", "sh"]):
            run.start(helpers.llama_adapter(self.dir), self.model, {})
        self.assertTrue(run.wait_for(("failed",), helpers.patient(15)))
        self.assertIn("Failed to connect to bus", run.status()["error"])


class ForeignListenerTest(unittest.TestCase):
    """`foreign_listener`: whose server answers on a port. `adapter.is_ready` asks the port and cannot tell: a fake engine of a test (they used the real
    engines' ports) answered for a Strata that was still loading, and an arm measured on it (`bump-mtp-b/bump1`, 2026-12-10: ready in 10 s, 4 GB of VRAM)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.processes = []
        self.addCleanup(self.kill_all)

    def kill_all(self):
        for process in self.processes:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)  # the group: a shell's child goes with it
            process.wait()

    def fake(self, shell=False):
        """(port, process): a fake engine that listens in a session of its own, whose process is the group's leader; with `shell`, the leader is a shell and
        the server its child in the same group (Strata's server has its engine as a child)."""
        port = supervisor.free_port(ports.port_base("other"))
        if shell:
            process = subprocess.Popen(["sh", "-c", "'%s' '%s' --fake-mode strata --port %d & wait" % (sys.executable, fixtures.FAKE_ENGINE, port)],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        else:
            process = helpers.start_fake("strata", port)
        self.processes.append(process)
        self.assertTrue(helpers.wait_until(lambda: self.listening(port), 20))
        return port, process

    @staticmethod
    def listening(port):
        with socket.socket() as probe:
            probe.settimeout(1)
            return probe.connect_ex(("127.0.0.1", port)) == 0

    def test_a_listener_of_the_group_is_the_engines(self):
        port, process = self.fake()  # start_fake gives it a session and a group of its own: its pid is its group's
        self.assertIsNone(supervisor.foreign_listener(port, process.pid))

    def test_a_listener_of_another_process_is_named_with_its_pid_and_command(self):
        port, process = self.fake()
        found = supervisor.foreign_listener(port, os.getpgrp())  # the group of this test, not the fake's
        self.assertTrue(found.startswith("process %d (%s" % (process.pid, helpers.FAKE_COMMAND)), found)

    def test_a_child_in_the_group_that_holds_the_socket_is_the_engines_too(self):
        port, leader = self.fake(shell=True)
        self.assertIsNone(supervisor.foreign_listener(port, leader.pid))  # the holder is not the leader, it is in its group
        self.assertIn(helpers.FAKE_COMMAND, supervisor.foreign_listener(port, os.getpgrp()))  # and for anyone else it is foreign

    def test_nothing_that_listens_is_no_complaint(self):
        self.assertIsNone(supervisor.foreign_listener(supervisor.free_port(ports.port_base("other")), os.getpgrp()))

    def test_a_listener_whose_holder_cannot_be_read_is_foreign_too(self):
        """Another user's process: its descriptors are not readable, and it is certainly not the engine, which is this user's."""
        root = self.tmp.name
        os.makedirs(os.path.join(root, "net"))
        with open(os.path.join(root, "net", "tcp"), "w") as stream:
            stream.write("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
                         "   0: 0100007F:3A98 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 424242 1 0 100 0 0\n"
                         "   1: 0100007F:3A99 00000000:0000 01 00000000:00000000 00:00000000 00000000  1000        0 424243 1 0 100 0 0\n")
        self.assertEqual(supervisor.foreign_listener(0x3A98, os.getpgrp(), proc_root=root), "a process whose sockets this one cannot read")
        self.assertIsNone(supervisor.foreign_listener(0x3A99, os.getpgrp(), proc_root=root))  # a connection, not a listener

    def test_a_start_whose_port_is_taken_by_another_server_fails_instead_of_serving_it(self):
        """A Strata keeps its port closed while it loads: another process that takes it meanwhile answers `ready`. The supervisor's own start was open to the same."""
        state = os.path.join(self.tmp.name, "state")
        run = supervisor.Supervisor(state, start_timeout_s=helpers.patient(30), stop_grace_s=2, poll_interval_s=0.1)
        self.addCleanup(run.stop, wait=True)
        run.start(helpers.strata_adapter(self.tmp.name, "--fake-load-s", "60"), helpers.strata_model(self.tmp.name), {})
        port = run.status()["port"]
        squatter = helpers.start_fake("strata", port)  # binds the port the engine has not bound yet
        self.processes.append(squatter)
        self.assertTrue(run.wait_for(("ready", "failed"), helpers.patient(20)))
        status = run.status()
        self.assertEqual(status["state"], "failed", status)
        self.assertRegex(status["error"], r"^port %d answers, but process %d \(.*\) holds it, not the engine this start began" % (port, squatter.pid))
        self.assertTrue(helpers.wait_until(lambda: not helpers.alive(status["pid"] or 0), 10))


class FreePortTest(unittest.TestCase):
    def test_skips_a_taken_port(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            port = taken.getsockname()[1]
            self.assertNotEqual(supervisor.free_port(port, attempts=5), port)


if __name__ == "__main__":
    unittest.main()
