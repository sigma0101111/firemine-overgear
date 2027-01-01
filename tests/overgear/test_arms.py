"""Tests of one engine arm: the invariants, the launch, the guard, the requests and the stop.

The arms run real processes: tests/launcher/fake_engine.py (a stand-in for llama-server with options to load slowly, die,
ignore SIGTERM and leave a child) and tests/overgear/timing_engine.py (which prints llama.cpp's timing lines and the
request bodies it receives). The machine is the fake sysfs/procfs tree of test_gate.py with the pieces the launcher's
matrix reads added, so the matrix decides for a tiny model on a Radeon RX 7900 XTX and no real GPU is touched.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import http.server
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from firemine import classify, cli as firemine_cli, config as config_module, engines, gguf, hardware, system
from firemine.engines.llama import KV_TYPES, LlamaAdapter
from firemine.engines.strata_q4 import StrataQ4Adapter
from firemine.registry import Registry
from firemine.supervisor import free_port
from overgear import arms, enginetable, exact, flags, gate, logs, paths, phases, rules as rules_module, seriesresult, trees, variants, workloads
from tests.launcher import fixtures, helpers

from . import fast
from .ports import BLOCK_SIZE, PORT_BASE
from .test_gate import FakeMachine

HERE = os.path.dirname(os.path.abspath(__file__))
TIMING_ENGINE = os.path.join(HERE, "timing_engine.py")
CONTEXT = 8192
MIB = 1 << 20


def group_members(pgid: int) -> list:
    """pids of the live (not zombie) processes of process group `pgid`."""
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % name, encoding="utf-8") as stream:
                fields = stream.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if fields[0] not in ("Z", "X") and int(fields[2]) == pgid:
            found.append(int(name))
    return found


def unbuilt(work: str) -> dict:
    """Every engine of the launcher pointed at a file that does not exist, so that only the fake engine a test sets up is built, and each one
    looking for its port from PORT_BASE up (the block of this process, `ports.py`), not from its own 18095 to 18160, which every process shares.
    The defaults point into this checkout (build-llama*/, build-strata*/, build-sdcpp/): the main tree has them, a fresh worktree
    has none, and the tests must not depend on which one they run in."""
    missing = os.path.join(work, "not-built")
    return {"llama": {"llama-vulkan": {"server_bin": missing, "port_base": PORT_BASE}, "llama-hip": {"server_bin": missing, "port_base": PORT_BASE + 10},
                      "llama-next-vulkan": {"server_bin": missing, "port_base": PORT_BASE + 80},
                      "llama-next-hip": {"server_bin": missing, "port_base": PORT_BASE + 90},
                      "llama-fm-vulkan": {"server_bin": missing, "port_base": PORT_BASE + 110},
                      "llama-fm-hip": {"server_bin": missing, "port_base": PORT_BASE + 120}},
            "strata": {"exe": missing, "port_base": PORT_BASE + 20}, "strata_inkling": {"exe": missing, "port_base": PORT_BASE + 40},
            "strata_q4": {"exe": missing, "port_base": PORT_BASE + 30}, "strata_nemochonk": {"exe": missing, "port_base": PORT_BASE + 100},
            "sdcpp": {"server_bin": missing, "port_base": PORT_BASE + 60},
            "comfyui": {"python": missing, "port_base": PORT_BASE + 50}}


def stat_record(path: str) -> dict:
    """An entry of `invariants["files"]` made by `os.stat` alone, with a stand-in hash: for a model file that is sparse and tens of
    gigabytes (`tests/launcher/fixtures.py`), which `phases.hash_files` would read as zeros for seconds. The arms never read the hash."""
    status = os.stat(path)
    return {"path": os.path.abspath(path), "size": status.st_size, "mtime_ns": status.st_mtime_ns, "sha256": "0" * 64}


def freeze_requests(lab: str, bodies: dict) -> None:
    """The frozen requests of the workload `cc` in the lab `lab`: `bodies`, a file's name and its text, with the list of their hashes."""
    directory = os.path.join(lab, "workloads", "cc")
    os.makedirs(directory, exist_ok=True)
    for name, text in bodies.items():
        with open(os.path.join(directory, name), "w", encoding="utf-8") as stream:
            stream.write(text)
    with open(os.path.join(directory, "SHA256SUMS"), "w", encoding="utf-8") as stream:
        stream.writelines("%s  %s\n" % (hashlib.sha256(text.encode("utf-8")).hexdigest(), name) for name, text in bodies.items())


class ArmsBase(FakeMachine):
    MODEL_METADATA: dict = {}  # more keys for the header of the model of a test (a chat template)

    def setUp(self):
        super().setUp()
        # what the launcher's matrix reads of the card: an RX 7900 XTX (gfx1100) with 24 GB, card1 of the gates' tree
        self.put("sys/class/drm/card1/device/vendor", "0x1002\n")
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (24560 << 20))
        os.makedirs(os.path.join(self.root, "sys/class/drm/card1/device/drm/renderD128"))
        self.put("sys/class/kfd/kfd/topology/nodes/0/properties", "gfx_target_version 110000\ndrm_render_minor 128\n")
        self.work = os.path.join(self.root, "work")
        os.makedirs(self.work)
        self.out = os.path.join(self.work, "out")
        self.notes: list = []
        # a model of a few kilobytes whose header says Q8_0, registered in the launcher's registry
        self.model = fixtures.small_gguf(self.work, "m.gguf", **{"general.file_type": 7, **self.MODEL_METADATA})
        descriptor = classify.classify(self.model)
        Registry(os.path.join(self.work, "data")).add(descriptor)
        self.model_id = descriptor["id"]
        for module, values in ((arms, fast.ARMS), (flags, fast.FLAGS)):
            for name, value in values.items():
                patch = mock.patch.object(module, name, value)
                patch.start()
                self.addCleanup(patch.stop)
        # llama.cpp's config.ini files (`arms.llama_config_files`) are neither the developer's nor the machine's here
        self.config_home = os.path.join(self.work, "xdg-config")
        patch = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": self.config_home})
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(arms, "LLAMA_SYSTEM_CONFIG", os.path.join(self.work, "etc", "llama.cpp", "config.ini"))
        patch.start()
        self.addCleanup(patch.stop)

    def break_engine(self, engine: str = "llama-vulkan", part: str = "libraries", names: tuple = ("libvulkan.so.1",)):
        """An update of the system takes a part from under `engine`, by what the launcher finds when it looks at its engines (`system.Health.problems`; the fake engines are scripts, which the loader is not asked about).
        Returns what mends it."""
        lost = {"part": part, "names": list(names), "changed": ["Mesa da 26.2.4 a 26.3.0"]}
        patch = mock.patch.object(system.Health, "problems", lambda health: {engine: copy.deepcopy(lost)})
        patch.start()
        self.addCleanup(patch.stop)
        return patch.stop

    def at_the_engines_pace(self) -> None:
        """The decode speeds of this test, and of the jobs that it starts, are those that its fake engines were told to have (`fast.paced`)."""
        os.environ["OVERGEAR_TEST_PACED"] = "1"  # for job_env/sitecustomize.py; the cleanup of `setUp` gives the environment back
        patch = mock.patch.object(arms, "_stream", fast.paced(arms._stream))
        patch.start()
        self.addCleanup(patch.stop)

    def once_the_engine_has_printed(self):
        """A patch: the arm looks for the end of the log (`_EngineLogs.settle`) once the timing engine has printed the lines of every request so far, which with --lag it does after the answer, as late
        as the machine lets it. How long a silence is the end of a log is what `EngineLogsTest` tests."""
        settle = arms._EngineLogs.settle

        def printed(reader) -> bool:
            text = reader.read_all()
            return text.count("draft acceptance") >= len(re.findall(r"^(?:REQUEST|MESSAGES) ", text, re.MULTILINE))

        def settle_then(reader) -> None:
            self.assertTrue(fast.until(lambda: printed(reader)))
            settle(reader)

        return mock.patch.object(arms._EngineLogs, "settle", settle_then)

    def model_with_template(self, template_file: str) -> str:
        """The registered id of a model of a few kilobytes whose GGUF header carries the real chat template in `tests/overgear/fixtures/templates/<template_file>`."""
        with open(os.path.join(HERE, "fixtures", "templates", template_file), encoding="utf-8") as stream:
            template = stream.read()
        path = fixtures.small_gguf(self.work, template_file + ".gguf", **{"general.file_type": 7, "tokenizer.chat_template": template})
        descriptor = classify.classify(path)
        Registry(os.path.join(self.work, "data")).add(descriptor)
        return descriptor["id"]

    def assertEngineGone(self, result: dict) -> None:
        """Neither the engine nor anything it left in its process group is running. The arm waits for the engine's own end; a child gets the same SIGKILL, and the kernel ends it when its turn comes."""
        self.assertIsNotNone(result["pgid"])
        self.assertFalse(helpers.alive(result["pgid"]))
        self.assertTrue(fast.until(lambda: not group_members(result["pgid"])))

    def script(self, name: str, target: str, *args: str) -> str:
        """An executable `name` that runs python on `target` with `args`, then the engine's own arguments."""
        path = os.path.join(self.work, name)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\nexec '%s' '%s' %s \"$@\"\n" % (sys.executable, target, " ".join("'%s'" % a for a in args)))
        os.chmod(path, 0o755)
        return path

    def fake_llama(self, *fake_args: str) -> str:
        """A fake llama-server that waits 10 ms after each chunk (its own default is 50): a test in which the pace matters names its own, which wins."""
        return fixtures.engine_wrapper(self.work, "llama-vulkan", "llama", "--fake-chunk-delay-s", "0.01", *fake_args)

    def timing_llama(self, *args: str) -> str:
        return self.script("llama-vulkan", TIMING_ENGINE, *args)

    def timing_config(self, *args: str) -> dict:
        return self.config(self.timing_llama(*args))

    def config(self, server_bin: str) -> dict:
        """The launcher's configuration with llama-vulkan's server replaced by `server_bin`; nothing else is built. The fake engines
        look for their port from PORT_BASE up, the block of ports that this process of the tests holds (`ports.py`), not from the 18110 and
        18120 that tests/launcher's use nor from a base that another run of these tests uses: `free_port` only tries to bind, so two
        processes that look from the same port may be given the same one, and then they meet."""
        config = config_module.load({"data_dir": os.path.join(self.work, "data"), "state_dir": os.path.join(self.work, "state"),
                                     **unbuilt(self.work)},
                                    env={}, file_path=os.path.join(self.work, "no-config.json"))
        config["llama"]["llama-vulkan"].update(server_bin=server_bin, extra_args=[], env={})
        return config

    def rules(self, **overrides) -> dict:
        rules = copy.deepcopy(rules_module.DEFAULTS)
        rules.update(runs=2, warmup=1, w4_runs=1, ready_timeout_s=fast.HANG_S)
        rules.update(overrides)
        return rules

    def spec(self, **overrides) -> arms.ArmSpec:
        fields = dict(name="a1", model_id=self.model_id, engine="llama-vulkan", options={"max_context": CONTEXT}, extra_argv=[],
                      env={}, workloads=["w2"])
        fields.update(overrides)
        return arms.ArmSpec(**fields)

    def model_files(self) -> list:
        """What intake records of the model (`phases.hash_files`): the one file of this base."""
        return phases.hash_files([self.model], note=self.notes.append)

    def recorded_invariants(self, **changes) -> dict:
        """The invariants of a campaign for this base's model that has had its intake: the quantization and context of the
        base, the file recorded as it is now."""
        return {"model": self.model, "quant": "Q8_0", "context": CONTEXT, "files": self.model_files(), **changes}

    def run_arm(self, spec=None, rules=None, config=None, **kwargs) -> dict:
        return arms.run_arm(spec or self.spec(), self.out, rules or self.rules(), config or self.config(self.fake_llama("--fake-chunks", "6")),
                            root=self.root, note=self.notes.append, **kwargs)

    def bodies(self, name: str = "a1") -> list:
        """The request bodies the timing engine logged, in order."""
        with open(os.path.join(self.out, name, "engine.log"), encoding="utf-8") as stream:
            return [json.loads(line[len("REQUEST "):]) for line in stream if line.startswith("REQUEST ")]


class PortRangeTest(ArmsBase):
    def test_the_fake_engines_look_for_a_port_in_the_block_of_this_process_and_not_where_the_launcher_suite_does(self):
        """tests/launcher and every run of tests/overgear may be going at once; `free_port` binds and lets go, so a base that two of them share
        could give both one port, and the engine that binds second dies while its arm talks to the other's."""
        adapters = engines.from_config(self.config(self.fake_llama()))
        launcher_suite = engines.from_config(config_module.load({}, env={}, file_path=os.path.join(self.work, "none.json")))
        self.assertEqual(set(adapters), set(launcher_suite))  # every engine of the launcher has a port in the block, not only the llama.cpp ones
        for name in adapters:
            self.assertGreaterEqual(adapters[name].port_base, PORT_BASE)
            self.assertLess(adapters[name].port_base + 200, PORT_BASE + BLOCK_SIZE)  # each tries 200 ports from its base
            self.assertNotEqual(adapters[name].port_base, launcher_suite[name].port_base)
            self.assertGreater(abs(adapters[name].port_base - launcher_suite[name].port_base), 1000)  # each tries 200 ports from its base


class RunArmTest(ArmsBase):
    def test_arm_with_fake_llama_engine(self):
        result = self.run_arm(self.spec(workloads=["w2"]), self.rules(runs=2, warmup=1))
        self.assertIsNone(result["failed"])
        self.assertEqual(result["summary"]["w2"]["n"], 2)
        self.assertTrue(os.path.exists(os.path.join(self.out, "a1", "engine.log")))
        self.assertEqual([r["timed"] for r in result["requests"]], [False, True, True])  # the warm-up is sent, never counted
        timed = [r["decode_tok_s"] for r in result["requests"] if r["timed"]]
        self.assertTrue(all(value > 0 for value in timed))
        self.assertEqual(result["summary"]["w2"]["median"], statistics.median(timed))
        self.assertEngineGone(result)

    def test_on_start_is_given_the_engine_group_and_its_start_time_before_the_engine_is_ready(self):
        seen = []

        def started(pgid, ticks):
            seen.append((pgid, ticks, gate.start_ticks(pgid), group_members(pgid), self.arm_file_exists()))

        result = self.run_arm(on_start=started)
        self.assertEqual(len(seen), 1)
        pgid, ticks, alive_ticks, members, has_result = seen[0]
        self.assertEqual((pgid, ticks), (result["pgid"], alive_ticks))  # the leader of the engine's group, and when it started
        self.assertEqual(members[0], pgid)  # the engine was running when it was announced
        self.assertFalse(has_result)  # arm.json comes only when the arm ends: the callback is all there is to find
        self.assertIsNotNone(result["ready_s"])  # and the arm went on to be ready
        self.assertEngineGone(result)

    def arm_file_exists(self) -> bool:
        return os.path.exists(os.path.join(self.out, "a1", "arm.json"))

    def test_an_on_start_that_raises_stops_the_engine_and_the_exception_goes_on(self):
        named = []

        def broken(pgid, ticks):
            named.append(pgid)
            raise OSError("progress.json cannot be written")

        with self.assertRaisesRegex(OSError, "cannot be written"):
            self.run_arm(on_start=broken)
        self.assertEqual(len(named), 1)
        self.assertFalse(group_members(named[0]))  # neither the engine nor anything it started is left
        self.assertFalse(helpers.alive(named[0]))

    def test_the_busiest_cpu_of_the_other_processes_is_the_highest_sample_from_ready(self):
        """`cpu_others` of `arm.json` (review3 M2): the highest use of any sample taken from ready to the end, the busiest process of it, and how many samples there were."""
        samples = [(85.0, 90.0, 9.0, 1, "before", 9.0, 9.0), (95.0, 100.0, 0.4, 7, "claude", 0.3, 6.5), (100.0, 105.0, 3.2, 4001, "pytest", 3.0, 0.0), (105.0, 110.0, 0.1, 7, "claude", 0.1, 2.0)]
        expected = {"cores_max": 3.2, "process": [4001, "pytest"], "process_cores": 3.0, "requests": [2, 2], "confined_max": 6.5, "samples": 3}  # the sample before ready is not the arm's
        self.assertEqual(arms._cpu_figures(samples, 100.0, [(1, 96.0, 99.5), (2, 99.6, 109.0), (3, 109.5, 112.0)]), expected)
        self.assertEqual(arms._cpu_figures(samples, 100.0, [(1, 96.0, 99.5)]), {**expected, "requests": None})  # between two requests
        self.assertIsNone(arms._cpu_figures(samples, 200.0, []))
        self.assertIsNone(arms._cpu_figures([], 0.0, []))
        self.assertIsNone(arms._cpu_figures([(95.0, 100.0, 0.0, None, None, 0.0, 3.0)], 0.0, [])["process"])

    def test_the_requests_of_a_sample_are_all_those_that_ran_in_its_five_seconds(self):
        """The figure is of the 5 s that end with the sample, and the request at that end alone was named: with request 33 running for 4.9 of them and 34 for the last 0.05 s, the arm said "during request
        34", and whoever looked for the request that met the burst cleared the one that did."""
        burst = [(100.0, 105.0, 21.11, 1220298, "ffmpeg", 9.88, 0.0)]
        spans = [(32, 95.0, 99.98), (33, 100.0, 104.9), (34, 104.95, 109.0), (35, 109.1, 112.0)]
        found = arms._cpu_figures(burst, 100.0, spans)
        self.assertEqual(found["requests"], [33, 34])
        self.assertEqual(arms.burst(found, 4), "other programs used 21.1 CPU cores while the arm ran, during requests 33-34, the busiest ffmpeg with 9.9 (limit 4)")
        self.assertEqual(arms._cpu_figures(burst, 100.0, [(7, 101.0, 102.0), (8, 102.1, 103.0), (9, 103.1, 104.0)])["requests"], [7, 9])  # none of them ran when the sample was taken

    # What two arms of 2026-12-22 recorded, with the figures that came with the rule: the programs of the machine's queue apart, and the requests that were running.
    QUIET = {"cores_max": 0.32, "process": [7012, "code"], "process_cores": 0.08, "requests": [12, 13], "confined_max": 12.8, "samples": 157}
    BURST = {"cores_max": 21.11, "process": [1220298, "ffmpeg"], "process_cores": 9.88, "requests": [54, 54], "confined_max": 0.0, "samples": 152}

    def test_a_burst_of_other_programs_is_told_from_a_quiet_arm_by_the_rule(self):
        limit = rules_module.DEFAULTS["verdict"]["max_others_cores"]
        self.assertEqual(arms.burst(self.BURST, limit), "other programs used 21.1 CPU cores while the arm ran, during request 54, the busiest ffmpeg with 9.9 (limit 4)")
        self.assertIsNone(arms.burst(self.QUIET, limit))  # the 12.8 cores of the queue's half of the processor are not among them
        self.assertIsNone(arms.burst({**self.BURST, "cores_max": 4.0}, limit))  # the limit itself is allowed
        self.assertIsNone(arms.burst(None, limit))
        self.assertEqual(arms.burst({**self.BURST, "process": None, "process_cores": 0.0, "requests": None}, 20), "other programs used 21.1 CPU cores while the arm ran (limit 20)")

    def test_an_arm_that_was_measured_before_the_rule_is_read_as_it_was_judged(self):
        """The real record of the arm that the burst met, and of an arm of 2026-12-19 whose own engine was counted among the others: their one figure is of every program, confined or not. The third
        is of the hours in which the CPUs outside the queue's half were read alone: a shell of the queue that waits for its children read as 9.9 cores of other programs."""
        for record in ({"cores_max": 21.11, "process": [1220298, "ffmpeg"], "process_cores": 9.88, "samples": 152},
                       {"cores_max": 13.45, "process": [588235, "strata-nemochon"], "process_cores": 12.43, "samples": 178},
                       {"cores_max": 9.85, "process": [7012, "code"], "process_cores": 0.25, "request": 3, "confined_max": 0.0, "samples": 150}):
            self.assertIsNone(arms.burst(record, rules_module.DEFAULTS["verdict"]["max_others_cores"]))

    def test_an_arm_that_a_burst_met_says_so_in_the_job_log_with_the_figure_and_the_limit(self):
        """The arm runs for real; a program that may run anywhere uses five cores of the fake machine from the moment the engine has started."""
        def busy(pgid, ticks):
            started, stop = time.monotonic(), threading.Event()

            def feed():
                while not stop.is_set():
                    self.write_proc(4001, "ffmpeg", int((time.monotonic() - started) * gate.HZ * 5), pgrp=4001, session=4001)
                    stop.wait(0.005)

            thread = threading.Thread(target=feed, daemon=True)
            thread.start()
            self.addCleanup(lambda: (stop.set(), thread.join(5)))

        self.write_proc(4001, "ffmpeg", 0, pgrp=4001, session=4001)
        with mock.patch.object(arms, "GUARD_PERIOD_S", 0.2):  # several ticks of the clock in a sample
            result = self.run_arm(self.spec(), self.rules(runs=3, warmup=0), self.config(self.fake_llama("--fake-chunks", "10", "--fake-chunk-delay-s", "0.05")), on_start=busy)
        self.assertIsNone(result["failed"])
        self.assertGreater(result["cpu_others"]["cores_max"], 4)
        self.assertEqual(result["cpu_others"]["process"], [4001, "ffmpeg"])
        said = [note for note in self.notes if note.startswith("arm a1: DISTURBED: ")]
        self.assertEqual(said, ["arm a1: DISTURBED: " + arms.burst(result["cpu_others"], 4)])

    def test_the_result_is_arm_json_and_has_every_key(self):
        result = self.run_arm()
        with open(os.path.join(self.out, "a1", "arm.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), json.loads(json.dumps(result)))
        for key in ("name", "argv", "env_set", "binary_sha256", "started", "ready_s", "vram_before", "vram_ready", "gtt_ready",
                    "mem_available_min", "swap_growth", "swap_in_mib", "kfd_pauses", "guard", "quiet_before", "requests", "summary", "failed",
                    "log_tail", "pgid", "gpu", "drafter_active", "warm_s", "settle_s", "server_sha256", "engine_argv", "engine_env", "earlier_attempt",
                    "kfd_between", "drafter_lines", "machine_state", "memory_start", "vmstat_delta", "requantized", "cpu_others", "stopped"):
            self.assertIn(key, result)
        self.assertEqual(result["name"], "a1")
        self.assertIsNone(result["guard"])
        self.assertIsNone(result["kfd_pauses"])  # the fake engine is llama.cpp's: its log has no KFD line, so nothing was counted
        self.assertIsNone(result["kfd_between"])
        self.assertEqual((result["server_sha256"], result["earlier_attempt"], result["drafter_lines"], result["requantized"]), (None, None, [], None))  # llama.cpp's server is the binary
        self.assertEqual(result["engine_argv"], result["argv"])  # the process the arm started is the engine
        self.assertIsInstance(result["engine_env"], dict)
        self.assertEqual((result["vram_before"], result["vram_ready"], result["gtt_ready"]), (700_000_000, 700_000_000, 241_262_592))
        self.assertEqual(result["mem_available_min"], 40 * 1024 ** 3)
        self.assertEqual((result["swap_growth"], result["swap_in_mib"]), (0, 0.0))
        self.assertTrue(result["quiet_before"]["ok"])
        self.assertEqual((result["quiet_before"]["gpu_busy_pct"], result["quiet_before"]["gpu_others_ms"]), (0, 0.0))
        self.assertGreater(result["ready_s"], 0)
        self.assertEqual(result["argv"][1:3], ["--model", self.model])
        self.assertIn("-c", result["argv"])
        self.assertEqual(len(result["binary_sha256"]), 64)
        self.assertTrue(0 < len(result["log_tail"]) <= arms.LOG_TAIL_LINES)
        record = result["requests"][0]
        self.assertEqual((record["workload"], len(record["prompt_sha"]), record["completion_tokens"]), ("w2", 64, 6))
        self.assertIn("ttft_ms", record)
        self.assertEqual(record["engine"], {"requests": 0})  # the fake engine prints no timing lines
        self.assertEqual(record["log_spans"], {})  # where in the arm's files its lines are: this engine printed none for it (RequestTest has the spans of one that does)

    def test_engine_that_never_gets_ready_fails_cleanly(self):
        config = self.config(self.fake_llama("--fake-load-s", str(fast.LIVES_S)))

        def once_it_has_printed(pid: int, ticks: int) -> None:  # a loaded machine may take the whole second to bring it to its first line
            self.assertTrue(fast.until(lambda: os.path.getsize(os.path.join(self.out, "a1", "engine.log"))))

        result = self.run_arm(self.spec(), self.rules(ready_timeout_s=1), config, on_start=once_it_has_printed)
        self.assertEqual(result["failed"], "not ready after 1 s")
        self.assertEngineGone(result)
        self.assertEqual(result["requests"], [])
        self.assertTrue(result["log_tail"])
        self.assertIsNone(result["ready_s"])
        self.assertTrue(arms.engine_start_failed(result["failed"]))

    def test_engine_dying_mid_request(self):
        config = self.config(self.fake_llama("--fake-die-at-chunk", "3"))
        result = self.run_arm(self.spec(), self.rules(), config)
        self.assertTrue(result["failed"].startswith("engine exited"))
        self.assertIn("code 3", result["failed"])
        self.assertTrue(result["log_tail"])
        self.assertIn("simulated engine crash", "\n".join(result["log_tail"]))
        self.assertEngineGone(result)
        self.assertEqual(result["summary"], {})
        self.assertFalse(arms.engine_start_failed(result["failed"]))  # it was ready and answered: not a start that failed

    def test_engine_dying_before_it_is_ready(self):
        config = self.config(self.fake_llama("--fake-load-s", "60", "--fake-die-after-s", "0.1"))
        result = self.run_arm(self.spec(), self.rules(), config)
        self.assertEqual(result["failed"], "engine exited with code 3 before it was ready")
        self.assertTrue(arms.engine_start_failed(result["failed"]))

    def test_the_words_of_an_arm_whose_engine_never_got_ready_are_told_from_the_others(self):
        """Two arms in a row that fail so suggest a hung GPU (series.py stops there); a refusal, a guard stop and a request that failed are other things."""
        for failed in ("engine exited with code 3 before it was ready", "engine exited on signal 9 before it was ready", "not ready after 900 s",
                       "port 18095 answers, but process 4321 (python3 fake.py) holds it, not the engine this arm started"):
            self.assertTrue(arms.engine_start_failed(failed), failed)
        for failed in (None, "", arms.REFUSED_PREFIX + "the memory left cannot hold it", "memory guard stopped the engine (mem_available) before it was ready",
                       "engine exited with code 3 during request 4 of 31 (cc 04.json)", "request 4 of 31 (cc 04.json) failed: http 500: boom",
                       "the model did not load on the campaign's card (0x744c): its VRAM in use went from 0.70 GB to 0.70 GB"):
            self.assertFalse(arms.engine_start_failed(failed), failed)
            self.assertEqual(arms.guard_stopped(failed), "guard" in (failed or ""), failed)

    def test_another_process_that_answers_on_the_engines_port_is_not_the_engine(self):
        """bump-mtp-b/bump1 was ready in 10 s: a test's fake server held the port that the arm had picked, and answered the health check while the real engine, which opens
        its port only when its model is loaded, was still loading. The arm measured the fake. The listener is not in the engine's group, and the arm says whose it is."""
        engine = fixtures.engine_wrapper(self.work, "llama-vulkan", "strata", "--fake-load-s", str(fast.LIVES_S))  # a Strata-shaped engine: its port stays closed while it loads
        listeners = []

        def listener(pgid, ticks):
            port = free_port(PORT_BASE)  # the port the arm picked: the engine has not bound it
            listeners.append(helpers.start_fake("llama", port))
            self.addCleanup(lambda: (listeners[0].terminate(), listeners[0].wait()))

        result = self.run_arm(self.spec(), self.rules(), self.config(engine), on_start=listener)
        self.assertRegex(result["failed"], r"^port \d+ answers, but process %d \(%s.*\) holds it, not the engine this arm started$" % (listeners[0].pid, re.escape(helpers.FAKE_COMMAND)))
        self.assertEqual(result["requests"], [])
        self.assertIsNone(result["ready_s"])
        self.assertTrue(arms.engine_start_failed(result["failed"]))
        self.assertEngineGone(result)

    def test_the_engines_own_port_is_not_foreign(self):
        self.assertIsNone(self.run_arm()["failed"])  # every other arm of these tests: the listener is in the engine's group

    def test_guard_stops_an_engine_when_memory_runs_out(self):
        self.write_meminfo(avail_kb=1024 * 1024)  # 1 GiB available, the rule says 3
        config = self.config(self.fake_llama("--fake-load-s", "60"))
        result = self.run_arm(self.spec(), self.rules(), config)
        self.assertEqual(result["guard"], "mem_available")
        self.assertTrue(result["failed"].startswith("memory guard"))
        self.assertIn("mem_available", result["failed"])
        self.assertEngineGone(result)

    def test_arm_records_swap_in(self):
        self.write_vmstat(pswpin=1000)
        started = []

        def swap_in(pgid, ticks):  # the engine runs: from now on the machine has swapped 5120 pages (20 MiB) in
            started.append(pgid)
            self.write_vmstat(pswpin=1000 + 5120)

        result = self.run_arm(on_start=swap_in)
        self.assertEqual(len(started), 1)
        self.assertEqual(result["swap_in_mib"], 20.0)  # the counter at the end minus the counter before the start, in 4 KiB pages
        self.assertEqual(result["swap_growth"], 0)  # a figure of its own: the swap in use did not change
        self.assertIsNone(result["failed"])

    def test_an_arm_does_not_count_the_swap_in_of_before_its_start(self):
        self.write_vmstat(pswpin=10**9)  # a machine that swapped a lot before the arm
        self.assertEqual(self.run_arm()["swap_in_mib"], 0.0)

    def test_an_unreadable_vmstat_leaves_the_swap_in_unknown_and_the_arm_goes_on(self):
        os.unlink(os.path.join(self.root, "proc", "vmstat"))
        result = self.run_arm()
        self.assertIsNone(result["swap_in_mib"])
        self.assertIsNone(result["failed"])
        self.assertTrue(any(note.startswith("guard:") and "vmstat" in note for note in self.notes))  # the guard said it

    def test_guard_stops_an_engine_that_swaps_in_with_low_memory(self):
        self.write_meminfo(avail_kb=4 * 1024 * 1024)  # 4 GiB: above the floor, below the 6 GiB of the swap-in rule
        self.feed_swap_ins(512)
        config = self.config(self.fake_llama("--fake-load-s", str(fast.LIVES_S)))
        guard = {"mem_available_min_gib": 3.0, "swap_in_max_mib_s": 256, "swap_in_window_s": 0.2, "swap_in_mem_gib": 6.0}
        result = self.run_arm(self.spec(), self.rules(guard=guard), config)
        self.assertEqual(result["guard"], "swap_in")
        self.assertEqual(result["failed"], "memory guard stopped the engine (swap_in) before it was ready")
        self.assertTrue(arms.guard_stopped(result["failed"]))
        self.assertGreater(result["swap_in_mib"], 0)
        self.assertEngineGone(result)

    def test_guard_lets_an_engine_run_while_the_swap_use_grows_without_swap_in(self):
        # the three arms of 2026-12-08, as the guard now sees them: the swap in use grows by 6 GiB, MemAvailable is 9 GiB and nothing comes back
        self.write_meminfo(avail_kb=9 * 1024 * 1024, swap_used_kb=0)
        config = self.config(self.fake_llama("--fake-chunks", "6", "--fake-chunk-delay-s", "0.1"))

        def grow(pgid, ticks):
            self.write_meminfo(avail_kb=9 * 1024 * 1024, swap_used_kb=6 * 1024 * 1024)

        guard = {"mem_available_min_gib": 3.0, "swap_in_max_mib_s": 256, "swap_in_window_s": 0.2, "swap_in_mem_gib": 6.0}  # judged within the arm
        result = self.run_arm(self.spec(), self.rules(guard=guard), config, on_start=grow)
        self.assertIsNone(result["guard"])
        self.assertIsNone(result["failed"])
        self.assertEqual(result["swap_growth"], 6 * 1024 ** 3)  # still a figure of the arm
        self.assertEqual(result["swap_in_mib"], 0.0)

    def test_an_engine_that_ignores_sigterm_is_killed_with_its_children(self):
        child_file = os.path.join(self.work, "child.pid")
        config = self.config(self.fake_llama("--fake-load-s", str(fast.LIVES_S), "--fake-ignore-term", "--fake-child-pid-file", child_file))
        started = time.monotonic()
        result = self.run_arm(self.spec(), self.rules(ready_timeout_s=1), config,
                              on_start=lambda pgid, ticks: fast.until(lambda: os.path.exists(child_file) and os.path.getsize(child_file)))  # by then it ignores SIGTERM and has its child
        self.assertEqual(result["failed"], "not ready after 1 s")
        self.assertGreaterEqual(time.monotonic() - started, 1.0 + arms.KILL_GRACE_S)  # it waited the grace before SIGKILL
        self.assertEngineGone(result)
        with open(child_file, encoding="utf-8") as stream:
            self.assertFalse(helpers.alive(int(stream.read())))  # the child the engine left in its group

    def assertNothingRan(self) -> None:
        """No engine was started and the arm has no result, which a resume would take for the arm's own and never run again."""
        for name in ("engine.log", "arm.json"):
            self.assertFalse(os.path.exists(os.path.join(self.out, "a1", name)), name)

    def test_a_card_that_does_not_become_free_is_the_machines_error_and_no_result_of_the_arm(self):
        self.write_vram(3_000_000_000)
        with self.assertRaisesRegex(gate.GateError, r"^card not free after 0\.3 s: 3\.00 GB of VRAM in use"):
            self.run_arm()
        self.assertNothingRan()
        self.assertEqual([note for note in self.notes if "card" in note], ["waiting for the card to be free: 3.00 GB of VRAM in use"])  # once, however often it was looked at
        self.write_vram(700_000_000)
        result = self.run_arm()  # the same arm, once the card is free
        self.assertIsNone(result["failed"], result["failed"])

    def test_a_card_nobody_can_read_is_the_machines_error_too(self):
        os.remove(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_used"))
        with self.assertRaisesRegex(gate.GateError, "^cannot read the card: "):
            self.run_arm()
        self.assertNothingRan()

    def taken_while_it_gets_ready(self, given_back: bool) -> tuple:
        """(the arm's result, whether an engine had been started at each quiet sample, the number of warm reads) of an arm whose card another program takes during the first quiet sample, and gives back as soon as
        the arm says that it saw it, or never."""
        samples = []

        def quiet(root="/", seconds=2.0, **ignored):
            samples.append(os.path.exists(os.path.join(self.out, "a1", "engine.log")))
            if len(samples) == 1:
                self.write_vram(9_000_000_000)
            return {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}

        def note(text):
            self.notes.append(text)
            if given_back and "took the card" in text:
                self.write_vram(900_000_000)

        with mock.patch.object(arms.gate, "quiet", side_effect=quiet), mock.patch.object(arms.gate, "warm_model_cache", return_value=1.25) as warm:
            try:
                result = arms.run_arm(self.spec(), self.out, self.rules(), self.config(self.fake_llama("--fake-chunks", "6")), root=self.root, note=note)
            except gate.GateError as error:
                result = error
        return result, samples, warm.call_count

    def test_a_card_that_is_taken_while_the_arm_gets_ready_is_waited_for_again_and_the_arm_gets_ready_anew(self):
        """The read of a model through can take minutes (362 s for the 217 GiB of DeepSeek V4.1 Flash) and the wait for a quiet machine another one: an engine that started without a last look at the card
        shared it with the program that had taken it meanwhile."""
        result, samples, warmed = self.taken_while_it_gets_ready(given_back=True)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual((samples, warmed), ([False, False], 2))  # what the other program loaded went through the page cache too: the model is read through again
        said = [note for note in self.notes if "took the card" in note or "starting llama-vulkan" in note]
        self.assertEqual(said[0], "arm a1: another program took the card while the arm got ready (9.00 GB of VRAM in use): the arm waits for it and gets ready again")
        self.assertEqual((len(said), "starting" in said[1]), (2, True), said)
        self.assertEqual(result["vram_before"], 900_000_000)  # what the card held when the engine started

    def test_a_card_that_keeps_an_arm_from_starting_leaves_the_directory_as_it_was(self):
        """The strata-inkling adapter exports its tokenizer into the arm's `state/` while the launch is planned (`InklingAdapter.ensure_tokenizer`). An exploration whose card was taken after that refused its own name
        when the same command was given again, and a series said of the arm that an attempt of it had been killed. Only what the plan wrote goes: the first run of a disturbed arm and what killed attempts
        left, also the one that this run moved aside, stay."""
        real, arm_dir = LlamaAdapter.build_launch, os.path.join(self.out, "a1")

        def put(name):
            path = os.path.join(arm_dir, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("{}")

        def exporting(adapter, model, options, port):
            put("state/inkling-tokenizer/%s/tokenizer.hf.json" % model["id"])
            return real(adapter, model, options, port)

        with mock.patch.object(LlamaAdapter, "build_launch", autospec=True, side_effect=exporting) as planned:
            for number, there in enumerate(((), ("disturbed/state/run.json", "killed-1/state/run.json"), ("disturbed/state/run.json", "killed-1/state/run.json", "state/run.json")), 1):
                with self.subTest(there=there):
                    shutil.rmtree(arm_dir, ignore_errors=True)
                    for name in there:
                        put(name)
                    self.assertIsInstance(self.taken_while_it_gets_ready(given_back=False)[0], gate.GateError)
                    self.assertEqual(planned.call_count, number)
                    self.assertEqual(sorted(os.path.relpath(os.path.join(base, name), arm_dir) for base, _, names in os.walk(arm_dir) for name in names),
                                     sorted("killed-2/" + name if name.startswith("state") else name for name in there))
                    self.assertFalse(os.path.exists(os.path.join(arm_dir, "state")))
                    self.write_vram(700_000_000)
            self.assertIsNone(self.run_arm()["failed"])
        self.assertTrue(os.path.isdir(os.path.join(arm_dir, "state", "inkling-tokenizer")))  # an arm that ran keeps it

    def test_a_card_that_is_taken_while_the_arm_gets_ready_and_stays_taken_is_the_machines_error(self):
        error, samples, _ = self.taken_while_it_gets_ready(given_back=False)
        self.assertIsInstance(error, gate.GateError)
        self.assertRegex(str(error), r"^card not free after 0\.3 s: 9\.00 GB of VRAM in use")
        self.assertEqual(samples, [False])
        self.assertNothingRan()

    def test_an_engine_that_lost_a_part_is_the_machines_error_and_no_result_of_the_arm(self):
        """An update of the system broke it, for every arm alike: a refusal that is read as the arm's fault (`ArmError`) is written down as its result, and the arm never runs again."""
        mend = self.break_engine()
        with self.assertRaisesRegex(arms.EngineBroken, r"^Il motore llama-vulkan non parte dopo l'aggiornamento: manca la libreria libvulkan\.so\.1\.$") as refused:
            self.run_arm()
        self.assertIsInstance(refused.exception, gate.GateError)
        self.assertNotIsInstance(refused.exception, arms.ArmError)
        self.assertNothingRan()
        mend()
        self.assertIsNone(self.run_arm()["failed"])  # the same arm, once the engine is mended

    def test_an_engine_that_loses_a_part_while_the_arm_gets_ready_is_the_machines_error_too(self):
        """The read of a model through takes minutes, and an update that ends in them leaves an engine that was whole when the launch was planned and exits as soon as it is started."""
        lost, server = os.path.join(self.work, "lost"), os.path.join(self.work, "loses-a-library")
        with open(server, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\ntouch '%s'\nexit 127\n" % lost)
        os.chmod(server, 0o755)
        config = self.config(server)
        problem = {"part": "libraries", "names": ["libvulkan.so.1"], "changed": []}
        with mock.patch.object(system.Health, "problems", lambda health: {"llama-vulkan": problem} if os.path.exists(lost) else {}):
            with self.assertRaisesRegex(arms.EngineBroken, "manca la libreria libvulkan.so.1"):
                self.run_arm(config=config)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))
        self.assertIn("engine exited with code 127 before it was ready", self.run_arm(config=config)["failed"])  # an engine that lost nothing: its failed start is the arm's result

    def test_an_engine_whose_program_goes_while_the_arm_gets_ready_is_the_machines_error_too(self):
        """The update may also take the program that the arm starts, as one of Python takes the environment of a Strata engine: the start itself fails, with no process and no exit code."""
        server = self.fake_llama("--fake-chunks", "6")
        config, taken, wait = self.config(server), server + ".taken", arms._wait_for_card

        def wait_and_lose(root, note) -> None:
            wait(root, note)
            os.rename(server, taken)

        problem = {"part": "python", "names": [], "changed": []}
        with mock.patch.object(system.Health, "problems", lambda health: {} if os.path.exists(server) else {"llama-vulkan": problem}):
            with mock.patch.object(arms, "_wait_for_card", wait_and_lose), self.assertRaisesRegex(arms.EngineBroken, "manca il suo ambiente Python"):
                self.run_arm(config=config)
            self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))
            os.rename(taken, server)
            self.assertIsNone(self.run_arm(config=config)["failed"])  # the same arm, once the engine is mended

    def test_an_arm_is_judged_by_what_its_engine_had_at_the_launchers_last_good_start(self):
        """The adapters of an arm write under the arm's own directory; the record of the good starts is the launcher's. Without it a package that was lost refused no arm, and what the engine never needed refused one."""
        config = self.config(self.fake_llama("--fake-chunks", "6"))
        os.makedirs(config["state_dir"])
        look = {"python": True, "found": ["regex"], "missing": ["jinja2"], "libraries": ["libodd.so.1"]}
        for had, missed, broken in ((["regex"], ["jinja2", "libodd.so.1"], None), (["jinja2", "regex"], ["libodd.so.1"], "al suo ambiente Python manca il pacchetto jinja2")):
            with open(os.path.join(config["state_dir"], "system.json"), "w", encoding="utf-8") as stream:
                json.dump({"schema_version": system.SCHEMA_VERSION, "engines": {"llama-vulkan": {"at": 1.0, "found": had, "missing": missed}}}, stream)
            with self.subTest(broken=broken), mock.patch.object(system.Health, "_look", lambda health, engine: look if engine == "llama-vulkan" else None):
                if broken:
                    with self.assertRaisesRegex(arms.EngineBroken, broken):
                        self.run_arm(self.spec(name="lost"), config=config)
                else:
                    self.assertIsNone(self.run_arm(self.spec(name="whole"), config=config)["failed"])

    def test_an_engine_that_cannot_start_is_a_failed_arm(self):
        broken = os.path.join(self.work, "broken")
        with open(broken, "w", encoding="utf-8") as stream:
            stream.write("#!/nonexistent/interpreter\n")
        os.chmod(broken, 0o755)
        result = self.run_arm(config=self.config(broken))
        self.assertTrue(result["failed"].startswith("cannot start"), result["failed"])

    def test_the_same_arm_is_never_run_over_its_result(self):
        self.run_arm()
        with self.assertRaisesRegex(arms.ArmError, "already has a result"):
            self.run_arm()

    def test_a_stop_ends_the_requests_and_is_no_failure(self):
        asked = []

        def stop(records):
            asked.append([(record["workload"], record["timed"]) for record in records])
            return "w2 is far under the base" if len(records) == 3 else None

        result = self.run_arm(self.spec(workloads=["w2", "u2"]), self.rules(runs=2, warmup=1), stop=stop)
        self.assertEqual((result["failed"], result["stopped"]), (None, "w2 is far under the base"))
        sent = [("w2", False), ("w2", True), ("w2", True)]
        self.assertEqual([(record["workload"], record["timed"]) for record in result["requests"]], sent)
        self.assertEqual(asked, [sent[:1], sent[:2], sent])  # after each request, the warm-up too, with all the records so far
        self.assertEqual((list(result["summary"]), result["summary"]["w2"]["n"]), (["w2"], 2))
        self.assertEqual(self.stopped_on_disk(), "w2 is far under the base")
        self.assertIn("arm a1: stopped after request 3 of 14: w2 is far under the base", self.notes)
        self.assertEqual(self.notes[-1], "arm a1: done")
        self.assertEngineGone(result)

    def stopped_on_disk(self) -> str | None:
        with open(os.path.join(self.out, "a1", "arm.json"), encoding="utf-8") as stream:
            return json.load(stream)["stopped"]

    def test_an_arm_without_a_stop_has_a_null(self):
        result = self.run_arm()
        self.assertEqual((len(result["requests"]), result["stopped"], self.stopped_on_disk()), (3, None, None))

    def test_a_stop_that_never_says_anything_lets_every_request_go(self):
        result = self.run_arm(stop=lambda records: None)
        self.assertEqual((len(result["requests"]), result["failed"], result["stopped"]), (3, None, None))

    def test_a_stop_is_not_asked_of_a_request_that_failed_the_arm(self):
        stop = mock.Mock(return_value="stopped")
        config = self.config(self.fake_llama("--fake-die-at-chunk", "3"))
        result = self.run_arm(self.spec(), self.rules(), config, stop=stop)
        self.assertTrue(result["failed"].startswith("engine exited"), result["failed"])
        self.assertIsNone(result["stopped"])
        stop.assert_not_called()

    def test_a_stop_is_not_asked_when_the_engine_is_gone_after_the_answer(self):
        stop, gone = mock.Mock(return_value="stopped"), arms._gone
        with mock.patch.object(arms, "_gone", side_effect=lambda proc, guard, where: "memory guard stopped the engine (swap_in) " + where if where.startswith("after ") else gone(proc, guard, where)):
            result = self.run_arm(stop=stop)
        self.assertTrue(result["failed"].startswith("memory guard stopped the engine (swap_in) after request 1 of 3"), result["failed"])
        self.assertEqual((len(result["requests"]), result["stopped"]), (1, None))
        stop.assert_not_called()

    def test_a_stream_cut_off_by_a_dying_engine_is_not_a_result(self):
        # Strata's server answers HTTP/1.0 and ends the body by closing the connection: a cut stream looks like a short answer
        config = self.timing_config("--http10", "--die-mid-request", "--chunks", "10")
        result = self.run_arm(self.spec(), self.rules(runs=2, warmup=1), config)
        self.assertEqual(result["failed"], "engine exited with code 3 during request 1 of 3 (w2)")
        self.assertEqual(result["requests"], [])
        self.assertIn("simulated engine crash", "\n".join(result["log_tail"]))


class GpuFiguresTest(ArmsBase):
    """What the arm records of the GPU: the quiet sample's GPU figures, and from the engine's ready to its end the clocks, the
    temperature, the power and the GPU time of the other clients of the card."""

    def timing_arm(self, **overrides) -> dict:
        return self.run_arm(self.spec(**overrides), self.rules(runs=3, warmup=1), self.timing_config("--chunks", "6", "--delay", "0.03"))

    def test_arm_records_gpu_figures(self):
        self.write_gpu(sclk_hz=2_450_000_000, mclk_hz=1_000_000_000, junction_mc=77_000, power_uw=300_000_000)
        result = self.timing_arm()
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["gpu"], {"sclk_mhz_median": 2450.0, "mclk_mhz_median": 1000.0, "junction_c_max": 77.0, "power_w_median": 300.0,
                                         "others_ms": 0.0, "other_kfd": []})  # nobody else holds the card through ROCm
        self.assertEqual(sorted(result["gpu"]), ["junction_c_max", "mclk_mhz_median", "other_kfd", "others_ms", "power_w_median", "sclk_mhz_median"])

    def test_the_figures_are_the_samples_from_ready_to_the_end(self):
        rows = [(100.0, 1, 1, 1, {"sclk_mhz": 30.0, "mclk_mhz": 96.0, "junction_c": 99.0, "power_w": 9.0}),  # while it loaded
                (200.0, 1, 1, 1, {"sclk_mhz": 2400.0, "mclk_mhz": 1000.0, "junction_c": 60.0, "power_w": 200.0}),
                (205.0, 1, 1, 1, {"sclk_mhz": 2500.0, "mclk_mhz": 1000.0, "junction_c": 71.0, "power_w": 250.0}),
                (210.0, 1, 1, 1, {"sclk_mhz": 2300.0, "mclk_mhz": None, "junction_c": 65.0, "power_w": None})]
        self.assertEqual(arms._gpu_figures(rows, 200.0, 12.5, []), {"sclk_mhz_median": 2400.0, "mclk_mhz_median": 1000.0, "junction_c_max": 71.0,
                                                                   "power_w_median": 225.0, "others_ms": 12.5, "other_kfd": []})
        self.assertEqual(arms._gpu_figures(rows, 300.0, None, [[4001, "nc_unit_test"]]), {"sclk_mhz_median": None, "mclk_mhz_median": None, "junction_c_max": None,
                                                                                          "power_w_median": None, "others_ms": None,
                                                                                          "other_kfd": [[4001, "nc_unit_test"]]})  # no sample after ready

    def test_the_others_time_is_taken_from_ready_to_the_end_with_the_engines_group_left_out(self):
        calls = []
        real = gate.gpu_clients

        def clients(root="/", pci=None, exclude_pgid=None):
            if exclude_pgid is None:
                return real(root, pci)  # the quiet check's
            calls.append(exclude_pgid)
            return {"1": 1_000_000_000, "2": 5} if len(calls) == 1 else {"1": 1_250_000_000, "2": 5, "3": 4_000_000}

        with mock.patch.object(arms.gate, "gpu_clients", clients):
            result = self.timing_arm()
        self.assertEqual(calls, [result["pgid"]] * 2)  # at ready and at the end, the group of the engine left out
        self.assertEqual(result["gpu"]["others_ms"], 254.0)  # 250 ms of a client that was there and 4 of one that came

    def test_an_unreadable_card_gives_none_figures_and_does_not_fail_the_arm(self):
        with mock.patch.object(arms.gate, "gpu_clients", side_effect=gate.GateError("no fdinfo")):
            result = self.timing_arm()
        self.assertIsNone(result["failed"], result["failed"])
        self.assertIsNone(result["gpu"]["others_ms"])
        self.assertEqual(result["quiet_before"]["gpu_others_ms"], None)
        self.assertEqual(result["gpu"]["sclk_mhz_median"], 2480.0)

    def test_an_arm_that_never_got_ready_has_no_gpu_figures(self):
        result = self.run_arm(self.spec(), self.rules(ready_timeout_s=1), self.config(self.fake_llama("--fake-load-s", str(fast.LIVES_S))))
        self.assertEqual(result["failed"], "not ready after 1 s")
        self.assertIsNone(result["gpu"])

    def test_a_busy_gpu_is_noted_before_the_start_and_recorded(self):
        self.write_gpu(busy=80)
        result = self.timing_arm()
        self.assertEqual(result["quiet_before"]["gpu_busy_pct"], 80)
        self.assertFalse(result["quiet_before"]["ok"])
        self.assertTrue(any("the machine is not quiet" in note and '"gpu_busy_pct": 80' in note for note in self.notes))


    # ---- what else held the card, in the kernel's own list of the processes that hold it through ROCm

    def holder(self, pid: int, comm: str) -> None:
        """A process that holds the card through ROCm, in the fake machine's `sys/class/kfd/kfd/proc` and `proc`: not the engine, whose pid the test does not know."""
        self.put("sys/class/kfd/kfd/proc/%d/vram_4672" % pid, "1073741824\n")
        self.put("proc/%d/comm" % pid, comm + "\n")
        self.put("proc/%d/stat" % pid, "%d (%s) S 1 %d %d 0 -1 4194304 0 0 0 0\n" % (pid, comm, pid, pid))

    def test_a_process_that_held_the_card_through_rocm_is_recorded_and_the_job_log_says_disturbed(self):
        """A HIP program has no `drm-engine-*` line in its fdinfo however busy it keeps the card (a unit-test binary under the GPU lock held it at 100 % with none), so
        `others_ms` said 0 for every arm beside one: the kernel's own list of the processes that hold the card through ROCm is the only place that has it."""
        self.holder(4001, "nc_unit_test")
        result = self.timing_arm()
        self.assertEqual(result["gpu"]["other_kfd"], [[4001, "nc_unit_test"]])
        self.assertEqual(result["gpu"]["others_ms"], 0.0)  # the DRM figure alone would have said the card was clean
        self.assertTrue(any("DISTURBED" in note and "nc_unit_test (pid 4001)" in note for note in self.notes), self.notes)

    def test_a_program_that_only_imported_torch_does_not_disturb_the_arm(self):
        """The entries of the driver's directory of such a program, as they were on this machine on 2026-12-22: an empty `queues` and 0 bytes on both GPUs."""
        self.holder(4001, "python")
        self.put("sys/class/kfd/kfd/proc/4001/vram_4672", "0\n")
        self.put("sys/class/kfd/kfd/proc/4001/vram_25146", "0\n")
        os.makedirs(os.path.join(self.root, "sys", "class", "kfd", "kfd", "proc", "4001", "queues"))
        result = self.timing_arm()
        self.assertEqual((result["gpu"]["other_kfd"], result["quiet_before"]["kfd_clients"], result["quiet_before"]["ok"]), ([], [], True))
        self.assertFalse(any("DISTURBED" in note or "not quiet" in note for note in self.notes), self.notes)

    def test_a_card_that_nobody_else_holds_through_rocm_says_so_with_an_empty_list(self):
        os.makedirs(os.path.join(self.root, "sys", "class", "kfd", "kfd", "proc"))
        self.assertEqual(self.timing_arm()["gpu"]["other_kfd"], [])
        self.assertFalse(any("through ROCm" in note for note in self.notes))

    def test_the_engine_is_not_another_holder_of_the_card(self):
        """The group of the engine is left out, and a Strata engine's own group and session are the guard's to exclude (`gate.kfd_clients`)."""
        real = gate.kfd_clients
        seen = []

        def clients(root="/", exclude_pgid=None):
            seen.append(exclude_pgid)
            return real(root, exclude_pgid)

        with mock.patch.object(arms.gate, "kfd_clients", clients):
            result = self.timing_arm()
        self.assertEqual({pgid for pgid in seen if pgid is not None}, {result["pgid"]})  # the quiet check of the arm's start has no group to leave out

    # ---- what the arm says of the machine it ran on

    def test_the_arm_records_the_state_of_the_machine_before_its_engine_starts(self):
        self.put("proc/sys/kernel/osrelease", "7.2.9-2-cachyos\n")
        self.put("sys/kernel/mm/transparent_hugepage/enabled", "always madvise [never]\n")
        result = self.timing_arm()
        self.assertEqual(result["machine_state"], gate.machine_state(self.root))
        self.assertEqual((result["machine_state"]["kernel"], result["machine_state"]["thp"]), ("7.2.9-2-cachyos", "never"))
        self.assertEqual(result["memory_start"], {"mem_available": 40 * 1024 ** 3, "swap_used": 0})

    def test_the_arm_records_how_far_the_counters_of_the_memory_moved_during_it(self):
        self.put("proc/vmstat", "pswpin 100\npswpout 200\ncompact_stall 7\nthp_collapse_alloc 1\npgscan_direct 50\npgscan_kswapd 60\npgmigrate_success 1000\nnr_free_pages 5\n")

        def moved(pgid, ticks):
            self.put("proc/vmstat", "pswpin 612\npswpout 200\ncompact_stall 9\nthp_collapse_alloc 1\npgscan_direct 80\npgscan_kswapd 65\npgmigrate_success 4000\nnr_free_pages 9\n")

        result = self.run_arm(on_start=moved)
        self.assertEqual(result["vmstat_delta"], {"pswpin": 512, "pswpout": 0, "compact_stall": 2, "thp_collapse_alloc": 0, "pgscan_direct": 30, "pgscan_kswapd": 5,
                                                  "pgmigrate_success": 3000})
        self.assertEqual(result["swap_in_mib"], 2.0)  # 512 pages of 4 KiB: the figure derived from the same counter

    def test_an_unreadable_vmstat_has_no_delta(self):
        os.unlink(os.path.join(self.root, "proc", "vmstat"))
        self.assertIsNone(self.run_arm()["vmstat_delta"])

    def test_each_request_says_how_long_the_kernel_kept_the_engines_queues_evicted(self):
        """llama.cpp's HIP engine prints no pause line; the kernel's counter of the process is the one place that says a pause hit a request, for every ROCm engine."""
        readings = iter([{"4672": 100, "25146": 100}, {"4672": 400, "25146": 400}, {"4672": 400, "25146": 400}, {"4672": 400, "25146": 450}, None, None])
        with mock.patch.object(arms.gate, "kfd_evicted_ms", side_effect=lambda root, pids: next(readings)) as counter:
            result = self.run_arm(self.spec(), self.rules(runs=1, warmup=0), self.timing_config("--chunks", "6"))
            result_two = self.run_arm(self.spec(name="a2"), self.rules(runs=1, warmup=0), self.timing_config("--chunks", "6"))
        self.assertEqual([r["kfd_evicted_ms"] for r in result["requests"]], [{"4672": 300, "25146": 300}])
        self.assertEqual([r["kfd_evicted_ms"] for r in result_two["requests"]], [{"4672": 0, "25146": 50}])
        self.assertEqual(counter.call_args_list[0].args[1], [result["pgid"]])  # the process the arm started: llama-server is the engine

    def test_each_request_says_how_long_the_engines_threads_were_in_the_kernel_after_the_first_token(self):
        """The read of the prompt is left out: the first reading of a request is made when its first token comes."""
        readings = iter([{1: 100, 2: 40}, {1: 350, 2: 90, 3: 5}, {1: 400}, None])
        with mock.patch.object(arms.gate, "threads_kernel_ms", side_effect=lambda pid, root: next(readings)) as counter:
            result = self.run_arm(self.spec(), self.rules(runs=1, warmup=0), self.timing_config("--chunks", "6"))
            result_two = self.run_arm(self.spec(name="a2"), self.rules(runs=1, warmup=0), self.timing_config("--chunks", "6"))
        self.assertEqual([r["kernel_ms"] for r in result["requests"]], [{"busiest": 250, "all": 305}])
        self.assertEqual([r["kernel_ms"] for r in result_two["requests"]], [None])
        self.assertEqual(counter.call_args_list[0].args[0], result["pgid"])

    def test_an_engine_with_no_counter_has_none_for_each_request(self):
        result = self.run_arm()
        self.assertEqual([r["kfd_evicted_ms"] for r in result["requests"]], [None] * len(result["requests"]))  # a Vulkan engine is not in the kernel's list


class WarmCacheArmTest(ArmsBase):
    """An arm whose launch drops no page cache reads its model's files through before it starts (`gate.warm_model_cache`), so that every
    arm of a series starts from the same cache state."""

    def warmed(self, **kwargs) -> tuple:
        seen = []

        def warm(paths):
            seen.append((list(paths), os.path.exists(os.path.join(self.out, "a1", "engine.log"))))
            return 1.25

        with mock.patch.object(arms.gate, "warm_model_cache", side_effect=warm):
            result = self.run_arm(**kwargs)
        return result, seen

    def test_a_llama_arm_warms_the_model_cache_before_its_engine_starts(self):
        result, seen = self.warmed()
        self.assertEqual(seen, [([self.model], False)])  # once, with the model's file, and no engine was running yet
        self.assertEqual(result["warm_s"], 1.25)
        self.assertTrue(any("warmed" in note and "1.2" in note for note in self.notes), self.notes)

    def test_the_warm_time_is_the_real_one_without_a_mock(self):
        result = self.run_arm()
        self.assertGreaterEqual(result["warm_s"], 0.0)
        self.assertLess(result["warm_s"], fast.HANG_S)

    def test_the_files_are_every_shard_of_the_model_and_the_drafter_of_the_launch(self):
        entry = {"path": "/m/a-00001-of-00002.gguf", "descriptor": {"files": ["/m/a-00001-of-00002.gguf", "/m/a-00002-of-00002.gguf"]}}
        self.assertEqual(arms._warm_files(entry, ["/b/llama-server", "--model", "/m/a-00001-of-00002.gguf", "-md", "/m/drafter.gguf", "-c", "8"]),
                         ["/m/a-00001-of-00002.gguf", "/m/a-00002-of-00002.gguf", "/m/drafter.gguf"])
        self.assertEqual(arms._warm_files({"path": "/m/b.gguf", "descriptor": {}}, ["x", "--model-draft=/m/d.gguf", "--model-draft", "/m/e.gguf"]),
                         ["/m/b.gguf", "/m/d.gguf", "/m/e.gguf"])

    def test_nothing_is_read_while_the_card_is_not_free(self):
        self.write_vram(3_000_000_000)
        with mock.patch.object(arms.gate, "warm_model_cache") as warm, self.assertRaisesRegex(gate.GateError, "card not free"):
            self.run_arm()
        warm.assert_not_called()

    def test_an_arm_that_dropped_the_cache_is_not_warmed(self):
        real = LlamaAdapter.build_launch

        def dropping(adapter, model, options, port):
            return dataclasses.replace(real(adapter, model, options, port), drop_cache=[self.model])

        with mock.patch.object(LlamaAdapter, "build_launch", autospec=True, side_effect=dropping):
            result, seen = self.warmed()
        self.assertEqual((seen, result["warm_s"]), ([], None))
        self.assertTrue(any("page cache of 1 files dropped" in note for note in self.notes), self.notes)


class SettleAfterWarmUpTest(ArmsBase):
    """The quiet sample of an arm is taken after the machine has settled: the disk still writing and the file system's kernel workers (btrfs-endio) at the tail of
    the warm read made two arms of the DeepSeek series DISTURBED with nothing else running (ds41-iq1s, series s1), and an arm of Strata, which is not warmed,
    met a browser's disk traffic (21.8 MB/s) in its one sample 2 s before a start of 150 s (qwen4-q8-1m, series pin33, arm pin331) and was labelled DISTURBED
    beside arms that had waited: every arm waits the same way."""

    def sample(self, ok: bool, kbps: float = 0.0) -> dict:
        return {"ok": ok, "busy_cores": 0.3 if not ok else 0.0, "disk_kbps": kbps, "top": [[612, "kworker/u16:3-btrfs-endio", 0.3]] if not ok else [],
                "gpu_busy_pct": 0, "gpu_others_ms": 0.0}

    def arm(self, samples: list, settle_s: float = 60.0, **kwargs) -> tuple:
        """(the arm's result, the number of quiet samples taken). The machine is a fake one whose clock the samples move: each `gate.quiet` takes
        2 s of it and returns the next of `samples`, the last one again when they run out. The warm read takes none."""
        now, taken = [1000.0], []

        def quiet(root="/", seconds=2.0, **ignored):
            now[0] += 2.0
            taken.append(seconds)
            return dict(samples[min(len(taken), len(samples)) - 1])

        with (mock.patch.object(arms.gate, "warm_model_cache", return_value=1.25), mock.patch.object(arms.gate, "quiet", side_effect=quiet),
              mock.patch.object(arms, "_clock", side_effect=lambda: now[0]), mock.patch.object(arms, "SETTLE_S", settle_s)):
            result = self.run_arm(**kwargs)
        return result, len(taken)

    def settled(self) -> list:
        return [note for note in self.notes if "the machine was not quiet before the start" in note]

    def test_a_quiet_machine_after_the_warm_up_is_sampled_once_and_waited_for_not_at_all(self):
        result, taken = self.arm([self.sample(True)])
        self.assertEqual((taken, result["settle_s"], result["quiet_before"]["ok"]), (1, 0.0, True))
        self.assertEqual(self.settled(), [])  # nothing to say: it did not have to wait

    def test_two_loud_samples_and_a_quiet_one_record_the_quiet_one_and_the_wait(self):
        loud = self.sample(False, kbps=12_800.0)
        result, taken = self.arm([loud, loud, self.sample(True, kbps=40.0)])
        self.assertEqual(taken, 3)
        self.assertTrue(result["quiet_before"]["ok"])
        self.assertEqual(result["quiet_before"]["disk_kbps"], 40.0)  # the sample that decided, not the first loud one
        self.assertEqual(result["settle_s"], 4.0)  # from the end of the first sample to the end of the third: two samples of 2 s
        self.assertEqual(len(self.settled()), 1, self.notes)  # one line, and it names the wait
        self.assertIn("4.0 s", self.settled()[0])
        self.assertFalse(any("the machine is not quiet" in note for note in self.notes))  # the arm is not DISTURBED
        self.assertIsNone(result["failed"], result["failed"])

    def test_a_machine_that_stays_loud_is_sampled_until_the_cap_and_the_last_sample_is_recorded(self):
        samples = [self.sample(False, kbps=8_700.0 + number) for number in range(40)]
        result, taken = self.arm(samples, settle_s=10.0)
        self.assertEqual(taken, 6)  # the first sample ends at 2 s, the cap is at 12 s: the sixth sample ends there
        self.assertFalse(result["quiet_before"]["ok"])
        self.assertEqual(result["quiet_before"]["disk_kbps"], 8_705.0)  # the sixth, not the first
        self.assertEqual(result["settle_s"], 10.0)
        self.assertEqual(len(self.settled()), 1, self.notes)
        self.assertTrue(any("the machine is not quiet" in note and "8705.0" in note for note in self.notes), self.notes)  # DISTURBED as before
        self.assertIsNone(result["failed"], result["failed"])  # a loud machine labels the arm, it does not stop it

    def test_a_sample_that_cannot_be_taken_is_recorded_and_not_waited_for(self):
        with mock.patch.object(arms.gate, "warm_model_cache", return_value=1.25), \
                mock.patch.object(arms.gate, "quiet", side_effect=gate.GateError("no /proc/stat")) as quiet:
            result = self.run_arm()
        self.assertEqual((quiet.call_count, result["settle_s"]), (1, 0.0))
        self.assertEqual(result["quiet_before"], {"error": "no /proc/stat"})

    def not_warmed(self, samples: list, settle_s: float = 60.0) -> tuple:
        """The same as `arm`, for an arm whose launch drops the page cache and so has no warm read (a Strata engine's)."""
        real = LlamaAdapter.build_launch

        def dropping(adapter, model, options, port):
            return dataclasses.replace(real(adapter, model, options, port), drop_cache=[self.model])

        with mock.patch.object(LlamaAdapter, "build_launch", autospec=True, side_effect=dropping):
            result, taken = self.arm(samples, settle_s)
        self.assertIsNone(result["warm_s"])  # nothing of its own was read
        return result, taken

    def test_an_arm_that_was_not_warmed_waits_for_a_quiet_machine_as_a_warmed_one_does(self):
        loud = self.sample(False, kbps=21_800.0)
        result, taken = self.not_warmed([loud, loud, self.sample(True, kbps=30.0)])
        self.assertEqual(taken, 3)
        self.assertTrue(result["quiet_before"]["ok"])
        self.assertEqual(result["quiet_before"]["disk_kbps"], 30.0)  # the sample that decided, not the loud one 2 s before the start
        self.assertEqual(result["settle_s"], 4.0)
        self.assertEqual(len(self.settled()), 1, self.notes)
        self.assertFalse(any("the machine is not quiet" in note for note in self.notes))  # not DISTURBED: it was quiet when it started

    def test_an_arm_that_was_not_warmed_and_finds_a_quiet_machine_waits_not_at_all(self):
        result, taken = self.not_warmed([self.sample(True)])
        self.assertEqual((taken, result["settle_s"]), (1, 0.0))  # 0.0, as for a warmed arm: not None, which would say that nothing was waited for
        self.assertEqual(self.settled(), [])

    def test_an_arm_that_was_not_warmed_and_never_finds_a_quiet_machine_is_labelled_after_the_cap(self):
        result, taken = self.not_warmed([self.sample(False, kbps=9_000.0 + number) for number in range(40)], settle_s=10.0)
        self.assertEqual((taken, result["settle_s"], result["quiet_before"]["ok"]), (6, 10.0, False))
        self.assertTrue(any("the machine is not quiet" in note for note in self.notes), self.notes)

    def test_the_wait_runs_on_the_real_clock_too_and_ends_at_the_cap(self):
        loud = self.sample(False)
        def slow(*args, **kwargs):
            time.sleep(0.05)  # a sample takes its seconds, as gate.quiet does
            return loud

        with mock.patch.object(arms.gate, "warm_model_cache", return_value=1.25), mock.patch.object(arms.gate, "quiet", side_effect=slow) as quiet:
            result = self.run_arm()  # fast.py gives the cap 0.2 s
        self.assertGreater(quiet.call_count, 1)
        self.assertGreaterEqual(result["settle_s"], arms.SETTLE_S)
        self.assertLess(result["settle_s"], fast.HANG_S)


class EngineContextTest(ArmsBase):
    """The finding of 2026-12-12 (08, 2): an arm checked the run config and the command line, never what the engine got. llama-server caps a slot at the model's training context
    (`n_ctx_slot` of both pinned builds), so `-c 1048576` may serve 262144; the engine says what it serves once it is ready, and the arm records it beside what it asked for."""

    def says(self, **answers):
        """A server on loopback that answers `GET <path>` with the JSON `answers[path]`, else 404; its port."""
        from .test_launcher import FakeLauncher
        fake = FakeLauncher(lambda path, n: (200, answers[path]) if path in answers else (404, {"error": "no"}))
        self.addCleanup(fake.close)
        return int(fake.url.rsplit(":", 1)[1])

    def test_llama_server_says_it_on_props_and_the_strata_server_on_health(self):
        self.assertEqual(arms.engine_context("llama-hip", self.says(**{"/props": {"default_generation_settings": {"n_ctx": 1048576}}})),
                         {"served": 1048576, "source": "/props"})
        for engine in ("strata", "strata-q4", "strata-inkling", "strata-nemochonk"):
            with self.subTest(engine=engine):
                self.assertEqual(arms.engine_context(engine, self.says(**{"/health": {"status": "ok", "max_context": 262144}})), {"served": 262144, "source": "/health"})

    def test_an_engine_that_says_nothing_or_nothing_that_is_a_context_leaves_it_unrecorded(self):
        for engine, answers in (("llama-vulkan", {"/health": {"status": "ok"}}), ("llama-vulkan", {"/props": {"chat_template": "x"}}),
                                ("llama-vulkan", {"/props": {"default_generation_settings": {"n_ctx": 0}}}), ("llama-vulkan", {"/props": {"default_generation_settings": {"n_ctx": "big"}}}),
                                ("llama-vulkan", {"/props": {"default_generation_settings": {"n_ctx": True}}}), ("llama-vulkan", {"/props": []}),
                                ("strata-q4", {"/health": {"status": "ok", "loaded": True}}), ("strata-q4", {"/health": {"max_context": -1}})):
            with self.subTest(engine=engine, answers=answers):
                self.assertIsNone(arms.engine_context(engine, self.says(**answers)))
        self.assertIsNone(arms.engine_context("llama-vulkan", free_port(PORT_BASE + 120)))  # nothing listens

    def test_an_arm_records_the_context_the_engine_serves_beside_the_one_it_asked_for(self):
        result = self.run_arm(config=self.timing_config("--n-ctx", str(CONTEXT)))
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["engine_context"], {"asked": CONTEXT, "served": CONTEXT, "source": "/props"})

    def test_a_context_above_the_one_asked_is_no_fault_llama_cpp_rounds_it_up(self):
        result = self.run_arm(config=self.timing_config("--n-ctx", str(CONTEXT + 256)))
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["engine_context"], {"asked": CONTEXT, "served": CONTEXT + 256, "source": "/props"})

    def test_an_engine_that_serves_less_than_the_arm_asked_for_fails_the_arm_before_it_is_asked_anything(self):
        result = self.run_arm(config=self.timing_config("--n-ctx", "4096"), invariants=self.recorded_invariants())
        self.assertEqual(result["failed"], "the engine serves a context of 4096 tokens (/props), less than the %d the arm asked for" % CONTEXT)
        self.assertEqual(result["engine_context"], {"asked": CONTEXT, "served": 4096, "source": "/props"})  # the evidence stays
        self.assertEqual(result["requests"], [])
        self.assertEngineGone(result)

    def test_an_engine_that_says_nothing_is_not_failed_and_has_none_recorded(self):
        result = self.run_arm(config=self.timing_config())
        self.assertIsNone(result["failed"], result["failed"])
        self.assertIsNone(result["engine_context"])


class ServerDraftsTest(ArmsBase):
    """The drafts of a request that the engine's log does not count. strata-nemochonk prints no line of its own for a request, so 106 recorded arms of it have no draft counts; the Python server that
    drives it reads them in the engine's `DONE` line and says them of the last request on `GET /v1/status` (`last_timings`), whichever route the request came by: the `timings` of the last chunk of
    /v1/chat/completions, and what /v1/messages, whose events have no field for them, does not carry. The figures are those of a calibration of the launcher (`bench.json`)."""
    TIMINGS = {"cache_n": 0, "draft_n": 128, "draft_n_accepted": 64, "predicted_ms": 1455.3, "predicted_n": 128, "predicted_per_second": 88.0, "predicted_per_token_ms": 11.37,
               "prompt_ms": 178.7, "prompt_n": 42, "prompt_per_second": 235.0, "prompt_per_token_ms": 4.256}

    def asked(self, timings, sent: float = 1000.4, tokens: int = 128, status: int = 200) -> dict | None:
        """What `arms.request_drafts` keeps of a server whose last request, sent at `sent` and `tokens` long for the client, has `timings`."""
        from .test_launcher import FakeLauncher
        fake = FakeLauncher(lambda path, n: (status, {"service": "strata", "last_timings": timings}) if path == "/v1/status" else (404, {"error": "no"}))
        self.addCleanup(fake.close)
        return arms.request_drafts(int(fake.url.rsplit(":", 1)[1]), sent, tokens)

    def test_the_counts_of_the_last_request_are_those_of_the_status_route(self):
        self.assertEqual(self.asked({**self.TIMINGS, "at": 1002}), {"draft_accepted": 64, "draft_generated": 128, "draft_acceptance": 0.5})
        self.assertEqual(self.asked({**self.TIMINGS, "draft_n": 72, "draft_n_accepted": 54, "at": 1000}),  # it ended in the second in which it was sent: `at` has whole seconds
                         {"draft_accepted": 54, "draft_generated": 72, "draft_acceptance": 0.75})

    def test_an_engine_that_drafted_nothing_says_so(self):
        """A stated zero is a count: a drafter that loaded and never drafted is a fault that an arm must show."""
        self.assertEqual(self.asked({**self.TIMINGS, "draft_n": 0, "draft_n_accepted": 0, "at": 1002}), {"draft_accepted": 0, "draft_generated": 0})

    def test_figures_of_another_request_and_figures_that_are_no_counts_are_none(self):
        without = {key: value for key, value in self.TIMINGS.items() if not key.startswith("draft_n")}
        for name, timings in (("no request ended", None), ("another request's tokens", {**self.TIMINGS, "predicted_n": 127, "at": 1002}), ("ended before this one was sent", {**self.TIMINGS, "at": 999}),
                              ("no time", dict(self.TIMINGS)), ("an engine that reports none", {**without, "at": 1002}), ("one of the two", {**without, "draft_n": 128, "at": 1002}),
                              ("a word", {**self.TIMINGS, "draft_n": "128", "at": 1002}), ("a truth value", {**self.TIMINGS, "draft_n_accepted": True, "at": 1002}),
                              ("below zero", {**self.TIMINGS, "draft_n_accepted": -1, "at": 1002}), ("more taken than made", {**self.TIMINGS, "draft_n": 63, "at": 1002}), ("a list", [1])):
            with self.subTest(name):
                self.assertIsNone(self.asked(timings))
        self.assertIsNone(self.asked({**self.TIMINGS, "at": 1002}, status=404))  # a server without the route
        self.assertIsNone(arms.request_drafts(free_port(PORT_BASE + 120), 1000.4, 128))  # nothing listens


class StrataNemochonkArmTest(ArmsBase):
    """A whole arm of strata-nemochonk: its server prints one line for a request, without drafts, and says them on /v1/status, so the requests of both routes have them in their records."""
    LOADED = "[nc] Loaded in 113.52s | CPU=12 thr (mxfp4=avx2-fma, sk=avx2) | FP8=0 KQ_lin=413 KQ_exp=0 SK=0 | P2P=0 | overlap=1 | promote=3 | MTP=1 | eprof=0 | kv=q4_0 | chunk=1024"

    def setUp(self):
        super().setUp()
        self.write_meminfo(avail_kb=56 * 1024 * 1024)
        self.nano = classify.classify(fixtures.nemochonk_gguf(self.work))
        Registry(os.path.join(self.work, "data")).add(self.nano)
        self.fake = helpers.nemochonk_adapter(self.work)
        lab = os.path.join(self.work, "lab")
        patch = mock.patch.object(paths, "lab_root", return_value=lab)
        patch.start()
        self.addCleanup(patch.stop)
        freeze_requests(lab, {"01.json": json.dumps({"max_tokens": 32000, "messages": [{"role": "user", "content": [{"type": "text", "text": "Write the function."}]}]})})

    def arm(self, name: str = "a1", timings: dict | None = None, engine_args: tuple = (), start_line: bool = True) -> dict:
        """The record of an arm with one request of each route, whose server says `timings` of every request and whose engine was started with `engine_args` beside the launcher's own."""
        args = ["--chunks", "128", "--delay", "0.001", "--server-timings", json.dumps(timings or ServerDraftsTest.TIMINGS), "--startup-line", self.LOADED, *(["--start-line"] if start_line else [])]
        config = self.config(self.fake_llama())
        config["strata_nemochonk"].update(exe=self.fake.exe, root=self.fake.root, python=self.script("python-%s" % name, TIMING_ENGINE, *args))
        spec = self.spec(name=name, model_id=self.nano["id"], engine="strata-nemochonk", options={"max_context": 65536}, workloads=["w2", "cc"],
                         config_patch={"strata_nemochonk": {"extra_args": list(engine_args)}} if engine_args else {})
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), config)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([record["workload"] for record in result["requests"]], ["w2", "cc"])
        return result

    def counts(self, result: dict) -> list:
        return [{key: value for key, value in record["engine"].items() if key.startswith("draft_")} for record in result["requests"]]

    def test_the_requests_of_both_routes_have_the_counts_of_the_server(self):
        result = self.arm()
        self.assertEqual(self.counts(result), [{"draft_accepted": 64, "draft_generated": 128, "draft_acceptance": 0.5}] * 2)
        self.assertEqual([record["engine"]["eval_tokens"] for record in result["requests"]], [128, 128])  # the engine's own line, as before
        self.assertIs(result["drafter_active"], True)
        # 64 of the 128 tokens of a request were drafts that were taken: 64 steps, at the rate that the engine's line says (10 and 20 tok/s for requests 1 and 2)
        self.assertEqual([seriesresult.verify_windows_per_s(record) for record in result["requests"]], [5.0, 10.0])

    def test_an_engine_that_a_lookup_drafts_for_too_has_no_counts(self):
        """The drafts of the engine's suffix lookup (`--lookup N`) are in no count of its `DONE` line: with them the steps of a request would be too many. An engine whose command line is not known may have one."""
        self.assertEqual(self.counts(self.arm(engine_args=("--lookup", "3"))), [{}, {}])
        self.assertEqual(self.counts(self.arm("a2", engine_args=("--lookup", "0"))), [{"draft_accepted": 64, "draft_generated": 128, "draft_acceptance": 0.5}] * 2)
        self.assertEqual(self.counts(self.arm("a3", start_line=False)), [{}, {}])

    def test_a_drafter_that_loaded_and_never_drafted_did_not_draft(self):
        result = self.arm(timings={**ServerDraftsTest.TIMINGS, "draft_n": 0, "draft_n_accepted": 0})
        self.assertEqual(self.counts(result), [{"draft_accepted": 0, "draft_generated": 0}] * 2)
        self.assertIs(result["drafter_active"], False)  # the load line says MTP=1


class EngineFilesTest(ArmsBase):
    """The finding of 2026-12-12 (08, 2): `strata/rt/` was made again on 2026-12-14 23:41 under the same command line, and no record said so. The files a Strata engine's launch
    hands it are recorded at the start, and a series says when they are not the same in every arm of a comparison."""

    def launch_files(self, **flags) -> dict:
        """The `files` of a planned launch of a Strata engine: a run config whose `args` hold each flag with its value."""
        words = [word for flag, value in flags.items() for word in ("--" + flag.replace("_", "-"), value)]
        return {os.path.join(self.work, "state", "run", "strata-q4-m.json"): json.dumps({"exe": "/b/strata", "args": ["--expert-cache", "auto", *words, "--kv", "q4_0"]})}

    def test_the_files_of_the_launch_are_recorded_with_their_size_and_time_in_the_order_of_the_command_line(self):
        trunk = os.path.join(self.work, "trunk.gguf")
        with open(trunk, "wb") as stream:
            stream.write(b"x" * 1000)
        os.utime(trunk, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
        pack = os.path.join(self.work, "pack")
        os.makedirs(pack)
        for name, size, when in (("dense.bin", 300, 1_700_000_100), ("experts.bin", 5000, 1_700_000_300)):
            with open(os.path.join(pack, name), "wb") as stream:
                stream.write(b"y" * size)
            os.utime(os.path.join(pack, name), (when, when))
        os.utime(pack, ns=(1_700_000_050_000_000_000, 1_700_000_050_000_000_000))  # a file written in a directory moves its time: the newest is the experts'
        found = arms.engine_files("strata-q4", self.launch_files(pack=pack, native=trunk, mtp=os.path.join(self.work, "rt-gone")))
        self.assertEqual([item["flag"] for item in found], ["--pack", "--native", "--mtp"])
        self.assertEqual(found[0], {"flag": "--pack", "path": pack, "size": 5300, "mtime_ns": 1_700_000_300_000_000_000, "files": 2})  # a directory: the sum and the newest
        self.assertEqual(found[1], {"flag": "--native", "path": trunk, "size": 1000, "mtime_ns": 1_700_000_000_000_000_000, "files": 1})
        self.assertEqual(found[2], {"flag": "--mtp", "path": os.path.join(self.work, "rt-gone"), "size": None, "mtime_ns": None, "files": None})  # not there: it says so

    def test_a_directory_whose_file_was_written_in_place_changes_by_that_files_time(self):
        directory = os.path.join(self.work, "rt")
        os.makedirs(directory)
        path = os.path.join(directory, "experts.bin")
        with open(path, "wb") as stream:
            stream.write(b"z" * 10)
        os.utime(directory, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
        os.utime(path, ns=(1_700_000_500_000_000_000, 1_700_000_500_000_000_000))
        self.assertEqual(arms._file_facts(directory)["mtime_ns"], 1_700_000_500_000_000_000)

    def test_a_llama_cpp_arm_records_none_and_a_launch_with_none_of_the_flags_an_empty_list(self):
        self.assertIsNone(arms.engine_files("llama-vulkan", self.launch_files(pack="/p")))
        self.assertEqual(arms.engine_files("strata-q4", {}), [])
        self.assertEqual(arms.engine_files("strata-q4", self.launch_files(spec="4")), [])

    def test_a_flag_that_is_a_switch_of_the_engine_is_no_file_of_it(self):
        """strata-nemochonk's `--mtp 1` (or `--mtp 0`) is the switch of the model's own MTP block: the first real arm of the engine recorded `{"flag": "--mtp", "path": "1", "size": null, ...}`
        as a file. For strata and strata-q4 the same flag is the directory of the MTP layer, and is a file there."""
        self.assertEqual(arms.engine_files("strata-nemochonk", self.launch_files(mtp="1", mtp_depth="3")), [])
        self.assertEqual(arms.engine_files("strata-nemochonk", self.launch_files(mtp="0")), [])
        self.assertEqual([item["flag"] for item in arms.engine_files("strata-q4", self.launch_files(mtp="1"))], ["--mtp"])
        self.assertEqual([item["flag"] for item in arms.engine_files("strata", self.launch_files(mtp="/rt"))], ["--mtp"])

    def test_a_llama_cpp_arm_has_the_key_with_no_value(self):
        self.assertIsNone(self.run_arm()["engine_files"])


class VramPeakTest(ArmsBase):
    """The finding of 2026-12-18 (15-4): the VRAM was recorded at ready only, and HIP grows after the first request (410 MiB for a long prompt), so no arm could say what it needed.
    The guard samples the card every few seconds; the highest sample from ready on, and the request that was running then, are in `arm.json`."""

    def rise_during(self, request: int, to: int):
        """Patch `arms._stream` so that the card holds `to` bytes of VRAM while request number `request` is answered, for as long as the guard needs to see it, and what it held before after it."""
        real, real_guard, seen, guards = arms._stream, gate.Guard, [], []

        def guard(*args, **kwargs):
            guards.append(real_guard(*args, **kwargs))
            return guards[-1]

        def stream(port, body, stall_s, messages=False, first=None):
            seen.append(1)
            if len(seen) != request:
                return real(port, body, stall_s, messages=messages, first=first)
            self.write_vram(to)
            fast.until(lambda: any(row[3] == to for row in guards[0].series))
            try:
                return real(port, body, stall_s, messages=messages, first=first)
            finally:
                self.write_vram(700_000_000)

        for module, name, stand_in in ((arms, "_stream", stream), (gate, "Guard", guard)):
            patch = mock.patch.object(module, name, stand_in)
            patch.start()
            self.addCleanup(patch.stop)

    def test_the_peak_the_guard_saw_after_ready_is_recorded_with_the_request_it_was_seen_in(self):
        self.rise_during(2, 5_000_000_000)
        result = self.run_arm(self.spec(), self.rules(runs=2, warmup=1))
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["vram_ready"], 700_000_000)
        self.assertEqual((result["vram_peak"], result["vram_peak_request"]), (5_000_000_000, 2))
        self.assertGreater(result["vram_peak"], result["vram_ready"])

    def test_the_memory_that_the_engine_asked_of_the_card_and_has_elsewhere_is_recorded(self):
        def held(short):
            return {"requested": 21848 * MIB, "vram": (21848 - short) * MIB, "gtt": 0, "evicted": 0, "short": short * MIB, "free": 2560 * MIB}

        for short, said in ((912, ["arm base: NOT ON THE CARD: 912 MiB of the 21848 MiB that the engine asked of the card were in the PC's memory, with 2560 MiB of the card free"]), (64, [])):
            with self.subTest(short=short), mock.patch.object(gate, "engine_memory", return_value=held(short)):
                self.notes.clear()
                result = self.run_arm(self.spec(name="base%d" % short))
                self.assertIsNone(result["failed"], result["failed"])
                seen = result["engine_memory"]
                self.assertEqual({key: seen[key] for key in held(0)}, held(short))
                self.assertGreaterEqual(seen["samples"], 1)
                self.assertEqual(seen["samples_off"], seen["samples"] if said else 0)
                self.assertEqual([note.split(" (")[0].replace("base%d" % short, "base") for note in self.notes if "NOT ON THE CARD" in note], said)
        self.assertIsNone(self.run_arm(self.spec(name="unsaid"))["engine_memory"])  # the driver of the test says nothing of the fake engine
        samples = [(10.0, held(0)), (20.0, held(100)), (30.0, held(900)), (40.0, held(900))]
        figures = arms._memory_figures(samples, [(1, 5.0, 25.0), (2, 28.0, 35.0)])
        self.assertEqual((figures["short"], figures["request"], figures["samples"], figures["samples_off"]), (900 * MIB, 2, 4, 3))
        paused = {**held(1000), "evicted": 1000 * MIB}  # what the driver took away for a moment does not hide the buffer that stays in the PC's memory
        self.assertEqual(arms._memory_figures([*samples, (50.0, paused)], [])["short"], 900 * MIB)
        self.assertEqual(arms._memory_figures([(10.0, held(0)), (50.0, paused)], [])["short"], 1000 * MIB)
        self.assertIsNone(arms.off_card(None))
        self.assertIn("with ? MiB of the card free (3 of 4 samples)", arms.off_card({**figures, "free": None}))

    def test_with_no_rise_the_peak_is_what_the_card_held_and_the_request_may_be_any_or_none(self):
        result = self.run_arm()
        self.assertEqual(result["vram_peak"], 700_000_000)
        self.assertIn(result["vram_peak_request"], (None, 1, 2, 3))

    def test_an_arm_that_never_got_ready_has_no_peak(self):
        result = self.run_arm(rules=self.rules(ready_timeout_s=1), config=self.config(self.fake_llama("--fake-load-s", str(fast.LIVES_S))))
        self.assertEqual((result["failed"], result["ready_s"]), ("not ready after 1 s", None))
        self.assertEqual((result["vram_peak"], result["vram_peak_request"]), (None, None))


class DrafterActiveTest(ArmsBase):
    """`drafter_active` of arm.json: whether the engine drafted. llama.cpp: from the timed requests' draft counts; Strata: from its own log."""

    def timed(self, draft_generated=None) -> dict:
        engine = {"requests": 1} if draft_generated is None else {"requests": 1, "draft_generated": draft_generated, "draft_accepted": 0}
        return {"workload": "w2", "timed": True, "engine": engine}

    def test_llama_drafted_when_a_timed_request_has_draft_counts(self):
        requests = [{"workload": "w2", "timed": False, "engine": {"requests": 1}}, self.timed(0), self.timed(12)]
        for argv in ([], ["x", "--spec-type", "draft-mtp"]):
            self.assertIs(arms._drafter_active("llama-vulkan", argv, requests, ""), True)

    def test_llama_did_not_draft_when_it_was_asked_to_and_generated_nothing(self):
        for flag in (["--spec-type", "draft-mtp"], ["--spec-type=draft-dflash2"], ["-md", "/m/d.gguf"], ["--model-draft", "/m/d.gguf"]):
            with self.subTest(flag):
                self.assertIs(arms._drafter_active("llama-hip", ["x"] + flag, [self.timed(0), self.timed()], ""), False)
        warm_up_only = [{"workload": "w2", "timed": False, "engine": {"requests": 1, "draft_generated": 9}}, self.timed(0)]
        self.assertIs(arms._drafter_active("llama-vulkan", ["--spec-type", "draft-mtp"], warm_up_only, ""), False)  # only a timed request counts

    def test_llama_is_unknown_when_no_drafter_was_asked_for_or_nothing_was_timed(self):
        self.assertIsNone(arms._drafter_active("llama-vulkan", ["x", "-c", "8"], [self.timed(0), self.timed()], ""))
        self.assertIsNone(arms._drafter_active("llama-vulkan", ["--spec-type", "draft-mtp"], [], ""))  # it never answered: not "off"

    def test_strata_is_what_its_log_says(self):
        for line, expected in (("strata serve: DFlash2 drafter on (/p, graphs captured in 38 ms)", True),
                               ("DFlash 2: the unembed format 106 is not supported by the HIP drafter: no drafter", False),
                               ("strata serve: nothing about drafts", None)):
            for engine in ("strata", "strata-q4", "strata-inkling"):
                with self.subTest(engine=engine, line=line):
                    self.assertIs(arms._drafter_active(engine, ["x"], [self.timed(12)], line + "\n"), expected)

    def test_a_strata_drafter_that_loaded_and_drafted_for_no_request_did_not_draft(self):
        """The log says that the drafter is on the card, and the counts of the requests that it wrote nothing: what a start without drafts costs is the same."""
        on = "strata serve: DFlash2 drafter on (/p, graphs captured in 38 ms)\n"
        self.assertIs(arms._drafter_active("strata-q4", ["x"], [self.timed(0), self.timed(0)], on), False)
        self.assertIs(arms._drafter_active("strata-q4", ["x"], [self.timed(0), self.timed(12)], on), True)
        self.assertIs(arms._drafter_active("strata-q4", ["x"], [self.timed(0), self.timed()], on), True)  # a request without counts says nothing: the log's word stays
        self.assertIs(arms._drafter_active("strata-q4", ["x"], [], on), True)
        self.assertIsNone(arms._drafter_active("strata-q4", ["x"], [self.timed(0)], "strata serve: nothing about drafts\n"))  # no drafter was seen to load

    def test_an_arm_of_llama_cpp_that_drafted_says_so(self):
        result = self.run_arm(self.spec(), self.rules(runs=2, warmup=1), self.timing_config())  # the timing engine prints draft counts of 10
        self.assertIs(result["drafter_active"], True)

    def test_an_arm_cannot_ask_for_a_drafter_with_a_flag_and_the_one_that_asked_and_got_no_drafts_says_off_in_the_unit_above(self):
        """`--spec-type` is the start option `spec`: an arm that wrote it in `extra_argv` would replace the matrix's plan, so it is refused (`OPTION_FLAGS`). The arm whose launch asks
        for a drafter and whose engine drafts nothing is `test_llama_did_not_draft_when_it_was_asked_to_and_generated_nothing`'s."""
        with self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': --spec-type is refused: it is the start option spec: .*put spec in `options`$"):
            self.run_arm(self.spec(extra_argv=["--spec-type", "draft-mtp"]), self.rules(runs=2, warmup=1), self.config(self.fake_llama("--fake-chunks", "6")))

    def test_an_arm_that_asked_for_nothing_and_got_nothing_is_unknown(self):
        self.assertIsNone(self.run_arm()["drafter_active"])


class VariantArmTest(ArmsBase):
    """An arm that runs a variant (`ArmSpec.variant`): the engine of a tree built by `overgear.variants`, in place of the pinned one. The
    variants are directories under a temporary lab root that hold a VARIANT.json whose identity is the real `variants.identity`; the
    server of a llama.cpp variant is the timing engine behind a wrapper that writes a marker."""

    def setUp(self):
        super().setUp()
        self.lab = os.path.join(self.work, "lab")
        patcher = mock.patch.object(paths, "lab_root", return_value=self.lab)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_variant(self, variant_id="v1", family="llama", flavour="vulkan", binaries=None, tree=None) -> dict:
        """A variant on disk, as `variants.build` leaves it. Its llama-server is the timing engine behind a wrapper that prints MARKER; the
        binaries of a Strata variant are files of a few bytes (the arm is not started for them)."""
        directory = variants.variant_dir(variant_id)
        build = os.path.join(directory, "build")
        os.makedirs(directory, exist_ok=True)
        if binaries is None:
            if trees.is_llama(family):
                server = os.path.join(build, "bin", "llama-server")
                os.makedirs(os.path.dirname(server))
                with open(server, "w", encoding="utf-8") as stream:
                    stream.write("#!/bin/sh\necho 'VARIANT-MARKER %s'\nexec '%s' '%s' \"$@\"\n" % (variant_id, sys.executable, TIMING_ENGINE))
                os.chmod(server, 0o755)
                with open(os.path.join(build, "bin", "libggml-vulkan.so"), "w", encoding="utf-8") as stream:
                    stream.write("backend library of %s\n" % variant_id)
                binaries = {"server_bin": server, "test_backend_ops": None}
            else:
                binaries = {"exe": os.path.join(build, "strata")}
                os.makedirs(build)
                with open(binaries["exe"], "w", encoding="utf-8") as stream:
                    stream.write("engine of %s\n" % variant_id)
        if family in enginetable.with_server(enginetable.STRATA) and "server" not in binaries:  # the Python server of the tree is part of what an arm runs: the record names it and its identity covers it
            binaries = {**binaries, "server": os.path.join((tree or {}).get("dest") or os.path.join(self.work, "tree-" + variant_id), variants.STRATA_SERVER)}
            os.makedirs(os.path.dirname(binaries["server"]), exist_ok=True)
            with open(binaries["server"], "w", encoding="utf-8") as stream:
                stream.write("SERVER = %r\n" % variant_id)
        record = {"id": variant_id, "family": family, "flavour": flavour, "tree": tree or {"dest": os.path.join(self.work, "tree-" + variant_id)},
                  "diff_sha256": "d" * 64, "build_argv": [], "built": "2026-12-09T10:00:00+01:00", "binaries": binaries,
                  "sha256": variants.identity(family, binaries)}
        with open(os.path.join(directory, "VARIANT.json"), "w", encoding="utf-8") as stream:
            json.dump(record, stream)
        return record

    def test_an_arm_runs_its_variant_server(self):
        record = self.make_variant()
        config = self.config(self.timing_llama())
        pinned = copy.deepcopy(config)
        result = self.run_arm(self.spec(variant="v1"), config=config)
        self.assertIsNone(result["failed"])
        self.assertEqual(result["variant"], "v1")
        self.assertEqual(result["argv"][0], record["binaries"]["server_bin"])  # the variant's server was started, not the pinned one
        with open(os.path.join(self.out, "a1", "engine.log"), encoding="utf-8") as stream:
            self.assertIn("VARIANT-MARKER v1", stream.read())
        self.assertEqual(result["binary_sha256"], record["sha256"])  # the identity of the build the arm started
        with open(os.path.join(self.out, "a1", "arm.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream)["variant"], "v1")
        self.assertEqual(config, pinned)  # the launcher's configuration was not changed: the variant is the arm's alone
        self.assertEngineGone(result)

    def test_a_variant_that_lost_a_part_is_named_and_not_the_launchers_engine(self):
        """`mend` repairs the launcher's own builds: a sentence that names its models would send the user to an engine that works."""
        self.make_variant()
        self.break_engine()
        with self.assertRaisesRegex(arms.EngineBroken, r"^Il motore della variante v1 non parte dopo l'aggiornamento: manca la libreria libvulkan\.so\.1\.$"):
            self.run_arm(self.spec(variant="v1"), config=self.config(self.timing_llama()))

    def test_an_arm_without_a_variant_runs_the_pinned_server_and_says_null(self):
        self.make_variant()
        result = self.run_arm(self.spec(), config=self.config(self.timing_llama()))
        self.assertIsNone(result["failed"])
        self.assertIsNone(result["variant"])
        with open(os.path.join(self.out, "a1", "engine.log"), encoding="utf-8") as stream:
            self.assertNotIn("VARIANT-MARKER", stream.read())
        self.assertEqual(result["argv"][0], os.path.join(self.work, "llama-vulkan"))

    def test_a_variant_of_another_flavour_is_refused(self):
        self.make_variant()
        self.make_variant("hip1", flavour="hip")
        self.make_variant("st1", family="strata", flavour=None)
        self.make_variant("q41", family="strata-q4", flavour=None)
        self.make_variant("nx1", family="llama-next")
        self.make_variant("nxh", family="llama-next", flavour="hip")
        config = self.config(self.timing_llama())
        for variant_id, engine, text in (("hip1", "llama-vulkan", "variant hip1 is a llama/hip build, not one for llama-vulkan"),
                                         ("v1", "llama-hip", "variant v1 is a llama/vulkan build, not one for llama-hip"),
                                         ("st1", "llama-vulkan", "variant st1 is a strata build, not one for llama-vulkan"),
                                         ("q41", "llama-vulkan", "variant q41 is a strata-q4 build, not one for llama-vulkan"),
                                         ("v1", "strata", "variant v1 is a llama/vulkan build, not one for strata"),
                                         ("v1", "strata-q4", "variant v1 is a llama/vulkan build, not one for strata-q4"),
                                         ("st1", "strata-q4", "variant st1 is a strata build, not one for strata-q4"),
                                         ("q41", "strata", "variant q41 is a strata-q4 build, not one for strata"),
                                         ("q41", "strata-inkling", "variant q41 is a strata-q4 build, not one for strata-inkling"),
                                         ("nx1", "llama-vulkan", "variant nx1 is a llama-next/vulkan build, not one for llama-vulkan"),
                                         ("v1", "llama-next-vulkan", "variant v1 is a llama/vulkan build, not one for llama-next-vulkan"),
                                         ("nx1", "llama-next-hip", "variant nx1 is a llama-next/vulkan build, not one for llama-next-hip"),
                                         ("nxh", "llama-next-vulkan", "variant nxh is a llama-next/hip build, not one for llama-next-vulkan"),
                                         ("nx1", "strata", "variant nx1 is a llama-next/vulkan build, not one for strata")):
            with self.subTest(variant=variant_id, engine=engine):
                spec = self.spec(engine=engine, variant=variant_id)
                with self.assertRaisesRegex(arms.ArmError, "^arm 'a1': " + re.escape(text) + "$"):
                    arms.arm_app(config, spec)
                with self.assertRaisesRegex(arms.ArmError, "^arm 'a1': " + re.escape(text) + "$"):
                    arms.run_arm(spec, self.out, self.rules(), config, root=self.root, note=self.notes.append)
                self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))  # refused before anything started: no result

    def test_a_llama_next_variant_replaces_the_server_of_its_own_engine_in_the_llama_section(self):
        config = self.config(self.timing_llama())
        pinned = copy.deepcopy(config)
        next_vulkan, next_hip = self.make_variant("nx1", family="llama-next"), self.make_variant("nxh", family="llama-next", flavour="hip")
        for engine, variant_id, record in (("llama-next-vulkan", "nx1", next_vulkan), ("llama-next-hip", "nxh", next_hip)):
            with self.subTest(engine=engine):
                patched = arms._apply_variant(config, self.spec(engine=engine, variant=variant_id))
                self.assertEqual(patched["llama"][engine]["server_bin"], record["binaries"]["server_bin"])
                self.assertEqual({name: entry["server_bin"] for name, entry in patched["llama"].items() if name != engine},
                                 {name: entry["server_bin"] for name, entry in pinned["llama"].items() if name != engine})  # the other engines are as configured
        self.assertEqual(config, pinned)

    def test_a_variant_replaces_the_executable_of_its_engine_and_the_tree_of_a_strata_one(self):
        config = self.config(self.timing_llama())
        llama = self.make_variant()
        q4 = self.make_variant("q41", family="strata-q4", flavour=None)
        engines_made = {key: os.path.join(self.work, key) for key in ("exe", "inkling_exe")}
        for path in engines_made.values():
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("a strata engine: %s\n" % os.path.basename(path))
        both = self.make_variant("st1", family="strata", flavour=None, binaries=engines_made)

        adapter = arms.arm_app(config, self.spec(engine="llama-vulkan", variant="v1")).adapters["llama-vulkan"]
        self.assertEqual(adapter.server_bin, llama["binaries"]["server_bin"])
        for engine, variant_id, record, key in (("strata", "st1", both, "exe"), ("strata-inkling", "st1", both, "inkling_exe"),
                                                ("strata-q4", "q41", q4, "exe")):
            with self.subTest(engine=engine):
                adapter = arms.arm_app(config, self.spec(engine=engine, variant=variant_id)).adapters[engine]
                self.assertEqual(adapter.exe, record["binaries"][key])
                self.assertEqual(adapter.root, record["tree"]["dest"])  # the server and the tokenizer tools come from the variant's tree
        # what the arm does not name stays as configured: no variant, the other engines
        app = arms.arm_app(config, self.spec(engine="strata", variant="st1"))
        self.assertEqual((app.adapters["strata-inkling"].exe, app.adapters["strata-q4"].exe), (os.path.join(self.work, "not-built"),) * 2)
        self.assertEqual(arms.arm_app(config, self.spec(engine="strata")).adapters["strata"].exe, os.path.join(self.work, "not-built"))

    def test_a_strata_variant_without_the_inkling_engine_is_refused_for_strata_inkling(self):
        self.make_variant("st1", family="strata", flavour=None)  # `exe` alone
        with self.assertRaisesRegex(arms.ArmError, "^arm 'a1': variant st1 has no strata-inkling binary$"):
            arms.arm_app(self.config(self.timing_llama()), self.spec(engine="strata-inkling", variant="st1"))

    def test_a_changed_variant_is_refused_at_the_start(self):
        record = self.make_variant()
        library = os.path.join(os.path.dirname(record["binaries"]["server_bin"]), "libggml-vulkan.so")
        with open(library, "a", encoding="utf-8") as stream:  # the library, not the server: the case a hash of the server alone cannot see
            stream.write("changed after the build\n")
        with self.assertRaisesRegex(arms.ArmError, "^arm 'a1': variant v1 changed since it was built$"):
            self.run_arm(self.spec(variant="v1"), config=self.config(self.timing_llama()))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))  # nothing was started

    def code_job(self, code_id: str, state: str) -> None:
        """The job file of a code job, as much of it as `code.load` reads: the arm looks at its state only."""
        directory = os.path.join(self.lab, "code", code_id)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "JOB.json"), "w", encoding="utf-8") as stream:
            json.dump({"id": code_id, "state": state}, stream)

    def test_the_variant_of_a_code_job_is_measured_only_when_the_job_passed(self):
        """A code job leaves its variant after an attempt that built, whatever its checks said: a change whose checks failed is not measured."""
        self.make_variant("c3")
        for state in ("new", "ready", "attempting", "built", "failed", "refused", "escaped"):
            with self.subTest(state=state):
                self.code_job("c3", state)
                with self.assertRaisesRegex(arms.ArmError, "^arm 'a1': variant c3 is the build of code job c3, which is %s, not passed: only the variant "
                                                           "of a job that passed is measured$" % state):
                    self.run_arm(self.spec(variant="c3"), config=self.config(self.timing_llama()))
                self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))  # nothing was started
        self.code_job("c3", "passed")
        result = self.run_arm(self.spec(variant="c3"), config=self.config(self.timing_llama()))
        self.assertEqual((result["failed"], result["variant"]), (None, "c3"))

    def test_a_variant_named_like_a_code_job_whose_job_is_not_there_is_refused(self):
        self.make_variant("c9")
        with self.assertRaisesRegex(arms.ArmError, "^arm 'a1': variant c9 is named like the build of a code job, and there is no such job"):
            self.run_arm(self.spec(variant="c9"), config=self.config(self.timing_llama()))

    def test_the_other_variants_are_not_looked_up_as_code_jobs(self):
        for n, variant_id in enumerate(("v1", "fx-answer", "fake-x-0123456789ab", "c1x", "abc1")):
            with self.subTest(variant=variant_id):
                self.make_variant(variant_id)
                result = self.run_arm(self.spec(name="a%d" % (n + 1), variant=variant_id), config=self.config(self.timing_llama()))
                self.assertIsNone(result["failed"])

    def test_an_unknown_variant_is_refused_at_the_start(self):
        with self.assertRaisesRegex(arms.ArmError, "^arm 'a1': no variant ghost "):
            self.run_arm(self.spec(variant="ghost"), config=self.config(self.timing_llama()))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))

    def test_the_variant_of_a_spec_is_a_variant_id_or_none(self):
        arms.check_spec(self.spec(variant=None))
        arms.check_spec(self.spec(variant="c12"))
        arms.check_spec(self.spec(variant="fusion-2.1"))
        for bad in ("V1", "a_b", "-v", "", "a/b", 3, ["v1"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(arms.ArmError, "^arm 'a1': variant "):
                arms.check_spec(self.spec(variant=bad))

    def test_binary_sha256_covers_the_libraries(self):
        """llama-server loads libggml*.so and libllama*.so through its RUNPATH: a pinned arm's hash must change when one of them does."""
        config = self.config(self.timing_llama())
        first = self.run_arm(self.spec(name="a1"), config=config)
        self.assertEqual(first["binary_sha256"], variants.identity("llama", {"server_bin": self.timing_llama()}))
        with open(os.path.join(self.work, "libggml-vulkan.so"), "w", encoding="utf-8") as stream:
            stream.write("a library of the build\n")
        second = self.run_arm(self.spec(name="a2"), config=config)
        with open(os.path.join(self.work, "libggml-vulkan.so"), "w", encoding="utf-8") as stream:
            stream.write("the library, rebuilt\n")
        third = self.run_arm(self.spec(name="a3"), config=config)
        self.assertEqual(len({first["binary_sha256"], second["binary_sha256"], third["binary_sha256"]}), 3)
        self.assertEqual(len(third["binary_sha256"]), 64)

    def test_binary_sha256_of_a_strata_engine_is_the_hash_of_its_executable(self):
        path = os.path.join(self.work, "strata-exe")
        with open(path, "wb") as stream:
            stream.write(b"engine")
        self.assertEqual(arms._binary_sha256(types.SimpleNamespace(exe=path)), hashlib.sha256(b"engine").hexdigest())
        self.assertIsNone(arms._binary_sha256(types.SimpleNamespace(exe=os.path.join(self.work, "missing"))))
        self.assertIsNone(arms._binary_sha256(types.SimpleNamespace(server_bin=os.path.join(self.work, "missing", "llama-server"))))


class ModelOnTheCardTest(ArmsBase):
    """After the engine is ready, the VRAM of the campaign's card (0x744c) must have risen by 1 GiB since before the start, whatever the
    spellings of the flags and variables: an engine that put the model on another device leaves it where it was."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(arms, "MODEL_ON_CARD_MIN_BYTES", 1 << 30)  # the tests' fake engines hold no VRAM (tests/overgear/fast.py sets 0)
        patch.start()
        self.addCleanup(patch.stop)

    def loaded(self, rise: int):
        """An `on_start` that makes the card hold `rise` more bytes of VRAM when the engine starts, as a model that loads does."""
        return lambda pgid, ticks: self.write_vram(700_000_000 + rise)

    def test_a_model_that_loaded_on_the_card_passes(self):
        result = self.run_arm(on_start=self.loaded(21_000_000_000))
        self.assertIsNone(result["failed"])
        self.assertEqual((result["vram_before"], result["vram_ready"]), (700_000_000, 21_700_000_000))
        self.assertEqual(result["requests"][0]["workload"], "w2")
        self.assertEngineGone(result)

    def test_a_rise_of_one_gib_passes_and_one_byte_less_fails(self):
        self.assertIsNone(self.run_arm(self.spec(name="exact"), on_start=self.loaded(1 << 30))["failed"])
        self.write_vram(700_000_000)  # the engine of the first arm gave its VRAM back
        result = self.run_arm(self.spec(name="short"), on_start=self.loaded((1 << 30) - 1))
        self.assertRegex(result["failed"], r"^the model did not load on the campaign's card \(0x744c\): ")

    def test_an_engine_that_is_ready_and_left_the_card_as_it_was_fails_before_it_is_asked_anything(self):
        result = self.run_arm()  # the fake engine holds no VRAM: the model is somewhere else
        self.assertEqual(result["failed"], "the model did not load on the campaign's card (0x744c): its VRAM in use went from 0.70 GB to 0.70 GB, "
                                           "the model needs at least 1.07 GB (1 GiB) there")
        self.assertEqual((result["vram_before"], result["vram_ready"], result["requests"], result["summary"]), (700_000_000, 700_000_000, [], {}))
        self.assertIsNotNone(result["ready_s"])  # it did get ready
        self.assertEngineGone(result)
        self.assertEqual(self.notes[-1], "arm a1: FAILED: " + result["failed"])

    def test_a_card_that_cannot_be_read_once_the_engine_is_ready_fails_the_arm_too(self):
        def lost(pgid, ticks):
            os.remove(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_used"))

        result = self.run_arm(on_start=lost)
        self.assertRegex(result["failed"], r"^cannot confirm that the model loaded on the campaign's card \(0x744c\): cannot read the memory use")
        self.assertEqual(result["requests"], [])
        self.assertEngineGone(result)

    def test_the_probe_is_not_sent_either(self):
        result = self.run_arm(self.spec(workloads=["x3", "w2"]))
        self.assertRegex(result["failed"], "did not load on the campaign's card")
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "probe.json")))
        self.assertIsNone(result["probe"])


class WriteRefusedTest(ArmsBase):
    """`arms.write_refused`: the `arm.json` of an arm that was refused when its launch was planned inside a hold."""

    def test_the_record_has_the_keys_of_an_arm_that_ran_and_the_reason(self):
        ran = self.run_arm(self.spec(name="ran"))
        record = arms.write_refused(self.spec(name="refused", config_patch={"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}), self.out,
                                    "llama-vulkan cannot run m: 2.0 GiB of weights do not fit", self.notes.append)
        self.assertEqual(set(record), set(ran))
        self.assertEqual(record["failed"], "refused before the engine started: llama-vulkan cannot run m: 2.0 GiB of weights do not fit")
        self.assertEqual((record["name"], record["engine"], record["model_id"], record["options"], record["config_patch"]),
                         ("refused", "llama-vulkan", self.model_id, {"max_context": CONTEXT}, {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}))
        self.assertEqual((record["argv"], record["requests"], record["summary"], record["pgid"], record["started"], record["invariants_checked"]),
                         ([], [], {}, None, None, False))
        with open(os.path.join(self.out, "refused", "arm.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), record)
        self.assertEqual(self.notes[-1], "arm refused: FAILED: " + record["failed"])
        self.assertEqual((record["vram_before"], record["card_holders"]), (None, None))

    def test_what_the_card_held_is_kept_with_the_root_of_an_arm_refused_now(self):
        held = [{"name": "cosmic-comp", "vram_mib": 512}]
        with mock.patch.object(gate, "card_holders", return_value=held):
            record = arms.write_refused(self.spec(name="refused"), self.out, "no", self.notes.append, root=self.root)
        self.assertEqual((record["vram_before"], record["card_holders"]), (gate.card(self.root)["vram_used"], held))
        record = arms.write_refused(self.spec(name="unread"), self.out, "no", self.notes.append, root=os.path.join(self.root, "nowhere"))
        self.assertEqual((record["vram_before"], record["card_holders"]), (None, None))

    def test_a_result_is_never_written_over(self):
        self.run_arm(self.spec(name="ran"))
        with self.assertRaisesRegex(arms.ArmError, "already has a result"):
            arms.write_refused(self.spec(name="ran"), self.out, "no", self.notes.append)
        with open(os.path.join(self.out, "ran", "arm.json"), encoding="utf-8") as stream:
            self.assertIsNone(json.load(stream)["failed"])


class SetupRefusalTest(ArmsBase):
    """What cannot run is refused before anything starts, with the reason, and leaves no result behind."""

    def refused(self, pattern: str, **overrides):
        with self.assertRaisesRegex(arms.ArmError, pattern):
            self.run_arm(self.spec(**overrides))
        self.assertFalse(os.path.exists(os.path.join(self.out, overrides.get("name", "a1"), "arm.json")))

    def test_unknown_model(self):
        self.refused("no usable registered model", model_id="nope")

    def test_unknown_engine(self):
        self.refused("unknown engine", engine="strata-nope")

    def test_engine_with_no_log_parser(self):
        self.refused("no log parser", engine="comfyui")

    def test_engine_that_is_not_built(self):
        self.refused("llama-hip cannot run", engine="llama-hip")

    def test_option_the_engine_does_not_know(self):
        self.refused("options: unknown llama-vulkan option 'nope'", options={"max_context": CONTEXT, "nope": 1})

    def test_unknown_workload(self):
        self.refused("workloads: unknown workload 'w9'", workloads=["w9"])

    def test_arm_name_is_one_directory_name(self):
        for name in ("", "..", "a/b", ".hidden"):
            with self.assertRaisesRegex(arms.ArmError, "arm name"):
                self.run_arm(self.spec(name=name))

    def test_draft_route_names_a_known_drafter(self):
        self.refused("draft_route", draft_route={"w2": "magic"})

    def test_env_values_are_strings_or_none(self):
        self.refused("env", env={"X": 1})

    def test_invariants_are_checked_before_the_launch(self):
        with self.assertRaisesRegex(arms.InvariantError, "context"):
            self.run_arm(invariants=self.recorded_invariants(context=131072))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))  # no engine was started
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))

    def test_an_option_that_changes_the_context_is_caught(self):
        with self.assertRaisesRegex(arms.InvariantError, "context"):
            self.run_arm(self.spec(options={"max_context": 4096}), invariants=self.recorded_invariants())

    def test_an_extra_argument_that_changes_the_context_or_the_model_is_refused_before_the_invariants(self):
        for words in (["-c", "4096"], ["--ctx-size=4096"], ["-m", self.model], ["--model", self.model]):
            with self.subTest(words=words), self.assertRaisesRegex(arms.ArmError, "is refused"):
                self.run_arm(self.spec(extra_argv=words), invariants=self.recorded_invariants())

    def test_matching_invariants_pass(self):
        self.assertIsNone(self.run_arm(invariants=self.recorded_invariants())["failed"])

    def test_an_arm_refuses_a_model_file_that_changed_since_intake(self):
        invariants = self.recorded_invariants()
        os.utime(self.model, ns=(1, 1))
        with self.assertRaisesRegex(arms.InvariantError, "^files: .* changed since intake"):
            self.run_arm(invariants=invariants)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))  # no engine was started
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))

    def test_an_arm_refuses_a_campaign_without_recorded_files(self):
        with self.assertRaisesRegex(arms.InvariantError, "^files: the model files are not recorded"):
            self.run_arm(invariants={**self.recorded_invariants(), "files": None})
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))


class PatchConfigTest(unittest.TestCase):
    def test_patch_config_merges_extends_replaces_and_removes(self):
        base = {"llama": {"llama-vulkan": {"kv_type": "q4_0", "extra_args": ["-x"], "env": {"A": "1", "B": "2"}}}}
        patch = {"llama": {"llama-vulkan": {"kv_type": "f16", "extra_args": ["-y"], "env": {"B": None, "C": "3"}}}}
        self.assertEqual(arms.patch_config(base, patch),
                         {"llama": {"llama-vulkan": {"kv_type": "f16", "extra_args": ["-x", "-y"], "env": {"A": "1", "C": "3"}}}})
        self.assertEqual(base["llama"]["llama-vulkan"]["kv_type"], "q4_0")

    def test_the_input_and_the_patch_are_not_changed_and_share_nothing_with_the_result(self):
        base = {"strata_q4": {"extra_args": ["-x"], "env": {}}, "gpu": 0}
        patch = {"strata_q4": {"extra_args": ["-y"], "new": {"deep": [1]}}}
        result = arms.patch_config(base, patch)
        result["strata_q4"]["extra_args"].append("-z")
        result["strata_q4"]["new"]["deep"].append(2)
        self.assertEqual(base, {"strata_q4": {"extra_args": ["-x"], "env": {}}, "gpu": 0})
        self.assertEqual(patch, {"strata_q4": {"extra_args": ["-y"], "new": {"deep": [1]}}})

    def test_a_missing_list_counts_as_empty_and_a_missing_section_is_made(self):
        self.assertEqual(arms.patch_config({}, {"strata_q4": {"extra_args": ["--a"], "env": {"K": "1"}}}),
                         {"strata_q4": {"extra_args": ["--a"], "env": {"K": "1"}}})
        self.assertEqual(arms.patch_config({"x": {"extra_args": None}}, {"x": {"extra_args": ["-a"]}}), {"x": {"extra_args": ["-a"]}})

    def test_a_removal_of_what_is_not_there_changes_nothing(self):
        self.assertEqual(arms.patch_config({"a": 1}, {"b": None, "c": {"d": None}}), {"a": 1, "c": {}})

    def test_an_empty_patch_is_a_copy(self):
        base = {"a": {"b": [1]}}
        self.assertEqual(arms.patch_config(base, {}), base)

    def test_a_patch_of_another_kind_than_the_configured_value_is_refused_with_its_path(self):
        with self.assertRaisesRegex(arms.ArmError, r"config_patch: llama\.kv_type is a str, the patch gives a list"):
            arms.patch_config({"llama": {"kv_type": "f16"}}, {"llama": {"kv_type": ["q8_0"]}})
        with self.assertRaisesRegex(arms.ArmError, r"config_patch: gpu is a int, the patch gives a dict"):
            arms.patch_config({"gpu": 0}, {"gpu": {"a": 1}})

    def test_an_arm_and_an_adopted_start_have_one_rule(self):
        """The arm that is measured and the start that it becomes are made by the launcher's functions: what is laid, what the configuration holds already, and which keys may be changed."""
        config, patch = {"strata_q4": {"extra_args": ["--a", "1"], "spec": 4}}, {"strata_q4": {"extra_args": ["--a", "1"], "spec": 6}}
        self.assertEqual(arms.unheld_patch(config, patch), {"strata_q4": {"spec": 6}})
        self.assertEqual([arms.unheld_patch(config, held) for held in (None, {"strata_q4": {"spec": 4}})], [None, None])
        for engine in (*trees.LLAMA_ENGINES, "strata", "strata-q4", "strata-inkling", "strata-nemochonk"):
            self.assertEqual(arms.config_path(engine), config_module.section_of(engine))
            self.assertIn(arms.config_path(engine)[0], config_module.PATCHABLE)


class ConfigPatchTest(ArmsBase):
    """`ArmSpec.config_patch`: the launcher's config for this arm only, seen by the adapter and by the matrix."""

    def kv_patch(self, kv_type: str) -> dict:
        return {"llama": {"llama-vulkan": {"kv_type": kv_type}}}

    def test_a_kv_type_patch_reaches_the_argv_once(self):
        result = self.run_arm(self.spec(config_patch=self.kv_patch("q8_0")))
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["argv"].count("-ctk"), 1)
        self.assertEqual(result["argv"][result["argv"].index("-ctk") + 1], "q8_0")
        self.assertEqual(result["config_patch"], self.kv_patch("q8_0"))

    def test_an_arm_without_a_patch_records_none_and_the_launchers_own_kv_type(self):
        config = self.config(self.fake_llama("--fake-chunks", "6"))
        config["llama"]["llama-vulkan"]["kv_type"] = "q4_0"
        result = self.run_arm(config=config)
        self.assertIsNone(result["config_patch"])
        self.assertEqual(result["argv"][result["argv"].index("-ctk") + 1], "q4_0")

    def test_the_patch_is_for_this_arm_only_and_the_launcher_config_is_not_changed(self):
        config = self.config(self.fake_llama("--fake-chunks", "6"))
        before = copy.deepcopy(config)
        self.run_arm(self.spec(name="a1", config_patch=self.kv_patch("q8_0")), config=config)
        result = self.run_arm(self.spec(name="a2"), config=config)
        self.assertNotIn("-ctk", result["argv"])  # the config's own kv_type is f16: no K/V flags
        self.assertEqual(config, before)

    def test_the_matrix_and_the_adapter_see_the_same_patched_config(self):
        plan = arms._plan_launch(self.spec(config_patch=self.kv_patch("q8_0")), os.path.join(self.out, "a1"),
                                 self.config(self.fake_llama()), self.root, None)
        self.assertEqual(plan.adapter.kv_bytes_for(plan.entry["descriptor"]), KV_TYPES["q8_0"])  # `App.decide` asks the adapters of the same app
        self.assertEqual(plan.argv[plan.argv.index("-ctk") + 1], "q8_0")

    def test_plan_launch_is_the_public_wrapper_of_the_launch_and_starts_nothing(self):
        config = self.config(self.fake_llama())
        config["llama"]["llama-vulkan"]["env"] = {"KEPT": "yes"}
        spec = self.spec(config_patch=self.kv_patch("q8_0"), extra_argv=["-b", "1024"], env={"OVERGEAR_X": "7"})
        planned = arms.plan_launch(spec, os.path.join(self.out, "a1"), config, self.root, None)
        private = arms._plan_launch(spec, os.path.join(self.out, "a1"), config, self.root, None)
        self.assertEqual(set(planned), {"argv", "env", "env_set", "files", "entry"})
        self.assertEqual(planned["files"], {})  # llama.cpp writes no file: a Strata engine writes its run config
        self.assertEqual(planned["argv"][:2], private.argv[:2])
        self.assertEqual(planned["argv"][-2:], ["-b", "1024"])
        self.assertEqual(planned["argv"][planned["argv"].index("-ctk") + 1], "q8_0")  # the arm's config_patch is in the planned argv
        self.assertEqual((planned["env_set"]["KEPT"], planned["env_set"]["OVERGEAR_X"]), ("yes", "7"))
        self.assertEqual(planned["env"]["OVERGEAR_X"], "7")
        self.assertEqual(planned["entry"]["id"], self.model_id)
        self.assertEqual(os.path.realpath(planned["entry"]["path"]), os.path.realpath(self.model))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1")))  # nothing was started, nothing was written

    def test_plan_launch_judges_the_memory_left_unless_it_is_told_not_to(self):
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (100 << 20))  # a card of 100 MiB and 1 GiB of RAM: no room for the weights
        self.write_meminfo(avail_kb=1024 * 1024)
        config = self.config(self.fake_llama())
        with self.assertRaisesRegex(arms.ArmError, "of weights do not fit"):
            arms.plan_launch(self.spec(), os.path.join(self.out, "a1"), config, self.root, None)
        planned = arms.plan_launch(self.spec(), os.path.join(self.out, "a1"), config, self.root, None, memory=False)
        self.assertIn("--model", planned["argv"])

    def test_plan_launch_refuses_what_the_arm_would_be_refused_for(self):
        with self.assertRaisesRegex(arms.ArmError, "no usable registered model"):
            arms.plan_launch(self.spec(model_id="nope"), os.path.join(self.out, "a1"), self.config(self.fake_llama()), self.root, None)
        with self.assertRaisesRegex(arms.InvariantError, "context"):
            arms.plan_launch(self.spec(), os.path.join(self.out, "a1"), self.config(self.fake_llama()), self.root,
                             self.recorded_invariants(context=CONTEXT * 2))

    def test_the_types_of_weights_of_an_arm_are_those_of_its_files_and_of_its_kv_cache(self):
        """What `reach.never_runs` compares a shader's name with: a type that is missing here would leave a commit out that helps the model."""
        def with_types(name: str, *types_: str) -> str:
            return fixtures.write_gguf(os.path.join(self.work, name), {"general.architecture": "llama"}, [("blk.%d.weight" % at, (256, 4), type_name) for at, type_name in enumerate(types_)])

        config = self.config(self.fake_llama())
        own = {tensor.type_name.lower() for tensor in gguf.open_model(self.model).tensors.values()}
        self.assertEqual(arms.weight_types(self.spec(), config, self.root), own)
        self.assertNotIn("q4_0", own)
        self.assertEqual(arms.weight_types(self.spec(config_patch=self.kv_patch("q4_0")), config, self.root), own | {"q4_0"})
        drafter, projector = with_types("drafter.gguf", "IQ3_S", "BF16"), with_types("mmproj.gguf", "F16")
        planned = {"argv": ["/x/llama-server", "--model", with_types("m2.gguf", "Q4_K", "F32"), "-ctk", "q4_0", "-md", drafter, "--mmproj=" + projector, "--device", "Vulkan0"],
                   "env_set": {"LLAMA_ARG_CONTROL": with_types("control.gguf", "Q8_0"), "GONE": None}}
        with mock.patch.object(arms, "plan_launch", return_value=planned):
            self.assertEqual(arms.weight_types(self.spec(), config, self.root), {"q4_k", "f32", "q4_0", "iq3_s", "bf16", "f16", "q8_0"})
            with mock.patch.dict(gguf.GGML_TYPES):
                del gguf.GGML_TYPES[gguf.TYPE_IDS["IQ3_S"]]  # a type of a newer GGUF: nobody can say which shaders are for it
                self.assertIsNone(arms.weight_types(self.spec(), config, self.root))
            os.remove(drafter)
            with self.assertRaises(OSError):
                arms.weight_types(self.spec(), config, self.root)
            planned["argv"], planned["env_set"] = ["/x/llama-server", "--model", "/x/model.bin", "-ctk", "q4_0"], {}
            self.assertIsNone(arms.weight_types(self.spec(), config, self.root))  # no file to read is not a start without weights

    def test_extra_args_and_env_of_the_engine_extend_the_configured_ones(self):
        config = self.timing_config()
        config["llama"]["llama-vulkan"].update(extra_args=["--device", "Vulkan0"], env={"KEPT": "yes", "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"})
        patch = {"llama": {"llama-vulkan": {"extra_args": ["-b", "256"], "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": None, "OVERGEAR_X": "7"}}}}
        with mock.patch.dict(os.environ):
            os.environ.pop("GGML_VK_ALLOW_GRAPHICS_QUEUE", None)
            result = self.run_arm(self.spec(extra_argv=["-b", "512"], config_patch=patch), config=config)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["argv"][-6:], ["--device", "Vulkan0", "-b", "256", "-b", "512"])  # config, patch, then the arm's extra_argv
        self.assertEqual(self.logged("ENV"), {"GGML_VK_ALLOW_GRAPHICS_QUEUE": None, "KEPT": "yes", "OVERGEAR_X": "7"})
        self.assertEqual((result["env_set"]["KEPT"], result["env_set"]["OVERGEAR_X"]), ("yes", "7"))
        self.assertNotIn("GGML_VK_ALLOW_GRAPHICS_QUEUE", result["env_set"])  # null in a patch removes the configured variable

    def logged(self, tag: str, name: str = "a1"):
        with open(os.path.join(self.out, name, "engine.log"), encoding="utf-8") as stream:
            return next(json.loads(line[len(tag) + 1:]) for line in stream if line.startswith(tag + " "))

    def test_a_patch_the_adapter_cannot_take_is_an_arm_error_naming_the_patch(self):
        with self.assertRaisesRegex(arms.ArmError, "config_patch: .*kv_type must be one of"):
            self.run_arm(self.spec(config_patch=self.kv_patch("f32")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))

    def test_check_spec_checks_the_shape_of_the_patch(self):
        for patch, pattern in (([], "config_patch must be an object"), ({"llama": "x"}, r"config_patch: llama must be an object"),
                               ({"llama": {"llama-vulkan": {"extra_args": "-x"}}}, "extra_args must be a list of strings"),
                               ({"llama": {"llama-vulkan": {"extra_args": [1]}}}, "extra_args must be a list of strings"),
                               ({"llama": {"llama-vulkan": {"extra_args": None}}}, "extra_args must be a list of strings"),
                               ({"llama": {"llama-vulkan": {"env": []}}}, "env must be an object"),
                               ({"llama": {"llama-vulkan": {"env": {"A": 1}}}}, "env: 'A' must map to a string or null")):
            with self.subTest(patch=patch), self.assertRaisesRegex(arms.ArmError, "^arm 'a1': .*" + pattern):
                arms.check_spec(self.spec(config_patch=patch))

    def test_the_section_of_every_llama_engine_is_llama_dot_its_name(self):
        for engine in trees.LLAMA_ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(arms.config_path(engine), ("llama", engine))
                self.assertEqual(arms.patched_kv_type(engine, {"llama": {engine: {"kv_type": "q8_0"}}}), "q8_0")
                self.assertIsNone(arms.patched_kv_type(engine, {"llama": {"llama-vulkan" if engine != "llama-vulkan" else "llama-hip": {"kv_type": "q8_0"}}}))
                arms.check_spec(self.spec(engine=engine, config_patch={"llama": {engine: {"kv_type": "q8_0", "extra_args": ["-b", "4"], "env": {"A": "1"}}}}))
        with self.assertRaisesRegex(arms.ArmError, r"config_patch key 'llama.llama-next-vulkan.server_bin' is refused: it changes a path"):
            arms.check_spec(self.spec(engine="llama-next-vulkan", config_patch={"llama": {"llama-next-vulkan": {"server_bin": "/tmp/x"}}}))
        with self.assertRaisesRegex(arms.ArmError, r"config_patch key 'llama.llama-hip' is refused: .*another engine"):
            arms.check_spec(self.spec(engine="llama-next-hip", config_patch={"llama": {"llama-hip": {"extra_args": ["-x"]}}}))

    def test_a_patch_of_a_key_that_is_not_the_engines_own_is_refused_with_its_path_and_why(self):
        for engine, patch, key, why in (
                ("llama-vulkan", {"gpu": 1}, "gpu", "it changes the device"),
                ("llama-vulkan", {"llama": {"llama-vulkan": {"server_bin": "/tmp/x"}}}, "llama.llama-vulkan.server_bin", "it changes a path"),
                ("llama-vulkan", {"llama": {"llama-vulkan": {"port_base": 1}}}, "llama.llama-vulkan.port_base", "it has no effect"),
                ("llama-vulkan", {"llama": {"llama-hip": {"extra_args": ["-x"]}}}, "llama.llama-hip", "another engine"),
                ("llama-vulkan", {"strata_q4": {"extra_args": ["-x"]}}, "strata_q4", "another engine"),
                ("llama-vulkan", {"models_dir": "/tmp"}, "models_dir", "it changes a path"),
                ("llama-vulkan", {"llama_workspace_mib": 1}, "llama_workspace_mib", "the matrix's plan"),
                ("llama-vulkan", {"llama": {"llama-vulkan": {"nonsense": 1}}}, "llama.llama-vulkan.nonsense", "its adapter reads"),
                ("strata-q4", {"strata_q4": {"exe": "/tmp/x"}}, "strata_q4.exe", "it changes a path"),
                ("strata-q4", {"strata_q4": {"root": "/tmp/x"}}, "strata_q4.root", "it changes a path"),
                ("strata-q4", {"strata_inkling": {"drafter": "off"}}, "strata_inkling", "another engine"),
                ("strata-q4", {"gpu": 1}, "gpu", "it changes the device"),
                ("strata-inkling", {"strata_inkling": {"python": "/tmp/x"}}, "strata_inkling.python", "it changes a path"),
                ("strata-nemochonk", {"strata_nemochonk": {"exe": "/tmp/x"}}, "strata_nemochonk.exe", "it changes a path"),
                ("strata-nemochonk", {"strata_nemochonk": {"spec": 1}}, "strata_nemochonk.spec", "the start option `spec`, in `options`"),
                ("strata", {"strata": {"profile_dir": "/tmp/x"}}, "strata.profile_dir", "it changes a path"),
                ("strata", {"strata": {"vision_exe": "/tmp/x"}}, "strata.vision_exe", "it changes a path")):
            with self.subTest(engine=engine, key=key), self.assertRaises(arms.ArmError) as caught:
                arms.check_spec(self.spec(engine=engine, config_patch=patch))
            self.assertRegex(str(caught.exception), r"^arm 'a1': config_patch key '%s' is refused: .*%s" % (re.escape(key), why))

    def test_the_keys_an_arm_may_patch_are_the_ones_the_engines_adapters_read(self):
        for engine, patch in (
                ("llama-vulkan", {"llama": {"llama-vulkan": {"kv_type": "q8_0", "extra_args": ["-b", "4"], "env": {"A": "1"}}}}),
                ("llama-hip", {"llama": {"llama-hip": {"kv_type": "f16"}}}),
                ("strata-q4", {"strata_q4": {"kv_type": "fp16", "kv_resident_cells": 1, "spec": 3, "dflash2_spec": 8, "extra_args": [], "env": {}}}),
                ("strata-inkling", {"strata_inkling": {"drafter": "off", "parallel": 1, "conversation_cache_mib": 1, "extra_args": [], "env": {}}}),
                ("strata-nemochonk", {"strata_nemochonk": {"kv_type": "q8_0", "cpu_threads": 16, "extra_args": [], "env": {}}}),
                ("strata", {"strata": {"kv_type": "int8", "pcie_frac": 0.5, "drafter": "auto", "vision": "off", "vision_max_tokens": 1,
                                       "extra_args": [], "env": {}}})):
            with self.subTest(engine=engine):
                arms.check_spec(self.spec(engine=engine, config_patch=patch))

    def test_a_patch_that_is_not_an_object_on_the_way_to_the_section_is_an_arm_error_not_a_traceback(self):
        for patch in ({"llama": "x"}, {"llama": None}, {"llama": {"llama-vulkan": "x"}}, {"llama": {"llama-vulkan": None}}):
            with self.subTest(patch=patch), self.assertRaisesRegex(arms.ArmError, "config_patch: llama.* must be an object"):
                arms.check_spec(self.spec(config_patch=patch))
        with self.assertRaisesRegex(arms.ArmError, "config_patch: llama must be an object"):
            arms.arm_app(self.config(self.fake_llama()), self.spec(config_patch={"llama": "x"}))
        with self.assertRaisesRegex(arms.ArmError, "config_patch key 'gpu' is refused"):
            arms.arm_app(self.config(self.fake_llama()), self.spec(config_patch={"gpu": 1}))  # the app is never made from a patch refused here

    def test_a_patch_of_the_device_never_reaches_the_adapter(self):
        config = self.config(self.fake_llama())
        with self.assertRaisesRegex(arms.ArmError, "config_patch key 'gpu' is refused: it changes the device"):
            self.run_arm(self.spec(config_patch={"gpu": 1}), config=config)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))


class RefusedAdditionsTest(ArmsBase):
    """What an arm may not add: flags and variables that break the campaign's model, context or device, and what Strata ignores."""

    def check(self, engine: str = "llama-vulkan", **fields):
        return arms.check_additions(self.spec(engine=engine, **fields), {})

    def test_refused_flags_and_variables(self):
        for extra, env, word in ((["-np", "2"], {}, "-np"), (["--device", "Vulkan1"], {}, "--device"),
                                 ([], {"DRI_PRIME": None}, "DRI_PRIME"), ([], {"LLAMA_ARG_CTX_SIZE": "4096"}, "LLAMA_ARG_")):
            with self.subTest(word=word), self.assertRaisesRegex(arms.ArmError, "is refused"):
                self.run_arm(self.spec(extra_argv=extra, env=env))

    def test_every_refused_llama_flag_is_refused_in_extra_argv_and_in_the_patch(self):
        for flag in arms.REFUSED_LLAMA_FLAGS:
            word = flag[:-1] + "x" if flag.endswith("*") else flag  # a word the prefix entry covers
            for engine in trees.LLAMA_ENGINES:
                patch = {"llama": {engine: {"extra_args": [word, "1"]}}}
                with self.subTest(flag=flag, engine=engine, where="extra_argv"), \
                        self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused: \\S" % re.escape(word)):
                    self.check(engine, extra_argv=[word, "1"])
                with self.subTest(flag=flag, engine=engine, where="config_patch"), \
                        self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused: \\S" % re.escape(word)):
                    self.check(engine, config_patch=patch)

    def test_the_flags_that_the_second_llama_cpp_adds_are_refused_on_every_engine(self):
        # read from common/arg.cpp of b13448 (3ea58b123c87), which has these spellings and the pinned b12977 has not: the first cannot be told from -ot, the
        # next ones keep a prompt cache that outlives the server, the next ones change the tokens of the prompt, the last one is a router's socket
        for word, why in (("--moe-cache-fit", "picks the experts"), ("--cache-disk", "prompt cache"), ("-cdisk", "prompt cache"), ("--cache-disk-max-size", "prompt cache"),
                          ("--cache-disk-min-tokens", "prompt cache"), ("--chat-input-special", "tokens of the prompt"), ("--no-chat-input-special", "tokens of the prompt"),
                          ("--service-sock", "socket")):
            for engine in trees.LLAMA_ENGINES:
                with self.subTest(word=word, engine=engine), self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s is refused: .*%s" % (re.escape(word), why)):
                    self.check(engine, extra_argv=[word, "1"])
        for word in ("--dkl-probe", "--probe-chunks"):  # imatrix's options: llama-server does not read them, and the table has no reason to name them
            self.assertIsNone(arms._refusal(word, arms.REFUSED_LLAMA_FLAGS, llama_spelling=True))

    def test_the_flags_of_the_brief_are_refused_by_the_table(self):
        wanted = ("-np --parallel --kv-unified-per-slot -kvu --context-shift --rope-scaling --rope-scale --rope-freq-base --rope-freq-scale "
                  "--yarn-ext-factor --override-kv --lora --control-vector -mm --mmproj --chat-template --reasoning --no-jinja -hf --hf-repo -mu "
                  "--model-url -md --model-draft --device -dev -sm --split-mode -ts --tensor-split -mg --main-gpu -bs --backend-sampling "
                  "--samplers --cache-reuse -nkvo --no-kv-offload --no-op-offload -c --ctx-size -m --model").split()
        for word in wanted:
            with self.subTest(word=word):
                self.assertIsNotNone(arms._refusal(word, arms.REFUSED_LLAMA_FLAGS, llama_spelling=True))

    def test_the_aliases_and_negations_of_the_pinned_llama_cpp_are_refused_too(self):
        # read from the pinned common/arg.cpp (1579b025): every other name of a refused option
        for word in ("--kv-unified", "-no-kvu", "--no-kv-unified", "-hfr", "-hff", "-hft", "-hfd", "-hfrd", "--spec-draft-hf",
                     "--hf-repo-draft", "-mmu", "--mmproj-url", "--mmproj-auto", "--no-mmproj", "--no-mmproj-auto", "-rea", "--reasoning",
                     "--spec-draft-model", "-devd", "--device-draft", "--spec-draft-device", "--sampler-seq", "--sampling-seq"):
            with self.subTest(word=word), self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused" % re.escape(word)):
                self.check(extra_argv=[word, "x"])

    def test_llama_cpp_reads_an_underscore_as_a_hyphen_and_so_do_the_refusals(self):
        # `common_params_parse_ex` replaces every `_` of an argument that starts with `--` before the lookup
        for word in ("--ctx_size", "--model_draft", "--main_gpu", "--rope_scaling", "--kv_unified_per_slot", "--no_kv_offload",
                     "--hf_repo", "--yarn_orig_ctx", "--chat_template_file", "--cache_reuse", "--device_draft"):
            for where in ("extra_argv", "config_patch"):
                kwargs = {"extra_argv": [word, "x"]} if where == "extra_argv" else {"config_patch": {"llama": {"llama-vulkan": {"extra_args": [word, "x"]}}}}
                with self.subTest(word=word, where=where), self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused" % re.escape(word)):
                    self.check(**kwargs)

    def test_a_single_dash_word_is_not_respelled(self):
        self.assertIsNone(self.check(extra_argv=["-t_x", "1"]))

    def test_a_flag_is_refused_with_its_value_attached_and_by_prefix(self):
        for word in ("--ctx-size=4096", "--device=Vulkan1", "--lora-scaled", "--yarn-orig-ctx", "--hf-repo", "--chat-template-file",
                     "--reasoning-budget", "--control-vector-scaled"):
            with self.subTest(word=word), self.assertRaisesRegex(arms.ArmError, "is refused"):
                self.check(extra_argv=[word, "x"])

    def test_the_message_names_the_arm_the_flag_and_why(self):
        with self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': -np is refused: .*context"):
            self.check(extra_argv=["-np", "2"])
        with self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': --device is refused: .*another GPU"):
            self.check(extra_argv=["--device", "Vulkan1"])

    def test_flags_the_arm_may_use_are_not_refused(self):
        self.assertIsNone(self.check(extra_argv=["-b", "1024", "-ctkd", "f16", "-fa", "on", "--no-mmap", "--flag-a", "1"]))
        self.assertIsNone(self.check(config_patch={"llama": {"llama-vulkan": {"extra_args": ["-b", "256"], "kv_type": "q8_0"}}}))

    def test_the_flags_that_a_start_option_sets_are_refused_with_the_option_in_every_spelling_and_every_engine(self):
        """The finding of 2026-12-19 (fix2-knobs, 09-4): `-ub`, `-t`, `--moe-cache-mib` and the rest that the adapter writes from the matrix's plan came after it when an arm wrote
        them, and llama.cpp keeps the last of a repeated flag: the flag replaced the plan and skipped what the adapter refuses. Only the catalog was checked for them; an arm file is
        now too, and the table is one (`test_knobs` pins that `knobs.OPTION_FLAGS` is `arms.OPTION_FLAGS`)."""
        for flag, option in arms.OPTION_FLAGS.items():
            for engine in trees.LLAMA_ENGINES:
                for where, kwargs in (("extra_argv", {"extra_argv": [flag, "1"]}), ("config_patch", {"config_patch": {"llama": {engine: {"extra_args": [flag, "1"]}}}})):
                    with self.subTest(flag=flag, engine=engine, where=where), self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s is refused: " % re.escape(flag)):
                        self.check(engine, **kwargs)
        for flag, option in (("-ub", "ubatch"), ("--moe-cache-mib", "moe_cache_mib"), ("-lm", "load_mode"), ("-t", "threads"), ("-tb", "threads"), ("--spec-draft-n-ubatch", "draft_ubatch"),
                             ("--n-cpu-moe", "cpu_moe_layers"), ("-ngl", "gpu_layers"), ("-nr", "no_repack"), ("--spec-draft-n-max", "spec"), ("--moe-cache-cpu-share", "moe_cache_cpu_share")):
            with self.subTest(flag=flag), self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s is refused: it is the start option %s: .*put %s in `options`$" % (re.escape(flag), option, option)):
                self.check(extra_argv=[flag, "1"])
        with self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': --moe_cache_mib=1024 is refused: it is the start option moe_cache_mib"):  # llama.cpp reads `_` as `-`
            self.check(extra_argv=["--moe_cache_mib=1024"])
        self.assertTrue(set(arms.OPTION_FLAGS) <= set(arms.REFUSED_LLAMA_FLAGS))

    def test_the_target_kv_flags_are_refused_in_every_spelling_because_the_matrix_sizes_config_kv_type(self):
        # `-ctk`/`-ctv` after the launcher's own flags would change the K/V the card holds while the matrix planned for `kv_type`
        for word in ("-ctk", "-ctv", "--cache-type-k", "--cache-type-v", "--cache_type_k", "--cache_type_v", "--cache-type-k=q8_0",
                     "--cache_type_v=q4_0"):
            for engine in trees.LLAMA_ENGINES:
                patch = {"llama": {engine: {"extra_args": [word, "q8_0"]}}}
                with self.subTest(word=word, engine=engine, where="extra_argv"), \
                        self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s is refused: .*kv_type.*matrix" % re.escape(word)):
                    self.check(engine, extra_argv=[word, "q8_0"])
                with self.subTest(word=word, engine=engine, where="config_patch"), \
                        self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s is refused: .*kv_type.*matrix" % re.escape(word)):
                    self.check(engine, config_patch=patch)

    def test_a_draft_kv_flag_is_refused_when_the_target_kv_of_the_arm_is_not_f16(self):
        # the matrix counts the MTP head's K/V in the target's type: a draft type that differs is only safely smaller when the target is f16
        for word in ("-ctkd", "-ctvd", "--cache-type-k-draft", "--cache-type-v-draft", "--cache_type_k_draft", "--spec-draft-type-k",
                     "--spec_draft_type_v", "--cache-type-v-draft=q4_0"):
            for where in ("extra_argv", "config_patch"):
                fields = ({"extra_argv": [word, "q4_0"], "config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}} if where == "extra_argv" else
                          {"config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0", "extra_args": [word, "q4_0"]}}}})
                with self.subTest(word=word, where=where), self.assertRaisesRegex(
                        arms.ArmError, r"^arm 'a1': %s is refused: the matrix counts the MTP head's K/V in the target's type.*"
                                       r"only safely smaller when the target is f16.*q8_0" % re.escape(word)):
                    self.check(**fields)

    def test_a_draft_kv_flag_is_accepted_when_the_target_kv_of_the_arm_is_f16(self):
        for patch in ({"llama": {"llama-vulkan": {"kv_type": "f16"}}}, None):
            with self.subTest(patch=patch):
                self.assertIsNone(self.check(extra_argv=["-ctkd", "q4_0", "-ctvd", "q4_0"], config_patch=patch))
        self.assertIsNone(self.check(config_patch={"llama": {"llama-vulkan": {"kv_type": "f16", "extra_args": ["--cache-type-k-draft", "q8_0"]}}}))

    def test_the_configured_kv_type_decides_when_the_launch_is_planned_and_the_arms_patch_wins_over_it(self):
        config = self.config(self.fake_llama())
        config["llama"]["llama-vulkan"]["kv_type"] = "q4_0"
        directory = os.path.join(self.out, "a1")
        with self.assertRaisesRegex(arms.ArmError, r"-ctkd is refused: .*q4_0"):
            arms._plan_launch(self.spec(extra_argv=["-ctkd", "f16"]), directory, config, self.root, None)
        plan = arms._plan_launch(self.spec(extra_argv=["-ctkd", "q8_0"], config_patch={"llama": {"llama-vulkan": {"kv_type": "f16"}}}),
                                 directory, config, self.root, None)
        self.assertEqual(plan.argv[-2:], ["-ctkd", "q8_0"])
        config["llama"]["llama-vulkan"]["kv_type"] = "f16"
        arms._plan_launch(self.spec(extra_argv=["-ctkd", "q8_0"]), directory, config, self.root, None)
        with self.assertRaisesRegex(arms.ArmError, r"-ctkd is refused: .*q8_0"):
            arms._plan_launch(self.spec(extra_argv=["-ctkd", "q4_0"], config_patch={"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}),
                              directory, config, self.root, None)

    def test_the_adapters_own_argv_is_never_looked_at(self):
        config = self.config(self.fake_llama())
        config["llama"]["llama-vulkan"]["extra_args"] = ["--device", "Vulkan0"]  # the launcher's own: owned by the launcher, not by the arm
        spec = self.spec(options={"max_context": CONTEXT})  # not a `spec`: the model of the test has no head, and drafts of it are refused (CheckArmTest)
        plan = arms._plan_launch(spec, os.path.join(self.out, "a1"), config, self.root, None)
        for flag in ("-np", "--device", "-c", "--model"):
            self.assertIn(flag, plan.argv)  # the adapter emits them, and nothing refused them

    def test_refused_variables_are_refused_on_every_engine_and_in_the_patch(self):
        for name in ("DRI_PRIME", "GGML_VK_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                     "MESA_VK_DEVICE_SELECT", "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "GPU_DEVICE_ORDINAL", "LLAMA_ARG_N_PARALLEL",
                     "LLAMA_ARG_", "XDG_CONFIG_HOME", "HOME", "APPDATA", "PROGRAMDATA"):
            for engine, section in (*(((name, ("llama", name)) for name in trees.LLAMA_ENGINES)),
                                    ("strata", ("strata",)), ("strata-q4", ("strata_q4",)), ("strata-inkling", ("strata_inkling",))):
                patch = {section[0]: {section[1]: {"env": {name: "x"}}} if len(section) == 2 else {"env": {name: "x"}}}
                with self.subTest(name=name, engine=engine, where="env"), self.assertRaisesRegex(arms.ArmError, "%s is refused: \\S" % name):
                    self.check(engine, env={name: "x"})
                with self.subTest(name=name, engine=engine, where="config_patch"), \
                        self.assertRaisesRegex(arms.ArmError, "%s is refused: \\S" % name):
                    self.check(engine, config_patch=patch)

    def test_the_vulkan_loaders_device_and_driver_selectors_and_the_layer_switch_are_refused(self):
        # read from this machine: NODEVICE_SELECT is the `disable_environment` of VkLayer_MESA_device_select.json (the layer the launcher's
        # DRI_PRIME pin works through), the others are names that /usr/lib/libvulkan.so.1 holds. With the layer off, or the loader choosing
        # devices or drivers, Vulkan0 can be the integrated GPU (29 tok/s)
        for name in ("NODEVICE_SELECT", "VK_LOADER_DEVICE_SELECT", "VK_LOADER_DEVICE_ID_FILTER", "VK_LOADER_VENDOR_ID_FILTER",
                     "VK_LOADER_DRIVER_ID_FILTER", "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE", "VK_LOADER_LAYERS_DISABLE",
                     "VK_LOADER_DISABLE_SELECT", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES"):
            for engine, section in (*(((name, ("llama", name)) for name in trees.LLAMA_ENGINES)), ("strata-q4", ("strata_q4",))):
                patch = {section[0]: {section[1]: {"env": {name: "1"}}} if len(section) == 2 else {"env": {name: "1"}}}
                with self.subTest(name=name, engine=engine, where="env"), \
                        self.assertRaisesRegex(arms.ArmError, r"%s is refused: it could put the arm on another GPU" % name):
                    arms.check_spec(self.spec(engine=engine, env={name: "1"}))
                with self.subTest(name=name, engine=engine, where="config_patch"), \
                        self.assertRaisesRegex(arms.ArmError, r"%s is refused: it could put the arm on another GPU" % name):
                    arms.check_spec(self.spec(engine=engine, config_patch=patch))

    def test_the_vulkan_loader_variables_that_do_not_choose_a_device_are_not_refused(self):
        self.assertIsNone(self.check(env={"VK_LOADER_DEBUG": "error", "VK_LOADER_DISABLE_DYNAMIC_LIBRARY_UNLOADING": "1"}))

    def test_the_override_tensor_flags_are_refused_in_every_spelling_because_they_place_tensors_on_another_device(self):
        # read from the pinned common/arg.cpp: `-ot`, `--override-tensor`, and the draft's `--spec-draft-override-tensor`, `-otd`, `--override-tensor-draft`
        for word in ("-ot", "--override-tensor", "--override_tensor", "-otd", "--override-tensor-draft", "--spec-draft-override-tensor",
                     "--override-tensor=exps=CPU"):
            for engine in trees.LLAMA_ENGINES:
                with self.subTest(word=word, engine=engine, where="extra_argv"), \
                        self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s is refused: it places tensors on another device" % re.escape(word)):
                    self.check(engine, extra_argv=[word, "exps=CPU"])
                with self.subTest(word=word, engine=engine, where="config_patch"), \
                        self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s is refused: it places tensors on another device" % re.escape(word)):
                    self.check(engine, config_patch={"llama": {engine: {"extra_args": [word, "exps=CPU"]}}})

    def test_variables_the_arm_may_set_are_not_refused(self):
        self.assertIsNone(self.check(env={"GGML_VK_ALLOW_GRAPHICS_QUEUE": None, "GGML_VK_PERF_LOGGER": "1", "OVERGEAR_X": "7"}))

    def test_a_strata_arm_env_key_the_adapter_sets_is_refused(self):
        with self.assertRaisesRegex(arms.ArmError, "STRATA_DF2_HEAD is set by the strata-q4 adapter.*config_patch"):
            arms.check_additions(arms.ArmSpec("s", "m", "strata-q4", {}, [], {"STRATA_DF2_HEAD": "x"}, ["w2"]),
                                 {"STRATA_DF2_HEAD": "native"})

    def test_the_two_strata_messages_are_the_ones_of_the_brief(self):
        def spec(engine: str, extra_argv=(), env=None) -> arms.ArmSpec:
            return arms.ArmSpec("x", "m", engine, {}, list(extra_argv), env or {}, ["w2"])

        for engine, section in (("strata", "strata"), ("strata-q4", "strata_q4"), ("strata-inkling", "strata_inkling")):
            with self.subTest(engine=engine):
                with self.assertRaises(arms.ArmError) as caught:
                    arms.check_additions(spec(engine, env={"K": "1"}), {"K": "1"})
                self.assertEqual(str(caught.exception),
                                 "arm 'x': K is set by the %s adapter, which applies it after the arm's env: put it in config_patch "
                                 '{"%s": {"env": {...}}}' % (engine, section))
                with self.assertRaises(arms.ArmError) as caught:
                    arms.check_additions(spec(engine, extra_argv=["--spec", "3"]), {})
                self.assertEqual(str(caught.exception),
                                 "arm 'x': extra_argv reaches the Strata server, not the engine: put engine flags in config_patch "
                                 '{"%s": {"extra_args": [...]}}' % section)

    def test_a_strata_arm_env_key_the_adapter_does_not_set_is_not_refused(self):
        spec = arms.ArmSpec("x", "m", "strata-q4", {}, [], {"STRATA_DECODE_TIMING": "1"}, ["w2"])
        self.assertIsNone(arms.check_additions(spec, {"STRATA_DF2_HEAD": "native"}))

    def test_the_llama_flag_table_does_not_apply_to_the_engine_flags_of_strata(self):
        patch = {"strata_q4": {"extra_args": ["-np", "2", "--ple-io", "mmap"], "env": {"STRATA_DECODE_TIMING": "1"}}}
        self.assertIsNone(arms.check_additions(arms.ArmSpec("x", "m", "strata-q4", {}, [], {}, ["w2"], config_patch=patch), {}))

    def test_the_engine_flags_that_change_the_model_the_pack_the_context_or_the_device_are_refused_for_strata(self):
        for flag in arms.REFUSED_STRATA_FLAGS:
            word = flag[:-1] + "x" if flag.endswith("*") else flag
            for engine, section in (("strata", "strata"), ("strata-q4", "strata_q4"), ("strata-inkling", "strata_inkling")):
                patch = {section: {"extra_args": [word, "1"]}}
                with self.subTest(flag=flag, engine=engine), self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused: \\S" % re.escape(word)):
                    self.check(engine, config_patch=patch)

    def test_the_strata_flags_named_by_the_adapters_and_the_parsers_are_in_the_table(self):
        # strata_q4.py:370-390, inkling.py:169-174, strata.py:253-270 (the adapters) and the exact `a == "--flag"` of the engines' parsers
        for word in ("--max-context", "--max-ctx", "--ctx", "--native", "--native-dense-gguf", "--native-head-gguf", "--pack", "--pack-resident",
                     "--ple-gguf", "--embd-gguf", "--model", "--rope-scaling", "--rope-freq-base", "--yarn-orig-ctx", "--control-vector",
                     "--loop-adapter", "--loop-passes", "--draft-model", "--mtp", "--gpu", "--gpus", "--device", "--devices"):
            with self.subTest(word=word):
                self.assertIsNotNone(arms._refusal(word, arms.REFUSED_STRATA_FLAGS), word)

    def test_the_engines_of_strata_read_each_word_as_it_is_so_an_underscore_is_not_respelled(self):
        # `a == "--max-context"` in generate.cpp, q4_main.cpp and ink_main.cpp: `--max_context` is "unknown argument" there, not the flag
        self.assertIsNone(arms._refusal("--max_context", arms.REFUSED_STRATA_FLAGS))
        self.assertIsNotNone(arms._refusal("--max-context", arms.REFUSED_STRATA_FLAGS))

    def test_the_flags_the_arm_may_add_to_a_strata_engine_are_not_refused(self):
        patch = {"strata_q4": {"extra_args": ["--ple-io", "mmap", "--spec", "3", "--adapt-swaps", "24", "--prefill", "2048",
                                              "--expert-cache", "auto", "--draft-conf", "0.4"]}}
        self.assertIsNone(arms.check_additions(arms.ArmSpec("x", "m", "strata-q4", {}, [], {}, ["w2"], config_patch=patch), {}))

    def test_the_k_v_type_and_the_slots_cannot_be_changed_through_the_engines_own_arguments(self):
        """The refusal of the option `kv` says the matrix sizes the configured `kv_type`: the route of `extra_args` changed it the same way (the engine takes the last of a
        repeated flag), and `--parallel 16` makes Inkling take FP8 K/V by itself. fp16 is 2048 bytes a cell against 576 for q4_0: 20 GiB against 5.6 GiB at 1,048,576 tokens."""
        for engine, section in (("strata", "strata"), ("strata-q4", "strata_q4"), ("strata-inkling", "strata_inkling")):
            for words in (["--kv", "fp16"], ["--kv", "fp8"], ["--kv-dtype", "k8v4"], ["--kv=fp16"], ["--parallel", "16"], ["--batch", "16"], ["--slots", "4"]):
                with self.subTest(engine=engine, words=words), self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused: " % re.escape(words[0])):
                    arms.check_spec(self.spec(engine=engine, config_patch={section: {"extra_args": words}}))

    def test_the_configured_k_v_type_goes_through_kv_type_and_the_matrix_sizes_it(self):
        for engine, section in (("strata", "strata"), ("strata-q4", "strata_q4")):
            arms.check_spec(self.spec(engine=engine, config_patch={section: {"kv_type": "fp16"}}))

    def test_an_inkling_arm_cannot_ask_for_the_slots_from_which_the_engine_takes_fp8_by_itself(self):
        for slots in (16, 64):
            with self.subTest(slots=slots), self.assertRaisesRegex(arms.ArmError, r"config_patch strata_inkling.parallel %d is refused: from 16 slots the engine takes FP8 K/V" % slots):
                arms.check_spec(self.spec(engine="strata-inkling", config_patch={"strata_inkling": {"parallel": slots}}))
        for slots in (1, 4, 15):
            arms.check_spec(self.spec(engine="strata-inkling", config_patch={"strata_inkling": {"parallel": slots}}))

    def test_llama_cpp_reads_config_ini_files_that_no_table_of_flags_sees(self):
        """`common_params_apply_system_config` (common/arg.cpp of both pinned checkouts) applies `/etc/llama.cpp/config.ini` and `${XDG_CONFIG_HOME:-~/.config}/llama.cpp/config.ini` before the
        command line: a key the launch does not set (rope, override-kv, lora, chat-template, cache-reuse, context-shift) would apply to every arm."""
        config = self.config(self.fake_llama())
        directory = os.path.join(self.out, "a1")
        arms._plan_launch(self.spec(), directory, config, self.root, None)  # neither file exists
        for where, make in (("the user's", lambda: os.path.join(self.config_home, "llama.cpp", "config.ini")), ("the system's", lambda: arms.LLAMA_SYSTEM_CONFIG)):
            path = make()
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("[*]\nrope-scale = 4\n")
            with self.subTest(where), self.assertRaisesRegex(arms.ArmError, r"^llama.cpp would read %s before the command line" % re.escape(path)):
                arms._plan_launch(self.spec(), directory, config, self.root, None)
            os.unlink(path)
        arms._plan_launch(self.spec(), directory, config, self.root, None)

    def test_the_user_config_directory_is_the_one_llama_cpp_finds(self):
        with mock.patch.object(arms, "LLAMA_SYSTEM_CONFIG", "/nonexistent/config.ini"), tempfile.TemporaryDirectory() as home:
            os.makedirs(os.path.join(home, ".config", "llama.cpp"))
            with open(os.path.join(home, ".config", "llama.cpp", "config.ini"), "w", encoding="utf-8") as stream:
                stream.write("[*]\n")
            self.assertEqual(arms.llama_config_files({"HOME": home}), [os.path.join(home, ".config", "llama.cpp", "config.ini")])  # ~/.config without XDG_CONFIG_HOME
            self.assertEqual(arms.llama_config_files({"HOME": home, "XDG_CONFIG_HOME": os.path.join(home, "elsewhere")}), [])  # the variable replaces it
            self.assertEqual(arms.llama_config_files({"HOME": home, "XDG_CONFIG_HOME": ""}), [os.path.join(home, ".config", "llama.cpp", "config.ini")])

    def test_the_servers_own_flags_are_refused_with_the_whole_extra_argv_of_a_strata_arm(self):
        # terminal/serve/server.py's argparse takes --engine, --config, --gpu, --max-queue and, as argparse does, their abbreviations
        for words in (["--config", "/tmp/other.json"], ["--engine", "mock"], ["--gpu", "1"], ["--conf=/tmp/x"], ["--max-queue", "1"], ["--spec", "3"]):
            for engine in ("strata", "strata-q4", "strata-inkling"):
                with self.subTest(words=words, engine=engine), self.assertRaisesRegex(arms.ArmError, "extra_argv reaches the Strata server"):
                    self.check(engine, extra_argv=words)

    def test_check_spec_refuses_what_check_additions_refuses_without_a_launch(self):
        with self.assertRaisesRegex(arms.ArmError, "-np is refused"):
            arms.check_spec(self.spec(extra_argv=["-np", "2"]))
        with self.assertRaisesRegex(arms.ArmError, "extra_argv reaches the Strata server"):
            arms.check_spec(self.spec(engine="strata-q4", extra_argv=["--spec", "3"]))

    def test_check_spec_refuses_the_kv_option_of_a_strata_arm_because_the_matrix_sizes_the_configured_k_v_type(self):
        """The matrix sizes the K/V from the adapter's configured `kv_type`, which the arm's `config_patch` changes and the start option `kv` does not:
        an arm that asked for `kv: fp16` would be judged on the configured type and could not fit what it asked for."""
        for engine, section in (("strata-q4", "strata_q4"), ("strata", "strata")):
            with self.subTest(engine), self.assertRaisesRegex(
                    arms.ArmError, r"^arm 'a1': option kv is refused: the K/V type is config_patch %s\.kv_type, which the matrix sizes$" % section):
                arms.check_spec(self.spec(engine=engine, options={"max_context": CONTEXT, "kv": "fp16"}))
        arms.check_spec(self.spec(engine="strata-q4", config_patch={"strata_q4": {"kv_type": "fp16"}}))  # the route that the matrix sees
        arms.check_spec(self.spec(engine="strata", config_patch={"strata": {"kv_type": "int8"}}))
        arms.check_spec(self.spec(engine="strata-q4", options={"max_context": CONTEXT, "spec": 3, "kv_resident": 0}))  # the other options stay
        arms.check_spec(self.spec(engine="strata-inkling", options={"max_context": CONTEXT}))

    def test_check_spec_refuses_the_gpu_option_of_a_strata_arm_because_the_launcher_pins_the_device(self):
        """The run config takes `"gpu": options.get("gpu", 0)`: an arm that sets the start option `gpu` runs on another device."""
        for engine in ("strata", "strata-q4", "strata-inkling"):
            for value in (0, 1):
                with self.subTest(engine=engine, gpu=value), self.assertRaisesRegex(
                        arms.ArmError, r"^arm 'a1': option gpu is refused: the launcher pins the device$"):
                    arms.check_spec(self.spec(engine=engine, options={"max_context": CONTEXT, "gpu": value}))
        arms.check_spec(self.spec(engine="strata-q4", options={"max_context": CONTEXT}))  # not given: the launcher's own
        arms.check_spec(self.spec(engine="llama-vulkan", options={"max_context": CONTEXT}))  # llama.cpp has no such option: the adapter says so

    def test_run_arm_refuses_the_gpu_option_before_anything_starts(self):
        with self.assertRaisesRegex(arms.ArmError, "option gpu is refused"):
            self.run_arm(self.spec(engine="strata-q4", options={"max_context": CONTEXT, "gpu": 1}))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))

    def test_run_arm_refuses_the_kv_option_of_a_strata_arm_before_anything_starts(self):
        with self.assertRaisesRegex(arms.ArmError, "option kv is refused: the K/V type is config_patch strata_q4.kv_type, which the matrix sizes"):
            self.run_arm(self.spec(engine="strata-q4", options={"max_context": CONTEXT, "kv": "fp16"}))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))

    def test_nothing_is_started_for_a_refused_arm(self):
        with self.assertRaisesRegex(arms.ArmError, "-np is refused"):
            self.run_arm(self.spec(extra_argv=["-np", "2"]))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))


class RowProblemsTest(unittest.TestCase):
    """Why a matrix row cannot run an arm: the one list that `run_arm` refuses by and the intake and baseline commands report,
    with what depends on the memory left now told apart from the rest."""

    @staticmethod
    def row(**changes) -> dict:
        row = {"eligible": True, "runnable": True, "gates": [], "warnings": []}
        row.update(changes)
        return row

    @staticmethod
    def warning(code: str, message: str = "a message", **params) -> dict:
        return {"code": code, "params": params, "message": message}

    @staticmethod
    def gate(code: str, message: str, ok: bool = False, kind: str = "model") -> dict:
        return {"code": code, "ok": ok, "hard": True, "kind": kind, "params": {}, "message": message}

    def test_a_runnable_row_has_no_problem(self):
        self.assertEqual(arms.row_problems(self.row(), 8192), [])
        self.assertEqual(arms.row_problems(self.row(warnings=[self.warning("display_on_gpu")]), 8192), [])
        self.assertEqual(arms.row_findings(self.row(), 8192), [])

    def test_a_gate_that_failed_is_named_by_its_message(self):
        gates = [self.gate("architecture", "architecture llama is not supported"), self.gate("memory", "fits", ok=True, kind="resource")]
        self.assertEqual(arms.row_problems(self.row(eligible=False, runnable=False, gates=gates), 8192),
                         ["architecture llama is not supported"])

    def test_an_engine_that_is_not_built_or_not_prepared_is_named(self):
        for code in ("engine_not_built", "engine_broken", "strata_pack_missing", "strata_q4_not_prepared"):
            with self.subTest(code=code):
                row = self.row(runnable=False, warnings=[self.warning("display_on_gpu"), self.warning(code, code + " text")])
                self.assertEqual(arms.row_problems(row, 8192), [code + " text"])

    def test_a_row_that_is_not_runnable_without_a_reason_is_still_a_problem(self):
        self.assertEqual(arms.row_problems(self.row(runnable=False), 8192), ["the matrix says it is not runnable here"])

    def test_a_context_the_engine_cannot_serve_is_a_problem_only_when_one_is_asked(self):
        row = self.row(warnings=[self.warning("context_limited", "only 4096 tokens fit")])
        self.assertEqual(arms.row_problems(row, 8192), ["max_context 8192 does not fit: only 4096 tokens fit"])
        self.assertEqual(arms.row_problems(row, None), [])

    def test_a_drafter_that_cannot_run_is_a_problem(self):
        row = self.row(warnings=[self.warning("drafter_unavailable", "drafter dflash2 cannot run: no file")])
        self.assertEqual(arms.row_problems(row, 8192), ["drafter dflash2 cannot run: no file"])

    def test_the_quantization_name_is_compared_without_case_and_prefix(self):
        self.assertEqual(arms.normal_quant(" mostly_q8_0 "), "Q8_0")
        self.assertEqual(arms.normal_quant("Q8_0"), "Q8_0")

    def test_the_findings_say_which_problems_depend_on_the_memory_left_now(self):
        gates = [self.gate("architecture", "no such architecture"), self.gate("memory", "weights do not fit", kind="resource"),
                 self.gate("ram_budget", "RAM budget", kind="resource"), self.gate("fine", "fine", ok=True, kind="resource")]
        row = self.row(eligible=False, runnable=False, gates=gates, warnings=[self.warning("engine_not_built", "not built")])
        self.assertEqual(arms.row_findings(row, 8192), [("no such architecture", None), ("weights do not fit", "ram"),
                                                        ("RAM budget", "ram"), ("not built", None)])
        limited = self.row(warnings=[self.warning("context_limited", "only 4096 tokens fit"), self.warning("drafter_unavailable", "no file")])
        self.assertEqual(arms.row_findings(limited, 8192), [("max_context 8192 does not fit: only 4096 tokens fit", "card"), ("no file", None)])

    def test_a_context_past_the_trained_length_stands_whatever_the_memory_is(self):
        # a fact about the file: the engine serves no more than that on any card. Listed as the memory's, it was a warning while another program held the card, and the arm's first start refused it
        past = self.warning("context_limited", "4096 is the trained length", requested=8192, limit=4096, trained=4096)
        said = "max_context 8192 does not fit: 4096 is the trained length"
        self.assertEqual(arms.row_findings(self.row(warnings=[past]), 8192), [(said, None)])
        self.assertEqual(arms.row_findings(self.row(warnings=[past]), None), [])  # the engine's own context, cut to it: nothing was asked for
        # a row that the memory left now refuses has it beside that; a context that the memory shortens is looked at when the row can run
        gates = [self.gate("memory", "weights do not fit", kind="resource")]
        refused = self.row(eligible=False, runnable=False, gates=gates, warnings=[past])
        self.assertEqual(arms.row_findings(refused, 8192), [("weights do not fit", "ram"), (said, None)])
        self.assertEqual(arms.row_problems(refused, 8192, memory=False), [said])
        shortened = self.row(eligible=False, runnable=False, gates=gates, warnings=[self.warning("context_limited", "only 4096 tokens fit", requested=8192, limit=4096)])
        self.assertEqual(arms.row_findings(shortened, 8192), [("weights do not fit", "ram")])

    def test_a_failed_calibration_is_not_a_matter_of_the_memory_left_now(self):
        row = self.row(eligible=False, runnable=False, gates=[self.gate("calibration", "did not run when the launcher measured it", kind="resource")])
        self.assertEqual(arms.row_findings(row, 8192), [("did not run when the launcher measured it", None)])

    def test_the_card_is_judged_without_the_ram(self):
        gates = [self.gate(code, code + " says no", kind="resource") for code in ("vram_fit", "expert_slots", "host_layers", "memory", "ram_budget")] + [self.gate("architecture", "no such architecture")]
        row = self.row(eligible=False, runnable=False, gates=gates)
        self.assertEqual([on_memory for _, on_memory in arms.row_findings(row, 8192)], ["card"] * 3 + ["ram"] * 2 + [None])
        self.assertEqual(arms.row_problems(row, 8192, memory="card"), ["vram_fit says no", "expert_slots says no", "host_layers says no", "no such architecture"])
        self.assertEqual(arms.row_problems(row, 8192, memory=False), ["no such architecture"])
        limited = self.row(warnings=[self.warning("context_limited", "only 4096 tokens fit")])
        self.assertEqual(arms.row_problems(limited, 8192, memory="card"), ["max_context 8192 does not fit: only 4096 tokens fit"])

    def test_without_the_memory_only_what_stands_whatever_it_is_is_listed(self):
        gates = [self.gate("memory", "weights do not fit", kind="resource"), self.gate("architecture", "no such architecture")]
        row = self.row(eligible=False, runnable=False, gates=gates)
        self.assertEqual(arms.row_problems(row, 8192), ["weights do not fit", "no such architecture"])
        self.assertEqual(arms.row_problems(row, 8192, memory=False), ["no such architecture"])
        only_memory = self.row(eligible=False, runnable=False, gates=gates[:1])
        self.assertEqual(arms.row_problems(only_memory, 8192, memory=False), [])  # not a reason by itself: the arm decides again
        limited = self.row(warnings=[self.warning("context_limited", "only 4096 tokens fit"), self.warning("drafter_unavailable", "no file")])
        self.assertEqual(arms.row_problems(limited, 8192, memory=False), ["no file"])


class CheckArmTest(ArmsBase):
    """`check_arm`: the refusal of an arm by the registry and the matrix, on a reading of the machine; `run_arm` makes it first."""

    def setUp(self):
        super().setUp()
        self.config_ = self.config(self.fake_llama("--fake-chunks", "6"))
        self.app = firemine_cli.local_app(self.config_)

    def check(self, spec=None, memory: bool = True) -> tuple:
        return arms.check_arm(self.app, spec or self.spec(), hardware.probe(self.root), memory)

    def short_of_memory(self) -> None:
        """A card of 100 MiB and 1 GiB of RAM left: the matrix finds no room for the weights of llama-vulkan."""
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (100 << 20))
        self.write_meminfo(avail_kb=1024 * 1024)

    def test_it_returns_the_model_the_adapter_the_options_and_the_row(self):
        entry, adapter, options, row = self.check()
        self.assertEqual((entry["id"], options, row["runnable"]), (self.model_id, {"max_context": CONTEXT}, True))
        self.assertIs(adapter, self.app.adapters["llama-vulkan"])

    def test_it_refuses_what_run_arm_refuses_with_the_same_words(self):
        for overrides, pattern in (({"model_id": "nope"}, "no usable registered model 'nope'"),
                                   ({"engine": "strata-nope"}, "unknown engine 'strata-nope'"),
                                   ({"engine": "llama-hip"}, "llama-hip cannot run .*: llama-hip is not built"),
                                   ({"options": {"max_context": CONTEXT, "nope": 1}}, "options: unknown llama-vulkan option 'nope'")):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(arms.ArmError, pattern):
                self.check(self.spec(**overrides))

    def test_drafts_asked_for_a_model_with_nothing_to_draft_with_are_refused(self):
        # the model of a test stores no MTP head and no drafter fits it: a `spec` would make llama-server's flags of an MTP head's drafts, which the launcher refuses
        with self.assertRaisesRegex(arms.ArmError, "llama-vulkan cannot run .*: spec 2 asks for drafts, but nothing drafts for this GGUF"):
            self.check(self.spec(options={"max_context": CONTEXT, "spec": 2}))
        self.assertEqual(self.check(self.spec(options={"max_context": CONTEXT, "spec": 0}))[2], {"max_context": CONTEXT, "spec": 0})  # drafts off asks for none
        self.assertEqual(self.check()[2], {"max_context": CONTEXT})

    def model_of(self, head: int, **header) -> str:
        """The registered id of a model of a few kilobytes whose heads have `head` values, with an MTP head unless `header` says otherwise."""
        path = fixtures.small_gguf(self.work, "head%d-%d.gguf" % (head, len(header)), **{"general.file_type": 7, "llama.embedding_length": 32 * head, "llama.attention.head_count": 32,
                                                                                         "llama.nextn_predict_layers": 1, **header})
        descriptor = classify.classify(path)
        Registry(os.path.join(self.work, "data")).add(descriptor)
        return descriptor["id"]

    CANNOT = r" is refused: llama\.cpp packs a quantized K/V cache in blocks of 32 values, and a head of this model has 80$"

    def test_a_quantized_kv_type_that_the_model_cannot_have_is_refused(self):
        """llama.cpp makes no context when its blocks of 32 values do not divide a head, and the launcher gives such a model f16: the arm `kvq8` would have been a start that fails, or the base again."""
        patch = lambda kv_type: {"llama": {"llama-vulkan": {"kv_type": kv_type}}}  # noqa: E731
        odd, even = self.model_of(80), self.model_of(64)
        for kv_type in ("q8_0", "q4_0"):
            self.check(self.spec(model_id=even, config_patch=patch(kv_type)))
            with self.subTest(kv_type=kv_type), self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': config_patch llama\.llama-vulkan\.kv_type %s" % kv_type + self.CANNOT):
                self.check(self.spec(model_id=odd, config_patch=patch(kv_type)))
        self.check(self.spec(model_id=odd, config_patch=patch("f16")))
        self.short_of_memory()  # the reason that stands whatever the memory is comes first
        with self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': config_patch llama\.llama-vulkan\.kv_type q8_0" + self.CANNOT):
            self.check(self.spec(model_id=odd, config_patch=patch("q8_0")))

    def test_a_quantized_draft_kv_type_is_refused_where_the_head_that_drafts_has_the_models_heads(self):
        odd, even, headless = self.model_of(80), self.model_of(64), self.model_of(80, **{"llama.nextn_predict_layers": 0})
        for word in ("-ctkd", "--cache_type_v_draft"):
            for given in ({"extra_argv": ["-b", "1024", word, "q8_0"]}, {"config_patch": {"llama": {"llama-vulkan": {"extra_args": [word, "q8_0"]}}}}):
                with self.subTest(word=word, given=given):
                    with self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': %s q8_0" % word + self.CANNOT):
                        self.check(self.spec(model_id=odd, **given))
                    for model_id in (even, headless):  # nothing of a headless model drafts here, and a drafter of its own file has its own heads
                        self.check(self.spec(model_id=model_id, **given))
        self.check(self.spec(model_id=odd, extra_argv=["-ctkd", "f16", "-ctvd", "bf16"]))

    def test_the_type_of_an_arm_that_asks_for_none_is_the_one_of_its_model(self):
        self.config_["llama"]["llama-vulkan"]["kv_type"] = "q4_0"
        for head, flags_of in ((64, ["-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"]), (80, [])):
            with self.subTest(head=head):
                argv = arms._plan_launch(self.spec(model_id=self.model_of(head)), os.path.join(self.out, "a1"), self.config_, self.root, None).argv
                after = argv[argv.index("-c") + 2:]
                self.assertEqual(after[:after.index("--spec-type")], flags_of)
                self.assertEqual("-ctkd" in after, head == 64)

    def test_what_depends_on_the_memory_left_now_refuses_unless_the_memory_is_not_judged(self):
        self.short_of_memory()
        with self.assertRaisesRegex(arms.ArmError, "llama-vulkan cannot run .*: .* of weights do not fit"):
            self.check()
        self.assertEqual(self.check(memory=False)[3]["eligible"], False)  # what the arm decides again, after the GPU was reserved
        with self.assertRaisesRegex(arms.ArmError, "llama-hip cannot run .*llama-hip is not built"):
            self.check(self.spec(engine="llama-hip"), memory=False)  # a fact that stands whatever the memory is

    def test_a_context_past_the_trained_length_is_refused_when_the_memory_is_not_judged_too(self):
        descriptor = classify.classify(fixtures.small_gguf(self.work, "trained.gguf", **{"general.file_type": 7, "llama.context_length": CONTEXT}))
        Registry(os.path.join(self.work, "data")).add(descriptor)
        at, past = (self.spec(model_id=descriptor["id"], options={"max_context": context}) for context in (CONTEXT, 2 * CONTEXT))
        self.assertEqual(self.check(at, memory=False)[2], {"max_context": CONTEXT})
        said = "llama-vulkan cannot run .*: max_context 16384 does not fit: 16384 tokens are wanted and 8192 is the most llama-vulkan serves here: the model's trained length$"
        with self.assertRaisesRegex(arms.ArmError, said):
            self.check(past, memory=False)
        self.short_of_memory()  # and when the row cannot run for the memory left now, which is not judged
        self.assertEqual(self.check(at, memory=False)[3]["runnable"], False)
        with self.assertRaisesRegex(arms.ArmError, said):
            self.check(past, memory=False)

    def test_the_arm_refuses_by_the_memory_when_it_starts(self):
        self.short_of_memory()
        with self.assertRaisesRegex(arms.ArmError, "llama-vulkan cannot run .*: .* of weights do not fit"):
            self.run_arm()


class CardRoomTest(ArmsBase):
    """An arm that has its room only without what other programs hold of the card and do not use: that is moved off first, as before a start of the launcher's (`firemine.cardroom`), and the arm is planned again."""

    MADE = {"done": True, "before_mib": 1200, "after_mib": 100, "seconds": 3.1, "ended": "what is left is in use"}

    def setUp(self):
        super().setUp()
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (4000 << 20))
        self.write_meminfo(avail_kb=8 * 1024 * 1024)  # no room for the weights there: they are on the card or nowhere
        self.used(1200)
        self.left, self.made = 100, []

        def make(room, pci):
            self.made.append((room.root, pci))
            self.used(self.left)
            return self.MADE

        held = lambda *args: [{"name": "cosmic-comp", "vram_mib": self.held}]  # noqa: E731
        for where, name, stand_in in ((hardware, "card_holders", held), (arms.cardroom.Room, "make", make)):
            patch = mock.patch.object(where, name, stand_in)
            patch.start()
            self.addCleanup(patch.stop)

    def used(self, mib):
        self.held = mib
        self.put("sys/class/drm/card1/device/mem_info_vram_used", "%d\n" % (mib << 20))

    def test_the_room_is_made_before_the_arm_is_planned_for_good(self):
        result = self.run_arm()
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual((self.made, result["card_room"], result["vram_before"]), ([(self.root, hardware.probe(self.root)["gpus"][0]["pci"])], self.MADE, 100 << 20))
        self.assertIn("arm a1: room on the card: 1200 MiB in use before, 100 after, in 3.1 s (what is left is in use)", self.notes)

    def test_an_arm_that_has_its_room_touches_nothing(self):
        self.used(100)
        self.assertEqual((self.run_arm()["card_room"], self.made), (None, []))

    def test_what_is_in_use_refuses_the_arm(self):
        self.left = 1200
        with self.assertRaisesRegex(arms.ArmError, "other programs use 1200 MiB of the card .*what they did not use was moved to the PC's memory"):
            self.run_arm()
        self.assertEqual(len(self.made), 1)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))

    def test_a_card_that_does_not_answer_is_the_machines_fault(self):
        with mock.patch.object(arms.cardroom.Room, "make", side_effect=arms.cardroom.Stuck("process 4242 hangs in the driver")), self.assertRaisesRegex(gate.GateError, arms.CARD_STUCK):
            self.run_arm()
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "state")))

    def test_the_plan_of_a_series_counts_the_room_as_the_arm_does(self):
        config = self.config(self.fake_llama())
        with mock.patch.object(phases.launcher, "engine_pid", return_value=None):
            reading, _ = phases._planning_machine(config, self.root)
        self.assertEqual(reading["gpus"][0]["movable_mib"], 1200)
        arms.check_arm(firemine_cli.local_app(config), self.spec(), reading)
        with self.assertRaises(arms.ArmError):
            arms.check_arm(firemine_cli.local_app(config), self.spec(), hardware.probe(self.root))
        self.assertEqual(self.made, [])


class RequestTest(ArmsBase):
    """The requests an arm sends, and what it makes of the engine's own timing lines."""

    def logged(self, tag: str, name: str = "a1"):
        """The JSON after `tag` on the first line of the arm's engine.log that starts with it."""
        with open(os.path.join(self.out, name, "engine.log"), encoding="utf-8") as stream:
            return next(json.loads(line[len(tag) + 1:]) for line in stream if line.startswith(tag + " "))

    def test_env_and_extra_argv_reach_the_process_and_the_record(self):
        spec = self.spec(extra_argv=["--flag-a", "1"], env={"OVERGEAR_X": "7", "GGML_VK_ALLOW_GRAPHICS_QUEUE": None})
        config = self.timing_config()
        config["llama"]["llama-vulkan"]["env"] = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "KEPT": "yes"}
        with mock.patch.dict(os.environ, {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}):
            result = self.run_arm(spec, config=config)
        self.assertIsNone(result["failed"])
        self.assertEqual(result["argv"][-2:], ["--flag-a", "1"])
        self.assertEqual(self.logged("ARGV")[-2:], ["--flag-a", "1"])  # the process got them, last
        self.assertEqual(self.logged("ENV"), {"GGML_VK_ALLOW_GRAPHICS_QUEUE": None, "KEPT": "yes", "OVERGEAR_X": "7"})
        self.assertEqual(result["env_set"]["OVERGEAR_X"], "7")
        self.assertIsNone(result["env_set"]["GGML_VK_ALLOW_GRAPHICS_QUEUE"])  # a removal is recorded as the launcher records it
        self.assertEqual(result["env_set"]["KEPT"], "yes")

    def test_each_request_records_where_in_the_engines_log_its_lines_were_read(self):
        with self.once_the_engine_has_printed():
            result = self.run_arm(self.spec(), self.rules(runs=2, warmup=1), self.timing_config("--lag", "0.15"))
        with open(os.path.join(self.out, "a1", "engine.log"), "rb") as stream:
            data = stream.read()
        end = 0
        for record in result["requests"]:
            first, last = record["log_spans"]["engine.log"]
            self.assertGreaterEqual(first, end)  # in order, none read twice
            end = last
            self.assertEqual(logs.parse("llama-vulkan", data[first:last].decode("utf-8"))["eval_tok_s"], record["engine"]["eval_tok_s"])
        self.assertEqual(logs.parse("llama-vulkan", data[:end].decode("utf-8"))["requests"], 3)

    def test_each_request_gets_the_timing_the_engine_printed_for_it(self):
        # the engine prints its timing 0.15 s after the last chunk: the arm waits for its log before it reads it
        with self.once_the_engine_has_printed():
            result = self.run_arm(self.spec(), self.rules(runs=2, warmup=1), self.timing_config("--lag", "0.15"))
        self.assertIsNone(result["failed"])
        self.assertEqual([r["engine"]["eval_tok_s"] for r in result["requests"]], [10.0, 20.0, 30.0])
        self.assertEqual(result["requests"][1]["engine"]["draft_acceptance"], 0.5)
        self.assertEqual(result["requests"][0]["engine"]["requests"], 1)

    def test_greedy_requests_send_temperature_zero_and_the_thinking_flag(self):
        result = self.run_arm(self.spec(workloads=["w1", "w2"]), self.rules(runs=1, warmup=0), self.timing_config())
        self.assertIsNone(result["failed"])
        w1, w2 = self.bodies()
        self.assertEqual(w1["temperature"], 0)
        self.assertNotIn("chat_template_kwargs", w1)  # the model's default
        self.assertNotIn("reasoning_effort", w1)
        self.assertEqual(w2["temperature"], 0)
        self.assertEqual(w2["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", w2)  # llama.cpp gets the template flag only; Strata's server also this, see StrataArmTest
        self.assertEqual((w1["max_tokens"], w2["max_tokens"]), (128, 256))
        self.assertTrue(w1["stream"] and w1["stream_options"] == {"include_usage": True})
        self.assertEqual(w1["model"], "timing-model")  # the name the engine serves

    # ---- thinking: what the request says is what the template can do

    def test_a_template_that_has_no_switch_gets_no_switch_and_the_arm_says_that_its_workloads_ran_with_thinking_on(self):
        """07, finding 2: Mistral 5 Nano's template (`reasoning_effort` low, high, max and no `enable_thinking`) ignores `enable_thinking`: u2, u5, w2, w5, w4 and x3 decode the
        thoughts of the model whatever the request says. The request carries what the template can turn off, which is nothing, and the record says so."""
        spec = self.spec(model_id=self.model_with_template("nemochonk.jinja"), workloads=["w1", "w2"])
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), self.timing_config())
        self.assertIsNone(result["failed"])
        w1, w2 = self.bodies()
        self.assertNotIn("chat_template_kwargs", w1)  # the model's default
        self.assertNotIn("chat_template_kwargs", w2)  # asked for thinking off: the template has no switch, and a key that it does not read would only look as if it had done something
        self.assertEqual(result["thinking"], {"mode": "forced", "off": None, "asked_off": ["w2"], "ran_with_thinking": True, "efforts": ["low", "high", "max"]})
        self.assertTrue(any("has no switch for thinking: w2 ask for it off, and run with it ON" in note for note in self.notes), self.notes)

    def test_a_template_with_a_switch_gets_the_switch_the_template_has(self):
        spec = self.spec(model_id=self.model_with_template("qwen4.jinja"), workloads=["w1", "w2"])
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), self.timing_config())
        w1, w2 = self.bodies()
        self.assertNotIn("chat_template_kwargs", w1)
        self.assertEqual(w2["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(result["thinking"], {"mode": "off", "off": {"enable_thinking": False}, "asked_off": ["w2"], "ran_with_thinking": False, "efforts": ["xhigh", "high", "low", "off"]})

    def test_a_template_whose_only_switch_is_the_effort_is_asked_for_that_effort(self):
        """A `reasoning_effort` that takes `none` is the template's own way of turning thinking off, and `enable_thinking` is not read by it."""
        template = "{% if reasoning_effort is defined %}{% set efforts = ['none', 'low', 'high'] %}{{ reasoning_effort }}{% endif %}<think></think>"
        path = fixtures.small_gguf(self.work, "effort.gguf", **{"general.file_type": 7, "tokenizer.chat_template": template})
        descriptor = classify.classify(path)
        Registry(os.path.join(self.work, "data")).add(descriptor)
        result = self.run_arm(self.spec(model_id=descriptor["id"], workloads=["w2"]), self.rules(runs=1, warmup=0), self.timing_config())
        self.assertEqual(self.bodies()[0]["chat_template_kwargs"], {"reasoning_effort": "none"})
        self.assertEqual(result["thinking"]["off"], {"reasoning_effort": "none"})
        self.assertFalse(result["thinking"]["ran_with_thinking"])

    def test_a_template_that_says_nothing_about_thinking_is_sent_the_flag_as_the_benchmarks_always_sent_it(self):
        result = self.run_arm(self.spec(workloads=["w2"]), self.rules(runs=1, warmup=0), self.timing_config())  # the model of these tests has no template
        self.assertEqual(self.bodies()[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(result["thinking"], {"mode": "none", "off": None, "asked_off": ["w2"], "ran_with_thinking": False, "efforts": []})

    def test_an_arm_that_asks_for_no_thinking_off_has_no_claim_to_break(self):
        result = self.run_arm(self.spec(model_id=self.model_with_template("nemochonk.jinja"), workloads=["w1"]), self.rules(runs=1, warmup=0), self.timing_config())
        self.assertEqual(result["thinking"], {"mode": "forced", "off": None, "asked_off": [], "ran_with_thinking": False, "efforts": ["low", "high", "max"]})

    def test_the_probe_of_a_model_with_no_switch_sends_none_either(self):
        spec = self.spec(model_id=self.model_with_template("nemochonk.jinja"), workloads=["x3"])
        self.run_arm(spec, self.rules(runs=1, warmup=0), self.timing_config())
        self.assertTrue(all("chat_template_kwargs" not in body for body in self.bodies()))

    def test_a_strata_arm_records_what_its_requests_asked_for_and_that_its_server_turned_thinking_off_and_keeps_its_flags(self):
        """The review of 2026-12-19 (M2): a Strata arm recorded `null`, and a table that put strata-nemochonk (thinking off by its server) beside llama-next (the forced
        template of Nano: it reasons first) did not say that they ran different work. The record is the one of `thinking_record`, `mode` `server`."""
        self.assertIsNone(arms._new_result(self.spec(engine="strata-q4"), {}, [], {}, None, False)["thinking"])  # an arm that has not begun
        planned = [workloads.Request("w2", "p", 256, False, True), workloads.Request("u2", "p", 256, False, True), workloads.Request("cc", "p", 256, None, True)]
        path = fixtures.small_gguf(self.work, "words.gguf", **{"tokenizer.chat_template": fixtures.chat_template("nemochonk")})
        record = arms.strata_thinking_record(path, planned)
        self.assertEqual(record, {"mode": "server", "off": {"enable_thinking": False}, "asked_off": ["u2", "w2"], "ran_with_thinking": False, "efforts": ["low", "high", "max"]})
        body = arms._request_body("m", planned[0], False, None, "strata", record)
        self.assertEqual((body["chat_template_kwargs"], body["reasoning_effort"]), ({"enable_thinking": False}, "off"))  # the same body as with no record
        self.assertEqual(body, arms._request_body("m", planned[0], False, None, "strata"))
        self.assertEqual(arms.thinking_kwargs(True, record), {"enable_thinking": True})
        self.assertIsNone(arms.thinking_kwargs(None, record))

    def test_thinking_kwargs_is_the_one_rule(self):
        forced = {"mode": "forced", "off": None, "asked_off": [], "ran_with_thinking": False}
        off = {"mode": "off", "off": {"reasoning_effort": "none"}, "asked_off": [], "ran_with_thinking": False}
        self.assertIsNone(arms.thinking_kwargs(None, forced))
        self.assertEqual(arms.thinking_kwargs(True, forced), {"enable_thinking": True})
        self.assertIsNone(arms.thinking_kwargs(False, forced))
        self.assertEqual(arms.thinking_kwargs(False, off), {"reasoning_effort": "none"})
        self.assertEqual(arms.thinking_kwargs(False, None), {"enable_thinking": False})

    def test_sampled_requests_send_no_sampling_parameters(self):
        result = self.run_arm(self.spec(workloads=["w2"], sampled=True), self.rules(runs=1, warmup=0), self.timing_config())
        self.assertIsNone(result["failed"])
        (body,) = self.bodies()
        for key in ("temperature", "top_p", "top_k", "presence_penalty"):
            self.assertNotIn(key, body)  # the engine applies the model card's own settings

    def test_a_sampled_request_names_its_seed_and_a_greedy_one_does_not(self):
        """Every arm of 2026-12 was greedy, and a drafter accepts 6 % more drafts greedy than at the user's temperature: a sampled arm exists to measure
        that, and it asks every engine the same question, a seed that is a function of the prompt (an arm that left it out would be sampling its own dice)."""
        for sampled in (False, True):
            result = self.run_arm(self.spec(name="s%d" % sampled, workloads=["u2"], sampled=sampled), self.rules(runs=1, warmup=0), self.timing_config())
            self.assertIsNone(result["failed"])
        greedy, sampled_again = self.bodies("s0"), self.bodies("s1")
        self.assertTrue(all("seed" not in body and body["temperature"] == 0 for body in greedy))
        seeds = [body["seed"] for body in sampled_again]
        self.assertEqual(len(set(seeds)), 10)  # one for each prompt of the rotation
        self.assertEqual(seeds, [workloads.sampling_seed(request) for request in workloads.plan_requests(["u2"], 1, 0, 1)])
        self.assertTrue(all(isinstance(seed, int) and seed > 0 for seed in seeds))  # Strata takes a seed of 0 or less for none

    def test_a_rotation_is_warmed_up_by_the_arm_and_the_warm_up_is_not_timed(self):
        """The first request of a rotation ran on an expert cache that had not adapted to its kind of text (strata-q4: 15 to 21 % under the median of the arm): the
        arm sends a prompt of the same kind first, which is not in the rotation, and never times it."""
        result = self.run_arm(self.spec(workloads=["u2", "u5"]), self.rules(runs=1, warmup=1), self.timing_config())
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([(r["workload"], r["timed"]) for r in result["requests"]], [("u2", False)] + [("u2", True)] * 10 + [("u5", False)] + [("u5", True)] * 10)
        sums = workloads._sums()
        self.assertEqual(result["requests"][0]["prompt_sha"], sums["italiano.txt"])
        self.assertEqual(result["requests"][11]["prompt_sha"], sums["code.txt"])
        self.assertEqual({w: s["n"] for w, s in result["summary"].items()}, {"u2": 10, "u5": 10})

    def test_draft_route_names_a_drafter_per_workload(self):
        spec = self.spec(workloads=["w1", "w2"], draft_route={"w1": "dflash2"})
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), self.timing_config())
        w1, w2 = self.bodies()
        self.assertEqual(w1["strata_tune"], {"draft": "dflash2"})
        self.assertNotIn("strata_tune", w2)
        self.assertEqual([r["draft"] for r in result["requests"]], ["dflash2", None])

    def test_summary_is_per_workload_over_the_timed_requests(self):
        result = self.run_arm(self.spec(workloads=["w1", "w2"]), self.rules(runs=3, warmup=1), self.timing_config())
        self.assertEqual({w: s["n"] for w, s in result["summary"].items()}, {"w1": 3, "w2": 3})
        self.assertEqual(len(result["requests"]), 8)

    def test_a_stream_that_stalls_fails_the_arm_after_the_stall_limit_and_says_so(self):
        """`REQUEST_TIMEOUT_S` (an hour) was the socket timeout of every read of a stream: a hung GPU held the lock and the reservation for an hour a request, where the longest
        time to the first token in 7,816 requests is 186 s. The limit is a rule of the series, `request_stall_s`, and 600 s by default."""
        self.assertEqual(rules_module.DEFAULTS["request_stall_s"], 600)
        started = time.monotonic()
        result = self.run_arm(self.spec(), self.rules(request_stall_s=0.3), self.timing_config("--chunks", "6", "--delay", "1.5"))
        self.assertLess(time.monotonic() - started, rules_module.DEFAULTS["request_stall_s"])
        self.assertRegex(result["failed"], r"^request 1 of 3 \(w2\) failed: the engine sent nothing for 0\.3 s \(the stall limit of a streamed request\)$")
        self.assertEngineGone(result)

    def test_the_limit_is_read_from_the_rules_of_the_series_which_always_have_it(self):
        """The key is always in the frozen rules (`rules.check` gives a series that was frozen before it the default), so `run_arm` reads it and keeps no limit of its own."""
        self.assertFalse(hasattr(arms, "REQUEST_STALL_S"))
        rules = self.rules()
        rules.pop("request_stall_s")
        with self.assertRaises(KeyError):
            self.run_arm(self.spec(), rules, self.timing_config())

    def test_a_slow_stream_that_keeps_sending_is_not_a_stall(self):
        result = self.run_arm(self.spec(), self.rules(request_stall_s=0.5, runs=1, warmup=0), self.timing_config("--chunks", "6", "--delay", "0.1"))
        self.assertIsNone(result["failed"], result["failed"])  # 6 chunks a tenth of a second apart take longer than 0.5 s in all, and each wait is shorter

    def test_a_timed_request_with_no_decode_speed_fails_the_arm(self):
        result = self.run_arm(self.spec(), self.rules(), self.timing_config("--chunks", "1"))
        self.assertIn("no decode speed", result["failed"])


class MessagesRequestTest(ArmsBase):
    """The brain's workload, `cc`: whole Claude Code requests frozen in the lab, posted to the engine's /v1/messages and timed as every other request is."""

    def setUp(self):
        super().setUp()
        self.lab = os.path.join(self.work, "lab")
        patch = mock.patch.object(paths, "lab_root", return_value=self.lab)
        patch.start()
        self.addCleanup(patch.stop)
        self.system = [{"type": "text", "text": "You are an agent.", "cache_control": {"type": "ephemeral"}}]
        self.texts = {}
        for name, task in (("01.json", "Write the function."), ("02.json", "Now fix its test.")):
            self.texts[name] = json.dumps({"model": "brain-model", "max_tokens": 32000, "system": self.system, "tools": [{"name": "Read"}],
                                           "thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "high"},
                                           "messages": [{"role": "user", "content": [{"type": "text", "text": task}]},
                                                        {"role": "assistant", "content": [{"type": "text", "text": "Reading."}]},
                                                        {"role": "user", "content": [{"type": "text", "text": "Go on."}]}]})
        self.freeze(self.texts)

    def freeze(self, bodies: dict) -> None:
        freeze_requests(self.lab, bodies)

    def frozen(self, effort: str, word: str) -> str:
        """The first body as a session that asked for `effort` left it when it was frozen with `word`, the one of another model's template, as those of `cc` were (`high` as `xhigh`)."""
        return json.dumps({**json.loads(self.texts["01.json"]), "output_config": {"effort": effort}, "chat_template_kwargs": {"reasoning_effort": word}})

    def posted(self, name: str = "a1") -> list:
        """The bodies the timing engine received on /v1/messages, in order."""
        with open(os.path.join(self.out, name, "engine.log"), encoding="utf-8") as stream:
            return [json.loads(line[len("MESSAGES "):]) for line in stream if line.startswith("MESSAGES ")]

    def test_arm_posts_messages_and_times_them(self):
        spec = self.spec(workloads=["cc"])
        result = self.run_arm(spec, self.rules(runs=2, warmup=1), self.timing_config("--chunks", "6", "--prompt-tokens", "2000"))
        self.assertIsNone(result["failed"], result["failed"])
        # every body once, in file order, the first `warmup` of them untimed (the engine has not adapted to the session yet), whatever `runs` says
        self.assertEqual([(r["workload"], r["timed"]) for r in result["requests"]], [("cc", False), ("cc", True)])
        self.assertEqual([r["prompt_sha"] for r in result["requests"]], [hashlib.sha256(self.texts[name].encode("utf-8")).hexdigest() for name in sorted(self.texts)])
        self.assertEqual(self.bodies(), [])  # none went to /v1/chat/completions
        first, second = self.posted()
        for body, name in ((first, "01.json"), (second, "02.json")):
            frozen = json.loads(self.texts[name])
            self.assertEqual((body["max_tokens"], body["temperature"], body["stream"], body["model"]), (1024, 0, True, "timing-model"))
            for key in ("system", "tools", "thinking", "output_config", "messages"):
                self.assertEqual(body[key], frozen[key], key)  # the session's own, untouched
            self.assertEqual(set(body) - set(frozen), {"temperature", "stream"})
        # the decode speed is the engine's own figure for the request (10 and 20 tok/s from the timing engine's lines), not the stream's (about 50: 5 gaps
        # of 0.02 s); the tokens and the time to the first delta are the stream's
        for record in result["requests"]:
            self.assertEqual(record["completion_tokens"], 6)
            self.assertGreater(record["ttft_ms"], 0)
        self.assertEqual([(r["decode_tok_s"], r["decode_source"]) for r in result["requests"]], [(10.0, "engine"), (20.0, "engine")])
        # the engine's own lines of each request, as for the other workloads, and the prompt reading read from them
        self.assertEqual([r["engine"]["eval_tok_s"] for r in result["requests"]], [10.0, 20.0])
        self.assertEqual({r["engine"]["requests"] for r in result["requests"]}, {1})
        self.assertEqual(result["summary"]["cc"]["n"], 1)  # the warm-up is not in the median
        self.assertEqual(result["summary"]["cc"]["median"], 20.0)
        reading = seriesresult.prompt_reading(result)["cc"]
        self.assertEqual((reading["n"], reading["tokens"], reading["engine_median"]), (2, 2000, 40.0))  # the client's figure, and the engine's own beside it
        self.assertGreater(reading["median"], 0)
        self.assertEngineGone(result)

    def test_a_sampled_arm_sends_no_temperature_and_a_draft_route_goes_in_strata_tune(self):
        spec = self.spec(workloads=["cc"], sampled=True, draft_route={"cc": "dflash2"})
        result = self.run_arm(spec, self.rules(), self.timing_config())
        self.assertIsNone(result["failed"], result["failed"])
        seeds = []
        for body, request in zip(self.posted(), workloads.plan_requests(["cc"], 1, 0, 1)):
            self.assertNotIn("temperature", body)  # Claude Code sends none: the engine's own card applies, as for the user
            self.assertEqual(body["seed"], workloads.sampling_seed(request))  # the same on every arm
            seeds.append(body["seed"])
            self.assertEqual(body["strata_tune"], {"draft": "dflash2"})
        self.assertEqual(len(set(seeds)), 2)
        self.assertEqual([r["draft"] for r in result["requests"]], ["dflash2", "dflash2"])

    def test_a_frozen_request_asks_with_the_words_of_the_model_that_is_measured(self):
        """A template may raise an exception for a word of another one. The arm asks for what the session asked for, in the words of the template in the header of the file that it measures and in both
        places that an engine reads, as the launcher's proxy does; a template that lists no words gets no key, and the session's own word stays where Claude Code wrote it."""
        self.freeze({"01.json": self.frozen("high", "xhigh"), "02.json": self.frozen("max", "xhigh")})
        for template, words in (("nemochonk", ["high", "max"]), ("muse-glimmer", ["high", "xhigh"]), ("qwen35", None)):
            with self.subTest(template=template):
                result = self.run_arm(self.spec(name=template, model_id=self.model_with_template(template + ".jinja"), workloads=["cc"]), self.rules(), self.timing_config())
                self.assertIsNone(result["failed"], result["failed"])
                posted = self.posted(template)
                self.assertEqual([body["output_config"] for body in posted], [{"effort": word} for word in words or ["high", "max"]])
                self.assertEqual([body.get("chat_template_kwargs", "no key") for body in posted], [{"reasoning_effort": word} for word in words] if words else ["no key"] * 2)

    def test_the_arm_says_which_word_it_sent(self):
        self.freeze({"01.json": self.frozen("high", "xhigh"), "02.json": self.frozen("max", "xhigh")})
        result = self.run_arm(self.spec(model_id=self.model_with_template("muse-glimmer.jinja"), workloads=["w1", "cc"]), self.rules(runs=1, warmup=0), self.timing_config())
        self.assertEqual(result["thinking"]["efforts"], ["low", "medium", "high", "xhigh"])
        self.assertEqual([record.get("effort", "not said") for record in result["requests"]], ["not said", "high", "xhigh"])  # a prompt of the repository asks for no effort
        self.assertEqual(arms.effort_sent(result), {"cc": "high/xhigh"})
        result = self.run_arm(self.spec(name="silent", workloads=["cc"]), self.rules(), self.timing_config())  # the model of these tests has no template
        self.assertEqual(([record["effort"] for record in result["requests"]], arms.effort_sent(result)), ([None, None], {"cc": "high/max"}))  # sent as the bodies have them

    def test_a_record_of_before_has_the_word_of_its_frozen_body(self):
        """An arm that ran before its requests had an `effort`. The engine was asked for the `output_config.effort` of the body, whatever the key beside it said: the pinned llama.cpp puts the one over the
        other, and Strata's server reads no other."""
        self.freeze({"01.json": self.frozen("high", "xhigh")})
        with open(os.path.join(self.lab, "workloads", "cc", "01.json"), "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        record = {"workload": "cc", "prompt_sha": digest}
        self.assertEqual(arms.effort_sent({"requests": [{"workload": "u2", "prompt_sha": "x"}, record, record]}), {"cc": "high"})
        for unknown in ([], [{"workload": "u2", "prompt_sha": digest}], [{"workload": "cc", "prompt_sha": "of a body that is not in the lab"}], [{"workload": "ccn", "prompt_sha": digest}]):
            self.assertEqual(arms.effort_sent({"requests": unknown}), {}, unknown)
        self.assertEqual(arms.effort_sent({"name": "a plan, which has no requests"}), {})

    def test_another_workload_of_the_arm_still_goes_to_chat_completions(self):
        result = self.run_arm(self.spec(workloads=["w1", "cc"]), self.rules(runs=1, warmup=0), self.timing_config())
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([r["workload"] for r in result["requests"]], ["w1", "cc", "cc"])
        self.assertEqual(len(self.bodies()), 1)
        self.assertEqual(len(self.posted()), 2)
        self.assertEqual([r["engine"]["eval_tok_s"] for r in result["requests"]], [10.0, 20.0, 30.0])  # one count for both routes: the engine's lines follow its requests
        self.assertEqual([r["decode_source"] for r in result["requests"]], ["stream", "engine", "engine"])  # a chat request keeps the stream's figure
        self.assertNotEqual(result["requests"][0]["decode_tok_s"], 10.0)

    def settled(self, *engine_args: str) -> dict:
        """An arm of `cc` whose engine has printed its timing lines when each answer ends."""
        return self.run_arm(self.spec(workloads=["cc"]), self.rules(), self.timing_config(*engine_args))

    def test_an_answer_of_one_delta_takes_the_engines_own_figure(self):
        """A whole tool call may arrive as one delta: the stream has no speed of it, the engine's log has."""
        result = self.settled("--chunks", "1")
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([(r["decode_tok_s"], r["decode_source"], r["completion_tokens"]) for r in result["requests"]],
                         [(10.0, "engine", 1), (20.0, "engine", 1)])

    def test_a_short_answer_takes_the_engines_figure_not_the_streams_inflated_one(self):
        """Two deltas 1 ms apart: the stream would say (2 - 1) / 0.001 s, about a thousand tok/s, for a tool call whose name and markup tokens are in the count
        and not in the span; the engine's own line says what it decoded."""
        result = self.settled("--chunks", "2", "--delay", "0.001")
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([(r["decode_tok_s"], r["decode_source"]) for r in result["requests"]], [(10.0, "engine"), (20.0, "engine")])

    def test_without_a_figure_of_the_engine_the_request_has_no_speed_and_the_stream_is_not_asked(self):
        """The brain's workload takes the engine's figure only: the stream's (5 gaps of 0.02 s: 50 tok/s) is another measure, and a series that mixed the two
        across its arms would compare them. A request with no engine figure has `decode_tok_s` and `decode_source` null, and the arm goes on."""
        result = self.settled("--no-timing")
        self.assertIsNone(result["failed"], result["failed"])
        for record in result["requests"]:
            self.assertEqual((record["decode_tok_s"], record["decode_source"], record["completion_tokens"]), (None, None, 6))
            self.assertGreater(record["ttft_ms"], 0)  # what the stream does measure is still there
            self.assertEqual(record["engine"]["requests"], 0)
        self.assertEqual(result["summary"], {})

    def test_a_late_line_of_one_request_is_not_the_figure_of_the_next(self):
        """The engine prints the lines of an answer later than the arm waits for them, with the next answer: the first request's window is empty, and the second's holds
        the first's line alone, which is a figure of exactly one request that decoded as many tokens (both say 6). It is not the second request's: neither
        request has a figure (the stream's is not put in its place)."""
        result = self.run_arm(self.spec(workloads=["cc"]), self.rules(), self.timing_config("--late"))
        self.assertIsNone(result["failed"], result["failed"])
        first, second = result["requests"]
        self.assertEqual((first["engine"]["requests"], second["engine"]["requests"], second["engine"]["eval_tok_s"]), (0, 1, 10.0))  # the late line, in the next window
        for record in (first, second):
            self.assertEqual((record["decode_tok_s"], record["decode_source"]), (None, None))  # not 10.0 or 20.0, and not the stream's

    def test_a_late_line_of_a_request_that_decoded_other_tokens_is_no_figure_either(self):
        """The engine's line says 7 tokens for an answer of 6: whatever request it is the line of, it is not this one's."""
        result = self.settled("--eval-tokens", "7")
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([(r["engine"]["eval_tokens"], r["decode_tok_s"], r["decode_source"]) for r in result["requests"]], [(7, None, None), (7, None, None)])

    def test_an_answer_of_one_delta_with_no_figure_at_all_has_no_decode_speed_and_the_arm_goes_on(self):
        """Neither the engine nor the stream can say: `decode_tok_s` is null, and the other requests' figures stand (a chat request of one token fails the arm)."""
        result = self.settled("--chunks", "1", "--no-timing")
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([(r["decode_tok_s"], r["decode_source"], r["completion_tokens"], r["timed"]) for r in result["requests"]],
                         [(None, None, 1, False), (None, None, 1, True)])  # the first body is the warm-up
        self.assertEqual(result["summary"], {})

    def test_an_error_event_fails_the_arm_naming_the_request(self):
        result = self.run_arm(self.spec(workloads=["cc"]), self.rules(), self.timing_config("--messages-error"))
        self.assertRegex(result["failed"], r"^request 1 of 2 \(cc 01\.json\) failed: the engine sent an error: the engine is busy")
        self.assertEqual(result["requests"], [])
        self.assertEngineGone(result)

    def test_an_engine_that_dies_during_a_messages_request_fails_the_arm_with_its_exit(self):
        result = self.run_arm(self.spec(workloads=["cc"]), self.rules(), self.timing_config("--die-mid-request"))
        self.assertRegex(result["failed"], r"^engine exited with code 3 during request 1 of 2 \(cc 01\.json\)")
        self.assertEngineGone(result)

    def test_a_changed_body_refuses_the_arm_before_the_engine_starts(self):
        with open(os.path.join(self.lab, "workloads", "cc", "02.json"), "a", encoding="utf-8") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(arms.ArmError, "workload cc: 02.json differs from SHA256SUMS"):
            self.run_arm(self.spec(workloads=["cc"]), self.rules(), self.timing_config())
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))  # nothing started

    def test_a_series_that_names_a_workload_that_is_not_frozen_is_refused_when_it_is_made(self):
        arms.check_spec(self.spec(workloads=["w1", "cc"]))  # frozen: accepted
        shutil.rmtree(os.path.join(self.lab, "workloads"))
        with self.assertRaisesRegex(arms.ArmError, r"arm 'a1': workload cc is not frozen.*workload freeze cc"):
            arms.check_spec(self.spec(workloads=["w1", "cc"]))
        arms.check_spec(self.spec(workloads=["w1", "w2"]))  # the shipped workloads need no lab

    def strata_arm(self, *engine_args: str, **rules) -> dict:
        """An arm of `cc` on a strata-q4 engine whose fake server prints its timing lines in the engine's own log, the file that the arm
        reads; `engine_args` go to the fake server."""
        fake = helpers.q4_adapter(self.work)
        os.makedirs(os.path.join(self.work, "qwen4"))
        model = helpers.q4_model(os.path.join(self.work, "qwen4"), **{"general.file_type": 12})
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.write_meminfo(avail_kb=56 * 1024 * 1024)
        config = self.config(self.fake_llama())
        config["strata_q4"].update(exe=fake.exe, root=fake.root, python=self.script("python-strata-q4", TIMING_ENGINE, *engine_args))
        spec = self.spec(model_id=model["id"], engine="strata-q4", options={"max_context": 65536}, workloads=["cc"])
        return self.run_arm(spec, self.rules(**rules), config)

    def test_a_request_closed_at_the_thinking_budget_is_one_request_with_the_engines_figure(self):
        """Strata's server cuts the thinking of a `cc` request at 512 tokens and writes a sentence into the answer: the engine's log has two lines for the one
        request, the stream counts the sentence's 18 tokens too, and 41 requests of 33 arms, the longest and slowest 12 % of the tokens, had no figure and were
        left out of every median (a different set in each arm). The figure is the request's tokens over its milliseconds, the same measure as for a request that
        thought less. Here the stream counts 30 tokens: 12 are the engine's, in two passes of 1 s (8 and 4 tokens), and 18 the sentence's."""
        result = self.strata_arm("--chunks", "30", "--wrapup", "18", runs=1, warmup=0)
        self.assertIsNone(result["failed"], result["failed"])
        for record in result["requests"]:
            self.assertEqual((record["completion_tokens"], record["engine"]["requests"], record["engine"]["eval_tokens"]), (30, 1, 12))
            self.assertEqual((record["engine"]["continuations"], record["engine"]["wrapup_tokens"]), (1, 18))
            self.assertEqual((record["decode_tok_s"], record["decode_source"]), (6.0, "engine"))  # 12 tokens in 2000 ms
        self.assertEqual(result["summary"]["cc"]["n"], 2)  # both are in the median

    def test_the_sentence_is_no_free_pass_a_request_whose_tokens_do_not_add_up_has_no_figure(self):
        """The engine's tokens and the sentence's must be the stream's: the fake engine's second line always reads 19 tokens (18 of the sentence), and here it
        generated 13 for a stream of 30, which is 31."""
        result = self.strata_arm("--chunks", "30", "--wrapup", "17", runs=1, warmup=0)
        self.assertIsNone(result["failed"], result["failed"])
        for record in result["requests"]:
            self.assertEqual((record["engine"]["eval_tokens"], record["engine"]["wrapup_tokens"], record["completion_tokens"]), (13, 18, 30))
            self.assertEqual((record["decode_tok_s"], record["decode_source"]), (None, None))

    def test_a_strata_arm_posts_the_same_requests_and_reads_its_own_log(self):
        fake = helpers.q4_adapter(self.work)
        os.makedirs(os.path.join(self.work, "qwen4"))
        model = helpers.q4_model(os.path.join(self.work, "qwen4"), **{"general.file_type": 12})
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.write_meminfo(avail_kb=56 * 1024 * 1024)
        config = self.config(self.fake_llama())
        config["strata_q4"].update(exe=fake.exe, root=fake.root, python=self.script("python-strata-q4", TIMING_ENGINE))
        spec = self.spec(model_id=model["id"], engine="strata-q4", options={"max_context": 65536}, workloads=["cc"])
        result = self.run_arm(spec, self.rules(warmup=0), config)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([r["engine"]["eval_tok_s"] for r in result["requests"]], [10.0, 20.0])
        self.assertEqual([(r["decode_tok_s"], r["decode_source"]) for r in result["requests"]], [(10.0, "engine"), (20.0, "engine")])  # `N generated in X ms (R tok/s)`
        self.assertEqual([r["engine"]["prompt_read"] for r in result["requests"]], [66, 66])  # `strata serve: prompt ... read` lines, read as for every Strata arm
        self.assertEqual(len(self.posted()), 2)
        for body in self.posted():
            self.assertEqual((body["max_tokens"], body["temperature"], body["stream"]), (1024, 0, True))
            self.assertNotIn("reasoning_effort", body)  # Claude Code's own fields are not the chat requests' thinking switch


class ReadTest(ArmsBase):
    """What a request records of the prompt it made the server read: `usage`, what the server's last chunk says (`_chat_usage`, `_messages_usage`), and `read`, the prompt tokens that the
    server read over the wait for the first token (`arms.read_of`), by the client's clock, whatever the engine logs. The case that made it: the first `w4` request of the screen of the
    Nano campaign waited 132,266.38 ms for its first token on a prompt of 89,516 tokens, and the record had no figure of the read, because Strata's server prints none."""

    def test_a_cold_read_is_tokens_over_the_wait_for_the_first_token(self):
        read = arms.read_of({"prompt_tokens": 89516, "cached_tokens": 0}, 132266.38, False)
        self.assertEqual(set(read), {"tokens", "seconds", "tok_s", "source"})
        self.assertEqual((read["tokens"], read["source"]), (89516, "client"))
        self.assertAlmostEqual(read["seconds"], 132.266, places=3)
        self.assertAlmostEqual(read["tok_s"], 676.79, places=2)
        self.assertEqual(arms.read_of({"prompt_tokens": 89516, "cached_tokens": None}, 132266.38, False), read)  # a server that says nothing of the reuse, of a prompt it was not asked before

    def test_reused_tokens_are_not_read(self):
        self.assertIsNone(arms.read_of({"prompt_tokens": 89516, "cached_tokens": 89465}, 1500.0, True))  # 51 tokens: a cache hit, under 1,024
        read = arms.read_of({"prompt_tokens": 31888, "cached_tokens": 21288}, 3686.0, False)  # a request of a session: 10,600 tokens read of 31,888
        self.assertEqual(read["tokens"], 10600)
        self.assertAlmostEqual(read["tok_s"], 10600 / 3.686, places=1)
        self.assertEqual(arms.read_of({"prompt_tokens": 1024, "cached_tokens": 0}, 500.0, False)["tokens"], 1024)  # the threshold is a read
        self.assertIsNone(arms.read_of({"prompt_tokens": 1024, "cached_tokens": 1}, 500.0, False))  # one token under it
        self.assertEqual(arms.COLD_READ_TOKENS, 1024)

    def test_a_repeat_with_no_word_on_reuse_is_no_read(self):
        """Nobody knows what the server reused of a prompt it was asked before: the whole of it is not a read, and neither is a read that nobody can tell from a hit."""
        self.assertIsNone(arms.read_of({"prompt_tokens": 89516, "cached_tokens": None}, 132266.38, True))
        self.assertIsNotNone(arms.read_of({"prompt_tokens": 89516, "cached_tokens": 0}, 132266.38, True))  # the server says it reused nothing: it read it all again

    def test_no_usage_is_no_read(self):
        self.assertIsNone(arms.read_of(None, 132266.38, False))
        self.assertIsNone(arms.read_of({"prompt_tokens": 89516, "cached_tokens": 0}, None, False))  # no first token, no wait
        self.assertIsNone(arms.read_of({"prompt_tokens": 89516, "cached_tokens": 0}, 0.0, False))

    def test_the_usage_of_a_chat_stream_is_the_prompt_and_the_reused_tokens(self):
        usage = {"prompt_tokens": 5000, "completion_tokens": 6, "total_tokens": 5006, "prompt_tokens_details": {"cached_tokens": 4999}}
        self.assertEqual(arms._chat_usage({"choices": [], "usage": usage}), {"prompt_tokens": 5000, "cached_tokens": 4999})
        self.assertEqual(arms._chat_usage({"choices": [], "usage": {"prompt_tokens": 5000, "completion_tokens": 6}}), {"prompt_tokens": 5000, "cached_tokens": None})
        for quiet in ({"choices": [{"index": 0, "delta": {"content": "a"}}]}, {"usage": None}, {"usage": {"completion_tokens": 6}}, {"usage": {"prompt_tokens": "5000"}},
                      {"usage": {"prompt_tokens": True}}, {"usage": []}, {}):
            self.assertEqual(arms._chat_usage(quiet), {}, quiet)
        self.assertEqual(arms._chat_usage({"usage": {"prompt_tokens": 5000, "prompt_tokens_details": {"cached_tokens": "many"}}}), {"prompt_tokens": 5000, "cached_tokens": None})

    def test_the_usage_of_a_messages_stream_is_what_llama_server_and_strata_each_say_in_their_own_words(self):
        """llama-server's `message_start` has `input_tokens` the tokens it read and `cache_read_input_tokens` the tokens it reused; Strata's has the whole prompt in `input_tokens`,
        and its `message_delta` says it again as `input_tokens` 1, `cache_creation_input_tokens` (the rest of what was read) and `cache_read_input_tokens`. In both, the three sum to the
        prompt, and the reused tokens are `cache_read_input_tokens`."""
        llama = arms._messages_usage({"type": "message_start", "message": {"usage": {"cache_read_input_tokens": 21288, "input_tokens": 10600, "output_tokens": 0}}}, {})
        self.assertEqual(arms._prompt_usage(llama), {"prompt_tokens": 31888, "cached_tokens": 21288})
        start = arms._messages_usage({"type": "message_start", "message": {"usage": {"input_tokens": 31888, "output_tokens": 0}}}, {})
        self.assertEqual(arms._prompt_usage(start), {"prompt_tokens": 31888, "cached_tokens": None})  # Strata, before the end: it has said nothing of the reuse yet
        strata = arms._messages_usage({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                       "usage": {"input_tokens": 1, "cache_creation_input_tokens": 10599, "cache_read_input_tokens": 21288, "output_tokens": 77}}, start)
        self.assertEqual(arms._prompt_usage(strata), {"prompt_tokens": 31888, "cached_tokens": 21288})
        self.assertEqual(arms._messages_usage({"type": "message_delta", "delta": {}, "usage": {"output_tokens": 77}}, llama), llama)  # llama-server's delta has the output tokens alone
        self.assertEqual(arms._messages_usage({"type": "ping"}, llama), llama)
        self.assertEqual(arms._prompt_usage({}), {})
        self.assertEqual(arms._prompt_usage({"output_tokens": 3}), {})

    def run_w4(self, *engine_args: str, **kwargs) -> dict:
        return self.run_arm(self.spec(workloads=["w4"]), self.rules(w4_runs=2), self.timing_config("--chunks", "4", *engine_args), **kwargs)

    def test_the_first_w4_request_records_what_the_server_said_it_read_and_the_second_which_reads_the_same_prompt_again_records_no_read(self):
        result = self.run_w4("--prompt-tokens", "5000", "--prompt-cache")
        self.assertIsNone(result["failed"], result["failed"])
        first, second = result["requests"]
        self.assertEqual(first["usage"], {"prompt_tokens": 5000, "cached_tokens": 0})
        self.assertEqual((first["read"]["tokens"], first["read"]["source"]), (5000, "client"))
        self.assertAlmostEqual(first["read"]["tok_s"], 5000 / (first["ttft_ms"] / 1000), delta=first["read"]["tok_s"] * 0.01)  # ttft_ms is rounded to the hundredth of a ms
        self.assertEqual(second["usage"], {"prompt_tokens": 5000, "cached_tokens": 4999})
        self.assertIsNone(second["read"])  # one token read of a prompt that was asked before: a cache hit
        self.assertEqual([record["prompt_sha"] for record in result["requests"]].count(first["prompt_sha"]), 2)

    def test_a_repeat_of_a_server_that_does_not_say_what_it_reused_has_a_usage_and_no_read(self):
        result = self.run_w4("--prompt-tokens", "5000", "--no-cached-field")
        first, second = result["requests"]
        self.assertEqual((first["usage"], second["usage"]), ({"prompt_tokens": 5000, "cached_tokens": None},) * 2)
        self.assertEqual(first["read"]["tokens"], 5000)  # the first time a prompt is asked, nothing of it can have been reused
        self.assertIsNone(second["read"])

    def test_a_server_that_sends_no_usage_leaves_the_request_with_a_null_usage_and_a_null_read_and_the_arm_runs_on(self):
        result = self.run_w4("--prompt-tokens", "5000", "--no-usage")
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([(record["usage"], record["read"]) for record in result["requests"]], [(None, None)] * 2)
        self.assertEqual(result["summary"]["w4"]["n"], 2)

    def test_a_request_that_read_less_than_the_threshold_has_its_usage_and_no_read(self):
        result = self.run_w4("--prompt-tokens", "1023")
        self.assertEqual([(record["usage"]["prompt_tokens"], record["read"]) for record in result["requests"]], [(1023, None)] * 2)

    def test_the_chat_request_asks_for_the_usage_and_the_messages_request_needs_no_flag(self):
        self.run_w4("--prompt-tokens", "5000")
        self.assertEqual(self.bodies()[0]["stream_options"], {"include_usage": True})

    def test_a_messages_request_has_a_usage_and_a_read_too(self):
        lab = os.path.join(self.work, "lab")
        directory = os.path.join(lab, "workloads", "cc")
        os.makedirs(directory)
        body = json.dumps({"model": "brain-model", "max_tokens": 32000, "messages": [{"role": "user", "content": [{"type": "text", "text": "Write the function."}]}]})
        with open(os.path.join(directory, "01.json"), "w", encoding="utf-8") as stream:
            stream.write(body)
        with open(os.path.join(directory, "SHA256SUMS"), "w", encoding="utf-8") as stream:
            stream.write("%s  01.json\n" % hashlib.sha256(body.encode("utf-8")).hexdigest())
        with mock.patch.object(paths, "lab_root", return_value=lab):
            result = self.run_arm(self.spec(workloads=["cc"]), self.rules(runs=1, warmup=0), self.timing_config("--chunks", "4", "--prompt-tokens", "5000"))
        self.assertIsNone(result["failed"], result["failed"])
        record = result["requests"][0]
        self.assertEqual(record["usage"], {"prompt_tokens": 5000, "cached_tokens": 0})  # llama-server's words: 5000 read and 0 reused, in `message_start`
        self.assertEqual((record["read"]["tokens"], record["read"]["source"]), (5000, "client"))


class EngineDecodeTest(unittest.TestCase):
    """`arms._engine_decode(engine, tokens)`: the speed the engine printed for the request, when the lines read are those of exactly one request and say
    that it decoded the tokens the stream says it did (llama.cpp's `eval time` line counts `slot.stats.n_gen` and its `message_delta` `n_decoded`, the same
    number; Strata's `generated` line counts the tokens it emitted, the end token included, and its `output_tokens` counts the tokens it received: no
    difference to allow)."""

    def test_the_figure_of_one_request_that_decoded_the_tokens_the_stream_counted(self):
        self.assertEqual(arms._engine_decode({"requests": 1, "eval_tokens": 40, "eval_tok_s": 101.25}, 40), 101.25)

    def test_the_tokens_of_the_sentence_that_closed_the_thinking_are_the_streams_and_not_the_engines(self):
        """A request cut at the thinking budget: the engine generated 605 tokens in two passes, the server wrote 18 more into the answer, the stream counted 623."""
        engine = {"requests": 1, "eval_tokens": 605, "eval_tok_s": 138.5, "continuations": 1, "wrapup_tokens": 18}
        self.assertEqual(arms._engine_decode(engine, 623), 138.5)
        for counted in (605, 622, 624):
            self.assertIsNone(arms._engine_decode(engine, counted), counted)
        self.assertIsNone(arms._engine_decode({**engine, "wrapup_tokens": True}, 606))  # a flag is no count
        self.assertEqual(arms._engine_decode({"requests": 1, "eval_tokens": 40, "eval_tok_s": 101.25}, 40), 101.25)  # no sentence: as before

    def test_no_figure_when_the_tokens_differ_even_by_one(self):
        """The late line of another request: it says what that request decoded."""
        for counted in (39, 41, 1, 1024):
            self.assertIsNone(arms._engine_decode({"requests": 1, "eval_tokens": counted, "eval_tok_s": 101.25}, 40), counted)

    def test_no_figure_when_the_lines_are_not_one_requests_or_the_engine_gave_none(self):
        for engine in ({"requests": 2, "eval_tokens": 40, "eval_tok_s": 100.0},  # the lines of a request that ended late landed in this one's window: a blend
                       {"requests": 0}, {"requests": 1, "eval_tokens": 40}, {"requests": 1, "eval_tokens": 40, "eval_tok_s": 0.0},
                       {"requests": 1, "eval_tokens": 40, "eval_tok_s": None}, {"requests": 1, "eval_tokens": 40, "eval_tok_s": True},
                       {"requests": 1, "eval_tok_s": 100.0}, {"requests": 1, "eval_tokens": "40", "eval_tok_s": 100.0}, {}):
            self.assertIsNone(arms._engine_decode(engine, 40), engine)


class LinesOwedTest(unittest.TestCase):
    """`arms._lines_owed(owed, lines)`: how many timing lines of the requests so far the engine has still to print, after a request whose window held `lines`."""

    def test_a_line_for_each_request_leaves_nothing_owed(self):
        self.assertEqual(arms._lines_owed(0, 1), 0)

    def test_a_request_with_no_line_is_owed_one(self):
        self.assertEqual(arms._lines_owed(0, 0), 1)
        self.assertEqual(arms._lines_owed(1, 0), 2)

    def test_a_late_line_in_the_next_window_pays_the_old_debt_and_the_new_one_stays(self):
        self.assertEqual(arms._lines_owed(1, 1), 1)  # that one line is the earlier request's: this request's is still to come

    def test_a_window_with_both_lines_pays_both(self):
        self.assertEqual(arms._lines_owed(1, 2), 0)
        self.assertEqual(arms._lines_owed(2, 5), 0)  # never below nothing: an extra line (a request that printed two) is not a credit
        self.assertEqual(arms._lines_owed(0, 2), 0)


class MessagesEventTest(unittest.TestCase):
    """What `arms._messages_event` takes of one event of the streaming /v1/messages: a token, the tokens stated, the end."""

    def test_the_deltas_that_carry_something_are_tokens(self):
        event = lambda delta: {"type": "content_block_delta", "index": 0, "delta": delta}
        self.assertEqual(arms._messages_event(event({"type": "text_delta", "text": "a"})), (True, None, False))
        self.assertEqual(arms._messages_event(event({"type": "thinking_delta", "thinking": "hm"})), (True, None, False))
        self.assertEqual(arms._messages_event(event({"type": "input_json_delta", "partial_json": "{\"path\""})), (True, None, False))
        for empty in ({"type": "text_delta", "text": ""}, {"type": "signature_delta", "signature": "abc"}, {"type": "input_json_delta", "partial_json": ""}, {}):
            self.assertEqual(arms._messages_event(event(empty)), (False, None, False), empty)

    def test_the_end_and_the_tokens(self):
        self.assertEqual(arms._messages_event({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 41}}), (False, 41, True))
        self.assertEqual(arms._messages_event({"type": "message_delta", "delta": {"stop_reason": None}, "usage": {}}), (False, None, False))
        self.assertEqual(arms._messages_event({"type": "message_stop"}), (False, None, True))
        for quiet in ({"type": "ping"}, {"type": "message_start", "message": {"usage": {"output_tokens": 0}}}, {"type": "content_block_start", "index": 0},
                      {"type": "content_block_stop", "index": 0}, {}):
            self.assertEqual(arms._messages_event(quiet), (False, None, False), quiet)

    def test_an_error_event_is_an_error_with_the_engines_words(self):
        with self.assertRaisesRegex(arms._RequestError, "the engine sent an error: out of memory"):
            arms._messages_event({"type": "error", "error": {"type": "api_error", "message": "out of memory"}})
        with self.assertRaisesRegex(arms._RequestError, "the engine sent an error"):
            arms._messages_event({"type": "error"})


class CutStreamTest(unittest.TestCase):
    """What `arms._stream` makes of a chat completion that breaks off after five tokens. The reply is HTTP/1.0 and ends with the connection, as that of Strata's server, so only the stream's own
    words tell an answer that was cut from a short one."""

    def answered(self, *last, first=None) -> dict:
        """`arms._stream` on a server that streams five tokens, then the events `last`, and closes the connection."""
        token = {"choices": [{"index": 0, "delta": {"content": "t"}}]}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in [token] * 5 + list(last):
                    self.wfile.write(("data: %s\n\n" % (event if isinstance(event, str) else json.dumps(event))).encode())

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.handle_request, daemon=True).start()
        return arms._stream(server.server_address[1], {"model": "m", "messages": []}, 30, first=first)

    def test_the_first_token_is_told_once(self):
        told = []
        self.answered("[DONE]", first=lambda: told.append(1))
        self.assertEqual(told, [1])

    def test_a_whole_answer_ends_with_a_finish_reason_or_with_done(self):
        for last in ("[DONE]",), ({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},):
            with self.subTest(last=last):
                self.assertEqual(self.answered(*last)["completion_tokens"], 5)

    def test_an_answer_that_was_cut_is_no_request_of_the_arm(self):
        """Strata's server says that its engine died and then ends the stream with a [DONE]: the five tokens were a timed request, and an engine that died in the last one left a whole arm."""
        with self.assertRaisesRegex(arms._RequestError, r"the stream ended without a finish reason or \[DONE\]"):
            self.answered()  # the server went away
        for last in (({"error": {"type": "server_error", "message": "the engine died"}}, "[DONE]"), ({"error": {"message": "the engine died"}},), ({"error": "the engine died"}, "[DONE]")):
            with self.subTest(last=last), self.assertRaisesRegex(arms._RequestError, "^the engine sent an error: the engine died$"):
                self.answered(*last)


class RepetitionTest(ArmsBase):
    """An engine that loads a model wrongly may stream the same words up to the cap of every answer, at a fine speed: the arm fails with the reason, and its record says how much of each answer
    had already stood in it, never a word of it."""

    LOOP = ("--chunks", "60", "--delay", "0.001", "--loop-text", "zanzibar quokka pangolin axolotl ")

    def cc_lab(self) -> None:
        """A lab of the test's own with two frozen requests of the workload `cc`."""
        lab = os.path.join(self.work, "lab")
        directory = os.path.join(lab, "workloads", "cc")
        os.makedirs(directory)
        sums = []
        for name in ("01.json", "02.json"):
            body = json.dumps({"model": "m", "max_tokens": 32000, "messages": [{"role": "user", "content": "Write " + name}]})
            with open(os.path.join(directory, name), "w", encoding="utf-8") as stream:
                stream.write(body)
            sums.append("%s  %s\n" % (hashlib.sha256(body.encode("utf-8")).hexdigest(), name))
        with open(os.path.join(directory, "SHA256SUMS"), "w", encoding="utf-8") as stream:
            stream.writelines(sums)
        patch = mock.patch.object(paths, "lab_root", return_value=lab)
        patch.start()
        self.addCleanup(patch.stop)

    def circling(self, names: list, *engine_args: str, **spec) -> dict:
        return self.run_arm(self.spec(workloads=names, **spec), self.rules(), self.timing_config(*self.LOOP, *engine_args))

    def test_a_model_that_turns_in_a_circle_fails_its_arm_with_the_reason(self):
        self.cc_lab()
        for number, (names, requests) in enumerate(((["w1", "w2"], 6), (["cc"], 2))):
            with self.subTest(workloads=names):
                result = self.circling(names, name="a%d" % number)
                self.assertEqual(result["failed"], "the model repeats itself without end: 2 of 2 long answers turn in a circle (%s), so its speed is no speed" % ", ".join(names))
                self.assertEqual([request["completion_tokens"] for request in result["requests"]], [60] * requests)  # every request was answered whole: what fails is the arm
                self.assertEngineGone(result)

    def test_thinking_that_turns_in_a_circle_counts_too(self):
        self.cc_lab()
        for number, names in enumerate((["w1", "w2"], ["cc"])):
            with self.subTest(workloads=names):
                result = self.circling(names, "--loop-thinking", name="a%d" % number)
                self.assertRegex(result["failed"] or "", "^the model repeats itself without end: 2 of 2 long answers ")

    def test_the_record_keeps_the_share_and_not_the_text(self):
        self.cc_lab()
        self.circling(["w1", "cc"])
        with open(os.path.join(self.out, "a1", "arm.json"), encoding="utf-8") as stream:
            record = json.load(stream)
        record.pop("log_tail")  # the stand-in prints its own options, and so these words: no engine prints an answer
        self.assertEqual([request["repeat"] for request in record["requests"]], [{"pieces": 240, "share": 0.9822}] * 5)  # 225 runs of 16, and 4 of them are all there is
        for word in self.LOOP[-1].split():
            self.assertNotIn(word, json.dumps(record))

    def test_the_record_names_the_mark_that_the_engine_left_at_the_end_of_an_answer(self):
        result = self.run_arm(self.spec(workloads=["w1"]), self.rules(), self.timing_config("--chunks", "40", "--delay", "0.001", "--loop-text", "Roma.<|im_end|>", "--loop-every", "2"))
        self.assertEqual([request["mark"] for request in result["requests"]], [None, "<|im_end|>"] * (len(result["requests"]) // 2) + [None] * (len(result["requests"]) % 2))

    def test_a_model_that_loops_in_one_answer_of_ten_is_no_failure(self):
        result = self.run_arm(self.spec(workloads=["u2"]), self.rules(), self.timing_config("--chunks", "220", "--delay", "0", *self.LOOP[-2:], "--loop-every", "10"))
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([request["repeat"]["share"] > 0.9 for request in result["requests"]], [number == 10 for number in range(1, 12)])

    def test_an_arm_that_failed_for_another_reason_keeps_it(self):
        """Two prompts were answered with a circle (the warm-up's is one) when a request had no speed: the reason is what stopped the arm."""
        result = self.run_arm(self.spec(workloads=["u2"]), self.rules(), self.timing_config("--chunks", "1", "--loop-text", "zanzibar quokka " * 120))
        self.assertIsNotNone(arms.answers.endless(result["requests"]))
        self.assertEqual(result["failed"], "request 2 of 11 (u2): no decode speed (1 tokens)")

    def test_the_words_of_a_model_that_repeats_itself_are_told_from_the_others(self):
        """Its engine started and answered everything: whoever reads `failed` must not look for a start, a card or a request that broke."""
        turning = [{"workload": "cc", "prompt_sha": str(number), "completion_tokens": 1024, "repeat": {"pieces": 700, "share": 0.9}} for number in range(4)]
        healthy = [{"workload": "u5", "prompt_sha": "u%d" % number, "completion_tokens": 512, "repeat": {"pieces": 490, "share": 0.0}} for number in range(9)]
        for records in (turning, healthy + turning):  # all the prompts together, and one workload alone
            said = arms.answers.endless(records)
            self.assertTrue(arms.repeats_itself(said), said)
            self.assertFalse(arms.engine_start_failed(said), said)
        for failed in (None, "", "engine exited with code 3 before it was ready", "request 4 of 31 (cc 04.json) failed: http 500: the model repeats itself without end", arms.REFUSED_PREFIX + "no memory"):
            self.assertFalse(arms.repeats_itself(failed), failed)

    def test_the_text_is_looked_at_once_when_the_stream_has_ended(self):
        """One look at the whole answer and none at its pieces: the look would otherwise be in the time between two tokens."""
        looked = []
        with mock.patch.object(arms.answers, "repeat_of", side_effect=lambda text: looked.append(text) or {"pieces": 1, "share": 0.0}):
            result = self.run_arm(self.spec(workloads=["w1"]), self.rules(), self.timing_config("--chunks", "40", "--delay", "0.001"))
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(looked, ["".join("t%d " % number for number in range(40))] * 3)

    def test_the_text_of_an_event_is_what_the_model_wrote(self):
        for event, text in (({"choices": [{"index": 0, "delta": {"content": "Hi"}}]}, "Hi"), ({"choices": [{"index": 0, "delta": {"reasoning_content": "Hm"}}]}, "Hm"),
                            ({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}, ""), ({"choices": [], "usage": {"completion_tokens": 3}}, ""), ({}, "")):
            self.assertEqual(arms._event_text(event, False), text, event)
        for delta, text in (({"type": "text_delta", "text": "Hi"}, "Hi"), ({"type": "thinking_delta", "thinking": "Hm"}, "Hm"), ({"type": "signature_delta", "signature": "c2ln"}, ""),
                            ({"type": "input_json_delta", "partial_json": "{"}, ""), (None, "")):
            self.assertEqual(arms._event_text({"type": "content_block_delta", "index": 0, "delta": delta}, True), text, delta)
        for quiet in ({"type": "ping"}, {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}, {"type": "message_stop"}, {}):
            self.assertEqual(arms._event_text(quiet, True), "", quiet)


class ProbeTest(ArmsBase):
    """The exactness probe, workload x3: six greedy, non-streamed answers with logprobs, the first six requests the engine receives,
    saved in probe.json and in no other record of the arm."""

    LABELS = ["quick-cold", "quick-cached", "code-cold", "code-cached", "italiano-cold", "italiano-cached"]

    def probe_arm(self, *engine_args: str, name: str = "a1", **spec) -> dict:
        return self.run_arm(self.spec(name=name, workloads=spec.pop("workloads", ["w2", "x3"]), **spec), self.rules(runs=2, warmup=1),
                            self.timing_config(*engine_args))

    def test_an_arm_with_x3_writes_probe_json(self):
        result = self.probe_arm()
        self.assertIsNone(result["failed"])
        probes = exact.load(os.path.join(self.out, "a1"))
        self.assertEqual(len(probes), 6)
        self.assertEqual(result["probe"], {"requests": 6, "file": "probe.json"})

    def test_an_arm_without_x3_has_no_probe_and_no_file(self):
        result = self.run_arm(self.spec(workloads=["w2"]), self.rules(), self.timing_config())
        self.assertIsNone(result["failed"])
        self.assertIsNone(result["probe"])
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "probe.json")))
        with open(os.path.join(self.out, "a1", "arm.json"), encoding="utf-8") as stream:
            self.assertIsNone(json.load(stream)["probe"])

    def test_the_probe_requests_are_the_first_six_the_engine_receives_warm_up_included(self):
        self.probe_arm()
        bodies = self.bodies()
        self.assertEqual(len(bodies), 6 + 3)  # the probe, then the warm-up and two timed runs of w2
        asked = [name for name in workloads.WORKLOADS["x3"].files for _ in ("cold", "cached")]  # each file twice, in file order
        for body, name in zip(bodies[:6], asked):
            with open(os.path.join(workloads.PROMPT_DIR, name), encoding="utf-8") as stream:
                self.assertEqual(body["messages"][0]["content"], stream.read())
        self.assertTrue(all(body["stream"] is True for body in bodies[6:]))

    def test_a_probe_request_is_greedy_not_streamed_and_asks_for_two_alternatives(self):
        self.probe_arm()
        body = self.bodies()[0]
        self.assertEqual((body["stream"], body["logprobs"], body["top_logprobs"], body["temperature"], body["max_tokens"]),
                         (False, True, 2, 0, 128))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("stream_options", body)  # an option of a stream
        self.assertEqual(body["model"], "timing-model")

    def test_a_sampled_arm_probes_greedy_all_the_same(self):
        self.probe_arm(sampled=True)
        first, last = self.bodies()[0], self.bodies()[-1]
        self.assertEqual(first["temperature"], 0)
        self.assertNotIn("temperature", last)

    def test_the_probe_is_not_in_the_requests_the_summary_or_the_counts(self):
        result = self.probe_arm()
        self.assertEqual([(r["workload"], r["timed"]) for r in result["requests"]], [("w2", False), ("w2", True), ("w2", True)])
        self.assertEqual(list(result["summary"]), ["w2"])
        self.assertEqual(result["summary"]["w2"]["n"], 2)

    def test_the_timing_lines_of_the_probe_belong_to_no_request(self):
        # the engine prints its timing 0.15 s after each answer; the probe is requests 1 to 6 of the engine, w2's warm-up is its 7th
        with self.once_the_engine_has_printed():
            result = self.probe_arm("--lag", "0.15")
        self.assertIsNone(result["failed"])
        self.assertEqual([r["engine"]["eval_tok_s"] for r in result["requests"]], [70.0, 80.0, 90.0])
        self.assertEqual([r["engine"]["requests"] for r in result["requests"]], [1, 1, 1])

    def test_probe_json_holds_each_answer_with_its_tokens_logprobs_and_draft_counts(self):
        self.probe_arm()
        with open(os.path.join(self.out, "a1", "probe.json"), encoding="utf-8") as stream:
            probes = json.load(stream)
        self.assertEqual([p["label"] for p in probes], self.LABELS)
        first = probes[0]
        self.assertEqual(sorted(first), ["draft", "label", "prompt_sha", "reasoning", "text", "tokens"])
        self.assertEqual(len(first["prompt_sha"]), 64)
        self.assertEqual(first["draft"], {"accepted": 5, "generated": 10})
        self.assertEqual((first["reasoning"], len(first["tokens"])), ("", 6))
        token, logprob, alternatives = first["tokens"][0]
        self.assertEqual((logprob, len(alternatives), alternatives[0]), (-0.05, 2, [token, -0.05]))
        self.assertEqual(alternatives[1][1], -1.55)
        self.assertEqual(first["text"], "".join(row[0] for row in first["tokens"]))
        self.assertEqual(probes[0]["prompt_sha"], probes[1]["prompt_sha"])  # cold and cached: one prompt
        self.assertNotEqual(probes[0]["prompt_sha"], probes[2]["prompt_sha"])

    def test_the_reasoning_of_an_answer_is_kept(self):
        self.probe_arm("--probe-reasoning")
        probes = exact.load(os.path.join(self.out, "a1"))
        self.assertTrue(all(p["reasoning"].startswith("think ") for p in probes))

    def test_two_arms_of_one_engine_give_identical_probes(self):
        self.probe_arm(name="a1")
        self.probe_arm(name="a2")
        result = exact.compare(exact.load(os.path.join(self.out, "a1")), exact.load(os.path.join(self.out, "a2")))
        self.assertEqual(result["verdict"], "identical")
        self.assertEqual([p["label"] for p in result["prompts"]], self.LABELS)

    def test_an_arm_whose_answers_changed_differs_at_the_token_that_changed(self):
        self.probe_arm(name="a1")
        self.probe_arm("--probe-shift", "3", name="a2")
        result = exact.compare(exact.load(os.path.join(self.out, "a1")), exact.load(os.path.join(self.out, "a2")))
        self.assertEqual(result["verdict"], "differs")
        self.assertEqual({p["first_divergence"]["index"] for p in result["prompts"]}, {3})
        self.assertEqual({p["prefix"] for p in result["prompts"]}, {3})

    def test_an_answer_without_logprobs_fails_the_arm_and_leaves_no_probe_file(self):
        result = self.probe_arm("--probe-no-logprobs")
        self.assertRegex(result["failed"], r"probe request 1 of 6 \(quick-cold\).*no logprobs")
        self.assertIsNone(result["probe"])
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "probe.json")))
        self.assertEqual(result["requests"], [])  # it stopped before anything was timed
        self.assertEngineGone(result)

    def test_an_http_error_fails_the_arm(self):
        result = self.probe_arm("--probe-http-error")
        self.assertRegex(result["failed"], r"probe request 1 of 6 \(quick-cold\) failed: http 500")
        self.assertIsNone(result["probe"])
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "probe.json")))
        self.assertEngineGone(result)

    def test_an_engine_that_dies_during_the_probe_fails_the_arm_with_its_exit(self):
        result = self.probe_arm("--die-mid-request")
        self.assertRegex(result["failed"], r"engine exited with code 3 during probe request 1 of 6 \(quick-cold\)")
        self.assertIsNone(result["probe"])
        self.assertEngineGone(result)

    def test_the_probe_alone_runs_nothing_else(self):
        result = self.probe_arm(workloads=["x3"])
        self.assertIsNone(result["failed"])
        self.assertEqual((result["requests"], result["summary"]), ([], {}))
        self.assertEqual(len(self.bodies()), 6)
        self.assertEqual(result["probe"], {"requests": 6, "file": "probe.json"})

    def test_x3_needs_llama_cpp(self):
        for engine in ("strata", "strata-q4", "strata-inkling"):
            with self.subTest(engine), self.assertRaisesRegex(
                    arms.ArmError, r"arm 'a1': x3 needs llama\.cpp: Strata answers differ run to run outside the reproducible mode"):
                arms.check_spec(self.spec(engine=engine, workloads=["w2", "x3"]))
        for engine in trees.LLAMA_ENGINES:
            arms.check_spec(self.spec(engine=engine, workloads=["x3"]))
        with self.assertRaisesRegex(arms.ArmError, "x3 needs llama.cpp"):
            self.run_arm(self.spec(engine="strata-q4", workloads=["x3"]))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1")))


class SessionTest(ArmsBase):
    """`run_arm(session=...)`: the caller's own requests in place of the workloads (the numerics of a Strata engine)."""

    def session_arm(self, session, *engine_args: str, **spec) -> dict:
        return arms.run_arm(self.spec(**spec), self.out, self.rules(), self.timing_config(*engine_args), root=self.root, note=self.notes.append, session=session)

    def test_a_session_asks_through_ask_and_replaces_the_workloads(self):
        answers = []
        result = self.session_arm(lambda ask: answers.extend([ask("one two", 5), ask("three", 7)]), workloads=["no-such-workload"])
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual((result["requests"], result["summary"], result["probe"]), ([], {}, None))  # no workload was planned: its name is not looked at
        self.assertEqual([answer["usage"]["completion_tokens"] for answer in answers], [6, 6])  # the timing engine's own answer: ask returns the server's JSON
        first, second = self.bodies()
        self.assertEqual((first["messages"], first["max_tokens"], second["messages"], second["max_tokens"]),
                         ([{"role": "user", "content": "one two"}], 5, [{"role": "user", "content": "three"}], 7))
        for body in (first, second):
            self.assertEqual((body["temperature"], body["stream"], body["chat_template_kwargs"]), (0, False, {"enable_thinking": False}))
            self.assertNotIn("stream_options", body)  # an option of a stream
            self.assertNotIn("reasoning_effort", body)  # llama.cpp's server takes the thinking from chat_template_kwargs alone
        self.assertEngineGone(result)

    def test_a_session_that_raises_fails_the_arm_with_its_error_and_stops_the_engine(self):
        def broken(ask):
            ask("one", 3)
            raise ValueError("the rows are wrong")

        result = self.session_arm(broken)
        self.assertEqual(result["failed"], "session failed: the rows are wrong")
        self.assertEngineGone(result)
        self.assertTrue(os.path.exists(os.path.join(self.out, "a1", "arm.json")))

    def test_an_error_of_ask_fails_the_arm_the_same_way(self):
        result = self.session_arm(lambda ask: ask("one", 3), "--probe-http-error")
        self.assertRegex(result["failed"], r"^session failed: http 500")
        self.assertEngineGone(result)

    def test_an_engine_that_dies_during_the_session_fails_the_arm_with_its_exit(self):
        result = self.session_arm(lambda ask: ask("one", 3), "--die-mid-request")
        self.assertRegex(result["failed"], r"^engine exited with code 3 during the session")
        self.assertEngineGone(result)

    def test_a_strata_engine_gets_the_reasoning_effort_off_as_its_arms_do(self):
        fake = helpers.q4_adapter(self.work)
        directory = os.path.join(self.work, "qwen4")
        os.makedirs(directory)
        model = helpers.q4_model(directory, **{"general.file_type": 12})
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.write_meminfo(avail_kb=56 * 1024 * 1024)
        config = self.config(self.fake_llama())
        config["strata_q4"].update(exe=fake.exe, root=fake.root, python=self.script("python-strata-q4", TIMING_ENGINE))
        spec = self.spec(model_id=model["id"], engine="strata-q4", options={"max_context": 65536})
        result = arms.run_arm(spec, self.out, self.rules(), config, root=self.root, note=self.notes.append, session=lambda ask: ask("one", 3))
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual((self.bodies()[0]["chat_template_kwargs"], self.bodies()[0]["reasoning_effort"]), ({"enable_thinking": False}, "off"))


class StrataArmTest(ArmsBase):
    """A Strata arm: the run files go under the arm's directory, and the engine's own log (not the server's output) is read."""

    def setUp(self):
        super().setUp()
        self.write_meminfo(avail_kb=56 * 1024 * 1024)  # strata-q4 needs more of the RAM than the llama.cpp rows do
        fake = helpers.q4_adapter(self.work)  # a binary and a checkout with the server.py that adapter looks for
        os.makedirs(os.path.join(self.work, "qwen4"))
        model = helpers.q4_model(os.path.join(self.work, "qwen4"), **{"general.file_type": 12})  # Q3_K_M in the header
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.q4_id = model["id"]
        self.q4_path = model["path"]
        self.config_q4 = self.config(self.fake_llama())
        self.config_q4["strata_q4"].update(exe=fake.exe, root=fake.root, python=self.script("python-strata-q4", TIMING_ENGINE))

    def spec_q4(self, **overrides) -> arms.ArmSpec:
        return self.spec(model_id=self.q4_id, engine="strata-q4", options={"max_context": 65536}, **overrides)

    def test_llama_cpps_config_files_are_no_business_of_a_strata_arm(self):
        os.makedirs(os.path.join(self.config_home, "llama.cpp"))
        with open(os.path.join(self.config_home, "llama.cpp", "config.ini"), "w", encoding="utf-8") as stream:
            stream.write("[*]\nrope-scale = 4\n")
        self.assertEqual(len(arms.llama_config_files(dict(os.environ))), 1)
        arms._plan_launch(self.spec_q4(), os.path.join(self.out, "a1"), self.config_q4, self.root, None)  # only llama.cpp reads them

    def test_the_files_stay_in_the_arm_and_the_engine_log_is_read(self):
        result = self.run_arm(self.spec_q4(), self.rules(runs=2, warmup=1), self.config_q4)
        self.assertIsNone(result["failed"], result["failed"])
        run_config = os.path.join(self.out, "a1", "state", "run", "strata-q4-%s.json" % self.q4_id)
        with open(run_config, encoding="utf-8") as stream:
            engine_log = json.load(stream)["log"]
        self.assertEqual(engine_log, os.path.join(self.out, "a1", "state", "logs", "strata-q4-engine-%s.log" % self.q4_id))
        self.assertFalse(os.path.exists(os.path.join(self.work, "state")))  # the launcher's own state directory is untouched
        self.assertEqual(result["argv"][0], self.config_q4["strata_q4"]["python"])
        self.assertEqual(result["options"]["max_context"], 65536)
        # the timing lines are in the engine's own log, which the server's stdout (engine.log) does not hold
        with open(os.path.join(self.out, "a1", "engine.log"), encoding="utf-8") as stream:
            self.assertNotIn("strata decode timing", stream.read())
        engine = [r["engine"] for r in result["requests"]]
        self.assertEqual([e["eval_tok_s"] for e in engine], [10.0, 20.0, 30.0])
        self.assertEqual([e["windows"] for e in engine], [100, 100, 100])
        self.assertEqual([e["kfd_pauses"] for e in engine], [{"count": 1, "total_ms": 250}] * 3)
        self.assertEqual(result["kfd_pauses"], {"count": 3, "total_ms": 750})
        self.assertIn("strata", " ".join(result["log_tail"]))
        with open(os.path.join(self.out, "a1", "engine.log"), encoding="utf-8") as stream:
            body = next(json.loads(line[len("REQUEST "):]) for line in stream if line.startswith("REQUEST "))
        self.assertEqual((body["chat_template_kwargs"], body["reasoning_effort"]), ({"enable_thinking": False}, "off"))

    def test_a_resident_strata_start_has_its_files_dropped_by_the_guard_until_it_is_ready(self):
        guards = []
        real_guard, real_launch = gate.Guard, StrataQ4Adapter.build_launch

        def make(*args, **kwargs):
            guards.append(real_guard(*args, **kwargs))
            return guards[-1]

        def resident_launch(adapter, model, options, port):  # the fake model cannot start resident: give its launch the files a resident one drops
            return dataclasses.replace(real_launch(adapter, model, options, port), drop_cache=[self.q4_path])

        with mock.patch.object(arms.gate, "Guard", side_effect=make), \
                mock.patch.object(StrataQ4Adapter, "build_launch", autospec=True, side_effect=resident_launch):
            result = self.run_arm(self.spec_q4(), self.rules(runs=1, warmup=0), self.config_q4)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(len(guards), 1)
        self.assertEqual(guards[0].drop_files, [self.q4_path])  # the launch's drop_cache
        self.assertTrue(guards[0].is_loaded())  # ready: the drops ended

    def test_a_start_that_drops_nothing_gives_the_guard_no_files(self):
        guards = []
        real_guard = gate.Guard

        def make(*args, **kwargs):
            guards.append(real_guard(*args, **kwargs))
            return guards[-1]

        with mock.patch.object(arms.gate, "Guard", side_effect=make):
            self.assertIsNone(self.run_arm(self.spec_q4(), self.rules(runs=1, warmup=0), self.config_q4)["failed"])
        self.assertEqual(guards[0].drop_files, [])

    def test_a_strata_arm_is_not_warmed_and_reads_its_drafter_from_the_engine_log(self):
        with mock.patch.object(arms.gate, "warm_model_cache") as warm:
            plain = self.run_arm(self.spec_q4(), self.rules(runs=1, warmup=0), self.config_q4)
        self.assertEqual((warm.call_count, plain["warm_s"], plain["settle_s"], plain["drafter_active"]), (0, None, 0.0, None))  # the log says nothing of a drafter
        for number, (line, expected) in enumerate((("strata serve: DFlash2 drafter on (/p/pack, graphs captured in 38 ms)", True),
                                                   ("[strata] DFlash 2: the unembed format 106 is not supported by the HIP drafter: no drafter", False))):
            config = copy.deepcopy(self.config_q4)
            config["strata_q4"]["python"] = self.script("python-strata-q4-%d" % number, TIMING_ENGINE, "--startup-line", line)
            result = self.run_arm(self.spec_q4(name="d%d" % number), self.rules(runs=1, warmup=0), config)
            self.assertIsNone(result["failed"], result["failed"])
            self.assertIs(result["drafter_active"], expected)

    def test_a_relative_output_directory_gives_the_engine_absolute_paths(self):
        with contextlib.chdir(self.work):
            result = arms.run_arm(self.spec_q4(), "relative-out", self.rules(runs=1, warmup=0), self.config_q4, root=self.root,
                                  note=self.notes.append)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual([r["engine"]["eval_tok_s"] for r in result["requests"]], [10.0])  # the engine wrote its log where the arm reads it
        self.assertTrue(os.path.exists(os.path.join(self.work, "relative-out", "a1", "arm.json")))

    def test_the_invariants_of_a_strata_arm_come_from_its_options(self):
        invariants = {"model": self.q4_path, "quant": "Q3_K_M", "context": 131072, "files": [stat_record(self.q4_path)]}
        with self.assertRaisesRegex(arms.InvariantError, "context.*options max_context is 65536"):
            self.run_arm(self.spec_q4(), config=self.config_q4, invariants=invariants)
        self.assertIsNone(self.run_arm(self.spec_q4(), config=self.config_q4, invariants={**invariants, "context": 65536})["failed"])


    def run_config(self) -> dict:
        with open(os.path.join(self.out, "a1", "state", "run", "strata-q4-%s.json" % self.q4_id), encoding="utf-8") as stream:
            return json.load(stream)

    def test_the_patch_reaches_the_engines_arguments_and_the_run_configs_env(self):
        patch = {"strata_q4": {"extra_args": ["--ple-io", "direct"], "env": {"STRATA_DECODE_TIMING": "1", "STRATA_ENGINE_NICE": "5"}}}
        result = self.run_arm(self.spec_q4(config_patch=patch), self.rules(runs=1, warmup=0), self.config_q4)
        self.assertIsNone(result["failed"], result["failed"])
        config = self.run_config()
        self.assertEqual(config["args"][-2:], ["--ple-io", "direct"])  # last: the engine takes the last of a repeated option
        self.assertEqual(config["env"]["STRATA_DECODE_TIMING"], "1")
        self.assertEqual(config["env"]["STRATA_ENGINE_NICE"], "5")  # the config's env is applied last in `engine_env`
        self.assertEqual(result["env_set"]["STRATA_ENGINE_NICE"], "5")
        self.assertEqual(result["config_patch"], patch)
        self.assertNotIn("--ple-io", result["argv"])  # nothing of it on the server's command line

    def test_an_arm_env_key_the_run_config_sets_is_refused_before_the_start(self):
        # STRATA_ENGINE_NICE is in the adapter's ENV, not in its env_set: the server applies it after the process environment all the same
        with self.assertRaisesRegex(arms.ArmError, r"STRATA_ENGINE_NICE is set by the strata-q4 adapter.*config_patch \{\"strata_q4\""):
            self.run_arm(self.spec_q4(env={"STRATA_ENGINE_NICE": "5"}), config=self.config_q4)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))

    def test_the_two_environment_channels_of_a_strata_arm(self):
        """An arm's env is the environment of the server process; `config_patch` env goes into the run config, which only the engine gets
        (REFERENCE.md, Arm files). The strata-inkling adapter, which has no run config env, is in test_knobs."""
        spec = self.spec_q4(env={"STRATA_SERVER_VAR": "1"}, config_patch={"strata_q4": {"env": {"STRATA_ENGINE_VAR": "2"}}})
        plan = arms._plan_launch(spec, os.path.join(self.out, "a1"), self.config_q4, self.root, None)
        run_config_env = arms._run_config_env(plan.launch.files)
        self.assertEqual(plan.env["STRATA_SERVER_VAR"], "1")
        self.assertNotIn("STRATA_SERVER_VAR", run_config_env)
        self.assertEqual(run_config_env["STRATA_ENGINE_VAR"], "2")
        self.assertNotIn("STRATA_ENGINE_VAR", plan.env)

    def test_an_arm_env_key_the_adapter_leaves_alone_reaches_the_process(self):
        result = self.run_arm(self.spec_q4(env={"STRATA_DECODE_TIMING": "1"}), self.rules(runs=1, warmup=0), self.config_q4)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["env_set"]["STRATA_DECODE_TIMING"], "1")

    def test_the_run_configs_context_is_checked_whatever_a_table_says(self):
        # with check_additions out of the way, a flag that no table lists still reaches the run config's `args`: the invariants see it
        patch = {"strata_q4": {"extra_args": ["--max-context", "4096"]}}
        invariants = {"model": self.q4_path, "quant": "Q3_K_M", "context": 65536, "files": [stat_record(self.q4_path)]}
        with mock.patch.object(arms, "check_additions"), self.assertRaisesRegex(arms.InvariantError, "context: engine --max-context is 4096"):
            self.run_arm(self.spec_q4(config_patch=patch), config=self.config_q4, invariants=invariants)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")))
        self.assertIsNone(self.run_arm(self.spec_q4(name="a2"), config=self.config_q4, invariants=invariants)["failed"])  # the adapter's own passes

    def test_the_engine_flags_that_change_the_context_or_the_model_are_refused_in_the_patch_before_the_start(self):
        for words in (["--max-context", "4096"], ["--native", "/tmp/other.gguf"], ["--pack", "/tmp/pack"], ["--ple-gguf", "/tmp/ple.gguf"],
                      ["--native-dense-gguf", "/tmp/dense.gguf"], ["--rope-scaling", "yarn"]):
            with self.subTest(words=words), self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused" % words[0]):
                self.run_arm(self.spec_q4(config_patch={"strata_q4": {"extra_args": words}}), config=self.config_q4)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))

    def test_extra_argv_of_a_strata_arm_is_refused_before_the_start(self):
        with self.assertRaisesRegex(arms.ArmError, r"extra_argv reaches the Strata server, not the engine.*\{\"strata_q4\": \{\"extra_args\""):
            self.run_arm(self.spec_q4(extra_argv=["--spec", "3"]), config=self.config_q4)
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "engine.log")))


    # ---- what the arm says that the engine really got

    def run_config_args(self, spec) -> tuple:
        """(the engine's executable, its `args` in the run config) of the launch of `spec`."""
        config = arms.run_configs(arms.plan_launch(spec, os.path.join(self.out, "a1"), self.config_q4, self.root, None)["files"])[0]
        return config["exe"], list(config["args"])

    def start_line(self, exe: str, args: list) -> str:
        return "[strata] 2026-12-18 10:00:00 engine started: %s --serve %s" % (exe, " ".join(args))

    def started_arm(self, line: str | None, invariants: dict | None = None, **kwargs) -> dict:
        """An arm whose fake server writes `line` to the engine's log when it starts (nothing when None)."""
        config = copy.deepcopy(self.config_q4)
        if line is not None:
            config["strata_q4"]["python"] = self.script("python-strata-q4-line", TIMING_ENGINE, "--startup-line", line)
        return self.run_arm(self.spec_q4(**kwargs), self.rules(runs=1, warmup=0), config, invariants=invariants)

    def q4_invariants(self, **changes) -> dict:
        return {"model": self.q4_path, "quant": "Q3_K_M", "context": 65536, "files": [stat_record(self.q4_path)], **changes}

    def test_the_command_line_the_engine_got_is_recorded_from_its_own_log(self):
        exe, args = self.run_config_args(self.spec_q4())
        result = self.started_arm(self.start_line(exe, args), self.q4_invariants())
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["engine_argv"], [exe, "--serve"] + args)  # not the server's `argv`
        self.assertNotEqual(result["engine_argv"], result["argv"])

    def test_a_server_that_rewrites_the_context_fails_the_arm_and_the_record_keeps_the_command(self):
        """upstream's server builds the engine's command line from the run config and may change it (pin33's server rewrote `--mtp`, a code job may edit
        `terminal/`): the arm checked and recorded the run config, so two arms that ran different servers passed the same invariants."""
        exe, args = self.run_config_args(self.spec_q4())
        rewritten = [("4096" if word == "65536" else word) for word in args]
        self.assertNotEqual(rewritten, args)
        result = self.started_arm(self.start_line(exe, rewritten), self.q4_invariants())
        self.assertRegex(result["failed"], r"^the engine did not start as the launch said: context: engine --max-context is 4096, the campaign's context is 65536$")
        self.assertEqual(result["requests"], [])  # nothing was asked of it
        self.assertEqual(result["engine_argv"], [exe, "--serve"] + rewritten)
        self.assertEngineGone(result)

    def test_a_start_line_with_no_context_at_all_fails_the_arm_of_a_campaign(self):
        exe, args = self.run_config_args(self.spec_q4())
        without = [word for index, word in enumerate(args) if word != "--max-context" and args[index - 1] != "--max-context"]
        result = self.started_arm(self.start_line(exe, without), self.q4_invariants())
        self.assertRegex(result["failed"], r"context: the engine's start line names no context")

    def test_a_flag_that_names_another_model_is_refused_whatever_the_campaign_says(self):
        exe, args = self.run_config_args(self.spec_q4())
        result = self.started_arm(self.start_line(exe, args + ["--native", "/elsewhere/other.gguf"]))  # no invariants: a series of an adaptercheck, say
        self.assertRegex(result["failed"], r"^the engine did not start as the launch said: the engine started with --native /elsewhere/other\.gguf, which the launch "
                                           r"did not give it: it names another model file")
        self.assertIsNone(self.started_arm(self.start_line(exe, args), name="a2")["failed"])  # the launch's own `--native` is not an addition

    def test_the_drafters_files_may_be_rewritten_by_the_server_and_the_record_says_which(self):
        """The server of the variant that carries a new MTP layer points `--mtp` at it, and a DFlash 2 start adds its own group: those are the drafter's, which
        the arm records and does not refuse."""
        exe, args = self.run_config_args(self.spec_q4())
        words = [("/lab/pinbump/mtp1207/rt" if args[index - 1] == "--mtp" else word) for index, word in enumerate(args)]
        words += ["--draft", "dflash2", "--draft-model", "/x/dflash2.pack", "--conversation-cache-min-tokens", "1024"]
        result = self.started_arm(self.start_line(exe, words), self.q4_invariants())
        self.assertIsNone(result["failed"], result["failed"])
        self.assertIn("/lab/pinbump/mtp1207/rt", result["engine_argv"])
        self.assertEqual(result["engine_argv"][-4:-2], ["--draft-model", "/x/dflash2.pack"])

    def test_a_server_that_writes_no_start_line_leaves_the_command_unknown_and_says_so(self):
        result = self.started_arm(None)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertIsNone(result["engine_argv"])
        self.assertTrue(any("no `engine started:` line" in note for note in self.notes), self.notes)

    def test_the_last_start_of_the_engine_is_the_one_that_ran(self):
        exe, args = self.run_config_args(self.spec_q4())
        config = copy.deepcopy(self.config_q4)
        config["strata_q4"]["python"] = self.script("python-strata-q4-two", TIMING_ENGINE, "--startup-line", self.start_line(exe, args + ["--spec", "1"]),
                                                    "--startup-line", self.start_line(exe, args + ["--spec", "4"]))
        result = self.run_arm(self.spec_q4(), self.rules(runs=1, warmup=0), config)
        self.assertEqual(result["engine_argv"][-2:], ["--spec", "4"])

    def test_the_python_of_the_server_is_hashed_and_what_a_tree_changes_shows(self):
        """`binary_sha256` is the engine's executable: a code job that edited `terminal/serve` changed what ran, and the identity did not."""
        result = self.run_arm(self.spec_q4(), self.rules(runs=1, warmup=0), self.config_q4)
        adapter = helpers.q4_adapter(self.work)  # the fixture of this class: the same checkout
        self.assertEqual(result["server_sha256"], arms.server_sha256(adapter))
        self.assertRegex(result["server_sha256"], "^[0-9a-f]{64}$")

    def test_server_sha256_covers_the_servers_python_and_nothing_else(self):
        adapter = helpers.q4_adapter(self.work)
        serve = os.path.join(adapter.root, "terminal", "serve")
        before = arms.server_sha256(adapter)
        os.makedirs(os.path.join(serve, "server_parts"))
        with open(os.path.join(serve, "test_server.py"), "w", encoding="utf-8") as stream:  # the server's own tests do not run in it
            stream.write("assert False\n")
        with open(os.path.join(serve, "notes.md"), "w", encoding="utf-8") as stream:
            stream.write("not python\n")
        os.makedirs(os.path.join(serve, "__pycache__"))
        with open(os.path.join(serve, "__pycache__", "server.cpython-314.pyc.py"), "w", encoding="utf-8") as stream:
            stream.write("cache\n")
        self.assertEqual(arms.server_sha256(adapter), before)
        with open(os.path.join(serve, "server_parts", "base.py"), "w", encoding="utf-8") as stream:  # a module the server imports
            stream.write("MAX = 1\n")
        after = arms.server_sha256(adapter)
        self.assertNotEqual(after, before)
        with open(os.path.join(serve, "server_parts", "base.py"), "w", encoding="utf-8") as stream:
            stream.write("MAX = 2\n")
        self.assertNotEqual(arms.server_sha256(adapter), after)

    def test_server_sha256_of_an_engine_with_no_python_server_is_none(self):
        self.assertIsNone(arms.server_sha256(types.SimpleNamespace(server_bin="/b/llama-server")))  # llama.cpp: the server is the binary
        self.assertIsNone(arms.server_sha256(types.SimpleNamespace(root=os.path.join(self.work, "no-such-tree"))))

    def test_an_arm_run_again_does_not_read_the_log_of_the_attempt_that_was_killed(self):
        """qwen4-q8-1m/series/c3-drafter/arms/df22 was killed and run again in its own directory: upstream's server opens the engine's log in append mode, so the
        arm read two starts' lines, 9 pauses of the graphics driver where its own run had 2, and would have read the dead attempt's drafter as its own."""
        name = "strata-q4-engine-%s.log" % self.q4_id
        folder = os.path.join(self.out, "a1")
        os.makedirs(os.path.join(folder, "state", "logs"))
        dead = ("[strata] 2026-12-18 18:06:40 engine started: /b/strata --serve --mtp /m/rt --max-context 65536\n"
                "strata serve: DFlash2 drafter on (/p/pack, graphs captured in 38 ms)\n"
                + "strata serve: the graphics driver paused the GPU for 1000 ms during this request while Linux moved memory the GPU uses\n" * 7)
        for relative, text in (("state/logs/" + name, dead), ("engine.log", "the server of the attempt that died\n"), ("probe.json", "[]")):
            with open(os.path.join(folder, relative), "w", encoding="utf-8") as stream:
                stream.write(text)
        result = self.run_arm(self.spec_q4(), self.rules(runs=1, warmup=0), self.config_q4)
        self.assertIsNone(result["failed"], result["failed"])
        self.assertEqual(result["kfd_pauses"], {"count": 1, "total_ms": 250})  # its own request's pause, not 8 pauses
        self.assertIsNone(result["drafter_active"])  # the dead attempt's drafter line is not this engine's
        self.assertEqual(result["drafter_lines"], [])
        self.assertEqual(result["earlier_attempt"], "killed-1")
        with open(os.path.join(folder, "killed-1", "state", "logs", name), encoding="utf-8") as stream:
            self.assertEqual(stream.read(), dead)  # kept, where nothing reads it
        self.assertTrue(os.path.exists(os.path.join(folder, "killed-1", "engine.log")))
        self.assertFalse(os.path.exists(os.path.join(folder, "probe.json")))
        self.assertTrue(any("moved to killed-1" in note for note in self.notes), self.notes)

    def test_the_records_of_the_requests_say_where_in_the_engines_log_their_lines_are(self):
        result = self.run_arm(self.spec_q4(), self.rules(runs=2, warmup=1), self.config_q4)
        name = os.path.join("state", "logs", "strata-q4-engine-%s.log" % self.q4_id)
        with open(os.path.join(self.out, "a1", name), "rb") as stream:
            data = stream.read()
        end = 0
        for record in result["requests"]:
            first, last = record["log_spans"][name]
            self.assertGreaterEqual(first, end)  # in order, none twice
            end = last
            piece = data[first:last].decode("utf-8")
            self.assertEqual(piece.count("strata serve: prompt"), 1)  # exactly its own line
            self.assertEqual(logs.parse("strata-q4", piece)["eval_tok_s"], record["engine"]["eval_tok_s"])
        self.assertEqual([r["timed"] for r in result["requests"]], [False, True, True])

    def test_the_drafter_the_engine_reported_is_in_the_record(self):
        line = "strata serve: DFlash2 drafter on (/p/pack, graphics captured in 38 ms)"
        config = copy.deepcopy(self.config_q4)
        config["strata_q4"]["python"] = self.script("python-strata-q4-df2", TIMING_ENGINE, "--startup-line", line)
        result = self.run_arm(self.spec_q4(), self.rules(runs=1, warmup=0), config)
        self.assertIs(result["drafter_active"], True)
        self.assertEqual([text for text in result["drafter_lines"] if text.startswith("strata serve:")], [line])  # the fake server also echoes its argv, line and all


class EngineProcessTest(unittest.TestCase):
    """What an arm reads of the processes: the engine of a Strata arm is a child of upstream's Python server, in a group of its own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = tmp.name

    def server(self, exe: str, env: dict) -> "subprocess.Popen":
        """A process that runs the executable `exe` as its child, as upstream's server runs the engine."""
        process = subprocess.Popen(["sh", "-c", "'%s' %d & wait" % (exe, fast.LIVES_S)], env=env, start_new_session=True, stdin=subprocess.DEVNULL)
        self.addCleanup(lambda: (os.killpg(process.pid, signal.SIGKILL), process.wait()))
        return process

    def find(self, adapter, pid: int) -> int | None:
        return fast.until(lambda: arms.engine_process(adapter, pid))

    def test_a_strata_engine_is_the_child_of_the_server_with_the_adapters_executable_and_its_environment_is_its_own(self):
        exe = os.path.join(self.work, "strata")
        shutil.copy(shutil.which("sleep"), exe)
        server = self.server(exe, {"PATH": os.environ["PATH"], "STRATA_X": "1", "HIP_VISIBLE_DEVICES": "0", "ANTHROPIC_API_KEY": "a-secret", "HOME": "/home/x"})
        pid = self.find(types.SimpleNamespace(exe=exe), server.pid)
        self.assertIsNotNone(pid)
        self.assertNotEqual(pid, server.pid)
        self.assertEqual(arms.environment_of(pid), {"HIP_VISIBLE_DEVICES": "0", "STRATA_X": "1"})  # what the engines read, not the shell's keys and paths

    def test_another_executable_below_the_server_is_not_the_engine(self):
        exe = os.path.join(self.work, "strata")
        shutil.copy(shutil.which("sleep"), exe)
        server = self.server(exe, {"PATH": os.environ["PATH"]})
        self.find(types.SimpleNamespace(exe=exe), server.pid)
        self.assertIsNone(arms.engine_process(types.SimpleNamespace(exe=os.path.join(self.work, "other")), server.pid))

    def test_for_llama_cpp_the_process_the_arm_started_is_the_engine(self):
        self.assertEqual(arms.engine_process(types.SimpleNamespace(server_bin="/b/llama-server"), 4321), 4321)

    def test_a_process_that_cannot_be_read_has_no_environment(self):
        self.assertIsNone(arms.environment_of(2 ** 22 + 12345))

    def test_the_variables_that_are_recorded_are_the_ones_the_engines_and_their_runtimes_read(self):
        for name in ("STRATA_ROUTE_WIN", "GGML_VK_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION", "ROCM_PATH", "AMD_SERIALIZE_KERNEL",
                     "HIPBLASLT_LOG_MASK", "MESA_VK_DEVICE_SELECT", "DRI_PRIME", "LD_LIBRARY_PATH", "OMP_NUM_THREADS"):
            self.assertTrue(name.startswith(arms.ENGINE_ENV_PREFIXES), name)
        for name in ("PATH", "HOME", "ANTHROPIC_API_KEY", "HF_TOKEN", "SSH_AUTH_SOCK", "OVERGEAR_X"):
            self.assertFalse(name.startswith(arms.ENGINE_ENV_PREFIXES), name)


class SetAsideTest(unittest.TestCase):
    def test_what_a_killed_attempt_left_goes_into_a_directory_of_its_own_and_a_second_one_into_the_next(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(arms.set_aside_killed_attempt(folder))  # nothing there
            for name in ("engine.log", "probe.json"):
                with open(os.path.join(folder, name), "w", encoding="utf-8") as stream:
                    stream.write(name)
            os.makedirs(os.path.join(folder, "state", "logs"))
            self.assertEqual(arms.set_aside_killed_attempt(folder), os.path.join(folder, "killed-1"))
            self.assertEqual(sorted(os.listdir(folder)), ["killed-1"])
            self.assertEqual(sorted(os.listdir(os.path.join(folder, "killed-1"))), ["engine.log", "probe.json", "state"])
            self.assertIsNone(arms.set_aside_killed_attempt(folder))  # only an earlier `killed-1`: nothing to move
            with open(os.path.join(folder, "engine.log"), "w", encoding="utf-8") as stream:
                stream.write("the second attempt")
            self.assertEqual(arms.set_aside_killed_attempt(folder), os.path.join(folder, "killed-2"))
            self.assertEqual(sorted(os.listdir(folder)), ["killed-1", "killed-2"])

    def write(self, *parts: str) -> None:
        os.makedirs(os.path.dirname(os.path.join(*parts)), exist_ok=True)
        with open(os.path.join(*parts), "w", encoding="utf-8") as stream:
            stream.write(parts[-1])

    def test_the_run_that_was_disturbed_is_kept_whole_and_a_killed_attempt_at_the_second_is_put_beside_it(self):
        record = {"ok": False, "why": ["CPU 3.00 cores (limit 0.5)"], "start": 1.0, "end": 2.0}
        with tempfile.TemporaryDirectory() as folder:
            for name in ("arm.json", "engine.log", "killed-1/engine.log", "RUNNING.json"):
                self.write(folder, name)
            self.assertIsNone(arms.kept_disturbed(folder))
            arms.keep_disturbed(folder, record, leave=("RUNNING.json",))
            self.assertEqual(sorted(os.listdir(folder)), ["RUNNING.json", "disturbed"])
            kept = os.path.join(folder, "disturbed")
            self.assertEqual(sorted(os.listdir(kept)), ["DISTURBED.json", "arm.json", "engine.log", "killed-1"])  # the attempt that a kill had ended before it is its own
            self.assertEqual(arms.kept_disturbed(folder), record)
            os.remove(os.path.join(folder, "RUNNING.json"))
            self.assertIsNone(arms.set_aside_killed_attempt(folder))  # the kept run is no attempt that a kill ended
            self.write(folder, "engine.log")
            self.assertEqual(arms.set_aside_killed_attempt(folder), os.path.join(folder, "killed-1"))
            self.assertEqual(sorted(os.listdir(folder)), ["disturbed", "killed-1"])
            self.write(folder, "arm.json")
            arms.keep_disturbed(folder, {**record, "why": ["of the second run"]})  # one run is kept, and it is the first
            self.assertEqual((sorted(os.listdir(folder)), arms.kept_disturbed(folder)), (["arm.json", "disturbed", "killed-1"], record))

    def test_a_move_that_a_kill_cut_is_finished_by_the_next_call(self):
        record = {"ok": False, "why": ["gone"], "start": 1.0, "end": 2.0}
        names = ("a.log", "arm.json", "engine.log")
        for cut in range(len(names)):
            with self.subTest(cut=cut), tempfile.TemporaryDirectory() as folder:
                for name in names:
                    self.write(folder, name)
                real, moved = os.rename, []

                def rename(source, target):
                    if len(moved) == cut:
                        raise KeyboardInterrupt
                    moved.append(os.path.basename(source))
                    real(source, target)

                with mock.patch.object(os, "rename", rename), self.assertRaises(KeyboardInterrupt):
                    arms.keep_disturbed(folder, record)
                self.assertTrue(os.path.exists(os.path.join(folder, "arm.json")))  # moved last: while it is here no other run begins
                self.assertEqual(arms.kept_disturbed(folder), record)
                arms.keep_disturbed(folder, arms.kept_disturbed(folder))
                self.assertEqual((os.listdir(folder), sorted(os.listdir(os.path.join(folder, "disturbed")))), (["disturbed"], sorted(("DISTURBED.json", *names))))


class EngineLogsTest(unittest.TestCase):
    def test_reads_increments_of_every_file(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = os.path.join(directory, "a.log"), os.path.join(directory, "b.log")
            reader = arms._EngineLogs([first, second])
            self.assertEqual(reader.read_new(), "")  # neither file exists yet
            with open(first, "w", encoding="utf-8") as stream:
                stream.write("one\n")
            self.assertEqual(reader.read_new(), "one\n")
            with open(first, "a", encoding="utf-8") as stream:
                stream.write("two\n")
            with open(second, "w", encoding="utf-8") as stream:
                stream.write("three\n")
            self.assertEqual(reader.read_new(), "two\nthree\n")
            self.assertEqual(reader.read_new(), "")
            self.assertEqual(reader.read_all(), "one\ntwo\nthree\n")
            self.assertEqual(reader.tail(2), ["two", "three"])

    def settled(self, *moments: float) -> tuple:
        """(what the log holds when `settle` returns, when it returns), on a clock of its own, for a line that the engine writes at each of `moments` (seconds after the answer)."""
        with tempfile.TemporaryDirectory() as directory:
            path, clock, left = os.path.join(directory, "engine.log"), types.SimpleNamespace(now=0.0), list(moments)

            def sleep(seconds: float) -> None:
                clock.now += seconds
                while left and left[0] <= clock.now:
                    with open(path, "a", encoding="utf-8") as stream:
                        stream.write("%g " % left.pop(0))

            with mock.patch.object(arms, "time", types.SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)), \
                    mock.patch.object(arms, "LOG_SETTLE_S", 0.25), mock.patch.object(arms, "LOG_SETTLE_MAX_S", 2.0):
                reader = arms._EngineLogs([path])
                reader.settle()
            return reader.read_all(), clock.now

    def test_the_log_is_at_its_end_after_a_silence_that_counts_from_the_last_line(self):
        for moments, text, until in (((), "", 0.25), ((0.1,), "0.1 ", 0.35), ((0.1, 0.3, 0.5), "0.1 0.3 0.5 ", 0.75), ((0.1, 0.6), "0.1 ", 0.35)):
            with self.subTest(moments=moments):
                said, at = self.settled(*moments)
                self.assertEqual(said, text)  # a line that comes after a longer silence is not waited for
                self.assertAlmostEqual(at, until, delta=0.051)  # it looks every 0.05 s

    def test_an_engine_that_never_stops_writing_is_waited_for_no_longer_than_the_limit(self):
        said, at = self.settled(*(step / 10 for step in range(1, 100)))
        self.assertAlmostEqual(at, 2.0, delta=0.051)
        self.assertGreaterEqual(len(said.split()), 19)


class QuantMatchesTest(unittest.TestCase):
    """`arms.quant_matches`, the one rule of the quantization invariant that `check_invariants` and the intake both use."""

    def test_the_campaigns_quantization_is_either_reading_of_the_file(self):
        for wanted in ("Q8_0", "q8_0", " MOSTLY_Q8_0 ", "UD-IQ1_S", "ud-iq1_s"):
            with self.subTest(wanted=wanted):
                self.assertTrue(arms.quant_matches(wanted, "Q8_0", "UD-IQ1_S"))

    def test_a_reading_that_is_not_there_never_matches(self):
        self.assertTrue(arms.quant_matches("UD-IQ1_S", None, "UD-IQ1_S"))
        self.assertTrue(arms.quant_matches("Q8_0", "Q8_0", None))
        self.assertFalse(arms.quant_matches("Q8_0", None, None))
        self.assertFalse(arms.quant_matches("Q4_K_M", "Q8_0", "UD-IQ1_S"))

    def test_the_readings_are_told_in_the_words_of_the_messages(self):
        self.assertEqual(arms.quant_readings("Q8_0", "UD-IQ1_S"), "general.file_type Q8_0 in its header and the word UD-IQ1_S in its name")
        self.assertEqual(arms.quant_readings(None, None), "no general.file_type in its header and no quantization word in its name")


class FileTypeTest(unittest.TestCase):
    def test_names_of_the_file_types_of_the_models_on_this_machine(self):
        # read from the headers of the Qwen4-35B-A3B files (UD-Q8_K_XL, UD-Q3_K_XL, UD-IQ3_S, UD-IQ4_XS)
        self.assertEqual([arms.file_type_name(n) for n in (7, 12, 26, 30)], ["Q8_0", "Q3_K_M", "IQ3_S", "IQ4_XS"])

    def test_unknown_and_missing(self):
        self.assertEqual(arms.file_type_name(9999), "file type 9999")
        self.assertIsNone(arms.file_type_name(None))


class InvariantsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = fixtures.small_gguf(tmp.name, "m.gguf", **{"general.file_type": 7})
        self.other = fixtures.small_gguf(tmp.name, "other.gguf", **{"general.file_type": 7})
        self.untyped = fixtures.small_gguf(tmp.name, "untyped.gguf")
        # unsloth's dynamic files: the first shard holds only metadata and says Q8_0 in the header whatever the file's name says
        self.dynamic = fixtures.small_gguf(tmp.name, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", **{"general.file_type": 7})
        self.untyped_named = fixtures.small_gguf(tmp.name, "untyped-UD-IQ1_S.gguf")
        self.invariants = {"model": self.model, "quant": "Q8_0", "context": 131072,
                           "files": phases.hash_files([self.model], note=lambda text: None)}

    def check(self, argv, options, path=None, **changes):
        """check_invariants for the arm that runs `path` (default: the campaign's model); `changes` edit the invariants."""
        arms.check_invariants(argv, options, path or self.model, {**self.invariants, **changes})

    def test_arm_with_another_context_is_refused(self):
        with self.assertRaisesRegex(arms.InvariantError, "context"):
            arms.check_invariants(["-c", "65536"], {"max_context": 65536}, self.model, self.invariants)

    def test_the_arm_that_keeps_everything_passes(self):
        self.assertIsNone(self.check(["llama-server", "-c", "131072"], {"max_context": 131072}))
        self.assertIsNone(self.check(["strata-server", "--config", "x.json"], {"max_context": 131072}))  # context in the options only
        self.assertIsNone(self.check(["llama-server", "--ctx-size=131072"], {}))  # in the argument only

    def test_the_context_of_each_source_must_match(self):
        with self.assertRaisesRegex(arms.InvariantError, "context.*options"):
            self.check(["-c", "131072"], {"max_context": 4096})
        with self.assertRaisesRegex(arms.InvariantError, "context.*--ctx-size"):
            self.check(["--ctx-size=4096"], {"max_context": 131072})
        with self.assertRaisesRegex(arms.InvariantError, "context.*--max-context"):
            self.check(["--max-context", "4096"], {"max_context": 131072})

    def test_a_context_that_is_not_a_number_is_refused(self):
        with self.assertRaisesRegex(arms.InvariantError, "context.*lots"):
            self.check(["-c", "lots"], {})

    def test_llama_cpps_underscore_spelling_of_a_flag_is_seen_like_the_hyphen_one(self):
        # `--ctx_size 4096` is `--ctx-size 4096` to llama.cpp (common/arg.cpp replaces `_` in every `--` argument)
        with self.assertRaisesRegex(arms.InvariantError, "context.*--ctx-size is 4096"):
            self.check(["llama-server", "--ctx_size", "4096"], {"max_context": 131072})
        with self.assertRaisesRegex(arms.InvariantError, "context.*--ctx-size is 4096"):
            self.check(["llama-server", "--ctx_size=4096"], {"max_context": 131072})
        self.assertIsNone(self.check(["llama-server", "--ctx_size", "131072"], {}))

    def test_the_engines_own_arguments_count_for_the_context_of_a_strata_arm(self):
        # the server's argv holds none: the adapter's and the arm's flags are in the run config's `args`
        options = {"max_context": 131072}
        self.assertIsNone(arms.check_invariants(["server", "--config", "x"], options, self.model, self.invariants,
                                                ["--native", "m.gguf", "--max-context", "131072", "--spec", "3"]))
        for flag in ("--max-context", "--max-ctx", "--ctx"):
            with self.subTest(flag=flag), self.assertRaisesRegex(arms.InvariantError, "context: engine %s is 4096" % flag):
                arms.check_invariants(["server"], options, self.model, self.invariants, ["--max-context", "131072", flag, "4096"])
        with self.assertRaisesRegex(arms.InvariantError, "context: engine --max-context is 4096"):  # the adapter's own then the arm's: every one counts
            arms.check_invariants(["server"], options, self.model, self.invariants, ["--max-context", "131072", "--max-context", "4096"])

    def test_no_context_at_all_is_refused_because_the_engine_would_choose_its_own(self):
        with self.assertRaisesRegex(arms.InvariantError, "context.*no context"):
            self.check(["llama-server"], {})
        with self.assertRaisesRegex(arms.InvariantError, "context.*no context"):
            self.check(["llama-server"], {"max_context": None})

    def test_another_file_is_refused(self):
        with self.assertRaisesRegex(arms.InvariantError, "model"):
            self.check(["-c", "131072"], {}, path=self.other)
        for flag in (["-m", self.other], ["--model", self.other], ["--model=" + self.other]):
            with self.assertRaisesRegex(arms.InvariantError, "model"):
                self.check(flag + ["-c", "131072"], {})

    def test_the_draft_model_flag_is_not_the_model(self):
        self.assertIsNone(self.check(["-c", "131072", "-md", self.other], {}))

    def test_another_quantization_is_refused_by_the_file_type_of_the_header(self):
        with self.assertRaisesRegex(arms.InvariantError, "quantization.*Q8_0.*Q4_K_M"):
            self.check(["-c", "131072"], {}, quant="Q4_K_M")

    def test_the_quantization_is_compared_without_case_or_the_llama_prefix(self):
        self.assertIsNone(self.check(["-c", "131072"], {}, quant="q8_0"))
        self.assertIsNone(self.check(["-c", "131072"], {}, quant="MOSTLY_Q8_0"))

    def test_a_header_with_no_file_type_and_no_word_in_the_name_cannot_be_checked(self):
        with self.assertRaisesRegex(arms.InvariantError, "quantization.*no general.file_type.*no quantization word"):
            self.check(["-c", "131072"], {}, path=self.untyped, model=self.untyped)

    def test_the_quantization_word_of_the_file_name_is_a_reading_of_the_quantization_too(self):
        """`--quant UD-IQ1_S` is the user's word for a file that its own header calls Q8_0: both readings of the file are the campaign's."""
        for quant in ("UD-IQ1_S", "ud-iq1_s", "Q8_0"):
            with self.subTest(quant=quant):
                self.assertIsNone(self.check(["-c", "131072"], {}, path=self.dynamic, model=self.dynamic, quant=quant))

    def test_a_quantization_that_neither_reading_gives_is_refused_and_both_are_named(self):
        with self.assertRaises(arms.InvariantError) as caught:
            self.check(["-c", "131072"], {}, path=self.dynamic, model=self.dynamic, quant="Q4_K_M")
        message = str(caught.exception)
        self.assertRegex(message, "quantization")
        for named in (self.dynamic, "general.file_type Q8_0", "UD-IQ1_S", "Q4_K_M"):
            self.assertIn(named, message)

    def test_the_word_of_the_name_alone_passes_when_the_header_names_no_type(self):
        self.assertIsNone(self.check(["-c", "131072"], {}, path=self.untyped_named, model=self.untyped_named, quant="UD-IQ1_S"))
        with self.assertRaisesRegex(arms.InvariantError, "no general.file_type.*UD-IQ1_S.*Q8_0"):
            self.check(["-c", "131072"], {}, path=self.untyped_named, model=self.untyped_named, quant="Q8_0")

    def test_a_directory_name_is_not_a_reading_of_the_file(self):
        """The word is the file's basename's: a model in a directory called after another quantization is not that quantization."""
        directory = os.path.join(os.path.dirname(self.model), "Q4_K_M")
        os.makedirs(directory)
        inside = fixtures.small_gguf(directory, "plain.gguf", **{"general.file_type": 7})
        with self.assertRaisesRegex(arms.InvariantError, "quantization"):
            self.check(["-c", "131072"], {}, path=inside, model=inside, quant="Q4_K_M")

    def test_an_unreadable_header_is_refused(self):
        with self.assertRaisesRegex(arms.InvariantError, "quantization.*cannot read"):
            self.check(["-c", "131072"], {}, path="/nonexistent/x.gguf", model="/nonexistent/x.gguf")

    # the model files, recorded once at intake and checked by size and mtime before every arm

    def recorded(self, *paths: str) -> list:
        return phases.hash_files(list(paths), note=lambda text: None)

    def test_files_that_are_as_recorded_pass(self):
        self.assertIsNone(self.check(["-c", "131072"], {}, files=self.recorded(self.model, self.other)))

    def test_a_campaign_whose_files_are_not_recorded_is_refused_and_told_to_run_the_intake(self):
        for files in (None, []):
            with self.assertRaisesRegex(
                    arms.InvariantError, r"^files: the model files are not recorded: run scripts/overgear intake <slug> first$"):
                self.check(["-c", "131072"], {}, files=files)

    def test_a_file_that_changed_size_is_refused_with_both_sizes(self):
        files = self.recorded(self.model)
        with open(self.model, "ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(arms.InvariantError, r"^files: %s changed since intake \(size %d -> %d, mtime" % (
                re.escape(self.model), files[0]["size"], files[0]["size"] + 1)):
            self.check(["-c", "131072"], {}, files=files)

    def test_a_file_that_was_written_again_with_the_same_size_is_refused_by_its_mtime(self):
        files = self.recorded(self.model)
        os.utime(self.model, ns=(files[0]["mtime_ns"] + 10 ** 9, files[0]["mtime_ns"] + 10 ** 9))
        with self.assertRaisesRegex(arms.InvariantError, r"^files: .* changed since intake \(size %d -> %d, mtime_ns %d -> %d\)" % (
                files[0]["size"], files[0]["size"], files[0]["mtime_ns"], files[0]["mtime_ns"] + 10 ** 9)):
            self.check(["-c", "131072"], {}, files=files)

    def test_every_recorded_file_is_checked_and_the_one_that_changed_is_named(self):
        files = self.recorded(self.model, self.other)
        os.utime(self.other, ns=(1, 1))
        with self.assertRaisesRegex(arms.InvariantError, "^files: %s changed since intake" % re.escape(self.other)):
            self.check(["-c", "131072"], {}, files=files)

    def test_a_recorded_file_that_cannot_be_read_any_more_is_refused(self):
        files = self.recorded(self.model, self.other)
        os.remove(self.other)
        with self.assertRaisesRegex(arms.InvariantError, "^files: %s cannot be read, it was recorded at intake: No such file" % re.escape(self.other)):
            self.check(["-c", "131072"], {}, files=files)

    def test_the_other_invariants_are_told_before_the_files(self):
        files = self.recorded(self.model)
        os.utime(self.model, ns=(1, 1))
        with self.assertRaisesRegex(arms.InvariantError, "^context"):
            self.check(["-c", "4096"], {}, files=files)


class PinnedBuildStampTest(ArmsBase):
    """An arm that names no variant runs the launcher's own build: the stamp of its build script is the one thing that says what it was built from (`variants.pinned_stamp`)."""

    STAMP = {"pin": "a" * 40, "patches": "b" * 64, "script": "c" * 64, "tools": {"cmake": "cmake version 4.4.3"}, "since": "2026-12-19T00:00:00+01:00"}

    make_variant = VariantArmTest.make_variant

    def setUp(self):
        super().setUp()
        self.lab = os.path.join(self.work, "lab")
        for target, name, value in ((paths, "lab_root", mock.Mock(return_value=self.lab)), (arms, "REQUIRE_BUILD_STAMP", True)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_an_arm_on_a_build_with_no_stamp_is_refused_with_the_command_that_builds_it(self):
        with self.assertRaisesRegex(arms.ArmError, r"arm 'a1': the llama-vulkan build in .* has no build stamp .*run scripts/build-llama\.sh --backend vulkan"):
            self.run_arm(self.spec(), config=self.config(self.timing_llama()))
        self.assertFalse(os.path.exists(os.path.join(self.out, "a1", "arm.json")), "nothing was started")

    def test_the_stamp_of_a_build_that_is_true_is_in_the_record(self):
        with mock.patch.object(variants, "pinned_stamp", return_value=self.STAMP) as stamped:
            result = self.run_arm(self.spec(), config=self.config(self.timing_llama()))
        self.assertIsNone(result["failed"])
        self.assertEqual(result["build_stamp"], self.STAMP)
        stamped.assert_called_once_with("llama-vulkan", os.path.join(self.work, "llama-vulkan"))

    def test_an_arm_that_runs_a_variant_is_not_asked_for_the_stamp_of_the_launchers_build(self):
        self.make_variant()
        with mock.patch.object(variants, "pinned_stamp", side_effect=AssertionError("the variant was judged by variants.load")):
            result = self.run_arm(self.spec(variant="v1"), config=self.config(self.timing_llama()))
        self.assertIsNone(result["failed"])
        self.assertIsNone(result["build_stamp"])

    def test_the_plan_refuses_it_too_so_that_a_series_is_refused_before_it_is_run(self):
        with self.assertRaisesRegex(arms.ArmError, "has no build stamp"):
            arms.plan_launch(self.spec(), os.path.join(self.out, "a1"), self.config(self.timing_llama()), self.root, None)

    def test_the_identity_of_a_strata_engine_is_its_executable_and_its_servers_python_as_a_variants_is(self):
        adapter = helpers.q4_adapter(self.work)
        found = arms._binary_sha256(adapter)
        self.assertEqual(found, variants.identity("strata-q4", {"exe": adapter.exe, "server": os.path.join(adapter.root, variants.STRATA_SERVER)}))
        self.assertNotEqual(found, hashlib.sha256(open(adapter.exe, "rb").read()).hexdigest())
        with open(os.path.join(adapter.root, "terminal", "serve", "server.py"), "a", encoding="utf-8") as stream:
            stream.write("EDITED = True\n")
        self.assertNotEqual(arms._binary_sha256(adapter), found)
        self.assertEqual(arms.server_sha256(adapter), variants.server_sha256(adapter.root))


if __name__ == "__main__":
    unittest.main()
