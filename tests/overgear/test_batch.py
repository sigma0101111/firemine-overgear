"""overgear.batch: the runner that alternates brain and GPU turns, with the code jobs of test_code.py and a fake launcher.

The jobs are real (`code.new` on the fake checkout of test_trees.py, the fake build script and the fake Claude Code of test_code.py); the launcher is
a small HTTP server that holds an engine (the brain) which `/api/engine/start` loads and a reservation stops, and that records what it was asked.
No GPU, no model, no real Claude Code and no real launcher is touched: the lab, the campaigns and the GPU lock are in a temporary XDG_CACHE_HOME."""

from __future__ import annotations

import contextlib
import fcntl
import io
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import unittest
from datetime import datetime, time as clock_time, timedelta
from unittest import mock

from firemine import config as firemine_config
from firemine import notice
from firemine.registry import Registry
from overgear import arms, batch, brain, checks, cli, clues, code, drivers, explore, fsio, gate, handoff, improve, jobs, launcher, ncnumerics, night, nightwork, numerics, paths, phases, powerlog, reach, repeats, rules, selfcheck, series, trees, variants
from overgear.campaign import Campaign

from . import fast, test_code
from .test_checks import alive, blocks_sigterm
from .test_code import BRAIN, CodeBase, OwnJobs
from .test_explore import around, made_up
from .test_launcher import FakeLauncher, refused_url
from .test_selfcheck import ADDER, FIXED, REPO, added
from .test_trees import PATCH_ONE, PATCH_SIX, PATCH_TWO, git, read, write, write_six_patch

JOB_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "job_env")
CLAUDE = "/bin/true"  # the `claude_code.bin` of the tests: a driver whose argv starts with it is the `claude` driver


class Engine:
    """The launcher's engine as the tests need it: a `/v1/chat/completions` request that names a model makes the launcher switch to it (stop what runs,
    start it) and answers when it has served the request, as the real one does; `/api/gpu/reserve` stops the engine (unless `stops` is false, a launcher
    that did not stop it); `/api/gpu/release` and the rest answer as the real one does. `refuse` is `(status, code, message)` for a launcher that
    refuses the request to load, `refuses` maps a model to `(status, code, message, engine)`: the refusal of a load or a start of that one alone, and the engine in the status from then on (None: it stays as it is).
    `state` is empty for a launcher that is gone. `POST /api/engine/start {model_id, options}` starts the model with those options (409 `engine_busy` while an engine
    is ready, or the refusal of `refuse_start`, `(status, code, message)`; `starts` is every body it took, `refused_starts` the number of times it said
    busy or refused) and `POST /api/engine/stop` stops the engine (`stopped_by_request` counts them, `stops_asked` has their bodies); the options the engine runs with are in `options`
    (None for a load by a `/v1` request, which is the launcher's own choice), and are not in the status, as in the launcher's. `restarts` is true for a
    launcher whose first request after a reservation was served by the user's chat (the brain is ready again as soon as the GPU is released). `calls`
    is every path asked, in order. `on_busy` is called whenever a start was refused (for the engine that runs, or by `refuse_start`: a user who stops it
    or starts one in the meantime), `refuse_stop` is `(status, code, message)` for a stop the launcher refuses, `stuck` makes an accepted start stay
    `starting` for ever, `cut` makes another command stop it before it is ready, `leaves` is the id of a model that the user's chat loads when the GPU is next released (once). `dropped` is true for a launcher that holds the reservation no more
    (a renewal gets its 404), until the next one."""

    def __init__(self, stops: bool = True):
        self.stops = stops
        self.refuse = None
        self.refuses: dict = {}
        self.refuse_start = None
        self.refuse_stop = None
        self.on_busy = None
        self.stuck = False
        self.cut = False
        self.restarts = False
        self.leaves = None
        self.dropped = False
        self.state = {"state": "stopped", "model_id": None}
        self.options = None
        self.holder = None
        self.calls: list = []
        self.starts: list = []
        self.refused_starts = 0
        self.stopped_by_request = 0
        self.stops_asked: list = []

    def answer(self, path: str, n: int, body=None) -> tuple:
        self.calls.append(path)
        if path == "/api/status" and not self.state:
            return None, None
        if path == "/api/status":
            return 200, {"version": "x", "engine": dict(self.state), "gpu_reservation": {"by": "overgear"} if self.holder else None}
        if path == "/v1/chat/completions":
            if self.refuse:
                status, code_, message = self.refuse
                return status, {"error": {"code": code_, "message": message}}
            if body["model"] in self.refuses:
                return self.refusal(body["model"])
            self.state, self.options = {"state": "ready", "model_id": body["model"], "engine": "strata-q4"}, None
            return 200, {"id": "c1", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "."}}]}
        if path == "/api/engine/start":
            if body["model_id"] in self.refuses:
                return self.refusal(body["model_id"])
            if self.refuse_start:
                status, code_, message = self.refuse_start
                self.refused_starts += 1
                if self.on_busy:
                    self.on_busy()
                return status, {"error": {"code": code_, "message": message}}
            if self.state["state"] != "stopped":
                self.refused_starts += 1
                if self.on_busy:
                    self.on_busy()
                return 409, {"error": {"code": "engine_busy", "message": "%s is %s (model %s); stop it first" % (self.state.get("engine"), self.state["state"],
                                                                                                                   self.state["model_id"])}}
            self.starts.append(body)
            self.state, self.options = {"state": "starting" if self.stuck else "stopped" if self.cut else "ready", "model_id": body["model_id"], "engine": "strata-q4"}, body["options"]
            return 202, {"engine": "strata-q4", "state": "starting", "model_id": body["model_id"]}
        if path == "/api/engine/stop":
            if self.refuse_stop:
                status, code_, message = self.refuse_stop
                return status, {"error": {"code": code_, "message": message}}
            if body.get("model_id") in (None, self.state["model_id"]):  # one that names a model stops no other
                self.stopped_by_request += 1
                self.stops_asked.append(body)
                self.state, self.options = {"state": "stopped", "model_id": None}, None
            return 202, {"state": self.state["state"]}
        if path == "/api/gpu/reserve":
            if self.stops:
                self.state, self.options = {"state": "stopped", "model_id": None}, None
            self.holder, self.dropped = "r1", False
            return 200, {"id": "r1", "expires": time.time() + 120}
        if path == "/api/gpu/renew" and self.dropped:
            return 404, {"error": {"code": "unknown_reservation", "message": "no GPU reservation 'r1': released or expired"}}
        if path == "/api/gpu/release":
            self.holder = None
            if self.restarts:
                self.state, self.options = {"state": "ready", "model_id": BRAIN, "engine": "strata-q4"}, None
            if self.leaves:  # the user's chat loaded another model while the GPU was held: once
                self.state, self.options, self.leaves = {"state": "ready", "model_id": self.leaves, "engine": "strata-q4"}, None, None
            return 204, None
        return 200, {"id": "r1", "expires": time.time() + 120}

    def refusal(self, model: str) -> tuple:
        status, code_, message, engine = self.refuses[model]
        self.state = self.state if engine is None else engine
        return status, {"error": {"code": code_, "message": message}}

    def asked(self, *paths_: str) -> list:
        """The calls, in order, that are one of `paths_`."""
        return [path for path in self.calls if path in paths_]


class BatchBase(CodeBase):
    """The fake checkout, build script and Claude Code of CodeBase, a fake launcher, and the lab, the campaigns and the GPU lock in a temporary cache."""

    def setUp(self):
        super().setUp()
        cache = os.path.join(self.scratch, "xdg")
        os.environ["XDG_CACHE_HOME"] = cache  # CodeBase's patch of os.environ gives it back
        # the lab where a detached job looks for it too (`paths.lab_root` of the cache), not CodeBase's scratch/lab
        self.lab = os.path.join(cache, "firemine", "overgear", "lab")
        patcher = mock.patch.object(paths, "lab_root", return_value=self.lab)
        patcher.start()
        self.addCleanup(patcher.stop)
        for module, values in ((launcher, fast.LAUNCHER), (batch, fast.BATCH)):
            for name, value in values.items():
                patcher = mock.patch.object(module, name, value)
                patcher.start()
                self.addCleanup(patcher.stop)
        self.engine = Engine()
        self.fake = FakeLauncher(self.engine.answer, with_body=True)
        self.addCleanup(self.fake.close)
        self.write_config()
        Registry(self.config["data_dir"]).remove(BRAIN)
        self.installed(BRAIN)  # a speed entry of a model whose file is gone is refused
        self.made: list = []  # (job id, driver, mode) of every session the fake driver ran
        self.now = 0.0
        self.slept: list = []  # what a batch outside its window waited, poll by poll
        self.nap: float | None = None  # how far each of those waits moves the clocks (None: by the poll's own length)
        self.on_sleep = None
        for name, replacement in (("_clock", lambda: self.now), ("_wall", self.wall), ("_sleep", self.sleep)):
            patcher = mock.patch.object(batch, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    # ---- helpers

    def wall(self) -> datetime:
        """The local time of the tests: midnight of 2026-12-10, moved by the clock that `tick` moves."""
        return datetime(2026, 12, 10) + timedelta(seconds=self.now)

    def at(self, text: str) -> None:
        """The clocks at `HH:MM` of 2026-12-10."""
        hours, minutes = map(int, text.split(":"))
        self.now = hours * 3600.0 + minutes * 60.0

    def sleep(self, seconds: float) -> None:
        """The wait of a batch outside its window, without waiting: `on_sleep` sees the batch as it waits, then the clocks move."""
        self.slept.append(seconds)
        if self.on_sleep:
            self.on_sleep()
        self.tick(seconds if self.nap is None else self.nap)

    def window(self, start: str = "22:00", end: str = "23:00") -> None:
        """firemine's configuration with the window `start` to `end`."""
        self.write_config(overgear={"window": {"start": start, "end": end}})

    def write_config(self, overgear: dict | None = None, **extra) -> None:
        """firemine's configuration file, at FIREMINE_CONFIG (what `batch.new` and a detached job read): the fake launcher, the registered brain, a
        `claude_code.bin` and a `claude_model` that make the `claude` driver available to a job that names it, and what `overgear` says beside that."""
        # In a folder of its own: a build finds the folder that holds the configuration made again in memory (`selfcheck.without_keys`), and what it writes directly in there is gone with it.
        self.config_file = os.path.join(self.scratch, "configuration", "batch-config.json")
        os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
        data_dir = os.path.join(self.scratch, "data")
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump({"data_dir": data_dir, "state_dir": os.path.join(data_dir, "state"), "port": int(self.fake.url.rsplit(":", 1)[1]),
                       "engine_start_timeout_s": fast.HANG_S, "claude_code": {"model": BRAIN, "bin": CLAUDE}, "overgear": {"claude_model": "sonnet", **(overgear or {})}, **extra}, stream)
        os.environ["FIREMINE_CONFIG"] = self.config_file
        self.config = firemine_config.load(file_path=self.config_file)

    def tick(self, seconds: float = 0.0) -> None:
        self.now += seconds

    def driven(self, mode="edit", seconds: float = 0.0):
        """A session runner for `batch.run`: the fake Claude Code in `mode` (a string, or a function of the job's id and the driver that returns one);
        each session takes `seconds` of the tests' clock."""
        def run(argv, env, cwd, log_path):
            code_id = os.path.basename(cwd)
            driver = "claude" if argv[0] == CLAUDE else "local"
            chosen = mode(code_id, driver) if callable(mode) else mode
            self.made.append((code_id, driver, chosen))
            self.tick(seconds)
            return self.runner(chosen)(argv, env, cwd, log_path)
        return run

    def new_batch(self, codes, speed=(), budget: int = 60, cap: int | None = 2) -> str:
        return batch.new(list(codes), list(speed), budget, cap)

    def run_batch(self, batch_id: str, mode="edit", seconds: float = 0.0) -> int:
        return batch.run(batch_id, self.config, note=self.notes.append, runner=self.driven(mode, seconds))

    def data(self, batch_id: str = "b1") -> dict:
        return batch.Batch.open(batch_id).read()

    def states(self, *codes) -> list:
        return [code.load(each)["state"] for each in codes]

    def loads(self) -> list:
        """The model of every request that made the launcher load one, in order."""
        return [body["model"] for path, body, _authorization in self.fake.records if path == "/v1/chat/completions"]

    def ran_on(self) -> list:
        """(the job, the model that its session was started with) of every session, in order."""
        return [(os.path.basename(session["cwd"]), session["argv"][session["argv"].index("--model") + 1]) for session in self.sessions]

    def checked(self, model_id: str, passed: bool = True) -> None:
        """The record that a works check of the registered model `model_id` leaves (`overgear.brain`). A model that passed can take the place of a brain that does not start."""
        brain_id = brain.new(model_id, self.config)
        path = Registry(self.config["data_dir"]).get(model_id)["path"]
        found = os.stat(path)
        fsio.write_json(os.path.join(self.lab, "brains", brain_id, "BRAIN.json"),
                        {**brain.load(brain_id), "file": {"path": path, "bytes": found.st_size, "mtime_ns": found.st_mtime_ns}, "engine": "strata-q4", "state": "done" if passed else "kept",
                         "works": {"passed": passed, "why": None if passed else "la sua risposta non riporta quello che il comando ha scritto", "log": "/logs/works-1.log", "seconds": 1.0}})

    def does_not_start(self, model_id: str, code_: str = "launch_failed") -> None:
        """The launcher refuses this model with `code_` from now on, and starts every other one."""
        failed = {"state": "failed", "model_id": model_id, "engine": "strata-q4"} if code_ == "launch_failed" else None  # what cannot start at all is refused before anything is stopped
        self.engine.refuses[model_id] = (502, code_, "%s did not load: out of memory" % model_id, failed)

    def lock_is_free(self) -> bool:
        os.makedirs(os.path.dirname(paths.gpu_lock_path()), exist_ok=True)
        with open(paths.gpu_lock_path(), "a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    def gpu_check(self, name="five", took_effect=True, **fields):
        return self.check(name, took_effect, gpu=True, **fields)

    def twice(self):
        """A check that the unchanged base passes (no line `int five`), the first attempt's change fails (the fake driver adds one) and the fix attempt's passes
        (it adds a second): a check that passes on the base, as every check that is not `took_effect` must, and fails once on the way."""
        return self.gpu_check("twice", took_effect=False, argv=["sh", "-c", 'test "$(grep -c "^int five" "$1")" != 1', "sh", "{tree}/src/core.c"])

    def campaign(self, slug="exam-brain"):
        return Campaign.create(paths.campaign_root(), Registry(self.config["data_dir"]).get(BRAIN)["path"], "Q8_0", 4096, slug)

    def speed_entry(self, code_id="c1", sid="exam-x1", campaign="exam-brain", **fields) -> dict:
        return {"code": code_id, "exam": "x1", "campaign": campaign, "sid": sid, "old_variant": "answer-x1",
                "spec": {"model_id": BRAIN, "engine": "strata-q4", "options": {}, "config_patch": None, "workloads": ["u2"]}, "numerics": False, **fields}

    def diario(self, batch_id="b1") -> str:
        return read(os.path.join(self.lab, "batches", batch_id), "DIARIO.md")


class NewTest(BatchBase):
    def test_new_makes_the_dossier_and_numbers_the_batches(self):
        first, second = self.make()["id"], self.make()["id"]
        self.assertEqual(batch.new([first], [], 30, 2), "b1")
        self.assertEqual(batch.new([second], [], 45), "b2")  # the cap is the configuration's: 2 by default
        directory = os.path.join(self.lab, "batches", "b1")
        self.assertEqual(sorted(os.listdir(directory)), ["BATCH.json", "DIARIO.md"])
        data = self.data("b1")
        self.assertEqual(list(data), ["id", "created", "codes", "speed", "budget_minutes", "brain", "claude_cap", "claude_used", "turns", "waiting_s", "state", "why"])
        self.assertEqual((data["id"], data["codes"], data["speed"], data["budget_minutes"], data["brain"], data["claude_cap"], data["claude_used"], data["turns"],
                          data["waiting_s"], data["state"], data["why"]), ("b1", ["c1"], [], 30, None, 2, 0, [], 0.0, "new", None))
        self.assertRegex(data["created"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
        self.assertEqual(self.data("b2")["claude_cap"], 2)
        self.assertIn("batch b1: 1 code jobs (c1)", self.diario())

    def test_the_entries_of_a_job_are_found_in_every_batch(self):
        self.campaign()
        first, other = self.make()["id"], self.make()["id"]
        self.assertEqual(batch.entries_of(first), [])  # no batch yet
        for number in range(1, 11):  # b10 comes after b9
            self.new_batch([first, other], [self.speed_entry(first, sid="s%d" % number), self.speed_entry(other, sid="o%d" % number)])
        os.makedirs(os.path.join(self.lab, "batches", "b11"))  # one that is being made
        found = batch.entries_of(first)
        self.assertEqual([(entry["batch"], entry["sid"], entry["state"]) for entry in found], [("b%d" % number, "s%d" % number, "waiting") for number in range(1, 11)])

    def test_a_refusal_is_told_before_the_batch_is_made(self):
        campaign = self.campaign()
        job = self.make()["id"]
        entry = self.speed_entry(job)
        self.assertIsNone(batch.refusal(job, entry))
        gone = self.speed_entry(job, sid="exam-x2")
        gone["spec"]["model_id"] = "deleted"
        os.makedirs(os.path.join(campaign.dir, "series", "exam-x1"))
        for each, words in ((entry, "series 'exam-x1' exists"), (gone, "deleted is no registered model whose file is on the disk"), (self.speed_entry(job, campaign="none"), "none")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words) as raised:
                self.new_batch([job], [each])
            self.assertEqual(batch.refusal(job, each), str(raised.exception))
        self.assertFalse(os.path.exists(os.path.join(self.lab, "batches")))

    def test_the_cap_of_claude_is_the_configurations_when_not_given(self):
        self.write_config(overgear={"claude_attempts": 5})
        self.assertEqual(self.data(batch.new([self.make()["id"]], [], 30))["claude_cap"], 5)

    def test_a_brain_that_cannot_be_loaded_is_refused_and_leaves_nothing(self):
        job = self.make()["id"]
        os.unlink(self.installed("deleted"))
        for gone in ("nobody-q4", "deleted"):
            with self.subTest(brain=gone):
                with self.assertRaisesRegex(batch.BatchError, "^the brain %s is no registered model whose file is on the disk; `scripts/firemine models` lists them" % gone):
                    batch.new([job], [], 30, 2, brain=gone)
        self.assertFalse(os.path.exists(os.path.join(self.lab, "batches")))
        self.assertEqual(self.data(batch.new([job], [], 30, 2, brain=os.path.basename(self.installed("second-q4"))[:-len(".gguf")]))["brain"], "second-q4")
        self.assertIn("Claude may make 2 attempts, the brain is second-q4", self.diario())

    def test_the_dossier_is_what_jobs_asks_of_a_campaign(self):
        found = batch.Batch.open(self.new_batch([self.make()["id"]]))
        self.assertEqual(found.state, {"slug": "lab-batch-b1", "invariants": {"model": None}})
        self.assertEqual(found.dir, os.path.join(self.lab, "batches", "b1"))
        self.assertIsNone(found.add_job("j1"))
        found.journal("job", "job j1 started")
        self.assertIn("job j1 started", self.diario())
        self.assertEqual(found.named().state["slug"], "b1")  # what `batch wait` is told: the id

    def test_what_a_batch_cannot_be_made_of_is_refused_and_leaves_nothing(self):
        job = self.make()["id"]
        for codes, speed, budget, cap, pattern in (
                ([], [], 30, 2, "needs a list"), ([job, job], [], 30, 2, "named twice"), (["c9"], [], 30, 2, "no code job c9"),
                (["bogus"], [], 30, 2, "no code job"), ([job], [], 0, 2, "whole number of minutes"), ([job], [], True, 2, "whole number of minutes"),
                ([job], [], 30, -1, "whole number"), ([job], [{"code": job}], 30, 2, "needs the keys"),
                ([job], [dict(self.speed_entry(job), nonsense=1)], 30, 2, "unknown key nonsense"),
                ([job], [self.speed_entry("c9")], 30, 2, "not one of the batch's"),
                ([job], [self.speed_entry(job, campaign="nobody")], 30, 2, "no campaign 'nobody'")):
            with self.subTest(codes=codes, speed=speed, budget=budget, cap=cap):
                with self.assertRaisesRegex(ValueError, pattern):
                    batch.new(codes, speed, budget, cap)
        self.assertFalse(os.path.exists(os.path.join(self.lab, "batches")))

    def test_a_speed_entry_is_checked_as_the_series_it_will_make(self):
        job = self.make()["id"]
        self.campaign()
        bad = self.speed_entry(job)
        bad["spec"] = {**bad["spec"], "workloads": ["no-such-workload"]}
        with self.assertRaisesRegex(series.SeriesError, "unknown workload"):
            batch.new([job], [bad], 30, 2)
        twice = [self.speed_entry(job), self.speed_entry(job)]
        with self.assertRaisesRegex(batch.BatchError, "this series name twice"):
            batch.new([job], twice, 30, 2)
        batch_id = batch.new([job], [self.speed_entry(job)], 30, 2)
        entry = self.data(batch_id)["speed"][0]
        self.assertEqual((entry["state"], entry["why"], entry["old_variant"]), ("waiting", None, "answer-x1"))
        self.assertEqual(list(entry), ["code", "exam", "campaign", "sid", "old_variant", "spec", "numerics", "state", "why"])
        self.assertIs(entry["numerics"], False)

    def test_numerics_is_true_false_or_always_before_the_run_and_a_record_is_the_runners_alone(self):
        job = self.make()["id"]
        self.campaign()
        for numerics_ in (True, False, "always"):
            with self.subTest(numerics=numerics_):
                batch_id = batch.new([job], [self.speed_entry(job, numerics=numerics_)], 30, 2)
                self.assertEqual(self.data(batch_id)["speed"][0]["numerics"], numerics_)
                self.assertIs(type(self.data(batch_id)["speed"][0]["numerics"]), type(numerics_))
        for bad in ("yes", "Always", 1, None, {"state": "passed", "why": None, "dir": "/x"}):
            with self.subTest(numerics=bad):
                with self.assertRaisesRegex(batch.BatchError, 'numerics must be true, false or "always"'):
                    batch.new([job], [self.speed_entry(job, numerics=bad)], 30, 2)
        absent = {key: value for key, value in self.speed_entry(job).items() if key != "numerics"}  # the key is optional: absent is false
        self.assertIs(self.data(batch.new([job], [absent], 30, 2))["speed"][0]["numerics"], False)


class SpeedEntryTest(BatchBase):
    def test_speed_entry_is_the_entry_of_an_exam_or_a_scouted_job(self):
        options, workloads = {"max_context": 4096}, ["u2", "u5"]
        entry = batch.speed_entry("c1", "exam-brain", "scout-1234567", "llama-vulkan-0123456789ab", BRAIN, "strata-q4", options, workloads)
        self.assertEqual(entry, {"code": "c1", "exam": None, "campaign": "exam-brain", "sid": "scout-1234567", "old_variant": "llama-vulkan-0123456789ab",
                                 "spec": {"model_id": BRAIN, "engine": "strata-q4", "options": {"max_context": 4096}, "config_patch": None,
                                          "workloads": ["u2", "u5"]}, "numerics": False})
        self.assertEqual(list(entry), list(batch.SPEED_KEYS) + ["numerics"])  # `no_numerics` is there only when its maker has a reason to give
        self.assertEqual(list(batch.speed_entry("c1", "exam-brain", "s", None, BRAIN, "strata-q4", {}, ["u2"], no_numerics="x")), list(batch.SPEED_KEYS) + list(batch.SPEED_OPTIONAL))
        self.assertIs(batch.speed_entry("c1", "exam-brain", "s", None, BRAIN, "strata-q4", {}, ["u2"], numerics=True)["numerics"], True)
        self.assertEqual(batch.speed_entry("c1", "exam-brain", "s", None, BRAIN, "strata-q4", {}, ["u2"], numerics=batch.NUMERICS_ALWAYS)["numerics"], "always")
        self.assertEqual(list(entry["spec"]), list(batch.SPEC_KEYS))
        options["ubatch"] = 256  # the entry keeps its own copies
        workloads.append("w4")
        self.assertEqual((entry["spec"]["options"], entry["spec"]["workloads"]), ({"max_context": 4096}, ["u2", "u5"]))
        patch = {"strata": {"kv_type": "q8_0"}}
        exam = batch.speed_entry("c1", "exam-brain", "exam-x1", "answer-x1", BRAIN, "strata-q4", {}, ["u2"], exam="x1", config_patch=patch)
        self.assertEqual((exam["exam"], exam["spec"]["config_patch"]), ("x1", {"strata": {"kv_type": "q8_0"}}))
        patch["strata"]["kv_type"] = "f16"
        self.assertEqual(exam["spec"]["config_patch"], {"strata": {"kv_type": "q8_0"}})

    def test_the_batch_takes_it_as_it_is(self):
        job = self.make()["id"]
        self.campaign()
        entry = batch.speed_entry(job, "exam-brain", "scout-1234567", "answer-x1", BRAIN, "strata-q4", {}, ["u2"])
        batch_id = batch.new([job], [entry], 30, 2)
        self.assertEqual({key: value for key, value in self.data(batch_id)["speed"][0].items() if key not in ("state", "why")}, entry)


class MakeSpeedSeriesTest(BatchBase):
    def test_the_abba_is_the_old_variant_against_the_jobs_own(self):
        job = self.make()
        campaign = self.campaign()
        code.set_state(job, "passed")
        batch.make_speed_series(self.speed_entry(job["id"]))
        made = series.load(campaign, "exam-x1")
        self.assertEqual((made["kind"], made["order"]), ("abba", ["old1", "new1", "new2", "old2"]))
        self.assertEqual({arm["name"]: arm["variant"] for arm in made["arms"]}, {"old1": "answer-x1", "old2": "answer-x1", "new1": "c1", "new2": "c1"})
        self.assertEqual({(arm["model_id"], arm["engine"], tuple(arm["workloads"])) for arm in made["arms"]}, {(BRAIN, "strata-q4", ("u2",))})
        self.assertEqual(made["compare"], [{"old": ["old1", "old2"], "new": ["new1", "new2"], "workloads": ["u2"], "targets": {}}])

    def test_a_job_that_has_not_passed_has_no_series(self):
        job = self.make()
        campaign = self.campaign()
        for state in ("new", "built", "failed", "refused"):
            with self.subTest(state=state):
                code.set_state(job, state)
                with self.assertRaisesRegex(batch.BatchError, "is %s, not passed" % state):
                    batch.make_speed_series(self.speed_entry(job["id"]))
        self.assertFalse(os.path.exists(os.path.join(campaign.dir, "series")))


class TurnsTest(BatchBase):
    def test_one_gpu_turn_then_brain_turn_then_gpu_turn(self):
        """The took-effect check of a job that needs the GPU runs on the base in a GPU turn; the brain makes the attempt in the brain turn; the checks of the
        attempt run in the next GPU turn."""
        job = self.make(checks_=[self.gpu_check()])["id"]
        batch_id = self.new_batch([job])
        order: list = []
        real = batch.checks.run

        def spy(check, variant, config, out_dir, **kwargs):
            order.append(("check", variant["id"], self.engine.holder, self.lock_is_free()))
            return real(check, variant, config, out_dir, **kwargs)

        real_attempt = code.attempt

        def attempt(*args, **kwargs):
            order.append(("attempt", self.engine.holder, self.lock_is_free()))
            return real_attempt(*args, **kwargs)

        with mock.patch.object(batch.checks, "run", spy), mock.patch.object(code, "attempt", attempt):
            self.assertEqual(self.run_batch(batch_id), 0)
        base = code.base_variant_id(code.load(job)["tree"], None)
        self.assertEqual(order, [("check", base, "r1", False),  # on the base, inside the hold: the reservation stands and the lock is taken
                                 ("attempt", None, False),  # in the brain turn: the lock, and no reservation, which would refuse the load of the brain
                                 ("check", job, "r1", False)])
        self.assertEqual([turn["kind"] for turn in self.data()["turns"]], ["gpu", "brain", "gpu"])
        self.assertTrue(all(turn["end"] and turn["start"] <= turn["end"] for turn in self.data()["turns"]))
        # what the launcher was asked: the brain is looked for before each check, and loaded for the attempt by a request that names it
        self.assertEqual(self.engine.asked("/api/gpu/reserve", "/v1/chat/completions", "/api/engine/stop", "/api/gpu/release"),
                         ["/api/gpu/reserve", "/api/gpu/release",  # the took-effect check
                          "/v1/chat/completions", "/api/engine/stop",  # the request that names the brain, and the end of the brain turn
                          "/api/gpu/reserve", "/api/gpu/release"])  # the check of the attempt
        loads = [record for record in self.fake.records if record[0] == "/v1/chat/completions"]
        self.assertEqual([record[1] for record in loads], [{"model": BRAIN, "messages": [{"role": "user", "content": "."}], "max_tokens": 1}])
        self.assertEqual((self.states(job), self.data()["state"], self.data()["why"]), (["passed"], "done", None))
        self.assertTrue(self.lock_is_free())
        self.assertEqual(code.load(job)["base_variant"], base)
        self.assertEqual(self.made, [(job, "local", "edit")])

    def test_a_job_that_needs_no_gpu_never_asks_for_it(self):
        job = self.make(checks_=[self.check(took_effect=True), self.check("also", took_effect=False, argv=["test", "-d", "{tree}/src"])])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["passed"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])  # the checks ran outside a turn, right after the base build and the attempt
        self.assertEqual([turn["kind"] for turn in self.data()["turns"]], ["brain"])

    def test_took_effect_that_passes_on_base_refuses_the_job(self):
        always = {"name": "always", "argv": ["true"], "took_effect": True}
        job = self.make(checks_=[always])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        after = code.load(job)
        self.assertEqual(after["state"], "refused")
        self.assertRegex(after["why"], r"^no check that can fail: check always passes on the unchanged base")
        self.assertEqual((self.made, after["attempts"], self.engine.asked("/api/gpu/reserve")), ([], [], []))  # no driver, no GPU
        self.assertIn("job c1 refused: no check that can fail", self.diario())
        self.assertEqual(self.data()["state"], "done")  # a refused job is a verdict: nothing is left to run

    def test_a_took_effect_check_on_the_gpu_that_passes_on_base_is_refused_in_the_turn(self):
        job = self.make(checks_=[self.gpu_check("always", argv=["true"])])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["refused"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), ["/api/gpu/reserve"])
        self.assertEqual(self.made, [])

    def test_every_took_effect_check_must_fail_on_the_base(self):
        """One that fails and one that passes: the passing one proves nothing about the change."""
        job = self.make(checks_=[self.check("fails"), {"name": "passes", "argv": ["true"], "took_effect": True}])["id"]
        self.run_batch(self.new_batch([job]))
        self.assertEqual(self.states(job), ["refused"])
        self.assertIn("check passes passes on the unchanged base", code.load(job)["why"])

    def test_a_check_that_cannot_be_run_on_the_base_is_refused_and_one_that_does_not_finish_there_stops_the_batch_with_the_job_as_it_was(self):
        job = self.make(checks_=[self.check("badfill", argv=["true", "{model:nobody}"])])["id"]
        self.run_batch(self.new_batch([job]))
        self.assertRegex(code.load(job)["why"], "no check that can fail: check badfill cannot run on the base")
        # a check that is stopped at its timeout says nothing about the job: the card hung, the machine was busy. The job is not refused for it for good.
        slow = self.make(checks_=[self.check("slow", argv=["sleep", str(fast.LIVES_S)], timeout_s=1)])["id"]
        batch_id = self.new_batch([slow])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(self.states(slow), ["new"])
        self.assertRegex(self.data(batch_id)["why"], r"did not finish on the base .* \(timed out after 1 s; its log is .*slow\.log\): nothing is kept of it and no job is refused for it")

    def test_the_base_variant_is_built_once_for_the_jobs_of_the_same_base(self):
        first, second = self.make()["id"], self.make()["id"]
        builds = []
        real = batch.variants.build

        def spy(family, tree, variant_id, *args, **kwargs):
            builds.append(variant_id)
            return real(family, tree, variant_id, *args, **kwargs)

        with mock.patch.object(batch.variants, "build", spy):
            self.assertEqual(self.run_batch(self.new_batch([first, second])), 0)
        base = code.base_variant_id(code.load(first)["tree"], None)
        self.assertEqual(builds.count(base), 1)
        self.assertEqual({code.load(each)["base_variant"] for each in (first, second)}, {base})
        # the base is a tree of its own in the lab, built where it stays
        self.assertTrue(os.path.isfile(os.path.join(self.lab, "variants", base, "variant", "VARIANT.json")))
        self.assertTrue(os.path.isdir(os.path.join(self.lab, "variants", base, "tree")))

    def test_a_base_that_does_not_build_refuses_the_job(self):
        job = self.make()["id"]
        real = batch.variants.build

        def broken(*args, **kwargs):
            raise batch.variants.VariantError("the build of variant x failed (build-fake.sh exited 3)\nthe log")

        with mock.patch.object(batch.variants, "build", broken):
            self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["refused"])
        self.assertIn("the base variant is not there to try the checks on: the build of variant x failed", code.load(job)["why"])

    def test_a_base_build_that_does_not_end_is_stopped_with_its_whole_group_and_refuses_the_job(self):
        """The base variant is built under the same bounded run as a job's (`code.bounded_run`): a build that outlives `code.BUILD_TIMEOUT_S` is stopped,
        with what it started, and the job is refused with the reason."""
        marker = os.path.join(self.scratch, "base-hangs")
        write(self.scratch, "scripts/build-fake.sh", test_code.FAKE_BUILD.replace(
            'echo "building $TREE into $OUT"\n', 'echo "building $TREE into $OUT"\nif [ -e "%s" ]; then sleep %d & echo "$$ $!" > "%s.pids"; wait; fi\n' % (marker, fast.LIVES_S, marker))
            % {"pin": self.pin})
        os.chmod(self.script, 0o755)
        write(self.scratch, "base-hangs", "")
        job = self.make()["id"]
        real = code.bounded_run

        def bounded_run(on_start, step):  # the limit counts from the moment when the script has started its child, as in `test_code.BoundedProcessesTest`
            return real(lambda pgid: (on_start(pgid), fast.until(lambda: self.pids(marker + ".pids"))), step)

        with mock.patch.object(code, "BUILD_TIMEOUT_S", 0.5), mock.patch.object(code, "bounded_run", bounded_run):
            self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        after = code.load(job)
        self.assertEqual(after["state"], "refused")
        self.assertIn("the base variant is not there to try the checks on: the build of the base variant", after["why"])
        self.assertIn("timed out after 0.5 s", after["why"])
        for pid in read(self.scratch, "base-hangs.pids").split():
            self.assertFalse(alive(int(pid)), "the base build's group is stopped: %s" % pid)
        self.assertEqual(self.made, [])

    def test_without_bwrap_the_batch_stops_with_the_way_out_and_refuses_no_job(self):
        """The walls of a build (`selfcheck.without_keys`) are the machine's lack and nothing of the job's: it is not refused for good for a program that the user has to install."""
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        real = shutil.which
        with mock.patch.object(shutil, "which", lambda name, *args, **kwargs: None if name == "bwrap" else real(name, *args, **kwargs)), self.assertRaises(selfcheck.SelfcheckError):
            self.run_batch(batch_id)
        data = self.data(batch_id)
        self.assertEqual((data["state"], self.states(job)), ("stopped", ["new"]))
        self.assertRegex(data["why"], "bwrap is not installed, .*; install bubblewrap$")

    def test_the_base_build_is_a_step_of_the_cpu_in_the_load_log(self):
        """Review 8, finding 4: the build of the base variant is hours of every core outside the GPU turn, and had no step in the load log."""
        seen = []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            seen.append((step, more))
            yield

        job = self.make()["id"]
        with mock.patch.object(powerlog, "watching", watching):
            self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual([more for step, more in seen if step.startswith("batch build of base variant ")], [{"gpu": False}])

    def test_a_base_build_that_the_machine_went_off_with_stops_the_batch_with_the_sentence_and_builds_nothing(self):
        def refused(step, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with mock.patch.object(powerlog, "guard", refused):
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        data = self.data(batch_id)
        self.assertEqual(data["state"], "stopped")
        self.assertIn("with this step under way: batch build of base variant", data["why"])
        self.assertIn("batch resume %s" % batch_id, data["why"])
        self.assertIn(powerlog.FLAG, data["why"])
        self.assertEqual(self.made, [])

    def test_a_failed_check_sends_the_job_back_to_a_brain_turn(self):
        """`twice` passes on the base, fails with the one line the fake driver adds in the first attempt, and passes with the two of the fix attempt."""
        twice = self.twice()
        job = self.make(checks_=[self.gpu_check(), twice])["id"]
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), 0)
        after = code.load(job)
        self.assertEqual(after["state"], "passed")
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "failed"), (2, "passed")])
        self.assertIn("checks failed: twice", after["attempts"][0]["why"])
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu", "brain", "gpu", "brain", "gpu"])
        self.assertEqual(len(self.made), 2)
        self.assertEqual(after["drivers_used"], {"local": 2})  # the brain made both: Claude was not asked

    def test_a_driverless_job_is_built_by_the_runner_not_by_a_driver(self):
        job = self.make("port", change=test_code.PortTest.CLEAN, checks_=[self.check("takes-an-int", argv=["grep", "-q", "two(int)", "{tree}/src/core.c"])])
        self.assertTrue(job["driverless"])
        self.assertEqual(self.run_batch(self.new_batch([job["id"]])), 0)
        after = code.load(job["id"])
        self.assertEqual((after["state"], self.made, after["drivers_used"]), ("passed", [], {}))
        self.assertEqual([(each["n"], each["driver"], each["outcome"]) for each in after["attempts"]], [(1, None, "passed")])
        self.assertEqual(self.engine.asked("/v1/chat/completions"), [])  # no driver, so no brain

    def test_a_driverless_job_whose_checks_fail_goes_to_a_driver(self):
        job = self.make("port", change=test_code.PortTest.CLEAN)  # the change does not add `five`, which its check asks for
        self.assertEqual(self.run_batch(self.new_batch([job["id"]])), 0)
        after = code.load(job["id"])
        self.assertEqual((after["state"], self.made), ("passed", [(job["id"], "local", "edit")]))
        self.assertEqual([(each["n"], each["driver"], each["outcome"]) for each in after["attempts"]], [(1, None, "failed"), (2, "local", "passed")])


class DriverlessMachineTest(BatchBase):
    """A clean upstream commit whose check hung with the card is a commit that nothing has judged. It went to the brain as a repair, the session that rightly changed nothing got `no change`, the next one
    `no change since attempt 2`, and the commit was lost with two sessions spent on it."""

    CHECK = {"name": "ops", "argv": ["grep", "-q", "two(int)", "{tree}/src/core.c"], "took_effect": True}

    def port(self, **fields) -> str:
        job = self.make("port", change=test_code.PortTest.CLEAN, checks_=[self.CHECK], **fields)
        self.assertTrue(job["driverless"])
        return job["id"]

    def hangs(self, times: int):
        """`checks.run` whose first `times` runs on a job's variant end at the check's timeout, as they do on a card that hung."""
        real, left = batch.checks.run, [None] * times

        def run(check, variant, config, out_dir, **kwargs):
            found = real(check, variant, config, out_dir, **kwargs)
            if variant["id"].startswith("fake-") or not left:
                return found
            left.pop()
            return {**found, "passed": False, "exit": None, "why": "timed out after 1800 s"}

        patcher = mock.patch.object(batch.checks, "run", run)
        patcher.start()
        self.addCleanup(patcher.stop)

    def attempts(self, job: str) -> list:
        return [(each["n"], each["driver"], each["outcome"]) for each in code.load(job)["attempts"]]

    def test_overgear_asks_the_machine_again_before_it_asks_a_driver(self):
        self.hangs(1)
        for fields in ({}, {"drivers": []}):  # a bump's final job has no driver to go to: the machine's fault ended it for good
            with self.subTest(**fields):
                job = self.port(**fields)
                self.assertEqual(self.run_batch(self.new_batch([job])), 0)
                self.assertEqual((self.states(job), self.made), (["passed"], []))
            self.hangs(1)

    def test_the_retry_is_recorded_as_overgears_own_attempt(self):
        self.hangs(1)
        job = self.port()
        self.run_batch(self.new_batch([job]))
        self.assertEqual(self.attempts(job), [(1, None, "failed"), (2, None, "passed")])
        self.assertIn("job %s: attempt 1 failed: checks failed: ops" % job, self.diario())

    def test_a_machine_that_ends_it_twice_sends_it_to_a_driver_whose_session_may_leave_it_as_it_is(self):
        self.hangs(2)
        job = self.port()
        self.assertEqual(self.run_batch(self.new_batch([job]), mode="nothing"), 0)
        self.assertEqual(self.states(job), ["passed"], code.load(job)["why"])
        self.assertEqual(self.attempts(job), [(1, None, "failed"), (2, None, "failed"), (3, "local", "passed")])

    def test_a_job_with_no_driver_that_the_machine_ends_twice_is_failed(self):
        self.hangs(2)
        job = self.port(drivers=[])
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual((code.load(job)["state"], code.load(job)["why"]), ("failed", "no driver has attempts left; the last attempt: checks failed: ops"))
        self.assertEqual(self.attempts(job), [(1, None, "failed"), (2, None, "failed")])


class BaseAtAnotherCommitTest(BatchBase):
    """`build_base`: the base variant of a job is made from what the job recorded, not from what the build script and the family's patches say now: the
    commit, the repository it comes from and the directory of the patches, with the digest of every patch."""

    def spy_builds(self) -> dict:
        """What `variants.build` was asked to build, by variant id: the tree it was given (the real build goes on)."""
        seen: dict = {}
        real = batch.variants.build

        def spy(family, tree, variant_id, *args, **kwargs):
            seen[variant_id] = tree
            return real(family, tree, variant_id, *args, **kwargs)

        patcher = mock.patch.object(batch.variants, "build", spy)
        patcher.start()
        self.addCleanup(patcher.stop)
        return seen

    def test_build_base_uses_the_jobs_pin_and_source(self):
        mirror, second = self.make_mirror()
        job = self.make(base={"pin": second, "source": mirror, "patch_dir": self.patch_dir})
        seen = self.spy_builds()
        self.assertEqual(self.run_batch(self.new_batch([job["id"]])), 0)
        self.assertEqual((self.states(job["id"]), code.load(job["id"])["why"]), (["passed"], None))
        base = code.base_variant_id(job["tree"], None)
        self.assertEqual(code.load(job["id"])["base_variant"], base)
        self.assertEqual(sorted(seen), sorted([base, job["id"]]))  # the base of the commit, and the job's own build
        self.assertEqual((seen[base]["pin"], seen[base]["source"], seen[base]["patch_dir"]), (second, mirror, self.patch_dir))
        tree = os.path.join(self.lab, "variants", base, "tree")
        self.assertEqual(seen[base]["dest"], tree)
        self.assertEqual(git(tree, "rev-parse", "HEAD^").strip(), second)  # the script's pin is the first commit: not that one
        self.assertEqual(read(tree, "src/second.c"), "int second(void);\n")
        self.assertEqual(read(tree, "src/core.c"), test_code.UPSTREAM_FILES["src/core.c"] + "int four(int);\n")  # the base patches, as the job's tree has them
        self.assertEqual(sorted(self.worktrees(mirror)), sorted([mirror, tree, job["tree"]["dest"]]))  # both are worktrees of the mirror
        self.assertEqual(self.worktrees(), [self.checkout])  # the checkout was not asked for anything

    def test_build_base_reads_the_patches_from_the_jobs_patch_directory(self):
        mirror, second = self.make_mirror()
        other = write_six_patch(self.scratch)
        job = self.make(patches=[PATCH_SIX], base={"pin": second, "source": mirror, "patch_dir": other})
        self.assertEqual(self.run_batch(self.new_batch([job["id"]])), 0)
        self.assertEqual((self.states(job["id"]), code.load(job["id"])["why"]), (["passed"], None))
        self.assertEqual(read(os.path.join(self.lab, "variants", code.base_variant_id(job["tree"], None), "tree"), "src/six.c"), "int six(void);\n")

    def test_a_job_whose_patch_changed_is_refused_alone_and_the_batch_goes_on(self):
        """A job made with a patch file that has changed since cannot have its base made again (the base would be filed under the id of the old patch): that job is refused,
        as one whose patch file is gone is, and the other jobs of the batch are run: one stale job must not stop the batch on every resume."""
        stale, fresh = self.make(), self.make(patches=[PATCH_ONE])  # another base: the patch that changes is not one of its patches
        original = read(self.patch_dir, PATCH_TWO)
        write(self.patch_dir, PATCH_TWO, original.replace("four(int)", "four(long)"))  # what an adopted change of a patch does to a job made before it
        seen = self.spy_builds()
        self.assertEqual(self.run_batch(self.new_batch([stale["id"], fresh["id"]])), 0)
        self.assertEqual((self.states(stale["id"], fresh["id"]), self.data()["state"], self.data()["why"]), (["refused", "passed"], "done", None))
        why = code.load(stale["id"])["why"]
        self.assertTrue(why.startswith(batch.BASE_NOT_BUILT + "patch %s is not the one job c1 was made with" % PATCH_TWO), why)
        self.assertNotIn("\n", why)
        base = code.base_variant_id(stale["tree"], None)
        self.assertEqual(sorted(seen), sorted([code.base_variant_id(fresh["tree"], None), fresh["id"]]))  # nothing was made for the stale one: no tree, no build
        self.assertFalse(os.path.exists(os.path.join(self.lab, "variants", base, "tree")))
        self.assertEqual(sorted(self.worktrees()), sorted([self.checkout, stale["tree"]["dest"], fresh["tree"]["dest"],
                                                           os.path.join(self.lab, "variants", code.base_variant_id(fresh["tree"], None), "tree")]))
        # A second run of the batch is a batch that is done: the refusal stays, with the patch as it was too.
        write(self.patch_dir, PATCH_TWO, original)
        self.assertEqual(self.run_batch("b1"), 0)
        self.assertEqual(self.states(stale["id"], fresh["id"]), ["refused", "passed"])

    def test_a_job_whose_patch_changed_in_the_directory_of_the_base_is_refused_alone(self):
        mirror, second = self.make_mirror()
        other = write_six_patch(self.scratch)
        stale = self.make(patches=[PATCH_SIX], base={"pin": second, "source": mirror, "patch_dir": other})
        fresh = self.make(base={"pin": second, "source": mirror, "patch_dir": self.patch_dir})
        write_six_patch(self.scratch, "int seven(void);")
        self.assertEqual(self.run_batch(self.new_batch([stale["id"], fresh["id"]])), 0)
        self.assertEqual(self.states(stale["id"], fresh["id"]), ["refused", "passed"])
        self.assertRegex(code.load(stale["id"])["why"], "^" + batch.BASE_NOT_BUILT + "patch %s is not the one job c1 was made with" % PATCH_SIX)
        self.assertNotIn(os.path.join(self.lab, "variants", code.base_variant_id(stale["tree"], None), "tree"), self.worktrees(mirror))

    def test_a_patch_file_that_is_gone_refuses_the_job(self):
        job = self.make()
        os.remove(os.path.join(self.patch_dir, PATCH_ONE))
        self.assertEqual(self.run_batch(self.new_batch([job["id"]])), 0)
        self.assertEqual(self.states(job["id"]), ["refused"])
        self.assertIn(batch.BASE_NOT_BUILT + "patch %r is not a file of %s" % (PATCH_ONE, self.patch_dir), code.load(job["id"])["why"])


class OwnJobTest(OwnJobs, BatchBase):
    """A job that changes firemine itself, from its precheck on the unchanged source to its verdict."""

    def run_own(self, jobs, files: dict) -> None:
        self.assertEqual(batch.run(self.new_batch(jobs), self.config, note=self.notes.append, runner=self.session(files)), 0)

    def test_a_batch_takes_an_own_job_to_passed_without_a_gpu_turn(self):
        """The proof is the real `selfcheck new-test`, as `clues fix` gives it to every job: on the base there is no test in the change (exit 4)."""
        proof = {"name": "new-test", "argv": ["python3", "-m", "overgear.selfcheck", "new-test", "--tree", "{tree}", "--base", "{base_tree}", "--diff", "{diff}", "--out", "{out}"],
                 "env": {"PYTHONPATH": REPO}, "took_effect": True, "base_exit": 4, "base_stdout_matches": "^no test in the change"}
        job = self.own(checks_=[proof, self.check("there", took_effect=False, argv=["test", "-f", "{tree}/AGENTS.md"])])["id"]
        self.run_own([job], {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added("adder.add(2, 1) == 3")})
        self.assertEqual((self.states(job), code.load(job)["why"]), (["passed"], None))
        self.assertEqual([turn["kind"] for turn in self.data()["turns"]], ["brain"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])
        result = json.loads(read(os.path.join(self.lab, "code", job, "attempts", "1"), "result.json"))
        log = next(each["log"] for each in result["checks"] if each["name"] == "new-test")
        self.assertIn("fails without the change and passes with it: test_more (tests.overgear.test_adder.AdderTest.test_more)", read(os.path.dirname(log), os.path.basename(log)))
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")  # what passed waits to be read and landed: the repository is as it was

    def test_the_base_of_an_own_job_is_a_tree_of_its_commit(self):
        """Not of the repository as it is when the batch runs: a landing moves its `HEAD`, and a job may be made at an older commit (`base`)."""
        first = git(self.repo, "rev-parse", "HEAD").strip()
        turned = "def add(a, b):\n    return b - a\n"
        second = self.commit({"overgear/adder.py": turned})
        jobs = [self.own(base={"pin": first}), self.own()]
        self.commit({"overgear/adder.py": FIXED})
        self.run_own([job["id"] for job in jobs], {"overgear/adder.py": FIXED})
        self.assertEqual(self.states(*(job["id"] for job in jobs)), ["passed", "passed"])
        for job, commit, source in zip(jobs, (first, second), (ADDER, turned)):
            base = code.base_variant_id(job["tree"], None)
            tree = os.path.join(self.lab, "variants", base, "tree")
            self.assertRegex(base, "^firemine-x-[0-9a-f]{12}$")
            self.assertEqual((job["tree"]["pin"], git(tree, "rev-parse", "HEAD").strip(), read(tree, "overgear/adder.py")), (commit, commit, source))
            self.assertEqual(code.load(job["id"])["base_variant"], base)


class BaseVariantOfChecksTest(BatchBase):
    """`{base_bin}`: every check of a job is given the job's base variant, the one it tried the took-effect checks on."""

    def test_the_runner_gives_the_checks_the_base_variant(self):
        base_bin = os.path.join(self.lab, "variants", code.base_variant_id(self.make()["tree"], None), "variant", "build")  # the base of every job made here
        # fails on the base, where `{bin}` is `{base_bin}`, and passes on the job's variant, whose `{bin}` is its own directory
        differs = {"name": "differs", "argv": ["sh", "-c", "test {bin} != {base_bin}"], "took_effect": True}
        is_the_base = {"name": "isbase", "argv": ["test", "{base_bin}", "=", base_bin]}  # on the job's variant too: the base's directory, not its own
        job = self.make(checks_=[differs, is_the_base])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual((self.states(job), code.load(job)["why"]), (["passed"], None))
        self.assertTrue(os.path.isdir(base_bin))

    def test_a_check_on_the_base_sees_the_base_as_both_bin_and_base_bin(self):
        always = {"name": "same", "argv": ["sh", "-c", "test {bin} = {base_bin}"], "took_effect": True}  # passes on the base: refused
        job = self.make(checks_=[always])["id"]
        self.run_batch(self.new_batch([job]))
        self.assertRegex(code.load(job)["why"], r"^no check that can fail: check same passes on the unchanged base")

    def test_a_check_of_the_gpu_turn_is_given_it_too(self):
        job = self.make(checks_=[self.gpu_check("differs", argv=["sh", "-c", "test {bin} != {base_bin}"])])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["passed"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), ["/api/gpu/reserve"] * 2)  # the check on the base, the check of the attempt

    def test_a_base_variant_that_is_not_there_fails_the_check_that_names_it_and_no_other(self):
        job = self.make(checks_=[self.check("five"), {"name": "needs-base", "argv": ["true", "{base_bin}"]}])
        code.set_state(job, "ready")
        self.attempt(job, "edit")  # built, and its base variant was never built
        self.assertEqual(code.load(job["id"])["state"], "built")
        run = batch._Run(batch.Batch.open(self.new_batch([job["id"]])), self.config, "/", self.notes.append, None)
        run.deadline = 10 ** 9
        run.run_checks(code.load(job["id"]), inside=False)
        verdicts = {each["name"]: each for each in json.loads(read(self.attempt_dir(job), "result.json"))["checks"]}
        self.assertTrue(verdicts["five"]["passed"], verdicts)
        self.assertFalse(verdicts["needs-base"]["passed"])
        base = code.base_variant_id(job["tree"], None)
        with self.assertRaises(batch.variants.VariantError) as gone:
            batch.variants.load(base)
        # the verdict says why the base cannot be used, not that none was given
        self.assertEqual(verdicts["needs-base"]["why"], "{base_bin}: the base variant %s cannot be used: %s" % (base, str(gone.exception).split("\n")[0]))
        self.assertNotIn("no base variant was given", verdicts["needs-base"]["why"])


class BaseChecksTest(BatchBase):
    """The precheck tries every check of a job on the unchanged base: a took-effect check must fail there (with the exit code of its `base_exit`, when it
    names one), every other check must pass there (a check that fails on the base cannot be passed by any variant, and the brain would spend its attempts
    on it), and each distinct check runs once per build of the base. The checks here are shell one-liners; nothing needs the GPU, a fake launcher holds
    the reservation of the checks that say they do."""

    PLAIN = {"name": "plain", "argv": ["true"]}  # a check that passes everywhere

    def failing(self, name="parity", code_=8, **fields) -> dict:
        """A check that is not `took_effect` and fails on every tree, as the whole `ctest` suite of a build with tests did on the base."""
        return {"name": name, "argv": ["sh", "-c", "echo %d tests failed; exit %d" % (code_, code_)], **fields}

    def precheck_log(self, job: str, name: str) -> str:
        return os.path.join(self.lab, "code", job, "precheck", name + ".log")

    def prechecker(self, *codes: str):
        """A runner of a batch of the jobs `codes`, to call `precheck` on directly, with its brain turn and its GPU turn left out."""
        run = batch._Run(batch.Batch.open(self.new_batch(list(codes))), self.config, "/", self.notes.append, None)
        run.deadline = 10 ** 9
        return run

    def spy_runs(self):
        """What `checks.run` was asked on a base (not on a job's own variant): a list of `(job directory name, check name, who holds the reservation)`."""
        seen: list = []
        real = batch.checks.run

        def spy(check, variant, config, out_dir, **kwargs):
            if variant["id"].startswith("fake-"):
                seen.append((os.path.basename(os.path.dirname(out_dir)), check["name"], self.engine.holder))
            return real(check, variant, config, out_dir, **kwargs)

        patcher = mock.patch.object(batch.checks, "run", spy)
        patcher.start()
        self.addCleanup(patcher.stop)
        return seen

    def base_dir(self, job: str) -> str:
        return os.path.join(self.lab, "variants", code.base_variant_id(code.load(job)["tree"], None), "variant")

    def test_a_check_that_fails_on_the_base_refuses_the_job_before_any_attempt_and_names_it(self):
        job = self.make(checks_=[self.check(), self.failing()])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        after = code.load(job)
        self.assertEqual(after["state"], "refused")
        log = self.precheck_log(job, "parity")
        self.assertEqual(after["why"], "no check can pass: check parity fails on the unchanged base (exited 8, expected 0; %s), so no variant can pass it" % log)
        self.assertIn("8 tests failed", read(os.path.dirname(log), "parity.log"))  # the log the refusal names is there
        self.assertEqual((self.made, after["attempts"], self.engine.asked("/api/gpu/reserve")), ([], [], []))  # no driver, no GPU
        self.assertIn("job c1 refused: no check can pass: check parity", self.diario())
        self.assertEqual(self.data()["state"], "done")

    def test_a_check_of_the_gpu_that_fails_on_the_base_is_refused_in_the_turn_that_runs_it(self):
        job = self.make(checks_=[self.check(), self.failing(gpu=True)])["id"]  # the took-effect check needs no GPU: it runs outside the turn, this one inside
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertRegex(code.load(job)["why"], r"^no check can pass: check parity fails on the unchanged base")
        self.assertEqual(code.load(job)["state"], "refused")
        self.assertEqual((self.engine.asked("/api/gpu/reserve"), self.made), (["/api/gpu/reserve"], []))

    def test_checks_that_pass_on_the_base_let_the_job_go_ready(self):
        job = self.make(checks_=[self.check(), self.PLAIN])["id"]
        seen = self.spy_runs()
        self.prechecker(job).precheck(code.load(job), inside=False)
        self.assertEqual(code.load(job)["state"], "ready")
        self.assertEqual([name for _, name, _ in seen], ["five", "plain"])  # the took-effect check and the other one, on the base, in the job's order
        self.assertIn("job c1: its checks do on the base", self.diario())

    def test_a_check_that_cannot_run_on_the_base_refuses_the_job_too_and_one_that_does_not_finish_there_does_not(self):
        job = self.make(checks_=[self.check(), {"name": "badfill", "argv": ["true", "{model:nobody}"]}])["id"]
        self.run_batch(self.new_batch([job]))
        self.assertEqual(code.load(job)["state"], "refused")
        self.assertRegex(code.load(job)["why"], "^no check can pass: check badfill cannot run on the base: .*nobody")
        slow = self.make(checks_=[self.check(), {"name": "slow", "argv": ["sleep", str(fast.LIVES_S)], "timeout_s": 1}])["id"]
        self.assertEqual(self.run_batch(self.new_batch([slow])), batch.STOPPED_CODE)
        self.assertEqual(code.load(slow)["state"], "new")
        self.assertIn("did not finish on the base", self.data("b2")["why"])

    def test_the_checks_of_the_gpu_run_inside_the_turn_and_the_others_outside_and_the_job_waits_for_the_last(self):
        checks_ = [self.check("cpu-proof"), self.gpu_check("gpu-proof"), {"name": "cpu-plain", "argv": ["true"]}, self.gpu_check("gpu-plain", took_effect=False, argv=["true"])]
        job = self.make(checks_=checks_)["id"]
        seen = self.spy_runs()
        run = self.prechecker(job)
        run.precheck(code.load(job), inside=False)
        self.assertEqual(([(name, holder) for _, name, holder in seen], code.load(job)["state"]), ([("cpu-proof", None), ("cpu-plain", None)], "new"))
        with series.hold_gpu(self.config, "test", self.notes.append):
            run.precheck(code.load(job), inside=True)
        self.assertEqual([(name, holder) for _, name, holder in seen], [("cpu-proof", None), ("cpu-plain", None), ("gpu-proof", "r1"), ("gpu-plain", "r1")])
        self.assertEqual(code.load(job)["state"], "ready")

    def test_a_job_with_a_check_that_needs_the_gpu_is_not_ready_before_the_gpu_turn_has_tried_it(self):
        """The took-effect check is on the CPU, the other check needs the GPU: the job still waits for the turn, where the other check passes or refuses it."""
        job = self.make(checks_=[self.check(), self.gpu_check("gpu-plain", took_effect=False, argv=["true"])])["id"]
        self.prechecker(job).precheck(code.load(job), inside=False)
        self.assertEqual(code.load(job)["state"], "new")
        self.assertEqual(self.run_batch("b1"), 0)  # the run goes on from there: its GPU turn tries it, the brain makes the attempt
        self.assertEqual((self.states(job), self.engine.asked("/api/gpu/reserve")), (["passed"], ["/api/gpu/reserve"] * 2))  # on the base, then the attempt's

    def test_a_check_runs_once_on_a_build_of_the_base_and_the_next_job_has_its_result(self):
        two = [self.check(), self.PLAIN]
        first, second = self.make(checks_=two)["id"], self.make(checks_=two)["id"]
        seen = self.spy_runs()
        self.assertEqual(self.run_batch(self.new_batch([first, second])), 0)
        self.assertEqual(self.states(first, second), ["passed", "passed"])
        self.assertEqual([(job, name) for job, name, _ in seen], [(first, "five"), (first, "plain")])  # the second job ran nothing on the base
        base = variants_record = json.loads(read(self.base_dir(first), "VARIANT.json"))
        kept = json.loads(read(self.base_dir(first), batch.PRECHECK_FILE))
        self.assertEqual(kept["build"], {"sha256": base["sha256"], "built": base["built"]})
        self.assertEqual(sorted(entry["name"] for entry in kept["results"].values()), ["five", "plain"])
        self.assertEqual({entry["log"] for entry in kept["results"].values()}, {self.precheck_log(first, "five"), self.precheck_log(first, "plain")})
        self.assertIn("job c2: check plain on the base %s: the result of the run that made it is used" % base["id"], self.diario())

    def measuring(self, **fields) -> dict:
        """A took-effect check that measures: on the unchanged base it prints `count 7` and fails, on the variant (which has the line `int five`) it prints what it was given as the
        base's count (`value <OVERGEAR_BASE_VALUE>`, `value none` when it was given none) and passes."""
        script = 'if grep -q five "$1"; then echo "value ${OVERGEAR_BASE_VALUE:-none}"; else echo "count 7"; exit 1; fi'
        return {"name": "measures", "argv": ["sh", "-c", script, "sh", "{tree}/src/core.c"], "took_effect": True, "base_exit": 1, **fields}

    def test_a_check_that_names_base_value_is_given_what_it_printed_on_the_base_by_every_attempt_of_the_job(self):
        """The launch count of the base costs an engine run (140 s), and every attempt of a job paid it again for a number that the precheck had printed: `base_value` takes it from
        the log of the check's run on the base (kept in `PRECHECK.json`), and the attempts' runs of the check have it in `OVERGEAR_BASE_VALUE`."""
        job = self.make(checks_=[self.measuring(base_value=r"^count ([0-9]+)$")])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["passed"])
        self.assertIn("count 7", read(os.path.dirname(self.precheck_log(job, "measures")), "measures.log"))  # on the base it measured
        log = read(os.path.join(self.lab, "code", job, "attempts", "1", "checks"), "measures.log")
        self.assertEqual(log.strip(), "value 7")  # the attempt did not

    def test_a_check_that_names_no_base_value_is_given_none_and_a_base_whose_run_printed_no_value_gives_none(self):
        job = self.make(checks_=[self.measuring()])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(read(os.path.join(self.lab, "code", job, "attempts", "1", "checks"), "measures.log").strip(), "value none")
        other = self.make(checks_=[self.measuring(base_value=r"^nothing like it ([0-9]+)$")])["id"]
        self.assertEqual(self.run_batch(self.new_batch([other])), 0)
        self.assertEqual(read(os.path.join(self.lab, "code", other, "attempts", "1", "checks"), "measures.log").strip(), "value none")

    def test_the_value_comes_from_the_run_on_the_base_that_made_the_result_even_in_a_later_job(self):
        two = [self.measuring(base_value=r"^count ([0-9]+)$")]
        first, second = self.make(checks_=two)["id"], self.make(checks_=two)["id"]
        seen = self.spy_runs()
        self.assertEqual(self.run_batch(self.new_batch([first, second])), 0)
        self.assertEqual([(job, name) for job, name, _ in seen], [(first, "measures")])  # the base was measured once
        for job in (first, second):
            self.assertEqual(read(os.path.join(self.lab, "code", job, "attempts", "1", "checks"), "measures.log").strip(), "value 7")

    def test_the_refusal_of_a_later_job_names_the_log_of_the_run_that_made_the_result(self):
        two = [self.check(), self.failing()]
        first, second = self.make(checks_=two)["id"], self.make(checks_=two)["id"]
        seen = self.spy_runs()
        self.assertEqual(self.run_batch(self.new_batch([first, second])), 0)
        self.assertEqual([(job, name) for job, name, _ in seen], [(first, "five"), (first, "parity")])
        log = self.precheck_log(first, "parity")
        self.assertEqual(code.load(second)["why"], code.load(first)["why"])
        self.assertIn("(exited 8, expected 0; %s)" % log, code.load(second)["why"])
        self.assertTrue(os.path.isfile(log))

    def test_what_differs_in_a_check_is_another_check(self):
        """The key is the check's whole canonical JSON: the same name with another command, or another timeout, runs again."""
        job = self.make(checks_=[self.check(), self.PLAIN])["id"]
        other = self.make(checks_=[self.check(), dict(self.PLAIN, timeout_s=fast.LIVES_S), {"name": "again", "argv": ["true"]}])["id"]
        seen = self.spy_runs()
        self.assertEqual(self.run_batch(self.new_batch([job, other])), 0)
        self.assertEqual([(each, name) for each, name, _ in seen], [(job, "five"), (job, "plain"), (other, "plain"), (other, "again")])
        # a default written out is the same check
        self.assertEqual(batch._check_key(checks.validate(self.PLAIN)), batch._check_key(checks.validate(dict(self.PLAIN, gpu=False, env={}, took_effect=False))))

    def test_a_rebuilt_base_does_not_use_the_old_result(self):
        two = [self.check(), self.PLAIN]
        first = self.make(checks_=two)["id"]
        seen = self.spy_runs()
        self.assertEqual(self.run_batch(self.new_batch([first])), 0)
        self.assertEqual(len(seen), 2)
        record = os.path.join(self.base_dir(first), "VARIANT.json")
        # the same binaries built at another time are another build of the base
        built = json.loads(read(self.base_dir(first), "VARIANT.json"))
        fsio.write_json(record, dict(built, built="2000-01-01T00:00:00+00:00"))
        second = self.make(checks_=two)["id"]
        self.assertEqual(self.run_batch(self.new_batch([second])), 0)
        self.assertEqual([(job, name) for job, name, _ in seen[2:]], [(second, "five"), (second, "plain")])
        # and a base rebuilt for real, to other binaries: the script leaves another `strata`
        os.unlink(record)
        write(self.scratch, "scripts/build-fake.sh", test_code.FAKE_BUILD.replace("echo engine >", "echo engine-two >") % {"pin": self.pin})
        os.chmod(self.script, 0o755)
        third = self.make(checks_=two)["id"]
        self.assertEqual(self.run_batch(self.new_batch([third])), 0)
        self.assertEqual([(job, name) for job, name, _ in seen[4:]], [(third, "five"), (third, "plain")])
        self.assertNotEqual(json.loads(read(self.base_dir(first), "VARIANT.json"))["sha256"], built["sha256"])
        kept = json.loads(read(self.base_dir(first), batch.PRECHECK_FILE))
        self.assertEqual(sorted(entry["name"] for entry in kept["results"].values()), ["five", "plain"])  # only this build's: the old ones are gone

    def test_a_result_whose_log_is_gone_or_a_file_that_is_not_a_record_is_run_again(self):
        job = self.make(checks_=[self.check(), self.PLAIN])["id"]
        seen = self.spy_runs()
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        shutil.rmtree(os.path.join(self.lab, "code", job, "precheck"))  # the job's directory of logs is deleted
        second = self.make(checks_=[self.check(), self.PLAIN])["id"]
        self.assertEqual(self.run_batch(self.new_batch([second])), 0)
        self.assertEqual([(each, name) for each, name, _ in seen], [(job, "five"), (job, "plain"), (second, "five"), (second, "plain")])
        for text in ("not json", "[]", '{"build": 1}', '{"build": {}, "results": []}'):
            with self.subTest(text=text):
                write(self.base_dir(job), batch.PRECHECK_FILE, text)
                again = self.make(checks_=[self.check(), self.PLAIN])["id"]
                self.assertEqual(self.run_batch(self.new_batch([again])), 0)
                self.assertEqual([(each, name) for each, name, _ in seen[-2:]], [(again, "five"), (again, "plain")])
                self.assertEqual(self.states(again), ["passed"])

    def test_a_check_that_never_ran_is_not_kept(self):
        """A placeholder that cannot be filled and a command that cannot start taught nothing about the base, and what stopped them may be mended."""
        for name, argv in (("badfill", ["true", "{model:nobody}"]), ("absent", ["/nonexistent/tool"])):
            with self.subTest(name=name):
                job = self.make(checks_=[self.check(name, True, argv=argv)])["id"]
                self.run_batch(self.new_batch([job]))
                self.assertEqual(code.load(job)["state"], "refused")
                self.assertFalse(os.path.exists(os.path.join(self.base_dir(job), batch.PRECHECK_FILE)))

    def test_a_check_that_timed_out_on_the_base_is_kept_nowhere_stops_the_batch_and_is_run_again_by_the_next_run(self):
        """Kept in `PRECHECK.json` it refused every later job of the base, in this batch and in the next, until a person deleted the file (a hung card read as a verdict on
        eight jobs). The batch stops at the first job, with both jobs as they were, and nothing is written for the check; the next run asks again, and a check that passes
        then is kept as any other."""
        slow = {"name": "slow", "argv": ["sh", "-c", "test -e \"$OVERGEAR_SLOW\" || sleep %d" % fast.LIVES_S], "timeout_s": 1, "env": {"OVERGEAR_SLOW": os.path.join(self.scratch, "fast")}}
        first, second = self.make(checks_=[self.check(), slow])["id"], self.make(checks_=[self.check(), slow])["id"]
        seen = self.spy_runs()
        batch_id = self.new_batch([first, second])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual([(job, name) for job, name, _ in seen], [(first, "five"), (first, "slow")])  # the second job did not wait for the check again: the batch had stopped
        self.assertEqual(self.states(first, second), ["new", "new"])
        self.assertIn("did not finish on the base", self.data(batch_id)["why"])
        kept = json.loads(read(self.base_dir(first), batch.PRECHECK_FILE))["results"]
        self.assertEqual(sorted(entry["name"] for entry in kept.values()), ["five"])  # the check that ran to its end is kept, the one that timed out is not
        write(self.scratch, "fast", "")  # the card is back: the check finishes, and its second was for the run that hung (a loaded machine may take longer to start it)
        real = batch.checks.run
        with mock.patch.object(batch.checks, "run", lambda check, *args, **kwargs: real(dict(check, timeout_s=fast.LIVES_S), *args, **kwargs)):
            self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual([(job, name) for job, name, _ in seen], [(first, "five"), (first, "slow"), (first, "slow")])  # asked again once; the second job has its result
        self.assertEqual(self.states(first, second), ["passed", "passed"])

    def test_a_check_that_was_killed_on_the_base_did_not_finish_there_either(self):
        """SIGKILL and SIGTERM are the machine's (the OOM killer, a memory guard, a hand), as `code.machine_signal` says of an attempt. Kept, the exit -9 refused every job of the base, in this batch and in the next, and for
        a took-effect check with no `base_exit` it was the failure that proves that the check can fail."""
        for name, number, took_effect in (("ops-9", 9, False), ("ops-15", 15, False), ("proof-9", 9, True)):  # one base for the three: its file keeps what each of them did in the end
            with self.subTest(name):
                self.killed_on_the_base(name, number, took_effect, "kill -%d $$" % number)

    def test_a_kill_inside_a_shell_list_is_the_machines(self):
        """The program that a check's shell runs is the one that was killed, and the shell, which has more to do, exits 137 or 143."""
        for name, number, took_effect in (("ops-9", 9, False), ("proof-15", 15, True)):
            with self.subTest(name):
                self.killed_on_the_base(name, number, took_effect, "sh -c 'kill -%d $$'" % number)

    def killed_on_the_base(self, name: str, number: int, took_effect: bool, kill: str) -> None:
        """The shell list of the check `name` meets the signal `number` by `kill` on the base while the memory is full: the batch stops with the job as it was, keeps nothing of the check, and asks again when it runs again."""
        back = os.path.join(self.scratch, "back-" + name)
        killed = {"name": name, "argv": ["sh", "-c", "set -e; test -e \"$OVERGEAR_BACK\" || %s; %s" % (kill, "grep -q five \"$1\"" if took_effect else "true"), "sh", "{tree}/src/core.c"],
                  "env": {"OVERGEAR_BACK": back}, "took_effect": took_effect}
        job = self.make(checks_=[killed] if took_effect else [self.check(), killed])["id"]
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(self.states(job), ["new"])
        self.assertRegex(self.data(batch_id)["why"], r"check %s of job %s did not finish on the base .* \(killed by signal %d; its log is .*%s\.log\): nothing is kept of it and no job is refused" % (name, job, number, name))
        self.assertNotIn(name, [entry["name"] for entry in json.loads(read(self.base_dir(job), batch.PRECHECK_FILE))["results"].values()])
        write(self.scratch, os.path.basename(back), "")  # the memory is back
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.states(job), ["passed"])

    def test_a_check_that_crashed_on_the_base_says_something_of_the_base(self):
        """A program that dies of its own SIGSEGV ran on this tree and failed there: it refuses the job, and the next one has the result, as `code` judges an attempt by it."""
        for name, script, exit_code in (("ops", "kill -SEGV $$", -11), ("ops-list", "set -e; sh -c 'exit 139'; true", 139)):  # alone, and as the shell that ran it says it
            with self.subTest(name):
                job = self.make(checks_=[self.check(), {"name": name, "argv": ["sh", "-c", script]}])["id"]
                self.assertEqual(self.run_batch(self.new_batch([job])), 0)
                self.assertRegex(code.load(job)["why"], r"^no check can pass: check %s fails on the unchanged base \(exited %d, expected 0; " % (name, exit_code))
                self.assertIn(name, [entry["name"] for entry in json.loads(read(self.base_dir(job), batch.PRECHECK_FILE))["results"].values()])

    def test_an_exit_code_that_a_check_names_itself_is_no_kill(self):
        """A check of an engine that ends well on SIGTERM may expect 143: it ran to its end, and the batch must not stop for it at every run."""
        ends = {"name": "ends-on-term", "argv": ["sh", "-c", "exit 143"], "expect": {"exit": 143}}
        proof = {"name": "proof", "argv": ["sh", "-c", "grep -q five \"$1\" || exit 137", "sh", "{tree}/src/core.c"], "took_effect": True, "base_exit": 137}
        job = self.make(checks_=[ends, proof])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["passed"])

    def test_a_took_effect_check_that_gives_its_base_exit_on_the_base_goes_on(self):
        for exit_code, base_exit, state in ((3, 3, "ready"), (3, None, "ready"), (0, None, "refused"), (2, 3, "refused"), (0, 3, "refused")):
            with self.subTest(exit=exit_code, base_exit=base_exit):
                proof = {"name": "proof", "argv": ["sh", "-c", "exit %d" % exit_code], "took_effect": True, "expect": {"exit": 0}}
                if base_exit is not None:
                    proof["base_exit"] = base_exit
                job = self.make(checks_=[proof])["id"]
                self.prechecker(job).precheck(code.load(job), inside=False)
                self.assertEqual(code.load(job)["state"], state)

    def test_a_took_effect_check_that_exits_at_its_guard_before_it_measures_is_refused_before_the_brain_is_loaded(self):
        """`launches-fall` exited 3 two seconds in, at its guard, before it counted: it "failed on the base as it must", and c17 and c18 spent 107.7 minutes on a check
        that could not measure. `base_stdout_matches` is the numbers its run on the base must print."""
        measures = r"^kernels/token: base [1-9][0-9.]*, now [1-9][0-9.]*$"
        for label, script, state in (("the guard first", "echo the base and the variant are one build; exit 3", "refused"),
                                     ("the count first", "echo kernels/token: base 934.0, now 934.0; echo one build; exit 3", "ready"),
                                     ("no count", "echo kernels/token: base , now ; exit 3", "refused")):
            with self.subTest(label):
                proof = {"name": "launches", "argv": ["sh", "-c", script], "took_effect": True, "base_exit": 3, "base_stdout_matches": measures}
                job = self.make(checks_=[proof])["id"]
                self.prechecker(job).precheck(code.load(job), inside=False)
                self.assertEqual(code.load(job)["state"], state)
                if state == "refused":
                    self.assertEqual(code.load(job)["why"], "no check that can fail: check launches did not measure on the base: its output does not match %r (%s)"
                                     % (measures, self.precheck_log(job, "launches")))

    def test_a_took_effect_check_with_another_exit_than_its_base_exit_is_refused_with_both_codes_and_the_log(self):
        proof = {"name": "launches", "argv": ["sh", "-c", "echo no roctracer; exit 2"], "took_effect": True, "base_exit": 3}
        job = self.make(checks_=[proof])["id"]
        self.prechecker(job).precheck(code.load(job), inside=False)
        self.assertEqual(code.load(job)["why"], "no check that can fail: check launches exited 2 on the base, expected 3 (%s), so it did not fail the way that "
                                                "shows a change took effect" % self.precheck_log(job, "launches"))
        self.assertIn("no roctracer", read(os.path.dirname(self.precheck_log(job, "launches")), "launches.log"))


class BaseClueTest(BatchBase):
    """A check that every change must pass and that fails on the unchanged base refuses every job that has it, one after the other: whoever maintains the program is told by a clue."""

    UNIT = {"name": "unit", "argv": ["sh", "-c", "echo 8 tests failed; exit 8"]}

    def refused(self, *checks_: dict, returns: int = 0, state: str = "refused", **fields) -> str:
        """A job with a took-effect check that is as it must be and `checks_`, after a batch of it: its id."""
        job = self.make(checks_=[self.check(), *checks_], **fields)["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), returns)
        self.assertEqual(code.load(job)["state"], state)
        return job

    def entries(self) -> list:
        return clues.load_register(clues.register_path())["clues"]

    def test_a_check_that_fails_on_the_base_is_a_clue(self):
        self.refused({"name": "proof", "argv": ["true"], "took_effect": True})  # it says of the job alone that it proves nothing
        self.refused({"name": "badfill", "argv": ["true", "{model:nobody}"]})  # these two never ran
        self.refused({"name": "absent", "argv": ["/nonexistent/tool"]})
        self.refused({"name": "slow", "argv": ["sleep", "30"], "timeout_s": 1}, returns=batch.STOPPED_CODE, state="new")
        self.assertEqual(self.entries(), [])
        job = self.refused(self.UNIT)
        [entry] = self.entries()
        self.assertEqual((entry["kind"], entry["key"], entry["status"], list(entry["seen"]), clues.stops(entry)), ("job-error", "check unit of fake", "open", ["lab"], None))
        self.assertEqual([(item["file"], item["numbers"]) for item in entry["evidence"]], [(f"lab/code/{job}/precheck/unit.log", {"exit": 8})])
        self.assertEqual(entry["says"], f"the check unit fails on fake as it is (exited 8, expected 0), so no change of it can pass: the code job {job} was refused")
        self.assertRegex(entry["italian"], "^Il controllo unit di fake non passa nemmeno sul programma com'è adesso, senza modifiche: ")
        self.assertIn(f"clue {entry['id']} new (job-error): {entry['says']}", self.diario("b5"))

    def test_a_check_that_fails_on_the_new_commit_of_a_pin_bump_is_none(self):
        """The clue is about the program in use, which is the family's pin."""
        mirror, second = self.make_mirror()
        job = self.refused(self.UNIT, base={"pin": second, "source": mirror, "patch_dir": self.patch_dir})
        self.assertRegex(code.load(job)["why"], "^no check can pass: check unit fails on the unchanged base ")
        self.assertEqual((self.entries(), "clue" in self.diario()), ([], False))
        self.refused(self.UNIT)  # on the pin
        self.assertEqual([entry["key"] for entry in self.entries()], ["check unit of fake"])

    def test_a_check_that_fails_on_firemines_own_source_is_a_clue(self):
        """No build script pins it: the commit that its jobs are made at is of the program in use."""
        job = self.make()
        run = batch._Run(batch.Batch.open(self.new_batch([job["id"]])), self.config, "/", self.notes.append, None)
        run.tell_base_error({**job, "family": trees.OWN}, self.failed_check(os.path.join(self.job_dir(job), "precheck"), "suites"))
        self.assertEqual([entry["key"] for entry in self.entries()], ["check suites of firemine"])

    def test_an_own_job_made_before_the_fix_does_not_open_the_clue_again(self):
        """Its base is this repository at the commit that it was made at, and the check may run there days later: what it says is of that commit's code, also when the clue was closed meanwhile."""
        job = self.make()
        run = batch._Run(batch.Batch.open(self.new_batch([job["id"]])), self.config, "/", self.notes.append, None)
        result = self.failed_check(os.path.join(self.job_dir(job), "precheck"), "suites")
        now = datetime.now().astimezone()
        own = {**job, "family": trees.OWN, "tree": {**job["tree"], "pin": "b" * 40}}
        for minutes, status in ((60, "closed"), (10, "open")):  # a base of before the closing, and one of after it
            with self.subTest(minutes=minutes), mock.patch.object(trees, "commit_date", return_value=(now - timedelta(minutes=minutes)).isoformat(timespec="seconds")):
                run.tell_base_error(own, result)
                if minutes == 60:
                    register = clues.load_register(clues.register_path())
                    register["clues"][0].update(status="closed", closed={"commit": "a" * 40, "at": (now - timedelta(minutes=30)).isoformat(timespec="seconds"), "reason": None})
                    fsio.write_json(clues.register_path(), register)
                    run.tell_base_error(own, result)
                self.assertEqual([entry["status"] for entry in self.entries()], [status])

    def test_the_date_of_a_commit_of_this_repository(self):
        self.assertIsNotNone(datetime.fromisoformat(trees.commit_date("HEAD")).tzinfo)
        self.assertIsNone(trees.commit_date("b" * 40))

    def test_the_clue_is_of_the_time_that_the_check_ran_and_not_of_the_job_that_is_refused_by_its_result(self):
        log = os.path.join(self.lab, "code", self.refused(self.UNIT), "precheck", "unit.log")
        os.utime(log, (0, time.time() - 60))
        register = clues.load_register(clues.register_path())
        fixed = datetime.now().astimezone() - timedelta(seconds=30)
        register["clues"][0].update(status="closed", closed={"commit": "a" * 40, "at": fixed.isoformat(timespec="seconds"), "reason": None})
        fsio.write_json(clues.register_path(), register)
        self.refused(self.UNIT)  # by the result of before the fix, which the base keeps
        self.assertEqual([entry["status"] for entry in self.entries()], ["closed"])
        os.unlink(log)  # the check runs again, and fails after the fix
        self.refused(self.UNIT)
        self.assertEqual([entry["status"] for entry in self.entries()], ["open"])

    def test_a_clue_that_cannot_be_written_leaves_the_refusal_as_it_is(self):
        with mock.patch.object(clues, "base_error", side_effect=OSError("the register\nis broken")):
            job = self.refused(self.UNIT)
        self.assertRegex(code.load(job)["why"], r"^no check can pass: check unit fails on the unchanged base \(exited 8, expected 0; .*/unit\.log\), so no variant can pass it$")
        self.assertIn("the clue of check unit was not written: OSError: the register is broken\n", self.diario())


class BrainLoadedTest(BatchBase):
    def test_brain_loaded_during_gpu_turn_stops_the_turn(self):
        """The reservation did not stop the brain (or someone started it again): no check runs, the hold is let go, and the batch is stopped."""
        self.engine.stops = False
        self.engine.state = {"state": "ready", "model_id": BRAIN, "engine": "strata-q4"}
        job = self.make(checks_=[self.gpu_check()])["id"]
        batch_id = self.new_batch([job])
        ran = []
        real = batch.checks.run
        with mock.patch.object(batch.checks, "run", lambda *args, **kwargs: ran.append(args) or real(*args, **kwargs)):
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(ran, [])
        self.assertEqual(self.states(job), ["new"])
        data = self.data(batch_id)
        self.assertEqual(data["state"], "stopped")
        self.assertIn("the brain is loaded during a GPU turn", data["why"])
        self.assertIn(BRAIN, data["why"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve", "/api/gpu/release"), ["/api/gpu/reserve", "/api/gpu/release"])
        self.assertTrue(self.lock_is_free())
        self.assertTrue(self.data(batch_id)["turns"][0]["end"])  # the turn that stopped has its end
        self.assertEqual(self.made, [])

    def test_a_brain_that_appears_between_two_checks_stops_the_rest(self):
        """The brain is looked for before each check, not once per turn: the second job's check does not run."""
        first = self.make(checks_=[self.gpu_check()])["id"]
        second = self.make(checks_=[self.gpu_check("other")])["id"]  # another check: the same one is not run twice on a base (`test_a_check_runs_once_on_a_base`)
        ran = []
        real = batch.checks.run

        def loaded_after_one(check, variant, config, out_dir, **kwargs):
            ran.append(variant["id"])
            result = real(check, variant, config, out_dir, **kwargs)
            self.engine.state = {"state": "ready", "model_id": BRAIN}  # someone starts the brain
            return result

        with mock.patch.object(batch.checks, "run", loaded_after_one):
            self.assertEqual(self.run_batch(self.new_batch([first, second])), batch.STOPPED_CODE)
        self.assertEqual(len(ran), 1)
        self.assertEqual(self.states(first, second), ["ready", "new"])  # the first was judged, the second was not tried

    def test_no_series_starts_while_the_brain_is_loaded(self):
        self.engine.stops = False
        self.engine.state = {"state": "ready", "model_id": BRAIN}
        job = self.make()
        self.campaign()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]], [self.speed_entry(job["id"])])
        with mock.patch.object(series, "run") as run:
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        run.assert_not_called()
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "created")


class LostReservationTest(BatchBase):
    """The launcher drops the reservation while a check of the turn runs, and a request of the user's loads the model on the card beside it: the check fails for the memory it did not get. The message that stops the
    batch says that such a check is made again: nothing may be recorded of it, for the job or for the base."""

    def dropped_during(self, on_the_base: bool):
        """`checks.run` with the reservation gone, and the check failed, in its first run on the unchanged base (`on_the_base`) or on a job's variant; every run is listed, `(check, on the base)`."""
        real, ran = batch.checks.run, []

        def run(check, variant, config, out_dir, **kwargs):
            base = variant["id"].startswith("fake-")
            ran.append((check["name"], base))
            found = real(check, variant, config, out_dir, **kwargs)
            if base != on_the_base or self.beside:
                return found
            self.beside = True
            self.engine.dropped = True
            return {**found, "passed": False, "exit": 1, "why": "exited 1, expected 0"}

        self.beside = False
        patcher = mock.patch.object(batch.checks, "run", run)
        patcher.start()
        self.addCleanup(patcher.stop)
        return ran

    def test_a_check_of_a_built_job_is_not_recorded_and_the_next_run_makes_it_again(self):
        job = self.make(checks_=[self.gpu_check(), self.gpu_check("plain", took_effect=False, argv=["true"])])["id"]
        ran = self.dropped_during(on_the_base=False)
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual([name for name, base in ran if not base], ["five"])  # the other check does not run beside the model either
        after = code.load(job)
        self.assertEqual((after["state"], [each["outcome"] for each in after["attempts"]]), ("built", ["built"]))  # no attempt is used up, and no session is told that its change is wrong
        self.assertIn("the launcher dropped the GPU reservation of the turn while it ran", self.data(batch_id)["why"])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual([(each["n"], each["outcome"]) for each in code.load(job)["attempts"]], [(1, "passed")])
        self.assertEqual(len(self.made), 1)

    def test_a_result_on_the_base_is_not_kept_and_the_next_run_asks_again(self):
        job = self.make(checks_=[self.gpu_check("plain", took_effect=False, argv=["true"]), self.gpu_check()])["id"]
        ran = self.dropped_during(on_the_base=True)
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual((ran, self.states(job)), ([("plain", True)], ["new"]))  # it was refused for good, with every later job of the base
        self.assertFalse(os.path.exists(os.path.join(self.lab, "variants", code.base_variant_id(code.load(job)["tree"], None), "variant", batch.PRECHECK_FILE)))
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.states(job), ["passed"])


class CapTest(BatchBase):
    def test_claude_cap_is_per_batch(self):
        """Three jobs whose local attempts all fail, in the order of a user who lists both drivers (local, then claude): Claude makes two attempts in all, not two each. Every attempt
        leaves a diff of its own (a change that does not build, one more line each time): an attempt that left the diff of an earlier one would end the job."""
        self.write_config(overgear={"drivers": {"patch": ["local", "claude"]}})
        jobs_ = [self.make()["id"] for _ in range(3)]
        batch_id = self.new_batch(jobs_, cap=2)
        self.assertEqual(self.run_batch(batch_id, mode="break"), 0)
        self.assertEqual(self.states(*jobs_), ["failed"] * 3)
        drivers_ = [driver for _, driver, _ in self.made]
        self.assertEqual((drivers_.count("local"), drivers_.count("claude")), (9, 2))  # three attempts of the brain on each job, two of Claude
        self.assertEqual(self.data(batch_id)["claude_used"], 2)
        self.assertEqual([code_id for code_id, driver, _ in self.made if driver == "claude"], ["c1", "c2"])
        self.assertIn("Claude may make 2 attempts in this batch, and has made 2", code.load("c3")["why"])
        self.assertEqual(self.data(batch_id)["state"], "done")

    def test_a_job_that_the_brain_cannot_do_goes_to_nobody_else(self):
        """The user's configuration lists no driver: what overgear does by itself sends no code out of the machine, whatever the batch would let Claude do."""
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job], cap=2), mode="break"), 0)
        self.assertEqual([driver for _, driver, _ in self.made], ["local"] * 3)
        self.assertEqual((self.states(job), self.data()["claude_used"]), (["failed"], 0))

    def test_a_job_that_only_claude_may_make_is_failed_at_once_when_the_cap_is_0(self):
        job = self.make(drivers=["claude"])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job], cap=0), mode="edit"), 0)
        self.assertEqual((self.states(job), self.made), (["failed"], []))

    def test_the_brain_loads_only_for_a_local_attempt(self):
        job = self.make(drivers=["claude"])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job], cap=2), mode="edit"), 0)
        self.assertEqual(self.made, [(job, "claude", "edit")])
        self.assertEqual(self.engine.asked("/v1/chat/completions"), [])
        self.assertEqual(self.data()["claude_used"], 1)


class BudgetTest(BatchBase):
    def test_budget_stops_the_batch(self):
        """Each session takes ten minutes of the clock, the budget is fifteen: the third attempt does not start. A second run goes on, with a new budget."""
        jobs_ = [self.make()["id"] for _ in range(3)]
        batch_id = self.new_batch(jobs_, budget=15)
        self.assertEqual(self.run_batch(batch_id, seconds=600), batch.STOPPED_CODE)
        self.assertEqual(self.states(*jobs_), ["passed", "passed", "ready"])  # a unit that started is finished; the next one does not start
        self.assertEqual(len(self.made), 2)
        data = self.data(batch_id)
        self.assertEqual((data["state"], data["why"]), ("stopped", "the time budget of 15 minutes is used"))
        self.assertEqual(self.run_batch(batch_id, seconds=600), 0)
        self.assertEqual((self.states(*jobs_), len(self.made), self.data(batch_id)["state"]), (["passed"] * 3, 3, "done"))

    def test_run_takes_the_minutes_of_this_run(self):
        jobs_ = [self.make()["id"] for _ in range(4)]
        batch_id = self.new_batch(jobs_, budget=100)
        made = batch._Run(batch.Batch.open(batch_id), self.config, "/", self.notes.append, None)
        self.assertEqual(made.data["budget_minutes"], 100)
        self.assertEqual(batch.run(batch_id, self.config, note=self.notes.append, runner=self.driven(seconds=1200), budget_minutes=30), batch.STOPPED_CODE)
        data = self.data(batch_id)
        self.assertEqual((data["budget_minutes"], data["why"], len(self.made)), (30, "the time budget of 30 minutes is used", 2))
        with self.assertRaisesRegex(batch.BatchError, "whole number of minutes"):
            batch.run(batch_id, self.config, budget_minutes=0)
        self.assertEqual(self.data(batch_id), data)

    def test_a_batch_knows_that_its_minutes_ended(self):
        jobs_ = [self.make()["id"] for _ in range(2)]
        batch_id = self.new_batch(jobs_, budget=15)
        self.assertFalse(batch.out_of_minutes(self.data(batch_id)))
        with mock.patch.object(batch, "MIN_SESSION_S", 300.0):
            self.run_batch(batch_id, seconds=660)
        self.assertIn("no session starts", self.data(batch_id)["why"])
        self.assertTrue(batch.out_of_minutes(self.data(batch_id)))
        for state, why, ended in (("stopped", "the time budget of 15 minutes is used", True), ("stopped", batch.BRAIN_LOADED, False), ("done", None, False),
                                  ("stopped", "the check five did not finish on the base", False), ("stopped", "the series s of c stopped for the state of the machine (card not free)", False)):
            with self.subTest(why=why):
                self.assertIs(batch.out_of_minutes({"state": state, "why": why}), ended)

    def test_the_budget_is_counted_from_the_start_of_each_run(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job], budget=1)
        self.tick(10_000)  # time passed before the run: not the run's
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.states(job), ["passed"])


class LockTest(BatchBase):
    """Whoever holds the GPU lock may be measuring: the batch starts no engine and builds nothing beside him, and leaves him none of its own."""

    def test_the_brain_is_loaded_and_stopped_under_the_lock(self):
        seen = []
        load, stop = launcher.load_model, launcher._let_go
        with mock.patch.object(launcher, "load_model", lambda *args, **kwargs: (seen.append(("load", self.lock_is_free())), load(*args, **kwargs))), \
                mock.patch.object(launcher, "_let_go", lambda *args: (seen.append(("stop", self.lock_is_free())), stop(*args))):
            self.assertEqual(self.run_batch(self.new_batch([self.make()["id"], self.make()["id"]])), 0)
        self.assertEqual(seen, [("load", False), ("load", False), ("stop", False)])  # the second load finds the brain up
        self.assertEqual((self.loads(), self.engine.state["state"], self.lock_is_free()), ([BRAIN], "stopped", True))

    def test_nothing_is_built_and_no_brain_is_loaded_while_another_process_holds_the_lock(self):
        job = self.make()["id"]
        self.engine.state = {"state": "ready", "model_id": "other-q8", "engine": "strata-q4"}  # what the holder measures
        batch_id, seen = self.new_batch([job]), []
        os.makedirs(os.path.dirname(paths.gpu_lock_path()), exist_ok=True)
        held = open(paths.gpu_lock_path(), "a", encoding="utf-8")
        self.addCleanup(held.close)
        fcntl.flock(held, fcntl.LOCK_EX)

        def let_go():
            fast.until(lambda: gate.LOCK_WAIT_NOTE in self.notes)
            seen.append((os.path.exists(os.path.join(self.lab, "variants")), list(self.engine.calls), self.states(job)))
            held.close()

        holder = threading.Thread(target=let_go, daemon=True)
        holder.start()
        self.assertEqual(self.run_batch(batch_id), 0)
        holder.join(fast.HANG_S)
        self.assertEqual((seen, self.states(job)), ([(False, [], ["new"])], ["passed"]))

    def test_the_checks_after_an_attempt_need_no_second_lock(self):
        """A brain turn holds the lock, and a second hold of the same process would wait for itself for ever."""
        job = self.make(checks_=[self.check("five", True), {**self.twice(), "gpu": False}])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual((self.states(job), [turn["kind"] for turn in self.data()["turns"]], self.loads()), (["passed"], ["brain"], [BRAIN]))  # the second attempt is made in the same turn


class BrainTurnTest(BatchBase):
    """A brain turn gives every ready job its attempts; it ends once an hour has passed in it and a built job waits for its checks on the GPU."""

    def jobs_with_one_gpu_check(self):
        first = self.make(checks_=[self.gpu_check()])["id"]
        return [first, self.make()["id"], self.make()["id"]]

    def test_a_brain_turn_ends_after_an_hour_when_a_built_job_waits_for_its_gpu_checks(self):
        jobs_ = self.jobs_with_one_gpu_check()
        batch_id = self.new_batch(jobs_, budget=600)
        order: list = []
        real_check, real_attempt = batch.checks.run, code.attempt

        def check(check_, variant, config, out_dir, **kwargs):
            if check_["gpu"] and variant["id"] == "c1":  # the check of c1's attempt on the GPU (not its took-effect check on the base)
                order.append(("gpu check", variant["id"]))
            return real_check(check_, variant, config, out_dir, **kwargs)

        def attempt(code_id, *args, **kwargs):
            order.append(("attempt", code_id))
            return real_attempt(code_id, *args, **kwargs)

        with mock.patch.object(batch.checks, "run", check), mock.patch.object(code, "attempt", attempt):
            self.assertEqual(self.run_batch(batch_id, seconds=2400), 0)  # each session takes 40 minutes of the clock
        # c1 is built after 40 minutes, c2 starts (the turn is not an hour old); c3 does not (80 minutes, and c1 waits): its checks run first
        self.assertEqual(order, [("attempt", "c1"), ("attempt", "c2"), ("gpu check", "c1"), ("attempt", "c3")])
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu", "brain", "gpu", "brain"])
        self.assertIn("brain turn 2 ends before the next attempt: 1 job built and waiting for its GPU checks after 80 minutes", self.diario(batch_id))
        self.assertEqual(self.states(*jobs_), ["passed"] * 3)

    def test_a_brain_turn_goes_on_while_no_built_job_waits_for_the_gpu(self):
        jobs_ = [self.make()["id"] for _ in range(3)]  # no check needs the GPU: nothing waits, however long the turn is
        batch_id = self.new_batch(jobs_, budget=600)
        self.assertEqual(self.run_batch(batch_id, seconds=2400), 0)
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["brain"])
        self.assertEqual(len(self.made), 3)

    def test_a_brain_turn_of_less_than_an_hour_is_not_cut(self):
        jobs_ = self.jobs_with_one_gpu_check()
        batch_id = self.new_batch(jobs_, budget=600)
        self.assertEqual(self.run_batch(batch_id, seconds=1200), 0)  # 20 minutes each: c3 starts at 40 minutes, with c1 waiting
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu", "brain", "gpu"])
        self.assertEqual(len(self.made), 3)

    def test_the_turn_is_counted_from_its_own_start(self):
        """The clock before the turn is not the turn's: a long GPU turn before it does not end it at once."""
        jobs_ = self.jobs_with_one_gpu_check()
        batch_id = self.new_batch(jobs_, budget=6000)
        real = batch._Run.gpu_turn

        def slow_gpu_turn(run):
            real(run)
            self.tick(7200)  # the GPU turn took two hours

        with mock.patch.object(batch._Run, "gpu_turn", slow_gpu_turn):
            self.assertEqual(self.run_batch(batch_id, seconds=600), 0)
        self.assertEqual(len(self.made), 3)
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu", "brain", "gpu"])

    def test_every_pending_check_of_a_gpu_turn_runs_before_a_speed_series(self):
        """Two jobs wait for the GPU when the turn starts, a built one with a check and a passed one with a series: the check first."""
        waiting = self.ready(checks_=[self.gpu_check()])
        passed = self.make()
        self.campaign()
        self.assertEqual(self.attempt(waiting, "edit")["outcome"], "built")
        code.set_state(passed, "passed")
        batch_id = self.new_batch([waiting["id"], passed["id"]], [self.speed_entry(passed["id"])])
        order: list = []
        real = batch.checks.run

        def check(check_, variant, config, out_dir, **kwargs):
            order.append(("check", variant["id"]))
            return real(check_, variant, config, out_dir, **kwargs)

        def run(campaign, sid, config, root="/", note=print, held=False):
            order.append(("series", sid))
            return {}

        with mock.patch.object(batch.checks, "run", check), mock.patch.object(series, "run", run):
            self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(order, [("check", waiting["id"]), ("series", "exam-x1")])
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu"])

    # ---- a brain that does not start

    WORDS = "the brain %s could not be loaded for the attempts of batch b1: launcher answered 502 launch_failed: %s did not load: out of memory"

    @contextlib.contextmanager
    def told(self):
        """The notices that the user would see on his desktop meanwhile."""
        with mock.patch.object(notice, "tell") as tell:
            yield tell.call_args_list

    def test_a_brain_that_does_not_start_gives_its_turn_to_the_next_that_passed(self):
        for model in ("third-q4", "second-q4"):  # the second is the one checked last
            self.installed(model)
            self.checked(model)
        before = read(os.path.dirname(self.config_file), os.path.basename(self.config_file))
        said = "Il motore di overgear %s non parte: i lavori sul codice vanno avanti con second-q4." % BRAIN
        for code_ in ("launch_failed", "engine_not_runnable", "no_eligible_engine", "unknown_model"):
            with self.subTest(code=code_), self.told() as told:
                self.engine.state = {"state": "stopped", "model_id": None}
                self.does_not_start(BRAIN, code_)
                job = self.make()["id"]
                batch_id = self.new_batch([job])
                self.assertEqual(self.run_batch(batch_id), 0)
                self.assertEqual((self.states(job), code.load(job)["drivers_used"]), (["passed"], {"local": 1}))
                self.assertEqual((self.ran_on()[-1], self.loads()[-2:]), ((job, "second-q4"), [BRAIN, "second-q4"]))  # the session names it too, or the launcher would load the first one again
                self.assertEqual(told, [mock.call("overgear", said)])
                self.assertEqual(self.diario(batch_id).count(said), 1)
                self.assertIn("launcher answered 502 %s: %s did not load: out of memory" % (code_, BRAIN), self.diario(batch_id))
                self.assertIn("job %s: attempt 1 by local on second-q4 built" % job, self.diario(batch_id))
        self.assertEqual(read(os.path.dirname(self.config_file), os.path.basename(self.config_file)), before)

    def test_a_card_that_is_taken_is_no_fault_of_the_brain(self):
        self.installed("second-q4")
        self.checked("second-q4")
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with self.told() as told:
            for code_ in ("gpu_reserved", "bench_running", "media_running", "engine_busy", "stop_failed", "card_stuck", "bad_options", "internal_error"):
                with self.subTest(code=code_):
                    self.does_not_start(BRAIN, code_)
                    with self.assertRaisesRegex(batch.BatchError, "^the brain %s could not be loaded for the attempts of batch b1: launcher answered 502 %s: [^;]*$" % (BRAIN, code_)):
                        self.run_batch(batch_id)
                    self.assertEqual((self.data()["state"], self.states(job)), ("stopped", ["ready"]))
            self.write_config(port=int(refused_url().rsplit(":", 1)[1]))
            with self.assertRaisesRegex(batch.BatchError, "^the brain %s could not be loaded for the attempts of batch b1: [^;]*does not answer" % BRAIN):
                self.run_batch(batch_id)
        self.assertEqual((set(self.loads()), self.made, told), ({BRAIN}, [], []))

    def test_a_load_that_somebody_stopped_is_no_fault_of_the_brain(self):
        """The launcher answers `launch_failed` then too (the button of the page, `firemine stop`, a restart of the launcher): its status says whether the engine ended by itself."""
        self.installed("second-q4")
        self.checked("second-q4")
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        for what, engine in (("it was stopped", {"state": "stopped", "model_id": BRAIN}), ("another model is up", {"state": "ready", "model_id": "third-q4"}),
                             ("another model did not load", {"state": "failed", "model_id": "third-q4"}), ("the launcher is gone", {}),
                             ("a signal from outside ended its engine", {"state": "failed", "model_id": BRAIN, "engine": "strata-q4", "error": "strata-q4 was killed by SIGTERM while loading\nloading", "ready_at": None,
                                                                         "exit": {"signal": "SIGTERM", "code": None}})):
            with self.subTest(what), self.told() as told:
                self.engine.state = {"state": "stopped", "model_id": None}
                self.engine.refuses[BRAIN] = (502, "launch_failed", "%s did not load: stopped" % BRAIN, engine)
                with self.assertRaises(batch.BatchError) as caught:
                    self.run_batch(batch_id)
                self.assertEqual(str(caught.exception), "the brain %s could not be loaded for the attempts of batch b1: launcher answered 502 launch_failed: %s did not load: stopped" % (BRAIN, BRAIN))
                self.assertEqual((self.data()["state"], self.states(job), set(self.loads()), self.made, told), ("stopped", ["ready"], {BRAIN}, [], []))

    def test_a_brain_that_does_not_start_is_not_asked_twice(self):
        """The first job needs two attempts, and the GPU turn between them stops the model that took the turn: the next brain turn asks for that one at once."""
        self.installed("second-q4")
        self.checked("second-q4")
        self.does_not_start(BRAIN)
        jobs_ = [self.make(checks_=[self.gpu_check(), self.twice()])["id"], self.make()["id"], self.make()["id"]]
        with self.told() as told:
            self.assertEqual(self.run_batch(self.new_batch(jobs_)), 0)
        self.assertEqual([turn["kind"] for turn in self.data()["turns"]], ["gpu", "brain", "gpu", "brain", "gpu"])
        self.assertEqual(self.loads(), [BRAIN, "second-q4", "second-q4"])
        self.assertEqual(self.ran_on(), [(each, "second-q4") for each in (*jobs_, jobs_[0])])
        self.assertEqual((len(told), self.diario().count("Il motore di overgear")), (1, 1))

    def test_with_no_other_brain_the_batch_stops_with_its_words(self):
        for model in ("second-q4", "third-q4"):
            self.installed(model)
        self.checked("third-q4", passed=False)
        self.does_not_start(BRAIN)
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with self.told() as told:
            with self.assertRaises(batch.BatchError) as caught:
                self.run_batch(batch_id)
            self.assertEqual(str(caught.exception), self.WORDS % (BRAIN, BRAIN))
            self.assertEqual((self.data()["state"], self.data()["why"], self.states(job), self.loads()), ("stopped", "BatchError: " + self.WORDS % (BRAIN, BRAIN), ["ready"], [BRAIN]))
            self.checked("second-q4")  # and with one that passed and does not start either: the words of both
            self.does_not_start("second-q4")
            with self.assertRaises(batch.BatchError) as caught:
                self.run_batch(batch_id)
        self.assertEqual(str(caught.exception), "; ".join(self.WORDS % (model, model) for model in (BRAIN, "second-q4")))
        self.assertEqual((self.made, told, self.diario().count("Il motore di overgear")), ([], [], 0))  # nobody goes on

    # ---- a brain that repeats itself

    FOUND = repeats.Repeats("Read", 'Read {"file_path": "/a.py"}', 5)

    def run_repeating(self, batch_id, repeating, config=None):
        """Run the batch: a session on a job and a model of which `repeating(job, model)` is true repeats itself, and any other edits the tree."""
        edits = self.driven("edit")

        def run(argv, env, cwd, log_path):
            job, model = os.path.basename(cwd), argv[argv.index("--model") + 1]
            if repeating(job, model):
                self.sessions.append({"argv": argv, "cwd": cwd})
                raise self.FOUND
            return edits(argv, env, cwd, log_path)

        return batch.run(batch_id, self.config, note=self.notes.append, runner=run)

    def test_a_brain_that_repeats_itself_twice_gives_the_job_to_the_next_that_passed(self):
        self.installed("second-q4")
        self.checked("second-q4")
        jobs_ = [self.make()["id"] for _ in range(2)]
        self.assertEqual(self.run_repeating(self.new_batch(jobs_), lambda job, model: model == BRAIN and job == "c1"), 0)
        self.assertEqual(self.states(*jobs_), ["passed", "passed"])
        self.assertEqual([model for job, model in self.ran_on() if job == "c1"], [BRAIN, BRAIN, "second-q4"])
        self.assertEqual(code.load("c1")["drivers_used"], {"local": 1})
        prompts = [session["argv"][session["argv"].index("-p") + 1] for session in self.sessions if session["cwd"].endswith("c1")]
        self.assertEqual([repeats.HEADING in prompt and self.FOUND.call in prompt for prompt in prompts], [False, True, True])
        said = "La sessione di %s sul lavoro c1 ripeteva sempre la stessa azione, senza andare avanti, ed è stata fermata. Non è un giudizio sul lavoro: " % BRAIN
        self.assertEqual([self.diario().count(said + end) for end in ("ci riprova un'altra sessione, che sa che cosa veniva ripetuto.", "è la seconda volta, e il lavoro passa a second-q4.")], [1, 1])
        self.assertIn('job c1: attempt 1 by local on %s repeats itself: the same call 5 times in a row: Read {"file_path": "/a.py"}' % BRAIN, self.diario())

    def test_the_brain_that_took_the_turn_is_asked_first_for_the_rest_of_the_run(self):
        self.installed("second-q4")
        self.checked("second-q4")
        jobs_ = [self.make(checks_=[self.gpu_check()])["id"], self.make()["id"], self.make()["id"]]
        self.assertEqual(self.run_repeating(self.new_batch(jobs_), lambda job, model: model == BRAIN), 0)
        self.assertEqual(self.states(*jobs_), ["passed"] * 3)
        ran = [model for _, model in self.ran_on()]
        self.assertEqual(ran[ran.index("second-q4"):], ["second-q4"] * 3)

    def test_a_second_run_remembers_who_repeated_itself_on_the_job(self):
        job = self.ready()
        with mock.patch.object(drivers, "ATTEMPTS", 3):
            for _ in range(2):
                code.attempt(job["id"], "local", self.config, runner=mock.Mock(side_effect=self.FOUND), note=self.notes.append)
        self.installed("second-q4")
        self.checked("second-q4")
        self.assertEqual(self.run_batch(self.new_batch([job["id"]])), 0)
        self.assertEqual((self.ran_on(), self.loads()), ([("c1", "second-q4")], ["second-q4"]))

    def test_with_no_other_brain_the_job_fails_and_the_others_go_on(self):
        """The exams of a model are its own: one on which it repeats itself is failed, and the rest are made."""
        for name in (None, BRAIN):
            with self.subTest(brain=name):
                self.sessions.clear()
                jobs_ = [self.make()["id"] for _ in range(2)]
                batch_id = batch.new(jobs_, [], 60, 0, brain=name)
                self.assertEqual(self.run_repeating(batch_id, lambda job, model: job == jobs_[0]), 0)
                self.assertEqual((self.states(*jobs_), [job for job, _ in self.ran_on()].count(jobs_[0])), (["failed", "passed"], 2))
                self.assertRegex(code.load(jobs_[0])["why"], "the last session repeats itself: the same call 5 times in a row")
                self.assertIn("Non è un giudizio sul lavoro: nessun altro può provarci.", self.diario(batch_id))

    def test_a_job_goes_to_claude_when_no_brain_is_left_for_it(self):
        job = self.make(drivers=["local", "claude"])["id"]
        self.assertEqual(self.run_repeating(self.new_batch([job]), lambda job, model: model == BRAIN), 0)
        self.assertEqual(([model for _, model in self.ran_on()], self.states(job)), ([BRAIN, BRAIN, "sonnet"], ["passed"]))
        self.assertIn("è la seconda volta, e il lavoro passa a Claude.", self.diario())

    def test_a_next_brain_that_does_not_start_does_not_stop_the_jobs_that_the_first_can_do(self):
        self.installed("second-q4")
        self.checked("second-q4")
        self.does_not_start("second-q4")
        jobs_ = [self.make()["id"] for _ in range(2)]
        self.assertEqual(self.run_repeating(self.new_batch(jobs_), lambda job, model: job == "c1"), 0)
        self.assertEqual(self.states(*jobs_), ["failed", "passed"])
        self.assertIn(self.WORDS % ("second-q4", "second-q4"), self.diario())

    def test_the_exams_of_a_model_never_pass_to_another(self):
        for model in ("second-q4", "third-q4"):
            self.installed(model)
            self.checked(model)
        self.does_not_start("third-q4")
        job = self.make()["id"]
        batch_id = batch.new([job], [], 60, 0, brain="third-q4")
        with self.told() as told, self.assertRaises(batch.BatchError) as caught:
            self.run_batch(batch_id)
        self.assertEqual(str(caught.exception), self.WORDS % ("third-q4", "third-q4"))
        self.assertEqual((self.loads(), self.made, self.states(job), told), (["third-q4"], [], ["ready"], []))

    def test_the_jobs_of_the_model_that_took_the_turn_are_first(self):
        """A load takes minutes: the model that took the turn is not put out by the model of another kind while it has jobs left."""
        for model in ("second-q4", "third-q4"):
            self.installed(model)
        self.checked("third-q4")
        self.does_not_start(BRAIN)
        self.write_config(overgear={"local_models": {"port": "second-q4"}})
        jobs_ = [self.make()["id"], self.make("port", change=test_code.PortTest.CONFLICT)["id"], self.make()["id"]]
        self.assertEqual(self.run_batch(self.new_batch(jobs_)), 0)
        self.assertEqual(self.ran_on(), [("c1", "third-q4"), ("c3", "third-q4"), ("c2", "second-q4")])
        self.assertEqual(self.loads(), [BRAIN, "third-q4", "second-q4"])


class SessionTimeTest(BatchBase):
    """A session may not outlast the budget: its limit is what the budget has left, and none starts with less than `batch.MIN_SESSION_S`."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(code, "SESSION_TIMEOUT_S", 7200.0)  # the real limit: fast.py shortens it for the sessions that hang
        patcher.start()
        self.addCleanup(patcher.stop)

    def spy_attempts(self):
        limits: list = []
        real = code.attempt

        def attempt(*args, **kwargs):
            limits.append(kwargs.get("timeout_s"))
            return real(*args, **kwargs)

        patcher = mock.patch.object(code, "attempt", attempt)
        patcher.start()
        self.addCleanup(patcher.stop)
        return limits

    def test_a_session_gets_at_most_what_the_budget_has_left(self):
        limits = self.spy_attempts()
        jobs_ = [self.make()["id"] for _ in range(2)]
        self.assertEqual(self.run_batch(self.new_batch(jobs_, budget=1), seconds=0), 0)  # one minute of budget, sessions of no time on the clock
        self.assertEqual(limits, [60.0, 60.0])
        limits.clear()
        more = [self.make()["id"] for _ in range(2)]
        self.assertEqual(self.run_batch(self.new_batch(more, budget=600), seconds=0), 0)
        self.assertEqual(limits, [7200.0] * 2)  # a long budget leaves the usual limit

    def test_the_limit_falls_with_the_clock(self):
        limits = self.spy_attempts()
        jobs_ = [self.make()["id"] for _ in range(2)]
        self.assertEqual(self.run_batch(self.new_batch(jobs_, budget=15), seconds=600), 0)  # a quarter of an hour: 15 minutes, then 5
        self.assertEqual(limits, [900.0, 300.0])

    def test_no_session_starts_with_a_few_minutes_left_and_the_brain_is_not_loaded_for_it(self):
        limits = self.spy_attempts()
        jobs_ = [self.make()["id"] for _ in range(2)]
        batch_id = self.new_batch(jobs_, budget=15)
        with mock.patch.object(batch, "MIN_SESSION_S", 300.0):
            self.assertEqual(self.run_batch(batch_id, seconds=660), batch.STOPPED_CODE)  # 11 minutes gone: 4 left
        self.assertEqual(len(limits), 1)
        data = self.data(batch_id)
        self.assertEqual(data["state"], "stopped")
        self.assertRegex(data["why"], r"15 minutes.*less than 5 minutes left.*no session starts")
        self.assertEqual(self.states(*jobs_), ["passed", "ready"])
        self.assertEqual(len(self.engine.asked("/v1/chat/completions")), 1)  # the brain was loaded for the first attempt only
        self.assertEqual(self.run_batch(batch_id), 0)  # a second run has a new budget
        self.assertEqual(self.states(*jobs_), ["passed", "passed"])

    def test_a_session_that_the_end_of_the_minutes_cuts_leaves_the_job_to_the_next_run(self):
        job = self.make(drivers=["claude"])["id"]
        batch_id = self.new_batch([job], budget=15)

        def cut(argv, env, cwd, log_path):
            self.tick(900)
            raise subprocess.TimeoutExpired("claude", 900)

        for _ in range(3):
            self.assertEqual(batch.run(batch_id, self.config, note=self.notes.append, runner=cut), batch.STOPPED_CODE)
            data = self.data(batch_id)
            self.assertEqual((batch.out_of_minutes(data), data["claude_used"], self.states(job)), (True, 0, ["ready"]))
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.states(job), self.data(batch_id)["claude_used"]), (["passed"], 1))

    def test_the_claude_driver_is_bounded_too(self):
        limits = self.spy_attempts()
        job = self.make(drivers=["claude"])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job], budget=1)), 0)
        self.assertEqual(limits, [60.0])


class KilledRunnerTest(BatchBase):
    """A runner that is killed (SIGKILL, the OOM killer, a reboot) cannot stop what it started in a group of its own: a check that holds the card, a
    base build that goes on writing into the directory the next run rebuilds. The runner records the group before it waits (`RUNNING.json` of the
    batch) and the next `run` stops it, as `code.recover` stops a session. The runner is a forked process that the test kills with SIGKILL."""

    # the first run of the check hangs (the marker is its memory), every later one is the check that the job's change satisfies
    HANG_ONCE = "if [ -e '%(marker)s' ]; then grep -q five {tree}/src/core.c; exit $?; fi; touch '%(marker)s'; echo $$ > '%(pid)s'; sleep %(seconds)d"

    def setUp(self):
        super().setUp()
        self.marker = os.path.join(self.scratch, "first-run")
        self.pid_file = os.path.join(self.scratch, "check.pid")

    def hanging_check(self):
        return self.check("hangs", argv=["sh", "-c", self.HANG_ONCE % {"marker": self.marker, "pid": self.pid_file, "seconds": fast.LIVES_S}])

    def running_file(self, batch_id="b1") -> str:
        return os.path.join(self.lab, "batches", batch_id, "RUNNING.json")

    def crash(self, batch_id: str, started) -> dict:
        """`batch.run` in a forked process, killed with SIGKILL once `started()` is true and `RUNNING.json` is there; what the file recorded."""
        pid = os.fork()
        if pid == 0:  # the runner that is killed
            try:
                batch.run(batch_id, self.config, note=lambda text: None, runner=self.driven("edit"))
            finally:
                os._exit(0)

        def running():
            if started() and os.path.isfile(self.running_file(batch_id)):
                with contextlib.suppress(ValueError):
                    return json.loads(read(os.path.dirname(self.running_file(batch_id)), "RUNNING.json"))

        recorded = fast.until(running)
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        if recorded is None:
            self.fail("the runner did not get to start what is to be recorded")
        self.addCleanup(self.kill_group, recorded["pgid"])
        return recorded

    @staticmethod
    def kill_group(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def test_a_took_effect_check_that_a_killed_runner_left_running_is_stopped_by_the_next_run(self):
        job = self.make(checks_=[self.hanging_check()])["id"]
        batch_id = self.new_batch([job])
        recorded = self.crash(batch_id, lambda: os.path.isfile(self.pid_file))
        self.assertEqual(sorted(recorded), ["pgid", "start_ticks", "what"])
        self.assertEqual((recorded["what"], recorded["start_ticks"]), ("the took-effect check hangs of c1 on the base", gate.start_ticks(recorded["pgid"])))
        self.assertTrue(gate.group_alive(recorded["pgid"]), "the check outlived the runner that started it")
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertFalse(gate.group_alive(recorded["pgid"]), "the next run stopped it")
        self.assertFalse(os.path.exists(self.running_file(batch_id)))
        self.assertIn("the earlier run was killed while it ran the took-effect check hangs of c1 on the base (process group %d): stopped" % recorded["pgid"],
                      self.diario(batch_id))
        self.assertEqual(self.states(job), ["passed"])  # and it went on from the state of the job

    def test_a_check_of_a_built_job_is_stopped_too(self):
        job = self.ready(checks_=[self.hanging_check()])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        batch_id = self.new_batch([job["id"]])
        recorded = self.crash(batch_id, lambda: os.path.isfile(self.pid_file))
        self.assertEqual(recorded["what"], "the check hangs of c1")
        self.assertTrue(gate.group_alive(recorded["pgid"]))
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertFalse(gate.group_alive(recorded["pgid"]))
        self.assertEqual(self.states(job["id"]), ["passed"])

    def test_a_base_build_that_a_killed_runner_left_running_is_stopped_before_the_next_run_rebuilds_it(self):
        marker = os.path.join(self.scratch, "base-hangs")
        write(self.scratch, "scripts/build-fake.sh", test_code.FAKE_BUILD.replace(
            'echo "building $TREE into $OUT"\n', 'echo "building $TREE into $OUT"\nif [ -e "%s" ]; then sleep %d & echo "$$ $!" > "%s.pids"; wait; fi\n' % (marker, fast.LIVES_S, marker))
            % {"pin": self.pin})
        os.chmod(self.script, 0o755)
        write(self.scratch, "base-hangs", "")
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        recorded = self.crash(batch_id, lambda: os.path.isfile(marker + ".pids"))
        base = code.base_variant_id(code.load(job)["tree"], None)
        self.assertEqual(recorded["what"], "the build of the base variant %s" % base)
        self.assertTrue(gate.group_alive(recorded["pgid"]), "the build outlived the runner that started it")
        os.unlink(marker)  # the script that hung once builds now
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertFalse(gate.group_alive(recorded["pgid"]))
        self.assertIn("the earlier run was killed while it ran the build of the base variant %s (process group %d): stopped" % (base, recorded["pgid"]),
                      self.diario(batch_id))
        self.assertEqual(self.states(job), ["passed"])

    def test_the_group_is_recorded_while_it_runs_and_nothing_is_left_after_a_run_that_ends(self):
        batch_id = "b1"
        # a check that ends only when `RUNNING.json` holds its own group while it runs (the file is written just after the process starts), or after `HANG_S`: a runner that is killed never writes it
        sees_it = "n=0; until grep -q '\"pgid\"' '%s'; do [ $n -lt %d ] || exit 1; sleep 0.05; n=$((n+1)); done" % (self.running_file(batch_id), 20 * fast.HANG_S)
        job = self.make(checks_=[self.check(), self.check("recorded", took_effect=False, argv=["sh", "-c", sees_it])])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["passed"])
        self.assertFalse(os.path.exists(self.running_file(batch_id)))
        # a check that cannot start (a placeholder that cannot be filled) leaves nothing recorded either
        broken = self.make(checks_=[self.check(), self.check("nobody", took_effect=False, argv=["true", "{model:nobody}"])])["id"]
        self.assertEqual(self.run_batch(self.new_batch([broken])), 0)
        self.assertFalse(os.path.exists(self.running_file("b2")))

    def test_a_recorded_group_that_is_gone_or_is_not_the_one_that_was_started_is_left_alone(self):
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]])
        bystander = subprocess.Popen(["sleep", str(fast.LIVES_S)], start_new_session=True)
        self.addCleanup(lambda: (bystander.kill(), bystander.wait()))
        for what, entry, found in (("reused", {"what": "a check", "pgid": bystander.pid, "start_ticks": gate.start_ticks(bystander.pid) + 1}, "not ours"),
                                   ("gone", {"what": "a check", "pgid": 2 ** 22 - 3, "start_ticks": 1}, "gone")):
            with self.subTest(what=what):
                fsio.write_json(self.running_file(batch_id), entry)
                self.assertEqual(self.run_batch(batch_id), 0)
                self.assertIn("(process group %d): %s" % (entry["pgid"], found), self.diario(batch_id))
                self.assertFalse(os.path.exists(self.running_file(batch_id)))
                self.assertIsNone(bystander.poll())  # nothing was sent to the process that has the id now

    def test_a_record_that_cannot_be_read_stops_the_run_with_its_path(self):
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]])
        write(os.path.dirname(self.running_file(batch_id)), "RUNNING.json", "{not json")
        with self.assertRaisesRegex(batch.BatchError, "cannot read .*RUNNING.json"):
            self.run_batch(batch_id)
        self.assertEqual(self.data(batch_id)["state"], "stopped")
        self.assertTrue(os.path.exists(self.running_file(batch_id)))  # kept: somebody has to look at it


class StatesTest(BatchBase):
    def test_a_done_batch_has_nothing_to_run(self):
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.data(batch_id)["turns"], self.engine.calls, self.made), ([], [], []))

    def test_two_runners_are_not_allowed_at_once(self):
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]])
        with open(os.path.join(self.lab, "batches", "RUN.lock"), "a", encoding="utf-8") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(batch.BatchError, "being run by another process"):
                self.run_batch(batch_id)
        self.assertEqual(self.run_batch(batch_id), 0)

    def test_one_batch_runs_at_a_time_in_the_lab_and_the_refusal_names_it(self):
        """The lock is the lab's, not the batch's: a second batch is refused while the first runs, whoever it is, with the first one's id."""
        first, second = self.make(), self.make()
        code.set_state(first, "passed")
        code.set_state(second, "passed")
        one, two = self.new_batch([first["id"]]), self.new_batch([second["id"]])
        seen = []

        def while_one_runs(*args, **kwargs):
            seen.append(self.refusal(two))
            seen.append(self.refusal(one))  # the same batch twice is refused too
            raise _Done()

        class _Done(Exception):
            pass

        with mock.patch.object(batch._Run, "go", while_one_runs), self.assertRaises(_Done):
            self.run_batch(one)
        self.assertRegex(seen[0], r"batch b1 is being run by another process.*one batch at a time.*batch b2 waits for it.*batch show b1")
        self.assertRegex(seen[1], r"batch b1 is being run by another process.*one batch at a time.*batch b1 waits for it")
        self.assertEqual(self.run_batch(two), 0)  # the lock was let go with the first run
        self.assertEqual(self.run_batch(one), 0)

    def refusal(self, batch_id: str) -> str:
        with self.assertRaises(batch.BatchError) as refused:
            self.run_batch(batch_id)
        return str(refused.exception)

    def test_the_brain_turn_loads_the_brain_when_another_model_is_loaded(self):
        """Another model is ready when the brain turn starts: the request that names the brain makes the launcher switch (its own `switch_model`), the attempt runs, and the brain is stopped at the end of the turn.
        It is the way Claude Code loads a model; `/api/engine/start` would be refused 409 for any engine that is active."""
        self.engine.state = {"state": "ready", "model_id": "other-q8", "engine": "strata-q4"}
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual(self.states(job), ["passed"])
        self.assertEqual((self.engine.state["state"], self.loads(), self.made), ("stopped", [BRAIN], [(job, "local", "edit")]))
        self.assertEqual(self.engine.asked("/v1/chat/completions", "/api/engine/start", "/api/engine/stop"), ["/v1/chat/completions", "/api/engine/stop"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])

    def test_a_launcher_that_cannot_load_the_brain_stops_the_batch_with_its_words_and_the_next_run_goes_on(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        self.engine.refuse = (409, "bench_running", "a benchmark is running; other requests would change its result")
        with self.assertRaisesRegex(batch.BatchError, "the brain %s could not be loaded for the attempts of batch b1: launcher answered 409 bench_running: "
                                                      "a benchmark is running" % BRAIN):
            self.run_batch(batch_id)
        data = self.data(batch_id)
        self.assertEqual(data["state"], "stopped")
        self.assertIn("could not be loaded", data["why"])
        self.assertEqual((self.states(job), self.made), (["ready"], []))
        self.engine.refuse = None  # the benchmark is over
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.states(job), ["passed"])

    def test_an_error_stops_the_batch_and_is_raised(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with mock.patch.object(code, "attempt", side_effect=code.CodeError("git cannot read the repository")):
            with self.assertRaisesRegex(code.CodeError, "git cannot read"):
                self.run_batch(batch_id)
        data = self.data(batch_id)
        self.assertEqual(data["state"], "stopped")
        self.assertIn("CodeError", data["why"])
        self.assertEqual(self.states(job), ["ready"])
        self.assertEqual(self.run_batch(batch_id), 0)  # the repository is fine now: the batch goes on from the state of the job
        self.assertEqual(self.states(job), ["passed"])

    def test_a_job_that_a_killed_runner_left_attempting_is_recovered_first(self):
        job = self.ready()
        mended = []

        def recover(code_id):
            mended.append(code_id)
            current = code.load(code_id)
            code.set_state(current, "ready")
            return {"why": "overgear was stopped before the attempt ended"}

        stuck = code.load(job["id"])
        code.set_state(stuck, "attempting")
        batch_id = self.new_batch([job["id"]])
        with mock.patch.object(code, "recover", recover):
            self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((mended, self.states(job["id"])), (["c1"], ["passed"]))
        self.assertIn("job c1 was attempting when an earlier run was killed", self.diario())

    def test_the_runner_drops_anthropic_variables(self):
        """The runner measures, it is not driven: the variables that point at the brain are gone when a series runs, so the series is not refused for
        a campaign whose model is the brain."""
        job = self.make()
        self.campaign()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]], [self.speed_entry(job["id"])])
        os.environ.update(ANTHROPIC_MODEL=BRAIN, ANTHROPIC_BASE_URL="http://127.0.0.1:8080", ANTHROPIC_AUTH_TOKEN="x", ANTHROPIC_SMALL_FAST_MODEL=BRAIN)
        seen = []

        def fake_run(campaign, sid, config, root="/", note=print, held=False):
            seen.append({name: os.environ.get(name) for name in ("ANTHROPIC_MODEL", "ANTHROPIC_BASE_URL")})
            handoff.refuse_own_driver(campaign, config, os.environ)  # what `series.run` does first: the brain's own model would be refused
            return {}

        with mock.patch.object(series, "run", fake_run):
            self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(seen, [{"ANTHROPIC_MODEL": None, "ANTHROPIC_BASE_URL": None}])
        self.assertEqual([name for name in os.environ if name.startswith("ANTHROPIC_")], [])
        with self.assertRaises(handoff.HandoffError):  # and the refusal is real: it is the variable's absence that let the series through
            handoff.refuse_own_driver(Campaign.open(paths.campaign_root(), "exam-brain"), self.config, {"ANTHROPIC_MODEL": BRAIN})


class SpeedTest(BatchBase):
    def setUp(self):
        super().setUp()
        self.campaign()
        self.series_calls: list = []

        def fake(name):
            def run(campaign, sid, config, root="/", note=print, held=False):
                self.series_calls.append((name, campaign.state["slug"], sid, held, self.engine.holder, self.lock_is_free()))
                return {}
            return run

        for name in ("run", "resume"):
            patcher = mock.patch.object(series, name, fake(name))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_job_that_passes_gets_its_series_made_and_run_in_the_same_gpu_turn(self):
        job = self.make(checks_=[self.gpu_check()])["id"]
        batch_id = self.new_batch([job], [self.speed_entry(job)])
        self.assertEqual(self.run_batch(batch_id), 0)
        # held is the turn's reservation (`launcher.Hold` "r1"), so that the series sees when the launcher drops it: the series took neither the reservation nor the lock (the fake would have found the lock taken either way)
        self.assertEqual(self.series_calls, [("run", "exam-brain", "exam-x1", "r1", "r1", False)])
        entry = self.data(batch_id)["speed"][0]
        self.assertEqual((entry["state"], entry["why"]), ("done", None))
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu", "brain", "gpu"])  # the series ran in the last turn
        self.assertTrue(os.path.isfile(os.path.join(paths.campaign_root(), "exam-brain", "series", "exam-x1", "SERIES.json")))
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), ["/api/gpu/reserve"] * 2)  # one hold per turn, none for the series

    def test_a_job_without_gpu_checks_still_gets_a_gpu_turn_for_its_series(self):
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job], [self.speed_entry(job)])), 0)
        self.assertEqual(self.series_calls, [("run", "exam-brain", "exam-x1", "r1", "r1", False)])
        self.assertEqual([turn["kind"] for turn in self.data()["turns"]], ["brain", "gpu"])

    def test_a_series_that_was_started_and_stopped_is_resumed(self):
        job = self.make()
        code.set_state(job, "passed")
        entry = self.speed_entry(job["id"])
        batch_id = self.new_batch([job["id"]], [entry])
        batch.make_speed_series(entry)  # what an earlier run did before it was stopped, in the middle of the series
        write(os.path.join(paths.campaign_root(), "exam-brain", "series", "exam-x1"), "progress.json", "{}\n")
        self.run_batch(batch_id)
        self.assertEqual([call[:3] for call in self.series_calls], [("resume", "exam-brain", "exam-x1")])
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "done")

    NOW = 1_800_000_000.0  # the system clock of the tests that cut a series

    NEVER_READY = "engine exited with code 1 before it was ready"  # what `arm.json` says of an arm whose engine did not start (`arms.engine_start_failed`)

    def cut_series(self, ran: dict, kind: str = "abba", failed: dict | None = None, gap_minutes: int | None = None):
        """A passed job whose series was made and cut after the arms of `ran` (name -> (start, end) seconds before `NOW`): their `arm.json`, their `progress.json`, and a batch
        that goes on with it. `failed` is the `failed` of an arm's `arm.json` (name -> why; the arm is of `ran` too). The series has the frozen rules that a series that ran an arm has
        (`series.run` freezes them before the first), with `verdict.max_arm_gap_minutes` `gap_minutes` when it is given. Returns (the batch's id, the series' directory)."""
        failed = failed or {}
        job = self.make()
        code.set_state(job, "passed")
        entry = self.speed_entry(job["id"])
        batch_id = self.new_batch([job["id"]], [entry])
        batch.make_speed_series(entry)
        directory = os.path.join(paths.campaign_root(), "exam-brain", "series", "exam-x1")
        if gap_minutes is not None:
            frozen = json.loads(read(directory, "RULES.json"))
            frozen["verdict"]["max_arm_gap_minutes"] = gap_minutes
            write(directory, "RULES.json", json.dumps(frozen))
        rules.freeze(os.path.join(directory, "RULES.json"))
        if kind != "abba":
            found = json.loads(read(directory, "SERIES.json"))
            write(directory, "SERIES.json", json.dumps(dict(found, kind=kind)))
        for name in ran:
            write(os.path.join(directory, "arms", name), "arm.json", json.dumps({"name": name, "failed": failed.get(name)}))
        write(directory, "progress.json", json.dumps({"finished": list(ran), "disturbed": {}, "running": None,
                                                      "timing": {name: {"start": self.NOW - start, "end": self.NOW - end, "failed": name in failed} for name, (start, end) in ran.items()}}))
        return batch_id, directory

    def test_an_a_b_b_a_that_was_cut_and_goes_on_hours_later_runs_all_four_arms_again(self):
        """Two arms ran at 17:58 and the two others were run at 20:44 (a real series: the user stopped the batch, "it needs the PC"): the verdict took the 158 minutes between
        the two halves for the change. What ran is put aside, with the part of `progress.json` that listed it, and the four arms run in one hold."""
        three_hours = 3 * 3600.0
        batch_id, directory = self.cut_series({"old1": (three_hours + 480, three_hours + 240), "new1": (three_hours + 200, three_hours)})
        with mock.patch.object(batch, "_epoch", lambda: self.NOW):
            self.run_batch(batch_id)
        self.assertEqual([call[:3] for call in self.series_calls], [("resume", "exam-brain", "exam-x1")])
        progress = json.loads(read(directory, "progress.json"))
        self.assertEqual((progress["finished"], progress["timing"], progress["disturbed"]), ([], {}, {}))  # the series has no arm that ran: all four are to run
        for name in ("old1", "new1"):
            self.assertFalse(os.path.exists(os.path.join(directory, "arms", name)))
            self.assertTrue(os.path.isfile(os.path.join(directory, "stale-1", "arms", name, "arm.json")))
        aside = json.loads(read(os.path.join(directory, "stale-1"), "progress.json"))
        self.assertEqual((aside["finished"], sorted(aside["timing"])), (["old1", "new1"], ["new1", "old1"]))
        self.assertRegex(aside["why"], r"^an A-B-B-A is one back-to-back comparison, and the last arm that ran ended 180 minutes ago, more than the 20 minutes it may wait$")
        self.assertIn("series exam-x1: an A-B-B-A is one back-to-back comparison", self.diario(batch_id))
        self.assertIn("put aside", read(os.path.join(paths.campaign_root(), "exam-brain"), "DIARIO.md"))
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "done")

    def test_the_longest_wait_of_a_cut_a_b_b_a_is_the_rule_the_series_was_frozen_with(self):
        """The limit is the series' own rule `verdict.max_arm_gap_minutes` (the verdict's cell reads the same one): a series frozen with 200 minutes is not put aside after the 180 that the
        default of 20 would put it aside for, and one frozen with 60 is put aside for them with the 60 in the reason, not a constant of the batch's."""
        three_hours = 3 * 3600.0
        ran = {"old1": (three_hours + 480, three_hours + 240), "new1": (three_hours + 200, three_hours)}
        _, directory = self.cut_series(ran, gap_minutes=200)
        self.assertIsNone(batch.stale_arms(directory, self.NOW))
        shutil.rmtree(os.path.join(paths.campaign_root(), "exam-brain", "series"))
        _, directory = self.cut_series(ran, gap_minutes=60)
        found = batch.stale_arms(directory, self.NOW)
        self.assertEqual(found[0], ["old1", "new1"])
        self.assertRegex(found[1], r"the last arm that ran ended 180 minutes ago, more than the 60 minutes it may wait$")
        self.assertFalse(hasattr(batch, "MAX_ARM_GAP_MINUTES"))  # the series' rule is the one value

    def test_a_cut_series_whose_rules_changed_after_its_first_arm_is_left_to_the_resume_that_refuses_it(self):
        three_hours = 3 * 3600.0
        batch_id, directory = self.cut_series({"old1": (three_hours + 480, three_hours + 240)})
        edited = json.loads(read(directory, "RULES.json"))
        edited["runs"] += 1
        write(directory, "RULES.json", json.dumps(edited))
        with mock.patch.object(batch, "_epoch", lambda: self.NOW):
            self.run_batch(batch_id)
        self.assertFalse(os.path.exists(os.path.join(directory, "stale-1")))  # nothing was put aside: `series.resume` is what says that the rules changed
        self.assertEqual([call[:3] for call in self.series_calls], [("resume", "exam-brain", "exam-x1")])

    def test_a_cut_a_b_b_a_that_is_gone_on_with_at_once_keeps_its_arms_and_so_does_what_cannot_be_compared(self):
        """Arms that ended a few minutes ago are the same comparison; a series that ran every arm or none, and a sweep, are not looked at."""
        for why, ran, kind in (("two arms, minutes ago", {"old1": (900, 600), "new1": (500, 300)}, "abba"),
                               ("every arm", {"old1": (4000, 3800), "new1": (3700, 3500), "new2": (3400, 3200), "old2": (3100, 2900)}, "abba"),
                               ("no arm", {}, "abba"),
                               ("a sweep, hours ago", {"old1": (30000, 29000)}, "sweep")):
            with self.subTest(why):
                batch_id, directory = self.cut_series(ran, kind)
                with mock.patch.object(batch, "_epoch", lambda: self.NOW):
                    self.run_batch(batch_id)
                self.assertEqual(sorted(json.loads(read(directory, "progress.json"))["finished"]), sorted(ran))
                self.assertFalse(os.path.exists(os.path.join(directory, "stale-1")))
                shutil.rmtree(os.path.join(paths.campaign_root(), "exam-brain", "series"))
                self.series_calls.clear()

    def test_an_arm_whose_engine_never_started_has_not_run_and_is_not_put_aside_with_the_ones_that_did(self):
        """A variant that builds and passes its checks and whose engine does not start with the real model: A1 ran, B1 and B2 did not start (`max_start_failures` stopped the series) and
        the batch was run again 43 minutes later. All three were counted as having run and put aside, B1 and B2 were run again, did not start again, and the entry was stopped
        again, with a `stale-<n>` more each time and no end. Only what ran can be stale."""
        batch_id, directory = self.cut_series({"old1": (3000, 2700), "new1": (2600, 2590), "new2": (2580, 2570)}, failed={"new1": self.NEVER_READY, "new2": self.NEVER_READY})
        found = batch.stale_arms(directory, self.NOW)
        self.assertEqual(found[0], ["old1"])  # the one arm that ran
        self.assertRegex(found[1], r"the last arm that ran ended 45 minutes ago")  # not 43: B2's end is not the end of an arm that ran
        write(os.path.join(directory, "arms", "new1"), "arm.json", json.dumps({"name": "new1", "failed": "engine died during request 3"}))  # an arm that failed for another reason did start
        self.assertEqual(batch.stale_arms(directory, self.NOW)[0], ["old1", "new1"])
        write(os.path.join(directory, "arms", "new1"), "arm.json", json.dumps({"name": "new1", "failed": self.NEVER_READY}))
        with mock.patch.object(batch, "_epoch", lambda: self.NOW):
            self.run_batch(batch_id)
        progress = json.loads(read(directory, "progress.json"))
        self.assertEqual(sorted(progress["finished"]), ["new1", "new2"])  # the two arms that did not start are not run again: only the arm that ran was put aside
        self.assertTrue(os.path.isfile(os.path.join(directory, "stale-1", "arms", "old1", "arm.json")))
        self.assertFalse(os.path.exists(os.path.join(directory, "stale-1", "arms", "new1")))
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "done")  # it finishes: what is left of the four arms ran, and the verdict says the new arms failed

    def keep_disturbed(self, directory: str, name: str, start: float, end: float) -> None:
        """The first run of the arm `name`, from `start` to `end` seconds before `NOW`, was disturbed and is kept, as a series leaves it when it is cut before the second has ended."""
        write(os.path.join(directory, "arms", name), "arm.json", json.dumps({"name": name, "failed": None}))
        record = {"ok": False, "why": ["loud"], "start": self.NOW - start, "end": self.NOW - end}
        arms.keep_disturbed(os.path.join(directory, "arms", name), record)
        progress = json.loads(read(directory, "progress.json"))
        write(directory, "progress.json", json.dumps({**progress, "repeated": {**progress.get("repeated", {}), name: {"kept": "arms/%s/disturbed" % name, "why": ["loud"], **record}}}))

    def test_the_first_run_of_a_disturbed_arm_goes_aside_with_the_arms_that_ran_beside_it(self):
        """The series was cut while its second arm was run again (`series.run_again`): that arm has no result, and the run of it that is kept belongs to the comparison that is given up. The arms that are run
        anew are another comparison, and one that is disturbed in it is run again as any."""
        three_hours = 3 * 3600.0
        batch_id, directory = self.cut_series({"old1": (three_hours + 480, three_hours + 240)})
        self.keep_disturbed(directory, "new1", three_hours + 200, three_hours)
        with mock.patch.object(batch, "_epoch", lambda: self.NOW):
            self.run_batch(batch_id)
        self.assertEqual(os.listdir(os.path.join(directory, "arms")), [])
        self.assertTrue(os.path.isfile(os.path.join(directory, "stale-1", "arms", "new1", "disturbed", "arm.json")))
        progress, aside = json.loads(read(directory, "progress.json")), json.loads(read(os.path.join(directory, "stale-1"), "progress.json"))
        self.assertEqual((progress["finished"], progress["repeated"], aside["finished"], list(aside["repeated"])), ([], {}, ["old1"], ["new1"]))
        self.assertRegex(aside["why"], "the last arm that ran ended 180 minutes ago")

    def test_the_first_run_of_a_disturbed_arm_is_no_wait_of_the_arms_beside_it(self):
        """An arm of an hour that was disturbed ended five minutes ago, and the one before it an hour and more: the card was at work on the comparison, which goes on (`seriesresult.at_work`)."""
        for ran, kept, stale in (({"old1": (5000, 4000)}, ("new1", 3990, 300), None),
                                 ({"old1": (9000, 8000), "new1": (4290, 300)}, ("new1", 7990, 4300), None),
                                 ({"old1": (5000, 4000)}, ("new1", 3990, 1900), "the last arm that ran ended 31 minutes ago"),
                                 ({"old1": (900, 600)}, ("old1", 90000, 89000), None),  # the first run of the first arm, a day before the comparison began
                                 ({"old1": (9000, 8000), "new1": (300, 60)}, ("new1", 7990, 7000), "the first run of new1 and new1 ran 111 minutes apart")):  # cut before the repeat, which was made two hours later
            with self.subTest(ran=ran, kept=kept):
                _, directory = self.cut_series(ran)
                record = {name: read(os.path.join(directory, "arms", name), "arm.json") for name in ran}
                self.keep_disturbed(directory, *kept)
                if kept[0] in ran:
                    write(os.path.join(directory, "arms", kept[0]), "arm.json", record[kept[0]])
                found = batch.stale_arms(directory, self.NOW)
                self.assertEqual(found and found[0], stale and ["old1", "new1"])
                self.assertIn(stale or "", found[1] if found else "")
                shutil.rmtree(os.path.join(paths.campaign_root(), "exam-brain", "series"))

    def test_a_last_arm_that_is_still_to_be_run_again_has_not_run(self):
        """Of the last arm there is only the run that was disturbed: the series was taken for one that had run all its arms, that arm ran alone hours later, and the word was "not evaluated (arms ran 180 minutes
        apart)". All four are put aside, wherever the process ended around the move of that run into `disturbed/`; an arm that will not be run again has run."""
        order, loud = ["old1", "new1", "new2", "old2"], {"ok": False, "why": ["loud"]}

        def seen_by_the_arm(directory):
            write(os.path.join(directory, "arms", "old2"), "arm.json", json.dumps({"name": "old2", "failed": None, "quiet_before": loud}))

        def seen_by_the_series(directory):
            write(directory, "progress.json", json.dumps({**json.loads(read(directory, "progress.json")), "disturbed": {"old2": loud}}))

        def being_moved(directory):
            seen_by_the_arm(directory)
            with mock.patch.object(os, "rename", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                arms.keep_disturbed(os.path.join(directory, "arms", "old2"), {**loud, "start": self.NOW - ended - 300, "end": self.NOW - ended})

        def moved_and_still_listed(directory):
            self.keep_disturbed(directory, "old2", ended + 300, ended)

        def moved(directory):
            moved_and_still_listed(directory)
            progress = json.loads(read(directory, "progress.json"))
            write(directory, "progress.json", json.dumps({**progress, "finished": order[:3], "timing": {name: progress["timing"][name] for name in order[:3]}}))

        def the_rule_is_off(directory):
            seen_by_the_arm(directory)
            write(directory, "RULES.json", json.dumps({**json.loads(read(directory, "RULES.json")), "repeat_disturbed": 0}))
            os.remove(os.path.join(directory, "RULES.lock"))
            rules.freeze(os.path.join(directory, "RULES.json"))

        def disturbed_twice(directory):
            moved_and_still_listed(directory)
            seen_by_the_arm(directory)

        def failed_on_a_loud_machine(directory):
            write(os.path.join(directory, "arms", "old2"), "arm.json", json.dumps({"name": "old2", "failed": "engine died during request 3", "quiet_before": loud}))

        for left, stale in ((seen_by_the_arm, True), (seen_by_the_series, True), (being_moved, True), (moved_and_still_listed, True), (moved, True),
                            (the_rule_is_off, False), (disturbed_twice, False), (failed_on_a_loud_machine, False)):
            for ended in (3 * 3600.0, 600.0):  # three hours ago, and ten minutes ago: that arm alone is run then, and the four are still one comparison
                with self.subTest(left.__name__, ended=ended):
                    shutil.rmtree(os.path.join(paths.campaign_root(), "exam-brain", "series"), ignore_errors=True)
                    _, directory = self.cut_series({name: (ended + 300 * place, ended + 300 * (place - 1)) for place, name in zip((4, 3, 2, 1), order)})
                    left(directory)
                    found = batch.stale_arms(directory, self.NOW)
                    self.assertEqual(found and found[0], order if stale and ended > 600 else None)
                    self.assertIn("the last arm that ran ended 180 minutes ago" if found else "", found[1] if found else "")

    def test_an_arm_of_an_hour_that_progress_does_not_list_was_at_work_since_its_start(self):
        """The process ended between the arm's record and its line in `progress.json`. The file says when the arm began too (`series._times`): that hour is no wait after the arm before it."""
        before = [("old1", (5300, 5000)), ("new1", (4990, 4700)), ("new2", (4690, 4400))]
        for name, ran, quiet in (("new1", before[:1], True), ("old2", before, False)):  # the second is the last of the four, and still to be run again
            with self.subTest(name):
                shutil.rmtree(os.path.join(paths.campaign_root(), "exam-brain", "series"), ignore_errors=True)
                _, directory = self.cut_series(dict(ran))
                started = datetime.fromtimestamp(self.NOW - ran[-1][1][1] + 10).astimezone().isoformat()  # ten seconds after the arm before it had ended
                write(os.path.join(directory, "arms", name), "arm.json", json.dumps({"name": name, "failed": None, "started": started, "quiet_before": {"ok": quiet, "why": [] if quiet else ["loud"]}}))
                os.utime(os.path.join(directory, "arms", name, "arm.json"), (self.NOW - 300,) * 2)
                self.assertIsNone(batch.stale_arms(directory, self.NOW))
                self.assertIn("the last arm that ran ended 21 minutes ago", batch.stale_arms(directory, self.NOW + 1000)[1])

    def test_an_arm_that_is_alone_and_still_to_be_run_again_is_left_to_the_series(self):
        """No arm ran that its second run could be too far from: the series puts the first run aside itself, and the comparison begins with the second."""
        _, directory = self.cut_series({"old1": (4000, 3700)})
        write(os.path.join(directory, "arms", "old1"), "arm.json", json.dumps({"name": "old1", "failed": None, "quiet_before": {"ok": False, "why": ["loud"]}}))
        self.assertIsNone(batch.stale_arms(directory, self.NOW))

    def test_the_arms_of_a_series_that_lacks_one_second_run_are_put_aside_and_the_batch_runs_the_four(self):
        three_hours = 3 * 3600.0
        batch_id, directory = self.cut_series({name: (three_hours + 300 * place, three_hours + 300 * (place - 1)) for place, name in zip((4, 3, 2, 1), ("old1", "new1", "new2", "old2"))})
        self.keep_disturbed(directory, "old2", three_hours + 300, three_hours)
        with mock.patch.object(batch, "_epoch", lambda: self.NOW):
            self.run_batch(batch_id)
        self.assertEqual((os.listdir(os.path.join(directory, "arms")), sorted(os.listdir(os.path.join(directory, "stale-1", "arms")))), ([], ["new1", "new2", "old1", "old2"]))
        self.assertTrue(os.path.isfile(os.path.join(directory, "stale-1", "arms", "old2", "disturbed", "arm.json")))
        progress = json.loads(read(directory, "progress.json"))
        self.assertEqual((progress["finished"], progress["timing"], progress["repeated"]), ([], {}, {}))
        self.assertIn("its arms old1 new1 new2 old2 are put aside in", self.diario(batch_id))
        self.assertEqual([call[:3] for call in self.series_calls], [("resume", "exam-brain", "exam-x1")])

    def test_a_kill_while_the_arms_are_put_aside_leaves_nothing_that_the_next_run_does_not_find(self):
        """The arms were moved first and `progress.json` was written last: a kill between the two left a series that listed four arms and had none, which was taken for one that had run them all, and every later run of
        the batch ended at an `arm.json` that was not there. The process ends here before every write and every move in turn: the next run puts the rest aside, so that no arm of the comparison that was given up is
        judged with those that run now, or says of one of them that it had its second run."""
        order, hours, loud = ["old1", "new1", "new2", "old2"], 3 * 3600.0, {"ok": False, "why": ["gone"]}
        ran = {name: (hours + 300 * place, hours + 300 * (place - 1)) for place, name in zip((4, 3, 2, 1), order)}

        def its_first_run_is_kept(directory):
            self.keep_disturbed(directory, "old2", *ran["old2"])

        def only_progress_says_that_it_was_disturbed(directory):  # the launcher dropped the reservation: nothing in the arm's own file says it
            write(directory, "progress.json", json.dumps({**json.loads(read(directory, "progress.json")), "disturbed": {"old2": loud}}))

        def it_is_still_to_run(directory):
            shutil.rmtree(os.path.join(directory, "arms", "old2"))
            progress = json.loads(read(directory, "progress.json"))
            write(directory, "progress.json", json.dumps({**progress, "finished": order[:3], "timing": {name: progress["timing"][name] for name in order[:3]}}))

        _, directory = self.cut_series(ran)
        for name, (_, end) in ran.items():
            os.utime(os.path.join(directory, "arms", name, "arm.json"), (self.NOW - end,) * 2)
        campaign, whole = Campaign.open(paths.campaign_root(), "exam-brain"), os.path.join(self.scratch, "whole")
        shutil.copytree(directory, whole)

        def put_aside(end_before: int | None = None) -> bool:
            """Whether the batch came to the end of `put_aside_stale`: the process ends before the write or the move number `end_before` of it."""
            steps = itertools.count()

            def counted(real):
                def call(*args, **kwargs):
                    if next(steps) == end_before:
                        raise KeyboardInterrupt
                    return real(*args, **kwargs)
                return call

            with mock.patch.object(batch, "_epoch", lambda: self.NOW), mock.patch.object(os, "rename", counted(os.rename)), mock.patch.object(fsio, "write_json", counted(fsio.write_json)):
                try:
                    batch._Run.put_aside_stale(mock.Mock(), campaign, {"sid": "exam-x1"}, directory)
                except KeyboardInterrupt:
                    return False
            return True

        for left in (its_first_run_is_kept, only_progress_says_that_it_was_disturbed, it_is_still_to_run):
            for step in itertools.count():
                with self.subTest(left.__name__, step=step):
                    shutil.rmtree(directory)
                    shutil.copytree(whole, directory)
                    left(directory)
                    names = sorted(os.listdir(os.path.join(directory, "arms")))
                    ended = put_aside(step)
                    self.assertTrue(ended or put_aside())
                    self.assertEqual(os.listdir(os.path.join(directory, "arms")), [])
                    progress = json.loads(read(directory, "progress.json"))
                    self.assertEqual([progress["finished"], progress["timing"], progress.get("repeated", {})], [[], {}, {}])
                    self.assertIn(progress["disturbed"], [{}] if ended else [{}, {"old2": loud}])  # the mark goes last, and the arm's next run writes it anew or takes it away
                    self.assertEqual(sorted(name for aside in os.listdir(directory) if aside.startswith("stale-") for name in os.listdir(os.path.join(directory, aside, "arms"))), names)
                if ended or step > 20:
                    break
            self.assertGreater(step, 4)

    def test_a_disturbed_arm_whose_second_run_did_not_start_is_not_put_aside(self):
        """Its engine ran nothing the second time, and an arm that did not start is not run again (the test above that has two): its first run stays with it."""
        batch_id, directory = self.cut_series({"old1": (3000, 2700), "new1": (2600, 2590)}, failed={"new1": self.NEVER_READY})
        record = read(os.path.join(directory, "arms", "new1"), "arm.json")
        self.keep_disturbed(directory, "new1", 2690, 2610)
        write(os.path.join(directory, "arms", "new1"), "arm.json", record)
        self.assertEqual(batch.stale_arms(directory, self.NOW)[0], ["old1"])

    def test_a_series_that_is_stopped_twice_because_its_engines_do_not_start_is_skipped_with_both_reasons(self):
        """The first stop leaves the entry `created`, for the state of the machine may be to blame; the second, after the batch was run again, says that the variant does not start with
        this model or the card is broken, and no run of the batch changes it."""
        job, other = self.make()["id"], self.make()["id"]
        stop = series._StartFailures(2, "exam-brain", "exam-x1")
        with self.assertRaises(series.SeriesError) as caught:
            for name in ("new1", "new2"):
                stop.after(name, {"failed": self.NEVER_READY})
        self.assertIn(batch.START_FAILURE, str(caught.exception))  # the words that the batch recognises are the series' own
        batch_id = self.new_batch([job, other], [self.speed_entry(job), self.speed_entry(other, sid="exam-x2")])

        def stopped(campaign, sid, config, root="/", note=print, held=False):
            raise series.SeriesError(str(caught.exception))

        with mock.patch.object(series, "run", stopped), mock.patch.object(series, "resume", stopped):
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
            self.assertEqual([entry["state"] for entry in self.data(batch_id)["speed"]], ["created", "created"])  # once: the entry waits for the next run
            self.assertEqual(len(self.data(batch_id)["speed"][0]["start_stops"]), 1)
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)  # twice: skipped, and the batch goes on to the entry after it, which is stopped once
        first = self.data(batch_id)["speed"][0]
        self.assertEqual(first["state"], "skipped")
        self.assertTrue(first["why"].startswith("the series was stopped 2 times because its arms' engines did not start (%s 2 arms in a row did not get their engine started" % series.CARD_MAYBE_STUCK), first["why"])
        self.assertEqual(first["why"].count("2 arms in a row did not get their engine started"), 2)  # both reasons
        self.assertIn("every run of the batch would only repeat it", first["why"])
        self.assertEqual(self.data(batch_id)["speed"][1]["state"], "created")  # the entry after it was tried, and stopped once
        self.assertEqual(self.data(batch_id)["state"], "stopped")

    def test_two_arms_of_a_cut_series_that_ran_hours_apart_are_two_sessions_even_when_the_last_one_is_recent(self):
        found = batch.stale_arms
        three_hours = 3 * 3600.0
        batch_id, directory = self.cut_series({"old1": (three_hours + 480, three_hours + 240), "new1": (300, 60)})
        why = found(directory, self.NOW)[1]
        self.assertRegex(why, r"old1 and new1 ran 179 minutes apart")
        self.assertEqual(found(directory, self.NOW)[0], ["old1", "new1"])

    def test_a_series_that_an_earlier_run_made_is_not_made_again(self):
        """The earlier run was stopped between `series.create` and the save of the entry: the entry says `waiting` and the series exists."""
        job = self.make()
        code.set_state(job, "passed")
        entry = self.speed_entry(job["id"])
        batch_id = self.new_batch([job["id"]], [entry])
        batch.make_speed_series(entry)
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual([call[:3] for call in self.series_calls], [("run", "exam-brain", "exam-x1")])

    def test_the_series_of_a_job_that_does_not_pass_is_skipped(self):
        refused = self.make(checks_=[{"name": "always", "argv": ["true"], "took_effect": True}])["id"]
        batch_id = self.new_batch([refused], [self.speed_entry(refused)])
        self.assertEqual(self.run_batch(batch_id), 0)
        entry = self.data(batch_id)["speed"][0]
        self.assertEqual((entry["state"], entry["why"]), ("skipped", "the code job c1 is refused"))
        self.assertEqual((self.series_calls, self.engine.asked("/api/gpu/reserve")), ([], []))

    def test_a_series_that_stops_for_what_no_later_turn_changes_is_skipped_with_its_reason_and_the_batch_goes_on(self):
        job = self.make()["id"]
        other = self.make()["id"]

        def refuse(campaign, sid, config, root="/", note=print, held=False):
            raise rules.RulesError("RULES.json was edited after the first arm")

        with mock.patch.object(series, "run", refuse):
            batch_id = self.new_batch([job, other], [self.speed_entry(job), self.speed_entry(other, sid="exam-x2")])
            self.assertEqual(self.run_batch(batch_id), 0)
        entries = self.data(batch_id)["speed"]
        self.assertEqual([entry["state"] for entry in entries], ["skipped", "skipped"])
        self.assertEqual(entries[0]["why"], "the series stopped: RULES.json was edited after the first arm")

    def test_a_series_that_stops_for_the_state_of_the_machine_is_not_skipped_and_goes_on_when_the_batch_runs_again(self):
        """A card that another engine held for five minutes, a series that a stray process runs, a gate that cannot read the disk: the job passed, and its series was
        skipped for good with the batch `done`, which is the night's measurement lost for a few minutes of a busy machine (and `adopt` finds nothing to cite)."""
        job = self.make()["id"]
        other = self.make()["id"]
        failing = [series.SeriesError("card not free after 300 s: 21.40 GB of VRAM in use"), arms.ArmError("an arm that cannot be set up"), gate.GateError("cannot read the card"),
                   arms.EngineBroken("Il motore di brain non parte dopo l'aggiornamento: manca la libreria libamdhip64.so.7.")]
        batch_id = self.new_batch([job, other], [self.speed_entry(job), self.speed_entry(other, sid="exam-x2")])
        for error in failing:
            with self.subTest(error=type(error).__name__):
                def refuse(campaign, sid, config, root="/", note=print, held=False, error=error):
                    raise error

                with mock.patch.object(series, "run", refuse), mock.patch.object(series, "resume", refuse):
                    self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
                self.assertEqual([entry["state"] for entry in self.data(batch_id)["speed"]], ["created", "created"])  # neither is skipped, the second was not even tried
                self.assertEqual(self.data(batch_id)["state"], "stopped")
                self.assertIn("stopped for the state of the machine (%s)" % error, self.data(batch_id)["why"])
        self.assertEqual(self.run_batch(batch_id), 0)  # the machine is itself again: both series run
        self.assertEqual([entry["state"] for entry in self.data(batch_id)["speed"]], ["done", "done"])
        self.assertEqual([call[:3] for call in self.series_calls], [("run", "exam-brain", "exam-x1"), ("run", "exam-brain", "exam-x2")])

    def test_a_series_that_was_given_up_with_drop_series_is_skipped_for_good_and_does_not_stop_the_batch(self):
        """`series._refuse_dropped` raised a `SeriesError`, which `run_series` takes for the state of the machine: the batch stopped at that entry on every run, for good, until someone edited
        the batch (second review, measure I4). A series that `drop-series` gave up is no state of the machine: its entry is skipped with the reason that was written down."""
        first_job, second_job = self.make(), self.make()
        for each in (first_job, second_job):
            code.set_state(each, "passed")
        job, other = first_job["id"], second_job["id"]
        entries = [self.speed_entry(job), self.speed_entry(other, sid="exam-x2")]
        batch_id = self.new_batch([job, other], entries)
        batch.make_speed_series(entries[0])  # the series exists, as it does when a campaign's `next` asks to finish it
        Campaign.open(paths.campaign_root(), "exam-brain").drop_series("exam-x1", "the series of exam-x9 replaces it")
        fake = series.run

        def run(campaign, sid, config, root="/", note=print, held=False):
            series._refuse_dropped(os.path.join(campaign.dir, "series", sid), sid)  # what the real `series.run` and `series.resume` do first
            return fake(campaign, sid, config, root=root, note=note, held=held)

        with mock.patch.object(series, "run", run), mock.patch.object(series, "resume", run):
            self.assertEqual(self.run_batch(batch_id), 0)  # not batch.STOPPED_CODE
            first, second = self.data(batch_id)["speed"]
            self.assertEqual((first["state"], first["why"]), ("skipped", "series exam-x1 was dropped: the series of exam-x9 replaces it"))
            self.assertEqual(second["state"], "done")  # the entry after it ran in the same run
            self.assertEqual(self.data(batch_id)["state"], "done")
        self.assertEqual([call[:3] for call in self.series_calls], [("run", "exam-brain", "exam-x2")])
        self.assertIn("speed series exam-x1 of job %s skipped: series exam-x1 was dropped" % job, self.diario(batch_id))

    def test_a_series_that_the_campaign_refuses_when_it_is_made_is_skipped(self):
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]], [self.speed_entry(job["id"])])
        with mock.patch.object(batch, "make_speed_series", side_effect=series.SeriesError("series 'exam-x1' exists")):
            self.assertEqual(self.run_batch(batch_id), 0)
        entry = self.data(batch_id)["speed"][0]
        self.assertEqual((entry["state"], entry["why"]), ("skipped", "the series was refused: series 'exam-x1' exists"))
        self.assertEqual(self.series_calls, [])


    # ---- a reservation that the launcher dropped during the turn

    LOST = launcher.LauncherError(409, "reservation_lost", "the launcher holds no GPU reservation for this command any more (test)")

    def test_the_series_is_handed_the_reservation_of_the_turn(self):
        seen = []

        def run(campaign, sid, config, root="/", note=print, held=False):
            seen.append(held)
            return {}

        job = self.make()["id"]
        with mock.patch.object(series, "run", run):
            self.assertEqual(self.run_batch(self.new_batch([job], [self.speed_entry(job)])), 0)
        self.assertEqual([(type(held), str(held)) for held in seen], [(launcher.Hold, "r1")])  # its loss is the series' to see

    def test_a_reservation_that_the_launcher_dropped_stops_the_batch_with_the_reason_and_the_series_goes_on_in_the_next_run(self):
        """The series raises what `launcher.check_held` raises (the arm that ran after the loss is DISTURBED, the next is not started): the turn ends, the batch is `stopped`
        and says why, the entry is `created` still (not skipped), and `batch resume` takes a new reservation and resumes the series."""
        job = self.make()["id"]
        batch_id = self.new_batch([job], [self.speed_entry(job)])
        stops = [self.LOST]

        def run(campaign, sid, config, root="/", note=print, held=False):
            self.series_calls.append(("run", sid))
            if stops:
                raise stops.pop()
            return {}

        with mock.patch.object(series, "run", run), mock.patch.object(series, "resume", run):
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
            data = self.data(batch_id)
            self.assertEqual((data["state"], data["speed"][0]["state"]), ("stopped", "created"))
            self.assertIn("the launcher dropped the GPU reservation of the turn while it ran", data["why"])
            self.assertIn("batch resume %s" % batch_id, data["why"])
            self.assertTrue(all(turn["end"] for turn in data["turns"]))
            self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "done")
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), ["/api/gpu/reserve"] * 2)  # a new reservation for the next run
        self.assertTrue(self.lock_is_free())

    def test_a_turn_that_the_machine_went_off_with_is_not_started_again_by_the_batch_and_goes_on_with_the_flag(self):
        """`batch run` again after a power-off in a turn of the batch: the batch is `stopped` with the sentence (what happened, the figures, the flag), no attempt is made, no series is run and the engine of the
        launcher is not stopped (the launcher is not asked for the reservation); `--after-power-off` lets one start go, and the series goes on from its files."""
        job = self.make()["id"]
        batch_id = self.new_batch([job], [self.speed_entry(job)])
        power = powerlog.power_dir()
        os.makedirs(power)
        record = {"id": "deadbeef-1", "at": "2026-12-20T01:05:35+01:00", "at_from": "load log", "found": "2026-12-20T01:07:40+01:00", "boot_id": "deadbeef-0000-4000-8000-000000000000",
                  "verdict": "power-off", "campaign": None, "job": "j3", "job_file": None, "command": "overgear batch run b1", "step": "batch %s" % batch_id, "ended": "the system journal of that boot has no shutdown",
                  "load_log": ["2026-12-20T01:05:35+01:00 gpu_w 170 junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96"], "machine_state": None}
        with open(os.path.join(power, powerlog.OFF_FILE), "w", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        with mock.patch.object(powerlog, "ACTIVE", True), mock.patch.object(powerlog, "PERIOD_S", 60.0), mock.patch.object(series, "run", return_value={}) as run, \
                mock.patch.object(series, "resume", return_value={}):
            self.addCleanup(powerlog._EXAMINED.clear)
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
            data = self.data(batch_id)
            self.assertEqual((data["state"], data["speed"][0]["state"], run.call_count, code.load(job)["attempts"]), ("stopped", "waiting", 0, []))
            for words in ("the machine went off at 2026-12-20T01:05:35", "batch %s" % batch_id, "card 170 W", "--after-power-off"):
                self.assertIn(words, data["why"])
            self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])
            self.assertTrue(all(turn["end"] for turn in data["turns"]))
            with mock.patch.dict(os.environ, {powerlog.ENV_FLAG: "1"}):
                self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "done")

    def test_a_batch_that_lacks_a_limit_says_how_it_goes_on(self):
        """A clock limit is missing on the machine (`powerlog.LimitsError`): the batch is stopped with the user's sentence, and the command that goes on is without the flag, which would not pass it. The same for a
        build of the base variant, outside the GPU turn."""
        lacking = "Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo (adesso: nessun limite). Poi riavvia di nuovo."

        def refused(step, **more):
            raise powerlog.LimitsError(lacking)

        in_the_turn = self.new_batch([job := self.make()["id"]], [self.speed_entry(job)])
        at_the_build = self.new_batch([self.make()["id"]])
        for batch_id in (in_the_turn, at_the_build):
            with self.subTest(batch_id), mock.patch.object(powerlog, "guard", refused):
                self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
                data = self.data(batch_id)
                self.assertEqual((data["state"], data["why"]), ("stopped", lacking + " The batch goes on, from its files, with `scripts/overgear batch resume %s`" % batch_id))
                self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])

    def test_a_reservation_lost_between_the_steps_of_the_turn_stops_it_before_the_next_step(self):
        """The series of the turn ended, and the reservation went before the numerics: no numerics runs beside a model that the launcher loaded."""
        job = self.make()
        code.set_state(job, "passed")
        entry = self.speed_entry(job["id"], numerics="always")
        batch_id = self.new_batch([job["id"]], [entry])
        ran = []

        def run(campaign, sid, config, root="/", note=print, held=False):
            ran.append("series")
            held.why = "the launcher holds no GPU reservation (test)"
            held.lost.set()
            return {}

        with mock.patch.object(series, "run", run), mock.patch.object(numerics, "run", side_effect=AssertionError("the numerics ran after the loss")):
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(ran, ["series"])
        self.assertIn("the launcher dropped the GPU reservation of the turn", self.data(batch_id)["why"])
        self.assertEqual(self.data(batch_id)["speed"][0]["numerics"], "always")  # not failed: the next run makes it

    def test_a_numerics_that_the_loss_stopped_is_not_recorded_as_failed(self):
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]], [self.speed_entry(job["id"], numerics="always")])
        with mock.patch.object(series, "run", return_value={}), mock.patch.object(numerics, "write_plan", return_value={"warnings": {}}), \
                mock.patch.object(numerics, "run", side_effect=self.LOST), mock.patch.object(batch._Run, "series_verdict", return_value=None):
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        entry = self.data(batch_id)["speed"][0]
        self.assertEqual(entry["numerics"], "always")  # a numerics that failed would say `failed` and not be made again
        self.assertIn("dropped the GPU reservation", self.data(batch_id)["why"])

    def test_a_numerics_that_failed_beside_a_model_the_launcher_loaded_is_made_again(self):
        """The reservation went while a step ran, a request loaded the model, and the step found no memory: the numerics did not fail, and an entry that says `failed` is never measured again."""
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]], [self.speed_entry(job["id"], numerics="always")])

        def no_memory(*args, **kwargs):
            self.engine.dropped = True
            raise numerics.NumericsError("ref_tool exited 4: the model did not load")

        with mock.patch.object(series, "run", return_value={}), mock.patch.object(numerics, "write_plan", return_value={"warnings": {}}), mock.patch.object(numerics, "run", side_effect=no_memory):
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(self.data(batch_id)["speed"][0]["numerics"], "always")
        self.assertIn("the launcher dropped the GPU reservation of the turn while it ran", self.data(batch_id)["why"])

    def test_another_refusal_of_the_launcher_is_still_a_numerics_that_failed(self):
        job = self.make()
        code.set_state(job, "passed")
        batch_id = self.new_batch([job["id"]], [self.speed_entry(job["id"], numerics="always")])
        busy = launcher.LauncherError(503, "gpu_reserved", "the GPU is reserved")
        with mock.patch.object(series, "run", return_value={}), mock.patch.object(numerics, "write_plan", return_value={"warnings": {}}), \
                mock.patch.object(numerics, "run", side_effect=busy), mock.patch.object(batch._Run, "series_verdict", return_value=None):
            self.assertEqual(self.run_batch(batch_id), 0)
        entry = self.data(batch_id)["speed"][0]
        self.assertEqual((entry["numerics"]["state"], entry["numerics"]["why"]), ("failed", "the run stopped: launcher answered 503 gpu_reserved: the GPU is reserved"))


class NumericsBase(BatchBase):
    """The series and the numerics are fakes with the real signatures (`autospec`): the series writes the verdict words in `self.words` as its RESULT.json; `write_plan` writes
    PLAN.json in the named directory; `run` answers what `self.gate` says."""

    def setUp(self):
        super().setUp()
        self.campaign()
        self.words = {"u2": "faster"}
        self.gate = {"pass": True, "reasons": []}
        self.calls: list = []
        self.plan_error = None
        self.run_error = None
        self.write_result = True

        def fake_series(name):
            def run(campaign, sid, config, root="/", note=print, held=False):
                self.calls.append((name, sid, held))
                self.after_series(campaign, sid)
                if self.write_result:
                    directory = os.path.join(campaign.dir, "series", sid)
                    os.makedirs(directory, exist_ok=True)
                    with open(os.path.join(directory, "RESULT.json"), "w", encoding="utf-8") as stream:
                        json.dump({"sid": sid, "compare": [{workload: {"word": word} for workload, word in self.words.items()}]}, stream)
                return {}
            return run

        def write_plan(campaign, config, base, specs, rule_overrides=None, root="/", name="numerics"):
            self.calls.append(("plan", campaign.state["slug"], name, base, list(specs), rule_overrides, self.engine.holder, self.lock_is_free()))
            if self.plan_error:
                raise self.plan_error
            os.makedirs(os.path.join(campaign.dir, name))
            with open(os.path.join(campaign.dir, name, "PLAN.json"), "w", encoding="utf-8") as stream:
                stream.write("{}\n")
            return {"base": base.name, "arms": [spec.name for spec in specs], "warnings": {}}

        def run_numerics(campaign, config, root="/", note=print, name="numerics", held=False):
            self.calls.append(("numerics", campaign.state["slug"], name, held, self.engine.holder, self.lock_is_free()))
            if self.run_error:
                raise self.run_error
            return {"arms": {name.removeprefix("numerics-"): dict(self.gate)}}  # the arm is named after the job

        self.after_series = lambda campaign, sid: None
        for name, fake in (("run", fake_series("run")), ("resume", fake_series("resume"))):
            patcher = mock.patch.object(series, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name, fake in (("write_plan", write_plan), ("run", run_numerics)):  # autospec: a call that does not fit the real signature fails here
            patcher = mock.patch.object(numerics, name, autospec=True, side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def passed_job(self):
        job = self.make()
        code.set_state(job, "passed")
        return job["id"]

    def numerics_calls(self) -> list:
        return [call for call in self.calls if call[0] in ("plan", "numerics")]

    def entry(self, batch_id="b1", index=0) -> dict:
        return self.data(batch_id)["speed"][index]

    def directory(self, name="numerics-c1", campaign="exam-brain") -> str:
        return os.path.join(paths.campaign_root(), campaign, name)


class NumericsStepTest(NumericsBase):
    """A speed entry with `numerics: true`: after its series, in the same GPU turn, the numerics of the job's variant against the entry's old variant."""

    def test_batch_runs_numerics_after_a_faster_series(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        plan, run = self.numerics_calls()
        # planned in the entry's campaign as numerics-<code id>, base = the old variant's arm and arm = the job's variant, with the default rules
        self.assertEqual(plan[1:3], ("exam-brain", "numerics-c1"))
        base, (arm,) = plan[3], plan[4]
        self.assertEqual((base.name, base.variant, arm.name, arm.variant), ("base", "answer-x1", "c1", "c1"))
        self.assertEqual((base.model_id, base.engine, arm.model_id, arm.engine), (BRAIN, "strata-q4", BRAIN, "strata-q4"))
        self.assertEqual(plan[5], None)
        # run inside the turn's reservation and lock, which the numerics did not take (the same GPU turn as the series)
        self.assertEqual(run, ("numerics", "exam-brain", "numerics-c1", "r1", "r1", False))
        self.assertEqual(plan[6:], ("r1", False))
        self.assertEqual([call[0] for call in self.calls], ["run", "plan", "numerics"])
        self.assertEqual(self.entry()["numerics"], {"state": "passed", "why": None, "dir": self.directory()})
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), ["/api/gpu/reserve"])  # one hold: the series' and the numerics'
        self.assertIn("numerics of job c1 (series exam-x1 of exam-brain): passed", self.diario(batch_id))

    def test_not_settled_is_no_pass_and_no_failure_of_the_job(self):
        """Deep texts that settle nothing carry nothing, and nobody is asked to correct a build that nobody found wrong."""
        why = "not settled: on deep texts the reading, over both windows: the text's own tokens: +0.0040 [-0.0110 +0.0190] nat a token, limit 0.015"
        self.gate = {"pass": False, "reasons": [why]}
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry()["numerics"], {"state": "failed", "why": why, "dir": self.directory()})
        self.assertEqual((code.load(job)["state"], self.data(batch_id)["state"]), ("passed", "done"))
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu"])  # no turn of a session followed
        self.assertEqual(code.load(job)["attempts"], [])

    def test_the_series_and_the_numerics_of_a_turn_are_hours_of_their_campaign(self):
        """The hold is the batch's, which is no campaign's: each is counted under the step that a hold of its own would have, and with no job, because `j1` of the batch is not the campaign's."""
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        found = Campaign.open(paths.campaign_root(), "exam-brain").state["hours"]
        self.assertEqual([(entry["step"], entry["phase"], entry["part"], entry["job"], entry["cut"]) for entry in found],
                         [("series exam-x1 of exam-brain", "confirm", "exam-x1", None, False), ("numerics of exam-brain", "numerics", "-", None, False)])

    def test_batch_skips_the_numerics_of_an_entry_that_says_they_measure_nothing_and_gives_its_reason(self):
        """`ref_tool` scores the target model and nothing else, so the numerics of a variant that changes only the drafter (c13 of the night of 2026-12-17: the MTP head, 3.4 minutes of
        the GPU) are bitwise the base's and prove nothing. The entry makers (`scout make`, `families`) know the files, and say so in `no_numerics`: the batch skips the numerics with
        that reason, a faster series and `always` included, before the series is read and before any plan is made."""
        reason = "the commit changes only common/speculative.cpp, which only the drafter reads: ref_tool scores the target model, so its numerics would measure nothing"
        for asked in (True, batch.NUMERICS_ALWAYS):
            with self.subTest(asked=asked):
                job = self.passed_job()
                batch_id = self.new_batch([job], [self.speed_entry(job, sid="exam-%s" % job, numerics=asked, no_numerics=reason)])
                self.assertEqual(self.run_batch(batch_id), 0)
                self.assertEqual(self.entry(batch_id)["numerics"], {"state": "skipped", "why": reason, "dir": self.directory("numerics-" + job)})
                self.assertFalse(os.path.exists(self.directory("numerics-" + job)))
        self.assertEqual(self.numerics_calls(), [])
        self.assertEqual(batch.speed_entry("c1", "x", "s", None, "m", "llama-vulkan", {}, ["u2"], numerics=True, no_numerics=reason)["no_numerics"], reason)
        self.assertNotIn("no_numerics", batch.speed_entry("c1", "x", "s", None, "m", "llama-vulkan", {}, ["u2"], numerics=True))
        job = self.passed_job()
        for bad in ("", 3, ["why"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(batch.BatchError, "no_numerics must be a sentence"):
                self.new_batch([job], [self.speed_entry(job, sid="exam-bad", numerics=True, no_numerics=bad)])

    def nemochonk(self, prove, words=None) -> tuple:
        """The batch of a passed job of strata-nemochonk whose series says `words`, run once with `prove` in the place of `ncnumerics.prove`: (what `run` returned, the entry, the calls of `prove`)."""
        self.words = words or {"u2": "faster"}
        job = self.passed_job()
        entry = self.speed_entry(job, sid="exam-" + job, numerics=True)
        entry["spec"]["engine"] = "strata-nemochonk"
        batch_id = self.new_batch([job], [entry])
        with mock.patch.object(ncnumerics, "prove", autospec=True, side_effect=prove) as asked:
            code_ = self.run_batch(batch_id)
        self.assertEqual(self.numerics_calls(), [])  # the numerics of the other engines are not planned
        return code_, self.entry(batch_id), asked.call_args_list

    def test_the_numerics_of_a_nemochonk_variant_are_made_in_the_turn(self):
        def passes(campaign, config, arm_file, name, root="/", note=print, held=False):
            self.assertEqual((self.engine.holder, self.lock_is_free()), ("r1", False))
            return {"passed": True, "why": []}

        code_, entry, (call,) = self.nemochonk(passes)
        self.assertEqual(code_, 0)
        campaign, _, arm_file, name = call.args[:4]
        self.assertEqual((campaign.state["slug"], name, call.kwargs["held"], os.path.dirname(arm_file)), ("exam-brain", "c1", "r1", os.path.join(self.lab, "batches", "b1")))
        arm = series.spec_file(arm_file, numerics.PLACEHOLDER_WORKLOADS)
        self.assertEqual((arm.name, arm.variant, arm.engine), ("c1", "c1", "strata-nemochonk"))
        self.assertEqual(entry["numerics"], {"state": "passed", "why": None, "dir": ncnumerics.directory_of(campaign.dir, "c1")})
        hours_ = Campaign.open(paths.campaign_root(), "exam-brain").state["hours"]
        self.assertEqual([each["step"] for each in hours_], ["series exam-c1 of exam-brain", "numerics of exam-brain"])
        _, entry, _ = self.nemochonk(lambda *args, **kwargs: {"passed": False, "why": ["too far", "and flips"]})
        self.assertEqual((entry["numerics"]["state"], entry["numerics"]["why"]), ("failed", "too far; and flips"))
        _, entry, calls = self.nemochonk(passes, {"u2": "slower"})  # a series that is not faster says so first, as for every engine
        self.assertEqual((entry["numerics"]["state"], entry["numerics"]["why"], calls), ("skipped", "the series says slower on u2", []))

    def test_a_nemochonk_check_that_is_refused_or_stops_is_told_apart(self):
        def refused(*args, **kwargs):
            raise ncnumerics.NcNumericsError("the arm cannot be started: no memory")

        def stops(campaign, config, arm_file, name, *args, **kwargs):
            os.makedirs(ncnumerics.directory_of(campaign.dir, name))
            write(ncnumerics.directory_of(campaign.dir, name), ncnumerics.PLAN_FILE, "{}")
            raise ncnumerics.EngineFailed("exit 1")

        def busy(*args, **kwargs):
            raise series.SeriesError("card not free")

        _, entry, _ = self.nemochonk(refused)
        self.assertEqual((entry["numerics"]["state"], entry["numerics"]["why"]), ("skipped", "the plan was refused: the arm cannot be started: no memory"))
        _, entry, _ = self.nemochonk(stops)
        self.assertEqual((entry["numerics"]["state"], entry["numerics"]["why"]), ("failed", "the run stopped: exit 1"))
        code_, entry, _ = self.nemochonk(busy)
        self.assertEqual((code_, entry["numerics"]), (batch.STOPPED_CODE, True))  # the state of the machine: still due
        self.assertFalse(batch.out_of_minutes(self.data("b3")))

    def test_batch_skips_numerics_after_a_slower_series(self):
        job = self.passed_job()
        self.words = {"u2": "faster", "u5": "slower"}  # one workload faster does not make a series that is faster in another
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.numerics_calls(), [])
        self.assertEqual(self.entry()["numerics"], {"state": "skipped", "why": "the series says slower on u5", "dir": self.directory()})
        self.assertFalse(os.path.exists(self.directory()))
        self.assertEqual((self.entry()["state"], self.data(batch_id)["state"]), ("done", "done"))

    def test_batch_skips_numerics_when_no_workload_is_faster(self):
        for index, (words, why) in enumerate((({"u2": "no difference measured", "u5": "no difference measured"},
                                               "the series says faster on no workload (u2: no difference measured, u5: no difference measured)"),
                                              ({"u2": "not evaluated (arm new1 failed)"}, "the series says faster on no workload (u2: not evaluated)"))):
            with self.subTest(words=words):
                self.words = words
                job = self.passed_job()
                batch_id = self.new_batch([job], [self.speed_entry(job, sid="exam-x%d" % index, numerics=True)])
                self.assertEqual(self.run_batch(batch_id), 0)
                self.assertEqual(self.entry(batch_id)["numerics"], {"state": "skipped", "why": why, "dir": self.directory("numerics-" + job)})
        self.assertEqual(self.numerics_calls(), [])

    def test_batch_skips_numerics_when_the_only_workload_that_is_faster_is_not_a_primary_one(self):
        """The decision rule keeps a change for `u2` or `u5` (PROCEDURE.md, the decision rule of a campaign): a job whose series said +3.3 % on `w4` and nothing on the two
        primary workloads got its numerics, 3 to 13 minutes of the GPU for a change that is not kept. The numerics of a series that is faster on `u5` or `u2` are made whatever
        the other workloads say, as long as none is slower."""
        self.words = {"u2": "no difference measured", "u5": "no difference measured", "w4": "faster"}
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.numerics_calls(), [])
        self.assertEqual(self.entry()["numerics"], {"state": "skipped", "dir": self.directory(),
                                                    "why": "the series says faster on w4 alone, which is no primary workload (u2 and u5 are) and no prompt reading (a `.read` cell): "
                                                           "u2: no difference measured, u5: no difference measured, w4: faster"})
        for index, words in enumerate(({"u2": "faster", "w4": "no difference measured"}, {"u2": "no difference measured", "u5": "faster", "w4": "faster"},
                                       {"u2": "no difference measured", "u5": "no difference measured", "w4": "no difference measured", "w4.read": "faster"})):  # a faster read is a reason too
            with self.subTest(words=words):
                self.words = words
                other = self.passed_job()
                second = self.new_batch([other], [self.speed_entry(other, sid="exam-y%d" % index, numerics=True)])
                self.assertEqual(self.run_batch(second), 0)
                self.assertEqual(self.entry(second)["numerics"]["state"], "passed")

    def test_numerics_always_runs_when_no_difference(self):
        """An entry that asks for the numerics `"always"` (a pin bump's: the pin moves the whole engine) has them whatever its series says: faster, no difference, slower, not
        evaluated, and a series that left no result. The entry that asks for `true` is skipped in each of these (the tests above)."""
        for index, words in enumerate(({"u2": "no difference measured", "u5": "no difference measured"}, {"u2": "faster", "u5": "slower"}, {"u2": "slower"},
                                       {"u2": "not evaluated (arm new1 failed)"}, {"u2": "faster"})):
            with self.subTest(words=words):
                self.words = words
                job = self.passed_job()
                batch_id = self.new_batch([job], [self.speed_entry(job, sid="exam-x%d" % index, numerics="always")])
                self.assertEqual(self.run_batch(batch_id), 0)
                self.assertEqual(self.entry(batch_id)["numerics"], {"state": "passed", "why": None, "dir": self.directory("numerics-" + job)})
                self.assertEqual([call[0] for call in self.calls[-3:]], ["run", "plan", "numerics"])
                self.assertEqual(self.entry(batch_id)["state"], "done")
        self.write_result = False
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, sid="exam-x9", numerics="always")])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry(batch_id)["numerics"]["state"], "passed")

    def test_numerics_always_is_judged_by_its_gate_and_still_skipped_when_there_is_no_series(self):
        self.gate = {"pass": False, "reasons": ["mean KL20 1.43 times the base's (limit 1.1)"]}
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics="always")])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry(batch_id)["numerics"]["state"], "failed")
        self.assertIn("mean KL20 1.43", self.entry(batch_id)["numerics"]["why"])
        refused = self.make(checks_=[{"name": "always", "argv": ["true"], "took_effect": True}])["id"]
        second = self.new_batch([refused], [self.speed_entry(refused, sid="exam-x2", numerics="always")])
        self.assertEqual(self.run_batch(second), 0)
        self.assertEqual(self.entry(second)["numerics"], {"state": "skipped", "dir": self.directory("numerics-" + refused),
                                                           "why": "no speed series was run: the code job %s is refused" % refused})

    def test_an_exact_job_passes_its_numerics_only_when_its_arm_is_bitwise_the_base(self):
        """A family whose change must not move a number (`hip-fewer-launches`, `exact`) is held to it: the gate against a baseline of exactly 0 passes an arm that stays within
        its absolute limits (a mean KL20 of 0.008, 24 argmaxes in 1,512 changed), which is not what the family promises."""
        arm = {"mean": 0.0, "max": 0.0}
        exact = {"pass": True, "reasons": [], "exact": True, "bitwise": "exact", "arm": arm}
        moved = {"pass": True, "reasons": [], "exact": False, "bitwise": "not exact (max KL20 0.0231)", "arm": {"mean": 0.008, "max": 0.0231}}
        unknown = {"pass": True, "reasons": [], "exact": None, "bitwise": "n/a", "arm": {"mean": 0.0, "max": 0.0}}
        slots = {"pass": True, "reasons": [], "exact": True, "bitwise": "not comparable: the expert cache held 5 experts, the base's 6", "arm": arm}
        failed = {"pass": False, "reasons": ["the mean KL20 is 0.5"], "exact": False, "bitwise": "not exact (max KL20 2)", "arm": {"mean": 0.5, "max": 2.0}}
        unlogged = {"pass": True, "reasons": [], "exact": True, "bitwise": "exact (the experts in the cache were not found in the log)", "arm": arm}
        for label, gate, exact_job, state, why in (("a cache whose size the log does not say", unlogged, True, "failed", "the arm is exact (the experts in the cache were not found in the log)"), ("bitwise", exact, True, "passed", None), ("within the limits", moved, True, "failed", "not exact: the job promises that no number moves"),
                                                    ("a floor that was not 0", unknown, True, "failed", "the arm is n/a"),
                                                    ("another number of experts", slots, True, "failed", "the arm is not comparable"),
                                                    ("the gate fails it", failed, True, "failed", "FAIL: the mean KL20 is 0.5"),
                                                    ("a job that promises nothing", moved, False, "passed", None)):
            with self.subTest(label):
                self.gate = gate
                job = self.make(exact=exact_job)
                code.set_state(job, "passed")
                batch_id = self.new_batch([job["id"]], [self.speed_entry(job["id"], sid="exam-%s" % job["id"], numerics=True)])
                self.assertEqual(self.run_batch(batch_id), 0)
                record = self.data(batch_id)["speed"][0]["numerics"]
                self.assertEqual(record["state"], state)
                if why:
                    self.assertIn(why, record["why"])
                else:
                    self.assertIsNone(record["why"])

    def test_numerics_always_is_still_due_when_the_budget_cut_it_and_is_shown_as_not_run_yet(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics="always")], budget=10)
        self.after_series = lambda campaign, sid: self.tick(11 * 60.0)
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual((self.entry()["state"], self.entry()["numerics"]), ("done", "always"))
        self.assertIn("numerics not run yet", "\n".join(batch.describe(batch.Batch.open(batch_id))))
        self.after_series = lambda campaign, sid: None
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry()["numerics"]["state"], "passed")

    def test_batch_skips_numerics_when_the_series_left_no_result(self):
        self.write_result = False
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        entry = self.entry()
        self.assertEqual((entry["numerics"]["state"], entry["state"]), ("skipped", "done"))
        self.assertRegex(entry["numerics"]["why"], r"^the series has no readable RESULT\.json")
        self.assertEqual(self.numerics_calls(), [])

    def test_an_entry_without_numerics_has_none_and_keeps_its_false(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.numerics_calls(), self.entry()["numerics"]), ([], False))

    def test_an_entry_of_an_older_batch_without_the_key_has_none(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job)])
        data = self.data(batch_id)
        del data["speed"][0]["numerics"]
        batch.Batch.open(batch_id).write(data)
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.numerics_calls(), [])

    def test_a_series_that_was_never_run_leaves_numerics_skipped_with_the_reason(self):
        refused = self.make(checks_=[{"name": "always", "argv": ["true"], "took_effect": True}])["id"]
        batch_id = self.new_batch([refused], [self.speed_entry(refused, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["numerics"]), ("skipped", {"state": "skipped", "dir": self.directory(), "why": "no speed series was run: the code job c1 is refused"}))
        self.assertEqual(self.numerics_calls(), [])

    def test_a_series_that_stops_leaves_numerics_skipped_and_the_batch_goes_on(self):
        job, other = self.make()["id"], self.make()["id"]

        def refuse(campaign, sid, config, root="/", note=print, held=False):
            raise rules.RulesError("RULES.json was edited after the first arm")

        with mock.patch.object(series, "run", refuse):
            batch_id = self.new_batch([job, other], [self.speed_entry(job, numerics=True), self.speed_entry(other, sid="exam-x2", numerics=True)])
            self.assertEqual(self.run_batch(batch_id), 0)
        for index, code_id in enumerate((job, other)):
            self.assertEqual(self.entry(index=index)["numerics"]["state"], "skipped")
            self.assertEqual(self.entry(index=index)["numerics"]["why"], "no speed series was run: the series stopped: RULES.json was edited after the first arm")
            self.assertEqual(self.entry(index=index)["numerics"]["dir"], self.directory("numerics-" + code_id))

    def test_a_plan_that_is_refused_is_recorded_and_the_batch_goes_on(self):
        first, second = self.passed_job(), self.passed_job()
        self.plan_error = phases.PhaseError("numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW")
        batch_id = self.new_batch([first, second], [self.speed_entry(first, numerics=True), self.speed_entry(second, sid="exam-x2", numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        for index, code_id in enumerate((first, second)):
            self.assertEqual(self.entry(index=index)["numerics"], {"state": "skipped", "dir": self.directory("numerics-" + code_id),
                                                                    "why": "the plan was refused: numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW"})
        self.assertEqual([call[0] for call in self.calls], ["run", "plan", "run", "plan"])  # both series and both plans were made
        self.assertEqual(self.data(batch_id)["state"], "done")

    def test_a_run_that_fails_is_recorded_failed_with_its_reason_and_the_batch_goes_on(self):
        first, second = self.passed_job(), self.passed_job()
        self.run_error = numerics.NumericsError("ref_tool exited with code 6 (a decode failed): /x/arm-c1.tsv.log")
        batch_id = self.new_batch([first, second], [self.speed_entry(first, numerics=True), self.speed_entry(second, sid="exam-x2", numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry(index=0)["numerics"], {"state": "failed", "dir": self.directory("numerics-" + first),
                                                           "why": "the run stopped: ref_tool exited with code 6 (a decode failed): /x/arm-c1.tsv.log"})
        self.assertEqual(self.entry(index=1)["numerics"]["state"], "failed")
        self.assertEqual((self.entry(index=0)["state"], self.data(batch_id)["state"]), ("done", "done"))
        self.assertTrue(self.lock_is_free())

    def test_a_plan_that_meets_a_broken_engine_is_not_recorded_skipped_and_is_made_by_the_next_run(self):
        """An update of the system between the series and its numerics: `skipped` is for good, and the variant that was faster would never be cleared."""
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.plan_error = arms.EngineBroken("Il motore della variante c1 non parte dopo l'aggiornamento: manca la libreria libamdhip64.so.7.")
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual((self.entry()["state"], self.entry()["numerics"]), ("done", True))  # still due
        self.assertIn("stopped for the state of the machine (Il motore della variante c1 non parte dopo l'aggiornamento: manca la libreria libamdhip64.so.7.)", self.data(batch_id)["why"])
        self.plan_error = None
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry()["numerics"]["state"], "passed")
        self.assertEqual([call[0] for call in self.calls], ["run", "plan", "plan", "numerics"])  # the series is not run again

    def test_a_numerics_that_stops_for_the_state_of_the_machine_is_not_recorded_failed_and_goes_on_in_the_next_run(self):
        """`wait_for_card` raises a `SeriesError` when another engine holds the card for five minutes, and a step of the numerics an `EngineBroken` when an update of the system broke the engine: the variant did not
        fail, and a `failed` numerics is a verdict."""
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        for error in (series.SeriesError("card not free after 300 s: 21.40 GB of VRAM in use"),
                      arms.EngineBroken("Il motore della variante c1 non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1.")):
            self.run_error = error
            self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
            self.assertEqual((self.entry()["state"], self.entry()["numerics"]), ("done", True))  # the series is run, the numerics are still due
            self.assertIn("the numerics numerics-c1 of exam-brain stopped for the state of the machine (%s)" % error, self.data(batch_id)["why"])
        self.run_error = None
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry()["numerics"]["state"], "passed")

    def test_a_gate_that_is_not_passed_is_failed_with_its_reasons(self):
        job = self.passed_job()
        self.gate = {"pass": False, "reasons": ["mean KL20 1.43 times the base's (limit 1.1)", "top-1 down 0.9 points (limit 0.5)"]}
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry()["numerics"], {"state": "failed", "dir": self.directory(),
                                                    "why": "FAIL: mean KL20 1.43 times the base's (limit 1.1); top-1 down 0.9 points (limit 0.5)"})

    def test_a_numerics_that_was_stopped_goes_on_from_its_plan_in_the_next_run(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.run_error = SystemExit(jobs.TERM_CODE)  # what SIGTERM, a pause or the end of the window is in the runner's thread
        with self.assertRaises(SystemExit):
            self.run_batch(batch_id)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["numerics"]), ("done", True))  # the series is run, the numerics is still to do
        self.assertTrue(os.path.isfile(os.path.join(self.directory(), "PLAN.json")))
        self.assertEqual(self.data(batch_id)["state"], "stopped")
        self.run_error = None
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual([call[0] for call in self.calls], ["run", "plan", "numerics", "numerics"])  # not planned again, not run as a series again
        self.assertEqual(self.entry()["numerics"]["state"], "passed")

    def test_a_budget_that_the_series_used_leaves_the_numerics_to_the_next_run(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)], budget=10)
        self.after_series = lambda campaign, sid: self.tick(11 * 60.0)  # the series takes the whole budget: no unit of work starts after it
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual((self.entry()["state"], self.entry()["numerics"]), ("done", True))
        self.assertEqual(self.numerics_calls(), [])
        self.after_series = lambda campaign, sid: None
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.entry()["numerics"]["state"], "passed")
        self.assertEqual([call[0] for call in self.calls], ["run", "plan", "numerics"])

    def test_a_brain_that_is_loaded_before_the_numerics_stops_the_batch_before_it_runs(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.after_series = lambda campaign, sid: setattr(self.engine, "state", {"state": "ready", "model_id": BRAIN})
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(self.numerics_calls(), [])
        self.assertEqual(self.entry()["numerics"], True)
        self.assertIn(batch.BRAIN_LOADED, self.data(batch_id)["why"])

    def test_show_names_the_numerics_of_a_series(self):
        job = self.passed_job()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertIn("series exam-x1 of exam-brain, for job c1: waiting\n", "\n".join(batch.describe(batch.Batch.open(batch_id))) + "\n")
        self.run_batch(batch_id)
        self.assertIn("series exam-x1 of exam-brain, for job c1: done; numerics passed", batch.describe(batch.Batch.open(batch_id)))
        self.gate = {"pass": False, "reasons": ["mean KL20 1.43 times the base's (limit 1.1)"]}
        other = self.passed_job()
        second = self.new_batch([other], [self.speed_entry(other, sid="exam-x2", numerics=True)])
        self.run_batch(second)
        self.assertIn("series exam-x2 of exam-brain, for job c2: done; numerics failed: FAIL: mean KL20 1.43 times the base's (limit 1.1)",
                      batch.describe(batch.Batch.open(second)))


# batch b3 of 2026-12-08, eight commits on one start (Qwen4-35B-A3B): the medians of the arms, tok/s, and the words of the series.
B3 = {
    "c59af87": {"old1": (93.94, 114.15, 96.27), "new1": (100.74, 122.78, 98.51), "new2": (99.52, 122.31, 97.43), "old2": (99.54, 122.12, 96.70)},
    "d293b7d": {"old1": (99.59, 121.80, 96.47), "new1": (99.58, 122.92, 96.89), "new2": (100.35, 122.42, 97.79), "old2": (99.53, 122.89, 99.03)},
    "c3e91d6": {"old1": (99.20, 122.18, 96.54), "new1": (99.89, 121.87, 97.88), "new2": (99.91, 123.22, 98.11), "old2": (99.50, 123.23, 96.87)},
    "a105b19": {"old1": (98.81, 121.74, 98.13), "new1": (101.49, 121.18, 94.26), "new2": (101.18, 120.73, 93.92), "old2": (99.36, 122.43, 96.86)},
    "0a06981": {"old1": (99.71, 121.85, 96.22), "new1": (102.86, 122.26, 95.69), "new2": (103.14, 121.33, 95.56), "old2": (99.34, 121.89, 97.06)},
    "0379ee2": {"old1": (98.72, 122.09, 96.59), "new1": (99.63, 122.54, 101.15), "new2": (99.11, 123.73, 98.16), "old2": (99.40, 121.91, 96.34)},
    "8f50b1d": {"old1": (99.72, 122.89, 98.73), "new1": (101.73, 122.81, 97.74), "new2": (98.96, 122.25, 98.44), "old2": (100.59, 122.42, 97.47)},
    "db7654f": {"old1": (99.94, 122.68, 96.20), "new1": (100.22, 123.68, 100.00), "new2": (100.19, 123.42, 98.69), "old2": (99.73, 121.70, 97.88)},
}
B3_FASTER = ("0a06981", "0379ee2")  # `u2` of the first, `w4` of the second


class SharedPairTest(BatchBase):
    """One base pair for a batch: after the first series whose two base arms agree, each other job on the same start is one arm beside them, and has a series of its own only when that arm was better on a workload. The
    series and the arm of an exploration are stand-ins that write the arms of `self.speeds` where the real ones do; `explore` judges them itself."""

    WORKLOADS = ["u2", "u5", "w4"]

    def setUp(self):
        super().setUp()
        self.campaign()
        self.speeds: dict = {}  # job id -> the arms of its series, and the arm of its exploration (`new1`)
        self.ran: list = []
        self.fields: dict = {}  # of the arm of an exploration
        self.disturbed: tuple = ()
        self.machine = {"governor": "performance", **{name: 1 for name in gate.CLOCK_LIMITS}}

        def fake_series(campaign, sid, config, root="/", note=print, held=False):
            self.ran.append(sid)
            directory = os.path.join(campaign.dir, "series", sid)
            rules.freeze(os.path.join(directory, "RULES.json"))
            arms_ = self.speeds[self.job_of(sid)]
            for name in ("old1", "new1", "new2", "old2"):
                self.write_arm(os.path.join(directory, "arms", name), name, arms_[name])
            fsio.write_json(os.path.join(directory, "RESULT.json"), {
                "sid": sid, "arms": {name: {"failed": None, "disturbed": name in self.disturbed, "off_card": None} for name in arms_},
                "compare": [{workload: {"word": "no difference measured"} for workload in self.WORKLOADS}]})
            return {}

        def fake_arm(spec, out_dir, rules_given, config, root="/", note=print, invariants=None, stop=None, **kwargs):
            self.ran.append(spec.name)
            return self.write_arm(os.path.join(out_dir, spec.name), spec.name, self.speeds[self.job_of(spec.name)]["new1"], variant=spec.variant, binary_sha256="b2", **self.fields)

        for module, name, fake in ((series, "run", fake_series), (arms, "run_arm", fake_arm), (series, "wait_for_card", lambda *args: None), (series, "_wait_for_machine", lambda *args: None),
                                   (explore, "vram_of_others", lambda *args: 1_000_000), (gate, "machine_state", lambda root="/": dict(self.machine))):
            patcher = mock.patch.object(module, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def job_of(self, name: str) -> str:
        return name.rsplit("-", 1)[1]

    def write_arm(self, directory: str, name: str, medians: tuple, **fields) -> dict:
        arm = made_up(name, {workload: around(median) for workload, median in zip(self.WORKLOADS, medians)}, model_id=BRAIN, engine="strata-q4", options={},
                      **{"variant": "answer-x1", "machine_state": dict(self.machine), "engine_context": {"served": 8192}, **fields})
        os.makedirs(directory, exist_ok=True)
        fsio.write_json(os.path.join(directory, "arm.json"), arm)
        return arm

    def of(self, *figures, **fields) -> str:
        """A batch of one passed job for each of `figures` (the arms of its series), all on the same start."""
        jobs_ = []
        for arms_ in figures:
            job = self.make()
            code.set_state(job, "passed")
            self.speeds[job["id"]] = arms_
            jobs_.append(job["id"])
        return self.new_batch(jobs_, [self.speed_entry(job, "scout-" + job, **{"exam": None, "spec": self.spec(), **fields}) for job in jobs_])

    def spec(self, **fields) -> dict:
        return {"model_id": BRAIN, "engine": "strata-q4", "options": {}, "config_patch": None, "workloads": list(self.WORKLOADS), **fields}

    def entry_states(self) -> list:
        return [entry["state"] for entry in self.data()["speed"]]

    SAME = {name: (100.0, 120.0, 95.0) for name in ("old1", "new1", "new2", "old2")}

    def test_the_eight_jobs_of_b3_keep_both_commits_that_were_faster(self):
        batch_id = self.of(*B3.values())
        self.assertEqual(self.run_batch(batch_id), 0)
        names = {code_id: sha for code_id, sha in zip(self.data()["codes"], B3)}
        done = [names[entry["code"]] for entry in self.data()["speed"] if entry["state"] == "done"]
        for sha in B3_FASTER:
            self.assertIn(sha, done)
        # the base arms of the first two series are apart, so the third series makes the pair: 3 series of 4 arms, 5 arms beside the pair, and the series of what was better
        self.assertEqual(done[:3], ["c59af87", "d293b7d", "c3e91d6"])
        self.assertEqual(len([name for name in self.ran if name.startswith("screen-")]), 5)
        self.assertEqual(sorted(set(self.entry_states())), ["done", "screened"])
        self.assertIn("are the same arm and are apart", self.diario())

    def test_a_cold_first_base_arm_is_replaced(self):
        self.of(B3["c59af87"], self.SAME, self.SAME)
        self.run_batch("b1")
        self.assertEqual(self.ran, ["scout-c1", "scout-c2", "screen-scout-c3"])  # the pair of c1 is apart: c2 makes another
        self.assertEqual(self.entry_states(), ["done", "done", "screened"])
        self.assertIn("scout-c2/old1", self.data()["speed"][2]["why"])

    def test_a_job_that_is_not_better_ends_without_a_series_and_says_so(self):
        self.of(self.SAME, {**self.SAME, "new1": (99.0, 121.0, 95.0)}, numerics=True)
        self.assertEqual(self.run_batch("b1"), 0)
        entry = self.data()["speed"][1]
        self.assertEqual(entry["state"], "screened")
        self.assertEqual(entry["why"], "one arm of it beside the base arms of scout-c1/old1 was not faster on any workload (u2 -1.0 %, u5 +0.8 %, w4 +0.0 %): no series was run")
        self.assertEqual((entry["numerics"]["state"], entry["numerics"]["why"]), ("skipped", entry["why"]))
        self.assertEqual((self.data()["state"], self.states("c2")), ("done", ["passed"]))
        dropped = os.path.join(paths.campaign_root(), "exam-brain", "series", "scout-c2", "DROPPED.json")
        self.assertEqual(jobs._read(dropped)["reason"], entry["why"])
        self.assertIn("series scout-c2 of exam-brain, for job c2: screened: one arm of it", "\n".join(batch.describe(batch.Batch.open("b1"))))

    def test_an_arm_that_was_better_gets_its_series(self):
        self.of(self.SAME, {**self.SAME, "new1": (104.0, 120.0, 95.0)})
        self.run_batch("b1")
        self.assertEqual((self.ran, self.entry_states()), (["scout-c1", "screen-scout-c2", "scout-c2"], ["done", "done"]))

    def test_better_on_one_workload_and_worse_on_another_gets_its_series(self):
        self.of(self.SAME, {**self.SAME, "new1": (104.0, 120.0, 90.0)})
        self.run_batch("b1")
        self.assertEqual(self.entry_states(), ["done", "done"])

    def test_an_arm_without_a_word_that_counts_gets_its_series(self):
        for fields in ({"failed": "engine exited with code 1 before it was ready"}, {"engine_context": {"served": 4096}}, {"quiet_before": {"ok": False}}):
            with self.subTest(fields=fields):
                self.fields = fields
                self.ran.clear()
                batch_id = self.of(self.SAME, self.SAME)
                first, second = self.data(batch_id)["codes"]
                self.speeds[second] = self.SAME
                self.run_batch(batch_id)
                self.assertEqual(self.ran[-1], "scout-" + second)
                self.assertEqual([entry["state"] for entry in self.data(batch_id)["speed"]], ["done", "done"])

    def test_a_base_arm_that_was_disturbed_is_no_base(self):
        self.disturbed = ("old2",)
        self.of(self.SAME, self.SAME)
        self.run_batch("b1")
        self.assertEqual(self.ran, ["scout-c1", "scout-c2"])

    def test_a_machine_that_moved_is_no_base(self):
        self.of(self.SAME, self.SAME)
        real = series.run

        def moved(*args, **kwargs):
            found = real(*args, **kwargs)
            self.machine = {**self.machine, "governor": "powersave"}
            return found

        with mock.patch.object(series, "run", moved):
            self.run_batch("b1")
        self.assertEqual(self.ran, ["scout-c1", "scout-c2"])
        self.assertIn("governor is performance in old1 and powersave now", self.diario())

    def test_another_start_has_no_pair(self):
        batch_id = self.of(self.SAME, self.SAME)
        found = batch.Batch.open(batch_id)
        data = found.read()
        data["speed"][1]["spec"]["options"] = {"spec": 3}
        found.write(data)
        self.run_batch(batch_id)
        self.assertEqual(self.ran, ["scout-c1", "scout-c2"])

    def test_an_exam_and_the_final_job_of_a_bump_have_their_series(self):
        for number, fields in enumerate(({"exam": "x1"}, {"numerics": batch.NUMERICS_ALWAYS}), 1):
            with self.subTest(fields=fields), mock.patch.object(batch._Run, "run_numerics", lambda run, entry: run.record_numerics(entry, "passed", None)):
                self.ran.clear()
                batch_id = self.of(self.SAME, self.SAME, **fields)
                self.run_batch(batch_id)
                self.assertEqual(self.ran, ["scout-" + job for job in self.data(batch_id)["codes"]])

    def test_a_series_that_was_started_goes_on_and_is_not_explored(self):
        self.of(self.SAME, self.SAME)
        real = batch._Run.create_series

        def started(run, entry):
            real(run, entry)
            if entry["code"] == "c2":
                write(os.path.join(paths.campaign_root(), "exam-brain", "series", "scout-c2"), "progress.json", '{"finished": ["old1"], "timing": {}, "disturbed": {}, "repeated": {}, "running": null}\n')

        with mock.patch.object(batch._Run, "create_series", started), mock.patch.object(series, "resume", series.run), mock.patch.object(batch._Run, "put_aside_stale", lambda *args: None):
            self.run_batch("b1")
        self.assertEqual(self.ran, ["scout-c1", "scout-c2"])

    def test_a_lost_reservation_ends_the_turn_and_the_next_run_explores_again(self):
        self.of(self.SAME, self.SAME)
        real, lost = arms.run_arm, []

        def losing(*args, **kwargs):
            if not lost:
                lost.append(True)
                self.engine.dropped = True
            return real(*args, **kwargs)

        with mock.patch.object(arms, "run_arm", losing):
            self.run_batch("b1")
            self.assertEqual(self.data()["speed"][1]["state"], "created")
            self.run_batch("b1")
        self.assertEqual(self.entry_states(), ["done", "screened"])


class NeverRunsTest(NumericsBase):
    """A scouted job whose commit changed only shaders that the model never runs on this card (`reach.never_runs`). c34 (cooperative matrix 2, which the card does not have) and c35 (IQ3 weights, on a BF16 model) took
    12 minutes of the card each in b11, half of them for the series, and c45 was given a series too, in b14."""

    COMMIT = "a" * 40
    SHADER = ("diff --git a/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp b/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp\nnew file mode 100644\n--- /dev/null\n"
              "+++ b/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp\n@@ -0,0 +1 @@\n+void main() {}\n")
    # The shader applies and the test does not: a session ports the commit, as for the eight jobs of b14.
    CONFLICT = SHADER + "diff --git a/tests/gemm.cpp b/tests/gemm.cpp\n--- a/tests/gemm.cpp\n+++ b/tests/gemm.cpp\n@@ -1 +1 @@\n-old\n+new\n"
    CARD = ("ggml_vulkan: 0 = AMD Radeon RX 7900 XTX (RADV NAVI31) (radv) | uma: 0 | rebar: 1 | fp16: dot2 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: KHR_coopmat\n"
            "error: no device named 'none'\n")

    def setUp(self):
        super().setUp()
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "reach.json"), encoding="utf-8") as stream:
            self.recorded = json.load(stream)
        self.changed = self.only("c34")  # what `reach.compare` finds in the build of the job, or an error that it raises
        self.weights = {None: self.recorded["weights"]["bf16"]}  # the types of the start of each model (None: of any other), or an error
        self.says = self.CARD  # what the engine prints of the card
        self.compared: list = []
        self.asked: list = []  # of each question to the card: the variant, the command, and whether the GPU lock and the reservation were held
        real = batch.checks.run

        def run(check, variant, config, out_dir, **kwargs):
            if check["argv"][1:] != ["test", "-b", "none"]:
                return real(check, variant, config, out_dir, **kwargs)
            self.asked.append((variant["id"], check["argv"][0], not self.lock_is_free(), self.engine.holder))
            os.makedirs(out_dir, exist_ok=True)
            write(out_dir, check["name"] + ".log", self.says)
            return {"name": check["name"], "passed": True, "exit": 1, "seconds": 0.2, "log": os.path.join(out_dir, check["name"] + ".log"), "why": None}

        def answer(value):
            if isinstance(value, Exception):
                raise value
            return value

        free = batch.gate.gpu_lock

        def lock(*args, **kwargs):  # who asks for the lock that this process holds waits for itself, for ever
            self.assertTrue(self.lock_is_free(), "the runner waits for the GPU lock that it holds")
            return free(*args, **kwargs)

        for module, name, fake in ((batch.gate, "gpu_lock", lock), (batch.checks, "run", run), (batch.reach, "compare", lambda build, base: (self.compared.append((build, base)), answer(self.changed))[1]),
                                   (batch.arms, "weight_types", lambda spec, config, root: answer(self.weights.get(spec.options.get("model"), self.weights[None])))):
            patcher = mock.patch.object(module, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def only(self, job: str) -> reach.Changed:
        """A build that differs from its base in the shaders of the recorded job `job` and in nothing else."""
        return reach.Changed([], ["mul_mm.comp.cpp: another shader"], self.recorded["jobs"][job]["shaders"], 530)

    def port(self, commits=(COMMIT,), checks_=(), **fields) -> str:
        """A commit that applies clean, as `scout make` makes a job of it."""
        differs = self.check("differs", argv=["test", "-e", "{tree}/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp"])
        return self.make("port", checks_=[differs, *checks_], commits=list(commits), **{"change": self.SHADER, **fields})["id"]

    def run_one(self, job: str, *entries) -> str:
        batch_id = self.new_batch([job], entries or [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        return batch_id

    def series_run(self) -> list:
        return [call[1] for call in self.calls if call[0] == "run"]

    def test_a_commit_for_a_card_that_this_one_is_not_has_no_series_and_the_batch_keeps_the_reason(self):
        job = self.port()
        batch_id = self.run_one(job)
        why = ("the model runs nothing of what the commit changed: of the 80 shaders that differ in its build, 80 need cooperative matrix 2, which the card does not have (its matrix cores are KHR_coopmat)")
        found = code.load(job)
        self.assertEqual((found["state"], found["why"]), ("refused", why))
        entry = self.entry(batch_id)
        self.assertEqual((entry["state"], entry["why"], entry["never_runs"]), ("skipped", why, True))
        self.assertEqual(entry["numerics"]["state"], "skipped")
        self.assertEqual((self.calls, self.data(batch_id)["turns"], self.engine.asked("/api/gpu/reserve")), ([], [], []))  # no series, no turn of the card
        self.assertIn("job %s refused: %s" % (job, why), self.diario(batch_id))
        base = found["base_variant"]
        self.assertEqual(self.compared, [(os.path.join(variants.variant_dir(job), "build"), os.path.join(variants.variant_dir(base), "build"))])
        self.assertEqual(self.asked, [(base, "{bin}/test-backend-ops", True, None)])  # the unchanged engine, under the lock

    def test_a_commit_for_other_weights_has_no_series_and_the_card_is_not_asked(self):
        self.changed = self.only("c35")
        batch_id = self.run_one(self.port())
        self.assertIn("76 are for weights in iq3_s, iq3_xxs, which no file of the start has", self.entry(batch_id)["why"])
        self.assertEqual((self.series_run(), self.asked), ([], []))

    def test_a_commit_that_the_model_may_run_is_measured(self):
        for why, changed, weights, says in (
                ("other code too", self.only("c34")._replace(other=["ggml-vulkan.cpp.o: other code"]), None, None), ("no shader at all", reach.Changed(["ggml-cpu.c.o: other code"], [], [], 530), None, None),
                ("a model with such weights", self.only("c35"), {"iq3_s", "f32"}, None), ("a card that has it", None, None, self.CARD.replace("KHR_coopmat", "NV_coopmat2"))):
            with self.subTest(why):
                self.changed, self.weights[None], self.says = changed or self.only("c34"), weights or self.recorded["weights"]["bf16"], says or self.CARD
                self.calls.clear()
                job = self.port()
                batch_id = self.run_one(job, self.speed_entry(job, sid="scout-" + job))
                self.assertEqual((self.series_run(), code.load(job)["state"], self.entry(batch_id)["state"]), (["scout-" + job], "passed", "done"))
                self.assertNotIn("never_runs", self.entry(batch_id))
                self.assertNotIn("is not known", self.diario(batch_id))

    def test_what_cannot_be_learned_is_measured_and_the_journal_says_it(self):
        """A commit that would have helped and is left out costs more than one that is measured for nothing."""
        for why, field, value, says in (("the builds", "changed", reach.ReachError("no object file in /x"), "no object file in /x"), ("the start", "weights", {None: arms.ArmError("no usable registered model")}, "no usable"),
                                        ("a file of the start", "weights", {None: FileNotFoundError(2, "No such file", "/m/drafter.gguf")}, "/m/drafter.gguf"),
                                        ("the card", "says", "error: no device named 'none'\n", "the engine does not say what matrix cores the card has")):
            with self.subTest(why):
                before = self.changed, self.weights, self.says
                setattr(self, field, value)
                self.calls.clear()
                job = self.port()
                batch_id = self.run_one(job, self.speed_entry(job, sid="scout-" + job))
                self.assertEqual((self.series_run(), self.entry(batch_id)["state"]), (["scout-" + job], "done"))
                self.assertRegex(self.diario(batch_id), "job %s: whether the model runs what the commit changed is not known, so it is measured: .*%s" % (job, says))
                self.changed, self.weights, self.says = before
        self.weights[None] = None  # a type of weights that nobody knows is a doubt too, and `reach.never_runs` has it
        self.changed = self.only("c35")
        job = self.port()
        self.run_one(job, self.speed_entry(job, sid="scout-" + job))
        self.assertIn("scout-" + job, self.series_run())

    def test_a_job_that_is_no_scouted_commit_is_not_asked(self):
        """The change of a pin bump, of a family or of the loop is measured whatever it touches: whoever made it knows for which model."""
        job = self.port(commits=())
        self.run_one(job)
        self.assertEqual((self.compared, self.series_run()), ([], ["exam-x1"]))

    def test_a_job_that_passed_in_a_turn_of_the_card_is_asked_there(self):
        """A check of the job needs the card and does not wait for the series: the job passes inside the hold, which has the GPU lock already."""
        job = self.port(checks_=[self.gpu_check("ops", took_effect=False, argv=["true"])])
        self.assertEqual(self.entry(self.run_one(job))["state"], "skipped")
        self.assertEqual([each[2:] for each in self.asked], [(True, "r1")])
        self.assertEqual(self.series_run(), [])

    def test_a_commit_that_names_a_file_of_the_engine_is_measured_whatever_its_build_shows(self):
        """A constant in a string is not seen in the objects, and a session can leave out the file that takes the new shader for this card: it is the commit that is judged."""
        for change in (self.SHADER + test_code.PortTest.CLEAN, self.CONFLICT + test_code.PortTest.CONFLICT):
            self.calls.clear()
            job = self.port(change=change)
            batch_id = self.run_one(job, self.speed_entry(job, sid="scout-" + job))
            self.assertEqual((self.series_run(), self.entry(batch_id)["state"], self.compared), (["scout-" + job], "done", []))

    def test_a_job_that_passed_in_a_brain_turn_is_asked_under_the_lock_of_the_turn(self):
        """A conflict that a session ports passes inside the brain turn, which holds the GPU lock and no reservation. The question to the card took the lock once more, and the runner waited for itself for ever
        (all the jobs of b14 are conflicts, and c45 changes only shaders for cooperative matrix 2)."""
        job = self.port(change=self.CONFLICT)
        self.assertFalse(code.load(job)["driverless"])
        batch_id = self.run_one(job)
        self.assertEqual((self.made, [turn["kind"] for turn in self.data(batch_id)["turns"]]), ([(job, "local", "edit")], ["brain"]))
        self.assertEqual([each[2:] for each in self.asked], [(True, None)])
        self.assertEqual((code.load(job)["state"], self.entry(batch_id)["state"], self.series_run()), ("refused", "skipped", []))

    def two_starts(self, job: str, *order) -> str:
        """The batch of the job on two models, the ones that `order` names (None: the one that has no IQ3 weights)."""
        entries = []
        for number, model in enumerate(order, 1):
            entry = self.speed_entry(job, sid="exam-x%d" % number)
            entries.append({**entry, "spec": {**entry["spec"], "options": {"model": model} if model else {}}})
        with mock.patch.object(batch, "_check_speed", lambda entry, codes, taken: {**entry, "state": "waiting", "why": None}), mock.patch.object(batch, "make_speed_series", lambda entry: None):
            return self.run_one(job, *entries)

    def test_the_start_that_runs_it_is_measured_and_the_one_that_does_not_is_skipped_in_any_order(self):
        self.changed = self.only("c35")
        self.weights["iq3"] = {"iq3_xxs"}
        for order in (("iq3", None), (None, "iq3")):
            with self.subTest(order):
                self.calls.clear()
                job = self.port()
                batch_id = self.two_starts(job, *order)
                measured, left = order.index("iq3"), order.index(None)
                self.assertEqual((self.series_run(), code.load(job)["state"]), (["exam-x%d" % (measured + 1)], "passed"))
                self.assertEqual((self.entry(batch_id, measured)["state"], self.entry(batch_id, left)["state"]), ("done", "skipped"))
                self.assertIn("76 are for weights in iq3_s, iq3_xxs", self.entry(batch_id, left)["why"])

    def test_a_job_that_no_start_runs_is_refused_with_the_last_of_them(self):
        self.changed = self.only("c35")
        job = self.port()
        batch_id = self.two_starts(job, None, None)
        self.assertEqual((self.series_run(), code.load(job)["state"]), ([], "refused"))
        for index in (0, 1):
            self.assertEqual((self.entry(batch_id, index)["state"], self.entry(batch_id, index)["never_runs"]), ("skipped", True))
            self.assertIn("76 are for weights in iq3_s, iq3_xxs", self.entry(batch_id, index)["why"])

    def test_a_job_that_was_measured_in_another_batch_stays_passed(self):
        """Its series for the model that runs it said what it said: `bump new --carry` refuses a job that is refused."""
        self.changed = self.only("c35")
        self.weights["iq3"] = {"iq3_xxs"}
        job = self.port()
        self.two_starts(job, "iq3")
        second = self.run_one(job, self.speed_entry(job, sid="exam-y1"))
        self.assertEqual((code.load(job)["state"], self.entry(second)["state"], self.series_run()), ("passed", "skipped", ["exam-x1"]))


class ReachesNothingTest(BatchBase):
    """A scouted commit that this build does not compile fails `reaches-build`, and that is its verdict. c44, a CUDA commit that also adds six lines to ggml-common.h, was a conflict: the check passed on a page that the build
    had downloaded. Now that it fails, two more sessions of the brain, nine minutes, would be told to make a check pass that no port of that commit can pass."""

    CUDA = "ggml/src/ggml-cuda/quantize.cu"
    TABLE = {"skip_paths": ["**/*.md", "tests/**"], "not_built": {None: ["ggml/src/ggml-cuda/**"]}}  # the jobs of the tests have no flavour

    @staticmethod
    def added(path: str, line: str) -> str:
        return "diff --git a/%s b/%s\nnew file mode 100644\n--- /dev/null\n+++ b/%s\n@@ -0,0 +1 @@\n+%s\n" % (path, path, path, line)

    @staticmethod
    def rejected(path: str) -> str:
        """A hunk whose lines are not there."""
        return "diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -1 +1 @@\n-old\n+new\n" % (path, path, path, path)

    def port(self, *parts, commits=("a" * 40,), exits: int = 3) -> str:
        """The job of a commit of `parts`, whose build is the base's: the check exits 3 on both, or `exits` on the variant."""
        reaches = {"name": "reaches-build", "argv": ["sh", "-c", 'test "$2" = "$3" && exit 3; exit %d' % exits, "overgear.reach", "{build}", "{bin}", "{base_bin}"], "took_effect": True, "base_exit": 3}
        return self.make("port", checks_=[reaches], change="".join(parts), commits=list(commits))["id"]

    def run_one(self, job: str, mode="edit") -> dict:
        with mock.patch("overgear.scout.table", side_effect=lambda family: self.TABLE):
            self.assertEqual(self.run_batch(self.new_batch([job]), mode), 0)
        return code.load(job)

    def test_a_port_that_has_all_that_the_build_compiles_ends_with_its_first_attempt(self):
        job = self.port(self.added("ggml/src/ggml-common.h", "#define QR_TQ1_0 2"), self.rejected(self.CUDA), self.rejected("tests/gemm.cpp"))
        found = self.run_one(job)
        self.assertEqual((found["state"], len(self.made), found["drivers"]), ("failed", 1, []))
        self.assertEqual(found["why"], "checks failed: reaches-build: the tree has all of the commit that this build compiles, and the compiled code is the base's, so no port of the commit can pass")
        self.assertIsNone(nightwork.another_brain(found, ["another-brain"]))  # nor can another brain's
        self.assertIn("job %s: attempt 1 failed: checks failed: reaches-build: the tree has all" % job, self.diario())

    def test_a_clean_commit_ends_with_its_build_and_loads_no_brain(self):
        found = self.run_one(self.port(self.added(self.CUDA, "int fast;"), self.added("ggml/src/ggml-common.h", "#define QR_TQ1_0 2")))
        self.assertEqual((found["state"], self.made, self.loads()), ("failed", [], []))

    def test_a_port_that_may_have_left_something_out_goes_on(self):
        """In doubt the session is asked again: a hunk of a file that the build compiles is not in the tree as the commit has it, so the check may be right about the port and not about the commit."""
        found = self.run_one(self.port(self.added("ggml/src/ggml-common.h", "#define QR_TQ1_0 2"), self.rejected("ggml/src/ggml-vulkan/ggml-vulkan.cpp")), lambda code_id, driver: "edit" if len(self.made) < 2 else "nothing")
        self.assertGreater(len(self.made), 1)
        self.assertNotIn("no port of the commit can pass", found["why"])

    def test_what_is_no_verdict_on_the_commit_goes_to_a_driver(self):
        parts = self.added("ggml/src/ggml-common.h", "#define QR_TQ1_0 2"), self.added(self.CUDA, "int fast;")
        for why, fields in (("a job that is no scouted commit", {"commits": ()}), ("builds that cannot be compared", {"exits": 2})):
            with self.subTest(why):
                self.made.clear()
                self.run_one(self.port(*parts, **fields))
                self.assertGreater(len(self.made), 0)


class LateCheckTest(NumericsBase):
    """A check that a job may owe until its series has run (`late`). The operator test took 4.2 to 4.4 minutes of the card for each job of b3, b11 and b13 before any series, 91 minutes in all, and
    every one of the 16 jobs passed it, while most of them were not faster. It runs after the series that says faster, and before the numerics and before anything is done with the job."""

    NO = "no difference measured"
    # b3's jobs in their order (c9 to c16) with the words that their series gave on u2, u5 and w4
    B3 = (("scout-c59af87", NO, NO, NO), ("scout-d293b7d", NO, NO, NO), ("scout-c3e91d6", NO, NO, NO), ("scout-a105b19", NO, NO, "slower"),
          ("scout-0a06981", "faster", NO, NO), ("scout-0379ee2", NO, NO, "faster"), ("scout-8f50b1d", NO, NO, NO), ("scout-db7654f", NO, NO, NO))
    OPS = {"name": "backend-ops", "argv": ["true"], "gpu": True}

    def setUp(self):
        super().setUp()
        self.words_of: dict = {}  # sid -> the words of its series (else `self.words`)
        self.bad: dict = {}  # variant id ("base" for the unchanged base) -> how its operator test ends, a fresh `checks.run` result laid over the real one, a list of them for one run each
        self.after_series = lambda campaign, sid: setattr(self, "words", self.words_of.get(sid, self.words))
        real = batch.checks.run

        def run(check, variant, config, out_dir, **kwargs):
            found = real(check, variant, config, out_dir, **kwargs)
            if check["name"] != "backend-ops":
                return found
            name = variant["id"] if variant["id"].startswith("c") else "base"
            self.calls.append(("ops", name))
            ends = self.bad.get(name)
            return {**found, **((ends.pop(0) if ends else {}) if isinstance(ends, list) else ends or {})}

        patcher = mock.patch.object(batch.checks, "run", run)
        patcher.start()
        self.addCleanup(patcher.stop)

    FAILS = {"passed": False, "exit": 1, "why": "exited 1, expected 0"}
    HANGS = {"passed": False, "exit": None, "seconds": 3600.0, "why": "timed out after 3600 s"}

    def port(self, **fields) -> str:
        """A commit that applies clean, as `scout make` makes a job of it: it is built with no driver."""
        checks_ = [self.check("differs", argv=["grep", "-q", "two(int)", "{tree}/src/core.c"]), self.OPS]
        job = self.make("port", change=test_code.PortTest.CLEAN, checks_=checks_, **{"late": ["backend-ops"], **fields})
        self.assertTrue(job["driverless"])
        return job["id"]

    def order(self) -> list:
        """What used the card, in order: ("run" or "resume", the series), ("ops", the variant), ("plan", ...) and ("numerics", ...) by their first two words."""
        return [call[:2] if call[0] in ("run", "resume", "ops") else call[:1] for call in self.calls]

    def never_ready(self, *names, sid="exam-x1") -> None:
        """The series `sid` stops as one whose arms `names` did not get their engine started, with their `arm.json` (`series._StartFailures`)."""
        ran = self.after_series

        def stops(campaign, which):
            ran(campaign, which)
            if which != sid:
                return
            stop = series._StartFailures(2, campaign.state["slug"], sid)
            for name in ("old1", "new1", "new2"):
                failed = "engine exited with code 1 before it was ready" if name in names else None
                write(os.path.join(campaign.dir, "series", sid, "arms", name), "arm.json", json.dumps({"name": name, "failed": failed}))
                stop.after(name, {"failed": failed})

        self.after_series = stops

    def test_no_operator_test_before_the_first_series(self):
        jobs_ = [self.port(label=label) for label, *_ in self.B3]
        self.words_of = {label: dict(zip(("u2", "u5", "w4"), words)) for label, *words in self.B3}
        batch_id = self.new_batch(jobs_, [self.speed_entry(job, sid=label, numerics=True) for job, (label, *_) in zip(jobs_, self.B3)], budget=480)
        self.assertEqual(self.run_batch(batch_id), 0)
        c13, c14 = jobs_[4], jobs_[5]
        self.assertEqual([call for call in self.order() if call[0] == "ops"], [("ops", "base"), ("ops", c13), ("ops", c14)])  # three tests of the card, not eight
        self.assertEqual(self.order(), [("run", label) for label, *_ in self.B3[:5]] + [("ops", "base"), ("ops", c13), ("plan",), ("numerics",), ("run", self.B3[5][0]), ("ops", c14)]
                         + [("run", label) for label, *_ in self.B3[6:]])
        self.assertEqual(self.states(*jobs_), ["passed"] * 8)
        self.assertEqual([code.load(job)["owed"] for job in jobs_], [[] if job in (c13, c14) else ["backend-ops"] for job in jobs_])
        said = "\n".join(batch.describe(batch.Batch.open(batch_id)))
        self.assertIn("job %s: passed (check backend-ops not run) (scout-c59af87)" % jobs_[0], said)
        self.assertIn("job %s: passed (scout-0a06981)" % c13, said)
        diary = self.diario(batch_id)
        self.assertIn("done: 2 passed, 6 passed (check backend-ops not run)", diary)
        self.assertLess(diary.index("speed series scout-c59af87 of campaign exam-brain is run"), diary.index("backend-ops of job %s: passed" % c13))
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu"])

    def test_numerics_wait_for_the_owed_check(self):
        job = self.port()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.order(), [("run", "exam-x1"), ("ops", "base"), ("ops", job), ("plan",), ("numerics",)])
        self.assertEqual((self.entry()["numerics"]["state"], code.proved(code.load(job))), ("passed", True))
        self.calls.clear()
        self.bad = {(broken := "c2"): self.FAILS}
        self.assertEqual(self.port(), broken)
        second = self.new_batch([broken], [self.speed_entry(broken, sid="exam-x2", numerics=True)])
        self.assertEqual(self.run_batch(second), 0)
        self.assertEqual(self.order(), [("run", "exam-x2"), ("ops", broken)])  # the base's result is the one that is kept, and no numerics follows
        after, entry = code.load(broken), self.entry(second)
        self.assertEqual((after["state"], after["why"], after["attempts"][-1]["outcome"]), ("failed", "checks failed: backend-ops", "failed"))
        why = "the code job c2 is failed after its series: checks failed: backend-ops"
        self.assertEqual((entry["state"], entry["why"], entry["numerics"]), ("skipped", why, {"state": "skipped", "why": why, "dir": self.directory("numerics-c2")}))
        self.assertEqual((self.data(second)["state"], self.made), ("done", []))  # no driver is asked to repair what was measured already
        self.assertEqual(night._outcome(self.data(second)), nightwork.NOT_PASSED)  # the page of the night does not call it faster, as the series alone does

    def test_a_series_that_is_slower_somewhere_or_faster_nowhere_has_no_owed_check(self):
        for index, words in enumerate(({"u2": "faster", "u5": "slower"}, {"u2": self.NO}, {"u2": "not evaluated (arm new1 failed)"})):
            with self.subTest(words=words):
                self.words = words
                job = self.port()
                batch_id = self.new_batch([job], [self.speed_entry(job, sid="exam-x%d" % index, numerics=True)])
                self.assertEqual(self.run_batch(batch_id), 0)
                self.assertEqual((self.entry(batch_id)["state"], self.entry(batch_id)["numerics"]["state"], code.load(job)["owed"]), ("done", "skipped", ["backend-ops"]))
        self.assertNotIn("ops", [call[0] for call in self.calls])

    def test_a_start_failure_with_an_owed_check_fails_the_job_alone(self):
        """A kernel that is wrong reaches the engine before its operator test now. Its engine does not start twice in a row, which stopped the whole batch as a card that is broken: the test says which it is."""
        broken, good = self.port(), self.port()
        self.bad = {broken: self.FAILS}
        self.never_ready("new1", "new2")
        batch_id = self.new_batch([broken, good], [self.speed_entry(broken, numerics=True), self.speed_entry(good, sid="exam-x2", numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.order(), [("run", "exam-x1"), ("ops", "base"), ("ops", broken), ("run", "exam-x2"), ("ops", good), ("plan",), ("numerics",)])
        first, second = self.data(batch_id)["speed"]
        self.assertEqual((first["state"], self.states(broken, good), second["state"], second["numerics"]["state"]), ("skipped", ["failed", "passed"], "done", "passed"))
        self.assertIn("the code job %s is failed: checks failed: backend-ops" % broken, first["why"])
        self.assertIn("did not get their engine started", first["why"])
        self.assertEqual(code.load(broken)["why"], "checks failed: backend-ops")

    def test_a_start_failure_whose_check_passes_stops_the_batch_as_one_that_owes_nothing(self):
        job = self.port()
        self.never_ready("new1", "new2")
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual((self.entry()["state"], len(self.entry()["start_stops"]), code.proved(code.load(job))), ("created", 1, True))
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.entry()["state"], self.states(job)), ("skipped", ["passed"]))
        self.assertEqual([call for call in self.order() if call[0] == "ops"], [("ops", "base"), ("ops", job)])

    def test_a_start_failure_of_the_machine_asks_no_check_of_the_job(self):
        """The base's own arm did not start either: it is the card, and a test on it would fail for that."""
        job = self.port()
        self.never_ready("old1", "new1")
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual((self.order(), self.states(job), code.load(job)["owed"]), ([("run", "exam-x1")], ["passed"], ["backend-ops"]))

    def test_a_base_that_fails_the_check_after_a_start_failure_is_the_card_and_is_not_kept(self):
        """The base's engine ran minutes before: a card that fails the base's test now is the one that the new arms left behind. A result that was kept would refuse every job of the base for good."""
        job = self.port()
        self.bad = {"base": [self.FAILS]}
        self.never_ready("new1", "new2")
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertIn("backend-ops", self.data(batch_id)["why"])
        self.assertEqual((self.states(job), code.load(job)["owed"], self.entry()["state"]), (["passed"], ["backend-ops"], "created"))
        self.after_series = lambda campaign, sid: None  # the card is well again
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.states(job), code.load(job)["owed"], self.entry()["numerics"]["state"]), (["passed"], [], "passed"))

    def test_a_base_that_never_answers_after_start_failures_stops_the_batch_once_and_not_at_every_run(self):
        """A driver update that broke one operator: the base fails its test at every run. The first start failure stops the batch, the second gives the entry up, and the entries after it are measured (`MAX_START_STOPS`)."""
        for ends, says in ((self.FAILS, "the base does not pass check backend-ops on this card now"), (self.HANGS, "did not finish on the base")):
            with self.subTest(says=says):
                self.calls.clear()
                broken, good = self.port(), self.port()
                sids = ["exam-%s" % job for job in (broken, good)]
                self.words_of = {sids[1]: {"u2": self.NO}}
                self.bad = {"base": ends}
                self.after_series = lambda campaign, sid: setattr(self, "words", self.words_of.get(sid, self.words))
                self.never_ready("new1", "new2", sid=sids[0])
                batch_id = self.new_batch([broken, good], [self.speed_entry(job, sid=sid, numerics=True) for job, sid in zip((broken, good), sids)])
                self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
                self.assertIn(says, self.data(batch_id)["why"])
                self.assertEqual([(entry["state"], len(entry.get("start_stops") or [])) for entry in self.data(batch_id)["speed"]], [("created", 1), ("created", 0)])
                self.assertEqual(self.run_batch(batch_id), 0)
                first, second = self.data(batch_id)["speed"]
                self.assertEqual((first["state"], first["numerics"]["state"], second["state"]), ("skipped", "skipped", "done"))
                self.assertIn("the series was stopped 2 times because its arms' engines did not start", first["why"])
                self.assertIn(says, first["why"])
                self.assertEqual((self.states(broken, good), code.load(broken)["owed"]), (["passed", "passed"], ["backend-ops"]))  # nothing is said of the job, and it is not proved
                self.assertEqual([call for call in self.order() if call[0] == "ops"], [("ops", "base")] * 2)

    def test_a_card_that_is_well_at_the_second_start_failure_says_what_the_job_is(self):
        """The first run asked a card that was broken. The second does not give the entry up before it has asked again."""
        job = self.port()
        self.bad = {"base": [self.FAILS], job: self.FAILS}
        self.never_ready("new1", "new2")
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(self.states(job), ["passed"])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.states(job), code.load(job)["why"], self.entry()["state"]), (["failed"], "checks failed: backend-ops", "skipped"))
        self.assertIn("the code job %s is failed: checks failed: backend-ops" % job, self.entry()["why"])

    def test_a_start_failure_asks_the_base_again_whatever_an_earlier_job_left_of_it(self):
        """The base passed its test for an earlier job, and is asked no more after that. The card falls off the bus in the arms of this one, and every test on it fails: the commit is not to blame, and no later scout would
        take it up again."""
        first, job = self.port(), self.port()
        self.assertEqual(self.run_batch(self.new_batch([first], [self.speed_entry(first, sid="exam-x0", numerics=True)])), 0)
        self.assertTrue(code.proved(code.load(first)))
        self.calls.clear()
        self.bad = {"base": self.FAILS, job: self.FAILS}
        self.never_ready("new1", "new2")
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual(self.order(), [("run", "exam-x1"), ("ops", "base")])
        self.assertIn("the base does not pass check backend-ops on this card now", self.data(batch_id)["why"])
        self.assertEqual((self.states(job), code.load(job)["owed"], self.entry(batch_id)["state"]), (["passed"], ["backend-ops"], "created"))
        self.calls.clear()
        self.bad = {}
        self.after_series = lambda campaign, sid: None  # the card is well again
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual([call for call in self.order() if call[0] == "ops"], [("ops", "base"), ("ops", job)])  # what the base did before the card broke is not taken for what it does now
        self.assertTrue(code.proved(code.load(job)))

    def test_a_base_that_cannot_pass_the_owed_check_refuses_the_job(self):
        job = self.port()
        self.bad = {"base": self.FAILS}
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.order(), [("run", "exam-x1"), ("ops", "base")])
        self.assertEqual((self.states(job), self.entry()["state"], self.entry()["numerics"]["state"]), (["refused"], "skipped", "skipped"))
        self.assertTrue(code.load(job)["why"].startswith("no check can pass: check backend-ops fails on the unchanged base"))
        self.assertIn("the code job c1 is refused after its series: no check can pass", self.entry()["why"])

    def test_an_owed_check_that_the_machine_ends_is_run_once_more(self):
        for ends, state in (([self.HANGS], "passed"), ([self.HANGS, self.HANGS], "failed")):
            with self.subTest(times=len(ends)):
                self.calls.clear()
                job = self.port()
                self.bad = {job: list(ends)}
                batch_id = self.new_batch([job], [self.speed_entry(job, sid="exam-" + job, numerics=True)])
                self.assertEqual(self.run_batch(batch_id), 0)
                self.assertEqual(self.states(job), [state])
                self.assertEqual([call for call in self.order() if call == ("ops", job)], [("ops", job)] * 2)

    def test_a_late_check_that_no_series_waits_for_runs_with_the_others(self):
        """The runner alone knows whether a series will ask for it: a job with no speed entry, or with one that asks for no numerics, would pass and owe the check for good."""
        for index, entries in enumerate((lambda job: [], lambda job: [self.speed_entry(job, sid="exam-y1")])):
            with self.subTest(index=index):
                self.calls.clear()
                job = self.port()
                self.assertEqual(self.run_batch(self.new_batch([job], entries(job))), 0)
                self.assertEqual(self.order()[:2], [("ops", "base"), ("ops", job)] if not index else [("ops", job), ("run", "exam-y1")])  # the second job uses the base's result
                self.assertEqual((self.states(job), code.load(job)["owed"]), (["passed"], []))

    def test_a_job_of_before_the_late_checks_has_every_check_before_its_series(self):
        job = self.port()
        old = code.load(job)
        del old["late"], old["owed"]
        code.save(old)
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.order(), [("ops", "base"), ("ops", job), ("run", "exam-x1"), ("plan",), ("numerics",)])
        self.assertTrue(code.proved(code.load(job)))

    def test_an_owed_check_that_was_cut_is_run_by_the_next_run(self):
        """A brain that somebody loaded after the series: nothing runs beside it, and the next run goes on with the check, not with the series."""
        job = self.port()
        ran = self.after_series

        def loads(campaign, sid):
            ran(campaign, sid)
            self.engine.state = {"state": "ready", "model_id": BRAIN, "engine": "strata-q4"}

        self.after_series = loads
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        self.assertEqual(self.run_batch(batch_id), batch.STOPPED_CODE)
        self.assertEqual((self.order(), self.entry()["state"], self.entry()["numerics"], code.load(job)["owed"]), ([("run", "exam-x1")], "done", True, ["backend-ops"]))
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.order(), [("run", "exam-x1"), ("ops", "base"), ("ops", job), ("plan",), ("numerics",)])

    def test_the_numerics_that_measure_nothing_do_not_take_the_owed_check_away(self):
        """`bump new --carry` takes a job whose numerics were skipped with `no_numerics`: its owed check is run all the same."""
        job = self.port()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True, no_numerics="only the drafter reads what it changes")])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.order(), self.entry()["numerics"]["state"], code.proved(code.load(job))), ([("run", "exam-x1"), ("ops", "base"), ("ops", job)], "skipped", True))

    def test_a_job_that_fails_after_one_series_has_no_other(self):
        job = self.port()
        self.bad = {job: self.FAILS}
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True), self.speed_entry(job, sid="exam-x2", numerics=True)])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.order(), [("run", "exam-x1"), ("ops", "base"), ("ops", job)])
        self.assertEqual([entry["state"] for entry in self.data(batch_id)["speed"]], ["skipped", "skipped"])
        self.assertEqual(self.entry(batch_id, 1)["why"], "the code job c1 is failed")

    def test_a_brain_turn_ends_after_an_hour_when_a_job_that_owes_a_check_waits_for_its_series(self):
        """The job has passed what needs no card, and waits for the card as one that is `built` does: the rule of the hour is for both."""
        first = self.make(checks_=[self.check(), {**self.OPS}], late=["backend-ops"])["id"]
        jobs_ = [first, self.make()["id"], self.make()["id"]]
        batch_id = self.new_batch(jobs_, [self.speed_entry(first, numerics=True)], budget=600)
        self.assertEqual(self.run_batch(batch_id, seconds=2400), 0)  # 40 minutes a session
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["brain", "gpu", "brain"])
        self.assertIn("brain turn 1 ends before the next attempt: 1 job built and waiting for its GPU checks after 80 minutes", self.diario(batch_id))
        self.assertEqual([job for job, *_ in self.made], jobs_)


class SigtermTest(BatchBase):
    """Review Focus 3: the runner is stopped by SIGTERM in the middle of a GPU turn."""

    def slow_check(self, marker: str):
        """A check that needs the GPU: the first time it sends SIGTERM to `pid` and sleeps, afterwards it passes (the marker says there was a first)."""
        script = ("if [ -e '%s' ]; then grep -q five {tree}/src/core.c; exit $?; fi; touch '%s'; kill -TERM %%d; sleep %d" % (marker, marker, fast.LIVES_S))
        return script

    def test_sigterm_releases_and_run_resumes(self):
        marker = os.path.join(self.scratch, "first-run")
        job = self.ready(checks_=[self.gpu_check(argv=["sh", "-c", self.slow_check(marker) % os.getpid()])])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        batch_id = self.new_batch([job["id"]])
        with self.assertRaises(SystemExit) as stopped:
            self.run_batch(batch_id)
        self.assertEqual(stopped.exception.code, jobs.TERM_CODE)
        self.assertEqual(self.engine.asked("/api/gpu/reserve", "/api/gpu/release"), ["/api/gpu/reserve", "/api/gpu/release"])
        self.assertTrue(self.lock_is_free())
        self.assertIsNone(self.engine.holder)
        data = self.data(batch_id)
        self.assertEqual((data["state"], data["why"]), ("stopped", "SystemExit: 143"))
        self.assertTrue(all(turn["end"] for turn in data["turns"]))
        self.assertEqual(self.states(job["id"]), ["built"])  # no verdict was recorded: the check set runs again
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.states(job["id"]), self.data(batch_id)["state"]), (["passed"], "done"))
        self.assertEqual(self.made, [])  # the second run made no attempt: it went on from the state on disk
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)  # the handler is put back


class PauseBase(BatchBase):
    """What a pause and a window's end do to a running batch. The runner is the main thread of the test, as `batch run --here` is the main thread of its
    process; a helper thread plays the user (`batch pause`) once what is to be stopped runs. A session is the fake Claude Code of test_code.py started
    by the real runner of `code.attempt` (a process group of its own), a check a real `sh -c`, an arm a fake `arms.run_arm` that starts a real process."""

    def setUp(self):
        super().setUp()
        self.mode = "hang"  # what the fake Claude Code does in the next session
        patcher = mock.patch.object(code._drivers, "session", self.hanging_session)
        patcher.start()
        self.addCleanup(patcher.stop)

    def hanging_session(self, driver, kind, text, tree, code_id, config, model=None):
        """The `drivers.session` of these tests: the fake Claude Code in `self.mode`, in the job's directory, so that the default runner of `code.attempt`
        (which records the session's group and stops it) runs it."""
        return [sys.executable, self.driver_script, tree, self.mode, self.repo, self.checkout], dict(os.environ), os.path.dirname(tree)

    def written(self, path: str, words: int) -> bool:
        """Whether the file `path` exists and holds at least `words` words: a file that its writer has opened and not yet written is not there yet."""
        try:
            with open(path, encoding="utf-8") as stream:
                return len(stream.read().split()) >= words
        except OSError:
            return False

    def wait_written(self, path: str, words: int = 1) -> None:
        deadline = time.monotonic() + fast.HANG_S
        while not self.written(path, words):
            self.assertLess(time.monotonic(), deadline, "%s was not written" % path)
            time.sleep(0.005)

    def when(self, path: str, action, words: int = 1) -> None:
        """Run `action` in a thread as soon as the file `path` holds `words` words: the user who types `batch pause` once the work is under way."""
        over = threading.Event()

        def watch():
            deadline = time.monotonic() + fast.HANG_S
            while not over.is_set() and not self.written(path, words) and time.monotonic() < deadline:
                time.sleep(0.005)
            if self.written(path, words) and not over.is_set():  # a test that ended without the file does not signal the process of the next one
                action()

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        self.addCleanup(thread.join, fast.HANG_S)
        self.addCleanup(over.set)

    def run_real(self, batch_id: str) -> int:
        """`batch.run` with its own session runner (`code._run_session`: a real process group), which starts the fake Claude Code of `self.mode`."""
        return batch.run(batch_id, self.config, note=self.notes.append)

    def pause_when(self, path: str, batch_id: str = "b1", words: int = 1) -> None:
        self.when(path, lambda: batch.pause(batch_id), words)

    def pids(self, path: str) -> list:
        with open(path, encoding="utf-8") as stream:
            return [int(word) for word in stream.read().split()]

    def assertStopped(self, pids) -> None:
        for pid in pids:
            self.assertFalse(alive(pid), "process %d is still running" % pid)

    def pause_file(self, batch_id: str = "b1") -> str:
        return os.path.join(self.lab, "batches", batch_id, batch.PAUSE_FILE)

    def hanging_gpu_check(self, name: str = "hangs") -> dict:
        """A check that needs the GPU: the first time it records its pid, leaves its marker and sleeps; every later time it is the check that the job's
        change satisfies."""
        self.marker, self.pid_file = os.path.join(self.scratch, "check-marker"), os.path.join(self.scratch, "check.pid")
        script = ("if [ -e '%(marker)s' ]; then grep -q five {tree}/src/core.c; exit $?; fi; echo $$ > '%(pid)s'; touch '%(marker)s'; sleep %(seconds)d"
                  % {"marker": self.marker, "pid": self.pid_file, "seconds": fast.LIVES_S})
        return self.gpu_check(name, argv=["sh", "-c", script])

    def fake_arms(self, hang_on: str | None):
        """Replace `arms.run_arm` (and the machine's waits, which would read the real /sys) with a fake arm: it starts a real process group as its engine,
        tells the series (`on_start`), and writes the `arm.json` that a real arm leaves. The arm `hang_on` waits for ever the first time it is run, as an
        engine does while it decodes; `self.arm_calls` is every arm that was started, in order."""
        self.arm_calls: list = []
        self.engine_pid_file = os.path.join(self.scratch, "engine.pid")
        hanging = [hang_on]

        def run_arm(spec, out_dir, rules, config, root="/", note=print, invariants=None, on_start=None, memory=True):
            self.arm_calls.append(spec.name)
            arm_dir = os.path.join(out_dir, spec.name)
            os.makedirs(arm_dir, exist_ok=True)
            proc = subprocess.Popen(["sleep", str(fast.LIVES_S)], start_new_session=True)
            try:
                on_start(proc.pid, gate.start_ticks(proc.pid))
                if spec.name == hanging[0]:
                    hanging[0] = None
                    with open(self.engine_pid_file, "w", encoding="utf-8") as stream:
                        stream.write(str(proc.pid))
                    time.sleep(fast.LIVES_S)
            finally:
                arms.stop_group(proc, arms.KILL_GRACE_S)
            result = arms._new_result(spec, {}, ["engine"], {}, None, True)
            fsio.write_json(os.path.join(arm_dir, "arm.json"), result)
            return result

        for module, name, function in ((arms, "run_arm", run_arm), (series, "wait_for_card", lambda root, note: None),
                                       (series, "_wait_for_quiet", lambda root, name, note: None)):
            patcher = mock.patch.object(module, name, function)
            patcher.start()
            self.addCleanup(patcher.stop)


class PauseTest(PauseBase):
    """`batch pause`: the runner gives the GPU back and stops what it started, and `batch resume` goes on from the states on disk."""

    def test_pause_stops_a_session_and_does_not_count_it(self):
        job = self.ready()
        batch_id = self.new_batch([job["id"]])
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        self.pause_when(hang_pids, words=2)
        started = time.monotonic()
        self.assertEqual(self.run_real(batch_id), batch.PAUSED_CODE)
        self.assertLess(time.monotonic() - started, fast.HANG_S)  # the watcher looks every PAUSE_POLL_S: not a session's length (its limit here, and it hangs for longer)
        self.assertStopped(self.pids(hang_pids))  # the session and the process it started
        after, data = code.load(job["id"]), self.data(batch_id)
        self.assertEqual(after["state"], "ready")
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "paused")])
        self.assertEqual((after["drivers_used"], data["claude_used"]), ({}, 0))  # the attempt did not count against its driver
        self.assertEqual((data["state"], data["turns"][-1]["end"] is not None), ("paused", True))
        self.assertIn("batch resume b1", data["why"])
        self.assertTrue(os.path.isfile(self.pause_file()))
        self.assertIn("paused", self.diario())
        self.assertTrue(self.lock_is_free())
        self.assertIsNone(self.engine.holder)
        # resume: the second attempt is the first of its kind (no attempt has had a verdict) and the only one that counts
        with mock.patch.object(jobs, "submit", return_value="j1") as submit:
            self.assertEqual(batch.resume(batch_id), "j1")
        self.assertEqual(submit.call_args.args[1], ["batch", "run", batch_id, "--here"])
        self.assertFalse(os.path.exists(self.pause_file()))
        self.mode = "edit"
        self.assertEqual(self.run_real(batch_id), 0)
        after = code.load(job["id"])
        self.assertEqual((after["state"], after["drivers_used"]), ("passed", {"local": 1}))
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "paused"), (2, "passed")])
        self.assertEqual(json.loads(read(os.path.join(self.job_dir(job), "attempts", "2"), "result.json"))["kind"], "patch")
        self.assertEqual(len(self.engine.asked("/v1/chat/completions")), 2)  # the pause ended the turn, which stopped the brain that it had loaded: the next one loads it again

    def test_a_paused_claude_attempt_is_not_counted_against_the_cap_either(self):
        job = self.ready(drivers=["claude"])
        batch_id = self.new_batch([job["id"]], cap=1)
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        self.pause_when(hang_pids, words=2)
        self.assertEqual(self.run_real(batch_id), batch.PAUSED_CODE)
        self.assertEqual((code.load(job["id"])["drivers_used"], self.data(batch_id)["claude_used"]), ({}, 0))
        self.assertEqual(self.engine.asked("/v1/chat/completions"), [])  # a claude attempt needs no engine
        os.unlink(self.pause_file())
        self.mode = "edit"
        self.assertEqual(self.run_real(batch_id), 0)  # the cap of one attempt is still there to be used
        self.assertEqual((self.states(job["id"]), self.data(batch_id)["claude_used"]), (["passed"], 1))

    def test_a_pause_before_the_run_starts_stops_it_at_once(self):
        self.mode = "edit"
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        batch.pause(batch_id)
        self.assertEqual(self.run_real(batch_id), batch.PAUSED_CODE)
        self.assertEqual((self.states(job), code.load(job)["attempts"], self.engine.calls), (["new"], [], []))  # nothing was built, tried, asked or held
        self.assertEqual(self.data(batch_id)["state"], "paused")
        self.assertEqual(self.run_real(batch_id), batch.PAUSED_CODE)  # `run` does not take a pause back: `resume` does
        os.unlink(self.pause_file())
        self.assertEqual(self.run_real(batch_id), 0)
        self.assertEqual(self.states(job), ["passed"])

    def test_pause_releases_the_reservation_and_the_lock(self):
        job = self.ready(checks_=[self.hanging_gpu_check()])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        batch_id = self.new_batch([job["id"]])
        self.pause_when(self.marker, words=0)
        started = time.monotonic()
        self.assertEqual(self.run_batch(batch_id), batch.PAUSED_CODE)
        self.assertLess(time.monotonic() - started, fast.HANG_S)
        self.assertStopped(self.pids(self.pid_file))  # the check's group
        self.assertEqual(self.engine.asked("/api/gpu/reserve", "/api/gpu/release"), ["/api/gpu/reserve", "/api/gpu/release"])
        self.assertIsNone(self.engine.holder)
        self.assertTrue(self.lock_is_free())
        data = self.data(batch_id)
        self.assertEqual((data["state"], [turn["kind"] for turn in data["turns"]], all(turn["end"] for turn in data["turns"])), ("paused", ["gpu"], True))
        self.assertEqual(self.states(job["id"]), ["built"])  # no verdict: the check set runs again
        self.assertFalse(os.path.exists(os.path.join(self.lab, "batches", batch_id, "RUNNING.json")))

    def test_resume_finishes_the_batch(self):
        job = self.ready(checks_=[self.hanging_gpu_check()])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        batch_id = self.new_batch([job["id"]])
        self.pause_when(self.marker, words=0)
        self.assertEqual(self.run_batch(batch_id), batch.PAUSED_CODE)
        with mock.patch.object(jobs, "submit", return_value="j2") as submit:
            self.assertEqual(batch.resume(batch_id), "j2")
        self.assertEqual(submit.call_args.args[1], ["batch", "run", batch_id, "--here"])
        self.assertFalse(os.path.exists(self.pause_file()))
        self.assertEqual(self.run_batch(batch_id), 0)  # what the job that `resume` started does
        self.assertEqual((self.states(job["id"]), self.data(batch_id)["state"], self.data(batch_id)["why"]), (["passed"], "done", None))
        self.assertEqual(self.made, [])  # it went on from the states: no attempt was made
        self.assertTrue(self.lock_is_free())
        self.assertIsNone(self.engine.holder)

    def test_pause_stops_an_arm_and_resume_runs_it_again(self):
        job = self.make()
        code.set_state(job, "passed")
        campaign = self.campaign()
        entry = self.speed_entry(job["id"])
        batch_id = self.new_batch([job["id"]], [entry])
        self.fake_arms(hang_on="new1")
        self.pause_when(self.engine_pid_file)
        started = time.monotonic()
        self.assertEqual(self.run_batch(batch_id), batch.PAUSED_CODE)
        self.assertLess(time.monotonic() - started, fast.HANG_S)
        self.assertEqual(self.arm_calls, ["old1", "new1"])
        self.assertStopped(self.pids(self.engine_pid_file))  # the arm's engine
        directory = os.path.join(campaign.dir, "series", entry["sid"])
        progress = json.loads(read(directory, "progress.json"))
        self.assertEqual((progress["finished"], progress["running"]), (["old1"], None))  # the engine is stopped and forgotten, the arm has no result
        self.assertFalse(os.path.exists(os.path.join(directory, "arms", "new1", "arm.json")))
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "created")
        self.assertEqual((self.engine.asked("/api/gpu/reserve", "/api/gpu/release"), self.engine.holder, self.lock_is_free()),
                         (["/api/gpu/reserve", "/api/gpu/release"], None, True))
        self.assertIn("series exam-x1 stopped after 1 of 4 arms: SystemExit", read(campaign.dir, "DIARIO.md"))
        with mock.patch.object(jobs, "submit", return_value="j2"):
            batch.resume(batch_id)
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.arm_calls, ["old1", "new1", "new1", "new2", "old2"])  # the arm that was stopped runs again from its start
        progress = json.loads(read(directory, "progress.json"))
        self.assertEqual(progress["finished"], ["old1", "new1", "new2", "old2"])
        self.assertTrue(os.path.isfile(os.path.join(directory, "RESULT.json")))
        self.assertEqual(self.data(batch_id)["speed"][0]["state"], "done")
        self.assertNotIn("leftover", read(campaign.dir, "DIARIO.md"))

    def test_a_sigterm_that_is_not_a_pause_still_stops_the_batch_and_counts(self):
        """Only the watcher's own signal is a pause: a SIGTERM that someone sends to the process (`os.kill`, as `kill -TERM` does) while the runner blocks in
        a session is `stopped` promptly, as before, and the attempt counts against its driver. The watcher blocks SIGTERM, so that the kernel does not give
        such a signal to it instead of to the main thread, whose wait it must interrupt."""
        job = self.ready()
        batch_id = self.new_batch([job["id"]])
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        masks: dict = {}

        def from_outside():
            masks.update({thread.name: blocks_sigterm(thread) for thread in threading.enumerate() if thread.name.startswith("overgear-watcher")})
            os.kill(os.getpid(), signal.SIGTERM)

        self.when(hang_pids, from_outside, 2)
        started = time.monotonic()
        with self.assertRaises(SystemExit) as stopped:
            self.run_real(batch_id)
        self.assertLess(time.monotonic() - started, fast.HANG_S)  # the session's limit here: it was interrupted, not waited for
        self.assertEqual(stopped.exception.code, jobs.TERM_CODE)
        self.assertEqual(masks, {"overgear-watcher-b1": True})
        data = self.data(batch_id)
        self.assertEqual((data["state"], data["why"]), ("stopped", "SystemExit: 143"))
        after = code.load(job["id"])
        self.assertEqual(([(each["n"], each["outcome"]) for each in after["attempts"]], after["drivers_used"]), ([(1, "interrupted")], {"local": 1}))
        self.assertEqual(code.load(job["id"])["state"], "ready")
        self.assertStopped(self.pids(hang_pids))

    def test_a_pause_or_a_closed_window_seen_while_a_leftover_is_stopped_does_not_end_the_run(self):
        """`stop_recorded` can take the kill grace of a leftover group (15 s, against a poll of 5 s): the watcher is not running yet, so that a pause or a
        window that is already closed is read by the loop, which pauses or waits, and not by the handler outside it, which would end the run `stopped`."""
        def slow_leftover(run):
            time.sleep(0.4)  # eight looks of the watcher, were it running

        with mock.patch.object(batch._Run, "stop_recorded", slow_leftover):
            paused = self.new_batch([self.make()["id"]])
            batch.pause(paused)
            self.assertEqual(self.run_batch(paused), batch.PAUSED_CODE)
            self.assertEqual(self.data(paused)["state"], "paused")
            self.window("22:00", "23:00")
            self.at("12:00")
            self.nap = 3600
            closed = self.new_batch([self.make()["id"]])
            self.assertEqual(self.run_batch(closed), 0)
            data = self.data(closed)
            self.assertEqual((data["state"], data["waiting_s"]), ("done", 36000.0))

    def test_the_watcher_survives_an_error_and_keeps_watching(self):
        """An error in a look is journaled once and the next look is made: the pause that follows is still enforced."""
        job = self.ready()
        batch_id = self.new_batch([job["id"]])
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        self.pause_when(hang_pids, words=2)
        real, failures = batch._Run.asked, []

        def flaky(run):
            if len(failures) < 3:
                failures.append(1)
                raise RuntimeError("cannot look")
            return real(run)

        with mock.patch.object(batch._Run, "asked", flaky):
            self.assertEqual(self.run_real(batch_id), batch.PAUSED_CODE)
        self.assertEqual(len(failures), 3)
        self.assertEqual(self.diario().count("the watcher could not look for a pause or for the window's end (RuntimeError: cannot look)"), 1)
        self.assertStopped(self.pids(hang_pids))

    def test_a_signal_that_could_not_be_sent_is_sent_at_the_next_look(self):
        job = self.ready()
        batch_id = self.new_batch([job["id"]])
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        self.pause_when(hang_pids, words=2)
        real, calls = signal.pthread_kill, []

        def kill(thread, number):
            calls.append(number)
            if len(calls) == 1:
                raise OSError("no such thread")
            real(thread, number)

        with mock.patch.object(batch.signal, "pthread_kill", kill):
            self.assertEqual(self.run_real(batch_id), batch.PAUSED_CODE)
        self.assertEqual(len(calls), 2)  # the cause of the first was not kept as sent
        self.assertIn("(OSError: no such thread)", self.diario())

    def test_a_batch_whose_watcher_has_ended_stops_with_that_reason(self):
        """Nothing would stop it for a pause or for the window's end: it does not run on."""
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        real = batch._Run.check_watcher

        def after_it_ended(run):
            run.watcher.join(fast.HANG_S)
            real(run)

        with mock.patch.object(batch._Run, "watch", lambda run: None), mock.patch.object(batch._Run, "check_watcher", after_it_ended):
            with self.assertRaisesRegex(batch.BatchError, "watcher thread has ended"):
                self.run_batch(batch_id)
        data = self.data(batch_id)
        self.assertEqual(data["state"], "stopped")
        self.assertRegex(data["why"], "^BatchError: the batch's watcher thread has ended")
        self.assertEqual((self.states(job), self.engine.calls), (["new"], []))  # nothing was done

    def test_the_runner_refuses_to_start_where_its_pause_would_kill_the_process(self):
        """The watcher's signal is a SystemExit only in the main thread under `jobs.sigterm_unwinds`: anywhere else the runner does not start (and does not
        write the batch), because a SIGTERM that nothing handles ends the process."""
        batch_id = self.new_batch([self.make()["id"]])
        run = batch._Run(batch.Batch.open(batch_id), self.config, "/", self.notes.append, None)
        with self.assertRaisesRegex(batch.BatchError, "main thread, under `jobs.sigterm_unwinds"):
            run.go()  # no handler is installed: this is not `batch.run`
        self.assertEqual(self.data(batch_id)["state"], "new")
        outcome = []
        with jobs.sigterm_unwinds():
            thread = threading.Thread(target=lambda: outcome.append(self.refusal_of(run)))
            thread.start()
            thread.join()
        self.assertRegex(outcome[0], "main thread")
        self.assertEqual(self.data(batch_id)["state"], "new")

    @staticmethod
    def refusal_of(run) -> str:
        try:
            run.go()
        except batch.BatchError as error:
            return str(error)
        return ""

    def test_pause_is_for_a_batch_that_is_not_done_and_resume_for_one_that_nobody_runs(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), 0)
        with self.assertRaisesRegex(batch.BatchError, "batch b1 is done: there is nothing to pause"):
            batch.pause(batch_id)
        with self.assertRaisesRegex(batch.BatchError, "batch b1 is done: there is nothing to resume"):
            batch.resume(batch_id)
        with self.assertRaisesRegex(batch.BatchError, "no batch b9"):
            batch.pause("b9")
        self.assertFalse(os.path.exists(self.pause_file()))
        other = self.new_batch([self.make()["id"]])
        batch.pause(other)
        seen = []

        def while_one_runs(*args, **kwargs):
            with self.assertRaisesRegex(batch.BatchError, r"batch b1 is being run by another process.*wait until it has stopped"):
                batch.resume(other)
            seen.append(os.path.exists(self.pause_file(other)))  # a refused resume leaves the pause as it was
            return 0

        with mock.patch.object(batch._Run, "go", while_one_runs):
            self.run_batch(batch_id)
        self.assertEqual(seen, [True])

    def test_lifting_a_pause_starts_nothing(self):
        batch_id = self.new_batch([self.make()["id"]])
        batch.pause(batch_id)
        with mock.patch.object(jobs, "submit", side_effect=AssertionError("a job was started")):
            for _ in range(2):  # the second time there is no pause to lift, and that is no error
                self.assertIsNone(batch.lift(batch_id))
                self.assertFalse(os.path.exists(self.pause_file()))
        self.assertEqual(self.diario().count("the pause is taken back"), 2)
        with self.assertRaisesRegex(batch.BatchError, "no batch b9"):
            batch.lift("b9")


class WindowTest(PauseBase):
    """The GPU window (`config["overgear"]["window"]`): outside it nothing starts, and its end stops the batch like a pause and makes it wait for the next."""

    def test_outside_the_window_nothing_is_held(self):
        self.window("22:00", "23:00")
        self.at("12:00")
        job = self.make(checks_=[self.gpu_check()])["id"]
        batch_id = self.new_batch([job])
        self.nap = 3600  # an hour per look at the clock
        seen = []
        self.on_sleep = lambda: seen.append((self.data(batch_id)["state"], self.data(batch_id)["why"], self.engine.holder, self.lock_is_free(),
                                             list(self.engine.calls), list(self.made), self.states(job)))
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(len(seen), 10)  # 12:00 to 22:00
        state, why, holder, free, calls, made, states = seen[0]
        self.assertEqual((state, holder, free, calls, made, states), ("waiting", None, True, [], [], ["new"]))  # nothing was built, asked or held
        self.assertRegex(why, r"outside the window 22:00 to 23:00: .* opens at 2026-12-10 22:00")
        self.assertEqual(seen[-1][0], "waiting")
        self.assertEqual(self.slept, [batch.WINDOW_POLL_S] * 10)
        data = self.data(batch_id)
        self.assertEqual((data["state"], data["waiting_s"], self.states(job)), ("done", 36000.0, ["passed"]))
        self.assertIn("waiting for the window 22:00 to 23:00", self.diario())
        self.assertIn("the window 22:00 to 23:00 is open: waited 600 minutes", self.diario())

    def test_a_batch_inside_the_window_does_not_wait(self):
        self.window("22:00", "23:00")
        self.at("22:00")  # the window is open at its start
        self.assertEqual(self.run_batch(self.new_batch([self.make()["id"]])), 0)
        self.assertEqual((self.slept, self.data()["waiting_s"]), ([], 0.0))

    def test_the_window_end_stops_a_session_and_the_batch_waits(self):
        self.window("22:00", "23:00")
        self.at("22:30")
        job = self.ready()
        batch_id = self.new_batch([job["id"]], budget=600)
        self.nap = 600
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        states = []
        self.on_sleep = lambda: states.append((self.data(batch_id)["state"], self.engine.holder, self.lock_is_free(), self.states(job["id"])))
        sessions = []

        def window_ends(pgid):  # once the fake driver is under way (it has written the pids of its group), not before
            self.wait_written(hang_pids, 2)
            self.tick(3600)

        def session(argv, env, cwd, log_path):
            sessions.append(self.wall().strftime("%H:%M"))
            if len(sessions) == 1:  # the window ends while the session works: the real session (a group of its own) is stopped
                return code._run_session([sys.executable, self.driver_script, job["tree"]["dest"], "hang", self.repo, self.checkout], env, cwd, log_path,
                                         on_start=window_ends)
            return self.driven("edit")(argv, env, cwd, log_path)

        started = time.monotonic()
        self.assertEqual(batch.run(batch_id, self.config, note=self.notes.append, runner=session), 0)
        self.assertLess(time.monotonic() - started, fast.HANG_S)
        self.assertStopped(self.pids(hang_pids))
        self.assertEqual(sessions, ["22:30", "22:00"])  # the second session is in the next window
        self.assertEqual(len(states), 135)  # 23:30 to 22:00 of the next day, ten minutes at a time
        self.assertEqual(states[0], ("waiting", None, True, ["ready"]))  # the batch waits holding nothing, the job is back to ready
        after, data = code.load(job["id"]), self.data(batch_id)
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "paused"), (2, "passed")])
        self.assertEqual(after["drivers_used"], {"local": 1})  # the stopped session was not an attempt of the brain
        self.assertEqual((data["state"], data["waiting_s"]), ("done", 81000.0))
        self.assertIn("the window 22:00 to 23:00 has ended: what was running is stopped", self.diario())
        self.assertFalse(os.path.exists(self.pause_file()))

    def test_a_session_does_not_start_in_the_last_minutes_of_the_window(self):
        """Like the budget's rule: with less than `MIN_SESSION_S` of the window left a session would be cut before it could do anything and be thrown away, so
        the batch waits for the next window holding nothing, and the brain is not loaded for it."""
        self.window("22:00", "23:00")
        self.at("22:56")  # four minutes left
        job = self.make()["id"]
        batch_id = self.new_batch([job], budget=600)
        self.nap = 300
        seen = []
        self.on_sleep = lambda: seen.append((self.data(batch_id)["state"], self.engine.holder, list(self.engine.calls), list(self.made)))
        sessions = []

        def session(argv, env, cwd, log_path):
            sessions.append(self.wall().strftime("%H:%M"))
            return self.driven("edit")(argv, env, cwd, log_path)

        with mock.patch.object(batch, "MIN_SESSION_S", 300.0):
            self.assertEqual(batch.run(batch_id, self.config, note=self.notes.append, runner=session), 0)
        self.assertEqual(sessions, ["22:01"])  # 22:56 plus whole polls of 5 minutes: the first look at the clock inside the next window
        self.assertEqual(seen[0], ("waiting", None, [], []))  # nothing was asked of the launcher and no session ran while it waited
        self.assertEqual((len(seen), self.data(batch_id)["waiting_s"]), (277, 83100.0))  # 22:56 to 22:01 of the next day, five minutes at a time
        self.assertEqual((self.states(job), self.data(batch_id)["state"]), (["passed"], "done"))
        self.assertIn("the window 22:00 to 23:00 ends in 4 minutes: no session starts, and the batch waits for the next window, which opens at 2026-12-11 22:00",
                      self.diario())
        self.assertEqual([each["outcome"] for each in code.load(job)["attempts"]], ["passed"])  # the attempt was never made in the cut window: none is `paused`

    def test_a_session_that_has_the_minutes_left_starts(self):
        self.window("22:00", "23:00")
        self.at("22:55")  # exactly the five minutes
        job = self.make()["id"]
        with mock.patch.object(batch, "MIN_SESSION_S", 300.0):
            self.assertEqual(self.run_batch(self.new_batch([job], budget=600)), 0)
        self.assertEqual((self.slept, self.made, self.data()["waiting_s"]), ([], [(job, "local", "edit")], 0.0))

    def test_waiting_is_not_taken_from_the_budget(self):
        """Twenty-five minutes of budget, three sessions of ten: the third starts only because the five minutes of waiting for the window were not counted
        (BudgetTest: the same budget counted from the start of the run would stop after the second)."""
        self.window("22:00", "23:00")
        self.at("21:55")
        jobs_ = [self.make()["id"] for _ in range(3)]
        batch_id = self.new_batch(jobs_, budget=25)
        self.nap = 60
        self.assertEqual(self.run_batch(batch_id, seconds=600), 0)
        self.assertEqual(self.states(*jobs_), ["passed"] * 3)
        data = self.data(batch_id)
        self.assertEqual((data["waiting_s"], data["state"]), (300.0, "done"))

    def test_a_window_that_starts_where_it_ends_is_refused(self):
        for start, end in (("07:00", "07:00"), ("00:00", "00:00")):
            with self.subTest(start=start):
                with self.assertRaisesRegex(batch.BatchError, r"starts where it ends .*%s" % start):
                    batch.window({"overgear": {"window": {"start": start, "end": end}}})
        self.window("07:00", "07:00")
        batch_id = self.new_batch([self.make()["id"]])
        with self.assertRaisesRegex(batch.BatchError, "starts where it ends"):
            self.run_batch(batch_id)
        self.assertEqual((self.data(batch_id)["state"], self.data(batch_id)["turns"], self.made), ("new", [], []))  # refused before anything was done

    def test_what_is_not_a_window_is_refused(self):
        for given, pattern in (({"start": "7:00", "end": "08:00"}, "HH:MM"), ({"start": "25:00", "end": "08:00"}, "HH:MM"),
                               ({"start": "07:60", "end": "08:00"}, "HH:MM"), ({"start": "07:00"}, "needs the keys"),
                               ({"start": "07:00", "end": "08:00", "days": 5}, "needs the keys"), ("night", "object"), ([], "object"),
                               ({"start": 7, "end": "08:00"}, "HH:MM")):
            with self.subTest(given=given):
                with self.assertRaisesRegex(batch.BatchError, pattern):
                    batch.window({"overgear": {"window": given}})

    def test_no_window_is_the_default(self):
        self.assertIsNone(batch.window({}))
        self.assertIsNone(batch.window({"overgear": {}}))
        self.assertEqual(batch.window({"overgear": {"window": {"start": "22:00", "end": "07:00"}}}), (clock_time(22, 0), clock_time(7, 0)))

    def test_window_across_midnight(self):
        self.window("22:00", "07:00")
        self.assertEqual(batch.window(self.config), (clock_time(22, 0), clock_time(7, 0)))
        window = batch.window(self.config)
        for moment, inside in (("21:59", False), ("22:00", True), ("23:59", True), ("00:00", True), ("03:00", True), ("06:59", True), ("07:00", False),
                               ("12:00", False)):
            with self.subTest(moment=moment):
                self.assertEqual(batch.in_window(window, clock_time(*map(int, moment.split(":")))), inside)
        # a run that starts at ten to midnight: the first session ends after midnight, inside the window; the second is cut by the window's end at 07:00
        self.at("23:50")
        first, second = self.make()["id"], self.ready()["id"]
        batch_id = self.new_batch([first, second], budget=1200)  # the clock moves by hours inside the sessions
        self.nap = 600
        calls = []

        def session(argv, env, cwd, log_path):
            code_id = os.path.basename(cwd)
            calls.append((code_id, self.wall().strftime("%H:%M")))
            if code_id == first:
                self.tick(1200)  # 00:10: the window is still open, nothing stops
            elif [each[0] for each in calls].count(second) == 1:
                def window_ends(pgid):  # once the fake driver is under way, not before
                    self.wait_written(os.path.join(cwd, "hang.pid"), 2)
                    self.tick(7 * 3600)  # 07:10: the window ended

                return code._run_session([sys.executable, self.driver_script, os.path.join(cwd, "tree"), "hang", self.repo, self.checkout], env, cwd, log_path,
                                         on_start=window_ends)
            return self.driven("edit")(argv, env, cwd, log_path)

        self.assertEqual(batch.run(batch_id, self.config, note=self.notes.append, runner=session), 0)
        self.assertEqual(calls, [(first, "23:50"), (second, "00:10"), (second, "22:00")])
        self.assertEqual(self.states(first, second), ["passed", "passed"])
        self.assertEqual(self.data(batch_id)["waiting_s"], 53400.0)  # 07:10 to 22:00
        self.assertEqual([each["outcome"] for each in code.load(second)["attempts"]], ["paused", "passed"])

    def test_a_pause_while_the_batch_waits_for_the_window(self):
        self.window("22:00", "23:00")
        self.at("12:00")
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        self.nap = 3600
        self.on_sleep = lambda: batch.pause(batch_id) if len(self.slept) == 3 else None
        self.assertEqual(self.run_batch(batch_id), batch.PAUSED_CODE)
        data = self.data(batch_id)
        self.assertEqual((data["state"], self.states(job)), ("paused", ["new"]))
        self.assertGreaterEqual(data["waiting_s"], 7200.0)  # what was waited is counted, however the wait ended
        self.assertEqual(self.engine.calls, [])


OPTIONS = {"drafter": "dflash2"}


class LocalModelsTest(BatchBase):
    """Which model a brain turn loads: the one of the job's kind (`config["overgear"]["local_models"]`), else `claude_code.model`; the batch's own `brain` before both."""

    def setUp(self):
        super().setUp()
        self.installed("second-q4")
        self.write_config(overgear={"local_models": {"port": "second-q4"}})

    def patch_port_patch(self) -> list:
        return [self.make()["id"], self.make("port", change=test_code.PortTest.CONFLICT)["id"], self.make()["id"]]

    def test_a_brain_turn_loads_each_model_once(self):
        """A load takes minutes, so the jobs of the model that is loaded are first; the others keep their order."""
        jobs_ = self.patch_port_patch()
        self.assertEqual(self.run_batch(self.new_batch(jobs_)), 0)
        self.assertEqual(self.states(*jobs_), ["passed"] * 3)
        self.assertEqual(self.ran_on(), [("c1", BRAIN), ("c3", BRAIN), ("c2", "second-q4")])
        self.assertEqual(self.loads(), [BRAIN, "second-q4"])

    def test_the_jobs_of_the_model_that_is_up_when_the_turn_begins_are_first(self):
        self.engine.state = {"state": "ready", "model_id": "second-q4", "engine": "strata-q4"}
        self.assertEqual(self.run_batch(self.new_batch(self.patch_port_patch())), 0)
        self.assertEqual(self.ran_on(), [("c2", "second-q4"), ("c1", BRAIN), ("c3", BRAIN)])
        self.assertEqual(self.loads(), [BRAIN])

    def test_a_job_of_claude_keeps_its_place(self):
        """Its session runs on no local model: with nothing loaded, or another model, the order of the jobs is what it was."""
        for loaded in (None, "other-q8"):
            with self.subTest(loaded=loaded):
                self.made.clear()
                self.engine.state = {"state": "ready", "model_id": loaded, "engine": "strata-q4"} if loaded else {"state": "stopped", "model_id": None}
                jobs_ = [self.make()["id"], self.make(drivers=["claude"])["id"], self.make("port", change=test_code.PortTest.CONFLICT)["id"]]
                self.assertEqual(self.run_batch(self.new_batch(jobs_)), 0)
                self.assertEqual([(code_id, driver) for code_id, driver, _mode in self.made], list(zip(jobs_, ("local", "claude", "local"))))

    def test_a_batch_with_a_brain_loads_that_one(self):
        """The exams of a model that is not the brain: every session of the batch is its, whatever the configuration names, and the options of the brain are not for it."""
        self.installed("third-q4")
        self.write_config(overgear={"local_models": {"port": "second-q4"}, "brain_options": dict(OPTIONS)})
        batch_id = batch.new(self.patch_port_patch(), [], 60, 0, brain="third-q4")
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.ran_on(), [("c1", "third-q4"), ("c2", "third-q4"), ("c3", "third-q4")])
        self.assertEqual((self.loads(), self.engine.starts), (["third-q4"], []))

    def test_a_kind_whose_model_was_deleted_runs_on_the_brain_and_the_batch_goes_on(self):
        jobs_ = self.patch_port_patch()
        batch_id = self.new_batch(jobs_)
        os.unlink(os.path.join(self.scratch, "models", "second-q4.gguf"))
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual((self.ran_on(), self.loads()), ([(each, BRAIN) for each in jobs_], [BRAIN]))

    def test_local_models_that_are_none_refuse_the_run_before_it_starts(self):
        """A night's batch built the base and took the card for its checks, and ended at its first brain turn."""
        batch_id = self.new_batch([self.make(checks_=[self.gpu_check()])["id"]])
        for bad, why in (({"ports": "second-q4"}, "names the unknown kind 'ports'"), ("second-q4", "not an object that maps a kind to a model id")):
            with self.subTest(bad=bad):
                self.write_config(overgear={"local_models": bad})
                with self.assertRaisesRegex(drivers.DriverError, "local_models.* " + why):
                    self.run_batch(batch_id)
                self.assertEqual((self.data(batch_id)["state"], self.data(batch_id)["turns"], self.states("c1"), self.made, self.engine.calls), ("new", [], ["new"], [], []))


class BrainOptionsTest(PauseBase):
    """`config["overgear"]["brain_options"]`: the batch starts the brain with options of its own (`POST /api/engine/start`) instead of asking for it with a
    `/v1` request, which the launcher answers with its own options. What a brain turn had loaded, in either way, is stopped when the turn ends."""

    def setUp(self):
        super().setUp()
        self.write_config(overgear={"brain_options": dict(OPTIONS)})
        self.seen: list = []  # (the model, the options) the engine runs with when a session starts
        self.start = {"model_id": BRAIN, "options": OPTIONS}

    def watching(self, then="edit"):
        """A `mode` of `driven` that notes what the engine runs with as the session starts."""
        def mode(code_id, driver):
            self.seen.append((self.engine.state["model_id"], self.engine.options))
            return then(code_id, driver) if callable(then) else then
        return mode

    def stops_and_starts(self) -> list:
        return self.engine.asked("/api/engine/start", "/api/engine/stop")

    def test_brain_turn_uses_brain_options(self):
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job]), mode=self.watching()), 0)
        self.assertEqual(self.states(job), ["passed"])
        self.assertEqual(self.engine.starts, [self.start])  # the model and the options, and no engine: the launcher chooses it
        self.assertEqual(self.seen, [(BRAIN, OPTIONS)])  # the session ran on a brain that had them
        self.assertEqual(self.engine.asked("/v1/chat/completions"), [])  # not asked for by a request: that would load it with the launcher's own options
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])

    def test_the_brain_is_started_once_for_the_attempts_that_follow(self):
        jobs_ = [self.make()["id"] for _ in range(2)]
        self.assertEqual(self.run_batch(self.new_batch(jobs_), mode=self.watching()), 0)
        self.assertEqual(self.states(*jobs_), ["passed", "passed"])
        self.assertEqual(self.seen, [(BRAIN, OPTIONS)] * 2)
        self.assertEqual(self.engine.starts, [self.start])  # the second attempt finds the brain it started: it is still the ready model

    def test_the_brain_is_stopped_at_the_end_of_the_turn(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.data(batch_id)["state"], "done")
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"])
        self.assertEqual((self.engine.state["state"], self.engine.options), ("stopped", None))  # the engine is down when the run is over
        self.assertIn("the brain %s that the batch had loaded is stopped: the card is free for whoever has the GPU lock next" % BRAIN, self.diario())

    def test_a_budget_that_is_used_stops_the_brain_and_the_next_run_starts_it_again(self):
        jobs_ = [self.make()["id"] for _ in range(3)]
        batch_id = self.new_batch(jobs_, budget=15)
        self.assertEqual(self.run_batch(batch_id, seconds=600), batch.STOPPED_CODE)
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"])
        self.assertEqual(self.engine.state["state"], "stopped")
        self.assertEqual(self.run_batch(batch_id, seconds=600), 0)
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"] * 2)

    def test_an_error_stops_the_brain_too(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with mock.patch.object(code, "attempt", side_effect=code.CodeError("git cannot read the repository")):
            with self.assertRaisesRegex(code.CodeError, "git cannot read"):
                self.run_batch(batch_id)
        self.assertEqual(self.data(batch_id)["state"], "stopped")
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"])  # the brain was loaded for the attempt that failed
        self.assertEqual(self.engine.state["state"], "stopped")

    def test_a_sigterm_stops_the_brain_too(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with mock.patch.object(code, "attempt", side_effect=SystemExit(jobs.TERM_CODE)):
            with self.assertRaises(SystemExit):
                self.run_batch(batch_id)
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"])

    def test_a_pause_stops_the_brain_and_resume_starts_it_again(self):
        job = self.ready()
        batch_id = self.new_batch([job["id"]])
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        self.pause_when(hang_pids, words=2)  # the user pauses while the session works
        self.assertEqual(self.run_real(batch_id), batch.PAUSED_CODE)
        self.assertStopped(self.pids(hang_pids))
        self.assertEqual(self.data(batch_id)["state"], "paused")
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"])
        self.assertEqual((self.engine.state["state"], self.engine.options), ("stopped", None))  # the GPU is the user's again, with no engine of the batch's on it
        os.unlink(self.pause_file(batch_id))
        self.mode = "edit"
        self.assertEqual(self.run_real(batch_id), 0)
        self.assertEqual(self.states(job["id"]), ["passed"])
        self.assertEqual(self.engine.starts, [self.start] * 2)  # the resumed run started the brain again, with the options
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"] * 2)

    def test_the_end_of_the_window_stops_the_brain_before_the_batch_waits(self):
        """The batch waits holding nothing, and the user may use the GPU then: a brain that it started is not left running for the hours."""
        self.write_config(overgear={"brain_options": dict(OPTIONS), "window": {"start": "22:00", "end": "23:00"}})
        self.at("22:30")
        job = self.ready()
        batch_id = self.new_batch([job["id"]], budget=600)
        self.nap = 600
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        waiting = []
        self.on_sleep = lambda: waiting.append((self.data(batch_id)["state"], self.engine.state["state"], self.engine.stopped_by_request))
        sessions = []

        def window_ends(pgid):
            self.wait_written(hang_pids, 2)
            self.tick(3600)

        def session(argv, env, cwd, log_path):
            sessions.append((self.engine.state["model_id"], self.engine.options))
            if len(sessions) == 1:  # the window ends while the session works
                return code._run_session([sys.executable, self.driver_script, job["tree"]["dest"], "hang", self.repo, self.checkout], env, cwd, log_path,
                                         on_start=window_ends)
            return self.driven("edit")(argv, env, cwd, log_path)

        self.assertEqual(batch.run(batch_id, self.config, note=self.notes.append, runner=session), 0)
        self.assertEqual(waiting[0], ("waiting", "stopped", 1))  # the first look at the clock outside the window: the brain is already down
        self.assertEqual(sessions, [(BRAIN, OPTIONS)] * 2)  # and the session of the next window ran on a brain that was started again, with the options
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"] * 2)  # the second stop is the end of the run
        self.assertIn("the window 22:00 to 23:00 has ended", self.diario())

    def test_the_runners_own_look_at_the_window_stops_the_brain_before_the_batch_waits(self):
        """A unit that ends after the window has closed is not stopped by the watcher (the runner looks at the window itself): the batch begins to wait at the top
        of its loop, and the brain that it started is stopped there, not left running for the hours of the wait."""
        self.write_config(overgear={"brain_options": dict(OPTIONS), "window": {"start": "22:00", "end": "23:00"}})
        self.at("22:30")
        job = self.make()["id"]
        batch_id = self.new_batch([job], budget=600)
        self.nap = 600
        waiting = []
        self.on_sleep = lambda: waiting.append((self.data(batch_id)["state"], self.engine.state["state"], self.engine.stopped_by_request))
        with mock.patch.object(batch, "PAUSE_POLL_S", 60.0):  # the watcher does not look: only the runner's own check can see the window closed
            self.assertEqual(self.run_batch(batch_id, mode=self.watching(), seconds=3600), 0)  # the session takes the hour that ends the window
        self.assertEqual(self.states(job), ["passed"])
        self.assertEqual(waiting[0], ("waiting", "stopped", 1))
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"])  # the one stop is the one before the wait
        self.assertEqual(self.data(batch_id)["state"], "done")

    def test_brain_options_start_only_the_configured_brain(self):
        """They are the options of `claude_code.model`: the launcher refuses them for another model (`bad_options`), and the batch would stop there. The model of a kind is
        loaded as the launcher's own chat loads it."""
        jobs_ = self.a_patch_and_a_port_on_another_model()
        self.assertEqual(self.run_batch(self.new_batch(jobs_), mode=self.watching()), 0)
        self.assertEqual(self.states(*jobs_), ["passed", "passed"])
        self.assertEqual(self.seen, [(BRAIN, OPTIONS), ("second-q4", None)])
        self.assertEqual(self.engine.starts, [self.start])
        self.assertEqual((self.stops_and_starts(), self.engine.state["state"]), (["/api/engine/start", "/api/engine/stop"], "stopped"))  # the port's model took the place of the brain: the one stop is of that

    def test_with_nothing_loaded_the_brain_is_started_with_its_options_before_the_model_of_a_kind(self):
        """The other way round the launcher would load the brain over the other model, with its own options, for the whole turn."""
        patch, port = self.a_patch_and_a_port_on_another_model()
        asked = self.make(drivers=["claude"])["id"]
        self.assertEqual(self.run_batch(self.new_batch([port, asked, patch]), mode=self.watching()), 0)
        self.assertEqual([code_id for code_id, _driver, _mode in self.made], [patch, port, asked])
        self.assertEqual(self.seen, [(BRAIN, OPTIONS), ("second-q4", None), ("second-q4", None)])  # the session of `claude` runs on neither
        self.assertEqual(self.engine.starts, [self.start])
        self.assertNotIn("were not applied", self.diario())

    def test_a_model_that_the_batch_had_loaded_for_a_kind_is_not_called_somebody_elses(self):
        """The second attempts are made in the same turn when the checks need no GPU, and begin with the model that the turn had loaded for the port."""
        jobs_ = self.a_patch_and_a_port_on_another_model(checks_=[self.check("five", True), {**self.twice(), "gpu": False}])
        self.assertEqual(self.run_batch(self.new_batch(jobs_), mode=self.watching()), 0)
        self.assertEqual([turn["kind"] for turn in self.data()["turns"]], ["brain"])
        self.assertEqual(self.seen, [(BRAIN, OPTIONS), ("second-q4", None), ("second-q4", None), (BRAIN, None)])
        self.assertIn("the model second-q4 is loaded, which this batch asked the launcher for: the brain %s is loaded through the launcher's own switch, with the launcher's options, and "
                      "`brain_options` were not applied" % BRAIN, self.diario())
        self.assertNotIn("the batch did not start it", self.diario())

    def test_the_model_of_a_kind_that_is_up_in_the_next_brain_turn_is_somebody_elses(self):
        """The same model, when it is up in the next brain turn, was loaded by the user's chat."""
        def owner(code_id, driver):
            if len(self.seen) == 2:  # the port's first session: the GPU turn after it lets the user's chat in when it ends
                self.engine.leaves = "second-q4"
            return "edit"

        jobs_ = self.a_patch_and_a_port_on_another_model(checks_=[self.gpu_check(), self.twice()])
        self.assertEqual(self.run_batch(self.new_batch(jobs_), mode=self.watching(owner)), 0)
        self.assertEqual([turn["kind"] for turn in self.data()["turns"]], ["gpu", "brain", "gpu", "brain", "gpu"])
        self.assertEqual(self.seen, [(BRAIN, OPTIONS), ("second-q4", None), ("second-q4", None), (BRAIN, None)])
        self.assertIn("the model second-q4 is loaded, and the batch did not start it: ", self.diario())

    def test_the_model_of_a_kind_that_is_up_again_after_the_brain_took_its_place_is_somebody_elses(self):
        jobs_ = self.a_patch_and_a_port_on_another_model()
        run = batch._Run(batch.Batch.open(self.new_batch(jobs_)), self.config, "/", self.notes.append, None)
        run.load_brain({"kind": "port", "attempts": []})
        run.load_brain({"kind": "patch", "attempts": []})
        self.assertIn("the model second-q4 is loaded, which this batch asked the launcher for: ", self.diario())
        self.engine.state, run.unapplied = {"state": "ready", "model_id": "second-q4", "engine": "strata-q4"}, False  # the user's chat, and the next brain turn
        run.load_brain({"kind": "patch", "attempts": []})
        self.assertIn("the model second-q4 is loaded, and the batch did not start it: ", self.diario())

    def test_a_brain_that_the_owner_loads_after_the_model_of_a_kind_is_not_stopped(self):
        """The brain that the batch started is gone when the launcher loads the model of another kind. The same brain, loaded after that by the user's chat, is the user's."""
        def owner(code_id, driver):
            if len(self.seen) == 2:  # the port's session
                self.engine.state, self.engine.options = {"state": "ready", "model_id": BRAIN, "engine": "strata-q4"}, None
            return "edit"

        self.assertEqual(self.run_batch(self.new_batch(self.a_patch_and_a_port_on_another_model()), mode=self.watching(owner)), 0)
        self.assertEqual((self.engine.stopped_by_request, self.engine.state["model_id"]), (0, BRAIN))

    def a_patch_and_a_port_on_another_model(self, **fields) -> list:
        self.installed("second-q4")
        self.write_config(overgear={"brain_options": dict(OPTIONS), "local_models": {"port": "second-q4"}})
        return [self.make(**fields)["id"], self.make("port", change=test_code.PortTest.CONFLICT, **fields)["id"]]

    def test_without_brain_options_the_brain_is_loaded_by_a_request_and_stopped_too(self):
        self.write_config()
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job]), mode=self.watching()), 0)
        self.assertEqual(self.engine.asked("/v1/chat/completions"), ["/v1/chat/completions"])
        self.assertEqual(self.stops_and_starts(), ["/api/engine/stop"])
        self.assertEqual((self.engine.state["state"], self.seen), ("stopped", [(BRAIN, None)]))

    def test_an_empty_object_is_no_options_of_its_own(self):
        self.write_config(overgear={"brain_options": {}})
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job]), mode=self.watching()), 0)
        self.assertEqual((self.engine.asked("/v1/chat/completions"), self.stops_and_starts(), self.engine.state["state"]),
                         (["/v1/chat/completions"], ["/api/engine/stop"], "stopped"))

    def test_options_that_are_not_an_object_refuse_the_run_before_it_starts(self):
        self.write_config(overgear={"brain_options": "dflash2"})
        batch_id = self.new_batch([self.make()["id"]])
        with self.assertRaisesRegex(drivers.DriverError, r'brain_options.* must be an object'):
            self.run_batch(batch_id)
        self.assertEqual((self.data(batch_id)["state"], self.data(batch_id)["turns"], self.made, self.engine.calls), ("new", [], [], []))

    def test_a_run_that_started_no_brain_stops_none(self):
        job = self.make(drivers=["claude"])["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual((self.states(job), code.load(job)["drivers_used"]), (["passed"], {"claude": 1}))
        self.assertEqual(self.engine.calls, [])  # a `claude` attempt needs no engine: nothing was started, and nothing is stopped at the end

    def test_a_brain_that_is_up_and_that_the_batch_did_not_start_is_used_as_it_is(self):
        """The user's chat (or a run that was killed) left the brain loaded: the launcher does not say with which options, and the batch stops no engine that
        it did not start. The sessions use it as it is, with the launcher's options, and the journal says once that `brain_options` were not applied."""
        self.engine.state = {"state": "ready", "model_id": BRAIN, "engine": "strata-q4"}
        jobs_ = [self.make()["id"] for _ in range(2)]
        batch_id = self.new_batch(jobs_)
        self.assertEqual(self.run_batch(batch_id, mode=self.watching()), 0)
        self.assertEqual(self.states(*jobs_), ["passed", "passed"])
        self.assertEqual(self.seen, [(BRAIN, None)] * 2)  # the engine that the user started, with the launcher's options
        self.assertEqual(self.stops_and_starts(), [])  # nothing is started and nothing is stopped, at the start or at the end
        self.assertEqual(self.engine.stopped_by_request, 0)
        self.assertEqual(self.engine.state["state"], "ready")  # the user's brain is still up when the run ends
        self.assertEqual(self.diario().count("`brain_options` were not applied"), 1)
        self.assertIn("the brain %s is already loaded and the batch did not start it: `brain_options` were not applied" % BRAIN, self.diario())

    def test_a_brain_that_is_starting_and_that_the_batch_did_not_start_is_used_as_it_is(self):
        self.engine.state = {"state": "starting", "model_id": BRAIN, "engine": "strata-q4"}
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job])), 0)
        self.assertEqual((self.stops_and_starts(), self.engine.state["state"]), ([], "starting"))

    def test_another_model_that_is_ready_is_replaced_through_the_launchers_own_switch(self):
        """Another model that is up is not waited for, and the batch does not stop it itself: the launcher's `/v1` switch replaces it by the brain, with the launcher's options, and that brain is stopped at the end of the
        turn. The journal says once in the brain turn that `brain_options` were not applied."""
        self.engine.state = {"state": "ready", "model_id": "other-q8", "engine": "strata-q4"}
        jobs_ = [self.make()["id"] for _ in range(2)]
        batch_id = self.new_batch(jobs_)
        self.assertEqual(self.run_batch(batch_id, mode=self.watching()), 0)
        self.assertEqual(self.states(*jobs_), ["passed", "passed"])
        self.assertEqual((self.engine.refused_starts, self.engine.starts), (0, []))  # no start was asked, and none refused
        self.assertEqual(self.engine.asked("/v1/chat/completions"), ["/v1/chat/completions"])  # one switch: the second attempt finds the brain it loaded
        self.assertEqual(self.seen, [(BRAIN, None)] * 2)  # the sessions ran on the brain with the launcher's options
        self.assertEqual((self.stops_and_starts(), self.engine.state["state"]), (["/api/engine/stop"], "stopped"))
        self.assertEqual(self.diario().count("`brain_options` were not applied"), 1)
        self.assertIn("the model other-q8 is loaded, and the batch did not start it: the brain %s is loaded through the launcher's own switch" % BRAIN, self.diario())

    def test_another_model_that_is_loaded_while_the_start_is_refused_is_replaced_through_the_launchers_switch_too(self):
        """The engine is stopping when the batch asks, and the user's chat loads another model before the stop is over: the refused start does not wait
        for the whole of `load_wait_s` for a model that the user may keep up, it goes the launcher's own way as soon as it sees that model."""
        self.engine.state = {"state": "stopping", "model_id": BRAIN, "engine": "strata-q4"}
        self.engine.on_busy = lambda: self.engine.state.update(state="ready", model_id="other-q8") if self.engine.refused_starts == 2 else None
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job]), mode=self.watching()), 0)
        self.assertEqual((self.engine.refused_starts, self.engine.starts, self.engine.stopped_by_request), (2, [], 1))
        self.assertEqual(self.engine.asked("/v1/chat/completions"), ["/v1/chat/completions"])
        self.assertEqual(self.seen, [(BRAIN, None)])
        self.assertEqual(self.diario().count("`brain_options` were not applied"), 1)

    def test_the_next_brain_turn_starts_the_brain_with_the_options_again(self):
        """The brain that the launcher loaded over another model is stopped at the end of the turn; the next brain turn has nothing up and starts the brain with `brain_options`, and says nothing of them, since they
        are applied."""
        twice = self.twice()
        job = self.make(checks_=[self.gpu_check(), twice])["id"]
        batch_id = self.new_batch([job])
        self.engine.leaves = "other-q8"  # the user's chat loads it when the first GPU turn releases the GPU, and only then
        self.assertEqual(self.run_batch(batch_id, mode=self.watching()), 0)
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu", "brain", "gpu", "brain", "gpu"])
        self.assertEqual(self.seen, [(BRAIN, None), (BRAIN, OPTIONS)])
        self.assertEqual(self.engine.starts, [self.start])  # the second brain turn's start; the first turn's brain was the launcher's
        self.assertEqual(self.engine.asked("/v1/chat/completions"), ["/v1/chat/completions"])
        self.assertEqual(self.diario().count("`brain_options` were not applied"), 1)
        self.assertEqual(self.stops_and_starts(), ["/api/engine/stop", "/api/engine/start", "/api/engine/stop"])

    def test_each_brain_turn_starts_the_brain_and_stops_it(self):
        twice = self.twice()
        job = self.make(checks_=[self.gpu_check(), twice])["id"]
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id, mode=self.watching()), 0)
        self.assertEqual([turn["kind"] for turn in self.data(batch_id)["turns"]], ["gpu", "brain", "gpu", "brain", "gpu"])
        self.assertEqual(self.seen, [(BRAIN, OPTIONS)] * 2)
        self.assertEqual(self.engine.starts, [self.start] * 2)
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"] * 2)
        self.assertEqual(self.engine.state["state"], "stopped")

    def test_a_brain_that_the_launcher_loaded_after_the_last_gpu_turn_is_not_the_batchs_to_stop_at_the_end(self):
        """The user's chat, whose requests waited for the hold, loads the model again when the hold is released, with the launcher's options: it is not the
        brain that the batch started, and the end leaves it up."""
        twice = self.twice()
        job = self.make(checks_=[self.gpu_check(), twice])["id"]
        batch_id = self.new_batch([job])

        def second_session_then_the_owner(code_id, driver):
            if len(self.seen) == 2:  # the second session: the hold that follows it is the last one, and its release finds the user's chat waiting
                self.engine.restarts = True
            return "edit"

        self.assertEqual(self.run_batch(batch_id, mode=self.watching(second_session_then_the_owner)), 0)
        self.assertEqual(self.engine.starts, [self.start] * 2)
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"] * 2)  # no stop at the end of the run
        self.assertEqual((self.engine.state["state"], self.engine.options), ("ready", None))  # the user's chat is still up with its own options

    def test_a_start_that_the_launcher_refuses_stops_the_batch_with_its_words_and_stops_nothing(self):
        self.engine.refuse_start = (400, "bad_options", "drafter dflash2 cannot run for this model: no DFlash2 drafter was found")
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with self.assertRaisesRegex(batch.BatchError, r'the brain %s could not be started with {"drafter": "dflash2"} for the attempts of batch b1: '
                                                      r'launcher answered 400 bad_options: drafter dflash2 cannot run' % BRAIN):
            self.run_batch(batch_id)
        data = self.data(batch_id)
        self.assertEqual((data["state"], self.states(job), self.made), ("stopped", ["ready"], []))
        self.assertIn("could not be started", data["why"])
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start"])  # no engine of the batch's was there: nothing to stop
        self.engine.refuse_start = None  # the drafter is there now
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.states(job), ["passed"])

    def test_a_brain_that_its_options_do_not_start_gives_its_turn_to_a_model_that_has_none(self):
        self.installed("second-q4")
        self.checked("second-q4")
        self.does_not_start(BRAIN)
        job = self.make()["id"]
        self.assertEqual(self.run_batch(self.new_batch([job]), mode=self.watching()), 0)
        self.assertEqual((self.states(job), self.seen, self.loads()), (["passed"], [("second-q4", None)], ["second-q4"]))
        self.assertEqual((self.engine.starts, self.stops_and_starts()), ([], ["/api/engine/start", "/api/engine/stop"]))  # the stop is of the model that took the turn
        self.assertIn("the brain %s could not be started with " % BRAIN, self.diario())

    def test_a_start_that_another_command_stopped_is_no_fault_of_the_brain(self):
        """A reservation waits for the end of a load that a request asked for, but not for that of a start."""
        self.installed("second-q4")
        self.checked("second-q4")
        self.engine.cut = True
        job = self.make()["id"]
        with self.assertRaisesRegex(batch.BatchError, "^the brain %s could not be started with [^;]* launch_failed: %s did not load: the engine is stopped$" % (BRAIN, BRAIN)):
            self.run_batch(self.new_batch([job]))
        self.assertEqual((self.data()["state"], self.states(job), self.loads(), self.made), ("stopped", ["ready"], [], []))

    def test_a_start_that_is_accepted_and_does_not_get_ready_is_the_batchs_to_stop(self):
        """Ownership begins when the launcher accepts the start: an engine that it began and that is not ready in time is the batch's, and the run that ends
        `stopped` on the timeout stops it."""
        self.write_config(overgear={"brain_options": dict(OPTIONS)}, engine_start_timeout_s=0.3)
        self.engine.stuck = True
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        with mock.patch.object(launcher, "LOAD_MARGIN_S", 0.0):
            with self.assertRaisesRegex(batch.BatchError, r"the brain %s could not be started with .*engine_timeout" % BRAIN):
                self.run_batch(batch_id)
        self.assertEqual((self.data(batch_id)["state"], self.states(job), self.made), ("stopped", ["ready"], []))
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start", "/api/engine/stop"])
        self.assertEqual(self.engine.state["state"], "stopped")

    def test_a_pause_while_the_start_is_refused_stops_no_engine_that_the_batch_did_not_start(self):
        """The launcher refuses the start (the GPU is reserved by another command) and, meanwhile, the user starts the brain: the batch has no engine of its
        own yet, so the pause that ends the run stops nothing."""
        self.engine.refuse_start = (409, "gpu_reserved", "the GPU is reserved by overgear: series s1")

        def the_owner_starts_it_and_pauses(*_):
            if self.engine.refused_starts == 2:
                self.engine.state = {"state": "ready", "model_id": BRAIN, "engine": "strata-q4"}
                batch.pause("b1")

        self.engine.on_busy = the_owner_starts_it_and_pauses
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), batch.PAUSED_CODE)
        self.assertEqual(self.data(batch_id)["state"], "paused")
        self.assertEqual((self.engine.starts, self.engine.stopped_by_request, self.engine.state["state"]), ([], 0, "ready"))  # the user's brain is up

    def test_a_stop_that_fails_is_said_and_the_run_ends_as_it_did(self):
        self.engine.refuse_stop = (500, "stop_failed", "the engine's group did not end")
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        self.assertEqual(self.run_batch(batch_id), 0)
        self.assertEqual(self.data(batch_id)["state"], "done")
        self.assertRegex(self.diario(), r"\n%s could not be stopped \(launcher answered 500 stop_failed: the engine's group did not end\): "
                                        r"it stays on the card until someone stops it" % BRAIN)
        self.assertEqual(self.engine.state["state"], "ready")

    def test_a_brain_that_the_launcher_no_longer_runs_is_not_stopped(self):
        """The engine went down by itself (a crash, the user's stop) while the batch was done with it: there is nothing of the batch's to stop."""
        job = self.make()["id"]
        batch_id = self.new_batch([job])

        def goes_down(code_id, driver):
            self.engine.state = {"state": "stopped", "model_id": None}
            return "edit"

        self.assertEqual(self.run_batch(batch_id, mode=goes_down), 0)
        self.assertEqual(self.stops_and_starts(), ["/api/engine/start"])


class DetachedTest(BatchBase):
    """The runner as the job `batch run` starts: a process of its own, with the short waits of fast.py and the fake engine checkout of the test."""

    def setUp(self):
        super().setUp()
        family = trees.FAMILIES["fake"]
        os.environ["PYTHONPATH"] = JOB_ENV
        os.environ["OVERGEAR_TEST_FAMILIES"] = json.dumps({"fake": {"checkout": family.checkout, "build_script": family.build_script,
                                                                    "patch_dir": family.patch_dir}})
        self.job_ids: list = []

    def submit(self, batch_id: str) -> str:
        found = batch.Batch.open(batch_id)
        job_id = jobs.submit(found, ["batch", "run", batch_id, "--here"])
        self.job_ids.append((found, job_id))
        self.addCleanup(self.kill, found, job_id)
        return job_id

    def job_file(self, found, job_id: str) -> dict:
        with open(os.path.join(found.dir, "jobs", job_id + ".json"), encoding="utf-8") as stream:
            return json.load(stream)

    def kill(self, found, job_id: str) -> None:
        try:
            pgid = self.job_file(found, job_id)["pgid"]
            os.killpg(pgid, signal.SIGTERM)
            fast.until(lambda: not gate.alive(pgid))
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, TypeError, FileNotFoundError):
            pass

    def wait(self, batch_id: str, job_id: str) -> tuple:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = jobs.wait(batch.Batch.open(batch_id).named(), job_id, fast.HANG_S / 60, command="batch wait")
        return result, out.getvalue()

    def test_sigterm_releases_and_run_resumes(self):
        """A real job, killed with SIGTERM while its check runs inside the turn: the reservation is released, the lock is free, the job file says 143, and
        the next job of the same batch finishes it."""
        marker = os.path.join(self.scratch, "first-run")
        started = os.path.join(self.scratch, "started")
        slow = "if [ -e '%s' ]; then grep -q five {tree}/src/core.c; exit $?; fi; touch '%s' '%s'; sleep %d" % (marker, marker, started, fast.LIVES_S)
        job = self.ready(checks_=[self.gpu_check(argv=["sh", "-c", slow])])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        batch_id = self.new_batch([job["id"]])
        first = self.submit(batch_id)
        self.assertTrue(fast.until(lambda: os.path.exists(started)), "the check did not start: " + self.wait_log(batch_id, first))
        self.assertEqual((self.engine.holder, self.lock_is_free()), ("r1", False))  # the turn holds both
        found = batch.Batch.open(batch_id)
        os.killpg(self.job_file(found, first)["pgid"], signal.SIGTERM)
        code_, text = self.wait(batch_id, first)
        self.assertEqual(code_, jobs.TERM_CODE, text)
        self.assertEqual(self.engine.asked("/api/gpu/release"), ["/api/gpu/release"])
        self.assertIsNone(self.engine.holder)
        self.assertTrue(self.lock_is_free())
        self.assertEqual((self.data(batch_id)["state"], self.states(job["id"])), ("stopped", ["built"]))
        second = self.submit(batch_id)
        self.assertEqual(second, "j2")
        code_, text = self.wait(batch_id, second)
        self.assertEqual(code_, 0, text)
        self.assertEqual((self.states(job["id"]), self.data(batch_id)["state"]), (["passed"], "done"))
        self.assertIn("batch b1: done: 1 passed", text)

    def test_pause_stops_the_job_and_resume_finishes_the_batch(self):
        """A real job, paused while its check runs inside the turn: the job ends with the pause's exit code, the reservation and the lock are let go and the
        check's group is stopped; `batch resume` starts the next job, which finishes the batch."""
        marker = os.path.join(self.scratch, "first-run")
        started = os.path.join(self.scratch, "started")
        slow = "if [ -e '%s' ]; then grep -q five {tree}/src/core.c; exit $?; fi; touch '%s' '%s'; sleep %d" % (marker, marker, started, fast.LIVES_S)
        job = self.ready(checks_=[self.gpu_check(argv=["sh", "-c", slow])])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        batch_id = self.new_batch([job["id"]])
        first = self.submit(batch_id)
        self.assertTrue(fast.until(lambda: os.path.exists(started)), "the check did not start: " + self.wait_log(batch_id, first))
        batch.pause(batch_id)
        code_, text = self.wait(batch_id, first)
        self.assertEqual(code_, batch.PAUSED_CODE, text)
        self.assertIn("next: scripts/overgear batch resume b1", text)
        self.assertEqual(self.engine.asked("/api/gpu/release"), ["/api/gpu/release"])
        self.assertIsNone(self.engine.holder)
        self.assertTrue(self.lock_is_free())
        self.assertEqual((self.data(batch_id)["state"], self.states(job["id"])), ("paused", ["built"]))
        found = batch.Batch.open(batch_id)
        second = batch.resume(batch_id)
        self.addCleanup(self.kill, found, second)
        self.assertEqual(second, "j2")
        code_, text = self.wait(batch_id, second)
        self.assertEqual(code_, 0, text)
        self.assertEqual((self.states(job["id"]), self.data(batch_id)["state"]), (["passed"], "done"))

    def wait_log(self, batch_id: str, job_id: str) -> str:
        try:
            return read(os.path.join(self.lab, "batches", batch_id, "jobs"), job_id + ".log")
        except OSError:
            return ""


class CommandTest(BatchBase):
    def cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code_ = cli.main(list(argv))
        return code_, out.getvalue(), err.getvalue()

    def test_new_run_here_and_show(self):
        job = self.make()["id"]
        code_, out, _ = self.cli("batch", "new", "--codes", job, "--budget-minutes", "30")
        self.assertEqual(code_, 0)
        self.assertIn("batch b1 made: %s" % os.path.join(self.lab, "batches", "b1"), out)
        self.assertIn("next: scripts/overgear batch run b1", out)
        self.assertEqual(self.data()["budget_minutes"], 30)
        code_, out, _ = self.cli("batch", "show", "b1")
        self.assertEqual(code_, 0)
        self.assertIn("b1: new", out)
        self.assertIn("job c1: new", out)
        with mock.patch.object(batch, "run", return_value=0) as run:
            code_, out, _ = self.cli("batch", "run", "b1", "--here")
        self.assertEqual((code_, run.call_args.args[0]), (0, "b1"))
        self.assertIn("next: scripts/overgear batch show b1", out)

    def looped(self, state: str | None = None) -> str:
        """A job that a loop of the campaign `exam-brain` made for a finding of a decode step."""
        campaign = self.campaign()
        job = self.make(label="improve-exam-brain-card-kernels-r1")
        if state:
            code.set_state(job, state)
        arm = arms.ArmSpec(name="start", model_id=BRAIN, engine="strata-q4", options={"max_context": 1}, extra_argv=[], env={}, workloads=["u2"])
        doc = improve.fresh("exam-brain", arm, "a test", ["u2", "u5"])
        doc["rounds"] = [{"plan": [{"job": job["id"], "reading": False}]}]
        os.makedirs(os.path.join(campaign.dir, "improve"))
        fsio.write_json(os.path.join(campaign.dir, "improve", "IMPROVE.json"), doc)
        return job["id"]

    def test_new_gives_each_job_of_a_loop_its_series(self):
        job, other = self.looped(), self.make()["id"]
        code_, out, err = self.cli("batch", "new", "--codes", "%s,%s" % (job, other))
        self.assertEqual((code_, err), (0, ""))
        self.assertIn("speed: %s on exam-brain, series speed-%s (u2 u5)\n" % (job, job), out)
        self.assertIn("no speed: no loop made %s\n" % other, out)
        self.assertEqual(self.data()["speed"], [{**improve.speed_of(job), "state": "waiting", "why": None}])
        write(os.path.join(paths.campaign_root(), "exam-brain", "improve"), "IMPROVE.json", "{")
        code_, _, err = self.cli("batch", "new", "--codes", job)
        self.assertEqual(code_, 1)
        self.assertRegex(err, "^overgear: cannot read .*IMPROVE.json")

    def test_a_passed_job_gets_its_series_at_once(self):
        job = self.looped("passed")
        self.cli("batch", "new", "--codes", job)
        ran = []
        with mock.patch.object(series, "run", side_effect=lambda campaign, sid, *args, **kwargs: ran.append(sid) or {}):
            self.assertEqual(self.run_batch("b1"), 0)
        self.assertEqual((ran, self.made, self.data()["speed"][0]["state"]), (["speed-" + job], [], "done"))

    def test_run_hands_its_minutes_to_the_job_and_to_the_run(self):
        self.make()
        self.cli("batch", "new", "--codes", "c1")
        with mock.patch.object(jobs, "submit", return_value="j1") as submit, mock.patch.object(jobs, "announce"):
            self.assertEqual(self.cli("batch", "run", "b1", "--budget-minutes", "30")[0], 0)
            self.assertEqual(submit.call_args.args[1], ["batch", "run", "b1", "--here", "--budget-minutes", "30"])
            submit.reset_mock()
            code_, _, err = self.cli("batch", "run", "b1", "--budget-minutes", "0")
            self.assertEqual((code_, submit.called), (1, False))
            self.assertRegex(err, "^overgear: .*whole number of minutes")
        with mock.patch.object(batch, "run", return_value=0) as run:
            self.cli("batch", "run", "b1", "--here", "--budget-minutes", "30")
        self.assertEqual(run.call_args.kwargs["budget_minutes"], 30)

    def test_a_stopped_run_says_to_run_again(self):
        self.make()
        self.cli("batch", "new", "--codes", "c1")
        with mock.patch.object(batch, "run", return_value=batch.STOPPED_CODE):
            code_, out, _ = self.cli("batch", "run", "b1", "--here")
        self.assertEqual(code_, batch.STOPPED_CODE)
        self.assertIn("next: scripts/overgear batch run b1", out)

    def test_run_without_here_starts_a_job_and_says_how_to_wait_for_it(self):
        self.make()
        self.cli("batch", "new", "--codes", "c1")
        with mock.patch.object(jobs, "submit", return_value="j1") as submit, mock.patch.object(jobs, "announce") as announce:
            code_, _, _ = self.cli("batch", "run", "b1")
        self.assertEqual(code_, 0)
        self.assertEqual(submit.call_args.args[1], ["batch", "run", "b1", "--here"])
        self.assertEqual((announce.call_args.args[0].state["slug"], announce.call_args.args[1], announce.call_args.kwargs), ("b1", "j1", {"command": "batch wait"}))

    def test_pause_and_resume(self):
        self.make()
        self.cli("batch", "new", "--codes", "c1")
        code_, out, _ = self.cli("batch", "pause", "b1")
        self.assertEqual(code_, 0)
        self.assertIn("batch b1: pause requested", out)
        self.assertIn("next: scripts/overgear batch show b1", out)
        self.assertTrue(os.path.isfile(os.path.join(self.lab, "batches", "b1", batch.PAUSE_FILE)))
        with mock.patch.object(jobs, "submit", return_value="j1") as submit, mock.patch.object(jobs, "announce") as announce:
            code_, _, _ = self.cli("batch", "resume", "b1")
        self.assertEqual(code_, 0)
        self.assertEqual(submit.call_args.args[1], ["batch", "run", "b1", "--here"])
        self.assertEqual((announce.call_args.args[0].state["slug"], announce.call_args.args[1], announce.call_args.kwargs), ("b1", "j1", {"command": "batch wait"}))
        self.assertFalse(os.path.exists(os.path.join(self.lab, "batches", "b1", batch.PAUSE_FILE)))

    def test_a_paused_run_says_to_resume(self):
        self.make()
        self.cli("batch", "new", "--codes", "c1")
        with mock.patch.object(batch, "run", return_value=batch.PAUSED_CODE):
            code_, out, _ = self.cli("batch", "run", "b1", "--here")
        self.assertEqual(code_, batch.PAUSED_CODE)
        self.assertIn("next: scripts/overgear batch resume b1", out)

    def test_pause_and_resume_errors_are_one_line(self):
        for argv, pattern in ((("batch", "pause", "b9"), "no batch b9"), (("batch", "resume", "x"), "no batch 'x'")):
            with self.subTest(argv=argv):
                code_, _, err = self.cli(*argv)
                self.assertEqual(code_, 1)
                self.assertRegex(err, "^overgear: .*%s" % pattern)

    def test_show_says_how_long_the_batch_waited_for_its_window(self):
        job = self.make()["id"]
        batch_id = self.new_batch([job])
        code_, out, _ = self.cli("batch", "show", batch_id)
        self.assertNotIn("waited", out)
        self.window("22:00", "23:00")
        self.at("21:30")
        self.nap = 60
        self.assertEqual(self.run_batch(batch_id), 0)
        code_, out, _ = self.cli("batch", "show", batch_id)
        self.assertIn("waited for the window: 30 minutes in all", out)

    def test_errors_are_one_line_and_exit_1(self):
        self.make()
        for argv, pattern in ((("batch", "show", "b9"), "no batch b9"), (("batch", "show", "x"), "no batch 'x'"),
                              (("batch", "new", "--codes", "c9"), "no code job c9"),
                              (("batch", "new", "--codes", "c1", "--budget-minutes", "0"), "whole number of minutes"),
                              (("batch", "run", "b9", "--here"), "no batch b9")):
            with self.subTest(argv=argv):
                code_, _, err = self.cli(*argv)
                self.assertEqual(code_, 1)
                self.assertRegex(err, "^overgear: .*%s" % pattern)
        self.assertFalse(os.path.exists(os.path.join(self.lab, "batches")))

    def test_show_lists_jobs_series_and_turns(self):
        job = self.make()["id"]
        self.campaign()
        entry = self.speed_entry(job)
        batch_id = self.new_batch([job], [entry])
        code_, out, _ = self.cli("batch", "show", batch_id)
        self.assertIn("series exam-x1 of exam-brain, for job c1: waiting", out)
        self.assertIn("turns: none", out)
        with mock.patch.object(series, "run", return_value={}):
            self.run_batch(batch_id)
        code_, out, _ = self.cli("batch", "show", batch_id)
        self.assertEqual(code_, 0)
        for line in ("b1: done", "budget: 60 minutes per run; Claude has made 0 of 2 attempts", "job c1: passed", "series exam-x1 of exam-brain, for job c1: done",
                     "turns: brain gpu"):
            self.assertIn(line, out)


if __name__ == "__main__":
    unittest.main()
