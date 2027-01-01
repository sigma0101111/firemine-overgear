"""Tests of A-B-B-A and sweep series: the order, the holds, the verdicts in RESULT, and the resume after an interruption.

The arms run for real against the launcher's fake engine (tests/launcher/fake_engine.py) on the fake sysfs/procfs tree of
test_arms.py; the GPU lock is a temporary file (XDG_CACHE_HOME), the launcher is either nobody (a port nothing listens on) or
the FakeLauncher of test_launcher.py. No GPU, no model and no real launcher is touched.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import datetime
import fcntl
import hashlib
import http.server
import io
import itertools
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
import unittest
from unittest import mock

from firemine import httpd
from overgear import arms, batch, cli, fsio, gate, handoff, jobs, launcher, paths, powerlog, rules, series, seriesresult, stats, workloads
from overgear.campaign import PHASES, Campaign

from . import fast
from .documents import doc, flat
from .test_arms import CONTEXT, PORT_BASE, ArmsBase, unbuilt
from .test_launcher import FakeLauncher, refused_url

AT_ONCE = ("--fake-chunk-delay-s", "0.001")  # for a test that asks nothing of the speeds, and of what is sampled while an arm runs
FAST = ("--fake-chunk-delay-s", "0.01")  # about 100 tok/s from the fake engine
SLOW = ("--fake-chunk-delay-s", "0.05")  # about 20 tok/s
WORDS = ("faster", "slower", "no difference measured")
# What the CPU of an arm looks like while another program works beside it, and what the result says of it.
BURST = {"cores_max": 21.11, "process": [1220298, "ffmpeg"], "process_cores": 9.88, "requests": [54, 54], "confined_max": 0.0, "samples": 152}
BURST_SAYS = "other programs used 21.1 CPU cores while the arm ran, during request 54, the busiest ffmpeg with 9.9 (limit 4)"


def read_json(path: str):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def unused_port() -> int:
    return int(refused_url().rsplit(":", 1)[1])


class SeriesBase(ArmsBase):
    """A campaign "t1" for the model of ArmsBase, a temporary GPU lock and cache, and a launcher that is not there."""

    OVERRIDES = {"runs": 2, "warmup": 0, "w4_runs": 1, "ready_timeout_s": fast.HANG_S}  # the fake engine is ready when the machine has started it

    def setUp(self):
        super().setUp()
        cache = os.path.join(self.root, "cache")
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache})
        patch.start()
        self.addCleanup(patch.stop)
        for module, values in ((series, fast.SERIES), (launcher, fast.LAUNCHER)):
            for name, value in values.items():
                patch = mock.patch.object(module, name, value)
                patch.start()
                self.addCleanup(patch.stop)
        self.c = Campaign.create(paths.campaign_root(), self.model, "Q8_0", CONTEXT, "t1")
        self.c.record_files(self.model_files())  # what the intake of a real campaign does: every arm checks the file against it
        self.cfg = self.series_config()
        # what `firemine.config.load()` reads in a command of its own (the CLI, a detached job): the same fake engine, a launcher
        # address nobody answers at, and never the user's own configuration file
        self.config_file = os.path.join(self.work, "config.json")
        with open(self.config_file, "w", encoding="utf-8") as stream:
            settings = unbuilt(self.work)
            settings["llama"]["llama-vulkan"] = {"server_bin": self.cfg["llama"]["llama-vulkan"]["server_bin"],
                                                 "extra_args": [], "env": {}, "port_base": PORT_BASE}
            json.dump({"data_dir": self.cfg["data_dir"], "state_dir": self.cfg["state_dir"], "port": self.cfg["port"], **settings},
                      stream)
        patch = mock.patch.dict(os.environ, {"FIREMINE_CONFIG": self.config_file})
        patch.start()
        self.addCleanup(patch.stop)
        # a GPU command refuses the model that drives it, known by this variable (`firemine claude` sets it): a shell that runs the
        # tests on a local model must not make them refuse. The patch gives the variable back at the end.
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("ANTHROPIC_MODEL", None)

    def cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def file(self, name: str, mode: str = "r", sid: str = "s1"):
        """The content of a file of the series directory ("rb": its bytes)."""
        with open(os.path.join(self.series_dir(sid), name), mode, **({} if "b" in mode else {"encoding": "utf-8"})) as stream:
            return stream.read()

    def own_id(self) -> str:
        """The registered id of the campaign's own model: what `ANTHROPIC_MODEL` says when that model drives the campaign."""
        return self.model_id

    def series_config(self, *fake_args: str) -> dict:
        """The launcher's configuration with the fake engine as llama-vulkan and a launcher address nobody answers at."""
        config = self.config(self.fake_llama("--fake-chunks", "6", *(fake_args or AT_ONCE)))
        config["port"] = unused_port()
        return config

    def arm(self, name: str, *extra: str, **overrides) -> arms.ArmSpec:
        return self.spec(name=name, extra_argv=list(extra), **overrides)

    def abba(self, old: tuple = (), new: tuple = (), **entry) -> tuple:
        """(arms, compare) of an A-B-B-A: `old` and `new` are the extra arguments of the A and the B engine."""
        return [self.arm("A", *old), self.arm("B", *new)], [{"old": ["A"], "new": ["B"], "workloads": ["w2"], **entry}]

    def create(self, sid: str = "s1", kind: str = "abba", arm_list=None, compare=None, overrides=None) -> str:
        """series.create with the rules of the tests; returns the series name."""
        if arm_list is None:
            arm_list, compare = self.abba()
        return series.create(self.c, sid, kind, arm_list, compare, self.OVERRIDES if overrides is None else overrides)

    def series_dir(self, sid: str = "s1") -> str:
        return os.path.join(self.c.dir, "series", sid)

    def series_file(self, sid: str = "s1") -> str:
        return os.path.join(self.series_dir(sid), "SERIES.json")

    def progress(self, sid: str = "s1") -> dict:
        return read_json(os.path.join(self.series_dir(sid), "progress.json"))

    def run_series(self, sid: str = "s1", **kwargs) -> dict:
        return series.run(self.c, sid, kwargs.pop("config", self.cfg), root=self.root, note=self.notes.append, **kwargs)

    def resume_series(self, sid: str = "s1", **kwargs) -> dict:
        return series.resume(self.c, sid, self.cfg, root=self.root, note=self.notes.append, **kwargs)

    def spy_arms(self, before=None, after=None):
        """Patch arms.run_arm so that it logs the names of the arms it runs; returns (log, the patch). `before(spec)` and
        `after(spec, result)` are called around the real arm."""
        real = arms.run_arm
        log: list = []

        def wrapper(spec, *args, **kwargs):
            log.append(spec.name)
            if before:
                before(spec)
            result = real(spec, *args, **kwargs)
            if after:
                after(spec, result)
            return result

        patch = mock.patch.object(arms, "run_arm", wrapper)
        return log, patch

    def lock_is_free(self) -> bool:
        with open(paths.gpu_lock_path(), "a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    def serve(self, sid: str = "s1") -> tuple:
        """A fake launcher that records, at each call but a renewal, which arms of the series `sid` have a result: [(path, [finished arms])]."""
        events: list = []

        def answer(path, n):
            arms_dir = os.path.join(self.series_dir(sid), "arms")
            done = sorted(name for name in (os.listdir(arms_dir) if os.path.isdir(arms_dir) else [])
                          if os.path.exists(os.path.join(arms_dir, name, "arm.json")))
            if path != "/api/gpu/renew":  # the series asks after each arm whether the launcher still holds the reservation: that is no event of the hand-over
                events.append((path, done))
            return (204, None) if path == "/api/gpu/release" else (200, {"id": "r1"})

        fake = FakeLauncher(answer)
        self.addCleanup(fake.close)
        self.cfg["port"] = int(fake.url.rsplit(":", 1)[1])
        return fake, events

    def interrupt_at(self, call: int):
        """Patch arms.run_arm so that the `call`-th arm is interrupted by Ctrl-C before it starts; returns (log, patch)."""
        real = arms.run_arm
        log: list = []

        def wrapper(spec, *args, **kwargs):
            log.append(spec.name)
            if len(log) == call:
                raise KeyboardInterrupt
            return real(spec, *args, **kwargs)

        return log, mock.patch.object(arms, "run_arm", wrapper)

    def diario(self) -> str:
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as stream:
            return stream.read()


class BrainWorkloadSeriesTest(SeriesBase):
    """A campaign of NemoChonk (Mistral 5 Nano) runs the brain's requests as `ccn`: its figures are under that name, and those of every other model under `cc`."""

    def intake(self, arch: str | None) -> None:
        if arch is not None:
            fsio.write_json(os.path.join(self.c.dir, "intake.json"), {"model": {"id": self.model_id, "arch": arch}})

    def with_frozen(self):
        patch = mock.patch.object(workloads, "verify_frozen")
        patch.start()
        self.addCleanup(patch.stop)

    def brain(self, name: str) -> tuple:
        return [self.arm("A", workloads=[name]), self.arm("B", workloads=[name])], [{"old": ["A"], "new": ["B"], "workloads": [name]}]

    def test_cc_is_refused_in_a_nemochonk_campaign_by_check_and_by_create_and_the_sentence_names_ccn(self):
        self.with_frozen()
        self.intake("nemochonk")
        arm_list, compare = self.brain("cc")
        for call in (lambda: series.check(self.c, "s1", "abba", arm_list, compare), lambda: self.create(arm_list=arm_list, compare=compare)):
            with self.assertRaisesRegex(series.SeriesError, r"arm 'A': workload cc is not the one of a model of architecture nemochonk, .*: use ccn"):
                call()
        self.assertFalse(os.path.exists(self.series_dir()))

    def test_ccn_is_accepted_in_a_nemochonk_campaign(self):
        self.with_frozen()
        self.intake("nemochonk")
        arm_list, compare = self.brain("ccn")
        series.check(self.c, "s1", "abba", arm_list, compare)
        self.assertEqual(self.create(arm_list=arm_list, compare=compare), "s1")

    def test_ccn_is_refused_for_the_other_models_and_cc_is_theirs(self):
        self.with_frozen()
        self.intake("qwen4exp")
        with self.assertRaisesRegex(series.SeriesError, r"workload ccn is not the one of a model of architecture qwen4exp, .*: use cc"):
            series.check(self.c, "s1", "abba", *self.brain("ccn"))
        series.check(self.c, "s1", "abba", *self.brain("cc"))

    def test_a_campaign_with_no_intake_is_not_asked(self):
        self.with_frozen()
        self.intake(None)
        for name in ("cc", "ccn"):
            series.check(self.c, "s1", "abba", *self.brain(name))

    def test_the_other_workloads_of_a_nemochonk_campaign_are_not_touched(self):
        self.intake("nemochonk")
        series.check(self.c, "s1", "abba", *self.abba())

class CreateTest(SeriesBase):
    def test_abba_order(self):
        arm_list, compare = self.abba()
        self.assertEqual(self.create("s1", "abba", arm_list, compare), "s1")
        data = read_json(self.series_file("s1"))
        self.assertEqual(data["order"], ["A1", "B1", "B2", "A2"])
        self.assertEqual((data["sid"], data["kind"]), ("s1", "abba"))
        self.assertEqual([a["name"] for a in data["arms"]], ["A1", "B1", "B2", "A2"])

    def test_every_copy_is_the_spec_with_another_name(self):
        arm_list = [self.arm("A", *FAST, options={"max_context": CONTEXT}), self.arm("B", *SLOW, env={"X": "1"})]
        self.create("s1", "abba", arm_list, [{"old": ["A"], "new": ["B"], "workloads": ["w2"]}])
        by_name = {a["name"]: a for a in read_json(self.series_file())["arms"]}
        for name, base in (("A1", "A"), ("A2", "A"), ("B1", "B"), ("B2", "B")):
            expected = copy.deepcopy(next(s for s in arm_list if s.name == base).__dict__)
            expected["name"] = name
            self.assertEqual(by_name[name], expected)

    def test_the_compare_entry_names_the_arms_it_stands_for(self):
        arm_list, compare = self.abba(targets={"w2": 20})
        self.create("s1", "abba", arm_list, compare)
        self.assertEqual(read_json(self.series_file())["compare"],
                         [{"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["w2"], "targets": {"w2": 20}}])

    def test_rules_are_written_beside_the_series_and_not_frozen(self):
        self.create(overrides={"targets": {"w2": 20}, "runs": 3})
        written = read_json(os.path.join(self.series_dir(), "RULES.json"))
        self.assertEqual((written["targets"], written["runs"], written["max_hold_minutes"]), ({"w2": 20}, 3, 120))
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RULES.lock")))

    def test_sweep_keeps_the_order_given(self):
        arm_list = [self.arm("base"), self.arm("x2"), self.arm("x1")]
        self.create("sw", "sweep", arm_list, [{"old": ["base"], "new": ["x1", "x2"], "workloads": ["w2"]}])
        data = read_json(self.series_file("sw"))
        self.assertEqual(data["order"], ["base", "x2", "x1"])
        self.assertEqual([a["name"] for a in data["arms"]], ["base", "x2", "x1"])
        self.assertEqual(data["compare"][0]["new"], ["x1", "x2"])

    def test_the_series_is_listed_in_the_journal(self):
        self.create()
        self.assertIn("series s1", self.diario())

    def refused(self, pattern: str, **kwargs) -> None:
        sid = kwargs.pop("sid", "s9")
        with self.assertRaisesRegex(series.SeriesError, pattern):
            self.create(sid, **kwargs)
        self.assertFalse(os.path.exists(self.series_dir(sid)))

    def test_what_cannot_make_a_series_is_refused_and_leaves_nothing(self):
        arm_list, compare = self.abba()
        with self.subTest("kind"):
            self.refused("kind", kind="loop", arm_list=arm_list, compare=compare)
        with self.subTest("an abba has two arms"):
            self.refused("two arms", kind="abba", arm_list=arm_list + [self.arm("C")], compare=compare)
        with self.subTest("names of a sweep are unique"):
            self.refused("twice", kind="sweep", arm_list=[self.arm("x"), self.arm("x")],
                         compare=[{"old": ["x"], "new": ["x"], "workloads": ["w2"]}])
        with self.subTest("the two arms of an abba have two names"):
            self.refused("twice", kind="abba", arm_list=[self.arm("A"), self.arm("A")], compare=compare)
        with self.subTest("an arm against itself"):
            self.refused("both sides", kind="sweep", arm_list=[self.arm("x"), self.arm("y")],
                         compare=[{"old": ["x", "y"], "new": ["y"], "workloads": ["w2"]}])
        with self.subTest("unknown arm in compare"):
            self.refused("unknown arm 'Z'", arm_list=arm_list, compare=[{"old": ["Z"], "new": ["B"], "workloads": ["w2"]}])
        with self.subTest("a side with no arm"):
            self.refused("old", arm_list=arm_list, compare=[{"old": [], "new": ["B"], "workloads": ["w2"]}])
        with self.subTest("no compare entry"):
            self.refused("compare", arm_list=arm_list, compare=[])
        with self.subTest("unknown workload"):
            self.refused("workload", arm_list=arm_list, compare=[{"old": ["A"], "new": ["B"], "workloads": ["w9"]}])
        with self.subTest("a workload of the brain's requests that is not frozen in the lab"):
            self.refused("workload cc is not frozen", arm_list=[self.arm("A", workloads=["cc"]), self.arm("B", workloads=["cc"])],
                         compare=[{"old": ["A"], "new": ["B"], "workloads": ["cc"]}])
        with self.subTest("a workload that an arm does not run"):
            self.refused("does not run", kind="sweep", arm_list=[self.arm("x"), self.arm("y", workloads=["w1"])],
                         compare=[{"old": ["x"], "new": ["y"], "workloads": ["w2"]}])
        with self.subTest("a target of a workload that is not compared"):
            self.refused("target", arm_list=arm_list, compare=[{**compare[0], "targets": {"w5": 10}}])
        with self.subTest("a target that is not a positive number"):
            self.refused("target", arm_list=arm_list, compare=[{**compare[0], "targets": {"w2": "fast"}}])
        with self.subTest("an arm the arm module would refuse"):
            self.refused("arm name", arm_list=[self.arm("A"), self.arm(".B")], compare=compare)
        with self.subTest("a rules key that does not exist"):
            with self.assertRaises(rules.RulesError):
                self.create("s9", overrides={"typo": 1})
            self.assertFalse(os.path.exists(self.series_dir("s9")))

    def test_a_series_of_the_brain_workload_is_made_once_its_bodies_are_frozen_and_not_once_one_changed(self):
        directory = os.path.join(paths.lab_root(), "workloads", "cc")
        os.makedirs(directory)
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        with open(os.path.join(directory, "01.json"), "w", encoding="utf-8") as stream:
            stream.write(body)
        with open(os.path.join(directory, "SHA256SUMS"), "w", encoding="utf-8") as stream:
            stream.write("%s  01.json\n" % hashlib.sha256(body.encode("utf-8")).hexdigest())
        arm_list = [self.arm("A", workloads=["cc"]), self.arm("B", workloads=["cc"])]
        compare = [{"old": ["A"], "new": ["B"], "workloads": ["cc"]}]
        self.create("s8", "abba", arm_list, compare)
        with open(os.path.join(directory, "01.json"), "a", encoding="utf-8") as stream:
            stream.write(" ")
        self.refused("workload cc: 01.json differs from SHA256SUMS", arm_list=arm_list, compare=compare)

    def test_a_sweep_may_judge_nothing_and_an_abba_may_not(self):
        sid = self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        self.assertEqual(read_json(self.series_file(sid))["compare"], [])
        self.assertEqual(read_json(self.series_file(sid))["order"], ["x", "y"])
        arm_list, _ = self.abba()
        with self.assertRaisesRegex(series.SeriesError, "compare"):
            self.create("s9", "abba", arm_list, [])
        self.assertFalse(os.path.exists(self.series_dir("s9")))

    def test_the_series_name_is_one_directory_name(self):
        for bad in ("", "../x", "a/b", ".hidden", "a b"):
            with self.subTest(sid=bad), self.assertRaisesRegex(series.SeriesError, "series name"):
                self.create(bad)

    def test_an_existing_series_is_never_overwritten(self):
        self.create()
        before = read_json(self.series_file())
        with self.assertRaisesRegex(series.SeriesError, "exists"):
            self.create(overrides={"runs": 9})
        self.assertEqual(read_json(self.series_file()), before)

    def test_check_refuses_what_create_refuses_and_writes_nothing(self):
        arm_list, compare = self.abba()
        for sid, kind, specs, entries, pattern in (
                ("s9", "loop", arm_list, compare, "kind"),
                ("../x", "abba", arm_list, compare, "series name"),
                ("s9", "abba", [self.arm("A"), self.arm("A")], compare, "twice"),
                ("s9", "sweep", [self.arm("x"), self.arm("x")], [], "twice"),
                ("s9", "abba", arm_list, [], "compare"),
                ("s9", "abba", arm_list, [{"old": ["Z"], "new": ["B"], "workloads": ["w2"]}], "unknown arm 'Z'"),
                ("s9", "abba", [self.arm("A"), self.arm(".B")], compare, "arm name"),
                ("s9", "abba", [self.arm("A"), self.arm("B", "-np", "2")], compare, "arm 'B': -np is refused"),
                ("s9", "abba", [self.arm("A"), self.arm("B", config_patch={"llama": {"llama-vulkan": {"extra_args": ["--device", "Vulkan1"]}}})],
                 compare, "arm 'B': --device is refused"),
                ("s9", "abba", [self.arm("A"), self.arm("B", "--ctx_size", "4096")], compare, "arm 'B': --ctx_size is refused"),
                ("s9", "abba", [self.arm("A"), self.arm("B", config_patch={"gpu": 1})], compare,
                 "arm 'B': config_patch key 'gpu' is refused: it changes the device"),
                ("s9", "abba", [self.arm("A"), self.arm("B", config_patch={"llama": "x"})], compare, "config_patch: llama must be an object")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(series.SeriesError, pattern):
                series.check(self.c, sid, kind, specs, entries)
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series")))

    def test_the_probe_is_run_by_an_arm_but_never_judged_by_speed(self):
        arm_list = [self.arm("A", workloads=["w2", "x3"]), self.arm("B", workloads=["w2", "x3"])]
        with self.assertRaisesRegex(series.SeriesError, r"compare 1: workload x3 is the exactness probe.*overgear exact"):
            series.check(self.c, "s9", "abba", arm_list, [{"old": ["A"], "new": ["B"], "workloads": ["x3"]}])
        self.assertIsNone(series.check(self.c, "s9", "abba", arm_list, [{"old": ["A"], "new": ["B"], "workloads": ["w2"]}]))  # judged on w2, probed on x3
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series")))

    def test_a_sweep_of_probed_arms_is_made_with_one_compare_entry_a_knob_and_never_judges_the_probe(self):
        """The screen's series: the base twice around the knob arms, each arm `["x3"] + the compared workloads`, and a compare entry that names
        the judged workloads only. The series takes the probe in the arms and refuses it in a compare entry."""
        names = ("base1", "ub256", "t8", "base2")
        arm_list = [self.arm(name, workloads=["x3", "w2", "u2"]) for name in names]
        compare = [{"old": ["base1", "base2"], "new": [name], "workloads": ["w2", "u2"]} for name in ("ub256", "t8")]
        self.assertIsNone(series.check(self.c, "screen", "sweep", arm_list, compare))
        sid = self.create("screen", "sweep", arm_list, compare)
        made = read_json(series.series_file(self.c, sid))
        self.assertEqual(made["order"], list(names))
        self.assertEqual([arm["workloads"] for arm in made["arms"]], [["x3", "w2", "u2"]] * 4)
        self.assertEqual([entry["workloads"] for entry in made["compare"]], [["w2", "u2"]] * 2)
        self.assertEqual([(entry["old"], entry["new"]) for entry in made["compare"]], [(["base1", "base2"], ["ub256"]), (["base1", "base2"], ["t8"])])
        for bad in (["x3"], ["x3", "w2"]):
            with self.assertRaisesRegex(series.SeriesError, r"compare 1: workload x3 is the exactness probe"):
                series.check(self.c, "other", "sweep", arm_list, [{**compare[0], "workloads": bad}])

    def test_a_sweep_of_probed_arms_runs_to_a_result_that_judges_the_compared_workloads_and_keeps_every_probe(self):
        config = self.timing_config()
        config["port"] = unused_port()
        arm_list = [self.arm(name, workloads=["x3", "w2"]) for name in ("base1", "ub256", "base2")]
        sid = self.create("screen", "sweep", arm_list, [{"old": ["base1", "base2"], "new": ["ub256"], "workloads": ["w2"]}])
        result = self.run_series(sid, config=config)
        self.assertEqual([list(entry) for entry in result["compare"]], [["w2"]])
        self.assertEqual({name: arm["failed"] for name, arm in result["arms"].items()}, {"base1": None, "ub256": None, "base2": None})
        for name in ("base1", "ub256", "base2"):
            self.assertTrue(os.path.isfile(os.path.join(self.series_dir(sid), "arms", name, "probe.json")), name)
            self.assertEqual(list(result["arms"][name]["summary"]), ["w2"])  # the probe is no timed workload

    def test_the_probe_on_a_strata_arm_is_refused_when_the_series_is_made(self):
        for engine in ("strata", "strata-q4", "strata-inkling"):
            with self.subTest(engine), self.assertRaisesRegex(series.SeriesError, "arm 'A': x3 needs llama.cpp"):
                series.check(self.c, "s9", "sweep", [self.arm("A", engine=engine, workloads=["x3"])], [])
        self.assertIsNone(series.check(self.c, "s9", "sweep", [self.arm("A", engine="llama-hip", workloads=["x3"])], []))

    def test_the_directory_of_the_probes_is_no_series_name(self):
        """`overgear probe` keeps its arms in series/probes/, which has no SERIES.json: a series of that name would hold the probes among its arms."""
        arm_list, compare = self.abba()
        for call in (lambda: series.check(self.c, series.PROBES_SID, "abba", arm_list, compare), lambda: self.create(series.PROBES_SID, "abba", arm_list, compare)):
            with self.assertRaisesRegex(series.SeriesError, "series name 'probes' is the directory of the exactness probes"):
                call()
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series")))

    def test_check_refuses_a_series_that_exists_and_accepts_one_that_create_would_make(self):
        arm_list, compare = self.abba()
        series.check(self.c, "s1", "abba", arm_list, compare)
        series.check(self.c, "base", "sweep", [self.arm("x")], [])
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series")))
        self.create("s1", "abba", arm_list, compare)
        with self.assertRaisesRegex(series.SeriesError, "series 's1' exists"):
            series.check(self.c, "s1", "abba", arm_list, compare)


class SpecFromDictTest(unittest.TestCase):
    BASE = {"name": "A", "model_id": "m", "engine": "llama-vulkan", "workloads": ["w2"]}

    def test_defaults(self):
        spec = series.spec_from_dict(self.BASE)
        self.assertEqual((spec.options, spec.extra_argv, spec.env, spec.workloads, spec.sampled, spec.draft_route, spec.config_patch, spec.variant),
                         ({}, [], {}, ["w2"], False, None, None, None))

    def test_every_field(self):
        data = {**self.BASE, "options": {"max_context": 8}, "extra_argv": ["-x"], "env": {"A": None}, "workloads": ["w1"],
                "sampled": True, "draft_route": {"w1": "mtp"}, "config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}},
                "variant": "c12"}
        self.assertEqual(series.spec_from_dict(data).__dict__, data)

    def test_spec_from_dict_reads_variant(self):
        self.assertEqual(series.spec_from_dict({**self.BASE, "variant": "v1"}).variant, "v1")
        self.assertIsNone(series.spec_from_dict({**self.BASE, "variant": None}).variant)
        self.assertIsNone(series.spec_from_dict(self.BASE).variant)
        for bad in (3, ["v1"], {"id": "v1"}, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(series.SeriesError, "variant must be"):
                series.spec_from_dict({**self.BASE, "variant": bad})

    def test_what_is_wrong_is_named(self):
        for change, pattern in (({"nonsense": 1}, "nonsense"), ({"extra_argv": "-x"}, "extra_argv"), ({"options": []}, "options"),
                                ({"workloads": "w2"}, "workloads"), ({"workloads": []}, "workloads"), ({"env": []}, "env"),
                                ({"sampled": "yes"}, "sampled"), ({"draft_route": []}, "draft_route"), ({"config_patch": []}, "config_patch"),
                                ({"config_patch": "kv_type"}, "config_patch"), ({"name": None}, "name")):
            with self.subTest(change=change), self.assertRaisesRegex(series.SeriesError, pattern):
                series.spec_from_dict({**self.BASE, **change})

    def test_missing_fields_are_named(self):
        for key in ("name", "model_id", "engine", "workloads"):
            with self.subTest(key=key), self.assertRaisesRegex(series.SeriesError, key):
                series.spec_from_dict({k: v for k, v in self.BASE.items() if k != key})

    def test_what_is_not_an_object_is_refused(self):
        with self.assertRaisesRegex(series.SeriesError, "JSON object"):
            series.spec_from_dict(["A"])


class RunTest(SeriesBase):
    def test_run_writes_result_with_verdict(self):
        self.create()
        res = self.run_series()
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)
        self.assertIn("\nArms, in the order they ran: A1, B1, B2, A2.\n", self.file("RESULT.md"))
        self.assertEqual(read_json(os.path.join(self.series_dir(), "RESULT.json")), json.loads(json.dumps(res)))
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])
        for name in ("A1", "B1", "B2", "A2"):
            self.assertIsNone(read_json(os.path.join(self.series_dir(), "arms", name, "arm.json"))["failed"])

    def test_the_rules_are_frozen_at_the_first_arm(self):
        self.create()
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RULES.lock")))
        log, patch = self.spy_arms(before=lambda spec: self.assertTrue(
            os.path.exists(os.path.join(self.series_dir(), "RULES.lock"))))
        with patch:
            self.run_series()
        self.assertEqual(len(log), 4)
        self.assertEqual(read_json(os.path.join(self.series_dir(), "RULES.lock"))["sha256"],
                         rules.freeze(os.path.join(self.series_dir(), "RULES.json")))

    def edit_rules(self, change, sid: str = "s1") -> None:
        path = os.path.join(self.series_dir(sid), "RULES.json")
        data = read_json(path)
        change(data)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)

    def test_a_rules_file_edited_by_hand_into_a_typo_stops_the_series_before_any_arm_and_nothing_is_frozen(self):
        fake, events = self.serve()
        self.create()

        def typo(data):
            data["max_hold_minute"] = 240  # the key that was meant is max_hold_minutes: the default would stay in force
            del data["runs"]

        self.edit_rules(typo)
        log, patch = self.spy_arms()
        with patch, self.assertRaisesRegex(rules.RulesError, "unknown rules key max_hold_minute"):  # the deleted `runs` is the default's: the typo is what is refused
            self.run_series()
        self.assertEqual((log, events), ([], []))  # no arm, and the launcher's engine was not stopped for nothing
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RULES.lock")))
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "progress.json")))  # the series has not started: run goes on
        self.edit_rules(lambda data: (data.pop("max_hold_minute"), data.update(runs=2)))
        self.run_series()
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])

    def test_every_rule_that_is_not_the_default_is_journaled_when_frozen_and_is_in_the_result(self):
        self.create(overrides={**self.OVERRIDES, "ready_timeout_s": 1800, "targets": {"w2": 5}, "guard": {"mem_available_min_gib": 2.5}})
        self.edit_rules(lambda data: data.update(max_hold_minutes=90, notes="by hand"))  # a hand edit counts as much as `--rule`
        result = self.run_series()
        expected = {"guard.mem_available_min_gib": {"value": 2.5, "default": 3.0}, "max_hold_minutes": {"value": 90, "default": 120},
                    "notes": {"value": "by hand", "default": ""}, "ready_timeout_s": {"value": 1800, "default": 900},
                    "runs": {"value": 2, "default": 5}, "targets.w2": {"value": 5, "default": None},
                    "w4_runs": {"value": 1, "default": 3}, "warmup": {"value": 0, "default": 1}}
        self.assertEqual(result["rules_differ"], expected)
        self.assertEqual(read_json(os.path.join(self.series_dir(), "RESULT.json"))["rules_differ"], expected)
        line = rules.describe(expected)
        self.assertIn("series s1 rules frozen (sha256 %s), differing from the defaults: %s" % (result["rules_sha256"], line), self.diario())
        with open(os.path.join(self.series_dir(), "RESULT.md"), encoding="utf-8") as stream:
            self.assertIn("Rules that differ from the defaults: %s." % line, stream.read())

    def test_a_series_with_the_default_rules_says_so(self):
        self.create("d", "sweep", [self.arm("x")], [], overrides={})
        result = self.run_series("d")
        self.assertEqual(result["rules_differ"], {})
        self.assertIn("differing from the defaults: the defaults\n", self.diario())
        with open(os.path.join(self.series_dir("d"), "RESULT.md"), encoding="utf-8") as stream:
            self.assertIn("Rules that differ from the defaults: the defaults.", stream.read())

    def test_a_resume_does_not_journal_the_rules_again(self):
        self.create()
        _, patch = self.interrupt_at(3)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.resume_series()
        self.assertEqual(self.diario().count("rules frozen"), 1)

    def test_the_arms_get_the_frozen_rules_and_the_campaigns_invariants(self):
        self.create(overrides={**self.OVERRIDES, "runs": 3})
        seen = []
        real = arms.run_arm

        def spy(spec, out_dir, frozen, config, **kwargs):
            seen.append((out_dir, frozen["runs"], kwargs["invariants"]))
            return real(spec, out_dir, frozen, config, **kwargs)

        with mock.patch.object(arms, "run_arm", spy):
            self.run_series()
        self.assertEqual({entry[:2] for entry in seen}, {(os.path.join(self.series_dir(), "arms"), 3)})
        self.assertEqual(seen[0][2], self.c.state["invariants"])

    def test_a_slower_old_arm_makes_the_new_one_faster_and_the_target_is_judged(self):
        self.at_the_engines_pace()
        arm_list, compare = self.abba(old=SLOW, new=FAST)
        compare = [{**compare[0]}, {**compare[0], "targets": {"w2": 100000}}]
        self.create(arm_list=arm_list, compare=compare, overrides={**self.OVERRIDES, "targets": {"w2": 20}})
        res = self.run_series()
        first, second = res["compare"][0]["w2"], res["compare"][1]["w2"]
        self.assertEqual(first["word"], "faster")
        self.assertGreater(first["pooled_diff"], 20)
        self.assertEqual((first["target"], first["reached"]), (20, True))  # the rules' target stands in
        self.assertEqual((second["target"], second["reached"]), (100000, False))  # the entry's own target wins
        self.assertEqual(sorted(first["old"]), ["A1", "A2"])
        self.assertEqual(first["new"]["B1"]["n"], 2)
        self.assertEqual(set(first["new"]["B1"]), {"n", "median", "min", "max", "worst"})

    def test_a_slower_new_arm_is_slower_and_no_target_is_no_answer(self):
        self.at_the_engines_pace()
        arm_list, compare = self.abba(old=FAST, new=SLOW)
        self.create(arm_list=arm_list, compare=compare)
        cell = self.run_series()["compare"][0]["w2"]
        self.assertEqual(cell["word"], "slower")
        self.assertEqual((cell["target"], cell["reached"]), (None, None))

    def test_result_md_has_a_table_per_workload(self):
        self.at_the_engines_pace()
        arm_list, compare = self.abba(old=SLOW, new=FAST)
        self.create(arm_list=arm_list, compare=compare, overrides={**self.OVERRIDES, "targets": {"w2": 20}})
        self.run_series()
        with open(os.path.join(self.series_dir(), "RESULT.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn("### w2", text)
        self.assertRegex(text, r"\| A1 \| old \| 2 \| [\d.]+ \[[\d.]+-[\d.]+\] \| [\d.]+ \|")
        self.assertRegex(text, r"\| B2 \| new \|")
        self.assertIn("worst", text)
        self.assertIn("faster", text)
        self.assertIn("reached", text)
        self.assertIn(self.progress()["finished"][0], text)

    def test_a_sweep_compares_one_old_arm_with_the_new_ones(self):
        self.at_the_engines_pace()
        arm_list = [self.arm("base", *SLOW), self.arm("x1", *FAST), self.arm("x2", *FAST)]
        self.create("sw", "sweep", arm_list, [{"old": ["base"], "new": ["x1", "x2"], "workloads": ["w2"]}])
        res = self.run_series("sw")
        self.assertEqual(self.progress("sw")["finished"], ["base", "x1", "x2"])
        self.assertEqual(res["compare"][0]["w2"]["word"], "faster")

    def test_a_sweep_that_judges_nothing_reports_the_numbers_of_its_arms(self):
        self.create("base", "sweep", [self.arm("x", *SLOW), self.arm("y", *FAST)], [])
        res = self.run_series("base")
        self.assertEqual(res["compare"], [])
        self.assertEqual(self.progress("base")["finished"], ["x", "y"])
        with open(os.path.join(self.series_dir("base"), "RESULT.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn("## Arms", text)
        self.assertRegex(text, r"\| x \| w2 \| 2 \| [\d.]+ \[[\d.]+-[\d.]+\] \| [\d.]+ \|")
        self.assertRegex(text, r"\| y \| w2 \| 2 \|")
        lines = seriesresult.summary(res)
        self.assertRegex(lines[0], r"^arm x: w2 [\d.]+ tok/s \(n 2, [\d.]+-[\d.]+\)$")
        self.assertRegex(lines[1], r"^arm y: w2 ")

    def test_a_series_that_judges_something_does_not_repeat_its_arms(self):
        self.create()
        res = self.run_series()
        with open(os.path.join(self.series_dir(), "RESULT.md"), encoding="utf-8") as stream:
            self.assertNotIn("## Arms", stream.read())
        self.assertFalse([line for line in seriesresult.summary(res) if line.startswith("arm ")])

    def test_progress_says_when_each_arm_ran(self):
        self.create()
        self.run_series()
        progress = self.progress()
        self.assertEqual(sorted(progress["timing"]), ["A1", "A2", "B1", "B2"])
        times = [progress["timing"][name] for name in progress["finished"]]
        for first, second in zip(times, times[1:]):
            self.assertLess(first["start"], first["end"])
            self.assertLessEqual(first["end"], second["start"])
        self.assertEqual(progress["disturbed"], {})

    def test_the_journal_tells_the_start_and_the_end(self):
        self.create()
        self.run_series()
        text = self.diario()
        self.assertRegex(text, r"## \S+ series\nseries s1 started: 4 of 4 arms to run \(A1 B1 B2 A2\)")
        self.assertRegex(text, r"series s1 finished")

    def test_a_series_that_has_started_is_not_run_again(self):
        self.create()
        self.run_series()
        with self.assertRaisesRegex(series.SeriesError, "already started.*resume"):
            self.run_series()

    def test_an_unknown_series_is_named(self):
        with self.assertRaisesRegex(series.SeriesError, "no series 'nope'"):
            self.run_series("nope")

    def test_the_gpu_lock_is_held_while_an_arm_runs_and_let_go_after(self):
        self.create()
        held = []
        log, patch = self.spy_arms(before=lambda spec: held.append(not self.lock_is_free()))
        with patch:
            self.run_series()
        self.assertEqual(held, [True] * 4)
        self.assertTrue(self.lock_is_free())

    def test_a_series_without_a_launcher_goes_on_with_the_lock_alone(self):
        self.create()
        self.run_series()
        self.assertIn("launcher not reachable: GPU lock only", self.notes)


class HoldTest(SeriesBase):
    def sweep(self, names=("x", "y", "z"), **overrides) -> None:
        self.create("sw", "sweep", [self.arm(name) for name in names], [], overrides={**self.OVERRIDES, **overrides})

    def test_an_abba_is_one_hold_one_reservation_and_one_take_of_the_lock(self):
        fake, events = self.serve()
        self.create()
        with mock.patch.object(gate, "gpu_lock", wraps=gate.gpu_lock) as lock:
            self.run_series()
        self.assertEqual(events, [("/api/gpu/reserve", []), ("/api/gpu/release", ["A1", "A2", "B1", "B2"])])  # A1 is not alone
        self.assertEqual(lock.call_count, 1)  # between A1 and B1 no other job can take the lock
        self.assertEqual(fake.records[0][1]["by"], "overgear")
        self.assertIn("s1", fake.records[0][1]["reason"])

    def test_an_abba_is_not_cut_by_a_cap_shorter_than_an_arm(self):
        fake, events = self.serve()
        self.create(overrides={**self.OVERRIDES, "max_hold_minutes": 0.0001})
        self.run_series()
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"])
        self.assertTrue([note for note in self.notes if "passed max_hold_minutes" in note and "never cut" in note])

    def test_a_resumed_abba_runs_the_arms_that_are_left_in_one_hold(self):
        fake, events = self.serve()
        self.create()
        real = arms.run_arm
        calls = []

        def interrupted_second(spec, *args, **kwargs):
            calls.append(spec.name)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", interrupted_second), self.assertRaises(KeyboardInterrupt):
            self.run_series()
        before = len(events)
        self.resume_series()
        self.assertEqual(events[before:], [("/api/gpu/reserve", ["A1"]), ("/api/gpu/release", ["A1", "A2", "B1", "B2"])])

    def test_a_sweep_has_a_hold_of_one_arm_until_there_is_an_estimate_then_the_rest_in_one(self):
        fake, events = self.serve("sw")
        self.sweep()
        self.run_series("sw")
        self.assertEqual(events, [("/api/gpu/reserve", []), ("/api/gpu/release", ["x"]),
                                  ("/api/gpu/reserve", ["x"]), ("/api/gpu/release", ["x", "y", "z"])])

    def test_a_cap_shorter_than_an_arm_gives_each_arm_of_a_sweep_a_hold(self):
        fake, events = self.serve("sw")
        self.sweep(max_hold_minutes=0.0001)
        self.run_series("sw")
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"] * 3)
        self.assertEqual([done for path, done in events if path == "/api/gpu/release"], [["x"], ["x", "y"], ["x", "y", "z"]])

    def test_rules_edited_since_the_first_arm_stop_a_resume_before_the_launcher_is_asked_for_the_gpu(self):
        fake, events = self.serve()
        self.create()
        real = arms.run_arm

        def stop_after_the_first(spec, *args, **kwargs):
            if spec.name != "A1":
                raise KeyboardInterrupt
            return real(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", stop_after_the_first), self.assertRaises(KeyboardInterrupt):
            self.run_series()
        asked = len(events)
        path = os.path.join(self.series_dir(), "RULES.json")
        data = read_json(path)
        data["runs"] = 99
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        with self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
            self.resume_series()
        self.assertEqual(len(events), asked)  # no reservation, no stop of the launcher's engine for nothing

    def test_a_busy_launcher_is_said_in_the_job_status_and_the_log(self):
        def answer(path, n):  # the first two asks find the GPU reserved by another command
            if path == "/api/gpu/reserve" and n < 3:
                return 409, {"error": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: another series"}}
            return (204, None) if path == "/api/gpu/release" else (200, {"id": "r1"})

        fake = FakeLauncher(answer)
        self.addCleanup(fake.close)
        self.cfg["port"] = int(fake.url.rsplit(":", 1)[1])
        self.sweep(("x", "y"))  # a sweep has a hold of one arm first, so that there are two holds
        statuses: list = []
        with mock.patch.object(jobs, "set_status", statuses.append):
            self.run_series("sw")
        self.assertEqual(statuses[:3], ["asking the launcher for the GPU", "waiting for the GPU (launcher: gpu_reserved)",
                                        "has the GPU lock"])
        self.assertEqual(statuses.count("asking the launcher for the GPU"), 2)  # every hold starts with it: no "arm x" of the hold before
        self.assertEqual(self.notes.count("waiting for the GPU (launcher: gpu_reserved)"), 1)
        self.assertIn("launcher busy (gpu_reserved): waiting to reserve the GPU", self.notes)

    def test_the_launcher_is_not_asked_for_the_gpu_while_another_process_has_the_lock(self):
        """A reservation stops the launcher's engine, and that one may be what the holder of the lock measures."""
        fake, seen = self.serve()[0], []
        reserved = lambda: fake.calls.count("/api/gpu/reserve")  # noqa: E731
        os.makedirs(os.path.dirname(paths.gpu_lock_path()), exist_ok=True)
        held = open(paths.gpu_lock_path(), "a", encoding="utf-8")
        self.addCleanup(held.close)
        fcntl.flock(held, fcntl.LOCK_EX)

        def let_go():
            fast.until(lambda: gate.LOCK_WAIT_NOTE in self.notes)
            seen.append(reserved())
            held.close()

        holder = threading.Thread(target=let_go, daemon=True)
        holder.start()
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append):
            seen.append(reserved())
        holder.join(fast.HANG_S)
        self.assertEqual(seen, [0, 1])

    def test_the_launcher_api_key_is_sent(self):
        fake, events = self.serve()
        self.cfg["api_key"] = "secret"
        self.create()
        self.run_series()
        self.assertEqual({auth for _, _, auth in fake.records}, {"Bearer secret"})


class PowerOffHoldTest(SeriesBase):
    """The load log and the refusal of a step that the machine went off with (`overgear.powerlog`) at the one door that every GPU hold of overgear goes through."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(powerlog, "ACTIVE", True)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(powerlog._EXAMINED.clear)
        self.power = powerlog.power_dir()
        self.sampling = mock.patch.object(powerlog, "PERIOD_S", 60.0)  # one line a hold: the test does not wait for the next
        self.sampling.start()
        self.addCleanup(self.sampling.stop)
        os.environ.pop(powerlog.ENV_FLAG, None)

    def went_off(self, step: str, number: int = 1) -> None:
        record = {"id": "deadbeef-%d" % number, "at": "2026-12-20T01:05:35+01:00", "at_from": "load log", "found": "2026-12-20T01:07:40+01:00", "boot_id": "deadbeef-0000-4000-8000-000000000000", "verdict": "power-off",
                  "campaign": "t1", "job": "j1", "job_file": None, "command": "overgear series run t1 s1", "step": step, "ended": "the system journal of that boot has no shutdown in its last lines",
                  "load_log": ["2026-12-20T01:05:35+01:00 gpu_w 170 junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96"], "machine_state": None}
        os.makedirs(self.power, exist_ok=True)
        with open(os.path.join(self.power, powerlog.OFF_FILE), "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def log_lines(self) -> list:
        [name] = [name for name in os.listdir(self.power) if name.endswith(".log")]
        with open(os.path.join(self.power, name), encoding="utf-8") as stream:
            return stream.read().splitlines()

    def test_a_hold_keeps_the_load_log_under_its_reason_and_its_campaign_and_ends_it(self):
        fake, events = self.serve()
        with series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append):
            pass
        lines = self.log_lines()
        begin = json.loads(next(line for line in lines if line.startswith("# begin "))[len("# begin "):])
        self.assertEqual((begin["step"], begin["campaign"]), ("numerics of t1", "t1"))
        self.assertTrue(lines[-1].startswith("# end "))

    def test_every_way_to_hold_the_gpu_ends_in_the_log_the_lock_alone_too_under_the_command_that_took_it(self):
        fake, events = self.serve()
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append):
            pass
        with mock.patch("sys.argv", ["__main__.py", "adopt", "t1", "--arm", "B.json"]):
            with series.gpu_lock(self.notes.append):
                pass
        steps = [json.loads(line[len("# begin "):])["step"] for line in self.log_lines() if line.startswith("# begin ")]
        self.assertEqual(steps, ["batch b1", "overgear adopt t1 --arm B.json"])

    def test_the_log_is_made_after_the_lock_is_held_and_not_while_it_is_waited_for(self):
        fake, events = self.serve()
        seen = []
        real = gate.gpu_lock

        @contextlib.contextmanager
        def watching_lock(*args, **kwargs):
            with real(*args, **kwargs) as waited:
                seen.append(os.path.isdir(self.power) and any(name.endswith(".log") for name in os.listdir(self.power)))
                yield waited

        with mock.patch.object(gate, "gpu_lock", watching_lock):
            with series.hold_gpu(self.cfg, "batch b1", self.notes.append):
                seen.append(any(name.endswith(".log") for name in os.listdir(self.power)))
        self.assertEqual(seen, [False, True])

    def test_the_step_that_the_machine_went_off_with_is_refused_before_the_launcher_is_asked_and_the_lock_is_taken(self):
        fake, events = self.serve()
        self.went_off("numerics of t1")
        with self.assertRaisesRegex(powerlog.PowerOffError, "numerics of t1.*--after-power-off"):
            with series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append):
                self.fail("the body ran")
        self.assertEqual(fake.calls, [])
        self.assertFalse(os.path.exists(paths.gpu_lock_path()))
        self.assertFalse(any(name.endswith(".log") for name in os.listdir(self.power)))
        with series.gpu_hold(self.c, self.cfg, "numerics of t2", self.notes.append):  # another step goes
            pass

    def test_a_hold_is_hours_of_its_campaign_and_a_step_that_was_refused_is_none(self):
        """The ledger (`overgear.hours`) is kept at this door too, inside the load log, for a hold that began."""
        fake, events = self.serve()
        with series.gpu_hold(self.c, self.cfg, "series baseline of t1", self.notes.append):
            pass
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append):  # no campaign's
            pass
        self.went_off("numerics of t1")
        with self.assertRaises(powerlog.PowerOffError):
            with series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append):
                self.fail("the body ran")
        [entry] = Campaign.open(paths.campaign_root(), "t1").state["hours"]
        self.assertEqual((entry["phase"], entry["part"], entry["step"], entry["job"], entry["cut"]), ("baseline", "-", "series baseline of t1", None, False))

    def test_hold_gpu_refuses_too_for_the_batch_runner_and_the_commands_that_have_no_campaign(self):
        fake, events = self.serve()
        self.went_off("batch b1")
        with self.assertRaises(powerlog.PowerOffError):
            with series.hold_gpu(self.cfg, "batch b1", self.notes.append):
                self.fail("the body ran")
        self.assertEqual(fake.calls, [])

    def test_the_lock_alone_refuses_a_command_that_went_off_and_takes_nothing(self):
        self.went_off("overgear adopt t1")
        with mock.patch("sys.argv", ["__main__.py", "adopt", "t1"]):
            with self.assertRaises(powerlog.PowerOffError):
                with series.gpu_lock(self.notes.append):
                    self.fail("the body ran")
        self.assertTrue(self.lock_is_free())

    def test_the_flag_is_not_part_of_the_step_a_command_with_it_and_without_it_is_one_step(self):
        """`scripts/overgear --after-power-off adopt t1` is the step `overgear adopt t1` (review 8, finding 13): the record of the power-off is matched by the plain one, and the flagged run clears it."""
        with mock.patch("sys.argv", ["__main__.py", powerlog.FLAG, "adopt", "t1", "--arm", "B.json"]):
            self.assertEqual(series.command_line(), "overgear adopt t1 --arm B.json")
        self.went_off("overgear adopt t1")  # the plain run went off
        with mock.patch("sys.argv", ["__main__.py", powerlog.FLAG, "adopt", "t1"]), mock.patch.dict(os.environ, {powerlog.ENV_FLAG: "1"}):
            with series.gpu_lock(self.notes.append):  # the flagged run is the same step: it is let go and clears the record
                pass
        with mock.patch("sys.argv", ["__main__.py", "adopt", "t1"]):
            with series.gpu_lock(self.notes.append):  # and the plain one that follows it is a start like another
                pass
        self.went_off("overgear adopt t1", number=2)  # a power-off during a run that had the flag is recorded under the step without it...
        with mock.patch("sys.argv", ["__main__.py", "adopt", "t1"]), mock.patch.dict(os.environ, {powerlog.ENV_FLAG: ""}):
            with self.assertRaises(powerlog.PowerOffError):  # ...and the next plain run is matched by it
                with series.gpu_lock(self.notes.append):
                    self.fail("the body ran")

    def test_a_series_that_is_stopped_for_it_goes_on_with_resume_and_the_flag_for_one_start(self):
        self.create()
        self.went_off("series s1 of t1")
        fake, events = self.serve()
        with self.assertRaises(powerlog.PowerOffError):
            self.run_series()
        self.assertEqual(fake.calls, [])
        self.assertIn("PowerOffError", self.diario())  # the journal says why the series stopped
        with mock.patch.dict(os.environ, {powerlog.ENV_FLAG: "1"}):
            result = self.resume_series()
        self.assertEqual(sorted(result["arms"]), ["A1", "A2", "B1", "B2"])
        self.assertTrue(os.path.exists(os.path.join(self.power, powerlog.AFTER_FILE)))
        self.assertEqual(self.resume_series()["arms"].keys(), result["arms"].keys())  # finished: nothing is held again

    def test_a_power_off_is_a_series_error_of_no_command_but_the_command_line_prints_its_sentence_and_exits_1(self):
        self.create()
        self.went_off("series s1 of t1")
        code, out, err = self.cli("series", "run", "t1", "s1")
        self.assertEqual(code, 1)
        self.assertIn("overgear: the machine went off at 2026-12-20T01:05:35", err)
        self.assertNotIn("Traceback", err)


class LauncherBackTest(SeriesBase):
    """The finding of 2026-12-18 (16, found on the way): a series that starts while the launcher is down measures with the GPU lock alone, and the launcher, which its unit brings
    back three seconds later, loads the driver's next model beside it. A launcher that its unit is bringing back is waited for; one that has no unit is not."""

    def hold(self, listens, state, wait_s=fast.HANG_S):
        """The calls, in order, of `hold_gpu` over a launcher whose looks give `listens` (one answer for each look, the last for the rest) and a unit in `state`; and the reservation's id."""
        calls, answers = [], list(listens)

        def listening(url):
            calls.append("listens")
            return answers.pop(0) if len(answers) > 1 else answers[0]

        def unit(name):
            calls.append("unit %s" % name)
            return state

        @contextlib.contextmanager
        def reservation(*args, **kwargs):
            calls.append("reserve")
            yield "r1"

        with mock.patch.object(series, "_launcher_answers", listening), mock.patch.object(series, "_unit_state", unit), \
                mock.patch.object(launcher, "reservation", reservation), mock.patch.object(series, "LAUNCHER_BACK_WAIT_S", wait_s), \
                mock.patch.object(series, "LAUNCHER_BACK_POLL_S", 0.01), series.hold_gpu(self.cfg, "test", self.notes.append) as rid:
            pass
        return calls, rid

    def test_a_launcher_that_its_unit_is_bringing_back_is_waited_for_and_the_gpu_is_reserved_at_it(self):
        calls, rid = self.hold([False, False, True], "activating")
        self.assertEqual(calls, ["listens", "unit firemine-serve", "listens", "unit firemine-serve", "listens", "reserve"])
        self.assertEqual(rid, "r1")
        self.assertEqual([note for note in self.notes if "waiting for it" in note],
                         ["the launcher does not answer and its unit firemine-serve is activating: waiting for it, up to 900 s, so that the GPU is reserved at it and not held with the lock alone"])

    def test_a_launcher_that_is_there_is_not_waited_for_and_its_unit_is_not_asked(self):
        self.assertEqual(self.hold([True], "active")[0], ["listens", "reserve"])

    def test_a_machine_with_no_unit_or_one_that_was_stopped_waits_for_nothing(self):
        for state in (None, "inactive", "failed"):
            with self.subTest(state=state):
                self.assertEqual(self.hold([False], state)[0], ["listens", "unit firemine-serve", "reserve"])

    def test_a_launcher_whose_unit_is_stopping_may_be_restarting_and_is_waited_for(self):
        self.assertEqual(self.hold([False, True], "deactivating")[0], ["listens", "unit firemine-serve", "listens", "reserve"])

    def test_a_port_that_accepts_the_connection_and_answers_nothing_is_no_launcher(self):
        """A launcher that has got SIGTERM no longer serves, but its port still takes the connection (2026-12-22: a hold begun half a second after the stop
        found it "there", was cut, and went on with the GPU lock alone beside the clip that the new launcher ran again)."""
        class Answer(http.server.BaseHTTPRequestHandler):  # 501 to a method that it does not have: an answer all the same
            def log_message(self, *args):
                pass

        with socket.create_server(("127.0.0.1", 0)) as mute:
            def cut():
                connection = mute.accept()[0]
                connection.recv(4096)
                connection.close()
            threading.Thread(target=cut, daemon=True).start()
            self.assertFalse(series._launcher_answers("http://127.0.0.1:%d" % mute.getsockname()[1]))
        with http.server.HTTPServer(("127.0.0.1", 0), Answer) as server:
            threading.Thread(target=server.handle_request, daemon=True).start()
            self.assertTrue(series._launcher_answers("http://127.0.0.1:%d" % server.server_address[1]))

    def test_a_launcher_that_does_not_come_back_in_time_is_given_up_and_the_lock_alone_holds_the_gpu(self):
        calls, rid = self.hold([False], "activating", wait_s=0.05)
        self.assertEqual(calls[-1], "reserve")
        self.assertGreater(calls.count("listens"), 1)

    def test_no_wait_at_all_when_the_limit_is_zero_and_the_unit_is_not_even_asked(self):
        self.assertEqual(self.hold([False], "activating", wait_s=0.0)[0], ["listens", "reserve"])

    def test_the_unit_state_is_what_systemctl_says_and_none_when_it_says_nothing(self):
        done = lambda code, out: mock.Mock(returncode=code, stdout=out)
        with mock.patch.object(subprocess, "run", return_value=done(0, "activating\n")) as run:
            self.assertEqual(series._unit_state("firemine-serve"), "activating")
        self.assertEqual(run.call_args.args[0], ["systemctl", "--user", "show", "--property=ActiveState", "--value", "firemine-serve"])
        for answer in (done(1, ""), done(0, "\n")):
            with mock.patch.object(subprocess, "run", return_value=answer):
                self.assertIsNone(series._unit_state("firemine-serve"))
        for error in (FileNotFoundError("systemctl"), subprocess.TimeoutExpired("systemctl", 5)):
            with mock.patch.object(subprocess, "run", side_effect=error):
                self.assertIsNone(series._unit_state("firemine-serve"))

    def test_an_address_that_nothing_listens_at_is_not_listening_and_one_that_accepts_is(self):
        self.assertFalse(series._launcher_answers(refused_url()))
        fake = FakeLauncher()
        self.addCleanup(fake.close)
        self.assertTrue(series._launcher_answers(fake.url))


class LostReservationTest(SeriesBase):
    """A reservation that the launcher dropped while its holder lived (the renewal was answered 404: `launcher.lost`) lets the next `/v1` request load a model beside the arm that
    runs. The series reads it after every arm: that arm is DISTURBED with the reason, and the arms that are left run in a new reservation. How a loss is seen and what it makes of an arm is tested with the rule
    `repeat_disturbed` off; `RepeatTest` has the arm that is run again."""

    OVERRIDES = {**SeriesBase.OVERRIDES, "repeat_disturbed": 0}
    WHY = "the launcher holds no GPU reservation for this command any more (launcher answered 404 unknown_reservation: gone): it was dropped or the launcher restarted"

    def recording(self) -> tuple:
        """(the holds that `launcher.reservation` yielded, in order; the patch that records them)."""
        holds: list = []
        real = launcher.reservation

        @contextlib.contextmanager
        def recording(*args, **kwargs):
            with real(*args, **kwargs) as rid:
                holds.append(rid)
                yield rid

        return holds, mock.patch.object(launcher, "reservation", recording)

    def lose(self, hold, why=None) -> None:
        """What the renewal thread does when the launcher answers a renewal 404."""
        hold.why = why or self.WHY
        hold.lost.set()

    def test_hold_gpu_gives_its_body_the_reservation(self):
        fake, events = self.serve()
        with series.hold_gpu(self.cfg, "test", self.notes.append) as rid:
            self.assertEqual(rid, "r1")
            self.assertIsInstance(rid, launcher.Hold)
            self.assertIsNone(launcher.lost(rid))
        with series.hold_gpu({**self.cfg, "port": unused_port()}, "test", self.notes.append) as rid:
            self.assertIsNone(rid)  # no launcher: the lock alone

    def test_an_arm_that_ran_after_the_reservation_was_lost_is_disturbed_with_the_reason_and_the_rest_run_in_a_new_hold(self):
        fake, events = self.serve()
        self.create()
        holds, recording = self.recording()
        log, spy = self.spy_arms(after=lambda spec, result: self.lose(holds[-1]) if spec.name == "B1" else None)
        with recording, spy:
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1", "B2", "A2"])
        self.assertEqual(len(holds), 2)  # the hold ended after B1 and the rest took another
        self.assertEqual(events, [("/api/gpu/reserve", []), ("/api/gpu/reserve", ["A1", "B1"]), ("/api/gpu/release", ["A1", "A2", "B1", "B2"])])  # none is released for the lost one
        self.assertEqual(self.progress()["disturbed"], {"B1": {"ok": False, "why": [self.WHY]}})
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arm B1 disturbed: %s)" % self.WHY)
        self.assertEqual({name: arm["disturbed"] for name, arm in result["arms"].items()}, {"A1": False, "B1": True, "B2": False, "A2": False})
        self.assertIn("arm B1: DISTURBED: " + self.WHY, self.notes)
        self.assertTrue([note for note in self.notes if "the hold ends after arm B1" in note and "2 arms that are left run in a new one" in note])
        self.assertIn("DISTURBED", self.file("RESULT.md"))
        self.assertTrue(self.lock_is_free())

    def test_a_hold_that_lost_its_reservation_is_not_followed_by_another_when_the_arm_that_ran_under_it_failed(self):
        fake, events = self.serve()
        arm_list, compare = self.abba(new=FailureTest.DIE)
        self.create(arm_list=arm_list, compare=compare)
        holds, recording = self.recording()
        log, spy = self.spy_arms(after=lambda spec, result: self.lose(holds[-1]) if spec.name == "B1" else None)
        with recording, spy:
            result = self.run_series()
        self.assertEqual((log, len(holds)), (["A1", "B1"], 1))
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)")
        self.assertFalse([note for note in self.notes if "run in a new one" in note])  # no arm is left to say so of

    def test_the_series_that_ends_with_a_lost_reservation_has_the_last_arm_disturbed_and_no_hold_after_it(self):
        fake, events = self.serve()
        self.create()
        holds, recording = self.recording()
        log, spy = self.spy_arms(after=lambda spec, result: self.lose(holds[-1]) if spec.name == "A2" else None)
        with recording, spy:
            result = self.run_series()
        self.assertEqual(len(holds), 1)
        self.assertEqual(self.progress()["disturbed"], {"A2": {"ok": False, "why": [self.WHY]}})
        self.assertTrue(result["arms"]["A2"]["disturbed"])
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arm A2 disturbed: %s)" % self.WHY)

    def test_the_exit_code_of_a_series_with_an_arm_that_ran_after_the_loss_is_3(self):
        self.create()
        holds: list = []

        @contextlib.contextmanager
        def hold(*args, **kwargs):  # the command line reads the launcher's address from the configuration file: a reservation of its own here
            holds.append(launcher.Hold("r1"))
            yield holds[-1]

        log, spy = self.spy_arms(after=lambda spec, result: self.lose(holds[-1]) if spec.name == "A1" else None)
        with mock.patch.object(launcher, "reservation", hold), spy:
            code, out, err = self.cli("series", "run", "t1", "s1", "--root", self.root)
        self.assertEqual((code, err), (3, ""))
        self.assertIn("not evaluated (arm A1 disturbed: ", out)

    def test_an_arm_that_was_disturbed_by_the_machine_and_by_the_loss_says_both(self):
        fake, events = self.serve()
        self.create()
        holds, recording = self.recording()
        bad = {"ok": False, "why": ["CPU 3.00 cores (limit 0.5)"], "busy_cores": 3.0}
        good = {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
        log, spy = self.spy_arms(after=lambda spec, result: self.lose(holds[-1]) if spec.name == "A1" else None)
        with recording, spy, mock.patch.object(series, "QUIET_WAIT_S", 0), mock.patch.object(gate, "quiet", side_effect=itertools.chain([bad], itertools.repeat(good))):
            result = self.run_series()
        self.assertEqual(self.progress()["disturbed"]["A1"]["why"], ["CPU 3.00 cores (limit 0.5)", self.WHY])
        self.assertIn("arm A1 disturbed: CPU 3.00 cores (limit 0.5), " + self.WHY, result["compare"][0]["w2"]["word"])

    def test_a_reservation_that_is_lost_before_the_first_arm_runs_no_arm_and_stops_the_series_with_the_reason(self):
        """The wait for the lock was long and the launcher dropped the reservation meanwhile: no arm may run under it."""
        fake, events = self.serve()
        self.create()
        real = launcher.reservation

        @contextlib.contextmanager
        def lost_at_once(*args, **kwargs):
            with real(*args, **kwargs) as rid:
                self.lose(rid)
                yield rid

        log, spy = self.spy_arms()
        with mock.patch.object(launcher, "reservation", lost_at_once), spy, self.assertRaises(launcher.LauncherError) as raised:
            self.run_series()
        self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
        self.assertEqual(log, [])
        self.assertEqual(self.progress()["finished"], [])
        self.assertTrue(self.lock_is_free())
        self.assertIn("series s1 stopped after 0 of 4 arms: LauncherError", self.diario())
        with spy:  # a resume takes a new reservation and goes on
            self.resume_series()
        self.assertEqual(log, ["A1", "B1", "B2", "A2"])

    def test_a_caller_that_holds_the_gpu_hands_its_reservation_over_and_the_series_stops_before_the_next_arm(self):
        """The batch runner holds the GPU for a turn: it cannot be ended and taken again from inside the series, so an arm that ran after the loss is disturbed and the next
        is not started."""
        fake, events = self.serve()
        self.create()
        log, spy = self.spy_arms(after=lambda spec, result: self.lose(hold) if spec.name == "B1" else None)
        with series.hold_gpu(self.cfg, "test", self.notes.append) as hold, spy:
            with self.assertRaises(launcher.LauncherError) as raised:
                series.run(self.c, "s1", self.cfg, root=self.root, note=self.notes.append, held=hold)
        self.assertEqual(raised.exception.code, "reservation_lost")
        self.assertEqual(log, ["A1", "B1"])
        self.assertEqual(self.progress()["finished"], ["A1", "B1"])
        self.assertEqual(list(self.progress()["disturbed"]), ["B1"])
        self.assertEqual(events.count(("/api/gpu/reserve", [])), 1)  # the series asked the launcher for nothing

    def test_an_arm_that_failed_after_the_loss_stops_the_series_of_a_caller_before_the_others_are_given_up(self):
        """The arm may have failed for the model that a request loaded beside it. The batch can run all the arms again of a series that stopped (`batch.stale_arms`), and none of one that has its result."""
        fake, events = self.serve()
        arm_list, compare = self.abba(new=FailureTest.DIE)
        self.create(arm_list=arm_list, compare=compare)
        log, spy = self.spy_arms(after=lambda spec, result: self.lose(hold) if spec.name == "B1" else None)
        with series.hold_gpu(self.cfg, "test", self.notes.append) as hold, spy:
            for turn in (self.run_series, self.resume_series):
                with self.subTest(turn.__name__):
                    with self.assertRaises(launcher.LauncherError) as raised:
                        turn(held=hold)
                    self.assertEqual(raised.exception.code, "reservation_lost")
                    self.assertEqual((log, self.progress()["finished"]), (["A1", "B1"], ["A1", "B1"]))
                    self.assertEqual(sorted(os.listdir(os.path.join(self.series_dir(), "arms"))), ["A1", "B1"])  # B2 and A2 have no record
                    self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))

    def test_a_loss_in_the_wait_for_the_card_after_an_arm_that_failed_gives_no_other_arm_up(self):
        self.serve()
        arm_list, compare = self.abba(new=FailureTest.DIE)
        self.create(arm_list=arm_list, compare=compare)
        log, spy = self.spy_arms()
        real = series.wait_for_card

        def card(root, note):
            if log[-1:] == ["B1"]:  # not the waits before A1 and before B1
                self.lose(hold)
            return real(root, note)

        with series.hold_gpu(self.cfg, "test", self.notes.append) as hold, spy, mock.patch.object(series, "wait_for_card", card):
            with self.assertRaises(launcher.LauncherError) as raised:
                self.run_series(held=hold)
        self.assertEqual(raised.exception.code, "reservation_lost")
        self.assertEqual((log, sorted(os.listdir(os.path.join(self.series_dir(), "arms")))), (["A1", "B1"], ["A1", "B1"]))  # B2 and A2 have no record
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))

    def test_a_loss_during_the_last_arm_of_a_caller_has_no_arm_to_stop(self):
        fake, events = self.serve()
        self.create("sw", "sweep", [self.arm("x", *FAST), self.arm("y", *FailureTest.DIE)], [{"old": ["x"], "new": ["y"], "workloads": ["w2"]}])
        log, spy = self.spy_arms(after=lambda spec, result: self.lose(hold) if spec.name == "y" else None)
        with series.hold_gpu(self.cfg, "test", self.notes.append) as hold, spy:
            result = series.run(self.c, "sw", self.cfg, root=self.root, note=self.notes.append, held=hold)
        self.assertEqual((log, result["compare"][0]["w2"]["word"]), (["x", "y"], "not evaluated (arm y failed)"))

    def test_a_caller_that_says_only_that_it_holds_the_gpu_is_not_second_guessed(self):
        fake, events = self.serve()
        self.create()
        log, spy = self.spy_arms()
        with series.hold_gpu(self.cfg, "test", self.notes.append) as hold, spy:
            self.lose(hold)
            series.run(self.c, "s1", self.cfg, root=self.root, note=self.notes.append, held=True)
        self.assertEqual(log, ["A1", "B1", "B2", "A2"])
        self.assertEqual(self.progress()["disturbed"], {})

    def test_a_reservation_that_the_launcher_really_dropped_is_seen_through_the_renewal(self):
        """End to end: the launcher answers a renewal 404; the renewal thread of `launcher.reservation` sets the loss, and the arm that was running is disturbed."""
        gone = {"error": {"code": "unknown_reservation", "message": "gone"}}

        def answer(path, n):
            if path == "/api/gpu/renew":
                return 404, gone
            return (204, None) if path == "/api/gpu/release" else (200, {"id": "r1"})

        fake = FakeLauncher(answer)
        self.addCleanup(fake.close)
        self.cfg["port"] = int(fake.url.rsplit(":", 1)[1])
        self.create()
        real = launcher.reservation

        def lost(spec):
            if spec.name == "A1":
                self.assertTrue(fast.until(lambda: any(note.startswith("GPU reservation LOST") for note in self.notes)), self.notes)

        with mock.patch.object(launcher, "reservation", lambda *args, **kwargs: real(*args, **{**kwargs, "ttl_s": 0.3})):  # a renewal every 0.1 s
            log, spy = self.spy_arms(before=lost)
            with spy:
                result = self.run_series()
        self.assertEqual(result["compare"][0]["w2"]["word"].split(": ")[0], "not evaluated (arm A1 disturbed")
        self.assertIn("holds no GPU reservation", self.progress()["disturbed"]["A1"]["why"][0])
        self.assertTrue([note for note in self.notes if note.startswith("GPU reservation LOST")])


    def test_a_reservation_dropped_in_the_last_seconds_of_an_arm_marks_that_arm_and_not_the_next(self):
        """The review of 2026-12-19 (M1): the renewal thread asks every 40 s, and the series read `launcher.lost` the moment an arm returned, so a drop in the 40 s before the end
        of an arm left it clean and marked the next one. The series asks now, once, when the arm has ended. Here the thread never gets its turn (a ttl of 120 s)."""
        gone = {"error": {"code": "unknown_reservation", "message": "gone"}}
        asked = []

        def answer(path, n):
            asked.append(path)
            if path == "/api/gpu/renew":
                return (404, gone) if n == 1 else (200, {"id": "r1"})  # the launcher dropped it in A1's last seconds, and holds the next one
            return (204, None) if path == "/api/gpu/release" else (200, {"id": "r1"})

        fake = FakeLauncher(answer)
        self.addCleanup(fake.close)
        self.cfg["port"] = int(fake.url.rsplit(":", 1)[1])
        self.create()
        result = self.run_series()
        self.assertEqual(result["compare"][0]["w2"]["word"].split(": ")[0], "not evaluated (arm A1 disturbed")
        self.assertEqual(list(self.progress()["disturbed"]), ["A1"])  # the arm that ran when it was dropped, and not B1
        self.assertIn("holds no GPU reservation", self.progress()["disturbed"]["A1"]["why"][0])
        self.assertEqual(asked.count("/api/gpu/renew"), 4)  # at the end of each arm: the first is 404, the hold ends there, and the rest run in a new reservation
        self.assertEqual(asked.count("/api/gpu/reserve"), 2)
        self.assertEqual(len([note for note in self.notes if note.startswith("GPU reservation LOST")]), 1)

    def test_confirm_is_what_the_renewal_thread_found_for_a_plain_id_and_for_no_launcher(self):
        self.assertIsNone(launcher.confirm(None))
        self.assertIsNone(launcher.confirm("r1"))
        hold = launcher.Hold("r1")
        self.assertIsNone(launcher.confirm(hold))  # nothing renews it: nothing to ask
        hold.why = "gone"
        hold.lost.set()
        self.assertEqual(launcher.confirm(hold), "gone")


class StartFailureTest(SeriesBase):
    """Two arms in a row whose engine never became ready suggest a hung GPU: the series stops there instead of spending the ready timeout on every arm that is left."""

    NEVER = ("--fake-load-s", "60", "--fake-die-after-s", "0.1")  # "engine exited with code 3 before it was ready"

    def sweep(self, names, fail, **overrides) -> None:
        self.create("sw", "sweep", [self.arm(name, *(self.NEVER if name in fail else FAST)) for name in names], [], overrides={**self.OVERRIDES, **overrides})

    def test_two_arms_in_a_row_that_did_not_start_stop_the_series_and_say_so(self):
        self.sweep("wxyz", fail="xy")
        log, spy = self.spy_arms()
        with spy, self.assertRaises(series.SeriesError) as raised:
            self.run_series("sw")
        self.assertEqual(log, ["w", "x", "y"])  # z is not tried
        text = str(raised.exception)
        self.assertTrue(text.startswith("Forse la scheda video non risponde: riavvia il PC. 2 arms in a row did not get their engine started"), text)
        self.assertIn("x: engine exited with code 3 before it was ready; y: engine exited with code 3 before it was ready", text)
        self.assertIn("scripts/overgear series resume t1 sw", text)
        self.assertNotIn("dmesg", text)  # the kernel's log is not the user's to read without his password
        self.assertEqual(self.progress("sw")["finished"], ["w", "x", "y"])  # both failed arms have their result: a resume does not try them again
        self.assertIn("series sw stopped after 3 of 4 arms: SeriesError: Forse la scheda video non risponde", self.diario())
        self.assertTrue(self.lock_is_free())
        with spy:  # a resume goes on with what is left, counting from none
            self.resume_series("sw")
        self.assertEqual(log, ["w", "x", "y", "z"])

    def test_a_start_that_worked_between_two_that_did_not_is_not_two_in_a_row(self):
        self.sweep("wxyz", fail="wy")
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["w", "x", "y", "z"])
        self.assertEqual({name: bool(arm["failed"]) for name, arm in result["arms"].items()}, {"w": True, "x": False, "y": True, "z": False})

    def test_an_arm_that_failed_after_its_engine_started_does_not_count(self):
        arm_list = [self.arm(name, "--fake-die-at-chunk", "3") for name in "xyz"]
        self.create("sw", "sweep", arm_list, [])
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["x", "y", "z"])
        self.assertTrue(all(arm["failed"].startswith("engine exited") for arm in result["arms"].values()))

    def test_the_count_is_a_rule(self):
        self.sweep("wxyz", fail="wx", max_start_failures=3)
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["w", "x", "y", "z"])  # two in a row were not enough to stop it
        self.sweep_again = None
        self.create("s3", "sweep", [self.arm(name, *self.NEVER) for name in "xyz"], [], overrides={**self.OVERRIDES, "max_start_failures": 3})
        log.clear()
        with spy, self.assertRaisesRegex(series.SeriesError, "3 arms in a row did not get their engine started"):
            self.run_series("s3")
        self.assertEqual(log, ["x", "y", "z"])

    def test_the_arms_of_an_abba_that_did_not_start_stop_it_in_one_hold(self):
        fake, events = self.serve()
        arm_list, compare = self.abba(new=self.NEVER)
        self.create(arm_list=arm_list, compare=compare)
        log, spy = self.spy_arms()
        with spy, self.assertRaisesRegex(series.SeriesError, "2 arms in a row did not get their engine started .*B1.*B2"):
            self.run_series()
        self.assertEqual(log, ["A1", "B1", "B2"])  # A2 is not run
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"])

    def test_a_caller_that_holds_the_gpu_stops_the_same_way(self):
        self.sweep("xyz", fail="xy")
        log, spy = self.spy_arms()
        with spy, self.assertRaisesRegex(series.SeriesError, "2 arms in a row"):
            series.run(self.c, "sw", self.cfg, root=self.root, note=self.notes.append, held=True)
        self.assertEqual(log, ["x", "y"])


class BrokenEngineTest(SeriesBase):
    """An update of the system that takes a part from under an engine, while the queue of the night runs, breaks it for every arm alike: the arms that are left have no result, and run once it is mended."""

    def test_the_series_stops_at_the_first_arm_whose_engine_lost_a_part_and_a_resume_runs_it(self):
        self.create()
        mends: list = []
        log, spy = self.spy_arms(before=lambda spec: mends.append(self.break_engine()) if spec.name == "B1" and not mends else None)
        with spy, self.assertRaisesRegex(arms.EngineBroken, "manca la libreria libvulkan.so.1"):
            self.run_series()
        self.assertEqual(log, ["A1", "B1"])  # B2 and A2 are not tried
        progress = self.progress()
        self.assertEqual((progress["finished"], progress["running"]), (["A1"], None))
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "arms", "B1", "arm.json")))
        self.assertIn("series s1 stopped after 1 of 4 arms: EngineBroken: Il motore", self.diario())
        self.assertTrue(self.lock_is_free())
        mends[0]()
        log.clear()
        with spy:
            result = self.resume_series()
        self.assertEqual(log, ["B1", "B2", "A2"])
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)

    def test_the_command_prints_the_sentence_and_exits_1(self):
        self.create()
        self.break_engine()
        code, _, err = self.cli("series", "run", "t1", "s1", "--root", self.root)
        self.assertEqual((code, err), (1, "overgear: Il motore llama-vulkan non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1.\n"))
        self.assertEqual(self.progress()["finished"], [])


class EstimateTest(unittest.TestCase):
    def test_the_mean_is_of_the_arms_that_ran_to_the_end(self):
        timing = {"A1": {"start": 0.0, "end": 100.0, "failed": False}, "B1": {"start": 100.0, "end": 103.0, "failed": True},
                  "B2": {"start": 103.0, "end": 303.0, "failed": False}}
        self.assertEqual(series._estimate({"timing": timing}), 150.0)

    def test_there_is_no_estimate_before_an_arm_ran_to_the_end(self):
        self.assertIsNone(series._estimate({"timing": {}}))
        self.assertIsNone(series._estimate({"timing": {"A1": {"start": 0.0, "end": 3.0, "failed": True}}}))


class RamGateTest(SeriesBase):
    """The finding of 2026-12-18 (15-6): six arms were refused for memory 51.6 to 51.8 GiB free, 36 to 57 s after an engine crashed, at a margin that the matrix's own error spans.
    The memory is judged once (`RefusedInsideTheHoldTest`), and the arm after one that failed waits for the memory of the dead engine to come back."""

    DIE = ("--fake-die-at-chunk", "3")
    GIB = 1 << 30

    def setUp(self):
        super().setUp()
        self.notes.clear()  # what the campaign's own setup said

    def test_wait_for_memory_returns_at_once_when_enough_is_there_or_the_memory_cannot_be_read(self):
        with mock.patch.object(series, "_mem_available", side_effect=[60 * self.GIB]) as read:
            series.wait_for_memory(self.root, 50 * self.GIB, self.notes.append)
        self.assertEqual((read.call_count, self.notes), (1, []))
        with mock.patch.object(series, "_mem_available", return_value=None):
            series.wait_for_memory(self.root, 50 * self.GIB, self.notes.append)
        self.assertEqual(self.notes, [])

    def test_wait_for_memory_waits_until_the_memory_is_back_and_says_it_once(self):
        with mock.patch.object(series, "_mem_available", side_effect=[40 * self.GIB, 45 * self.GIB, 51 * self.GIB]) as read, mock.patch.object(series, "MEMORY_RECOVER_POLL_S", 0.01):
            series.wait_for_memory(self.root, 50 * self.GIB, self.notes.append)
        self.assertEqual(read.call_count, 3)
        self.assertEqual(self.notes, ["waiting for the memory of the arm that failed to come back: MemAvailable is 40.0 GiB, 50.0 GiB are wanted (up to 120 s)"])

    def test_wait_for_memory_gives_up_after_the_limit_and_says_how_far_it_was(self):
        with mock.patch.object(series, "_mem_available", return_value=40 * self.GIB), mock.patch.object(series, "MEMORY_RECOVER_POLL_S", 0.01), \
                mock.patch.object(series, "MEMORY_RECOVER_WAIT_S", 0.05):
            series.wait_for_memory(self.root, 50 * self.GIB, self.notes.append)
        self.assertEqual(self.notes[-1], "MemAvailable is 40.0 GiB after 0.05 s, 10.0 GiB below what the arm that failed started with: the next arm starts on the machine as it is")

    def test_the_arm_after_one_that_failed_waits_for_the_memory_it_started_with_less_two_gib_and_the_first_arm_and_the_arms_after_a_good_one_do_not(self):
        self.create(kind="sweep", arm_list=[self.arm("w"), self.arm("x", *self.DIE), self.arm("y", *self.DIE), self.arm("z")], compare=[])  # nothing is judged: every arm runs
        asked = []
        with mock.patch.object(series, "wait_for_memory", lambda root, wanted, note: asked.append((wanted, self.progress()["finished"]))):
            result = self.run_series()
        self.assertEqual({name: bool(arm["failed"]) for name, arm in result["arms"].items()}, {"w": False, "x": True, "y": True, "z": False})
        started = {name: read_json(os.path.join(self.series_dir(), "arms", name, "arm.json"))["memory_start"]["mem_available"] for name in ("x", "y")}
        self.assertEqual([finished for _, finished in asked], [["w", "x"], ["w", "x", "y"]])  # before y and before z: not before w (the first) nor x (w was good)
        self.assertEqual([wanted for wanted, _ in asked], [started["x"] - 2 * self.GIB, started["y"] - 2 * self.GIB])

    def test_an_arm_that_was_refused_before_its_engine_started_leaves_nothing_to_wait_for(self):
        ram = series._RamGate()
        ram.after({"failed": arms.REFUSED_PREFIX + "no room", "memory_start": None})
        self.assertEqual((ram.memory, ram.wanted), (True, None))
        ram.after({"failed": "engine exited with code 1 before it was ready", "memory_start": {"mem_available": 50 * self.GIB, "swap_used": 0}})
        self.assertEqual((ram.memory, ram.wanted), ("card", 48 * self.GIB))
        ram.after({"failed": None, "memory_start": {"mem_available": 40 * self.GIB, "swap_used": 0}})
        self.assertEqual((ram.memory, ram.wanted), ("card", None))


class FailureTest(SeriesBase):
    DIE = ("--fake-die-at-chunk", "3")

    def test_failed_arm_gives_not_evaluated(self):
        arm_list, compare = self.abba(new=self.DIE)
        self.create(arm_list=arm_list, compare=compare)
        res = self.run_series()
        cell = res["compare"][0]["w2"]
        self.assertEqual(cell["word"], "not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)")
        self.assertIsNone(cell["reached"])
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])  # a failed arm has its result and is not run again, and so has an arm that is not run for it
        self.assertEqual({name: moment["failed"] for name, moment in self.progress()["timing"].items()}, {"A1": False, "B1": True})  # the arms that ran
        self.assertTrue(res["arms"]["B1"]["failed"].startswith("engine exited"))
        self.assertIsNone(res["arms"]["A1"]["failed"])
        with open(os.path.join(self.series_dir(), "RESULT.md"), encoding="utf-8") as stream:
            self.assertIn("not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)", stream.read())

    def test_an_arm_that_repeats_itself_is_not_judged(self):
        """The new engine writes the same words to the cap of every answer, and fast: it is not `faster`, and the arms that only a verdict needed are not run."""
        names = ["w1", "w2"]
        loop = ("--loop-text", "the same words again ")
        self.create(arm_list=[self.arm("A", workloads=names), self.arm("B", *loop, workloads=names)], compare=[{"old": ["A"], "new": ["B"], "workloads": names}])
        config = self.timing_config("--chunks", "60", "--delay", "0.002")
        config["port"] = unused_port()
        res = self.run_series(config=config)
        self.assertEqual([cell["word"] for cell in res["compare"][0].values()], ["not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)"] * 2)
        self.assertIsNone(res["arms"]["A1"]["failed"], res["arms"]["A1"]["failed"])
        said = "the model repeats itself without end: 2 of 2 long answers turn in a circle (w1, w2), so its speed is no speed"
        self.assertEqual(res["arms"]["B1"]["failed"], said)
        self.assertIn(said, self.file("RESULT.md"))

    def test_one_failed_arm_is_enough(self):
        arm_list = [self.arm("x", *FAST), self.arm("y", *FAST), self.arm("z", *self.DIE)]
        self.create("sw", "sweep", arm_list, [{"old": ["x"], "new": ["y", "z"], "workloads": ["w2"]}])
        self.assertEqual(self.run_series("sw")["compare"][0]["w2"]["word"], "not evaluated (arm z failed)")

    def test_a_disturbed_arm_gives_not_evaluated(self):
        self.create(overrides={**self.OVERRIDES, "repeat_disturbed": 0})
        bad = {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": [(1, "make", 3.0)]}
        good = {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
        with mock.patch.object(series, "QUIET_WAIT_S", 0), mock.patch.object(gate, "quiet", side_effect=itertools.chain([bad], itertools.repeat(good))):
            res = self.run_series()
        self.assertEqual(res["compare"][0]["w2"]["word"], "not evaluated (arm A1 disturbed)")
        self.assertEqual(self.progress()["disturbed"], {"A1": {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": [[1, "make", 3.0]]}})
        self.assertTrue(res["arms"]["A1"]["disturbed"])
        self.assertFalse(res["arms"]["B1"]["disturbed"])
        self.assertTrue(any("DISTURBED" in note for note in self.notes))

    def test_a_label_from_an_interrupted_try_does_not_stick_to_the_arm_that_is_run_again(self):
        self.create()
        bad = {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": []}
        good = {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}

        def interrupted(spec, *args, **kwargs):
            raise KeyboardInterrupt

        with mock.patch.object(series, "QUIET_WAIT_S", 0), mock.patch.object(gate, "quiet", return_value=bad), \
                mock.patch.object(arms, "run_arm", interrupted), self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.assertEqual(list(self.progress()["disturbed"]), ["A1"])  # the label is in the dossier before the arm runs
        with mock.patch.object(gate, "quiet", return_value=good):
            res = self.resume_series()
        self.assertEqual(self.progress()["disturbed"], {})
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)

    def test_a_machine_that_settles_in_time_does_not_disturb_the_arm(self):
        self.create()
        bad = {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": []}
        good = {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
        with mock.patch.object(series, "QUIET_WAIT_S", 30), mock.patch.object(gate, "quiet", side_effect=itertools.chain([bad, bad], itertools.repeat(good))):
            res = self.run_series()
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)
        self.assertEqual(self.progress()["disturbed"], {})

    def test_a_machine_that_cannot_be_sampled_does_not_stop_the_series(self):
        self.create()
        with mock.patch.object(gate, "quiet", side_effect=gate.GateError("no disk sda")):
            res = self.run_series()
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)
        self.assertTrue(any("cannot sample" in note for note in self.notes))

    def test_a_card_that_stays_busy_stops_the_series_and_resume_goes_on(self):
        self.create()
        self.write_vram(3_000_000_000)
        log, patch = self.spy_arms()
        with patch, self.assertRaisesRegex(series.SeriesError, r"card not free after 0\.3 s: 3\.00 GB"):
            self.run_series()
        self.assertEqual(log, [])
        self.assertEqual(self.progress()["finished"], [])
        self.assertTrue(self.lock_is_free())
        self.write_vram(700_000_000)
        with patch:
            res = self.resume_series()
        self.assertEqual(log, ["A1", "B1", "B2", "A2"])
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)
        self.assertIn("series s1 stopped", self.diario())

    def test_a_card_that_is_taken_while_a_quiet_machine_is_waited_for_is_waited_for_again_and_so_is_the_machine(self):
        """The wait for a quiet machine takes up to 180 s: a program that took the card in it was what made the machine loud, and the arm, which ran when it was gone, was labelled with its noise."""
        self.create()
        real, waited = series._wait_for_quiet, []

        def quiet(root, name, note):
            waited.append(name)
            if len(waited) > 1:
                return real(root, name, note)
            self.write_vram(9_000_000_000)
            return {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": [[1, "python", 3.0]]}

        def note(text):
            self.notes.append(text)
            if "waiting for the card" in text:
                self.write_vram(700_000_000)  # the program ends

        with mock.patch.object(series, "_wait_for_quiet", quiet):
            res = series.run(self.c, "s1", self.cfg, root=self.root, note=note)
        self.assertEqual(waited, ["A1", "A1", "B1", "B2", "A2"])
        self.assertEqual([text for text in self.notes if "took the card" in text],
                         ["arm A1: another program took the card while a quiet machine was waited for: it has given it back, and a quiet machine is waited for again"])
        self.assertEqual(self.progress()["disturbed"], {})
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)

    def test_the_card_is_looked_at_through_its_wait_alone(self):
        """The tests of the batches stand in for the two waits on the real machine: a look of its own went round and round there for as long as another program held the card."""
        self.write_vram(20_100_000_000)
        with mock.patch.object(series, "wait_for_card", lambda root, note: None), mock.patch.object(series, "_wait_for_quiet", lambda root, name, note: None):
            self.assertIsNone(series._wait_for_machine(self.root, "A1", self.fail))

    def test_a_card_that_is_taken_right_before_an_engine_starts_stops_the_series_with_no_result_of_the_arm_and_resume_runs_it(self):
        """The arm's own look, after the series' waits: a failed arm would stay failed, and the word of the series "not evaluated", for a program that is gone when the series is resumed."""
        self.create()
        good = {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
        samples = []

        def quiet(*args, **kwargs):
            samples.append(1)
            if len(samples) == 2:  # the first is the series' own wait, the second the arm's, seconds before its engine
                self.write_vram(9_000_000_000)
            return dict(good)

        with mock.patch.object(gate, "quiet", quiet), self.assertRaisesRegex(gate.GateError, r"card not free after 0\.3 s: 9\.00 GB"):
            self.run_series()
        self.assertEqual((len(samples), self.progress()["finished"], self.progress()["running"]), (2, [], None))
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "arms", "A1", "arm.json")))
        self.assertTrue(self.lock_is_free())
        self.write_vram(700_000_000)
        res = self.resume_series()
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)

    def test_a_card_nobody_can_read_stops_the_series(self):
        self.create()
        os.remove(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_used"))
        with self.assertRaisesRegex(series.SeriesError, "cannot read the card"):
            self.run_series()
        self.assertTrue(self.lock_is_free())


class NoWordLeftRuleTest(unittest.TestCase):
    """`series.no_word_left`, on the `compare` of a SERIES.json and the `failed` of the arms that have a result."""

    DIED = "engine exited with code 3 during request 1 of 2 (w2 w2)"
    NEVER = "engine exited with code 3 before it was ready"
    REFUSED = arms.REFUSED_PREFIX + "llama-vulkan cannot run m: 2.0 GiB of weights do not fit"

    def compare(self, *sides: tuple) -> list:
        return [{"old": old.split(), "new": new.split(), "workloads": ["w2"], "targets": {}} for old, new in sides]

    def test_no_word_is_left_to_an_arm_when_every_comparison_it_is_in_has_an_arm_that_failed(self):
        one = self.compare(("A1 A2", "B1 B2"))
        self.assertIsNone(series.no_word_left(one, "B1", {}))
        self.assertIsNone(series.no_word_left(one, "B2", {"A1": None, "B1": None}))
        for failed in (self.DIED, self.REFUSED, "memory guard stopped the engine (mem_available) before it was ready"):
            with self.subTest(failed=failed):
                self.assertEqual(series.no_word_left(one, "B2", {"A1": None, "B1": failed}), "arm B1 failed, so no comparison of arm B2 can be judged")
        two = self.compare(("base1 base2", "x1"), ("base1 base2", "x2"))
        self.assertIsNone(series.no_word_left(two, "base2", {"base1": None, "x1": self.DIED}))  # x2 can still be compared with it
        self.assertIsNone(series.no_word_left(two, "x2", {"base1": None, "x1": self.DIED}))
        self.assertEqual(series.no_word_left(two, "base2", {"base1": None, "x1": self.DIED, "x2": self.REFUSED}), "arms x1, x2 failed, so no comparison of arm base2 can be judged")
        self.assertEqual(series.no_word_left(two, "x2", {"base1": self.DIED}), "arm base1 failed, so no comparison of arm x2 can be judged")

    def test_an_arm_that_is_in_no_comparison_is_never_left_out(self):
        self.assertIsNone(series.no_word_left([], "x", {"w": self.DIED}))  # a series that judges nothing
        self.assertIsNone(series.no_word_left(self.compare(("A", "B")), "x", {"A": self.DIED}))

    def test_an_engine_that_never_became_ready_takes_the_word_of_no_other_arm(self):
        one = self.compare(("A1 A2", "B1 B2"))
        self.assertIsNone(series.no_word_left(one, "B2", {"A1": None, "B1": self.NEVER}))  # the next arm tells a bad arm from a hung card (`max_start_failures`)
        self.assertEqual(series.no_word_left(one, "A2", {"A1": self.NEVER, "B1": self.DIED}), "arm B1 failed, so no comparison of arm A2 can be judged")

    def test_an_arm_that_was_disturbed_twice_takes_the_word_as_one_that_failed_does_and_says_by_what(self):
        one, two = self.compare(("A1 A2", "B1 B2")), self.compare(("base1 base2", "x1"), ("base1 base2", "x2"))
        loud = {"ok": False, "why": ["CPU 3.00 cores (limit 0.5)", "gone"]}
        self.assertEqual(series.no_word_left(one, "B2", {"A1": None, "B1": None}, {"B1": loud}), "arm B1 was disturbed twice (CPU 3.00 cores (limit 0.5), gone), so no comparison of arm B2 can be judged")
        self.assertEqual(series.no_word_left(one, "B2", {"A1": None, "B1": None}, {"B1": {"ok": False}}), "arm B1 was disturbed twice, so no comparison of arm B2 can be judged")  # a sample without reasons
        self.assertIsNone(series.no_word_left(two, "base2", {"base1": None, "x1": None}, {"x1": loud}))  # x2 can still be compared with it
        self.assertEqual(series.no_word_left(two, "base2", {"base1": None, "x1": self.DIED, "x2": None}, {"x2": loud}),
                         "arm x1 failed and arm x2 was disturbed twice (CPU 3.00 cores (limit 0.5), gone), so no comparison of arm base2 can be judged")
        self.assertIsNone(series.no_word_left([], "y", {"x": None}, {"x": loud}))  # a series that judges nothing
        self.assertIsNone(series.no_word_left(two, "base2", {"base1": None, "x1": None}, {}, ("x1",)))
        self.assertEqual(series.no_word_left(two, "base2", {"base1": None, "x1": None, "x2": None}, {"x1": {"ok": False}}, ("x2",)),
                         "arm x1 was disturbed twice and arm x2 was disturbed and not run again, so no comparison of arm base2 can be judged")
        self.assertEqual(series.no_word_left(self.compare(("a b", "x y")), "b", {"a": self.DIED, "x": None, "y": None}, {}, ("x", "y")),
                         "arm a failed and arms x, y were disturbed and not run again, so no comparison of arm b can be judged")

    def test_an_arm_off_a_card_with_room_takes_the_word_as_one_that_failed_does(self):
        one, two = self.compare(("A1 A2", "B1 B2")), self.compare(("base1 base2", "x1"), ("base1 base2", "x2"))
        self.assertEqual(series.no_word_left(one, "B2", {"A1": None, "B1": None}, away=("B1",)), "arm B1 was not all on the card, which had room for it, so no comparison of arm B2 can be judged")
        self.assertIsNone(series.no_word_left(two, "base2", {"base1": None, "x1": None}, away=("x1",)))  # x2 can still be compared with it
        self.assertEqual(series.no_word_left(two, "base2", {"base1": None, "x1": self.DIED, "x2": None}, away=("x2",)),
                         "arm x1 failed and arm x2 was not all on the card, which had room for it, so no comparison of arm base2 can be judged")
        self.assertEqual(series.no_word_left(two, "base2", {"base1": None, "x1": None, "x2": None}, away=("x1", "x2")),
                         "arms x1, x2 were not all on the card, which had room for them, so no comparison of arm base2 can be judged")
        self.assertIsNone(series.no_word_left([], "y", {"x": None}, away=("x",)))  # a series that judges nothing

    def test_an_arm_that_was_not_run_is_not_said_to_have_failed(self):
        left_out = arms.REFUSED_PREFIX + arms.NOT_RUN + "arm B1 failed, so no comparison of arm B2 can be judged"
        self.assertEqual(series.no_word_left(self.compare(("A1 A2", "B1 B2")), "A2", {"A1": None, "B1": self.DIED, "B2": left_out}), "arm B1 failed, so no comparison of arm A2 can be judged")
        self.assertTrue(arms.not_run(left_out))
        for failed in (None, "", self.DIED, self.NEVER, self.REFUSED):
            self.assertFalse(arms.not_run(failed), failed)


class NoWordLeftTest(SeriesBase):
    """A comparison with an arm that failed is "not evaluated" whatever its other arms read, so an arm that is in such comparisons only is not run: on 2026-12-10 five of them took 25
    minutes of the card (`brain-drafter`, `bump-mtp`). It gets a record that says why, in the place of a result, and the series ends as it would have."""

    DIE, NEVER = FailureTest.DIE, StartFailureTest.NEVER

    def sweep(self, names: str, *sides: tuple, **failing: tuple) -> None:
        """The sweep `sw` of the arms `names`, compared as `sides` say (the old names and the new ones); `failing` are the fake engine's arguments of an arm that is not to end well."""
        self.create("sw", "sweep", [self.arm(name, *failing.get(name, FAST)) for name in names.split()],
                    [{"old": old.split(), "new": new.split(), "workloads": ["w2"]} for old, new in sides])

    def words(self, result: dict) -> list:
        return [entry["w2"]["word"] for entry in result["compare"]]

    def failed_abba(self) -> None:
        arm_list, compare = self.abba(new=self.DIE)
        self.create(arm_list=arm_list, compare=compare)

    def killed(self, written: str, progress: dict) -> None:
        """Make the finished series `s1` one that a kill cut: of the arms that were not run only `written` have a record, `progress.json` is `progress` and there is no result."""
        for name in {"B2", "A2"} - set(written.split()):
            os.remove(os.path.join(self.series_dir(), "arms", name, "arm.json"))
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), name))
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), progress)

    def test_after_a_failed_arm_the_rest_of_an_abba_is_not_run(self):
        fake, events = self.serve()
        self.failed_abba()
        log, spy = self.spy_arms()
        real, waited = series.wait_for_card, []

        def card(root, note):
            waited.append(len(self.progress()["finished"]))
            return real(root, note)

        with spy, mock.patch.object(series, "wait_for_card", card), mock.patch.object(series, "wait_for_memory") as memory:
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1"])  # the engines that started
        self.assertEqual((set(waited), memory.call_count), ({0, 1}, 0))  # before A1 and before B1: nothing is waited for before an arm that is not run
        self.assertEqual(self.words(result), ["not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)"])
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"])
        progress = self.progress()
        self.assertEqual((progress["finished"], list(progress["timing"]), progress["running"]), (["A1", "B1", "B2", "A2"], ["A1", "B1"], None))
        for name in ("B2", "A2"):
            record = read_json(os.path.join(self.series_dir(), "arms", name, "arm.json"))
            self.assertEqual((record["failed"], record["argv"], record["requests"], record["started"]),
                             ("refused before the engine started: not run: arm B1 failed, so no comparison of arm %s can be judged" % name, [], [], None))
            self.assertIn("arm %s: FAILED: %s" % (name, record["failed"]), self.notes)
        self.assertIn("\nArms, in the order they ran: A1, B1. Not run: B2, A2.\n", self.file("RESULT.md"))

    def test_a_base_that_fails_first_ends_the_series(self):
        arm_list, compare = self.abba(old=self.DIE)
        self.create(arm_list=arm_list, compare=compare)
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series()
        self.assertEqual(log, ["A1"])
        self.assertEqual(self.words(result), ["not evaluated (arm A1 failed, arm A2 not run, arm B1 not run, arm B2 not run)"])

    def test_an_arm_that_is_refused_before_its_engine_starts_takes_the_word_too(self):
        def refuse(spec):
            if spec.name == "B1":
                raise arms.ArmError("llama-vulkan cannot run m: 2.0 GiB of weights do not fit")

        self.create()
        log, spy = self.spy_arms(before=refuse)
        with spy:
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1"])
        self.assertEqual(self.words(result), ["not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)"])

    def test_an_engine_that_never_became_ready_leaves_the_next_arm_to_run(self):
        self.sweep("x y z", ("x", "y z"), y=self.NEVER)
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["x", "y", "z"])  # z says whether y's engine or the card is at fault
        self.assertEqual(self.words(result), ["not evaluated (arm y failed)"])

    def test_a_disturbed_arm_leaves_the_others_to_run(self):
        self.create(overrides={**self.OVERRIDES, "repeat_disturbed": 0})
        bad = {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": []}
        good = {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
        log, spy = self.spy_arms()
        with spy, mock.patch.object(series, "QUIET_WAIT_S", 0), mock.patch.object(gate, "quiet", side_effect=itertools.chain([bad], itertools.repeat(good))):
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1", "B2", "A2"])
        self.assertEqual(self.words(result), ["not evaluated (arm A1 disturbed)"])

    def test_a_sweep_goes_on_for_the_entries_that_are_alive(self):
        self.sweep("base1 x1 x2 base2", ("base1 base2", "x1"), ("base1 base2", "x2"), x1=self.DIE)
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["base1", "x1", "x2", "base2"])
        self.assertEqual(self.words(result)[0], "not evaluated (arm x1 failed)")
        self.assertIn(self.words(result)[1], WORDS)

    def test_a_sweep_leaves_out_the_arms_of_the_entries_that_are_dead_and_runs_those_that_come_after_them(self):
        self.sweep("a x b y", ("a", "x"), ("b", "y"), a=self.DIE)
        log, spy = self.spy_arms()
        waited = []
        with spy, mock.patch.object(series, "wait_for_memory", lambda root, wanted, note: waited.append(self.progress("sw")["finished"])):
            result = self.run_series("sw")
        self.assertEqual(log, ["a", "b", "y"])
        self.assertEqual(self.words(result)[0], "not evaluated (arm a failed, arm x not run)")
        self.assertIn(self.words(result)[1], WORDS)
        self.assertEqual(waited, [["a", "x"]])  # b waits for the memory of the engine of a, whatever stands between them

    def test_a_sweep_whose_first_base_failed_runs_nothing_more(self):
        fake, events = self.serve()
        self.sweep("base1 x1 x2 base2", ("base1 base2", "x1"), ("base1 base2", "x2"), base1=self.DIE)
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["base1"])
        self.assertEqual(self.words(result), ["not evaluated (arm base1 failed, arm base2 not run, arm %s not run)" % name for name in ("x1", "x2")])
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"])  # no second hold for the arms that are not run

    def test_a_sweep_that_judges_nothing_runs_every_arm(self):
        self.sweep("x y z", x=self.DIE)
        log, spy = self.spy_arms()
        with spy:
            self.run_series("sw")
        self.assertEqual(log, ["x", "y", "z"])

    def test_a_caller_that_holds_the_gpu_gets_the_series_back_after_the_failed_arm(self):
        self.failed_abba()
        log, spy = self.spy_arms()
        with spy:
            result = self.run_series(held=True)
        self.assertEqual(log, ["A1", "B1"])
        self.assertEqual(self.words(result), ["not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)"])

    def test_a_card_that_is_not_free_after_the_failed_arm_stops_the_series_of_a_caller_before_the_others_are_given_up(self):
        """A program that still holds the card when the arm has ended may be why it failed: the batch stops for the state of the machine, and can run the series again when that is gone."""
        self.failed_abba()
        log, spy = self.spy_arms(after=lambda spec, result: self.write_vram(3_000_000_000) if spec.name == "B1" else None)
        with spy, self.assertRaisesRegex(series.SeriesError, "card not free"):
            self.run_series(held=True)
        self.assertEqual((log, self.progress()["finished"]), (["A1", "B1"], ["A1", "B1"]))
        self.assertEqual(sorted(os.listdir(os.path.join(self.series_dir(), "arms"))), ["A1", "B1"])
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))

    def test_a_later_turn_of_a_caller_gives_no_arm_up_either_while_the_card_is_not_free(self):
        """The stop says to run the batch again, and the program may still be there when that is done. A series whose arms were given up is finished for good; of one that stopped the batch runs all four arms
        again, once those that ran are old."""
        self.failed_abba()
        log, spy = self.spy_arms(after=lambda spec, result: self.write_vram(3_000_000_000) if spec.name == "B1" else None)
        with spy:
            for turn in (self.run_series, self.resume_series, self.resume_series):
                with self.assertRaisesRegex(series.SeriesError, "card not free"):
                    turn(held=True)
                self.assertEqual((log, self.progress()["finished"]), (["A1", "B1"], ["A1", "B1"]))
                self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))
            self.assertEqual(batch.stale_arms(self.series_dir(), time.time() + 3 * 3600)[0], ["A1", "B1"])
            self.write_vram(700_000_000)
            result = self.resume_series(held=True)
        self.assertEqual(log, ["A1", "B1"])  # on a free card no word is left, as in the turn of the failed arm
        self.assertEqual(self.words(result), ["not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)"])

    def test_a_resume_after_the_failed_arm_starts_no_engine_and_gives_the_same_result(self):
        """A kill between the failed arm and the last file of the series: the resume ends as the run would have, and it does not ask for the GPU, because the reservation alone would stop
        the user's brain. In the hold of a caller, which has the GPU, it ends the same way."""
        self.failed_abba()
        first = self.run_series()
        progress, text = self.progress(), self.file("RESULT.md")
        fake, events = self.serve()
        log, spy = self.spy_arms()
        for held, (written, listed) in itertools.product((False, True), (("", ""), ("B2", ""), ("B2", "B2"), ("B2 A2", "B2"), ("B2 A2", "B2 A2"))):
            with self.subTest(held=held, written=written, listed=listed), spy:
                self.killed(written, {**progress, "finished": ["A1", "B1", *listed.split()]})
                self.assertEqual(self.resume_series(held=held), first)
                self.assertEqual((self.progress(), self.file("RESULT.md")), (progress, text))
                self.assertEqual((log, events), ([], []))
        self.assertIn("series s1 resumed: 0 of 4 arms to run ()", self.diario())

    def test_a_failed_arm_that_a_resume_takes_over_leaves_the_others_out_too(self):
        self.failed_abba()
        first = self.run_series()
        progress = self.progress()
        self.killed("", {**progress, "finished": ["A1"], "timing": {"A1": progress["timing"]["A1"]}})  # the process ended between B1's file and its line
        log, spy = self.spy_arms()
        with spy:
            again = self.resume_series()
        self.assertEqual((log, again["compare"]), ([], first["compare"]))
        self.assertEqual({name: arm["taken_over"] for name, arm in again["arms"].items()}, {"A1": False, "B1": True, "B2": False, "A2": False})  # of an arm that was not run there was nothing to ask


class RepeatTest(SeriesBase):
    """A disturbed arm takes the word of every comparison that it is in, whatever the other arms read: 147.6 minutes of the series on disk ran after such an arm. It is run again at once, one time, before
    the next arm, and the second run is the arm; the first is kept in `disturbed/` of the arm's directory, for the reader and for no verdict."""

    WHY = "CPU 3.00 cores (limit 0.5)"
    LOUD = {"ok": False, "why": [WHY], "busy_cores": 3.0, "disk_kbps": 0.0, "top": [[1, "make", 3.0]]}
    QUIET = {"ok": True, "why": [], "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
    KFD = {"gpu": {"others_ms": 0.0, "other_kfd": [[31000, "ComfyUI"]]}}

    def setUp(self):
        super().setUp()
        self.burst = {"cpu_others": BURST}
        self.says = BURST_SAYS
        self.runs: collections.Counter = collections.Counter()  # how many times each arm ran to its end

    def path(self, *parts: str, sid: str = "s1") -> str:
        return os.path.join(self.series_dir(sid), "arms", *parts)

    def disturb(self, *which: tuple, sid: str = "s1", before=None, **marks):
        """`spy_arms` on the series `sid`, where every record says which run of its arm it is (`run`) and those of the runs `which`, (arm, its run), say `marks` too: by default a burst of other programs."""
        def mark(spec, result):
            self.runs[spec.name] += 1
            result.update(run=self.runs[spec.name], **((marks or self.burst) if (spec.name, self.runs[spec.name]) in which else {}))
            fsio.write_json(self.path(spec.name, "arm.json", sid=sid), result)

        return self.spy_arms(before=before, after=mark)

    def which_run(self, *parts: str, sid: str = "s1") -> int:
        return read_json(self.path(*parts, "arm.json", sid=sid))["run"]

    def test_a_disturbed_arm_is_run_again_before_the_next_one(self):
        fake, events = self.serve()
        self.create()
        log, spy = self.disturb(("B1", 1))
        with spy:
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1", "B1", "B2", "A2"])
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"])  # in the same hold
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)
        progress = self.progress()
        self.assertEqual((progress["finished"], list(progress["timing"]), progress["disturbed"]), (["A1", "B1", "B2", "A2"], ["A1", "B1", "B2", "A2"], {}))
        kept = progress["repeated"].pop("B1")
        self.assertEqual((progress["repeated"], kept["kept"], kept["why"]), ({}, "arms/B1/disturbed", [self.says]))
        self.assertLess(kept["start"], kept["end"])
        self.assertLessEqual(kept["end"], progress["timing"]["B1"]["start"])  # the times are of the first run, those of `timing` of the second
        self.assertEqual((self.which_run("B1", "disturbed"), self.which_run("B1")), (1, 2))
        self.assertTrue(os.path.isfile(self.path("B1", "disturbed", "engine.log")))  # everything that the first run wrote is beside its record
        self.assertIsNone(read_json(self.path("B1", "arm.json"))["earlier_attempt"])  # it was no attempt that a kill ended
        self.assertEqual({name: (arm["disturbed"], arm["repeated"]) for name, arm in result["arms"].items()}, {"A1": (False, None), "B1": (False, kept), "B2": (False, None), "A2": (False, None)})
        said = "arm B1: run again, because its first run was disturbed: %s; that run is kept in arms/B1/disturbed, and no figure here is of it" % self.says
        self.assertIn("\n- %s.\n" % said, self.file("RESULT.md"))
        self.assertIn(said, seriesresult.summary(result))  # the end of the job's log, and the campaign's journal
        self.assertIn("arm B1: DISTURBED: %s: it is run again, once; the run that was disturbed is kept in %s" % (self.says, self.path("B1", "disturbed")), self.notes)

    def test_every_disturbance_is_a_reason_to_run_the_arm_again(self):
        """Before its start, by the series' own wait or by the sample of the arm; while it runs, by another process on the card or by a burst of other programs."""
        held = "another process held the card while the arm ran: ComfyUI (31000)"
        for sid, marks, why in (("own", {"quiet_before": self.LOUD}, self.WHY), ("kfd", self.KFD, held), ("burst", self.burst, self.says)):
            with self.subTest(sid):
                self.runs.clear()
                self.create(sid, "sweep", [self.arm("x")], [])
                log, spy = self.disturb(("x", 1), sid=sid, **marks)
                with spy:
                    result = self.run_series(sid)
                self.assertEqual((log, result["arms"]["x"]["disturbed"], result["arms"]["x"]["repeated"]["why"]), (["x", "x"], False, [why]))
        self.create("wait", "sweep", [self.arm("x")], [])
        log, spy = self.disturb(sid="wait")
        with spy, mock.patch.object(series, "QUIET_WAIT_S", 0), mock.patch.object(gate, "quiet", side_effect=itertools.chain([self.LOUD], itertools.repeat(self.QUIET))):
            result = self.run_series("wait")
        self.assertEqual((log, result["arms"]["x"]["disturbed"], result["arms"]["x"]["repeated"]["why"]), (["x", "x"], False, [self.WHY]))
        self.assertEqual({**read_json(self.path("x", "disturbed", arms.DISTURBED_FILE, sid="wait")), "start": 0, "end": 0}, {**self.LOUD, "start": 0, "end": 0})  # the whole sample

    def test_the_kept_run_is_read_by_no_verdict(self):
        self.create("s1", "abba", *self.abba(old=FAST, new=FAST))  # about 100 tok/s: far under the bound below, on a busy PC too

        def absurd(spec, result):
            if spec.name == "B1" and not self.runs:
                self.runs["B1"] += 1
                result.update(self.burst, summary={"w2": {**result["summary"]["w2"], "median": 5000.0}}, requests=[{**record, "decode_tok_s": 5000.0} for record in result["requests"]])
                fsio.write_json(self.path("B1", "arm.json"), result)

        log, spy = self.spy_arms(after=absurd)
        with spy:
            result = self.run_series()
        self.assertEqual((log, read_json(self.path("B1", "disturbed", "arm.json"))["requests"][0]["decode_tok_s"]), (["A1", "B1", "B1", "B2", "A2"], 5000.0))
        second = read_json(self.path("B1", "arm.json"))
        cell = result["compare"][0]["w2"]
        self.assertEqual(cell["new"]["B1"], stats.describe([record["decode_tok_s"] for record in second["requests"] if record["timed"]]))
        self.assertLess(cell["new"]["B1"]["max"], 1000)
        self.assertEqual(result["arms"]["B1"]["summary"], second["summary"])
        with open(self.path("B1", "disturbed", "arm.json"), "w", encoding="utf-8") as stream:
            stream.write("no JSON")
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), name))
        self.assertEqual(self.resume_series(), result)  # judged again from the arms: the record that nobody can read is asked for nothing

    def test_an_arm_that_is_disturbed_twice_ends_its_comparison(self):
        """It is run again once and no more, and takes the word as an arm that failed does: the arms after it are not run, and the record of each names it and says by what it was disturbed."""
        fake, events = self.serve()
        self.create()
        log, spy = self.disturb(("B1", 1), ("B1", 2))
        with spy:
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1", "B1"])
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"])
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arm A2 not run, arm B1 disturbed: %s, arm B2 not run)" % self.says)
        self.assertEqual((self.progress()["finished"], list(self.progress()["timing"])), (["A1", "B1", "B2", "A2"], ["A1", "B1"]))
        for name in ("B2", "A2"):
            self.assertEqual(read_json(self.path(name, "arm.json"))["failed"],
                             "refused before the engine started: not run: arm B1 was disturbed twice (%s), so no comparison of arm %s can be judged" % (self.says, name))
        self.assertIn("\nArms, in the order they ran: A1, B1. Not run: B2, A2.\n", self.file("RESULT.md"))
        arm = result["arms"]["B1"]
        self.assertEqual((arm["disturbed"], arm["why_disturbed"], arm["repeated"]["why"]), (True, [self.says], [self.says]))
        self.assertIn("arm B1: DISTURBED: " + self.says, seriesresult.summary(result))
        self.assertEqual((self.which_run("B1", "disturbed"), self.which_run("B1")), (1, 2))
        log.clear()
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), name))
        with spy:
            self.assertEqual((self.resume_series(), log), (result, []))  # nor in a resume

    def test_a_machine_that_stays_loud_costs_a_comparison_one_second_run(self):
        """A program that holds the card or the processors for hours would else double every arm for no word."""
        self.create()
        log, spy = self.disturb(*itertools.product(("A1", "B1", "B2", "A2"), (1, 2)))
        with spy:
            result = self.run_series()
        self.assertEqual((log, result["compare"][0]["w2"]["word"]), (["A1", "A1"], "not evaluated (arm A1 disturbed: %s, arm A2 not run, arm B1 not run, arm B2 not run)" % self.says))

    def test_a_second_run_is_judged_by_the_rules_that_the_series_froze(self):
        """As its verdict is: 21 cores of other programs beside the second run take no word in a series that allows 30, and leave no arm out."""
        self.create(overrides={**self.OVERRIDES, "verdict": {"max_others_cores": 30}})

        def mark(spec, result):
            self.runs[spec.name] += 1
            result.update({"quiet_before": self.LOUD} if self.runs["B1"] == 1 else self.burst)
            fsio.write_json(self.path(spec.name, "arm.json"), result)

        log, spy = self.spy_arms(after=mark)
        with spy:
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1", "B1", "B2", "A2"])
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)

    def test_a_second_run_that_fails_on_a_loud_machine_makes_the_arm_one_that_failed(self):
        """And not one that was disturbed twice: an engine that was never ready leaves the others to run (`max_start_failures`), and the arms that are not run after one that died name its failure."""
        died = "arm B1 failed, so no comparison of arm B2 can be judged"
        for sid, failed, ran, why in (("never", NoWordLeftRuleTest.NEVER, ["A1", "B1", "B1", "B2", "A2"], None), ("died", NoWordLeftRuleTest.DIED, ["A1", "B1", "B1"], arms.REFUSED_PREFIX + arms.NOT_RUN + died)):
            with self.subTest(sid):
                self.runs.clear()
                self.create(sid)

                def mark(spec, result):
                    if spec.name == "B1":
                        self.runs["B1"] += 1
                        result.update(quiet_before=self.LOUD, failed=failed if self.runs["B1"] == 2 else None)
                        fsio.write_json(self.path("B1", "arm.json", sid=sid), result)

                log, spy = self.spy_arms(after=mark)
                with spy:
                    result = self.run_series(sid)
                self.assertEqual((log, result["arms"]["B2"]["failed"]), (ran, why))
                self.assertIn("arm B1 failed", result["compare"][0]["w2"]["word"])

    # The line that Nano's engine left on 2026-12-30 (series kernels9d, request 30 of 56), and the end of the `failed` of its arm, which is cut before the line says anything.
    ABORT = ("/usr/include/c++/16.1.1/bits/stl_vector.h:1253: std::vector<_Tp, _Alloc>::reference std::vector<_Tp, _Alloc>::operator[](size_type) [with _Tp = long unsigned int; _Alloc = "
             "std::allocator<long unsigned int>; reference = long unsigned int&; size_type = long unsigned int]: Assertion '__n < this->size()' failed.\n")
    ABORTED = "request 2 of 2 (w2) failed: the engine sent an error: the engine stopped unexpectedly (killed by signal 6 (SIGABRT, Aborted)): | /usr/include/c++/16.1.1/bits/stl_vector.; the next request restarts it"

    def abort(self, *which: tuple, line: str = ABORT, log: tuple = ("state", "logs", "engine-x.log"), sid: str = "s1"):
        """`spy_arms` where the runs `which`, (arm, its run), end as one does whose engine was killed, with `line` in the engine's log."""
        def mark(spec, result):
            self.runs[spec.name] += 1
            result.update(run=self.runs[spec.name])
            if (spec.name, self.runs[spec.name]) in which:
                result.update(failed=self.ABORTED)
                path = self.path(spec.name, *log, sid=sid)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8") as stream:
                    stream.write("[nc] experts=17.24 GiB\n" + line)
            fsio.write_json(self.path(spec.name, "arm.json", sid=sid), result)

        return self.spy_arms(after=mark)

    def test_an_arm_whose_engine_the_rocm_runtime_aborted_is_run_again(self):
        """The fault is the runtime's and strikes any engine on HIP at random, so it says nothing of the arm. An A-B-B-A lost its word to it on 2026-12-30. The line is in the log of the engine, which is
        a file of the Strata server's own directory or the output of the program itself."""
        for sid, log in (("server", ("state", "logs", "engine-x.log")), ("program", ("engine.log",))):
            with self.subTest(sid):
                self.runs.clear()
                self.create(sid)
                ran, spy = self.abort(("B1", 1), log=log, sid=sid)
                with spy:
                    result = self.run_series(sid)
                self.assertEqual(ran, ["A1", "B1", "B1", "B2", "A2"])
                self.assertIn(result["compare"][0]["w2"]["word"], WORDS)
                arm = result["arms"]["B1"]
                self.assertEqual((arm["failed"], arm["disturbed"], arm["repeated"]["why"]), (None, False, [arms.RUNTIME_ABORT]))
                self.assertEqual(read_json(self.path("B1", "disturbed", "arm.json", sid=sid))["failed"], self.ABORTED)

    def test_an_arm_that_the_runtime_aborts_twice_has_failed(self):
        self.create()
        ran, spy = self.abort(("B1", 1), ("B1", 2))
        with spy:
            result = self.run_series()
        self.assertEqual(ran, ["A1", "B1", "B1"])
        self.assertEqual((result["arms"]["B1"]["failed"], result["arms"]["B1"]["repeated"]["why"]), (self.ABORTED, [arms.RUNTIME_ABORT]))
        self.assertIn("arm B1 failed", result["compare"][0]["w2"]["word"])

    def test_an_arm_that_died_of_anything_else_is_not_run_again(self):
        """Another assertion of the same header is a fault of the engine's own, and so is every other death; and a rule of 0 runs nothing again."""
        other = self.ABORT.replace("long unsigned int", "int")
        for sid, line, overrides in (("other", other, None), ("silent", "", None), ("rule", self.ABORT, {**self.OVERRIDES, "repeat_disturbed": 0})):
            with self.subTest(sid):
                self.runs.clear()
                self.create(sid, **({"overrides": overrides} if overrides else {}))
                ran, spy = self.abort(("B1", 1), line=line, sid=sid)
                with spy:
                    result = self.run_series(sid)
                self.assertEqual((ran, result["arms"]["B1"]["repeated"]), (["A1", "B1"], None))

    def test_a_sweep_runs_an_arm_again_for_the_comparisons_that_are_alive_and_for_no_other(self):
        arm_list, sides = [self.arm(name) for name in ("base1", "x1", "x2", "base2")], [{"old": ["base1", "base2"], "new": [name], "workloads": ["w2"]} for name in ("x1", "x2")]
        for sid, twice, ran in (("one", ("x1",), ["base1", "x1", "x1", "x2", "base2", "base2"]), ("both", ("x1", "x2"), ["base1", "x1", "x1", "x2"]), ("base", ("base1",), ["base1", "base1"])):
            with self.subTest(sid):
                self.runs.clear()
                self.create(sid, "sweep", arm_list, sides)
                log, spy = self.disturb(*itertools.product(twice, (1, 2)), ("base2", 1), sid=sid)
                with spy:
                    words = [entry["w2"]["word"] for entry in self.run_series(sid)["compare"]]
                self.assertEqual(log, ran)  # base2 has its second run for the word of x2, and is not run when neither has one left
                if sid == "one":
                    self.assertEqual(words[0], "not evaluated (arm x1 disturbed: %s)" % self.says)
                    self.assertIn(words[1], WORDS)
                elif sid == "both":
                    self.assertEqual(words, ["not evaluated (arm base2 not run, arm %s disturbed: %s)" % (name, self.says) for name in twice])
                    self.assertEqual(read_json(self.path("base2", "arm.json", sid=sid))["failed"],
                                     "refused before the engine started: not run: arm x1 was disturbed twice (%s) and arm x2 was disturbed and not run again, so no comparison of arm base2 can be judged" % self.says)
                else:
                    self.assertEqual(words, ["not evaluated (arm base1 disturbed: %s, arm base2 not run, arm %s not run)" % (self.says, name) for name in ("x1", "x2")])

    def screen(self, *knobs: str, sid: str = "sw") -> None:
        """The sweep of `overgear screen`: each of the `knobs` is compared with the two bases, by itself."""
        self.create(sid, "sweep", [self.arm(name) for name in ("base1", *knobs, "base2")], [{"old": ["base1", "base2"], "new": [name], "workloads": ["w2"]} for name in knobs])

    def test_a_program_that_stays_costs_a_screen_one_second_run_and_not_one_for_every_knob(self):
        """Each knob is a comparison of its own, so none of them ended the second runs of the next: 13 knobs that a program stayed for cost 1 + 26 runs for no word. They cost 1 + 2 + 12 now."""
        for held in (False, True):
            with self.subTest(held=held):
                shutil.rmtree(self.series_dir("sw"), ignore_errors=True)
                self.runs.clear()
                self.screen("x1", "x2", "x3")
                log, spy = self.disturb(*itertools.product(("x1", "x2", "x3", "base2"), (1, 2)), sid="sw")
                with spy:
                    result = self.run_series("sw", held=held)
                self.assertEqual(log, ["base1", "x1", "x1", "x2", "x3"])
                self.assertEqual([entry["w2"]["word"] for entry in result["compare"]], ["not evaluated (arm base2 not run, arm %s disturbed: %s)" % (name, self.says) for name in ("x1", "x2", "x3")])
                self.assertEqual({name: (arm["disturbed"], arm["repeated"] is not None) for name, arm in result["arms"].items()},
                                 {"base1": (False, False), "x1": (True, True), "x2": (True, False), "x3": (True, False), "base2": (False, False)})
                self.assertEqual(result["arms"]["base2"]["failed"], "refused before the engine started: not run: arm x1 was disturbed twice (%s) and arms x2, x3 were disturbed and not run again, "
                                                                    "so no comparison of arm base2 can be judged" % self.says)
                self.assertFalse(os.path.exists(self.path("x2", "disturbed", sid="sw")))
                self.assertIn("arm x2: DISTURBED: %s: it is not run again, because arm x1 was disturbed in both of its runs and no arm has run on a quiet machine since" % self.says, self.notes)

    def test_a_quiet_arm_gives_a_screen_its_second_runs_back(self):
        """A program that stays from the second arm to the fourth. The two that it met after the one that was disturbed twice have one run and no word; the arms after it are as the arms of any series."""
        self.screen("x1", "x2", "x3", "x4")
        log, spy = self.disturb(*itertools.product(("x1", "x2", "x3"), (1, 2)), ("base2", 1), sid="sw")
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["base1", "x1", "x1", "x2", "x3", "x4", "base2", "base2"])
        words = [entry["w2"]["word"] for entry in result["compare"]]
        self.assertEqual(words[:3], ["not evaluated (arm %s disturbed: %s)" % (name, self.says) for name in ("x1", "x2", "x3")])
        self.assertIn(words[3], WORDS)
        self.assertEqual([name for name, arm in result["arms"].items() if arm["repeated"]], ["x1", "base2"])

    def test_a_series_that_judges_nothing_runs_every_arm_and_one_of_them_again_while_a_program_stays(self):
        """`y` failed, which says nothing about the machine. `v` ran on a quiet one: the second runs are back after it, for a second program, which stays too."""
        self.create("sw", "sweep", [self.arm("x"), self.arm("y", *FailureTest.DIE), self.arm("z"), self.arm("v"), self.arm("w"), self.arm("u")], [])
        log, spy = self.disturb(*itertools.product(("x", "z", "w", "u"), (1, 2)), sid="sw")
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["x", "x", "y", "z", "v", "w", "w", "u"])
        self.assertEqual([name for name, arm in result["arms"].items() if arm["disturbed"]], ["x", "z", "w", "u"])
        self.assertEqual([name for name, arm in result["arms"].items() if arm["failed"]], ["y"])
        for name, twice in (("z", "x"), ("u", "w")):
            self.assertIn("arm %s: DISTURBED: %s: it is not run again, because arm %s was disturbed in both of its runs and no arm has run on a quiet machine since" % (name, self.says, twice), self.notes)

    def test_a_resume_gives_no_second_run_that_the_series_would_not_have_given(self):
        """The arms' files say which of them were disturbed twice and which ran on a quiet machine since. The process ends after the run of `x2`, before and after its line, and after the first run of `x4`, which follows
        the quiet one of `x3`."""
        for where, name in (("before its first run is listed", "x2"), ("in the next arm", "x3"), ("before its first run is listed", "x4")):
            with self.subTest(where, name=name):
                def before(spec):
                    if where == "in the next arm" and spec.name == name and not cut:
                        cut.append(name)
                        raise KeyboardInterrupt

                shutil.rmtree(self.series_dir("sw"), ignore_errors=True)
                self.runs.clear()
                cut: list = []
                self.screen("x1", "x2", "x3", "x4")
                log, spy = self.disturb(*itertools.product(("x1", "x2"), (1, 2)), ("x4", 1), sid="sw", before=before)
                with spy, self.cut(where, name), self.assertRaises(KeyboardInterrupt):
                    self.run_series("sw")
                with spy:
                    result = self.resume_series("sw")
                self.assertEqual(self.runs, {"base1": 1, "x1": 2, "x2": 1, "x3": 1, "x4": 2, "base2": 1})
                self.assertEqual([entry["w2"]["word"] in WORDS for entry in result["compare"]], [False, False, True, True])

    def test_a_card_that_is_not_free_after_an_arm_that_was_disturbed_twice_stops_the_series_of_a_caller_before_the_others_are_given_up(self):
        """The program that disturbed the arm may hold the card still. The batch can run all the arms again of a series that stopped (`batch.stale_arms`), and none of one that has its result."""
        self.create()
        log, spy = self.disturb(("B1", 1), ("B1", 2))
        real = series.wait_for_card

        def card(root, note):
            if self.runs["B1"] == 2 and not freed:
                self.write_vram(3_000_000_000)
            return real(root, note)

        freed: list = []
        with spy, mock.patch.object(series, "wait_for_card", card):
            for turn in (self.run_series, self.resume_series):
                with self.subTest(turn.__name__), self.assertRaisesRegex(series.SeriesError, "card not free"):
                    turn(held=True)
                self.assertEqual((log, self.progress()["finished"], sorted(os.listdir(self.path()))), (["A1", "B1", "B1"], ["A1", "B1"], ["A1", "B1"]))  # B2 and A2 have no record
                self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))
            freed.append(self.write_vram(700_000_000))
            result = self.resume_series(held=True)
        self.assertEqual((log, result["compare"][0]["w2"]["word"]), (["A1", "B1", "B1"], "not evaluated (arm A2 not run, arm B1 disturbed: %s, arm B2 not run)" % self.says))

    def test_a_resume_reads_from_the_files_that_an_arm_was_disturbed_twice(self):
        """Killed after the second run, before its line or after some of the others were given up: no arm is run, whoever holds the GPU, and the words are the same."""
        self.create()
        log, spy = self.disturb(("B1", 1), ("B1", 2))
        with spy:
            first = self.run_series()
        progress = self.progress()
        log.clear()
        for held, (written, listed) in itertools.product((False, True), (((), ("A1",)), ((), ("A1", "B1")), (("B2",), ("A1", "B1")), (("B2", "A2"), ("A1", "B1", "B2")))):
            with self.subTest(held=held, written=written, listed=listed), spy:
                for name in {"B2", "A2"} - set(written):
                    os.remove(self.path(name, "arm.json"))
                for name in ("RESULT.json", "RESULT.md"):
                    os.remove(os.path.join(self.series_dir(), name))
                fsio.write_json(os.path.join(self.series_dir(), "progress.json"), {**progress, "finished": list(listed), "timing": {name: progress["timing"][name] for name in listed if name in progress["timing"]}})
                again = self.resume_series(held=held)
                self.assertEqual((log, again["compare"], self.progress()["finished"]), ([], first["compare"], ["A1", "B1", "B2", "A2"]))

    def test_an_arm_that_lost_the_reservation_in_both_of_its_runs_takes_no_third_hold(self):
        """What the series saw of an arm is not in the arm's own file: `progress.json` says it."""
        fake, events = self.serve()
        self.create()
        holds: list = []
        real = launcher.reservation

        @contextlib.contextmanager
        def recording(*args, **kwargs):
            with real(*args, **kwargs) as rid:
                holds.append(rid)
                yield rid

        def lose(spec):
            if spec.name == "B1":
                holds[-1].why = "gone"
                holds[-1].lost.set()

        log, spy = self.disturb(before=lose)
        with mock.patch.object(launcher, "reservation", recording), spy:
            result = self.run_series()
        self.assertEqual((log, events), (["A1", "B1", "B1"], [("/api/gpu/reserve", []), ("/api/gpu/reserve", ["A1"])]))  # none is released: both were lost
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arm A2 not run, arm B1 disturbed: gone, arm B2 not run)")

    def test_a_series_whose_rule_is_off_ends_as_today(self):
        self.create(overrides={**self.OVERRIDES, "repeat_disturbed": 0})
        log, spy = self.disturb(("B1", 1))
        with spy:
            result = self.run_series()
        self.assertEqual((log, result["compare"][0]["w2"]["word"]), (["A1", "B1", "B2", "A2"], "not evaluated (arm B1 disturbed: %s)" % self.says))
        self.assertEqual((self.progress()["repeated"], result["arms"]["B1"]["repeated"], os.path.exists(self.path("B1", "disturbed"))), ({}, None, False))

    def word_when(self, kept: dict, **ran: tuple) -> str:
        """The word of the finished series, judged again as if its arms had run at `ran` and the first runs of the arms `kept` at theirs: (start, end) in minutes."""
        progress = self.progress()
        for name, (start, end) in ran.items():
            progress["timing"][name].update(start=start * 60, end=end * 60)
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), progress)
        for name, (start, end) in kept.items():
            record = self.path(name, "disturbed", arms.DISTURBED_FILE)
            fsio.write_json(record, {**read_json(record), "start": start * 60, "end": end * 60})
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), name))
        return self.resume_series()["compare"][0]["w2"]["word"]

    def test_the_gap_and_the_quiet_check_hold_for_the_repeat(self):
        self.create()
        steps, loud = [], []
        log, spy = self.disturb(("B1", 1), before=lambda spec: steps.append("run " + spec.name))
        real_card, real_run = series.wait_for_card, series._run_arm

        def card(root, note):
            steps.append("card")
            return real_card(root, note)

        def sample(*args, **kwargs):
            if self.runs["B1"] == 1 and len(loud) < 2:  # the first run has ended: the machine is loud when the repeat is to begin, for two samples
                loud.append(self.LOUD)
                steps.append("loud")
                return self.LOUD
            steps.append("quiet")
            return self.QUIET

        def run_arm(*args, **kwargs):
            steps.append("arm")
            return real_run(*args, **kwargs)

        with spy, mock.patch.object(series, "wait_for_card", card), mock.patch.object(series, "_run_arm", run_arm), mock.patch.object(gate, "quiet", sample), \
                mock.patch.object(series, "QUIET_WAIT_S", 600):  # a wait that does not run out
            self.assertIn(self.run_series()["compare"][0]["w2"]["word"], WORDS)
        first = steps.index("run B1")
        second = steps.index("run B1", first + 1)
        waits = steps[first + 1:second]
        waits = waits[waits.index("arm"):]
        self.assertEqual((waits[:5], set(waits[5:]) - {"card"}), (["arm", "card", "loud", "loud", "quiet"], set()))  # the card, then the quiet machine, then the engine: as before any arm
        kept = {"B1": (5, 10)}
        self.assertIn(self.word_when(kept, A1=(0, 5), B1=(29, 34), B2=(34, 39), A2=(39, 44)), WORDS)
        self.assertEqual(self.word_when(kept, A1=(0, 5), B1=(168, 173), B2=(173, 178), A2=(178, 183)), "not evaluated (arms ran 158 minutes apart)")  # cut after the first run, and gone on with hours later

    def test_a_long_first_run_does_not_put_the_arms_apart(self):
        """The arms of the largest model on disk take 55 to 73 minutes, and an A-B-B-A allows a wait of 20: while the first run was made the card was at work on the comparison, and it did not wait."""
        self.create()
        log, spy = self.disturb(("B1", 1))
        with spy:
            self.run_series()
        kept = {"B1": (60, 133)}
        self.assertIn(self.word_when(kept, A1=(0, 60), B1=(133, 193), B2=(193, 253), A2=(253, 313)), WORDS)
        self.assertEqual(self.word_when(kept, A1=(0, 60), B1=(158, 218), B2=(218, 278), A2=(278, 338)), "not evaluated (arms ran 25 minutes apart)")

    def test_a_first_run_from_before_the_first_arm_is_no_wait_of_the_arms(self):
        self.create()
        log, spy = self.disturb(("A1", 1))
        with spy:
            self.run_series()
        self.assertEqual(log, ["A1", "A1", "B1", "B2", "A2"])
        self.assertIn(self.word_when({"A1": (0, 5)}, A1=(605, 610), B1=(610, 615), B2=(615, 620), A2=(620, 625)), WORDS)  # cut after the first run of the first arm: the four that are judged ran back to back later

    def test_the_card_was_at_work_during_a_first_run_whose_start_is_cut_to_the_second(self):
        """The start in an `arm.json` has no fractions: by it a run can begin before the arm that it followed."""
        first, second, kept = (10.4, 10.9), (4391.0, 4400.0), (10.0, 4390.9)
        self.assertEqual(seriesresult.at_work([second, first], [kept]), [first, kept, second])
        self.assertEqual(seriesresult.at_work([(20.5, 30.0), second], [(10.0, 20.4)]), [(20.5, 30.0), second])  # it had ended when the first arm began
        self.assertEqual(seriesresult.at_work([], [kept]), [])

    def cut(self, where: str, name: str = "B1"):
        """A patch that ends the process (Ctrl-C) at `where` in the life of the repeat of the arm `name`; None: at no point."""
        def stop(*args, **kwargs):
            raise KeyboardInterrupt

        if where == "before its first run is listed":
            return mock.patch.object(launcher, "confirm", side_effect=lambda hold: stop() if self.runs[name] == 1 else None)
        if where == "before anything is moved":
            return mock.patch.object(arms, "keep_disturbed", stop)
        if where == "while the files are moved":
            real, moved = os.rename, []

            def rename(source, target):
                if self.path(name) + os.sep in os.path.abspath(source):
                    moved.append(source)
                    if len(moved) == 2:
                        stop()
                return real(source, target)

            return mock.patch.object(os, "rename", rename)
        if where == "before the kept run is listed":
            real_save = series._save
            return mock.patch.object(series, "_save", lambda directory, progress: stop() if progress["repeated"] else real_save(directory, progress))
        if where == "before the repeat is listed":
            return mock.patch.object(launcher, "confirm", side_effect=lambda hold: stop() if self.runs[name] == 2 else None)
        return contextlib.nullcontext()

    def test_a_resume_before_during_and_after_the_repeat(self):
        def before(spec):
            if self.stopping == "during the repeat" and self.runs["B1"] == 1 and spec.name == "B1":
                with open(self.path("B1", "engine.log"), "w", encoding="utf-8") as stream:
                    stream.write("a run that was killed")
                raise KeyboardInterrupt
            if self.stopping == "in the next arm" and spec.name == "B2":
                raise KeyboardInterrupt

        whole = None
        for where in ("never", "before its first run is listed", "before anything is moved", "while the files are moved", "before the kept run is listed", "during the repeat", "before the repeat is listed",
                      "in the next arm"):
            with self.subTest(where):
                self.runs.clear()
                self.stopping = where
                self.create()
                log, spy = self.disturb(("B1", 1), before=before)
                if where == "never":
                    with spy:
                        result = self.run_series()
                    whole = sorted(os.listdir(self.path("B1", "disturbed")))
                else:
                    with spy, self.cut(where), self.assertRaises(KeyboardInterrupt):
                        self.run_series()
                    self.stopping = None
                    with spy:
                        result = self.resume_series()
                self.assertEqual((self.runs, self.progress()["finished"]), ({"A1": 1, "B1": 2, "B2": 1, "A2": 1}, ["A1", "B1", "B2", "A2"]))
                self.assertIn(result["compare"][0]["w2"]["word"], WORDS)
                self.assertEqual((self.which_run("B1", "disturbed"), self.which_run("B1")), (1, 2))
                self.assertEqual(sorted(os.listdir(self.path("B1", "disturbed"))), whole)
                kept = self.progress()["repeated"]["B1"]
                self.assertEqual((kept["kept"], kept["why"], result["arms"]["B1"]["repeated"], result["arms"]["B1"]["disturbed"]), ("arms/B1/disturbed", [self.says], kept, False))
                self.assertEqual(os.path.isdir(self.path("B1", "killed-1")), where == "during the repeat")
                shutil.rmtree(self.series_dir())

    def test_a_series_that_was_cut_after_its_last_arm_repeats_it_before_it_is_judged(self):
        self.create()
        log, spy = self.disturb(("A2", 1))
        with spy, mock.patch.object(arms, "keep_disturbed", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])
        with spy:
            self.assertIn(self.resume_series()["compare"][0]["w2"]["word"], WORDS)
        self.assertEqual(log, ["A1", "B1", "B2", "A2", "A2"])
        self.assertIn("series s1 resumed: 1 of 4 arms to run (A2)", self.diario())

    def older(self, hours: float) -> None:
        """Every time that the series has on disk, `hours` earlier: those of `progress.json`, of the arms' own files and of the runs that were put aside."""
        back = hours * 3600
        progress = self.progress()
        for moment in progress["timing"].values():
            moment.update(start=moment["start"] - back, end=moment["end"] - back)
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), progress)
        for name in os.listdir(self.path()):
            record, kept = self.path(name, "arm.json"), self.path(name, "disturbed", arms.DISTURBED_FILE)
            if os.path.exists(record):
                ended, arm = os.path.getmtime(record), read_json(record)
                fsio.write_json(record, {**arm, "started": (datetime.datetime.fromisoformat(arm["started"]) - datetime.timedelta(hours=hours)).isoformat()})
                os.utime(record, (ended - back, ended - back))
            if os.path.exists(kept):
                fsio.write_json(kept, {**read_json(kept), "start": read_json(kept)["start"] - back, "end": read_json(kept)["end"] - back})

    def test_a_series_that_lacks_only_the_second_run_of_its_last_arm_runs_the_four_again_hours_later(self):
        """The batch goes on with it: that arm alone is of another hour of the machine than the three that ran, and the word was "not evaluated (arms ran 180 minutes apart)"."""
        for where in ("before its first run is listed", "before anything is moved", "while the files are moved", "before the kept run is listed"):
            with self.subTest(where):
                shutil.rmtree(self.series_dir(), ignore_errors=True)
                self.runs.clear()
                self.create()
                log, spy = self.disturb(("A2", 1))
                with spy, self.cut(where, "A2"), self.assertRaises(KeyboardInterrupt):
                    self.run_series()
                self.older(3)
                batch._Run.put_aside_stale(mock.Mock(), self.c, {"sid": "s1"}, self.series_dir())
                with spy:
                    result = self.resume_series()
                self.assertEqual(log, ["A1", "B1", "B2", "A2"] * 2)
                self.assertIn(result["compare"][0]["w2"]["word"], WORDS)
                self.assertEqual((sorted(os.listdir(os.path.join(self.series_dir(), "stale-1", "arms"))), self.progress()["repeated"]), (["A1", "A2", "B1", "B2"], {}))

    def test_an_arm_that_others_have_followed_is_not_run_again(self):
        """A series that an overgear without the repeat ran past its disturbed arm: the repeat is for the moment after the arm, and what ran since then stands where it is."""
        self.create()
        log, spy = self.disturb(("A1", 1))
        with spy, mock.patch.object(series, "run_again", return_value=False):
            result = self.run_series()
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), name))
        progress = self.progress()
        del progress["repeated"]  # as that overgear wrote it
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), progress)
        with spy:
            self.assertEqual(self.resume_series(), result)
        self.assertEqual((log, result["compare"][0]["w2"]["word"]), (["A1", "B1", "B2", "A2"], "not evaluated (arm A1 disturbed: %s)" % self.says))

    def test_a_failed_arm_is_not_repeated(self):
        """Neither one that died, nor one whose engine never became ready, nor one that was refused before its engine started: that the machine was loud too is not why they have no figure."""
        for sid, extra, refused, others in (("died", FailureTest.DIE, False, []), ("never", StartFailureTest.NEVER, False, ["z"]), ("refused", FAST, True, [])):
            with self.subTest(sid):
                def before(spec):
                    if refused and spec.name == "y":
                        raise arms.ArmError("llama-vulkan cannot run m: 2.0 GiB of weights do not fit")

                self.runs.clear()
                self.create(sid, "sweep", [self.arm("x"), self.arm("y", *extra), self.arm("z")], [{"old": ["x"], "new": ["y", "z"], "workloads": ["w2"]}])
                log, spy = self.disturb(("y", 1), sid=sid, before=before)
                with spy, mock.patch.object(series, "_wait_for_quiet", lambda root, name, note: dict(self.LOUD) if name == "y" else None):
                    result = self.run_series(sid)
                self.assertEqual(log, ["x", "y", *others])
                self.assertEqual((result["arms"]["y"]["repeated"], self.progress(sid)["repeated"], os.path.exists(self.path("y", "disturbed", sid=sid))), (None, {}, False))
                self.assertIn("arm y failed", result["compare"][0]["w2"]["word"])

    def test_a_repeat_that_fails_is_the_arm_that_failed(self):
        def refuse(spec):
            if self.runs["B1"] == 1:
                raise arms.ArmError("llama-vulkan cannot run m: 2.0 GiB of weights do not fit")

        self.create()
        log, spy = self.disturb(("B1", 1), before=refuse)
        with spy:
            result = self.run_series()
        self.assertEqual((log, result["compare"][0]["w2"]["word"]), (["A1", "B1", "B1"], "not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)"))
        self.assertEqual(result["arms"]["B1"]["repeated"]["why"], [self.says])

    def test_a_sweep_repeats_its_arm_in_the_hold_that_it_would_have_ended(self):
        """Before an arm has run to its end each hold is of one arm (there is no estimate): the arm and its repeat are one."""
        fake, events = self.serve("sw")
        self.create("sw", "sweep", [self.arm("x"), self.arm("y")], [])
        log, spy = self.disturb(("x", 1), sid="sw")
        with spy:
            self.run_series("sw")
        self.assertEqual(log, ["x", "x", "y"])
        self.assertEqual(events, [("/api/gpu/reserve", []), ("/api/gpu/release", ["x"]), ("/api/gpu/reserve", ["x"]), ("/api/gpu/release", ["x", "y"])])

    def test_an_arm_that_lost_the_reservation_is_run_again_first_in_a_new_hold(self):
        fake, events = self.serve()
        self.create()
        holds: list = []
        real = launcher.reservation

        @contextlib.contextmanager
        def recording(*args, **kwargs):
            with real(*args, **kwargs) as rid:
                holds.append(rid)
                yield rid

        def lose(spec):
            if spec.name == "B1" and len(holds) == 1:
                holds[-1].why = "gone"
                holds[-1].lost.set()

        log, spy = self.disturb(before=lose)
        with mock.patch.object(launcher, "reservation", recording), spy:
            result = self.run_series()
        self.assertEqual((log, len(holds)), (["A1", "B1", "B1", "B2", "A2"], 2))
        self.assertEqual(events, [("/api/gpu/reserve", []), ("/api/gpu/reserve", ["A1"]), ("/api/gpu/release", ["A1", "A2", "B1", "B2"])])
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)
        self.assertEqual(self.progress()["repeated"]["B1"]["why"], ["gone"])

    def test_a_caller_whose_reservation_was_lost_repeats_the_arm_when_the_series_goes_on(self):
        fake, events = self.serve()
        self.create()

        def lose(spec):
            if spec.name == "B1" and not self.runs["B1"]:
                hold.why = "gone"
                hold.lost.set()

        log, spy = self.disturb(before=lose)
        with series.hold_gpu(self.cfg, "test", self.notes.append) as hold, spy, self.assertRaises(launcher.LauncherError) as raised:
            self.run_series(held=hold)
        progress = self.progress()
        self.assertEqual((raised.exception.code, log, progress["finished"], list(progress["repeated"])), ("reservation_lost", ["A1", "B1"], ["A1"], ["B1"]))
        self.assertEqual((list(progress["timing"]), progress["disturbed"]), (["A1"], {}))  # B1 is an arm that has not run, for as long as the series waits
        with series.hold_gpu(self.cfg, "test", self.notes.append) as hold, spy:
            result = self.resume_series(held=hold)
        self.assertEqual(log, ["A1", "B1", "B1", "B2", "A2"])
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)


class ResumeTest(SeriesBase):
    def test_the_dossier_says_which_arms_finished(self):
        self.create()
        log, patch = self.interrupt_at(3)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.assertEqual(self.progress()["finished"], ["A1", "B1"])
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))
        self.assertTrue(self.lock_is_free())
        self.assertRegex(self.diario(), r"series s1 stopped after 2 of 4 arms: KeyboardInterrupt")

    def test_next_after_an_interruption_says_to_resume_and_after_the_resume_to_decide(self):
        for name in PHASES[: PHASES.index("confirm")]:
            self.c.skip(name, "x")
        self.c.start_phase("confirm")
        self.create()  # after the phase started: a series that was there before is not the phase's own, and an earlier series phase is not skipped over one with no result
        _, patch = self.interrupt_at(3)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.assertEqual(self.c.next_step(), "scripts/overgear run t1 -- series resume t1 s1")  # not a decision: there are no numbers yet
        self.resume_series()
        self.assertEqual(self.c.next_step(), 'scripts/overgear decide t1 confirm "<what you decided>"')

    def test_resume_runs_only_missing_arms(self):
        self.create()
        _, patch = self.interrupt_at(3)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        lock_before = read_json(os.path.join(self.series_dir(), "RULES.lock"))
        marks = {name: os.stat(os.path.join(self.series_dir(), "arms", name, "arm.json")).st_mtime_ns for name in ("A1", "B1")}
        log, patch = self.spy_arms()
        with patch:
            res = self.resume_series()
        self.assertEqual(log, ["B2", "A2"])  # in the frozen order, and only these
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])
        self.assertEqual(read_json(os.path.join(self.series_dir(), "RULES.lock")), lock_before)  # never frozen again
        for name, mark in marks.items():
            self.assertEqual(os.stat(os.path.join(self.series_dir(), "arms", name, "arm.json")).st_mtime_ns, mark)
        self.assertIn(res["compare"][0]["w2"]["word"], WORDS)
        self.assertTrue(os.path.exists(os.path.join(self.series_dir(), "RESULT.md")))
        self.assertIn("series s1 resumed: 2 of 4 arms to run (B2 A2)", self.diario())

    def test_resume_refuses_changed_rules(self):
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        path = os.path.join(self.series_dir(), "RULES.json")
        data = read_json(path)
        data["verdict"]["min_rel"] = 0.001
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        log, patch = self.spy_arms()
        with patch, self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm: frozen [0-9a-f]{64}, now [0-9a-f]{64}"):
            self.resume_series()
        self.assertEqual(log, [])
        self.assertTrue(self.lock_is_free())

    def test_rules_edited_between_two_arms_stop_the_series_before_the_next_arm(self):
        self.create()

        def edit(spec, result):
            if spec.name == "A1":
                path = os.path.join(self.series_dir(), "RULES.json")
                data = read_json(path)
                data["runs"] = 99
                with open(path, "w", encoding="utf-8") as stream:
                    json.dump(data, stream)

        log, patch = self.spy_arms(after=edit)
        with patch, self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm: frozen [0-9a-f]{64}, now [0-9a-f]{64}"):
            self.run_series()
        self.assertEqual(log, ["A1"])  # B1 never started
        self.assertEqual(self.progress()["finished"], ["A1"])
        self.assertTrue(self.lock_is_free())

    def test_rules_edited_during_the_series_refuse_the_verdict(self):
        self.create()

        def edit(spec, result):
            if spec.name == "A2":
                path = os.path.join(self.series_dir(), "RULES.json")
                data = read_json(path)
                data["notes"] = "edited after the last arm"
                with open(path, "w", encoding="utf-8") as stream:
                    json.dump(data, stream)

        _, patch = self.spy_arms(after=edit)
        with patch, self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
            self.run_series()
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))
        with self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
            self.resume_series()

    def test_an_arm_with_a_result_but_no_note_in_the_progress_is_taken_over_not_run_again(self):
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        path = os.path.join(self.series_dir(), "progress.json")
        data = read_json(path)
        data.update(finished=[], timing={})  # the process died between the arm's result and its progress note
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        log, patch = self.spy_arms()
        with patch:
            self.resume_series()
        self.assertEqual(log, ["B1", "B2", "A2"])
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])

    def test_an_arm_that_is_taken_over_a_day_later_counts_in_the_wait_between_the_arms(self):
        """The job was stopped between the arm's `arm.json` and its line in `progress.json` (the wait for the launcher's word on the reservation lies between the two) and the series was resumed the next day:
        the arm had no timing, so the three others were judged with it as four arms that ran back to back."""
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        arm_path = os.path.join(self.series_dir(), "arms", "A1", "arm.json")
        arm, ended = read_json(arm_path), int(time.time()) - 86400
        arm["started"] = datetime.datetime.fromtimestamp(ended - 300).astimezone().isoformat(timespec="seconds")
        fsio.write_json(arm_path, arm)
        os.utime(arm_path, (ended, ended))
        progress = self.progress()
        progress.update(finished=[], timing={})
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), progress)
        result = self.resume_series()
        self.assertEqual(self.progress()["timing"]["A1"], {"start": ended - 300, "end": ended, "failed": False, "taken_over": True})
        self.assertRegex(result["compare"][0]["w2"]["word"], r"^not evaluated \(arms ran 14[34]\d minutes apart\)$")

    def test_an_arm_that_is_taken_over_says_that_its_reservation_was_not_asked_about(self):
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        progress = self.progress()
        progress.update(finished=[], timing={})
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), progress)
        result = self.resume_series()
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)  # a minute later: the arms are one comparison
        self.assertEqual({name: arm["taken_over"] for name, arm in result["arms"].items()}, {"A1": True, "B1": False, "B2": False, "A2": False})
        said = "whether the launcher still held the GPU reservation when it ended was never asked"
        self.assertTrue(any(note.startswith("arm A1 has a result that progress.json did not list: taken over") and note.endswith(said) for note in self.notes), self.notes)
        self.assertIn("arm A1: taken over from a run that was interrupted: " + said, seriesresult.summary(result))
        self.assertIn("\n- arm A1: taken over from a run that was interrupted: %s.\n" % said, self.file("RESULT.md"))

    def test_an_arm_that_never_started_an_engine_is_taken_over_with_the_time_of_its_file(self):
        self.create()
        self.run_series()
        path = os.path.join(self.series_dir(), "arms", "B1", "arm.json")
        fsio.write_json(path, {**read_json(path), "started": None, "failed": "refused before the engine started: no memory"})
        progress = self.progress()
        progress["finished"].remove("B1")
        del progress["timing"]["B1"]
        series._adopt(self.series_dir(), ["A1", "B1", "B2", "A2"], progress, self.notes.append)
        written = os.path.getmtime(path)
        self.assertEqual(progress["timing"]["B1"], {"start": written, "end": written, "failed": True, "taken_over": True})

    def test_resume_of_a_finished_series_writes_the_result_again_and_runs_nothing(self):
        self.create()
        first = self.run_series()
        os.remove(os.path.join(self.series_dir(), "RESULT.json"))
        log, patch = self.spy_arms()
        with patch:
            again = self.resume_series()
        self.assertEqual(log, [])
        self.assertEqual(again, first)
        self.assertTrue(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))

    def test_resume_of_a_series_that_never_started_says_to_run_it(self):
        self.create()
        with self.assertRaisesRegex(series.SeriesError, "not started.*series run"):
            self.resume_series()

    def test_run_after_an_interruption_says_to_resume(self):
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        with self.assertRaisesRegex(series.SeriesError, "already started.*series resume"):
            self.run_series()

    def test_an_arm_the_launcher_could_not_set_up_stops_the_series_with_the_reason(self):
        arm_list, compare = self.abba()
        arm_list[1] = self.arm("B", options={"max_context": 999})  # the campaign's context is 8192: the invariant refuses B before it starts
        self.create(arm_list=arm_list, compare=compare)
        with self.assertRaises(arms.InvariantError):
            self.run_series()
        self.assertEqual(self.progress()["finished"], ["A1"])
        self.assertIn("series s1 stopped after 1 of 4 arms: InvariantError", self.diario())
        self.assertTrue(self.lock_is_free())

    def test_a_model_file_that_changes_between_two_arms_stops_the_series_at_the_next_one(self):
        self.create()
        log, patch = self.spy_arms(after=lambda spec, result: os.utime(self.model, ns=(1, 1)) if spec.name == "A1" else None)
        with patch, self.assertRaisesRegex(arms.InvariantError, "^files: .* changed since intake"):
            self.run_series()
        self.assertEqual(log, ["A1", "B1"])
        self.assertEqual(self.progress()["finished"], ["A1"])
        self.assertIn("series s1 stopped after 1 of 4 arms: InvariantError", self.diario())
        self.assertTrue(self.lock_is_free())


class ArmGapTest(SeriesBase):
    """The finding of 2026-12-19 (fix2-batch, 12-3): an A-B-B-A that was cut and went on hours later was judged as a comparison made back to back (the arms of `c3-drafter` ran 158
    minutes apart). The batch puts such a series aside while it is cut (`batch.stale_arms`); a series that finished so says it in its cells, by one limit that is a rule."""

    def later(self, sid: str, minutes: float, *names: str) -> dict:
        """The arms `names` ran `minutes` later than they did (as `progress.json` says), and RESULT.* written again from the arms."""
        path = os.path.join(self.series_dir(sid), "progress.json")
        progress = read_json(path)
        for name in names:
            progress["timing"][name]["start"] += minutes * 60
            progress["timing"][name]["end"] += minutes * 60
        fsio.write_json(path, progress)
        for result in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(sid), result))
        return self.resume_series(sid)

    def test_a_finished_a_b_b_a_whose_arms_ran_hours_apart_judges_nothing_and_says_how_far(self):
        self.create()
        self.run_series()
        result = self.later("s1", 158, "B2", "A2")
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arms ran 158 minutes apart)")
        self.assertIn("not evaluated (arms ran 158 minutes apart)", self.file("RESULT.md"))
        self.assertIn("compare 1: old A1+A2, new B1+B2\n  w2: not evaluated (arms ran 158 minutes apart)", "\n".join(seriesresult.summary(result)))

    def test_arms_that_ran_one_after_the_other_are_judged_as_before(self):
        self.create()
        result = self.run_series()
        self.assertNotIn("minutes apart", result["compare"][0]["w2"]["word"])
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)
        self.assertEqual(self.later("s1", 19, "B2", "A2")["compare"][0]["w2"]["word"] in WORDS, True)  # a wait of 19 minutes is inside the 20 of the rule

    def test_the_limit_is_a_rule_of_the_series_with_20_minutes_by_default(self):
        self.assertEqual(rules.DEFAULTS["verdict"]["max_arm_gap_minutes"], 20)
        self.create(overrides={**self.OVERRIDES, "verdict": {"max_arm_gap_minutes": 200}})
        self.run_series()
        self.assertIn(self.later("s1", 158, "B2", "A2")["compare"][0]["w2"]["word"], WORDS)
        self.assertEqual(read_json(os.path.join(self.series_dir(), "RULES.json"))["verdict"]["max_arm_gap_minutes"], 200)

    def test_the_arms_of_a_sweep_are_far_apart_by_design_and_are_not_told_off_for_it(self):
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [{"old": ["x"], "new": ["y"], "workloads": ["w2"]}])
        self.run_series("base")
        self.assertIn(self.later("base", 300, "y")["compare"][0]["w2"]["word"], WORDS)

    def test_an_arm_that_has_no_timing_is_left_out_of_the_wait_and_the_others_are_not_judged_for_it(self):
        self.create()
        self.run_series()
        path = os.path.join(self.series_dir(), "progress.json")
        progress = read_json(path)
        del progress["timing"]["B1"]
        fsio.write_json(path, progress)
        for result in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), result))
        self.assertIn(self.resume_series()["compare"][0]["w2"]["word"], WORDS)


class DroppedSeriesTest(SeriesBase):
    """A series that `drop-series` gave up is read by nothing: `next` no longer asks for it and a decision no longer waits for it, so `run` and `resume` of it by hand would
    make arms for nobody."""

    def test_a_series_that_was_dropped_is_neither_run_nor_resumed_and_nothing_is_written(self):
        self.create()
        self.c.drop_series("s1", "the engine of its arms was replaced")
        log, patch = self.spy_arms()
        with patch:
            for call in (self.run_series, self.resume_series):
                with self.subTest(call=call.__name__), self.assertRaisesRegex(series.SeriesError, r"^series s1 was dropped: the engine of its arms was replaced$"):
                    call()
        self.assertEqual(log, [])
        for name in ("progress.json", "RULES.lock", "RESULT.json"):
            self.assertFalse(os.path.exists(os.path.join(self.series_dir(), name)), name)

    def test_a_series_that_was_started_and_then_dropped_is_not_resumed(self):
        self.create()
        _, patch = self.interrupt_at(3)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.c.drop_series("s1", "pin-0.2.31-mtp was never finished")
        before = self.progress()
        log, patch = self.spy_arms()
        with patch, self.assertRaisesRegex(series.SeriesError, r"^series s1 was dropped: pin-0.2.31-mtp was never finished$"):
            self.resume_series()
        self.assertEqual((log, self.progress()), ([], before))

    def test_a_dropped_series_whose_file_is_unreadable_is_refused_all_the_same(self):
        self.create()
        with open(os.path.join(self.series_dir(), "DROPPED.json"), "w", encoding="utf-8") as stream:
            stream.write("{")
        with self.assertRaisesRegex(series.SeriesError, r"^series s1 was dropped: its DROPPED.json cannot be read$"):
            self.run_series()


class RefusedInsideTheHoldTest(SeriesBase):
    """An arm that `arms.run_arm` refuses before it starts an engine, for what the memory left says (a K/V type that does not fit, a context
    the card cannot hold), is a failed arm: the series goes on with the next one and a resume does not try it again. A refusal that breaks
    the contract (`arms.InvariantError`) still stops the series. The memory is judged for the arms of a run until one has passed (`series._RamGate`): the first arms here. The sweep
    judges nothing: in one that does, an arm that is refused takes the word of its comparisons, and the arms that are left only for those are not run (`NoWordLeftTest`)."""

    def short_of_memory(self) -> None:
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (100 << 20))
        self.write_meminfo(avail_kb=1024 * 1024)

    def enough_memory(self) -> None:
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (24560 << 20))
        self.write_meminfo()

    def short_for(self, refused: str):
        """`spy_arms(before=...)` that leaves the machine short of memory for the arm `refused` only."""
        return self.spy_arms(before=lambda spec: self.short_of_memory() if spec.name == refused else self.enough_memory())

    def sweep(self, sid: str = "sw") -> str:
        return self.create(sid, "sweep", [self.arm("a"), self.arm("b"), self.arm("c")], [])

    def arm_record(self, name: str, sid: str = "sw") -> dict:
        return read_json(os.path.join(self.series_dir(sid), "arms", name, "arm.json"))

    def test_an_arm_that_the_memory_refuses_fails_alone_and_the_series_goes_on_with_the_next(self):
        self.sweep()
        log, patch = self.short_for("a")
        with patch:
            result = self.run_series("sw")
        self.assertEqual(log, ["a", "b", "c"])
        self.assertEqual({name: arm["failed"] is not None for name, arm in result["arms"].items()}, {"a": True, "b": False, "c": False})
        self.assertRegex(result["arms"]["a"]["failed"], r"^refused before the engine started: llama-vulkan cannot run .*: .* of weights do not fit")
        record = self.arm_record("a")
        self.assertEqual((record["name"], record["engine"], record["options"], record["requests"], record["argv"], record["pgid"]),
                         ("a", "llama-vulkan", {"max_context": CONTEXT}, [], [], None))  # the planned options: nothing was started
        self.assertEqual(record["failed"], result["arms"]["a"]["failed"])
        self.assertIsNone(self.arm_record("b")["failed"])
        progress = self.progress("sw")
        self.assertEqual(progress["finished"], ["a", "b", "c"])
        self.assertEqual({name: entry["failed"] for name, entry in progress["timing"].items()}, {"a": True, "b": False, "c": False})
        self.assertIsNone(progress["running"])
        self.assertTrue(any(line.startswith("arm a: FAILED: refused before the engine started") for line in self.notes))
        self.assertIn("series sw finished", self.diario())
        self.assertTrue(self.lock_is_free())

    def test_the_failed_arm_is_in_the_result_and_in_the_markdown(self):
        self.sweep()
        with self.short_for("a")[1]:
            self.run_series("sw")
        with open(os.path.join(self.series_dir("sw"), "RESULT.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertRegex(text, r"\ba\b.*refused before the engine started")

    def test_a_resume_does_not_try_the_refused_arm_again(self):
        self.sweep()

        def before(spec):
            if spec.name == "c":
                raise KeyboardInterrupt  # Ctrl-C when the third arm is about to start: a and b have their result
            self.short_of_memory() if spec.name == "a" else self.enough_memory()

        with self.spy_arms(before=before)[1], self.assertRaises(KeyboardInterrupt):
            self.run_series("sw")
        self.assertEqual(self.progress("sw")["finished"], ["a", "b"])
        self.enough_memory()  # a would fit now
        log, patch = self.spy_arms()
        with patch:
            result = self.resume_series("sw")
        self.assertEqual(log, ["c"])  # a has its arm.json (failed) and is not run again
        self.assertIsNotNone(result["arms"]["a"]["failed"])
        self.assertEqual(self.progress("sw")["finished"], ["a", "b", "c"])

    def test_a_later_arm_over_the_card_is_refused(self):
        """The card was free before B1 too: a plan that has room for half of its context is no margin of some seconds. No engine starts for it, nor for the arms that only a word needed."""
        self.create(arm_list=[self.arm("A"), self.arm("B")], compare=[{"old": ["A"], "new": ["B"], "workloads": ["w2"]}])
        real, short = httpd.App.decide, []

        def decide(app, *args, **kwargs):
            found = real(app, *args, **kwargs)
            for row in found["engines"].values() if short else []:
                row["warnings"].append({"code": "context_limited", "params": {"requested": CONTEXT, "limit": 4096}, "message": "only 4096 tokens fit"})
            return found

        log, patch = self.spy_arms(before=lambda spec: short.append(spec.name) if spec.name == "B1" else None)
        with patch, mock.patch.object(httpd.App, "decide", decide):
            result = self.run_series()
        self.assertEqual(log, ["A1", "B1"])
        self.assertRegex(result["arms"]["B1"]["failed"], "^refused before the engine started: llama-vulkan cannot run .*: max_context %d does not fit: only 4096 tokens fit$" % CONTEXT)
        started = [name for name in ("A1", "B1", "B2", "A2") if os.path.exists(os.path.join(self.series_dir(), "arms", name, "engine.log"))]
        self.assertEqual(started, ["A1"])
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)")

    def test_a_later_arm_short_of_ram_is_left_to_the_guard(self):
        """The matrix's verdict on the RAM is the model's own estimate, off by -1.6 to +0.7 GiB over 95 arms: it is taken once, for the first arm that passes it, and the guard of
        each arm stops an engine that runs out. Arm b meets a machine short of memory and runs."""
        self.sweep()
        log, patch = self.short_for("b")
        with patch:
            result = self.run_series("sw")
        self.assertEqual(log, ["a", "b", "c"])
        self.assertEqual({name: arm["failed"] is not None and arm["failed"].startswith(arms.REFUSED_PREFIX) for name, arm in result["arms"].items()},
                         {"a": False, "b": False, "c": False})

    def test_the_memory_is_judged_again_for_every_arm_until_one_passes_and_a_resume_judges_the_first_arm_it_runs(self):
        seen = []
        real = arms.run_arm

        def spy(spec, *args, **kwargs):
            seen.append((spec.name, kwargs["memory"]))
            if spec.name in ("a", "b") and kwargs["memory"] and len(seen) <= 2:
                raise arms.ArmError("llama-vulkan cannot run m: the memory test says no for %s" % spec.name)
            if spec.name == "c" and len(seen) == 3:
                raise KeyboardInterrupt
            return real(spec, *args, **kwargs)

        self.sweep()
        with mock.patch.object(arms, "run_arm", spy), self.assertRaises(KeyboardInterrupt):
            self.run_series("sw")
        self.assertEqual(seen, [("a", True), ("b", True), ("c", True)])  # two refusals: still judged
        seen.clear()
        with mock.patch.object(arms, "run_arm", spy):
            self.resume_series("sw")
        self.assertEqual(seen, [("c", True)])  # the first arm of the resumed run is judged, as the first of a run is

    def test_an_arm_refused_by_the_invariants_still_stops_the_series(self):
        arm_list = [self.arm("a"), self.arm("b", options={"max_context": 999}), self.arm("c")]  # the campaign's context is 8192
        self.create("sw", "sweep", arm_list, [{"old": ["a"], "new": ["b", "c"], "workloads": ["w2"]}])
        with self.assertRaises(arms.InvariantError):
            self.run_series("sw")
        self.assertEqual(self.progress("sw")["finished"], ["a"])
        self.assertFalse(os.path.exists(os.path.join(self.series_dir("sw"), "arms", "b", "arm.json")))
        self.assertIn("series sw stopped after 1 of 3 arms: InvariantError", self.diario())

    def test_an_arm_that_already_has_a_result_is_not_written_over_as_a_failed_one(self):
        self.sweep()
        with self.spy_arms(before=lambda spec: self.write_result(spec.name) if spec.name == "b" else None)[1]:
            with self.assertRaisesRegex(arms.ArmError, "already has a result"):
                self.run_series("sw")
        self.assertEqual(self.arm_record("b"), {"marker": True})

    def write_result(self, name: str) -> None:
        directory = os.path.join(self.series_dir("sw"), "arms", name)
        os.makedirs(directory)
        with open(os.path.join(directory, "arm.json"), "w", encoding="utf-8") as stream:
            json.dump({"marker": True}, stream)


class LeftoverTest(SeriesBase):
    """`progress.json` says which engine runs; a resume stops the engine that an earlier run left behind, when it is still the one
    that was recorded. The engine of these tests is a `sleep` of a session of its own."""

    def stray(self) -> subprocess.Popen:
        """A process that leads a group of its own, such as an engine that a killed overgear left; killed at the end of the test."""
        proc = subprocess.Popen(["sleep", str(fast.LIVES_S)], start_new_session=True)

        def cleanup():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

        self.addCleanup(cleanup)
        return proc

    def interrupted_with(self, entry: dict | None) -> None:
        """Run the series up to the second arm, which Ctrl-C stops, and say in `progress.json` that `entry` runs."""
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        data = self.progress()
        data["running"] = entry
        with open(os.path.join(self.series_dir(), "progress.json"), "w", encoding="utf-8") as stream:
            json.dump(data, stream)

    def entry_of(self, proc: subprocess.Popen, ticks_added: int = 0) -> dict:
        return {"arm": "B1", "pgid": proc.pid, "start_ticks": gate.start_ticks(proc.pid) + ticks_added}

    def test_a_new_series_has_no_running_arm(self):
        self.create()
        _, patch = self.interrupt_at(1)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.assertIsNone(self.progress()["running"])

    def test_progress_names_the_engine_of_the_arm_that_runs_and_forgets_it_when_the_arm_has_its_result(self):
        self.create()
        real = arms.run_arm
        seen = []

        def spy(spec, *args, on_start=None, **kwargs):
            def started(pgid, ticks):
                on_start(pgid, ticks)
                seen.append((spec.name, pgid, ticks, gate.start_ticks(pgid), self.progress()["running"], self.progress()["finished"]))

            return real(spec, *args, on_start=started, **kwargs)

        with mock.patch.object(arms, "run_arm", spy):
            self.run_series()
        self.assertEqual([name for name, *_ in seen], ["A1", "B1", "B2", "A2"])
        for index, (name, pgid, ticks, alive_ticks, running, finished) in enumerate(seen):
            self.assertEqual(running, {"arm": name, "pgid": pgid, "start_ticks": ticks})
            self.assertEqual(ticks, alive_ticks)  # the start time of the engine that was just started
            self.assertEqual(len(finished), index)  # the arm is named before it is finished
            self.assertEqual(self.read_arm(name)["pgid"], pgid)
        self.assertIsNone(self.progress()["running"])  # the save that lists the last arm as finished cleared it

    def read_arm(self, name: str) -> dict:
        return read_json(os.path.join(self.series_dir(), "arms", name, "arm.json"))

    def test_the_arm_that_has_its_result_is_cleared_in_the_same_save_that_lists_it(self):
        self.create()
        saves = []
        real = series._save

        def spy(directory, progress):
            saves.append((len(progress["finished"]), progress["running"]))
            real(directory, progress)

        with mock.patch.object(series, "_save", spy):
            self.run_series()
        listed = 0
        for finished, running in saves:
            if finished > listed:
                self.assertIsNone(running)  # the save that lists an arm as finished does not name it as running
            listed = finished
        self.assertEqual(sum(1 for _, running in saves if running), 4)  # one save for each engine that started
        self.assertEqual(saves[-1], (4, None))

    def test_resume_stops_the_engine_that_progress_names(self):
        proc = self.stray()
        self.interrupted_with(self.entry_of(proc))
        self.resume_series()
        self.assertEqual(proc.poll(), -signal.SIGTERM)  # stopped by the resume, which waits until it is gone
        self.assertIn("leftover B1: stopped", self.notes)
        self.assertIn("leftover B1: stopped", self.diario())
        self.assertIsNone(self.progress()["running"])
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])

    def test_resume_stops_it_before_it_asks_for_the_gpu(self):
        proc = self.stray()
        self.interrupted_with(self.entry_of(proc))
        order = []
        with mock.patch.object(launcher, "reservation", side_effect=lambda *a, **k: order.append(proc.poll()) or contextlib.nullcontext()):
            self.resume_series()
        self.assertEqual(order[0], -signal.SIGTERM)

    def test_resume_leaves_a_process_that_only_has_the_same_id(self):
        proc = self.stray()
        self.interrupted_with(self.entry_of(proc, ticks_added=1))  # the id was used again by another process
        self.resume_series()
        self.assertIsNone(proc.poll())
        self.assertIn("leftover B1: not ours", self.notes)
        self.assertIn("leftover B1: not ours", self.diario())
        self.assertIsNone(self.progress()["running"])  # not named any more: it was not an engine of this series

    def test_resume_says_gone_for_an_engine_that_has_ended(self):
        proc = self.stray()
        entry = self.entry_of(proc)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        self.interrupted_with(entry)
        self.resume_series()
        self.assertIn("leftover B1: gone", self.notes)
        self.assertIn("leftover B1: gone", self.diario())
        self.assertIsNone(self.progress()["running"])

    def hold_run_lock(self) -> None:
        """Hold the series' RUN.lock on a file descriptor of this test, as another process that runs the series would."""
        handle = open(os.path.join(self.series_dir(), series.RUN_LOCK), "a", encoding="utf-8")
        self.addCleanup(handle.close)
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def run_lock_is_free(self) -> bool:
        with open(os.path.join(self.series_dir(), series.RUN_LOCK), "a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    def test_a_series_that_another_process_runs_is_refused_and_its_engine_is_left_alone(self):
        proc = self.stray()  # the engine of the live run: progress.json names it, and it matches
        entry = self.entry_of(proc)
        self.interrupted_with(entry)
        before, journal = self.progress(), self.diario()
        self.hold_run_lock()
        with self.assertRaisesRegex(series.SeriesError, r"series s1 is being run by another process: wait for its job "
                                                        r"\(`scripts/overgear next t1` names it\)"):
            self.resume_series()
        self.assertIsNone(proc.poll())  # not stopped
        self.assertEqual(gate.start_ticks(proc.pid), entry["start_ticks"])
        self.assertEqual(self.progress(), before)  # nothing written
        self.assertEqual(self.progress()["running"], entry)
        self.assertEqual(self.diario(), journal)  # not even a line in the journal
        self.assertFalse([note for note in self.notes if "leftover" in note])

    def test_a_series_that_has_not_started_is_refused_while_another_process_runs_it_and_nothing_is_written(self):
        self.create()
        self.hold_run_lock()
        journal = self.diario()
        for command in (self.run_series, self.resume_series):
            with self.assertRaisesRegex(series.SeriesError, "is being run by another process"):
                command()
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "progress.json")))
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RULES.lock")))  # the rules are not frozen
        self.assertEqual(self.diario(), journal)

    def test_the_run_lock_is_let_go_when_the_series_ends_and_when_it_stops(self):
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        self.assertTrue(self.run_lock_is_free())
        self.resume_series()
        self.assertTrue(self.run_lock_is_free())

    def test_a_series_that_does_not_exist_is_refused_before_a_lock_is_made(self):
        with self.assertRaisesRegex(series.SeriesError, "no series 'nope'"):
            series.run(self.c, "nope", self.cfg, root=self.root, note=self.notes.append)
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series", "nope")))

    def interrupted_after_the_engine_started(self) -> None:
        """Run the series up to the engine of its second arm, which Ctrl-C interrupts as soon as it has been announced."""
        self.create()
        real = arms.run_arm
        calls = []

        def interrupted(spec, *args, on_start=None, **kwargs):
            calls.append(spec.name)

            def started(pgid, ticks):
                on_start(pgid, ticks)
                if len(calls) == 2:
                    raise KeyboardInterrupt

            return real(spec, *args, on_start=started, **kwargs)

        with mock.patch.object(arms, "run_arm", interrupted), self.assertRaises(KeyboardInterrupt):
            self.run_series()

    def test_an_arm_interrupted_after_its_engine_started_clears_running_when_the_engine_is_stopped(self):
        self.interrupted_after_the_engine_started()
        self.assertEqual(self.progress()["finished"], ["A1"])
        self.assertIsNone(self.progress()["running"])  # run_arm stopped its engine on the way out: nothing is left to find
        self.resume_series()
        self.assertNotIn("leftover", self.diario())

    def test_an_arm_interrupted_after_its_engine_started_keeps_running_when_a_process_of_its_group_is_alive(self):
        with mock.patch.object(gate, "group_alive", return_value=True):  # the safety net: a stop that did not work
            self.interrupted_after_the_engine_started()
        running = self.progress()["running"]
        self.assertEqual((running["arm"], sorted(running)), ("B1", ["arm", "pgid", "start_ticks"]))
        self.resume_series()  # the engine is gone in fact: the record says so
        self.assertIn("leftover B1: gone", self.diario())
        self.assertIsNone(self.progress()["running"])

    def test_an_engine_that_cannot_be_stopped_stops_the_series_and_stays_named(self):
        proc = self.stray()
        entry = self.entry_of(proc)
        self.interrupted_with(entry)
        with mock.patch.object(gate, "stop_leftover", side_effect=gate.GateError("process group 5 is still there 5 s after SIGKILL")):
            with self.assertRaisesRegex(gate.GateError, "still there"):
                self.resume_series()
        self.assertEqual(self.progress()["running"], entry)  # a later resume tries again
        self.assertEqual(self.progress()["finished"], ["A1"])
        self.assertIn("series s1 stopped after 1 of 4 arms: GateError", self.diario())
        self.assertNotIn("leftover", self.diario())  # nothing was found out

    def test_the_hold_of_a_caller_gives_no_arm_up_before_the_leftover_engine_is_stopped(self):
        """The engine that a killed run left holds the card, and may be what the arm failed for: it is stopped first, and then the card is asked for."""
        arm_list, compare = self.abba(new=FailureTest.DIE)
        self.create(arm_list=arm_list, compare=compare)
        log, spy = self.spy_arms(after=lambda spec, result: self.write_vram(3_000_000_000) if spec.name == "B1" else None)
        with spy, self.assertRaisesRegex(series.SeriesError, "card not free"):
            self.run_series(held=True)
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), {**self.progress(), "running": self.entry_of(self.stray())})
        with mock.patch.object(gate, "stop_leftover", side_effect=gate.GateError("process group 5 is still there 5 s after SIGKILL")), self.assertRaisesRegex(gate.GateError, "still there"):
            self.resume_series(held=True)
        self.assertEqual(self.progress()["finished"], ["A1", "B1"])
        real = gate.stop_leftover

        def stopped(*args, **kwargs):
            said = real(*args, **kwargs)
            self.write_vram(700_000_000)
            return said

        with spy, mock.patch.object(gate, "stop_leftover", stopped):
            result = self.resume_series(held=True)
        self.assertIn("leftover B1: stopped", self.notes)
        self.assertEqual((log, result["compare"][0]["w2"]["word"]), (["A1", "B1"], "not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)"))

    def test_a_resume_with_no_engine_named_says_nothing_about_a_leftover(self):
        self.interrupted_with(None)
        self.resume_series()
        self.assertFalse([note for note in self.notes if "leftover" in note])
        self.assertNotIn("leftover", self.diario())

    def test_a_series_that_is_run_does_not_look_for_a_leftover(self):
        self.create()
        with mock.patch.object(gate, "stop_leftover") as stop:
            self.run_series()
        stop.assert_not_called()


class OwnDriverTest(SeriesBase):
    """The model that drives a campaign cannot hold the GPU for it: `gpu_hold` reads `ANTHROPIC_MODEL` and refuses before it asks the
    launcher for anything, so no engine is stopped for a run that would stop its own brain."""

    def driven_by(self, model_id: str):
        return mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": model_id})

    def test_a_series_run_by_its_own_model_stops_before_the_reservation(self):
        fake, events = self.serve("s1")
        self.create()
        with self.driven_by(self.own_id()), self.assertRaisesRegex(handoff.HandoffError, "drives you"):
            self.run_series()
        self.assertEqual(fake.counts.get("/api/gpu/reserve", 0), 0)
        self.assertEqual(events, [])
        self.assertFalse(os.path.exists(paths.gpu_lock_path()))  # no lock was taken either

    def test_a_refused_run_changes_nothing_and_the_series_can_be_run_from_another_driver(self):
        self.create()
        diario, notes = self.diario(), list(self.notes)
        with self.driven_by(self.own_id()), self.assertRaises(handoff.HandoffError):
            self.run_series()
        self.assertEqual((self.diario(), self.notes), (diario, notes))  # no "started" line, no "stopped" line
        for name in ("RULES.lock", "progress.json", "RESULT.json"):
            self.assertFalse(os.path.exists(os.path.join(self.series_dir(), name)), name)
        self.assertEqual(self.run_series()["arms"].keys(), {"A1", "B1", "B2", "A2"})  # not "already started": it runs from the start

    def test_no_arm_starts_for_the_own_model(self):
        log, spy = self.spy_arms()
        self.create()
        with spy, self.driven_by(self.own_id()), self.assertRaises(handoff.HandoffError):
            self.run_series()
        self.assertEqual(log, [])

    def test_a_resume_by_its_own_model_is_refused_too_and_keeps_what_ran(self):
        fake, events = self.serve("s1")
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        reserved = fake.counts["/api/gpu/reserve"]
        with self.driven_by(self.own_id()), self.assertRaisesRegex(handoff.HandoffError, "drives you"):
            self.resume_series()
        self.assertEqual(fake.counts["/api/gpu/reserve"], reserved)
        self.assertEqual(self.progress()["finished"], ["A1"])
        self.assertTrue(self.lock_is_free())
        self.resume_series()  # another driver (or none) finishes it
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])

    def test_another_model_and_no_driver_run_the_series(self):
        for index, env in enumerate(({"ANTHROPIC_MODEL": "claude-opus"}, {"ANTHROPIC_MODEL": "some-other-q8"}, {})):
            sid = "s%d" % (index + 1)
            with self.subTest(env=env):
                fake, events = self.serve(sid)
                self.create(sid, overrides={**self.OVERRIDES, "runs": 1})
                with mock.patch.dict(os.environ, env):
                    self.run_series(sid)
                self.assertEqual(fake.counts["/api/gpu/reserve"], 1)
                self.assertEqual(fake.counts["/api/gpu/release"], 1)

    def test_a_refused_resume_changes_nothing_and_leaves_the_leftover_engine_to_the_next_driver(self):
        self.create()
        _, patch = self.interrupt_at(2)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        proc = subprocess.Popen(["sleep", str(fast.LIVES_S)], start_new_session=True)  # an engine that a killed run left: a group of its own

        def cleanup():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

        self.addCleanup(cleanup)
        data = self.progress()
        data["running"] = {"arm": "B1", "pgid": proc.pid, "start_ticks": gate.start_ticks(proc.pid)}
        with open(os.path.join(self.series_dir(), "progress.json"), "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        progress_file = os.path.join(self.series_dir(), "progress.json")
        with open(progress_file, "rb") as stream:
            progress_bytes = stream.read()
        diario, notes = self.diario(), list(self.notes)
        with self.driven_by(self.own_id()), self.assertRaises(handoff.HandoffError):
            self.resume_series()
        self.assertIsNone(proc.poll())
        os.killpg(proc.pid, 0)  # the engine is alive: nothing was stopped
        with open(progress_file, "rb") as stream:
            self.assertEqual(stream.read(), progress_bytes)  # `running` still names it
        self.assertEqual((self.diario(), self.notes), (diario, notes))
        self.resume_series()  # another driver: now the leftover is stopped and the series goes on
        self.assertIn("leftover B1: stopped", self.notes)
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])

    def test_gpu_hold_reserves_and_takes_the_lock_for_another_driver(self):
        fake, events = self.serve()
        with self.driven_by("claude-opus"), series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append):
            self.assertFalse(self.lock_is_free())
            self.assertEqual(fake.counts["/api/gpu/reserve"], 1)
            self.assertEqual(fake.counts.get("/api/gpu/release", 0), 0)
        self.assertTrue(self.lock_is_free())
        self.assertEqual(fake.counts["/api/gpu/release"], 1)
        self.assertEqual((fake.records[0][1]["by"], fake.records[0][1]["reason"]), ("overgear", "numerics of t1"))

    def test_gpu_hold_refuses_the_own_model_before_it_asks_for_anything(self):
        fake, events = self.serve()
        entered = []
        with self.driven_by(self.own_id()), self.assertRaisesRegex(handoff.HandoffError, "reservation would stop it"):
            with series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append):
                entered.append(True)
        self.assertEqual((entered, fake.calls), ([], []))
        self.assertFalse(os.path.exists(paths.gpu_lock_path()))

    def test_gpu_hold_tells_the_caller_when_the_launcher_is_busy(self):
        busy = []
        fake = FakeLauncher(lambda path, n: (409, {"error": {"code": "gpu_reserved", "message": "busy"}}) if path == "/api/gpu/reserve" and n == 1
                            else ((204, None) if path == "/api/gpu/release" else (200, {"id": "r1"})))
        self.addCleanup(fake.close)
        self.cfg["port"] = int(fake.url.rsplit(":", 1)[1])
        with series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append, on_busy=busy.append):
            pass
        self.assertEqual(len(busy), 1)

    def test_hold_gpu_takes_no_driver_refusal(self):
        """`hold_gpu` is the hold without the refusal: the batch runner is not driven while it measures, and a caller that must refuse
        (`gpu_hold`) does it first."""
        fake, events = self.serve()
        with self.driven_by(self.own_id()), series.hold_gpu(self.cfg, "batch b1", self.notes.append):
            self.assertFalse(self.lock_is_free())
            self.assertEqual(fake.counts["/api/gpu/reserve"], 1)
            self.assertEqual(fake.counts.get("/api/gpu/release", 0), 0)
        self.assertTrue(self.lock_is_free())
        self.assertEqual(fake.counts["/api/gpu/release"], 1)
        self.assertEqual((fake.records[0][1]["by"], fake.records[0][1]["reason"]), ("overgear", "batch b1"))

    def test_gpu_lock_takes_the_lock_alone_and_asks_the_launcher_for_nothing(self):
        """`gpu_lock` is the lock half of `hold_gpu`, for a command that makes the launcher's own engine serve a model (`launcher.load_model`): a reservation would
        refuse that request, so it takes none."""
        fake, events = self.serve()
        with series.gpu_lock(self.notes.append):
            self.assertFalse(self.lock_is_free())
        self.assertTrue(self.lock_is_free())
        self.assertEqual(fake.calls, [])

    def test_hold_gpu_takes_its_lock_through_gpu_lock(self):
        fake, events = self.serve()
        with mock.patch.object(series, "gpu_lock", wraps=series.gpu_lock) as lock:
            with series.hold_gpu(self.cfg, "batch b1", self.notes.append):
                self.assertFalse(self.lock_is_free())
        self.assertEqual(lock.call_count, 1)
        self.assertEqual(fake.counts["/api/gpu/reserve"], 1)

    def test_gpu_hold_is_the_refusal_and_then_hold_gpu(self):
        fake, events = self.serve()
        with mock.patch.object(series, "hold_gpu", wraps=series.hold_gpu) as inner:
            with self.driven_by("claude-opus"), series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append):
                pass
            self.assertEqual(inner.call_count, 1)
            with self.driven_by(self.own_id()), self.assertRaises(handoff.HandoffError):
                with series.gpu_hold(self.c, self.cfg, "numerics of t1", self.notes.append):
                    pass
            self.assertEqual(inner.call_count, 1)  # the refusal came first: nothing was asked of the launcher

    def test_series_run_held_takes_no_reservation_or_lock(self):
        """`held=True`: the caller holds the GPU (`hold_gpu`); the series asks the launcher for nothing and takes no lock, so it does not wait
        for its caller's own reservation and lock."""
        fake, events = self.serve()
        self.create()
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append), mock.patch.object(gate, "gpu_lock") as lock:
            result = series.run(self.c, "s1", self.cfg, root=self.root, note=self.notes.append, held=True)
            self.assertFalse(self.lock_is_free())  # the caller's lock, still held after the series' arms
        self.assertEqual(sorted(result["arms"]), ["A1", "A2", "B1", "B2"])
        self.assertEqual(lock.call_count, 0)
        self.assertEqual(fake.counts["/api/gpu/reserve"], 1)  # the caller's: the series made none
        self.assertEqual(fake.counts["/api/gpu/release"], 1)
        self.assertTrue(self.lock_is_free())

    def test_series_resume_held_takes_no_reservation_or_lock(self):
        fake, events = self.serve()
        self.create()
        _, patch = self.interrupt_at(2)
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append), patch, self.assertRaises(KeyboardInterrupt):
            series.run(self.c, "s1", self.cfg, root=self.root, note=self.notes.append, held=True)
        self.assertEqual(self.progress()["finished"], ["A1"])
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append):
            series.resume(self.c, "s1", self.cfg, root=self.root, note=self.notes.append, held=True)
            self.assertFalse(self.lock_is_free())
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])
        self.assertEqual(fake.counts["/api/gpu/reserve"], 2)  # the two holds of the test, none of the series

    def test_a_held_sweep_is_not_cut_by_the_hold_cap(self):
        fake, events = self.serve("sw")
        self.create("sw", "sweep", [self.arm(name) for name in ("x", "y", "z")], [], overrides={**self.OVERRIDES, "max_hold_minutes": 0.0001})
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append):
            series.run(self.c, "sw", self.cfg, root=self.root, note=self.notes.append, held=True)
        self.assertEqual(self.progress("sw")["finished"], ["x", "y", "z"])
        self.assertEqual(fake.counts["/api/gpu/reserve"], 1)  # one hold, the caller's, for every arm

    def test_a_held_run_of_the_own_model_is_still_refused_by_the_series(self):
        """The refusal of `run` itself is not the hold's: a caller that is driven by the campaign's model is refused whether it holds or not."""
        self.create()
        with series.hold_gpu(self.cfg, "batch b1", self.notes.append), self.driven_by(self.own_id()), self.assertRaises(handoff.HandoffError):
            series.run(self.c, "s1", self.cfg, root=self.root, note=self.notes.append, held=True)

    def test_the_series_errors_include_the_refusal(self):
        self.assertIn(handoff.HandoffError, series.ERRORS)


class CommandLineTest(SeriesBase):
    def spec_file(self, name: str, *extra: str) -> str:
        path = os.path.join(self.work, name + ".json")
        data = {"name": name, "model_id": self.model_id, "engine": "llama-vulkan", "options": {"max_context": CONTEXT},
                "extra_argv": list(extra)}
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        return path

    def test_new_makes_an_abba_and_prints_what_to_run_next(self):
        code, out, err = self.cli("series", "new", "t1", "s1", "--abba", self.spec_file("A"), self.spec_file("B"),
                                  "--workloads", "w2,u2", "--target", "u2=100", "--target", "w2=20.5")
        self.assertEqual((code, err), (0, ""))
        data = read_json(self.series_file("s1"))
        self.assertEqual(data["order"], ["A1", "B1", "B2", "A2"])
        self.assertEqual(data["compare"], [{"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["w2", "u2"],
                                            "targets": {"u2": 100.0, "w2": 20.5}}])
        self.assertEqual(data["arms"][0]["workloads"], ["w2", "u2"])
        self.assertIn(self.series_file("s1"), out)
        self.assertIn("scripts/overgear run t1 -- series run t1 s1", out)

    def test_new_sets_the_rules_it_is_given_and_refuses_a_misspelled_one_leaving_nothing(self):
        a, b = self.spec_file("A"), self.spec_file("B")
        code, out, err = self.cli("series", "new", "t1", "s1", "--abba", a, b, "--workloads", "w2", "--rule", "runs=3",
                                  "--rule", "guard.mem_available_min_gib=4", "--rule", "targets.w2=20")
        self.assertEqual((code, err), (0, ""))
        written = read_json(os.path.join(self.series_dir("s1"), "RULES.json"))
        self.assertEqual((written["runs"], written["guard"]["mem_available_min_gib"], written["targets"]), (3, 4, {"w2": 20}))
        self.assertIn("--rule", out)  # it says how the rules are set
        for word, pattern in (("max_hold_minute=240", "unknown rules key max_hold_minute"), ("runs=2.5", "runs must be an integer"),
                              ("runs", "key=value")):
            code, out, err = self.cli("series", "new", "t1", "s2", "--abba", a, b, "--workloads", "w2", "--rule", word)
            self.assertEqual((code, out), (1, ""), word)
            self.assertRegex(err, "^overgear: .*%s" % pattern)
            self.assertFalse(os.path.exists(self.series_dir("s2")))

    def test_new_refuses_what_it_cannot_use_with_a_message_and_code_1(self):
        a, b = self.spec_file("A"), self.spec_file("B")
        for argv, pattern in ((("--abba", a, b, "--workloads", "w2", "--target", "u2=1"), "target"),
                              (("--abba", a, b, "--workloads", "w2", "--target", "w2"), "w=value"),
                              (("--abba", a, a, "--workloads", "w2"), "twice"),
                              (("--abba", a, os.path.join(self.work, "none.json"), "--workloads", "w2"), "none.json"),
                              (("--abba", a, b, "--workloads", "w9"), "workload")):
            with self.subTest(argv=argv):
                code, out, err = self.cli("series", "new", "t1", "s9", *argv)
                self.assertEqual((code, out), (1, ""))
                self.assertRegex(err, pattern)
                self.assertNotIn("Traceback", err)
                self.assertFalse(os.path.exists(self.series_dir("s9")))

    def test_a_spec_file_that_names_other_workloads_is_refused(self):
        a = self.spec_file("A")
        data = read_json(a)
        data["workloads"] = ["w5"]
        with open(a, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        code, out, err = self.cli("series", "new", "t1", "s9", "--abba", a, self.spec_file("B"), "--workloads", "w2")
        self.assertEqual(code, 1)
        self.assertIn("workloads", err)

    def test_a_spec_file_that_names_other_workloads_is_read_with_the_asked_ones_when_the_caller_says_so(self):
        a = self.spec_file("A")
        data = read_json(a)
        data["workloads"] = ["w5"]
        with open(a, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        self.assertEqual(series.spec_file(a, ["w2"], replace_workloads=True).workloads, ["w2"])  # `profile` takes its workloads from its own option
        with self.assertRaisesRegex(series.SeriesError, r"names workloads \['w5'\], --workloads says \['w2'\]"):
            series.spec_file(a, ["w2"])

    def test_run_with_a_failed_arm_prints_the_verdict_and_returns_3(self):
        die = ("--fake-die-at-chunk", "3")
        self.cli("series", "new", "t1", "s1", "--abba", self.spec_file("A"), self.spec_file("B", *die), "--workloads", "w2")
        code, out, err = self.cli("series", "run", "t1", "s1", "--root", self.root)
        self.assertEqual((code, err), (3, ""))
        self.assertIn("w2: not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)", out)
        self.assertIn(os.path.join(self.series_dir("s1"), "RESULT.md"), out)

    def test_run_ends_with_the_next_command_which_is_the_decision_once_the_result_is_written(self):
        for name in PHASES[: PHASES.index("confirm")]:
            self.c.skip(name, "x")
        self.c.start_phase("confirm")
        self.cli("series", "new", "t1", "s1", "--abba", self.spec_file("A"), self.spec_file("B"), "--workloads", "w2", "--rule", "runs=2",
                 "--rule", "warmup=0")
        code, out, err = self.cli("series", "run", "t1", "s1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines()[-1], 'next: scripts/overgear decide t1 confirm "<what you decided>"')

    def test_a_prompt_reading_that_could_not_be_judged_is_said_and_does_not_fail_the_job(self):
        """The driver pauses the cold read of w4 often, and it is one request an arm: a series whose decode was judged is not a failed job for it."""
        judged = {"word": "no difference measured"}
        missing = {"word": "not evaluated (0 of 1 w4 cold reads left to judge in all 4 arms, at least 1 needed)"}
        for cells, code in (({"w4": judged, "w4.read": missing}, 0), ({"w4": missing, "w4.read": judged}, series.NOT_EVALUATED_CODE)):
            result = {"compare": [cells], "arms": {"A1": {"failed": None, "disturbed": None}}}
            with self.subTest(cells=sorted(cells)), mock.patch.object(series, "run", return_value=result), mock.patch.object(seriesresult, "summary", return_value=[]):
                self.assertEqual(self.cli("series", "run", "t1", "s1", "--root", self.root)[0], code)

    def test_the_text_of_exit_code_0_names_the_read_cell_that_it_lets_pass(self):
        """The job is `done` with a `w4.read` that was not evaluated: the text that the commands print must not say that every verdict was evaluated (review3 M1)."""
        self.assertIn("every verdict evaluated (except a read cell, `<workload>.read`", series.EXIT_CODES)
        self.assertIn("every verdict evaluated (except a read cell, `<workload>.read`", flat(doc("REFERENCE.md")))

    def test_a_sweep_that_judges_nothing_prints_its_arms_and_returns_0_or_3(self):
        die = ("--fake-die-at-chunk", "3")
        self.create("ok", "sweep", [self.arm("x")], [])
        code, out, err = self.cli("series", "run", "t1", "ok", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"arm x: w2 [\d.]+ tok/s")
        self.create("bad", "sweep", [self.arm("x"), self.arm("y", *die)], [])
        code, out, err = self.cli("series", "run", "t1", "bad", "--root", self.root)
        self.assertEqual((code, err), (3, ""))
        self.assertRegex(out, r"arm x: w2 [\d.]+ tok/s")
        self.assertRegex(out, r"arm y: FAILED: ")

    def test_a_sweep_that_judges_nothing_says_which_arm_was_disturbed_and_returns_3(self):
        self.create("noisy", "sweep", [self.arm("x"), self.arm("y")], [], overrides={**self.OVERRIDES, "repeat_disturbed": 0})
        bad = {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": [(1, "make", 3.0)]}
        good = {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
        with mock.patch.object(series, "QUIET_WAIT_S", 0), mock.patch.object(gate, "quiet", side_effect=itertools.chain([bad], itertools.repeat(good))):
            code, out, err = self.cli("series", "run", "t1", "noisy", "--root", self.root)
        self.assertEqual((code, err), (3, ""))  # no verdict is "not evaluated": the disturbed arm alone makes the exit code
        self.assertRegex(out, r"(?m)^arm x: w2 [\d.]+ tok/s \(n 2, [\d.]+-[\d.]+\) \(DISTURBED\)$")
        self.assertRegex(out, r"(?m)^arm y: w2 [\d.]+ tok/s \(n 2, [\d.]+-[\d.]+\)$")
        with open(os.path.join(self.series_dir("noisy"), "RESULT.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertRegex(text, r"(?m)^\| x \| w2 \| 2 \| [\d.]+ \[[\d.]+-[\d.]+\] \| [\d.]+ \| DISTURBED \|$")
        self.assertRegex(text, r"(?m)^\| y \| w2 \| 2 \| [\d.]+ \[[\d.]+-[\d.]+\] \| [\d.]+ \|  \|$")

    def test_run_prints_the_prompt_reading_line_of_an_arm_that_read_a_long_prompt(self):
        config = read_json(self.config_file)
        config["llama"]["llama-vulkan"]["server_bin"] = self.timing_llama("--prompt-tokens", "5000")
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump(config, stream)
        self.create("base", "sweep", [self.arm("x")], [])
        code, out, err = self.cli("series", "run", "t1", "base", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^arm x: w2 [\d.]+ tok/s \(n 2, [\d.]+-[\d.]+\)$")
        self.assertRegex(out, r"(?m)^arm x: prompt reading w2 \d+ tok/s \(n 2, 5000 tokens, the engine's log 40 tok/s\)$")
        self.assertLess(out.index("arm x: prompt reading"), out.index("\nnext: "))

    def test_resume_returns_the_series_to_the_end_and_0(self):
        self.cli("series", "new", "t1", "s1", "--abba", self.spec_file("A"), self.spec_file("B"), "--workloads", "w2")
        real = arms.run_arm
        calls = []

        def stop_at_the_third(spec, *args, **kwargs):
            calls.append(spec.name)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return real(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", stop_at_the_third), self.assertRaises(KeyboardInterrupt):
            self.cli("series", "run", "t1", "s1", "--root", self.root)
        code, out, err = self.cli("series", "resume", "t1", "s1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"w2: (faster|slower|no difference measured)")
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])

    def test_resuming_a_series_frozen_with_the_swap_growth_rule_is_refused_with_what_to_do(self):
        # the first rules froze `guard.swap_growth_max_gib`; the guard of today has the swap-in rule: such a series cannot be resumed, and the user
        # is told so in one line (no traceback, no arm run, nothing changed), not "unknown rules key" or "missing" or a hash
        self.cli("series", "new", "t1", "s1", "--abba", self.spec_file("A"), self.spec_file("B"), "--workloads", "w2")
        real = arms.run_arm
        calls = []

        def stop_at_the_third(spec, *args, **kwargs):
            calls.append(spec.name)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return real(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", stop_at_the_third), self.assertRaises(KeyboardInterrupt):
            self.cli("series", "run", "t1", "s1", "--root", self.root)
        self.assertEqual(self.progress()["finished"], ["A1", "B1"])
        rules_path = os.path.join(self.series_dir("s1"), "RULES.json")
        lock_path = os.path.join(self.series_dir("s1"), "RULES.lock")
        older = read_json(rules_path)
        older["guard"] = {"mem_available_min_gib": 3.0, "swap_growth_max_gib": 2.0}  # the rules as an older overgear froze them
        with open(rules_path, "w", encoding="utf-8") as stream:
            json.dump(older, stream)
        with open(rules_path, "rb") as stream:
            lock = {**read_json(lock_path), "sha256": hashlib.sha256(stream.read()).hexdigest()}  # its lock matches: the refusal is the key's, not a hash
        with open(lock_path, "w", encoding="utf-8") as stream:
            json.dump(lock, stream)
        before = self.progress()
        ran = []
        with mock.patch.object(arms, "run_arm", lambda spec, *args, **kwargs: ran.append(spec.name)):
            code, out, err = self.cli("series", "resume", "t1", "s1", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*RULES\.json: RULES\.json was frozen by an older overgear \(guard\.swap_growth_max_gib\): "
                              r"its series cannot be resumed; start a new series\n$")
        self.assertNotIn("Traceback", err)
        self.assertEqual(ran, [])  # no arm was started
        self.assertEqual(self.progress(), before)
        self.assertTrue(self.lock_is_free())

    def test_a_kill_in_the_middle_stops_the_engine_and_lets_go_of_the_lock(self):
        self.cli("series", "new", "t1", "s1", "--abba", self.spec_file("A"), self.spec_file("B"), "--workloads", "w2")
        real = arms.run_arm
        calls = []

        def killed_during_the_second(spec, *args, **kwargs):
            calls.append(spec.name)
            if len(calls) == 2:
                os.kill(os.getpid(), signal.SIGTERM)  # what the end of a tool call's time does
                time.sleep(5)
            return real(spec, *args, **kwargs)

        before = signal.getsignal(signal.SIGTERM)
        with mock.patch.object(arms, "run_arm", killed_during_the_second):
            code, _, _ = self.cli("series", "run", "t1", "s1", "--root", self.root)  # (the helper turns SystemExit into its code)
        self.assertEqual(code, 143)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)
        self.assertEqual(self.progress()["finished"], ["A1"])
        self.assertTrue(self.lock_is_free())
        self.assertIn("series s1 stopped after 1 of 4 arms: SystemExit: 143", self.diario())

    def test_the_own_model_as_driver_is_one_line_and_code_1(self):
        self.cli("series", "new", "t1", "s1", "--abba", self.spec_file("A"), self.spec_file("B"), "--workloads", "w2")
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.own_id()}):
            code, out, err = self.cli("series", "run", "t1", "s1", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the model that drives you \(%s\) is this campaign's own model: .*\n$" % self.own_id())

    def test_errors_are_one_line_and_code_1(self):
        code, out, err = self.cli("series", "run", "t1", "nope", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no series 'nope'.*\n$")
        code, out, err = self.cli("series", "run", "nocampaign", "s1", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertIn("nocampaign", err)

    def test_the_root_option_is_not_in_the_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["series", "run", "--help"])
        self.assertNotIn("--root", out.getvalue())


MIB = 1 << 20


def requests_of(speeds, workload: str = "u2", paused=(), prompts=None, figures=True) -> list:
    """The timed requests of an arm of a Strata engine: one for each speed (None: the engine gave no figure), whose log printed a pause line for the numbers in `paused`.
    `prompts` names the prompt of each (default: one prompt for each request, p0, p1, ...)."""
    found = []
    for number, speed in enumerate(speeds):
        pause = {"count": 1, "total_ms": 500} if number in paused else {"count": 0, "total_ms": 0}
        found.append({"workload": workload, "prompt_sha": (prompts or {}).get(number, "p%d" % number), "timed": True, "decode_tok_s": speed,
                      "engine": {"requests": 1, "kfd_pauses": pause} if figures else {"requests": 1}})
    return found


def synthetic_arm(speeds, workload: str = "u2", paused=(), **kwargs) -> dict:
    """What `_cell` and `machine` read of an `arm.json`: a Strata arm that ran on a quiet machine with 30 MiB of VRAM in use before it, unless `kwargs` say otherwise."""
    arm = {"failed": None, "requests": requests_of(speeds, workload, paused, kwargs.pop("prompts", None), kwargs.pop("figures", True)), "vram_before": 30 * MIB,
           "quiet_before": {"ok": True, "busy_cores": 0.0, "disk_kbps": 1.0, "top": []}, "gpu": None, "ready_s": None, "vram_ready": None, "gtt_ready": None,
           "mem_available_min": None, "swap_growth": None, "swap_in_mib": None, "kfd_pauses": None, "guard": None, "drafter_active": None}
    arm.update(kwargs)
    return arm


def read_arm(reads, workload: str = "w4", paused=(), **kwargs) -> dict:
    """An arm of the timed requests of `workload` that `_cell` reads the prompt reading of: one for each of `reads`, the client's tok/s of the request's cold read (None: a request that
    was no read, a hit of the prompt cache). By default the requests ask one prompt again, as `w4` does (`prompts` names each one's prompt otherwise); every request decodes at 40 tok/s."""
    kwargs.setdefault("prompts", {number: "long" for number in range(len(reads))})
    arm = synthetic_arm([40.0] * len(reads), workload, paused, **kwargs)
    for record, speed in zip(arm["requests"], reads):
        record["read"] = None if speed is None else {"tokens": 89516, "seconds": round(89516 / speed, 3), "tok_s": speed, "source": "client"}
    for number in paused:  # a pause that counts for a read of two minutes (1 % of it), where the 500 ms of `synthetic_arm` are one for a decode
        arm["requests"][number]["engine"]["kfd_pauses"] = {"count": 2, "total_ms": 5000}
    return arm


def counted_request(prompt: str, tokens: int, speed: float, source: str = "engine", accepted: int | None = None, workload: str = "cc") -> dict:
    """A timed request of `tokens` tokens at `speed` tok/s as `decode_time` and `windows_per_s` read it: its `completion_tokens`, where the speed came from and, for an
    engine with a drafter, the figures of its log line (`accepted` drafts)."""
    engine = {"requests": 1, "kfd_pauses": {"count": 0, "total_ms": 0}}
    if accepted is not None:
        engine.update(eval_tok_s=speed, eval_tokens=tokens, draft_accepted=accepted)
    return {"workload": workload, "prompt_sha": prompt, "timed": True, "decode_tok_s": speed, "decode_source": source, "completion_tokens": tokens, "engine": engine}


if __name__ == "__main__":
    unittest.main()
