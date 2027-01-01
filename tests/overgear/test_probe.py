"""Tests of `probe` and its job `probe-run`: the exactness probe of one arm outside a series.

The arm runs for real against the timing engine of test_arms.py on the fake machine of the other tests (no GPU, no model, no launcher but a fake
one on loopback); the job that `probe` submits is patched out where the command is tested, and `probe-run` is run in this process, which is what the
detached job does.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import unittest
from unittest import mock

from firemine import config as firemine_config
from overgear import arms, cli, exact, handoff, jobs, launcher, probe, rules, series

from .documents import doc, flat, section
from .test_arms import CONTEXT
from .test_phases import PhasesBase


def read_json(path: str):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


class ProbeBase(PhasesBase):
    """The campaign `t1` with its intake done, an arm file for the registered model, and a launcher that is nobody (or the fake one of `serve`)."""

    def setUp(self):
        super().setUp()
        self.c.start_phase("intake")
        self.c.decide("intake", "ok")
        self.arm_file = self.spec_file("ra1")

    def probes_dir(self) -> str:
        return os.path.join(self.c.dir, "series", "probes", "arms")

    def timing(self, *engine_args: str) -> dict:
        """The timing engine as llama-vulkan, with the launcher address of the series tests (the fake launcher of `serve`, once there is one)."""
        config = self.timing_config(*engine_args)
        config["port"] = self.cfg["port"]
        return config

    def run_probe(self, name: str = "ra1", arm_file: str | None = None, config: dict | None = None) -> dict:
        return probe.run_probe(self.c, config or self.timing(), arm_file or self.arm_file, name, root=self.root, note=self.notes.append)

    def run_job(self, *argv: str, config: dict | None = None) -> tuple:
        """`probe-run` as the detached job runs it, in this process, with the configuration `config` (the timing engine's) in place of the user's file."""
        with mock.patch.object(firemine_config, "load", return_value=config or self.timing()):
            return self.cli("probe-run", *argv, "--root", self.root)

    def patch_jobs(self) -> list:
        started = []
        for patch in (mock.patch.object(jobs, "submit", side_effect=lambda dossier, argv: started.append((dossier.state["slug"], list(argv))) or "j1"),
                      mock.patch.object(jobs, "announce", side_effect=lambda dossier, job, command="wait": print("announced %s %s" % (dossier.state["slug"], job)))):
            patch.start()
            self.addCleanup(patch.stop)
        return started


class RegisteredTest(unittest.TestCase):
    def test_the_commands_are_registered(self):
        self.assertIn("probe", cli.MODULES)
        cli.build_parser()
        for name in ("probe", "probe-run"):
            self.assertIn(name, cli.COMMANDS)


class CommandTest(ProbeBase):
    def test_it_submits_the_job_probe_run_with_the_arm_file_and_the_name(self):
        started = self.patch_jobs()
        code, out, err = self.cli("probe", "t1", self.arm_file, "--name", "ra1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(started, [("t1", ["probe-run", "t1", os.path.abspath(self.arm_file), "ra1"])])
        self.assertIn("announced t1 j1", out)

    def test_a_relative_arm_file_is_made_absolute_for_the_job(self):
        started = self.patch_jobs()
        previous = os.getcwd()
        os.chdir(self.work)
        self.addCleanup(os.chdir, previous)
        code, _, err = self.cli("probe", "t1", os.path.basename(self.arm_file), "--name", "ra1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(os.path.isabs(started[0][1][2]))
        self.assertTrue(os.path.samefile(started[0][1][2], self.arm_file))

    def test_the_name_is_required(self):
        started = self.patch_jobs()
        code, out, err = self.cli("probe", "t1", self.arm_file, "--root", self.root)
        self.assertEqual(code, 2)
        self.assertIn("--name", err)
        self.assertEqual(started, [])

    def refused(self, pattern: str, *argv: str) -> None:
        """The command refuses with one line on stderr matching `pattern`, exit 1, nothing on stdout, no job and no directory of a probe."""
        started = self.patch_jobs()
        code, out, err = self.cli("probe", *argv, "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*%s" % pattern)
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(started, [])
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series", "probes")))

    def test_an_unknown_campaign_is_refused(self):
        self.refused("nope", "nope", self.arm_file, "--name", "ra1")

    def test_it_is_refused_while_the_intake_is_not_done(self):
        for state in ("pending", "running", "skipped"):
            slug = "m-" + state
            other = self.second_campaign(slug)
            if state == "running":
                other.start_phase("intake")
            elif state == "skipped":
                other.skip("intake", "test")
            with self.subTest(state):
                self.refused("intake is %s" % state, slug, self.arm_file, "--name", "ra1")
            self.assertFalse(os.path.exists(os.path.join(other.dir, "series", "probes")))

    def test_an_arm_file_that_cannot_be_read_is_refused(self):
        self.refused("none.json", "t1", os.path.join(self.work, "none.json"), "--name", "ra1")
        bad = os.path.join(self.work, "bad.json")
        with open(bad, "w", encoding="utf-8") as stream:
            stream.write("{")
        self.refused("not valid JSON", "t1", bad, "--name", "ra1")

    def test_an_arm_file_with_a_field_that_is_not_an_arm_is_refused(self):
        self.refused("unknown field", "t1", self.spec_file("typo", optons={}), "--name", "ra1")

    def test_the_workloads_of_the_file_are_not_the_probes_and_are_replaced_by_x3(self):
        started = self.patch_jobs()
        code, _, err = self.cli("probe", "t1", self.spec_file("old", workloads=["w2", "u2"]), "--name", "ra1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(started), 1)

    def test_a_bad_name_is_refused(self):
        for name in ("a b", "../x", ".x", "a/b", ""):
            with self.subTest(name):
                self.refused("one directory name", "t1", self.arm_file, "--name", name)

    def test_a_name_that_is_used_is_refused_and_names_the_directory(self):
        os.makedirs(os.path.join(self.probes_dir(), "ra1"))
        started = self.patch_jobs()
        code, out, err = self.cli("probe", "t1", self.arm_file, "--name", "ra1", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: probe 'ra1' exists: .*series/probes/arms/ra1")
        self.assertEqual(started, [])
        code, _, err = self.cli("probe", "t1", self.arm_file, "--name", "ra2", "--root", self.root)  # another name is free
        self.assertEqual((code, err), (0, ""))

    def test_a_strata_arm_is_refused_because_its_answers_are_not_comparable(self):
        self.refused("needs llama.cpp", "t1", self.spec_file("sq", engine="strata-q4"), "--name", "ra1")

    def test_an_arm_the_registry_or_the_matrix_refuses_makes_no_job(self):
        self.refused("no usable registered model", "t1", self.spec_file("ghost", model_id="no-such-model"), "--name", "ra1")

    def test_an_arm_that_breaks_what_the_campaign_promised_makes_no_job(self):
        """The probe's arm is held to the campaign's context at the command (`phases.check_arms` takes the campaign), not in the hold of the job."""
        self.refused(r"context: .* is %d, the campaign's context is %d" % (CONTEXT * 2, CONTEXT), "t1", self.spec_file("wide", options={"max_context": CONTEXT * 2}), "--name", "ra1")

    def test_the_model_that_drives_the_command_is_refused_at_once(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.own_id()}):
            self.refused("drives you", "t1", self.arm_file, "--name", "ra1")

    def test_an_arm_the_memory_doubts_with_the_card_in_use_is_a_warning_and_the_job_is_submitted(self):
        self.short_of_memory()
        self.card_in_use()
        started = self.patch_jobs()
        code, out, err = self.cli("probe", "t1", self.arm_file, "--name", "ra1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^warning: arm ra1: llama-vulkan cannot run .*: .* are usable; other programs hold 20027 MiB of the card \(judged on the memory left now, and "
                              r"the card is not free or cannot be read: the arm decides again when it starts, after the GPU was reserved\)$")
        self.assertEqual(len(started), 1)

    def test_a_job_started_by_run_may_be_this_command(self):
        started = self.patch_jobs()
        code, _, err = self.cli("run", "t1", "--", "probe-run", "t1", self.arm_file, "ra1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(started, [("t1", ["probe-run", "t1", self.arm_file, "ra1"])])


class RunTest(ProbeBase):
    def test_it_runs_the_arm_with_workload_x3_and_nothing_else_into_series_probes(self):
        result = self.run_probe("ra1")
        directory = os.path.join(self.probes_dir(), "ra1")
        self.assertIsNone(result["failed"])
        self.assertEqual(result["name"], "ra1")
        self.assertEqual(result["probe"], {"requests": 6, "file": "probe.json"})
        self.assertEqual(result["requests"], [])  # no timed request: the probe is the arm's whole run
        self.assertEqual(read_json(os.path.join(directory, "arm.json"))["probe"], result["probe"])
        self.assertEqual(len(exact.load(directory)), 6)
        self.assertEqual(sorted(os.listdir(os.path.join(self.c.dir, "series"))), ["probes"])  # the one directory it made

    def test_the_name_given_is_the_arms_name_not_the_one_in_the_file(self):
        self.run_probe("second", arm_file=self.spec_file("the-file-calls-it-this"))
        self.assertEqual(os.listdir(self.probes_dir()), ["second"])

    def test_it_runs_with_the_campaigns_invariants_and_the_default_rules_as_a_copy(self):
        seen = []
        real = arms.run_arm

        def spy(spec, out_dir, frozen, config, **kwargs):
            seen.append((spec, out_dir, frozen, kwargs))
            return real(spec, out_dir, frozen, config, **kwargs)

        with mock.patch.object(arms, "run_arm", spy):
            self.run_probe("ra1")
        spec, out_dir, frozen, kwargs = seen[0]
        self.assertEqual(spec.workloads, ["x3"])
        self.assertEqual(out_dir, self.probes_dir())
        self.assertEqual(frozen, rules.DEFAULTS)
        self.assertIsNot(frozen, rules.DEFAULTS)  # a copy: the arm cannot change the defaults of the process
        self.assertIsNot(frozen["guard"], rules.DEFAULTS["guard"])
        self.assertEqual(kwargs["invariants"], self.c.state["invariants"])
        self.assertEqual(kwargs["root"], self.root)

    def test_it_holds_the_gpu_like_a_series_and_lets_go_of_it(self):
        fake, events = self.serve("probes")  # the series directory the arm results of the probe are in
        self.run_probe("ra1")
        self.assertEqual((fake.counts["/api/gpu/reserve"], fake.counts["/api/gpu/release"]), (1, 1))
        self.assertEqual([path for path, _ in events], ["/api/gpu/reserve", "/api/gpu/release"])
        self.assertEqual(events[0][1], [])  # reserved before the arm had a result
        self.assertEqual(events[1][1], ["ra1"])  # released after it
        self.assertTrue(self.lock_is_free())

    def test_the_reason_the_launcher_shows_names_the_probe_and_the_campaign(self):
        reasons = []
        real = series.gpu_hold

        def spy(campaign_, config, reason, note, *args, **kwargs):
            reasons.append(reason)
            return real(campaign_, config, reason, note, *args, **kwargs)

        with mock.patch.object(series, "gpu_hold", spy):
            self.run_probe("ra1")
        self.assertEqual(reasons, ["overgear probe ra1 of t1"])

    def test_it_waits_for_a_quiet_machine_inside_the_hold_before_the_arm(self):
        order = []
        real_quiet, real_arm = series._wait_for_quiet, arms.run_arm

        def quiet(root, name, note):
            order.append(("quiet", root, name, self.lock_is_free()))
            return real_quiet(root, name, note)

        def run(*args, **kwargs):
            order.append(("arm",))
            return real_arm(*args, **kwargs)

        with mock.patch.object(series, "_wait_for_quiet", quiet), mock.patch.object(arms, "run_arm", run):
            self.run_probe("ra1")
        self.assertEqual(order, [("quiet", self.root, "ra1", False), ("arm",)])  # the lock was held when it looked

    def test_a_reservation_lost_while_the_machine_was_waited_for_stops_the_probe_before_its_engine_starts(self):
        """The wait for a quiet machine can last 180 s: an engine that starts after the launcher dropped the reservation starts beside whatever it loaded for the next request."""
        real_quiet = series._wait_for_quiet
        holds = []
        real_reservation = launcher.reservation

        @contextlib.contextmanager
        def reservation(*args, **kwargs):
            with real_reservation(*args, **kwargs) as rid:
                holds.append(launcher.Hold("r1"))
                yield holds[-1]

        def quiet(root, name, note):
            found = real_quiet(root, name, note)
            holds[0].why = "the launcher holds no GPU reservation for this command any more (test)"
            holds[0].lost.set()
            return found

        with mock.patch.object(launcher, "reservation", reservation), mock.patch.object(series, "_wait_for_quiet", quiet), \
                mock.patch.object(arms, "run_arm", side_effect=AssertionError("the engine started beside a model")), self.assertRaises(launcher.LauncherError) as raised:
            self.run_probe("ra1")
        self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
        self.assertFalse(os.path.exists(os.path.join(self.probes_dir(), "ra1", "arm.json")))
        self.assertTrue(self.lock_is_free())

    def test_a_probe_that_ran_is_not_run_again_and_takes_no_hold(self):
        fake, events = self.serve("probes")
        first = self.run_probe("ra1")
        reserved = fake.counts["/api/gpu/reserve"]
        with mock.patch.object(arms, "run_arm", side_effect=AssertionError("run again")):
            again = self.run_probe("ra1")
        self.assertEqual(again, first)
        self.assertEqual(fake.counts["/api/gpu/reserve"], reserved)
        self.assertTrue(any("done before" in note for note in self.notes), self.notes)

    def test_an_arm_that_is_refused_before_its_engine_starts_leaves_no_result_and_the_name_to_try_again(self):
        arm_file = self.spec_file("ra1", model_id="no-such-model")
        with self.assertRaises(arms.ArmError):
            self.run_probe("ra1", arm_file=arm_file)
        self.assertFalse(os.path.exists(os.path.join(self.probes_dir(), "ra1", "arm.json")))
        self.assertTrue(self.lock_is_free())

    def test_an_interrupted_probe_lets_go_of_the_lock_and_leaves_no_result(self):
        with mock.patch.object(arms, "run_arm", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_probe("ra1")
        self.assertTrue(self.lock_is_free())
        self.assertFalse(os.path.exists(os.path.join(self.probes_dir(), "ra1", "arm.json")))

    def test_the_model_that_drives_the_job_is_refused_before_the_launcher_is_asked(self):
        fake, events = self.serve("probes")
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.own_id()}), self.assertRaisesRegex(handoff.HandoffError, "drives you"):
            self.run_probe("ra1")
        self.assertEqual(fake.counts.get("/api/gpu/reserve", 0), 0)

    def test_the_intake_must_be_done_for_the_job_too(self):
        other = self.second_campaign("t2")
        with self.assertRaisesRegex(probe.ProbeError, "intake is pending"):
            probe.run_probe(other, self.timing(), self.arm_file, "ra1", root=self.root, note=self.notes.append)


class JobTest(ProbeBase):
    def test_the_job_says_what_it_made_and_the_command_that_compares_it(self):
        code, out, err = self.run_job("t1", self.arm_file, "ra1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("file: %s" % os.path.join(self.probes_dir(), "ra1", "probe.json"), out)
        self.assertIn("next: scripts/overgear exact t1 baseline/<arm> probes/ra1", out)
        self.assertEqual(out.rstrip().splitlines()[-1], "next: scripts/overgear exact t1 baseline/<arm> probes/ra1")

    def test_the_job_journals_the_probe(self):
        self.run_job("t1", self.arm_file, "ra1")
        self.assertRegex(self.diario(), r"## \S+ probe\nra1: 6 answers of the arm file .*ra1.json \(engine llama-vulkan\)\nfile: .*series/probes/arms/ra1/probe.json")

    def test_a_probe_that_failed_is_an_error_that_says_why_and_keeps_its_record(self):
        code, out, err = self.run_job("t1", self.arm_file, "ra1", config=self.timing("--probe-no-logprobs"))
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: probe ra1 failed: probe request 1 of 6")
        self.assertNotIn("next: scripts/overgear exact", out)
        self.assertIsNotNone(read_json(os.path.join(self.probes_dir(), "ra1", "arm.json"))["failed"])  # a result is never written over: another name runs it again
        self.assertNotIn("probe ra1:", self.diario())  # no answers to compare, nothing journaled as made

    def test_run_again_it_says_it_was_done_and_prints_the_comparison_again(self):
        self.run_job("t1", self.arm_file, "ra1")
        code, out, err = self.run_job("t1", self.arm_file, "ra1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("done before, skipped", out)
        self.assertIn("next: scripts/overgear exact t1 baseline/<arm> probes/ra1", out)

    def test_run_again_a_probe_that_failed_is_still_an_error(self):
        self.run_job("t1", self.arm_file, "ra1", config=self.timing("--probe-no-logprobs"))
        code, _, err = self.run_job("t1", self.arm_file, "ra1")
        self.assertEqual(code, 1)
        self.assertIn("probe ra1 failed", err)

    def test_a_probe_is_compared_with_another_by_the_exact_command(self):
        for name, engine_args in (("a", ()), ("b", ()), ("shifted", ("--probe-shift", "2"))):
            code, out, err = self.run_job("t1", self.arm_file, name, config=self.timing(*engine_args))  # made here: each call rewrites the engine's wrapper script
            self.assertEqual((code, err), (0, ""), out)
        code, out, err = self.cli("exact", "t1", "probes/a", "probes/b")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("verdict: identical (6 of 6 prompts identical)", out)
        code, out, err = self.cli("exact", "t1", "probes/a", "probes/shifted")
        self.assertEqual((code, err), (4, ""))
        self.assertIn("verdict: differs", out)

    def test_a_probe_does_not_make_the_campaigns_series_unfinished(self):
        self.run_job("t1", self.arm_file, "ra1")
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series", "probes", "SERIES.json")))
        self.assertNotIn("series run", self.c.next_step())
        self.assertNotIn("series resume", self.c.next_step())

    def test_probe_run_needs_the_arm_file_and_the_name(self):
        for argv in (["t1"], ["t1", self.arm_file]):
            with self.subTest(argv):
                code, _, err = self.cli("probe-run", *argv)
                self.assertEqual(code, 2)


class DocsTest(ProbeBase):
    """The documents say what the code says: the words of the refusals, the line the job ends with, the paragraph of the procedure."""

    def reference(self) -> str:
        return flat(section("REFERENCE.md", "overgear probe") + section("REFERENCE.md", "overgear probe-run"))

    def test_the_refusals_of_the_command_are_the_ones_of_the_reference(self):
        reference = self.reference()
        os.makedirs(os.path.join(self.probes_dir(), "ra1"))
        pending = self.second_campaign("t2")
        for call, what in ((lambda: probe.submit(self.c, self.cfg, self.arm_file, "ra1", root=self.root), "exists"),
                           (lambda: probe.submit(pending, self.cfg, self.arm_file, "ra1", root=self.root), "intake")):
            with self.assertRaises(probe.ProbeError) as caught:
                call()
            words = str(caught.exception).replace("'ra1'", "'<name>'").replace(self.probes_dir() + "/ra1", "<directory>")
            words = words.split(" (")[0].split("; next:")[0]
            if what == "intake":
                words = words.replace("intake is pending", "intake is pending|running|skipped")
            self.assertIn(words, reference, what)

    def test_the_failure_and_the_second_run_of_the_job_are_in_the_reference(self):
        reference = self.reference()
        self.run_job("t1", self.arm_file, "ra1", config=self.timing("--probe-no-logprobs"))
        code, out, err = self.run_job("t1", self.arm_file, "ra1")
        arm_json = os.path.join(self.probes_dir(), "ra1", "arm.json")
        words = " ".join(err.split()).replace(arm_json, "<arm.json>").replace("probe ra1", "probe <name>")
        words = re.sub(r"failed: .*?; its record", "failed: <the arm's failed>; its record", words)
        self.assertIn(words, reference)
        self.assertIn("probe ra1: done before, skipped", out)
        self.assertIn("`probe <name>: done before, skipped`", reference)

    def test_the_last_line_of_the_job_is_the_one_of_the_reference(self):
        self.assertIn("next: %s" % probe.compare_line("<slug>", "ra1"), self.reference())

    def test_the_procedure_gives_the_commands(self):
        told = flat(doc("procedure/09-numerics.md"))
        for words in ("scripts/overgear probe <slug> <arm.json> --name <name>", "scripts/overgear exact <slug> <baseline series>/<arm> probes/<name>", "verdict: identical (6 of 6 prompts identical)",
                      "the numerics phase has nothing to judge", "exit code 4"):
            self.assertIn(words, told)


if __name__ == "__main__":
    unittest.main()
