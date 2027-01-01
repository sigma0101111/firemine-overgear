"""overgear.bumpfinal: the last batch of a bump, its repair, and `run`."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import unittest
from unittest import mock

from firemine.registry import Registry
from firemine import build_stamp
from firemine import config as firemine_config
from overgear import batch, bump, bumpadopt, bumpdocs, bumpfile, bumpfinal, bumpjudge, bumpreplay, checks, code, jobs, numerics, paths, phases, scout, trees
from overgear.campaign import Campaign

from .bumpbase import ARCH_FILE, FinalBase, LINES, OTHER, PortBase, REAL_CHECK_PINNED_BUILDS, RepairBase, THIRD, VULKAN, arch_table, digest, git, headers, read, with_line, write
from .test_scout import TABLE


class RunTest(PortBase):
    def test_run_ports_every_conflict_and_replays_to_the_end(self):
        """Two conflicts: the first is ported, the second has the change upstream; the run is one call, a batch of one job each."""
        self.dependent_patches()
        self.moves_on("b101", {VULKAN: with_line(with_line(LINES, 8, "line 8 changed upstream"), 14, "line 14 changed upstream")}, "upstream changes both contexts")
        bump_id = self.new(to="b101")
        self.outcomes = [self.passes(VULKAN, with_line(with_line(with_line(LINES, 8, "line 8 changed upstream"), 14, "line 14 changed upstream"), 10, "line 10 by firemine")),
                         self.changes_nothing(note="upstream has the third patch's change in another form")]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["why"]), ("replayed", None))
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "upstream")])
        self.assertEqual(self.written(bump_id), [self.a, self.b])
        self.assertEqual([self.entry(bump_id, name).get("job") for name in (self.a, self.b, self.c)], [None, "c1", "c2"])
        self.assertEqual(data["jobs"], ["c1", "c2"])
        batches = [self.entry(bump_id, name)["batch"] for name in (self.b, self.c)]
        self.assertEqual((batches, data["batch"]), (["b1", "b2"], "b2"))
        self.assertEqual([(batch_id, states) for batch_id, states in self.runs], [("b1", ["new"]), ("b2", ["new"])])
        self.assertEqual([batch.Batch.open(batch_id).read()["codes"] for batch_id in batches], [["c1"], ["c2"]])
        self.assertEqual([batch.Batch.open(batch_id).read()["budget_minutes"] for batch_id in batches], [480, 480])
        self.assertIn(f"| {self.c} | upstream | c2 |", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")  # nothing is left to do, and nothing is made
        self.assertEqual(len(self.runs), 2)

    def test_run_touches_neither_the_launchers_checkout_nor_the_pin(self):
        """The trees of the port jobs are the mirror's: the checkout, the script and the patch directory stay as they were."""
        self.conflicting_upstream()
        state = lambda: (git(self.checkout, "rev-parse", "HEAD"), git(self.checkout, "status", "--porcelain"), git(self.checkout, "worktree", "list"),
                         read(os.path.dirname(self.script), "build-fake.sh"), sorted(os.listdir(self.patch_dir)), [digest(os.path.join(self.patch_dir, name)) for name in sorted(os.listdir(self.patch_dir))])
        before = state()
        bump_id = self.new(to="b101")
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        self.assertEqual(state(), before)
        listed = re.findall(r"(?m)^worktree (.*)$", git(scout.mirror_path("llama"), "worktree", "list", "--porcelain"))
        self.assertIn(code.load(self.entry(bump_id, self.b)["job"])["tree"]["dest"], listed)  # the job's tree is a worktree of the mirror

    def test_run_of_a_bump_with_no_conflict_makes_no_job(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new(to="b101")
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], budget_minutes=60, note=self.notes.append), "replayed")
        self.assertEqual((self.runs, os.path.exists(code.code_root()), os.path.exists(batch.batch_root())), ([], False, False))

    def test_run_goes_on_to_the_final_batch_when_every_patch_has_an_answer(self):
        """The final batch follows the replay, with the models, the budget and the configuration the run was given (not the driver: no driver works on a final job); a final that
        stopped is `stopped`, and the run is not `replayed`."""
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new(to="b101")
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], "local", 90, note=self.notes.append), "replayed")
        self.assertEqual(self.finals, [(bump_id, [self.MODEL], 90, {"data_dir": self.data_dir}, self.notes.append)])
        self.final_done = False
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "stopped")
        self.assertEqual(len(self.finals), 2)

    def test_a_failed_bump_and_a_conflict_that_stops_make_no_final_batch(self):
        bump_id = self.first_conflict()
        self.outcomes = [self.ends("failed", "no driver has attempts left; the last attempt: the build failed")]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "failed")
        other = self.new(to="b101")
        self.stop_first = True
        self.assertEqual(bumpfinal.run(other, [self.MODEL], note=self.notes.append), "conflict")
        self.assertEqual(self.finals, [])

    def test_the_budget_is_each_batchs(self):
        bump_id = self.first_conflict()
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        bumpfinal.run(bump_id, [self.MODEL], budget_minutes=90, note=self.notes.append)
        self.assertEqual(batch.Batch.open("b1").read()["budget_minutes"], 90)

    def test_a_failed_job_ends_the_run_with_the_reason(self):
        bump_id = self.first_conflict()
        self.outcomes = [self.ends("failed", "no driver has attempts left; the last attempt: the build failed")]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "failed")
        self.assertEqual(bumpfile.load(bump_id)["state"], "failed")
        with self.assertRaisesRegex(bumpfile.BumpError, rf"bump {bump_id} is failed: only a bump that is replaying.*the port job c1 of {self.b} is failed"):
            bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append)
        self.assertEqual(len(self.runs), 1)

    def test_a_batch_that_stopped_is_gone_on_with_the_same_batch(self):
        """The time budget ended before the job had a verdict: the run says so and returns `conflict`; the next run runs the same batch, makes no second job, and
        takes the port."""
        bump_id = self.first_conflict()
        self.stop_first = True
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "conflict")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], self.entry(bump_id, self.b)["batch"], data["jobs"]), ("conflict", "b1", ["c1"]))
        self.assertEqual(data["why"], f"batch b1 is stopped: the time budget is used: `scripts/overgear bump run {bump_id}` goes on")
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["why"], data["jobs"], data["batch"]), (None, ["c1"], "b1"))
        self.assertEqual([batch_id for batch_id, _ in self.runs], ["b1", "b1"])
        self.assertEqual(os.listdir(batch.batch_root()), ["b1"])

    def test_a_batch_that_was_paused_names_one_way_on(self):
        """`batch pause` stopped the batch of the port job: the batch's `PAUSE` stays until `batch resume`, so `bump run` alone would be paused again at once. The bump's `why`
        gives the one route, `batch resume` and then `bump run`, and not the batch's own hint and `bump run` as two ways that contradict each other."""
        bump_id = self.first_conflict()
        self.pause_first = True
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "conflict")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], self.entry(bump_id, self.b)["batch"]), ("conflict", "b1"))
        self.assertEqual(data["why"], f"batch b1 is paused: `scripts/overgear batch resume b1` goes on with it, and `scripts/overgear bump run {bump_id}` takes its result once the batch is done")
        self.assertNotIn("paused by `batch pause`", data["why"])
        self.assertIn(f"`scripts/overgear bump run {bump_id}` takes its result", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        # What `batch resume` leaves: the batch is done, with the job settled; `bump run` takes the verdict and makes no second batch.
        job_id = self.entry(bump_id, self.b)["job"]
        self.passes(VULKAN, self.ported_second())(code.load(job_id))
        found = batch.Batch.open("b1")
        found.write({**found.read(), "state": "done", "why": None})
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        self.assertEqual((bumpfile.load(bump_id)["why"], [batch_id for batch_id, _ in self.runs]), (None, ["b1"]))

    @contextlib.contextmanager
    def another_run(self, bump_id):
        """The dossier's `RUN.lock` held on a file description of its own, as another process that runs the bump would."""
        with open(os.path.join(bumpfile.bump_dir(bump_id), "RUN.lock"), "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def test_a_second_run_of_a_bump_is_refused_before_it_makes_anything(self):
        bump_id = self.first_conflict()
        with self.another_run(bump_id), self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is being run by another process: wait for its job \(`scripts/overgear bump wait {bump_id} <jN>`"):
            bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append)
        self.assertEqual((bumpfile.load(bump_id)["jobs"], self.runs, os.path.exists(code.code_root()), os.path.exists(batch.batch_root())), ([], [], False, False))
        self.outcomes = [self.passes(VULKAN, self.ported_second())]  # the other one ended: the lock is gone with it
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")

    def test_the_lock_is_held_for_the_whole_run_and_let_go_when_it_ends_or_fails(self):
        """A second `run` from inside the first one's batch is refused, whichever way the first one ends after: done, stopped by the budget, or an error."""
        bump_id = self.first_conflict()
        refusals: list = []
        real = self.fake_run

        def during(batch_id, config, root="/", note=print, runner=None):
            try:
                bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append)
            except bumpfile.BumpError as error:
                refusals.append(str(error))
            return real(batch_id, config, root, note, runner)

        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        with mock.patch.object(batch, "run", during):
            self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        self.assertEqual(len(refusals), 1)
        self.assertIn("is being run by another process", refusals[0])
        bump_id = self.new(to="b101")  # a second bump of the same upstream: its lock is its own
        self.stop_first = True
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "conflict")
        with self.another_run(bump_id), self.assertRaisesRegex(bumpfile.BumpError, "is being run by another process"):
            bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append)
        failing = mock.Mock(side_effect=batch.BatchError("batch b7 is being run by another process"))
        with mock.patch.object(batch, "run", failing), self.assertRaises(batch.BatchError):
            bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append)
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")  # after an error the lock is free again

    def test_a_job_that_has_its_verdict_is_taken_without_a_batch(self):
        """A run that was killed after the job was settled and before the port was taken: the next one takes it, and starts no batch."""
        bump_id = self.first_conflict()
        job_id = bumpreplay.port_job(bump_id)
        self.passes(VULKAN, self.ported_second())(code.load(job_id))
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        self.assertEqual((self.runs, os.path.exists(batch.batch_root())), ([], False))
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "clean")])

    def test_a_job_made_and_no_batch_goes_on_with_a_batch(self):
        """Killed after `port_job` and before the batch: the patch has its job and no batch."""
        bump_id = self.first_conflict()
        job_id = bumpreplay.port_job(bump_id)
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        self.assertEqual((self.entry(bump_id, self.b)["job"], bumpfile.load(bump_id)["jobs"]), (job_id, [job_id]))
        self.assertEqual(self.entry(bump_id, self.b)["batch"], "b1")

    def test_a_run_is_refused_before_anything_is_made(self):
        bump_id = self.first_conflict()
        for models, driver, budget, why in (([], None, 480, "^a bump of llama is run for the models that run on it: --model m$"), (["nosuch"], None, 480, "no registered model 'nosuch'"),
                                            ([self.MODEL, self.MODEL], None, 480, "each named once"), ("m", None, 480, "^the models of a bump are registered ids, each named once, not 'm'$"),
                                            ([self.MODEL], "nosuch", 480, "unknown driver"), ([self.MODEL], None, 0, "time budget"), ([self.MODEL], None, True, "time budget")):
            with self.subTest(models=models, driver=driver, budget=budget):
                with self.assertRaisesRegex(Exception, why):
                    bumpfinal.run(bump_id, models, driver, budget, note=self.notes.append)
        with self.assertRaisesRegex(bumpfile.BumpError, "no bump p9"):
            bumpfinal.run("p9", [self.MODEL], note=self.notes.append)
        self.assertEqual((self.runs, os.path.exists(code.code_root()), os.path.exists(batch.batch_root())), ([], False, False))
        self.assertEqual(bumpfile.load(bump_id)["jobs"], [])

    def test_a_run_is_refused_for_a_model_the_final_series_could_not_measure(self):
        """Before a patch is ported (hours of work): a model adopted on an engine of another family, one with no context, one whose adopted start is not a start, one that the launcher
        would not start as it is and one that it starts on an engine of another family."""
        bump_id = self.first_conflict()
        registry = Registry(self.data_dir)
        registry.add({"id": "plain", "name": "plain", "path": "/m/plain.gguf", "files": ["/m/plain.gguf"], "arch": "qwen35"})
        registry.add({"id": "other", "name": "other", "path": "/m/other.gguf", "files": ["/m/other.gguf"], "arch": "qwen4exp"},
                     {"start": {"engine": "strata-q4", "options": {"max_context": 524288}}})
        registry.add({"id": "nocontext", "name": "nocontext", "path": "/m/nocontext.gguf", "files": ["/m/nocontext.gguf"], "arch": "qwen35"},
                     {"start": {"engine": "llama-hip", "options": {"spec": 3}}})
        registry.add({"id": "broken", "name": "broken", "path": "/m/broken.gguf", "files": ["/m/broken.gguf"], "arch": "qwen35"}, {"start": "llama-hip"})
        registry.add({"id": "moved", "name": "moved", "path": "/m/moved.gguf", "files": ["/m/moved.gguf"], "arch": "qwen4exp"})
        for model, error, why in (("other", bumpfile.BumpError, "model other runs on strata-q4, an engine of the strata-q4 family, and the bump is of llama"),
                                  ("nocontext", bumpfile.BumpError, "model nocontext has no context in its adopted start"),
                                  ("broken", scout.ScoutError, "model broken has an adopted start that is not an engine and its options"),
                                  ("plain", scout.ScoutError, "model plain has no adopted start, and the launcher would not start it as it is: llama-vulkan cannot run plain: no room for the weights"),
                                  ("moved", bumpfile.BumpError, "model moved runs on strata-q4, an engine of the strata-q4 family, and the bump is of llama")):
            with self.subTest(model), self.launcher_starts({"plain": "llama-vulkan cannot run plain: no room for the weights", "moved": ("strata-q4", 1048576)}), \
                    self.assertRaisesRegex(error, why):
                bumpfinal.run(bump_id, [self.MODEL, model], note=self.notes.append)
        self.assertEqual((self.runs, os.path.exists(code.code_root())), ([], False))

    def test_a_model_with_no_adopted_start_is_measured_as_the_launcher_starts_it(self):
        """The strata-q4 models of this machine were registered before overgear adopted anything, so their `options` hold no start and the launcher starts them with the matrix's choice:
        the plan takes that engine and the context of its row, and asks the launcher once, for the model that needs it, with the machine as a series would be planned on it."""
        Registry(self.data_dir).add({"id": "plain", "name": "plain", "path": "/m/plain.gguf", "files": ["/m/plain.gguf"], "arch": "qwen35"})
        workloads = scout.table("llama")["workloads"]
        config = firemine_config.load()
        with self.launcher_starts({"plain": ("llama-hip", 6144)}) as (calls, reading):
            self.assertEqual(bumpfinal.model_plan(config, "plain", "llama", workloads), {"model": "plain", "engine": "llama-hip", "flavour": "hip", "context": 6144, "options": {"max_context": 6144}, "config_patch": None})
            self.assertEqual(bumpfinal.model_plan(config, self.MODEL, "llama", workloads),
                             {"model": self.MODEL, "engine": "llama-vulkan", "flavour": "vulkan", "context": 4096, "options": {"max_context": 4096}, "config_patch": None})
        self.assertEqual(len(calls), 1)
        entry = Registry(self.data_dir).get("plain")
        self.assertEqual(calls, [("plain", None, None, reading)])
        self.assertEqual(entry["options"], {})  # nothing is adopted by a bump: it reads the start and writes none

    def test_a_batch_that_cannot_run_leaves_the_job_for_the_next_run(self):
        """`batch.run` raises (another batch runs): the job and the batch are recorded, so the next run goes on with them."""
        bump_id = self.first_conflict()

        def busy(*args, **kwargs):
            raise batch.BatchError("batch b7 is being run by another process")

        with mock.patch.object(batch, "run", busy), self.assertRaisesRegex(batch.BatchError, "batch b7"):
            bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append)
        self.assertEqual((self.entry(bump_id, self.b)["job"], self.entry(bump_id, self.b)["batch"]), ("c1", "b1"))
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        self.assertEqual(bumpfile.load(bump_id)["jobs"], ["c1"])


class FinalJobTest(FinalBase):
    def test_the_final_job_is_driverless_and_has_the_adapter_check(self):
        """One `port` job on the bare new commit, whose change is the patches of `patches/` in name order: it applies clean by construction, so the job needs no driver; its
        checks are the table's and the adapter check."""
        bump_id = self.replayed_bump()
        data = bumpfile.load(bump_id)
        batch_id = bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        data = bumpfile.load(bump_id)
        self.assertEqual(data["final"], {"jobs": {"vulkan": "c1", "hip": "c2"}, "batch": batch_id, "series": {}, "cells": {}, "numerics": {}})
        self.assertEqual((data["state"], data["jobs"]), ("replayed", []))  # the port jobs are the patches': none here
        job = code.load("c1")
        self.assertEqual((job["kind"], job["family"], job["flavour"], job["state"], job["driverless"], job["label"], job["drivers"]),
                         ("port", "llama", "vulkan", "new", True, f"bump-{bump_id}-final-vulkan", []))
        tree = job["tree"]
        self.assertEqual((tree["patches"], tree["pin"], tree["source"], tree["patch_dir"]),
                         ([], data["pin_to"], scout.mirror_path("llama"), os.path.join(bumpfile.bump_dir(bump_id), "no-patches")))
        self.assertEqual(os.listdir(tree["patch_dir"]), [])
        self.assertEqual(job["checks"], [checks.validate(check) for check in self.table["checks"]] + [checks.validate(bumpfinal.adapter_check("llama"))])
        adapter = job["checks"][-1]
        self.assertEqual((adapter["name"], adapter["argv"], adapter["gpu"], adapter["took_effect"]),
                         ("adapter", ["python3", "-m", "overgear.adaptercheck", "llama", "{tree}", "{bin}"], False, False))
        self.assertEqual(read(code.job_dir("c1"), "CHANGE.patch"), self.patch_texts(bump_id))
        self.assertEqual(read(code.job_dir("c1"), "CONFLICTS.md"), "Every hunk of the change applied.")
        self.assertEqual(job["files_hint"], [OTHER, VULKAN, THIRD])
        # the tree is the new commit with the three patches on it, uncommitted: its diff against its base is the change
        self.assertEqual([read(tree["dest"], path).splitlines()[number - 1] for path, number in ((OTHER, 5), (VULKAN, 10), (THIRD, 20))],
                         ["line 5 by firemine", "line 10 by firemine", "line 20 by firemine"])
        self.assertEqual(git(tree["dest"], "rev-parse", "HEAD").strip(), tree["base_commit"])
        self.assertEqual(sorted(line.split()[-1] for line in git(tree["dest"], "status", "--porcelain").splitlines()), sorted([OTHER, VULKAN, THIRD]))
        for line in ("final job c1 (vulkan): driverless", "final job c2 (hip): driverless"):
            self.assertIn(f"  {line}", self.notes)

    def test_a_bump_runs_every_check_first(self):
        """The table lets the operator test of a scouted commit wait for a faster series. A bump moves the whole engine, and it is adopted when no model is slower: every check runs before any series."""
        self.assertEqual(scout.table("llama")["after_faster"], ["backend-ops"])
        bump_id = self.first_conflict()
        port = code.load(bumpreplay.port_job(bump_id))
        self.passes(VULKAN, self.ported_second())(port)
        self.assertEqual(bumpreplay.take_port(bump_id, port["id"], note=self.notes.append), "replaying")
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        jobs = [port, *map(code.load, bumpfile.load(bump_id)["final"]["jobs"].values())]
        self.assertEqual([("backend-ops" in [check["name"] for check in job["checks"]], job["late"]) for job in jobs], [(True, [])] * 3)

    def test_the_adapter_check_is_a_valid_check_that_names_its_command_and_family(self):
        for family in ("llama", "strata", "strata-q4"):
            check = checks.validate(bumpfinal.adapter_check(family))
            self.assertEqual((check["argv"][:3], check["argv"][3:]), (["python3", "-m", "overgear.adaptercheck"], [family, "{tree}", "{bin}"]))
            self.assertEqual((check["gpu"], check["took_effect"], check["env"]), (False, False, {"PYTHONPATH": "{repo}"}))

    def test_the_change_is_the_ported_text_and_not_firemines(self):
        """A patch that was ported (the second, whose context upstream changed) is carried as its port: the final job's tree has line 8 of upstream and line 10 of firemine."""
        self.conflicting_upstream()
        bump_id = self.new(to="b101")
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL.replace("m", "v")], note=self.notes.append), "replayed")
        job = code.load(bumpfile.load(bump_id)["final"]["jobs"]["vulkan"])
        self.assertTrue(job["driverless"])
        self.assertEqual(read(job["tree"]["dest"], VULKAN), self.ported_second())
        self.assertEqual(read(code.job_dir(job["id"]), "CHANGE.patch"), self.patch_texts(bump_id))

    def test_llama_makes_a_vulkan_and_a_hip_job(self):
        """The two builds share one pin and one change; the base of each is its own build of the bare commit; the HIP build runs `backend-ops` on its own device."""
        bump_id = self.replayed_bump()
        bumpfinal.final(bump_id, ["v", "h"], note=self.notes.append)
        vulkan, hip = code.load("c1"), code.load("c2")
        self.assertEqual((vulkan["flavour"], hip["flavour"], vulkan["label"], hip["label"]), ("vulkan", "hip", f"bump-{bump_id}-final-vulkan", f"bump-{bump_id}-final-hip"))
        self.assertEqual((vulkan["tree"]["pin"], vulkan["tree"]["patch_dir"], vulkan["driverless"]), (hip["tree"]["pin"], hip["tree"]["patch_dir"], hip["driverless"]))
        self.assertEqual(read(code.job_dir("c1"), "CHANGE.patch"), read(code.job_dir("c2"), "CHANGE.patch"))
        self.assertNotEqual(code.base_variant_id(vulkan["tree"], "vulkan"), code.base_variant_id(hip["tree"], "hip"))
        self.assertRegex(code.base_variant_id(hip["tree"], "hip"), r"^llama-hip-[0-9a-f]{12}$")
        by_name = lambda job: {check["name"]: check for check in job["checks"]}
        self.assertEqual(by_name(vulkan)["backend-ops"]["argv"], ["{bin}/test-backend-ops", "test", "-b", "Vulkan0"])
        self.assertEqual(by_name(hip)["backend-ops"]["argv"], ["{bin}/test-backend-ops", "test", "-b", "ROCm0"])
        self.assertEqual([by_name(hip)[name] for name in ("differs", "adapter")], [by_name(vulkan)[name] for name in ("differs", "adapter")])
        self.assertEqual(batch.Batch.open(bumpfile.load(bump_id)["final"]["batch"]).read()["codes"], ["c1", "c2"])

    def test_the_hip_build_has_the_tables_checks_run_on_its_own_device(self):
        check = {"name": "backend-ops", "argv": ["env", "FOO=1", "{bin}/test-backend-ops", "test", "-b", "Vulkan0"], "gpu": True, "env": {"KEEP": "1"}}
        found = bumpfinal._for_hip(check)
        self.assertEqual((found["argv"], found["env"], found["gpu"]), (["env", "FOO=1", "{bin}/test-backend-ops", "test", "-b", "ROCm0"], {"KEEP": "1"}, True))
        plain = checks.validate({"name": "differs", "argv": ["sh", "-c", "! diff -rq {bin} {base_bin} >/dev/null"], "took_effect": True})
        self.assertEqual(bumpfinal._for_hip(plain), plain)

    def test_the_hip_build_is_asked_for_the_output_of_its_own_device_not_for_the_vulkan_one(self):
        """The table's `backend-ops` passes only when the output says `Backend Vulkan0: ... OK` (a `test-backend-ops` that finds no device passes with nothing tested); the HIP build runs
        on `ROCm0`, whose output never says Vulkan0, so the same words are asked of its device."""
        check = {"name": "backend-ops", "argv": ["{bin}/test-backend-ops", "test", "-b", "Vulkan0"], "gpu": True,
                 "expect": {"exit": 0, "stdout_matches": "Backend Vulkan0: .*OK"}}
        found = bumpfinal._for_hip(check)
        self.assertEqual((found["argv"], found["expect"]), (["{bin}/test-backend-ops", "test", "-b", "ROCm0"], {"exit": 0, "stdout_matches": "Backend ROCm0: .*OK"}))
        self.assertEqual(check["expect"]["stdout_matches"], "Backend Vulkan0: .*OK")  # the table's check is not changed
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(scout.__file__)), "scout", "llama.json"), os.path.join(self.tables, "llama.json"))
        real = {flavour: next(each for each in bumpfinal.final_checks("llama", flavour, carries=True) if each["name"] == "backend-ops") for flavour in ("vulkan", "hip")}
        self.assertEqual({flavour: each["expect"] for flavour, each in real.items()},
                         {"vulkan": {"exit": 0, "stdout_matches": "Backend Vulkan0: .*OK"}, "hip": {"exit": 0, "stdout_matches": "Backend ROCm0: .*OK"}})

    def test_the_real_llama_table_gives_the_hip_build_a_check_that_needs_no_vulkan(self):
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(scout.__file__)), "scout", "llama.json"), os.path.join(self.tables, "llama.json"))
        hip, vulkan = bumpfinal.final_checks("llama", "hip", carries=False), bumpfinal.final_checks("llama", "vulkan", carries=False)
        self.assertEqual([check["name"] for check in hip], ["differs", "backend-ops", "adapter"])
        self.assertEqual(next(check for check in hip if check["name"] == "backend-ops")["argv"], ["{bin}/test-backend-ops", "test", "-b", "ROCm0"])
        self.assertIn("Vulkan0", next(check for check in vulkan if check["name"] == "backend-ops")["argv"])
        self.assertNotIn("Vulkan", json.dumps(hip))

    def test_the_final_job_of_a_change_has_the_proof_that_it_reached_the_build_and_one_of_none_has_the_check_that_is_true_of_any_two_builds(self):
        """`reaches-build` compares the compiled code of the variant with the base's: with a patch that is the proof the patch is in the build, and with none the variant is the base's
        commit and the check says, correctly, that nothing changed, so a final with nothing to carry failed it. `code.new` still wants a check that can fail: `NO_CHANGE_CHECK`, which
        is in no table."""
        proof = {"name": "reaches-build", "argv": ["sh", "-c", "exit 3"], "took_effect": True, "base_exit": 3}
        found = {"vulkan": ["reaches-build", "backend-ops", "adapter"], "hip": ["reaches-build", "backend-ops", "adapter"]}
        write(self.tables, "llama.json", json.dumps({**self.table, "checks": [proof, self.table["checks"][-1]]}))
        for label, carries in (("a change", True), ("none", False)):
            with self.subTest(label):
                for flavour in ("vulkan", "hip"):
                    names = [check["name"] for check in bumpfinal.final_checks("llama", flavour, carries=carries)]
                    self.assertEqual(names, found[flavour] if carries else ["differs", "backend-ops", "adapter"], (label, flavour))
        self.assertEqual(bumpfinal.final_checks("llama", "vulkan", carries=False)[0], bumpfinal.NO_CHANGE_CHECK)
        self.assertEqual(bumpfinal.final_checks("llama", "vulkan", carries=True)[0], proof)

    def test_the_final_jobs_of_a_bump_get_their_checks_by_what_they_carry(self):
        proof = {"name": "reaches-build", "argv": ["sh", "-c", "exit 3"], "took_effect": True, "base_exit": 3}
        write(self.tables, "llama.json", json.dumps({**self.table, "checks": [proof, self.table["checks"][-1]]}))
        bump_id = self.replayed_bump()
        bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        self.assertEqual([[check["name"] for check in code.load(job)["checks"]] for job in ("c1", "c2")], [["reaches-build", "backend-ops", "adapter"]] * 2)
        later = self.new(to="b101")  # the same commit again: its patches apply as before
        for name in os.listdir(os.path.join(bumpfile.bump_dir(later), "patches")):
            os.unlink(os.path.join(bumpfile.bump_dir(later), "patches", name))  # as if every patch were upstream's
        data = bumpfile.load(later)
        data["patches"] = [dict(entry, status="upstream") for entry in data["patches"]]
        bumpfile.save(data)
        bumpfinal.final(later, ["v"], note=self.notes.append)
        self.assertEqual([[check["name"] for check in code.load(job)["checks"]] for job in ("c3", "c4")], [["differs", "backend-ops", "adapter"]] * 2)

    def test_the_real_tables_leave_differs_to_the_final_job_with_no_change(self):
        """Every scout table has the proof that a change reached the build and no `differs`; the checks of a final job are the table's with the adapter check, and with no patch to carry they
        are the table's without that proof and with the one check that is true of any two builds."""
        real = os.path.join(os.path.dirname(os.path.abspath(scout.__file__)), "scout")
        for family, second in (("llama", "backend-ops"), ("llama-next", "backend-ops"), ("llama-fm", "backend-ops"), ("strata", "parity"), ("strata-q4", "parity"), ("strata-nemochonk", "unit")):
            with self.subTest(family):
                shutil.copy(os.path.join(real, family + ".json"), os.path.join(self.tables, family + ".json"))
                table = [check["name"] for check in scout.table(family)["checks"]]
                self.assertNotIn("differs", table)
                self.assertEqual(table[0], "reaches-build")
                flavour = "vulkan" if family.startswith("llama") else None
                self.assertEqual([check["name"] for check in bumpfinal.final_checks(family, flavour, carries=True)], table + ["adapter"])
                self.assertEqual([check["name"] for check in bumpfinal.final_checks(family, flavour, carries=False)], ["differs"] + table[1:] + ["adapter"])
                if second:
                    self.assertEqual(table[1], second)

    def test_no_driver_works_on_a_final_job_whatever_the_run_is_told(self):
        """A final job is built and judged as it was made: its order has no driver (a driver's fix would change the tree after the patch files were written, and `adopt` installs
        the files), and the batch gives Claude no attempt. A build or a check that fails ends the job."""
        for tag, driver in (("b101", None), ("b102", "local"), ("b103", "claude")):
            with self.subTest(driver=driver):
                bump_id = self.replayed_bump(tag=tag)
                self.assertEqual(bumpfinal.run(bump_id, ["v"], driver, note=self.notes.append), "replayed")
                final = bumpfile.load(bump_id)["final"]
                self.assertEqual([code.load(job_id)["drivers"] for job_id in final["jobs"].values()], [[], []])
                self.assertEqual([code.next_driver(code.load(job_id), {}, 2) for job_id in final["jobs"].values()], [None, None])
                self.assertEqual(batch.Batch.open(final["batch"]).read()["claude_cap"], 0)

    def stacked_patches(self):
        """Three patches, two of them on one file the way llama's stack on `ggml-vulkan.cpp`: the second changes line 10 of the Vulkan file, the third changes line 10 again and line 12,
        so its hunk has the second's text for its context and its `-` lines, and applies only after the second."""
        self.make_patch(self.a, {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine")}, "other: the first")
        self.make_patch(self.b, {VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine")}, "vulkan: the second")
        self.make_patch(self.c, {VULKAN: with_line(with_line(read(self.patch_repo, VULKAN), 10, "line 10 again by firemine"), 12, "line 12 by firemine")}, "vulkan: the third, on the second")

    def test_two_patches_on_one_file_are_replayed_clean_and_their_change_applies_to_the_bare_commit(self):
        """Review Focus 3: the replay commits each patch on the one before it, so the third patch (whose hunk reads what the second wrote) is `clean`; the files of `patches/` are
        then concatenated into the change of the final job, and `git apply` reads the context of the second section from what the first left in the file: the change applies with no
        rejected hunk to the bare new commit, and the tree is what the scratch tree of the replay holds."""
        self.stacked_patches()
        bump_id = self.replayed_bump()
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "clean"), (self.c, "clean")])
        bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        job = code.load("c1")
        self.assertTrue(job["driverless"])
        self.assertEqual(read(code.job_dir("c1"), "CONFLICTS.md"), "Every hunk of the change applied.")
        self.assertEqual(read(code.job_dir("c1"), "CHANGE.patch"), self.patch_texts(bump_id))
        self.assertEqual(job["files_hint"], [OTHER, VULKAN])  # the Vulkan file once, though two patches change it
        lines = read(job["tree"]["dest"], VULKAN).splitlines()
        self.assertEqual((lines[9], lines[11]), ("line 10 again by firemine", "line 12 by firemine"))
        self.assertEqual(self.patch_texts(bump_id).count("diff --git a/" + VULKAN), 2)
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        for path in (OTHER, VULKAN, THIRD):
            self.assertEqual(read(job["tree"]["dest"], path), read(replay, path), path)

    def test_a_bump_whose_patches_are_all_upstreams_has_a_final_with_no_change(self):
        """Every patch dropped (or no patch at all): the final jobs carry no change, and the tree of each is the bare new commit. `code.new` allows the empty change for a job with no driver,
        and the job is driverless as any final job is, so that the batch builds it as it is and measures the new commit against the pinned engine."""
        self.three_patches()
        self.moves_on("b101", {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine"), VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine"),
                               THIRD: self.patch_text(THIRD, 20, "line 20 by firemine")})
        bump_id = self.new(to="b101")
        self.assertEqual([status for _, status in self.patches_of(bump_id)], ["upstream"] * 3)
        self.assertEqual(self.written(bump_id), [])
        batch_id = bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        data = bumpfile.load(bump_id)
        self.assertEqual(data["final"], {"jobs": {"vulkan": "c1", "hip": "c2"}, "batch": batch_id, "series": {}, "cells": {}, "numerics": {}})
        self.assertEqual(batch.Batch.open(batch_id).read()["codes"], ["c1", "c2"])
        for code_id in ("c1", "c2"):
            job = code.load(code_id)
            self.assertEqual((job["kind"], job["driverless"], job["drivers"], job["state"], job["files_hint"], job["tree"]["patches"]), ("port", True, [], "new", [], []))
            self.assertEqual((read(code.job_dir(code_id), "CHANGE.patch"), read(code.job_dir(code_id), "CONFLICTS.md")), ("", "The change is empty: there was nothing to apply."))
            self.assertEqual(trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]), "")
            self.assertEqual(git(job["tree"]["dest"], "rev-parse", "HEAD").strip(), job["tree"]["base_commit"])
            self.assertEqual(job["tree"]["pin"], data["pin_to"])
            self.assertIn("no patch of firemine is left to carry on it", job["goal"])
            self.assertIn("There is no change, and no driver works on the job", job["goal"])
        self.assertEqual([check["name"] for check in code.load("c1")["checks"]], ["differs", "backend-ops", "adapter"])
        for line in ("final job c1 (vulkan): driverless", "final job c2 (hip): driverless"):
            self.assertIn(f"  {line}", self.notes)

    def test_a_bump_whose_patches_are_all_upstreams_is_run_to_its_end_and_adopted_with_no_patch_files(self):
        self.three_patches()
        self.moves_on("b101", {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine"), VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine"),
                               THIRD: self.patch_text(THIRD, 20, "line 20 by firemine")})
        bump_id = self.new(to="b101")
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], list(data["final"]["series"]), data["final"]["numerics"]["v"]), ("replayed", ["v"], {"state": "passed", "why": None}))
        self.assertEqual(bumpjudge.adoptable(data), [])

    def test_the_campaigns_are_made_before_the_jobs_so_that_a_hash_that_fails_leaves_no_job(self):
        """`campaign_for_model` hashes the model's file, which takes minutes and can fail: it comes first, so that its failure leaves no orphan code job, and a campaign that was made is
        removed when a later step fails, so that the next try is not refused for a campaign that exists."""
        bump_id = self.replayed_bump()
        order, real_campaign, real_new = [], phases.campaign_for_model, code.new

        def campaign_for_model(*args, **kwargs):
            order.append("campaign " + args[1])
            return real_campaign(*args, **kwargs)

        def new(*args, **kwargs):
            order.append("job " + kwargs["label"])
            return real_new(*args, **kwargs)

        with mock.patch.object(phases, "campaign_for_model", campaign_for_model), mock.patch.object(code, "new", new):
            bumpfinal.final(bump_id, ["v", "h"], note=self.notes.append)
        self.assertEqual(order, ["campaign v", "campaign h", f"job bump-{bump_id}-final-vulkan", f"job bump-{bump_id}-final-hip"])

    def test_a_hash_that_fails_leaves_no_job_and_no_campaign(self):
        bump_id = self.replayed_bump()
        real_campaign = phases.campaign_for_model

        def failing(config, model, context, slug, note=print):
            if model == "h":
                raise phases.PhaseError("cannot read /m/h.gguf")
            return real_campaign(config, model, context, slug, note)

        with mock.patch.object(phases, "campaign_for_model", failing), self.assertRaisesRegex(phases.PhaseError, "cannot read /m/h.gguf"):
            bumpfinal.final(bump_id, ["v", "h"], note=self.notes.append)
        self.nothing_was_made()  # no code job, no batch, and the campaign of the model that was hashed first is removed
        self.assertEqual(os.listdir(paths.campaign_root()) if os.path.isdir(paths.campaign_root()) else [], [])
        self.assertIsNone(bumpfile.load(bump_id)["final"])
        bumpfinal.final(bump_id, ["v", "h"], note=self.notes.append)  # and the next try is not refused for a campaign that exists
        self.assertEqual(sorted(os.listdir(paths.campaign_root())), [f"bump-{bump_id}-h", f"bump-{bump_id}-v"])


class FinalSeriesTest(FinalBase):
    def test_a_speed_entry_per_model_with_numerics_always(self):
        """The series of each model: the pinned engine (`old_variant` None) against the variant of the job of the model's build, at the model's context, on the table's workloads,
        in the campaign `bump-<id>-<model>` as the series `bump`; llama.cpp's HIP model has the job of the HIP build. The arms run the model as it is adopted: the whole of
        its adopted start's options (the fixture's models have a `spec` of 3 beside their context), not the context alone."""
        bump_id = self.replayed_bump()
        batch_id = bumpfinal.final(bump_id, ["v", "h"], 90, note=self.notes.append)
        found = batch.Batch.open(batch_id).read()
        self.assertEqual((found["codes"], found["budget_minutes"], found["claude_cap"], found["state"]), (["c1", "c2"], 90, 0, "new"))
        wanted = [batch.speed_entry("c1", f"bump-{bump_id}-v", "bump", None, "v", "llama-vulkan", {"max_context": 4096, "spec": 3}, self.WORKLOADS, numerics="always"),
                  batch.speed_entry("c2", f"bump-{bump_id}-h", "bump", None, "h", "llama-hip", {"max_context": 8192, "spec": 3}, self.WORKLOADS, numerics="always")]
        self.assertEqual([{key: value for key, value in entry.items() if key not in ("state", "why")} for entry in found["speed"]], wanted)
        self.assertEqual([entry["numerics"] for entry in found["speed"]], ["always", "always"])
        self.assertEqual([entry["state"] for entry in found["speed"]], ["waiting", "waiting"])
        for model, context in (("v", 4096), ("h", 8192)):
            state = Campaign.open(paths.campaign_root(), f"bump-{bump_id}-{model}").state
            self.assertEqual((state["invariants"]["context"], state["invariants"]["model"]), (context, os.path.join(self.scratch, f"{model}.gguf")))
        self.assertEqual(batch.numerics_arms(found["speed"][0])[0].variant, None)  # the numerics' base is the pinned build

    def test_the_series_of_a_bump_runs_with_the_patch(self):
        """The arms run the model as it is adopted: the arguments and the variables that its start gives its engine are on both sides of the series and of the numerics."""
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--no-mmap"], "env": {"GGML_VK_FORCE_MMVQ": "1"}}}}
        registry = Registry(self.data_dir)
        registry.set_start("v", {**registry.get("v")["options"]["start"], "config_patch": patch})
        bump_id = self.replayed_bump()
        entries = {entry["spec"]["model_id"]: entry for entry in batch.Batch.open(bumpfinal.final(bump_id, ["v", "h"], note=self.notes.append)).read()["speed"]}
        self.assertEqual({model: entry["spec"]["config_patch"] for model, entry in entries.items()}, {"v": patch, "h": None})
        self.assertEqual([arm.config_patch for arm in batch.numerics_arms(entries["v"])], [patch, patch])

    def test_the_hip_job_of_models_that_run_on_vulkan_has_checks_and_no_series(self):
        bump_id = self.replayed_bump()
        found = batch.Batch.open(bumpfinal.final(bump_id, ["v"], note=self.notes.append)).read()
        self.assertEqual((found["codes"], [(entry["code"], entry["spec"]["model_id"]) for entry in found["speed"]]), (["c1", "c2"], [("c1", "v")]))

    def test_a_model_that_runs_on_hip_alone_has_its_series_on_the_hip_job_only(self):
        bump_id = self.replayed_bump()
        found = batch.Batch.open(bumpfinal.final(bump_id, ["h"], note=self.notes.append)).read()
        self.assertEqual([(entry["code"], entry["spec"]["engine"]) for entry in found["speed"]], [("c2", "llama-hip")])


class FinalRefusalTest(FinalBase):
    def test_final_refuses_what_it_cannot_measure_and_makes_nothing(self):
        bump_id = self.replayed_bump()
        for models, budget, why in (([], 480, "is run for the models that run on it: --model m --model v --model h$"), (["v", "v"], 480, "each named once"), (["nosuch"], 480, "no registered model 'nosuch'"), (["v"], 0, "time budget")):
            with self.subTest(models=models, budget=budget), self.assertRaisesRegex(Exception, why):
                bumpfinal.final(bump_id, models, budget, note=self.notes.append)
        self.nothing_was_made()
        self.assertIsNone(bumpfile.load(bump_id)["final"])

    def test_final_refuses_a_bump_that_is_not_replayed(self):
        conflict = self.first_conflict()
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {conflict} is conflict: its final jobs are made when every patch has an answer"):
            bumpfinal.final(conflict, ["v"], note=self.notes.append)
        self.nothing_was_made()

    def test_final_refuses_a_bump_that_has_its_final(self):
        bump_id = self.replayed_bump()
        batch_id = bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} has its final batch {batch_id} already"):
            bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        self.assertEqual(os.listdir(batch.batch_root()), [batch_id])

    def test_final_refuses_a_model_of_another_family_or_without_a_start_and_a_campaign_that_exists(self):
        bump_id = self.replayed_bump()
        Registry(self.data_dir).add({"id": "q", "name": "q", "path": "/m/q.gguf", "files": ["/m/q.gguf"], "arch": "qwen4exp"}, {"start": {"engine": "strata-q4", "options": {"max_context": 1}}})
        for model, why in (("q", "runs on strata-q4, an engine of the strata-q4 family, and the bump is of llama"), (self.MODEL.replace("m", "plain"), "no registered model")):
            with self.subTest(model), self.assertRaisesRegex(Exception, why):
                bumpfinal.final(bump_id, ["v", model], note=self.notes.append)
        os.makedirs(os.path.join(paths.campaign_root(), f"bump-{bump_id}-v"))
        with self.assertRaisesRegex(bumpfile.BumpError, f"the campaign bump-{bump_id}-v exists"):
            bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        self.assertEqual((os.path.exists(code.code_root()), os.path.exists(batch.batch_root())), (False, False))

    def test_patches_that_do_not_apply_as_one_change_are_refused_and_the_job_is_named(self):
        """A file of `patches/` that is not what the replay wrote (changed by hand): the change does not apply to the bare commit, and the error says which job holds the hunks."""
        bump_id = self.replayed_bump()
        path = os.path.join(bumpfile.bump_dir(bump_id), "patches", self.b)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text.replace("-line 10\n", "-line 10 is not what the commit has\n"))
        with self.assertRaisesRegex(bumpfile.BumpError, r"do not apply as one change to the bare new commit \(job c1 has rejected hunks"):
            bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        self.assertIsNone(bumpfile.load(bump_id)["final"])
        self.assertFalse(os.path.exists(os.path.join(paths.campaign_root(), f"bump-{bump_id}-v")))  # the campaign was made first, and is removed with the failure


class FinalRunTest(FinalBase):
    def test_run_measures_the_replayed_patches_and_records_what_the_batch_found(self):
        self.numerics = {"h": ("failed", "FAIL: mean KL20 1.43 times the base's (limit 1.1)")}
        bump_id = self.replayed_bump()
        self.assertEqual(bumpfinal.run(bump_id, ["v", "h"], "local", note=self.notes.append), "replayed")
        data = bumpfile.load(bump_id)
        final = data["final"]
        self.assertEqual((final["jobs"], final["batch"], data["why"], data["state"]), ({"vulkan": "c1", "hip": "c2"}, "b1", None, "replayed"))
        lines = ["compare 1: old old1+old2, new new1+new2",
                 "  u2: faster (new minus old +5.00 tok/s = +5.0 %; arm gap old 0.10, new 0.20)",
                 "  u5: no difference measured (new minus old +5.00 tok/s = +5.0 %; arm gap old 0.10, new 0.20)"]
        self.assertEqual(final["series"], {"v": lines, "h": lines})
        self.assertEqual(final["numerics"], {"v": {"state": "passed", "why": None}, "h": {"state": "failed", "why": "FAIL: mean KL20 1.43 times the base's (limit 1.1)"}})
        self.assertEqual([batch_id for batch_id, _ in self.runs], ["b1"])
        self.assertEqual(self.runs[0][1], ["new", "new"])
        report = read(bumpfile.bump_dir(bump_id), "BUMP.md")
        self.assertIn("## The final jobs", report)
        self.assertIn("| vulkan | c1 | passed |", report)
        self.assertIn("| hip | c2 | passed |", report)
        for model, numerics in (("v", "Numerics: passed."), ("h", "Numerics: failed: FAIL: mean KL20 1.43 times the base's (limit 1.1).")):
            section = report[report.index(f"## {model}\n"):]
            self.assertIn("  u2: faster (new minus old +5.00 tok/s", section)
            self.assertIn(numerics, section)
        self.assertEqual(bumpfinal.run(bump_id, ["v", "h"], note=self.notes.append), "replayed")  # a second run makes and runs nothing
        self.assertEqual((len(self.runs), os.listdir(batch.batch_root()), bumpfile.load(bump_id)["final"]), (1, ["b1"], final))

    def test_a_job_that_did_not_pass_is_in_the_record_and_the_report(self):
        self.job_state = "failed"
        self.numerics = {"v": ("skipped", "the series says slower on u5")}
        bump_id = self.replayed_bump()
        self.assertEqual(bumpfinal.run(bump_id, ["v"], note=self.notes.append), "replayed")
        self.assertIn("| vulkan | c1 | failed |", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        self.assertEqual(bumpfile.load(bump_id)["final"]["numerics"], {"v": {"state": "skipped", "why": "the series says slower on u5"}})

    def test_a_series_that_was_skipped_has_its_reason_as_its_lines(self):
        bump_id = self.replayed_bump()
        batch_id = bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        found = batch.Batch.open(batch_id)
        data = found.read()
        data["state"] = "done"
        data["speed"][0].update(state="skipped", why="the code job c1 is refused", numerics=batch.numerics_record(data["speed"][0], "skipped", "no speed series was run: the code job c1 is refused"))
        found.write(data)
        self.assertEqual(bumpfinal.record_final(bump_id)["series"], {"v": ["no series: the code job c1 is refused"]})
        self.assertEqual(bumpfile.load(bump_id)["final"]["numerics"]["v"], {"state": "skipped", "why": "no speed series was run: the code job c1 is refused"})
        data["speed"][0].update(state="done", numerics="always")  # a series that is run and has no RESULT.json, and a numerics that was never made
        found.write(data)
        final = bumpfinal.record_final(bump_id)
        self.assertRegex(final["series"]["v"][0], r"^the series is run and .*RESULT\.json cannot be read as its result")
        self.assertEqual(final["numerics"]["v"], {"state": "skipped", "why": "the numerics was not made: the batch ended before it did"})

    def test_a_final_batch_that_stopped_is_gone_on_with_the_same_batch(self):
        bump_id = self.replayed_bump()
        self.stop_first = True
        self.assertEqual(bumpfinal.run(bump_id, ["v"], note=self.notes.append), "stopped")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["final"]["batch"], data["final"]["series"]), ("replayed", "b1", {}))
        self.assertEqual(data["why"], f"batch b1 is stopped: the time budget is used: `scripts/overgear bump run {bump_id}` goes on")
        with self.assertRaisesRegex(bumpfile.BumpError, "is stopped, not done: there is no result to record"):
            bumpfinal.record_final(bump_id)
        self.assertEqual(bumpfinal.run(bump_id, ["v"], note=self.notes.append), "replayed")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["why"], data["final"]["batch"], list(data["final"]["series"])), (None, "b1", ["v"]))
        self.assertEqual(([batch_id for batch_id, _ in self.runs], os.listdir(batch.batch_root()), sorted(os.listdir(code.code_root()))), (["b1", "b1"], ["b1"], ["c1", "c2"]))

    def test_a_final_batch_that_was_paused_names_one_way_on(self):
        bump_id = self.replayed_bump()
        self.pause_first = True
        self.assertEqual(bumpfinal.run(bump_id, ["v"], note=self.notes.append), "stopped")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["final"]["batch"]), ("replayed", "b1"))
        self.assertEqual(data["why"], f"batch b1 is paused: `scripts/overgear batch resume b1` goes on with it, and `scripts/overgear bump run {bump_id}` takes its result once the batch is done")

    def test_a_batch_that_cannot_run_leaves_the_final_for_the_next_run(self):
        bump_id = self.replayed_bump()

        def busy(*args, **kwargs):
            raise batch.BatchError("batch b7 is being run by another process")

        with mock.patch.object(batch, "run", busy), self.assertRaisesRegex(batch.BatchError, "batch b7"):
            bumpfinal.run(bump_id, ["v"], note=self.notes.append)
        self.assertEqual(bumpfile.load(bump_id)["final"]["batch"], "b1")
        self.assertEqual(bumpfinal.run(bump_id, ["v"], note=self.notes.append), "replayed")
        self.assertEqual(os.listdir(batch.batch_root()), ["b1"])

    def test_a_run_with_other_models_than_the_final_batchs_is_refused_and_changes_nothing(self):
        """Before, `bump run p1 --model other` took the earlier final's result and recorded it as if `other` had been measured."""
        bump_id = self.replayed_bump()
        self.assertEqual(bumpfinal.run(bump_id, ["v"], note=self.notes.append), "replayed")
        before = bumpfile.load(bump_id)
        for models, named in ((["h"], "h is"), (["v", "h"], "v, h are"), (["h", "v"], "h, v are")):
            with self.subTest(models), self.assertRaisesRegex(bumpfile.BumpError, rf"bump {bump_id} has its final batch b1 already, which measures v, and {named} named: a run takes the result "
                                                                              r"of that batch, so name the same models \(`--model v`\)"):
                bumpfinal.run(bump_id, models, note=self.notes.append)
            with self.subTest(models, command=True), mock.patch.object(jobs, "submit") as submit:
                self.assertEqual(self.run_command("bump", "run", bump_id, *[word for model in models for word in ("--model", model)])[0], 1)
                submit.assert_not_called()
        self.assertEqual((bumpfile.load(bump_id), [batch_id for batch_id, _ in self.runs], os.listdir(batch.batch_root())), (before, ["b1"], ["b1"]))
        self.assertEqual(bumpfinal.run(bump_id, ["v"], note=self.notes.append), "replayed")  # the same models: the batch's result again

    def test_a_run_may_name_the_models_of_the_final_batch_in_another_order(self):
        bump_id = self.replayed_bump()
        self.assertEqual(bumpfinal.run(bump_id, ["v", "h"], note=self.notes.append), "replayed")
        self.assertEqual(bumpfinal.run(bump_id, ["h", "v"], note=self.notes.append), "replayed")
        self.assertEqual((bumpfile.load(bump_id)["final"]["batch"], os.listdir(batch.batch_root())), ("b1", ["b1"]))

    def test_show_prints_the_final_and_the_record_is_checked_on_load(self):
        bump_id = self.replayed_bump()
        bumpfinal.run(bump_id, ["v"], note=self.notes.append)
        text = bump.summary(bump_id)
        self.assertIn("final: batch b1; vulkan job c1 passed, hip job c2 passed\n  v:\n    compare 1: old old1+old2, new new1+new2\n    ", text)
        self.assertIn("\n    numerics passed\n", text)
        data = bumpfile.load(bump_id)
        for bad in ({"jobs": {}}, {**data["final"], "series": []}, "b1"):
            with self.subTest(final=bad):
                data["final"] = bad
                with open(os.path.join(bumpfile.bump_dir(bump_id), "BUMP.json"), "w", encoding="utf-8") as handle:
                    json.dump(data, handle)
                with self.assertRaisesRegex(bumpfile.BumpError, "has a final that is not null or an object"):
                    bumpfile.load(bump_id)


class StrataFinalTest(FinalBase):
    """A Strata family has no flavour: one job, whose key in the record is the family's name."""

    def setUp(self):
        super().setUp()
        family = trees.Family("strata-q4", self.checkout, self.script, self.patch_dir)
        patcher = mock.patch.dict(trees.FAMILIES, {"strata-q4": family})
        patcher.start()
        self.addCleanup(patcher.stop)
        table = {**TABLE, "workloads": ["u2"], "checks": [*TABLE["checks"], {"name": "parity", "argv": ["ctest", "--test-dir", "{build}"], "gpu": True}]}
        write(self.tables, "strata-q4.json", json.dumps(table))
        self.add_model("s", "strata-q4", 524288)

    def test_a_strata_family_has_one_final_job_and_one_series_per_model(self):
        bump_id = self.replayed_bump("strata-q4")
        batch_id = bumpfinal.final(bump_id, ["s"], note=self.notes.append)
        data = bumpfile.load(bump_id)
        self.assertEqual(data["final"], {"jobs": {"strata-q4": "c1"}, "batch": batch_id, "series": {}, "cells": {}, "numerics": {}})
        job = code.load("c1")
        self.assertEqual((job["family"], job["flavour"], job["driverless"], job["label"], job["tree"]["patches"]), ("strata-q4", None, True, f"bump-{bump_id}-final", []))
        self.assertEqual([check["name"] for check in job["checks"]], ["differs", "parity", "adapter"])
        self.assertEqual(job["checks"][-1]["argv"], ["python3", "-m", "overgear.adaptercheck", "strata-q4", "{tree}", "{bin}"])
        found = batch.Batch.open(batch_id).read()
        self.assertEqual(found["codes"], ["c1"])
        self.assertEqual([{key: value for key, value in entry.items() if key not in ("state", "why")} for entry in found["speed"]],
                         [batch.speed_entry("c1", f"bump-{bump_id}-s", "bump", None, "s", "strata-q4", {"max_context": 524288, "spec": 3}, ["u2"], numerics="always")])

    def test_run_records_a_strata_bump(self):
        bump_id = self.replayed_bump("strata-q4")
        self.assertEqual(bumpfinal.run(bump_id, ["s"], note=self.notes.append), "replayed")
        self.assertEqual(list(bumpfile.load(bump_id)["final"]["series"]), ["s"])
        self.assertIn("| strata-q4 | c1 | passed |", read(bumpfile.bump_dir(bump_id), "BUMP.md"))

    def test_a_model_registered_before_any_adoption_is_measured_as_the_launcher_starts_it(self):
        """Neither strata-q4 model of this machine has an adopted start (`options` is `{}`), and `bump run` named such a model is not refused: the series is the launcher's own start of it, the
        matrix's engine at the context of its row."""
        self.add_model("q", None)
        self.assertEqual(Registry(self.data_dir).get("q")["options"], {})
        bump_id = self.replayed_bump("strata-q4")
        with self.launcher_starts({"q": ("strata-q4", 1048576)}) as (calls, reading):
            self.assertEqual(bumpfinal.run(bump_id, ["q"], note=self.notes.append), "replayed")
        self.assertEqual([(model, engine, options, hardware) for model, engine, options, hardware in calls], [("q", None, None, reading)] * 2)  # the check of `run`, and `final`'s
        found = batch.Batch.open(bumpfile.load(bump_id)["final"]["batch"]).read()
        self.assertEqual([(entry["spec"]["model_id"], entry["spec"]["engine"], entry["spec"]["options"]) for entry in found["speed"]], [("q", "strata-q4", {"max_context": 1048576})])
        self.assertEqual(list(bumpfile.load(bump_id)["final"]["series"]), ["q"])

    def test_a_model_of_llama_is_refused_for_a_strata_bump(self):
        bump_id = self.replayed_bump("strata-q4")
        with self.assertRaisesRegex(bumpfile.BumpError, "model v runs on llama-vulkan, an engine of the llama family, and the bump is of strata-q4"):
            bumpfinal.final(bump_id, ["v"], note=self.notes.append)


class LlamaNextBumpTest(FinalBase):
    """The second llama.cpp is a family of its own with no patch: the tags of llama.cpp, the one mirror of its upstream, a final job for each of its two builds."""

    def setUp(self):
        super().setUp()
        self.next_patches = os.path.join(self.scratch, "scripts", "next-patches")
        write(self.next_patches, "README.md", "# no patch yet\n")
        family = trees.Family("llama-next", self.checkout, self.script, self.next_patches, "llama")
        patcher = mock.patch.dict(trees.FAMILIES, {"llama-next": family})
        patcher.start()
        self.addCleanup(patcher.stop)
        write(self.tables, "llama-next.json", json.dumps(self.table))
        self.add_model("nv", "llama-next-vulkan")
        self.add_model("nh", "llama-next-hip")

    def next_bump(self, tag="b101"):
        self.moves_on(tag, {"README.md": f"newer than {tag}\n"})
        return bump.new("llama-next", to=tag, note=self.notes.append)

    def test_a_bump_of_llama_next_takes_the_tags_of_llama_cpp_from_the_mirror_of_llama_cpp(self):
        self.assertEqual(bumpfile.TAG_PATTERNS["llama-next"], bumpfile.TAG_PATTERNS["llama"])
        self.commit("a nightly", {OTHER: with_line(LINES, 2, "two")}, tag="nightly")  # newer than the tag, and no tag of the pattern
        tagged = self.commit("the tag", {OTHER: with_line(LINES, 3, "three")}, tag="b101")
        bump_id = bump.new("llama-next", note=self.notes.append)
        data = bumpfile.load(bump_id)
        self.assertEqual((data["family"], data["ref"], data["pin_to"], data["patches"], data["state"]), ("llama-next", "b101", tagged, [], "replayed"))
        self.assertTrue(os.path.isdir(scout.mirror_path("llama-next")))
        self.assertEqual(scout.mirror_path("llama-next"), scout.mirror_path("llama"))

    def test_the_oldest_tag_that_names_an_architecture_is_asked_of_llama_next_too(self):
        names = ("llama", "qwen35")
        self.commit("b101", {ARCH_FILE: arch_table(*names)}, tag="b101")
        wanted = self.commit("b102 teaches the architecture", {ARCH_FILE: arch_table(*names, "newarch")}, tag="b102")
        self.commit("b103", {ARCH_FILE: arch_table(*names, "newarch")}, tag="b103")
        self.assertEqual(bumpfile.resolve("llama-next", self.mirror(), for_arch="newarch")["sha"], wanted)
        self.assertEqual(bumpfile.load(bump.new("llama-next", for_arch="newarch", note=self.notes.append))["ref"], "b102")
        for family in ("strata", "strata-q4"):
            with self.assertRaisesRegex(bumpfile.BumpError, r"for the llama\.cpp families \(llama, llama-next\) only"):
                bump.new(family, for_arch="newarch", note=self.notes.append)

    def test_the_final_jobs_are_a_vulkan_and_a_hip_build_of_the_family_and_its_adapter_check_names_it(self):
        bump_id = self.next_bump()
        batch_id = bumpfinal.final(bump_id, ["nv", "nh"], note=self.notes.append)
        data = bumpfile.load(bump_id)
        self.assertEqual(data["final"], {"jobs": {"vulkan": "c1", "hip": "c2"}, "batch": batch_id, "series": {}, "cells": {}, "numerics": {}})
        vulkan, hip = code.load("c1"), code.load("c2")
        self.assertEqual([(job["family"], job["flavour"], job["label"], job["driverless"]) for job in (vulkan, hip)],
                         [("llama-next", "vulkan", f"bump-{bump_id}-final-vulkan", True), ("llama-next", "hip", f"bump-{bump_id}-final-hip", True)])
        self.assertEqual(vulkan["tree"]["source"], scout.mirror_path("llama"))
        self.assertEqual(vulkan["checks"][-1]["argv"], ["python3", "-m", "overgear.adaptercheck", "llama-next", "{tree}", "{bin}"])
        self.assertEqual(hip["checks"][-1]["argv"], vulkan["checks"][-1]["argv"])
        speed = {entry["spec"]["model_id"]: (entry["spec"]["engine"], entry["code"]) for entry in batch.Batch.open(batch_id).read()["speed"]}
        self.assertEqual(speed, {"nv": ("llama-next-vulkan", "c1"), "nh": ("llama-next-hip", "c2")})  # each model's series is of the build of the job of its engine

    def test_a_model_of_the_other_llama_cpp_is_not_measured_by_a_bump_of_this_one_and_the_other_way_round(self):
        bump_id = self.next_bump()
        with self.assertRaisesRegex(bumpfile.BumpError, "model v runs on llama-vulkan, an engine of the llama family, and the bump is of llama-next"):
            bumpfinal.final(bump_id, ["v"], note=self.notes.append)
        self.three_patches()
        old_id = bump.new("llama", to="b101", note=self.notes.append)
        with self.assertRaisesRegex(bumpfile.BumpError, "model nh runs on llama-next-hip, an engine of the llama-next family, and the bump is of llama"):
            bumpfinal.final(old_id, ["nh"], note=self.notes.append)

    def test_the_plan_of_a_model_names_the_build_of_its_llama_next_engine(self):
        workloads = scout.table("llama-next")["workloads"]
        self.assertEqual(bumpfinal.model_plan(firemine_config.load(), "nh", "llama-next", workloads),
                         {"model": "nh", "engine": "llama-next-hip", "flavour": "hip", "context": 4096, "options": {"max_context": 4096, "spec": 3}, "config_patch": None})
        self.assertEqual(bumpfinal.model_plan(firemine_config.load(), "nv", "llama-next", workloads)["flavour"], "vulkan")

    def test_a_changed_arg_cpp_asks_for_the_refused_flags_to_be_read_again_for_llama_next_too(self):
        self.moves_on("b101", {"common/arg.cpp": "flags\n"})
        bump_id = bump.new("llama-next", to="b101", note=self.notes.append)
        data = bumpfile.load(bump_id)
        data["adopt"] = {"ref_from": "b100"}
        write(self.next_patches, "README.md", "| Patch | What | Checked |\n|---|---|---|\n")  # the table that a bump of a family without a patch edits: empty
        with mock.patch.object(bumpdocs, "_patch_table_text", return_value=("", [])):  # its rows need a finished final batch: not what is looked at here
            found = bumpdocs._reread(data, self.scratch, {"readme": "scripts/next-patches/README.md"})
        self.assertEqual([(entry["path"], "REFUSED_LLAMA_FLAGS" in entry["text"]) for entry in found], [("overgear/arms.py", True)])

    def test_a_repair_of_llama_next_names_its_build_and_the_job_of_a_port_is_vulkan(self):
        bump_id = self.next_bump()
        data = bumpfile.load(bump_id)
        with self.assertRaisesRegex(bumpfile.BumpError, "llama.cpp has 2 builds and a repair is for one of them"):
            bumpfinal._repair_build(data, None)
        self.assertEqual([bumpfinal._repair_build(data, flavour) for flavour in ("vulkan", "hip")], ["vulkan", "hip"])


class RepairRefusalTest(RepairBase):
    def test_repair_is_refused_before_a_final_and_makes_nothing(self):
        bump_id = self.replayed_bump()
        with self.assertRaisesRegex(bumpfile.BumpError, rf"bump {bump_id} has no final batch: `scripts/overgear bump run {bump_id} --model <id>` makes and runs it, and a repair is for a final job that failed"):
            self.repair(bump_id)
        self.nothing_was_made()

    def test_repair_is_refused_for_a_bump_that_is_not_replayed(self):
        conflict = self.first_conflict()
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {conflict} is conflict: a final job is repaired when every patch has an answer"):
            self.repair(conflict)
        self.nothing_was_made()

    def test_repair_is_refused_when_the_final_batch_has_not_ended_or_its_job_has_not_failed(self):
        self.stop_first = True
        bump_id = self.replayed_bump()
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "stopped")
        with self.assertRaisesRegex(bumpfile.BumpError, f"the final batch b1 of bump {bump_id} is stopped, not done: `scripts/overgear bump run {bump_id} --model <id>` goes on with it"):
            self.repair(bump_id)
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        before = bumpfile.load(bump_id)
        with self.assertRaisesRegex(bumpfile.BumpError, "the final job c1 \\(vulkan\\) is passed, not failed: only a final job that failed is repaired"):
            self.repair(bump_id, "vulkan")  # the Vulkan job passed: the HIP one is the one that failed
        code.set_state(code.load("c2"), "passed")
        with self.assertRaisesRegex(bumpfile.BumpError, "the final job c2 \\(hip\\) is passed, not failed"):
            self.repair(bump_id, "hip")
        code.set_state(code.load("c2"), "refused", "the base variant is not there to try the checks on: the build failed")
        with self.assertRaisesRegex(bumpfile.BumpError, "the final job c2 \\(hip\\) is refused, not failed"):
            self.repair(bump_id, "hip")
        self.assertEqual((bumpfile.load(bump_id), os.listdir(batch.batch_root()), sorted(os.listdir(code.code_root()))), (before, ["b1"], ["c1", "c2"]))

    def test_the_build_is_named_for_llama_and_not_for_a_strata_family(self):
        bump_id = self.failed_bump()
        for flavour in (None, "cuda"):
            with self.subTest(flavour), self.assertRaisesRegex(bumpfile.BumpError, "llama.cpp has 2 builds and a repair is for one of them: name it with --flavour vulkan or hip"):
                self.repair(bump_id, flavour)
        with self.assertRaisesRegex(Exception, "unknown driver"):
            self.repair(bump_id, "hip", "gpt")
        with self.assertRaisesRegex(Exception, "time budget"):
            self.repair(bump_id, "hip", budget_minutes=0)
        self.assertEqual((os.listdir(batch.batch_root()), sorted(os.listdir(code.code_root()))), (["b1"], ["c1", "c2"]))

    def test_a_bump_with_no_patch_left_has_nothing_to_repair(self):
        self.three_patches()
        self.moves_on("b101", {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine"), VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine"),
                               THIRD: self.patch_text(THIRD, 20, "line 20 by firemine")})
        bump_id = self.new(to="b101")
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        self.assertEqual(code.load("c2")["state"], "failed")
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} has no patch of firemine's left \\(every one is upstream's\\): the final job c2 \\(hip\\) failed on the bare new commit"):
            self.repair(bump_id)
        self.assertEqual(sorted(os.listdir(code.code_root())), ["c1", "c2"])

    def test_a_second_repair_or_run_is_refused_while_one_holds_the_bump(self):
        bump_id = self.failed_bump()
        with open(os.path.join(bumpfile.bump_dir(bump_id), "RUN.lock"), "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} is being run by another process"):
                self.repair(bump_id)
        self.assertEqual(sorted(os.listdir(code.code_root())), ["c1", "c2"])


class RepairTest(RepairBase):
    def test_a_passed_repair_is_the_next_numbered_patch_and_puts_the_failed_final_aside(self):
        bump_id = self.failed_bump()
        failed, series = bumpfile.load(bump_id)["final"], self.patch_texts(bump_id)
        self.outcomes = [self.repaired()]
        self.assertEqual(self.repair(bump_id), "repaired")
        data = bumpfile.load(bump_id)
        name = "0004-repair-hip.patch"
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "clean"), (self.c, "clean"), (name, "repair")])
        self.assertEqual(self.entry(bump_id, name), {"name": name, "status": "repair", "job": "c3", "batch": "b2", "why": "repairs the series at b101 for hip: checks failed: backend-ops"})
        self.assertEqual((data["final"], data["state"], data["why"], data["jobs"]), (None, "replayed", None, ["c3"]))
        self.assertEqual(data["finals_failed"], [{**failed, "repairs": {"hip": {"job": "c3", "batch": "b2", "patch": name}}}])
        self.assertEqual(self.written(bump_id), [self.a, self.b, self.c, name])
        written = read(os.path.join(bumpfile.bump_dir(bump_id), "patches"), name)
        self.assertEqual((headers(written)["Subject"], headers(written)["From"]), ("[PATCH] Repair the series at b101 for hip", "overgear <overgear@localhost>"))
        self.assertIn("failed on the hip build (checks failed: backend-ops). Job c3 of bump p1 changed the code", " ".join(headers(written)["message"].split()))
        self.assertIn("+line 21 repaired\n", written)
        self.assertEqual([line for line in written.splitlines() if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))], ["-line 21", "+line 21 repaired"])  # the repair alone
        self.assertTrue(self.applies(self.replayed_tree(bump_id, [self.a, self.b, self.c]), os.path.join(bumpfile.bump_dir(bump_id), "patches", name)))
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")  # the scratch tree holds the repair as a commit on the series
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "5")
        self.assertEqual(git(replay, "log", "-1", "--format=%an <%ae>%n%s").splitlines(), ["overgear <overgear@localhost>", "Repair the series at b101 for hip"])
        self.assertEqual((git(replay, "status", "--porcelain"), read(replay, THIRD)), ("", self.REPAIRED))
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")  # every patch has an answer, and the tree is as the record says
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "5")
        report = read(bumpfile.bump_dir(bump_id), "BUMP.md")
        for words in (f"| {name} | repair | c3 |", "## The final batches put aside", "| b1 | hip | c2 | failed | c3 |", "| b1 | vulkan | c1 | passed |  |"):
            self.assertIn(words, report)
        self.assertIn("final put aside: batch b1; vulkan job c1 passed, hip job c2 failed, repaired by job c3", bump.summary(bump_id))
        self.assertEqual((code.load("c3")["late"], [check["name"] for check in code.load("c3")["checks"]][1:]), ([], ["backend-ops", "adapter"]))  # a repair waits for no series
        # the job: the series as its change on the bare new commit (the final jobs' base, so the base variant that the final batch built is its base too), the checks of the HIP build, one driver
        job = code.load("c3")
        self.assertEqual((job["kind"], job["family"], job["flavour"], job["label"], job["driverless"], job["drivers"], job["tree"]["patches"]),
                         ("port", "llama", "hip", f"bump-{bump_id}-repair-hip", True, ["local"], []))
        self.assertEqual((job["tree"]["pin"], job["tree"]["patch_dir"]), (data["pin_to"], os.path.join(bumpfile.bump_dir(bump_id), "no-patches")))
        self.assertEqual(code.base_variant_id(job["tree"], "hip"), code.base_variant_id(code.load("c2")["tree"], "hip"))
        self.assertEqual(job["checks"], [checks.validate(check) for check in bumpfinal.final_checks("llama", "hip", carries=True)])
        self.assertEqual(read(code.job_dir("c3"), "CHANGE.patch"), series)
        self.assertEqual(job["files_hint"], [OTHER, VULKAN, THIRD])
        for words in (f"The series of firemine's patches at b101 ({data['pin_to'][:12]}) fails the checks on hip: checks failed: backend-ops. The log of the failed run: ",
                      os.path.join(code.job_dir("c2"), "attempts", "1", "checks", "backend-ops.log"), "keeping what every patch is for", f"{self.a} (", f"{self.c} (third: the third)",
                      "the series is `CHANGE.patch` of this job"):
            self.assertIn(words, job["goal"])
        found = batch.Batch.open("b2").read()
        self.assertEqual((found["codes"], found["speed"], found["claude_cap"], found["budget_minutes"]), (["c3"], [], 0, batch.DEFAULT_BUDGET_MINUTES))
        self.assertEqual(self.runs[-1], ("b2", ["new"]))
        self.assertIn(f"patch {name}: repair (job c3)", self.notes)

    def test_the_driver_and_the_budget_are_the_repair_jobs(self):
        bump_id = self.failed_bump()
        self.outcomes = [self.repaired()]
        self.assertEqual(bumpfinal.repair(bump_id, "hip", "claude", 90, note=self.notes.append), "repaired")
        found = batch.Batch.open("b2").read()
        self.assertEqual((code.load("c3")["drivers"], found["claude_cap"], found["budget_minutes"]), (["claude"], 3, 90))
        other = self.failed_bump(tag="b102")
        self.outcomes = [self.repaired()]
        self.assertEqual(bumpfinal.repair(other, "hip", None, note=self.notes.append), "repaired")
        self.assertEqual((code.load(bumpfile.load(other)["jobs"][0])["drivers"], batch.Batch.open(self.runs[-1][0]).read()["claude_cap"]), (None, 2))

    def test_a_new_final_is_made_from_the_whole_series_with_the_repair_in_it(self):
        bump_id = self.failed_bump()
        self.outcomes = [self.repaired()]
        self.repair(bump_id)
        self.failing = set()
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["final"]["jobs"], data["final"]["batch"], len(data["finals_failed"]), data["state"]), ({"vulkan": "c4", "hip": "c5"}, "b3", 1, "replayed"))
        for code_id in ("c4", "c5"):
            job = code.load(code_id)
            self.assertEqual(read(code.job_dir(code_id), "CHANGE.patch"), self.patch_texts(bump_id))  # the three patches and the repair, in name order
            self.assertEqual((job["driverless"], job["drivers"]), (True, []))
            self.assertEqual(read(job["tree"]["dest"], THIRD).splitlines()[19:21], ["line 20 by firemine", "line 21 repaired"])
        self.assertEqual(self.written(bump_id), [self.a, self.b, self.c, "0004-repair-hip.patch"])
        self.assertEqual(sorted(os.listdir(paths.campaign_root())), [f"bump-{bump_id}-2-v", f"bump-{bump_id}-v"])  # the second final has a campaign of its own
        self.assertEqual(batch.Batch.open("b3").read()["speed"][0]["campaign"], f"bump-{bump_id}-2-v")
        self.assertEqual(bumpjudge.adoptable(data), [])

    def test_a_repair_that_did_not_pass_leaves_the_bump_and_its_final_as_they_were_and_the_next_call_is_another_try(self):
        bump_id = self.failed_bump()
        before = bumpfile.load(bump_id)
        for state, why in (("failed", "no driver has attempts left; the last attempt: the build failed"), ("refused", "the base variant is not there to try the checks on: the build failed"),
                           ("escaped", "a session changed files outside its tree (firemine changed: x)")):
            with self.subTest(state):
                self.outcomes = [self.ends(state, why)]
                self.assertEqual(self.repair(bump_id), "failed")
                data = bumpfile.load(bump_id)
                self.assertEqual((data["state"], data["why"], data["final"]["jobs"], data["finals_failed"], self.patches_of(bump_id)),
                                 ("replayed", f"the repair job {data['final']['repairs']['hip']['job']} of hip is {state}: {why}", before["final"]["jobs"], [], self.patches_of(bump_id)))
                self.assertEqual(self.written(bump_id), [self.a, self.b, self.c])
        self.assertEqual(bumpfile.load(bump_id)["final"]["repairs"]["hip"]["job"], "c5")  # each call made its own job and batch: c3, c4, c5
        self.assertEqual(sorted(os.listdir(batch.batch_root())), ["b1", "b2", "b3", "b4"])
        self.outcomes = [self.repaired()]
        self.assertEqual(self.repair(bump_id), "repaired")  # the next call after a failure is a fresh try that can pass
        self.assertEqual((bumpfile.load(bump_id)["state"], bumpfile.load(bump_id)["why"], bumpfile.load(bump_id)["patches"][-1]["job"]), ("replayed", None, "c6"))

    def test_a_repair_that_was_stopped_goes_on_with_the_same_job_and_batch(self):
        bump_id = self.failed_bump()
        self.stop_first = True
        self.assertEqual(self.repair(bump_id), "stopped")
        data = bumpfile.load(bump_id)
        self.assertEqual(data["final"]["repairs"], {"hip": {"job": "c3", "batch": "b2"}})
        self.assertEqual(data["why"], f"batch b2 is stopped: the time budget is used: `scripts/overgear bump repair {bump_id} --flavour hip` goes on")
        self.assertEqual((data["state"], self.written(bump_id)), ("replayed", [self.a, self.b, self.c]))
        self.outcomes = [self.repaired()]
        self.assertEqual(self.repair(bump_id), "repaired")
        self.assertEqual(([batch_id for batch_id, _ in self.runs], sorted(os.listdir(code.code_root())), sorted(os.listdir(batch.batch_root()))), (["b1", "b2", "b2"], ["c1", "c2", "c3"], ["b1", "b2"]))
        self.assertEqual(bumpfile.load(bump_id)["jobs"], ["c3"])

    def test_a_repair_whose_batch_was_paused_names_one_way_on(self):
        bump_id = self.failed_bump()
        self.pause_first = True
        self.assertEqual(self.repair(bump_id), "stopped")
        self.assertEqual(bumpfile.load(bump_id)["why"], f"batch b2 is paused: `scripts/overgear batch resume b2` goes on with it, and `scripts/overgear bump repair {bump_id} --flavour hip` takes its result once the batch is done")

    def test_a_repair_that_passed_and_was_not_taken_is_taken_on_the_next_call_without_a_batch(self):
        bump_id = self.failed_bump()
        self.outcomes = [self.repaired()]
        with mock.patch.object(bumpreplay, "_export", side_effect=KeyboardInterrupt("killed after the commit")), self.assertRaises(KeyboardInterrupt):
            self.repair(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["final"]["repairs"], bumpfile.load(bump_id)["finals_failed"]), ({"hip": {"job": "c3", "batch": "b2"}}, []))
        self.assertEqual(self.repair(bump_id), "repaired")
        self.assertEqual(([batch_id for batch_id, _ in self.runs], self.written(bump_id)), (["b1", "b2"], [self.a, self.b, self.c, "0004-repair-hip.patch"]))
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "5")  # the repair once, not twice

    def test_a_repair_that_cannot_be_taken_fails_and_changes_nothing(self):
        bump_id = self.failed_bump()
        self.outcomes = [self.repaired()]
        with mock.patch.object(bumpreplay, "_commit_file", side_effect=bumpfile.BumpError("0004-repair-hip.patch is not the output of git format-patch")):
            self.assertEqual(self.repair(bump_id), "failed")
        data = bumpfile.load(bump_id)
        self.assertEqual(data["why"], "the repair of hip (job c3) passed, and it cannot be taken: 0004-repair-hip.patch is not the output of git format-patch")
        self.assertEqual((data["state"], data["finals_failed"], self.written(bump_id), len(data["patches"])), ("replayed", [], [self.a, self.b, self.c], 3))
        self.assertEqual([name for name in os.listdir(bumpfile.bump_dir(bump_id)) if name.startswith(".repair.")], [])
        self.assertEqual(data["final"]["repairs"], {"hip": {"job": "c3", "batch": "b2", "untaken": "0004-repair-hip.patch is not the output of git format-patch"}})

    def test_a_repair_that_passed_and_cannot_be_taken_is_not_taken_again_and_the_next_call_makes_another_job(self):
        """The same job would fail the same way (a change that does not apply to the series, a number that is out), so the next `repair` is another try with a job of its own, as after a job
        that did not pass; it is not a dead end with the passed job taken again and again."""
        bump_id = self.failed_bump()
        self.outcomes = [self.repaired()]
        with mock.patch.object(bumpreplay, "_commit_file", side_effect=bumpfile.BumpError("the repair does not apply to the series")):
            self.assertEqual(self.repair(bump_id), "failed")
            self.assertEqual(bumpfile.load(bump_id)["final"]["repairs"]["hip"]["job"], "c3")
            self.outcomes = [self.repaired()]
            self.assertEqual(self.repair(bump_id, driver="claude"), "failed")  # another job, c4, in a batch of its own: the take fails again, and the call does not take c3 again
        data = bumpfile.load(bump_id)
        self.assertEqual((data["final"]["repairs"]["hip"]["job"], data["final"]["repairs"]["hip"]["batch"], data["jobs"], sorted(os.listdir(batch.batch_root()))), ("c4", "b3", ["c3", "c4"], ["b1", "b2", "b3"]))
        self.assertEqual((code.load("c4")["drivers"], data["why"]), (["claude"], "the repair of hip (job c4) passed, and it cannot be taken: the repair does not apply to the series"))
        self.outcomes = [self.repaired()]
        self.assertEqual(self.repair(bump_id), "repaired")  # a third job, and this time it can be taken
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["why"], data["final"], [(entry["name"], entry["job"]) for entry in data["patches"] if entry["status"] == "repair"]),
                         ("replayed", None, None, [("0004-repair-hip.patch", "c5")]))
        self.assertEqual((self.written(bump_id), data["finals_failed"][0]["repairs"]), ([self.a, self.b, self.c, "0004-repair-hip.patch"], {"hip": {"job": "c5", "batch": "b4", "patch": "0004-repair-hip.patch"}}))

    def test_a_repair_that_leaves_the_series_as_it_is_writes_no_patch_and_puts_the_final_aside(self):
        """The checks passed this time: the failure was not the series'. There is no patch to write, and a final that stays recorded could not be made again."""
        bump_id = self.failed_bump()
        self.outcomes = [self.repaired(with_line(LINES, 20, "line 20 by firemine"))]
        self.assertEqual(self.repair(bump_id), "repaired")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["final"], len(data["finals_failed"]), self.written(bump_id), data["state"]), (None, 1, [self.a, self.b, self.c], "replayed"))
        self.assertEqual(data["finals_failed"][0]["repairs"], {"hip": {"job": "c3", "batch": "b2"}})
        self.assertIn("the repair job c3 passed with the series as it is: no patch is written", " ".join(self.notes))
        self.failing = set()
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [])

    def test_a_repair_patch_is_numbered_after_every_patch_of_the_record_the_dropped_ones_too(self):
        """The third patch is upstream's: its number has no file, and a repair that took it would be named by the third patch's row in the README. A second repair is the next number."""
        self.three_patches()
        self.moves_on("b101", {THIRD: self.patch_text(THIRD, 20, "line 20 by firemine")})
        bump_id = bump.new("llama", to="b101", note=self.notes.append)
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "clean"), (self.c, "upstream")])
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        self.outcomes = [self.repaired()]
        self.assertEqual(self.repair(bump_id), "repaired")
        self.assertEqual(self.written(bump_id), [self.a, self.b, "0004-repair-hip.patch"])
        self.failing = {"vulkan"}
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        self.outcomes = [self.passes(THIRD, with_line(self.REPAIRED, 22, "line 22 repaired too"))]
        self.assertEqual(self.repair(bump_id, "vulkan"), "repaired")
        self.assertEqual(self.written(bump_id), [self.a, self.b, "0004-repair-hip.patch", "0005-repair-vulkan.patch"])
        data = bumpfile.load(bump_id)
        self.assertEqual((len(data["finals_failed"]), [entry["name"] for entry in data["patches"]][-2:]), (2, ["0004-repair-hip.patch", "0005-repair-vulkan.patch"]))
        self.assertEqual(read(code.job_dir(data["patches"][-1]["job"]), "CHANGE.patch"), "".join(read(os.path.join(bumpfile.bump_dir(bump_id), "patches"), name) for name in self.written(bump_id)[:3]))
        self.assertEqual(sorted(os.listdir(paths.campaign_root())), [f"bump-{bump_id}-2-v", f"bump-{bump_id}-v"])  # only two finals made campaigns: the third is not made yet
        self.failing = set()
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        self.assertEqual(sorted(os.listdir(paths.campaign_root())), [f"bump-{bump_id}-2-v", f"bump-{bump_id}-3-v", f"bump-{bump_id}-v"])
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [])

    def test_the_record_of_finals_put_aside_is_checked_on_load(self):
        bump_id = self.failed_bump()
        data = bumpfile.load(bump_id)
        for bad in ({"batch": "b1"}, "b1", None):
            with self.subTest(bad):
                with open(os.path.join(bumpfile.bump_dir(bump_id), "BUMP.json"), "w", encoding="utf-8") as handle:
                    json.dump({**data, "finals_failed": bad if isinstance(bad, str) or bad is None else [bad]}, handle)
                with self.assertRaisesRegex(bumpfile.BumpError, "has finals_failed that is not a list of finals"):
                    bumpfile.load(bump_id)


class StrataRepairTest(RepairBase):
    """A Strata family has one build, named by the family and not by a flavour."""

    def setUp(self):
        super().setUp()
        family = trees.Family("strata-q4", self.checkout, self.script, self.patch_dir)
        patcher = mock.patch.dict(trees.FAMILIES, {"strata-q4": family})
        patcher.start()
        self.addCleanup(patcher.stop)
        table = {**TABLE, "workloads": ["u2"], "checks": [*TABLE["checks"], {"name": "parity", "argv": ["ctest", "--test-dir", "{build}"], "gpu": True}]}
        write(self.tables, "strata-q4.json", json.dumps(table))
        self.add_model("s", "strata-q4", 524288)
        self.failing = {None}

    def test_a_strata_final_is_repaired_with_no_flavour(self):
        bump_id = self.replayed_bump("strata-q4")
        self.assertEqual(bumpfinal.run(bump_id, ["s"], "local", note=self.notes.append), "replayed")
        with self.assertRaisesRegex(bumpfile.BumpError, "strata-q4 has one build and no flavour: leave --flavour out"):
            self.repair(bump_id, "hip")
        self.outcomes = [self.repaired()]
        self.assertEqual(self.repair(bump_id, None), "repaired")
        name = "0004-repair-strata-q4.patch"
        data = bumpfile.load(bump_id)
        self.assertEqual(self.written(bump_id), [self.a, self.b, self.c, name])
        job = code.load("c2")
        self.assertEqual((job["flavour"], job["label"], job["tree"]["patches"], [check["name"] for check in job["checks"]]), (None, f"bump-{bump_id}-repair-strata-q4", [], ["differs", "parity", "adapter"]))
        self.assertEqual((data["final"], data["finals_failed"][0]["repairs"], self.entry(bump_id, name)["why"]),
                         (None, {"strata-q4": {"job": "c2", "batch": "b2", "patch": name}}, "repairs the series at b101 for strata-q4: checks failed: backend-ops"))
        self.failing = set()
        self.assertEqual(bumpfinal.run(bump_id, ["s"], "local", note=self.notes.append), "replayed")
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [])
        self.assertEqual(sorted(os.listdir(paths.campaign_root())), [f"bump-{bump_id}-2-s", f"bump-{bump_id}-s"])


class PinnedBuildTest(FinalBase):
    """The series of a bump compare the new commit with the launcher's own build, and `adopt` builds the new pin with the real script: what neither of them may take on trust is that
    the build is what the stamp of its script says (build-llama/{hip,vulkan}, build-strata and build-strata-q4 had none, and build-llama/hip carried the CMake cache of an older pin)."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(bumpfinal, "check_pinned_builds", REAL_CHECK_PINNED_BUILDS)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.bin = os.path.join(self.scratch, "build-llama", "vulkan", "bin")
        write(self.bin, "llama-server", "binary\n")
        write(self.bin, "libllama.so", "library\n")
        for name in ("llama-server", "libllama.so"):
            os.utime(os.path.join(self.bin, name), (1000, 1000))
        self.config = {"llama": {"llama-vulkan": {"server_bin": os.path.join(self.bin, "llama-server")}, "llama-hip": {"server_bin": os.path.join(self.scratch, "build-llama", "hip", "bin", "llama-server")}}}

    def stamp(self, **changes):
        family = trees.FAMILIES["llama"]
        found = build_stamp.stamp(family.build_script, family.patch_dir, None, (), now="2026-12-19T00:00:00+01:00")
        write(os.path.dirname(self.bin), "build-stamp.json", json.dumps({**found, **changes}, indent=2) + "\n")
        os.utime(os.path.join(os.path.dirname(self.bin), "build-stamp.json"), (2000, 2000))

    def data(self):
        if not self.patch_count:
            self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        return bumpfile.load(bump.new("llama", to="b101", note=self.notes.append))

    def plans(self, *engines):
        return [{"model": engine, "engine": engine, "flavour": "vulkan", "context": 4096, "options": {"max_context": 4096}} for engine in engines]

    def test_a_build_that_its_script_stamped_with_the_old_pin_and_the_patches_of_the_repository_is_a_baseline(self):
        data = self.data()
        self.stamp()
        bumpfinal.check_pinned_builds(data, self.plans("llama-vulkan"), self.config)

    def test_a_build_with_no_stamp_is_refused_with_the_command_that_builds_it(self):
        data = self.data()
        with self.assertRaisesRegex(bumpfile.BumpError, rf"the pinned llama-vulkan is the baseline of the series of bump {data['id']}, and it is not provably llama {self.pin[:12]} with its patches: "
                                                    r"the llama-vulkan build in .* has no build stamp .*run scripts/build-fake\.sh --backend vulkan"):
            bumpfinal.check_pinned_builds(data, self.plans("llama-vulkan"), self.config)

    def test_a_build_of_other_patches_than_the_repository_holds_is_refused(self):
        data = self.data()
        self.stamp()
        with open(os.path.join(self.patch_dir, self.a), "a", encoding="utf-8") as handle:
            handle.write("\n")  # the repository changed after the build
        with self.assertRaisesRegex(bumpfile.BumpError, "built with other patches than fake-patches holds now"):
            bumpfinal.check_pinned_builds(data, self.plans("llama-vulkan"), self.config)

    def test_a_build_of_another_pin_than_the_bump_moves_from_is_refused(self):
        data = self.data()
        self.stamp()
        data["pin_from"] = "f" * 40
        with self.assertRaisesRegex(bumpfile.BumpError, rf"was built at {self.pin[:12]} and bump {data['id']} moves ffffffffffff: the pin of the build script was changed after the bump was made"):
            bumpfinal.check_pinned_builds(data, self.plans("llama-vulkan"), self.config)

    def test_a_configuration_with_no_build_of_the_engine_is_refused(self):
        data = self.data()
        with self.assertRaisesRegex(bumpfile.BumpError, "the launcher's configuration has no build of llama-next-hip"):
            bumpfinal.check_pinned_builds(data, self.plans("llama-next-hip"), self.config)

    def test_each_engine_of_the_plans_is_looked_at_once(self):
        data = self.data()
        self.stamp()
        with self.assertRaisesRegex(bumpfile.BumpError, "the pinned llama-hip is the baseline"):
            bumpfinal.check_pinned_builds(data, self.plans("llama-vulkan", "llama-hip", "llama-vulkan"), self.config)  # vulkan is stamped, hip is not

    def test_final_refuses_before_it_makes_anything_and_run_refuses_before_it_ports_anything(self):
        bump_id = bumpfile.load(self.replayed_bump())["id"]
        with mock.patch.object(firemine_config, "load", lambda: {"data_dir": self.data_dir, **self.config}):
            with self.assertRaisesRegex(bumpfile.BumpError, "no build stamp"):
                bumpfinal.final(bump_id, ["v"], note=self.notes.append)
            self.nothing_was_made()
            with self.assertRaisesRegex(bumpfile.BumpError, "no build stamp"):
                bumpfinal.run(bump_id, ["v"], note=self.notes.append)
            self.nothing_was_made()
            self.stamp()
            batch_id = bumpfinal.final(bump_id, ["v"], note=self.notes.append)
            self.assertTrue(batch_id)

    def test_what_the_adoption_built_is_checked_against_the_new_pin_and_the_new_patches(self):
        """`adopt` runs the real script; a script that exits 0 and leaves an old or no stamp has not built what was adopted. An engine that the configuration does not name is not looked at."""
        data = self.data()
        config = {"llama": {"llama-vulkan": self.config["llama"]["llama-vulkan"]}}
        with self.assertRaisesRegex(bumpfile.BumpError, "the build script ran and the llama-vulkan it left is not provably llama .* with the new patches: .* has no build stamp"):
            bumpadopt.check_built(data, config, self.notes.append)
        self.stamp(pin="b" * 40)
        with self.assertRaisesRegex(bumpfile.BumpError, "the build script ran and the llama-vulkan it left is not provably llama .*built at bbbbbbbbbbbb, and build-fake.sh pins"):
            bumpadopt.check_built(data, config, self.notes.append)
        self.stamp()
        with self.assertRaisesRegex(bumpfile.BumpError, f"was built at {self.pin[:12]}, and bump {data['id']} moved the pin to {data['pin_to'][:12]}: the build script did not rebuild it"):
            bumpadopt.check_built(data, config, self.notes.append)
        data["pin_to"] = self.pin   # the script pins what the stamp says: the build is the one that the adoption moved the pin to
        self.notes.clear()
        bumpadopt.check_built(data, config, self.notes.append)
        patches = build_stamp.stamp(trees.FAMILIES["llama"].build_script, trees.FAMILIES["llama"].patch_dir)["patches"]
        self.assertEqual(self.notes, [f"llama-vulkan: stamped at {self.pin[:12]}, patches {patches[:12]}", "llama-hip: the launcher's configuration names no build of it: not looked at"])


if __name__ == "__main__":
    unittest.main()
