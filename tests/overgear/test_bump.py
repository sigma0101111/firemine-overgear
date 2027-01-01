"""overgear.bump: a new bump, a carry, a bump of an engine that no model uses, and the command."""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from firemine import httpd
from firemine.registry import Registry
from firemine import config as firemine_config
from overgear import batch, bump, bumpadopt, bumpfile, bumpfinal, bumpjudge, bumpreplay, campaign, cli, code, jobs, paths, scout, trees

from .bumpbase import ARCH_FILE, AdoptBase, CarryBase, Killed, LINES, NextBase, OTHER, PortBase, RepairBase, ReplayBase, TwoFolders, VULKAN, arch_table, digest, git, read, with_line, write
from .test_scout import TABLE


class NewTest(ReplayBase):
    def test_new_writes_the_dossier_before_the_replay(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        with mock.patch.object(bumpreplay, "replay", return_value="replaying") as replay:
            bump_id = self.new()
        self.assertEqual(bump_id, "p1")
        replay.assert_called_once()
        data = bumpfile.load("p1")
        self.assertEqual(sorted(data), sorted(["id", "family", "pin_from", "pin_to", "ref", "date", "created", "patches", "jobs", "final", "finals_failed", "batch", "adopt", "undo", "state", "why", "carry"]))
        self.assertEqual((data["id"], data["family"], data["pin_from"], data["pin_to"], data["ref"]), ("p1", "llama", self.pin, self.sha_of("b101"), "b101"))
        self.assertEqual(data["date"], git(self.up, "log", "-1", "--format=%cI", "b101").strip())
        self.assertRegex(data["created"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
        self.assertEqual(data["patches"], [{"name": name, "status": "pending", "sha256": digest(os.path.join(self.patch_dir, name))} for name in (self.a, self.b, self.c)])
        self.assertEqual((data["jobs"], data["final"], data["finals_failed"], data["batch"], data["state"], data["why"]), ([], None, [], None, "replaying", None))
        self.assertEqual(os.listdir(os.path.join(bumpfile.bump_dir("p1"), "patches")), [])
        self.assertTrue(os.path.isfile(os.path.join(bumpfile.bump_dir("p1"), "BUMP.md")))

    def test_a_branch_that_moved_after_the_mirror_was_cloned_is_read_at_its_head_now(self):
        """The mirror holds every branch of the upstream as it was when it was cloned and fetches only the table's: `bump new llama --to feature` took the head that `feature` had then, and
        the bump would have built that old commit under the branch's name. `bump new` asks the mirror for the branch it was told to go to."""
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        git(self.up, "checkout", "-q", "-b", "feature")
        before = self.commit("the feature begins", {"README.md": "feature\n"})
        git(self.up, "checkout", "-q", "master")
        self.mirror()  # cloned here: `feature` is at `before`
        git(self.up, "checkout", "-q", "feature")
        after = self.commit("the feature moves on", {"README.md": "feature, moved on\n"})
        git(self.up, "checkout", "-q", "master")
        self.assertEqual(git(scout.mirror_path("llama"), "rev-parse", "refs/heads/feature").strip(), before)
        data = bumpfile.load(self.new(to="feature"))
        self.assertEqual((data["ref"], data["pin_to"]), ("feature", after))

    def test_ids_follow_each_other_and_the_target_is_the_newest_tag_without_one(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        self.assertEqual(self.new(), "p1")
        self.assertEqual(self.new(to="b101"), "p2")
        self.assertEqual(bumpfile.load("p2")["ref"], "b101")
        for bump_id in ("p0", "q1", "p", "1", "p1/../p1", None):
            with self.subTest(bump_id), self.assertRaisesRegex(bumpfile.BumpError, "no bump"):
                bumpfile.bump_dir(bump_id)
        with self.assertRaisesRegex(bumpfile.BumpError, "no bump p3"):
            bumpfile.load("p3")

    def test_new_for_an_architecture_goes_to_the_tag_that_names_it(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        wanted = self.moves_on("b102", {ARCH_FILE: arch_table("llama", "qwen35", "newarch")})
        self.moves_on("b103", {"README.md": "newest\n"})
        bump_id = self.new(for_arch="newarch")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["ref"], data["pin_to"]), ("b102", wanted))
        self.assertEqual(bumpfile.load(self.new())["ref"], "b103")  # with no target: the newest tag

    def test_a_record_that_is_not_a_bump_is_refused(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new(to="b101")
        path = os.path.join(bumpfile.bump_dir(bump_id), "BUMP.json")
        with open(path, encoding="utf-8") as handle:
            good = json.load(handle)
        for broken in ({**good, "id": "p2"}, {key: value for key, value in good.items() if key != "state"}, {**good, "patches": {"a": 1}},
                       {**good, "patches": [{"name": "x.patch", "status": "done"}]}, {**good, "patches": [{"status": "clean"}]}):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(broken, handle)
            with self.subTest(sorted(broken)), self.assertRaisesRegex(bumpfile.BumpError, "is not the record of bump p1|has patches that are not objects"):
                bumpfile.load(bump_id)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({**good, "state": "done"}, handle)
        with self.assertRaisesRegex(bumpfile.BumpError, "has the state 'done', not one of replaying, conflict, replayed, failed"):
            bumpfile.load(bump_id)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        with self.assertRaisesRegex(bumpfile.BumpError, "cannot read"):
            bumpfile.load(bump_id)

    def test_a_refused_target_leaves_no_dossier(self):
        self.three_patches()
        with self.assertRaises(bumpfile.BumpError):
            self.new(to="b99")
        self.assertFalse(os.path.exists(os.path.join(self.lab, "bumps")))

    def test_an_architecture_for_a_strata_family_is_refused_before_the_network_is_used(self):
        with self.assertRaisesRegex(bumpfile.BumpError, "for the llama\\.cpp families \\(llama, llama-next\\) only"):
            bump.new("strata-q4", for_arch="newarch", note=self.notes.append)
        with self.assertRaisesRegex(bumpfile.BumpError, "no tag pattern"):
            bump.new("nosuch", note=self.notes.append)
        self.assertEqual(self.notes, [])
        self.assertFalse(os.path.exists(os.path.join(self.lab, "upstream")))

    def test_the_launchers_checkout_is_not_touched_and_the_tree_is_the_mirrors(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        state = lambda: (git(self.checkout, "rev-parse", "HEAD"), git(self.checkout, "status", "--porcelain"), git(self.checkout, "worktree", "list"))
        before = state()
        with open(self.script, encoding="utf-8") as handle:
            script = handle.read()
        self.new()
        self.assertEqual(before, state())
        with open(self.script, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), script)  # the pin moves at adoption, not here
        scratch_tree = os.path.join(bumpfile.bump_dir("p1"), "replay")
        self.assertIn(scratch_tree, re.findall(r"(?m)^worktree (.*)$", git(scout.mirror_path("llama"), "worktree", "list", "--porcelain")))
        self.assertTrue(scratch_tree.startswith(os.path.realpath(self.lab) + os.sep))


class CommandTest(ReplayBase):
    def test_new_and_show(self):
        self.three_patches()
        self.moves_on("b101", {VULKAN: with_line(LINES, 10, "line 10 by firemine")}, "upstream has the second patch's change")
        code, out, err = self.run_command("bump", "new", "llama", "--to", "b101")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("bump p1", out)
        self.assertIn(bumpfile.bump_dir("p1"), out)
        code, shown, err = self.run_command("bump", "show", "p1")
        self.assertEqual((code, err), (0, ""))
        for text in ("p1", "llama", self.pin[:12], self.sha_of("b101")[:12], "b101", "replayed", self.a, self.b, self.c, "upstream", "clean"):
            self.assertIn(text, shown)

    def test_a_bump_that_does_not_exist_and_a_target_that_does_not_descend_are_one_line_and_exit_1(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        code, out, err = self.run_command("bump", "show", "p1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no bump p1 \(.*\)\n$")
        code, out, err = self.run_command("bump", "new", "llama", "--to", "b99")
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: .*does not descend from the pin.*\n$")

    def test_bump_is_a_call_of_claudes_and_the_executor_of_exec_is_refused_whatever_the_subcommand_is(self):
        """`exec` puts OVERGEAR_EXECUTOR in the environment of the executor, and MODES.md and its brief say that `bump` is not its to run (a new pin changes what every later
        campaign measures): the refusal is the command's first line, so no dossier, no mirror and no job is made, and `show` is no exception."""
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for argv in (("bump", "new", "llama", "--to", "b101"), ("bump", "show", "p1"), ("bump", "run", "p1", "--model", "m"), ("bump", "wait", "p1", "j1"),
                         ("bump", "adopt", "p1"), ("bump", "commit", "p1"), ("bump", "undo", "p1"), ("bump", "repair", "p1"),
                         ("bump-run", "p1", "--model", "m"), ("bump-repair", "p1")):  # the jobs' own commands are no way round: the executor may not start them by their names
                with self.subTest(argv=argv), mock.patch.object(jobs, "submit") as submit:
                    code, out, err = self.run_command(*argv)
                    self.assertEqual((code, out), (1, ""))
                    self.assertRegex(err, r"^overgear: bump is a call of Claude's: the executor of `exec` may not run it\b")
                    submit.assert_not_called()
        self.assertFalse(os.path.exists(bumpfile.bump_dir("p1")))
        self.assertEqual(self.run_command("bump", "new", "llama", "--to", "b101")[0], 0)  # without the variable the same command runs

    def test_a_target_and_an_architecture_are_not_given_together_and_the_family_is_one_of_the_families(self):
        for argv in (("bump", "new", "llama", "--to", "b101", "--for-arch", "x"), ("bump", "new", "nosuch"), ("bump", "new"), ("bump", "show"), ("bump",)):
            with self.subTest(argv):
                code, out, err = self.run_command(*argv)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")


class FamilyChoicesTest(unittest.TestCase):
    """The command line takes the families of `trees.FAMILIES` as they are (the real ones, not the fake family of the other tests)."""

    def test_bump_new_takes_llama_next_with_a_target_or_an_architecture_and_not_both(self):
        parser = cli.build_parser()
        for argv, expected in ((["bump", "new", "llama-next"], (None, None)), (["bump", "new", "llama-next", "--to", "b13500"], ("b13500", None)),
                               (["bump", "new", "llama-next", "--for-arch", "newarch"], (None, "newarch"))):
            with self.subTest(argv=argv):
                args = parser.parse_args(argv)
                self.assertEqual((args.family, args.to, args.for_arch), ("llama-next", *expected))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["bump", "new", "llama-next", "--to", "b13500", "--for-arch", "newarch"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["bump", "new", "llama-nexts"])

    def test_the_frozen_family_has_no_bump(self):
        """The patches of `llama-fm` are overgear's own, written against the model interface of one release, so its pin is never moved: every way to ask for it ends in the same line,
        before the mirror is fetched and before anything is written."""
        words = "the family llama-fm is frozen: its patches are overgear's own"
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache}), \
                mock.patch.object(scout, "mirror", side_effect=AssertionError("the network was asked")):
            for more in ([], ["--to", "b13500"], ["--for-arch", "fm-composed"]):
                with self.subTest(more=more):
                    out, err = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        self.assertEqual(cli.main(["bump", "new", "llama-fm", *more]), 1)
                    self.assertTrue(err.getvalue().startswith("overgear: " + words), err.getvalue())
                    self.assertEqual((err.getvalue().count("\n"), out.getvalue(), os.listdir(cache)), (1, "", []))
        for family in ("llama", "llama-next"):  # the pins that follow upstream still move
            bumpfile._check_arguments(family, None, None)


class RunCommandTest(PortBase):
    def test_bump_run_starts_the_job_bump_run_and_says_where_to_look(self):
        bump_id = self.first_conflict()
        with mock.patch.object(jobs, "submit", return_value="j1") as submit:
            result = self.run_command("bump", "run", bump_id, "--model", self.MODEL, "--driver", "local", "--budget-minutes", "90")
        self.assertEqual(result[0], 0, result)
        dossier, argv = submit.call_args.args
        self.assertEqual((dossier.dir, dossier.state["slug"]), (bumpfile.bump_dir(bump_id), bump_id))
        self.assertEqual(argv, ["bump-run", bump_id, "--model", self.MODEL, "--driver", "local", "--budget-minutes", "90"])
        self.assertEqual(result[1].splitlines(), [f"job j1 started: overgear bump-run {bump_id}", f"log: {os.path.join(bumpfile.bump_dir(bump_id), 'jobs', 'j1.log')}",
                                                  f"next: scripts/overgear bump wait {bump_id} j1"])  # the job is waited for, as for every job: `show` is for after it
        with mock.patch.object(jobs, "submit", return_value="j2") as submit:
            self.assertEqual(self.run_command("bump", "run", bump_id, "--model", self.MODEL, "--model", "other")[0], 1)  # `other` is not registered: no job
            self.assertEqual(self.run_command("bump", "run", bump_id, "--model", self.MODEL)[0], 0)
        self.assertEqual(submit.call_args.args[1], ["bump-run", bump_id, "--model", self.MODEL, "--budget-minutes", "480"])
        self.assertEqual(submit.call_count, 1)

    def test_bump_run_is_refused_before_a_job_is_started_while_another_run_holds_the_bump(self):
        bump_id = self.first_conflict()
        lock = os.path.join(bumpfile.bump_dir(bump_id), "RUN.lock")
        with open(lock, "a", encoding="utf-8") as handle, mock.patch.object(jobs, "submit", return_value="j1") as submit:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            code_, out, err = self.run_command("bump", "run", bump_id, "--model", self.MODEL)
            self.assertEqual((code_, out, submit.call_count), (1, "", 0))
            self.assertRegex(err, rf"^overgear: bump {bump_id} is being run by another process: wait for its job \(`scripts/overgear bump wait {bump_id} <jN>`")
        with mock.patch.object(jobs, "submit", return_value="j1") as submit:  # the lock file is there, and nobody holds it
            self.assertEqual(self.run_command("bump", "run", bump_id, "--model", self.MODEL)[0], 0)
            self.assertEqual(submit.call_count, 1)

    def test_the_dossier_is_what_jobs_submit_wants_of_a_campaign(self):
        """The real `jobs.submit` with the dossier: its job file and log are in `<dossier>/jobs/`; the process it would start is not."""
        bump_id = self.first_conflict()
        with mock.patch.object(jobs.subprocess, "Popen") as popen:
            popen.return_value.pid = os.getpid()
            job_id = jobs.submit(bumpfinal._Dossier(bump_id), ["bump-run", bump_id, "--model", self.MODEL])
        self.assertEqual(job_id, "j1")
        with open(os.path.join(bumpfile.bump_dir(bump_id), "jobs", "j1.json"), encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertEqual((record["argv"], record["log"]), (["bump-run", bump_id, "--model", self.MODEL], os.path.join(bumpfile.bump_dir(bump_id), "jobs", "j1.log")))
        self.assertEqual(popen.call_args.args[0][-8:], [sys.executable, "-u", "-m", "overgear", "bump-run", bump_id, "--model", self.MODEL])  # after the words of the job's scope

    def job_dir(self, bump_id: str) -> str:
        return os.path.join(bumpfile.bump_dir(bump_id), "jobs")

    def kill_job(self, bump_id: str, job_id: str) -> None:
        try:
            with open(os.path.join(self.job_dir(bump_id), job_id + ".json"), encoding="utf-8") as handle:
                os.killpg(json.load(handle)["pgid"], 9)
        except (ProcessLookupError, FileNotFoundError):
            pass

    def test_bump_wait_waits_for_a_job_of_the_bump_and_returns_its_exit_code(self):
        """The real `jobs.submit` with the dossier and a job that ends by itself, then the wait: its log as it arrives, the end, and the job's own exit code (4 is a stopped run)."""
        bump_id = self.first_conflict()
        for number, code_ in enumerate((0, batch.STOPPED_CODE), start=1):
            job_id = jobs.submit(bumpfinal._Dossier(bump_id), ["selftest-sleep", "0.1", "--exit-code", str(code_)])
            self.assertEqual(job_id, f"j{number}")
            found, out, err = self.run_command("bump", "wait", bump_id, job_id, "--max-minutes", "2")
            self.assertEqual((found, err), (code_, ""))
            self.assertIn("selftest-sleep: slept", out)
            self.assertIn(f"job {job_id} {'done' if code_ == 0 else 'failed'}: exit code {code_}", out)

    def test_bump_wait_says_the_command_that_waits_again_and_refuses_what_does_not_exist(self):
        bump_id = self.first_conflict()
        job_id = jobs.submit(bumpfinal._Dossier(bump_id), ["selftest-sleep", "5"])
        self.addCleanup(self.kill_job, bump_id, job_id)
        found, out, err = self.run_command("bump", "wait", bump_id, job_id, "--max-minutes", "0.01")
        self.assertEqual((found, err), (jobs.TIMEOUT_CODE, ""))
        self.assertIn(f"wait again: scripts/overgear bump wait {bump_id} {job_id}", out)
        found, out, err = self.run_command("bump", "wait", "p9", "j1")
        self.assertEqual((found, out), (1, ""))
        self.assertRegex(err, r"^overgear: no bump p9 \(.*\)\n$")
        found, out, err = self.run_command("bump", "wait", bump_id, "j9")
        self.assertEqual((found, out), (1, ""))
        self.assertRegex(err, r"^overgear: no job 'j9' \(.*j9\.json is missing\)\n$")
        for argv in (("bump", "wait", bump_id), ("bump", "wait"), ("bump", "wait", bump_id, "j1", "--max-minutes", "soon")):
            with self.subTest(argv):
                self.assertEqual(self.run_command(*argv)[0], 2)

    def test_bump_run_is_refused_for_what_run_would_refuse(self):
        bump_id = self.first_conflict()
        with mock.patch.object(jobs, "submit") as submit:
            code_, out, err = self.run_command("bump", "run", bump_id, "--model", "nosuch")
            self.assertEqual((code_, out), (1, ""))
            self.assertRegex(err, r"^overgear: .*no registered model 'nosuch'.*\n$")
            code_, out, err = self.run_command("bump", "run", "p9", "--model", self.MODEL)
            self.assertRegex(err, r"^overgear: no bump p9 \(.*\)\n$")
            for argv in (("bump", "run", bump_id), ("bump-run", bump_id)):  # no model is named, and one runs on the engine
                with self.subTest(argv):
                    self.assertEqual(self.run_command(*argv), (1, "", f"overgear: a bump of llama is run for the models that run on it: --model {self.MODEL}\n"))
        submit.assert_not_called()
        for argv in (("bump", "run", "--model", self.MODEL), ("bump", "run", bump_id, "--model", self.MODEL, "--driver", "nosuch"), ("bump-run", "--model", self.MODEL)):
            with self.subTest(argv):
                self.assertEqual(self.run_command(*argv)[0], 2)

    def test_the_job_bump_run_replays_to_the_end_and_exits_by_the_state(self):
        bump_id = self.first_conflict()
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        code_, out, err = self.run_command("bump-run", bump_id, "--model", self.MODEL, "--driver", "local")
        self.assertEqual((code_, err), (0, ""), out)
        self.assertIn(f"bump {bump_id}: llama", out)
        self.assertIn(f"  {self.b}: ported (job c1)", out)
        self.assertTrue(out.endswith(f"next: scripts/overgear bump show {bump_id}\n"), out)

    def test_the_job_bump_run_exits_with_the_batchs_code_when_the_batch_stopped(self):
        bump_id = self.first_conflict()
        self.stop_first = True
        code_, out, err = self.run_command("bump-run", bump_id, "--model", self.MODEL)
        self.assertEqual((code_, err), (batch.STOPPED_CODE, ""))
        self.assertIn(f"why: batch b1 is stopped: the time budget is used: `scripts/overgear bump run {bump_id}` goes on", out)
        self.assertIn(f"  {self.b}: conflict (job c1)", out)

    def test_the_job_bump_run_exits_with_the_batchs_code_when_the_final_batch_stopped(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new(to="b101")
        self.final_done = False
        code_, out, err = self.run_command("bump-run", bump_id, "--model", self.MODEL)
        self.assertEqual((code_, err), (batch.STOPPED_CODE, ""))
        self.assertIn(f"next: scripts/overgear bump show {bump_id}", out)

    def test_the_job_bump_run_exits_1_for_a_failed_bump(self):
        bump_id = self.first_conflict()
        self.outcomes = [self.ends("refused", "the base variant is not there to try the checks on: the build failed")]
        code_, out, err = self.run_command("bump-run", bump_id, "--model", self.MODEL)
        self.assertEqual(code_, 1)
        self.assertRegex(err, rf"^overgear: bump {bump_id} failed: the port job c1 of {self.b} is refused: the base variant is not there")
        self.assertIn("failed", out)


class RepairCommandTest(RepairBase):
    def test_bump_repair_starts_the_job_bump_repair_and_says_where_to_look(self):
        bump_id = self.failed_bump()
        with mock.patch.object(jobs, "submit", return_value="j1") as submit:
            code_, out, err = self.run_command("bump", "repair", bump_id, "--flavour", "hip", "--driver", "local", "--budget-minutes", "90")
        self.assertEqual((code_, err), (0, ""))
        dossier, argv = submit.call_args.args
        self.assertEqual((dossier.dir, argv), (bumpfile.bump_dir(bump_id), ["bump-repair", bump_id, "--flavour", "hip", "--driver", "local", "--budget-minutes", "90"]))
        self.assertEqual(out.splitlines(), [f"job j1 started: overgear bump-repair {bump_id} --flavour hip --driver local --budget-minutes 90",
                                           f"log: {os.path.join(bumpfile.bump_dir(bump_id), 'jobs', 'j1.log')}", f"next: scripts/overgear bump wait {bump_id} j1"])
        with mock.patch.object(jobs, "submit", return_value="j2") as submit:
            self.assertEqual(self.run_command("bump", "repair", bump_id, "--flavour", "hip")[0], 0)
        self.assertEqual(submit.call_args.args[1], ["bump-repair", bump_id, "--flavour", "hip", "--budget-minutes", "480"])

    def test_bump_repair_is_refused_before_a_job_is_started(self):
        bump_id = self.failed_bump()
        with mock.patch.object(jobs, "submit") as submit:
            for argv, why in ((("bump", "repair", bump_id, "--flavour", "vulkan"), "the final job c1 \\(vulkan\\) is passed, not failed"),
                              (("bump", "repair", bump_id), "llama.cpp has 2 builds"), (("bump", "repair", "p9", "--flavour", "hip"), "no bump p9")):
                with self.subTest(argv):
                    code_, out, err = self.run_command(*argv)
                    self.assertEqual((code_, out), (1, ""))
                    self.assertRegex(err, rf"^overgear: .*{why}")
            with open(os.path.join(bumpfile.bump_dir(bump_id), "RUN.lock"), "a", encoding="utf-8") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(self.run_command("bump", "repair", bump_id, "--flavour", "hip")[0], 1)
        submit.assert_not_called()
        for argv in (("bump", "repair"), ("bump", "repair", bump_id, "--flavour", "cuda"), ("bump", "repair", bump_id, "--driver", "nosuch"), ("bump-repair",)):
            with self.subTest(argv):
                self.assertEqual(self.run_command(*argv)[0], 2)

    def test_the_job_bump_repair_repairs_and_exits_by_the_state(self):
        bump_id = self.failed_bump()
        self.outcomes = [self.repaired()]
        code_, out, err = self.run_command("bump-repair", bump_id, "--flavour", "hip", "--driver", "local")
        self.assertEqual((code_, err), (0, ""), out)
        self.assertIn(f"  0004-repair-hip.patch: repair (job c3): repairs the series at b101 for hip: checks failed: backend-ops", out)
        self.assertTrue(out.endswith(f"next: scripts/overgear bump run {bump_id} --model v\n"), out)
        other = self.failed_bump("b102")
        self.outcomes = [self.ends("failed", "no driver has attempts left; the last attempt: the build failed")]
        code_, out, err = self.run_command("bump-repair", other, "--flavour", "hip")
        self.assertEqual(code_, 1)
        self.assertRegex(err, rf"^overgear: the repair of bump {other} failed: the repair job c\d+ of hip is failed: no driver has attempts left")
        third = self.failed_bump("b103")
        self.stop_first = True
        code_, out, err = self.run_command("bump-repair", third, "--flavour", "hip")
        self.assertEqual((code_, err), (batch.STOPPED_CODE, ""))
        self.assertIn("why: batch b", out)


class AdoptCommandTest(AdoptBase):
    def test_the_arguments_of_adopt_and_commit_are_parsed(self):
        parser = cli.build_parser()
        args = parser.parse_args(["bump", "adopt", "p1", "--probe", "bump-p1-m", "probes/a", "probes/b", "--probe", "bump-p1-n", "x/a", "x/b", "--numerics-skipped-ok", "ok"])
        self.assertEqual((args.id, args.probes, args.numerics_skipped_ok), ("p1", [["bump-p1-m", "probes/a", "probes/b"], ["bump-p1-n", "x/a", "x/b"]], "ok"))
        args = parser.parse_args(["bump", "adopt", "p1"])
        self.assertEqual((args.probes, args.numerics_skipped_ok), (None, None))
        self.assertEqual(parser.parse_args(["bump", "commit", "p2"]).id, "p2")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["bump", "adopt", "p1", "--probe", "only-one"])

    def test_adopt_and_commit_through_the_command_print_the_state_and_the_next_step(self):
        bump_id = self.mixed_bump()
        out = io.StringIO()
        args = cli.build_parser().parse_args(["bump", "adopt", bump_id])
        with mock.patch.object(trees, "REPO_ROOT", self.repo), contextlib.redirect_stdout(out):
            self.assertEqual(args.run(args), 0)
        self.assertIn(f"bump {bump_id}: llama {self.pin[:12]} -> b101", out.getvalue())
        self.assertIn(f"adopt: steps done {', '.join(bumpfile.ADOPT_STEPS)}", out.getvalue())
        self.assertIn(f"next: rewrite the lines that BUMP.md lists, then scripts/overgear bump commit {bump_id}", out.getvalue())
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")
        out = io.StringIO()
        args = cli.build_parser().parse_args(["bump", "commit", bump_id])
        with mock.patch.object(trees, "REPO_ROOT", self.repo), contextlib.redirect_stdout(out):
            self.assertEqual(args.run(args), 0)
        self.assertRegex(out.getvalue(), rf"^bump {bump_id}: committed [0-9a-f]{{40}} \(local, not pushed\)\n$")

    def test_a_refusal_is_one_line_on_stderr_and_exit_1(self):
        bump_id = self.mixed_bump()
        err = io.StringIO()
        args = cli.build_parser().parse_args(["bump", "commit", bump_id])
        with mock.patch.object(trees, "REPO_ROOT", self.repo), contextlib.redirect_stderr(err):
            self.assertEqual(args.run(args), 1)
        self.assertRegex(err.getvalue(), rf"^overgear: bump {bump_id} is replayed: only an adopted bump is committed")


class CarryTest(CarryBase):
    """`bump new --carry`: the change of a code job that measured faster becomes one patch more of the engine."""

    # ---- all the way

    def test_a_carried_change_becomes_the_next_patch(self):
        bump_id = self.carry(self.job())
        data = bumpfile.load(bump_id)
        self.assertEqual((data["pin_from"], data["pin_to"], data["ref"], data["state"], [entry["status"] for entry in data["patches"]]), (self.pin, self.pin, self.pin[:12], "replayed", ["clean"] * 4))
        self.assertEqual(data["date"], git(self.checkout, "log", "-1", "--format=%cI").strip())
        self.assertEqual(data["carry"], {"job": "c1", "patch": self.CARRIED, "flavour": "vulkan",
                                         "proof": {"batch": "b1", "campaign": "loop-1", "sid": "r1", "model": "v", "says": "u2: faster; u5: no difference measured", "numerics": "passed"}})
        self.assertEqual(self.run_carry(bump_id), "replayed")
        self.adopt(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["adopt"]["mentions"], bumpfile.load(bump_id)["adopt"]["reread"]), ([], []))
        sha = bumpadopt.commit(bump_id, repo=self.repo)
        date = bumpfile.load(bump_id)["adopt"]["date"]
        after = self.files()
        patch = "scripts/fake-patches/" + self.CARRIED
        self.assertEqual({name for name in after if after[name] != self.before.get(name)}, {patch, "docs/multi-engine.md", self.RECORD})  # the three old files and the build script are byte for byte those of before
        self.assertEqual(sorted(self.repo_git("show", "--name-only", "--format=", sha).split()), sorted([patch, "docs/multi-engine.md", self.RECORD]))
        text = after[patch].decode()
        self.assertIn("\nFrom: overgear <overgear@localhost>\n", text)
        self.assertIn(f"\nSubject: [PATCH] {self.SUBJECT}\n", text)
        for words in ("code job c1", "Series r1 of the campaign loop-1 on v: u2: faster; u5: no difference measured.", "Numerics: passed.", "+line 15 by the job"):
            self.assertIn(words, text)
        rows = [line for line in after["docs/multi-engine.md"].decode().splitlines() if line.startswith("| 0")]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[3], f"| 0004 | {self.SUBJECT}; carried on {date} (overgear bump {bump_id}, job c1): build, differs, backend-ops, adapter passed, numerics passed |")
        record = self.section(f"## llama has {self.CARRIED[:-6]} by overgear ({date})")
        for words in ("the code job `c1`", f"`{self.pin}` as before", "u2: faster; u5: no difference measured; numerics passed", "against the same engine with the patch", "Numerics of the model: passed."):
            self.assertIn(words, record)
        self.assertEqual((self.status(), self.subjects()[0], len(self.subjects())), ([], f"perf(llama): {self.SUBJECT} (overgear bump {bump_id})", 2))
        self.assertEqual((len(self.builds), self.in_use()), (1, ("vulkan.b", self.pin)))

    def test_the_final_is_the_engine_of_today_against_it_with_the_patch(self):
        bump_id = self.carry(self.job())
        self.run_carry(bump_id)
        final = bumpfile.load(bump_id)["final"]
        for flavour, code_id in final["jobs"].items():
            job = code.load(code_id)
            self.assertEqual(([each["name"] for each in job["tree"]["patches"]], job["tree"]["pin"], job["tree"]["source"], job["carries"], job["driverless"]), ([self.a, self.b, self.c], self.pin, self.checkout, "c1", True))
            self.assertEqual(code._changed_lines(code.change_of(job)), code._changed_lines(code.change_of(code.load("c1"))))
        entry = batch.Batch.open(final["batch"]).read()["speed"][0]
        self.assertEqual((entry["old_variant"], entry["spec"]["model_id"], entry["sid"]), (None, "v", "bump"))

    def test_the_subject_and_the_name_of_the_file(self):
        long = "Do " + "a very long thing " * 9 + "at last"
        for goal, subject in ((self.GOAL, self.SUBJECT), ("Port upstream commit 1234567 (vulkan: fuse (A, B) and C (#12)) onto the pinned tree, which already has firemine's patches", "vulkan: fuse (A, B) and C (#12)"),
                              ("Fold X into Y.\n\nWhat the profile found: much", "Fold X into Y"), ("[HIP] Fold\nX", "Fold"), (long, long[:101].rpartition(" ")[0]), (": nothing", "the change of job c7"),
                              ("Use Q4.5 words", "Use Q4.5 words")):
            with self.subTest(goal=goal):
                self.assertEqual(bump._carry_subject(goal, "c7"), subject)
        self.assertLessEqual(len(bump._carry_subject(long, "c7")), 100)
        self.assertEqual(bump._git_patch_name(self.scratch, "vulkan: fuse (A, B)", 47), "0047-vulkan-fuse-A-B.patch")
        self.assertLessEqual(len(bump._git_patch_name(self.scratch, long, 47)), 64)

    # ---- the way in

    def test_a_job_that_was_not_faster_is_refused_and_nothing_is_made(self):
        same, faster = {"u2": "no difference measured", "u5": "no difference measured"}, {"u2": "faster", "u5": "no difference measured"}
        for label, words, fields in (("not passed", "job c1 is failed: only a change that passed its checks is carried", {"state": "failed"}),
                                     ("never measured", "it was never measured", {"words": {}}),
                                     ("no difference", "the series says faster on no workload", {"words": same}),
                                     ("slower on one", "the series says slower on u5", {"words": {"u2": "faster", "u5": "slower"}}),
                                     ("numerics failed", "its numerics is failed .FAIL: mean KL20", {"words": faster, "numerics": ("failed", "FAIL: mean KL20 1.43")}),
                                     ("not settled", "its numerics is failed .not settled: the long texts", {"words": faster, "numerics": ("failed", "not settled: the long texts")}),
                                     ("nobody can make it", "its numerics is skipped .the plan was refused", {"words": faster, "numerics": ("skipped", "the plan was refused: strata has no reference")}),
                                     ("not made yet", "its numerics was not made", {"words": faster, "numerics": None})):
            with self.subTest(label):
                shutil.rmtree(self.lab, ignore_errors=True)
                git(self.checkout, "worktree", "prune")
                shutil.rmtree(paths.campaign_root(), ignore_errors=True)
                self.refused(words, self.carry, self.job(**fields))
                self.assertFalse(os.path.exists(bumpfile.bumps_root()))
        with mock.patch.dict(trees.FAMILIES, {"strata-q4": trees.Family("strata-q4", self.checkout, self.script, self.patch_dir)}):
            self.refused("job c1 changes llama, not strata-q4", bump.new, "strata-q4", note=self.notes.append, carry="c1")
        with mock.patch.dict(trees.FAMILIES, {"llama-fm": trees.Family("llama-fm", self.checkout, self.script, self.patch_dir)}):
            self.refused("the family llama-fm takes no carried change", bump.new, "llama-fm", note=self.notes.append, carry="c1")
        self.refused("no code job c9", self.carry, "c9")
        self.refused("give the job alone", bump.new, "llama", to="b101", note=self.notes.append, carry="c1")
        self.assertFalse(os.path.exists(bumpfile.bumps_root()))

    def test_a_job_that_owes_a_check_is_not_carried(self):
        """Its series says faster and its numerics passed: only the record of a batch that was edited, or cut in a way that nobody thought of, says so of a job whose operator test was not run."""
        code_id = self.job()
        job = code.load(code_id)
        job["owed"] = ["backend-ops"]
        code.save(job)
        self.refused(r"job c1 is passed \(check backend-ops not run\): only a change that passed its checks is carried", self.carry, code_id)
        self.assertFalse(os.path.exists(bumpfile.bumps_root()))
        job["owed"] = []
        code.save(job)
        self.assertEqual(self.carry(code_id), "p1")

    def test_a_numerics_that_measures_nothing_by_its_makers_word_is_a_proof(self):
        """And one measurement that keeps the change is enough: the final asks each model again."""
        code_id = self.job(words={"u2": "slower"}, model="h")
        self.measured(code_id, {"u2": "faster"}, ("skipped", "the change touches the drafter alone"), "v", no_numerics="the change touches the drafter alone")
        proof = bumpfile.load(self.carry(code_id))["carry"]["proof"]
        self.assertEqual((proof["model"], proof["batch"], proof["numerics"]), ("v", "b2", "skipped (the change touches the drafter alone)"))

    def test_a_carry_moves_no_pin_and_asks_no_network(self):
        """Every path to the mirror raises in this class; the undo and a tree that is made again stay off it too."""
        with mock.patch.object(scout, "_git", side_effect=AssertionError("the mirror's git")), mock.patch.object(scout, "_run", side_effect=AssertionError("the mirror's git")):
            bump_id = self.carry(self.job())
            write(os.path.join(bumpfile.bump_dir(bump_id), "replay"), "stray", "x")
            bumpreplay._replay_tree(bumpfile.load(bump_id), self.notes.append)
            self.run_carry(bump_id)
            self.adopt(bump_id)
            bumpadopt.commit(bump_id, repo=self.repo)
            self.assertEqual(trees.pin("llama"), self.pin)
            self.undo(bump_id)
        self.assertEqual(read(self.repo, "scripts/build-fake.sh"), self.script_text)

    def test_a_checkout_that_is_not_at_the_pin_is_refused_with_the_script_to_run(self):
        code_id = self.job()
        git(self.checkout, "commit", "-q", "--allow-empty", "-m", "elsewhere")
        self.refused(f"is not at the pin {self.pin[:12]} of llama .*: run .*build-fake.sh", self.carry, code_id)
        self.assertFalse(os.path.exists(bumpfile.bumps_root()))

    # ---- the replay

    def test_a_change_that_the_engine_has_already_ends_the_bump(self):
        first = self.carried(self.job())
        bump_id = self.carry("c1")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["why"], data["patches"][-1]["status"]), ("failed", "the engine has this change already", "upstream"))
        self.assertEqual(self.written(bump_id), [self.a, self.b, self.c, self.CARRIED])  # those of today, whole
        self.refused("is failed", self.run_carry, bump_id)
        self.assertEqual(bumpfile.load(first)["state"], "adopted")

    def test_a_change_that_does_not_apply_is_ported_as_any_patch(self):
        """The job changed the engine without the second patch, which has line 10 now: line 9's hunk does not find its context."""
        bump_id = self.carry(self.job(line=9, patches=[self.a]))
        self.assertEqual((bumpfile.load(bump_id)["state"], bumpfile.load(bump_id)["patches"][-1]["status"]), ("conflict", "conflict"))
        ported = with_line(with_line(LINES, 10, "line 10 by firemine"), 9, "line 9 by the job")
        self.outcomes = [self.passes(VULKAN, ported)]
        self.assertEqual(self.run_carry(bump_id), "replayed", bumpfile.load(bump_id)["why"])
        data = bumpfile.load(bump_id)
        port = data["patches"][-1]["job"]
        self.assertEqual((data["patches"][-1]["status"], code.load(port)["carries"], code.load(port)["flavour"], code.load(port)["tree"]["source"]), ("ported", "c1", "vulkan", self.checkout))
        self.assertEqual({code.load(code_id)["carries"] for code_id in data["final"]["jobs"].values()}, {port})
        self.adopt(bump_id)
        self.assertEqual(len([line for line in read(self.repo, "docs/multi-engine.md").splitlines() if line.startswith("| 0")]), 4)
        self.assertNotIn("Ported at the move", read(self.repo, "docs/multi-engine.md"))
        self.assertIn(f"The change did not apply as the job made it. It was ported by job {port}", read(self.repo, self.RECORD))

    def test_a_port_that_leaves_the_change_out_ends_the_bump(self):
        """For a move, a note of the driver can drop a patch; a carried change is all there is, so without it there is nothing to carry."""
        bump_id = self.carry(self.job(line=9, patches=[self.a]))
        self.outcomes = [self.changes_nothing("the engine has it", undo=True)]
        self.assertEqual(self.run_carry(bump_id), "failed")
        self.assertRegex(bumpfile.load(bump_id)["why"], "the port job c2 of .* is failed")

    def test_a_job_of_an_older_pin_is_measured_on_the_engine_of_today(self):
        code_id = self.job()
        job = code.load(code_id)
        job["tree"]["pin"] = "b" * 40  # the job was made before the pin moved here
        code.save(job)
        bump_id = self.carried(code_id)
        final = code.load(self.final_job(bump_id))
        self.assertEqual((final["tree"]["pin"], final["carries"]), (self.pin, code_id))

    # ---- what the final says

    def test_the_final_of_a_carry_must_say_faster(self):
        self.words = {"u2": "no difference measured", "u5": "no difference measured"}
        bump_id = self.carry(self.job())
        code_, out, err = self.run_command("bump-run", bump_id, "--driver", "local")
        self.assertEqual((code_, err), (bumpfinal.NOT_KEPT_CODE, ""))
        why = "no model is faster with it: v: the series says faster on no workload (u2: no difference measured, u5: no difference measured)"
        self.assertEqual((bumpfile.load(bump_id)["state"], bumpfile.load(bump_id)["why"]), ("failed", why))
        self.assertIn(f"bump {bump_id}: the change is not carried: {why}", out)
        self.refused(re.escape(why), self.adopt, bump_id)
        for words in ({"numerics_skipped_ok": "yes"}, {"drops_ok": "yes"}, {"loss_ok": "yes"}, {"probes": [("a", "b/c", "b/d")]}):
            self.refused("a carried change is adopted for what was measured and nothing else", self.adopt, bump_id, **words)
        self.assertEqual((self.status(), self.builds), ([], []))

    def test_a_carry_that_slows_another_model_is_given_up(self):
        self.add_model("w", "llama-vulkan")
        bump_id = self.carry(self.job())
        settle = self.settle

        def two(batch_id, codes):
            settle(batch_id, codes)
            for entry in batch.Batch.open(batch_id).read()["speed"]:
                if entry["spec"]["model_id"] == "w":
                    path = os.path.join(paths.campaign_root(), entry["campaign"], "series", entry["sid"])
                    result = json.loads(read(path, "RESULT.json"))
                    result["compare"][0]["u5"]["word"] = "slower"
                    write(path, "RESULT.json", json.dumps(result))
        with mock.patch.object(self, "settle", two):
            self.assertEqual(self.run_carry(bump_id, ["v", "w"]), "failed")
        self.assertEqual(bumpfile.load(bump_id)["why"], "model w: the series says slower on u5")

    def test_a_loss_that_the_verdict_cannot_see_and_a_numerics_that_was_skipped_give_it_up_with_no_words_to_ask_for(self):
        self.figures = {"u5": {"old": (100.0, 101.0), "new": (98.0, 98.5), "rel": -0.02}}
        self.numerics = {"v": ("skipped", bumpjudge.HEADERS_CHANGED)}
        bump_id = self.carry(self.job())
        self.assertEqual(self.run_carry(bump_id), "failed")
        why = bumpfile.load(bump_id)["why"]
        self.assertIn("no change is carried at a loss", why)
        self.assertIn("a change is carried only with one that passed", why)
        for option in ("--loss-ok", "--numerics-skipped-ok", "--probe"):
            self.assertNotIn(option, why)

    def test_a_carry_is_not_repaired(self):
        self.failing = {"hip"}
        bump_id = self.carry(self.job())
        self.assertEqual(self.run_carry(bump_id), "failed")
        self.assertIn("(hip) is failed, not passed", bumpfile.load(bump_id)["why"])
        error = self.refused("^a carried change that does not build is given up: nothing depends on it$", bumpfinal.repair, bump_id, "hip", "local")
        self.assertIsInstance(error, bumpfile.BumpError)

    def test_the_other_build_of_llama_is_built_and_not_asked_for_an_effect(self):
        table = {**self.table, "checks": [*self.table["checks"], {"name": "reaches-build", "argv": ["true"], "took_effect": True}]}
        write(self.tables, "llama.json", json.dumps(table))
        bump_id = self.carry(self.job())
        self.run_carry(bump_id)
        checks_ = {flavour: [check["name"] for check in code.load(code_id)["checks"]] for flavour, code_id in bumpfile.load(bump_id)["final"]["jobs"].items()}
        self.assertEqual(checks_, {"vulkan": ["differs", "backend-ops", "reaches-build", "adapter"], "hip": ["differs", "backend-ops", "adapter"]})

    # ---- the models

    def test_a_carry_is_run_for_the_model_it_was_measured_on_the_brain_and_the_chats(self):
        self.add_model("brain", "llama-hip")
        self.add_model("chat", "llama-vulkan")
        self.config["claude_code"], self.loaded = {"model": "brain"}, "chat"
        bump_id = self.carry(self.job())
        data = bumpfile.load(bump_id)
        self.assertEqual(bumpfinal._carry_models(data, self.config), ["v", "brain", "chat"])
        self.loaded = "v"  # each once
        self.assertEqual(bumpfinal._carry_models(data, self.config), ["v", "brain"])
        self.loaded = "elsewhere"
        self.add_model("elsewhere", "strata-q4")  # it runs on another engine
        self.assertEqual(bumpfinal._carry_models(data, self.config), ["v", "brain"])
        os.unlink(os.path.join(self.scratch, "v.gguf"))  # the model of the proof was deleted
        self.assertEqual(bumpfinal._carry_models(data, self.config), ["brain"])
        os.unlink(os.path.join(self.scratch, "brain.gguf"))
        self.refused("^a patch is judged by a model: name one with --model$", self.run_carry, bump_id)

    def test_a_run_that_goes_on_takes_the_models_of_the_batch_that_is_there(self):
        self.add_model("chat", "llama-vulkan")
        bump_id = self.carry(self.job())
        self.stop_first = True
        self.assertEqual(self.run_carry(bump_id), "stopped")
        self.loaded = "chat"
        self.assertEqual(self.run_carry(bump_id), "replayed", bumpfile.load(bump_id)["why"])
        self.assertEqual(list(bumpfile.load(bump_id)["final"]["series"]), ["v"])

    def test_the_job_of_a_run_is_given_the_models(self):
        bump_id = self.carry(self.job())
        with mock.patch.object(jobs, "submit", return_value="j1") as submit:
            self.assertEqual(self.run_command("bump", "run", bump_id)[0], 0)
        self.assertEqual(submit.call_args.args[1][:4], ["bump-run", bump_id, "--model", "v"])

    # ---- the way back

    def test_a_carry_is_taken_back_by_bump_undo(self):
        first = self.carried(self.job())
        middle = self.files()
        second = self.carried(self.job(line=25, goal="Second change", patches=[self.a, self.b, self.c, self.CARRIED]))
        self.assertIn("0005-Second-change.patch", os.listdir(self.patch_dir))
        both = self.files()
        error = self.refused(f"take that one back first: scripts/overgear bump undo {second}$", self.undo, first)
        self.assertEqual(error.italian, "Dopo questa modifica ne ho aggiunta un'altra allo stesso motore: torna indietro prima da quella.")
        self.assertEqual((self.files(), bumpfile.load(first)["state"]), (both, "adopted"))
        for bump_id, then, name in ((second, middle, "0005-Second-change"), (first, self.before, self.CARRIED[:-6])):
            undone = self.undo(bump_id, "it was not worth it")
            self.assertEqual(undone["state"], "undone")
            now = self.files()
            self.assertEqual({path for path in {*now, *then} if now.get(path) != then.get(path)}, {self.RECORD})
            record = self.section(f"## llama without {name} again by overgear ({undone['undo']['date']})")
            for words in ("it was not worth it", f"| Patch | `{name}` taken out; the pin stays `{self.pin}` |", f"stays true of the engine with {name}."):
                self.assertIn(words, record)
            self.assertEqual((self.subjects()[0], self.status()), (f"build(llama): without {name} again (overgear bump {bump_id} undone)", []))
        self.assertEqual(self.in_use()[1], self.pin)

    def test_a_carry_that_was_not_committed_is_taken_back_without_a_commit(self):
        bump_id = self.carried(commit=False)
        self.undo(bump_id)
        self.assertEqual((self.files(), len(self.subjects()), bumpfile.load(bump_id)["state"]), (self.before, 1, "undone"))
        self.assertIn("+line 15 by the job", read(bumpfile.bump_dir(bump_id), bumpfile.UNDONE_PATCH))
        self.assertEqual(self.in_use(), ("vulkan.a", self.pin))

    def test_a_carry_that_was_committed_by_hand_is_not_taken_back(self):
        bump_id = self.carried(commit=False)
        self.commit_repo("by hand")
        self.refused("was committed by hand", self.undo, bump_id)

    def test_an_adoption_that_was_killed_goes_on(self):
        bump_id = self.carry(self.job())
        self.run_carry(bump_id)
        for step in ("patches", "readme", "build", "record"):
            with self.subTest(step), mock.patch.object(bumpadopt._Adopting, "step_" + step, side_effect=Killed), self.assertRaises(Killed):
                self.adopt(bump_id)
        self.adopt(bump_id)
        self.refused("is adopted already", self.adopt, bump_id)
        bumpadopt.commit(bump_id, repo=self.repo)
        self.assertEqual((self.status(), len(self.subjects())), ([], 2))

    # ---- the record

    def test_a_record_of_a_carry_that_is_not_one_is_refused(self):
        bump_id = self.carry(self.job())
        data = bumpfile.load(bump_id)
        for wrong in ("c1", {"job": "c1"}, {**data["carry"], "patch": "0009-other.patch"}):
            write(bumpfile.bump_dir(bump_id), "BUMP.json", json.dumps({**data, "carry": wrong}))
            self.refused("has a carry that is not null or an object with job, patch, flavour, proof", bumpfile.load, bump_id)

    def test_what_show_and_the_report_say(self):
        bump_id = self.carried()
        out = self.run_command("bump", "show", bump_id)[1]
        self.assertIn(f"bump {bump_id}: llama {self.pin[:12]} with {self.CARRIED} (the change of job c1): adopted", out)
        report = read(bumpfile.bump_dir(bump_id), "BUMP.md")
        self.assertTrue(report.startswith(f"# Bump {bump_id}: llama with {self.CARRIED[:-6]}\n"))
        self.assertNotIn("new commit", report)
        self.assertNotIn("Lines that still name", report)

    def test_the_target_of_a_bump_is_one_of_three(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["bump", "new", "llama", "--carry", "c3"]).carry, "c3")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["bump", "new", "llama", "--carry", "c3", "--to", "b9"])


class CarryStrataTest(CarryBase):
    """strata-nemochonk: the code of a stranger, patches whose files are prose and a diff, and a table that names them whole."""

    FAMILY, MEASURED, TARGET = "strata-nemochonk", "n", None
    TABLE_TEXT = ("# Patches\n\n| Pin | Reviewed | Scope |\n|---|---|---|\n%s\n| Patch | What | Checked |\n|---|---|---|\n| `0001-other-first.patch` | one | yes |\n| `0002-vulkan-second.patch` | two | yes |\n"
                  "| `0003-third-third.patch` | three | yes |\n\nThe end.\n")

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(trees.FAMILIES, {self.FAMILY: trees.Family(self.FAMILY, self.checkout, self.script, self.patch_dir)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.table = {**TABLE, "workloads": ["u2"]}
        write(self.tables, self.FAMILY + ".json", json.dumps(self.table))
        self.add_model("n", self.FAMILY, 8192)
        for name in (self.a, self.b, self.c):
            text = read(self.patch_dir, name)
            write(self.patch_dir, name, "firemine patch for strata-nemochonk: prose\n\n" + text[text.index("diff --git"):])
        self.review(self.pin)

    def build_in(self, letter, **stamp):
        """The engine of this family has another place and another program: `check_built` is not asked here."""

    lead_to = build_in

    def review(self, *shas):
        write(self.patch_dir, "README.md", self.TABLE_TEXT % "".join(f"| {sha} | 2026-12-18 | all |\n" for sha in shas))
        self.commit_repo("the review")
        self.before = self.files()

    def test_a_carry_of_strata_nemochonk_needs_the_row_of_its_pin(self):
        code_id = self.job()
        self.review()
        self.refused(f"strata-nemochonk's code is a stranger's.*{self.pin[:12]} has none", self.carry, code_id)
        self.assertFalse(os.path.exists(bumpfile.bumps_root()))
        self.review(self.pin)
        with mock.patch.object(bumpadopt, "check_built"), mock.patch.object(bumpadopt, "_run_build"):
            bump_id = self.carried(code_id)
        date = bumpfile.load(bump_id)["adopt"]["date"]
        rows = [line for line in read(self.patch_dir, "README.md").splitlines() if line.startswith("| `0")]
        self.assertEqual(rows[3], f"| `{self.CARRIED}` | {self.SUBJECT} | carried on {date} (overgear bump {bump_id}, job c1): build, differs, adapter passed, numerics passed |")
        changed = {name for name, content in self.files().items() if content != self.before.get(name)}
        self.assertEqual(changed, {"scripts/fake-patches/" + self.CARRIED, "scripts/fake-patches/README.md", self.RECORD})
        self.refused("it moves by hand after that review, not by a bump", bump.new, self.FAMILY, to="b101", note=self.notes.append)


class NoModelBumpTest(NextBase):
    """A family of llama.cpp with no patch on which no registered model runs (the second llama.cpp, once the model that it was added for has moved to another engine): nothing that the user uses
    can get slower or worse with it, so its pin moves with the checks that need no model."""

    WORDS = "not measured: no model runs on this engine"

    def test_a_family_with_no_patch_and_no_model_goes_through_new_run_adopt_and_commit(self):
        bump_id = self.measured_bump()
        data = bumpfile.load(bump_id)
        found = batch.Batch.open(data["final"]["batch"]).read()
        self.assertEqual((found["codes"], found["speed"]), (list(data["final"]["jobs"].values()), []))
        self.assertEqual(list(data["final"]["jobs"]), ["vulkan", "hip"])
        for build, code_id in data["final"]["jobs"].items():  # every check that needs no model
            self.assertEqual([check["name"] for check in code.load(code_id)["checks"]], [check["name"] for check in bumpfinal.final_checks("llama-next", build, carries=False)])
        self.assertEqual((data["final"]["series"], data["final"]["cells"], data["final"]["numerics"], data["why"]), ({}, {}, {}, None))
        self.assertIn(f"bump {bump_id}: the final batch {found['id']} checks the new commit and measures nothing: no model runs on llama-next", self.notes)
        self.assertEqual(bumpjudge.adoptable(data), [])
        self.assertEqual(bumpfinal.run(bump_id, [], note=self.notes.append), "replayed")  # and once more: the same batch, the same record
        self.adopt(bump_id)
        self.assertEqual((trees.pin("llama-next"), len(self.builds)), (data["pin_to"], 1))
        sha = bumpadopt.commit(bump_id, repo=self.repo)
        self.assertEqual(self.repo_git("log", "-1", "--format=%H %s").strip(), f"{sha} build(llama-next): move the pin to b101 (overgear bump {bump_id})")
        self.assertEqual(self.status(), [])

    def test_and_goes_back_with_its_one_commit(self):
        bump_id = self.measured_bump()
        self.adopt(bump_id)
        bumpadopt.commit(bump_id, repo=self.repo)
        data = self.undo(bump_id)
        self.assertEqual((trees.pin("llama-next"), data["state"], self.status()), (data["pin_from"], "undone", []))
        self.assertEqual(read(self.repo, "scripts/build-fake.sh"), self.script_text)
        self.assertEqual(sorted(self.repo_git("show", "--name-only", "--format=").split()), ["docs/amd-rdna3.md", "scripts/build-fake.sh"])

    def test_the_same_family_with_a_registered_model_is_not_run_without_it(self):
        bump_id = self.new_bump()
        self.add_model("nv", "llama-next-vulkan")
        self.add_model("nh", "llama-next-hip")
        for call in (bumpfinal.run, bumpfinal.final):
            with self.subTest(call.__name__), self.assertRaises(bumpfile.BumpError) as caught:
                call(bump_id, [], note=self.notes.append)
            self.assertEqual(str(caught.exception), "a bump of llama-next is run for the models that run on it: --model nv --model nh")
        self.assertEqual((os.path.exists(code.code_root()), os.path.exists(batch.batch_root())), (False, False))
        self.assertEqual(bumpfinal.run(bump_id, ["nv"], note=self.notes.append), "replayed")
        self.assertEqual(list(bumpfile.load(bump_id)["final"]["series"]), ["nv"])

    def test_a_family_with_patches_always_measures_a_model(self):
        self.make_patch(self.a, {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine")}, "other: the first")
        shutil.move(os.path.join(self.patch_dir, self.a), os.path.join(self.next_patches, self.a))
        self.commit_repo("a patch")
        bump_id = self.new_bump()
        words = "a bump of llama-next carries firemine's patches, and a patch is judged by a model: name one with --model"
        for status in ("clean", "upstream"):  # also when upstream has every one of them: what it made of them is still to be measured
            data = bumpfile.load(bump_id)
            data["patches"][0]["status"] = status
            bumpfile.save(data)
            with self.subTest(status), self.assertRaises(bumpfile.BumpError) as caught:
                bumpfinal.run(bump_id, [], note=self.notes.append)
            self.assertEqual(str(caught.exception), words)
        trees.FAMILIES["strata-q4"] = trees.Family("strata-q4", self.checkout, self.script, self.patch_dir)
        self.addCleanup(trees.FAMILIES.pop, "strata-q4")
        with self.assertRaisesRegex(bumpfile.BumpError, "^a bump of strata-q4 is checked with the run configuration of a model: name one with --model$"):  # `adaptercheck.check_strata` shows nothing without one
            bumpfinal._check_models([], {"family": "strata-q4", "pin_from": self.pin, "patches": [], "final": None}, firemine_config.load())

    def test_a_model_that_came_onto_the_family_after_the_final_stops_the_adoption(self):
        bump_id = self.measured_bump()
        self.add_model("nv", "llama-next-vulkan")
        words = "nv runs on llama-next now, and the final batch measured none: make the bump again (scripts/overgear bump new llama-next) and name it"
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [words])
        with self.assertRaises(bumpfile.BumpError) as caught:
            self.adopt(bump_id)
        self.assertEqual((str(caught.exception), self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), (f"bump {bump_id} is not adoptable: {words}", [], [], None))
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} has its final batch b1 already, which measures no model, and nv is named: a run takes the result of that batch, so name none, or make the "
                                                    r"bump again to measure one \(scripts/overgear bump new llama-next\)$"):
            bumpfinal.run(bump_id, ["nv"], note=self.notes.append)
        self.add_model("nh", "llama-next-hip")
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [words.replace("nv runs", "nv and nh run").replace("name it", "name them")])

    def test_a_model_that_came_while_an_adoption_stood_before_its_build_stops_it_there(self):
        """The files are written and the engine has not moved: the model runs on the old one, which nothing says about the new."""
        bump_id = self.measured_bump()
        self.build_error = "the script failed"
        with self.assertRaisesRegex(bumpfile.BumpError, "the script failed"):
            self.adopt(bump_id)
        self.build_error = None
        self.add_model("nv", "llama-next-vulkan")
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted: nv runs on llama-next now, and the final batch measured none: .* and name it; "
                                                    rf"first take back what the adoption wrote \(scripts/overgear bump undo {bump_id}\)$"):
            self.adopt(bump_id)
        self.assertEqual(len(self.builds), 1)
        self.assertEqual((self.undo(bump_id)["state"], self.status()), ("undone", []))

    def test_a_model_that_comes_while_the_adoption_waits_for_the_card_stops_it_before_the_build(self):
        """The wait has no limit: that no model ran on the engine when it began can be a day old."""
        bump_id = self.measured_bump()
        note = self.waiting(lambda: self.add_model("nv", "llama-next-vulkan"))
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted: nv runs on llama-next now, and the final batch measured none: .* and name it; "
                                                    rf"first take back what the adoption wrote \(scripts/overgear bump undo {bump_id}\)$"):
            self.adopt(bump_id, note=note)
        data = bumpfile.load(bump_id)
        self.assertEqual((self.builds, data["state"], data["adopt"]["steps"]), ([], "adopting", ["pin", "patches", "readme"]))
        self.assertEqual((self.undo(bump_id)["state"], self.status()), ("undone", []))

    def test_a_model_whose_start_is_refused_now_counts_by_its_adopted_start(self):
        config = firemine_config.load()
        self.assertEqual((bumpfile.models_on(config, "llama-next"), bumpfile.models_on(config, "llama")), ([], ["m", "v", "h"]))
        self.add_model("late", "llama-next-hip")
        self.add_model("nv", "llama-next-vulkan")
        for model_id in ("short", "chosen", "elsewhere", "refused"):  # as registered, with no adopted start
            self.add_model(model_id, None)
        registry = Registry(self.data_dir)
        registry.set_start("late", {"engine": "llama-next-hip", "options": {"max_context": 4096}, "config_patch": {"no": "such key"}})
        with self.assertRaises(scout.ScoutError):
            scout.installed_start(config, "late")
        with self.launcher_starts({"short": "no memory", "chosen": ("llama-next-vulkan", 4096), "elsewhere": ("llama-vulkan", 4096), "refused": "no engine reads it"}):
            self.assertEqual(bumpfile.models_on(config, "llama-next"), ["late", "nv", "chosen"])
            self.assertEqual(bumpfile.models_on(config, "llama"), ["m", "v", "h", "elsewhere"])

    def test_the_record_says_that_no_model_runs_on_this_engine_and_never_passed(self):
        bump_id = self.measured_bump()
        self.assertIn(f"\n  series and numerics {self.WORDS}\n", bump.summary(bump_id))
        self.assertIn(f"\nSeries and numerics {self.WORDS}.\n", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        self.adopt(bump_id)
        record = read(self.repo, "docs/amd-rdna3.md")
        record = record[record.index("## llama-next moved to b101"):record.index("## What would make the models faster here")]
        self.assertIn(f"Build, differs, backend-ops, adapter passed, numerics {self.WORDS}.", record)
        self.assertIn(f"\nSeries and numerics {self.WORDS}.\n", record)
        self.assertIn("firemine has no patch for this engine", record)
        report = read(bumpfile.bump_dir(bump_id), "BUMP.md")
        self.assertIn(f"\nNumerics {self.WORDS}.\n", report[report.index("## The adoption"):])
        for text in (record, report, bump.summary(bump_id)):
            self.assertNotRegex(text, r"(?i)numerics:? passed")

    def test_the_command_takes_no_model(self):
        parser = cli.build_parser()
        self.assertEqual([parser.parse_args(argv).models for argv in (["bump", "run", "p1"], ["bump-run", "p1"], ["bump", "run", "p1", "--model", "a", "--model", "b"])], [[], [], ["a", "b"]])
        bump_id = self.new_bump()
        with mock.patch.object(jobs, "submit", return_value="j1") as submit:
            code_, out, err = self.run_command("bump", "run", bump_id)
        self.assertEqual((code_, err, submit.call_args.args[1]), (0, "", ["bump-run", bump_id, "--budget-minutes", "480"]))
        code_, out, err = self.run_command("bump-run", bump_id)
        self.assertEqual((code_, err), (0, ""), out)
        self.assertIn(self.WORDS, out)


class NewArchitectureTest(TwoFolders, NextBase):
    """What a bump with no model is for: a model whose architecture only the new version reads. The launcher refuses it until then and starts it on the engine from the moment that the names change place, so it is
    there when an adoption stopped after that and before its build was noted. It never ran on the old version: nothing of it is lost by going on, and going back takes the engine from it."""

    NEWER = {"README.md": "newer\n", ARCH_FILE: arch_table("llama", "qwen35", "newarch")}

    def setUp(self):
        super().setUp()
        self.build_in("a")
        self.lead_to("a")

        class App:  # the launcher, which reads the list beside the build in use
            def start_plan(app, entry, engine, options, hardware):
                arch = entry["descriptor"]["arch"]
                if arch not in read(self.engine, "architectures.txt").split():
                    raise httpd.ApiError(400, "engine_not_runnable", f"GGUF architecture '{arch}' is not read by the llama.cpp build of llama-next-vulkan")
                return {"engine": "llama-next-vulkan", "config": {"max_context": 4096, "kv": "q8_0"}}

        for patcher in (mock.patch.object(scout.firemine_cli, "local_app", return_value=App()), mock.patch.object(scout.phases, "_planning_machine", return_value=({}, True))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def new_model(self, adopted=False):
        """The model that needs the new version: as the intake registers it, or with an adopted start on the engine."""
        self.add_model("fresh", "llama-next-vulkan" if adopted else None, arch="newarch")

    def stopped(self, killed=False):
        """An adoption that stopped when the names had changed place and its build was not noted: a job of a campaign began while the script ran, or the process ended with it (the script makes the reference tools again after
        the names have changed)."""
        bump_id, begun = self.measured_bump(), []
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [])

        def build(*args):
            self.fake_build(*args)
            if killed:
                raise Killed
            begun.append(self.job("t1"))

        with mock.patch.object(bumpadopt, "_run_build", build), self.assertRaises(Killed if killed else bumpfile.BumpError):
            self.adopt(bump_id)
        for path in begun:
            os.unlink(path)
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["adopt"]["steps"], self.in_use()), ("adopting", ["pin", "patches", "readme"], ("vulkan.b", data["pin_to"])))
        self.notes.clear()
        return bump_id

    def goes_on(self, bump_id):
        """The adoption that stopped ends and is committed. Until then the undo is refused with the commands that are open, and after it with the plan's words alone, whose way out, a later version, is open too."""
        self.assertEqual(bumpfile.models_on(self.config, "llama-next"), ["fresh"])
        words = f"bump {bump_id} is not undone: fresh (newarch) runs on llama-next, and b100 does not read it; keep this engine, or move to a later one with scripts/overgear bump new llama-next"
        for ends, command in ((f"; first end the adoption: scripts/overgear bump adopt {bump_id}, then scripts/overgear bump commit {bump_id}", lambda: self.adopt(bump_id)),
                              (f"; first end the adoption: scripts/overgear bump commit {bump_id}", lambda: bumpadopt.commit(bump_id, repo=self.repo)), ("", None)):
            with self.assertRaises(bumpfile.BumpError) as caught:
                self.undo(bump_id)
            self.assertEqual(str(caught.exception), words + ends)
            if command:
                command()
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["adopt"]["steps"], data["adopt"]["accepted"], self.status()), ("adopted", list(bumpfile.ADOPT_STEPS), {}, []))
        self.moves_on("b102", {"README.md": "newer still\n"})
        later = bump.new("llama-next", note=self.notes.append)
        self.assertEqual(bumpfinal.run(later, ["fresh"], note=self.notes.append), "replayed")
        self.assertEqual((self.adopt(later)["state"], self.in_use()), ("adopted", ("vulkan.a", bumpfile.load(later)["pin_to"])))

    def test_an_adoption_that_stopped_after_the_engine_changed_place_goes_on_under_the_model_that_needed_it(self):
        self.new_model()
        self.goes_on(self.stopped())

    def test_and_so_does_one_that_was_killed_there(self):
        self.new_model()
        self.goes_on(self.stopped(killed=True))

    def test_a_model_that_both_versions_read_stops_it_there_and_the_undo_is_open(self):
        bump_id = self.stopped()
        self.add_model("chat", "llama-next-vulkan")
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted: chat runs on llama-next now, and the final batch measured none: .* and name it; "
                                                    rf"first take back what the adoption wrote \(scripts/overgear bump undo {bump_id}\)$"):
            self.adopt(bump_id)
        self.assertEqual((self.undo(bump_id)["state"], self.in_use()[0], self.status()), ("undone", "vulkan.a", []))
        again = self.new_bump()
        self.assertEqual(bumpfinal.run(again, ["chat"], note=self.notes.append), "replayed")
        self.assertEqual(self.adopt(again)["state"], "adopted")

    def test_with_a_model_of_each_kind_it_goes_on_and_names_the_one_that_was_not_measured(self):
        """The one would stop the adoption and the other stops the undo. The engine moved under both already, and an adoption that no command ends would stop every later one of every engine."""
        self.new_model()
        bump_id = self.stopped()
        self.add_model("chat", "llama-next-vulkan")
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not undone: fresh \(newarch\) runs on llama-next, and b100 does not read it; "):
            self.undo(bump_id)
        data = self.adopt(bump_id)
        why = "it runs on llama-next now, and the final batch measured none; accepted because the engine cannot go back: fresh (newarch) runs on llama-next, and b100 does not read it"
        self.assertEqual((data["state"], data["adopt"]["accepted"], self.notes.count(f"model chat: {why}")), ("adopted", {"model chat": why}, 1))
        self.assertIn(f"\n- model chat: {why}\n", read(bumpfile.bump_dir(bump_id), "BUMP.md"))

    def test_a_model_that_waits_for_the_new_version_stops_neither_the_move_nor_the_way_back(self):
        """Its adopted start is on the engine, whose version in use does not read it: the bump cannot measure it, and an engine that never moved takes nothing from it when its files go back."""
        self.new_model(adopted=True)
        self.assertEqual(bumpfile.models_on(self.config, "llama-next"), ["fresh"])
        for goes_on, end in ((self.undo, ("undone", "vulkan.a")), (self.adopt, ("adopted", "vulkan.b"))):
            with self.subTest(end=end):
                bump_id = self.measured_bump()
                self.build_error = "the script failed"
                with self.assertRaisesRegex(bumpfile.BumpError, "the script failed"):
                    self.adopt(bump_id)
                self.build_error = None
                self.assertEqual((goes_on(bump_id)["state"], self.in_use()[0]), end)

    def test_and_with_one_that_can_be_measured_the_way_back_is_open_while_the_engine_has_not_moved(self):
        self.new_model(adopted=True)
        bump_id = self.measured_bump()
        self.build_error = "the script failed"
        with self.assertRaisesRegex(bumpfile.BumpError, "the script failed"):
            self.adopt(bump_id)
        self.build_error = None
        self.add_model("chat", "llama-next-vulkan")
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted: chat runs on llama-next now, .* and name it; first take back what the adoption wrote"):
            self.adopt(bump_id)
        self.assertEqual((self.undo(bump_id)["state"], self.status()), ("undone", []))
        with self.assertRaisesRegex(bumpfile.BumpError, "^a bump of llama-next is run for the models that run on it: --model chat$"):
            bumpfinal.run(self.new_bump(), [], note=self.notes.append)

    # ---- an undo that finds it there when the files are those of before already

    SAID = ("fresh (newarch) runs on llama-next, and b100 does not read it: it does not start from now on; scripts/overgear bump new llama-next --for-arch newarch moves the engine to a version that reads it")

    def committed(self):
        bump_id = self.measured_bump()
        self.adopt(bump_id)
        bumpadopt.commit(bump_id, repo=self.repo)
        self.notes.clear()
        return bump_id

    def test_a_model_that_came_while_an_undo_stood_still_is_named_and_a_bump_gives_it_its_engine_again(self):
        """It cannot keep the engine, whose files went back before it came, and nothing else would say why it does not start any more."""
        bump_id = self.committed()
        with mock.patch.object(bumpadopt._Undoing, "step_build", side_effect=Killed), self.assertRaises(Killed):
            self.undo(bump_id)
        self.new_model(adopted=True)
        self.assertEqual((self.undo(bump_id)["state"], self.in_use()[0], self.notes.count(self.SAID)), ("undone", "vulkan.a", 1))
        again = bump.new("llama-next", for_arch="newarch", note=self.notes.append)
        self.assertEqual(bumpfinal.run(again, [], note=self.notes.append), "replayed")
        self.assertEqual(self.adopt(again)["state"], "adopted")
        self.assertIn("newarch", read(self.engine, "architectures.txt").split())

    def test_a_model_that_comes_while_an_undo_waits_for_the_card_is_named_too(self):
        bump_id = self.committed()
        self.assertEqual((self.undo(bump_id, note=self.waiting(self.new_model))["state"], self.notes.count(self.SAID)), ("undone", 1))

    def test_a_look_that_fails_there_does_not_keep_the_engine_from_going_back(self):
        """The look only names: a registry that was cut in the middle is no reason to leave the new engine on the old files."""
        bump_id = self.committed()
        with mock.patch.object(bumpadopt._Undoing, "step_build", side_effect=Killed), self.assertRaises(Killed):
            self.undo(bump_id)
        with open(os.path.join(self.data_dir, "registry.json"), "w", encoding="utf-8") as handle:
            handle.write('{"models": [')
        self.assertEqual((self.undo(bump_id)["state"], self.in_use()[0]), ("undone", "vulkan.a"))
        self.assertRegex("\n".join(self.notes), r"(?m)^which models b100 does not read cannot be told: the launcher's registry says which models run on llama-next, and it cannot be read: ")


if __name__ == "__main__":
    unittest.main()
