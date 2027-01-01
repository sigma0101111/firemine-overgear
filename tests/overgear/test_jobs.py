"""Tests of detached jobs: `python3 -m overgear <argv>` in a session of its own, its job file, `wait`, and the end record.

The jobs are real processes. The series jobs run the fake engine of the launcher's tests on the fake sysfs/procfs tree of
test_arms.py (`--root`), with the GPU lock and the campaigns in a temporary XDG_CACHE_HOME; no GPU is touched. Every job is
killed at the end of its test by the process group id that its job file recorded.

The machine that runs them often has a load of 60, so no test counts seconds: it waits for the event (`fast.until`), a job that it looks at while it runs
sleeps for longer than any wait (`LONG`), and the end of such a job is the test's own doing.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from unittest import mock

from firemine import limits, supervisor
from overgear import batch, cli, clues, fsio, gate, improve, jobs, paths, powerlog, series, upgrade
from overgear.campaign import Campaign
from tests.launcher import fixtures

from . import fast
from .test_launcher import FakeLauncher
from .test_series import FAST, SeriesBase, read_json


class Watched(io.StringIO):
    """A stdout that calls `seen(text)` with each piece as it is written."""

    def __init__(self, seen):
        super().__init__()
        self.seen = seen

    def write(self, text):
        self.seen(text)
        return super().write(text)


JOB_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "job_env")
LONG = str(fast.LIVES_S)  # the seconds that a job sleeps which a test stops, or looks at while it runs
MINUTES = "%g" % (fast.HANG_S / 60)  # what a test gives `wait` for a job that ends by itself: only a hang gets there


class JobsBase(SeriesBase):
    until = staticmethod(fast.until)

    def setUp(self):
        super().setUp()
        # the jobs are processes of their own: job_env/sitecustomize.py gives them the short waits of fast.py
        patch = mock.patch.dict(os.environ, {"PYTHONPATH": JOB_ENV})
        patch.start()
        self.addCleanup(patch.stop)

    def submit(self, *argv: str) -> str:
        job_id = jobs.submit(self.c, list(argv))
        self.addCleanup(self.kill, job_id)
        return job_id

    def job_file(self, job_id: str) -> str:
        return os.path.join(self.c.dir, "jobs", job_id + ".json")

    def job(self, job_id: str) -> dict:
        return read_json(self.job_file(job_id))

    def log(self, job_id: str) -> str:
        try:
            with open(os.path.join(self.c.dir, "jobs", job_id + ".log"), encoding="utf-8") as stream:
                return stream.read()
        except FileNotFoundError:
            return ""

    def kill(self, job_id: str) -> None:
        """End a job that a test left running, by the process group its file recorded: SIGTERM first, so that a series job stops
        the engine of its arm, then SIGKILL."""
        try:
            pgid = self.job(job_id)["pgid"]
            os.killpg(pgid, signal.SIGTERM)
            self.until(lambda: not gate.alive(pgid))
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, TypeError, FileNotFoundError):
            pass

    def wait(self, job_id: str, minutes: float = float(MINUTES), **kwargs) -> tuple:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = jobs.wait(self.c, job_id, max_minutes=minutes, **kwargs)
        return code, out.getvalue()


class SubmitTest(JobsBase):
    def test_the_job_file_says_what_was_started(self):
        job_id = self.submit("selftest-sleep", LONG)
        self.assertEqual(job_id, "j1")
        data = self.job(job_id)
        self.assertEqual(data["id"], "j1")
        self.assertEqual(data["argv"], ["selftest-sleep", LONG])
        self.assertEqual(data["state"], "running")
        self.assertGreater(data["pid"], 1)
        self.assertEqual(data["pgid"], data["pid"])
        self.assertEqual(os.getsid(data["pid"]), data["pid"])  # a session of its own: it outlives the caller
        self.assertNotEqual(data["pgid"], os.getpgrp())
        self.assertRegex(data["started"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
        self.assertEqual(data["log"], os.path.join(self.c.dir, "jobs", "j1.log"))

    def test_the_job_file_says_which_boot_it_began_in_so_that_a_power_off_can_be_told_from_a_kill(self):
        data = self.job(self.submit("selftest-sleep", "1"))
        self.assertEqual(data["boot_id"], powerlog.boot_id())
        self.assertRegex(data["boot_id"], r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

    def test_the_job_has_a_control_group_of_its_own(self):
        # systemd-oomd kills a whole control group: a job in its caller's took the user's editor and session with it (2026-12-18)
        if not jobs.own_scope("t1", "j1"):
            self.skipTest("no systemd user manager here")
        job_id = self.submit("selftest-sleep", LONG)

        def group():
            with open("/proc/%d/cgroup" % self.job(job_id)["pid"], encoding="utf-8") as stream:
                return stream.read().strip()

        self.until(lambda: "/overgear-t1-j1-" in group())
        self.assertRegex(group(), r"/overgear-t1-j1-\d+\.scope$")
        # nothing of a job goes to swap: the engine an arm starts is in this group, and its weights in swap are read back at the swap's speed
        scope = group().rsplit("/", 1)[-1]
        shown = subprocess.run(["systemctl", "--user", "show", scope, "-p", "MemorySwapMax"], capture_output=True, text=True).stdout.strip()
        self.assertEqual(shown, "MemorySwapMax=0")
        self.assertEqual(jobs.gate.start_ticks(self.job(job_id)["pid"]), self.job(job_id)["pid_start"])  # the same process: wait knows it

    def test_the_job_is_listed_in_the_dossier_and_the_journal(self):
        first, second = self.submit("selftest-sleep", "1"), self.submit("selftest-sleep", "1")
        self.assertEqual((first, second), ("j1", "j2"))
        self.assertEqual(Campaign.open(os.path.dirname(self.c.dir), "t1").state["jobs"], ["j1", "j2"])
        self.assertIn("job j1 started", self.diario())
        self.assertIn("selftest-sleep 1", self.diario())

    def test_submits_at_the_same_moment_get_different_ids(self):
        ids: list = []
        threads = [threading.Thread(target=lambda: ids.append(self.submit("selftest-sleep", "0.2"))) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual(sorted(Campaign.open(os.path.dirname(self.c.dir), "t1").state["jobs"]), sorted(ids))

    def test_an_empty_command_is_refused_and_starts_nothing(self):
        with self.assertRaisesRegex(jobs.JobError, "no command"):
            jobs.submit(self.c, [])
        self.assertEqual(Campaign.open(os.path.dirname(self.c.dir), "t1").state["jobs"], [])

    def test_the_job_runs_this_repository_from_any_directory(self):
        with tempfile.TemporaryDirectory() as elsewhere, mock.patch.dict(os.environ):
            os.environ.pop("PYTHONPATH")  # job_env/sitecustomize.py would import the repository's package before the directory is looked at
            os.mkdir(os.path.join(elsewhere, "overgear"))  # a package of the caller's directory with the name of ours
            with open(os.path.join(elsewhere, "overgear", "__init__.py"), "w", encoding="utf-8") as stream:
                stream.write("raise RuntimeError('the decoy package was imported')\n")
            previous = os.getcwd()
            os.chdir(elsewhere)
            self.addCleanup(os.chdir, previous)
            job_id = self.submit("selftest-sleep", "0.1")
            code, out = self.wait(job_id)
        self.assertEqual(code, 0, out)


class WaitTest(JobsBase):
    def test_the_end_of_the_job_is_in_its_file_and_wait_returns_its_exit_code(self):
        job_id = self.submit("selftest-sleep", "0.1")
        code, out = self.wait(job_id)
        self.assertEqual(code, 0)
        data = self.job(job_id)
        self.assertEqual((data["state"], data["exit_code"]), ("done", 0))
        self.assertRegex(data["finished"], r"^\d{4}-\d\d-\d\dT")
        self.assertIn("selftest-sleep: sleeping 0.1 s", out)
        self.assertIn("job j1 done: exit code 0", out)

    def test_a_job_that_fails_is_failed_with_its_code(self):
        job_id = self.submit("selftest-sleep", "0.1", "--exit-code", "3")
        code, out = self.wait(job_id)
        self.assertEqual(code, 3)
        data = self.job(job_id)
        self.assertEqual((data["state"], data["exit_code"]), ("failed", 3))
        self.assertIn("job j1 failed: exit code 3", out)

    def test_a_job_that_ends_with_an_error_raises_its_clue(self):
        code, out = self.wait(self.submit("selftest-sleep", "-1"))  # `time.sleep` takes no negative number, and nothing refuses it before
        self.assertEqual((code, self.job("j1")["state"], self.job("j1")["exit_code"]), (1, "failed", 1))
        self.assertEqual(os.path.dirname(os.path.dirname(clues.register_path())), os.path.dirname(self.c.dir))  # the register of the test's own campaign root
        [entry] = clues.open_clues(clues.register_path())
        self.assertEqual((entry["kind"], entry["key"], [item["file"] for item in entry["evidence"]]), ("job-error", "ValueError overgear/jobs.py time.sleep(args.seconds)", ["t1/jobs/j1.json"]))
        self.assertRegex(out, r"(?s)Traceback \(most recent call last\):\n.*\nValueError: .*\nclue %s new \(job-error\): .*\njob j1 failed: exit code 1" % entry["id"])

    def test_wait_on_a_job_that_ended_long_ago_prints_its_whole_log_and_returns_at_once(self):
        job_id = self.submit("selftest-sleep", "0.1")
        self.wait(job_id)
        with mock.patch.object(jobs.time, "sleep", side_effect=AssertionError("wait waits for a job that has ended")):
            code, out = self.wait(job_id)
        self.assertEqual(code, 0)
        self.assertIn("selftest-sleep: sleeping", out)
        self.assertIn("selftest-sleep: slept", out)

    def test_the_log_is_printed_as_it_arrives(self):
        job_id = self.submit("selftest-sleep", LONG)
        seen: list = []

        def ends_the_job_that_wrote_it(text):
            if "sleeping" in text:
                seen.append(self.job(job_id)["state"])
                os.killpg(self.job(job_id)["pgid"], signal.SIGTERM)

        with contextlib.redirect_stdout(Watched(ends_the_job_that_wrote_it)):
            code = jobs.wait(self.c, job_id, max_minutes=float(MINUTES))
        self.assertEqual(seen, ["running"])  # its first line is out while it runs, and the job ends because it is
        self.assertEqual(code, 143)

    def test_wait_timeout_returns_124(self):
        job_id = self.submit("selftest-sleep", LONG)
        code, out = self.wait(job_id, minutes=0.01)
        self.assertEqual(code, 124)
        self.assertIn("still running", out)
        self.assertIn("wait t1 j1", out)  # the command that waits again
        data = self.job(job_id)
        self.assertEqual(data["state"], "running")
        os.kill(data["pid"], 0)  # and it keeps running

    def test_the_command_that_waits_again_and_the_one_that_announces_a_job_are_the_one_the_caller_names(self):
        """A study that is not a campaign (`duel`) has a wait command of its own: the job's own lines name it."""
        job_id = self.submit("selftest-sleep", LONG)
        code, out = self.wait(job_id, minutes=0.01, command="duel-wait")
        self.assertEqual(code, 124)
        self.assertIn("wait again: scripts/overgear duel-wait t1 j1", out)
        self.assertNotIn("scripts/overgear wait", out)
        announced = io.StringIO()
        with contextlib.redirect_stdout(announced):
            jobs.announce(self.c, job_id, command="duel-wait")
        self.assertIn("next: scripts/overgear duel-wait t1 j1", announced.getvalue())
        self.assertIn("job j1 started (pid ", announced.getvalue())
        default = io.StringIO()
        with contextlib.redirect_stdout(default):
            jobs.announce(self.c, job_id)
        self.assertIn("next: scripts/overgear wait t1 j1", default.getvalue())

    def test_the_last_line_of_the_log_is_printed_even_without_a_newline(self):
        job_id = self.submit("selftest-sleep", "0.1")
        self.wait(job_id)
        with open(self.job(job_id)["log"], "ab") as stream:
            stream.write(b"killed while writing this li")
        code, out = self.wait(job_id)
        self.assertIn("killed while writing this li\n", out)

    def test_wait_on_an_unknown_job_is_refused(self):
        with self.assertRaisesRegex(jobs.JobError, "no job 'j7'"):
            jobs.wait(self.c, "j7", max_minutes=1)
        for bad in ("../stato", "j1/../../x", "", "J1"):
            with self.subTest(job=bad), self.assertRaisesRegex(jobs.JobError, "no job"):
                jobs.wait(self.c, bad, max_minutes=1)

    def test_sigterm_ends_the_job_and_says_so(self):
        job_id = self.submit("selftest-sleep", LONG)
        self.assertTrue(self.until(lambda: "sleeping" in self.log(job_id)))
        os.killpg(self.job(job_id)["pgid"], signal.SIGTERM)
        code, out = self.wait(job_id)
        self.assertEqual(code, 143)
        data = self.job(job_id)
        self.assertEqual((data["state"], data["exit_code"]), ("failed", 143))

    def test_a_job_that_dies_without_a_trace_is_recorded_lost(self):
        job_id = self.submit("selftest-sleep", LONG)
        self.assertTrue(self.until(lambda: "sleeping" in self.log(job_id)))
        os.killpg(self.job(job_id)["pgid"], signal.SIGKILL)
        with mock.patch.object(jobs, "LOST_GRACE_S", 0.1):
            code, out = self.wait(job_id)
        self.assertEqual(code, 1)
        data = self.job(job_id)
        self.assertEqual(data["state"], "failed")
        self.assertIsNone(data["exit_code"])
        self.assertIn("without recording", data["note"])
        self.assertIn("without recording", out)
        self.assertTrue(data["note"].startswith(powerlog.LOST_NOTE))  # the sentence that `powerlog` looks for in a job that an old boot left

    def test_every_reader_of_a_job_file_sees_a_dead_job_as_failed_not_running(self):
        """The duel `nano2` of 2026-12-18 left a file that said `running` for a process killed hours before, and `next` said `wait` to it. `current` is
        what the readers call (`wait`, `Campaign._running_job`): it records the loss itself, and stops the scope the job had."""
        job_id = self.submit("selftest-sleep", LONG)
        self.assertTrue(self.until(lambda: "sleeping" in self.log(job_id)))
        scope = self.job(job_id)["scope"]
        os.killpg(self.job(job_id)["pgid"], signal.SIGKILL)
        self.assertTrue(self.until(lambda: not gate.alive(self.job(job_id)["pid"])))
        self.assertEqual(self.job(job_id)["state"], "running")  # the file is the dead job's own, written when it began
        with mock.patch.object(jobs, "LOST_GRACE_S", 0.1), mock.patch.object(jobs.subprocess, "run") as run:
            seen = jobs.current(self.job_file(job_id), job_id)
        self.assertEqual((seen["state"], seen["exit_code"]), ("failed", None))
        self.assertEqual(self.job(job_id)["state"], "failed")  # recorded, for the next reader too
        if scope:  # where a user manager runs, the job had a scope of its own, and what was left in it goes with it
            self.assertEqual(run.call_args.args[0][1:], ["--user", "stop", "--no-block", scope])
        else:
            run.assert_not_called()

    def test_a_killed_job_ended_when_it_last_wrote(self):
        """Its file said that it ended when somebody looked at it, and the hours until then went into the minutes of its phase (`cookbook._phase_minutes`)."""
        from overgear import cookbook

        began, wrote = datetime(2026, 12, 19, 2, 0).astimezone(), datetime(2026, 12, 19, 2, 40).astimezone()
        for what, last_write, ended in (("a log", wrote, wrote), ("a log that is older than the start", datetime(2026, 12, 19, 1, 0).astimezone(), began), ("no log", None, began)):
            with self.subTest(what):
                job_id = self.submit("selftest-sleep", LONG)
                self.assertTrue(self.until(lambda: "sleeping" in self.log(job_id)))
                os.killpg(self.job(job_id)["pgid"], signal.SIGKILL)
                self.assertTrue(self.until(lambda: not gate.alive(self.job(job_id)["pid"])))
                job = {key: value for key, value in self.job(job_id).items() if key != "boot_id"}  # as a job of before the load log: `overgear.hours` counts no other by its own times
                fsio.write_json(self.job_file(job_id), {**job, "argv": ["refusals-run", "t1"], "started": began.isoformat(timespec="seconds")})
                if last_write is None:
                    os.unlink(self.job(job_id)["log"])
                else:
                    os.utime(self.job(job_id)["log"], (last_write.timestamp(),) * 2)
                with mock.patch.object(jobs, "LOST_GRACE_S", 0.1):
                    seen = jobs.current(self.job_file(job_id), job_id)
                self.assertEqual((seen["state"], seen["finished"]), ("failed", ended.isoformat(timespec="seconds")))
        self.assertEqual(cookbook._phase_minutes(self.c), {"quality": 40.0})  # the one that wrote for 40 minutes, and no hours of the other two

    def test_a_job_that_runs_is_left_as_it_is_by_a_reader(self):
        job_id = self.submit("selftest-sleep", LONG)
        self.assertTrue(self.until(lambda: "sleeping" in self.log(job_id)))
        with mock.patch.object(jobs.subprocess, "run") as run:
            self.assertEqual(jobs.current(self.job_file(job_id), job_id)["state"], "running")
        run.assert_not_called()
        self.assertEqual(self.job(job_id)["state"], "running")

    def test_a_job_started_where_no_user_manager_runs_has_no_scope_to_stop(self):
        with mock.patch.object(jobs, "user_runtime_dir", return_value=None):
            job_id = self.submit("selftest-sleep", "0.2")
        self.assertIsNone(self.job(job_id)["scope"])
        self.assertEqual(self.wait(job_id)[0], 0)

    def test_a_job_started_without_xdg_runtime_dir_does_not_die_at_its_first_word(self):
        """`systemd-run --user` finds the user manager by $XDG_RUNTIME_DIR and exits 1 without it, where the socket is there all the same: a job started from
        cron, a system unit, `sudo -u` or `env -i` was recorded at once as failed, and an unattended night was lost."""
        if not jobs.own_scope("t1", "j1"):
            self.skipTest("no systemd user manager here")
        environment = {key: value for key, value in os.environ.items() if key not in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")}
        with mock.patch.dict(os.environ, environment, clear=True):
            self.assertNotIn("XDG_RUNTIME_DIR", os.environ)
            job_id = self.submit("selftest-sleep", "0.3")
        code, out = self.wait(job_id)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.job(job_id)["state"], "done")

    def test_the_start_time_of_the_process_is_recorded_with_its_pid(self):
        job_id = self.submit("selftest-sleep", LONG)
        data = self.job(job_id)
        self.assertIsInstance(data["pid_start"], int)
        self.assertEqual(data["pid_start"], gate.start_ticks(data["pid"]))

    def test_a_pid_that_belongs_to_another_process_now_is_a_job_that_is_gone(self):
        """After a reboot the pid of a job may be another process's. `wait` must not wait for it until its time runs out."""
        job_id = self.submit("selftest-sleep", LONG)
        self.assertTrue(self.until(lambda: "sleeping" in self.log(job_id)))
        jobs._update(self.job_file(job_id), {"pid_start": self.job(job_id)["pid_start"] + 1})  # the pid is alive, its start time is not the job's
        with mock.patch.object(jobs, "LOST_GRACE_S", 0.1), mock.patch.object(jobs, "_stop_scope"):  # the process lives on in this test: its scope is not stopped
            code, out = self.wait(job_id)
        self.assertEqual(code, 1)  # not the 124 of a wait whose time ran out
        data = self.job(job_id)
        self.assertEqual((data["state"], data["exit_code"]), ("failed", None))
        self.assertIn("without recording", out)

    def test_a_job_whose_start_time_matches_is_still_waited_for(self):
        job_id = self.submit("selftest-sleep", LONG)
        self.assertTrue(self.until(lambda: "sleeping" in self.log(job_id)))
        code, out = self.wait(job_id, minutes=0.01)
        self.assertEqual(code, 124)  # alive and its own: the wait runs out, the job is not touched
        self.assertEqual(self.job(job_id)["state"], "running")


class TrackedBase(unittest.TestCase):
    """A process that is a job (`self.file` is its file) and runs its command under `tracked`."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.file = os.path.join(scratch.name, "j1.json")
        with open(self.file, "w", encoding="utf-8") as stream:
            json.dump({"id": "j1", "state": "running", "pid": 1, "pgid": 1, "status": "waiting for the GPU lock"}, stream)
        patch = mock.patch.dict(os.environ, {jobs.ENV_JOB: self.file, "XDG_CACHE_HOME": scratch.name})
        patch.start()
        self.addCleanup(patch.stop)

    def state(self) -> dict:
        return read_json(self.file)

    def tracked(self, main):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                return jobs.tracked(main), err.getvalue()
            except BaseException as stop:
                return stop, err.getvalue()


class TrackedTest(TrackedBase):
    """`tracked` is what `python3 -m overgear` runs the command under: it writes the end of a job into its file."""

    def test_a_command_that_returns_0_is_done(self):
        self.assertEqual(self.tracked(lambda argv=None: 0)[0], 0)
        state = self.state()
        self.assertEqual((state["state"], state["exit_code"], state["status"]), ("done", 0, None))
        self.assertIn("finished", state)

    def test_a_command_that_returns_another_code_is_failed_with_it(self):
        self.assertEqual(self.tracked(lambda argv=None: 5)[0], 5)
        self.assertEqual((self.state()["state"], self.state()["exit_code"]), ("failed", 5))

    def test_an_exception_is_failed_with_1_and_the_traceback_is_printed(self):
        def broken(argv=None):
            raise RuntimeError("the disk is gone")

        result, err = self.tracked(broken)
        self.assertEqual(result, 1)
        self.assertIn("RuntimeError: the disk is gone", err)
        self.assertEqual((self.state()["state"], self.state()["exit_code"]), ("failed", 1))

    def test_a_hook_that_fails_changes_nothing_of_the_jobs_end(self):
        def broken(argv=None):
            raise KeyError("arms")

        with mock.patch.object(clues, "job_error") as hook:
            _, printed = self.tracked(broken)
        [call] = hook.call_args_list
        self.assertEqual((call.args[0], repr(call.args[1])), (self.file, "KeyError('arms')"))
        self.assertRegex(printed, r"\ATraceback \(most recent call last\):\n(?:  .*\n)+KeyError: 'arms'\n\Z")
        with mock.patch.object(clues, "job_error", side_effect=OSError("the register\nis broken")):
            result, err = self.tracked(broken)
        self.assertEqual((result, self.state()["state"], self.state()["exit_code"]), (1, "failed", 1))
        self.assertEqual(err, printed + "overgear: the clue of the job's error was not written: OSError: the register is broken\n")

    def test_a_system_exit_keeps_its_code_and_is_raised_again(self):
        for raised, code in ((SystemExit(3), 3), (SystemExit(None), 0), (SystemExit("a message"), 1)):
            with self.subTest(raised=raised):
                def main(argv=None, raised=raised):
                    raise raised

                result, _ = self.tracked(main)
                self.assertIs(result, raised)
                self.assertEqual(self.state()["exit_code"], code)

    def test_ctrl_c_is_130_and_raised_again(self):
        def main(argv=None):
            raise KeyboardInterrupt

        result, _ = self.tracked(main)
        self.assertIsInstance(result, KeyboardInterrupt)
        self.assertEqual((self.state()["state"], self.state()["exit_code"]), ("failed", 130))

    def test_sigterm_during_the_command_unwinds_it_and_is_143(self):
        cleaned = []

        def main(argv=None):
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(5)
            finally:
                cleaned.append(True)  # the `finally` of the code underneath (the arm's engine stop) runs

        result, _ = self.tracked(main)
        self.assertIsInstance(result, SystemExit)
        self.assertEqual(self.state()["exit_code"], 143)
        self.assertEqual(cleaned, [True])

    def test_the_sigterm_handler_is_put_back(self):
        def mine(signum, frame):
            pass

        before = signal.signal(signal.SIGTERM, mine)
        self.addCleanup(signal.signal, signal.SIGTERM, before)
        self.tracked(lambda argv=None: 0)
        self.assertIs(signal.getsignal(signal.SIGTERM), mine)

    def test_a_process_that_is_not_a_job_is_left_alone(self):
        def mine(signum, frame):
            pass

        before = signal.signal(signal.SIGTERM, mine)
        self.addCleanup(signal.signal, signal.SIGTERM, before)
        with mock.patch.dict(os.environ):
            os.environ.pop(jobs.ENV_JOB)
            self.assertEqual(jobs.tracked(lambda argv=None: 4), 4)
        self.assertIs(signal.getsignal(signal.SIGTERM), mine)  # no handler of ours: it is a job's business
        self.assertEqual(self.state()["state"], "running")

    def test_the_clues_are_looked_for_with_the_commands_own_code_before_the_end_is_recorded(self):
        seen = []
        with mock.patch.object(clues, "after_job", side_effect=lambda path, code: seen.append((path, code, self.state()["state"]))):
            self.assertEqual(self.tracked(lambda argv=None: 3)[0], 3)
        self.assertEqual(seen, [(self.file, 3, "running")])
        self.assertEqual((self.state()["state"], self.state()["exit_code"]), ("failed", 3))

    def test_a_check_that_raises_keeps_the_jobs_code(self):
        with mock.patch.object(clues, "after_job", side_effect=RuntimeError("the register\nis broken")):
            result, err = self.tracked(lambda argv=None: 0)
        self.assertEqual(result, 0)
        self.assertEqual((self.state()["state"], self.state()["exit_code"]), ("done", 0))
        self.assertEqual(err, "overgear: the check of the job's clues failed: RuntimeError: the register is broken\n")

    def test_a_sigterm_during_the_check_keeps_the_jobs_code(self):
        def stopped(path, code):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)

        with mock.patch.object(clues, "after_job", side_effect=stopped):
            result, _ = self.tracked(lambda argv=None: 0)
        self.assertIsInstance(result, SystemExit)
        self.assertEqual((self.state()["state"], self.state()["exit_code"]), ("done", 0))

    def test_a_job_file_that_is_gone_does_not_hide_the_exit_code(self):
        os.remove(self.file)
        result, err = self.tracked(lambda argv=None: 7)
        self.assertEqual(result, 7)
        self.assertIn("cannot record", err)

    def test_status_is_written_into_the_job_file_of_this_process_only(self):
        jobs.set_status("waiting for the GPU lock")
        self.assertEqual(self.state()["status"], "waiting for the GPU lock")
        jobs.set_status(None)
        self.assertIsNone(self.state()["status"])
        os.remove(self.file)
        jobs.set_status("anything")  # no file: advice, not an error
        with mock.patch.dict(os.environ):
            os.environ.pop(jobs.ENV_JOB)
            jobs.set_status("nowhere")


class EndsTest(TrackedBase):
    """What the user is told on his desktop when a job ends (`jobs.ENDS`)."""

    LOOP, BATCH, BUMP = ("nano", "improve-run", "nano", "--budget-minutes", "600"), ("b3", "batch", "run", "b3", "--here"), ("p2", "bump-run", "p2", "--model", "nano")

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(clues, "after_job")  # a process of its own, of which nothing is told
        patch.start()
        self.addCleanup(patch.stop)

    def ends(self, dossier: str, *argv: str, code: int, tell=None) -> tuple:
        """The job `argv` of `dossier`, which began at ten, ends with `code`: (what `tell` was given, each time with the state that the job's file said then; stderr)."""
        self.file = os.path.join(paths.campaign_root(), dossier, "jobs", "j1.json")
        os.makedirs(os.path.dirname(self.file), exist_ok=True)
        with open(self.file, "w", encoding="utf-8") as stream:
            json.dump({"id": "j1", "argv": argv, "state": "running", "pid": 1, "pgid": 1, "started": "2026-12-22T10:00:00+01:00", "status": None, "log": self.file[:-len("json")] + "log"}, stream)
        told = []
        with mock.patch.dict(os.environ, {jobs.ENV_JOB: self.file}), mock.patch.object(jobs.notice, "tell", side_effect=tell or (lambda *words: told.append((*words, self.state()["state"])))):
            result, err = self.tracked(lambda argv=None: code)
        self.assertEqual((result, self.state()["exit_code"]), (code, code))
        return told, err

    def test_the_end_of_a_loop_is_told_once_after_it_is_recorded(self):
        for job, text in ((self.LOOP, "La ricerca di velocità su nano è finita."), (self.BATCH, "I lavori sul codice dei motori (b3) sono finiti."),
                          (self.BUMP, "Il motore più nuovo (p2) è stato misurato.")):
            with self.subTest(job[1]):
                self.assertEqual(self.ends(*job, code=0), ([("overgear", text, "done")], ""))

    def test_a_failure_says_its_code(self):
        for job, code, text in ((self.LOOP, 1, "La ricerca di velocità su nano si è fermata per un errore (codice 1)."),
                                (self.BATCH, 1, "I lavori sul codice dei motori (b3) si sono fermati per un errore (codice 1)."),
                                (self.BATCH, batch.STOPPED_CODE, "I lavori sul codice dei motori (b3) si sono fermati prima della fine."),
                                (self.BUMP, 1, "Il passaggio al motore più nuovo (p2) si è fermato (codice 1)."),
                                (self.BUMP, batch.STOPPED_CODE, "Il passaggio al motore più nuovo (p2) si è fermato (codice 4).")):
            with self.subTest(job[1], code=code):
                self.assertEqual(self.ends(*job, code=code)[0], [("overgear", text, "failed")])

    def test_a_restart_of_the_pc_that_the_end_of_the_log_asks_for_is_in_the_notice(self):
        """Only he can do it, and nothing goes on until he does. The sentence was in the log alone, for whoever drives."""
        ended, text = "improve ended: %s\nnext: scripts/overgear improve nano\n" % supervisor.CARD_STUCK, "La ricerca di velocità su nano si è fermata per un errore (codice 1)."
        for log, code, said in (("overgear: %s 2 explorations in a row failed (improve-r1-e1: ...)\n" % improve.CARD_MAYBE_WRONG, 1, text + " " + improve.CARD_MAYBE_WRONG),
                                ("overgear: %s 2 arms in a row did not get their engine started\n" % series.CARD_MAYBE_STUCK, 1, text + " " + series.CARD_MAYBE_STUCK),
                                (ended, 0, "La ricerca di velocità su nano è finita. " + supervisor.CARD_STUCK),
                                ("overgear: launcher answered 503 card_stuck: %s\n" % supervisor.CARD_STUCK, 1, text + " " + supervisor.CARD_STUCK),
                                (ended + "improve: exploration improve-r1-e3\n" * jobs.LAST_LINES, 1, text), ("overgear: the model repeats itself\n", 1, text), (None, 1, text)):
            with self.subTest(log=log, code=code):
                path = os.path.join(paths.campaign_root(), "nano", "jobs", "j1.log")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
                if log is not None:
                    fsio.write_text(path, log)
                self.assertEqual(self.ends(*self.LOOP, code=code), ([("overgear", said, "failed" if code else "done")], ""))

    def test_a_night_that_ended_well_is_told_once(self):
        """The night tells how it ended itself, with what it did; only an error is told by its job."""
        self.assertEqual(self.ends("lab/nights/n1", "night-run", "n1", code=0), ([], ""))
        self.assertEqual(self.ends("lab/nights/n1", "night-run", "n1", code=1), ([("overgear", "Il lavoro di overgear da solo si è fermato per un errore (codice 1).", "failed")], ""))

    def test_the_repair_of_an_engine_tells_what_its_record_says(self):
        """The user pressed the button and went away: whether the model can be used again, or what they have to do, is in the sentence of the record."""
        job, record = ("lab/mend", "mend", "--here", "--", "strata-q4"), os.path.join(paths.lab_root(), "mend", "MEND.json")
        fell = [("overgear", "La riparazione di un motore si è fermata per un errore (codice 1).", "failed")]
        self.assertEqual(self.ends(*job, code=1), (fell, ""))
        for state, code, told in (("done", 0, [("overgear", "Le parole della riparazione.", "done")]), ("failed", 1, [("overgear", "Le parole della riparazione.", "failed")]), ("mending", 1, fell),
                                  ("stopped", jobs.TERM_CODE, [])):
            with self.subTest(state):
                fsio.write_json(record, {"engine": "strata-q4", "state": state, "says": "Le parole della riparazione."})
                self.assertEqual(self.ends(*job, code=code), (told, ""))

    def test_a_job_he_stopped_tells_nothing(self):
        for job in (self.LOOP, self.BATCH, self.BUMP):
            for code in (jobs.INTERRUPT_CODE, jobs.TERM_CODE, batch.PAUSED_CODE):
                with self.subTest(job[1], code=code):
                    self.assertEqual(self.ends(*job, code=code), ([], ""))

    def paused(self, at: str, *works: tuple) -> None:
        """PAUSED.json as a pause at `at` leaves it, with these works (a dossier and its words)."""
        os.makedirs(paths.lab_root(), exist_ok=True)
        fsio.write_json(os.path.join(paths.lab_root(), "PAUSED.json"), {"at": at, "works": [{"dossier": dossier, "argv": argv} for dossier, *argv in works], "batches": [], "upgrades": []})

    def test_a_job_that_a_pause_ends_tells_nothing(self):
        bump = ("lab/bumps/p2", *self.BUMP[1:])
        self.paused("2026-12-22T10:30:00+01:00", self.LOOP, bump)
        for job in (self.LOOP, bump):
            for code in (0, 1, batch.STOPPED_CODE):  # a bump whose batch was paused ends with 4
                with self.subTest(job[1], code=code):
                    self.assertEqual(self.ends(*job, code=code), ([], ""))

    def test_a_job_that_began_after_the_pause_is_told(self):
        other = (*self.LOOP[:-1], "60")
        for at, work in (("2026-12-22T10:30:00+01:00", other), ("2026-12-22T10:30:00+01:00", ("duels/nano", *self.LOOP[1:])), ("2026-12-22T09:59:00+01:00", self.LOOP)):
            with self.subTest(at=at, work=work):
                self.paused(at, work)
                self.assertEqual(len(self.ends(*self.LOOP, code=1)[0]), 1)

    def test_a_loop_that_a_power_off_stopped_is_not_called_finished(self):
        run = {"budget_minutes": 600, "spent_s": 1200.0, "finished": False, "stopped": False}
        for last, how in (({"finished": True}, "è finita"), ({"stopped": True}, "si è fermata prima della fine"), ({"spent_s": 36000.0}, "ha usato tutto il suo tempo"),
                          ({}, "si è fermata prima della fine")):  # neither, with time left: something builds the engine again and again, or the machine disturbs every measurement
            with self.subTest(last):
                os.makedirs(os.path.join(paths.campaign_root(), "nano", "improve"), exist_ok=True)
                fsio.write_json(os.path.join(paths.campaign_root(), "nano", "improve", "IMPROVE.json"), {"schema": improve.SCHEMA, "workloads": [], "rounds": [], "runs": [{**run, "finished": True}, {**run, **last}]})
                self.assertEqual(self.ends(*self.LOOP, code=0), ([("overgear", "La ricerca di velocità su nano %s." % how, "done")], ""))

    def test_a_loop_that_a_dead_card_ended_says_to_restart(self):
        """Only a restart of the PC brings back the card, or a clock limit that is missing: that is what he reads, also when the time of the loop was spent by then."""
        machine = os.path.join(os.path.dirname(self.file), "machine")
        for path, says in (("etc/firemine/gpu-stability.conf", 'LEVERS="gfxoff runpm profile clock=2500 cpu=4300"\n'), ("sys/class/drm/card1/device/device", "0x744c\n")):
            os.makedirs(os.path.join(machine, os.path.dirname(path)))
            fsio.write_text(os.path.join(machine, path), says)
        os.makedirs(os.path.join(paths.campaign_root(), "nano", "improve"))
        for why in (supervisor.CARD_STUCK, limits.sentence(machine)):
            for spent in (1200.0, 36000.0):
                with self.subTest(why, spent=spent):
                    run = {"budget_minutes": 600, "spent_s": spent, "finished": False, "stopped": False, "why": why}
                    fsio.write_json(os.path.join(paths.campaign_root(), "nano", "improve", "IMPROVE.json"), {"schema": improve.SCHEMA, "workloads": [], "rounds": [], "runs": [run]})
                    self.assertEqual(self.ends(*self.LOOP, code=0), ([("overgear", "La ricerca di velocità su nano si è fermata. %s" % why, "done")], ""))
                    log = os.path.join(paths.campaign_root(), "nano", "jobs", "j1.log")  # which ends with the same words
                    os.makedirs(os.path.dirname(log), exist_ok=True)
                    fsio.write_text(log, "improve ended: %s\n" % why)
                    self.assertEqual(self.ends(*self.LOOP, code=0)[0][0][1].lower().count("riavvia il pc"), 1)
                    os.unlink(log)

    def test_a_sentence_can_be_a_function_and_nothing_is_filled_in_after_it(self):
        with mock.patch.dict(jobs.ENDS, {"improve-run": {0: lambda folder, code: "«%s» è al 100%% di %%d (%d)" % (os.path.basename(folder), code), None: lambda folder, code: None}}):
            self.assertEqual(self.ends(*self.LOOP, code=0), ([("overgear", "«nano» è al 100% di %d (0)", "done")], ""))
            self.assertEqual(self.ends(*self.LOOP, code=1), ([], ""))

    def test_the_end_of_a_check_of_the_brain_is_told(self):
        """A check that only tried the model (`brain check`) ends with 0 too, and made nothing of it; so does one whose model is the brain no more, because somebody chose another during its exams."""
        at = "2026-12-22T10:20:00+01:00"
        for switched, why, code, text in ((at, None, 0, "Il modello scelto è il motore di overgear."), (None, None, 0, None), (at, "il cervello è stato cambiato durante le prove: adesso è old-1", 0, None),
                                          (None, "non ha usato lo strumento", 5, "Il motore di overgear resta quello di prima: il modello scelto non ha superato la prova."),
                                          (None, "il PC si è spento", 1, "La prova del motore di overgear non è stata fatta: riprova.")):
            with self.subTest(switched=switched, why=why, code=code):
                folder = os.path.join(paths.lab_root(), "brains", "r1")
                os.makedirs(folder, exist_ok=True)
                fsio.write_json(os.path.join(folder, "BRAIN.json"), {"id": "r1", "model": "nano", "switched_at": switched, "why": why})
                self.assertEqual(self.ends("lab/brains/r1", "brain-run", "r1", code=code), ([("overgear", text, "failed" if code else "done")] if text else [], ""))

    def test_an_error_of_the_runner_is_told_once(self):
        """An upgrade tells how it ended itself. Its record says `running` after its job only when the runner fell, or when another process has the upgrade: this job was refused then, and nothing fell."""
        folder, job = os.path.join(upgrade.upgrades_root(), "u1"), ("lab/upgrades/u1", "upgrade-run", "u1")
        os.makedirs(folder)
        for asked, name in (({"words": "Muse 100%", "campaign": None}, "Muse 100%"), ({"words": None, "campaign": "nano"}, "nano")):
            for state in upgrade.STATES:
                with self.subTest(name=name, state=state):
                    fsio.write_json(os.path.join(folder, "UPGRADE.json"), {"id": "u1", "state": state, "asked": asked})
                    told = [("overgear", "«%s» si è fermato per un errore del programma (codice 1): ci riprova da solo una volta." % name, "failed")] if state == "running" else []
                    self.assertEqual(self.ends(*job, code=1), (told, ""))
        fsio.write_json(os.path.join(folder, "UPGRADE.json"), {"id": "u1", "state": "running", "asked": asked})
        with upgrade.Upgrade(folder).only_one():
            self.assertEqual(self.ends(*job, code=1), ([], ""))

    def test_a_series_tells_nothing(self):
        for code in (0, 1):
            self.assertEqual(self.ends("nano", "series", "run", "nano", "s3", code=code), ([], ""))

    def test_a_notice_that_raises_changes_no_exit_code(self):
        for code in (0, 5):
            told, err = self.ends(*self.LOOP, code=code, tell=RuntimeError("the desktop\nis gone"))
            self.assertEqual((told, err), ([], "overgear: the end of the job could not be told: RuntimeError: the desktop is gone\n"))


class TwoJobsTest(JobsBase):
    """Two series jobs at once: the second waits, and its job file says so, never two arms at the same time."""

    def setUp(self):
        super().setUp()
        self.held = os.path.join(self.work, "held")  # while it is there, the engines of s1 answer nothing after their first token (`--fake-hold-file`)
        with open(self.held, "w", encoding="utf-8"):
            pass

    def make_series(self, sid: str, *extra: str) -> None:
        arm_list = [self.arm(name, "--fake-chunks", "10", *FAST, *extra) for name in ("x", "y")]
        self.create(sid, "sweep", arm_list, [{"old": ["x"], "new": ["y"], "workloads": ["w2"]}],
                    {**self.OVERRIDES, "runs": 1, "request_stall_s": fast.HANG_S})

    def series_job(self, sid: str) -> str:
        return self.submit("series", "run", "t1", sid, "--root", self.root)

    def one_holder_launcher(self) -> FakeLauncher:
        """A launcher that lets one command reserve the GPU at a time and answers 409 gpu_reserved to the others, as the real
        one does; the jobs read its address from the configuration file (FIREMINE_CONFIG)."""
        state = {"holder": None, "made": 0}
        guard = threading.Lock()

        def answer(path, n):
            with guard:
                if path == "/api/gpu/reserve":
                    if state["holder"]:
                        return 409, {"error": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: another series"}}
                    state["made"] += 1
                    state["holder"] = "r%d" % state["made"]
                    return 200, {"id": state["holder"], "expires": time.time() + 120}
                if path == "/api/gpu/release":
                    state["holder"] = None
                    return 204, None
                return 200, {"id": state["holder"], "expires": time.time() + 120}

        fake = FakeLauncher(answer)
        fake.state = state
        self.addCleanup(fake.close)
        data = read_json(self.config_file)
        data["port"] = int(fake.url.rsplit(":", 1)[1])
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        return fake

    def finish_both(self, j1: str, j2: str) -> None:
        os.remove(self.held)
        self.assertEqual(self.wait(j1)[0], 0)
        self.assertEqual(self.wait(j2)[0], 0)
        self.assertIsNone(self.job(j2)["status"])
        intervals = sorted((t["start"], t["end"]) for sid in ("s1", "s2") for t in self.progress(sid)["timing"].values())
        self.assertEqual(len(intervals), 4)
        for (_, ended), (started, _) in zip(intervals, intervals[1:]):
            self.assertLessEqual(ended, started)  # never two arms at once
        for sid in ("s1", "s2"):
            self.assertEqual(self.progress(sid)["finished"], ["x", "y"])
            self.assertTrue(os.path.exists(os.path.join(self.series_dir(sid), "RESULT.json")))

    def test_second_job_waits_for_lock(self):
        self.make_series("s1", "--fake-hold-file", self.held)  # its first arm lasts until the second job has been seen to wait
        self.make_series("s2")
        j1 = self.series_job("s1")
        self.assertTrue(self.until(lambda: "starting llama-vulkan" in self.log(j1)))  # j1 holds the lock now
        j2 = self.series_job("s2")
        self.assertTrue(self.until(lambda: "waiting for the GPU lock" in self.log(j2)))
        self.assertEqual(self.job(j2)["status"], "waiting for the GPU lock")  # no launcher: the lock alone is what it waits for
        self.assertEqual(self.job(j2)["state"], "running")
        self.finish_both(j1, j2)

    def test_second_job_asks_the_launcher_for_nothing_while_it_waits_for_the_lock(self):
        fake = self.one_holder_launcher()
        self.make_series("s1", "--fake-hold-file", self.held)
        self.make_series("s2")
        j1 = self.series_job("s1")
        self.assertTrue(self.until(lambda: "starting llama-vulkan" in self.log(j1)))  # j1 holds the reservation and the lock now
        j2 = self.series_job("s2")
        self.assertTrue(self.until(lambda: "waiting for the GPU lock" in self.log(j2)))
        self.assertEqual((self.job(j2)["status"], fake.counts["/api/gpu/reserve"]), ("waiting for the GPU lock", 1))
        self.assertNotIn("launcher", self.log(j2))
        self.assertEqual(self.job(j2)["state"], "running")
        self.assertEqual(self.progress("s1")["finished"], [])  # still in j1's first arm
        self.finish_both(j1, j2)
        self.assertIsNone(fake.state["holder"])  # every reservation granted was released
        self.assertEqual(fake.counts["/api/gpu/release"], fake.state["made"])


class KilledSeriesTest(JobsBase):
    """A series job that is killed with SIGKILL cannot stop the engine of its arm; the resume does, from what `progress.json` recorded."""

    def slow_engine_for_the_job(self) -> None:
        """The job reads FIREMINE_CONFIG: its engine takes hours to answer, so its arm is still running when the job is killed. The
        configuration of the test process stays the fast engine, so the resume does not take long."""
        directory = os.path.join(self.work, "slow-engine")
        os.makedirs(directory)
        data = read_json(self.config_file)
        data["llama"]["llama-vulkan"]["server_bin"] = fixtures.engine_wrapper(
            directory, "llama-vulkan", "llama", "--fake-chunks", "100000", "--fake-chunk-delay-s", "0.2")
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump(data, stream)

    def running(self):
        try:
            return self.progress()["running"]
        except FileNotFoundError:
            return None

    def start_slow_series_job(self) -> tuple:
        """A series job whose first arm is running: (job id, the entry of `progress.json` that names its engine)."""
        self.slow_engine_for_the_job()
        self.create()
        job = self.submit("series", "run", "t1", "s1", "--root", self.root)
        self.assertTrue(self.until(self.running), self.log(job))  # an arm has started: its engine is named in progress.json
        entry = self.running()
        self.assertEqual(sorted(entry), ["arm", "pgid", "start_ticks"])
        self.assertEqual(entry["arm"], "A1")
        self.addCleanup(self.kill_engine, entry)  # whatever the test finds, no engine stays behind
        return job, entry

    def test_a_second_resume_while_the_job_runs_is_refused_and_leaves_its_engine_alone(self):
        job, entry = self.start_slow_series_job()
        with self.assertRaisesRegex(series.SeriesError, "series s1 is being run by another process"):
            self.resume_series()
        with self.assertRaisesRegex(series.SeriesError, "series s1 is being run by another process"):
            self.run_series()
        self.assertEqual(self.job(job)["state"], "running")
        self.assertTrue(gate.alive(self.job(job)["pgid"]))
        self.assertTrue(gate.alive(entry["pgid"]))  # the engine of the live run was not taken for a leftover
        self.assertEqual(gate.start_ticks(entry["pgid"]), entry["start_ticks"])
        self.assertEqual(self.progress()["running"], entry)
        self.assertNotIn("leftover", self.diario())

    def test_resume_stops_the_engine_of_an_overgear_killed_by_sigkill(self):
        job, entry = self.start_slow_series_job()
        job_pgid = self.job(job)["pgid"]
        os.killpg(job_pgid, signal.SIGKILL)  # the lock of the series goes with the process
        # not `gate.alive`: a multi-threaded process looks dead (a zombie leader) while another of its threads is still exiting, and the series lock is released
        # only when the last one has: the test process reaps the job (`jobs.submit`) after every thread of it is gone
        self.assertTrue(self.until(lambda: not os.path.exists("/proc/%d" % job_pgid)))
        self.assertTrue(gate.alive(entry["pgid"]))  # the engine leads a session of its own: it outlived its overgear
        self.assertEqual(gate.start_ticks(entry["pgid"]), entry["start_ticks"])
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "arms", "A1", "arm.json")))  # no result: only the entry knows it

        self.resume_series()

        self.assertTrue(self.until(lambda: not gate.alive(entry["pgid"])), "the engine of the killed run still runs")
        self.assertIn("leftover A1: stopped", self.diario())
        self.assertIn("leftover A1: stopped", self.notes)
        self.assertIsNone(self.progress()["running"])
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])  # and the series went on to its end

    def kill_engine(self, entry: dict) -> None:
        """SIGKILL to the recorded group, unless its id has been used again by another process since."""
        if gate.start_ticks(entry["pgid"]) == entry["start_ticks"]:
            try:
                os.killpg(entry["pgid"], signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


class CommandLineTest(JobsBase):
    def cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def kill_all(self):
        for job_id in Campaign.open(os.path.dirname(self.c.dir), "t1").state["jobs"]:
            self.kill(job_id)

    def test_run_detaches_any_overgear_command_and_prints_the_wait_command(self):
        self.addCleanup(self.kill_all)
        code, out, err = self.cli("run", "t1", "--", "selftest-sleep", "0.1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("job j1 started", out)
        self.assertEqual(out.splitlines()[-1], "next: scripts/overgear wait t1 j1")  # the last line of a command is its next command
        self.assertEqual(self.job("j1")["argv"], ["selftest-sleep", "0.1"])

    def test_the_options_of_the_command_are_the_commands_own(self):
        self.addCleanup(self.kill_all)
        self.cli("run", "t1", "--", "selftest-sleep", "0.1", "--exit-code", "2")
        self.assertEqual(self.job("j1")["argv"], ["selftest-sleep", "0.1", "--exit-code", "2"])
        self.assertEqual(self.cli("wait", "t1", "j1", "--max-minutes", MINUTES)[0], 2)

    def test_wait_returns_the_exit_code_of_the_job_and_124_on_timeout(self):
        self.addCleanup(self.kill_all)
        self.cli("run", "t1", "--", "selftest-sleep", LONG)
        self.assertTrue(self.until(lambda: "sleeping" in self.log("j1")))  # it runs under `jobs.tracked` by now, which records its end
        code, out, err = self.cli("wait", "t1", "j1", "--max-minutes", "0.01")
        self.assertEqual((code, err), (124, ""))
        self.assertIn("still running", out)
        os.killpg(self.job("j1")["pgid"], signal.SIGTERM)
        self.assertEqual(self.cli("wait", "t1", "j1", "--max-minutes", MINUTES)[0], 143)

    def test_a_command_overgear_does_not_have_starts_no_job(self):
        code, out, err = self.cli("run", "t1", "--", "frobnicate", "x")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"unknown command 'frobnicate'")
        self.assertEqual(Campaign.open(os.path.dirname(self.c.dir), "t1").state["jobs"], [])
        code, out, err = self.cli("run", "t1")
        self.assertEqual(code, 1)
        self.assertIn("no command", err)

    def test_errors_are_one_line_and_code_1(self):
        code, out, err = self.cli("wait", "t1", "j9")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no job 'j9'.*\n$")
        code, out, err = self.cli("run", "nocampaign", "--", "selftest-sleep", "1")
        self.assertEqual(code, 1)
        self.assertIn("nocampaign", err)

    def test_the_test_command_is_not_in_the_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["--help"])
        self.assertNotIn("selftest", out.getvalue())
        self.assertIn("selftest-sleep", cli.COMMANDS)


class MainModuleTest(unittest.TestCase):
    def test_python_dash_m_overgear_is_what_a_job_runs(self):
        import subprocess

        with tempfile.TemporaryDirectory() as scratch:
            job_file = os.path.join(scratch, "j1.json")
            with open(job_file, "w", encoding="utf-8") as stream:
                json.dump({"id": "j1", "state": "running"}, stream)
            repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            done = subprocess.run([sys.executable, "-m", "overgear", "selftest-sleep", "0", "--exit-code", "4"], cwd=repo,
                                  env={**os.environ, jobs.ENV_JOB: job_file}, capture_output=True, text=True, timeout=fast.HANG_S)
            self.assertEqual(done.returncode, 4, done.stderr)
            state = read_json(job_file)
        self.assertEqual((state["state"], state["exit_code"]), ("failed", 4))


if __name__ == "__main__":
    unittest.main()
