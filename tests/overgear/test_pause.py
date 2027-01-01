"""Tests of `overgear pause` and `overgear resume`: whatever runs is written down, stopped in the way of its kind, and taken up again with the same words.

The jobs are real processes, started by `jobs.submit` in a temporary campaign root. Most of them only play the command whose words they have (`Presses.play`): what a press does to a job depends on its
words, its dossier and who holds the lab, not on what an engine does meanwhile. The launcher is one that nobody answers for, or a fake one. A press is the command itself, and what is looked at is its exit
code and its last line, which are what the user's page shows. No test counts seconds: a wait ends with the event (`fast.until`).
"""

from __future__ import annotations

import contextlib
import glob
import io
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import types
from datetime import datetime, timedelta
from unittest import mock

from overgear import again, batch, campaign, cli, find, fsio, gate, jobs, night, paths, pause, powerlog, trees, upgrade
from overgear.campaign import Campaign

from . import fast, test_batch, test_jobs
from .test_jobs import LONG
from .test_launcher import FakeLauncher
from .test_series import FAST, read_json

STOPPED = "overgear è fermo: la scheda video è libera."
INSTALLS = "overgear finisce l'installazione in corso, poi si ferma."
NOTHING_RUNS = "Nessun lavoro di overgear è in corso."
NOTHING_LEFT = "Non c'è niente da riprendere."
INSTALLING = "è in corso l'installazione di un motore: riprova quando è finita"

# What runs in place of `python3 -m overgear <words>` when a test plays a command: a job like any (`jobs.tracked`: SIGTERM unwinds it, its end is in its file) that does what the test says.
ACTOR = """#!%s
import os, signal, sys, time

from firemine import config
from overgear import batch, jobs


def main(argv=None):
    print("under way", flush=True)
%s
    return 0


sys.exit(jobs.tracked(main))
"""

# The job of an upgrade: the real runner and its real hands, on the record in the second folder. The repository of its commands is the first, and the phases of its campaign are the lines of the test.
RUNNER = """from overgear import campaign, paths, trees, upgrade
trees.REPO_ROOT, upgrade.POLL_S, upgrade.Runner._limits = %r, %r, lambda runner: "Tutto pronto"


def phases(runner):
%s


upgrade.Runner._phases = phases
return batch.PAUSED_CODE if upgrade.Runner(%r, config.load(), upgrade.Hands(print), print).run()["state"] == "paused" else 0"""
# A command of an upgrade: it says in a file that it has begun, and then how it ended.
CHILD = """#!/bin/sh
trap 'echo cut > %(says)s; exit 143' TERM
echo begun > %(says)s
%(does)s
echo ended > %(says)s
"""
FOR_EVER = "while :; do sleep 0.05; done"
WAITS_FOR = "for look in $(seq 600); do kill -0 %d 2>/dev/null || break; sleep 0.05; done\nkill -0 %d 2>/dev/null && exit 1"  # the end of a process, half a minute at most


class Presses:
    """For a test case that has a campaign root of its own: jobs that play others, the two commands, and what they leave."""

    until = staticmethod(fast.until)

    def setUp(self):
        super().setUp()
        stage = tempfile.TemporaryDirectory()
        self.addCleanup(stage.cleanup)
        self.actors = (os.path.join(stage.name, "actor-%d" % number) for number in itertools.count(1))
        self.replace(pause, "POLL_S", 0.05)
        self.addCleanup(self.kill_all)

    def kill_all(self) -> None:
        """No job outlives its test: SIGTERM, then SIGKILL, to each that still is the process that its file names, once it is in its scope: a job that is ended while systemd makes that leaves an empty one behind."""
        for path in paths.job_files():
            job = read_json(path)
            for signum, seconds in ((signal.SIGTERM, 20), (signal.SIGKILL, fast.HANG_S)):
                if job["pid"] and gate.alive(job["pid"]) and gate.start_ticks(job["pid"]) == job["pid_start"]:
                    self.until(lambda: self.in_its_scope(job), 20)
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(job["pgid"], signum)
                    self.until(lambda: not gate.alive(job["pid"]), seconds)

    def in_its_scope(self, job: dict) -> bool:
        """Whether the process of the job is in the scope that was asked for it; also when it has ended, or none was asked for."""
        try:
            with open("/proc/%d/cgroup" % job["pid"], encoding="utf-8") as stream:
                return not job["scope"] or job["scope"] in stream.read()
        except OSError:
            return True

    def folder(self, dossier: str) -> str:
        return os.path.join(paths.campaign_root(), dossier)

    def job_path(self, dossier: str, job_id: str) -> str:
        return os.path.join(self.folder(dossier), "jobs", job_id + ".json")

    def words(self, dossier: str) -> list:
        """The words of every job of the dossier, the oldest first."""
        return [read_json(path)["argv"] for path in sorted(glob.glob(self.job_path(dossier, "j*")))]

    def ended(self, path: str) -> tuple:
        job = read_json(path)
        return job["state"], job.get("exit_code")

    def play(self, dossier: str, *argv: str, does: str = "time.sleep(%s)" % LONG) -> str:
        """The file of a job `argv` of the dossier, once it is under way. Its process does `does` (the lines of a function, whose value is the exit code) and not the command."""
        actor = next(self.actors)
        with open(actor, "w", encoding="utf-8") as stream:
            stream.write(ACTOR % (sys.executable, textwrap.indent(does, "    ")))
        os.chmod(actor, 0o755)
        folder = self.folder(dossier)
        holder = Campaign.open(*os.path.split(folder)) if os.path.exists(os.path.join(folder, "stato.json")) else find.Find(folder, os.path.basename(folder))
        with mock.patch.object(sys, "executable", actor):
            path = self.job_path(dossier, jobs.submit(holder, list(argv)))
        self.assertTrue(self.until(lambda: os.path.getsize(read_json(path)["log"])))
        return path

    def press(self, command: str) -> tuple:
        """(the exit code of the command, the last line that it printed): what the page shows of a press."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main([command])
        return code, out.getvalue().splitlines()[-1]

    def record(self) -> dict | None:
        """PAUSED.json, None when there is none."""
        path = os.path.join(paths.lab_root(), "PAUSED.json")
        return read_json(path) if os.path.exists(path) else None

    def write_record(self, works=(), batches=(), upgrades=(), at: str = "2026-01-01T09:00:00+01:00") -> None:
        """A record of a pause that is long past: every job of the test began after it."""
        os.makedirs(paths.lab_root(), exist_ok=True)
        fsio.write_json(os.path.join(paths.lab_root(), "PAUSED.json"),
                        {"at": at, "works": [{"dossier": dossier, "argv": list(argv)} for dossier, argv in works], "batches": list(batches), "upgrades": list(upgrades)})

    def replace(self, target, name: str, value):
        """Put `value` in the place of an attribute until the end of the test, and return it."""
        patch = mock.patch.object(target, name, value)
        patch.start()
        self.addCleanup(patch.stop)
        return value

    def begins_during_the_first_look(self, begin) -> None:
        """Leave the file of a job that says `running` for a process that is gone, for which the look that meets it waits (`jobs.LOST_GRACE_S`), and call `begin` in that time."""
        path = self.job_path("duels/nano2", "j1")
        os.makedirs(os.path.dirname(path))
        fsio.write_json(path, {"id": "j1", "argv": ["duel-run", "nano2"], "pid": 999999999, "pid_start": 1, "pgid": 999999999, "scope": None, "boot_id": "the boot before", "state": "running",
                               "started": "2026-12-18T17:42:51+01:00", "log": "", "status": None})
        real = jobs._lost

        def lost(path, job):
            begin()
            return real(path, job)

        self.replace(jobs, "_lost", lost)

    def limits(self, stop_s: float, scope_s: float) -> mock.Mock:
        """Short limits for a work that does not stop; the mock that takes the place of the stop of a scope, for which a test starts no `systemctl`."""
        self.replace(pause, "STOP_S", stop_s)
        self.replace(pause, "SCOPE_S", scope_s)
        return self.replace(jobs, "_stop_scope", mock.Mock())


class PauseTest(Presses, test_jobs.JobsBase):
    SLEEP = ("selftest-sleep", LONG)

    def works(self) -> list:
        """The works of PAUSED.json, as (dossier, words)."""
        return [(work["dossier"], tuple(work["argv"])) for work in self.record()["works"]]

    def process(self) -> subprocess.Popen:
        """A process that is no job, and ends by itself, with 0, when its standard input is closed."""
        child = subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(child.wait)
        self.addCleanup(child.stdin.close)
        return child

    def pause_beside(self, ends) -> tuple:
        """(the exit code, what was said) of a pause beside an installation, which `ends` finishes a second after the pause has said that it waits for it."""
        said = []

        def note(text):
            said.append(text)
            if text == INSTALLS:
                timer = threading.Timer(1.0, ends)
                timer.start()
                self.addCleanup(timer.join)

        return pause.pause(self.cfg, note), said

    def launcher(self, reservation: dict) -> None:
        """A launcher whose status says this reservation, where the commands look for it."""
        fake = FakeLauncher(lambda path, n: (200, {"gpu_reservation": reservation}))
        self.addCleanup(fake.close)
        fsio.write_json(self.config_file, {**read_json(self.config_file), "port": int(fake.url.rsplit(":", 1)[1])})

    # ---- what is stopped, and what goes on

    def test_pause_stops_a_running_job_and_resume_starts_it_again(self):
        first = self.play("t1", *self.SLEEP)
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual(self.ended(first), ("failed", 143))
        record = self.record()
        self.assertEqual(record, {"at": record["at"], "works": [{"dossier": "t1", "argv": list(self.SLEEP)}], "batches": [], "upgrades": []})
        self.assertLessEqual(datetime.fromisoformat(read_json(first)["started"]), datetime.fromisoformat(record["at"]))
        self.assertEqual(self.press("resume"), (0, "overgear riprende: 1 lavoro."))
        self.assertEqual(self.words("t1"), [list(self.SLEEP)] * 2)
        self.assertEqual(self.job("j2")["state"], "running")
        self.assertIsNone(self.record())

    def test_a_series_that_had_begun_is_resumed_not_run(self):
        held = os.path.join(self.work, "held")  # while it is there, the engine answers nothing after its first token
        with open(held, "w", encoding="utf-8"):
            pass
        self.create("s1", "sweep", [self.arm(name, "--fake-chunks", "10", *FAST, "--fake-hold-file", held) for name in ("x", "y")], [{"old": ["x"], "new": ["y"], "workloads": ["w2"]}],
                    {**self.OVERRIDES, "runs": 1, "request_stall_s": fast.HANG_S})
        first = self.submit("series", "run", "t1", "s1", "--root", self.root)
        self.assertTrue(self.until(lambda: os.path.exists(os.path.join(self.series_dir(), "progress.json")) and self.progress()["running"]), self.log(first))
        not_begun = ("series", "run", "t1", "s2")
        self.play("t1", *not_begun)
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertIsNone(self.progress()["running"])  # the engine of its arm is stopped too
        os.remove(held)
        self.assertEqual(self.press("resume"), (0, "overgear riprende: 2 lavori."))  # both: they ran side by side
        self.assertEqual(self.words("t1")[2:], [["series", "resume", "t1", "s1", "--root", self.root], list(not_begun)])
        code, out = self.wait("j3")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.progress()["finished"], ["x", "y"])

    def test_a_job_of_every_place_is_taken_up(self):
        places = ["t1", "duels/nano2", *("lab/%s/x1" % kind for kind in ("batches", "bumps", "finds", "upgrades", "brains"))]
        for place in places:
            self.play(place, *self.SLEEP)
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual(sorted(self.works()), sorted((place, self.SLEEP) for place in places))
        self.assertEqual({self.ended(path) for path in paths.job_files()}, {("failed", 143)})
        self.assertEqual(self.press("resume"), (0, "overgear riprende: 7 lavori."))
        for place in places:
            self.assertEqual((self.words(place), read_json(self.job_path(place, "j2"))["state"]), ([list(self.SLEEP)] * 2, "running"), place)

    def test_a_job_that_goes_on_is_its_campaigns_running_job(self):
        self.play("t1", *self.SLEEP)
        self.press("pause")
        found = Campaign.open(paths.campaign_root(), "t1")
        self.assertIsNone(found.running_job())
        self.assertEqual(found.next_step(), campaign.STOPPED.format(at=self.record()["at"]))
        self.press("resume")
        found = Campaign.open(paths.campaign_root(), "t1")
        self.assertEqual((found.running_job(), found.next_step()), ("j2", "scripts/overgear intake t1"))

    def test_a_job_that_begins_while_he_waits_is_stopped_too(self):
        adopter = self.adopter()
        path, every, began = self.play("t1", *self.SLEEP), paths.job_files, threading.Event()

        def ends():
            began.set()
            adopter.stdin.close()

        with mock.patch.object(paths, "job_files", lambda: every() if began.is_set() else []):  # its file is not there yet
            self.assertEqual(self.pause_beside(ends), (0, [INSTALLS, STOPPED]))
        self.assertEqual((self.ended(path), self.works()), (("failed", 143), [("t1", self.SLEEP)]))

    def test_a_job_that_begins_during_a_slow_look_is_stopped_too(self):
        self.begins_during_the_first_look(lambda: self.play("t1", *self.SLEEP))
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.ended(self.job_path("t1", "j1")), self.works()), (("failed", 143), [("t1", self.SLEEP)]))

    def test_a_job_that_finished_before_its_signal_is_not_started_again(self):
        path = self.play("t1", *self.SLEEP, does="time.sleep(1)")
        self.play("duels/nano2", *self.SLEEP)
        real = os.killpg

        def late(pgid, signum):
            if pgid == read_json(path)["pgid"]:
                self.until(lambda: not os.path.exists("/proc/%d" % pgid))
            real(pgid, signum)  # for the first there is no process any more: ProcessLookupError

        with mock.patch.object(os, "killpg", late):
            self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.ended(path), self.works()), (("done", 0), [("duels/nano2", self.SLEEP)]))

    def test_nothing_running_says_so_and_writes_no_record(self):
        for batches in (False, True):
            with self.subTest(batches=batches):
                if batches:
                    os.makedirs(batch.batch_root())
                self.assertEqual(self.press("pause"), (0, NOTHING_RUNS))
                self.assertIsNone(self.record())
                self.assertEqual(os.path.exists(batch.batch_root()), batches)
        self.assertEqual(self.press("resume"), (0, NOTHING_LEFT))

    def test_a_job_file_that_says_running_with_a_dead_process_is_no_work(self):
        gone, other = self.process(), self.process()
        os.makedirs(os.path.dirname(self.job_path("t1", "j1")))
        for job_id, process, boot in (("j1", gone, powerlog.boot_id()), ("j2", other, "the boot before")):  # after a restart the pid can be another program's
            fsio.write_json(self.job_path("t1", job_id), {"id": job_id, "argv": list(self.SLEEP), "pid": process.pid, "pid_start": gate.start_ticks(process.pid), "pgid": process.pid, "scope": None, "boot_id": boot,
                                                          "state": "running", "started": "2026-12-22T09:00:00+01:00", "log": "", "status": None})
        gone.stdin.close()
        gone.wait()
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to a process that is no job")):
            self.assertEqual(self.press("pause"), (0, NOTHING_RUNS))
        self.assertIsNone(self.record())

    def test_the_job_that_is_the_command_itself_is_left_alone(self):
        path = self.play("t1", "pause", does="from overgear import pause\nreturn pause.pause(config.load(), print)")
        self.assertTrue(self.until(lambda: read_json(path)["state"] != "running"))
        self.assertEqual((self.ended(path), self.log("j1").splitlines()[-1]), (("done", 0), NOTHING_RUNS))

    # ---- what is finished and never cut

    def adopter(self) -> subprocess.Popen:
        """The process that adopts for the campaign t1, as the file of the adoption names it: a command that somebody typed, and no job."""
        adopter = self.process()
        os.makedirs(os.path.join(self.c.dir, "adopt"))
        fsio.write_json(os.path.join(self.c.dir, campaign.ADOPTING_FILE), {"pid": adopter.pid, "pid_start": gate.start_ticks(adopter.pid)})
        return adopter

    def test_an_adoption_is_waited_for_and_never_signalled(self):
        stopped = self.limits(0.2, 0.2)
        adopter = self.adopter()
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to what adopts")):
            self.assertEqual(self.pause_beside(adopter.stdin.close), (0, [INSTALLS, STOPPED]))
        self.assertEqual(adopter.poll(), 0)  # it had ended, by itself
        stopped.assert_not_called()
        self.assertIsNone(self.record())  # it is finished: there is nothing to take up again

    def test_each_command_that_adopts_is_finished(self):
        stopped = self.limits(0.2, 0.2)
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to what adopts")):
            for argv in (("adopt", "t1", "--arm", "a.json"), ("bump", "adopt", "p3"), ("bump", "commit", "p3"), ("bump", "undo", "p3"), ("arch", "land", "a1")):
                with self.subTest(argv):
                    job, said = self.play("t1", *argv, does="time.sleep(1)"), []
                    self.assertEqual((pause.pause(self.cfg, said.append), said, self.ended(job)), (0, [INSTALLS, STOPPED], ("done", 0)))
        stopped.assert_not_called()
        self.assertIsNone(self.record())

    def test_the_repair_of_an_engine_is_stopped_and_goes_on(self):
        """It holds the lab as an adoption does, but nothing of the engine changes before its end, so it is cut like any other work."""
        words = ("mend", "--here", "--", "strata-q4")
        repair = self.play("lab/mend", *words, does="with batch.hold_lab('the repair of strata-q4', AssertionError):\n    print('has it', flush=True)\n    time.sleep(%s)" % LONG)
        self.assertTrue(self.until(lambda: pause._holder() == "the repair of strata-q4"))
        said = []
        self.assertEqual((pause.pause(self.cfg, said.append), said, self.ended(repair)), (0, [STOPPED], ("failed", 143)))
        self.assertEqual(self.works(), [("lab/mend", words)])
        self.assertEqual(self.press("resume"), (0, "overgear riprende: 1 lavoro."))
        self.assertEqual(self.words("lab/mend"), [list(words)] * 2)

    def test_a_holder_that_is_no_batch_is_waited_for(self):
        for holder in ("the adoption of bump p3", "the repair of strata-q4"):  # the second one typed at a terminal, which is no job
            with self.subTest(holder):
                self.assert_waited_for(holder)

    def assert_waited_for(self, holder: str) -> None:
        held, over = threading.Event(), threading.Event()

        def adopt():
            with batch.hold_lab(holder, AssertionError):
                held.set()
                over.wait(fast.HANG_S)

        thread = threading.Thread(target=adopt)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(over.set)
        self.assertTrue(held.wait(fast.HANG_S))
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to what adopts")):
            self.assertEqual(self.pause_beside(over.set), (0, [INSTALLS, STOPPED]))
        self.assertEqual(os.listdir(batch.batch_root()), [batch.RUN_LOCK])  # no PAUSE file
        self.assertIsNone(self.record())

    # ---- what does not go as it should

    def test_a_pause_that_was_killed_can_still_be_resumed(self):
        works = [("t1", ("selftest-sleep", str(seconds))) for seconds in (3600, 3601)]
        first, second = (self.play(dossier, *argv) for dossier, argv in works)
        real, signalled = os.killpg, []

        def killpg(pgid, signum):
            if signalled:
                raise KeyboardInterrupt
            signalled.append(pgid)
            real(pgid, signum)

        with mock.patch.object(os, "killpg", killpg), self.assertRaises(KeyboardInterrupt):
            pause.pause(self.cfg, print)
        self.assertEqual((signalled, self.works()), ([read_json(first)["pgid"]], works))  # the oldest first
        self.assertTrue(self.until(lambda: read_json(first)["state"] == "failed"))
        self.assertEqual(self.ended(second), ("running", None))
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.ended(second), self.works()), (("failed", 143), works))
        self.assertEqual(self.press("resume"), (0, "overgear riprende: 2 lavori."))

    def deaf(self) -> str:
        """The file of a job that goes on through a SIGTERM."""
        path = self.play("t1", *self.SLEEP, does="signal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('deaf', flush=True)\ntime.sleep(%s)" % LONG)
        self.addCleanup(os.killpg, read_json(path)["pgid"], signal.SIGKILL)
        self.assertTrue(self.until(lambda: "deaf" in self.log("j1")))
        return path

    def test_a_work_that_does_not_stop_loses_its_scope_and_is_then_said(self):
        path, stopped = self.deaf(), self.limits(0.2, 0.2)
        self.assertEqual(self.press("pause"), (1, "overgear: t1 non si è fermato in due minuti: premi di nuovo Ferma"))
        self.assertEqual([call.args[0]["scope"] for call in stopped.call_args_list], [read_json(path)["scope"]])
        self.assertEqual(self.works(), [("t1", self.SLEEP)])  # the next press, or `resume`, knows it

    def test_what_has_ended_is_not_late(self):
        press, long_ago = pause._Press(self.cfg, print), time.monotonic() - 3600
        press.asked = {self.job_path("t1", "j1"): long_ago, "b1": long_ago}
        press._late({}, None, False)  # an installation took the hour: no error for what had ended meanwhile

    def test_an_installation_is_waited_for_although_a_work_does_not_stop(self):
        self.deaf()
        self.limits(0.2, 0.2)
        adopter = self.adopter()
        with self.assertRaisesRegex(pause.PauseError, "^t1 non si è fermato in due minuti"):
            self.pause_beside(adopter.stdin.close)
        self.assertEqual(adopter.poll(), 0)  # the error came after it

    def test_a_command_started_by_hand_is_said(self):
        self.launcher({"by": "overgear", "reason": "series s5 of t1", "since": 1.0, "expires": 2.0})
        said = (1, "overgear: la scheda video è ancora usata da un comando avviato a mano (series s5 of t1): fermalo nella finestra da cui è partito")
        self.assertEqual(self.press("pause"), said)  # no job runs: it is the only thing that he can be told
        self.assertIsNone(self.record())
        path = self.play("t1", *self.SLEEP)
        self.assertEqual((self.press("pause"), self.ended(path), self.works()), (said, ("failed", 143), [("t1", self.SLEEP)]))
        self.launcher({"by": "media", "reason": "a picture", "since": 1.0, "expires": 2.0})
        self.assertEqual(self.press("pause"), (0, NOTHING_RUNS))

    def test_resume_skips_what_runs_already(self):
        self.play("t1", "series", "resume", "t1", "s1")
        os.makedirs(self.series_dir())
        fsio.write_json(os.path.join(self.series_dir(), "progress.json"), {})
        for argv in (("series", "resume", "t1", "s1"), ("series", "run", "t1", "s1")):
            with self.subTest(argv):
                self.write_record([("t1", argv)])
                self.assertEqual(self.press("resume"), (0, NOTHING_LEFT))
                self.assertIsNone(self.record())
        self.write_record([("t1", self.SLEEP)])
        self.assertEqual(self.press("resume"), (1, "overgear: t1 non è ripartito: un altro suo lavoro è in corso (j1)"))
        self.assertEqual((self.works(), len(self.words("t1"))), ([("t1", self.SLEEP)], 1))

    def test_what_is_still_stopping_is_not_taken_for_running(self):
        works = [("t1", self.SLEEP), ("t1", ("selftest-sleep", "3601")), ("duels/nano2", self.SLEEP)]
        for dossier, argv in works:
            self.play(dossier, *argv)
        with mock.patch.object(os, "killpg", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            pause.pause(self.cfg, print)  # a press that is killed: what it named may be on its way to the end
        before = self.record()
        self.assertEqual(self.press("resume"), (1, "overgear: t1 non è ripartito: si sta ancora fermando; nano2 non è ripartito: si sta ancora fermando"))
        self.assertEqual(({name: value for name, value in self.record().items() if name != "resumed"}, self.works(), len(self.words("t1"))), (before, works, 2))
        self.assertEqual((self.press("pause"), self.press("resume")), ((0, STOPPED), (0, "overgear riprende: 3 lavori.")))

    def test_what_does_not_start_again_stays_in_the_record(self):
        gone = ("duels/nano2", self.SLEEP)
        self.write_record([gone, ("t1", self.SLEEP)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(cli.main(["resume"]), 1)
        self.assertEqual(out.getvalue().splitlines(), ["overgear riprende: 1 lavoro.", "overgear: nano2 non è ripartito: la sua cartella non c'è più"])
        self.assertEqual((self.works(), self.words("t1")), ([gone], [list(self.SLEEP)]))
        self.assertFalse(os.path.exists(self.folder("duels/nano2")))
        os.makedirs(self.folder("duels/nano2"))
        with mock.patch.object(jobs.subprocess, "Popen", side_effect=OSError("no memory")):
            self.assertRegex("%d %s" % self.press("resume"), "^1 overgear: nano2 non è ripartito: errore del programma .*no memory")
        self.assertEqual(self.works(), [gone])
        self.assertEqual((self.press("resume"), self.record()), ((0, "overgear riprende: 1 lavoro."), None))

    def test_a_work_that_never_starts_again_does_not_end_the_nights(self):
        """What is left after `Continua` says so, and `night` works beside it; a new pause is one again, whatever is left there."""
        self.replace(upgrade, "missing_limits", lambda: [])
        self.write_record([("duels/nano2", self.SLEEP)])
        self.assertRaisesRegex(night.NightError, "overgear is paused", night.refuse, self.cfg)
        self.assertEqual(self.press("resume"), (1, "overgear: nano2 non è ripartito: la sua cartella non c'è più"))
        self.assertTrue(self.record()["resumed"])
        night.refuse(self.cfg)
        self.press("pause")
        self.assertNotIn("resumed", self.record())
        self.assertGreater(self.record()["at"], "2026-01-01T09:00:00+01:00")
        self.assertRaisesRegex(night.NightError, "overgear is paused", night.refuse, self.cfg)

    def test_one_press_at_a_time(self):
        self.play("t1", *self.SLEEP)
        with pause.only_one():
            for command in ("pause", "resume"):
                self.assertEqual(self.press(command), (1, "overgear: overgear si sta già fermando o riprendendo"))
        self.assertEqual((self.job("j1")["state"], self.record()), ("running", None))

    def test_pause_and_resume_are_refused_to_the_executor(self):
        self.play("t1", *self.SLEEP)
        self.write_record([("t1", ("numerics-run", "t1"))])
        before = self.record()
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for command in ("pause", "resume"):
                code, line = self.press(command)
                self.assertEqual(code, 1)
                self.assertIn("the executor of `exec` may not run it", line)
        self.assertEqual((self.job("j1")["state"], len(self.words("t1")), self.record()), ("running", 1, before))


class PauseOfAnUpgradeTest(Presses, test_jobs.JobsBase):
    """An upgrade is asked before anything else, as `upgrade --pause` asks it: its runner ends what works for it by its kind, and `upgrade --resume` starts the runner alone."""

    def setUp(self):
        super().setUp()
        self.repo, self.says = os.path.join(self.work, "repo"), os.path.join(self.work, "child")
        os.makedirs(os.path.join(self.repo, "scripts"))

    def upgrade(self, state: str | None = None) -> upgrade.Upgrade:
        """An upgrade that takes up the campaign t1; in the state `state` it has no runner."""
        made = upgrade.make({"campaign": "t1"})
        if state:
            made.write({**made.read(), "state": state, "waits_for": "Aspetto che esca un motore." if state == "waits" else None})
        return made

    def runs(self, made: upgrade.Upgrade, phases: str, look_s: float = 0.05) -> str:
        """The file of the job of an upgrade, whose runner is the real one and has `phases` (lines of a function of `runner`) for its campaign."""
        return self.play(os.path.join("lab", "upgrades", made.state["slug"]), "upgrade-run", made.state["slug"], does=RUNNER % (self.repo, look_s, textwrap.indent(phases, "    "), made.dir))

    def command(self, does: str) -> str:
        """What any command of an upgrade is from now on, a process that does `does` (lines of a shell); its path."""
        path = os.path.join(self.repo, "scripts", "overgear")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(CHILD % {"says": self.says, "does": does})
        os.chmod(path, 0o755)
        return path

    def working(self, *argv: str, does: str = FOR_EVER) -> tuple:
        """(an upgrade, the file of its job) once its command `argv`, which does `does`, is under way."""
        made = self.upgrade()
        self.command(does)
        job = self.runs(made, "return runner._done(%r) is None" % (list(argv),))
        self.assertTrue(self.until(lambda: self.child_says() and made.read()["child"]), self.log_of(job))
        return made, job

    def left_behind(self, *argv: str, does: str = FOR_EVER) -> upgrade.Upgrade:
        """An upgrade whose runner is gone, and whose command `argv` is not."""
        child = subprocess.Popen([self.command(does)], start_new_session=True)
        self.addCleanup(lambda: (child.kill(), child.wait()))
        self.assertTrue(self.until(lambda: self.child_says()))
        made = self.upgrade()
        made.write({**made.read(), "child": {"argv": list(argv), "pgid": child.pid, "start_ticks": gate.start_ticks(child.pid), "job": None}})
        return made

    def child_says(self) -> str:
        with contextlib.suppress(FileNotFoundError), open(self.says, encoding="utf-8") as stream:
            return stream.read().strip()
        return ""

    def log_of(self, path: str) -> str:
        with open(read_json(path)["log"], encoding="utf-8") as stream:
            return stream.read()

    def clock(self, step_s: float, runs=lambda: True) -> list:
        """Give the pause a clock of its own, on which `step_s` go by between two looks while `runs()`: no test counts the seconds of a busy machine. The list has the time that it is."""
        now = [1000.0]

        def sleep(seconds: float) -> None:
            time.sleep(seconds)
            now[0] += step_s if runs() else 0.0

        self.replace(pause, "time", types.SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
        return now

    def resumed(self) -> tuple:
        """(what the page shows of a `resume`, the jobs that it started for what PAUSED.json names, which do not run here). What it does last would take such an upgrade for one that was cut: test_again.py has that."""
        with mock.patch.object(jobs, "submit", return_value="j9") as submit, mock.patch.object(again, "go_on", return_value=0):
            return self.press("resume"), [(call.args[0].state["slug"], call.args[1]) for call in submit.call_args_list]

    # ---- pause

    def test_an_upgrade_is_paused_through_its_own_command(self):
        """`pause` sends it no signal: a command that a signal cuts at the wrong moment is not ended by its kind. `resume` starts its runner again, as `upgrade --resume` does."""
        made, job = self.working("quality", "t1")
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to an upgrade, or to its child")):
            self.assertEqual(self.press("pause"), (0, STOPPED), self.log_of(job))
        self.assertEqual((self.ended(job), self.child_says(), made.read()["state"]), (("failed", batch.PAUSED_CODE), "cut", "paused"))
        record = self.record()
        self.assertEqual(record, {"at": record["at"], "works": [], "batches": [], "upgrades": ["u1"]})
        self.assertEqual(self.resumed(), ((0, "overgear riprende: 1 lavoro."), [("u1", ["upgrade-run", "u1"])]))
        self.assertEqual((made.read()["state"], self.record()), ("running", None))

    def test_a_job_that_works_for_an_upgrade_is_not_one_of_the_works(self):
        """It would be started twice: by `resume`, and by the runner when it comes to that step again."""
        series, made = self.play("t1", "series", "run", "t1", "s1"), self.upgrade()
        job = self.runs(made, "runner._job(campaign.Campaign.open(paths.campaign_root(), 't1'), 'j1')")
        self.assertTrue(self.until(lambda: made.read()["child"]), self.log_of(job))
        self.assertEqual(self.press("pause"), (0, STOPPED), self.log_of(job))
        self.assertEqual((self.ended(job), self.ended(series), made.read()["state"]), (("failed", batch.PAUSED_CODE), ("failed", 143), "paused"))
        self.assertEqual((self.record()["works"], self.record()["upgrades"]), ([], ["u1"]))
        self.assertEqual(self.resumed()[1], [("u1", ["upgrade-run", "u1"])])

    def test_every_upgrade_that_lives_is_paused_and_the_one_that_works_is_the_last(self):
        """It lets the turn go: one that waits for that would begin at once, and the card would not be free. One that waits with no job of its own takes no card."""
        works, first = self.working("quality", "t1")  # it has the turn
        waits, alone = self.upgrade(), self.upgrade("waits")
        second = self.runs(waits, "return runner._done(['quality', 't1']) is None")
        self.assertTrue(self.until(lambda: waits.read()["state"] == "waits"), self.log_of(second))
        asked, real = [], upgrade.pause

        def pauses(upgrade_id, *args, **kwargs):
            asked.append((upgrade_id, works.read()["state"], waits.read()["state"]))
            return real(upgrade_id, *args, **kwargs)

        with mock.patch.object(upgrade, "pause", pauses):
            self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual(asked, [("u2", "running", "waits"), ("u1", "running", "paused")])
        self.assertEqual((self.ended(first), self.ended(second)), (("failed", batch.PAUSED_CODE),) * 2)
        self.assertEqual(([made.read()["state"] for made in (works, waits, alone)], self.record()["upgrades"]), (["paused", "paused", "waits"], ["u1", "u2", "u3"]))  # the first of the list has the turn again; the last was not stopped, and is not tried while it stands there
        self.assertEqual(self.resumed(), ((0, "overgear riprende: 2 lavori."), [("u1", ["upgrade-run", "u1"]), ("u2", ["upgrade-run", "u2"])]))

    def test_an_upgrade_that_begins_during_a_look_is_stopped_too(self):
        """One that waited is taken up once the upgrades were looked at, and before the jobs are. Its job is none of the works, and is not passed over either."""
        made, begun, real = self.upgrade("waits"), [], pause._Press._upgrades
        self.command(FOR_EVER)

        def upgrades(press) -> tuple:
            found = real(press)
            if not begun:
                begun.append(self.runs(made, "return runner._done(['quality', 't1']) is None"))
            return found

        self.replace(pause._Press, "_upgrades", upgrades)
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.ended(begun[0]), made.read()["state"], self.record()["upgrades"], self.record()["works"]), (("failed", batch.PAUSED_CODE), "paused", ["u1"], []))

    def test_an_upgrade_whose_runner_is_gone_is_paused_too(self):
        """He pressed `Ferma` on the search, or the runner was killed: the record says `running`, and what it had started may hold the card. It is work, although no job of overgear runs."""
        made = self.left_behind("quality", "t1")
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.child_says(), made.read()["state"], self.record()["upgrades"], self.record()["works"]), ("cut", "paused", ["u1"], []))
        self.assertEqual(self.press("pause"), (0, NOTHING_RUNS))  # it is stopped, and stays on the list
        self.assertEqual(self.record()["upgrades"], ["u1"])

    def test_an_upgrade_that_adopts_outlives_the_ninety_seconds(self):
        """Half an installation costs more than some minutes. On the pause's clock a minute goes by at each look while the command adopts, and none once it has ended."""
        enough = os.path.join(self.work, "enough")
        for argv in (("adopt", "t1"), ("bump", "adopt", "--", "p3"), ("bump", "commit", "--", "p3"), ("bump", "undo", "--", "p3"), ("arch", "land", "--", "a1")):
            with self.subTest(argv):
                made, job = self.working(*argv, does="while [ ! -e %s ]; do sleep 0.05; done" % enough)
                child, looks, said = made.read()["child"], [], []

                def adopts() -> bool:
                    lives = jobs._running({"pid": child["pgid"], "pid_start": child["start_ticks"]})
                    looks.append(lives)
                    if len(looks) == 20:  # and so twenty minutes later
                        fsio.write_text(enough, "")
                    return lives

                self.clock(60, adopts)
                stopped = self.replace(jobs, "_stop_scope", mock.Mock())
                with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to what adopts")):
                    self.assertEqual((pause.pause(self.cfg, said.append), said), (0, [INSTALLS, STOPPED]), self.log_of(job))
                stopped.assert_not_called()
                self.assertEqual((self.child_says(), self.ended(job), made.read()["state"]), ("ended", ("failed", batch.PAUSED_CODE), "paused"))
                made.write({**made.read(), "state": "stopped"})
                os.unlink(enough), os.unlink(self.says)

    def test_an_adoption_that_a_dead_runner_left_is_waited_for_and_said(self):
        made, said = self.left_behind("bump", "undo", "--", "p3", does="sleep 1"), []
        self.assertEqual((pause.pause(self.cfg, said.append), said), (0, [INSTALLS, STOPPED]))
        self.assertEqual((self.child_says(), made.read()["state"]), ("ended", "paused"))

    def test_what_an_installation_waits_for_is_stopped_meanwhile(self):
        """An adoption waits for the card as long as another work holds it, and nothing has a limit then: that work is not left for after it."""
        other = self.play("t1", "selftest-sleep", LONG)
        made, job = self.working("adopt", "t1", does=WAITS_FOR % ((read_json(other)["pid"],) * 2))
        self.assertEqual(self.press("pause"), (0, STOPPED), self.log_of(job))
        self.assertEqual((self.child_says(), self.ended(other), self.ended(job), made.read()["state"]), ("ended", ("failed", 143), ("failed", batch.PAUSED_CODE), "paused"))
        self.assertEqual((self.record()["works"], self.record()["upgrades"]), ([{"dossier": "t1", "argv": ["selftest-sleep", LONG]}], ["u1"]))

    def test_nor_is_it_left_when_the_runner_of_the_installation_is_gone(self):
        other = self.play("t1", "selftest-sleep", LONG)
        made = self.left_behind("adopt", "t1", does=WAITS_FOR % ((read_json(other)["pid"],) * 2))
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.child_says(), self.ended(other), made.read()["state"], self.record()["upgrades"]), ("ended", ("failed", 143), "paused", ["u1"]))

    def test_an_upgrade_has_the_time_of_its_commands_before_its_scope_goes(self):
        """A command of it stops an engine first, which may take `upgrade.STOP_S`: more than a job has. Then the pause ends what the runner left, or gives up."""
        for stops in (True, False):
            with self.subTest(stops=stops):
                made = self.upgrade()
                name = made.state["slug"]
                job = self.play("lab/upgrades/" + name, "upgrade-run", name, does="from overgear import upgrade\nwith upgrade.Upgrade.open(%r).only_one():\n    print('mine', flush=True)\n    time.sleep(%s)" % (name, LONG))
                self.assertTrue(self.until(lambda: "mine" in self.log_of(job)))  # it has the record, and never looks for the file of a pause
                now = self.clock(10)
                began, moments = now[0], []

                def stop(_):
                    moments.append(now[0] - began)
                    if stops:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(read_json(job)["pgid"], signal.SIGKILL)

                self.replace(jobs, "_stop_scope", stop)
                self.assertEqual(self.press("pause"), (0, STOPPED) if stops else (1, "overgear: «t1» non si è fermato: premi di nuovo Ferma"))
                self.assertGreater(moments[0], upgrade.STOP_S + pause.SCOPE_S)
                self.assertLess(moments[0], upgrade.STOP_S + 2 * pause.SCOPE_S)
                self.assertEqual((made.read()["state"], self.record()["upgrades"][0]), ("paused" if stops else "running", name))

    def test_an_upgrade_that_ends_by_itself_leaves_the_list(self):
        """It came to a question, or to its end, as he pressed: there is nothing to take up again, and `Continua` would do nothing."""
        for state in ("asks", "failed"):
            with self.subTest(state):
                made = self.upgrade()
                job = self.runs(made, "while not os.path.exists(runner.watch.path):\n    time.sleep(0.01)\n%s\nreturn False" % {
                    "asks": "runner._ask(upgrade.Ask('failed', 'Questo passo non è riuscito.', [('Riprova', {})]))", "failed": "runner._close('failed', 'Non è riuscito.')"}[state], look_s=fast.LIVES_S)
                self.assertTrue(self.until(lambda: made.read()["steps"]), self.log_of(job))
                self.assertEqual(self.press("pause"), (0, STOPPED), self.log_of(job))
                self.assertEqual((made.read()["state"], os.path.exists(os.path.join(made.dir, upgrade.PAUSE_FILE)), self.record()), (state, False, None))

    # ---- resume

    def test_resume_passes_over_an_upgrade_that_he_left(self):
        """The list names what a pause stopped: one that he answered, that goes on, that waits or that has ended since is taken off it, and nothing starts it."""
        others = [self.upgrade(state) for state in ("stopped", "asks", "waits", "running", "failed", "done")]
        before = [made.read() for made in others]
        self.write_record(upgrades=[*(made.state["slug"] for made in others), "u99"])  # and one whose folder he threw away
        self.assertEqual(self.resumed(), ((0, NOTHING_LEFT), []))
        self.assertEqual(([made.read() for made in others], self.record()), (before, None))
        paused = self.upgrade("paused").state["slug"]
        self.write_record(upgrades=["u1", paused])
        self.assertEqual(self.resumed(), ((0, "overgear riprende: 1 lavoro."), [(paused, ["upgrade-run", paused])]))
        self.assertIsNone(self.record())

    def test_an_upgrade_that_has_not_stopped_yet_is_not_taken_for_one_that_goes_on(self):
        """The pause that asked it was killed: it is about to stop, and stays on the list. A runner that was killed too never saw the file, which would stop the next one."""
        made = self.upgrade()
        fsio.write_text(os.path.join(made.dir, upgrade.PAUSE_FILE), "")
        self.write_record(upgrades=["u1"])
        with made.only_one():
            self.assertEqual(self.resumed(), ((1, "overgear: «t1» non è ripartito: si sta ancora fermando"), []))
        self.assertEqual(self.record()["upgrades"], ["u1"])
        self.assertEqual(self.resumed(), ((0, "overgear riprende: 1 lavoro."), [("u1", ["upgrade-run", "u1"])]))
        self.assertEqual((os.path.exists(os.path.join(made.dir, upgrade.PAUSE_FILE)), self.record()), (False, None))

    def test_one_upgrade_is_taken_off_the_list(self):
        self.write_record(upgrades=["u1", "u2"])
        with pause.only_one():
            for upgrade_id, left in (("u3", ["u1", "u2"]), ("u1", ["u2"])):
                pause.forget(upgrade_id)
                self.assertEqual(self.record()["upgrades"], left)
            pause.forget("u2")
            self.assertIsNone(self.record())  # the file goes with the last
            pause.forget("u2")


class PauseOfABatchTest(Presses, test_batch.BatchBase):
    """A batch is asked to stop, by the file that its runner looks for. The batch of these tests is outside its window: it holds the lab and waits, and needs neither a build nor the card."""

    def setUp(self):
        super().setUp()
        family = trees.FAMILIES["fake"]
        os.environ["PYTHONPATH"] = test_jobs.JOB_ENV
        os.environ["OVERGEAR_TEST_FAMILIES"] = json.dumps({"fake": {"checkout": family.checkout, "build_script": family.build_script, "patch_dir": family.patch_dir}})
        opens = datetime.now() + timedelta(hours=2)
        self.window(opens.strftime("%H:%M"), (opens + timedelta(hours=1)).strftime("%H:%M"))
        self.new_batch([self.make()["id"]])

    def under_way(self) -> None:
        self.assertTrue(self.until(lambda: self.data()["state"] == "waiting"))

    def pause_file(self) -> str:
        return os.path.join(self.folder("lab/batches/b1"), batch.PAUSE_FILE)

    def test_a_batch_is_paused_and_not_signalled(self):
        run = ["batch", "run", "b1", "--here"]
        first = self.job_path("lab/batches/b1", jobs.submit(batch.Batch.open("b1"), run))
        self.under_way()
        self.write_record(batches=[{"id": "b1", "own": False}])  # what a press that was killed left, when he ran it in a terminal
        builds = self.play("lab/bumps/p3", "bump-run", "p3")  # a bump whose batch this is not
        real, signalled = os.killpg, []
        with mock.patch.object(os, "killpg", lambda pgid, signum: (signalled.append(pgid), real(pgid, signum))):
            self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.ended(first), self.data()["state"]), (("failed", batch.PAUSED_CODE), "paused"))
        self.assertEqual((self.ended(builds), signalled), (("failed", 143), [read_json(builds)["pgid"]]))
        record = self.record()
        self.assertEqual((record["works"], record["batches"]), ([{"dossier": "lab/bumps/p3", "argv": ["bump-run", "p3"]}], [{"id": "b1", "own": True}]))
        self.assertEqual(self.press("resume"), (1, "overgear: p3 non è ripartito: è in corso un altro lavoro sui motori (b1)"))  # the bump runs a batch of its own, and the lab runs one
        self.assertEqual((self.words("lab/batches/b1"), os.path.exists(self.pause_file()), self.words("lab/bumps/p3")), ([run, run], False, [["bump-run", "p3"]]))
        self.assertEqual((self.record()["works"], self.record()["batches"]), (record["works"], []))
        self.under_way()

    def test_a_bump_whose_batch_runs_is_not_signalled(self):
        words = ["bump-run", "p3", "--model", "nano"]
        bump = self.play("lab/bumps/p3", *words, does="ended = batch.run('b1', config.load())\ntime.sleep(1)  # it writes its own record once its batch has let the lab go\nreturn batch.STOPPED_CODE if ended else 0")
        self.under_way()
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to a bump whose batch runs")):
            self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.ended(bump), self.data()["state"]), (("failed", batch.STOPPED_CODE), "paused"))
        record = self.record()
        self.assertEqual((record["works"], record["batches"]), ([{"dossier": "lab/bumps/p3", "argv": words}], [{"id": "b1", "own": False}]))
        self.assertTrue(os.path.exists(self.pause_file()))
        self.assertEqual(self.press("resume"), (0, "overgear riprende: 1 lavoro."))
        self.assertEqual((self.words("lab/bumps/p3"), self.words("lab/batches/b1")), ([words, words], []))
        self.assertEqual((os.path.exists(self.pause_file()), self.record()), (False, None))

    CLOSES = "ended = batch.run('b1', config.load())\ntime.sleep(3)  # the lab is free, and its process is still closing\nreturn ended"

    def test_a_job_that_closes_after_its_batch_left_the_lab_is_written_down_once(self):
        run = ["batch", "run", "b1", "--here"]
        first = self.play("lab/batches/b1", *run, does=self.CLOSES)
        self.under_way()
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to a batch")):
            self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual(self.ended(first), ("failed", batch.PAUSED_CODE))
        self.assertEqual((self.record()["works"], self.record()["batches"]), ([], [{"id": "b1", "own": True}]))
        self.assertEqual((self.press("resume"), self.record()), ((0, "overgear riprende: 1 lavoro."), None))
        self.assertEqual(self.words("lab/batches/b1"), [run, run])

    def test_a_second_press_knows_the_closing_job_of_a_batch_that_the_first_wrote_down(self):
        first = self.play("lab/batches/b1", "batch", "run", "b1", "--here", does=self.CLOSES)
        self.under_way()
        self.write_record(batches=[{"id": "b1", "own": True}])  # the first press asked the batch, and was killed
        batch.pause("b1")
        deadline = time.monotonic() + 60
        while batch._holder() and time.monotonic() < deadline:
            time.sleep(0.02)
        with mock.patch.object(os, "killpg", side_effect=AssertionError("a signal to a batch")):
            self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual(self.ended(first), ("failed", batch.PAUSED_CODE))
        self.assertEqual((self.record()["works"], self.record()["batches"]), ([], [{"id": "b1", "own": True}]))

    def test_a_batch_that_somebody_runs_and_that_does_not_stop_is_said(self):
        self.limits(0.2, 0.2)
        with batch.hold_lab("b1", AssertionError):
            self.assertEqual(self.press("pause"), (1, "overgear: b1 non si è fermato in due minuti: premi di nuovo Ferma"))
        self.assertEqual((self.record()["batches"], os.path.exists(self.pause_file())), ([{"id": "b1", "own": False}], True))

    def test_a_batch_that_has_just_ended_lets_the_lab_go_by_itself(self):
        found = batch.Batch.open("b1")
        found.write({**found.read(), "state": "done"})
        with mock.patch.object(batch, "_holder", side_effect=["b1", "b1", None]):
            self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.press("resume"), self.record()), ((0, NOTHING_LEFT), None))

    def test_a_batch_that_begins_during_a_slow_look_has_a_job_of_its_own(self):
        def begin():
            jobs.submit(batch.Batch.open("b1"), ["batch", "run", "b1", "--here"])
            self.under_way()

        self.begins_during_the_first_look(begin)
        self.assertEqual(self.press("pause"), (0, STOPPED))
        self.assertEqual((self.ended(self.job_path("lab/batches/b1", "j1")), self.record()["works"], self.record()["batches"]), (("failed", batch.PAUSED_CODE), [], [{"id": "b1", "own": True}]))

    def test_a_batch_waits_for_the_lab(self):
        for own, holder, why in ((True, "b2", "è in corso un altro lavoro sui motori (b2)"), (True, "the adoption of bump p3", INSTALLING), (True, "b1", "si sta ancora fermando"),
                                 (False, "b1", "si sta ancora fermando")):
            with self.subTest(own=own, holder=holder):
                self.write_record(batches=[{"id": "b1", "own": own}])
                batch.pause("b1")
                with batch.hold_lab(holder, AssertionError):
                    self.assertEqual(self.press("resume"), (1, "overgear: b1 non è ripartito: " + why))
                self.assertEqual((self.record()["batches"], os.path.exists(self.pause_file()), self.words("lab/batches/b1")), ([{"id": "b1", "own": own}], True, []))

    def test_two_batches_go_on_one_at_a_time(self):
        self.new_batch([self.make()["id"]])
        first, second = ({"id": each, "own": True} for each in ("b1", "b2"))
        self.write_record(batches=[first, second])  # of two presses: the lab runs one batch at a time
        batch.pause("b1")
        batch.pause("b2")
        self.assertEqual(self.press("resume"), (1, "overgear: b2 non è ripartito: è in corso un altro lavoro sui motori (b1)"))
        self.assertEqual((self.record()["batches"], self.words("lab/batches/b1"), self.words("lab/batches/b2")), ([second], [["batch", "run", "b1", "--here"]], []))
        self.assertTrue(os.path.exists(os.path.join(self.folder("lab/batches/b2"), batch.PAUSE_FILE)))

    def test_a_job_that_runs_a_batch_waits_for_the_lab(self):
        goes_on = ("lab/bumps/p4", ("bump-repair", "p4"))
        self.play(goes_on[0], *goes_on[1])
        os.makedirs(self.folder("lab/bumps/p3"))
        for name, work in (("p3", ("lab/bumps/p3", ("bump-run", "p3"))), ("b1", ("lab/batches/b1", ("batch", "run", "b1", "--here")))):  # the runner of b1 was stopped before it had the lab
            for holder, why in (("b2", "è in corso un altro lavoro sui motori (b2)"), ("the adoption of bump p5", INSTALLING)):
                with self.subTest(name=name, holder=holder):
                    self.write_record([goes_on, work])
                    with batch.hold_lab(holder, AssertionError):
                        self.assertEqual(self.press("resume"), (1, "overgear: %s non è ripartito: %s" % (name, why)))
                    self.assertEqual((self.record()["works"], self.words(work[0])), ([{"dossier": work[0], "argv": list(work[1])}], []))

    def test_two_bumps_go_on_one_at_a_time(self):
        works = [("lab/bumps/p3", ("bump-run", "p3")), ("lab/bumps/p4", ("bump-repair", "p4")), ("duels/nano2", ("selftest-sleep", LONG))]
        for dossier, _ in works:
            os.makedirs(self.folder(dossier))
        self.write_record(works)
        self.assertEqual(self.press("resume"), (1, "overgear: p4 non è ripartito: è in corso un altro lavoro sui motori (p3)"))
        self.assertEqual([self.words(dossier) for dossier, _ in works], [[["bump-run", "p3"]], [], [["selftest-sleep", LONG]]])
        self.assertEqual(self.record()["works"], [{"dossier": "lab/bumps/p4", "argv": ["bump-repair", "p4"]}])
        self.assertTrue(self.until(lambda: self.ended(self.job_path("lab/bumps/p3", "j1"))[0] == "failed"))  # there is no such bump
        self.assertEqual((self.press("resume"), self.words("lab/bumps/p4"), self.record()), ((0, "overgear riprende: 1 lavoro."), [["bump-repair", "p4"]], None))

    def test_what_is_about_to_take_the_lab_is_seen(self):
        """He presses again at once: what the first press started is a job, and has the lab only when it is under way."""
        self.play("lab/batches/b1", "batch", "run", "b1", "--here")
        os.makedirs(self.folder("lab/bumps/p3"))
        self.write_record([("lab/bumps/p3", ("bump-run", "p3"))], [{"id": "b1", "own": True}])
        self.assertEqual(self.press("resume"), (1, "overgear: p3 non è ripartito: è in corso un altro lavoro sui motori (b1)"))
        self.assertEqual((self.words("lab/batches/b1"), self.words("lab/bumps/p3"), self.record()["batches"]), ([["batch", "run", "b1", "--here"]], [], []))

    def test_a_batch_that_goes_on_already_or_is_done_is_taken_off(self):
        entry = {"id": "b1", "own": True}
        self.write_record(batches=[entry])
        with batch.hold_lab("b1", AssertionError):  # he took its pause back with `batch resume`
            self.assertEqual((self.press("resume"), self.record()), ((0, NOTHING_LEFT), None))
        self.write_record(batches=[entry])
        batch.pause("b1")
        found = batch.Batch.open("b1")
        found.write({**found.read(), "state": "done"})
        self.assertEqual(self.press("resume"), (0, NOTHING_LEFT))
        self.assertEqual((self.record(), self.words("lab/batches/b1"), os.path.exists(self.pause_file())), (None, [], False))
