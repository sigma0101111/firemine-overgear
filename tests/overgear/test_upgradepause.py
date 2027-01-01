"""Tests of what the user does with an upgrade once it goes: he pauses it and takes it up again, asks how it is, and has it make the model the brain of overgear.

A pause is a file that another process writes while the runner works. Here it is written from inside what the runner waits for, a command that is played or the wait for a job, where another terminal's
`upgrade --pause` meets the same lock. What it has to stop are processes of their own, as the jobs of overgear are, and each says how it ended. The phases of the campaign (another task's) and the brain
(`overgear.brain`, another task's too) are played.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import types
from unittest import mock

from overgear import adopt, arms, batch, bumpfile, bumpjudge, campaign, cli, fsio, gate, jobs, paths, upgrade

from . import fast
from .test_upgrade import FINAL, LAST, PROGRAMMERS, UpgradeBase, slurp
from .test_upgradereport import adopted, leave

# A process that writes in the file of its first argument how it ended, and says `ready` once a SIGTERM would be told: `cut` by one, else `ended` after what the test puts in the middle.
TELLS = """
import fcntl, json, os, signal, sys, time
def tell(word, code):
    with open(sys.argv[1], "w") as stream:
        stream.write(word)
    os._exit(code)
signal.signal(signal.SIGTERM, lambda *_: tell("cut", 143))
%s
tell("ended", %d)
"""
READY = "print('ready', flush=True)\n"
SLEEPS = TELLS % (READY + "time.sleep(%d)" % fast.LIVES_S, 0)
# What a pause says: that this upgrade has stopped, with what he can answer, then whose the card is, which is his when nobody else needs it.
STOPPED, FREE = "Questo aggiornamento è fermo.", "La scheda video è libera."
ASKS = [STOPPED, "1. Continua", "2. " + LAST]
# Holds the lab as the runner of the batch in the folder of its second argument, until `PAUSE` is there: then it lets go and ends with `batch.STOPPED_CODE`, as the job of a bump does.
RUNS_A_BATCH = TELLS % ("""
place = sys.argv[2]
lock = open(os.path.join(os.path.dirname(place), "RUN.lock"), "a+")
fcntl.flock(lock, fcntl.LOCK_EX)
lock.write(os.path.basename(place))
lock.flush()
print('ready', flush=True)
while not os.path.exists(os.path.join(place, "PAUSE")):
    time.sleep(0.01)
time.sleep(0.3)
""", batch.STOPPED_CODE)


class PauseBase(UpgradeBase):
    """Upgrades that take up the campaign `mine`, whose phases are played by `self.phases`, a function of the runner that says whether the model is adopted."""

    def setUp(self):
        super().setUp()
        self.phases = lambda runner: True
        self.jobs: list = []  # what was submitted, as (the dossier, its arguments)
        for patch in (mock.patch.object(upgrade, "POLL_S", 0.05), mock.patch.object(upgrade, "STOP_S", fast.HANG_S), mock.patch.object(jobs, "own_scope", return_value=[]),
                      mock.patch.object(upgrade.Runner, "_phases", lambda runner: self.phases(runner))):
            patch.start()
            self.addCleanup(patch.stop)
        self.mine = campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "mine")
        self.campaign_upgrade = lambda **asked: self.made(None, campaign="mine", **asked)

    def pause(self) -> dict:
        return upgrade.pause("u1", self.launcher_config, note=self.said.append)

    def is_paused(self, made: upgrade.Upgrade) -> dict:
        """The record, once what a pause leaves was looked at: nothing that works, its question, no file, and the turn for the next upgrade."""
        doc = made.read()
        self.readable(doc)
        self.assertEqual((doc["state"], doc["child"], doc["ask"]["says"], os.path.exists(os.path.join(made.dir, "PAUSE"))), ("paused", None, STOPPED, False))
        with self.turn(fcntl.LOCK_NB):
            return doc

    @contextlib.contextmanager
    def turn(self, flags: int = 0):
        """Another upgrade is being made while the body of the `with` runs."""
        with open(os.path.join(upgrade.upgrades_root(), "RUN.lock"), "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | flags)
            yield

    def resume(self) -> str:
        """Take the pause back, with no job started: `self.jobs` has what would have been."""
        def submit(dossier, argv):
            self.jobs.append((dossier.state["slug"], argv))
            return os.path.basename(self.job(dossier.dir, argv, state="running", pid=os.getpid(), pid_start=gate.start_ticks(os.getpid()), exit_code=None)).removesuffix(".json")

        with mock.patch.object(jobs, "submit", side_effect=submit):
            return upgrade.resume("u1")

    def process(self, code: str, *args: str) -> subprocess.Popen:
        """A process in a session of its own that runs `code` and is ready; it is ended with the test."""
        started = subprocess.Popen([sys.executable, "-c", code, *args], stdout=subprocess.PIPE, start_new_session=True, encoding="utf-8")
        self.addCleanup(lambda: (started.kill(), started.wait(), started.stdout.close()))
        self.assertEqual(started.stdout.readline(), "ready\n")
        return started

    def tells(self, code: str = SLEEPS, *args: str) -> tuple:
        """(a process of `code`, what says how it ended)."""
        path = os.path.join(self.work, "ended-%d" % len(os.listdir(self.work)))
        fsio.write_text(path, "")
        return self.process(code, path, *args), lambda: slurp(path)

    def child(self, process: subprocess.Popen, argv: list, job: str | None = None) -> dict:
        return {"argv": argv, "pgid": process.pid, "start_ticks": gate.start_ticks(process.pid), "job": job}

    def job_of(self, process: subprocess.Popen, directory: str, argv: list) -> str:
        """The file of the job of the dossier at `directory` that this process is."""
        return self.job(directory, argv, state="running", pid=process.pid, pid_start=gate.start_ticks(process.pid), pgid=process.pid, exit_code=None)

    def measured_by(self, batch_id: str) -> None:
        """The bump p1, whose last measurements are the batch's."""
        leave({"id": "p1", "family": "llama-next", "pin_from": "a" * 40, "pin_to": "b" * 40, "ref": "b14000", "date": "2026-12-20", "created": "2026-12-22", "patches": [], "jobs": [], "final": {**FINAL, "batch": batch_id},
               "finals_failed": [], "batch": None, "adopt": None, "undo": None, "state": "replayed", "why": None, "carry": None}, bumpfile.bump_dir("p1"), "BUMP.json")

    def left_by_a_dead_runner(self, process: subprocess.Popen, argv: list, job: str | None = None) -> upgrade.Upgrade:
        made = self.campaign_upgrade()
        made.write({**made.read(), "child": self.child(process, argv, job)})
        return made


class PauseTest(PauseBase):
    def next_steps(self, runner) -> bool:
        """What drives the phases, as small as it can be: the campaign's own next step and the wait for its job, while it has a series to make."""
        while True:
            argv = shlex.split(campaign.Campaign.open(paths.campaign_root(), "mine").next_step())[1:]
            if argv[0] not in ("baseline", "run"):
                return True
            runner._done(argv)
            runner._job(self.mine, upgrade._jobs(self.mine)[-1])

    def test_a_pause_stops_the_child_and_resume_goes_on_with_the_series(self):
        """The job of the series gets a SIGTERM on its own group and unwinds; later the series is gone on with, not made again."""
        for phase in campaign.PHASES[:4]:
            self.mine.state["phases"][phase].update(status="done", decision="as it is")
        leave(self.mine.state, self.mine.dir, "stato.json")
        series = os.path.join(self.mine.dir, "series", "baseline")

        def baseline(argv):
            self.mine.start_phase("baseline")
            leave({}, series, "SERIES.json")
            leave({}, series, "progress.json")
            jobs.submit(self.mine, ["selftest-sleep", str(fast.LIVES_S)])
            return 0, ""

        def run(argv):
            leave({}, series, "RESULT.json")
            self.job(self.mine.dir, argv[3:])
            return 0, ""

        def wait(dossier, job_id):
            fast.until(lambda: "sleeping" in slurp(jobs._job_path(dossier, job_id).removesuffix("json") + "log"))  # it can unwind by now
            self.assertEqual(made.read()["child"]["job"], jobs._job_path(self.mine, "j1"))
            self.assertEqual(self.pause()["state"], "running")  # the runner has the lock, and is told by the file
            return upgrade.Hands(self.said.append).wait(dossier, job_id)

        self.hands.plays.update(baseline=baseline, run=run)
        self.phases, made = self.next_steps, self.campaign_upgrade()
        self.job(made.dir, ["upgrade-run", "u1"], state="running", pid=os.getpid(), pid_start=gate.start_ticks(os.getpid()), exit_code=None)  # the runner is one too, and there while it looks who has the card
        with mock.patch.object(self.hands, "wait", wait):
            self.assertEqual(self.go(made)["state"], "paused")
        self.is_paused(made)
        job = json.loads(slurp(jobs._job_path(self.mine, "j1")))
        self.assertEqual((job["state"], job["exit_code"], gate.alive(job["pid"])), ("failed", jobs.TERM_CODE, False))
        self.assertEqual(self.said[-4:], [*ASKS, FREE])
        self.go(made)  # a runner that is started now leaves it as it is
        self.assertEqual(self.hands.ran, [["baseline", "mine"]])

        self.resume()
        self.assertEqual((self.jobs, made.read()["state"]), ([("u1", ["upgrade-run", "u1"])], "running"))
        self.assertEqual(self.go(made)["state"], "done")
        self.assertEqual(self.hands.ran, [["baseline", "mine"], ["run", "mine", "--", "series", "resume", "mine", "baseline"]])

    def test_a_pause_reaches_a_command_that_is_no_job(self):
        """A download, or the build of a tool: no job file has its process, the record has its group."""
        self.write("scripts/overgear", "#!/bin/sh\nsleep %d\n" % fast.LIVES_S)
        os.chmod(os.path.join(self.repo, "scripts", "overgear"), 0o755)
        real, played, children = upgrade.Hands(self.said.append), self.hands.command, []

        def command(argv, started):
            if argv[0] != "fetch":
                return played(argv, started)

            def begun(pgid):
                started(pgid)
                children.append(made.read()["child"])
                self.pause()

            return real.command(argv, begun)

        made = self.made()
        with mock.patch.object(self.hands, "command", command):
            self.go(made)
        doc = self.is_paused(made)
        self.assertEqual((children[0]["argv"][0], children[0]["job"], gate.group_alive(children[0]["pgid"])), ("fetch", None, False))
        self.assertEqual([step["name"] for step in doc["steps"] if step["state"] != "done"], ["reference"])
        self.resume()
        self.assertEqual(self.go(made)["state"], "done")
        self.assertEqual(self.hands.names(), ["find", "find", "fetch", "fetch", "fetch", "duel", "new"])  # nothing that was done is made again

    def test_a_pause_with_no_runner_stops_what_a_dead_one_left(self):
        """The runner was killed; the command, or the job, that it waited for was not, and holds the card."""
        for argv in (["quality", "mine"], ["series", "run", "mine", "baseline"]):
            with self.subTest(argv):
                process, ended = self.tells()
                job = self.job_of(process, self.mine.dir, argv) if argv[0] == "series" else None
                made = self.left_by_a_dead_runner(process, argv, job)
                doc = upgrade.pause(made.state["slug"], self.launcher_config, note=self.said.append)
                self.assertEqual((ended(), process.wait(), doc), ("cut", 143, self.is_paused(made)))
                self.assertIn(shlex.join(argv), slurp(os.path.join(made.dir, "DIARIO.md")))
                self.assertEqual(self.hands.ran, [])

    def test_what_the_runner_waits_for_is_stopped_wherever_its_dossier_is(self):
        """The record names it; a pause knows the dossiers of an upgrade's own alone."""
        process, ended = self.tells()
        elsewhere = types.SimpleNamespace(dir=os.path.join(paths.lab_root(), "studies", "s1"), state={"slug": "s1"})
        job = self.job_of(process, elsewhere.dir, ["study-run", "s1"])
        self.phases = lambda runner: runner._job(elsewhere, "j1")
        made = self.campaign_upgrade()
        with mock.patch.object(self.hands, "wait", side_effect=lambda *_: self.pause() and time.sleep(fast.LIVES_S)):
            self.go(made)
        self.is_paused(made)
        self.assertEqual((ended(), json.loads(slurp(job))["state"]), ("cut", "failed"))

    def test_a_job_that_a_command_had_just_started_is_stopped_too(self):
        """The command left its job and was cut before the runner had it in the record: it would hold the card with nobody who knows of it."""
        found = []

        def baseline(argv):
            process, ended = self.tells()
            found.extend((ended, self.job_of(process, self.mine.dir, ["series", "run", "mine", "baseline"])))
            self.pause()
            time.sleep(fast.LIVES_S)

        self.hands.plays["baseline"], self.phases = baseline, lambda runner: bool(runner._done(["baseline", "mine"]))
        made = self.campaign_upgrade()
        self.go(made)
        self.is_paused(made)
        self.assertEqual((found[0](), json.loads(slurp(found[1]))["state"]), ("cut", "failed"))  # the job file of one that is gone does not say that it runs

    def test_what_does_not_end_is_killed(self):
        process = self.process("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n%stime.sleep(%d)" % (READY, fast.LIVES_S))
        job = self.job_of(process, self.mine.dir, ["series", "run", "mine", "baseline"])
        made = self.left_by_a_dead_runner(process, ["series", "run", "mine", "baseline"], job)
        with mock.patch.object(upgrade, "STOP_S", 0.2):
            self.pause()
        self.assertEqual((process.wait(), json.loads(slurp(job))["state"]), (-signal.SIGKILL, "failed"))
        self.is_paused(made)

    def test_a_command_has_the_time_to_stop_its_engine(self):
        """A command that measures stops an engine of its own first, which may take all of `arms.KILL_GRACE_S`: with no more than that it would be killed before the engine is, and leave it on the card."""
        ended = os.path.join(self.work, "ended")
        self.write("scripts/overgear", "#!/bin/sh\ntrap 'sleep 0.5; echo unwound > %s; exit 143' TERM\necho ready\nwhile :; do sleep 0.05; done\n" % ended)
        os.chmod(os.path.join(self.repo, "scripts", "overgear"), 0o755)
        with mock.patch.object(arms, "KILL_GRACE_S", 0.1), self.assertRaises(SystemExit), jobs.sigterm_unwinds():
            upgrade.Hands(lambda line: os.kill(os.getpid(), signal.SIGTERM)).command(["numerics-run", "mine"])
        self.assertEqual(slurp(ended), "unwound\n")

    def test_a_pause_waits_for_an_adoption(self):
        """Half an install costs more than some minutes: what adopts gets no signal, and nothing comes after it."""
        for argv in (["adopt", "mine", "--arm", "arm.json"], ["bump", "adopt", "--", "p1"], ["bump", "commit", "--", "p1"]):
            with self.subTest(argv):
                ended = []

                def adopts(_):
                    upgrade.pause(made.state["slug"], self.launcher_config, note=self.said.append)
                    time.sleep(20 * upgrade.POLL_S)  # the runner has looked for the file many times by now
                    ended.append(argv)
                    return 0, ""

                self.hands.plays[argv[0]] = adopts
                self.phases, made = lambda runner: runner._done(argv) == "", self.campaign_upgrade()
                self.go(made)
                self.is_paused(made)
                self.assertEqual(ended, [argv])
                self.phases = lambda runner: True  # its campaign says by now that the model is adopted
                upgrade_id = made.state["slug"]
                with mock.patch.object(jobs, "submit", return_value="j1"):
                    upgrade.resume(upgrade_id)
                self.assertEqual((self.go(made)["state"], ended), ("done", [argv]))

    def test_an_adoption_that_a_dead_runner_left_is_waited_for(self):
        process, ended = self.tells(TELLS % (READY + "time.sleep(1)", 0))
        made = self.left_by_a_dead_runner(process, ["adopt", "mine", "--arm", "arm.json"])
        self.pause()
        self.assertEqual((ended(), process.wait()), ("ended", 0))
        self.is_paused(made)

    def test_a_commit_of_the_runners_own_is_not_cut(self):
        """git leaves its lock in the user's repository when it is killed in the middle, and every commit after it fails."""
        self.write("docs/amd-rdna3.md", "# Results\n\nmore\n")
        real = adopt._commit

        def commit(*args):
            self.pause()
            time.sleep(20 * upgrade.POLL_S)
            return real(*args)

        made = self.campaign_upgrade()
        with mock.patch.object(adopt, "_commit", commit):
            self.go(made)
        self.assertEqual([rule["what"] for rule in self.is_paused(made)["rules"]], ["record"])

    def test_a_pause_of_a_batch_costs_its_driver_no_attempt(self):
        """An attempt that a SIGTERM cuts is `interrupted` and counts against its driver: the batch is paused, and the job that runs it ends by itself. Later the run of the bump goes on with the same batch."""
        place = os.path.join(batch.batch_root(), "b1")
        leave({"id": "b1", "state": "running"}, place, "BATCH.json")
        self.measured_by("b1")
        process, ended = self.tells(RUNS_A_BATCH, place)
        self.job_of(process, bumpfile.bump_dir("p1"), ["bump-run", "p1"])
        made = self.campaign_upgrade()
        made.write({**made.read(), "bump": {"id": "p1", "measured": ["brain-1"], "unmeasured": [], "refused": [], "left": None, "commit": None, "newer": False, "breaks": 0, "worked": [], "undo": None}})
        reasons = [["the final batch is not done"]]

        def measures(runner) -> bool:
            runner._measure_the_engine(runner.doc["bump"])
            return True

        def run(argv):
            self.job(bumpfile.bump_dir("p1"), ["bump-run", "p1"])
            reasons.append([])
            return 0, ""

        def wait(dossier, job_id):
            self.hands.waited.append((dossier.state["slug"], job_id))
            self.pause()
            return upgrade.Hands(self.said.append).wait(dossier, job_id)

        self.phases, self.hands.plays["bump"] = measures, run
        with mock.patch.object(bumpjudge, "adoptable", side_effect=lambda data: reasons[-1]):
            with mock.patch.object(self.hands, "wait", wait):
                self.go(made)
            self.assertEqual((ended(), process.wait(), os.path.exists(os.path.join(place, "PAUSE"))), ("ended", batch.STOPPED_CODE, True))
            self.is_paused(made)
            self.resume()
            self.assertEqual((self.jobs, os.path.exists(os.path.join(place, "PAUSE"))), ([("u1", ["upgrade-run", "u1"])], False))
            self.assertIn("the pause is taken back", slurp(os.path.join(place, "DIARIO.md")))
            self.assertEqual(self.go(made)["state"], "done")
        self.assertEqual((self.hands.waited, self.hands.ran), ([("p1", "j1"), ("p1", "j2")], [["bump", "run", "--model=brain-1", "--driver=local", "--", "p1"]]))

    def test_a_batch_goes_on_in_the_turn_of_its_upgrade(self):
        """Another batch is under way, that of the other model that he is adding: nothing is refused, and nothing of this one starts beside it. Its job waits there until it can go on."""
        for name in ("b1", "b2"):
            leave({"id": name, "state": "paused"}, batch.batch_root(), name, "BATCH.json")
        fsio.write_text(os.path.join(batch.batch_root(), "b1", "PAUSE"), "")
        self.measured_by("b1")
        made = self.campaign_upgrade()
        made.write({**made.read(), "state": "paused", "bump": {"id": "p1"}})
        with batch.hold_lab("b2", lambda running: None):
            self.resume()
        self.assertEqual((made.read()["state"], self.jobs, os.path.exists(os.path.join(batch.batch_root(), "b1", "PAUSE"))), ("running", [("u1", ["upgrade-run", "u1"])], False))

    def test_a_pause_reaches_one_that_waits_for_its_turn(self):
        """Its job is there, in the queue of the one that is being made; when it is taken up again it waits there anew."""
        made = self.campaign_upgrade()
        for _ in range(2):
            with self.turn():
                he = threading.Thread(target=lambda: fast.until(lambda: made.read()["state"] == "waits") and self.pause(), daemon=True)
                he.start()
                self.go(made)
                he.join(fast.HANG_S)
            self.is_paused(made)
            self.resume()
        self.assertEqual((self.go(made)["state"], self.said.count(STOPPED)), ("done", 2))

    def test_a_wait_can_be_paused(self):
        """It takes no card, but every run would try again; and the wait is no decision of the report."""
        self.phases = lambda runner: runner._wait(upgrade.Waits("engine", "Aspetto che esca un motore.", 7))
        made = self.campaign_upgrade()
        self.assertEqual(self.go(made)["state"], "waits")
        self.assertEqual(self.pause(), self.is_paused(made))
        self.assertEqual((made.read()["waits_for"], made.read()["rules"]), (None, []))

    def of_the_card(self) -> list:
        """What a pause of one more upgrade says of the card, once it has said that the upgrade has stopped. Each command that it names is one that he can type."""
        made, said = self.campaign_upgrade(), []
        upgrade.pause(made.state["slug"], self.launcher_config, note=said.append)
        self.is_paused(made)
        self.assertNotIn("its batch", slurp(os.path.join(made.dir, "DIARIO.md")))  # it has come to none: that is no record that cannot be read
        self.assertEqual(said[:3], ASKS)
        for command in re.findall(r"scripts/overgear (.+)", "\n".join(said)):
            cli.build_parser().parse_args(command.split())
        return said[3:]

    @contextlib.contextmanager
    def works(self, directory: str, argv: list):
        """A job of the dossier at `directory` runs while the body of the `with` does, and no pause of an upgrade that is not its own stops it."""
        process = self.tells()[0]
        self.job_of(process, directory, argv)
        yield
        self.assertIsNone(process.poll())
        process.kill()
        process.wait()

    def test_the_card_is_free_only_when_the_launcher_says_so(self):
        """He starts a game when he reads it. A count of refusals that is cut leaves the model that it asked loaded, and a command that he started in a window is not this upgrade's to stop."""
        loaded = "Nel launcher è ancora caricato test-model-1: per liberare la scheda video premi Ferma nella Panoramica di firemine."
        by_hand = "La scheda video è ancora usata da un comando avviato a mano (series a1 of mine): fermalo nella finestra da cui è partito."
        held = {"by": "overgear", "reason": "series a1 of mine", "since": 1.0, "expires": 2.0}
        for state, reservation, says in (("stopped", None, FREE), ("failed", None, FREE), ("starting", None, loaded), ("ready", None, loaded), ("stopping", None, loaded), ("stopped", held, by_hand)):
            with self.subTest(state, reservation=reservation):
                self.status = {"engine": {"state": state, "model_id": "test-model-1"}, "gpu_reservation": reservation}  # the launcher keeps the name of a model that it has stopped
                self.assertEqual(self.of_the_card(), [says])
        self.status = None
        self.assertEqual(self.of_the_card(), ["firemine non risponde: non so se la scheda video è libera."])

    def test_what_else_of_overgear_needs_the_card_is_named_with_what_stops_it(self):
        """It goes on when this upgrade stops, or begins then. The reservation that stands at the launcher is its own, and no command of his."""
        self.status = {"engine": {}, "gpu_reservation": {"by": "overgear", "reason": "batch b7", "since": 1.0, "expires": 2.0}}
        code = "La scheda video serve ai lavori sul codice dei motori (b7). Per fermarli: scripts/overgear batch pause b7"
        other = "Un altro lavoro di overgear è ancora in corso e può usare la scheda video finché non finisce: "
        with batch.hold_lab("b7", lambda running: None), self.works(bumpfile.bump_dir("p3"), ["bump-run", "p3"]):
            self.assertEqual(self.of_the_card(), [code])  # the job of the bump runs the batch: they are one work
            with self.works(os.path.join(batch.batch_root(), "b7"), ["batch", "run", "b7", "--here"]):
                self.assertEqual(self.of_the_card(), [code, other + "bump-run p3"])  # the batch has a job of its own, and the bump waits for the lab
        with batch.hold_lab("the adoption of bump p3", lambda running: None):
            self.assertEqual(self.of_the_card(), ["È in corso l'installazione di un motore, che può usare la scheda video finché non finisce."])
            with self.works(bumpfile.bump_dir("p3"), ["bump", "adopt", "p3"]):
                self.assertEqual(self.of_the_card(), [other + "bump adopt p3"])
        fsio.write_text(leave({}, paths.campaign_root(), "duels", "d1", "jobs", "j1.json"), "")  # the file of a job that is being made
        second, said = self.campaign_upgrade(), []
        with self.works(campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "other").dir, ["improve-run", "other"]):
            self.assertEqual(self.of_the_card(), [other + "improve-run other"])
            with self.works(second.dir, ["upgrade-run", "u5"]):  # it waits for the turn, and has it as soon as this one lets it go; its own pause says what is left then
                self.assertEqual(self.of_the_card(), ["La scheda video serve a un altro modello che sto aggiungendo (u5). Per fermare anche quello: scripts/overgear upgrade --pause u5"])
                upgrade.pause("u5", self.launcher_config, note=said.append)
        self.assertEqual((second.state["slug"], said), ("u5", [*ASKS, other + "improve-run other"]))

    def test_a_record_that_cannot_be_read_keeps_nothing_running(self):
        """The records that lead to the batch of an upgrade are other dossiers' files: one can be gone, or half of it after a disk that was full. There is no batch to pause then, and all the rest is stopped as ever."""
        check = {"id": "r1", "model": "test-model-1", "old": "old-1", "state": "examining", "switched_at": None, "why": None}
        record = leave({"id": "r1", "exams_run": "e7"}, paths.lab_root(), "brains", "r1", "BRAIN.json")
        self.measured_by("b9")
        for changes, half, which in (({"bump": {"id": "p7"}}, None, "no bump p7"), ({"bump": {"id": "p1"}}, None, "no batch b9"), ({"brain": check}, None, "no run e7"), ({"brain": check}, record, "cannot read " + record)):
            with self.subTest(which):
                if half:
                    fsio.write_text(half, "{")
                process, ended = self.tells()
                made = self.left_by_a_dead_runner(process, ["quality", "mine"])
                made.write({**made.read(), **changes})
                upgrade.pause(made.state["slug"], self.launcher_config, note=self.said.append)
                self.assertEqual((ended(), process.wait()), ("cut", 143))
                self.is_paused(made)
                self.assertEqual(slurp(os.path.join(made.dir, "DIARIO.md")).count(which), 1)
                with mock.patch.object(jobs, "submit", return_value="j1"):
                    self.assertEqual((upgrade.resume(made.state["slug"]), made.read()["state"]), ("j1", "running"))

    def test_a_pause_that_comes_as_the_run_ends_changes_no_end(self):
        """The file is there, and the step that ran asks: the question stays, and his answer is not met by an old pause."""
        def asks(runner):
            self.pause()
            raise upgrade.Ask("large", "È lento.", [("Sì", {})])

        made = self.campaign_upgrade()
        with mock.patch.object(upgrade, "POLL_S", fast.LIVES_S), mock.patch.object(upgrade.Runner, "_limits", asks):
            doc = self.go(made)
        self.assertEqual((doc["state"], os.path.exists(os.path.join(made.dir, "PAUSE")), STOPPED in self.said), ("asks", False, False))
        self.assertIn("## Domanda", slurp(os.path.join(made.dir, "AGGIORNAMENTO.md")))
        # and one that comes a moment later, when the record already asks
        with mock.patch.object(upgrade.Upgrade, "read", side_effect=[{**doc, "state": "running", "ask": None}, doc, doc]), self.assertRaisesRegex(upgrade.UpgradeError, "risposta"):
            self.pause()
        self.assertFalse(os.path.exists(os.path.join(made.dir, "PAUSE")))

    def test_a_sigterm_that_is_no_pause_ends_the_runner(self):
        """The machine shuts down, or somebody ends the job: the record says `running`, and the next runner goes on. Nobody is left to write the report, which says no more than what stays true."""
        self.hands.plays["baseline"] = lambda argv: os.kill(os.getpid(), signal.SIGTERM) or time.sleep(fast.LIVES_S)
        self.phases, made = lambda runner: runner._done(["baseline", "mine"]), self.campaign_upgrade()
        with self.assertRaises(SystemExit):
            self.go(made)
        self.assertEqual(made.read()["state"], "running")
        self.assertIn("Non è ancora finito. A che punto è: scripts/overgear upgrade --show u1\n", slurp(os.path.join(made.dir, "AGGIORNAMENTO.md")))
        self.assertEqual([thread.name for thread in threading.enumerate() if thread.name.startswith("overgear-pause")], [])

    def test_a_run_that_no_signal_can_cut_is_paused_between_two_commands(self):
        """Python cuts the main thread alone: a signal for a run in another one would end the process."""
        ran = []
        self.hands.plays["baseline"] = lambda argv: (self.pause(), time.sleep(20 * upgrade.POLL_S), ran.append(argv), (0, ""))[-1]
        self.phases, made = lambda runner: [runner._done(["baseline", "mine"]) for _ in range(2)], self.campaign_upgrade()
        run = threading.Thread(target=self.go, args=(made,), daemon=True)
        run.start()
        run.join(fast.HANG_S)
        self.is_paused(made)
        self.assertEqual(ran, [["baseline", "mine"]])

    def test_resume_goes_on_after_a_runner_that_was_killed(self):
        made = self.campaign_upgrade()
        fsio.write_text(os.path.join(made.dir, "PAUSE"), "")  # asked, and the runner was killed before it saw it
        self.assertEqual(self.resume(), "j1")
        self.assertEqual((self.jobs, made.read()["state"], os.path.exists(os.path.join(made.dir, "PAUSE"))), ([("u1", ["upgrade-run", "u1"])], "running", False))
        with made.only_one():
            with self.assertRaisesRegex(upgrade.UpgradeError, "sta già andando avanti"):
                self.resume()
            fsio.write_text(os.path.join(made.dir, "PAUSE"), "")  # and here that one has not seen it yet: it is about to stop
            with self.assertRaisesRegex(upgrade.UpgradeError, "si sta ancora fermando"):
                self.resume()
        self.assertEqual((len(self.jobs), os.path.exists(os.path.join(made.dir, "PAUSE"))), (1, True))

    def test_what_can_be_neither_paused_nor_taken_up_says_why(self):
        made = self.campaign_upgrade()
        command = "scripts/overgear upgrade --show u1"  # where the question is: `--pause` and `--resume` do not print it
        waits, over = "^u1 aspetta una tua risposta: la domanda è in %s\\.$" % command, "è già finito"
        for state, paused, resumed in (("asks", waits, waits), ("done", over, over), ("failed", over, over), ("paused", "è già in pausa", None)):
            made.write({**made.read(), "state": state})
            before = made.read()
            for act, why in ((self.pause, paused), (self.resume, resumed)):
                if why:
                    with self.assertRaisesRegex(upgrade.UpgradeError, why) as refused:
                        act()
                    self.assertNotRegex(str(refused.exception).replace(command, ""), PROGRAMMERS)
                    self.assertEqual((made.read(), self.jobs, os.path.exists(os.path.join(made.dir, "PAUSE"))), (before, [], False))


class BrainTest(PauseBase):
    """`--brain`: the switch comes after the adoption, in the same job (`overgear.brain`, which another task builds, is played)."""

    def setUp(self):
        super().setUp()
        self.launcher_config["claude_code"]["model"] = "old-1"
        self.asked, self.ends = [], [{"id": "r1", "model": "test-model-1", "old": "old-1", "state": "done", "switched_at": "2026-12-22T10:00:00+01:00", "kinds": {}, "why": None}]
        module = types.ModuleType("overgear.brain")
        module.resolve = lambda words, config: self.asked.append(("resolve", words)) or words
        module.new = lambda model, config: self.asked.append(("new", model)) or "r1"
        module.run = self.run_brain
        for patch in (mock.patch.dict(sys.modules, {"overgear.brain": module}), mock.patch.object(sys.modules["overgear"], "brain", module, create=True)):
            patch.start()
            self.addCleanup(patch.stop)
        self.phases = lambda runner: bool(adopted(self.mine, runner.doc["id"]))

    def run_brain(self, brain_id, config, note) -> dict:
        self.asked.append(("run", brain_id))
        end = self.ends.pop(0)
        if isinstance(end, Exception):
            raise end
        return end() if callable(end) else end

    def report(self, made: upgrade.Upgrade) -> str:
        return slurp(os.path.join(made.dir, "AGGIORNAMENTO.md"))

    def test_the_brain_moves_only_when_it_was_asked_for(self):
        made = self.campaign_upgrade()
        self.assertEqual((self.go(made)["state"], self.asked, made.read()["brain"]), ("done", [], None))
        self.assertNotIn("Cervello", self.report(made))
        made = self.campaign_upgrade(brain=True)
        doc = self.go(made)
        self.assertEqual((doc["state"], self.asked, doc["brain"]["state"]), ("done", [("resolve", "test-model-1"), ("new", "test-model-1"), ("run", "r1")], "done"))
        self.assertEqual((doc["steps"][-1]["name"], doc["steps"][-1]["state"]), ("brain", "done"))
        self.assertIn("Il cervello di overgear è test-model-1", self.report(made))

    def test_a_kept_brain_leaves_the_model_installed(self):
        """Nor does a check that breaks: the model is installed, and the report says why the brain is the one of before."""
        kept = {"id": "r1", "model": "test-model-1", "old": "old-1", "state": "kept", "switched_at": None, "kinds": {}, "why": "it did not say the word"}
        for end, why in ((kept, "it did not say the word"), (ValueError("the launcher is down"), "the launcher is down")):
            with self.subTest(why):
                self.ends[:] = [end]
                made = self.campaign_upgrade(brain=True)
                doc = self.go(made)
                self.assertEqual((doc["state"], doc["brain"]["old"]), ("done", "old-1"))
                self.assertIn("## Installato", self.report(made))
                self.assertIn("resta old-1", self.report(made))
                self.assertIn(why, self.report(made))

    def test_a_pause_of_its_exams_pauses_their_batch_and_the_same_check_goes_on(self):
        place = os.path.join(batch.batch_root(), "b1")
        leave({"id": "b1", "state": "running"}, place, "BATCH.json")
        leave({"id": "e1", "batch": "b1"}, paths.lab_root(), "exams", "e1", "RUN.json")
        process, ended = self.tells(RUNS_A_BATCH, place)
        self.job_of(process, place, ["batch", "run", "b1", "--here"])  # the exams run as a job of their own, which this one waits for

        def waits_for_the_exams():
            leave({"id": "r1", "state": "examining", "exams_run": "e1"}, paths.lab_root(), "brains", "r1", "BRAIN.json")
            self.pause()
            time.sleep(fast.LIVES_S)

        self.ends.insert(0, waits_for_the_exams)
        made = self.campaign_upgrade(brain=True)
        self.go(made)
        doc = self.is_paused(made)
        self.assertEqual((ended(), os.path.exists(os.path.join(place, "PAUSE")), doc["brain"]["id"]), ("ended", True, "r1"))
        self.assertIn("## Installato", self.report(made))  # it is, by now
        self.resume()
        self.assertEqual((self.jobs, os.path.exists(os.path.join(place, "PAUSE"))), ([("u1", ["upgrade-run", "u1"])], False))  # the check takes its batch up
        self.assertEqual(self.go(made)["state"], "done")
        self.assertEqual([call for call in self.asked if call[0] != "resolve"], [("new", "test-model-1"), ("run", "r1"), ("run", "r1")])

    def test_a_check_that_takes_the_pause_for_its_own_end_is_paused_and_goes_on(self):
        """It is a runner too, and may end by itself when it is told to stop: the upgrade is paused all the same, not finished."""
        def ends_by_itself():
            self.pause()
            try:
                time.sleep(fast.LIVES_S)
            except SystemExit:
                return {"id": "r1", "model": "test-model-1", "old": "old-1", "state": "stopped", "switched_at": None, "why": "it was told to stop"}

        self.ends.insert(0, ends_by_itself)
        made = self.campaign_upgrade(brain=True)
        self.go(made)
        self.is_paused(made)
        self.resume()
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["brain"]["state"], self.asked[-2:]), ("done", "done", [("run", "r1"), ("run", "r1")]))

    def test_a_check_that_has_ended_is_not_made_again(self):
        """The runner died between the end of the check and its own."""
        made = self.campaign_upgrade(brain=True)
        made.write({**made.read(), "brain": self.ends[0]})
        self.assertEqual((self.go(made)["state"], self.asked), ("done", []))


class CommandTest(PauseBase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(upgrade, "Hands", side_effect=lambda *args: self.hands)
        patch.start()
        self.addCleanup(patch.stop)

    def run_command(self, *argv: str) -> tuple:
        code, out = self.hands.real(list(argv))
        return code, out

    def test_the_commands_of_a_pause(self):
        """`--pause` gives 0, as `batch pause` does, and the job that it stopped gives `batch.PAUSED_CODE`; the last line of each is what goes on."""
        def sleeps(argv):
            code, out = self.run_command("upgrade", "--pause", "u1")
            self.assertEqual((code, out), (0, "u1 si ferma tra pochi secondi; se sta installando, appena ha finito.\nnext: scripts/overgear upgrade --resume u1\n"))
            time.sleep(fast.LIVES_S)

        self.hands.plays["baseline"], self.phases = sleeps, lambda runner: runner._done(["baseline", "mine"])
        made = self.campaign_upgrade()
        code, out = self.run_command("upgrade-run", "u1")
        self.assertEqual((code, made.read()["state"]), (batch.PAUSED_CODE, "paused"))
        self.assertTrue(out.endswith("next: scripts/overgear upgrade --resume u1\n"), out)
        self.assertIn("file: %s\n" % os.path.join(made.dir, "AGGIORNAMENTO.md"), out)
        with mock.patch.object(jobs, "submit", side_effect=lambda dossier, argv: self.jobs.append(argv) or self.job(dossier.dir, argv, state="running") and "j1"):
            code, out = self.run_command("upgrade", "--resume", "u1")
        self.assertEqual((code, self.jobs, made.read()["state"]), (0, [["upgrade-run", "u1"]], "running"))
        self.assertTrue(out.endswith("next: scripts/overgear upgrade-wait u1 j1\n"), out)
        answers = "Per rispondere: scripts/overgear upgrade --answer u1 u1-q2 <numero>\n"
        self.assertEqual(self.run_command("upgrade", "--pause", "u1"), (0, "\n".join([*ASKS, FREE, answers]) + "next: scripts/overgear upgrade --resume u1\n"))  # nobody runs it: it is paused at once

    def test_a_search_that_is_paused_leaves_no_job(self):
        self.hands.plays["find"] = lambda argv: self.pause() and time.sleep(fast.LIVES_S)
        with mock.patch.object(jobs, "submit") as submit:
            code, out = self.run_command("upgrade", "Test Model 7B")
        self.assertEqual((code, submit.called, upgrade.Upgrade.open("u1").read()["state"]), (batch.PAUSED_CODE, False, "paused"))
        self.assertTrue(out.endswith("next: scripts/overgear upgrade --resume u1\n"), out)

    def test_a_question_ends_with_what_answers_it(self):
        out = self.run_command("upgrade", "Test Modello")[1]
        self.assertTrue(out.endswith("\nPer rispondere: scripts/overgear upgrade --answer u1 u1-q1 <numero>\n"), out)
        self.assertIn("file: %s\n" % os.path.join(upgrade.upgrades_root(), "u1", "AGGIORNAMENTO.md"), out)

    def test_show_says_how_it_is(self):
        """The state, the context and the files once they are known, the steps, the question, and the job that runs; the newest upgrade when he names none."""
        self.assertEqual(self.run_command("upgrade", "--show"), (1, "overgear: Non c'è ancora nessun aggiornamento.\n"))
        self.phases = lambda runner: runner._wait(upgrade.Waits(None, "Aspetto le misure."))
        made = self.made()
        self.go(made)
        code, out = self.run_command("upgrade", "--show", "u1")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("u1, «Test Model 7B»: Aspetto le misure.\nContesto: 1.048.576 token\nFile: Q4_K_M (17,0 GB), Q4_K_S (16,0 GB)\n"), out)
        for step in made.read()["steps"]:
            self.assertIn("\n- %s\n" % step["says"], out)
        self.assertTrue(out.endswith("next: scripts/overgear upgrade-run u1\n"), out)

        self.go(self.made("Test Modello"))
        out = self.run_command("upgrade", "--show")[1]
        self.assertTrue(out.startswith("u2, «Test Modello»: Serve una tua risposta"), out)
        self.assertIn("\n2. " + upgrade.LAST, out)
        self.assertTrue(out.endswith("Per rispondere: scripts/overgear upgrade --answer u2 u2-q1 <numero>\n"), out)
        self.assertNotIn("Contesto", out)

        made = self.campaign_upgrade()
        process, _ = self.tells()
        self.job_of(process, made.dir, ["upgrade-run", "u3"])
        series, _ = self.tells()
        made.write({**made.read(), "child": self.child(series, ["series", "run", "mine", "baseline"], self.job_of(series, self.mine.dir, ["series", "run", "mine", "baseline"]))})
        fsio.write_text(os.path.join(made.dir, "PAUSE"), "")
        out = self.run_command("upgrade", "--show")[1]
        self.assertTrue(out.startswith("u3, «mine»: Ci sto lavorando.\n"), out)
        self.assertIn("\nAdesso lavora: series run mine baseline (%s)\n" % os.path.join(self.mine.dir, "jobs", "j1.json"), out)
        self.assertIn("\nHai chiesto una pausa", out)
        self.assertTrue(out.endswith("next: scripts/overgear upgrade-wait u3 j1\n"), out)
        made.write({**made.read(), "state": "waits", "waits_for": "Aspetto le misure."})
        self.assertTrue(self.run_command("upgrade", "--show")[1].endswith("next: scripts/overgear upgrade-wait u3 j1\n"))  # its job is there and waits
        self.assertEqual(self.run_command("upgrade", "--show", "u7")[0], 1)

    def test_show_looks_whether_what_the_record_says_is_there(self):
        """A runner that was killed, or a PC that went off, leaves the record as it was: `running`, with the command of then. He would wait for nothing."""
        process, _ = self.tells()
        made = self.left_by_a_dead_runner(process, ["quality", "mine"])
        fsio.write_text(os.path.join(made.dir, "PAUSE"), "")
        stopped, works = "u1, «mine»: Si è interrotto: per riprendere scripts/overgear upgrade --resume u1\n", "\nAdesso lavora: quality mine\n"
        out = self.run_command("upgrade", "--show")[1]
        self.assertTrue(out.startswith(stopped) and out.endswith("next: scripts/overgear upgrade --resume u1\n"), out)
        self.assertIn(works, out)  # the command that it waited for did not end with it
        self.assertNotIn("Hai chiesto una pausa", out)  # nobody is there to see it
        process.kill()
        fast.until(lambda: not gate.alive(process.pid))
        out = self.run_command("upgrade", "--show")[1]
        self.assertTrue(out.startswith(stopped), out)
        self.assertNotIn("Adesso lavora", out)
        made.write({**made.read(), "child": {"argv": ["quality", "mine"], "pgid": os.getpid(), "start_ticks": 1, "job": None}})  # its number is another process's by now
        self.assertNotIn("Adesso lavora", self.run_command("upgrade", "--show")[1])
        with made.only_one():  # as the command `upgrade`, which makes the first steps with no job, while it looks for the model
            out = self.run_command("upgrade", "--show")[1]
        self.assertTrue(out.startswith("u1, «mine»: Ci sto lavorando.\n"), out)
        self.assertNotIn("--resume", out)  # which would be refused

    def test_an_option_that_stands_alone_takes_no_other(self):
        self.campaign_upgrade()
        for argv in (("--pause", "u1", "--brain"), ("--resume", "u1", "Test"), ("--show", "u1", "--quant", "Q4_K_M"), ("--pause", "u1", "--context", "8192"), ("--resume", "u1", "--campaign", "mine")):
            with self.subTest(argv):
                code, out = self.run_command("upgrade", *argv)
                self.assertEqual((code, out), (1, "overgear: %s si scrive da solo, con il nome dell'aggiornamento: per esempio %s u1.\n" % (argv[0], argv[0])))
        self.assertFalse(os.path.exists(os.path.join(upgrade.upgrades_root(), "u1", "PAUSE")))
        self.assertFalse(os.path.exists(os.path.join(upgrade.upgrades_root(), "u2")))

    def test_upgrade_is_refused_to_the_executor(self):
        """The local model that carries out a campaign neither starts an upgrade nor stops one."""
        made = self.campaign_upgrade()
        before = made.read()
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}), mock.patch.object(jobs, "submit") as submit:
            for argv in (("upgrade", "Test Model 7B"), ("upgrade", "--campaign", "mine"), ("upgrade", "--show"), ("upgrade", "--pause", "u1"), ("upgrade", "--resume", "u1"), ("upgrade-run", "u1")):
                with self.subTest(argv):
                    code, out = self.run_command(*argv)
                    self.assertEqual((code, self.hands.ran, submit.called), (1, [], False))
                    self.assertIn(campaign.ENV_EXECUTOR, out)
        self.assertEqual((made.read(), os.listdir(upgrade.upgrades_root()), os.path.exists(os.path.join(made.dir, "PAUSE"))), (before, ["u1"], False))
