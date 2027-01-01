"""Tests of how an upgrade stops, goes on, is left and ends: what a runner that is gone left behind, the question of a pause, the installation of an engine and its commit, which are one thing, what is
written of the model that was installed, and the last line of a press that was refused.

The upgrades, their machine and their hands are those of test_upgrade.py. A pause is asked for as in test_upgradepause.py, an answer is pressed as in test_upgradeanswers.py, and the phases of a campaign leave what
they leave in test_upgradereport.py.
"""

from __future__ import annotations

import os
import shutil
import signal
import sys
import threading
import time
import types
from unittest import mock

from overgear import arms, batch, bumpfile, campaign, cli, find, fsio, gate, jobs, paths, pause, upgrade

from . import fast
from .test_upgrade import LEAVE, ORIGINAL, slurp, write_model
from .test_upgradeanswers import STAYS, AnswersBase
from .test_upgradepause import READY, SLEEPS, STOPPED, TELLS, PauseBase
from .test_upgradereport import WHOLE, ReportBase, adopted, leave

INSTALLING = "Aspetto che finisca l'installazione."


class LeftBehindTest(PauseBase):
    """What worked for an upgrade when its runner died, or when the page ended its search."""

    def test_a_search_that_was_cut_is_paused(self):
        """The page ends the program of a search with a SIGTERM, and then pauses what that was making: the record says `running`, and nobody has it."""
        self.write("scripts/overgear", "#!/bin/sh\nsleep %d &\necho ready\nwait\n" % fast.LIVES_S)
        os.chmod(os.path.join(self.repo, "scripts", "overgear"), 0o755)
        groups, hands = [], upgrade.Hands(lambda line: os.kill(os.getpid(), signal.SIGTERM))
        with mock.patch.object(self.hands, "command", lambda argv, started: hands.command(argv, lambda pgid: (groups.append(pgid), started(pgid)))), self.assertRaises(SystemExit):
            self.go(self.made(), until=upgrade.FOREGROUND)
        made = upgrade.Upgrade.open("u1")
        self.assertEqual((made.read()["state"], len(groups), gate.group_alive(groups[0])), ("running", 1, False))
        self.assertEqual(self.pause(), self.is_paused(made))
        self.assertEqual(made.read()["notices"], [])  # he pressed it himself
        self.assertIn("1. Continua\n2. Lascia stare, resta il modello di prima\n", slurp(os.path.join(made.dir, "AGGIORNAMENTO.md")))

    def test_an_adoption_that_a_dead_runner_left_is_waited_for(self):
        """By the next runner, before it looks at what is to be done. The time that a command has to stop its engine is none for an installation: half of one costs more than some minutes."""
        process, ended = self.tells(TELLS % (READY + "time.sleep(1)", 0))
        made, found = self.left_by_a_dead_runner(process, ["bump", "undo", "--", "p1"]), []
        self.phases = lambda runner: bool(found.append((ended(), runner.doc["child"])) or True)
        with mock.patch.object(upgrade, "STOP_S", 0.0):
            self.assertEqual(self.go(made)["state"], "done")
        self.assertEqual((found, process.wait(), self.said.count(INSTALLING)), ([("ended", None)], 0, 1))
        self.assertIn(" leftover\nbump undo -- p1: ", slurp(os.path.join(made.dir, "DIARIO.md")))

    def test_an_adoption_that_is_over_is_not_waited_for(self):
        process, _ = self.tells(TELLS % (READY, 0))
        made = self.left_by_a_dead_runner(process, ["adopt", "mine", "--arm", "arm.json"])
        process.wait()
        self.assertEqual((self.go(made)["state"], INSTALLING in self.said), ("done", False))

    def test_a_command_that_a_dead_runner_left_has_the_time_to_stop_its_engine(self):
        """With no more than `arms.KILL_GRACE_S` it would be killed before its engine is, and leave that on the card."""
        process, ended = self.tells(SLEEPS.replace('tell("cut", 143)', '(time.sleep(0.5), tell("cut", 143))'))
        made = self.left_by_a_dead_runner(process, ["numerics-run", "mine"])
        with mock.patch.object(arms, "KILL_GRACE_S", 0.1):
            self.assertEqual(self.go(made)["state"], "done")
        self.assertEqual((ended(), process.wait(), INSTALLING in self.said), ("cut", 143, False))

    def test_a_pause_that_meets_a_runner_as_it_waits_for_an_adoption_waits_for_it_too(self):
        """The commit ends only once the pause was asked for."""
        asked = os.path.join(upgrade.upgrades_root(), "u1", upgrade.PAUSE_FILE)
        process, ended = self.tells(TELLS % (READY + "while not os.path.exists(sys.argv[2]):\n    time.sleep(0.01)\ntime.sleep(0.3)", 0), asked)
        made = self.left_by_a_dead_runner(process, ["bump", "commit", "--", "p1"])
        he = threading.Thread(target=lambda: fast.until(lambda: INSTALLING in self.said) and self.pause(), daemon=True)
        he.start()
        self.go(made)
        self.assertIn(INSTALLING, self.said)  # else he waits for these words
        he.join(fast.HANG_S)
        self.is_paused(made)
        self.assertEqual((ended(), process.wait()), ("ended", 0))


class PausedTest(AnswersBase):
    """The question of a pause: he goes on, or leaves the model."""

    def listed(self, *upgrades: str) -> None:
        """PAUSED.json as `overgear pause` leaves it."""
        leave({"at": "2026-12-22T09:00:00+01:00", "works": [], "batches": [], "upgrades": list(upgrades)}, jobs.paused_file())

    def test_a_paused_upgrade_can_be_left(self):
        """The page adds one model at a time: the next name is taken once this one is left. What a pause of everything had written down no longer starts it."""
        doc = self.come_to("paused")
        self.listed("u1", "u7")
        after = self.pressed(doc, 2, STAYS)
        self.assertEqual((after["state"], after["installed"], jobs.paused()["upgrades"]), ("stopped", None, ["u7"]))
        self.listed("u1")  # and an old list starts nothing either
        said = []
        self.assertEqual((pause.resume(self.launcher_config, said.append), said, self.started, jobs.paused()["upgrades"]), (0, ["Non c'è niente da riprendere."], [], []))
        self.hands.plays["duel"] = self.play_duel
        self.assertEqual((self.upgraded()["id"], upgrade.Upgrade.open("u1").read()["state"]), ("u2", "stopped"))

    def test_to_continue_goes_on_from_the_step_that_was_cut(self):
        doc = self.come_to("paused")
        self.listed("u1")
        after = self.pressed(doc, 1)
        self.assertEqual((after["state"], after["ask"], os.path.exists(jobs.paused_file())), ("running", None, False))
        self.hands.plays["duel"] = self.play_duel
        self.hands.ran.clear()
        self.assertEqual((self.went_on(after)["state"], self.hands.names()), ("waits", ["duel", "new"]))  # for the measures

    def test_an_upgrade_that_he_went_on_with_alone_leaves_the_list(self):
        """`--resume u1` is the same as a press of `Continua` on its card."""
        doc = self.come_to("paused")
        self.listed("u1", "u7")
        code, out, _ = self.run_command("upgrade", "--resume", "u1")
        after = upgrade.Upgrade.open("u1").read()
        self.assertEqual((code, after["state"], after["ask"], self.started, jobs.paused()["upgrades"]), (0, "running", None, [["upgrade-run", "u1"]], ["u7"]))
        self.assertTrue(out.endswith("next: scripts/overgear upgrade-wait u1 j1\n"), out)
        self.refused(doc, 1, upgrade.CHANGED)  # a page that stayed open

    def test_both_ways_to_go_on_take_the_pause_of_its_batch_back(self):
        """The batch is left to the upgrade, which comes to it in its turn. The file of a pause that nobody saw goes too: it would stop the next runner."""
        place = os.path.join(batch.batch_root(), "b1")
        leave({"id": "b1", "state": "paused"}, place, "BATCH.json")
        PauseBase.measured_by(self, "b1")
        doc = self.come_to("paused")
        made = upgrade.Upgrade.open("u1")
        made.write({**doc, "bump": {"id": "p1", "measured": [], "unmeasured": [], "refused": [], "left": None, "commit": None}})
        files = [os.path.join(place, batch.PAUSE_FILE), os.path.join(made.dir, upgrade.PAUSE_FILE)]
        for go_on in (lambda: self.pressed(made.read(), 1), lambda: upgrade.resume("u1")):
            for path in files:
                fsio.write_text(path, "")
            go_on()
            self.assertEqual((made.read()["state"], [path for path in files if os.path.exists(path)]), ("running", []))
            made.write({**made.read(), "state": "paused", "ask": doc["ask"]})
        self.assertEqual(slurp(os.path.join(place, "DIARIO.md")).count("the pause is taken back"), 2)

    def test_show_says_both_ways(self):
        """The answers with their numbers and the command that gives one, and last the one that goes on."""
        self.come_to("paused")
        out = self.run_command("upgrade", "--show", "u1")[1]
        self.assertTrue(out.endswith("\nQuesto aggiornamento è fermo.\n1. Continua\n2. Lascia stare, resta il modello di prima\n"
                                     "Per rispondere: scripts/overgear upgrade --answer u1 u1-q1 <numero>\nnext: scripts/overgear upgrade --resume u1\n"), out)


class EngineTest(PauseBase):
    """`bump adopt` changes files of his repository, and `bump commit` is what makes a commit of them: they are one installation."""

    def setUp(self):
        super().setUp()
        self.measured_by("b1")
        self.checks, module = [], types.ModuleType("overgear.brain")
        module.works_check = lambda model_id, config, directory, runner=None, note=print: self.checks.append(model_id) or self.check()
        module.passed = lambda config: {}
        self.check = lambda: {"passed": True, "why": None, "log": "", "seconds": 1.0}
        for patch in (mock.patch.dict(sys.modules, {"overgear.brain": module}), mock.patch.object(sys.modules["overgear"], "brain", module, create=True),
                      mock.patch.object(upgrade.Runner, "_measure_the_engine", lambda runner, record: self.measures())):
            patch.start()
            self.addCleanup(patch.stop)
        self.measures, self.installs = lambda: None, lambda: None
        self.hands.plays["bump"] = self.play
        self.phases = lambda runner: runner._move_the_engine("newarch") is None
        self.other = self.register(write_model(os.path.join(self.work, "Other-Q4_K_M.gguf"), 5))

    def play(self, argv: list) -> tuple:
        data = bumpfile.load("p1")
        if argv[1] == "adopt":
            data.update(state="adopted", adopt={"started": "", "date": "", "ref_from": "b13448", "steps": [], "basis": {}, "accepted": {}, "mentions": [], "reread": [], "commit": None})
        else:
            data["adopt"]["commit"] = "c" * 40
        leave(data, bumpfile.bump_dir("p1"), "BUMP.json")
        if argv[1] == "adopt":
            self.installs()
        return 0, ""

    def moves(self) -> upgrade.Upgrade:
        """An upgrade that is to move the engine, on which a model runs that is tried and not measured."""
        made = self.campaign_upgrade()
        made.write({**made.read(), "bump": {"id": "p1", "measured": [], "unmeasured": [self.other], "refused": [], "left": None, "commit": None, "newer": False, "breaks": 0, "worked": [], "undo": None}})
        return made

    def test_a_pause_between_an_engine_and_its_commit_waits_for_the_commit(self):
        """Else what the adoption changed would lie in his repository, uncommitted, until he goes on. Whoever stops everything sees an installation all the time, also while the other models are tried in this process."""
        self.installs, seen = self.pause, []

        def check():
            time.sleep(20 * upgrade.POLL_S)  # the runner has looked for the file many times by now
            seen.append(pause._installs(made.read()["child"]))
            return {"passed": True, "why": None, "log": "", "seconds": 1.0}

        self.check, made = check, self.moves()
        self.go(made)
        self.is_paused(made)
        self.assertEqual((self.hands.ran, self.checks, seen), ([["bump", "adopt", "--", "p1"], ["bump", "commit", "--", "p1"]], [self.other], [True]))
        self.assertEqual(bumpfile.load("p1")["adopt"]["commit"], "c" * 40)

    def test_a_pause_before_an_engine_is_installed_installs_none(self):
        """It was asked for while the last measurement ended, and the runner had not looked yet."""
        self.measures, made = self.pause, self.moves()
        with mock.patch.object(upgrade, "POLL_S", fast.LIVES_S):
            self.go(made)
        self.is_paused(made)
        self.assertEqual((self.hands.ran, bumpfile.load("p1")["state"]), ([], "replayed"))

    def test_a_check_that_breaks_leaves_no_installation_in_the_record(self):
        """A pause would wait for the end of it, which is this very process, for ever."""
        def breaks():
            raise ValueError("the launcher is down")

        self.check, made = breaks, self.moves()
        with self.assertRaisesRegex(ValueError, "the launcher is down"):
            self.go(made)
        self.assertIsNone(made.read()["child"])
        self.assertEqual(self.pause()["state"], "paused")


class InstalledTest(PauseBase):
    """A pause waits for an installation, and so it can come when the model is installed already: then the model of before is not what stays."""

    def setUp(self):
        super().setUp()
        self.phases = lambda runner: bool(adopted(self.mine, runner.doc["id"])) and bool(self.pause())

    def leaves(self, made: upgrade.Upgrade) -> tuple:
        """(what the press of the last answer says, the job that it starts, the record after it)."""
        ask = self.is_paused(made)["ask"]
        self.assertEqual((ask["answers"], ask["names"]), (["Continua", LEAVE], {"installed": True}))
        with mock.patch.object(jobs, "submit", return_value="j1"):
            says, job = upgrade.answer(made.state["slug"], ask["id"], 2, self.launcher_config, note=self.said.append)
        doc = made.read()
        self.readable(doc)
        return says, job, doc

    def test_a_pause_that_waited_for_the_adoption_leaves_the_model_installed(self):
        made = self.campaign_upgrade()
        self.go(made)
        says, job, doc = self.leaves(made)
        self.assertEqual((says, job, doc["state"], doc["installed"]["model_id"], doc["notices"]), ("Lasciato stare: il modello resta installato.", None, "done", "test-model-1", []))
        self.assertIn("\n\nIl modello è installato.\n\n", slurp(os.path.join(made.dir, "AGGIORNAMENTO.md")))

    def test_a_check_of_the_brain_that_he_leaves_is_told_as_it_is(self):
        """The first part of it is a tool that the model has to use; when it passed, the model is the motor of overgear by then, and what is left are its exams. The report says which, and how to make the rest."""
        for switched, says, command in ((None, "Il cervello di overgear resta old-1: la prova di test-model-1 non è stata fatta (l'hai fermata tu)", "brain set test-model-1"),
                                        ("2026-12-22T10:00:00+01:00", "Il cervello di overgear è test-model-1, ma la sua prova si è fermata (l'hai fermata tu)", "brain set --resume r1")):
            with self.subTest(switched=switched):
                check = {"id": "r1", "model": "test-model-1", "old": "old-1", "state": "checking", "switched_at": None, "why": None}
                self.launcher_config["claude_code"]["model"] = "test-model-1" if switched else "old-1"
                leave({**check, "state": "examining" if switched else "checking", "switched_at": switched}, paths.lab_root(), "brains", "r1", "BRAIN.json")
                made = self.campaign_upgrade(brain=True)
                made.write({**made.read(), "brain": check})
                self.phases = lambda runner: bool(adopted(self.mine, runner.doc["id"])) and bool(upgrade.pause(made.state["slug"], self.launcher_config))
                self.go(made)
                doc = self.leaves(made)[2]
                self.assertEqual((doc["state"], doc["brain"]["state"], doc["installed"]["brain"]), ("done", "stopped", bool(switched)))
                for part in (says, command):
                    self.assertIn(part, slurp(os.path.join(made.dir, "AGGIORNAMENTO.md")))


class EndTest(ReportBase):
    PICTURES = "- Questo modello sa leggere le immagini; qui è installato senza."

    def test_what_was_installed_is_written_at_the_end(self):
        """The page shows it on the card of the upgrade, and has no other place to read it in."""
        self.assertIsNone(self.made().read()["installed"])
        doc = self.installed()
        found = campaign.Campaign.open(paths.campaign_root(), doc["slug"]).state["invariants"]
        self.assertEqual({**doc["installed"], "tok_s": round(doc["installed"]["tok_s"], 1)}, {"model_id": "test-model-1", "name": "Test-Model-7B", "file": found["model"], "quant": "Q4_K_M", "context": 1048576,
                                                                                               "engine": "llama-vulkan", "tok_s": 71.0, "brain": False, "pictures": False})
        self.assertNotIn(self.PICTURES, self.report(doc))

    def test_a_model_that_reads_pictures_is_said_to_be_installed_without(self):
        """The launcher installs no projector: the file is on the site, beside those of the model or of its original."""
        self.site.publish(ORIGINAL, {WHOLE: 30, "mmproj-Test-Model-7B-F16.gguf": 0.9}, downloads=500)
        doc = self.installed()
        self.assertTrue(doc["installed"]["pictures"])
        self.assertIn(self.PICTURES, self.sections(self.report(doc))["Installato"].splitlines())
        # a runner that was killed before it wrote the end, and a find that is gone since: the model is installed all the same
        made = upgrade.Upgrade.open(doc["id"])
        made.write({**doc, "state": "running", "ask": None, "installed": None})
        shutil.rmtree(find.find_root())
        with mock.patch.object(upgrade.Runner, "_phases", lambda runner: True):
            again = self.go(made)
        self.assertEqual((again["state"], again["installed"]), ("done", {**doc["installed"], "pictures": False}))
        self.assertIn(" pictures\nTraceback", slurp(os.path.join(made.dir, "DIARIO.md")))

    def test_a_campaign_that_was_taken_up_has_the_name_of_its_file(self):
        """He typed no model, and nothing was searched. An older record of an adoption does not name the series that measured it."""
        path = write_model(os.path.join(self.work, "Mine-7B-heretic-Q4_K_M.gguf"), 17)
        campaign.Campaign.create(paths.campaign_root(), path, "Q4_K_M", 8192, "mine")
        doc = self.installed(None, {"campaign": "mine"}, launch=None)
        self.assertEqual({key: doc["installed"][key] for key in ("name", "file", "context", "tok_s", "pictures")}, {"name": "Mine-7B", "file": path, "context": 8192, "tok_s": None, "pictures": False})

    def test_every_step_and_every_phase_has_words(self):
        """The page shows what the last step says: one with no words would stop the runner, and one with a programmer's would tell him nothing."""
        self.assertEqual([name for name in upgrade.DOING if name != upgrade.SEARCH], [*upgrade.STEPS, *campaign.PHASES, "brain"])
        self.assertEqual(len(set(upgrade.DOING.values())), len(upgrade.DOING))
        for says in upgrade.DOING.values():
            self.plain(says)


class PressTest(PauseBase):
    """The last line of a press that did not end with 0, which the page shows him."""

    def setUp(self):
        super().setUp()
        self.press = mock.patch.dict(os.environ, {cli.PRESS_LOG: "/state/logs/overgear-press.log"})

    def test_a_search_that_a_pause_ends_says_so_in_his_words(self):
        """A pause that was typed at a terminal while the page searched. A command is nothing to him."""
        self.hands.plays["find"] = lambda argv: self.pause() and time.sleep(fast.LIVES_S)
        with self.press, mock.patch.object(upgrade, "Hands", side_effect=lambda *args: self.hands):
            code, out, _ = self.run_command("upgrade", "Test Model 7B")
        self.assertEqual((code, out.splitlines()[-1]), (batch.PAUSED_CODE, STOPPED))

    def test_a_name_that_is_refused_ends_in_his_words(self):
        """What he typed in the field of the page is why. The line of the terminal stays, and is the last one when the page has nothing better to say."""
        half, projector = write_model(os.path.join(self.work, "Mine-Q4_K_M-00001-of-00002.gguf"), 9), os.path.join(self.work, "notes.gguf")
        fsio.write_text(projector, "no model")
        for argv, says in ((("/no/such-Q4_K_M.gguf",), "In quel percorso non c'è nessun file."), (("Test", "--quant", "best"), "Questa quantizzazione non esiste: lascia vuoto il campo, la sceglie il programma."),
                           ((half,), "Di quel file manca una parte."), ((projector,), None), ((" ",), None)):
            with self.subTest(argv):
                terminal = self.run_command("upgrade", *argv)
                with self.press:
                    code, out, err = self.run_command("upgrade", *argv)
                self.assertEqual((code, out, err), (1, "", terminal[2] + (says + "\n" if says else "")))
                self.plain(err.splitlines()[-1].removeprefix("overgear: "))
        self.assertFalse(os.path.isdir(upgrade.upgrades_root()))
