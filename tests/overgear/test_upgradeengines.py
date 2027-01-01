"""Tests of what an upgrade does with engines that age, with a card that does not answer and with the model that it adopted (`overgear.upgradeengines`). The bumps, the site and the phases are played,
as in test_upgrade.py and test_settle.py, and so are the sessions of the works check.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from firemine import supervisor
from overgear import again, answers, batch, brain, bumpfile, cli, jobs, paths, powerlog, scout, trees, upgrade, upgradeengines, upgradereport

from . import test_upgrade
from .test_settle import PhasesBase
from .test_upgrade import Killed, UpgradeBase, write_model
from .test_upgradereport import ReportBase, leave

REAL_TRY = upgrade.Runner._try_the_model  # what `UpgradeBase` stands in for
START = {"engine": "llama-next-vulkan", "options": {"max_context": 8192}}
HALF = "overgear: the build stopped in the middle\n"


class AgesBase(UpgradeBase):
    """The bumps of `RuleTest`, whose tests are not made again here, with `bump undo` and a site that publishes releases."""

    save_bump, play_a_bump, brains = test_upgrade.RuleTest.save_bump, test_upgrade.RuleTest.play_bump, None

    def unread(self) -> str:
        """`RuleTest.unread`, also for the second upgrade of a test: every bump goes well, and no build reads the model."""
        self.brains = self.brains or test_upgrade.RuleTest.unread(self)
        self.hands.plays["bump"], self.reasons = self.play_bump, []
        self.second_build_reads("llama")
        return self.brains

    def play_bump(self, argv: list) -> tuple:
        if argv[1] != "undo":
            return self.play_a_bump(argv)
        args = cli.build_parser().parse_args(argv)
        self.assertTrue(args.why or len(argv) == 4)  # the upgrade says why; a person need not
        data = bumpfile.load(args.id)
        self.save_bump({**data, "state": "undone", "undo": {"started": "", "date": "", "steps": [], "why": None, "rebuilt": False, "commit": None}})
        self.second_build_reads("llama")
        return 0, ""

    def bumps(self) -> list:
        """The commands of the bumps that ran, each without the reason of an undo, and none of them after this call."""
        ran = [" ".join(word for word in argv[1:] if not word.startswith("--why=")) for argv in self.hands.ran if argv[0] == "bump"]
        self.hands.ran.clear()
        return ran

    def next_day(self, made: upgrade.Upgrade, newest: str) -> dict:
        """The upgrade goes on, with the release of the day `newest` as the newest one."""
        with mock.patch.object(scout, "mirror", return_value="/mirror"), mock.patch.object(bumpfile, "resolve", return_value={"ref": "b15000", "sha": "e" * 40, "date": newest}), \
             mock.patch.object(scout, "_git", return_value="2026-12-20T10:00:00+01:00\n"):  # the day of the pin
            return self.go(made)


class ReleaseTest(AgesBase):
    def test_a_new_architecture_moves_the_engine_that_no_model_uses(self):
        """It has no patch, so nothing has to be measured on it to carry it over, and a bump with no model builds it and starts it."""
        with mock.patch.object(self, "register", return_value=None):
            self.unread()
        self.assertEqual((self.upgraded(until="bump")["bump"]["measured"], self.bumps()), ([], ["new --for-arch=newarch -- llama-next", "run --driver=local -- p1", "adopt -- p1", "commit -- p1"]))

    def test_one_model_is_measured_when_neither_the_brain_nor_the_chats_is_on_it(self):
        first = self.unread()
        other = self.register(write_model(os.path.join(self.work, "Other-Q4_K_M.gguf"), 5), start=START)
        self.launcher_config["claude_code"]["model"] = None
        self.status = {"engine": {"state": "ready", "model_id": self.register(write_model(os.path.join(self.work, "Chat-Q4_K_M.gguf"), 5))}}  # the chat's, on another engine
        with mock.patch.object(brain, "works_check", return_value={"passed": True, "why": None}) as tried:
            record = self.upgraded(until="bump")["bump"]
        self.assertEqual((len(record["measured"]), sorted(record["measured"] + record["unmeasured"])), (1, sorted([first, other])))
        self.assertEqual([call.args[0] for call in tried.call_args_list], record["unmeasured"])

    def beside(self, passed: bool) -> str:
        """A model on the engine that he does not use now, with the works check of an earlier day."""
        self.unread()
        chat, other = (self.register(write_model(os.path.join(self.work, name + "-Q4_K_M.gguf"), 5), start=START) for name in ("Chat", "Other"))
        self.status = {"engine": {"state": "ready", "model_id": chat}}
        record = brain.load(brain.new(other, self.launcher_config))
        brain._save({**record, "state": "done", "engine": START["engine"], "file": brain._file_of(os.path.join(self.work, "Other-Q4_K_M.gguf")), "works": {"passed": passed, "why": None, "log": "", "seconds": 1.0}})
        return other

    def test_a_model_that_no_longer_works_on_the_new_engine_undoes_it(self):
        self.beside(True)
        with mock.patch.object(brain, "works_check", return_value={"passed": False, "why": "no answer"}):
            doc = self.upgraded()
        self.assertEqual(self.bumps()[2:], ["adopt -- p1", "undo -- p1"])  # and nothing of it was committed
        self.assertEqual((doc["state"], doc["wait"]["what"], doc["waits_for"], doc["bump"]["left"]), ("waits", "engine", "Aspetto un motore più nuovo: con b14000 Other non funziona più.", None))

    def test_a_model_that_had_failed_before_undoes_nothing(self):
        self.beside(False)
        with mock.patch.object(brain, "works_check", return_value={"passed": False, "why": "no answer"}):
            doc = self.upgraded(until="bump")
        self.assertEqual((self.bumps()[2:], doc["bump"]["commit"]), (["adopt -- p1", "commit -- p1"], "c" * 40))

    def test_what_worked_before_is_known_from_before_the_engine_changed(self):
        """The first try of the adoption stopped half way: the second finds the new engine under the models."""
        other = self.beside(True)
        broken = [HALF]

        def play(argv):
            if argv[1] == "adopt" and broken:
                self.save_bump({**bumpfile.load("p1"), "state": "adopting"})
                return 1, broken.pop()
            return self.play_bump(argv)

        self.hands.plays["bump"] = play
        with mock.patch.object(brain, "works_check", return_value={"passed": False, "why": "no answer"}), mock.patch.object(brain, "passed", side_effect=[[other], []]):
            doc = self.upgraded()
        self.assertEqual((self.bumps()[2:], doc["bump"]["worked"]), (["adopt -- p1", "adopt -- p1", "undo -- p1"], [other]))

    def stops(self, says: str = HALF) -> None:
        """Every adoption stops half way."""
        self.unread()

        def play(argv):
            if argv[1] != "adopt":
                return self.play_bump(argv)
            self.save_bump({**bumpfile.load("p1"), "state": "adopting"})
            return 1, says

        self.hands.plays["bump"] = play

    def test_an_adoption_that_stops_half_way_twice_is_undone(self):
        self.stops()
        doc = self.upgraded()
        self.assertEqual(self.bumps()[2:], ["adopt -- p1", "adopt -- p1", "undo -- p1"])
        self.assertEqual((doc["state"], doc["wait"]["what"], doc["waits_for"]), ("waits", "engine", "Aspetto un motore più nuovo: la versione b14000 non si riesce a installare."))

    def test_what_is_in_the_way_of_an_adoption_is_no_fault_of_the_release(self):
        for says, state in ((self.power_off(), "asks"), ("overgear: launcher answered 503 card_stuck: %s\n" % supervisor.CARD_STUCK, "waits")):
            with self.subTest(state):
                self.stops(says)
                doc = self.upgraded()
                self.assertEqual((doc["state"], doc["bump"]["breaks"], doc["bump"]["undo"]), (state, 0, None))
                self.assertNotIn("undo -- p1", self.bumps())
                os.rename(bumpfile.bumps_root(), bumpfile.bumps_root() + state)

    def test_an_undo_that_was_cut_is_gone_on_with(self):
        """Killed before the engine is back, or after it and before the record says why."""
        for after in (False, True):
            with self.subTest(after=after):
                self.stops()
                play = self.hands.plays["bump"]

                def dies(argv):
                    if argv[1] != "undo":
                        return play(argv)
                    if after:
                        play(argv)
                    raise Killed

                made, self.hands.plays["bump"] = self.made(), dies
                with self.assertRaises(Killed):
                    self.go(made)
                self.bumps()
                self.hands.plays["bump"] = play
                doc = self.go(made)
                self.assertEqual((doc["wait"]["what"], self.bumps()), ("engine", [] if after else ["undo -- p1"]))
                self.assertIn("non si riesce a installare", doc["waits_for"])
                os.rename(bumpfile.bumps_root(), "%s-%s" % (bumpfile.bumps_root(), after))

    def test_a_release_that_failed_is_not_tried_again(self):
        """One that was undone by the rules or by hand, and one that did not pass the measurements: only the newest release takes its place, a week later."""
        def by_hand(made):
            self.go(made, until="bump")
            self.play_bump(["bump", "undo", "--", "p1"])

        for name, begin in (("refused", lambda made: None), ("undone", lambda made: None), ("by hand", by_hand)):
            with self.subTest(name):
                self.stops() if name == "undone" else self.unread()
                if name == "refused":
                    self.reasons = ["the series of the brain says slower"]
                made = self.made()
                begin(made)
                first = self.go(made)
                self.assertEqual((first["state"], first["aged"]["pin"], first["aged"]["date"]), ("waits", "b" * 40, "2026-12-20"))
                self.bumps()
                self.hands.plays["bump"], self.reasons = self.play_bump, []
                doc = self.next_day(made, "2026-12-26T09:00:00+01:00")  # 6 days after the one that failed
                self.assertEqual((doc["state"], doc["waits_for"], doc["wait"]["what"], self.bumps()), ("waits", first["waits_for"], first["wait"]["what"], []))
                self.assertEqual(len(doc["notices"]), len(first["notices"]))
                doc = self.next_day(made, "2026-12-28T09:00:00+01:00")
                self.assertEqual((self.bumps()[0], doc["bump"]["id"], doc["aged"]), ("new -- llama-next", "p2", None))
                self.assertEqual((doc["bump"]["commit"], self.files_of(doc)), ("c" * 40, ["Q4_K_M", "Q4_K_S"]))
                os.rename(bumpfile.bumps_root(), "%s-%s" % (bumpfile.bumps_root(), name))

    def test_a_site_that_does_not_answer_makes_no_new_bump(self):
        self.unread()
        self.reasons = ["slower"]
        made = self.made()
        self.go(made)
        self.bumps()
        with mock.patch.object(scout, "mirror", side_effect=scout.ScoutError("no network")):
            self.assertEqual((self.go(made)["state"], self.bumps()), ("waits", []))
        self.assertIn("no network", self.journal(made.state["slug"]))

    def test_a_newer_release_that_was_cut_is_gone_on_with(self):
        """Also when the engine of now reads the model, as for one that repeats itself."""
        self.unread()
        self.reasons = ["slower"]
        made = self.made()
        self.go(made)
        self.reasons = []

        def dies(argv):
            if argv[1] == "run":
                raise Killed
            return self.play_bump(argv)

        self.hands.plays["bump"] = dies
        with self.assertRaises(Killed):
            self.next_day(made, "2027-01-05")
        self.hands.plays["bump"] = self.play_bump
        self.second_build_reads("llama", "newarch")
        self.bumps()
        self.assertEqual((self.go(made)["bump"]["id"], self.bumps()[-2:]), ("p2", ["adopt -- p2", "commit -- p2"]))


class RepeatsTest(AgesBase, PhasesBase):
    """A model that repeats itself without end with every engine of its baseline."""

    def setUp(self):
        super().setUp()
        self.ages = {"llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip"}
        self.speeds = {name: (75.1, 120.0) for name in self.ages}

    def turns(self) -> None:
        self.failed = {name: answers.ENDLESS + ": 9 of 10 long answers turn in a circle (u2), so its speed is no speed" for name in self.ages}

    def test_a_model_that_repeats_itself_on_an_engine_with_patches_ends_with_its_reason(self):
        self.turns()
        doc = self.upgraded("test model 7b")
        self.assertEqual((doc["state"], doc["notices"][-1]["says"]), ("failed", "«test model 7b» ripete le stesse parole senza fine con ogni motore di questo PC."))
        self.assertEqual((len(doc["campaigns"]), doc["ask"]["what"]), (2, "discard"))  # each file was tried
        self.assertIn("Q4_K_M ripete le stesse parole senza fine: provo Q4_K_S.", [rule["says"] for rule in doc["rules"]])
        self.assertIn("## Non riuscito", upgradereport.text(upgrade.Upgrade.open(doc["id"]).dir, doc))

    def test_one_engine_that_repeats_itself_is_not_the_model(self):
        self.failed = {"llama-hip": answers.ENDLESS + ": all"}
        self.assertEqual(self.upgraded()["state"], "done")

    def test_a_campaign_that_was_taken_up_is_a_question(self):
        self.turns()
        doc = self.go(self.taken())
        self.assertEqual((doc["ask"]["what"], doc["ask"]["names"]["why"]), ("failed", "baseline"))

    def test_a_newer_release_is_waited_for_when_one_engine_alone_reads_the_model(self):
        """The architecture is known to the second llama.cpp alone. The files are there and are not downloaded again; each gets a new campaign on the new release."""
        self.unread()
        self.second_build_reads("llama", "newarch")
        self.turns()
        made = self.made()
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["wait"]["what"], doc["waits_for"], doc["slug"], self.bumps()), ("waits", "engine", upgradeengines.REPEATS, None, []))
        self.assertEqual(self.next_day(made, "2026-12-26")["state"], "waits")  # 6 days after the pin
        self.assertEqual(self.bumps(), [])
        fetched, self.failed = list(self.site.downloads), {}
        doc = self.next_day(made, "2026-12-28")
        self.assertEqual((doc["state"], self.site.downloads, len(doc["campaigns"]), self.files_of(doc)), ("done", fetched, 3, ["Q4_K_M", "Q4_K_S"]))
        self.assertEqual(self.bumps()[0], "new -- llama-next")
        self.assertNotIn("repeats", str(doc["files"]))

    def test_an_engine_that_was_moved_since_is_tried_at_once(self):
        self.unread()
        self.second_build_reads("llama", "newarch")
        self.turns()
        made = self.made()
        self.go(made)
        self.bumps()
        self.failed = {}
        with mock.patch.object(trees, "pin", return_value="f" * 40):
            self.assertEqual((self.go(made)["state"], self.bumps()), ("done", []))


class CardTest(AgesBase):
    def test_a_card_that_does_not_answer_is_waited_for_until_a_restart(self):
        """Not a step that failed twice: nothing but a restart ends it, so nothing is tried in the same boot, at any hour."""
        said = "overgear: launcher answered 503 card_stuck: %s\n" % supervisor.CARD_STUCK
        for name, status in ((said, {"engine": {}}), ("overgear: it died\n", {"engine": {"state": "stuck"}})):
            with self.subTest(name):
                made = self.made()
                self.status = status
                self.hands.plays["duel"] = lambda argv: (1, name)
                with mock.patch.object(powerlog, "boot_id", return_value="boot-1"):
                    doc = self.go(made)
                    self.assertEqual((doc["state"], doc["questions"], doc["waits_for"]), ("waits", 1, "Aspetto che la scheda video risponda: riavvia il PC."))
                    self.assertEqual({key: doc["wait"][key] for key in ("what", "boot_id")}, {"what": "card", "boot_id": "boot-1"})
                    self.hands.ran.clear()
                    self.assertEqual((self.go(made), self.hands.ran), (doc, []))
                with mock.patch.object(powerlog, "boot_id", return_value="boot-2"):
                    again = self.go(made)
                    self.assertEqual((again["state"], again["wait"]["boot_id"], self.hands.names().count("duel")), ("waits", "boot-2", 1))
                    self.assertEqual(len(again["notices"]), 1)  # it is news once
                self.status, self.hands.plays["duel"] = {"engine": {}}, self.play_duel
                with mock.patch.object(powerlog, "boot_id", return_value="boot-3"):
                    again = self.go(made)
                self.assertEqual((again["waits_for"], again["wait"]), ("Aspetto le misure.", None))

    def test_a_bump_that_stops_for_the_card_waits_for_the_card(self):
        self.unread()
        self.hands.codes, self.status = [batch.STOPPED_CODE] * upgrade.BUMP_RUNS, {"engine": {"state": "stuck"}}
        self.assertEqual(self.upgraded()["wait"]["what"], "card")

    def test_a_pause_of_one_that_waits_for_the_card_is_taken(self):
        made = self.made()
        self.hands.plays["duel"] = lambda argv: (1, supervisor.CARD_STUCK)
        with mock.patch.object(powerlog, "boot_id", return_value="boot-1"):
            self.go(made)
            with mock.patch.object(upgrade, "_who_has_the_card", return_value=[]):
                self.assertEqual(upgrade.pause(made.state["slug"], self.launcher_config, self.said.append)["state"], "paused")
        self.assertIsNone(made.read()["wait"])


class WorksTest(ReportBase):
    """The one real tool call after every adoption."""

    def setUp(self):
        super().setUp()
        self.ends, self.made_ = [], []
        for patch in (mock.patch.object(upgrade.Runner, "_try_the_model", REAL_TRY), mock.patch.object(brain, "resolve", side_effect=lambda words, config: words), mock.patch.object(brain, "run", self.run_brain)):
            patch.start()
            self.addCleanup(patch.stop)

    def run_brain(self, brain_id: str, config: dict, note=print, check_only: bool = False) -> dict:
        self.made_.append((brain_id, check_only))
        end = self.ends.pop(0)
        if isinstance(end, BaseException):
            raise end
        works = None if end[0] is None else {"passed": end[0], "why": end[1], "log": "", "seconds": 1.0}
        return {**brain.load(brain_id), "works": works, "state": {None: "stopped", True: "done", False: "kept"}[end[0]], "why": end[1]}

    def test_every_adoption_is_tried_once_and_a_failure_undoes_nothing(self):
        ends = (((True, None), True, "Prova di funzionamento superata: ha usato uno strumento e ha risposto."),
                ((False, "non ha usato lo strumento"), False, "Prova di funzionamento non superata (non ha usato lo strumento): resta installato per la chat, e overgear non lo userà per il codice."),
                ((None, "la scheda video è prenotata"), None, "Prova di funzionamento non fatta (la scheda video è prenotata): la rifaccio stanotte."),
                (brain.BusyError("busy", "sto già provando un altro modello"), None, "Prova di funzionamento non fatta (sto già provando un altro modello): la rifaccio stanotte."))
        for number, (end, passed, says) in enumerate(ends, 1):
            with self.subTest(says):
                self.ends = [end]
                doc = self.installed()
                self.assertEqual((doc["works"]["passed"], doc["works"]["model"], self.made_[-1]), (passed, "test-model-1", ("r%d" % number, True)))
                self.assertEqual((doc["steps"][-1]["name"], doc["steps"][-1]["state"], doc["steps"][-1]["says"]), ("works", "done", says))
                parts = self.sections(self.report(doc))
                self.assertEqual((parts["Prova"], "Installato" in parts), ("- " + says, True))
                if doc["works"]["passed"] is not None:  # one that judged nothing is made again
                    self.go(upgrade.Upgrade.open(doc["id"]))
                self.assertEqual(len(self.made_), number)

    def test_a_check_that_was_cut_is_gone_on_with(self):
        self.ends = [Killed(), (True, None)]
        with self.assertRaises(Killed):
            self.installed()
        made = upgrade.Upgrade.open("u1")
        self.assertEqual((made.read()["state"], made.read()["works"]["id"]), ("running", "r1"))
        with mock.patch.object(upgrade.Runner, "_phases", return_value=True):
            self.go(made)
        self.assertEqual((self.made_, made.read()["works"]["passed"]), ([("r1", True)] * 2, True))

    def test_the_check_of_the_brain_is_the_one_check(self):
        """`--brain` begins with the same one: it is not made twice, and the report has it."""
        for end in ((True, None), (False, "non ha usato lo strumento"), (None, "sta misurando")):
            with self.subTest(end):
                self.ends = [end]
                doc = self.installed(asked={"brain": True})
                self.assertEqual((doc["works"]["passed"], self.made_[-1][1], self.ends), (end[0], False, []))
                self.assertIn("Prova", self.sections(self.report(doc)))

    def test_a_check_that_was_not_made_is_made_by_the_next_continue(self):
        """Of the newest upgrade that has one, when no other command has judged the model since; it changes the report and not the state."""
        self.ends = [(None, "sta misurando"), (None, "sta misurando"), (False, "non risponde")]
        doc = self.installed()
        made = upgrade.Upgrade.open(doc["id"])
        self.assertEqual(self.continues(), [["upgrade-run", doc["id"]]])
        self.assertEqual(self.go(made)["works"]["passed"], None)  # still nothing: the day after
        for stop, value in ((mock.patch.object(brain, "judged_since", return_value=True), None), (mock.patch.object(upgrade, "missing_limits", return_value=["un limite"]), None),
                            (mock.patch.object(jobs, "paused", return_value={"works": [], "batches": [], "upgrades": [doc["id"]]}), None),
                            (mock.patch.object(batch, "in_window", return_value=False), {"start": "22:00", "end": "07:00"})):
            self.launcher_config["overgear"] = {"window": value} if value else {}
            with stop:
                self.assertEqual(self.continues(), [])
        self.launcher_config["overgear"] = {}
        self.assertEqual(self.continues(), [["upgrade-run", doc["id"]]])
        judged = self.go(made)
        self.assertEqual((judged["state"], judged["steps"], judged["works"]["passed"], judged["works"]["id"]), ("done", doc["steps"], False, "r3"))
        self.assertIn("non superata (non risponde)", self.report(judged))
        self.assertEqual(self.continues(), [])

    def test_an_upgrade_that_ended_before_there_was_a_check_stops_nobody(self):
        """`--continue` reads the records of all of them, also of those that an earlier overgear wrote."""
        self.ends = [(True, None)]
        made = upgrade.Upgrade.open(self.installed()["id"])
        made.write({key: value for key, value in made.read().items() if key != "works"})
        self.assertEqual(self.continues(), [])

    def continues(self) -> list:
        """The words of the jobs that `upgrade --continue` starts."""
        with mock.patch.object(jobs, "submit") as submit, mock.patch.object(powerlog, "examine"):
            again.go_on(self.launcher_config, self.said.append)
        return [call.args[1] for call in submit.call_args_list]

    def test_the_open_bugs_are_in_the_report(self):
        self.ends = [(True, None)]
        doc = self.installed()
        bugs = [{"number": n, "title": "newarch turns\nin a circle %d" % n, "url": "https://example.org/%d" % n, "comments": 1, "updated": ""} for n in range(4)]
        leave({"arch": "newarch", "issues": {"llama": {"issues": bugs}, "llama-next": {"issues": bugs}}}, paths.campaign_root(), doc["slug"], "engines", "ENGINES.json")
        lines = [line for line in self.of(doc)["Da provare"].splitlines() if "Problemi aperti" in line]
        self.assertEqual((len(lines), lines[0]), (5, "- Problemi aperti su newarch nel motore: newarch turns in a circle 0 (https://example.org/0)"))
        leave({"arch": "llama", "issues": None}, paths.campaign_root(), doc["slug"], "engines", "ENGINES.json")
        self.assertNotIn("Problemi aperti", self.of(doc)["Da provare"])


if __name__ == "__main__":
    unittest.main()
