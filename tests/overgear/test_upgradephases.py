"""Tests of what the runner of an upgrade does with the ten phases of its campaign: the order of the commands, what stops them, and how a run that was cut goes on. What each step decides is in
test_settle.py, whose fake machine and played jobs these tests use.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import unittest
from unittest import mock

from firemine.registry import Registry
from overgear import campaign, choose, fsio, hours, launcher, paths, powerlog, quality, remedies, settle, stats, upgrade

from .test_launcher import FakeLauncher
from .test_settle import CONFIRM, MILLION, ONE, THREADS, TWO, PhasesBase, read
from .test_upgrade import Killed, slurp

REAL_RESERVATION = launcher.reservation  # what `PhasesBase.reserved` stands in for


class RoadTest(PhasesBase):
    """The way from the name to the installed model."""

    def test_a_campaign_goes_from_intake_to_adopt_with_no_question(self):
        self.moves = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}
        doc = self.upgraded("test model 7b")
        self.assertEqual((doc["state"], [notice["says"] for notice in doc["notices"]]), ("done", ["«test model 7b» è installato: 1.048.576 token di contesto."]))
        self.assertEqual((doc["questions"], doc["ask"]["what"]), (1, "discard"))  # beside its end: what it brought and nobody uses now
        slug, name = "test-model-7b-heretic-q4-k-m", "u1-test-model-7b"
        self.assertEqual(self.hands.names()[:7], ["find", "find", "fetch", "fetch", "fetch", "duel", "new"])
        self.assertEqual(self.ran(), [*(line.replace("theirs", name) for line in ONE), *TWO, "confirm same --old base --new same " + CONFIRM, "confirm numbers --old same --new numbers " + CONFIRM, "decide confirm",
                                      "numerics --base same --arm numbers", "decide numerics", "adopt --arm numbers"])
        self.assertEqual([(step["name"], step["state"]) for step in doc["steps"]], [(step, "done") for step in (*upgrade.STEPS, *campaign.PHASES)])
        made = campaign.Campaign.open(paths.campaign_root(), slug)
        self.assertEqual({phase: entry["status"] for phase, entry in made.state["phases"].items()}, dict.fromkeys(campaign.PHASES, "done"))
        self.assertEqual({which for which, _ in self.hands.waited}, {name, slug})
        # the intake judges the engines by the memory that is free, the numerics plan by it the two starts that they compare, and the adoption is refused beside an engine
        self.assertEqual(self.stops, [at for at, argv in enumerate(self.hands.ran) if argv[0] in ("intake", "numerics", "adopt")])
        self.assertEqual([self.said_of(doc, phase) for phase in campaign.PHASES],
                         ["Letto: 2 motori lo possono far andare", "Rifiuta 4 richieste su 100; sceglie la stessa parola dell'originale nel 98,5 % dei casi", "Lo fa andare llama-vulkan e llama-hip",
                          "Nessun file lo fa scrivere più in fretta", "Parte da 94,9 token al secondo con llama-vulkan", "Ho visto dove va il tempo",
                          "Provate %d impostazioni: 2 da confermare" % len(read(made.dir, "screen", "SCREEN.json")["arms"]),
                          "Confermate: da 75,1 a 77,3 token al secondo (+3,0 %)", "Le risposte non cambiano", "Installato con llama-vulkan: 77,0 token al secondo"])

    def test_what_the_launcher_says_of_its_card_is_for_the_journal(self):
        """It is English, and the terminal and the log of the job have only sentences that he reads."""
        doc = self.go(self.taken())
        self.assertIn(launcher.RESERVED, self.journal(doc))
        self.assertNotIn(launcher.RESERVED, self.said)

    def test_the_end_is_the_adoption_and_not_improve(self):
        """`next` goes on with the loop that looks for more speed, once the model was tried, and that is no part of an installation."""
        with mock.patch.object(campaign.Campaign, "_works_step", lambda made: None), mock.patch.object(campaign.Campaign, "_improve_step", lambda made: "scripts/overgear improve mine"):
            doc = self.go(self.taken())
            self.assertEqual(campaign.Campaign.open(paths.campaign_root(), "mine").next_step(), "scripts/overgear improve mine")
        self.assertEqual((doc["state"], self.ran()[-1], self.ran("improve")), ("done", "adopt --arm base", []))
        ran = len(self.hands.ran)
        self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual(len(self.hands.ran), ran)

    def test_a_campaign_that_is_taken_up_is_left_to_the_job(self):
        """Whoever typed the command gets the prompt back: the phases take hours."""
        doc = self.go(self.taken(), until=upgrade.FOREGROUND)
        self.assertEqual((doc["state"], [step["name"] for step in doc["steps"]], self.hands.ran), ("running", ["limits"], []))
        self.assertEqual(self.go(upgrade.Upgrade.open(doc["id"]))["state"], "done")

    def test_refusals_over_the_limit_take_the_next_file(self):
        self.refusals, steps = {"Q4_K_M": 40}, []
        self.hands.plays["new"] = lambda argv: (steps.append([step["name"] for step in upgrade.Upgrade.open("u1").read()["steps"]]), self.hands.real(argv))[1]
        doc = self.upgraded()
        self.assertEqual(steps, [list(upgrade.STEPS)] * 2)  # what he reads while the second is made has no phase of the first
        self.assertNotIn("Traceback", slurp(os.path.join(upgrade.Upgrade.open("u1").dir, "DIARIO.md")))  # `quality` ends with exit code 5 then, and has done its work
        del self.hands.plays["new"]
        first, second = "test-model-7b-heretic-q4-k-m", "test-model-7b-heretic-q4-k-s"
        left = [argv for argv in self.hands.ran if first in argv]
        self.assertEqual([argv[0] for argv in left], ["intake", "decide", "refusals", "quality", "note"])
        self.assertEqual((doc["state"], doc["slug"], self.files_of(doc)), ("done", second, ["Q4_K_S", "Q4_K_M"]))
        self.assertEqual([[entry.get(key) for key in ("refusals", "prompts", "slug")] for entry in doc["files"]], [[None, None, None], [40, 100, first]])
        self.assertEqual([(step["name"], step["state"]) for step in doc["steps"]], [(step, "done") for step in (*upgrade.STEPS, *campaign.PHASES)])
        says = "Q4_K_M rifiuta 40 richieste su 100: provo Q4_K_S."
        self.assertEqual([rule["says"] for rule in doc["rules"] if rule["what"] == "refusals"], [says])
        directory = os.path.join(paths.campaign_root(), first)
        for name in ("PIANO.md", "DIARIO.md"):
            self.assertIn(says + " (upgrade u1)", slurp(os.path.join(directory, name)))
        self.assertEqual(campaign.Campaign.open(paths.campaign_root(), first).state["phases"]["quality"]["status"], "running")  # nothing decided that it is good
        self.assertEqual((doc["campaigns"], doc["ask"]["what"]), ([first, second], "discard"))

    def test_when_every_file_refuses_he_can_take_the_one_that_refuses_the_fewest(self):
        """In the campaign that counted it, which goes on with his words."""
        self.refusals = {"Q4_K_M": 11, "Q4_K_S": 40}
        doc = self.upgraded()
        first, second = "test-model-7b-heretic-q4-k-m", "test-model-7b-heretic-q4-k-s"
        his = "Installa Test-Model-7B-heretic-Q4_K_M.gguf così com'è (11 rifiuti su 100)"
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["answers"], doc["slug"]), ("asks", "abliterated", [his, upgrade.LAST], second))
        self.assertIn("counted: Q4_K_S 40 of 100, Q4_K_M 11 of 100", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))
        ran = len(self.hands.ran)
        doc = self.go(self.answer(doc, 1))
        self.assertEqual((doc["state"], doc["slug"], self.files_of(doc), doc["campaigns"]), ("done", first, ["Q4_K_M"], [first, second]))
        self.assertEqual([" ".join(argv[:2] if argv[0] == "decide" else argv) for argv in self.hands.ran[ran:ran + 2]],
                         ["quality %s --duel %s --not-abliterated-ok=%s" % (first, doc["duel"], his), "decide " + first])
        self.assertIn("«%s»" % his, campaign.Campaign.open(paths.campaign_root(), first).state["phases"]["quality"]["decision"])

    def test_a_campaign_that_was_taken_up_has_no_other_file(self):
        self.refusals = {"Q4_K_M": 40}
        doc = self.go(self.taken())
        his = "Installa Test-Model-7B-abliterated-Q4_K_M.gguf così com'è (40 rifiuti su 100)"
        self.assertEqual((doc["ask"]["what"], doc["ask"]["answers"], self.ran()[-1]), ("abliterated", [his, upgrade.LAST], "quality --duel theirs"))
        doc = self.go(self.answer(doc, 1))
        self.assertEqual((doc["state"], doc["slug"], doc["campaigns"], self.ran("quality")[-1]), ("done", "mine", [], "quality --duel theirs --not-abliterated-ok=" + his))

    def test_an_unread_architecture_is_bumped_and_the_intake_is_made_again(self):
        """The step `bump` of an upgrade comes before its campaign; a campaign that was taken up can be of a model that nothing reads."""
        moved = []

        def move(runner, arch):
            moved.append((arch, len(self.hands.ran)))
            self.second_build_reads("llama", *archs)

        self.speeds["llama-next-vulkan"] = self.speeds["llama-next-hip"] = (50.0, 60.0)
        for archs in (("newarch",), ()):
            with self.subTest(archs), mock.patch.object(upgrade.Runner, "_move_the_engine", move):
                moved.clear()
                self.second_build_reads("llama")
                doc = self.go(self.taken(arch="newarch"))
                again = "reopen intake no engine read the architecture newarch when this intake was made, and one of them has moved since (upgrade %s)" % doc["id"]
                if archs:
                    self.assertEqual((self.ran()[:len(ONE)], doc["state"]), ([*ONE[:6], again, *ONE[:2], *ONE[5:7]], "done"))
                    self.assertIn("lo fanno andare llama-next-vulkan e llama-next-hip", self.decided("intake"))
                    self.assertIn("llama-next-vulkan", self.decided("engines"))
                else:  # the release that came out does not read it either: `_bump` waits for one that does
                    self.assertEqual((self.ran(), doc["state"]), (ONE[:6], "waits"))
                self.assertEqual(moved, [("newarch", 6)])
                self.assertNotIn("Traceback", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))  # `engines` ends with exit code 1 then, and has done its work
        # an engine that reads it by now, and does not run it: it was moved once, and moving it again would say the same
        self.second_build_reads("llama")
        with mock.patch.object(upgrade.Runner, "_bump", lambda runner: moved.append("again")):
            moved.clear()
            doc = self.go(self.taken(arch="newarch"))
        self.assertEqual((moved, doc["state"], doc["waits_for"]), (["again"], "waits", "Aspetto che esca un motore che sappia farlo funzionare."))

    def test_no_command_ever_has_force_or_rule(self):
        """What would weaken a verdict, and the words that only the user can say."""
        self.moves = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}, "ub1024": {"u2": 5}, "ub1536": {"u2": 6}, "ub2048": {"u2": 7}}
        words = ("--force", "--rule", "--no-recipe", "--not-abliterated-ok", "--engine-numerics-ok", "--after-power-off", "--despite")
        for tables in ({}, {"gate": {"numbers": False}}, {"confirms": {name: {"u2": ("not evaluated (it stopped)", 0.0)} for name in settle.STEPS}},
                       {"disturbed": {"llama-hip"}, "speeds": {**self.speeds, "llama-hip": (90, 130)}}, {"refusals": {"Q4_K_M": 40}}):
            with self.subTest(tables):
                for name, table in tables.items():
                    setattr(self, name, table)
                self.upgraded() if "refusals" in tables else self.go(self.taken())
                ran = [word for argv in self.hands.ran for word in argv if argv[0] != "new"]  # `new` is of the steps before
                self.assertGreater(len(ran), 60)
                self.assertEqual([word for word in ran if word.split("=")[0] in words], [])


class CutTest(PhasesBase):
    """A run that ends in the middle of the campaign: the next one goes on from the files."""

    def test_a_runner_that_dies_at_every_command_goes_on_from_the_files(self):
        """Before the command, or when it has done its work: the same commands, each decision once, and every phase told."""
        self.moves = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}
        self.go(self.taken())
        whole = self.ran()
        for after in (False, True):
            with self.subTest(after=after):
                made, died, real = self.taken(), [], self.hands.command

                def dies(argv, started=lambda pgid: None, after=after):
                    if argv in died:
                        return real(argv, started)
                    died.append(argv)
                    if after:
                        real(argv, started)
                    raise Killed

                with mock.patch.object(self.hands, "command", dies):
                    while True:
                        try:
                            doc = self.go(made)
                            break
                        except Killed:
                            self.assertLess(len(died), 40)
                ran = self.ran()
                self.assertEqual(ran, whole)
                self.assertEqual((doc["state"], [step["name"] for step in doc["steps"]], {step["state"] for step in doc["steps"]}), ("done", ["limits", *campaign.PHASES], {"done"}))
                plan = slurp(os.path.join(self.mine.dir, "PIANO.md"))
                self.assertEqual(plan.count("\n- "), 9)  # one note a phase; `adopt` writes its own decision

    def test_a_running_job_of_a_campaign_taken_up_is_waited_for(self):
        """A driver left its series running: nothing is submitted beside it, and nothing is decided before it ends."""
        made = self.taken()
        self.go(made, until=upgrade.FOREGROUND)
        for argv in (["intake", "mine"], ["decide", "mine", "intake", "it runs"]):
            self.assertEqual(self.hands.command(argv)[0], 0)
        self.hands.command(["refusals", "mine"])  # its job runs
        self.assertEqual(self.mine.running_job(), "j1")
        self.hands.ran.clear()
        doc = self.go(made)
        self.assertEqual((self.hands.waited[0], self.ran()[0], doc["state"]), (("mine", "j1"), "quality --duel theirs", "done"))
        self.assertEqual(self.ran("refusals"), [])

    def test_a_reboot_in_a_series_resumes_it(self):
        made, waited = self.taken(), []

        def wait(dossier, job_id):
            waited.append(read(dossier.dir, "jobs", job_id + ".json")["argv"])
            if waited[-1][:2] == ["series", "run"] and waited[-1][3] == "baseline":  # the machine goes off with it: the job is lost, and its series has begun
                fsio.write_json(os.path.join(dossier.dir, "series", "baseline", "progress.json"), {})
                path = os.path.join(dossier.dir, "jobs", job_id + ".json")
                fsio.write_json(path, {**read(path), "pid": 1, "pid_start": 1})
                raise Killed
            return self.play_job(dossier, job_id)

        with mock.patch.object(self.hands, "wait", wait):
            with self.assertRaises(Killed):
                self.go(made)
            self.hands.ran.clear()
            doc = self.go(made)
        self.assertEqual((self.ran()[:2], waited[2], doc["state"]), (["run -- series resume baseline", "decide baseline"], ["series", "resume", "mine", "baseline"], "done"))

    def test_a_killed_refusal_count_is_run_again(self):
        """Its answers are lost with it, and `quality` has nothing to judge: the line that `next` prints is about `quality` all the same."""
        self.ends["refusals-run"] = [(1, "the engine died\n")]
        doc = self.go(self.taken())
        self.assertEqual((self.ran()[2:5], doc["state"], doc["questions"]), (["refusals", "refusals", "quality --duel theirs"], "done", 0))
        self.assertIn("the engine died", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))

    def test_an_adoption_that_was_cut_after_its_report_is_not_made_again(self):
        """The model is installed by then, with its record and its commit: what is missing is the decision."""
        made, adopts = self.taken(), self.hands.plays["adopt"]

        def dies(argv):
            with mock.patch.object(campaign.Campaign, "decide", side_effect=Killed):
                return adopts(argv)

        self.hands.plays["adopt"] = dies
        with self.assertRaises(Killed):
            self.go(made)
        self.hands.ran.clear()
        doc = self.go(made)
        self.assertEqual((self.ran(), doc["state"], self.said_of(doc, "adopt")), (["decide adopt"], "done", "Installato con llama-vulkan: 77,0 token al secondo"))
        self.assertEqual(self.decided("adopt"), "Installato llama-vulkan su llama-vulkan, commit %s. (upgrade u1)" % ("c" * 40))

    def test_a_job_that_fails_twice_is_a_question(self):
        """And his `Riprova` goes on from there."""
        self.ends["series"] = [(1, "no room\n"), (1, "no room\n")]
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["names"], doc["ask"]["says"]),
                         ("asks", "failed", {"step": "baseline"}, "Questo passo non è riuscito, nemmeno la seconda volta: «Misuro la velocità di partenza»."))
        self.assertEqual(self.ran()[-2:], ["baseline", "run -- series run baseline"])
        self.assertEqual(self.go(self.answer(doc, 1))["state"], "done")

    def test_a_start_that_the_power_log_refuses_is_his_to_allow(self):
        """The refusal of a command and that of a job alike, and his yes is for one start. What the program lets go by itself, after a restart, never comes to such a refusal (test_again.py)."""
        flags, real = [], self.hands.command
        self.hands.command = lambda argv, started=lambda pgid: None: (flags.append((argv[0], os.environ.get(powerlog.ENV_FLAG))), real(argv, started))[1]
        for name in ("a command", "a job"):
            with self.subTest(name):
                if name == "a job":
                    self.ends["series"] = [(1, self.power_off())]
                else:
                    self.hands.plays["baseline"] = lambda argv: (1, self.power_off(twice=True))
                doc = self.go(self.taken())
                self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["answers"][0], self.ran()[-1]), ("asks", "power", "Riprova una volta", "baseline"))
                self.assertEqual({flag for _, flag in flags}, {None})
                self.assertEqual([word for argv in self.hands.ran for word in argv if "power" in word], [])
                self.hands.plays.pop("baseline", None)
                made = self.answer(doc, 1)
                self.assertTrue(made.read()["asked"]["after_power_off"])
                flags.clear()
                self.assertEqual(self.go(made)["state"], "done")
                self.assertEqual(flags[0], ("run" if name == "a job" else "baseline", "1"))
                os.environ.pop(powerlog.ENV_FLAG)  # the first child that takes the card uses it up, in its own process
                flags.clear()


class WayTest(PhasesBase):
    """What is in the way of a phase."""

    def test_the_owners_chat_before_adopt_is_stopped_three_times_at_most(self):
        self.busy = 2
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], self.ran("adopt")), ("done", ["adopt --arm base"] * 3))
        end = len(self.hands.ran)
        self.assertEqual(self.stops[-3:], [end - 3, end - 2, end - 1])  # each time just before it
        self.busy, tries = 3, []
        with mock.patch.object(upgrade.time, "sleep", side_effect=lambda seconds: tries.append(len(self.ran("adopt"))) if seconds == upgrade.BUSY_S else None):
            doc = self.go(self.taken())
        self.assertEqual((doc["state"], tries, len(self.ran("adopt"))), ("done", [3], 4))  # what comes after them is the rule `busy`

    def test_an_adoption_that_fails_is_no_chat_that_is_in_the_way(self):
        self.hands.plays["adopt"] = lambda argv: (1, "overgear: the calibration failed\n")
        doc = self.go(self.taken())
        self.assertEqual((doc["ask"]["names"], len(self.ran("adopt"))), ({"step": "adopt"}, 2))  # twice, as any step

    def test_a_launcher_that_does_not_answer_is_waited_for(self):
        with mock.patch.object(launcher, "reservation", return_value=contextlib.nullcontext()):  # what it yields when nobody answers
            doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["waits_for"], [(rule["what"], rule["gap"]) for rule in doc["rules"]], self.hands.ran), ("waits", "Aspetto che firemine torni a rispondere.", [("launcher", None)], []))
        self.assertEqual(self.go(upgrade.Upgrade.open(doc["id"]))["state"], "done")
        # another failure of it is a failure
        with mock.patch.object(launcher, "reservation", side_effect=launcher.LauncherError(500, "stop_failed", "the engine does not stop")):
            self.assertEqual(self.go(self.taken())["ask"]["names"], {"step": "intake"})

    def test_room_for_a_drafter_is_waited_for(self):
        """As the upgrade waits for room before the campaign: a model that writes without drafts is a slower one for as long as it is installed."""
        self.site.publish("z/Test-Model-7B-DFlash-GGUF", {"dflash-Test-Model-7B-Q4_K_M.gguf": (0.5, {"drafter": True})})
        made = self.taken()
        self.leave(40)
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["steps"][-1]["name"], self.ran("drafters")), ("waits", "drafters", ["drafters"]))
        self.assertRegex(doc["waits_for"], r"^Aspetto che si liberino [0-9,]+ GB sul disco\.$")
        self.leave(300)
        doc = self.go(made)
        self.assertEqual((doc["state"], self.said_of(doc, "drafters")), ("done", "Ho il file che lo fa scrivere più in fretta"))

    def test_a_wait_can_set_back_the_steps_before_the_campaign(self):
        """No rule of a phase does it today; the phases are steps of the same record."""
        with mock.patch.object(settle, "settle", side_effect=upgrade.Waits(None, "Aspetto un altro file.", again="drafter")):
            doc = self.upgraded()
        self.assertEqual((doc["state"], [step["name"] for step in doc["steps"]]), ("waits", ["limits", "find", "reference", "bump"]))
        self.assertEqual(self.go(upgrade.Upgrade.open(doc["id"]))["state"], "done")

    def test_another_adoption_is_waited_for(self):
        """`next` says it in place of a command."""
        slept, made, real = [], self.taken(), campaign.Campaign.next_step

        def sleep(seconds):
            if seconds >= 1:  # the registry of the launcher sleeps for milliseconds
                slept.append((seconds, made.read()["steps"][-1]["says"]))

        def next_step(mine):
            return real(mine) if slept else "the adoption is being made by another process (pid 7): wait for it to end"

        with mock.patch.object(upgrade.time, "sleep", sleep), mock.patch.object(campaign.Campaign, "next_step", next_step):
            doc = self.go(made)
        self.assertEqual((doc["state"], slept, [rule["what"] for rule in doc["rules"]]), ("done", [(upgrade.BUSY_S, "Aspetto che il PC finisca un altro lavoro")], ["busy"]))

    def test_a_command_that_is_asked_for_again_is_a_failure(self):
        """It ended well and changed nothing: hours of the card would go by with it."""
        self.hands.plays["engines"] = lambda argv: (0, "")
        doc = self.go(self.taken())
        self.assertEqual((doc["ask"]["what"], doc["ask"]["names"], self.ran("engines")), ("failed", {"step": "engines"}, ["engines"]))

    def test_a_campaign_that_was_closed_without_the_adoption_is_a_question(self):
        made = self.taken()
        for phase in campaign.PHASES:
            self.mine.skip(phase, "he did not want it")
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["names"], self.hands.ran), ("asks", "failed", {"step": "adopt"}, []))

    def test_a_phase_that_somebody_else_closed_is_not_told(self):
        """A campaign that was taken up has decisions of its driver's, in his words; one that he skipped made no report."""
        made = self.taken()
        self.hands.command(["intake", "mine"])
        self.mine.decide("intake", "it runs")
        for phase in campaign.PHASES[1:4]:
            self.mine.skip(phase, "it is known")
        self.hands.ran.clear()
        doc = self.go(made)
        self.assertEqual((doc["state"], [step["name"] for step in doc["steps"]], self.ran()), ("done", ["limits", *campaign.PHASES[4:]], [*ONE[-2:], *TWO, "skip confirm", "skip numerics", "adopt --arm base"]))

    def test_every_word_that_is_not_settled_goes_to_its_rule(self):
        """The rule of the word gets the campaign and what was raised, and what comes of it is the rule's: a wait, a question, or the phase once more. The journal has the figures."""
        def settles(runner, made, why):
            seen.append((made.state["slug"], why.names, runner.step))
            if len(seen) == 2:
                raise upgrade.Waits(None, "Aspetto le misure.")

        for word in remedies.REMEDIES:
            seen = []
            with self.subTest(word), mock.patch.dict(remedies.REMEDIES, {word: settles}), mock.patch.object(settle, "settle", side_effect=choose.Unsettled(word, "Le cifre di questa parola.", ["uno"])):
                doc = self.go(self.taken())
                self.assertEqual((doc["state"], doc["waits_for"], seen), ("waits", "Aspetto le misure.", [("mine", ["uno"], "intake")] * 2))
                self.assertIn("intake: Le cifre di questa parola.", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))


class LeftTest(PhasesBase):
    """What an upgrade that installed nothing leaves in the list of the launcher, where the intake of its campaign puts the model."""

    def listed(self) -> dict:
        return {name: entry for entry in Registry(self.launcher_config["data_dir"]).list() if (name := os.path.basename(entry["path"])).startswith("Test-")}

    def asks(self, **asked) -> dict:
        """An upgrade that is measured, and comes to a question."""
        self.ends["series"] = [(1, "the engine died\n")] * 2
        return self.go(self.made("test model 7b", **asked))

    def test_a_model_that_he_leaves_goes_out_of_the_list_and_its_file_may_go(self):
        self.on_disk("his/Mine-GGUF", "Mine.gguf", size=10)
        self.register(self.local("his/Mine-GGUF", "Mine.gguf"))
        before, doc = slurp(os.path.join(self.launcher_config["data_dir"], "registry.json")), self.asks()
        self.assertIn("Test-Model-7B-heretic-Q4_K_M.gguf", self.listed())
        doc = self.answer(doc, len(doc["ask"]["answers"])).read()
        self.assertEqual((doc["state"], slurp(os.path.join(self.launcher_config["data_dir"], "registry.json"))), ("stopped", before))
        self.assertIn("Test-Model-7B-heretic-Q4_K_M.gguf", [os.path.basename(path) for path in doc["ask"]["names"]["files"]])

    def test_a_file_that_refused_goes_out_of_the_list_when_the_next_is_installed(self):
        self.refusals = {"Q4_K_M": 40}
        doc = self.upgraded("test model 7b")
        self.assertEqual((doc["state"], list(self.listed())), ("done", ["Test-Model-7B-heretic-Q4_K_S.gguf"]))
        self.assertIn("Test-Model-7B-heretic-Q4_K_M.gguf", [os.path.basename(path) for path in doc["ask"]["names"]["files"]])

    def test_a_model_that_is_his_by_now_stays_in_the_list(self):
        """He gave it options, it is the brain, or the chat has it now; and one that was in the list before was never the upgrade's."""
        def options(entry):
            Registry(self.launcher_config["data_dir"]).set_start(entry["id"], {"engine": "llama-vulkan", "options": {}})

        def brain(entry):
            self.launcher_config["claude_code"] = {"model": entry["id"]}

        def chat(entry):
            loaded.append(entry["id"])

        loaded = []
        with mock.patch.object(launcher, "ready_model", side_effect=lambda *_: loaded[-1] if loaded else None):
            for does in (options, brain, chat):
                with self.subTest(does.__name__):
                    doc = self.asks()
                    (name, entry), = self.listed().items()
                    does(entry)
                    self.answer(doc, len(doc["ask"]["answers"]))
                    self.assertEqual(list(self.listed()), [name])
                    Registry(self.launcher_config["data_dir"]).remove(entry["id"])
                    self.launcher_config.pop("claude_code", None)

    def test_the_campaign_of_a_model_that_he_left_can_be_taken_up(self):
        """`upgrade --campaign` of it: its model is put in the list again."""
        doc = self.asks()
        self.answer(doc, len(doc["ask"]["answers"]))
        self.assertEqual(self.listed(), {})
        doc = self.go(self.made(None, campaign=doc["slug"]))
        self.assertEqual((doc["state"], list(self.listed())), ("done", ["Test-Model-7B-heretic-Q4_K_M.gguf"]))


class HoursTest(PhasesBase):
    """`ORE.md`, where the hours of the card went, is in the dossier of each campaign of an upgrade once the upgrade has ended: nobody has to ask for it."""

    def count(self, made, refusals: int, judge: str = quality.JUDGE) -> None:
        """The count of refusals holds the card for 37.4 minutes, and is the only job here that holds it."""
        super().count(made, refusals, judge)
        made.add_hold({"started": "2026-12-24T02:00:28+01:00", "minutes": 37.421, "phase": "quality", "part": "-", "step": "overgear refusals-run %s" % made.state["slug"], "job": None, "cut": False})

    def written(self, slug: str) -> str | None:
        path = os.path.join(paths.campaign_root(), slug, "ORE.md")
        return slurp(path) if os.path.exists(path) else None

    def test_the_end_of_an_upgrade_writes_the_hours_of_each_of_its_campaigns(self):
        self.refusals = {"Q4_K_M": 40}
        doc = self.upgraded()
        self.assertEqual((doc["state"], len(doc["campaigns"])), ("done", 2))
        for slug in doc["campaigns"]:
            self.assertIn("In tutto 0,6 ore di GPU; la voce più lunga è quality, 100 %.", self.written(slug))
            self.assertIn("| quality | - | 1 | 37.4 | 100 % | - | - | - |", self.written(slug))
            self.assertIn("%s: In tutto 0,6 ore di GPU" % os.path.join(paths.campaign_root(), slug, "ORE.md"), self.journal(doc))
        self.refusals = {}
        doc = self.go(self.taken())  # a campaign that was taken up is not in `campaigns`
        self.assertEqual((doc["state"], doc["campaigns"]), ("done", []))
        self.assertIn("In tutto 0,6 ore di GPU", self.written("mine"))

    def test_one_that_he_leaves_has_its_hours_too_and_one_that_asks_has_none_yet(self):
        self.ends["series"] = [(1, "the engine died\n")] * 2
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.written(doc["slug"])), ("asks", None))
        doc = self.answer(doc, len(doc["ask"]["answers"])).read()
        self.assertEqual(doc["state"], "stopped")
        self.assertIn("In tutto 0,6 ore di GPU", self.written(doc["slug"]))

    def test_hours_that_cannot_be_written_stop_nothing(self):
        with mock.patch.object(hours, "write", side_effect=OSError(28, "No space left on device")):
            doc = self.upgraded()
        self.assertEqual((doc["state"], doc["ask"]["what"]), ("done", "discard"))
        self.assertIn("No space left on device", self.journal(doc))


class CardTest(PhasesBase):
    """The card is at work for somebody else when the upgrade needs it: a clip, a picture, a calibration, the measurement of another campaign. A launcher of the test's own, and the real hold of its card."""

    WAITS = "Aspetto che la scheda video si liberi"

    def setUp(self):
        super().setUp()
        self.clips, self.asked, fake = 0, [], FakeLauncher(self.answers)  # how often it is still busy; what it was asked, each with how many commands had run
        self.addCleanup(fake.close)
        self.launcher_config.update(host="127.0.0.1", port=fake.server.server_address[1])
        for patch in (mock.patch.object(launcher, "reservation", REAL_RESERVATION), mock.patch.object(launcher, "BUSY_POLL_S", 0.01)):
            patch.start()
            self.addCleanup(patch.stop)

    def answers(self, path: str, n: int) -> tuple:
        self.asked.append((path.removeprefix("/api/gpu/"), len(self.hands.ran)))
        if path == "/api/gpu/reserve" and self.clips:
            self.clips -= 1
            return 409, {"error": {"code": "media_running", "message": "a clip is being made"}}
        return (204, None) if path == "/api/gpu/release" else (200, {"id": "r%d" % n})

    def test_what_the_card_does_is_waited_for_and_never_stopped(self):
        """The stop of the launcher's page would cut it, and hold the queue of his clips until he lets it go on."""
        self.moves, self.clips = {"kvq8": {"u2": 4}}, 2
        self.after("numerics", lambda: setattr(self, "clips", 3))
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], doc["rules"]), ("done", 0, []))
        at = {argv[0]: number for number, argv in enumerate(self.hands.ran)}
        # the first two run inside the hold; the calibration of the last is the launcher's work, which it refuses while it is held
        self.assertEqual(self.asked, [*[("reserve", at["intake"])] * 3, ("release", at["intake"] + 1), ("reserve", at["numerics"]), ("release", at["numerics"] + 1), *[("reserve", at["adopt"])] * 4, ("release", at["adopt"])])
        for phase in ("intake", "adopt"):
            told = [says for says in self.said if says in (self.WAITS, upgrade.DOING[phase])]
            self.assertEqual(told[:3] if phase == "intake" else told[-3:], [upgrade.DOING[phase], self.WAITS, upgrade.DOING[phase]])

    def test_a_card_that_stays_in_use_is_no_failure(self):
        """One wait ends after an hour, and a night of clips is longer: the step looks again. So it does when somebody was before the calibration of `adopt`."""
        real, said = self.hands.plays["adopt"], iter(["overgear: launcher answered 409 %s: it is in use\n" % code for code in ("gpu_reserved", "calibration_running")])
        self.hands.plays["adopt"] = lambda argv: next(((1, text) for text in said), None) or real(argv)
        self.clips, slept = 1, []
        with mock.patch.object(launcher, "BUSY_WAIT_S", 0.0), mock.patch.object(upgrade.time, "sleep", lambda seconds: slept.append(seconds) if seconds >= 1 else None):
            doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], slept, [rule["what"] for rule in doc["rules"]]), ("done", 0, [upgrade.BUSY_S] * 3, ["busy"]))
        self.assertEqual(self.ran("intake", "adopt"), ["intake", *["adopt --arm base"] * 3])

    def test_a_clip_that_starts_before_the_calibration_is_no_chat(self):
        """The queue goes on some seconds after the card was given back, and `adopt` can find its engine as often as there are clips: his chat is not what comes back each time."""
        real, self.busy = self.hands.plays["adopt"], 5
        self.hands.plays["adopt"] = lambda argv: (setattr(self, "clips", int(self.busy > 0)), real(argv))[1]
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], self.ran("adopt")), ("done", 0, ["adopt --arm base"] * 6))

    def test_a_count_that_has_only_the_lock_ends_first(self):
        """The count of the refusals of another campaign writes with the engine of the launcher, so it cannot reserve the card, and it ends at once when somebody else does."""
        real, seen, counts = upgrade.Runner._say, [], []

        def begins():
            os.makedirs(os.path.dirname(paths.gpu_lock_path()), exist_ok=True)
            for count in counts:
                count.close()
            counts.append(open(paths.gpu_lock_path(), "a", encoding="utf-8"))
            self.addCleanup(counts[-1].close)
            fcntl.flock(counts[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)

        def says(runner, name, state, words):
            real(runner, name, state, words)
            if words == self.WAITS:
                seen.append((name, len(self.asked)))
                counts[-1].close()  # it has counted them all

        begins()
        self.after("numerics", begins)
        with mock.patch.object(upgrade.Runner, "_say", says):
            doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], seen, self.asked[2:]), ("done", 0, [("intake", 0), ("adopt", 2)], [(what, len(self.hands.ran) - 1) for what in ("reserve", "release")]))


class ToldTest(PhasesBase):
    """What is written of a phase that was closed: it is over by then, and nothing that its files lack stops the upgrade."""

    def test_a_comparison_without_the_first_workload(self):
        """`confirm --workloads u5,w4 --without-primary "..."`: the way of a change that only code shows, and of eight series of one campaign."""
        code, chat = {"u5": (stats.FASTER, 8.0), "w4": (stats.NO_DIFFERENCE, 1.0)}, {"u2": (stats.FASTER, 5.0)}
        for second, says in (({}, "Confermate: da 75,1 a 81,1 token al secondo (+8,0 %)"), ({"xfer": {"u2": 5}}, "Confermate")):  # the last one kept has no workload that the first one has
            with self.subTest(says):
                self.moves, self.confirms = second, {"c1": code, "same": chat}
                doc = self.go(self.driven(("c1", {"options": {"max_context": MILLION, "threads": 14}})))
                self.assertEqual((doc["state"], self.said_of(doc, "confirm")), ("done", says))

    def test_a_phase_that_a_person_closed_meanwhile(self):
        """Its report is not there, or lacks what the rules asked about."""
        for closes, says in ((lambda: self.mine.skip("quality", "the file is known"), "Saltato a mano"),
                             (lambda: (self.mine.start_phase("quality"), self.mine.decide("quality", "he read its answers", force="the test")), "Deciso a mano")):
            made = self.taken()
            self.hands.plays["quality"] = lambda argv: (closes(), (0, ""))[1]  # and it makes no report
            doc = self.go(made)
            self.assertEqual((doc["state"], self.said_of(doc, "quality")), ("done", says))
        del self.hands.plays["quality"]
        # the baseline, with an arm that something else judged, and with none: then what follows has nothing to start from, and asks
        self.thinking, self.failed = "none", dict.fromkeys(self.speeds, "it stopped")
        for loop, state, names in ((True, "done", None), (False, "asks", {"step": "profile", "why": "baseline"})):
            with self.subTest(loop=loop):
                doc = self.go(self.taken())
                self.assertEqual(doc["ask"]["names"], {"step": "baseline", "why": "baseline"})
                self.mine.skip("baseline", "the card was not well")
                if loop:
                    self.improve(("passed", [THREADS]))
                doc = self.go(self.answer(doc, 1))
                self.assertEqual((doc["state"], doc["ask"] and doc["ask"]["names"], self.said_of(doc, "baseline")), (state, names, "Saltato a mano"))

    def test_a_sentence_that_cannot_be_made_stops_nothing(self):
        with mock.patch.object(settle, "told", side_effect=KeyError("u2")):
            doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], {step["says"] for step in doc["steps"] if step["name"] in campaign.PHASES}), ("done", 0, {"Fatto"}))
        self.assertIn("KeyError: 'u2'", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))


if __name__ == "__main__":
    unittest.main()
