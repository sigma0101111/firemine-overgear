"""Tests of `upgrade --continue` (`overgear.again`), of what an upgrade waits for (`Runner._wait`, `upgrade.PACE`), of what `overgear pause` and `overgear resume` do to one that waits or was cut, and of the two units
that run the command each day.

The machine of these tests restarts, goes off and gets older when a test says so: its boots are records of a made-up `wtmp` and made-up boot ids, its clock moves by hand, the clock limits against the power-offs are
what `lacking` says, and what `overgear.powerlog` makes of all that is the real one. An upgrade is typed as the user types it. No job is started: `continues` gives the words of those that would have been, and `runs`
is such a job, in this process, until it ends or dies where the test says. The site, the disk and what is played are those of test_upgrade.py.
"""

from __future__ import annotations

import ast
import functools
import glob
import json
import os
import shlex
import subprocess
import threading
import unittest
from datetime import datetime, timedelta
from unittest import mock

from firemine import limits, notice
import overgear.night  # noqa: F401 (its hands are a class of `upgrade.Hands`, which the tests replace: it must be made before)
from overgear import batch, bumpfile, campaign, cli, duel, fsio, gate, hf, jobs, leftovers, paths, pause, powerlog, trees, upgrade

from . import fast, test_upgrade
from .bumpbase import arch_table
from .test_powerlog import utmp
from .test_settle import PhasesBase
from .test_upgrade import LAST, Killed, UpgradeBase, git, slurp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
START = "2026-12-22T21:00:00+01:00"
WORDS = "Test Model 7B"
CARD, CPU = ({"name": name, "installed": installed, "now": None} for name, installed in (("il limite di 2500 MHz della scheda video", 2500), ("il limite di 4300 MHz del processore", 4300)))
NO_LIMIT = "Aspetto che torni il limite di 2500 MHz della scheda video: riavvia il PC e scegli la voce normale nel menu di avvio."
AGAIN = "Riprova adesso"


class AgainBase(UpgradeBase):
    """An upgrade that he typed on a machine whose clock, boots and clock limits are the test's."""

    # a model that no engine reads yet, and the bump that is played for it
    unread, save_bump, play_bump = (getattr(test_upgrade.RuleTest, name) for name in ("unread", "save_bump", "play_bump"))

    def setUp(self):
        super().setUp()
        self.time, self.boots = datetime.fromisoformat(START), 1
        self.lacking = []  # what `limits.missing` says: [], the limits that are not in force, or None when nobody can say
        self.told, self.started = [], []  # the notices, and the words of the jobs that were started
        self.wtmp = os.path.join(self.work, "wtmp")
        self.logged("boot", self.time - timedelta(hours=1))
        for owner, name, value in ((upgrade, "_now", self.now), (jobs, "_now", self.now), (powerlog, "_now", self.now), (batch, "_wall", lambda: self.time.replace(tzinfo=None)), (powerlog, "ACTIVE", True),
                                   (powerlog, "boot_id", lambda root="/": self.boot()), (powerlog, "WTMP", (self.wtmp,)), (powerlog, "journal_tail", lambda boot: None), (limits, "missing", lambda root="/": self.lacking),
                                   (notice, "tell", lambda title, says, *rest: self.told.append(says) or True), (jobs, "submit", self.submit), (jobs, "LOST_GRACE_S", 0), (upgrade, "Hands", lambda *args: self.hands),
                                   (cli, "build_parser", functools.cache(cli.build_parser))):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(powerlog._EXAMINED.clear)

    # ---- the machine

    def now(self) -> str:
        """The time, which goes on by a second at each look."""
        self.time += timedelta(seconds=1)
        return self.time.isoformat(timespec="seconds")

    def later(self, hours: float) -> None:
        self.time += timedelta(hours=hours)

    def boot(self) -> str:
        return "%08x-0000-4000-8000-000000000000" % self.boots

    def logged(self, kind: str, when: datetime) -> None:
        with open(self.wtmp, "ab") as stream:
            stream.write(utmp(kind, when.isoformat()))

    def restart(self, off: bool = False) -> None:
        """The machine starts again after ten minutes: he restarted it, which ends each job with a SIGTERM, or it went `off` by itself, and each job file still says `running`."""
        for path in paths.job_files():
            job = json.loads(slurp(path))
            if job["state"] == "running":
                fsio.write_json(path, {**job, **({"pid_start": -1} if off else {"state": "failed", "exit_code": jobs.TERM_CODE, "finished": self.now()})})
        if not off:
            self.logged("shutdown", self.time)
        self.boots += 1
        self.later(1 / 6)
        self.logged("boot", self.time)

    def takes_the_card(self, step: str = "duel u1") -> None:
        """What a hold of the card does first (`gate.gpu_lock`): it is refused as `powerlog` says, and its begin and its load are in the log of this boot. Its end is not there: the machine goes off with it."""
        powerlog.guard(step, consume=True)
        path = os.path.join(powerlog.power_dir(), powerlog.short(self.boot()) + ".log")
        if not os.path.exists(path):
            powerlog._append(path, powerlog._marker("boot", {"boot_id": self.boot()}) + "\n")
        powerlog._append(path, powerlog._marker("begin", {"at": self.now(), "pid": os.getpid(), "step": step, "campaign": None, "job": None, "state": {}, "gpu": True}) + "\n")
        powerlog._append(path, "%s gpu_w 300 junc 80 mem 80 sclk 2500 busy 99 cpu_c 70 cpu_mhz 4300 load 9.00\n" % self.now())

    # ---- the upgrade and its jobs

    def submit(self, made, argv: list) -> str:
        """A job that runs, and is this process."""
        self.started.append([str(word) for word in argv])
        path = self.job(made.dir, self.started[-1], state="running", pid=os.getpid(), pid_start=gate.start_ticks(os.getpid()), boot_id=self.boot(), started=self.now(), finished=None, exit_code=None)
        return os.path.basename(path).removesuffix(".json")

    def typed(self, words: str = WORDS) -> upgrade.Upgrade:
        """The upgrade that the command `upgrade` makes: it has searched, and its job is started."""
        code, _, err = self.run_command("upgrade", words)
        self.assertEqual((code, err), (0, ""))
        return upgrade._every()[-1]

    def job_ends(self, made: upgrade.Upgrade, code: int | None) -> None:
        """The end of the newest job of the upgrade: its exit code, or None when it was killed and its file still says `running`."""
        path = os.path.join(made.dir, "jobs", upgrade._jobs(made)[-1] + ".json")
        fsio.write_json(path, {**json.loads(slurp(path)), **({"pid_start": -1} if code is None else {"state": "failed" if code else "done", "exit_code": code, "finished": self.now()})})

    def runs(self, made: upgrade.Upgrade, dies_at: str | None = None, first=lambda: None, code: int | None = None) -> dict:
        """The newest job of the upgrade, which goes on with it; the record that it leaves. It ends well, or it dies at the first command whose first word is `dies_at`, once `first` was done: with `code`, or killed."""
        played = dict(self.hands.plays)

        def dies(argv):
            first()
            raise Killed

        if dies_at:
            self.hands.plays[dies_at] = dies
        try:
            with mock.patch.dict(os.environ):
                self.go(made)
        except Killed:
            self.job_ends(made, code)
        else:
            self.assertIsNone(dies_at, "it never came to %s" % dies_at)
            self.job_ends(made, 0)
        finally:
            self.hands.plays.clear()
            self.hands.plays.update(played)
        self.readable(made.read())
        return made.read()

    def continues(self) -> list:
        """The words of the jobs that `upgrade --continue` started. It is another process each time, and the first command of overgear after a start of the machine."""
        powerlog._EXAMINED.clear()
        before = len(self.started)
        code, _, err = self.run_command("upgrade", "--continue")
        self.assertEqual((code, err), (0, ""))
        for made in upgrade._every():
            self.readable(made.read())
        return self.started[before:]

    def waits_for(self, what: str | None, says: str = "Aspetto che cambi qualcosa.", words: str = WORDS) -> upgrade.Upgrade:
        """An upgrade that has come to a wait."""
        made = self.made(words)
        runner = upgrade.Runner(made.dir, self.launcher_config, self.hands, note=self.said.append)
        runner.doc = made.read()
        runner._wait(upgrade.Waits(what, says))
        self.readable(made.read())
        return made

    def press(self, made: upgrade.Upgrade, number: int) -> dict:
        """The record after he pressed the answer `number` of its question, whose job is started."""
        doc = made.read()
        upgrade.answer(doc["id"], doc["ask"]["id"], number, self.launcher_config, note=self.said.append)
        self.readable(made.read())
        return made.read()

    def stops(self, made: upgrade.Upgrade) -> None:
        """He stops one that nobody runs."""
        self.assertEqual((self.run_command("upgrade", "--pause", made.state["slug"])[0], made.read()["state"]), (0, "paused"))

    def writes(self, made: upgrade.Upgrade, **changes) -> None:
        made.write({**made.read(), **changes})

    def paused_with(self, *upgrades: str, works: list = ()) -> None:
        """What `overgear pause` wrote down."""
        os.makedirs(paths.lab_root(), exist_ok=True)
        fsio.write_json(jobs.paused_file(), {"at": self.now(), "works": list(works), "batches": [], "upgrades": list(upgrades)})

    def untouched(self, made: upgrade.Upgrade) -> None:
        """`--continue` starts nothing and changes nothing of the upgrade."""
        before = made.read()
        self.assertEqual((self.continues(), made.read()), ([], before))


class GoesOnTest(AgainBase):
    """An upgrade whose runner is gone: who goes on with it, and what the program leaves to him."""

    def test_after_an_ordinary_restart_it_goes_on(self):
        made = self.typed()
        self.assertEqual(self.runs(made, dies_at="duel", code=jobs.TERM_CODE)["state"], "running")
        self.restart()
        self.told.clear()
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
        doc = made.read()
        self.assertEqual((doc["state"], doc["asked"]["after_power_off"], doc["ask"]), ("running", False, None))
        self.assertEqual((self.told, doc["notices"][-1]["says"]), (["«Test Model 7B» riprende da dove era: confronto i file con l'originale."], self.told[-1]))
        self.hands.ran.clear()
        doc = self.runs(made)
        self.assertEqual((self.hands.names(), doc["slug"]), (["duel", "new"], "test-model-7b-heretic-q4-k-m"))  # nothing is searched or fetched again

    def test_one_power_off_goes_on_alone_while_the_limits_are_in_force(self):
        made = self.typed()
        self.runs(made, dies_at="duel", first=self.takes_the_card)
        self.restart(off=True)
        self.told.clear()
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
        self.assertEqual((made.read()["state"], made.read()["asked"]["after_power_off"]), ("running", True))
        self.assertEqual([says.split(" ")[:4] for says in self.told], [["Il", "PC", "si", "è"], ["«Test", "Model", "7B»", "riprende"]])
        self.hands.plays["duel"] = lambda argv: (self.takes_the_card(), self.play_duel(argv))[1]  # the word that he would give is for one hold, and clears the record
        self.assertEqual((self.runs(made)["slug"], powerlog.standing()["pending"], made.read()["asked"]["after_power_off"]), ("test-model-7b-heretic-q4-k-m", [], False))

    def test_a_power_off_with_nothing_of_the_card_goes_on_too(self):
        """It went off during a download. The job is all that says so, and the record of it is as old as the job's start."""
        made = self.typed()
        self.runs(made, dies_at="fetch")
        self.restart(off=True)
        self.assertEqual((self.continues(), made.read()["asked"]["after_power_off"], len(powerlog.standing()["pending"])), ([["upgrade-run", "u1"]], True, 1))

    def test_one_power_off_asks_while_nobody_can_say_the_limits(self):
        made = self.typed()
        self.runs(made, dies_at="duel", first=self.takes_the_card)
        self.restart(off=True)
        self.lacking = None
        self.assertEqual(self.continues(), [])
        ask = self.ask(made.read(), "power", "Riprova una volta")
        self.assertRegex(ask["says"], r"^Il PC si è spento da solo il 22 dicembre alle 21:00\. Ero a questo passo: «Confronto i file con l'originale»\.$")
        self.assertEqual(self.told[-1], "Serve una tua risposta per «Test Model 7B»: il PC si è spento.")
        self.untouched(made)
        self.assertEqual((self.press(made, 1)["asked"]["after_power_off"], self.started[-1]), (True, ["upgrade-run", "u1"]))

    def test_a_second_power_off_is_never_let_go_by_the_program(self):
        made = self.typed()
        self.runs(made, dies_at="duel", first=self.takes_the_card)
        self.restart(off=True)
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])  # the program lets the first one go
        self.later(5)
        self.runs(made, dies_at="duel", first=self.takes_the_card)
        self.restart(off=True)
        self.assertEqual((self.continues(), made.read()["asked"]["after_power_off"]), ([], False))
        ask = self.ask(made.read(), "power", "Riprova una volta")
        self.assertRegex(ask["says"], r"^Il PC si è spento da solo due volte in 24 ore, l'ultima il 23 dicembre alle 02:1\d\. Ero a questo passo: «Confronto i file con l'originale»\.$")
        self.press(made, 1)
        self.runs(made, dies_at="duel", first=self.takes_the_card)
        self.assertEqual(powerlog.standing()["pending"], [])  # his yes is for both, and for one hold
        self.restart(off=True)
        self.assertEqual((self.continues(), {item["boot_id"] for item in powerlog.standing()["pending"]}), ([], {"00000003-0000-4000-8000-000000000000"}))
        self.ask(made.read(), "power", "Riprova una volta")

    def test_a_power_off_that_was_judged_is_not_judged_again(self):
        """The runner that goes on after it ends before it takes the card: the record still stands, and is of the runner before."""
        made = self.typed()
        self.runs(made, dies_at="fetch")
        self.restart(off=True)
        self.continues()
        self.runs(made, dies_at="fetch", code=jobs.TERM_CODE)
        self.restart()
        self.lacking = None
        self.assertEqual((self.continues(), made.read()["ask"], len(powerlog.standing()["pending"])), ([["upgrade-run", "u1"]], None, 1))

    def test_a_missing_limit_without_a_power_off_is_waited_for(self):
        for case in ("a restart", "a child", "the card", "the first look"):
            with self.subTest(case):
                self.lacking = [CARD] if case == "the first look" else []
                self.hands.ran.clear()
                made = self.typed()
                if case == "a restart":
                    self.runs(made, dies_at="duel", code=jobs.TERM_CODE)
                    self.restart()
                    self.lacking = [CARD]
                    self.assertEqual(self.continues(), [])
                elif case == "a child":
                    def fails(argv):
                        self.lacking = [CARD]
                        return 1, "overgear: the card is not given to any step\n"

                    with mock.patch.dict(self.hands.plays, {"fetch": fails}):  # nobody looks before a download
                        self.runs(made)
                    self.assertEqual(self.hands.names().count("fetch"), 1)  # it has not failed: it is not made once more
                elif case == "the card":  # it goes while the original is downloaded, for which nobody needs it
                    def fetches(argv):
                        self.lacking = [CARD]
                        return self.hands.real(argv)

                    with mock.patch.dict(self.hands.plays, {"fetch": fetches}):
                        self.runs(made)
                    self.assertEqual((self.hands.names().count("fetch"), "duel" in self.hands.names()), (3, False))
                else:
                    self.assertEqual((self.hands.ran, upgrade._jobs(made)), ([], []))
                doc = made.read()
                self.assertEqual((doc["state"], doc["waits_for"], doc["wait"]["what"], doc["ask"]["what"], doc["ask"]["answers"]), ("waits", NO_LIMIT, "limits", "waits", [AGAIN, LAST]))
                self.writes(made, state="stopped", waits_for=None, wait=None, ask=None)

    def test_a_bump_is_not_measured_without_the_limits(self):
        """The measures of a new engine hold the card for hours; its adoption does not, and neither does what finds it."""
        self.unread()
        made, played = self.typed(), self.hands.plays["bump"]

        def bump_(argv):
            if argv[1] == "new":
                self.lacking = [CARD, CPU]
            return played(argv)

        self.hands.plays["bump"] = bump_
        doc = self.runs(made)
        self.assertEqual([argv[1] for argv in self.hands.ran if argv[0] == "bump"], ["new"])
        self.assertEqual((doc["wait"]["what"], doc["waits_for"]), ("limits", "Aspetto che tornino il limite di 2500 MHz della scheda video e il limite di 4300 MHz del processore: "
                                                                             "riavvia il PC e scegli la voce normale nel menu di avvio."))

    def test_a_duel_that_was_cut_is_not_played_on_without_the_limits(self):
        """The limit goes after the first look of that run, and nothing is made between the two."""
        made = self.typed()

        def dies(argv):
            self.play_duel(argv)
            os.unlink(os.path.join(duel.duel_root(), argv[-1], duel.DUEL_FILE))
            raise Killed

        with mock.patch.dict(self.hands.plays, {"duel": dies}), self.assertRaises(Killed):
            self.go(made)
        self.hands.ran.clear()
        with mock.patch.object(limits, "missing", side_effect=[[], [CARD]]):
            doc = self.go(made)
        self.assertEqual((self.hands.ran, doc["wait"]["what"]), ([], "limits"))
        self.assertIsNotNone(self.go(made)["duel"])

    def test_it_goes_on_at_the_next_start_once_the_limit_is_back(self):
        made = self.typed()
        self.runs(made, dies_at="duel", code=jobs.TERM_CODE)
        self.restart()
        self.lacking = [CARD]
        self.assertEqual(self.continues(), [])
        first, told = made.read(), list(self.told)
        self.later(1)
        self.restart()
        self.assertEqual((self.continues(), self.told), ([], told))  # it is looked at again, and only the time of the look changes
        self.assertEqual({**made.read(), "wait": first["wait"]}, first)
        self.assertGreater(made.read()["wait"]["tried"], first["wait"]["tried"])
        self.lacking = []
        self.later(1)
        self.restart()
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
        self.assertEqual((self.told[len(told):], made.read()["wait"], made.read()["ask"]), (["«Test Model 7B» riprende da dove era: confronto i file con l'originale."], None, None))
        self.assertEqual(self.runs(made)["slug"], "test-model-7b-heretic-q4-k-m")
        self.assertEqual(self.told[len(told) + 1:], ["«Test Model 7B»: Aspetto le misure."])  # the run has nothing more to say of that wait

    def test_what_a_missing_limit_was_in_the_way_of_is_judged_when_it_is_back(self):
        """The machine went off, and started without the limits: the power-off is not forgotten while they are waited for."""
        made = self.typed()
        self.runs(made, dies_at="duel", first=self.takes_the_card)
        self.restart(off=True)
        self.lacking = [CARD]
        self.assertEqual((self.continues(), made.read()["wait"]["what"]), ([], "limits"))
        self.restart()
        self.lacking = None
        self.assertEqual((self.continues(), self.ask(made.read(), "power", "Riprova una volta")["what"]), ([], "power"))

    def test_a_runner_that_dies_twice_at_one_step_asks(self):
        made = self.typed()
        self.runs(made, dies_at="fetch")
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])  # one death is no reason to ask
        self.runs(made, dies_at="fetch", code=1)
        self.assertEqual(self.continues(), [])
        ask = self.ask(made.read(), "failed", "Riprova")
        self.assertEqual((ask["says"], ask["names"]), ("Questo passo non è riuscito, nemmeno la seconda volta: «Scarico l'originale».", {"step": "reference"}))
        self.press(made, 1)
        self.runs(made, dies_at="fetch")
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])  # the first one since he said so
        self.runs(made, dies_at="fetch")
        self.assertEqual((self.continues(), made.read()["ask"]["what"]), ([], "failed"))

    def test_a_runner_that_gets_further_each_time_does_not_ask(self):
        made = self.typed()
        self.runs(made, dies_at="fetch")
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
        self.runs(made, dies_at="duel")
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])

    def test_a_restart_is_no_death(self):
        """Nor is a stop of the machine whose cause nobody can tell: neither the runner nor its step is to blame."""
        for how in ("a restart", "nobody knows"):
            with self.subTest(how):
                made = self.typed()
                self.runs(made, dies_at="fetch")
                self.assertEqual(self.continues(), [["upgrade-run", made.state["slug"]]])
                self.runs(made, dies_at="fetch", code=jobs.TERM_CODE if how == "a restart" else None)
                self.restart(off=how == "nobody knows")
                if how == "nobody knows":
                    os.unlink(self.wtmp)
                self.assertEqual((self.continues(), made.read()["asked"]["after_power_off"]), ([["upgrade-run", made.state["slug"]]], False))
                self.runs(made, dies_at="fetch")
                self.assertEqual(self.continues(), [["upgrade-run", made.state["slug"]]])
                self.job_ends(made, 0)
                self.writes(made, state="stopped")

    def test_a_power_off_after_two_deaths_is_judged_first(self):
        """The rows are looked at in their order. Two runners had ended by themselves at one step, and then the PC went off, with another work of the lab."""
        made = self.typed()
        self.runs(made, dies_at="fetch", code=1)
        self.continues()
        self.runs(made, dies_at="fetch", code=1)
        self.takes_the_card("improve-run mine")
        self.restart(off=True)
        self.assertEqual((self.continues(), made.read()["ask"], made.read()["asked"]["after_power_off"]), ([["upgrade-run", "u1"]], None, True))

    def test_his_word_for_a_start_is_not_lost_with_the_job_that_had_it(self):
        """He allowed one start after the power-off, and restarted the PC before the job had begun."""
        made = self.typed()
        self.runs(made, dies_at="duel", first=self.takes_the_card)
        self.restart(off=True)
        self.lacking = None
        self.assertEqual((self.continues(), self.press(made, 1)["state"]), ([], "running"))
        self.restart()
        self.assertEqual((self.continues(), made.read()["ask"], made.read()["asked"]["after_power_off"]), ([["upgrade-run", "u1"]], None, True))

    def test_a_campaign_that_was_taken_up_says_its_phase(self):
        """The record of the upgrade has none of the phases that were made before it: the campaign says where it is."""
        found = campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "mine")
        found.state["phases"]["intake"]["status"] = "done"
        found.save()
        self.assertEqual(self.run_command("upgrade", "--campaign", "mine")[0], 0)
        self.restart()
        self.assertEqual((self.continues(), self.told), ([["upgrade-run", "u1"]], ["«mine» riprende da dove era: conto i rifiuti."]))

    def test_of_two_that_were_cut_the_newest_goes_on(self):
        """One is made at a time. The older one goes on when nothing is left to do of the newer."""
        newer = [self.typed(), self.typed()][1]
        self.restart()
        self.assertEqual(self.continues(), [["upgrade-run", "u2"]])
        self.job_ends(newer, 0)
        self.writes(newer, state="stopped")
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])

    def test_an_open_question_is_left_alone(self):
        self.site.repos.clear()
        code, _, _ = self.run_command("upgrade", WORDS)
        made = upgrade._every()[-1]
        self.assertEqual((code, made.read()["state"]), (0, "asks"))
        self.untouched(made)
        self.restart(off=True)
        self.untouched(made)

    def test_a_runner_that_lives_is_left_alone(self):
        made = self.typed()
        self.untouched(made)  # its job
        self.job_ends(made, 0)
        with made.only_one():  # the command `upgrade`, which searches with no job
            self.untouched(made)
        waiting = self.waits_for("site", words="Altro")
        with made.only_one():
            self.untouched(waiting)
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])

    def test_it_has_nothing_to_do_most_days(self):
        self.assertEqual(self.continues(), [])
        made = self.typed()
        for state in leftovers.ENDED:
            self.job_ends(made, 0)
            self.writes(made, state=state)
            with self.subTest(state):
                self.untouched(made)

    def test_a_record_that_cannot_be_read_keeps_nothing(self):
        made = self.typed()
        self.job_ends(made, 1)
        broken = self.made("Rotto")
        fsio.write_text(os.path.join(broken.dir, upgrade.UPGRADE_FILE), "{")
        fsio.write_text(os.path.join(made.dir, "jobs", "j9.json"), "")  # a job that was being made
        powerlog._EXAMINED.clear()
        before = len(self.started)
        self.assertEqual((self.run_command("upgrade", "--continue")[0], self.started[before:]), (0, [["upgrade-run", "u1"]]))

    def test_it_stands_alone(self):
        made = self.typed()
        self.job_ends(made, 1)
        for words in (("Test",), ("--brain",), ("--context", "8192")):
            code, _, err = self.run_command("upgrade", "--continue", *words)
            self.assertEqual((code, self.started), (1, [["upgrade-run", "u1"]]))
            self.assertIn("si scrive da solo", err)


class StoppedTest(AgainBase):
    """What he stopped stays stopped until he goes on with it."""

    def test_what_he_stopped_stays_stopped_after_a_restart(self):
        made = self.typed()
        self.paused_with("u1")  # the press was killed before the runner saw it
        self.restart()
        self.untouched(made)
        os.unlink(jobs.paused_file())
        for state, act in (("paused", lambda: self.stops(made)), ("stopped", lambda: self.press(made, 2))):
            with self.subTest(state):
                act()
                self.restart()
                self.untouched(made)
                self.assertEqual(made.read()["state"], state)

    def test_nothing_goes_on_beside_what_he_stopped(self):
        """`Ferma` stopped the upgrade that worked, which is the newest that goes: an older one does not take its place at two in the night."""
        older, newer = self.typed(), self.typed()
        self.restart()
        self.paused_with("u2")
        self.untouched(older)
        self.untouched(newer)

    def test_a_search_that_was_stopped_stays_stopped(self):
        """The command `upgrade` searches with no job. He stops it from another window, or in its own with Ctrl-C."""
        def pauses(argv):
            fsio.write_text(os.path.join(upgrade._every()[-1].dir, upgrade.PAUSE_FILE), "now\n")
            return self.hands.real(argv)

        def interrupted(argv):
            raise KeyboardInterrupt

        self.hands.plays["find"] = pauses
        self.assertEqual(self.run_command("upgrade", WORDS)[0], batch.PAUSED_CODE)
        self.hands.plays["find"] = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.run_command("upgrade", WORDS)
        self.assertEqual((len(upgrade._every()), self.started), (2, []))
        for made in upgrade._every():
            self.assertEqual(made.read()["state"], "paused")
            self.restart()
            self.untouched(made)

    def test_a_pause_that_no_runner_saw_stands(self):
        """`upgrade --pause` left its file, and the PC went off before the runner looked for it."""
        made = self.typed()
        fsio.write_text(os.path.join(made.dir, upgrade.PAUSE_FILE), "now\n")
        self.restart(off=True)
        self.untouched(made)
        os.unlink(os.path.join(made.dir, upgrade.PAUSE_FILE))
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])

    def test_the_loops_of_a_campaign_are_not_taken_up(self):
        """A search for speed that a restart cut is the night's: this command takes up upgrades alone."""
        found = campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "mine")
        self.submit(found, ["improve-run", "mine"])
        self.restart(off=True)
        self.assertEqual(self.continues(), [])

    def test_an_old_pause_does_not_keep_a_newer_upgrade(self):
        older = self.made("Vecchio")
        self.stops(older)
        self.paused_with("u1", works=[{"dossier": "nano", "argv": ["improve-run", "nano"]}])
        made = self.typed()
        self.job_ends(made, None)
        self.assertEqual((self.continues(), older.read()["state"]), ([["upgrade-run", "u2"]], "paused"))

    def test_a_press_under_way_keeps_the_timer_out(self):
        made = self.typed()
        self.job_ends(made, 1)
        with pause.only_one():
            self.untouched(made)
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])


class PressTest(AgainBase):
    """`overgear pause` and `overgear resume`, which the user's page runs for `Ferma` and `Continua`."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(pause, "POLL_S", 0.02)
        patch.start()
        self.addCleanup(patch.stop)

    def last(self, *command: str) -> str:
        """The last line of a command that ends well, which is what the page shows of a press."""
        powerlog._EXAMINED.clear()
        self.started.clear()
        code, out, err = self.run_command(*command)
        self.assertEqual((code, err), (0, ""))
        for made in upgrade._every():
            self.readable(made.read())
        return out.splitlines()[-1]

    def search(self) -> None:
        """A search for speed that is under way: a job that is a process of its own, and ends when it is told to."""
        found = campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "mine")
        process = subprocess.Popen(["sleep", str(fast.LIVES_S)], start_new_session=True)
        self.addCleanup(process.kill)
        threading.Thread(target=process.wait, daemon=True).start()
        self.job(found.dir, ["improve-run", "mine"], state="running", pid=process.pid, pgid=process.pid, pid_start=gate.start_ticks(process.pid), boot_id=self.boot(), started=self.now(), finished=None, exit_code=None)

    def test_resume_takes_up_an_upgrade_that_was_cut(self):
        """`Continua` after a restart of the PC: nobody had pressed `Ferma`, and nothing is written down."""
        self.assertEqual(self.last("resume"), "Non c'è niente da riprendere.")
        made = self.typed()
        self.runs(made, dies_at="fetch", code=jobs.TERM_CODE)
        self.restart()
        self.assertEqual((self.last("resume"), self.started), ("«Test Model 7B» riprende da dove era: scarico l'originale.", [["upgrade-run", "u1"]]))
        self.assertEqual((self.last("resume"), self.started), ("Non c'è niente da riprendere.", []))  # it is at work

    def test_a_work_that_does_not_start_again_keeps_no_upgrade_back(self):
        made = self.typed()
        self.job_ends(made, jobs.TERM_CODE)
        self.paused_with(works=[{"dossier": "gone", "argv": ["improve-run", "gone"]}])
        self.started.clear()
        code, out, err = self.run_command("resume")
        self.assertEqual((code, err, self.started), (1, "overgear: gone non è ripartito: la sua cartella non c'è più\n", [["upgrade-run", "u1"]]))

    def test_what_waited_at_a_pause_is_not_tried(self):
        """He reads that overgear is stopped: nothing takes the card at two in the night."""
        made = self.waits_for("engine")
        self.assertEqual((self.last("pause"), os.path.exists(jobs.paused_file())), ("Nessun lavoro di overgear è in corso.", False))  # with nothing to stop there is nothing to write down
        self.search()
        self.assertEqual(self.last("pause"), "overgear è fermo: la scheda video è libera.")
        self.assertEqual((made.read()["state"], jobs.paused()["upgrades"], len(jobs.paused()["works"])), ("waits", ["u1"], 1))
        self.later(21)
        self.untouched(made)
        self.writes(made, wait={**made.read()["wait"], "tried": self.now()})
        before = made.read()
        self.assertEqual((self.last("resume"), self.started), ("overgear riprende: 1 lavoro.", [["improve-run", "mine"]]))
        self.assertEqual((made.read(), os.path.exists(jobs.paused_file())), (before, False))  # it is taken off the list, and no more
        self.later(21)
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])

    def test_what_waits_is_free_when_nothing_else_is_stopped(self):
        """He went on with the upgrade that `Ferma` had stopped, or left it, from its own card. Nobody will press `Continua` for the one that only waits."""
        waiting = self.waits_for("engine", words="Altro")
        for go_on in (("upgrade", "--resume", "u2"), ("upgrade", "--resume", "u3")):
            made = self.typed()
            self.job_ends(made, None)
            self.assertEqual((self.last("pause"), made.read()["state"]), ("overgear è fermo: la scheda video è libera.", "paused"))
            self.assertEqual(jobs.paused()["upgrades"], [made.state["slug"], "u1"])
            if go_on[-1] == "u3":  # with something else that is stopped the list stays
                self.paused_with(*jobs.paused()["upgrades"], works=[{"dossier": "mine", "argv": ["improve-run", "mine"]}])
            self.last(*go_on)
            self.assertEqual(jobs.paused()["upgrades"], ["u1"] if go_on[-1] == "u3" else [])
            self.job_ends(made, 0)
            self.writes(made, state="stopped")
        self.later(21)
        self.untouched(waiting)


class WaitsTest(AgainBase):
    """What an upgrade waits for, how often it is tried, and what he can press meanwhile."""

    def test_a_wait_has_two_answers(self):
        for number, state, started in ((1, "running", [["upgrade-run", "u1"]]), (2, "stopped", [])):
            with self.subTest(number):
                made = self.waits_for("engine", "Aspetto che esca un motore.")
                doc, before = made.read(), len(self.started)
                self.assertEqual((doc["waits_for"], doc["wait"], doc["ask"]["answers"]), ("Aspetto che esca un motore.", {"what": "engine", "step": "find", "tried": doc["wait"]["tried"]}, [AGAIN, LAST]))
                self.assertEqual((self.press(made, number)["state"], self.started[before:]), (state, [["upgrade-run", doc["id"]]] if started else []))
                self.writes(made, state="stopped", waits_for=None, wait=None, ask=None)

    def test_an_unread_architecture_waits_and_goes_on_with_its_release(self):
        self.unread()
        made, mirror, played = self.typed(), os.path.join(self.work, "mirror"), self.hands.plays["bump"]
        os.makedirs(mirror)
        git(mirror, "init", "-q")
        release = functools.partial(self.release, mirror)
        pin = release("b1", "llama")
        release("b2", "llama")

        def bump_(argv):
            if argv[1] == "new":
                try:
                    bumpfile.resolve("llama-next", mirror, for_arch="newarch")
                except bumpfile.BumpError as error:
                    return 1, "overgear: %s\n" % error
            return played(argv)

        self.hands.plays["bump"] = bump_
        with mock.patch.object(trees, "pin", return_value=pin):
            doc = self.runs(made)
            self.assertEqual((doc["wait"]["what"], doc["waits_for"], self.told), ("engine", "Aspetto che esca un motore che sappia farlo funzionare.", ["«Test Model 7B»: Aspetto che esca un motore che sappia farlo funzionare."]))
            self.later(21)
            self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
            self.assertEqual((self.runs(made)["state"], self.told[1:]), ("waits", []))  # no release reads it yet
            release("b3", "llama", "newarch")
            self.later(21)
            self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
            doc = self.runs(made)
        self.assertEqual((doc["bump"]["commit"], self.files_of(doc), doc["wait"]), ("c" * 40, ["Q4_K_M", "Q4_K_S"], None))
        self.assertEqual(self.told[1:], ["«Test Model 7B» riprende da dove era: cerco il file che lo fa scrivere più in fretta.", "«Test Model 7B»: Aspetto le misure."])

    def tomorrow(self, made: upgrade.Upgrade) -> dict:
        """The record after the retry of the next day."""
        self.later(21)
        self.assertEqual(self.continues(), [["upgrade-run", made.state["slug"]]])
        return self.runs(made)

    def test_a_model_that_is_not_out_is_waited_for(self):
        made = self.typed("Neve 12B")
        doc = made.read()
        self.assertEqual(self.ask(doc, "name", test_upgrade.AWAIT)["says"], test_upgrade.UNKNOWN % "Neve 12B")
        self.press(made, 1)
        for doc in (self.runs(made), self.tomorrow(made)):
            self.assertEqual((doc["state"], doc["wait"]["what"], doc["waits_for"], doc["questions"]), ("waits", "name", "Aspetto che «Neve 12B» esca.", 2))
        self.publish_free({"Q4_K_M": 17}, repo="free/Neve-12B-heretic-GGUF")
        doc = self.tomorrow(made)
        self.assertEqual((doc["wait"], doc["questions"], self.files_of(doc)), (None, 2, ["Q4_K_M"]))

    def test_a_model_with_no_gguf_yet_is_waited_for(self):
        """Nobody is asked about it, neither before a file is there nor after: the one question is that of every wait."""
        self.site.publish("lab/Neve-12B", {}, tags=["pytorch"])  # its maker's, in a form that nothing can be made of
        made = self.typed("Neve 12B")
        for doc in (made.read(), self.tomorrow(made)):
            self.assertEqual((doc["state"], doc["wait"]["what"], doc["waits_for"], doc["questions"], doc["original"]), ("waits", "name", "Aspetto che qualcuno pubblichi i file di questo modello.", 1, "lab/Neve-12B"))
        self.publish_free({"Q4_K_M": 17}, repo="free/Neve-12B-heretic-GGUF", tags=["base_model:quantized:lab/Neve-12B"])
        doc = self.tomorrow(made)
        self.assertEqual((doc["wait"], doc["questions"], self.files_of(doc)), (None, 1, ["Q4_K_M"]))

    def test_a_version_without_refusals_can_be_waited_for(self):
        self.site.publish("lab/Neve-12B-GGUF", {"Neve-12B-Q4_K_M.gguf": 17})
        made = self.typed("Neve 12B")
        self.ask(made.read(), "abliterated", "Installa Neve-12B così com'è", "Aspetta una versione senza rifiuti: ci riprovo ogni giorno")
        self.press(made, 2)
        for doc in (self.runs(made), self.tomorrow(made)):  # the wait has a question of its own, and the retry that finds none asks no other
            self.assertEqual((doc["state"], doc["wait"]["what"], doc["waits_for"], doc["questions"]), ("waits", "name", "Aspetto una versione di «Neve-12B» senza rifiuti.", 2))
        self.publish_free({"Q4_K_M": 17}, repo="free/Neve-12B-heretic-GGUF")
        doc = self.tomorrow(made)
        self.assertEqual((doc["wait"], doc["questions"], [os.path.basename(file["path"]) for file in doc["files"]]), (None, 2, ["Neve-12B-heretic-Q4_K_M.gguf"]))

    def test_what_must_be_published_is_tried_at_most_once_a_day(self):
        for what in ("engine", "bump", "name", "context"):
            with self.subTest(what):
                made = self.waits_for(what)
                self.later(19)
                self.untouched(made)
                self.later(2)
                self.assertEqual(self.continues(), [["upgrade-run", made.state["slug"]]])
                self.job_ends(made, 0)  # it ended without a word: what it waited for is as it was
                self.writes(made, state="stopped", waits_for=None, wait=None, ask=None)

    def test_a_retry_counts_from_its_own_time(self):
        self.status = None
        with mock.patch.dict(upgrade.PACE, {"launcher": upgrade.PACE["engine"]}):
            made = self.typed()
            for _ in range(2):
                self.later(21)
                self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
                self.runs(made)  # it waits for the same thing
                self.later(19)
                self.untouched(made)

    def test_what_he_can_change_is_tried_every_time(self):
        for what in ("site", "launcher", "disk", "drafter", "limits", "busy", "mai sentita", None):
            with self.subTest(what):
                made = self.waits_for(what)
                self.assertEqual(self.continues(), [["upgrade-run", made.state["slug"]]])
                self.job_ends(made, 0)
                self.writes(made, state="stopped", waits_for=None, wait=None, ask=None)

    def test_every_wait_has_its_pace(self):
        """Each word that a module of overgear raises, of what an upgrade waits for, is in the table; the wait for the turn has no word."""
        words = set()
        for path in glob.glob(os.path.join(ROOT, "overgear", "*.py")):
            for node in ast.walk(ast.parse(slurp(path))):
                if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "Waits":
                    if ast.unparse(node.args[0]) in ("what", "aged['what']"):  # the word that `_ages` gets, which is read below
                        continue
                    self.assertIsInstance(node.args[0], ast.Constant, "%s:%d" % (path, node.lineno))
                    words.add(node.args[0].value)
                elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "_ages":
                    words.add(node.args[0].value)
        self.assertLessEqual({"engine", "bump", "name", "context", "site", "launcher", "disk", "drafter", "limits", "card", None}, words)
        self.assertLessEqual(words - {None}, set(upgrade.PACE))
        once = {what for what, pace in upgrade.PACE.items() if pace == upgrade.PACE["engine"]}
        self.assertEqual(once, {"engine", "bump", "name", "context"})

    def test_outside_the_window_nothing_waiting_is_tried(self):
        self.launcher_config["overgear"] = {"window": {"start": "22:00", "end": "07:00"}}
        made = self.waits_for("engine")
        self.later(24 - 1)  # 20:00
        self.untouched(made)
        self.later(2.5)
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])

    def test_a_window_that_cannot_be_read_is_said_in_one_line(self):
        self.launcher_config["overgear"] = {"window": {"start": "sera", "end": "07:00"}}
        self.waits_for("engine")
        code, out, err = self.run_command("upgrade", "--continue")
        self.assertEqual((code, out, self.started), (1, "", []))
        self.assertRegex(err, r"""^overgear: config\["overgear"\]\["window"\]: start is 'sera': .+\n$""")

    def test_the_window_does_not_hold_what_he_has_just_changed(self):
        """The pace of these is each start of the PC: he starts it again because a limit was missing, and reads that it goes on."""
        self.launcher_config["overgear"] = {"window": {"start": "22:00", "end": "07:00"}}
        self.waits_for("launcher")
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])

    def test_the_one_tried_longest_ago_is_tried_and_no_other(self):
        first, second, third = (self.waits_for("engine", words=words) for words in ("Uno", "Due", "Tre"))
        self.writes(first, wait={**first.read()["wait"], "tried": self.now()})
        self.later(21)
        self.assertEqual(self.continues(), [["upgrade-run", second.state["slug"]]])
        self.untouched(third)  # beside one that is tried

    def test_nothing_that_waits_is_tried_beside_an_open_upgrade(self):
        made = self.waits_for("site")
        other = self.made("Altro")
        for state in ("running", "asks", "paused"):
            with self.subTest(state):
                self.writes(other, state="asks" if state == "asks" else "running", ask={"id": "u2-q1", "what": "name", "says": "Quale?", "names": {}, "answers": [LAST]} if state == "asks" else None)
                if state == "running":
                    self.submit(other, ["upgrade-run", "u2"])
                elif state == "paused":
                    self.stops(other)
                self.untouched(made)
                before, started = made.read(), len(self.started)
                with self.assertRaisesRegex(upgrade.AnswerError, "^un modello alla volta: aspetta che finisca, oppure premi Ferma e poi Lascia stare$"):
                    self.press(made, 1)
                self.assertEqual((made.read(), self.started[started:]), (before, []))
                if state == "running":
                    self.job_ends(other, 0)
        code, out, err = self.run_command("upgrade", "--answer", "u1", before["ask"]["id"], "1")
        self.assertEqual((code, out, err), (1, "", "overgear: un modello alla volta: aspetta che finisca, oppure premi Ferma e poi Lascia stare\n"))
        self.assertEqual(self.press(made, 2)["state"], "stopped")  # this one is always taken
        self.writes(other, state="stopped", ask=None)
        third = self.waits_for("site", words="Terzo")
        self.assertEqual(self.press(third, 1)["state"], "running")

    def test_a_site_that_does_not_answer_is_waited_for(self):
        def down(status):
            """No answer at all to the two finds; the one question that follows, whether the site answers, gets `status`."""
            searches = []

            def search(*args, **kwargs):
                searches.append(args)
                if len(searches) > 2 and status == 200:
                    return []
                raise hf.HfError("https://huggingface.co: it does not answer", status if len(searches) > 2 else None)

            return mock.patch.object(hf, "search", search)

        for status, waits in ((None, True), (503, True), (429, True), (404, False), (200, False)):
            with self.subTest(status):
                made = self.made()
                with down(status):
                    self.submit(made, ["upgrade-run", made.state["slug"]])
                    doc = self.runs(made)
                self.assertEqual(self.hands.names()[-2:], ["find", "find"])
                if waits:
                    self.assertEqual((doc["state"], doc["wait"]["what"], doc["waits_for"]), ("waits", "site", "Aspetto che il sito dei modelli risponda."))
                    self.assertEqual(self.continues(), [["upgrade-run", made.state["slug"]]])
                    self.assertIsNotNone(self.runs(made)["slug"])  # it answers again
                else:
                    self.assertEqual(self.ask(doc, "failed", "Riprova")["names"], {"step": "find"})
                self.writes(made, state="stopped", waits_for=None, wait=None, ask=None)

    def test_a_download_that_the_site_breaks_is_waited_for_too(self):
        made = self.typed()
        self.site.broken = ["https://huggingface.co: the connection was reset"] * 2
        with mock.patch.object(hf, "search", side_effect=hf.HfError("https://huggingface.co: it does not answer", 502)):
            doc = self.runs(made)
        self.assertEqual((doc["wait"], self.hands.names().count("fetch")), ({"what": "site", "step": "reference", "tried": doc["wait"]["tried"]}, 2))
        made.write({**doc, "state": "stopped", "waits_for": None, "wait": None, "ask": None})
        self.hands.plays["duel"] = lambda argv: (1, "overgear: the disk is on fire\n")
        other = self.typed()
        with mock.patch.object(hf, "search", side_effect=AssertionError("nobody asks the site about a step that does not need it")):
            self.assertEqual(self.runs(other)["ask"]["what"], "failed")

    def test_a_wait_is_told_once(self):
        self.leave(70)
        made = self.typed()
        told = "«Test Model 7B»: Aspetto che si liberino "
        self.assertEqual((made.read()["wait"]["what"], len(self.told), self.told[0].startswith(told)), ("disk", 1, True))
        ask = made.read()["ask"]["id"]
        for free in (75, 80):  # another figure is no news
            self.leave(free)
            self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
            before = made.read()
            doc = self.runs(made)
            self.assertEqual((doc["state"], len(self.told), doc["ask"]["id"]), ("waits", 1, ask))
            self.assertNotIn(before["waits_for"], doc["waits_for"])
            self.assertGreater(doc["wait"]["tried"], before["wait"]["tried"])
        self.leave(300)
        self.continues()
        self.runs(made)
        self.assertEqual(self.told[1:], ["«Test Model 7B» riprende da dove era: scarico l'originale.", "«Test Model 7B»: Aspetto le misure."])

    def test_a_wait_after_another_is_told(self):
        """What it waits for has changed, although it never got to go on."""
        self.status = None
        made = self.typed()
        self.assertEqual(made.read()["wait"]["what"], "launcher")
        self.status, self.lacking = {"engine": {}}, [CARD]
        self.assertEqual(self.continues(), [["upgrade-run", "u1"]])
        doc = self.runs(made)
        self.assertEqual((doc["wait"]["what"], self.told), ("limits", ["«Test Model 7B»: Aspetto che firemine torni a rispondere.", "«Test Model 7B»: " + NO_LIMIT]))
        self.assertEqual([rule["what"] for rule in doc["rules"]], ["limits"])  # the report says what it waits for, and not what it waited for

    def test_a_wait_after_a_pause_is_another_one(self):
        """He stopped it and went on with it: he is told again, and the question beside it is a new one, which a page that stayed open does not answer."""
        self.status = None
        made = self.typed()
        ask = made.read()["ask"]["id"]
        self.stops(made)
        self.assertIsNone(made.read()["wait"])
        self.assertEqual(self.run_command("upgrade", "--resume", "u1")[0], 0)
        doc = self.runs(made)
        self.assertEqual((doc["state"], self.told), ("waits", ["«Test Model 7B»: Aspetto che firemine torni a rispondere."] * 2))
        self.assertNotEqual(doc["ask"]["id"], ask)

    def test_his_press_is_told_once_too(self):
        self.status = None
        made = self.typed()
        self.assertEqual(self.press(made, 1)["state"], "running")
        self.assertEqual((self.runs(made)["state"], self.told), ("waits", ["«Test Model 7B»: Aspetto che firemine torni a rispondere."]))
        self.press(made, 1)
        self.status = {"engine": {}}
        self.runs(made)
        self.assertEqual(self.told[1:], ["«Test Model 7B» riprende da dove era: cerco il modello.", "«Test Model 7B»: Aspetto le misure."])

    # ---- the unread model

    def release(self, mirror: str, tag: str, *archs: str) -> str:
        """A release of the made-up engine, which reads these architectures; its commit."""
        os.makedirs(os.path.join(mirror, "src"), exist_ok=True)
        fsio.write_text(os.path.join(mirror, "src", "llama-arch.cpp"), "// %s\n%s" % (tag, arch_table(*archs)))
        git(mirror, "add", "-A")
        git(mirror, "commit", "-q", "-m", tag)
        git(mirror, "tag", tag)
        return git(mirror, "rev-parse", "HEAD").strip()


class PhasesLimitsTest(PhasesBase):
    """The phases of a campaign hold the card for hours, all but the first."""

    def test_a_phase_that_takes_the_card_does_not_begin_without_the_limits(self):
        lacking, played = [], self.hands.command

        def command(argv, started=lambda pgid: None):
            if argv[0] == "intake":
                lacking.append(CARD)
            return played(argv, started)

        with mock.patch.object(limits, "missing", side_effect=lambda root="/": list(lacking)), mock.patch.object(self.hands, "command", command):
            doc = self.upgraded()
        self.assertEqual((doc["state"], doc["wait"]["what"], doc["steps"][-1]["name"], doc["steps"][-1]["state"]), ("waits", "limits", "quality", "running"))
        self.assertEqual([argv[:3] for argv in self.hands.ran[-2:]], [["intake", doc["slug"]], ["decide", doc["slug"], "intake"]])
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["state"], doc["slug"] is not None), ("done", True))


class UnitsTest(unittest.TestCase):
    """The service and the timer that he links once (docs/agent-guide.md, section 3)."""

    def words(self, name: str) -> list:
        """The lines of a unit that are neither a comment nor empty."""
        return [line for line in slurp(os.path.join(ROOT, "scripts", name)).splitlines() if line and not line.startswith("#")]

    def test_the_units_run_a_command_that_parses(self):
        service, timer = self.words("overgear-continue.service"), self.words("overgear-continue.timer")
        ran = []
        for line in service:  # by hand: `configparser` refuses two lines with one key
            if line.startswith("ExecStart"):
                self.assertRegex(line, r"^ExecStart(?:Pre)?=-%h/firemine/")  # the next line runs whatever this one gave
                program, *words = shlex.split(line.partition("=-%h/firemine/")[2])
                self.assertTrue(os.access(os.path.join(ROOT, program), os.X_OK), program)
                if program == "scripts/overgear":
                    ran.append(vars(cli.build_parser().parse_args(words)))
        self.assertIn(("upgrade", True), [(args["command"], args.get("go_on")) for args in ran])
        lines = [line.partition("=-%h/firemine/")[2] for line in service if line.startswith("ExecStart")]
        self.assertEqual((lines[0], lines[-1]), ("scripts/firemine-rescue", "scripts/overgear night --due"))  # without the launcher nothing else can work, and a night sees an upgrade that was just taken up
        for line in ("Type=oneshot", "After=firemine-serve.service", "WorkingDirectory=%h/firemine", "KillMode=process"):
            self.assertIn(line, service)
        self.assertEqual([line for line in timer if line.startswith(("On", "Persistent", "WantedBy", "Unit"))], ["OnStartupSec=3min", "OnCalendar=*-*-* 02:00:00", "WantedBy=timers.target"])


if __name__ == "__main__":
    unittest.main()
