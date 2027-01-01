"""Tests of the questions of an upgrade and of `upgrade --answer`: every question has ready answers, the last one leaves everything as it is, and what leaves the disk is what the answer that he
pressed names.

The runner, the finds, the downloads and `overgear.leftovers` are the real ones, over the site, the disk and the hands of test_upgrade.py; what is deleted is a sparse file of the test's own folder. An answer is given
with the command itself. Its job is only written down: the test runs it. A notice goes in a list and reaches no desktop. What the phases of the campaign and the end of an upgrade do is not tried here: where a test needs them,
it plays them.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from unittest import mock

from firemine import notice
from overgear import campaign, choose, cli, fsio, jobs, leftovers, paths, pause, upgrade, upgradearch, upgradereport

from . import fast
from .documents import doc as document, flat, section
from .test_upgrade import DISK, FREE, GB, KEEP, LAST, MADE_ROOM, ORIGINAL, UpgradeBase, slurp, write_model

HANDS = upgrade.Hands  # the real ones, which `AnswersBase` puts the hands of the test in the place of
DAY_S = 24 * 3600
TAKES = 0.3  # of its size is what a build takes of the disk, which presses it: those of his lab take 0.25 to 0.42
STAYS, WORKS, GONE = "Lasciato stare: resta il modello di prima.", "overgear ci sta ancora lavorando: riprova tra qualche secondo", "Quei file non c'erano già più."
ENOUGH = "Lo spazio ora c'è: non ho cancellato niente."
ANSWER = "Per rispondere: scripts/overgear upgrade --answer %s %s <numero>"


class AnswersBase(UpgradeBase):
    """The machine of the other tests, with a button: `press` runs the command, `started` has the jobs that it made, `told` the notices."""

    def setUp(self):
        super().setUp()
        self.told, self.started = [], []
        for patch in (mock.patch.object(notice, "tell", side_effect=lambda title, says: self.told.append((title, says))), mock.patch.object(jobs, "submit", side_effect=self.submit),
                      mock.patch.object(upgrade, "Hands", side_effect=lambda *args: self.hands)):
            patch.start()
            self.addCleanup(patch.stop)

    def submit(self, dossier, argv: list) -> str:
        self.started.append(argv)
        return os.path.basename(self.job(dossier.dir, argv, state="running")).removesuffix(".json")

    def disk(self, path: str) -> DISK:
        """The builds of the lab are on it too."""
        found = super().disk(path)
        builds = int(TAKES * sum(os.path.getsize(os.path.join(place, name)) for place, _, names in os.walk(os.path.join(paths.lab_root(), "variants")) for name in names))
        return DISK(found.total, found.used + builds, found.free - builds)

    @contextlib.contextmanager
    def late(self, looks: int = 0):
        """The disk counts what was deleted as free only once it has written that down, as his does (btrfs, every 30 s): a sync makes it, and `looks` looks after that one it shows. Nobody really sleeps."""
        shown, coming = self.disk("").free, None

        def sync() -> None:
            nonlocal coming
            coming = [looks, self.disk("").free]

        def usage(path: str) -> DISK:
            nonlocal shown, coming
            if coming and coming[0]:
                coming[0] -= 1
            elif coming:
                shown, coming = coming[1], None
            now = self.disk(path)
            free = min(shown, now.free)
            return DISK(now.total, now.total - free, free)

        with mock.patch.object(os, "sync", side_effect=sync), mock.patch.object(shutil, "disk_usage", side_effect=usage), mock.patch.object(time, "sleep") as slept:
            yield slept

    # ---- the button

    def press(self, doc: dict, number, ask_id: str | None = None) -> tuple:
        """(exit code, the last line, which is the one that a page shows him) of the answer `number` to the open question, or to the question `ask_id`."""
        def asked() -> dict | None:
            path = os.path.join(upgrade.upgrades_root(), doc["id"], "UPGRADE.json")
            return json.loads(slurp(path))["ask"] if os.path.isfile(path) else None

        before = asked()
        code, out, err = self.run_command("upgrade", "--answer", doc["id"], ask_id or doc["ask"]["id"], str(number))
        self.assertEqual((bool(err), err[:10], err.count("\n")), (True, "overgear: ", 1) if code else (False, "", 0))
        self.assertEqual(len(set(out.splitlines())), len(out.splitlines()))  # nothing is said twice
        self.assertLess(out.count(" niente."), 2)  # nor in two ways that nothing was deleted
        after = asked()
        self.assertEqual([line for line in out.splitlines() if line.startswith("Per rispondere")], [ANSWER % (doc["id"], after["id"])] if after and after != before else [])  # a question that comes of the press
        return code, (err.removeprefix("overgear: ") or out).rstrip("\n").split("\n")[-1]

    def pressed(self, doc: dict, number: int, last: str | None = None, enough: bool = False) -> dict:
        """The record after an answer that was taken, whose last line is `last`, without it that the upgrade goes on; with `enough` that line and the answer in the record also say that the room is there and nothing was
        deleted. It is written down, and a job goes on with the upgrade when it does."""
        self.started.clear()
        code, line = self.press(doc, number)
        after = upgrade.Upgrade.open(doc["id"]).read()
        self.assertEqual((code, line), (0, last or "%sVado avanti con «%s»." % (ENOUGH + " " if enough else "", after["asked"]["words"])))
        self.readable(after)
        self.plain(line, after["asked"]["words"])
        given = after["answered"][-1]
        self.assertRegex(given["at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")
        says = {"says": ENOUGH} if enough else {}
        self.assertEqual((given, len(after["answered"])), ({"id": doc["ask"]["id"], "what": doc["ask"]["what"], "answer": number, "text": doc["ask"]["answers"][number - 1], "at": given["at"], **says}, len(doc["answered"]) + 1))
        self.assertEqual(self.started, [["upgrade-run", doc["id"]]] if after["state"] == "running" else [])
        return after

    def refused(self, doc: dict, number, why: str, ask_id: str | None = None) -> None:
        """The press does nothing and says why: the record is the same byte for byte, no job begins, and he is told nothing else."""
        path, told = os.path.join(upgrade.upgrades_root(), doc["id"], "UPGRADE.json"), list(self.told)
        before = slurp(path)
        self.started.clear()
        self.plain(why)
        self.assertEqual(self.press(doc, number, ask_id), (1, why))
        self.assertEqual((slurp(path), self.started, self.told), (before, [], told))

    def went_on(self, doc: dict) -> dict:
        """The record after the job that the press made ran."""
        return self.go(upgrade.Upgrade.open(doc["id"]))

    # ---- what an upgrade asks about

    def come_to(self, what: str) -> dict:
        """A new upgrade that came to the question `what` by itself, on a site and a disk that have what makes it ask and nothing of the last one."""
        shutil.rmtree(self.models, ignore_errors=True)
        self.site.repos.clear()
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500)
        self.publish_free({"Q5_K_M": 20.5, "Q4_K_M": 17, "Q4_K_S": 16})
        self.space, self.status, self.hands.plays["duel"] = 300 * GB, {"engine": {}}, self.play_duel
        if what == "waits":  # the launcher does not answer
            self.status = None
        if what == "name":
            for size in ("4B", "30B", "9B", "70B", "2B", "12B"):
                self.publish_free({"Q4_K_M": 17}, repo="free/Test-Model-%s-heretic-GGUF" % size, tags=["base_model:quantized:free/Test-Model-%s" % size])
            return self.upgraded("Test Model")
        if what == "context":
            return self.upgraded(quant="Q5_K_M", context=1048576)
        if what == "disk":
            self.brought("done", "Old", 100)
            self.leave(60)
        elif what == "drafter":
            self.drafters(One=1, Two=2)
        elif what == "abliterated":
            del self.site.repos[FREE]
            self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30, "Test-Model-7B-Q4_K_M.gguf": 17}, downloads=500)
            self.publish_free({"Q4_K_M": 17}, repo="other/Fine-Test-Model-7B-heretic-GGUF", downloads=3)
        elif what == "large":
            del self.site.repos[ORIGINAL]
            self.publish_free({"Q4_K_M": 170, "IQ1_S": 104}, moe=True)
        elif what == "maker-code":  # test_upgradearch.py has the whole way to it
            asks = upgrade.Ask(what, "Posso eseguire il programma di chi l'ha fatto?", [(upgradearch.YES, {"maker_code": True}), (upgradearch.NO, {"maker_code": False})])
            with mock.patch.object(upgradearch, "write", side_effect=asks):
                return self.upgraded()
        elif what == "power":
            self.hands.plays["duel"] = lambda argv: (1, self.power_off())
        elif what == "failed":
            self.hands.plays["duel"] = lambda argv: (1, "overgear: the disk is on fire\n")
        elif what == "discard":
            with self.ends("stopped"):
                return self.upgraded()
        elif what == "paused":  # he presses while the files are compared
            self.hands.plays["duel"] = lambda argv: (upgrade.pause(upgrade._every()[-1].state["slug"], self.launcher_config, note=self.said.append), time.sleep(fast.LIVES_S))
            with mock.patch.object(upgrade, "POLL_S", 0.05):
                return self.upgraded()
        return self.upgraded()

    def drafters(self, **sizes: float) -> list:
        """A drafter of so many GB in a folder of its own for each name; their paths."""
        found = [os.path.join(self.models, name, name.lower() + ".gguf") for name in sizes]
        for path, size in zip(found, sizes.values()):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_model(path, size, drafter=True)
        return found

    def old_build(self, name: str, size: float, days: float = 30) -> str:
        """A build of the lab of `size` GB, made `days` ago, that nobody uses; its folder."""
        home = os.path.join(paths.lab_root(), "variants", name)
        os.makedirs(os.path.join(home, "variant", "build"))
        with open(os.path.join(home, "variant", "build", "llama-server"), "wb") as stream:
            stream.truncate(int(size * GB))
        record = os.path.join(home, "variant", "VARIANT.json")
        fsio.write_json(record, {"id": name, "family": "llama-vulkan", "flavour": None, "tree": None, "binaries": {}})
        os.utime(record, (time.time() - days * DAY_S,) * 2)
        return home

    def clean(self) -> None:
        """He takes away the builds that nobody uses, with the command."""
        listed = self.run_command("clean")[1]
        self.assertEqual(self.run_command("clean", "--yes", listed.split()[-1])[0], 0)

    def here(self) -> list:
        """Every file of the folder of the models."""
        return sorted(os.path.join(place, name) for place, _, names in os.walk(self.models) for name in names)

    # ---- the end of an upgrade

    @contextlib.contextmanager
    def ends(self, state: str, why: str = "nessun file passa le prove"):
        """The upgrades of the `with` end in this state as soon as their campaign is ready. `done`: the first file is registered and adopted, with 98.84 tokens a second in the series that measured it."""
        def phases(runner: upgrade.Runner) -> bool:
            if state != "done":
                runner._close(state, runner._failed(why) if state == "failed" else None)
                return False
            made = campaign.Campaign.open(paths.campaign_root(), runner.doc["slug"])
            self.register(runner.doc["files"][0]["path"])
            made.state["phases"]["adopt"]["status"] = "done"
            made.save()
            for path, record in (("adopt/ADOPT.json", {"launch": {"sid": "confirm", "arms": ["best"]}}),
                                 ("series/confirm/RESULT.json", {"arms": {"best": {"failed": None, "disturbed": [], "summary": {"u2": {"n": 3, "median": 98.84, "min": 98.0, "max": 99.0, "worst": 97.0}}}}})):
                os.makedirs(os.path.dirname(os.path.join(made.dir, path)))
                fsio.write_json(os.path.join(made.dir, path), record)
            return True

        with mock.patch.object(upgrade.Runner, "_phases", phases), mock.patch.object(upgrade.Runner, "_finish", lambda runner: runner._close("done", runner._installed())):
            yield


class AnswerTest(AnswersBase):
    def test_every_question_has_ready_answers_and_the_last_changes_nothing(self):
        answers = {"name": ["Test-Model-7B, di maker (30,0 GB)", *("Test-Model-%s, di free (17,0 GB)" % size for size in ("4B", "30B", "9B", "70B"))],
                   "context": [mock.ANY, "Usa un file più piccolo (Q4_K_M, 17,0 GB)"], "disk": ["Cancella questo file (100,0 GB)", MADE_ROOM],
                   "drafter": ["Cancella Two/two.gguf (2,0 GB)", "Cancella One/one.gguf (1,0 GB)"], "abliterated": ["Usa Fine-Test-Model-7B, di other (17,0 GB)", "Installa Test-Model-7B così com'è"],
                   "large": ["Sì, anche se sarà lento"], "maker-code": [upgradearch.YES, upgradearch.NO], "power": ["Riprova una volta"], "failed": ["Riprova"], "paused": ["Continua"], "discard": ["Cancella i file che non servono (63,0 GB)"],
                   "waits": ["Riprova adesso"]}
        self.assertEqual(set(answers), set(upgrade.QUESTIONS))
        for what, ready in answers.items():
            with self.subTest(what):
                doc = self.come_to(what)  # `go` looks at how each question is written (`readable`)
                self.assertEqual((doc["ask"]["what"], doc["ask"]["answers"]), (what, [*ready, KEEP if what == "discard" else LAST]))
                here, told = self.here(), list(self.told)
                after = self.pressed(doc, len(doc["ask"]["answers"]), "Non ho tolto niente." if what == "discard" else STAYS)
                self.assertEqual((after["state"], after["asked"], self.here(), self.told), ("stopped", doc["asked"], here, told))

    def test_what_no_question_is_about_is_asked_as_a_step_that_failed(self):
        """Every word of the rules of a model and of its measures comes to him as one of his questions, never as a word that he cannot answer: a rule takes it before, or the step has failed."""
        for word in dict.fromkeys((*choose.QUESTIONS, "refusals", "engine", "kl", "contradiction", "numerics", "busy", "baseline")):
            with self.subTest(word), mock.patch.object(upgrade.Runner, "_bump", side_effect=choose.Unsettled(word, "The figures of it.")):
                doc = self.go(self.with_reference(self.model))
                self.assertEqual((self.ask(doc, "failed", "Riprova")["names"], self.told[-1][1]), ({"step": "bump"}, "Serve una tua risposta per «Test Model 7B»: un passo non riesce."))

    def test_an_answer_goes_on_from_the_step_that_asked(self):
        """What was done before it is not made again: hours of downloads and of measures."""
        for what, number, step in (("name", 1, "find"), ("context", 1, "files"), ("disk", 1, "find"), ("drafter", 1, "drafter"), ("abliterated", 2, "find"), ("large", 1, "find"), ("power", 1, "duel"), ("failed", 1, "duel"),
                                   ("paused", 1, "duel"), ("waits", 1, "find")):
            with self.subTest(what):
                doc = self.come_to(what)
                after = self.pressed(doc, number)
                self.assertEqual((after["state"], after["ask"], after["waits_for"]), ("running", None, None))
                self.status, self.hands.plays["duel"] = {"engine": {}}, self.play_duel
                self.said.clear()
                with mock.patch.dict(os.environ):  # `Riprova una volta` is a word in the environment
                    done = self.went_on(after)
                self.assertEqual([name for name in upgrade.STEPS if upgrade.DOING[name] in self.said], ["limits", *upgrade.STEPS[upgrade.STEPS.index(step):]])
                self.assertEqual((done["state"], [step["state"] for step in done["steps"][:len(upgrade.STEPS)]]), ("waits", ["done"] * len(upgrade.STEPS)))  # for the measures

    def test_an_answer_to_an_older_question_is_refused(self):
        """A page that stayed open, or the phone: the same number says another thing by now."""
        self.site.broken = ["https://huggingface.co: the connection was reset"] * 2
        doc = self.come_to("failed")
        self.assertEqual(doc["ask"]["names"], {"step": "reference"})
        after = self.went_on(self.pressed(doc, 1))
        self.assertEqual((after["ask"]["id"], after["ask"]["names"]), ("u1-q2", {"step": "duel"}))
        for ask_id in ("u1-q1", "u1-q3", "u2-q2", "u1"):
            self.refused(after, 1, "la domanda è cambiata: guarda quella nuova", ask_id=ask_id)
        self.pressed(after, 1)
        self.refused(after, 1, "la domanda è cambiata: guarda quella nuova")  # the second of two presses
        for nobody in ("u7", "../u1"):
            self.assertEqual(self.press({**after, "id": nobody}, 1), (1, "non c'è nessun aggiornamento %s" % nobody))

    def test_a_number_the_question_lacks_is_refused(self):
        doc = self.come_to("disk")
        for number in (0, 4, -1, "1.5", "uno", ""):
            with self.subTest(number):
                self.refused(doc, number, "questa domanda ha 3 risposte")
        self.assertEqual(len(self.here()), 1)
        self.refused(self.upgraded("GGUF"), 2, "questa domanda ha una sola risposta")

    def test_an_answer_beside_a_pause_is_refused(self):
        """A press that stops everything and one that starts an upgrade would undo each other. A runner that has not ended yet writes the record itself."""
        doc = self.come_to("disk")
        made = upgrade.Upgrade.open(doc["id"])
        with pause.only_one():
            self.refused(doc, 1, "overgear si sta già fermando o riprendendo")
        with made.only_one():
            self.refused(doc, 1, WORKS)
        held = []

        def submit(dossier, argv):
            with self.assertRaises(pause.PauseError), pause.only_one():  # no pause comes between the answer and its job
                self.fail("the press let go of its lock")
            with made.only_one():  # the job takes it at once
                held.append(argv)
            return self.submit(dossier, argv)

        with mock.patch.object(jobs, "submit", side_effect=submit):
            self.pressed(doc, 1)
        self.assertEqual(held, [["upgrade-run", "u2"]])
        with pause.only_one(), made.only_one():
            pass  # nothing of it is held any more

    def test_a_press_that_cannot_start_the_job_keeps_the_answer(self):
        """What he sees is Italian, and the upgrade goes on with the next run."""
        doc = self.come_to("disk")
        with mock.patch.object(jobs, "submit", side_effect=jobs.JobError("cannot start job j1: no memory")):
            self.assertEqual(self.press(doc, 2), (1, "errore del programma (cannot start job j1: no memory)"))
        after = upgrade.Upgrade.open(doc["id"]).read()
        self.assertEqual((after["state"], after["ask"], after["answered"][-1]["answer"]), ("running", None, 2))

    def test_only_the_owner_answers(self):
        doc = self.come_to("disk")
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            code, _, err = self.run_command("upgrade", "--answer", doc["id"], doc["ask"]["id"], "1")
        self.assertEqual((code, self.started, upgrade.Upgrade.open(doc["id"]).read()), (1, [], doc))
        self.assertIn(campaign.ENV_EXECUTOR, err)
        for more in (["Test"], ["--quant", "Q4_K_M"], ["--context", "8192"], ["--brain"], ["--campaign", "x"]):
            code, _, err = self.run_command("upgrade", *more, "--answer", doc["id"], doc["ask"]["id"], "1")
            self.assertEqual((code, self.started, upgrade.Upgrade.open(doc["id"]).read()), (1, [], doc))
            self.assertIn("--answer si scrive da solo", err)

    def test_a_question_is_shown_with_what_answers_it(self):
        """Whoever gives his answer needs the id of the question, which only the record has: also when the question stands beside the end."""
        doc = self.come_to("discard")
        for argv, shown in ((["upgrade-run", doc["id"]], (doc["id"], doc["ask"]["id"])), (["upgrade", "GGUF"], ("u2", "u2-q1")), (["upgrade-run", "u2"], ("u2", "u2-q1"))):
            with self.subTest(argv):
                code, out, _ = self.run_command(*argv)
                self.assertEqual((code, out.splitlines()[-1]), (0, ANSWER % shown))

    def test_the_reference_explains_what_an_answer_reads_and_writes(self):
        """The pages and the later plans are written from REFERENCE.md: a key or a refusal that is not there is one that nobody handles."""
        command, record = flat(document("reference/upgrade.md") + document("reference/upgrade-rules.md")), section("REFERENCE.md", "UPGRADE.json")
        parts = []
        for what in ("disk", "drafter", "discard"):
            doc = self.come_to(what)
            parts.append(doc["ask"]["names"])
            doc = self.pressed(doc, len(doc["ask"]["answers"]), "Non ho tolto niente." if what == "discard" else STAYS)
        runner = upgrade.Runner(os.path.join(upgrade.upgrades_root(), doc["id"]), self.launcher_config, self.hands, note=self.said.append)
        runner.doc = doc
        over = runner._over_the_limit([{**doc["files"][0], "refusals": 7, "prompts": 100, "slug": doc["slug"]}]).names
        for part in (*parts, over, over["file"], doc["answered"][0], doc["brought"][0]["files"][0]):
            for key in part:
                self.assertRegex(record, "[`\"]%s[`\"]" % key)
        for words in (KEEP, MADE_ROOM, STAYS, WORKS, GONE, ENOUGH, upgrade.CHANGED, upgrade.IN_USE, "Non ho tolto niente.", "Per rispondere:"):
            self.assertIn("`%s`" % words, command)

    def test_the_command_that_a_report_names_is_one(self):
        """`## Domanda` of the user's report, and the pages, give the answer with these words."""
        command = upgradereport.question(self.upgraded("Test Modello"))[-1].removeprefix("Per rispondere: ")
        self.assertEqual(cli.build_parser().parse_args(command.replace("<numero>", "1").split()[1:]).answer, ["u1", "u1-q1", "1"])


class NameTest(AnswersBase):
    def test_a_choice_of_names_says_maker_size_and_month(self):
        """What tells two models apart for somebody who knows neither. The size is that of the file that this machine could hold; a model of which the find read no file says only whose it is."""
        self.site.repos.clear()
        self.site.publish("unsloth/Test-Model-30B-GGUF", {"Test-Model-30B-F16.gguf": 120, "Test-Model-30B-Q6_K.gguf": 23.1, "Test-Model-30B-Q4_K_M.gguf": 17}, downloads=900, modified="2026-11-05T10:11:12.000Z")
        self.site.publish("big/Test-Model-70B-GGUF", {"Test-Model-70B-Q4_K_M.gguf": 200}, downloads=800, modified="2026-03-31T23:59:59.000Z")
        self.site.publish("far/Test-Model-12B-GGUF", {"notes.txt": 9}, downloads=700, modified="2026-11-05T10:11:12.000Z")
        for number, owner in enumerate(("best", "a", "b", "c", "d", "e")):
            self.publish_free({"Q4_K_M": 5 + number}, repo="%s/Test-Model-9B-heretic-GGUF" % owner, tags=["base_model:quantized:best/Test-Model-9B"], downloads=80 - number, modified=None if owner == "best" else "2026-01-02T00:00:00.000Z")
        for name, file, downloads in (("unsloth/Test-Model-30B", "m-Q4_K_M.gguf", 30), ("big/Test-Model-70B", "m-Q4_K_M.gguf", 20), ("far/Test-Model-12B", "notes.txt", 10)):  # each of them has a version without refusals
            self.site.publish("free/%s-heretic-GGUF" % name.split("/")[1], {file: 4}, tags=["base_model:quantized:%s-GGUF" % name], downloads=downloads)
        doc = self.upgraded("Test Model")
        self.ask(doc, "name", "Test-Model-9B, di best (5,0 GB)", "Test-Model-30B, di unsloth (23,1 GB, novembre 2026)", "Test-Model-70B, di big (marzo 2026)", "Test-Model-12B, di far")
        self.assertNotIn("far/Test-Model-12B-GGUF", [repo["id"] for repo in json.loads(slurp(os.path.join(paths.lab_root(), "finds", "u1-test-model", "FIND.json")))["repos"]])
        after = self.pressed(doc, 1)
        self.assertEqual((after["asked"]["words"], self.went_on(after)["slug"]), ("best/Test-Model-9B", "test-model-9b-heretic-q4-k-m"))

    def test_two_spellings_of_one_name_are_one_answer(self):
        """Nobody has his words in the name of a model, so he is shown what the search found. Two answers that read the same and lead to the same model would tell him nothing, and take the place of another one."""
        self.site.repos.clear()
        for number, name in enumerate(("Test-Model-7B-Fine", "Test-Model-7B_fine", "test-model-7b-FINE", "Test-Model-4B", "Test-Model-9B", "Test-Model-12B", "Test-Model-30B")):
            self.publish_free({"Q4_K_M": 5 + number}, repo="free/%s-heretic-GGUF" % name, downloads=90 - number)
        doc = self.upgraded("Test Model free")
        ask = self.ask(doc, "name", "Test-Model-7B-Fine, di free (5,0 GB)", *("Test-Model-%s, di free (%d,0 GB)" % each for each in (("4B", 8), ("9B", 9), ("12B", 10))), "Aspettalo: ci riprovo ogni giorno")
        self.assertEqual(ask["names"]["asked"][0], {"words": "free/Test-Model-7B-Fine-heretic-GGUF"})
        self.assertEqual(self.went_on(self.pressed(doc, 1))["model"], "Test-Model-7B-Fine")

    def test_another_model_keeps_nothing_of_the_one_before(self):
        """The question can come after hours of work on the first one, that he had wanted although it refuses. What it brought is still in the record, so that he is asked about it at the end."""
        doc = self.come_to("failed")
        made, name = upgrade.Upgrade.open(doc["id"]), "other/Fine-Test-Model-7B-heretic-GGUF"
        doc = {**doc, "asked": {**doc["asked"], "abliterated": False, "refuses": doc["files"][0]["path"], "large": "free/one.gguf"}, "answered": [{"what": "abliterated", "text": "Installa Test-Model-7B così com'è"}],
               "ask": {**doc["ask"], "what": "name", "answers": ["Fine-Test-Model-7B, di other (17,0 GB)", LAST], "names": {"asked": [{"words": name}]}}}
        made.write(doc)
        self.publish_free({"Q4_K_M": 17}, repo=name, downloads=3)
        after = self.pressed(doc, 1)
        self.assertEqual((after["model"], after["reference"], after["files"], after["uses"], after["slug"], after["brought"]), (None, None, [], [], None, doc["brought"]))
        self.assertEqual((after["asked"], upgrade.his_words(after, "/m/one.gguf")), ({**upgrade.ASKED, "words": name}, None))
        self.assertEqual([step["name"] for step in after["steps"]], ["limits"])
        self.hands.plays["duel"] = self.play_duel
        done = self.went_on(after)
        self.assertEqual((done["model"], done["slug"]), ("Fine-Test-Model-7B", "fine-test-model-7b-heretic-q4-k-m"))

    def test_the_press_that_names_a_file_lets_that_file_alone_in(self):
        """Every file refuses more often than the limit lets, each counted in a campaign of its own. He takes the one that refuses the fewest: no other one is tried, and his words close the phase that had stopped it."""
        counted = {"Q4_K_M": 9, "Q4_K_S": 7}

        def phases(runner: upgrade.Runner) -> bool:  # what the rules of the phase `quality` do with the counts, once they are there
            doc, name = runner.doc, runner.doc["slug"]
            words = upgrade.his_words(doc, doc["files"][0]["path"])
            if words is None:
                entries = [{**entry, "refusals": counted[entry["quant"]], "prompts": 100, "slug": "%s-%s" % (name, entry["quant"].lower().replace("_", "-"))} for entry in doc["files"]]
                for entry in entries:
                    made = campaign.Campaign.create(paths.campaign_root(), entry["path"], entry["quant"], doc["context"], entry["slug"])
                    made.skip("intake", "it is not looked at here")
                    made.start_phase("quality")
                    os.makedirs(os.path.join(made.dir, "quality"))
                    fsio.write_json(os.path.join(made.dir, "quality", "QUALITY.json"), {})
                runner._ask(runner._over_the_limit(entries))
            else:
                runner._done(["decide", "--", name, "quality", "it refuses, and the user wants it: «%s» (upgrade %s)" % (words, doc["id"])])
                runner._wait(upgrade.Waits(None, "Aspetto le misure."))
            return False

        with mock.patch.object(upgrade.Runner, "_phases", phases):
            doc = self.upgraded()
            self.assertEqual(self.files_of(doc), ["Q4_K_M", "Q4_K_S"])
            text = "Installa Test-Model-7B-heretic-Q4_K_S.gguf così com'è (7 rifiuti su 100)"
            self.ask(doc, "abliterated", text)
            after = self.pressed(doc, 1)
            path, other = (self.local(FREE, "Test-Model-7B-heretic-%s.gguf" % quant) for quant in ("Q4_K_S", "Q4_K_M"))
            self.assertEqual(([entry["path"] for entry in after["files"]], after["slug"], after["asked"]["refuses"]), ([path], doc["slug"] + "-q4-k-s", path))
            self.assertEqual((upgrade.his_words(after, path), upgrade.his_words(after, other)), (text, None))
            ran = len(self.hands.ran)
            done = self.went_on(after)
        self.assertEqual([argv[0] for argv in self.hands.ran[ran:]], ["decide"])
        decision = campaign.Campaign.open(paths.campaign_root(), done["slug"]).state["phases"]["quality"]
        self.assertEqual((decision["status"], text in decision["decision"]), ("done", True))
        self.assertEqual((self.files_of(done), done["state"]), (["Q4_K_S"], "waits"))

    def test_his_words_for_a_model_that_refuses_are_for_all_of_its_files(self):
        doc = self.come_to("abliterated")
        self.assertIsNone(upgrade.his_words(doc, "/m/one.gguf"))
        after = self.pressed(doc, 2)
        self.assertEqual(upgrade.his_words(after, "/m/one.gguf"), "Installa Test-Model-7B così com'è")
        after = self.pressed(self.come_to("abliterated"), 1)
        self.assertIsNone(upgrade.his_words(after, "/m/one.gguf"))  # he took another model, which has none


class DiskTest(AnswersBase):
    def test_the_yes_deletes_exactly_the_files_of_the_question(self):
        """The largest download first, each whole: its parts go together. A file of his in the same folder stays, and so does what the question did not need."""
        parts = [self.on_disk("old/Split-GGUF", "Split-0000%d-of-00002.gguf" % number, size=10) for number in (1, 2)]
        his = write_model(os.path.join(os.path.dirname(parts[0]), "Mine-Q4_K_M.gguf"), 1)
        made = self.made("Old")
        made.write({**made.read(), "state": "stopped", "brought": [{"repo": "old/Split-GGUF", "quant": "Q8_0", "files": list(map(self.part, parts)), "bytes": 0}]})
        cut = self.on_disk("old/Cut-GGUF", "Cut.gguf", size=3)
        os.rename(cut, cut + ".part")
        self.brought("failed", "Cut", 3)
        single, spare = self.brought("done", "Single", 12), self.brought("done", "Spare", 2)
        self.leave(76.5)  # 33.9 GB too little for the original, the smallest file and what stays free
        doc = self.upgraded()
        self.ask(doc, "disk", "Cancella questi 4 file (35,0 GB)", MADE_ROOM)
        self.assertEqual(doc["ask"]["names"]["files"], [*parts, single, cut + ".part"])
        self.assertEqual(self.here(), sorted([*parts, single, cut + ".part", spare, his]))
        self.pressed(doc, 1)
        self.assertEqual(self.here(), sorted([spare, his]))
        self.assertFalse(os.path.exists(os.path.dirname(single)))  # a folder goes with its last file
        self.assertEqual(self.went_on(doc)["slug"], "test-model-7b-heretic-q4-k-m")

    def test_the_room_that_a_question_asks_for_is_enough(self):
        """Of the files that fit, the largest is the last that the choice gives up when the room is short (`choose.candidates`). With the room of the smallest alone, the run after his answer would end in a step that fails."""
        self.brought("done", "Old", 2)
        self.leave(110.5)  # 0.1 GB more than the original and the smallest file take: no question before the download
        doc = self.upgraded()
        self.assertEqual((self.ask(doc, "disk", "Cancella questo file (2,0 GB)", MADE_ROOM)["says"], doc["steps"][-1]["name"]), ("Mancano 1,0 GB per scaricare il modello.", "files"))
        done = self.went_on(self.pressed(doc, 1))
        self.assertEqual((done["slug"], self.files_of(done)), ("test-model-7b-heretic-q4-k-m", ["Q4_K_M"]))

    def test_the_next_run_finds_the_room_that_his_yes_made(self):
        """The job that the press starts looks at the disk after a second. Without what was deleted it would ask for a second file, which need not go, or wait for room that is there."""
        for looks in (0, 3):
            with self.subTest(looks=looks):
                shutil.rmtree(self.models, ignore_errors=True)
                old, spare = (self.brought("done", "%s-%d" % (name, looks), size) for name, size in (("Old", 30), ("Spare", 26)))
                self.leave(85)  # 25.4 GB too little
                rooms = []
                with self.late(looks) as slept, mock.patch.object(jobs, "submit", side_effect=lambda *args: (rooms.append(shutil.disk_usage("").free // GB), self.submit(*args))[1]):
                    doc = self.upgraded()
                    self.assertEqual(self.ask(doc, "disk", "Cancella questo file (30,0 GB)", MADE_ROOM)["names"]["files"], [old])
                    done = self.went_on(self.pressed(doc, 1))
                self.assertEqual((rooms, self.files_of(done), done["questions"], os.path.isfile(spare)), ([115], ["Q4_K_M"], 1, True))
                self.assertEqual(slept.call_args_list, [mock.call(upgrade.LOOK_S)] * looks)  # he waits no longer than the disk

    def test_a_list_that_is_no_longer_enough_stays_on_the_disk(self):
        """Something else filled the disk between the question and his answer: his file would go, and the download would wait all the same."""
        old = self.brought("done", "Old", 100)
        self.leave(60)  # 50.5 GB too little
        doc = self.upgraded()
        self.ask(doc, "disk", "Cancella questo file (100,0 GB)", MADE_ROOM)
        self.leave(0)
        done = self.went_on(self.pressed(doc, 1))
        self.assertEqual((done["state"], done["waits_for"], self.here()), ("waits", "Aspetto che si liberino 110,5 GB sul disco.", [old]))

    def test_a_run_counts_the_room_that_he_made_a_moment_ago(self):
        """He empties the disk by hand and presses, or goes on with an upgrade that waits for the room."""
        for name in ("Old", None):
            with self.subTest(name):
                shutil.rmtree(self.models, ignore_errors=True)
                his = self.on_disk("his/Own-GGUF", "Own.gguf", size=60)
                if name:
                    self.brought("done", name, 100)
                self.leave(60)
                with self.late():
                    doc = self.upgraded()
                    self.assertEqual(doc["state"], "asks" if name else "waits")
                    os.unlink(his)
                    done = self.went_on(self.pressed(doc, 2) if name else doc)
                self.assertEqual((self.files_of(done), done["questions"]), (["Q4_K_M"], 1))  # `disk`, or the one beside the wait

    def test_a_press_counts_the_room_that_he_made_a_moment_ago(self):
        """He takes away a thing that the question names, by hand or with `clean`, and presses its answer at once. The disk does not show it by itself yet: a second file, which need not go, would be offered in its place."""
        def by_hand() -> None:
            os.unlink(doc["ask"]["names"]["files"][0])

        for take, builds, free, answer in ((by_hand, 0, 105.5, "Cancella questo file (8,0 GB)"), (self.clean, 100, 82.5, "Cancella questi 2 file e una cartella di prove (34,0 GB)")):
            with self.subTest(take.__name__):
                shutil.rmtree(self.models, ignore_errors=True)
                _, spare = (self.brought("done", "%s-%s" % (name, take.__name__), size) for name, size in (("Old", 8), ("Spare", 6)))
                if builds:
                    self.old_build("prova-vecchia", builds)  # 20 GB of it are sure to come back, and 30 do
                self.leave(free)  # 5 GB too little, and 28
                with self.late():
                    doc = self.upgraded()
                    self.ask(doc, "disk", answer, MADE_ROOM)
                    take()
                    done = self.went_on(self.pressed(doc, 1, enough=True))
                self.assertEqual((self.files_of(done), done["questions"], os.path.isfile(spare)), (["Q4_K_M"], 1, True))

    def test_a_disk_that_does_not_show_it_is_looked_at_for_a_while(self):
        """Something else can take the room at that moment. The press ends, and the next run says how it is."""
        doc = self.come_to("disk")
        with mock.patch.object(shutil, "disk_usage", return_value=self.disk("")), mock.patch.object(time, "sleep") as slept:
            self.pressed(doc, 1)
        self.assertEqual(self.here(), [])
        self.assertTrue(30 < sum(call.args[0] for call in slept.call_args_list) <= 40)

    def test_builds_count_for_what_they_give_back(self):
        """His disk presses what a build is made of: the third part of its size comes back. Counted by its size, one yes after another would take the builds, and the room would still not be there."""
        homes = [self.old_build("prova-%d" % number, 10) for number in range(5)]
        self.leave(99.5)  # 11 GB too little: they take 15 GB, and 10 are sure
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["waits_for"]), ("waits", "Aspetto che si liberino 11,0 GB sul disco."))
        self.leave(105)  # 5.5 GB too little
        doc = self.upgraded()
        self.assertEqual(self.ask(doc, "disk", "Cancella queste 3 cartelle di prove (6,0 GB)", MADE_ROOM)["names"]["bytes"], 6 * GB)
        done = self.went_on(self.pressed(doc, 1))
        self.assertEqual((self.files_of(done), done["questions"], sum(os.path.isdir(os.path.join(home, "variant", "build")) for home in homes)), (["Q4_K_M"], 1, 2))

    def test_builds_on_another_disk_make_no_room_for_a_model(self):
        """They are left over all the same, and are asked about at the end. What he reads as freed is then of both disks."""
        self.old_build("prova-vecchia", 100)
        real = os.stat

        def stat(path, *args, **more):
            found = real(path, *args, **more)
            return os.stat_result([*found[:2], found.st_dev + 1, *found[3:]]) if path == paths.lab_root() else found

        def usage(path: str) -> DISK:
            models, both = UpgradeBase.disk(self, path), self.disk(path)
            return DISK(both.total, both.total, 500 * GB + both.free - models.free) if path == paths.lab_root() else models

        self.leave(105)
        with mock.patch.object(os, "stat", side_effect=stat), mock.patch.object(shutil, "disk_usage", side_effect=usage):
            self.space -= 30 * GB  # what the build takes, which is not on the disk of the models
            doc = self.upgraded()
            self.assertEqual((doc["state"], doc["waits_for"]), ("waits", "Aspetto che si liberino 5,5 GB sul disco."))
            self.leave(300)
            with self.ends("stopped"):
                doc = self.went_on(doc)
            self.assertEqual(doc["ask"]["says"], "Sul disco restano 83,0 GB che nessuno usa: 3 file scaricati per questo modello e una cartella di vecchie prove.")
            self.pressed(doc, 1, "Ho liberato 93,0 GB.")

    def test_files_of_the_question_that_he_deleted_himself(self):
        """He pressed all the same, and the room is still short. No file of his is needed by anybody: the upgrade goes on, and says what it waits for."""
        doc = self.come_to("disk")
        os.unlink(doc["ask"]["names"]["files"][0])
        self.leave(60)
        done = self.went_on(self.pressed(doc, 1))
        self.assertEqual((done["state"], done["waits_for"]), ("waits", "Aspetto che si liberino 50,5 GB sul disco."))

    def test_what_is_left_of_the_question_is_free_and_not_enough(self):
        """`clean` took the build that the question names, or somebody emptied it by hand, and something else filled the disk. Nobody uses what is left, so he does not read that somebody does, at every press: the question is
        over, and the next run says how much is lacking."""
        def emptied() -> None:
            os.truncate(os.path.join(home, "variant", "build", "llama-server"), 0)

        for change in (self.clean, emptied):
            with self.subTest(change.__name__):
                shutil.rmtree(self.models, ignore_errors=True)
                old, home = self.brought("done", "Old-" + change.__name__, 20), self.old_build("prova-" + change.__name__, 5)
                self.leave(90)  # 20.5 GB too little
                doc = self.upgraded()
                self.assertEqual(self.ask(doc, "disk", "Cancella questo file e una cartella di prove (21,0 GB)", MADE_ROOM)["names"]["builds"], [home])
                change()
                self.leave(65)
                done = self.went_on(self.pressed(doc, 1))
                self.assertEqual((done["state"], done["waits_for"], self.here()), ("waits", "Aspetto che si liberino 45,5 GB sul disco.", [old]))

    def test_builds_are_offered_when_the_files_are_not_enough(self):
        self.brought("done", "Old", 5)
        large, small, spare, young = self.old_build("prova-grande", 15), self.old_build("prova-piccola", 10), self.old_build("prova-minima", 2.5), self.old_build("prova-nuova", 50, days=2)
        self.leave(106)  # 4.5 GB too little: the file is enough, and no build is measured
        with mock.patch.object(leftovers, "builds", side_effect=AssertionError("somebody measured the builds")):
            self.assertEqual(self.ask(self.upgraded(), "disk", "Cancella questo file (5,0 GB)", MADE_ROOM)["names"]["builds"], [])
        self.leave(101.5)  # 9 GB too little
        doc = self.upgraded()
        names = self.ask(doc, "disk", "Cancella questo file e 2 cartelle di prove (10,0 GB)", MADE_ROOM)["names"]
        self.assertEqual((names["files"], names["builds"], names["bytes"] // GB, set(names["stats"])), ([self.local("old/Old-GGUF", "Old.gguf")], [large, small], 10, {self.local("old/Old-GGUF", "Old.gguf"), large, small}))
        self.pressed(doc, 1)
        self.assertEqual([os.path.isdir(os.path.join(home, "variant", "build")) for home in (large, small, spare, young)], [False, False, True, True])
        self.assertTrue(os.path.isfile(os.path.join(large, "variant", "VARIANT.json")))  # what it was stays written
        self.assertEqual((self.here(), self.went_on(doc)["slug"]), ([], "test-model-7b-heretic-q4-k-m"))
        shutil.rmtree(self.models)
        self.leave(110)  # 0.5 GB too little, and no file to offer
        self.ask(self.upgraded(), "disk", "Cancella questa cartella di prove (0,5 GB)", MADE_ROOM)
        self.old_build("prova-media", 5)
        self.leave(109.2)
        self.ask(self.upgraded(), "disk", "Cancella queste 2 cartelle di prove (1,5 GB)", MADE_ROOM)

    def test_a_short_disk_never_offers_what_this_upgrade_takes(self):
        """An earlier upgrade of the same model brought the original, in two parts, and one file more. The original is this one's too: it is in the record before the first question."""
        name = "Test-Model-7B-Q8_0-0000%d-of-00002.gguf"
        self.site.publish(ORIGINAL, {name % 1: 15, name % 2: 15}, downloads=500)
        here = [self.on_disk(ORIGINAL, name % number) for number in (1, 2)]
        old = self.brought("failed", "Old", 4, more=here)
        self.leave(78)  # 2.5 GB too little for the smallest file
        doc = self.upgraded()
        self.assertEqual(self.ask(doc, "disk", "Cancella questo file (4,0 GB)", MADE_ROOM)["names"]["files"], [old])
        self.assertEqual(doc["uses"][:2], here)
        self.assertEqual([os.path.basename(path).rpartition("heretic-")[2] for path in doc["uses"][2:]], ["Q4_K_S.gguf", "Q6_K.gguf", "Q5_K_M.gguf"])  # the smallest, and the largest that he could download
        os.unlink(old)
        self.leave(78)
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["waits_for"], self.here()), ("waits", "Aspetto che si liberino 2,5 GB sul disco.", here))

    def test_each_choice_is_in_the_record_before_it_is_fetched(self):
        """Whoever asks about the disk meanwhile offers none of it: another upgrade, or this one."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30, "dflash-Test-Model-7B-Q8_0.gguf": (1.9, {"drafter": True})}, downloads=500)
        made, uses = self.made(), []
        self.hands.plays["fetch"] = lambda argv: (uses.append(made.read()["uses"]), self.hands.real(argv))[1]
        doc = self.go(made)
        original, drafter = (self.local(ORIGINAL, name) for name in ("Test-Model-7B-Q8_0.gguf", "dflash-Test-Model-7B-Q8_0.gguf"))
        files = [entry["path"] for entry in doc["files"]]
        self.assertEqual(len(uses), 4)
        for path, taken in zip((original, drafter, *files), uses):
            self.assertIn(path, taken)
        self.assertEqual(set(doc["uses"]), {original, drafter, *files})
        self.assertEqual(leftovers.models([part for record in doc["brought"] for part in record["files"]], self.launcher_config), [])

    def test_a_file_that_was_not_counted_is_in_the_record_before_it_is_fetched_too(self):
        """A slow file that he took in place of the one that he asked for, and a file that gives its header in place of an original that cannot be had."""
        def fetched(made) -> list:
            uses = []
            self.hands.plays["fetch"] = lambda argv: (uses.append(made.read()["uses"]), self.hands.real(argv))[1]
            self.go(made)
            return uses

        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 70}, downloads=500, moe=True)
        self.publish_free({"Q6_K": 85, "Q4_K_M": 40}, moe=True)
        made = self.made(quant="Q4_K_M")
        self.go(made)
        slow = self.local(FREE, "Test-Model-7B-heretic-Q6_K.gguf")
        doc = made.read()
        self.assertNotIn(slow, doc["uses"])
        doc["asked"].update(quant="Q6_K", large=FREE + "/Test-Model-7B-heretic-Q6_K.gguf")
        doc.update(state="running", waits_for=None, slug=None, duel=None, steps=[step for step in doc["steps"] if step["name"] in ("limits", "find", "reference")])
        made.write(doc)
        self.assertIn(slow, fetched(made)[-1])

        del self.site.repos[ORIGINAL]
        shutil.rmtree(self.models)
        self.publish_free({quant: size for size, quant in enumerate(("IQ3_M", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K"), 11)})
        for quant in ("Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K"):
            self.on_disk(FREE, "Test-Model-7B-heretic-%s.gguf" % quant, size=5)  # files of his with the same names
        uses = fetched(self.made())
        self.assertIn(self.local(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf"), uses[3])

    def test_he_made_room_himself(self):
        doc = self.come_to("disk")
        here = self.here()
        after = self.pressed(doc, 2)
        self.assertEqual(self.here(), here)
        again = self.went_on(after)  # he had not: the same question, with a number of its own
        self.assertEqual((again["ask"]["id"], again["ask"]["answers"], len(self.told)), ("u2-q2", doc["ask"]["answers"], 2))
        self.space += 60 * GB
        after = self.pressed(again, 2)
        self.assertEqual((self.here(), after["brought"]), (here, []))
        self.assertEqual(self.went_on(after)["slug"], "test-model-7b-heretic-q4-k-m")
        self.assertLessEqual(set(here), set(self.here()))

    def test_room_that_he_made_meanwhile_deletes_nothing(self):
        """He pressed the first answer all the same. His yes was to make room for the download, and the room is there: his file stays, whether the list is the one that he was shown or has changed since."""
        for changed in (False, True):
            with self.subTest(changed=changed):
                doc = self.come_to("disk")
                self.assertEqual(doc["ask"]["says"], "Mancano 50,5 GB per scaricare il modello.")
                if changed:
                    self.register(doc["ask"]["names"]["files"][0])
                self.space += int(50.5 * GB)  # what he read, and no more
                here = self.here()
                after = self.pressed(doc, 1, enough=True)
                self.assertEqual(self.here(), here)
                self.space += 10 * GB  # the file that the run chooses is larger than the smallest, which the question counted
                self.assertEqual(self.files_of(self.went_on(after)), ["Q4_K_M"])
                self.assertLessEqual(set(here), set(self.here()))

    def test_a_file_that_was_registered_after_the_question_survives(self):
        """Or that is another file by now, or a link to one of his. Nothing goes, not even the others of the list, and he is asked again with what may go now. When nothing may, the question stays."""
        def registered(path):
            self.register(path)

        def replaced(path):
            write_model(path, 12)  # as large as it was

        def linked(path):
            os.symlink(shutil.move(path, os.path.join(self.work, "elsewhere.gguf")), path)

        for change in (registered, replaced, linked):
            with self.subTest(change.__name__):
                shutil.rmtree(self.models, ignore_errors=True)
                large, middle, small = (self.brought("done", "%s-%s" % (name, change.__name__), size) for name, size in (("Large", 12), ("Middle", 9), ("Small", 4)))
                self.leave(98)  # 12.5 GB too little
                doc = self.upgraded()
                self.assertEqual(self.ask(doc, "disk", "Cancella questi 2 file (21,0 GB)", MADE_ROOM)["names"]["files"], [large, middle])
                time.sleep(0.01)  # the time of a file has the grain of the kernel's clock
                change(large)
                here, told = self.here(), len(self.told)
                self.assertEqual((self.press(doc, 1), self.started), ((1, "la domanda è cambiata: guarda quella nuova"), []))
                again = upgrade.Upgrade.open(doc["id"]).read()
                self.readable(again)
                self.assertEqual(self.ask(again, "disk", "Cancella questi 2 file (13,0 GB)", MADE_ROOM)["names"]["files"], [middle, small])
                self.assertEqual((self.here(), again["ask"]["id"], again["answered"], len(self.told)), (here, doc["id"] + "-q2", [], told + 1))
                self.register(middle)  # what is left is not enough
                self.refused(again, 1, "quei file ora servono: riprova quando overgear ha finito")
                self.assertEqual(self.here(), here)

    def test_leave_deletes_nothing_and_ends_the_upgrade(self):
        registry = os.path.join(self.launcher_config["data_dir"], "registry.json")
        doc = self.go(self.made(), until="drafter")
        self.brought("done", "Old", 100)
        self.leave(66)
        doc = self.went_on(doc)
        self.ask(doc, "disk", "Cancella questo file (100,0 GB)", MADE_ROOM)
        before, here, told = slurp(registry), self.here(), list(self.told)
        after = self.pressed(doc, 3, STAYS)
        self.assertEqual((after["state"], after["waits_for"], slurp(registry), self.here(), self.told), ("stopped", None, before, here, told))
        # what it brought is his to delete; nobody reminds him
        self.assertEqual((after["ask"]["what"], after["ask"]["answers"], after["ask"]["names"]["files"]), ("discard", ["Cancella i file che non servono (30,0 GB)", KEEP], [self.local(ORIGINAL, "Test-Model-7B-Q8_0.gguf")]))
        ran = len(self.hands.ran)
        self.assertEqual((self.went_on(after), len(self.hands.ran)), (after, ran))  # and no run goes on with it


class DrafterTest(AnswersBase):
    def setUp(self):
        super().setUp()
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30, "dflash-Test-Model-7B-Q8_0.gguf": (1, {"drafter": True})}, downloads=500)

    def test_two_drafters_in_one_place_are_a_question(self):
        """The launcher refuses every start that would draft while two fit the model, and only he can say which of the two he keeps. No third one is fetched beside them."""
        one, two = self.drafters(One=1, Two=2)
        doc = self.upgraded()
        ask = self.ask(doc, "drafter", "Cancella Two/two.gguf (2,0 GB)", "Cancella One/one.gguf (1,0 GB)")
        self.assertEqual((ask["says"], ask["names"]["files"], ask["names"]["builds"]), ("Il motore accetta un solo file di questo tipo, e qui ce ne sono 2: quale tolgo?", [two, one], []))
        self.assertEqual(([path for _, path in self.site.downloads], doc["rules"]), (["Test-Model-7B-Q8_0.gguf"], []))
        self.assertEqual([step["name"] for step in doc["steps"]], ["limits", "find", "reference", "bump"])  # the run after it looks for the drafter again
        here = self.here()
        after = self.pressed(doc, 2)
        self.assertEqual(self.here(), [path for path in here if path != one])
        done = self.went_on(after)
        self.assertEqual((done["drafter"], self.files_of(done), done["rules"]), ({"path": two}, ["Q4_K_M", "Q4_K_S"], []))
        self.assertNotIn("dflash-Test-Model-7B-Q8_0.gguf", [path for _, path in self.site.downloads])

    def test_a_drafter_in_use_has_no_button(self):
        """The one beside the original is the one that this upgrade drafts with, and for a file of another folder the other is a second one. With both in use nothing that he can press deletes one."""
        folder = ORIGINAL.split("/")[1]
        beside, two = self.drafters(**{folder: 1, "Two": 2})
        doc = self.upgraded()
        self.assertEqual(self.ask(doc, "drafter", "Cancella Two/two.gguf (2,0 GB)")["names"]["files"], [two])
        self.register(write_model(os.path.join(self.models, "Two", "Uses-Q4_K_M.gguf"), 3))  # somebody starts with the other one by now
        self.refused(doc, 1, "quei file ora servono: riprova quando overgear ha finito")
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["ask"]["what"], [(rule["what"], rule["gap"]) for rule in doc["rules"]]), ("waits", "waits", [("drafter", None)]))
        self.assertEqual(doc["waits_for"], "Aspetto che di questi file, che fanno la stessa cosa, ne resti uno solo: %s/%s e Two/two.gguf." % (folder, os.path.basename(beside)))
        os.unlink(two)
        done = self.went_on(doc)
        self.assertEqual((done["drafter"], self.files_of(done), done["rules"]), ({"path": beside}, ["Q4_K_M", "Q4_K_S"], []))

    def test_of_three_drafters_the_two_largest_have_a_button(self):
        one, two, three = self.drafters(One=1, Two=2, Three=3)
        doc = self.upgraded()
        self.assertIn("ce ne sono 3", self.ask(doc, "drafter", "Cancella Three/three.gguf (3,0 GB)", "Cancella Two/two.gguf (2,0 GB)")["says"])
        doc = self.went_on(self.pressed(doc, 1))
        self.assertIn("ce ne sono 2", self.ask(doc, "drafter", "Cancella Two/two.gguf (2,0 GB)", "Cancella One/one.gguf (1,0 GB)")["says"])
        os.unlink(one)  # he took one away by hand, and pressed all the same
        self.pressed(doc, 1)
        self.assertEqual((os.path.exists(two), os.path.exists(three)), (True, False))

    def test_a_drafter_that_he_took_away_is_not_the_one_of_this_upgrade(self):
        """It had one. He emptied both folders by hand and then pressed: nothing goes, and the step says what is here now."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500)  # and nobody publishes one
        both = self.drafters(**{ORIGINAL.split("/")[1]: 1, "Two": 2})
        doc = self.upgraded()
        self.assertEqual((doc["ask"]["what"], doc["drafter"]), ("drafter", {"path": both[0]}))
        for path in both:
            os.unlink(path)
        done = self.went_on(self.pressed(doc, 1))
        self.assertEqual((done["drafter"], self.files_of(done)), (None, ["Q4_K_M", "Q4_K_S"]))


class LeftOverTest(AnswersBase):
    def test_what_is_left_over_is_deleted_at_his_word(self):
        """The upgrade is done. The file that was installed is in use; the original and the other candidate served to choose it. A build of the lab that nobody uses is offered with them."""
        old = self.old_build("prova-vecchia", 10)  # 2 GB of it are sure to come back, and 3 do
        with self.ends("done"):
            doc = self.upgraded()
        installed, original, other = (self.local(*each) for each in ((FREE, "Test-Model-7B-heretic-Q4_K_M.gguf"), (ORIGINAL, "Test-Model-7B-Q8_0.gguf"), (FREE, "Test-Model-7B-heretic-Q4_K_S.gguf")))
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["answers"], doc["ask"]["says"]),
                         ("done", "discard", ["Cancella i file che non servono (48,0 GB)", KEEP], "Sul disco restano 48,0 GB che nessuno usa: 2 file scaricati per questo modello e una cartella di vecchie prove."))
        self.assertEqual((doc["ask"]["names"]["files"], doc["ask"]["names"]["builds"], self.here()), ([original, other], [old], sorted([installed, original, other])))
        after = self.pressed(doc, 1, "Ho liberato 49,0 GB.")
        self.assertEqual((after["state"], after["ask"], self.here(), os.path.isdir(os.path.join(old, "variant", "build"))), ("done", None, [installed], False))

    def left(self) -> dict:
        """An upgrade that he left before anything was downloaded: only old builds can be left over."""
        doc = self.come_to("name")
        return self.pressed(doc, len(doc["ask"]["answers"]), STAYS)

    def test_what_he_reads_as_freed_is_what_the_disk_got_back(self):
        """Others write and delete meanwhile: it is never less than what the answer said, nor more than the size of what went. A little is told in megabytes, not as 0,0 GB."""
        for number, (size, others, said, freed) in enumerate(((10, 0, "2,0 GB", "3,0 GB"), (10, -20, "2,0 GB", "2,0 GB"), (10, 20, "2,0 GB", "10,0 GB"), (0.2, 0, "40 MB", "60 MB"))):
            with self.subTest(size=size, others=others):
                self.old_build("prova-%d" % number, size)
                doc, remove = self.left(), leftovers.remove
                self.assertEqual((doc["ask"]["says"], doc["ask"]["answers"][0]), ("Sul disco restano %s che nessuno usa: una cartella di vecchie prove." % said, "Cancella i file che non servono (%s)" % said))

                def beside(items: list, config: dict) -> tuple:
                    self.space += others * GB
                    return remove(items, config)

                with mock.patch.object(leftovers, "remove", side_effect=beside):
                    self.pressed(doc, 1, "Ho liberato %s." % freed)

    def test_a_question_about_what_is_gone_is_over(self):
        """Every upgrade that ends names the same old builds, so the answer to one takes away what the next asks about; so does `clean`, and he can delete a file by hand. Nobody needs those files: he is told so, once."""
        def another() -> None:
            self.pressed(first, 1, "Ho liberato 3,0 GB.")

        for take in (another, self.clean):
            with self.subTest(take.__name__):
                home = self.old_build("prova-" + take.__name__, 10)
                first, second = self.left(), self.left()
                self.assertEqual((first["ask"]["names"]["builds"], second["ask"]["names"]["builds"]), ([home], [home]))
                take()
                after = self.pressed(second, 1, GONE)
                self.assertEqual((after["state"], after["ask"]), ("stopped", None))
        doc = self.come_to("discard")
        for path in doc["ask"]["names"]["files"]:
            os.unlink(path)
        mine = write_model(path, 3)  # one of his own, in the place of the last
        after = self.pressed(doc, 1, GONE)
        self.assertEqual((after["state"], after["ask"], self.here()), ("stopped", None, [mine]))

    def test_what_is_still_there_and_in_use_keeps_its_question(self):
        doc = self.come_to("discard")
        first, *others = doc["ask"]["names"]["files"]
        os.unlink(first)
        for path in others:
            self.register(path)
        self.refused(doc, 1, "quei file ora servono: riprova quando overgear ha finito")

    def test_an_end_with_nothing_left_over_asks_nothing(self):
        for repo, name in ((ORIGINAL, "Test-Model-7B-Q8_0.gguf"), (FREE, "Test-Model-7B-heretic-Q4_K_M.gguf"), (FREE, "Test-Model-7B-heretic-Q4_K_S.gguf")):
            self.on_disk(repo, name)  # his before: no upgrade ever offers them
        for state in leftovers.ENDED:
            with self.subTest(state), self.ends(state):
                doc = self.upgraded()
                self.assertEqual((doc["state"], doc["ask"]), (state, None))

    def test_what_came_into_use_since_the_end_stays(self):
        with self.ends("failed"):
            doc = self.upgraded()
        self.assertEqual(len(doc["ask"]["names"]["files"]), 3)
        self.register(doc["files"][0]["path"])  # he installed it by himself
        here = self.here()
        self.assertEqual(self.press(doc, 1), (1, "la domanda è cambiata: guarda quella nuova"))
        again = upgrade.Upgrade.open(doc["id"]).read()
        self.readable(again)
        self.assertEqual((again["state"], again["ask"]["id"], len(again["ask"]["names"]["files"]), self.here()), ("failed", "u1-q2", 2, here))
        self.pressed(again, 1, "Ho liberato 46,0 GB.")
        self.assertEqual(self.here(), [doc["files"][0]["path"]])

    def test_what_he_kept_is_not_offered_again_by_the_same_upgrade(self):
        doc = self.come_to("discard")
        here = self.here()
        after = self.pressed(doc, 2, "Non ho tolto niente.")
        self.assertEqual((after["state"], after["ask"], self.here()), ("stopped", None, here))
        made = upgrade.Upgrade.open(doc["id"])
        made.write({**after, "state": "running"})  # it is taken up again, and ends once more
        with self.ends("failed"):
            again = self.go(made)
        self.assertEqual((again["state"], again["ask"], self.here()), ("failed", None, here))
        self.publish_free({"Q4_K_M": 17}, repo="free/New-Model-30B-heretic-GGUF")
        self.site.publish("maker/New-Model-30B-GGUF", {"New-Model-30B-Q8_0.gguf": 30})
        self.leave(65)
        self.assertEqual(sorted(self.ask(self.upgraded("New Model 30B"), "disk", "Cancella questi 2 file (47,0 GB)", MADE_ROOM)["names"]["files"]), [path for path in here if "Q4_K_S" not in path])  # another one asks

    def test_a_file_that_was_there_before_is_never_in_the_record(self):
        """Not in part either: of a model in two parts of which one was his, none is offered. A download that was cut is in it, each part whole only once it is."""
        name = "Test-Model-7B-Q8_0-0000%d-of-00002.gguf"
        self.site.publish(ORIGINAL, {name % 1: 15, name % 2: 15}, downloads=500)
        original = [self.local(ORIGINAL, name % number) for number in (1, 2)]
        self.on_disk(ORIGINAL, name % 1)
        doc = self.upgraded(until="reference")
        self.assertEqual(([path for _, path in self.site.downloads][:1], list(map(os.path.isfile, original))), ([name % 2], [True, True]))
        self.assertNotIn(ORIGINAL, [record["repo"] for record in doc["brought"]])
        shutil.rmtree(self.models)
        made, seen = self.made(), []

        def fetch(argv):
            if argv[3] == ORIGINAL and not seen:
                seen.append(made.read()["brought"])
                self.on_disk(ORIGINAL, name % 1)  # the first part came, and some of the second
                write_model(original[1] + ".part", 1)
                return 1, "overgear: https://huggingface.co: the connection was reset\n"
            return self.hands.real(argv)

        self.hands.plays["fetch"] = fetch
        never = [{"path": path, "bytes": None, "mtime_ns": None} for path in original]  # the site says how large they are together
        for whole in (1, 2):
            record = self.go(made, until="reference")["brought"][0]
            self.assertEqual((record["repo"], record["files"]), (ORIGINAL, [*map(self.part, original[:whole]), *never[whole:]]))
        self.assertEqual(seen, [[{"repo": ORIGINAL, "quant": "Q8_0", "files": never, "bytes": sum(map(os.path.getsize, original))}]])

    def test_a_file_that_he_put_in_the_place_of_a_download_is_his(self):
        """Every try of the download broke. Before the last one he had brought the file himself: it is not in the record as it is, and nobody offers it."""
        self.hands.plays["fetch"] = lambda argv: (1, "overgear: https://huggingface.co: the connection was reset\n")
        doc = self.upgraded()
        path = self.on_disk(ORIGINAL, "Test-Model-7B-Q8_0.gguf")
        doc = self.went_on(self.pressed(doc, 1))
        self.assertEqual((doc["ask"]["what"], doc["brought"][0]["files"]), ("failed", [{"path": path, "bytes": os.path.getsize(path), "mtime_ns": None}]))
        after = self.pressed(doc, 2, STAYS)
        self.assertEqual((after["state"], after["ask"], self.here()), ("stopped", None, [path]))


class NoticeTest(AnswersBase):
    def test_a_question_an_end_and_a_failure_are_told_once_and_the_children_tell_nothing(self):
        doc = self.come_to("disk")
        asked = ("overgear", "Serve una tua risposta per «Test Model 7B»: spazio sul disco.")
        self.assertEqual(self.told, [asked])
        self.assertEqual((self.went_on(doc), self.told), (doc, [asked]))  # a run that finds the question open says nothing
        with self.ends("done"):
            done = self.went_on(self.pressed(doc, 1))
        installed = ("overgear", "«Test Model 7B» è installato: 1.048.576 token di contesto, 98,8 token al secondo.")
        self.assertEqual((self.told, done["ask"]["what"]), ([asked, installed], "discard"))
        self.assertEqual([each["says"] for each in done["notices"]], [says for _, says in self.told])
        self.told.clear()
        with self.ends("failed"):
            self.upgraded()
        self.assertEqual(self.told, [("overgear", "«Test Model 7B» non si è installato: nessun file passa le prove. Resta il modello di prima.")])
        self.told.clear()
        self.status = None  # the launcher does not answer: a wait is news once, however often it is tried
        doc = self.upgraded()
        self.assertEqual((self.went_on(doc)["state"], self.told), ("waits", [("overgear", "«Test Model 7B»: " + doc["waits_for"])]))
        self.told.clear()
        made = campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "mine")
        self.status = {"engine": {}}
        with self.ends("failed"):
            self.upgraded(None, campaign=made.state["slug"])
        self.assertEqual(self.told[-1][1], "«mine» non si è installato: nessun file passa le prove. Resta il modello di prima.")

    def test_a_child_shows_no_notice_and_neither_does_its_job(self):
        self.write("scripts/overgear", "#!/bin/sh\nenv\n")
        os.chmod(os.path.join(self.repo, "scripts", "overgear"), 0o755)
        with mock.patch.dict(os.environ):
            os.environ.pop(notice.SWITCH)
            _, text = HANDS(self.said.append).command(["find"])
            self.assertNotIn(notice.SWITCH, os.environ)  # the runner tells its own
        self.assertIn("%s=off\n" % notice.SWITCH, text)

    def test_an_installed_model_with_no_measure_has_no_figure(self):
        with self.ends("done"):
            doc = self.upgraded()
        os.unlink(os.path.join(paths.campaign_root(), doc["slug"], "series", "confirm", "RESULT.json"))
        runner = upgrade.Runner(os.path.join(upgrade.upgrades_root(), doc["id"]), self.launcher_config, self.hands, note=self.said.append)
        runner.doc = doc
        self.assertEqual(runner._installed(), "«Test Model 7B» è installato: 1.048.576 token di contesto.")

    def test_the_last_twenty_notices_stay(self):
        runner = upgrade.Runner(self.made().dir, self.launcher_config, self.hands, note=self.said.append)
        runner.doc = runner.dossier.read()
        for number in range(25):
            runner._notice("Avviso %d." % number)
        self.assertEqual(([each["says"] for each in runner.dossier.read()["notices"]], len(self.told)), (["Avviso %d." % number for number in range(5, 25)], 25))
