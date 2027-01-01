"""Tests of `remedies`: the written rules that settle in an upgrade what a programmer would be asked. What the rules of the phases decide by themselves is in test_settle.py, what the runner does with
the phases in test_upgradephases.py; their fake machine, their site and their played jobs are the ones of these tests.

Each rule is looked at from the outside: the commands that ran, the arm that is adopted, what the record and the user's report say. No network, no engine and no build script: a script of the repository is played by
its path (`FakeHands.plays`), and one that no test plays is a test that fails.
"""

from __future__ import annotations

import dataclasses
import fcntl
import os
import re
import shutil
import unittest
from unittest import mock

from firemine import httpd
from overgear import adopt, arms, batch, bumpadopt, bumpfile, bumpfinal, campaign, choose, duel, fsio, ncnumerics, paths, phases, remedies, screen, series, settle, trees, upgrade, upgradearch, upgradelarge, upgradenames, upgradereport
from tests.launcher import fixtures

from . import test_settle, test_upgrade
from .test_series import FAST, SeriesBase
from .test_settle import CONFIRM, MILLION, PhasesBase, read
from .test_upgrade import FREE, ORIGINAL, UpgradeBase, git, slurp

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts")
DEAD = "engine exited with code 1 before it was ready"
FIRST, SECOND = ("Test-Model-7B-heretic-%s.gguf" % quant for quant in ("Q4_K_M", "Q4_K_S"))  # the two files of 4 bits that fit at a million tokens


def rules(doc: dict, what: str) -> list:
    """What the record says that the rule `what` decided."""
    return [rule["says"] for rule in doc["rules"] if rule["what"] == what]


def report(doc: dict) -> str:
    """The user's report of the upgrade, of which `## Decisioni` is the part."""
    return slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, upgradereport.REPORT_FILE)).split("\n## Decisioni\n")[1].split("\n## ")[0]


class RemedyBase(PhasesBase):
    """A campaign of test_settle.py whose series leave their arms and their progress too: those that failed are made again in the same one. The waits of the runner end at once, and `slept` has how long they were."""

    def setUp(self):
        super().setUp()
        self.failures = ()  # what each run of the baseline finds, in turn, `{arm: why it failed}`; nothing after the last one
        self.made_arms = []  # the arms that each of them made
        self.contradicts = set()  # the arms of the screen whose probe says what the catalog does not
        self.silent = False  # whether the engines are asked for the larger steps of a prompt, and do not say them
        self.slept = []
        self.hands.plays.update({"screen-report": self.play_screen_report, "steps": lambda argv: (1, "overgear: the engine did not say what it would reserve on the card: its log is empty\n")})

        def sleep(seconds):
            if seconds >= 1:  # the registry of the launcher sleeps for milliseconds
                self.slept.append(seconds)

        for patch in (mock.patch.object(upgrade.time, "sleep", sleep), mock.patch.object(settle.prompt_steps, "needed", side_effect=lambda app, spec: self.silent)):
            patch.start()
            self.addCleanup(patch.stop)

    def measured(self, made, sid: str) -> int:
        directory = os.path.join(made.dir, "series", sid)
        if sid == phases.BASELINE_SID:
            self.failed, self.failures = (self.failures[0], self.failures[1:]) if self.failures else ({}, ())
        before = os.path.join(directory, "progress.json")
        finished = read(before)["finished"] if os.path.exists(before) else []
        code = super().measured(made, sid)
        new = [name for name in read(directory, "RESULT.json")["arms"] if name not in finished]
        for name in new:
            os.makedirs(os.path.join(directory, "arms", name))
            fsio.write_json(os.path.join(directory, "arms", name, "arm.json"), {"failed": self.failed.get(name)})
        fsio.write_json(before, {"finished": [*finished, *new], "timing": {}, "disturbed": {}, "running": None})
        if sid == phases.BASELINE_SID:
            self.made_arms.append(new)
        return code

    def forgotten(self) -> None:
        """Take away what an upgrade of the test left: the count of a file, or its duel, is taken by the next one that has the same file."""
        shutil.rmtree(self.models)
        shutil.rmtree(paths.campaign_root())

    def play_screen_report(self, argv: list) -> tuple:
        made, code = campaign.Campaign.open(paths.campaign_root(), argv[1]), self.hands.real(argv)
        path = os.path.join(made.dir, "screen", "SCREEN.json")
        doc = read(path)
        for arm in doc["arms"]:
            arm["contradiction"] = "its class is bitwise and its probe differs" if arm["name"] in self.contradicts else None
        fsio.write_json(path, doc)
        return code

    def unjudged(self, made, name: str = "numerics") -> int:
        """In place of `judged`: NUMERICS.json of a gate that says nothing of the arm."""
        PhasesBase.judged(self, made, name)
        path = os.path.join(made.dir, name, "NUMERICS.json")
        fsio.write_json(path, {**read(path), "arms": {}})
        return 0


class EveryRuleTest(RemedyBase):
    def test_only_his_questions_are_left(self):
        """What a phase cannot decide has a row, and what is asked is his. `paused` and `waits` come with the tasks that ask them."""
        his = {"name", "context", "disk", "drafter", "abliterated", "large", "power", "failed", "paused", "waits", "discard", "maker-code"}
        self.assertLessEqual(set(upgrade.QUESTIONS), his)
        sources = [slurp(module.__file__) for module in (upgrade, upgradearch, upgradelarge, upgradenames, settle, remedies)]
        self.assertLessEqual({word for source in sources for word in re.findall(r'\bAsk\("([\w-]+)"', source)}, set(upgrade.QUESTIONS))
        # of the words of `choose`, those that the steps before the campaign ask themselves; a quantization that nobody publishes, or that does not fit, is the question `context`
        self.assertEqual(set(choose.QUESTIONS) - set(remedies.REMEDIES), {"name", "abliterated", "quant", "context", "disk"})
        self.assertLessEqual(set(remedies.REMEDIES), set(choose.QUESTIONS))
        self.assertLessEqual({word for source in sources for word in re.findall(r'raise choose\.Unsettled\("(\w+)"', source)}, set(remedies.REMEDIES))

    def test_no_remedy_shortens_the_context(self):
        """Each of them, at the context that he asked for and at the one that the program chose, which here is the second one that is written and not the longest of the model."""
        both = {"llama-vulkan": DEAD, "llama-hip": DEAD}
        tables = {"engine": {}, "kl": {"thinking": "forced"}, "refusals": {"refusals": {"Q5_K_M": 40}}, "baseline": {"failures": (both, both)}, "contradiction": {"moves": {"xfer": {"u2": 5}}, "contradicts": {"xfer"}},
                  "numerics": {"moves": {"kvq8": {"u2": 4}}, "judged": self.unjudged}, "busy": {"busy": 9}, "steps": {"silent": True}}
        self.assertEqual(set(tables), set(remedies.REMEDIES))
        self.publish_free({"Q5_K_M": 20.5, "Q5_K_S": 20.2, "IQ3_M": 13})  # no good file fits at a million
        for asked, context in ((300000, 300000), (None, 524288)):
            for word, table in tables.items():
                with self.subTest(word, context=context):
                    for name, value in {"thinking": "none", "refusals": {}, "moves": {}, "contradicts": set(), "busy": 0, "silent": False, "judged": lambda made, name: PhasesBase.judged(self, made, name), **table}.items():
                        setattr(self, name, value)
                    if word == "engine":  # an engine that the intake did not find is there when the rule looks
                        self.missing_once()
                    doc = self.upgraded(context=asked)
                    self.assertEqual((doc["state"], doc["context"], doc["asked"]["context"]), ("done", context, asked))
                    self.assertEqual({campaign.Campaign.open(paths.campaign_root(), slug).state["invariants"]["context"] for slug in doc["campaigns"]}, {context})
                    self.assertTrue(rules(doc, word), doc["rules"])
                    self.forgotten()

    def missing_once(self) -> None:
        """The next intake says that no engine is built; the one after it says what the machine is."""
        def play(argv):
            del self.hands.plays["intake"]
            code, path = self.hands.real(argv), os.path.join(paths.campaign_root(), argv[1], "intake.json")
            doc = read(path)
            for name in ("llama-vulkan", "llama-hip"):
                doc["engines"][name].update(runnable=False, usable=False, problems=["the engine is not built"])
            fsio.write_json(path, doc)
            return code

        self.hands.plays["intake"] = play

    def test_what_is_in_the_way_is_known_by_the_words_that_are_printed(self):
        """No other measurement runs in these tests: other words would make a failure of it, and a question."""
        place = os.path.join(SCRIPTS, "build-place.sh")
        for words, path in (("is not adopted while ", bumpadopt.__file__), ("is being adopted or undone by another process", bumpadopt.__file__), ("is being run by another process", bumpfinal.__file__), ("is being run by another process", batch.__file__),
                            ("is being run by another process", series.__file__), ("is being made by another process", adopt.__file__), ("is being made by another process", campaign.__file__),
                            ("the GPU is reserved by ", httpd.__file__), ("another build script runs ", place)):
            with self.subTest(words, path=os.path.basename(path)):
                self.assertIn(words, slurp(path))
                self.assertIn("un altro lavoro", remedies.in_the_way("overgear: it %s this one\n" % words)[0])
        for words, path in (("card not free after ", series.__file__), ("card not free after ", arms.__file__), ("is in use by process ", place), (settle.BUSY, adopt.__file__)):
            with self.subTest(words, path=os.path.basename(path)):
                self.assertIn(words, slurp(path))
                self.assertIn("la scheda video", remedies.in_the_way("overgear: it %s this one\n" % words)[0])
        self.assertIsNone(remedies.in_the_way("overgear: the calibration failed\n"))


class RepositoryTest(UpgradeBase):
    """What is not committed in the repository, where `adopt` and `bump adopt` take whole files."""

    unread, play_bump, save_bump = test_upgrade.RuleTest.unread, test_upgrade.RuleTest.play_bump, test_upgrade.RuleTest.save_bump

    def committed(self) -> list:
        """The commits after the first one, the oldest first: `(subject, [files])`."""
        lines = [entry.split("\n") for entry in git(self.repo, "log", "--reverse", "--no-renames", "--name-only", "--format=%x00%s").split("\0")[1:]]
        return [(subject, sorted(filter(None, files))) for subject, *files in lines[1:]]

    def test_changes_of_somebody_else_get_a_commit_of_their_own(self):
        """A bump refuses beside them after hours of measuring, and would take them with its own work. Nothing is lost, and nothing of his goes under overgear's name."""
        self.unread()
        for path, text in (("docs/removed.md", "removed\n"), ("docs/gone.md", "gone\n"), (".gitignore", "*.sh\n")):
            self.write(path, text)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "two more")
        git(self.repo, "rm", "-q", "docs/removed.md")
        os.unlink(os.path.join(self.repo, "docs", "gone.md"))
        written = {"docs/amd-rdna3.md": "# Results\nmeasured\n", "README.md": "his own work\n", "scripts/new.sh": "echo new\n", "notes.txt": "his notes\n", "docs/draft.md": "a draft\n"}
        for path, text in written.items():
            self.write(path, text)
        git(self.repo, "add", "-f", "scripts/new.sh", "notes.txt")
        doc = self.upgraded()
        self.assertEqual(self.committed()[1:], [("docs: what overgear measured (overgear upgrade u1)", ["docs/amd-rdna3.md"]),
                                                ("chore(overgear): keep the changes found before upgrade u1", ["README.md", "docs/gone.md", "docs/removed.md", "scripts/new.sh"])])
        self.assertEqual({path: slurp(os.path.join(self.repo, path)) for path in written}, written)
        self.assertEqual(git(self.repo, "status", "--porcelain"), "A  notes.txt\n?? docs/draft.md\n")  # no bump reads them
        self.assertEqual((doc["state"], [argv[1] for argv in self.hands.ran if argv[0] == "bump"]), ("waits", ["new", "run", "adopt", "commit"]))
        self.assertEqual(rules(doc, "record"), ["Ho messo al sicuro gli appunti delle ultime misure, che non erano ancora salvati.", "Ho messo al sicuro le modifiche che c'erano in 4 file del programma."])
        self.assertIn("- Ho messo al sicuro le modifiche che c'erano in 4 file del programma (`README.md`, `docs/gone.md`, `docs/removed.md`, `scripts/new.sh`).\n", report(doc))

    def test_what_is_changed_while_an_engine_is_measured_is_kept_too(self):
        """The measurements of a bump take hours, and somebody works in the repository meanwhile. What the adoption itself changed is the bump's: one that was cut goes on with it."""
        self.unread()
        played = self.hands.plays["bump"]

        def bump_(argv):
            if argv[1] == "adopt" and not adopted:
                adopted.append(git(self.repo, "status", "--porcelain"))
                self.save_bump({**bumpfile.load("p1"), "state": "adopting"})
                self.write("scripts/build.sh", "PIN=new\n")
                return 1, "overgear: the build failed\n"
            if argv[1] == "run":
                self.write("README.md", "his own work\n")
            return played(argv)

        adopted = []
        self.write("scripts/build.sh", "PIN=old\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "a script")
        self.hands.plays["bump"] = bump_
        doc = self.upgraded()
        self.assertEqual((doc["state"], adopted), ("waits", [""]))
        self.assertEqual(self.committed()[1:], [("chore(overgear): keep the changes found before upgrade u1", ["README.md"])])
        self.assertEqual(git(self.repo, "status", "--porcelain").split(), ["M", "scripts/build.sh"])

    def test_the_changes_of_an_engine_that_another_bump_moves_are_left_to_it(self):
        """`bump adopt` leaves the pin and the patches changed until `bump commit`, and an undo until its last step: a commit of this upgrade would take them, and the other one would find nothing of its own."""
        self.unread()
        self.play_bump(["bump", "new", "--", "llama-next"])
        moved = bumpfile.load("p1")
        self.write("scripts/build.sh", "PIN=old\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "a script")
        self.write("scripts/build.sh", "PIN=new\n")
        before = self.committed()
        for state in ("adopting", "adopted", "undoing"):
            with self.subTest(state):
                self.save_bump({**moved, "state": state, "adopt": {"started": "", "date": "", "ref_from": "b13448", "steps": [], "basis": {}, "accepted": {}, "mentions": [], "reread": [], "commit": None},
                                "undo": {"started": "", "date": "", "steps": [], "why": None, "rebuilt": None, "commit": None} if state == "undoing" else None})
                self.hands.ran.clear()
                doc = self.upgraded()
                self.assertEqual((doc["state"], doc["waits_for"], doc["wait"]["what"]), ("waits", "Aspetto che sia finito il passaggio di un motore a un'altra versione (p1).", "bump"))
                self.assertEqual((self.committed(), git(self.repo, "status", "--porcelain"), "bump" in self.hands.names()), (before, " M scripts/build.sh\n", False))

    def test_the_changes_of_an_adoption_that_is_under_way_are_left_to_it(self):
        self.unread()
        self.write("README.md", "a line of the adoption\n")
        before = self.committed()
        with mock.patch.object(upgrade.Runner, "_adoption", return_value="mine: the adoption is being made by another process (pid 7): wait for it to end"), mock.patch.object(upgrade, "BUSY_S", 0.0):
            doc = self.upgraded()
        self.assertEqual((doc["state"], doc["wait"]["what"], self.committed(), git(self.repo, "status", "--porcelain")), ("waits", "busy", before, " M README.md\n"))

    def test_a_merge_that_is_open_is_a_question(self):
        """git takes no commit of some files alone in the middle of one: whoever began it has to end it, and nothing of it is touched meanwhile."""
        self.unread()
        main = git(self.repo, "branch", "--show-current").strip()
        for path, step in (("README.md", "bump"), ("docs/amd-rdna3.md", "limits")):
            with self.subTest(path):
                git(self.repo, "checkout", "-q", "-b", step)
                self.write("AGENTS.md", "of the branch %s\n" % step)
                git(self.repo, "add", "-A")
                git(self.repo, "commit", "-q", "-m", step)
                git(self.repo, "checkout", "-q", main)
                git(self.repo, "merge", "-q", "--no-ff", "--no-commit", step)
                self.write(path, "changed for %s\n" % step)
                before = git(self.repo, "status", "--porcelain"), self.committed()
                self.hands.ran.clear()
                doc = self.upgraded()
                self.assertEqual(self.ask(doc, "failed", "Riprova")["names"], {"step": step, "why": "record"})
                self.assertEqual((git(self.repo, "status", "--porcelain"), self.committed()), before)
                self.assertNotIn("bump", self.hands.names())
                self.assertIn("merge", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))
                git(self.repo, "commit", "-q", "-m", "merged")
                self.assertEqual(self.go(self.answer(doc, 1))["state"], "waits")
                self.assertEqual(git(self.repo, "status", "--porcelain"), "")

    def test_what_is_staged_and_is_not_in_the_file_is_a_question_too(self):
        """A commit of the file would lose it: a text that was put back since, and that git is to follow the file no more although it stays here."""
        self.unread()

        def put_back():
            self.write("README.md", "staged\n")
            git(self.repo, "add", "README.md")
            self.write("README.md", "firemine\n")  # as it is committed

        for stage in (put_back, lambda: git(self.repo, "rm", "-q", "--cached", "README.md")):
            with self.subTest(stage):
                git(self.repo, "reset", "-q")
                stage()
                staged = git(self.repo, "diff", "--cached")
                doc = self.upgraded()
                self.assertEqual(self.ask(doc, "failed", "Riprova")["names"], {"step": "bump", "why": "record"})
                self.assertEqual((git(self.repo, "diff", "--cached"), slurp(os.path.join(self.repo, "README.md")), self.committed()), (staged, "firemine\n", []))
                self.assertNotIn("bump", self.hands.names())

    def test_a_git_that_somebody_else_runs_is_no_merge(self):
        """Its lock is there for a moment: the step is made again, and nobody is asked."""
        self.write("docs/amd-rdna3.md", "# Results\nmeasured\n")
        lock, real = os.path.join(self.repo, ".git", "index.lock"), upgrade.time.sleep
        fsio.write_text(lock, "")

        def sleep(seconds):
            if os.path.exists(lock):
                os.unlink(lock)
            real(0)

        with mock.patch.object(upgrade.time, "sleep", sleep):
            doc = self.upgraded(until="limits")
            self.assertEqual((doc["state"], doc["questions"]), ("running", 0))  # whoever typed the command does not wait for it
            doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["state"], self.committed()), ("waits", [("docs: what overgear measured (overgear upgrade u1)", ["docs/amd-rdna3.md"])]),
                         slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))  # it asked once, in a suite of 2026-12-30 under load, and nothing said what


class BuildTest(UpgradeBase):
    """An engine that suits the model and is not there."""

    def runner(self) -> upgrade.Runner:
        """A runner with its record, for one rule alone."""
        made = self.made()
        runner = upgrade.Runner(made.dir, self.launcher_config, self.hands, note=self.said.append)
        runner.doc, runner.step = made.read(), "bump"
        return runner

    def gone(self, *engines, says: str = "%s is not built: scripts/build-it.sh") -> dict:
        """The rows of these engines, which suit the model; the builds of llama.cpp are taken off the disk."""
        for family in trees.LLAMA_FAMILIES:
            shutil.rmtree(os.path.join(self.work, "build-" + family), ignore_errors=True)
        return {engine: {"supported": True, "runnable": False, "gates": [], "warnings": [{"code": remedies.NOT_BUILT, "message": says % engine, "params": {"engine": engine}}]} for engine in engines}

    def play_script(self, family: str, *built: str, code: int = 0, says: str = "") -> str:
        """The build script of the family, which leaves its builds of these flavours; its path."""
        script = trees.FAMILIES[family].build_script
        self.hands.plays[script] = lambda argv: ([self.build(family, flavour) for flavour in built], (code, says))[1]
        return script

    def test_a_missing_build_runs_the_script_of_its_family_once(self):
        """As a bump runs it: the path alone. An engine that is not there after it is left out, and the script is not run again."""
        for family, engines in (("llama", ["llama-vulkan", "llama-hip"]), ("llama-next", ["llama-next-hip"]), ("strata", ["strata", "strata-inkling"]), ("strata-q4", ["strata-q4"]), ("strata-nemochonk", ["strata-nemochonk"])):
            with self.subTest(family):
                self.hands.ran.clear()
                script, runner, rows = self.play_script(family, code=1, says="error: cmake failed\n"), self.runner(), self.gone(*engines)
                remedies.build_the_missing(runner, rows)
                remedies.build_the_missing(runner, rows)
                self.assertEqual(self.hands.ran, [[script]])
                self.assertEqual([(rule["what"], rule["gap"], rule["names"]) for rule in runner.doc["rules"]], [("engine", 8, engines)])
                self.assertIn("per ora non lo uso", runner.doc["rules"][0]["says"])
                self.readable(runner.doc)
                self.assertIn("cmake failed", slurp(os.path.join(runner.dossier.dir, "DIARIO.md")))
        # one that suits another model, and one that is there and does not run this one, are nobody's work
        self.hands.ran.clear()
        rows = self.gone("strata-q4", "strata-nemochonk")
        rows["strata-q4"]["supported"], rows["strata-nemochonk"]["warnings"] = False, []
        remedies.build_the_missing(self.runner(), rows)
        self.assertEqual(self.hands.ran, [])

    def test_the_words_of_a_refusal_never_name_a_script(self):
        script, runner = self.play_script("llama"), self.runner()
        remedies.build_the_missing(runner, self.gone("llama-hip", says="%s is not built: scripts/x.sh; rm -rf /"))
        self.assertEqual(self.hands.ran, [[script]])
        self.assertEqual(script, os.path.join(SCRIPTS, "build-llama.sh"))

    def test_without_the_safe_change_of_place_no_script_runs(self):
        """One that builds in the place of the engine in use takes away one that works when it fails."""
        old, runner = os.path.join(self.work, "build-old.sh"), self.runner()
        fsio.write_text(old, "#!/bin/bash\n# as source scripts/build-place.sh does\nrm -rf build-llama\n")
        with mock.patch.dict(trees.FAMILIES, {"llama": dataclasses.replace(trees.FAMILIES["llama"], build_script=old)}):
            remedies.build_the_missing(runner, self.gone("llama-hip"))
        self.assertEqual((self.hands.ran, [(rule["what"], rule["names"]) for rule in runner.doc["rules"]]), ([], [("engine", ["llama-hip"])]))
        self.assertIn("was not run", slurp(os.path.join(runner.dossier.dir, "DIARIO.md")))
        self.assertEqual([name for name, family in trees.FAMILIES.items() if not remedies._keeps_what_works(family.build_script)], [])

    def test_the_card_is_locked_while_a_script_builds(self):
        """What somebody measures by hand is no job, and holds that lock: no engine is replaced under it, and nothing is measured beside a build."""
        script, runner, held = self.play_script("llama", "hip"), self.runner(), []
        built = self.hands.plays[script]

        def play(argv):
            with open(paths.gpu_lock_path(), "a", encoding="utf-8") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    held.append(argv)
            return built(argv)

        self.hands.plays[script] = play
        remedies.build_the_missing(runner, self.gone("llama-hip"))
        self.assertEqual((held, [rule["gap"] for rule in runner.doc["rules"]]), ([[script]], [None]))

    def test_a_build_that_is_in_the_way_of_another_one_is_waited_for(self):
        """It has not been tried: the rule is still there for the time when nothing is in its way."""
        runner, script = self.runner(), self.play_script("strata-q4", code=1, says="error: another build script runs (/x/build-place.lock)\n")
        with self.assertRaises(upgrade.UpgradeError) as caught:
            remedies.build_the_missing(runner, self.gone("strata-q4"))
        self.assertIsNotNone(remedies.in_the_way(str(caught.exception)))
        self.assertEqual((self.hands.ran, runner.doc["rules"], settle.used(runner.doc, "engine")), ([[script]], [], []))

    def test_an_engine_that_was_missing_is_built_and_used(self):
        """Before the files are chosen, which only what an engine holds can say."""
        shutil.rmtree(os.path.join(self.work, "build-llama"))
        script = self.play_script("llama", "vulkan", "hip")
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.files_of(doc), self.hands.names()), ("waits", ["Q4_K_M", "Q4_K_S"], ["find", "find", "fetch", script, "fetch", "fetch", "duel", "new"]))
        self.assertEqual(rules(doc, "engine"), ["Mancava un motore che può far funzionare questo modello: l'ho rimesso a posto."])
        self.assertIn("l'ho rimesso a posto (`llama-vulkan`, `llama-hip`).", report(doc))

    def test_with_no_engine_left_it_waits_and_builds_it_again_the_next_time(self):
        """Its runtime is made by hand, and a script that failed for the network ends well another day."""
        script, made = self.play_script("strata", code=1, says="error: no network\n"), self.with_reference(fixtures.inkling_gguf(self.work))
        for times in (1, 2):
            with self.subTest(times):
                doc = self.go(made)
                self.assertEqual((doc["state"], doc["waits_for"], self.hands.ran), ("waits", "Aspetto che sia di nuovo installato il motore che sa farlo funzionare.", [[script]] * times))


class NoComparisonTest(RemedyBase):
    """A file that nothing compares with its original."""

    def test_a_model_whose_original_has_no_gguf_is_installed_without_a_duel(self):
        """Its header is read on the site, its refusals are counted, and why nothing says how far it is from the original stands in the decision that `adopt` copies in its record."""
        del self.site.repos[ORIGINAL]
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["questions"], doc["duel"], doc["context"]), ("done", 0, None, MILLION))
        self.assertEqual(self.hands.names()[:4], ["find", "find", "fetch", "new"])
        self.assertEqual(self.site.downloads, [(FREE, FIRST)])
        self.assertEqual(self.ran()[:4], ["intake", "decide intake", "refusals", "skip quality"])
        self.assertEqual(self.decided("quality", "skip"), "nessun confronto con l'originale: non c'è un file dell'originale che questo PC possa usare; 4 rifiuti su 100 (upgrade u1)")
        self.assertEqual(self.said_of(doc, "quality"), "Rifiuta 4 richieste su 100; quanto è lontano dall'originale non è misurato")
        self.assertIn("- Quanto questo file è lontano dall'originale non è misurato: non c'è un file dell'originale che questo PC possa usare. Rifiuta 4 richieste su 100.\n", report(doc))
        self.assertEqual((doc["reference"]["path"], doc["reference"]["original"]), (doc["files"][0]["path"], False))

    def test_each_reason_that_there_is_nothing_to_compare_with_is_said(self):
        def too_large():
            self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 300}, downloads=500)

        def another():
            self.publish_free({"Q4_K_M": (17, {"tokens": 9})})

        def thinks():
            self.thinking = "forced"

        def unread():
            patch = mock.patch.object(duel, "architectures_of", return_value=["another"])
            patch.start()
            self.addCleanup(patch.stop)

        for change, why, duels in ((too_large, "non c'è un file dell'originale che questo PC possa usare", 0), (another, "il file non è una copia dell'originale", 0),
                                   (thinks, "il confronto non ha potuto giudicare le sue risposte", 1), (unread, "nessun programma di questo PC sa leggere l'originale", 0)):
            with self.subTest(why):
                self.hands.ran.clear()
                self.thinking = "none"
                self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500)
                self.publish_free({"Q4_K_M": 17, "Q4_K_S": 16})
                change()
                doc = self.upgraded()
                self.assertEqual((doc["state"], doc["questions"] - bool(doc["ask"]), self.hands.names().count("duel")), ("done", 0, duels))
                self.assertIn(": %s; 4 rifiuti su 100 (" % why, self.decided("quality", "skip"))
                self.assertNotIn("nessun problema", report(doc))
                self.forgotten()

    def test_a_campaign_that_was_taken_up_needs_no_duel_either(self):
        made = self.taken()
        shutil.rmtree(duel.duel_root())
        doc = self.go(made)
        self.assertEqual((doc["state"], self.decided("quality", "skip")), ("done", "nessun confronto con l'originale: nessun confronto finito ha questo file; 4 rifiuti su 100 (upgrade u1)"))

    def test_over_the_limit_with_no_duel_the_next_file_is_taken(self):
        """One was downloaded, because nothing compares it with another: the next one is once this one is known to refuse. It is of 4 bits or more, as the first."""
        del self.site.repos[ORIGINAL]
        self.refusals = {"Q4_K_M": 40}
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.files_of(doc), doc["context"], len(doc["campaigns"])), ("done", ["Q4_K_S", "Q4_K_M"], MILLION, 2))
        self.assertEqual(self.site.downloads, [(FREE, FIRST), (FREE, SECOND)])
        names = self.hands.names()
        self.assertLess(names.index("refusals"), len(names) - 1 - names[::-1].index("fetch"))
        self.assertEqual(rules(doc, "refusals"), ["Q4_K_M rifiuta 40 richieste su 100: provo Q4_K_S."])
        self.assertTrue(os.path.isfile(self.local(FREE, FIRST)))  # what is left over is his to delete

    def test_when_none_of_them_is_under_the_limit_he_is_asked_for_one(self):
        """He can take the one that refuses less."""
        del self.site.repos[ORIGINAL]
        self.refusals = {"Q4_K_M": 40, "Q4_K_S": 30}
        doc = self.upgraded()
        self.assertEqual((doc["ask"]["what"], doc["ask"]["answers"][0]), ("abliterated", "Installa %s così com'è (30 rifiuti su 100)" % SECOND))
        self.assertEqual(self.site.downloads, [(FREE, FIRST), (FREE, SECOND)])
        self.assertEqual(self.go(self.answer(doc, 1))["state"], "done")

    def test_as_many_files_are_tried_as_a_duel_compares(self):
        """Three, and two of one repository: what somebody else made of the model can refuse less."""
        del self.site.repos[ORIGINAL]
        other = "other/Test-Model-7B-abliterated-GGUF"
        self.publish_free({"Q5_K_S": 17, "Q4_K_M": 16.5, "Q4_K_S": 16})
        self.publish_free({"Q4_K_M": 15, "Q4_K_S": 14}, repo=other, downloads=20)
        self.refusals = {"Q5_K_S": 40, "Q4_K_M": 30, "Q4_K_S": 20}
        doc = self.upgraded()
        self.assertEqual([(repo, path.rsplit("-", 1)[1]) for repo, path in self.site.downloads], [(FREE, "Q5_K_S.gguf"), (FREE, "Q4_K_M.gguf"), (other, "Q4_K_M.gguf")])
        self.assertEqual((doc["ask"]["what"], rules(doc, "refusals")), ("abliterated", ["Q5_K_S rifiuta 40 richieste su 100: provo Q4_K_M.", "Q4_K_M rifiuta 30 richieste su 100: provo Q4_K_M di other."]))
        self.assertEqual({entry["path"] for entry in doc["files"]} - set(doc["uses"]), set())  # he can take each of them: no list of files to delete has one

    def test_a_file_of_fewer_bits_is_tried_only_where_none_of_four_fits(self):
        """It is not as good as the one that refused, and he is asked before it is taken."""
        del self.site.repos[ORIGINAL]
        self.refusals = {"Q4_K_M": 40, "IQ3_M": 40}
        for size, state, found in ((17, "asks", ["Q4_K_M"]), (30, "done", ["IQ1_S", "IQ3_M"])):
            with self.subTest(size):
                self.publish_free({"Q4_K_M": size, "IQ3_M": 13, "IQ1_S": 8})
                doc = self.upgraded()
                self.assertEqual((doc["state"], self.files_of(doc)), (state, found))
                self.forgotten()


class MeasureTest(RemedyBase):
    """The phases that measure."""

    def test_arms_that_failed_are_made_once_more_and_then_another_engine_is_taken(self):
        """In the same series, which `adopt` and the phases read, and those alone."""
        for failures, engine in ((({"llama-vulkan": DEAD},), "llama-vulkan"), (({"llama-vulkan": DEAD},) * 2, "llama-hip")):
            with self.subTest(engine):
                self.failures, self.made_arms = failures, []
                doc = self.go(self.taken())
                self.assertEqual((doc["state"], self.arm("base")["engine"], self.made_arms), ("done", engine, [["llama-vulkan", "llama-hip"], ["llama-vulkan"]]))
                self.assertEqual(self.ran("baseline", "run", "decide")[4:7], ["baseline", "run -- series resume baseline", "decide baseline"])
                said = rules(doc, "baseline")
                self.assertEqual(len(said), len(failures))
                self.assertIn("l'ho fatta un'altra volta (`llama-vulkan`)", report(doc))
                self.assertEqual("llama-vulkan: ne faccio a meno" in report(doc), engine == "llama-hip")
                aside = os.path.join(self.mine.dir, "series", "baseline", "failed-1")
                self.assertEqual((read(aside, "arms", "llama-vulkan", "arm.json"), sorted(read(aside, "RESULT.json")["arms"])), ({"failed": DEAD}, ["llama-hip", "llama-vulkan"]))

    def test_a_file_that_no_engine_measures_gives_way_to_the_next(self):
        both = {"llama-vulkan": DEAD, "llama-hip": DEAD}
        self.failures = (both, both)
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.files_of(doc), doc["context"], len(doc["campaigns"])), ("done", ["Q4_K_S", "Q4_K_M"], MILLION, 2))
        self.assertIn("Con Q4_K_M nessun motore è arrivato in fondo alla misura di partenza: provo Q4_K_S.", rules(doc, "baseline"))
        # with no other file it is a question, and his `Riprova` makes the arms once more
        self.failures = (both, both)
        doc = self.go(self.taken())
        self.assertEqual(self.ask(doc, "failed", "Riprova")["names"], {"step": "baseline", "why": "baseline"})
        self.assertEqual((self.go(self.answer(doc, 1))["state"], self.arm("base")["engine"]), ("done", "llama-vulkan"))

    def test_every_file_is_measured_before_he_is_asked(self):
        """Each of them twice, and none of them again when the last one fails too."""
        both = {"llama-vulkan": DEAD, "llama-hip": DEAD}
        self.failures = (both,) * 4
        doc = self.upgraded()
        self.assertEqual(self.ask(doc, "failed", "Riprova")["names"], {"step": "baseline", "why": "baseline"})
        self.assertEqual((len(self.made_arms), len(doc["campaigns"]), self.files_of(doc)), (4, 2, ["Q4_K_S", "Q4_K_M"]))
        self.assertEqual((self.go(self.answer(doc, 1))["state"], len(self.made_arms)), ("done", 5))

    def test_the_arms_of_a_measure_that_was_cut_are_made_once_more_too(self):
        """It had gone on with the command that makes those that failed again: the same one, twice, is no loop then."""
        made, cut, wait = self.taken(), [], self.hands.wait

        def cut_once(dossier, job_id):
            path = os.path.join(dossier.dir, "jobs", job_id + ".json")
            if read(path)["argv"][:2] != ["series", "run"] or cut:
                return wait(dossier, job_id)
            cut.append(job_id)
            fsio.write_json(os.path.join(dossier.dir, "series", "baseline", "progress.json"), {"finished": [], "timing": {}, "disturbed": {}, "running": None})
            fsio.write_json(path, {**read(path), "pid": 1, "pid_start": 1})
            raise test_upgrade.Killed

        with mock.patch.object(self.hands, "wait", cut_once):
            with self.assertRaises(test_upgrade.Killed):
                self.go(made)
            self.failures = ({"llama-vulkan": DEAD},)
            doc = self.go(made)
        self.assertEqual((doc["state"], doc["questions"], self.ran("run")), ("done", 0, ["run -- series resume baseline"] * 2))

    def test_an_engine_that_does_not_say_its_steps_is_said(self):
        self.silent = True
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], len(self.ran("steps"))), ("done", 0, 1))
        self.assertIn("- Un motore non ha detto se può leggere le domande a pezzi più grandi: con quello si leggono a pezzi normali (`llama-vulkan`).\n", report(doc))

    def test_a_contradicted_knob_is_left_out_and_said(self):
        self.moves, self.contradicts = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}, {"xfer"}
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], self.ran("confirm", "numerics", "adopt")),
                         ("done", 0, ["confirm numbers --old base --new numbers " + CONFIRM, "numerics --base base --arm numbers", "adopt --arm numbers"]))
        knob = next(arm["knob"] for arm in read(self.mine.dir, "screen", "SCREEN.json")["arms"] if arm["name"] == "xfer")
        self.assertIn("kvq8 (+4,0 %)", self.decided("screen"))
        self.assertIn("(fuori: %s, di cui la prova dice il contrario del catalogo)" % knob, self.decided("screen"))
        self.assertEqual(rules(doc, "contradiction"), ["Una prova dice il contrario di quello che si sapeva di un'impostazione: resta com'era."])
        self.assertIn("resta com'era (`%s`)." % knob, report(doc))

    def test_numerics_that_fail_adopt_the_arm_before(self):
        """A gate that has no verdict for the arm: the arm is left out, and the one that it was made over needs no gate."""
        self.moves, self.judged = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}, self.unjudged
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"], self.ran("numerics", "skip", "adopt")), ("done", 0, ["numerics --base same --arm numbers", "numerics --base same --arm numbers --name numerics-u1", "skip numerics", "adopt --arm same"]))
        self.assertIn("Le risposte di numbers non sono state giudicate. Resta fuori", self.decided("numerics", "skip"))
        self.assertIn("installo l'avvio di prima (`numbers`).", report(doc))
        self.assertEqual(self.said_of(doc, "numerics"), "Parte con le impostazioni di prima: quelle più veloci non hanno superato il controllo")

    def test_a_busy_card_is_waited_for(self):
        """His chat takes the card back at each try: the step looks again three times, ten minutes apart, and then the upgrade waits as it does for a release. The next run finds the card free."""
        self.busy = 100
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["waits_for"], self.slept), ("waits", "Aspetto che la scheda video si liberi.", [600.0] * 3))
        self.assertEqual(len(self.ran("adopt")), upgrade.ADOPT_TRIES * (1 + upgrade.BUSY_TRIES))
        self.busy = 4  # one more than a try takes
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["state"], len(self.slept)), ("done", upgrade.BUSY_TRIES + 1))
        self.assertIn("- Ho aspettato che la scheda video si liberasse.\n", report(doc))

    def test_what_was_written_while_it_measured_is_kept_before_the_adoption(self):
        """A bump, or another adoption, hours after the first look: `adopt` would refuse beside it, with everything measured."""
        made, profiled, adopted, clean = self.taken(), self.hands.plays["profile-report"], self.hands.plays["adopt"], []
        self.hands.plays.update({"profile-report": lambda argv: (self.write("docs/amd-rdna3.md", "# Results\nmore\n"), profiled(argv))[1],
                                 "adopt": lambda argv: (clean.append(git(self.repo, "status", "--porcelain")), adopted(argv))[1]})
        doc = self.go(made)
        self.assertEqual((doc["state"], clean), ("done", [""]))
        self.assertEqual(git(self.repo, "log", "-1", "--name-only", "--format=%s").split("\n"), ["docs: what overgear measured (overgear upgrade u1)", "", "docs/amd-rdna3.md", ""])

    def test_another_measurement_is_waited_for_as_long_as_it_takes(self):
        """Three looks of each run, and then the state that a run takes up again: no question, and no failure."""
        self.hands.plays["duel"] = lambda argv: (1, "overgear: the GPU is reserved by overgear: series s1 of another\n")
        made = self.made()
        for times in (1, 2):
            doc = self.go(made)
            self.assertEqual((doc["state"], doc["waits_for"], len(self.slept)), ("waits", "Aspetto che il PC finisca un altro lavoro.", times * upgrade.BUSY_TRIES))
        self.hands.plays["duel"] = self.play_duel
        self.assertEqual(self.go(made)["state"], "done")


class EngineOfTheIntakeTest(RemedyBase):
    """A campaign whose intake found no engine that starts."""

    play_script = BuildTest.play_script

    def test_an_engine_that_is_not_there_is_built(self):
        """Of a campaign that a driver began, whose upgrade has no step before its phases."""
        made = self.taken()
        for family in trees.LLAMA_FAMILIES:
            shutil.rmtree(os.path.join(self.work, "build-" + family))
        script = self.play_script("llama", "vulkan", "hip")
        self.play_script("llama-next", code=1)
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["questions"], self.hands.names().count(script)), ("done", 0, 1))
        self.assertEqual((len(self.ran("reopen")), self.arm("base")["engine"]), (1, "llama-vulkan"))

    def test_an_engine_that_would_start_now_is_read_again(self):
        """The intake keeps the rows of the day when it was made: what was missing then is there, or is built now."""
        EveryRuleTest.missing_once(self)
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["questions"]), ("done", 0))
        self.assertEqual([line.split()[0] for line in self.ran()[:5]], ["intake", "decide", "refusals", "quality", "decide"])
        again = self.ran("reopen")
        self.assertEqual(len(again), 1)
        self.assertTrue(again[0].startswith("reopen intake I motori adatti a questo modello non si possono avviare: "), again)
        self.assertEqual(len(self.ran("intake")), 2)
        self.assertIn("Adesso si può, e l'ho riletto (`llama-vulkan`, `llama-hip`).", report(doc))


class EngineNumericsTest(RemedyBase):
    """strata-nemochonk, whose own check judges the whole arm that is adopted."""

    nano = test_settle.NemochonkTest.nano

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(screen, "base_row", return_value={"spec": 3}), mock.patch.object(phases, "check_arms", return_value={}), mock.patch.object(ncnumerics, "engine_identity", lambda config: "this"),
                      mock.patch.object(ncnumerics, "planned_launch", lambda *args: {"args": []}), mock.patch.object(ncnumerics, "start_argv", lambda launch: ["nemochonk"]),
                      mock.patch.object(ncnumerics, "_checks_text", lambda record: "failed: mean KL20 0.03000 (at most 0.01539)")):
            patch.start()
            self.addCleanup(patch.stop)

    def checks(self, *passes: str) -> None:
        """The check passes these arms alone."""
        def play(argv):
            name = os.path.basename(argv[argv.index("--arm") + 1]).removesuffix(".json")
            self.record.update(passed=name in passes, why=[] if name in passes else ["the read path is outside: mean KL20 0.03000"])
            return self.play_ncnumerics(argv)

        self.hands.plays["ncnumerics"] = play

    def test_numerics_that_fail_adopt_the_arm_before(self):
        """The one that it was made over, once it has a record of its own."""
        self.checks("base")
        doc = self.go(self.nano())
        first, second = self.ran("ncnumerics")
        self.assertEqual((doc["state"], doc["questions"], first, self.ran()[-2:]), ("done", 0, "ncnumerics --arm bundle", ["decide numerics", "adopt --arm base"]))
        self.assertTrue(second.startswith("ncnumerics --arm base --again "), second)
        self.assertIn("(fuori: bundle, che la verifica delle risposte non ha approvato)", self.decided("numerics"))
        self.assertIn("installo l'avvio di prima (`bundle`).", report(doc))

    def test_a_start_that_passes_no_check_is_a_question(self):
        """There is none before it, and `adopt` takes no arm of this engine without its record."""
        self.checks()
        doc = self.go(self.nano())
        self.assertEqual(self.ask(doc, "failed", "Riprova")["names"], {"step": "numerics", "why": "numerics"})
        self.checks("bundle")
        doc = self.go(self.answer(doc, 1))
        self.assertEqual((doc["state"], self.ran()[-1]), ("done", "adopt --arm bundle"))


class ArmsAgainTest(SeriesBase):
    """The real series, with the fake engine of the launcher."""

    def test_only_the_arms_that_were_put_aside_run_again(self):
        self.create(phases.BASELINE_SID, "sweep", [self.arm("x", *FAST), self.arm("y", "--fake-die-after-s", "0.5", "--fake-chunks", "100", "--fake-chunk-delay-s", "0.05")], [])
        first = self.run_series(phases.BASELINE_SID)
        self.assertEqual([bool(first["arms"][name]["failed"]) for name in "xy"], [False, True])
        for number in (1, 2):
            with self.subTest(number):
                remedies._put_aside(self.c, ["y"])
                log, spy = self.spy_arms()
                with spy:
                    again = self.resume_series(phases.BASELINE_SID)
                self.assertEqual((log, again["arms"]["x"]), (["y"], first["arms"]["x"]))
                aside = os.path.join(self.series_dir(phases.BASELINE_SID), "failed-%d" % number)
                self.assertEqual((sorted(os.listdir(aside)), os.listdir(os.path.join(aside, "arms"))), (["RESULT.json", "RESULT.md", "arms", "progress.json"], ["y"]))
                self.assertEqual(self.progress(phases.BASELINE_SID)["finished"], ["x", "y"])
        self.assertIn("its arms y are put aside", self.diario())


if __name__ == "__main__":
    unittest.main()
