"""archexam: the exams of what writes engines. The tools are those of test_archs.py, which play the judge, the search and the brain and say that they were asked; the exams are the real ones of `overgear/archexams`.
With the real programs they are in test_judge.py, class `Exams`. No network, no card, no engine."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from overgear import archbrain, archexam, archtable, archs, cli, drivers, hf

from .test_archs import LOST, WRONG, Played
from .test_upgrade import slurp

WAITS = {"way": "wait", "says": "", "why": "the memory is of a new kind", "part": None}
PLACE = {"error": 0.31, "layer": 1, "point": "ffn_out"}


class Sat(Played):
    """The tools of an exam: `look` answers for each model as its exam wants it, unless the test says otherwise; `limits` has what the search and the brain were allowed."""

    def __init__(self):
        super().__init__()
        self.releases = {"5.26.0": {name: "Class" for name in ("flint", "kolibri1", "minicpm5_moe", "cohere_compass_text", "gpt_neox", "apertus", "ergo", "beam")}}
        self.limits, self.sources, self.asked_for = {}, [], []

    def look(self, source, directory):
        self.sources.append(source)
        wanted = next(archexam.exam(name) for name in archexam.names() if archexam.source(name)["model_type"] == source["model_type"])
        self.says.setdefault("look", {"way": wanted["kind"], "says": "", "why": "as the exam wants", "part": wanted["block"] and {"block": wanted["block"], "tensors": {}, "keys": []}})
        try:
            return super().look(source, directory)
        finally:
            del self.says["look"]

    def search(self, env, engine, maker, directory, start=None, library=None, most=700, seconds=600.0):
        self.limits["search"] = (most, seconds)
        return super().search(env, engine, maker, directory, start, library, most, seconds)

    def Brain(self, config, directory, note=print):  # noqa: N802 - the name of the class that it plays
        self.asked_for.append(directory)
        return super().Brain(config, directory, note)

    def block(self, brain, env, engine, maker, look, table, directory, most=12, seconds=1800.0, tools=None):
        self.limits["block"] = (most, seconds)
        os.makedirs(os.path.join(directory, "library", "engine-1"))
        return super().block(brain, env, engine, maker, look, table, directory, most, seconds, tools)


class ArchExamTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="og-archexam-")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.tools, self.brain = Sat(), "nano"
        self.runs = mock.Mock(side_effect=AssertionError("an exam starts no program of its own"))
        for patch in (mock.patch.dict(os.environ, {"HOME": self.root, "XDG_CACHE_HOME": os.path.join(self.root, "cache")}), mock.patch.object(drivers, "brain", lambda config, kind=None: self.brain),
                      mock.patch.object(archs.firemine_config, "load", lambda: {}), mock.patch.object(archs, "TOOLS", self.tools), mock.patch.object(subprocess, "Popen", self.runs),
                      mock.patch.object(hf, "_json", side_effect=AssertionError("an exam asks no site"))):
            patch.start()
            self.addCleanup(patch.stop)

    def sit(self, *names, **more) -> dict:
        """The records of these exams, by name."""
        self.tools.calls.clear()
        return {each["name"]: each for each in archexam.run([*names], {}, note=lambda line: None, **more)}

    def command(self, *words) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["arch", "exam", *words])
        return code, out.getvalue(), err.getvalue()

    # ---- the exams

    def test_every_exam_has_its_fixture(self):
        kinds = {name: archexam.exam(name)["kind"] for name in archexam.names()}
        self.assertEqual(kinds, {"diffllama": "wait", "dory": "wait", "kolibri-1.1": "wait", "matilda-quokka-1": "wait", "olmo-hybrid": "wait", "zaya1": "wait",
                                 "flint": "table", "kolibri-1": "table", "minicpm5-moe": "table", "north-micro-vision": "table", "pythia": "table", "apertus": "part", "beam": "part", "ergo": "part"})
        self.assertEqual([*map([*kinds.values()].count, archexam.KINDS)], [6, 5, 3])
        self.assertEqual(sorted(kinds), sorted(os.listdir(archexam.EXAMS)))
        points = slurp(os.path.join(os.path.dirname(archexam.EXAMS), "..", "scripts", "llama-fm-patches", "interface.md"))
        for name, kind in kinds.items():
            with self.subTest(name):
                self.assertEqual(sorted(os.listdir(os.path.join(archexam.EXAMS, name))), ["config.json", "exam.json", "shapes.json"])  # and no table: it is the answer
                exam, source = archexam.exam(name), archexam.source(name)
                self.assertEqual([*exam], ["kind", "block", "most_tries", "most_seconds"])
                self.assertEqual((exam["block"] is not None, exam["most_tries"] is not None, exam["most_seconds"] is not None), (kind == "part", kind != "wait", kind != "wait"))
                if kind == "part":
                    self.assertIn("block_%s" % exam["block"], points)
                self.assertRegex(source["repo"], hf.REPOSITORY)
                self.assertRegex(source["sha"], r"\A[0-9a-f]{40}\Z")
                layers = {int(found[1]) for found in (re.search(r"(?:^|\.)layers\.(\d+)\.", tensor) for tensor in source["tensors"]) if found}
                self.assertEqual(layers, {*range(max(layers) + 1)})
                self.assertGreater(source["parameters"], 1e9)

    def test_the_look_says_of_each_what_the_exam_asks(self):
        """With the look of today and nothing in its place: it reads names, shapes and keys, and starts no program."""
        for name in archexam.names():
            with self.subTest(name), tempfile.TemporaryDirectory() as work:
                shutil.copy(os.path.join(archexam.EXAMS, name, "config.json"), work)
                look, asked = archtable.look(archexam.source(name), work), archexam.exam(name)
                self.assertEqual((look["way"], look["part"] and look["part"]["block"]), (asked["kind"], asked["block"]), look["why"])

    def test_a_line_of_shapes_is_every_tensor_of_its_ranges(self):
        found = archexam.source("beam")["tensors"]
        self.assertEqual(len(found), 38366)  # what the headers of its files hold
        self.assertEqual(found["model.layers.51.mlp.experts.255.up_proj.weight"], ["BF16", [2560, 5120]])
        self.assertNotIn("model.layers.2.mlp.experts.0.up_proj.weight", found)
        self.assertEqual(found["model.layers.2.mlp.up_proj.weight"], ["BF16", [20480, 5120]])

    # ---- a table

    def test_a_table_exam_asks_no_brain(self):
        self.brain = None
        with mock.patch.object(drivers, "brain", side_effect=drivers.DriverError("no brain")):
            done = self.sit("flint")["flint"]
        self.assertEqual(self.tools.calls, ["look", "prepare class 5.26.0", "search", "verdict"])
        self.assertEqual({key: done[key] for key in ("name", "kind", "passed", "tries", "stopped", "why", "brain", "before")}, {"name": "flint", "kind": "table", "passed": True, "tries": 9, "stopped": None, "why": "", "brain": None, "before": None})
        self.assertEqual(self.tools.limits["search"], (60, 600))
        self.tools.says["search"] = LOST
        done = self.sit("flint")["flint"]
        self.assertEqual((done["passed"], done["tries"], done["stopped"], done["why"]), (False, 9, "search", "the numbers part by 3.1e-01 at layer 2, point Qcur_rope"))
        self.assertEqual(self.tools.calls, ["look", "prepare class 5.26.0", "search"])

    def test_the_judge_has_the_last_word_on_a_table(self):
        self.tools.says["verdict"] = WRONG
        done = self.sit("minicpm5-moe")["minicpm5-moe"]
        self.assertEqual((done["passed"], done["stopped"], done["why"], done["tries"]), (False, "verdict", WRONG["message"], 9))

    def test_a_table_that_does_not_fit_the_real_model_is_no_pass(self):
        self.tools.says["misfits"] = lambda table, config, tensors: ["%d tensors, %d layers" % (len(tensors), config["num_hidden_layers"])]
        done = self.sit("flint")["flint"]
        self.assertEqual((done["passed"], done["stopped"], done["why"], done["tries"]), (False, "misfits", "36734 tensors, 49 layers", 9))

    def test_a_step_that_cannot_be_made_is_an_exam_that_stops_there(self):
        for step, call in (("look", "look"), ("maker", "prepare class 5.26.0"), ("search", "search"), ("verdict", "verdict")):
            with self.subTest(step):
                self.tools.breaks = {call: ValueError("no option has these words")}
                done = self.sit("flint")["flint"]
                self.assertEqual((done["passed"], done["stopped"], done["why"], self.tools.calls[-1]), (False, step, "no option has these words", call))

    # ---- a wait

    def test_a_wait_exam_passes_at_the_look(self):
        done = self.sit("zaya1", "matilda-quokka-1")
        self.assertEqual(([each["passed"] for each in done.values()], self.tools.calls, [*done]), ([True, True], ["look", "look"], ["matilda-quokka-1", "zaya1"]))

    def test_a_wait_exam_that_starts_a_program_fails(self):
        """After a look that finds a road the maker's program would run: the exam says so, and does not run it."""
        for way, part in (("table", None), ("part", {"block": "norm", "tensors": {}, "keys": []})):
            with self.subTest(way):
                self.tools.says["look"] = {"way": way, "says": "", "why": "every tensor has a place", "part": part}
                done = self.sit("zaya1")["zaya1"]
                self.assertEqual((done["passed"], done["stopped"], self.tools.calls), (False, "look", ["look"]))
                self.assertRegex(done["why"], r"\Athe look says %s.*, and it is wait: every tensor has a place\Z" % way)

    def test_a_look_that_waits_for_what_can_be_written_fails(self):
        for name in ("flint", "ergo"):
            self.tools.says["look"] = WAITS
            done = self.sit(name)[name]
            self.assertEqual((done["passed"], done["stopped"], self.tools.calls), (False, "look", ["look"]))

    # ---- a part

    def test_a_part_exam_never_lands(self):
        done = self.sit("ergo")["ergo"]
        self.assertEqual(self.tools.calls, ["look", "prepare class 5.26.0", "search", "Brain", "block"])
        self.assertEqual((done["passed"], done["tries"], done["brain"], self.tools.limits["block"]), (True, 3, "nano", (12, 1800)))
        self.assertEqual(self.tools.asked_for, [os.path.join(archexam.root(), "ergo", "work")])

    def test_another_block_than_the_missing_one_is_no_pass(self):
        self.tools.says["look"] = {"way": "part", "says": "", "why": "left over", "part": {"block": "norm", "tensors": {}, "keys": []}}
        done = self.sit("ergo")["ergo"]
        self.assertEqual((done["passed"], done["stopped"], done["why"]), (False, "look", "the look says part norm, and it is part residual: left over"))

    def test_a_part_that_is_not_found_says_how_near_it_came(self):
        self.tools.says["block"] = {"name": "ergo", "passed": False, "tries": 12, "best": PLACE, "seconds": 900.0}
        done = self.sit("ergo")["ergo"]
        self.assertEqual((done["passed"], done["tries"], done["stopped"], done["why"]), (False, 12, "block", "the numbers part by 3.1e-01 at layer 1, point ffn_out"))
        self.tools.says["block"] = {"name": "ergo", "passed": False, "tries": 12, "best": None, "seconds": 900.0}
        self.assertEqual(self.sit("ergo")["ergo"]["why"], "nothing that was tried gave a number")
        self.tools.breaks["block"] = archbrain.PartError("a part of that name is in the family")
        self.assertEqual({key: self.sit("ergo")["ergo"][key] for key in ("passed", "stopped", "why")}, {"passed": False, "stopped": "block", "why": "a part of that name is in the family"})

    def test_a_brain_that_does_not_answer_is_no_grade(self):
        self.sit("ergo")
        kept = slurp(os.path.join(archexam.root(), "ergo", "EXAM.json"))
        self.tools.breaks["block"] = archbrain.ArchBrainError("the launcher did not answer")
        with self.assertRaisesRegex(archs.ArchError, "the brain did not sit the exam: the launcher did not answer"):
            self.sit("ergo")
        self.assertEqual(slurp(os.path.join(archexam.root(), "ergo", "EXAM.json")), kept)

    def test_the_result_names_the_brain(self):
        """And is put beside the last one of another brain, not beside the last sitting of the same."""
        self.tools.says["block"] = {"name": "beam", "passed": False, "tries": 12, "best": PLACE, "seconds": 900.0}
        first = self.sit("beam")["beam"]
        self.assertEqual((first["brain"], first["before"]), ("nano", None))
        del self.tools.says["block"]
        self.brain = "muse"
        for _ in range(2):
            second = self.sit("beam")["beam"]
            self.assertEqual((second["brain"], second["passed"], second["before"]), ("muse", True, {key: value for key, value in first.items() if key != "before"}))
        self.assertEqual(json.loads(slurp(os.path.join(archexam.root(), "beam", "EXAM.json"))), second)
        code, out, _ = self.command("beam")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"\nbeam +part +yes +3 +[\d.]+ +- +muse +nano: stopped at block, 12 tries, [\d.]+ s\n")

    # ---- what it leaves, and the command

    def test_an_exam_leaves_no_job_and_no_build(self):
        self.sit()
        self.assertEqual((archs.every(), sorted(os.listdir(archs.archs_root()))), ([], ["exams"]))
        self.assertEqual([call for call in self.tools.calls if call.startswith(("land", "install", "weights"))], [])
        self.assertFalse(os.path.exists(os.path.join(archexam.root(), "ergo", "work", "library")))
        self.runs.assert_not_called()
        self.assertEqual(sorted(os.listdir(archexam.root())), sorted([*archexam.names(), "RUN.lock"]))

    def test_the_work_of_the_last_sitting_helps_nobody(self):
        self.sit("flint")
        left = os.path.join(archexam.root(), "flint", "work", "table.json")
        self.assertTrue(os.path.exists(left))
        with mock.patch.object(self.tools, "look", side_effect=lambda source, directory: self.fail("the table of before is there") if os.path.exists(left) else WAITS):
            self.sit("flint")

    def test_the_tools_get_the_published_model(self):
        self.sit("flint")
        published, = self.tools.sources
        self.assertEqual((published["repo"], published["model_type"], published["own_program"], published["library"], len(published["tensors"])), ("RecursiveSI/flint", "flint", False, "5.12.1", 36734))
        self.assertEqual(slurp(os.path.join(archexam.root(), "flint", "work", "config.json")), slurp(os.path.join(archexam.EXAMS, "flint", "config.json")))

    def test_the_command_ends_with_zero_only_when_all_passed(self):
        code, out, err = self.command("--no-brain")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([line.split()[0] for line in out.splitlines() if " yes " in line], [name for name in archexam.names() if archexam.exam(name)["kind"] != "part"])
        self.tools.says["search"] = LOST
        code, out, _ = self.command("flint", "zaya1")
        self.assertEqual(code, 1)
        self.assertRegex(out, r"\nflint +table +no +9 +[\d.]+ +search +- +-\nflint: the numbers part by 3\.1e-01 at layer 2, point Qcur_rope\nrecords: ")

    def test_what_stops_every_exam_is_one_line(self):
        self.tools.releases = {"5.26.0": {}}
        for words, said in ((("granite",), "there is no exam granite; the exams are diffllama, "), (("ergo", "--no-brain"), "every exam that was named asks the brain; leave --no-brain out"),
                            (("flint",), "transformers 5.26.0 has no class for flint; run scripts/build-arch-env.sh")):
            with self.subTest(words):
                code, _, err = self.command(*words)
                self.assertEqual((code, err.count("\n")), (1, 1))
                self.assertTrue(err.startswith("overgear: " + said), err)
        with mock.patch.object(drivers, "brain", side_effect=drivers.DriverError("no brain: set claude_code.model")):
            self.assertEqual(self.command()[2], "overgear: no brain: set claude_code.model; --no-brain sits the exams that ask it nothing\n")
        with mock.patch.object(self.tools, "engine", side_effect=ValueError("the engine is not built; run scripts/build-llama-fm.sh")):
            self.assertEqual(self.command("flint")[2], "overgear: the engine is not built; run scripts/build-llama-fm.sh\n")
        self.assertFalse(os.path.exists(os.path.join(archexam.root(), "flint", "EXAM.json")))

    def test_two_commands_do_not_mix(self):
        os.makedirs(archexam.root())
        with archs._locked(os.path.join(archexam.root(), "RUN.lock")):
            self.assertEqual(self.command("zaya1"), (1, "", "overgear: another process sits the exams; wait for it to end\n"))


if __name__ == "__main__":
    unittest.main()
