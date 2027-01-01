"""Tests of `overgear.attentionbench`: the check that times the attention of a Vulkan build of llama.cpp, the base against the change.

Nothing here loads a card: the program of `native/attention.cpp` is a function that prints what a run prints with the times that a test gives it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest

from overgear import attentionbench
from overgear.attentionbench import BASE, NEW, ShaderBenchError

SHAPES = "q4_0:128:32:2:6:33792:13,q4_0:128:32:2:6:2560:39"
# The times of 2026-12-30 on a 7900 XTX, before the patch 0054 and with it.
BEFORE, AFTER = [247.3, 30.8], [135.7, 22.3]


def printed(times: list, shapes: list, errors: list | None = None) -> str:
    """What `attention.cpp` prints, a line for each shape."""
    return "ggml_vulkan: Found 1 Vulkan devices\n" + "".join("%s us %.2f error %s\n" % (attentionbench.name(shape), us, error) for us, shape, error in zip(times, shapes, errors or ["1.1e-03"] * len(times)))


class ShapesTest(unittest.TestCase):

    def test_a_shape_is_a_type_five_sizes_and_a_count(self):
        first = attentionbench.read_shapes(SHAPES)[0]
        self.assertEqual(first, {"type": "q4_0", "head": 128, "heads": 32, "kv_heads": 2, "tokens": 6, "cells": 33792, "count": 13})
        self.assertEqual(attentionbench.name(first), "q4_0:128:32:2:6:33792")

    def test_what_is_no_shape_is_refused(self):
        for bad in ("", "q4_0:128:32:2:6:33792", ":128:32:2:6:33792:13", "q4_0:128:32:0:6:33792:13", "q4_0:128:32:2:-6:33792:13", "q4_0:128:32:2:6:x:13"):
            with self.subTest(bad), self.assertRaisesRegex(ShaderBenchError, "is no shape"):
                attentionbench.read_shapes(bad)

    def test_the_shapes_of_other_models_go_with_the_models_and_none_twice(self):
        others = attentionbench.read_shapes(",".join(attentionbench.OTHERS))
        self.assertEqual({shape["count"] for shape in others}, {0})
        self.assertEqual({shape["heads"] // shape["kv_heads"] for shape in others}, {1, 2, 4, 8, 16})  # the rule that was wrong was right for 16 alone
        own = attentionbench.read_shapes(SHAPES + ",q4_0:128:32:2:6:8192:1")
        found = attentionbench.with_others(own)
        self.assertEqual(found[:3], own)
        self.assertEqual(len(found), 2 + len(others))
        self.assertEqual(len({attentionbench.name(shape) for shape in found}), len(found))


class RunTest(unittest.TestCase):

    def setUp(self):
        self.shapes = attentionbench.read_shapes(SHAPES)

    def test_the_program_is_compiled_for_the_build_and_asked_for_each_shape_once(self):
        asked = []

        def runner(argv, **options):
            asked.append(argv)
            return subprocess.CompletedProcess(argv, 0, printed(BEFORE, self.shapes), "")
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(attentionbench.run("/new", "/new/bin", os.path.join(out, "change"), self.shapes, runner), [(247.3, 1.1e-3), (30.8, 1.1e-3)])
            script, source = asked[0][1:3]
            self.assertEqual(asked[0], ["bash", script, source, "/new", "/new/bin", os.path.join(out, "change"), "q4_0:128:32:2:6:33792", "q4_0:128:32:2:6:2560"])
        for path in (script, source):
            self.assertTrue(os.path.isfile(path), path)

    def test_a_shape_that_was_not_timed_is_an_error(self):
        for text, code, says in ((printed(BEFORE[:1], self.shapes), 0, "1 of 2 shapes"), ("", 0, "no output"), (printed(BEFORE, self.shapes[::-1]), 0, "2 of 2 shapes"), (printed([0.0, 30.8], self.shapes), 0, "2 of 2"),
                                 ("attention.cpp did not compile: nothing was measured", 2, "ended with 2.*did not compile")):
            with self.subTest(says), tempfile.TemporaryDirectory() as out, self.assertRaisesRegex(ShaderBenchError, "(?s)" + says):
                attentionbench.run("/new", "/new/bin", out, self.shapes, lambda argv, **options: subprocess.CompletedProcess(argv, code, text, ""))

    def test_an_error_that_is_no_number_is_the_largest(self):
        with tempfile.TemporaryDirectory() as out:
            found = attentionbench.run("/new", "/new/bin", out, self.shapes, lambda argv, **options: subprocess.CompletedProcess(argv, 0, printed(BEFORE, self.shapes, ["nan", "inf"]), ""))
        self.assertEqual([error for _, error in found], [float("inf")] * 2)

    def test_the_program_runs_on_the_libraries_of_its_build_whatever_the_environment_says(self):
        """On 2026-12-30 a script had left the LD_LIBRARY_PATH of the change in the environment: both builds ran the change's libraries, and the bench said that they were equal."""
        with tempfile.TemporaryDirectory() as root:
            compiler = os.path.join(root, "c++")
            with open(compiler, "w", encoding="utf-8") as stream:  # a compiler that writes a program that says where its libraries are looked for
                stream.write('#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\nprintf \'#!/bin/sh\\necho "$LD_LIBRARY_PATH"\\n\' > "$2"; chmod +x "$2"\n')
            os.chmod(compiler, 0o755)
            env = {**os.environ, "PATH": root + os.pathsep + os.environ["PATH"], "LD_LIBRARY_PATH": "/the/change/bin"}
            done = subprocess.run(["bash", attentionbench.shaderbench.COMPILE_AND_RUN, attentionbench.ATTENTION, "/base", "/base/bin", root], env=env, capture_output=True, text=True, check=True)
        self.assertEqual(done.stdout.strip(), "/base/bin")


class JudgeTest(unittest.TestCase):

    def judge(self, base: list, change: list, shapes: str = SHAPES, base_errors: list | None = None, change_errors: list | None = None) -> dict:
        read = attentionbench.read_shapes(shapes)

        def side(times: list, errors: list | None) -> list:
            return list(zip(times, errors or [1.1e-3] * len(times)))
        return attentionbench.judge(read, [(BASE, side(base[0], base_errors)), (NEW, side(change[0], change_errors)), (NEW, side(change[1], change_errors)), (BASE, side(base[1], base_errors))])

    def test_the_attention_of_a_step_counts_each_shape_with_its_layers(self):
        found = self.judge([BEFORE] * 2, [AFTER] * 2)
        self.assertAlmostEqual(found["ms"][BASE], (13 * 247.3 + 39 * 30.8) / 1000)
        self.assertAlmostEqual(found["ms"][NEW], (13 * 135.7 + 39 * 22.3) / 1000)
        self.assertAlmostEqual(found["rows"][0]["less_percent"], 100 * (1 - 135.7 / 247.3))
        self.assertTrue(found["passes"])

    def test_the_change_must_take_five_percent_less_and_more_than_two_runs_differ(self):
        for change, faster in ((0.94, True), (0.96, False), (1.0, False), (2.0, False)):
            with self.subTest(change):
                self.assertEqual(self.judge([[100.0, 100.0]] * 2, [[100.0 * change] * 2] * 2)["faster"], faster)
        apart = self.judge([[95.0, 95.0], [105.0, 105.0]], [[92.0, 92.0]] * 2)  # 8 % less time, and the base's two runs are 11 % apart
        self.assertFalse(apart["faster"])

    def test_a_shape_of_another_model_that_is_slower_does_not_pass(self):
        """The first form of the patch 0054: Muse's attention in half the time, and that of a model with 8 heads a K/V head in 2.9 times as long."""
        shapes = SHAPES + ",q4_0:256:32:4:6:8192:0"
        found = self.judge([[*BEFORE, 58.5]] * 2, [[*AFTER, 169.7]] * 2, shapes)
        self.assertEqual((found["faster"], found["passes"]), (True, False))
        self.assertAlmostEqual(found["ms"][BASE], (13 * 247.3 + 39 * 30.8) / 1000)  # it is in no step of this model
        said = attentionbench.table(found)
        self.assertIn("Slower: q4_0:256:32:4:6:8192 (another model's) takes 190.1 % more time than with the base: keep what the base does for it.", said)
        self.assertNotIn("goes on to the series", said)

    def test_a_shape_that_was_slow_in_one_run_alone_is_not_slower(self):
        """One run of each build had read five shapes 12 to 14 % slower: something else had used the card for a while."""
        shapes = SHAPES + ",f16:64:32:4:6:8192:0"
        self.assertTrue(self.judge([[*BEFORE, 36.9]] * 2, [[*AFTER, 42.0], [*AFTER, 36.8]], shapes)["passes"])
        self.assertFalse(self.judge([[*BEFORE, 36.9]] * 2, [[*AFTER, 40.0], [*AFTER, 39.8]], shapes)["passes"])
        self.assertTrue(self.judge([[*BEFORE, 36.9]] * 2, [[*AFTER, 38.0], [*AFTER, 38.1]], shapes)["passes"])  # 3 %

    def test_a_less_exact_attention_does_not_pass(self):
        for error, passes in ((1.1e-3, True), (1.3e-3, True), (1.5e-3, False), (float("inf"), False)):
            with self.subTest(error):
                found = self.judge([BEFORE] * 2, [AFTER] * 2, change_errors=[1.1e-3, error])
                self.assertEqual(found["passes"], passes)
                self.assertEqual("Less exact: q4_0:128:32:2:6:2560 (39 layers)" in attentionbench.table(found), not passes)

    def test_no_shape_of_the_model_is_no_measure(self):
        with self.assertRaisesRegex(ShaderBenchError, "no shape has a count"):
            self.judge([[1.0]] * 2, [[1.0]] * 2, "q4_0:128:32:2:6:2560:0")

    def test_the_table_says_what_the_next_attempt_needs(self):
        said = attentionbench.table(self.judge([BEFORE] * 2, [AFTER] * 2))
        self.assertIn("| q4_0 | 128 | 32 / 2 | 6 | 33792 | 13 layers | 247.3 | 135.7 | +45.1 % | 1.1e-03 | 1.1e-03 |", said)
        self.assertIn("base 4.42 ms, change 2.63 ms, +40.4 % less time", said)
        self.assertIn("goes on to the series", said)
        self.assertNotIn(attentionbench.NOT_FASTER, said)
        self.assertIn(attentionbench.NOT_FASTER, attentionbench.table(self.judge([BEFORE] * 2, [BEFORE] * 2)))


class MainTest(unittest.TestCase):

    def main(self, factor: dict, shapes: str = SHAPES) -> tuple:
        """The exit code, the output, the programs and the record of the check when the build at each directory takes `factor[directory]` times 100 us for each shape."""
        asked: list = []

        def runner(argv, **options):
            asked.append(argv)
            found = attentionbench.read_shapes(",".join(word + ":0" for word in argv[6:]))
            return subprocess.CompletedProcess(argv, 0, printed([100.0 * factor[argv[4]]] * len(found), found), "") if argv[4] in factor else subprocess.CompletedProcess(argv, 1, "", "no such device")
        said = io.StringIO()
        with tempfile.TemporaryDirectory() as out:
            with contextlib.redirect_stdout(said):
                code = attentionbench.main(["--base", "/base/bin", "--change", "/new/bin", "--base-tree", "/base", "--change-tree", "/new", "--shapes", shapes, "--out", out], runner)
            path = os.path.join(out, attentionbench.RECORD_JSON)
            record = None
            if os.path.exists(path):
                with open(path, encoding="utf-8") as stream:
                    record = json.load(stream)
        return code, said.getvalue(), asked, record

    def test_a_faster_build_passes_and_the_record_holds_the_four_runs(self):
        code, said, asked, record = self.main({"/base/bin": 1.0, "/new/bin": 0.5})
        self.assertEqual(code, 0)
        self.assertIn("goes on to the series", said)
        self.assertEqual([argv[4] for argv in asked], ["/base/bin", "/new/bin", "/new/bin", "/base/bin"])
        self.assertEqual([argv[3] for argv in asked], ["/base", "/new", "/new", "/base"])  # each with the headers of its own build
        self.assertEqual(len(asked[0]) - 6, 2 + len(attentionbench.OTHERS))
        self.assertEqual([each["side"] for each in record["runs"]], [BASE, NEW, NEW, BASE])

    def test_the_base_against_itself_is_not_faster_which_is_what_the_precheck_wants(self):
        code, said, _, _ = self.main({"/base/bin": 1.0, "/new/bin": 1.0})
        self.assertEqual(code, 1)
        self.assertRegex(said, "(?m)^" + attentionbench.NOT_FASTER + ": ")

    def test_a_build_that_cannot_be_measured_is_another_exit_than_a_slow_one(self):
        code, said, _, record = self.main({"/base/bin": 1.0})
        self.assertEqual((code, record), (2, None))
        self.assertIn("attention bench: attention.cpp for /new/bin ended with 1: no such device", said)
        self.assertEqual(self.main({}, "q4_0")[0], 2)


if __name__ == "__main__":
    unittest.main()
