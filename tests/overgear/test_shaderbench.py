"""Tests of `overgear.shaderbench`: the check that times the matrix products of a Vulkan build of llama.cpp, the base against the change.

Nothing here loads a card: `test-backend-ops` is a function that prints what a run prints with the times that a test gives it, and so is the program of the errors.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest

from overgear import shaderbench

HEADER = """
    enum ggml_type {
        GGML_TYPE_F32 = 0,
    };
    // available tensor operations:
    enum ggml_op {
        GGML_OP_NONE = 0,

        GGML_OP_DUP,
        GGML_OP_ADD,
        // GGML_OP_GONE,
        GGML_OP_MUL_MAT,
        GGML_OP_MUL_MAT_ID,

        GGML_OP_COUNT,
    };
"""
SHAPES = "q4_K:19968:6:6656:104,q6_K:6656:6:19968:26"


def printed(times: list, op: str = "MUL_MAT") -> str:
    """What `test-backend-ops perf` prints on a 7900 XTX (2026-12-30), a line for each time; None is a shape that the build does not support."""
    lines = ["Backend 1/3: Vulkan0", "  Device description: AMD Radeon RX 7900 XTX (RADV NAVI31)", "  Device memory: 24560 MB (24000 MB free)", ""]
    for us in times:
        head = "  %s(type=f32,ne=[19968,6,1,1],op_params=[],sources=q4_K[6656,19968,1,1],f32[6656,6,1,1]): " % op
        lines.append(head + ("not supported" if us is None else "               10944 runs - %8.2f us/run -    73632 kB/run -  765.46 GB/s" % us))
    return "\n".join(lines + ["  Backend Vulkan0: \x1b[1;32mOK\x1b[0m", ""])


EXACT = [2.1e-7, 1.4e-7]


def measured(errors: list, shapes: str = SHAPES) -> str:
    """What `products.cpp` prints, a line for each product."""
    return "".join("%s error %.6e\n" % (word.rsplit(":", 1)[0], error) for word, error in zip(shapes.split(","), errors))


class ShapesTest(unittest.TestCase):

    def test_a_shape_is_a_type_three_sizes_and_a_count(self):
        self.assertEqual(shaderbench.read_shapes(SHAPES), [{"type": "q4_K", "m": 19968, "n": 6, "k": 6656, "count": 104}, {"type": "q6_K", "m": 6656, "n": 6, "k": 19968, "count": 26}])

    def test_what_is_no_shape_is_refused(self):
        for bad in ("", "q4_K:19968:6:6656", "q9_Z:1:1:256:1", "q4_K:0:6:6656:104", "q4_K:19968:6:-256:104", "q4_K:19968:6:6656:x"):
            with self.subTest(bad), self.assertRaisesRegex(shaderbench.ShaderBenchError, "is no shape"):
                shaderbench.read_shapes(bad)
        with self.assertRaisesRegex(shaderbench.ShaderBenchError, "no whole number of blocks"):
            shaderbench.read_shapes("q4_K:19968:6:100:104")

    def test_the_matrix_is_larger_than_the_cards_cache_and_the_tokens_and_columns_stay(self):
        shape = shaderbench.read_shapes("q4_K:4096:6:6656:104")[0]
        self.assertEqual(shaderbench.weight_bytes(shape), 4096 * 26 * 144)  # 15 MB: the bench would read it from the cache
        self.assertEqual(shaderbench.times_larger(shape), 14)  # and no more than it needs: the program fills the matrix on the CPU first
        self.assertGreaterEqual(shaderbench.weight_bytes(shape, 4096 * 14), shaderbench.LEAST_BYTES)
        self.assertLess(shaderbench.weight_bytes(shape, 4096 * 13), shaderbench.LEAST_BYTES)
        self.assertGreater(shaderbench.LEAST_BYTES, 2 * 96_000_000)
        own, larger = (line.split() for line in shaderbench.file_text([shape], 28).splitlines())  # its own size, for the start of the dispatch, and the larger one
        self.assertEqual((own[2:4], own[9:11]), (["4096", "6"], ["6656", "4096"]))
        numbers = larger
        self.assertEqual(numbers[2:4], [str(4096 * 14), "6"])  # the rows of the result, and its tokens
        self.assertEqual(numbers[9:11], ["6656", str(4096 * 14)])

    def test_the_line_of_a_shape_names_the_operation_its_result_and_both_sources_with_their_strides(self):
        shape = {"type": "q8_0", "m": 40960, "n": 2, "k": 8192, "count": 1}
        row = 8192 // 32 * 34
        self.assertEqual(shaderbench.times_larger(shape), 1)
        self.assertEqual(shaderbench.file_line(shape, 28), "28 0 40960 2 1 1 0 2 8 8192 40960 1 1 34 %d %d %d 0 8192 2 1 1 4 32768 65536 65536 -" % (row, row * 40960, row * 40960))

    def test_the_number_of_the_operation_is_the_headers(self):
        self.assertEqual(shaderbench.op_number(HEADER), 3)  # a line that is a comment is no enumerator
        self.assertEqual(shaderbench.op_number(HEADER.replace("GGML_OP_ADD,", "GGML_OP_ADD,\n        GGML_OP_NEW,")), 4)
        for bad in ("", HEADER.replace("GGML_OP_MUL_MAT,", "")):
            with self.assertRaisesRegex(shaderbench.ShaderBenchError, "names no GGML_OP_MUL_MAT"):
                shaderbench.op_number(bad)


class TimesTest(unittest.TestCase):

    def test_the_times_are_read_in_the_order_of_the_file(self):
        self.assertEqual(shaderbench.read_times(printed([641.5, 120.25]), 2), [641.5, 120.25])

    def test_a_product_that_was_not_timed_is_an_error(self):
        for text, says in ((printed([641.5]), "1 of 2"), (printed([641.5, None]), "1 of 2 products.*not supported"), (printed([1, 2], op="ADD"), "0 of 2"), ("", "no output")):
            with self.subTest(says), self.assertRaisesRegex(shaderbench.ShaderBenchError, "(?s)" + says):
                shaderbench.read_times(text, 2)

    def test_a_program_that_fails_is_an_error_with_its_last_words(self):
        with self.assertRaisesRegex(shaderbench.ShaderBenchError, "ended with 1: no such device"):
            shaderbench.run("/b/test-backend-ops", "f", 1, lambda *args, **options: subprocess.CompletedProcess(args, 1, "", "no such device"))
        def late(*args, **options):
            raise subprocess.TimeoutExpired("x", 300)
        with self.assertRaisesRegex(shaderbench.ShaderBenchError, "timed out"):
            shaderbench.run("/b/test-backend-ops", "f", 1, late)


class ErrorsTest(unittest.TestCase):

    def setUp(self):
        self.shapes = shaderbench.read_shapes(SHAPES)

    def test_the_program_is_compiled_for_the_build_and_asked_for_each_product_once(self):
        asked = []
        def runner(argv, **options):
            asked.append(argv)
            return subprocess.CompletedProcess(argv, 0, "ggml_vulkan: Found 1 Vulkan devices\n" + measured(EXACT), "")
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(shaderbench.errors("/new", "/new/bin", os.path.join(out, "change"), self.shapes, runner), EXACT)
            self.assertTrue(os.path.isdir(os.path.join(out, "change")))  # a directory for each build: the program has the same name
            script, source = asked[0][1:3]
            self.assertEqual(asked[0], ["bash", script, source, "/new", "/new/bin", os.path.join(out, "change"), "q4_K:19968:6:6656", "q6_K:6656:6:19968"])
        for path in (script, source):
            self.assertTrue(os.path.isfile(path), path)

    def test_a_product_without_an_error_is_no_measure(self):
        for text, code, says in ((measured(EXACT[:1]), 0, "1 of 2 products"), ("", 0, "no output"), ("products.cpp did not compile: nothing was measured", 2, "ended with 2.*did not compile"),
                                 (measured(EXACT[::-1], ",".join(SHAPES.split(",")[::-1])), 0, "q6_K:6656:6:19968 in the place of q4_K:19968:6:6656")):
            with self.subTest(says), tempfile.TemporaryDirectory() as out, self.assertRaisesRegex(shaderbench.ShaderBenchError, "(?s)" + says):
                shaderbench.errors("/new", "/new/bin", out, self.shapes, lambda argv, **options: subprocess.CompletedProcess(argv, code, text, ""))

    def test_a_result_that_is_no_number_is_read_as_the_largest_error(self):
        with tempfile.TemporaryDirectory() as out:
            found = shaderbench.errors("/new", "/new/bin", out, self.shapes, lambda argv, **options: subprocess.CompletedProcess(argv, 0, measured([float("nan"), float("inf")]), ""))
        self.assertEqual(found, [float("inf")] * 2)


class JudgeTest(unittest.TestCase):
    """Two shapes of 104 and 26 nodes, whose larger matrices have 3 and 2 times their rows (74.8 and 109.0 MB): a step's time is the sum of each product's by its count."""

    def test_the_longer_time_of_a_product_counts(self):
        shapes = shaderbench.read_shapes(SHAPES)
        self.assertEqual([shaderbench.times_larger(shape) for shape in shapes], [3, 2])
        self.assertEqual(shaderbench.of_products(shapes, [90.0, 300.0, 140.0, 270.0]), [100.0, 140.0])  # the memory's share of the first, the start of the second

    def judge(self, base: list, change: list, base_errors: list = EXACT, change_errors: list = EXACT) -> dict:
        return shaderbench.judge(shaderbench.read_shapes(SHAPES), [("base", base[0]), ("change", change[0]), ("change", change[1]), ("base", base[1])],
                                 {"base": base_errors, "change": change_errors})

    def test_the_sum_of_a_step_counts_each_product_as_often_as_the_step_runs_it(self):
        found = self.judge([[100.0, 100.0]] * 2, [[50.0, 200.0]] * 2)
        self.assertAlmostEqual(found["ms"]["base"], (100 * 104 + 100 * 26) / 1000)
        self.assertAlmostEqual(found["ms"]["change"], (50 * 104 + 200 * 26) / 1000)
        self.assertAlmostEqual(found["rows"][0]["less_percent"], 50.0)
        self.assertAlmostEqual(found["rows"][1]["less_percent"], -100.0)
        self.assertAlmostEqual(found["rows"][0]["gbps"]["base"], 19968 * 26 * 144 / 100 / 1000)
        self.assertTrue(found["faster"])  # one product twice slower, and the step's products in 20 % less time

    def test_the_change_must_take_three_percent_less_and_more_than_two_runs_differ(self):
        same = [[100.0, 100.0]] * 2
        for change, faster in ((970.0 / 1000, True), (980.0 / 1000, False), (1.0, False), (2.0, False)):
            with self.subTest(change):
                self.assertEqual(self.judge(same, [[100.0 * change - 0.01, 100.0 * change - 0.01]] * 2)["faster"], faster)
        apart = self.judge([[95.0, 95.0], [105.0, 105.0]], [[94.0, 94.0]] * 2)  # 6 % less time, and the base's two runs are 11 % apart
        self.assertGreater(apart["apart_percent"], apart["less_percent"])
        self.assertFalse(apart["faster"])

    def test_a_product_that_rounds_must_save_a_part_of_the_step(self):
        """The base's step is 13.0 ms: 10.4 of the first product and 2.6 of the second, whose gain of 5 % is 1.0 % of the step and one of 4 % is 0.8 %."""
        for less, paid in ((5.1, True), (4.0, False), (0.0, False), (-3.0, False)):
            with self.subTest(less):
                found = self.judge([[100.0, 100.0]] * 2, [[50.0, 100.0 - less]] * 2, change_errors=[2.2e-7, 1.2e-2])
                self.assertEqual([row["rounds"] for row in found["rows"]], [False, True])
                self.assertAlmostEqual(found["rows"][1]["saves_percent"], less * 0.2)
                self.assertTrue(found["faster"])
                self.assertEqual(found["passes"], paid)
                self.assertEqual("keep the kernel of the base" in shaderbench.table(found), not paid)

    def test_what_the_base_rounds_too_and_the_noise_of_the_floats_are_no_rounding_of_the_change(self):
        for base, change, rounds in ((1.1e-2, 1.2e-2, False), (1.1e-2, 2.3e-2, True), (1e-7, 9e-7, False), (4e-7, 1.1e-6, True), (0.0, 1e-7, False), (1e-7, float("inf"), True), (1.2e-2, 1e-7, False)):
            with self.subTest(base=base, change=change):
                self.assertEqual(self.judge([[100.0, 100.0]] * 2, [[50.0, 50.0]] * 2, [base] * 2, [change] * 2)["rows"][0]["rounds"], rounds)

    def test_a_change_that_is_not_faster_does_not_pass_however_exact_it_is(self):
        found = self.judge([[100.0, 100.0]] * 2, [[100.0, 100.0]] * 2, [1e-2] * 2, [1e-7] * 2)
        self.assertEqual((found["faster"], found["passes"]), (False, False))

    def test_the_table_says_what_the_next_attempt_needs(self):
        text = shaderbench.table(self.judge([[100.0, 100.0]] * 2, [[200.0, 100.0]] * 2))
        self.assertIn("| q4_K m=19968 n=6 k=6656 | 104 | 100.0 | 200.0 | 748 | 374 | -100.0 % | 2e-07 | 2e-07 |", text)
        self.assertIn(shaderbench.NOT_FASTER, text)
        self.assertNotIn(shaderbench.NOT_FASTER, shaderbench.table(self.judge([[100.0, 100.0]] * 2, [[50.0, 50.0]] * 2)))
        rounded = shaderbench.table(self.judge([[100.0, 100.0]] * 2, [[50.0, 98.0]] * 2, change_errors=[1.3e-2, 1.2e-2]))
        self.assertIn("q4_K m=19968 n=6 k=6656 is 1e-02 from the exact product and the base's 2e-07, for 40.0 % of the step's products: it may stay", rounded)
        self.assertIn("q6_K m=6656 n=6 k=19968 is 1e-02 from the exact product and the base's 1e-07, for 0.4 % of the step's products: keep the kernel of the base for it", rounded)
        self.assertNotIn("goes on to the series", rounded)


class MainTest(unittest.TestCase):

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = scratch.name
        self.header = os.path.join(self.out, "tree", "ggml", "include", "ggml.h")
        os.makedirs(os.path.dirname(self.header))
        with open(self.header, "w", encoding="utf-8") as stream:
            stream.write(HEADER)
        self.asked: list = []

    def main(self, times: dict, shapes: str = SHAPES, errors: dict | None = None) -> tuple:
        """The exit code and the output of the check when the build at each directory prints `times[directory]`, and the program of the errors `errors[directory]`."""
        def runner(argv, **options):
            self.asked.append(argv)
            if argv[0] == "bash":
                return subprocess.CompletedProcess(argv, 0, measured((errors or {}).get(argv[4], EXACT), shapes), "")
            return subprocess.CompletedProcess(argv, 0, printed(times[os.path.dirname(argv[0])]), "")
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = shaderbench.main(["--base", "/base/bin", "--change", "/new/bin", "--base-tree", os.path.join(self.out, "tree"), "--change-tree", "/new", "--shapes", shapes, "--out", self.out], runner)
        return code, said.getvalue()

    def test_a_faster_build_passes_and_the_record_holds_the_four_runs(self):
        code, said = self.main({"/base/bin": [90, 300, 90, 200], "/new/bin": [45, 150, 45, 100]})
        self.assertEqual(code, 0)
        self.assertIn("goes on to the series", said)
        self.assertEqual([os.path.dirname(argv[0]) or argv[4] for argv in self.asked], ["/base/bin", "/new/bin", "/new/bin", "/base/bin", "/base/bin", "/new/bin"])
        self.assertEqual([argv[3] for argv in self.asked[4:]], [os.path.join(self.out, "tree"), "/new"])  # each program with the headers of its own build
        self.assertEqual(self.asked[0], ["/base/bin/test-backend-ops", "perf", "-b", "Vulkan0", "--test-file", os.path.join(self.out, "shapes.txt")])
        with open(os.path.join(self.out, "shapes.txt"), encoding="utf-8") as stream:
            self.assertEqual([line.split()[0] for line in stream], ["3"] * 4)
        with open(os.path.join(self.out, "SHADERBENCH.json"), encoding="utf-8") as stream:
            record = json.load(stream)
        self.assertEqual([each["side"] for each in record["runs"]], ["base", "change", "change", "base"])
        self.assertEqual(record["rows"][0]["error"], {"base": EXACT[0], "change": EXACT[0]})

    def test_a_faster_build_that_rounds_for_nothing_does_not_pass(self):
        """The first form of the patch 0053 (2026-12-30): the table of its bench said 12 % less time, and the numerics of an hour later said no, for one product of 256 rows."""
        code, said = self.main({"/base/bin": [90, 300, 90, 200], "/new/bin": [45, 150, 90, 200]}, errors={"/new/bin": [EXACT[0], 1.2e-2]})
        self.assertEqual(code, 1)
        self.assertIn("keep the kernel of the base", said)
        self.assertNotIn(shaderbench.NOT_FASTER, said)

    def test_the_base_against_itself_is_not_faster_which_is_what_the_precheck_wants(self):
        code, said = self.main({"/base/bin": [90, 300, 90, 200], "/new/bin": [90, 300, 90, 200]})
        self.assertEqual(code, 1)
        self.assertIn(shaderbench.NOT_FASTER, said)

    def test_a_build_that_cannot_be_timed_is_another_exit_than_a_slow_one(self):
        code, said = self.main({"/base/bin": [90, 300, 90], "/new/bin": [250]})
        self.assertEqual(code, 2)
        self.assertIn("shader bench: 3 of 4", said)
        self.assertEqual(self.main({}, shapes="q4_K")[0], 2)
        os.remove(self.header)
        self.assertEqual(self.main({})[0], 2)


if __name__ == "__main__":
    unittest.main()
