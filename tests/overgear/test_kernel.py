"""Tests of `kernel`: the bench of one kernel alone, old against new.

Nothing here compiles a kernel or loads the card. What the program `kernbench.hpp` prints is a fixture (the lines that a real run prints, made up around the shapes of the hand-made
benches of 2026-12-19); the compiler and the program are replaced by `kernel._run`, which a test makes print what it wants (the way test_machine.py does for the machine's
programs); the GPU hold is the real one of the other tests (a launcher nobody answers at, a lock of the test's own). The header and the example are only read as text.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import unittest
from unittest import mock

from overgear import checks, cli, code, jobs, kernel, series

from .documents import doc, flat, section
from .test_phases import PhasesBase

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NATIVE = os.path.join(REPO, "overgear", "native")
# The words of a series (`faster`, `slower`) and of an exploration (`better`, `worse`, `unclear`): a kernel alone has the ratio and `same results`, `other results` or `a wrong bench`, and no
# other word.
OTHERS_WORDS = re.compile(r"\b(faster|slower|better|worse|unclear|verdict)\b", re.I)


def side(median: float, spread: float = 0.04, tflops: float | None = None) -> dict:
    return {"median_us": median, "min_us": median * (1 - spread / 2), "max_us": median * (1 + spread / 2), "spread": spread, "runs": 15, "inner": 8, "tflops": tflops, "gbps": None}


def row(value: int, old: float, new: float, old_error: tuple | None = (3e-7, 2e-6), new_error: tuple | None = (4e-7, 3e-6), ref_max: float = 12.0, tolerance: float = 1e-5,
        identical: bool = False, axis: str = "tokens", **extra) -> dict:
    """One line of what the program prints, as a dictionary: the old and the new median in microseconds and the two errors as (largest absolute, largest relative)."""
    def error(pair):
        return None if pair is None else {"max_abs": pair[0], "max_rel": pair[1]}
    return {"shape": {axis: value}, "old": side(old), "new": side(new), "old_error": error(old_error), "new_error": error(new_error),
            "between": {"max_abs": 5e-7, "max_rel": 4e-6, "identical": identical}, "ref_max": ref_max, "tolerance": tolerance, **extra}


def lines(rows: list) -> str:
    return "".join(json.dumps(each) + "\n" for each in rows)


# The shapes of the hand-made bench of the experts of a chunk (2026-12-19), as figures a table could have: the new kernel takes 3 % less from 4 tokens on, and it does not at 1 and 2.
TABLE = [row(1, 38.0, 38.5), row(2, 41.0, 40.4), row(4, 52.0, 30.0), row(8, 80.0, 41.0), row(16, 150.0, 60.0)]


def slurp(name: str) -> str:
    with open(os.path.join(NATIVE, name), encoding="utf-8") as stream:
        return stream.read()


class HeaderTest(unittest.TestCase):
    """What `kernbench.hpp` promises, read as text: it is compiled only by hand (and by `scripts/overgear kernel` on the machine), and these are the promises that a program of it must keep."""

    def setUp(self):
        self.text = slurp("kernbench.hpp")
        self.code = "\n".join(line.split("//")[0] for line in self.text.splitlines())

    def test_only_the_table_writes_to_stdout_and_one_line_a_shape(self):
        self.assertEqual(re.findall(r"\b(?:std::cout|puts|putchar|std::puts|fputs|fwrite)\b", self.code), [])
        for call in re.findall(r"\bf(?:std::)?printf\(([^,]*),", self.code):
            self.assertEqual(call.strip(), "stderr")
        in_bench = self.code[self.code.index("class Bench"):]
        plain = len(re.findall(r"(?<![\w:])(?:std::)?printf\(", self.code))
        self.assertEqual(plain, len(re.findall(r"(?<![\w:])(?:std::)?printf\(", in_bench)), "stdout is written inside Bench only")
        self.assertEqual(self.code.count('printf("}\\n")'), 1, "the line of a shape ends once")

    def test_it_holds_no_main_no_device_code_and_no_name_outside_its_namespace(self):
        self.assertNotRegex(self.code, r"\bint main\b")
        self.assertNotIn("__global__", self.code)
        self.assertEqual(sorted(set(re.findall(r"#define\s+(\w+)", self.code))), ["KERNBENCH_OK"])
        self.assertEqual(len(re.findall(r"^namespace\s+kernbench\s*\{", self.code, re.M)), 2)  # the macro needs `fail` and `check` before it, the rest comes after it

    def test_the_options_the_command_relies_on_are_there(self):
        for option in ("--shapes", "--runs", "--warmup", "--inner", "--seed", "--set"):
            self.assertIn('"%s"' % option, self.text)

    def test_the_keys_of_a_row_are_the_ones_kernel_py_reads(self):
        for key in ("shape", "old", "new", "old_error", "new_error", "between", "ref_max", "tolerance", "median_us", "min_us", "max_us", "spread", "runs", "inner", "tflops", "gbps", "max_abs",
                    "max_rel", "identical"):
            self.assertIn('\\"%s\\"' % key, self.text, key)

    def test_a_shape_needs_a_reference_and_both_outputs(self):
        self.assertIn("a reference in double precision", self.text)
        self.assertIn("reference.empty()", self.code)


class ExampleTest(unittest.TestCase):
    def setUp(self):
        self.text = slurp("kernbench-example.hip")

    def test_it_is_a_program_of_the_header_with_an_old_and_a_new_kernel(self):
        self.assertIn('#include "kernbench.hpp"', self.text)
        for words in ("int main(", "bench.run(", "b.row(sides)", "rows_old", "rows_new", "sides.reference", "kernbench::Bench bench("):
            self.assertIn(words, self.text)

    def test_the_command_in_its_header_parses_with_the_real_command_line(self):
        found = re.findall(r"^//\s+(scripts/overgear kernel .*)$", self.text, re.M)
        self.assertEqual(len(found), 1)
        argv = found[0].split()[1:]
        argv = [re.sub(r"<[^>]*>", "1", word) for word in argv]
        cli.build_parser().parse_args(argv)


class RegisteredTest(unittest.TestCase):
    def test_the_commands_are_registered(self):
        self.assertIn("kernel", cli.MODULES)
        cli.build_parser()
        for name in ("kernel", "kernel-run"):
            self.assertIn(name, cli.COMMANDS)


class ShapesTest(unittest.TestCase):
    def test_a_list_of_shapes_is_an_axis_and_whole_numbers(self):
        self.assertEqual(kernel.parse_shapes("tokens=1,2,4,8"), ("tokens", [1, 2, 4, 8]))

    def test_the_shapes_are_sorted_and_a_repeat_is_one(self):
        self.assertEqual(kernel.parse_shapes("tokens=8,2,2,1"), ("tokens", [1, 2, 8]))

    def test_anything_else_is_refused_with_what_is_written(self):
        for text in ("tokens", "tokens=", "=1,2", "tokens=1,,2", "tokens=0,1", "tokens=-1", "tokens=1.5", "to kens=1", "Tokens=1", "tokens=1;rows=2", "tokens=a"):
            with self.subTest(text), self.assertRaisesRegex(kernel.KernelError, r"--shapes tokens=1,2,4"):
                kernel.parse_shapes(text)


class ParseTest(unittest.TestCase):
    def test_every_line_is_a_row_in_the_order_of_the_axis(self):
        found = kernel.parse_rows(lines([TABLE[2], TABLE[0], TABLE[1]]))
        self.assertEqual([each["value"] for each in found], [1, 2, 4])
        self.assertEqual(found[0]["axis"], "tokens")
        self.assertEqual(found[0]["old"]["median_us"], 38.0)

    def test_a_line_of_another_kind_than_json_is_an_error_that_quotes_it(self):
        with self.assertRaisesRegex(kernel.KernelError, r"line 2 of what the program printed is not JSON: starting up"):
            kernel.parse_rows(lines(TABLE[:1]) + "starting up\n")

    def test_blank_lines_are_left_out_and_a_program_that_printed_nothing_is_an_error(self):
        self.assertEqual(len(kernel.parse_rows("\n" + lines(TABLE[:2]) + "\n")), 2)
        with self.assertRaisesRegex(kernel.KernelError, "printed no row"):
            kernel.parse_rows("\n")

    def test_a_row_without_its_figures_is_refused_naming_the_key(self):
        for key in ("shape", "old", "new", "old_error", "new_error", "between", "ref_max", "tolerance"):
            broken = {name: value for name, value in TABLE[0].items() if name != key}
            with self.subTest(key), self.assertRaisesRegex(kernel.KernelError, r"line 1 .*\b%s\b" % key):
                kernel.parse_rows(lines([broken]))

    def test_a_side_without_its_median_is_refused(self):
        broken = {**TABLE[0], "old": {"min_us": 1.0}}
        with self.assertRaisesRegex(kernel.KernelError, r"line 1 .*old.*median_us"):
            kernel.parse_rows(lines([broken]))

    def test_a_median_that_is_not_a_positive_number_is_refused(self):
        for bad in (0, -1.0, "fast", None, True):
            with self.subTest(bad), self.assertRaisesRegex(kernel.KernelError, "median_us"):
                kernel.parse_rows(lines([{**TABLE[0], "new": {**side(10.0), "median_us": bad}}]))

    def test_a_shape_must_be_one_axis_and_a_whole_number_and_the_axis_the_same_in_every_row(self):
        for shape in ({}, {"tokens": 1, "rows": 2}, {"tokens": 1.5}, {"tokens": 0}, {"tokens": "1"}):
            with self.subTest(shape), self.assertRaisesRegex(kernel.KernelError, "shape"):
                kernel.parse_rows(lines([{**TABLE[0], "shape": shape}]))
        with self.assertRaisesRegex(kernel.KernelError, r"line 2 .*axis 'rows'.*'tokens'"):
            kernel.parse_rows(lines([TABLE[0], row(2, 10.0, 9.0, axis="rows")]))

    def test_the_same_shape_twice_is_refused(self):
        with self.assertRaisesRegex(kernel.KernelError, "tokens=1 twice"):
            kernel.parse_rows(lines([TABLE[0], TABLE[0]]))

    def test_a_figure_that_is_not_finite_is_null_and_an_error_that_is_null_is_read(self):
        found = kernel.parse_rows(lines([row(1, 10.0, 9.0, new_error=None)]))
        self.assertIsNone(found[0]["new_error"])


class JudgeTest(unittest.TestCase):
    def judged(self, rows: list) -> dict:
        return kernel.judge(kernel.parse_rows(lines(rows)))

    def test_the_ratio_is_the_old_time_over_the_new_one_at_each_shape(self):
        found = self.judged(TABLE)
        self.assertEqual([round(each["ratio"], 2) for each in found["rows"]], [0.99, 1.01, 1.73, 1.95, 2.5])

    def test_the_threshold_is_the_smallest_shape_from_which_the_new_kernel_takes_3_percent_less_at_every_larger_one(self):
        found = self.judged(TABLE)
        self.assertEqual(found["threshold"]["value"], 4)
        self.assertEqual(found["threshold"]["axis"], "tokens")
        self.assertIn("From tokens=4 up", found["threshold"]["sentence"])
        self.assertIn("at least 3 % less time", found["threshold"]["sentence"])
        self.assertEqual([each["counts"] for each in found["rows"]], [False, False, True, True, True])

    def test_a_shape_that_does_not_take_3_percent_less_moves_the_threshold_above_it(self):
        found = self.judged([row(1, 100.0, 50.0), row(2, 100.0, 98.0), row(4, 100.0, 50.0), row(8, 100.0, 50.0)])
        self.assertEqual(found["threshold"]["value"], 4)

    def test_the_line_is_3_percent_of_the_time_and_a_comparison_is_inclusive(self):
        self.assertEqual(self.judged([row(1, 100.0, 97.0)])["threshold"]["value"], 1)
        self.assertIsNone(self.judged([row(1, 100.0, 97.1)])["threshold"])

    def test_every_shape_counting_gives_the_first_one(self):
        self.assertEqual(self.judged([row(1, 100.0, 40.0), row(2, 100.0, 40.0)])["threshold"]["value"], 1)

    def test_there_is_no_threshold_when_the_largest_shape_does_not_count(self):
        found = self.judged([row(1, 100.0, 40.0), row(2, 100.0, 40.0), row(4, 100.0, 100.0)])
        self.assertIsNone(found["threshold"])
        self.assertRegex(found["says"], r"^There is no shape from which the new kernel takes at least 3 % less time than the old one at every larger shape measured")
        self.assertIn("tokens=1, 2", found["says"])

    def test_there_is_no_threshold_and_it_is_said_when_no_shape_counts(self):
        found = self.judged([row(1, 100.0, 100.0), row(2, 100.0, 120.0)])
        self.assertIsNone(found["threshold"])
        self.assertIn("at none of the 2 shapes", found["says"])

    def test_a_shape_with_other_results_does_not_count_though_it_takes_less_time(self):
        found = self.judged([row(1, 100.0, 40.0), row(2, 100.0, 40.0, new_error=(0.5, 0.3)), row(4, 100.0, 40.0)])
        self.assertEqual(found["threshold"]["value"], 4)
        self.assertEqual([each["results"] for each in found["rows"]], ["same results", "other results", "same results"])
        self.assertEqual([each["counts"] for each in found["rows"]], [True, False, True])

    def test_the_results_are_the_same_when_the_new_error_is_within_twice_the_old_one_or_within_the_tolerance_of_the_largest_value(self):
        # (the old kernel's largest difference from the reference, the new one's, the tolerance, the word); the largest value of the reference is 12
        cases = [(1e-3, 2e-3, 0.0, "same results"), (1e-3, 2.1e-3, 0.0, "other results"),  # twice the old kernel's own error is what the arithmetic of another order may add
                 (0.0, 1e-9, 1e-5, "same results"), (0.0, 1.3e-4, 1e-5, "other results"),  # an exact old kernel: the tolerance is 1e-5 of 12, 1.2e-4
                 (1e-3, 1.1e-4, 1e-5, "same results"), (1e-3, 0.5, 1e-5, "other results")]
        for old, new, tolerance, wanted in cases:
            with self.subTest(old=old, new=new, tolerance=tolerance):
                found = self.judged([row(1, 100.0, 40.0, old_error=(old, 1e-6), new_error=(new, 1e-6), tolerance=tolerance)])
                self.assertEqual(found["rows"][0]["results"], wanted)

    def test_a_new_error_that_is_not_finite_is_other_results(self):
        self.assertEqual(self.judged([row(1, 100.0, 40.0, new_error=None)])["rows"][0]["results"], "other results")

    def test_other_results_are_named_with_the_figures_and_the_shape(self):
        found = self.judged([row(1, 100.0, 40.0), row(2, 100.0, 40.0, new_error=(0.5, 0.3))])
        self.assertIn("At tokens=2 the new kernel gives other results", found["says"])
        self.assertIn("0.5", found["says"])

    def test_the_words_are_the_ratio_and_the_results_and_no_word_of_a_series_or_an_exploration(self):
        for table in (TABLE, [row(1, 100.0, 100.0)], [row(1, 100.0, 40.0, new_error=None)]):
            found = self.judged(table)
            self.assertIsNone(OTHERS_WORDS.search(found["says"]), found["says"])
            self.assertIsNone(OTHERS_WORDS.search(kernel.markdown({**self.record(found)})), "the table")

    def record(self, judged: dict) -> dict:
        return {"name": "t", "slug": "s", "at": "2026-12-20T10:00:00+01:00", "program": {"path": "/p/bench.hip", "sha256": "ab" * 32}, "build": {"arch": "gfx1100", "seconds": 4.0},
                "axis": "tokens", "note": kernel.NOTE, "notes": [], "machine_state": None, **judged}

    def test_the_note_says_that_a_kernel_alone_is_no_speed_of_the_engine(self):
        self.assertIn("no speed of the engine", kernel.NOTE)
        text = kernel.markdown(self.record(self.judged(TABLE)))
        self.assertIn(kernel.NOTE, text)
        self.assertIn("same results", text)
        self.assertIn("| 4 |", text)


class KernelBase(PhasesBase):
    """A campaign, a fake machine with a ROCm directory (`opt/rocm/bin/hipcc` and `rocm_agent_enumerator`), a program of the user's, and `kernel._run` replaced: the compiler writes an
    executable where `-o` says, the program prints the lines of `self.printed`, and every call is kept in `self.calls`."""

    def setUp(self):
        super().setUp()
        self.rocm = os.path.join(self.root, "opt", "rocm")
        self.cfg = {**self.cfg, "rocm_path": self.rocm}  # the configuration of a real machine names its ROCm (`/opt/rocm` by default): here the fake one
        os.makedirs(os.path.join(self.rocm, "bin"))
        for tool in ("hipcc", "rocm_agent_enumerator"):
            with open(os.path.join(self.rocm, "bin", tool), "w", encoding="utf-8") as stream:
                stream.write("#!/bin/sh\n")
        self.program = os.path.join(self.work, "bench.hip")
        with open(self.program, "w", encoding="utf-8") as stream:
            stream.write('#include "kernbench.hpp"\nint main() { return 0; }\n')
        self.calls: list = []
        self.printed = lines(TABLE)
        self.errors = "kernbench: tokens=1\n"
        self.outputs = {"hipcc": (0, "", ""), "rocm_agent_enumerator": (0, "gfx1100\ngfx1036\n", ""), "bench": (0, None, None)}
        self.link_output = None  # what the second hipcc (the link, which has no `-c`) gives when it is not the first one's
        patch = mock.patch.object(kernel, "_run", side_effect=self.fake_run)
        patch.start()
        self.addCleanup(patch.stop)
        self.notes: list = []

    def fake_run(self, argv, timeout, env=None, merge=False):
        self.calls.append({"argv": list(argv), "env": env, "timeout": timeout, "merge": merge})
        name = os.path.basename(argv[0])
        code, out, err = self.outputs[name]
        if name == "hipcc" and "-c" not in argv and self.link_output is not None:
            code, out, err = self.link_output
        if name == "bench":
            out, err = self.printed if out is None else out, self.errors if err is None else err
        if code == 0 and name == "hipcc":
            target = argv[argv.index("-o") + 1]
            with open(target, "w", encoding="utf-8") as stream:
                stream.write("#!/bin/sh\n")
            os.chmod(target, 0o755)
        return code, (out + err if merge else out), ("" if merge else err)

    def ran(self, name: str) -> list:
        return [call for call in self.calls if os.path.basename(call["argv"][0]) == name]

    def directory(self, name: str = "bench") -> str:
        return os.path.join(self.c.dir, "kernels", name)

    def file(self, name: str, directory: str | None = None) -> str:
        with open(os.path.join(directory or self.directory(), name), encoding="utf-8") as stream:
            return stream.read()


class BuildTest(KernelBase):
    def build(self, program: str | None = None, links: tuple = (), cflags: tuple = (), directory: str | None = None) -> dict:
        directory = directory or os.path.join(self.work, "built")
        return kernel.build(program or self.program, directory, self.rocm, list(links), list(cflags), self.notes.append)

    def test_it_builds_with_the_hipcc_of_the_rocm_for_the_first_gpu_the_machine_names_in_two_steps(self):
        built = self.build()
        [compile_step, link_step] = [call["argv"] for call in self.ran("hipcc")]
        for argv in (compile_step, link_step):
            self.assertEqual(argv[0], os.path.join(self.rocm, "bin", "hipcc"))
            self.assertEqual([word for word in argv if word.startswith("--offload-arch")], ["--offload-arch=gfx1100"])
        objects = os.path.join(self.work, "built", "bench.o")
        self.assertIn("-I" + kernel.NATIVE, compile_step)
        self.assertEqual((compile_step[compile_step.index("-c") + 1], compile_step[compile_step.index("-o") + 1]), (self.program, objects))
        self.assertEqual(link_step[link_step.index("-o") + 1], os.path.join(self.work, "built", "bench"))
        self.assertIn(objects, link_step)
        self.assertNotIn(self.program, link_step)  # the link is given objects, never the source
        self.assertEqual((built["arch"], built["binary"], built["argv"]), ("gfx1100", os.path.join(self.work, "built", "bench"), [compile_step, link_step]))
        self.assertTrue(os.access(built["binary"], os.X_OK))

    def test_both_steps_are_told_where_rocm_is_when_the_environment_does_not_say(self):
        """hipcc finds `hip/hip_runtime.h` only with `ROCM_PATH`, and what systemd starts has none."""
        with mock.patch.dict(os.environ):
            os.environ.pop("ROCM_PATH", None)
            self.build()
            self.assertEqual([call["env"] for call in self.ran("hipcc")], [{**os.environ, "ROCM_PATH": self.rocm}] * 2)

    def test_the_gpu_is_the_first_the_enumerator_names_and_the_placeholder_is_not_one(self):
        self.outputs["rocm_agent_enumerator"] = (0, "gfx000\ngfx1100\n", "")
        self.assertEqual(self.build()["arch"], "gfx1100")

    def test_the_words_of_the_compiler_go_to_the_first_step_and_the_links_and_the_libraries_to_the_second_after_the_objects(self):
        archive = os.path.join(self.work, "libengine.a")
        open(archive, "w").close()
        self.build(links=(archive,), cflags=("-DSTRATA_USE_HIP=1", "-include", "/t/cuda_runtime.h", "-lhipblas", "-Wl,--as-needed", "-I/t/include"))
        [compile_step, link_step] = [call["argv"] for call in self.ran("hipcc")]
        self.assertLess(compile_step.index("-DSTRATA_USE_HIP=1"), compile_step.index(self.program))
        self.assertEqual(compile_step[compile_step.index("-include") + 1], "/t/cuda_runtime.h")
        self.assertLess(compile_step.index("-I/t/include"), compile_step.index(self.program))
        for word in ("-lhipblas", "-Wl,--as-needed", archive):
            self.assertNotIn(word, compile_step)
        for word in ("-DSTRATA_USE_HIP=1", "-I/t/include", "-include"):
            self.assertNotIn(word, link_step)
        self.assertLess(link_step.index(archive), link_step.index("-lhipblas"))
        self.assertLess(link_step.index(archive), link_step.index("-Wl,--as-needed"))
        self.assertLess(link_step.index("-lhipblas"), link_step.index("-o"))

    def test_a_shader_is_not_timed_here_and_the_refusal_names_what_times_it(self):
        shader = os.path.join(self.work, "mul_mat.comp")
        open(shader, "w").close()
        with self.assertRaisesRegex(kernel.KernelError, r"mul_mat\.comp.*test-backend-ops perf"):
            self.build(shader)
        self.assertEqual(self.calls, [])

    def test_any_other_kind_of_file_is_refused_with_the_kinds_that_are_built(self):
        other = os.path.join(self.work, "bench.py")
        open(other, "w").close()
        with self.assertRaisesRegex(kernel.KernelError, r"\.hip, \.cpp"):
            self.build(other)

    def test_a_program_or_a_link_that_is_not_there_is_refused_before_the_compiler_starts(self):
        with self.assertRaisesRegex(kernel.KernelError, "nope.hip"):
            self.build(os.path.join(self.work, "nope.hip"))
        with self.assertRaisesRegex(kernel.KernelError, "libnope.a"):
            self.build(links=(os.path.join(self.work, "libnope.a"),))
        self.assertEqual(self.calls, [])

    def test_a_rocm_with_no_hipcc_or_no_gpu_is_refused_and_says_which(self):
        os.unlink(os.path.join(self.rocm, "bin", "hipcc"))
        with self.assertRaisesRegex(kernel.KernelError, "no hipcc at %s" % re.escape(os.path.join(self.rocm, "bin", "hipcc"))):
            self.build()
        open(os.path.join(self.rocm, "bin", "hipcc"), "w").close()
        self.outputs["rocm_agent_enumerator"] = (0, "gfx000\n", "")
        with self.assertRaisesRegex(kernel.KernelError, "names no GPU"):
            self.build()

    def test_a_compiler_that_fails_is_an_error_with_its_last_lines_and_the_log_is_kept(self):
        self.outputs["hipcc"] = (1, "bench.hip:3:5: error: use of undeclared identifier 'oops'\n  oops();\n  ^\n1 error generated.\n", "")
        with self.assertRaisesRegex(kernel.KernelError, r"hipcc on bench\.hip failed \(exit code 1\).*1 error generated"):
            self.build()
        self.assertIn("undeclared identifier", self.file("build.log", os.path.join(self.work, "built")))
        self.assertFalse(os.path.exists(os.path.join(self.work, "built", "bench")))
        self.assertEqual(len(self.ran("hipcc")), 1, "the link is not tried after a compile that failed")

    def test_a_link_that_fails_is_an_error_that_says_it_is_the_link_and_the_log_holds_both_steps(self):
        self.outputs["hipcc"] = (0, "compile said this\n", "")
        self.link_output = (1, "ld.lld: error: undefined symbol: nc_oops\n", "")
        with self.assertRaisesRegex(kernel.KernelError, r"hipcc linking bench\.hip failed \(exit code 1\).*undefined symbol: nc_oops"):
            self.build()
        log = self.file("build.log", os.path.join(self.work, "built"))
        self.assertIn("compile said this", log)
        self.assertIn("undefined symbol", log)

    def test_the_compiler_output_is_one_text_of_both_streams_and_every_step_is_bounded(self):
        self.build()
        for call in self.ran("hipcc"):
            self.assertTrue(call["merge"])
            self.assertEqual(call["timeout"], kernel.BUILD_TIMEOUT_S)

    def test_the_build_says_what_it_is_building_for(self):
        self.build()
        self.assertTrue(any("bench.hip" in note and "gfx1100" in note for note in self.notes), self.notes)


class RunProgramTest(KernelBase):
    def timed(self, shapes: str | None = None) -> str:
        built = kernel.build(self.program, os.path.join(self.work, "built"), self.rocm, [], [], self.notes.append)
        return kernel.time_program(built["binary"], shapes, os.path.join(self.work, "built"), self.notes.append)

    def test_the_program_is_given_the_shapes_and_its_stdout_is_what_comes_back(self):
        self.assertEqual(self.timed("tokens=1,2,4"), self.printed)
        call = self.ran("bench")[0]
        self.assertEqual(call["argv"][1:], ["--shapes", "tokens=1,2,4"])
        self.assertEqual(self.ran("bench")[0]["argv"][0], os.path.join(self.work, "built", "bench"))

    def test_with_no_shapes_the_program_runs_with_its_own(self):
        self.timed()
        self.assertEqual(self.ran("bench")[0]["argv"][1:], [])

    def test_it_runs_on_the_first_gpu_unless_the_environment_says_another_and_inside_a_time_limit(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
            self.timed()
            self.assertEqual(self.ran("bench")[0]["env"]["HIP_VISIBLE_DEVICES"], "0")
            os.environ["HIP_VISIBLE_DEVICES"] = "1"
            self.timed()
        self.assertEqual(self.ran("bench")[1]["env"]["HIP_VISIBLE_DEVICES"], "1")
        self.assertEqual(self.ran("bench")[0]["timeout"], kernel.RUN_TIMEOUT_S)

    def test_the_standard_error_is_kept_in_the_log(self):
        self.timed()
        self.assertEqual(self.file("run.log", os.path.join(self.work, "built")), self.errors)

    def test_a_program_that_exits_with_a_code_is_an_error_with_its_last_line_of_standard_error(self):
        self.outputs["bench"] = (2, "", "kernbench: hipMalloc(...) failed at bench.hip:9: out of memory\n")
        with self.assertRaisesRegex(kernel.KernelError, r"bench exited with code 2: kernbench: hipMalloc\(\.\.\.\) failed.*out of memory"):
            self.timed()
        self.assertIn("out of memory", self.file("run.log", os.path.join(self.work, "built")))


class MeasureTest(KernelBase):
    def measure(self, **kwargs) -> dict:
        return kernel.measure(self.program, os.path.join(self.work, "m"), name="t", slug="t1", rocm=self.rocm, root=self.root, note=self.notes.append, **kwargs)

    def test_the_record_has_the_rows_the_threshold_the_build_and_the_program(self):
        found = self.measure(shapes="tokens=1,2,4,8,16")
        self.assertEqual((found["name"], found["slug"], found["axis"]), ("t", "t1", "tokens"))
        self.assertEqual([each["value"] for each in found["rows"]], [1, 2, 4, 8, 16])
        self.assertEqual(found["threshold"]["value"], 4)
        self.assertEqual(found["build"]["arch"], "gfx1100")
        self.assertEqual(found["program"]["path"], self.program)
        self.assertEqual(len(found["program"]["sha256"]), 64)
        self.assertEqual(found["program"]["kernbench_sha256"], kernel._sha256_of(os.path.join(kernel.NATIVE, "kernbench.hpp")))
        self.assertEqual(found["run"]["shapes"], "tokens=1,2,4,8,16")
        self.assertEqual(found["note"], kernel.NOTE)
        self.assertRegex(found["at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")
        self.assertNotIn("axis", found["rows"][0])

    def test_the_card_is_waited_for_before_the_program_starts_and_the_machine_state_is_kept(self):
        self.write_vram(20_000_000_000)  # an engine holds the card: nothing is run
        with self.assertRaisesRegex(kernel.KernelError, "card not free"):
            self.measure()
        self.assertEqual(self.ran("bench"), [])
        self.write_vram(700_000_000)
        found = self.measure()
        self.assertIn("gpu_power_cap_w", found["machine_state"])

    def test_a_machine_that_is_not_quiet_is_a_note_and_the_figures_are_kept(self):
        with mock.patch.object(series, "_wait_for_quiet", return_value={"ok": False, "why": ["cpu busy"]}):
            found = self.measure()
        self.assertTrue(any("not quiet" in note and "cpu busy" in note for note in found["notes"]), found["notes"])
        self.assertEqual(len(found["rows"]), 5)

    def test_a_hold_given_is_taken_for_the_run_only_and_after_the_build(self):
        order = []

        @contextlib.contextmanager
        def hold():
            order.append("hold in")
            yield
            order.append("hold out")

        self.fake_order = order
        original = self.fake_run

        def recording(argv, timeout, env=None, merge=False):
            order.append(os.path.basename(argv[0]))
            return original(argv, timeout, env, merge)

        with mock.patch.object(kernel, "_run", side_effect=recording):
            self.measure(hold=hold)
        self.assertEqual(order, ["rocm_agent_enumerator", "hipcc", "hipcc", "hold in", "bench", "hold out"])

    def test_a_program_that_prints_a_stray_line_is_an_error_and_nothing_is_kept_as_a_record(self):
        self.printed = "warming up\n" + lines(TABLE)
        with self.assertRaisesRegex(kernel.KernelError, "line 1 of what the program printed is not JSON: warming up"):
            self.measure()

    def test_the_words_of_the_record_are_no_word_of_a_series(self):
        found = self.measure()
        text = kernel.markdown(found) + found["says"] + json.dumps(found["threshold"])
        self.assertIsNone(OTHERS_WORDS.search(text), text)


class RunTest(KernelBase):
    """`kernel.run`, the job `kernel-run`: the campaign's directory, the hold of the GPU, the two files."""

    def run_job(self, name: str = "bench", **kwargs) -> dict:
        return kernel.run(self.c, self.cfg, self.program, name, kwargs.pop("shapes", None), kwargs.pop("links", []), kwargs.pop("cflags", []), root=self.root, note=self.notes.append)

    def test_it_writes_the_two_files_the_program_and_the_logs_into_the_kernels_directory(self):
        found = self.run_job("t1k", shapes="tokens=1,2,4,8,16")
        self.assertEqual(sorted(os.listdir(self.directory("t1k"))), ["KERNEL.json", "KERNEL.md", "bench", "bench.o", "build.log", "program.hip", "run.log"])
        with open(os.path.join(self.directory("t1k"), "KERNEL.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), json.loads(json.dumps(found)))
        self.assertEqual(self.file("program.hip", self.directory("t1k")), self.file("bench.hip", self.work))
        self.assertEqual((found["name"], found["slug"], found["threshold"]["value"]), ("t1k", "t1", 4))
        self.assertEqual(self.file("KERNEL.md", self.directory("t1k")), kernel.markdown(found))

    def test_the_gpu_is_held_for_the_program_and_not_for_the_build(self):
        order = []
        real = series.gpu_hold

        @contextlib.contextmanager
        def recording(campaign, config, reason, note, *rest):
            order.append(("hold in", reason))
            with real(campaign, config, reason, note, *rest) as rid:
                yield rid
            order.append(("hold out", reason))

        original = self.fake_run

        def seen(argv, timeout, env=None, merge=False):
            order.append((os.path.basename(argv[0]),))
            return original(argv, timeout, env, merge)

        with mock.patch.object(series, "gpu_hold", side_effect=recording), mock.patch.object(kernel, "_run", side_effect=seen):
            self.run_job("t1k")
        reason = "overgear kernel t1k of t1"
        self.assertEqual(order, [("rocm_agent_enumerator",), ("hipcc",), ("hipcc",), ("hold in", reason), ("bench",), ("hold out", reason)])

    def test_the_model_that_drives_the_command_is_refused_when_it_is_the_campaigns_own(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.own_id()}), self.assertRaisesRegex(Exception, "is this campaign's own model"):
            self.run_job("t1k")
        self.assertEqual(self.ran("bench"), [])

    def test_a_bench_that_is_done_is_not_run_again_and_takes_no_hold(self):
        first = self.run_job("t1k")
        self.calls.clear()
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            again = self.run_job("t1k")
        self.assertEqual(again, first)
        self.assertEqual(self.calls, [])
        self.assertTrue(any("done before" in note for note in self.notes), self.notes)

    def test_a_bench_that_was_killed_before_its_record_is_built_and_run_again(self):
        os.makedirs(self.directory("t1k"))
        with open(os.path.join(self.directory("t1k"), "run.log"), "w") as stream:
            stream.write("what the killed run left")
        found = self.run_job("t1k")
        self.assertEqual(len(found["rows"]), 5)
        self.assertEqual(self.file("run.log", self.directory("t1k")), self.errors)

    def test_a_program_that_fails_leaves_no_record_and_its_logs_stay(self):
        self.outputs["bench"] = (2, "", "kernbench: hipMemcpy(...) failed at bench.hip:40: invalid argument\n")
        with self.assertRaisesRegex(kernel.KernelError, "invalid argument"):
            self.run_job("t1k")
        self.assertFalse(os.path.exists(os.path.join(self.directory("t1k"), "KERNEL.json")))
        self.assertIn("invalid argument", self.file("run.log", self.directory("t1k")))

    def test_the_bench_is_in_the_journal_with_its_threshold(self):
        self.run_job("t1k")
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as stream:
            journal = stream.read()
        self.assertIn(" kernel\n", journal)
        self.assertIn("t1k", journal)
        self.assertIn("From tokens=4 up", journal)

    def test_the_rocm_is_the_configurations_when_it_names_one(self):
        elsewhere = os.path.join(self.work, "rocm-7")
        os.makedirs(os.path.join(elsewhere, "bin"))
        for tool in ("hipcc", "rocm_agent_enumerator"):
            open(os.path.join(elsewhere, "bin", tool), "w").close()
        with mock.patch.dict(self.cfg, {"rocm_path": elsewhere}):
            self.run_job("t1k")
        self.assertEqual(self.ran("hipcc")[0]["argv"][0], os.path.join(elsewhere, "bin", "hipcc"))


class CommandTest(KernelBase):
    def patch_jobs(self) -> list:
        started = []
        for patch in (mock.patch.object(jobs, "submit", side_effect=lambda dossier, argv: started.append((dossier.state["slug"], list(argv))) or "j1"),
                      mock.patch.object(jobs, "announce", side_effect=lambda dossier, job, command="wait": print("announced %s %s" % (dossier.state["slug"], job)))):
            patch.start()
            self.addCleanup(patch.stop)
        return started

    def command(self, *extra: str, program: str | None = None) -> tuple:
        with mock.patch("firemine.config.load", return_value=self.cfg):
            return self.cli("kernel", "t1", program or self.program, *extra, "--root", self.root)

    def test_it_submits_the_job_kernel_run_with_everything_it_needs(self):
        started = self.patch_jobs()
        archive = os.path.join(self.work, "libengine.a")
        open(archive, "w").close()
        code, out, err = self.command("--shapes", "tokens=8,1,4", "--link", archive, "--cflag=-I/t/include", "--cflag=-lhipblas", "--name", "experts")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(started, [("t1", ["kernel-run", "t1", self.program, "--name", "experts", "--shapes", "tokens=1,4,8", "--link", archive, "--cflag=-I/t/include", "--cflag=-lhipblas"])])
        self.assertIn("announced t1 j1", out)

    def test_with_no_options_the_job_gets_the_program_and_a_name_from_its_file(self):
        started = self.patch_jobs()
        self.assertEqual(self.command()[0], 0)
        self.assertEqual(started, [("t1", ["kernel-run", "t1", self.program, "--name", "bench"])])

    def test_a_name_that_is_not_asked_for_is_the_first_free_one_and_a_name_that_is_asked_for_must_be_free(self):
        started = self.patch_jobs()
        os.makedirs(self.directory("bench"))
        self.assertEqual(self.command()[0], 0)
        self.assertEqual(started[-1][1][4], "bench-2")
        os.makedirs(self.directory("bench-2"))
        self.assertEqual(self.command()[0], 0)
        self.assertEqual(started[-1][1][4], "bench-3")
        code, _, err = self.command("--name", "bench")
        self.assertEqual(code, 1)
        self.assertRegex(err, r"kernel 'bench' exists: .*give another name")
        self.assertEqual(len(started), 2)

    def refused(self, pattern: str, *extra: str, program: str | None = None) -> None:
        started = self.patch_jobs()
        code, out, err = self.command(*extra, program=program)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*%s" % pattern)
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(started, [])
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "kernels")))

    def test_a_shader_is_refused_before_anything_is_made_and_the_line_names_what_times_it(self):
        shader = os.path.join(self.work, "mul_mat_vec.comp")
        open(shader, "w").close()
        self.refused(r"mul_mat_vec\.comp is a shader.*test-backend-ops perf", program=shader)

    def test_a_program_that_is_not_there_and_a_link_that_is_not_there_are_refused(self):
        self.refused("nope.hip is not a file", program=os.path.join(self.work, "nope.hip"))
        self.refused("libnope.a is not a file", "--link", os.path.join(self.work, "libnope.a"))

    def test_shapes_that_are_not_shapes_and_a_name_that_is_not_a_directory_name_are_refused(self):
        self.refused(r"--shapes tokens=1,2,4", "--shapes", "tokens=0")
        self.refused("name", "--name", "../x")

    def test_a_rocm_without_hipcc_is_refused_before_the_job(self):
        os.unlink(os.path.join(self.rocm, "bin", "hipcc"))
        self.refused("no hipcc at")

    def test_the_model_that_drives_it_is_refused_when_it_is_the_campaigns_own(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.own_id()}):
            self.refused("is this campaign's own model")

    def test_an_unknown_campaign_is_refused(self):
        started = self.patch_jobs()
        code, _, err = self.cli("kernel", "nope", self.program, "--root", self.root)
        self.assertEqual(code, 1)
        self.assertRegex(err, "nope")
        self.assertEqual(started, [])

    def test_the_options_that_start_with_a_dash_are_given_with_an_equals_sign(self):
        self.patch_jobs()
        code, _, err = self.command("--cflag", "-DX")
        self.assertEqual(code, 2)
        self.assertIn("--cflag", err)

    def run_the_job(self, *extra: str) -> tuple:
        with mock.patch("firemine.config.load", return_value=self.cfg):
            return self.cli("kernel-run", "t1", self.program, "--name", "t1k", *extra, "--root", self.root)

    def test_the_job_prints_the_words_the_notes_and_the_file_and_exits_0(self):
        code, out, err = self.run_the_job("--shapes", "tokens=1,2,4,8,16")
        self.assertEqual((code, err), (0, ""))
        for words in ("kernel t1k: From tokens=4 up", "tokens=1: old 38 us, new 38.5 us, ratio 0.99, same results", "tokens=16: old 150 us, new 60 us, ratio 2.50, same results",
                      "no speed of the engine", os.path.join(self.directory("t1k"), "KERNEL.json")):
            self.assertIn(words, out)
        self.assertIsNone(OTHERS_WORDS.search(out), out)

    def test_the_name_of_the_job_is_required(self):
        code, _, err = self.cli("kernel-run", "t1", self.program, "--root", self.root)
        self.assertEqual(code, 2)
        self.assertIn("--name", err)

    def test_the_job_of_a_failed_program_exits_1_with_one_line(self):
        self.outputs["bench"] = (2, "", "kernbench: boom\n")
        code, out, err = self.run_the_job()
        self.assertEqual((code, out.count("\n") > 0), (1, True))
        self.assertRegex(err, r"^overgear: bench exited with code 2: kernbench: boom")


class CheckOfTest(unittest.TestCase):
    def test_a_family_with_a_recipe_gets_a_check_that_is_valid_and_needs_the_gpu(self):
        check = kernel.check_of("strata-nemochonk")
        self.assertEqual(checks.validate(check)["name"], "kernel-bench")
        self.assertTrue(check["gpu"])
        self.assertFalse(check.get("took_effect", False))
        self.assertEqual(check["sources"], ["overgear/native/kernbench.hpp", "overgear/native/kernbench-example.hip"])
        for source in check["sources"]:
            self.assertTrue(os.path.isfile(os.path.join(REPO, source)), source)
        self.assertEqual(check["env"], {"PYTHONPATH": "{repo}", "HIP_VISIBLE_DEVICES": "0"})

    def test_its_command_is_the_module_on_the_trees_bench_with_the_recipes_words(self):
        argv = kernel.check_of("strata-nemochonk")["argv"]
        self.assertEqual(argv[:6], ["python3", "-m", "overgear.kernel", "{tree}/overgear-kernbench/bench.hip", "--out", "{out}"])
        self.assertEqual(argv[argv.index("--link") + 1], "{build}/libnemochonk_core.a")
        self.assertIn("--cflag=-DSTRATA_USE_HIP=1", argv)
        self.assertIn("--cflag=-I{tree}/engine/src/nemochonk", argv)
        self.assertLess(argv.index("--cflag=-include"), argv.index("--cflag={tree}/engine/include/strata/hip_compat/cuda_runtime.h"))
        self.assertEqual(argv.count("--cflag=-include"), 1)
        self.assertNotIn("--rocm", argv)

    def test_the_rocm_of_the_configuration_is_given_when_it_names_one(self):
        argv = kernel.check_of("strata-nemochonk", "/opt/rocm-7")["argv"]
        self.assertEqual(argv[argv.index("--rocm") + 1], "/opt/rocm-7")

    def test_a_job_that_asks_for_a_faster_kernel_says_so_last(self):
        plain, asked = kernel.check_of("strata-nemochonk"), kernel.check_of("strata-nemochonk", faster=True)
        self.assertEqual(asked, {**plain, "argv": plain["argv"] + ["--faster"]})
        self.assertEqual(checks.validate(asked)["name"], "kernel-bench")

    def test_a_family_with_no_recipe_gets_none(self):
        for family in ("llama", "llama-next", "llama-fm", "strata", "strata-q4"):
            self.assertIsNone(kernel.check_of(family), family)
            self.assertFalse(kernel.has_bench(family))
        self.assertTrue(kernel.has_bench("strata-nemochonk"))

    def test_the_bench_file_is_the_one_the_task_names(self):
        self.assertEqual(kernel.BENCH_FILE, "overgear-kernbench/bench.hip")


class CheckMainTest(KernelBase):
    """`python3 -m overgear.kernel`: the check of a code job, inside the hold of the batch runner."""

    def main(self, *extra: str, program: str | None = None) -> tuple:
        out = io.StringIO()
        self.out_dir = os.path.join(self.work, "check.out")
        os.makedirs(self.out_dir, exist_ok=True)
        with contextlib.redirect_stdout(out), mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the check holds no GPU")), mock.patch.object(series, "hold_gpu", side_effect=AssertionError("the check holds no GPU")):
            code = kernel.check_main([program or self.program, "--out", self.out_dir, "--rocm", self.rocm, "--root", self.root, *extra])
        return code, out.getvalue()

    def test_no_bench_in_the_tree_passes_and_says_so_and_runs_nothing(self):
        missing = os.path.join(self.work, "tree", "overgear-kernbench", "bench.hip")
        code, out = self.main(program=missing)
        self.assertEqual(code, 0)
        self.assertIn("no kernel bench at %s: the change is no kernel, or it has no bench; nothing was timed" % missing, out)
        self.assertEqual(self.calls, [])

    def test_a_bench_that_ran_with_the_same_results_passes_and_leaves_the_two_files_in_out(self):
        code, out = self.main()
        self.assertEqual(code, 0)
        self.assertEqual(sorted(os.listdir(self.out_dir)), ["KERNEL.json", "KERNEL.md", "bench", "bench.o", "build.log", "run.log"])
        with open(os.path.join(self.out_dir, "KERNEL.json"), encoding="utf-8") as stream:
            record = json.load(stream)
        self.assertEqual((record["name"], record["slug"], record["threshold"]["value"]), ("kernel-bench", None, 4))
        for words in ("| 4 |", "From tokens=4 up", "no speed of the engine", "file: " + os.path.join(self.out_dir, "KERNEL.json")):
            self.assertIn(words, out)
        self.assertIsNone(OTHERS_WORDS.search(out), out)

    def test_a_kernel_that_is_not_faster_fails_when_it_was_asked(self):
        for new, error, asked, plain in ((98.0, (4e-7, 3e-6), 1, 0), (95.0, (4e-7, 3e-6), 0, 0), (95.0, (0.5, 0.3), 1, 1)):
            with self.subTest(new=new, error=error):
                self.printed = lines([row(1, 100.0, 120.0), row(2, 100.0, new, new_error=error)])  # one shape is enough
                code, out = self.main("--faster")
                self.assertEqual((code, self.main()[0]), (asked, plain))
                self.assertEqual("no shape where the new kernel takes 3 % less time than the old one" in out, new == 98.0)

    def test_no_bench_still_passes(self):
        self.assertEqual(self.main("--faster", program=os.path.join(self.work, "none.hip"))[0], 0)

    def test_a_time_is_not_judged_when_it_was_not_asked(self):
        self.printed = lines([row(1, 100.0, 120.0), row(2, 100.0, 130.0)])  # the new kernel takes longer everywhere: still a pass
        code, out = self.main()
        self.assertEqual(code, 0)
        self.assertIn("at none of the 2 shapes", out)

    def test_other_results_fail_it_and_the_sentence_names_the_shape(self):
        self.printed = lines([row(1, 100.0, 40.0), row(2, 100.0, 40.0, new_error=(0.5, 0.3))])
        code, out = self.main()
        self.assertEqual(code, 1)
        self.assertIn("At tokens=2 the new kernel gives other results", out)

    def test_a_wrong_bench_fails_it_with_its_record_and_a_reference_of_all_zeros_is_no_crash(self):
        self.printed = lines([row(1, 100.0, 40.0, old_error=(1e-3, 1.0), new_error=(0.0, 0.0), ref_max=0.0), row(2, 100.0, 40.0)])
        code, out = self.main()
        self.assertEqual(code, 1)
        self.assertIn("At tokens=1 the bench is wrong", out)
        self.assertIn("| a wrong bench |", out)
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, "KERNEL.json")))

    def test_a_build_that_fails_is_exit_2_with_the_compilers_words(self):
        self.outputs["hipcc"] = (1, "bench.hip:7:3: error: no member named 'oops'\n1 error generated.\n", "")
        code, out = self.main()
        self.assertEqual(code, 2)
        self.assertRegex(out, r"(?m)^kernel bench: hipcc on bench\.hip failed \(exit code 1\).*1 error generated")
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, "KERNEL.json")))

    def test_a_program_that_fails_is_exit_2(self):
        self.outputs["bench"] = (2, "", "kernbench: boom\n")
        code, out = self.main()
        self.assertEqual(code, 2)
        self.assertIn("kernel bench: bench exited with code 2: kernbench: boom", out)

    def test_the_recipes_words_reach_the_compiler_and_the_shapes_the_program(self):
        archive = os.path.join(self.work, "libengine.a")
        open(archive, "w").close()
        self.main("--link", archive, "--cflag=-I/t/include", "--cflag=-lhipblas", "--shapes", "tokens=2,1")
        [compile_step, link_step] = [call["argv"] for call in self.ran("hipcc")]
        self.assertIn("-I/t/include", compile_step)
        self.assertLess(link_step.index(archive), link_step.index("-lhipblas"))
        self.assertEqual(self.ran("bench")[0]["argv"][1:], ["--shapes", "tokens=1,2"])

    def test_the_card_must_be_free_even_here(self):
        self.write_vram(20_000_000_000)
        code, out = self.main()
        self.assertEqual(code, 2)
        self.assertIn("card not free", out)


class DocsTest(KernelBase):
    """The documents say what the code does."""

    def record(self) -> dict:
        return kernel.measure(self.program, os.path.join(self.work, "m"), name="t", slug="t1", rocm=self.rocm, root=self.root, note=self.notes.append, shapes="tokens=1,2,4,8,16")

    def test_every_key_of_a_record_and_of_a_row_is_in_the_reference(self):
        record = self.record()
        text = flat(section("REFERENCE.md", "Files of a kernel bench"))
        for key in (*record, *record["rows"][0], *record["build"], *record["run"], *record["program"], *record["threshold"], *record["rows"][0]["old"], *record["rows"][0]["old_error"]):
            self.assertTrue("`%s`" % key in text or '"%s"' % key in text, key)  # a key is in backticks, or in the braces of an object that the line shows

    def test_the_line_of_a_shape_names_every_key_that_the_header_prints(self):
        text = flat(section("REFERENCE.md", "The line of a shape"))
        for key in ("shape", "old", "new", "median_us", "min_us", "max_us", "spread", "runs", "inner", "tflops", "gbps", "old_error", "new_error", "max_abs", "max_rel", "between", "identical",
                    "ref_max", "tolerance"):
            self.assertIn("`%s`" % key, text, key)
        for option in ("--shapes", "--runs", "--warmup", "--inner", "--seed", "--set"):
            self.assertIn("`%s " % option, text, option)

    def test_the_numbers_of_the_documents_are_the_codes(self):
        reference = flat(section("REFERENCE.md", "overgear kernel-run"))
        for fact in ("%d s" % kernel.BUILD_TIMEOUT_S, "%d s" % kernel.RUN_TIMEOUT_S, "%d %%" % kernel.MIN_GAIN_PERCENT, "%d %% of the old one's" % (100 - kernel.MIN_GAIN_PERCENT), "twice",
                     "`overgear.kernel.NOTE`", "`overgear.kernel.RUN_TIMEOUT_S`"):
            self.assertIn(fact, reference)
        self.assertEqual(kernel.ERROR_FACTOR, 2)
        header = slurp("kernbench.hpp")
        self.assertIn("runs_ = 15, warmup_ = 3, inner_ = 8", header)
        files = flat(section("REFERENCE.md", "The line of a shape"))
        self.assertIn("3 samples of each are warm-up and 15 are timed", files)

    def test_every_command_the_documents_name_for_the_bench_exists_and_the_vulkan_way_is_said(self):
        cli.build_parser()
        text = flat(section("REFERENCE.md", "overgear kernel"))
        for command in re.findall(r"scripts/overgear (kernel[\w-]*)", doc("REFERENCE.md") + doc("PROCEDURE.md") + doc("README.md")):
            self.assertIn(command, cli.COMMANDS)
        for words in ("test-backend-ops perf", "scripts/build-llama.sh --tests", "backend-ops-pinned-cases", "overgear/families/llama-vulkan.json", "`overgear exact` compares", "is a shader"):
            self.assertIn(words, text)

    def test_the_recipe_the_reference_names_is_the_codes(self):
        text = flat(section("REFERENCE.md", "The kernel bench of a code job"))
        for words in ("`kernel-bench`", "overgear-kernbench/bench.hip", "python3 -m overgear.kernel", "overgear.kernel.ENGINE_BENCH", "<job>/checks/kernel-bench/", "strata-nemochonk", "exit code 0", "2 when it cannot"):
            self.assertIn(words, text)
        self.assertIn(kernel.BENCH_FILE, text)
        self.assertIn(kernel.CHECK_NAME, text)
        self.assertEqual(sorted(kernel.ENGINE_BENCH), ["strata-nemochonk"])

    def test_the_documents_and_the_task_say_that_a_wrong_bench_fails_the_check_and_the_two_limits(self):
        far, cap = "%d %%" % round(100 * kernel.OLD_FAR), "%d %%" % round(100 * kernel.TOLERANCE_CAP)
        self.assertEqual((far, cap), ("10 %", "1 %"))
        run = flat(section("REFERENCE.md", "overgear kernel-run"))
        for words in ("`a wrong bench`", far, cap, "`overgear.kernel.OLD_FAR`", "`overgear.kernel.TOLERANCE_CAP`", "all zeros"):
            self.assertIn(words, run)
        self.assertIn("`a wrong bench`", flat(section("REFERENCE.md", "Files of a kernel bench")))
        self.assertIn("1 when one has other results or is a wrong bench", flat(section("REFERENCE.md", "The kernel bench of a code job")))
        self.assertIn("a wrong bench", flat(section("PROCEDURE.md", "Timing one kernel alone")))
        self.assertIn("a wrong bench", flat(doc("RULES.md")))
        # the section of the task that the driver of a patch job reads before it writes the bench
        note = " ".join(code._bench_note({"id": "c1", "checks": [kernel.check_of("strata-nemochonk")], "tree": {"dest": "/t/tree"}}).split())
        for words in ("a wrong bench", far, cap, "other results"):
            self.assertIn(words, note)


class WrongBenchTest(unittest.TestCase):
    """2026-12-21: a bench whose copy of the old kernel was 23,000 away from a reference whose largest value was 39,000 let the new kernel be called the same, because it was nearer
    than twice that. An old kernel a tenth of the largest |reference| away, or whose distance is not finite, is a wrong bench: nothing is judged, the check fails and the sentence says
    why. An old kernel exactly on the reference is never far, even when the reference is all zeros."""

    def judged(self, rows: list) -> dict:
        return kernel.judge(kernel.parse_rows(lines(rows)))

    def test_an_old_kernel_far_from_the_reference_is_a_wrong_bench(self):
        found = self.judged([row(1, 135.8, 93.6, old_error=(23156.0, 44.5), new_error=(68.7, 0.72), ref_max=39003.7, tolerance=0.03),
                             row(2, 155.3, 131.8, old_error=(1.0, 1e-3), new_error=(1.1, 1e-3), ref_max=39003.7, tolerance=0.03)])
        self.assertEqual([each["results"] for each in found["rows"]], [kernel.WRONG, kernel.SAME])
        self.assertFalse(found["rows"][0]["counts"])
        self.assertIn("At tokens=1 the bench is wrong", found["says"])
        self.assertIn("59 %", found["says"])

    def test_an_old_kernel_within_a_tenth_is_judged_as_before(self):
        found = self.judged([row(1, 100.0, 40.0, old_error=(1.1, 1e-3), new_error=(2.0, 2e-3), ref_max=12.0, tolerance=1e-5)])
        self.assertEqual(found["rows"][0]["results"], kernel.SAME)

    def test_an_old_kernel_whose_distance_is_not_finite_is_a_wrong_bench(self):
        for new_error in ((1e-7, 1e-7), (0.5, 1e-7), None):
            with self.subTest(new_error=new_error):
                found = self.judged([row(1, 100.0, 40.0, old_error=None, new_error=new_error)])
                self.assertEqual(found["rows"][0]["results"], kernel.WRONG)
                self.assertFalse(found["rows"][0]["counts"])
                self.assertIn("At tokens=1 the bench is wrong: its old kernel's distance from the reference is not finite", found["says"])

    def test_a_reference_of_all_zeros_with_both_kernels_exact_is_the_same_results(self):
        found = self.judged([row(1, 100.0, 40.0, old_error=(0.0, 0.0), new_error=(0.0, 0.0), ref_max=0.0), row(2, 100.0, 40.0)])
        self.assertEqual([each["results"] for each in found["rows"]], [kernel.SAME, kernel.SAME])
        self.assertEqual(found["threshold"]["value"], 1)

    def test_on_a_reference_of_all_zeros_an_old_kernel_off_it_is_a_wrong_bench_and_a_new_one_off_it_other_results(self):
        found = self.judged([row(1, 100.0, 40.0, old_error=(1e-3, 1.0), new_error=(0.0, 0.0), ref_max=0.0),
                             row(2, 100.0, 40.0, old_error=(0.0, 0.0), new_error=(1e-6, 1.0), ref_max=0.0)])
        self.assertEqual([each["results"] for each in found["rows"]], [kernel.WRONG, kernel.OTHER])
        self.assertIn("At tokens=1 the bench is wrong: its old kernel is 0.001 from a reference that is all zeros", found["says"])
        self.assertIn("At tokens=2 the new kernel gives other results", found["says"])

    def test_a_tolerance_counts_for_at_most_1_percent_of_the_largest_value_and_the_real_benches_keep_their_words(self):
        # (old max_abs, new max_abs, ref_max, tolerance, the word). The first three are rows of the benches of 2026-12-21 (lab code jobs c23 and c24, and the campaign's example1).
        cases = [(7.9894854, 7.9894854, 3292.57434, 0.1, kernel.SAME),  # c23: its tolerance of 10 % counts as 1 %, still far above twice the old kernel's 8
                 (1.6159907e-05, 1.93437097e-06, 9.93457046, 1e-5, kernel.SAME),  # example1
                 (23156.6605, 68.7388098, 39003.7015, 0.03, kernel.WRONG),  # c24: its copy of the old kernel was 59 % of the largest value away
                 (1.0, 23000.0, 39003.7, 0.6, kernel.OTHER),  # 59 % off: a tolerance of 60 % does not make it the same
                 (1.0, 390.0, 39003.7, 0.6, kernel.SAME), (1.0, 391.0, 39003.7, 0.6, kernel.OTHER),  # 1 % of 39003.7 is 390.04
                 (1.0, 200.0, 39003.7, 0.005, kernel.OTHER)]  # a tolerance under 1 % is the bench's own
        for old, new, ref_max, tolerance, wanted in cases:
            with self.subTest(old=old, new=new, tolerance=tolerance):
                found = self.judged([row(1, 100.0, 40.0, old_error=(old, 1e-3), new_error=(new, 1e-3), ref_max=ref_max, tolerance=tolerance)])
                self.assertEqual(found["rows"][0]["results"], wanted)
        found = self.judged([row(1, 100.0, 40.0, old_error=(1.0, 1e-3), new_error=(23000.0, 1e-3), ref_max=39003.7, tolerance=0.6)])
        self.assertIn("the most it may have is 390 (the tolerance of a bench counts for 1 % of the largest |reference| at most, and this one says 0.6)", found["says"])


if __name__ == "__main__":
    unittest.main()
