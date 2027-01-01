"""`engines/strata/bench/ctest_cover.py`: the parity check of the `strata-q4` family, which runs the tests that cover a change.

It was `ctest -R <four programs>` whatever the change was, and c19 (the one job of the night of 2026-12-13 that was adopted) passed it with 31 tests that do not read the
router it changed. Here a build directory is written by hand as CMake's Makefile generator writes it (a `CTestTestfile.cmake` with the tests, a `build.make` for each program
that names its sources), the programs are shell scripts, and `ctest` is the real one: what is tested is the choice of the tests, what the program prints and its exit code."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

from .coverprog import ctest_cover as cover

ROUTER = "engine/src/kernels/cuda/router_top10.cu"
GDN = "engine/src/kernels/cuda/native_gdn.cu"
VERIFY = "engine/src/core/verify.cpp"
SOURCES = {
    ROUTER: "// router_top10 and its variant\nnamespace strata::kernels {\nvoid router_top10(const float* logits, int n) {\n  for (;;) {}\n}\n"
            "__global__ void __launch_bounds__(128, 2)\nrouter_top10_kernel(const float* x) { }\nstatic void helper_one(int x) { }\n}\n",
    GDN: "namespace strata::kernels {\nvoid native_gdn_step(int a) { }\n}\n",
    VERIFY: "void moe_route_window(int n) {\n  if (n) { }\n}\n",
    "engine/src/kernels/route_window_parity.cpp": '#include "strata/kernels/router_top10.hpp"\n// not about gdn_step\nint main() {\n'
                                                  '  strata::kernels::bf16_gemv_fp32_mmvf_cols(1);\n  strata::kernels::router_top10(0, 1);\n  return 0;\n}\n',
    "engine/src/kernels/router_top10_parity.cpp": "int main() { router_top10(0, 2); return 0; }\n",
    "engine/src/kernels/gdn_parity.cpp": "int main() { gdn_step(0); return 0; }\n",
    "engine/src/kernels/unrelated_parity.cpp": "int main() { return 0; }\n",
    "engine/src/kernels/cuda/bf16.cu": "namespace strata::kernels {\nvoid bf16_gemv_fp32_mmvf_cols(int n) { }\n}\n",
}
# test name -> (program, its sources); all run `echo` and exit with the code in <build>/<program>.code
TESTS = {"gdn_parity": ("gdn_parity", ["engine/src/kernels/gdn_parity.cpp"]),
         "route_window_parity": ("route_window_parity", ["engine/src/kernels/route_window_parity.cpp"]),
         "router_top10_parity": ("router_top10_parity", ["engine/src/kernels/router_top10_parity.cpp"]),
         "unrelated_parity": ("unrelated_parity", ["engine/src/kernels/unrelated_parity.cpp"])}


class CoverBase(unittest.TestCase):
    def setUp(self):
        if shutil.which("ctest") is None:
            self.skipTest("no ctest on this machine")
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = os.path.realpath(scratch.name)
        self.tree = os.path.join(self.work, "tree")
        self.build = os.path.join(self.work, "build")
        self.base = os.path.join(self.work, "base-build")
        for name, text in SOURCES.items():
            self.write(os.path.join(self.tree, name), text)
        self.make_build(self.build)
        self.make_build(self.base)

    def write(self, path: str, text: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def make_build(self, build: str, tests=None, built=True, extra: str = "", exits=None) -> None:
        """A build directory: the tests (`TESTS`, or `tests`), each program a shell script that exits with `exits[name]` (0), its `build.make` naming its sources."""
        shutil.rmtree(build, ignore_errors=True)
        lines = []
        for name, (program, sources) in (tests or TESTS).items():
            path = os.path.join(build, program)
            lines.append('add_test("%s" "%s")' % (name, path))
            if built:
                self.write(path, "#!/bin/sh\necho %s ran\nexit %d\n" % (name, (exits or {}).get(name, 0)))
                os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
            rules = "".join("CMakeFiles/%s.dir/%s.o: /nowhere/flags.make\nCMakeFiles/%s.dir/%s.o: %s\nCMakeFiles/%s.dir/%s.o: other\n"
                            % (program, source, program, source, os.path.join(self.tree, source), program, source) for source in sources)
            self.write(os.path.join(build, "CMakeFiles", program + ".dir", "build.make"), rules)
        self.write(os.path.join(build, "CTestTestfile.cmake"), "# generated\n" + "\n".join(lines) + "\n" + extra)

    def diff_of(self, *paths: str) -> str:
        return "".join("diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -1 +1 @@\n-old\n+new\n" % (path, path, path, path) for path in paths)

    def run_cover(self, diff: str = "", kernels=(), build: str | None = None, base: str | None = None, *flags: str) -> tuple[int, str, str]:
        diff_file, kernels_file = os.path.join(self.work, "change.diff"), os.path.join(self.work, "kernels.txt")
        self.write(diff_file, diff)
        self.write(kernels_file, "".join(name + "\n" for name in kernels))
        argv = ["--build", build or self.build, "--tree", self.tree, "--diff", diff_file, "--kernels", kernels_file, *flags]
        if base:
            argv += ["--base-build", base]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = cover.main(argv)
        return status, out.getvalue(), err.getvalue()

    def ran(self, out: str) -> list[str]:
        return sorted(line.split()[1] for line in out.splitlines() if line.startswith("ran: "))


class ReadingTest(unittest.TestCase):
    def test_the_tests_of_a_build_are_read_from_its_generated_files_with_their_subdirectories(self):
        with tempfile.TemporaryDirectory() as work:
            top = os.path.join(work, "CTestTestfile.cmake")
            with open(top, "w", encoding="utf-8") as handle:
                handle.write('# top\nadd_test("a_parity" "%s/a_parity" "--selftest")\nset_tests_properties("a_parity" PROPERTIES  TIMEOUT "5")\n'
                             'add_test("note" "/usr/bin/cmake" "-E" "echo" "SKIPPED: needs \\"a model\\"")\nsubdirs("src/sub")\n' % work)
            os.makedirs(os.path.join(work, "src", "sub"))
            with open(os.path.join(work, "src", "sub", "CTestTestfile.cmake"), "w", encoding="utf-8") as handle:
                handle.write('add_test("deep_parity" "%s/src/sub/deep_parity")\n' % work)
            found = cover.read_tests(work)
        self.assertEqual(sorted(found), ["a_parity", "deep_parity", "note"])
        self.assertEqual(found["a_parity"], [work + "/a_parity", "--selftest"])
        self.assertEqual(found["note"][-1], 'SKIPPED: needs "a model"')
        self.assertEqual(cover.target_of(found["deep_parity"]), "deep_parity")
        self.assertEqual(cover.target_of(found["note"]), "cmake")

    def test_a_stub_test_that_only_says_skipped_is_neither_a_candidate_nor_a_pass(self):
        self.assertTrue(cover.is_stub(["/usr/bin/cmake", "-E", "echo", "SKIPPED: native_dense_parity needs a model file"]))
        self.assertFalse(cover.is_stub(["/usr/bin/cmake", "--build", "x"]))
        self.assertFalse(cover.is_stub(["/b/gdn_parity", "-E", "echo"]))

    def test_a_build_without_tests_is_an_error(self):
        with tempfile.TemporaryDirectory() as work, self.assertRaisesRegex(cover.CoverError, "has no tests"):
            cover.read_tests(work)

    def test_the_sources_of_a_program_are_the_lines_of_its_build_make_that_name_a_source(self):
        with tempfile.TemporaryDirectory() as work:
            directory = os.path.join(work, "src", "x", "CMakeFiles", "gdn_parity.dir")
            os.makedirs(directory)
            with open(os.path.join(directory, "build.make"), "w", encoding="utf-8") as handle:
                handle.write("CMakeFiles/gdn_parity.dir/src/kernels/gdn_parity.cpp.o: CMakeFiles/gdn_parity.dir/flags.make\n"
                             "CMakeFiles/gdn_parity.dir/src/kernels/gdn_parity.cpp.o: /t/engine/src/kernels/gdn_parity.cpp\n"
                             "CMakeFiles/gdn_parity.dir/src/kernels/gdn_parity.cpp.o: CMakeFiles/gdn_parity.dir/compiler_depend.ts\n"
                             "\tccache /usr/bin/c++ -o CMakeFiles/gdn_parity.dir/src/kernels/gdn_parity.cpp.o -c /t/engine/src/kernels/gdn_parity.cpp\n")
            self.assertEqual(cover.target_sources(work), {"gdn_parity": ["/t/engine/src/kernels/gdn_parity.cpp"]})

    def test_the_names_a_source_defines_for_others_to_call(self):
        text = ('// void commented_out(int) { }\nnamespace strata { namespace kernels {\n'
                'void native_gdn_step(int a) { if (a) { return; } }\n'
                '__global__ void __launch_bounds__(128, 2)\nnative_gdn_kernel(const float* x) { }\n'
                'static void internal_helper(int x) { }\n'
                'namespace {\nvoid anonymous_helper(int x) { }\n}\n'
                'struct Holder { void method_inside(int x) { } };\n'
                'template <typename T> T templated_thing(T x) { return x; }\n'
                'void step(int) { }\nvoid a_b(int) { }\n'
                'const char* text = "void in_a_string(int) { }";\n'
                '#define MACRO(x) { x; }\n'
                'extern "C" void c_entry_point(int a) { }\n'
                '} }\nvoid after_namespaces(int a) { }\n')
        self.assertEqual(cover.defined_functions(text), {"native_gdn_step", "native_gdn_kernel", "templated_thing", "c_entry_point", "after_namespaces"})

    def test_a_name_is_mentioned_as_a_word_and_not_as_a_part_of_one(self):
        self.assertEqual(cover.mentioned("x = router_top10(a); router_top10_variant(b);", ["router_top10", "router_top10_variant", "top10", "router"]),
                         ["router_top10", "router_top10_variant"])

    def test_the_changed_files_are_the_new_paths_of_the_diff(self):
        diff = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-x\n+y\ndiff --git a/old b/new\nsimilarity index 90%\nrename from old\nrename to new\n"
        self.assertEqual(cover.changed_files(diff), ["a", "new"])
        self.assertEqual(cover.changed_files(""), [])


class ChoiceTest(CoverBase):
    def test_what_runs_for_a_kernel_file_is_the_floor_and_the_tests_that_mention_what_it_defines(self):
        """The headline of the finding: a change to the router's kernels gets `route_window_parity` and `router_top10_parity`, which read it, besides the floor."""
        status, out, err = self.run_cover(self.diff_of(ROUTER))
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(self.ran(out), ["gdn_parity", "route_window_parity", "router_top10_parity"])  # not unrelated_parity: it mentions nothing
        self.assertIn("covers: %s <- " % ROUTER, out)
        self.assertIn("parity: 3 tests passed", out)
        self.assertIn("ran: route_window_parity (mentions router_top10)", out)
        self.assertIn("ran: gdn_parity (always)", out)

    def test_a_change_that_a_session_names_a_kernel_of_runs_the_tests_that_mention_it(self):
        """c19: it changed `verify.cpp`, where the batched router is switched on; the proof it cited is `route_window_parity`, which no file of its diff names."""
        status, out, _err = self.run_cover(self.diff_of(VERIFY), kernels=["router_top10", "bf16_gemv_fp32_mmvf_cols"])
        self.assertEqual(status, 0, out)
        self.assertEqual(self.ran(out), ["gdn_parity", "route_window_parity", "router_top10_parity"])
        self.assertIn("covers: router_top10 <- ", out)
        self.assertIn("covers: bf16_gemv_fp32_mmvf_cols <- route_window_parity", out)
        # Without the line the check can only run the floor: host code names no kernel.
        status, out, _err = self.run_cover(self.diff_of(VERIFY))
        self.assertEqual((status, self.ran(out)), (0, ["gdn_parity"]))

    def test_a_kernel_no_test_that_ran_mentions_fails_the_check(self):
        status, out, _err = self.run_cover(self.diff_of(VERIFY), kernels=["moe_route_window"])
        self.assertEqual(status, 1)
        self.assertIn("PROBLEM: no parity test that ran mentions the kernel moe_route_window, which the session named", out)
        self.assertIn("a test that does not exist cannot pass", out)

    def test_a_device_file_that_no_test_that_ran_mentions_fails_the_check(self):
        status, out, _err = self.run_cover(self.diff_of(GDN))
        self.assertEqual(status, 1)
        self.assertIn("PROBLEM: no parity test that ran mentions anything that %s defines (native_gdn_step)" % GDN, out)
        self.assertIn("parity: 1 tests passed", out)  # what ran passed; the change is not tested

    def test_a_name_that_is_no_word_of_the_tree_is_refused(self):
        status, out, _err = self.run_cover(self.diff_of(VERIFY), kernels=["invented_kernel", "router_top10"])
        self.assertEqual(status, 1)
        self.assertIn("PROBLEM: the session names invented_kernel, which is no word of the sources of the tree", out)
        self.assertNotIn("names router_top10", out)

    def test_a_change_of_a_parity_program_runs_that_program(self):
        status, out, _err = self.run_cover(self.diff_of("engine/src/kernels/unrelated_parity.cpp"))
        self.assertEqual(status, 0, out)
        self.assertEqual(self.ran(out), ["gdn_parity", "unrelated_parity"])
        self.assertIn("ran: unrelated_parity (its program is changed)", out)

    def test_a_selected_test_that_fails_or_is_skipped_fails_the_check(self):
        for label, exits, word in (("fails", {"route_window_parity": 1}, "Failed"), ("is skipped", {"route_window_parity": 77}, "Skipped")):
            with self.subTest(label):
                skip = 'set_tests_properties("route_window_parity" PROPERTIES  SKIP_RETURN_CODE "77")\n'
                self.make_build(self.build, extra=skip, exits=exits)
                status, out, _err = self.run_cover(self.diff_of(ROUTER))
                self.assertEqual(status, 1, out)
                self.assertIn("PROBLEM: route_window_parity did not pass (mentions router_top10): ***%s" % word, out)
                self.assertNotIn("ran: route_window_parity", out)

    def test_a_stub_that_the_build_registers_for_a_missing_model_is_not_run_or_counted(self):
        stub = 'add_test("native_dense_parity" "/usr/bin/cmake" "-E" "echo" "SKIPPED: native_dense_parity needs a model file")\n'
        self.make_build(self.build, extra=stub)
        status, out, _err = self.run_cover(self.diff_of(ROUTER))
        self.assertEqual(status, 0, out)
        self.assertNotIn("native_dense_parity", out)
        self.assertIn("parity: 3 tests passed", out)

    def test_no_test_selected_is_no_pass(self):
        status, out, _err = self.run_cover(self.diff_of(VERIFY), (), None, None, "--always", "^$")  # no floor, and a host file that names nothing
        self.assertEqual(status, 1)
        self.assertIn("PROBLEM: no parity test is selected", out)


class BaseRunTest(CoverBase):
    def test_the_unchanged_base_runs_the_floor_and_every_candidate_that_is_built_and_records_them(self):
        self.make_build(self.base, exits={"unrelated_parity": 1})
        status, out, _err = self.run_cover("", build=self.base)
        self.assertEqual(status, 0, out)
        self.assertEqual(self.ran(out), ["gdn_parity", "route_window_parity", "router_top10_parity"])
        self.assertIn("excluded: unrelated_parity (***Failed) on the unchanged base: it is no test for a change", out)
        self.assertIn("parity: 3 tests passed", out)
        with open(os.path.join(self.base, cover.RECORD), encoding="utf-8") as stream:
            record = json.load(stream)
        self.assertEqual(record, {"all": sorted(TESTS), "ran": sorted(TESTS), "passed": ["gdn_parity", "route_window_parity", "router_top10_parity"]})

    def test_a_floor_test_that_fails_on_the_base_fails_the_check_that_is_what_refuses_the_job_before_the_brain_is_loaded(self):
        self.make_build(self.base, exits={"gdn_parity": 1})
        status, out, _err = self.run_cover("", build=self.base)
        self.assertEqual(status, 1)
        self.assertIn("PROBLEM: gdn_parity did not pass (always)", out)

    def test_the_base_does_not_run_a_program_that_is_not_built_and_does_not_build_it(self):
        self.make_build(self.base, built=False)
        for name in ("gdn_parity",):  # the floor is built by the build script
            program = os.path.join(self.base, TESTS[name][0])
            self.write(program, "#!/bin/sh\nexit 0\n")
            os.chmod(program, 0o755)
        with mock.patch.object(cover, "build_missing", wraps=cover.build_missing) as building, mock.patch.object(subprocess, "run", wraps=subprocess.run) as ran:
            status, out, _err = self.run_cover("", build=self.base)
        self.assertEqual((status, self.ran(out)), (0, ["gdn_parity"]))
        self.assertEqual([call.args[0][0] for call in ran.call_args_list], ["ctest"])  # no cmake: building every parity program of the engine is not the base's job
        with open(os.path.join(self.base, cover.RECORD), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream)["ran"], ["gdn_parity"])

    def test_a_variant_leaves_out_what_failed_on_the_base_and_runs_what_is_new(self):
        self.make_build(self.base, exits={"route_window_parity": 1})
        self.run_cover("", build=self.base)  # the base's run: route_window_parity fails there and is excluded
        self.make_build(self.build, exits={"route_window_parity": 1})
        status, out, _err = self.run_cover(self.diff_of(ROUTER), base=self.base)
        self.assertEqual(status, 0, out)
        self.assertIn("excluded: route_window_parity does not pass on the unchanged base", out)
        self.assertEqual(self.ran(out), ["gdn_parity", "router_top10_parity"])
        # A test the change adds is not in the base's list: it must pass.
        added = dict(TESTS, new_parity=("new_parity", ["engine/src/kernels/new_parity.cpp"]))
        self.write(os.path.join(self.tree, "engine/src/kernels/new_parity.cpp"), "int main() { router_top10(0, 3); return 1; }\n")
        self.make_build(self.build, tests=added, exits={"new_parity": 1})
        status, out, _err = self.run_cover(self.diff_of(ROUTER), base=self.base)
        self.assertEqual(status, 1)
        self.assertIn("PROBLEM: new_parity did not pass", out)

    def test_a_selected_test_that_the_base_did_not_run_and_fails_there_too_is_no_verdict_on_the_change(self):
        self.make_build(self.base, built=False, exits={"router_top10_parity": 1})
        floor = os.path.join(self.base, "gdn_parity")
        self.write(floor, "#!/bin/sh\nexit 0\n")
        os.chmod(floor, 0o755)
        self.run_cover("", build=self.base)  # the base's run: only the floor was built, so only it ran
        self.make_build(self.build, exits={"router_top10_parity": 1})

        with mock.patch.object(cover, "build_missing", side_effect=lambda build, tests, names, jobs: self.recreate_base(build)):
            status, out, _err = self.run_cover(self.diff_of(ROUTER), base=self.base)
        self.assertIn("excluded: router_top10_parity does not pass on the unchanged base either", out)
        self.assertEqual(status, 0, out)

    def recreate_base(self, build):
        """What `cmake --build` of the base does here: the program that was not built appears (the record of the base is kept)."""
        if build == self.base:
            program = os.path.join(self.base, "router_top10_parity")
            self.write(program, "#!/bin/sh\nexit 1\n")
            os.chmod(program, 0o755)


class BuildTest(CoverBase):
    def test_the_programs_that_are_not_built_are_built_with_cmake_before_ctest_runs(self):
        self.make_build(self.build, built=False)
        floor = os.path.join(self.build, "gdn_parity")
        self.write(floor, "#!/bin/sh\nexit 0\n")
        os.chmod(floor, 0o755)
        calls = []

        def cmake(argv, **kwargs):
            if argv[0] == "cmake":
                calls.append(argv)
                for target in argv[argv.index("--target") + 1:argv.index("-j")]:
                    self.write(os.path.join(self.build, target), "#!/bin/sh\necho built %s\nexit 0\n" % target)
                    os.chmod(os.path.join(self.build, target), 0o755)
                return subprocess.CompletedProcess(argv, 0)
            return real(argv, **kwargs)

        real = subprocess.run
        with mock.patch.object(subprocess, "run", side_effect=cmake):
            status, out, _err = self.run_cover(self.diff_of(ROUTER))
        self.assertEqual(status, 0, out)
        self.assertEqual(calls, [["cmake", "--build", self.build, "--target", "route_window_parity", "router_top10_parity", "-j", str(cover.DEFAULT_JOBS)]])
        self.assertIn("building the parity programs that are not built: route_window_parity router_top10_parity", out)
        self.assertEqual(self.ran(out), ["gdn_parity", "route_window_parity", "router_top10_parity"])

    def test_a_program_that_does_not_build_is_a_tooling_error_not_a_verdict(self):
        self.make_build(self.build, built=False)
        real = subprocess.run
        with mock.patch.object(subprocess, "run", side_effect=lambda argv, **kw: subprocess.CompletedProcess(argv, 2) if argv[0] == "cmake" else real(argv, **kw)):
            status, _out, err = self.run_cover(self.diff_of(ROUTER))
        self.assertEqual(status, 2)
        self.assertIn("ctest_cover: cmake --build of ", err)
        self.assertIn("exited 2: the programs that cover the change are not built", err)

    def test_a_build_without_tests_is_a_tooling_error(self):
        shutil.rmtree(self.build)
        os.makedirs(self.build)
        status, _out, err = self.run_cover(self.diff_of(ROUTER))
        self.assertEqual(status, 2)
        self.assertIn("has no tests", err)


class RealCMakeTest(unittest.TestCase):
    """One build by the real cmake and ctest: the `build.make` and the `CTestTestfile.cmake` that CMake's Makefile generator writes are what the program reads."""

    def setUp(self):
        if not all(shutil.which(tool) for tool in ("cmake", "ctest", "c++", "make")):
            self.skipTest("no cmake, ctest, c++ and make on this machine")
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = os.path.realpath(scratch.name)
        self.tree = os.path.join(self.work, "tree")
        self.build = os.path.join(self.work, "build")
        engine = os.path.join(self.tree, "engine")
        os.makedirs(os.path.join(engine, "src", "kernels", "cuda"))
        os.makedirs(os.path.join(engine, "src", "kernels"), exist_ok=True)
        files = {"engine/src/kernels/cuda/router_top10.cpp": "int router_top10_value(int a) { return a; }\nint after_it(int a) { return a; }\n",
                 "engine/src/kernels/route_window_parity.cpp": "int router_top10_value(int);\nint main() { return router_top10_value(0); }\n",
                 "engine/src/kernels/gdn_parity.cpp": "int main() { return 0; }\n",
                 "engine/CMakeLists.txt": "cmake_minimum_required(VERSION 3.10)\nproject(t CXX)\nenable_testing()\n"
                                          "add_library(kern STATIC src/kernels/cuda/router_top10.cpp)\n"
                                          "add_executable(route_window_parity EXCLUDE_FROM_ALL src/kernels/route_window_parity.cpp)\ntarget_link_libraries(route_window_parity kern)\n"
                                          "add_executable(gdn_parity src/kernels/gdn_parity.cpp)\n"
                                          "add_test(NAME route_window_parity COMMAND route_window_parity)\nadd_test(NAME gdn_parity COMMAND gdn_parity)\n"}
        for name, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(self.tree, name)), exist_ok=True)
            with open(os.path.join(self.tree, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        for command in (["cmake", "-S", os.path.join(self.tree, "engine"), "-B", self.build], ["cmake", "--build", self.build, "--target", "gdn_parity"]):
            done = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def run_cover(self, diff: str) -> tuple[int, str]:
        diff_file, kernels_file = os.path.join(self.work, "change.diff"), os.path.join(self.work, "kernels.txt")
        for path, text in ((diff_file, diff), (kernels_file, "")):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = cover.main(["--build", self.build, "--tree", self.tree, "--diff", diff_file, "--kernels", kernels_file, "--match", "_parity"])
        return status, out.getvalue()

    def test_the_program_builds_the_test_that_covers_a_kernel_file_and_runs_it(self):
        self.assertFalse(os.path.exists(os.path.join(self.build, "route_window_parity")))  # EXCLUDE_FROM_ALL: the build did not make it
        diff = "diff --git a/engine/src/kernels/cuda/router_top10.cpp b/engine/src/kernels/cuda/router_top10.cpp\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        status, out = self.run_cover(diff)
        self.assertEqual(status, 0, out)
        self.assertTrue(os.path.exists(os.path.join(self.build, "route_window_parity")))
        self.assertIn("ran: route_window_parity (mentions ", out)
        self.assertIn("ran: gdn_parity (", out)
        self.assertIn("parity: 2 tests passed", out)

    def test_the_unchanged_base_runs_what_is_built(self):
        status, out = self.run_cover("")
        self.assertEqual(status, 0, out)
        self.assertIn("ran: gdn_parity (", out)
        self.assertNotIn("ran: route_window_parity", out)
        self.assertIn("parity: 1 tests passed", out)


if __name__ == "__main__":
    unittest.main()
