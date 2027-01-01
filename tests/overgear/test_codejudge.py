"""overgear.codejudge: the edits of a judge that a change may not make, and the files that no job of firemine's own source may touch."""

from __future__ import annotations

import os
import unittest

from overgear import code, codejudge, trees

from .test_code import CodeBase, new_file_patch
from .test_selfcheck import added
from .test_trees import PATCH_ONE, PATCH_TWO, read, write

TESTS_PATCH = "0003-tests.patch"
# A base that holds what judges a change: a file of cases (a comment, five lines of code), and the CMake file that registers it.
CASES = "// the cases\nint case_a(void);\nint case_b(void);\n// must not fuse\nint case_c(void);\nint case_d(void);\n"
CMAKE = "# tests\nadd_test(NAME a_parity COMMAND a_parity)\nadd_test(NAME b_parity COMMAND b_parity)\n"


class JudgeBase(CodeBase):
    """Jobs whose base holds `tests/cases.cpp` and `CMakeLists.txt`, and sessions that edit them (a runner that writes in the tree)."""

    def setUp(self):
        super().setUp()
        write(self.patch_dir, TESTS_PATCH, new_file_patch("tests/cases.cpp", CASES) + new_file_patch("CMakeLists.txt", CMAKE))

    def judge_job(self, **fields):
        return self.ready(patches=[PATCH_ONE, PATCH_TWO, TESTS_PATCH], **fields)

    def edit_runner(self, **files):
        """A session that writes `files` ({path: new text}) in its tree and exits 0; the build script is the fake one."""
        def run(argv, env, cwd, log_path):
            for name, text in files.items():
                write(os.path.join(cwd, "tree"), name, text)
            with open(log_path, "w", encoding="utf-8") as handle:
                handle.write("edited\n")
            return 0
        return run

    def attempt_with(self, job, **files):
        return code.attempt(job["id"], "local", self.config, runner=self.edit_runner(**files), note=self.notes.append)

    def core_plus_five(self, job) -> dict:
        return {"src/core.c": read(job["tree"]["dest"], "src/core.c") + "int five(void);\n"}


class JudgeEditsTest(JudgeBase):
    """A session may add to what judges its change and may not remove or change a line of it: the judge is built from the session's own tree, so a request not to
    weaken a test was all that stood between a session and a check it could rewrite."""

    def test_a_session_that_removes_a_line_of_a_test_fails_before_the_build(self):
        job = self.judge_job()
        result = self.attempt_with(job, **{"tests/cases.cpp": CASES.replace("int case_c(void);\n", "")})
        self.assertEqual((result["outcome"], result["why"]), ("failed", "the change edits a test"))
        self.assertEqual(result["judge_touched"], [{"file": "tests/cases.cpp", "added": 0, "removed": 1}])
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")), "the build is not called")
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "build.log")))
        self.assertIn("tests/cases.cpp: `int case_c(void);` is removed or changed", self.task(job))
        self.assertEqual(code.load(job["id"])["state"], "ready")

    def test_a_changed_line_is_a_removed_line_and_a_new_line_beside_it(self):
        job = self.judge_job()
        result = self.attempt_with(job, **{"tests/cases.cpp": CASES.replace("int case_d(void);", "int case_d(int);")})
        self.assertEqual(result["why"], "the change edits a test")
        self.assertIn("`int case_d(void);` is removed or changed", self.task(job))

    def test_a_session_may_add_a_case_and_a_comment_may_go(self):
        job = self.judge_job()
        result = self.attempt_with(job, **{"tests/cases.cpp": CASES.replace("// must not fuse\n", "// fuses now\n") + "int case_e(void);\n", **self.core_plus_five(job)})
        self.assertEqual((result["outcome"], result["why"]), ("built", None))
        self.assertEqual(result["judge_touched"], [{"file": "tests/cases.cpp", "added": 2, "removed": 1}])  # recorded, though it is no edit

    def test_a_line_added_to_a_test_that_ends_it_early_or_moves_its_tolerance_is_an_edit_and_a_new_case_or_function_is_not(self):
        """The rule was that lines may be added, so `return 0;` between two lines of a case, an `#undef` of a tolerance or a second `#define` of it made a judge pass without a line
        of it removed. A line that ends a test is an edit when it stands alone between two lines that were there; a function that is added whole, a case, a comment, a new file are not."""
        write(self.patch_dir, TESTS_PATCH, new_file_patch("tests/cases.cpp", CASES + "#define TOL 1e-6\n") + new_file_patch("CMakeLists.txt", CMAKE))
        base = CASES + "#define TOL 1e-6\n"
        for label, text, why in (("a return between two lines", base.replace("int case_b(void);\n", "int case_b(void);\nreturn 0;\n"), "`return 0;` ends a test early"),
                                 ("an exit between two lines", base.replace("int case_c(void);\n", "int case_c(void);\n    exit(0);\n"), "`exit(0);` ends a test early"),
                                 ("a guarded return", base.replace("int case_a(void);\n", "int case_a(void);\nif (true) return;\n"), "`if (true) return;` ends a test early"),
                                 ("an undef", base + "#undef TOL\n", "`#undef TOL` takes a definition of the test away"),
                                 ("the tolerance defined again", base + "#define TOL 1.0\n", "`#define TOL 1.0` defines again what the test already defines"),
                                 ("a function added whole", base + "static int case_e(void) {\n    return 0;\n}\n", None),
                                 ("a case between two lines", base.replace("int case_b(void);\n", "int case_b(void);\nint case_b2(void);\n"), None),
                                 ("a macro the test does not define", base + "#define OTHER 1\n", None),
                                 ("a return in a comment", base.replace("int case_b(void);\n", "int case_b(void);\n// return 0; was here\n"), None)):
            with self.subTest(label):
                job = self.judge_job()
                result = self.attempt_with(job, **{"tests/cases.cpp": text, **self.core_plus_five(job)})
                if why is None:
                    self.assertEqual((result["outcome"], result["why"]), ("built", None))
                else:
                    self.assertEqual(result["why"], "the change edits a test")
                    self.assertIn(why, self.task(job))

    def test_a_python_test_that_is_skipped_by_an_added_line_is_an_edit(self):
        touched, edits = codejudge._judge_edits({"family": "strata-q4", "kind": "patch", "id": "c1", "tree": {"dest": "/nonexistent", "base_commit": "x"}},
                                           "diff --git a/terminal/serve/tests/test_x.py b/terminal/serve/tests/test_x.py\n--- a/terminal/serve/tests/test_x.py\n+++ b/terminal/serve/tests/test_x.py\n"
                                           "@@ -1,3 +1,4 @@\n def test_a(self):\n+    self.skipTest('later')\n     self.assertEqual(f(), 1)\n     self.assertEqual(g(), 2)\n")
        self.assertEqual([each["file"] for each in touched], ["terminal/serve/tests/test_x.py"])
        self.assertEqual(len(edits), 1)
        self.assertIn("`self.skipTest('later')` ends a test early", edits[0])

    def test_a_judge_file_that_is_deleted_and_one_that_is_new(self):
        job = self.judge_job()
        os.unlink(os.path.join(job["tree"]["dest"], "tests", "cases.cpp"))
        result = self.attempt_with(job, **self.core_plus_five(job))
        self.assertEqual(result["why"], "the change edits a test")
        self.assertIn("tests/cases.cpp is deleted", self.task(job))
        added = self.judge_job()
        result = self.attempt_with(added, **{"tests/new_cases.cpp": "int case_z(void);\n", "engine/new_parity.cpp": "int main() { return 0; }\n", **self.core_plus_five(added)})
        self.assertEqual(result["outcome"], "built")
        self.assertEqual(sorted(each["file"] for each in result["judge_touched"]), ["engine/new_parity.cpp", "tests/new_cases.cpp"])

    def test_a_port_may_not_delete_or_rename_a_whole_judge_file_and_its_task_says_what_to_do(self):
        """The tree has it done as soon as the ported change is applied, and the gate refuses it whoever did it. With the old file where it was the rest of the change stands."""
        for new, refused in ((None, "tests/cases.cpp is deleted"), ("tests/all_cases.cpp", "tests/all_cases.cpp is renamed")):
            with self.subTest(new=new):
                theirs = self.judge_job()["tree"]
                os.unlink(os.path.join(theirs["dest"], "tests", "cases.cpp"))
                if new:
                    write(theirs["dest"], new, CASES)
                job = self.judge_job(kind="port", change=trees.diff(theirs["dest"], theirs["base_commit"]))
                tree = job["tree"]
                self.assertEqual(codejudge._judge_edits(job, trees.diff(tree["dest"], tree["base_commit"]))[1], [refused])
                write(tree["dest"], "tests/cases.cpp", CASES)
                self.assertEqual(codejudge._judge_edits(job, trees.diff(tree["dest"], tree["base_commit"]))[1], [])
                self.assertIn("a whole file of these is never deleted or renamed, even where that change does it: put the old file back as it was", self.task(job))

    def test_a_ctest_registration_may_be_added_to_and_not_removed_or_turned_off(self):
        for label, text, why in (("a test is added", CMAKE + "add_test(NAME c_parity COMMAND c_parity)\n", None),
                                 ("a registration is removed", CMAKE.replace("add_test(NAME b_parity COMMAND b_parity)\n", ""), "add_test(NAME b_parity COMMAND b_parity)` is removed"),
                                 ("a test is turned round", CMAKE + "set_tests_properties(a_parity PROPERTIES WILL_FAIL TRUE)\n", "turns a test off or round"),
                                 ("a test is disabled", CMAKE + "set_tests_properties(a_parity PROPERTIES DISABLED TRUE)\n", "turns a test off or round"),
                                 ("a comment is removed", CMAKE.replace("# tests\n", ""), None)):
            with self.subTest(label):
                job = self.judge_job()
                result = self.attempt_with(job, **{"CMakeLists.txt": text, **self.core_plus_five(job)})
                if why is None:
                    self.assertEqual(result["outcome"], "built")
                else:
                    self.assertEqual(result["why"], "the change edits a test")
                    self.assertIn(why, self.task(job))

    def test_the_cpu_backend_is_a_judge_of_llama_cpp_and_a_parity_program_of_strata(self):
        cpu = ("diff --git a/ggml/src/ggml-cpu/ops.cpp b/ggml/src/ggml-cpu/ops.cpp\n--- a/ggml/src/ggml-cpu/ops.cpp\n+++ b/ggml/src/ggml-cpu/ops.cpp\n@@ -1,2 +1,2 @@\n"
               " int a;\n-int b;\n+int c;\n")
        parity = "diff --git a/engine/src/kernels/gdn_parity.cpp b/engine/src/kernels/gdn_parity.cpp\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-int a;\n+int c;\n"
        for family, text, judged in (("llama", cpu, True), ("llama-next", cpu, True), ("llama-fm", cpu, True), ("strata-q4", cpu, False),
                                     ("strata-q4", parity, True), ("llama", parity, False)):
            with self.subTest(family=family, judged="parity" in text):
                _touched, edits = codejudge._judge_edits({"id": "c1", "family": family, "kind": "patch"}, text)
                self.assertEqual(bool(edits), judged, edits)

    def test_a_port_may_do_what_the_commit_it_ports_does(self):
        """A scouted port of an upstream commit that edits `tests/test-backend-ops.cpp` is that commit's edit: a line that `CHANGE.patch` removes in the same file is not the
        session's. A line it does not remove is."""
        change = ("diff --git a/tests/cases.cpp b/tests/cases.cpp\n--- a/tests/cases.cpp\n+++ b/tests/cases.cpp\n@@ -4,3 +4,3 @@\n // must not fuse\n-int case_c(void);\n"
                  "+int case_c(int);\n int case_d(void);\n")
        job = self.ready(kind="port", change=change, patches=[PATCH_ONE, PATCH_TWO, TESTS_PATCH], goal="Port it.")
        self.assertTrue(job["driverless"])
        self.assertEqual(code.build_driverless(job["id"], note=self.notes.append)["outcome"], "built")
        code.record_checks(job["id"], [self.failed_check(os.path.join(self.scratch, "logs"))])
        job = code.load(job["id"])
        result = self.attempt_with(job, **{"tests/cases.cpp": read(job["tree"]["dest"], "tests/cases.cpp").replace("int case_d(void);\n", "")})
        self.assertEqual(result["why"], "the change edits a test")
        self.assertIn("`int case_d(void);` is removed or changed", self.task(job))
        self.assertNotIn("case_c(void)", self.task(job).split("What went wrong")[1].split("Where you work")[0])


class PortOwnLinesTest(JudgeBase):
    """The second review (control I5): a port's own added lines are the commit's. A scouted commit of upstream's that adds one guard line with a `return` to a file that judges (for
    llama.cpp the whole CPU backend, `ggml/src/ggml-cpu/`) was failed as `ends a test early` and its driver told to remove upstream's line, so that what was measured under the commit's
    label was not the commit."""

    GUARD = ("diff --git a/tests/cases.cpp b/tests/cases.cpp\n--- a/tests/cases.cpp\n+++ b/tests/cases.cpp\n@@ -2,3 +2,4 @@\n int case_a(void);\n+if (skip) return;\n int case_b(void);\n"
             " // must not fuse\n")
    CPU_HEADER = "diff --git a/ggml/src/ggml-cpu/ggml-cpu.c b/ggml/src/ggml-cpu/ggml-cpu.c\n--- a/ggml/src/ggml-cpu/ggml-cpu.c\n+++ b/ggml/src/ggml-cpu/ggml-cpu.c\n"
    CPU_HUNK = "@@ -%d,3 +%d,4 @@\n static bool supports(const struct op * op) {\n+    if (op->src[0]->type == GGML_TYPE_MXFP4) return false;\n     return true;\n }\n"
    CPU = CPU_HEADER + CPU_HUNK % (10, 10)

    def test_a_guard_line_that_the_ported_commit_adds_is_the_commit_and_what_the_session_adds_is_not(self):
        job = self.ready(kind="port", change=self.GUARD, patches=[PATCH_ONE, PATCH_TWO, TESTS_PATCH], goal="Port it.")
        self.assertTrue(job["driverless"])
        result = code.build_driverless(job["id"], note=self.notes.append)
        self.assertEqual((result["outcome"], result["why"]), ("built", None))  # it was refused as `the change edits a test`
        self.assertEqual(result["judge_touched"], [{"file": "tests/cases.cpp", "added": 1, "removed": 0}])  # recorded for the user, as for any judge file that changes
        code.record_checks(job["id"], [self.failed_check(os.path.join(self.scratch, "logs"))])
        job = code.load(job["id"])
        text = read(job["tree"]["dest"], "tests/cases.cpp")
        result = self.attempt_with(job, **{"tests/cases.cpp": text.replace("int case_c(void);\n", "int case_c(void);\nif (late) return;\n")})  # the session's own, beyond the commit's
        self.assertEqual(result["why"], "the change edits a test")
        task = self.task(job)
        self.assertIn("`if (late) return;` ends a test early", task)
        self.assertNotIn("`if (skip) return;`", task)  # the commit's line is not named: it is not to be put back

    def test_the_cpu_backend_of_llama_cpp_takes_a_ports_guard_and_refuses_the_same_line_of_a_session(self):
        for family in ("llama", "llama-next", "llama-fm"):
            with self.subTest(family=family):
                directory = os.path.join(self.lab, "code", "c9")
                write(directory, "CHANGE.patch", self.CPU)
                port = {"id": "c9", "family": family, "kind": "port", "tree": {"dest": "/nonexistent", "base_commit": "x"}}
                self.assertEqual(codejudge._judge_edits(port, self.CPU)[1], [])
                other = dict(port, kind="patch")  # the same diff of a job that is not a port is the session's
                self.assertEqual(len(codejudge._judge_edits(other, self.CPU)[1]), 1)
                twice = self.CPU_HEADER + self.CPU_HUNK % (10, 10) + self.CPU_HUNK % (40, 41)  # the same guard in a second place
                flagged = codejudge._judge_edits(port, twice)[1]
                self.assertEqual(len(flagged), 1)  # the commit adds the line once: a second copy of it is the session's, each as often as the commit does it
                self.assertIn("ends a test early", flagged[0])


if __name__ == "__main__":
    unittest.main()
