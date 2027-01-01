"""overgear.exams: exams made of a patch firemine already has, on the fake checkout of test_trees.py, with the fake build script of test_code.py.

The exam files are in a temporary directory (`exams.EXAMS_DIR`): the real catalog is never read. The firemine repository is the temporary
git repository of CodeBase, and the fake family's patch directory is `scripts/fake-patches` inside it, as the real one is, so that an exam's
answer is a path of the repository. The answer patch adds `int five(void);` to `src/core.c`, and the fake checks grep for it: they fail on
the base and pass on the answer. A launcher is the fake one of test_batch.py; nothing runs on a GPU or reads a real model."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import unittest
from unittest import mock

from firemine.registry import Registry
from overgear import batch, checks, cli, code, drivers, exams, find, fsio, jobs, launcher, paths, phases, series, stats, trees, variants
from overgear.campaign import Campaign

from . import fast
from .documents import flat, section
from .test_batch import BatchBase
from .test_code import BRAIN
from .test_trees import PATCH_ONE, PATCH_TWO, git, read, write

ANSWER = "0003-five-in-the-core.patch"
ANSWER_TEXT = """From 0123456789abcdef0123456789abcdef01234567 Mon Sep 17 00:00:00 2001
From: Claude <noreply@anthropic.com>
Date: Thu, 29 Oct 2026 17:33:13 +0100
Subject: [PATCH 3/3] fake: declare the function five in the core, with a
 subject that takes two lines

Five is the function the checks look for: a tree that has it
took the change.

It is declared and not defined, as four is.
---
 src/core.c | 1 +
 1 file changed, 1 insertion(+)

diff --git a/src/core.c b/src/core.c
--- a/src/core.c
+++ b/src/core.c
@@ -2,3 +2,4 @@
 int two(void);
 int three(void);
 int four(int);
+int five(void);
--
2.50.0
"""
ANSWER_GOAL = ("fake: declare the function five in the core, with a subject that takes two lines\n\nFive is the function the checks look for: a tree "
               "that has it\ntook the change.\n\nIt is declared and not defined, as four is.")
# The second patch of the fake family as a port exam has it: the version from before the pin moved, which names `two(long)` where the new
# base has `two(void)`: its one hunk is rejected, so a driver is asked.
OLD_TEXT = """From 89abcdef0123456789abcdef0123456789abcdef Mon Sep 17 00:00:00 2001
From: Claude <noreply@anthropic.com>
Date: Thu, 29 Oct 2026 17:33:13 +0100
Subject: [PATCH 2/2] fake: four takes an int, as it was before the pin moved

The old message. It says what the patch did to the old base.
---
 src/core.c | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)

diff --git a/src/core.c b/src/core.c
--- a/src/core.c
+++ b/src/core.c
@@ -1,3 +1,3 @@
 int one(void);
-int two(long);
+int two(int);
 int three(void);
"""
# The same old version for a base that has not moved: it applies cleanly, so no driver is needed and it is not a port exam.
CLEAN_TEXT = OLD_TEXT.replace("-int two(long);", "-int two(void);")
OLD_GOAL = "fake: four takes an int, as it was before the pin moved\n\nThe old message. It says what the patch did to the old base."
OLD = "old-version.patch"
# A mistake on the tree of the answer: the line that the answer adds, changed.
WRONG_DIFF = """diff --git a/src/core.c b/src/core.c
--- a/src/core.c
+++ b/src/core.c
@@ -3,3 +3,3 @@
 int three(void);
 int four(int);
-int five(void);
+ADDED
"""
OTHER = "other-q4"  # a second registered model, for the speed grade
KV_PATCH = {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}


def speed(model_id=BRAIN, engine="strata-q4", context=4096, workloads=("u2",), **fields):
    return {"model_id": model_id, "engine": engine, "options": {}, "config_patch": None, "context": context, "workloads": list(workloads), **fields}


class ExamsBase(BatchBase):
    """BatchBase, with the fake family's patch directory inside the firemine repository, the answer committed there, and a directory of exam files."""

    def setUp(self):
        super().setUp()
        patch_dir = os.path.join(self.repo, "scripts", "fake-patches")
        os.makedirs(patch_dir)
        for name in (PATCH_ONE, PATCH_TWO):
            shutil.copy(os.path.join(self.patch_dir, name), os.path.join(patch_dir, name))
        write(patch_dir, ANSWER, ANSWER_TEXT)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "the patches")
        family = trees.Family("fake", self.checkout, self.script, patch_dir)
        patcher = mock.patch.object(trees, "FAMILIES", {"fake": family})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.exams_dir = os.path.join(self.scratch, "exam-files")
        os.makedirs(self.exams_dir)
        patcher = mock.patch.object(exams, "EXAMS_DIR", self.exams_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        Registry(self.config["data_dir"]).remove(BRAIN)  # CodeBase's has no file, and an exam is of a model that can be started
        self.brain_file = self.installed(BRAIN)
        self.installed(OTHER)
        patcher = mock.patch.object(find, "machine_bytes", return_value=(24 << 30, 60 << 30))  # never this machine's
        patcher.start()
        self.addCleanup(patcher.stop)

    # ---- exam files

    def exam_data(self, exam_id="fx", **fields) -> dict:
        data = {"id": exam_id, "kind": "patch", "family": "fake", "flavour": None, "base_patches": [PATCH_ONE, PATCH_TWO],
                "answer": "scripts/fake-patches/" + ANSWER, "change": None, "files_hint": ["src/core.c"], "checks": [self.check("five", True)],
                "speed": None, "verified": None}
        data.update(fields)
        return data

    def port_data(self, exam_id="fp", old=OLD_TEXT, **fields) -> dict:
        """A port exam, with the old version of its patch, `old`, written beside it."""
        write(self.exams_dir, "%s/%s" % (exam_id, OLD), old)
        data = {"kind": "port", "base_patches": [PATCH_ONE], "answer": "scripts/fake-patches/" + PATCH_TWO,
                "change": OLD,
                "checks": [self.check("four-int", True, argv=["grep", "-q", "four(int)", "{tree}/src/core.c"])]}
        data.update(fields)
        return self.exam_data(exam_id, **data)

    def write_wrong(self, name: str, added: str = "int five(int);", exam_id="fx") -> str:
        """A wrong patch of the exam in the file `name`: the answer declares `int five(void);`, and here the line reads `added`."""
        write(self.exams_dir, "%s/%s" % (exam_id, name), "Five takes something it should not.\n\n" + WRONG_DIFF.replace("ADDED", added))
        return name

    def write_exam(self, data=None, name=None, **fields) -> dict:
        data = data or self.exam_data(**fields)
        with open(os.path.join(self.exams_dir, (name or data["id"]) + ".json"), "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=1)
            stream.write("\n")
        return data

    def edit_sealed(self, data: dict) -> dict:
        """Write `data`, which holds a `verified` record, with the record's `exam_sha256` made the digest of `data`: the exam as an edit that the
        record has not seen, for the tests of what `start` looks at after the file's digest (the speed arm, the goal)."""
        data = dict(data, verified=dict(data["verified"], exam_sha256=exams.exam_sha256(data)))
        return self.write_exam(data)

    def exam_text(self, exam_id="fx") -> str:
        return read(self.exams_dir, exam_id + ".json")

    def verified(self, *data) -> None:
        """Write the exams and verify them (the builds are the fake script's)."""
        for each in data:
            self.write_exam(each)
            exams.verify(each["id"], self.config, note=self.notes.append)

    def while_verifying(self, exam_id: str, act) -> None:
        """`act()` is done once, while the first check of the exam runs: what somebody else does to the files during a verification, which takes minutes."""
        real, left = checks.run, [act]

        def run(check, variant, config, out_dir, **options):
            if left and variant["id"].startswith(exam_id + "-"):
                left.pop()()
            return real(check, variant, config, out_dir, **options)

        patcher = mock.patch.object(checks, "run", run)
        patcher.start()
        self.addCleanup(patcher.stop)

    def campaigns(self) -> list:
        """What `start` asked `phases.campaign_for_model` for, and a stand-in that makes the campaign as the real one does, without a model file."""
        self.asked: list = []

        def make(config, model_id, context, slug, note=print):
            self.asked.append((model_id, context, slug))
            path = Registry(config["data_dir"]).get(model_id)["path"]
            made = Campaign.create(paths.campaign_root(), path, "Q8_0", context, slug)
            made.record_files([{"path": path, "size": 1, "mtime_ns": 1, "sha256": "0" * 64}])  # what the hash of the real one records
            return made

        patcher = mock.patch.object(phases, "campaign_for_model", side_effect=make)
        patcher.start()
        self.addCleanup(patcher.stop)
        return self.asked

    def started(self, driver="local", only=None, **options):
        """`exams.start` without the detached runner: `jobs.submit` and `jobs.announce` are doubles that record what the batch would run."""
        with mock.patch.object(jobs, "submit", return_value="j1") as submit, mock.patch.object(jobs, "announce") as announce:
            run_id = exams.start(driver, only, self.config, note=self.notes.append, **options)
        self.submit, self.announce = submit, announce
        return run_id

    def run_record(self, run_id="e1") -> dict:
        with open(os.path.join(self.lab, "exams", run_id, "RUN.json"), encoding="utf-8") as stream:
            return json.load(stream)

    def nothing_was_made(self) -> None:
        for name in ("code", "batches", "exams"):
            self.assertFalse(os.path.exists(os.path.join(self.lab, name)), name)


class GoalTest(ExamsBase):
    def test_goal_is_the_header_without_the_diff(self):
        goal = exams.goal(self.write_exam())
        self.assertEqual(goal, ANSWER_GOAL)
        for words in ("diff --git", "int five(void);", "src/core.c |", "[PATCH", "2.50.0"):
            self.assertNotIn(words, goal)

    def test_the_goal_of_a_port_is_the_header_of_the_old_version(self):
        goal = exams.goal(self.write_exam(self.port_data()))
        self.assertEqual(goal, OLD_GOAL)
        self.assertNotIn("two(long)", goal)
        self.assertEqual(exams.change_text(exams.load("fp")), OLD_TEXT)
        self.assertIsNone(exams.change_text(self.write_exam()))

    def test_a_patch_without_the_end_of_the_message_has_no_goal(self):
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT.replace("\n---\n", "\n"))
        with self.assertRaisesRegex(exams.ExamError, "no line of three dashes"):
            exams.goal(self.write_exam())

    def test_a_patch_without_a_subject_has_no_goal(self):
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT.replace("Subject:", "Topic:"))
        with self.assertRaisesRegex(exams.ExamError, "no Subject"):
            exams.goal(self.write_exam())

    def test_an_exam_may_have_a_goal_of_its_own_in_place_of_a_message_that_tells_the_answer(self):
        self.assertEqual(exams.goal(self.write_exam(goal="The core has five functions.\n\nToday it has four.\n")), "The core has five functions.\n\nToday it has four.")
        # the answer's message is then not read: a patch with a note in place of a mail header can be an answer
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT.replace("\n---\n", "\n"))
        self.assertEqual(exams.goal(exams.load("fx")), "The core has five functions.\n\nToday it has four.")

    def test_an_old_version_that_cannot_be_read_is_refused(self):
        with self.assertRaisesRegex(exams.ExamError, "cannot read its patch .*nothing.patch"):
            exams.goal(self.write_exam(self.port_data(change="nothing.patch")))


class ModuleTest(unittest.TestCase):
    def test_the_catalog_is_the_directory_next_to_the_module_and_it_documents_its_schema(self):
        directory = os.path.join(os.path.dirname(os.path.abspath(exams.__file__)), "exams")
        self.assertEqual(exams.EXAMS_DIR, directory)
        self.assertTrue(os.path.isfile(os.path.join(directory, "README.md")))


class LoadTest(ExamsBase):
    def test_load_gives_the_file_as_written_and_catalog_lists_the_files_by_id(self):
        second = self.write_exam(self.exam_data("b-second", speed=speed()))
        first = self.write_exam(self.exam_data("a-first"))
        write(self.exams_dir, "README.md", "# not an exam\n")
        self.assertEqual(exams.load("a-first"), first)
        self.assertEqual(exams.load("b-second"), second)
        self.assertEqual([each["id"] for each in exams.catalog()], ["a-first", "b-second"])
        self.assertEqual(exams.catalog()[1]["speed"], speed())

    def test_the_catalog_of_a_missing_or_empty_directory_is_empty(self):
        self.assertEqual(exams.catalog(), [])
        write(self.exams_dir, "README.md", "# nothing yet\n")
        self.assertEqual(exams.catalog(), [])
        with mock.patch.object(exams, "EXAMS_DIR", os.path.join(self.scratch, "no-such-directory")):
            self.assertEqual(exams.catalog(), [])

    def test_what_an_exam_cannot_be_is_refused(self):
        good = self.exam_data()
        bad_check = [{"name": "five", "argv": ["true"]}]  # no took_effect
        cases = (
            ("an unknown key", dict(good, extra=1), "unknown key"),
            ("a missing key", {key: value for key, value in good.items() if key != "answer"}, "needs the keys answer"),
            ("another id", dict(good, id="other"), "is not the exam"),
            ("a kind that does not exist", dict(good, kind="fix"), "kind"),
            ("a family that does not exist", dict(good, family="nothing"), "family"),
            ("a flavour on a family that has none", dict(good, flavour="vulkan"), "flavour"),
            ("base patches that are not a list of names", dict(good, base_patches=PATCH_ONE), "base_patches"),
            ("the answer among the base patches", dict(good, base_patches=[PATCH_ONE, ANSWER]), "answer"),
            ("an answer outside the patch directory", dict(good, answer="elsewhere/" + ANSWER), "patch directory"),
            ("an answer that is not a patch", dict(good, answer="scripts/fake-patches/notes.txt"), ".patch"),
            ("a change on a patch exam", dict(good, change=OLD), "only a port"),
            ("a port without a change", dict(self.port_data("fx"), change=None), "port exam needs"),
            ("a change with a path that leaves the exam's directory", dict(self.port_data("fx"), change="../x.patch"), "old version of the patch"),
            ("a change that is no file", dict(self.port_data("fx"), change="nothing.patch"), "does not exist"),
            ("files_hint that is not a list", dict(good, files_hint="src/core.c"), "files_hint"),
            ("no checks", dict(good, checks=[]), "checks"),
            ("a check that no change can pass", dict(good, checks=bad_check), "no check that can fail"),
            ("a check that is not a check", dict(good, checks=[{"name": "x"}]), "argv"),
            ("two checks of one name", dict(good, checks=[self.check("five", True), self.check("five", False)]), "twice"),
            ("a speed block with a missing key", dict(good, speed={"model_id": BRAIN}), "speed"),
            ("a speed context that is not a number", dict(good, speed=speed(context="big")), "context"),
            ("no workloads", dict(good, speed=speed(workloads=())), "workloads"),
            ("a verified record with a bad hash", dict(good, verified={"date": "2026-12-09", "base_variant_sha256": "x", "answer_variant_sha256": "y",
                                                                       "exam_sha256": "z"}), "verified"),
            ("a verified record that does not cover the exam file", dict(good, verified={"date": "2026-12-09", "base_variant_sha256": "0" * 64,
                                                                                         "answer_variant_sha256": "1" * 64}), "exam_sha256"),
            ("a goal that says nothing", dict(good, goal=" \n"), "goal must be"),
            ("a goal of its own on a port", dict(self.port_data("fx"), goal="Port it."), "only a patch exam has a goal of its own"),
            ("wrong patches that are not a list", dict(good, wrong="takes-an-int.patch"), "wrong must be a list"),
            ("a wrong patch named twice", dict(good, wrong=["takes-an-int.patch", "takes-an-int.patch"]), "wrong must be a list without repeats"),
            ("a wrong patch outside the exam's directory", dict(good, wrong=["../takes-an-int.patch"]), "wrong must be a list"),
            ("a wrong patch that is not there", dict(good, wrong=["no-such.patch"]), "wrong patch no-such.patch does not exist"),
        )
        self.write_wrong("takes-an-int.patch")
        for what, data, pattern in cases:
            with self.subTest(what):
                self.write_exam(data, name="fx")
                with self.assertRaisesRegex(exams.ExamError, pattern):
                    exams.load("fx")
        for exam_id, pattern in (("nothing", "no exam nothing"), ("Bad_Id", "no exam"), ("../fx", "no exam"), (7, "no exam")):
            with self.subTest(exam_id=exam_id):
                with self.assertRaisesRegex(exams.ExamError, pattern):
                    exams.load(exam_id)


    def test_an_exam_without_the_optional_keys_is_read_and_sealed_as_before_they_existed(self):
        data = self.write_exam()
        self.assertEqual(exams.load("fx"), data)
        self.assertEqual(exams.exam_sha256(data), hashlib.sha256(json.dumps({key: value for key, value in data.items() if key != "verified"}, sort_keys=True).encode()).hexdigest())

    def test_the_digest_of_an_exam_covers_the_text_of_its_wrong_patches(self):
        self.write_exam(wrong=[self.write_wrong("takes-an-int.patch")])
        before = exams.exam_sha256(exams.load("fx"))
        self.assertNotEqual(before, exams.exam_sha256(self.exam_data()))
        self.write_wrong("takes-an-int.patch", added="int five(long);")
        self.assertNotEqual(exams.exam_sha256(exams.load("fx")), before)

    def test_an_exam_of_a_llama_cpp_family_needs_a_flavour(self):
        for family in trees.LLAMA_FAMILIES:
            with self.subTest(family=family), mock.patch.dict(trees.FAMILIES, {family: trees.FAMILIES["fake"]}):
                for flavour in (None, "cuda"):
                    self.write_exam(dict(self.exam_data(), family=family, flavour=flavour), name="fx")
                    with self.assertRaisesRegex(exams.ExamError, "a %s exam needs a flavour" % family):
                        exams.load("fx")
                self.write_exam(dict(self.exam_data(), family=family, flavour="hip"), name="fx")
                self.assertEqual(exams.load("fx")["flavour"], "hip")


class VerifyTest(ExamsBase):
    def spy_checks(self):
        """Patch checks.run so that it logs (check, variant, whether the GPU was held) and runs the real one."""
        real, log = checks.run, []

        def run(check, variant, config, out_dir, **options):
            log.append((check["name"], variant["id"], self.engine.holder is not None))
            return real(check, variant, config, out_dir, **options)

        patcher = mock.patch.object(checks, "run", run)
        patcher.start()
        self.addCleanup(patcher.stop)
        return log

    def test_verify_writes_verified(self):
        original = self.write_exam(checks=[self.check("five", True), self.check("four", False, argv=["grep", "-q", "four", "{tree}/src/core.c"])])
        done = exams.verify("fx", self.config, note=self.notes.append)
        base, answer = variants.load("fx-base"), variants.load("fx-answer")
        self.assertEqual(sorted(done), ["answer_variant_sha256", "base_variant_sha256", "date", "exam_sha256"])
        self.assertRegex(done["date"], r"^\d{4}-\d\d-\d\d$")
        self.assertEqual((done["base_variant_sha256"], done["answer_variant_sha256"]), (base["sha256"], answer["sha256"]))
        # the exam file as it was verified: its JSON without `verified`, with the keys in order
        asked = json.dumps({key: value for key, value in original.items() if key != "verified"}, sort_keys=True)
        self.assertEqual(done["exam_sha256"], hashlib.sha256(asked.encode("utf-8")).hexdigest())
        self.assertEqual(done["exam_sha256"], exams.exam_sha256(exams.load("fx")))
        self.assertEqual(exams.load("fx")["verified"], done)
        # the file: the exam as it was with `verified` filled in, as the knob files are written (indent 1, a newline at the end)
        self.assertEqual(self.exam_text(), json.dumps({**original, "verified": done}, indent=1, ensure_ascii=False) + "\n")
        # the answer variant is the base plus the answer, the base variant is the base
        self.assertIn("int five(void);", read(answer["tree"]["dest"], "src/core.c"))
        self.assertNotIn("five", read(base["tree"]["dest"], "src/core.c"))
        self.assertEqual([patch["name"] for patch in base["tree"]["patches"]], [PATCH_ONE, PATCH_TWO])
        self.assertEqual([patch["name"] for patch in answer["tree"]["patches"]], [PATCH_ONE, PATCH_TWO, ANSWER])
        self.assertEqual((base["id"], answer["id"], base["family"], answer["flavour"]), ("fx-base", "fx-answer", "fake", None))
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])  # no check needs the GPU: nothing is reserved

    def test_a_port_exam_is_verified_with_the_new_version_as_its_answer(self):
        self.write_exam(self.port_data())
        exams.verify("fp", self.config, note=self.notes.append)
        self.assertIn("four(int)", read(variants.load("fp-answer")["tree"]["dest"], "src/core.c"))
        self.assertIn("four(void)", read(variants.load("fp-base")["tree"]["dest"], "src/core.c"))
        self.assertIsNotNone(exams.load("fp")["verified"])

    def test_verify_needs_took_effect_to_fail_on_base(self):
        # `four` is in the base already: a check on it passes there, so it proves nothing about the answer
        original = self.write_exam(checks=[self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"])])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        message = str(caught.exception)
        self.assertIn("exam fx is not verified", message)
        self.assertIn("check four", message)
        self.assertIn("a took-effect check fails on the unchanged base", message)
        self.assertIn("passes there", message)
        self.assertEqual(self.exam_text(), json.dumps(original, indent=1) + "\n")  # nothing was written
        self.assertIsNone(exams.load("fx")["verified"])

    def test_verify_needs_the_answer_to_pass_every_check(self):
        self.write_exam(checks=[self.check("five", True), self.check("nine", False, argv=["grep", "-q", "nine", "{tree}/src/core.c"])])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        message = str(caught.exception)
        self.assertIn("check nine", message)
        self.assertIn("the answer passes every check", message)
        self.assertNotIn("check five", message)
        self.assertIsNone(exams.load("fx")["verified"])

    def test_every_broken_rule_is_named_and_a_check_that_cannot_run_is_one(self):
        self.write_exam(checks=[self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"]),
                                self.check("model", False, argv=["true", "{model:nothing}"])])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        lines = str(caught.exception).splitlines()
        self.assertEqual(len(lines), 3)  # the summary and the two rules that broke
        self.assertRegex("\n".join(lines[1:]), r"(?s)check four.*unchanged base.*check model.*cannot run")

    def test_a_took_effect_check_that_does_not_finish_on_the_base_does_not_fail_there(self):
        self.write_exam(checks=[self.check("five", True, argv=["sleep", str(fast.LIVES_S)], timeout_s=1)])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIn("did not finish", str(caught.exception))

    def killed_on(self, where: str, signal: str, kill: str = "kill -%s $$", **options) -> dict:
        """The check `five`, which the machine kills with `signal` on the tree of the variant `where` while the file `self.full` is there: the same exam is verified on a machine that has room and on one that has not.
        `kill` is the command of the check's shell that does it."""
        self.full = os.path.join(self.scratch, "the-memory-is-full")
        script = 'set -e; case "$1" in */%s/*) if [ -e "$2" ]; then %s; fi;; esac; grep -q five "$1/src/core.c"' % (where, kill % signal)
        return self.check("five", True, argv=["sh", "-c", script, "sh", "{tree}", self.full], **options)

    def test_a_check_that_the_machine_kills_is_no_verdict_and_leaves_the_exam_as_it_was(self):
        """The OOM killer and a memory guard end a check like any other program. On the base the kill was the failure that a took-effect check must show, so an exam was proved by it; on the answer it was a check that the
        answer does not pass, and a good exam lost its record."""
        for where, signal, number, gpu in (("fx-base", "KILL", 9, False), ("fx-base", "TERM", 15, True), ("fx-answer", "KILL", 9, True)):
            with self.subTest(where=where, signal=signal):
                self.write_exam(checks=[self.killed_on(where, signal, gpu=gpu)])
                self.a_kill_leaves_the_exam_as_it_was(where, number)

    def test_a_kill_inside_a_shell_list_is_the_machines(self):
        """`set -e; ./prog; ...` whose program was killed exits 137 or 143: on the base it proved the check, on the answer it took the record of a good exam away."""
        for where, signal, number, gpu in (("fx-base", "KILL", 9, False), ("fx-answer", "TERM", 15, True)):
            with self.subTest(where=where, signal=signal):
                self.write_exam(checks=[self.killed_on(where, signal, kill="sh -c 'kill -%s $$'", gpu=gpu)])
                self.a_kill_leaves_the_exam_as_it_was(where, number)
        self.write_exam(checks=[self.killed_on("fx-answer", "139", kill="sh -c 'exit %s'")])  # the program crashed on its own there, and that is a verdict
        exams.verify("fx", self.config, note=self.notes.append)
        write(self.scratch, "the-memory-is-full", "")
        with self.assertRaisesRegex(exams.ExamError, "check five breaks the rule \"the answer passes every check\": .* exited 139, expected 0"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNone(exams.load("fx")["verified"])

    def a_kill_leaves_the_exam_as_it_was(self, where: str, number: int) -> None:
        """The exam `fx`, whose check `five` is the one of `killed_on(where)`, is verified while there is room, then with the memory full, then again."""
        exams.verify("fx", self.config, note=self.notes.append)
        before = self.exam_text()
        self.assertIsNotNone(json.loads(before)["verified"])
        write(self.scratch, "the-memory-is-full", "")
        with self.assertRaisesRegex(exams.KilledError, rf"^exam fx: check five was killed by signal {number} on {where} \(.*five\.log\): .*run `scripts/overgear exams verify fx` again$"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(self.exam_text(), before)
        self.assertTrue(self.lock_is_free())
        self.assertIsNone(self.engine.holder)  # the reservation too
        os.unlink(self.full)
        exams.verify("fx", self.config, note=self.notes.append)

    def test_an_exit_code_that_a_check_names_itself_is_no_kill(self):
        """A check of an engine that ends well on SIGTERM may expect 143, and one that counts may fail with 137 on the base: nobody would ever verify an exam that has one."""
        ends = self.check("ends-on-term", False, argv=["sh", "-c", "exit 143"], expect={"exit": 143})
        proof = self.check("proof", True, argv=["sh", "-c", "grep -q five \"$1/src/core.c\" || exit 137", "sh", "{tree}"], base_exit=137)
        self.write_exam(checks=[ends, proof])
        self.assertIsNotNone(exams.verify("fx", self.config, note=self.notes.append))

    def test_a_rule_that_broke_before_a_kill_is_said(self):
        """The kill of a later check was all that `verify` told: the rule that had broken was lost, and the exam went on running on its old record."""
        for gpu in (False, True):
            with self.subTest(gpu=gpu):
                self.write_exam(checks=[self.check("four", True, argv=["sh", "-c", "test -e \"$2\" || grep -q five \"$1/src/core.c\"", "sh", "{tree}", os.path.join(self.scratch, "the-memory-is-full")], gpu=gpu),
                                        self.killed_on("fx-answer", "KILL", gpu=gpu), self.check("never-run", False, argv=["true"], gpu=True)])
                exams.verify("fx", self.config, note=self.notes.append)
                self.assertIsNotNone(exams.load("fx")["verified"])
                write(self.scratch, "the-memory-is-full", "")
                log = self.spy_checks()
                with self.assertRaises(exams.ExamError) as caught:
                    exams.verify("fx", self.config, note=self.notes.append)
                summary, *lines = str(caught.exception).split("\n")
                self.assertEqual(summary, "exam fx is not verified: 1 rule is broken")
                self.assertRegex(lines[0], r'^  - check four breaks the rule "a took-effect check fails on the unchanged base": it passes there, on fx-base')
                self.assertRegex(lines[1], r"^  \(the rest was not run: check five was killed by signal 9 on fx-answer \(.*five\.log\): the machine ended it")
                self.assertEqual(len(lines), 2)
                self.assertEqual([(name, variant) for name, variant, _ in log], [("four", "fx-answer"), ("four", "fx-base"), ("five", "fx-answer")])
                self.assertIsNone(exams.load("fx")["verified"])
                self.assertTrue(self.lock_is_free())
                self.assertIsNone(self.engine.holder)
                os.unlink(self.full)

    def test_a_kill_beside_a_launcher_that_dropped_the_reservation_takes_nothing_from_the_exam(self):
        """The rule may have broken because the launcher had loaded a model beside the check, and the memory may be full for the same reason."""
        self.write_exam(checks=[self.check("five-gpu", True, gpu=True), self.killed_on("fx-base", "KILL", gpu=True)])
        verified = exams.verify("fx", self.config, note=self.notes.append)
        write(self.scratch, "the-memory-is-full", "")
        real_run = checks.run

        def run(check, variant, config, out_dir, **options):
            found = real_run(check, variant, config, out_dir, **options)
            if check["name"] == "five-gpu":
                return {**found, "passed": False, "exit": 1, "why": "no room on the card"}
            self.engine.dropped = True
            return found

        with mock.patch.object(checks, "run", run), self.assertRaises(launcher.LauncherError) as raised:
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
        self.assertEqual(exams.load("fx")["verified"], verified)

    def test_a_build_that_the_machine_ended_leaves_the_exam_as_it_was_too(self):
        self.write_exam()
        verified = exams.verify("fx", self.config, note=self.notes.append)
        for end in ("the build of variant fx-answer failed (build-fake.sh exited -9); the last 40 lines of build.log:\nmaking core",
                    "the build of variant fx-answer failed (build-fake.sh exited 143); the last 40 lines of build.log:\nmaking core", "the build of variant fx-answer timed out after 3600 s"):
            with self.subTest(end=end), mock.patch.object(variants, "build", side_effect=variants.VariantError(end)):
                with self.assertRaises(variants.VariantError):
                    exams.verify("fx", self.config, note=self.notes.append)
                self.assertEqual(exams.load("fx")["verified"], verified)
        own = "the build of variant fx-answer failed (build-fake.sh exited 1); the last 40 lines of build.log:\na test program timed out after 3 s"  # the log's words are not the build's end
        with mock.patch.object(variants, "build", side_effect=variants.VariantError(own)), self.assertRaises(variants.VariantError):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNone(exams.load("fx")["verified"])

    def test_a_took_effect_check_must_give_its_base_exit_on_the_base(self):
        """`grep` of a word the base lacks exits 1: with a `base_exit` of 3 the check failed for another reason than the one it names."""
        self.write_exam(checks=[self.check("five", True, base_exit=3)])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        message = str(caught.exception)
        self.assertIn("check five breaks the rule \"a took-effect check fails on the unchanged base\"", message)
        self.assertRegex(message, r"it exited 1 on fx-base, and its base_exit says 3 \(.*five\.log\)")
        self.assertIsNone(exams.load("fx")["verified"])
        self.write_exam(checks=[self.check("five", True, base_exit=1)])  # the exit code it does give there
        exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNotNone(exams.load("fx")["verified"])

    def test_a_took_effect_check_must_measure_on_the_base(self):
        """The batch refuses a job whose check failed on the base without printing what it compares (`base_stdout_matches`): `verify` finds that out before a driver is asked."""
        argv = ["sh", "-c", "grep -c int \"$1/src/core.c\"; grep -q five \"$1/src/core.c\"", "sh", "{tree}"]
        self.write_exam(checks=[self.check("five", True, argv=argv, base_stdout_matches=r"^kernels: \d+$")])
        with self.assertRaisesRegex(exams.ExamError, "check five did not measure on the base"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.write_exam(checks=[self.check("five", True, argv=argv, base_stdout_matches=r"^\d+$")])
        self.assertIsNotNone(exams.verify("fx", self.config, note=self.notes.append))

    def test_an_exam_whose_goal_cannot_be_read_is_refused_before_anything_is_built(self):
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT.replace("\n---\n", "\n"))
        self.write_exam()
        with self.assertRaisesRegex(exams.ExamError, "no line of three dashes"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertFalse(os.path.exists(os.path.join(self.lab, "variants")))

    def test_the_old_version_of_a_port_must_not_apply_cleanly_to_the_new_base(self):
        self.write_exam(self.port_data("fq", old=CLEAN_TEXT))
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fq", self.config, note=self.notes.append)
        message = str(caught.exception)
        self.assertIn("exam fq is not verified: 1 rule is broken", message)
        self.assertIn("the old version of a port does not apply cleanly to the new base", message)
        self.assertIn("the old version %s applies cleanly to fq-base" % OLD, message)
        self.assertIn("not a port exam", message)
        self.assertIsNone(exams.load("fq")["verified"])
        # the check is `git apply --check`: the tree of the base is as it was built
        self.assertEqual(git(variants.load("fq-base")["tree"]["dest"], "status", "--porcelain"), "")
        self.assertNotIn("four(int)", read(variants.load("fq-base")["tree"]["dest"], "src/core.c"))

    def test_the_old_version_that_conflicts_is_what_a_port_exam_needs(self):
        self.write_exam(self.port_data())  # its old version names two(long): one hunk is rejected
        exams.verify("fp", self.config, note=self.notes.append)
        self.assertIsNotNone(exams.load("fp")["verified"])
        self.assertEqual(git(variants.load("fp-base")["tree"]["dest"], "status", "--porcelain"), "")

    def test_a_patch_exam_is_not_asked_about_a_change(self):
        self.write_exam()
        exams.verify("fx", self.config, note=self.notes.append)  # no `change`: the rule is for ports

    def test_the_gpu_is_not_taken_once_a_rule_has_broken(self):
        log = self.spy_checks()
        self.write_exam(checks=[self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"]), self.check("five-gpu", True, gpu=True)])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIn("check four", str(caught.exception))
        self.assertIn("the checks that need the GPU were not run", str(caught.exception))
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])
        self.assertEqual([name for name, _, _ in log], ["four", "four"])  # on the answer and on the base; `five-gpu` never ran

    def test_a_failed_verify_clears_the_verified_record(self):
        self.write_exam()
        exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNotNone(exams.load("fx")["verified"])
        # the exam changes into one that is broken: its took-effect check passes on the base now
        data = exams.load("fx")
        data["checks"] = [self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"])]
        self.write_exam(data)
        with self.assertRaisesRegex(exams.ExamError, "exam fx is not verified"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNone(exams.load("fx")["verified"])
        self.assertEqual(json.loads(self.exam_text())["verified"], None)
        self.assertEqual(self.exam_text(), json.dumps({**data, "verified": None}, indent=1) + "\n")
        self.campaigns()
        with self.assertRaisesRegex(exams.ExamError, "exam fx is not verified: run"):  # so that it does not run
            self.started()

    def test_a_build_that_fails_clears_the_record_and_a_launcher_that_does_not_answer_does_not(self):
        self.write_exam()
        exams.verify("fx", self.config, note=self.notes.append)
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT.replace("+int five(void);", "+SYNTAX ERROR"))
        with self.assertRaises(variants.VariantError):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNone(exams.load("fx")["verified"])
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT)
        self.write_exam(checks=[self.check("five", True), self.check("five-gpu", True, gpu=True)])
        exams.verify("fx", self.config, note=self.notes.append)
        verified = exams.load("fx")["verified"]
        self.assertIsNotNone(verified)
        # a reservation that fails is no verdict on the exam
        with mock.patch.object(series, "hold_gpu", side_effect=launcher.LauncherError(503, "busy", "the launcher is busy")):
            with self.assertRaises(launcher.LauncherError):
                exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(exams.load("fx")["verified"], verified)

    def test_a_reservation_lost_between_the_gpu_checks_stops_the_verification_and_leaves_the_exam_as_it_was(self):
        """The other holders of the GPU (the series, the numerics, the duel, the probe) look at their reservation between their steps; a check that runs after the launcher dropped
        it runs beside whatever the launcher loaded for the next request, and what it says of the exam is no verdict."""
        self.write_exam(checks=[self.check("five-gpu", True, gpu=True), self.check("also-gpu", True, gpu=True)])
        exams.verify("fx", self.config, note=self.notes.append)
        verified = exams.load("fx")["verified"]
        real_reservation, holds, ran = launcher.reservation, [], []

        @contextlib.contextmanager
        def reservation(*args, **kwargs):
            with real_reservation(*args, **kwargs):
                holds.append(launcher.Hold("r1"))
                yield holds[0]

        real_run = checks.run

        def run(check, variant, config, out_dir, **options):
            ran.append((check["name"], variant["id"]))
            found = real_run(check, variant, config, out_dir, **options)
            if check["gpu"]:
                holds[0].why = "the launcher holds no GPU reservation for this command any more (test)"
                holds[0].lost.set()  # it went while the first GPU check ran
            return found

        with mock.patch.object(launcher, "reservation", reservation), mock.patch.object(checks, "run", run), self.assertRaises(launcher.LauncherError) as raised:
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
        self.assertEqual(ran, [("five-gpu", "fx-answer")])  # not its run on the base, not the other check
        self.assertEqual(exams.load("fx")["verified"], verified)
        self.assertTrue(self.lock_is_free())

    def test_a_reservation_lost_during_the_last_gpu_check_is_seen_before_the_verdict(self):
        """Nothing came after the last check to look at the reservation: an exam was verified, or its record taken away, on a check that had shared the card."""
        self.write_exam(checks=[self.check("five-gpu", True, gpu=True)])
        exams.verify("fx", self.config, note=self.notes.append)
        verified = exams.load("fx")["verified"]
        real_run = checks.run
        for passed in (True, False):
            with self.subTest(passed=passed):
                def run(check, variant, config, out_dir, **options):
                    found = real_run(check, variant, config, out_dir, **options)
                    if variant["id"] == "fx-base":  # the last of them: the took-effect check on the base
                        self.engine.dropped = True  # the renewal thread asks every 40 s: only a question now can tell
                        return {**found, "passed": passed}
                    return found

                with mock.patch.object(checks, "run", run), self.assertRaises(launcher.LauncherError) as raised:
                    exams.verify("fx", self.config, note=self.notes.append)
                self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
                self.assertEqual(exams.load("fx")["verified"], verified)

    def test_a_build_that_fails_is_refused_and_writes_nothing(self):
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT.replace("+int five(void);", "+SYNTAX ERROR"))
        self.write_exam(checks=[self.check("five", True, argv=["grep", "-q", "SYNTAX", "{tree}/src/core.c"])])
        with self.assertRaisesRegex(variants.VariantError, "fx-answer failed"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNone(exams.load("fx")["verified"])

    def test_the_checks_that_need_the_gpu_run_inside_the_hold_and_the_others_outside_it(self):
        log = self.spy_checks()
        self.write_exam(checks=[self.check("five", True), self.check("five-gpu", True, gpu=True)])
        exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(sorted(log), sorted([("five", "fx-base", False), ("five", "fx-answer", False),
                                              ("five-gpu", "fx-base", True), ("five-gpu", "fx-answer", True)]))
        self.assertEqual(self.engine.asked("/api/gpu/reserve", "/api/gpu/release"), ["/api/gpu/reserve", "/api/gpu/release"])
        self.assertTrue(self.lock_is_free())
        self.assertIsNone(self.engine.holder)

    def test_only_the_took_effect_checks_run_on_the_base(self):
        log = self.spy_checks()
        self.write_exam(checks=[self.check("five", True), self.check("four", False, argv=["grep", "-q", "four", "{tree}/src/core.c"])])
        exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(sorted((name, variant) for name, variant, _ in log), [("five", "fx-answer"), ("five", "fx-base"), ("four", "fx-answer")])

    def test_a_record_of_the_old_kind_does_not_stop_the_exam_from_being_verified_again(self):
        """`verified` is what `verify` replaces: a file whose record has no `exam_sha256` (written before the record covered the file) is read without it."""
        old = dict(self.exam_data(), verified={"date": "2026-12-09", "base_variant_sha256": "0" * 64, "answer_variant_sha256": "1" * 64})
        self.write_exam(old)
        with self.assertRaisesRegex(exams.ExamError, "exam_sha256"):
            exams.load("fx")  # everything else that reads the file refuses it
        self.assertIsNone(exams.load("fx", record=False)["verified"])
        done = exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(sorted(done), ["answer_variant_sha256", "base_variant_sha256", "date", "exam_sha256"])
        self.assertEqual(exams.load("fx")["verified"], done)
        # and one that fails to verify leaves no old record behind
        self.write_exam(dict(old, checks=[self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"])]))
        with self.assertRaisesRegex(exams.ExamError, "exam fx is not verified"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIsNone(exams.load("fx")["verified"])

    def test_verifying_again_builds_again_and_refreshes_the_record(self):
        self.write_exam()
        first = exams.verify("fx", self.config, note=self.notes.append)
        second = exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual((second["base_variant_sha256"], second["answer_variant_sha256"]),
                         (first["base_variant_sha256"], first["answer_variant_sha256"]))  # the same fake build

    def test_an_exam_that_is_edited_while_it_is_verified_stays_as_it_was_saved(self):
        """What was proved is the exam that was read when the verification began: neither its record nor the loss of one is for the file that somebody has saved since."""
        fails = [self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"])]
        edited = json.dumps(self.exam_data(files_hint=["src/other.c"]), indent=2)
        for what, data, found in (("it passes", self.exam_data(), ""), ("it fails", self.exam_data(checks=fails), r"exam fx is not verified: 1 rule is broken\n.*\n")):
            for saved in (edited, edited[:-20]):  # whole, or half written
                with self.subTest(what=what, saved=saved[-20:]):
                    self.write_exam(data)
                    self.while_verifying("fx", lambda: write(self.exams_dir, "fx.json", saved))
                    with self.assertRaisesRegex(exams.ExamError, "^%sexam fx was changed while it was verified: .*exams verify fx` again$" % found):
                        exams.verify("fx", self.config, note=self.notes.append)
                    self.assertEqual(self.exam_text(), saved)
        self.assertFalse(any("exam fx verified" in note for note in self.notes), self.notes)

    def test_an_exam_that_is_removed_while_it_is_verified_is_not_written_again(self):
        self.write_exam()
        self.while_verifying("fx", lambda: os.unlink(exams.exam_path("fx")))
        with self.assertRaisesRegex(exams.ExamError, "^exam fx was changed while it was verified"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(os.listdir(self.exams_dir), [])

    def test_a_record_that_changes_while_the_exam_is_verified_is_no_edit(self):
        """Another verification of the same exam has ended: the record is what a verification replaces."""
        self.write_exam()
        self.while_verifying("fx", lambda: self.write_exam(verified={"date": "2026-12-09", **dict.fromkeys(exams.VERIFIED_KEYS[1:], "0" * 64)}))
        done = exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(exams.load("fx")["verified"], done)


class WrongTest(ExamsBase):
    """An exam that cannot tell a right patch from a wrong one is worse than none: `wrong` names mistakes, and `verify` proves that a check fails for each."""

    spy_checks = VerifyTest.spy_checks
    killed_on = VerifyTest.killed_on

    def exact(self, **options) -> dict:
        """The check that reads the whole line, where `five` only looks for the name."""
        return self.check("five-takes-nothing", False, argv=["sh", "-c", "! grep five \"$1/src/core.c\" || grep -q 'five(void)' \"$1/src/core.c\"", "sh", "{tree}"], **options)

    def test_a_mistake_that_a_check_sees_proves_the_exam_and_its_variant_is_deleted(self):
        log = self.spy_checks()
        self.write_exam(checks=[self.check("five", True), self.exact()], wrong=[self.write_wrong("takes-an-int.patch"), self.write_wrong("takes-a-long.patch", "int five(long);")])
        done = exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(exams.load("fx")["verified"], done)
        self.assertEqual([(name, variant) for name, variant, _ in log if "wrong" in variant],
                         [("five", "fx-wrong-takes-an-int"), ("five-takes-nothing", "fx-wrong-takes-an-int"), ("five", "fx-wrong-takes-a-long"), ("five-takes-nothing", "fx-wrong-takes-a-long")])
        said = [note for note in self.notes if "wrong patch" in note]
        self.assertEqual(len(said), 2)
        self.assertRegex(said[0], r"^exam fx, wrong patch takes-an-int\.patch: check five-takes-nothing fails, as it must: exited 1, expected 0$")
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "variants"))), ["fx-answer", "fx-base"])  # the two that a run needs

    def test_a_mistake_that_every_check_passes_breaks_the_exam_and_its_variant_stays(self):
        self.write_exam(checks=[self.check("five", True)], wrong=[self.write_wrong("takes-an-int.patch")])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        message = str(caught.exception)
        self.assertIn("exam fx is not verified: 1 rule is broken", message)
        self.assertIn("some check fails for every wrong patch", message)
        self.assertIn("none fails on fx-wrong-takes-an-int, so the exam takes the mistake of takes-an-int.patch for a right change", message)
        self.assertIsNone(exams.load("fx")["verified"])
        # what was tried is the answer with the mistake on it
        text = read(variants.load("fx-wrong-takes-an-int")["tree"]["dest"], "src/core.c")
        self.assertIn("int five(int);", text)
        self.assertIn("int four(int);", text)

    def test_a_check_that_does_not_finish_has_not_seen_the_mistake(self):
        slow = self.check("slow", False, argv=["sh", "-c", "grep -q 'five(int)' \"$1/src/core.c\" && sleep %d; true" % fast.LIVES_S, "sh", "{tree}"], timeout_s=1)
        self.write_exam(checks=[self.check("five", True), slow], wrong=[self.write_wrong("takes-an-int.patch")])
        real = checks.run

        def run(check, variant, *args, **options):  # the second is for the run that hangs: where the check ends, a loaded machine may take longer to start it
            return real(check if "wrong" in variant["id"] else dict(check, timeout_s=fast.LIVES_S), variant, *args, **options)

        with mock.patch.object(checks, "run", run), self.assertRaisesRegex(exams.ExamError, "none fails on fx-wrong-takes-an-int"):
            exams.verify("fx", self.config, note=self.notes.append)

    def test_a_check_that_the_machine_kills_has_not_seen_the_mistake_and_leaves_the_exam_as_it_was(self):
        """No check of this exam sees the mistake: the kill was the only one that "failed, as it must", and the exam was verified by it."""
        self.write_exam(checks=[self.killed_on("fx-wrong-takes-an-int", "KILL")], wrong=[self.write_wrong("takes-an-int.patch")])
        before = self.exam_text()
        write(self.scratch, "the-memory-is-full", "")
        with self.assertRaisesRegex(exams.KilledError, r"^exam fx: check five was killed by signal 9 on fx-wrong-takes-an-int \("):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(self.exam_text(), before)
        self.assertNotIn("as it must", "\n".join(self.notes))
        os.unlink(self.full)
        with self.assertRaisesRegex(exams.ExamError, "none fails on fx-wrong-takes-an-int"):  # what the exam is on a machine that has room
            exams.verify("fx", self.config, note=self.notes.append)

    def test_a_mistake_that_every_check_passed_is_said_also_when_the_machine_kills_a_check_on_the_next_one(self):
        """The rule is broken as soon as the last check has passed on the mistake: it was asked for after the last mistake, so a kill on the second lost it, and the exam kept its record."""
        wrong = [self.write_wrong("has-a-comment.patch", "int five(void); /* comment */"), self.write_wrong("takes-an-int.patch")]
        for gpu in (False, True):
            with self.subTest(gpu=gpu):
                self.write_exam(checks=[self.killed_on("fx-wrong-takes-an-int", "KILL", gpu=gpu)], wrong=wrong)
                self.edit_sealed(dict(exams.load("fx"), verified={"date": "2026-12-09", "base_variant_sha256": "0" * 64, "answer_variant_sha256": "1" * 64}))
                write(self.scratch, "the-memory-is-full", "")
                with self.assertRaises(exams.ExamError) as caught:
                    exams.verify("fx", self.config, note=self.notes.append)
                message = str(caught.exception)
                self.assertIn("exam fx is not verified: 1 rule is broken\n", message)
                self.assertIn("none fails on fx-wrong-has-a-comment, so the exam takes the mistake of has-a-comment.patch for a right change", message)
                self.assertRegex(message, r"\n  \(the rest was not run: check five was killed by signal 9 on fx-wrong-takes-an-int \(")
                self.assertIsNone(exams.load("fx")["verified"])

    def test_a_mistake_that_does_not_apply_to_the_answer_is_named_and_not_built(self):
        write(self.exams_dir, "fx/of-the-base.patch", "A diff of another tree.\n\n" + WRONG_DIFF.replace("-int five(void);", "-int six(void);"))
        self.write_exam(checks=[self.check("five", True), self.exact(gpu=True)], wrong=["of-the-base.patch"])
        with self.assertRaises(exams.ExamError) as caught:
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertIn("of-the-base.patch does not apply to the tree of fx-answer", str(caught.exception))
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "variants"))), ["fx-answer", "fx-base"])
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])

    def test_the_gpu_is_asked_only_for_the_mistakes_that_the_other_checks_do_not_see_and_once(self):
        log = self.spy_checks()
        self.write_exam(checks=[self.exact(), self.check("five", True, gpu=True), self.check("no-comment", False, gpu=True, argv=["sh", "-c", "! grep -q comment \"$1/src/core.c\"", "sh", "{tree}"])],
                        wrong=[self.write_wrong("takes-an-int.patch"), self.write_wrong("has-a-comment.patch", "int five(void); /* comment */")])
        exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual([entry for entry in log if "wrong" in entry[1]],
                         [("five-takes-nothing", "fx-wrong-takes-an-int", False), ("five-takes-nothing", "fx-wrong-has-a-comment", False),
                          ("five", "fx-wrong-has-a-comment", True), ("no-comment", "fx-wrong-has-a-comment", True)])
        self.assertEqual(self.engine.asked("/api/gpu/reserve", "/api/gpu/release"), ["/api/gpu/reserve", "/api/gpu/release"])

    def test_the_mistakes_are_not_built_for_an_exam_that_another_rule_broke(self):
        self.write_exam(checks=[self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"])], wrong=[self.write_wrong("takes-an-int.patch")])
        with self.assertRaisesRegex(exams.ExamError, "1 rule is broken"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "variants"))), ["fx-answer", "fx-base"])

    def test_a_check_may_compare_with_the_base_that_the_change_cannot_touch(self):
        """`{base_bin}` and `{base_tree}` are what a batch gives the checks of a job; `verify` refused them, so an exam could not have a check with one side the change does not reach."""
        same = self.check("three-as-in-the-base", False, argv=["sh", "-c", "test -d \"$3\" && [ \"$(grep three \"$1/src/core.c\")\" = \"$(grep three \"$2/src/core.c\")\" ]", "sh",
                                                               "{base_tree}", "{tree}", "{base_bin}"])
        self.write_exam(checks=[self.check("five", True), same])
        self.assertIsNotNone(exams.verify("fx", self.config, note=self.notes.append))
        diff = WRONG_DIFF.replace("ADDED", "int five(void);").replace("-int five(void);\n+int five(void);", " int five(void);").replace(" int three(void);", "-int three(void);\n+int three(int);")
        write(self.exams_dir, "fx/three-too.patch", "The change touches three.\n\n" + diff)
        self.write_exam(checks=[self.check("five", True), same], wrong=["three-too.patch"])
        self.assertIsNotNone(exams.verify("fx", self.config, note=self.notes.append))

    def test_an_exam_whose_wrong_patch_was_edited_does_not_run(self):
        self.verified(self.exam_data(checks=[self.check("five", True), self.exact()], wrong=[self.write_wrong("takes-an-int.patch")]))
        self.campaigns()
        self.assertEqual(self.started(), "e1")
        self.write_wrong("takes-an-int.patch", "int five(long);")
        with self.assertRaisesRegex(exams.ExamError, r"exam fx changed since it was verified.*exams verify fx"):
            self.started()

    def test_a_wrong_patch_that_is_edited_while_the_exam_is_verified_is_not_taken_for_the_one_that_was_tried(self):
        """`five` alone does not see a mistake that `five-takes-nothing` sees; the record would say that the edited one was tried."""
        self.write_exam(checks=[self.check("five", True), self.exact()], wrong=[self.write_wrong("takes-an-int.patch")])
        before = self.exam_text()
        self.while_verifying("fx", lambda: self.write_wrong("takes-an-int.patch", "int five(void); /* no mistake */"))
        with self.assertRaisesRegex(exams.ExamError, "^exam fx was changed while it was verified"):
            exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(self.exam_text(), before)
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "variants"))), ["fx-answer", "fx-base"])


class StartTest(ExamsBase):
    def test_unverified_exam_does_not_run(self):
        self.write_exam()
        self.campaigns()
        with self.assertRaisesRegex(exams.ExamError, r"fx is not verified.*exams verify fx"):
            self.started()
        self.nothing_was_made()
        self.assertEqual(self.asked, [])

    def test_an_exam_whose_variants_changed_since_it_was_verified_does_not_run(self):
        self.verified(self.exam_data())
        data = exams.load("fx")
        data["verified"] = dict(data["verified"], answer_variant_sha256="0" * 64)
        self.write_exam(data)
        self.campaigns()
        with self.assertRaisesRegex(exams.ExamError, r"fx.*answer.*changed since it was verified"):
            self.started()
        shutil.rmtree(variants.variant_dir("fx-base"))
        data["verified"] = exams.load("fx")["verified"]
        self.write_exam(data)
        with self.assertRaisesRegex(exams.ExamError, r"fx.*no variant fx-base"):
            self.started()
        self.nothing_was_made()

    def test_an_exam_whose_variants_were_built_at_another_pin_or_from_other_patches_does_not_run(self):
        """PROCEDURE says an exam must be made again after a bump; the answer variant of a verified exam stays intact on the disk, and the job of a run is made at the pin of today."""
        self.verified(self.exam_data(speed=speed()))
        self.campaigns()
        self.assertEqual(self.started(), "e1")
        script = pathlib.Path(self.script)
        original = script.read_text()
        script.write_text(re.sub(r"(?m)^PIN=[0-9a-f]{40}", "PIN=" + "7" * 40, original))
        with self.assertRaisesRegex(exams.ExamError, r"fx: the base variant was built from a tree that a tree made now would not be \(it was made at [0-9a-f]{12} and build-fake.sh pins 777777777777 now\).*verify fx. again"):
            self.started()
        script.write_text(original)
        self.assertEqual(self.started(), "e2")
        patch = pathlib.Path(trees.FAMILIES["fake"].patch_dir) / PATCH_ONE
        text = patch.read_text()
        patch.write_text(text + "\n")
        with self.assertRaisesRegex(exams.ExamError, rf"fx: the base variant was built from a tree .*\(its patch {PATCH_ONE} is not the file it was made with"):
            self.started()
        patch.write_text(text)
        os.unlink(patch)
        with self.assertRaisesRegex(exams.ExamError, rf"its patch {PATCH_ONE} is not a file of fake-patches any more"):
            self.started()

    def test_an_exam_whose_file_changed_since_it_was_verified_does_not_run(self):
        """`verified` covers the exam file, not only its two variants: a check, a base patch or the answer that is edited afterwards is not what was proved."""
        self.verified(self.exam_data(speed=speed()))
        self.campaigns()
        self.assertEqual(self.started(), "e1")  # as it was verified, it runs
        verified = exams.load("fx")["verified"]
        for what, change in (("a check weakened", {"checks": [self.check("five", True, argv=["true"])]}),
                             ("a check added", {"checks": [self.check("five", True), self.check("four", False, argv=["true"])]}),
                             ("a base patch dropped", {"base_patches": [PATCH_ONE]}),
                             ("another answer", {"answer": "scripts/fake-patches/" + PATCH_TWO, "base_patches": [PATCH_ONE]}),
                             ("a speed block", {"speed": speed(workloads=("u2", "w5"))}),
                             ("the hint", {"files_hint": ["src/other.c"]})):
            with self.subTest(what):
                self.write_exam(dict(self.exam_data(speed=speed()), verified=verified, **change))
                with self.assertRaisesRegex(exams.ExamError, r"exam fx changed since it was verified.*exams verify fx"):
                    self.started()
        self.write_exam(dict(self.exam_data(speed=speed()), verified=dict(verified, date="2027-01-01")))  # the date is not the exam
        self.assertEqual(self.started(), "e2")
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "exams"))), ["e1", "e2"])  # the refusals made no run directory

    def test_a_verify_that_follows_an_edit_makes_the_exam_run_again(self):
        self.verified(self.exam_data())
        self.campaigns()
        self.write_exam(dict(exams.load("fx"), files_hint=["src/other.c"]))
        with self.assertRaisesRegex(exams.ExamError, "changed since it was verified"):
            self.started()
        exams.verify("fx", self.config, note=self.notes.append)
        self.assertEqual(self.started(), "e1")

    def test_the_caller_is_told_the_run_before_its_batch_starts(self):
        """A pause finds the batch through what the caller wrote of the run (`overgear.brain`), from the first second."""
        self.verified(self.exam_data())
        order: list = []
        with mock.patch.object(jobs, "submit", side_effect=lambda dossier, argv: order.append(argv) or "j1"), mock.patch.object(jobs, "announce"):
            exams.start("local", None, self.config, self.notes.append, made=lambda run_id: order.append((run_id, exams.load_run(run_id)["batch"])))
        self.assertEqual(order, [("e1", "b1"), ["batch", "run", "b1", "--here"]])

    def test_what_a_run_cannot_be_made_of_is_refused_before_anything_is_made(self):
        self.verified(self.exam_data())
        self.campaigns()
        for driver, only, pattern in (("nobody", None, "unknown driver"), ("local", ["nothing"], "no exam nothing"), ("local", [], "no exam")):
            with self.subTest(driver=driver, only=only):
                with self.assertRaisesRegex(exams.ExamError, pattern):
                    self.started(driver, only)
        self.nothing_was_made()
        with mock.patch.object(exams, "EXAMS_DIR", os.path.join(self.scratch, "empty")):
            with self.assertRaisesRegex(exams.ExamError, "no exams"):
                self.started()

    def test_run_makes_one_job_and_one_campaign_per_model(self):
        both = self.exam_data("fa", speed=speed(workloads=("u2", "w5")))
        same = self.exam_data("fb", speed=speed(), files_hint=["src/core.c", "src/extra.c"])
        other = self.port_data("fc", speed=speed(OTHER, "llama-vulkan", 8192, ("u2",), options={"ubatch": 256}, config_patch=KV_PATCH))
        silent = self.exam_data("fd")  # no speed grade
        self.verified(both, same, other, silent)
        self.campaigns()
        run_id = self.started()
        self.assertEqual(run_id, "e1")
        # one campaign per model, named after the run and the model, made once whatever the number of exams on it
        self.assertEqual(sorted(self.asked), sorted([(BRAIN, 4096, "exams-e1-" + BRAIN), (OTHER, 8192, "exams-e1-" + OTHER)]))
        for slug, model, context in (("exams-e1-" + BRAIN, BRAIN, 4096), ("exams-e1-" + OTHER, OTHER, 8192)):
            self.assertEqual(Campaign.open(paths.campaign_root(), slug).state["invariants"]["context"], context)
        # one code job per exam, labelled with it, for the one driver
        record = self.run_record()
        self.assertEqual(list(record), ["id", "driver", "model", "exams", "exam_sha256", "left_out", "unmeasured", "codes", "batch", "campaigns"])
        self.assertEqual((record["id"], record["driver"], record["exams"], record["batch"]), ("e1", "local", ["fa", "fb", "fc", "fd"], "b1"))
        self.assertEqual(record["exam_sha256"], {exam_id: exams.exam_sha256(exams.load(exam_id)) for exam_id in record["exams"]})
        self.assertEqual((record["left_out"], record["unmeasured"]), ({}, []))
        self.assertEqual(record["codes"], {"fa": "c1", "fb": "c2", "fc": "c3", "fd": "c4"})
        self.assertEqual(record["campaigns"], {BRAIN: "exams-e1-" + BRAIN, OTHER: "exams-e1-" + OTHER})
        for exam_id, code_id in record["codes"].items():
            job = code.load(code_id)
            exam = exams.load(exam_id)
            self.assertEqual((job["label"], job["drivers"], job["kind"], job["family"], job["state"]), (exam_id, ["local"], exam["kind"], "fake", "new"))
            self.assertEqual((job["goal"], job["files_hint"], [patch["name"] for patch in job["tree"]["patches"]]),
                             (exams.goal(exam), exam["files_hint"], exam["base_patches"]))
            self.assertEqual([check["name"] for check in job["checks"]], [check["name"] for check in exam["checks"]])
        # a port exam is given the old version as its change, whose rejected hunk is in the task
        self.assertIn("two(long)", read(code.job_dir("c3"), "TASK.md"))
        self.assertFalse(code.load("c3")["driverless"])
        # the batch: its jobs, no Claude, and one speed entry for each exam that has a speed block
        data = self.data("b1")
        self.assertEqual((data["codes"], data["claude_cap"], data["state"]), (["c1", "c2", "c3", "c4"], 0, "new"))
        self.assertEqual(data["budget_minutes"], batch.DEFAULT_BUDGET_MINUTES)
        self.assertEqual([(entry["code"], entry["exam"], entry["campaign"], entry["sid"], entry["old_variant"], entry["state"]) for entry in data["speed"]],
                         [("c1", "fa", "exams-e1-" + BRAIN, "exam-fa", "fa-answer", "waiting"),
                          ("c2", "fb", "exams-e1-" + BRAIN, "exam-fb", "fb-answer", "waiting"),
                          ("c3", "fc", "exams-e1-" + OTHER, "exam-fc", "fc-answer", "waiting")])
        self.assertEqual(data["speed"][0]["spec"], {"model_id": BRAIN, "engine": "strata-q4", "options": {"max_context": 4096}, "config_patch": None,
                                                    "workloads": ["u2", "w5"]})
        self.assertEqual(data["speed"][2]["spec"], {"model_id": OTHER, "engine": "llama-vulkan", "options": {"max_context": 8192, "ubatch": 256},
                                                    "config_patch": KV_PATCH, "workloads": ["u2"]})
        # the runner is started as the detached job `batch run` starts
        self.assertEqual(self.submit.call_count, 1)
        self.assertEqual((self.submit.call_args.args[0].id, self.submit.call_args.args[1]), ("b1", ["batch", "run", "b1", "--here"]))
        self.assertEqual(self.announce.call_args.args[1:], ("j1",))
        self.assertEqual(self.announce.call_args.kwargs, {"command": "batch wait"})
        # a second run is another run, with campaigns and jobs of its own
        self.assertEqual(self.started(), "e2")
        self.assertEqual(self.run_record("e2")["batch"], "b2")
        self.assertEqual(self.run_record("e2")["campaigns"], {BRAIN: "exams-e2-" + BRAIN, OTHER: "exams-e2-" + OTHER})

    def test_a_run_names_the_model_it_grades_and_every_job_runs_on_it(self):
        self.verified(self.exam_data("fa"), self.port_data("fb"))
        self.write_config(overgear={"local_models": {"port": OTHER}})
        record = self.run_record(self.started())  # the brain of the configuration, for a kind that has a model of its own too
        self.assertEqual((record["model"], self.data("b1")["brain"]), (BRAIN, BRAIN))
        record = self.run_record(self.started(model=OTHER))
        self.assertEqual((record["model"], self.data("b2")["brain"]), (OTHER, OTHER))
        self.assertIn("exams run e2: fa, fb, driver local on %s; code jobs c3 c4, batch b2" % OTHER, self.notes)
        self.assertEqual(self.run_batch("b2"), 0)
        self.assertEqual({session["argv"][3] for session in self.sessions}, {OTHER})
        record = self.run_record(self.started("claude"))
        self.assertEqual((record["model"], self.data("b3")["brain"]), (None, None))

    def test_a_model_that_cannot_be_graded_is_refused_before_anything_is_made(self):
        self.verified(self.exam_data("fa"))
        os.unlink(self.installed("gone-q4"))
        for driver, model, pattern in (("local", "nobody", "^nobody is no registered model whose file is on the disk"), ("local", "gone-q4", "^gone-q4 is no registered model"),
                                       ("claude", OTHER, "^a run of claude grades no registered model")):
            with self.subTest(driver=driver, model=model):
                with self.assertRaisesRegex(exams.ExamError, pattern):
                    self.started(driver, model=model)
        self.config["claude_code"] = {}
        with self.assertRaisesRegex(drivers.DriverError, "no brain"):
            self.started()
        self.config["overgear"] = {}  # a run of the other driver needs no brain, and its own model
        with self.assertRaisesRegex(drivers.DriverError, "^name the model that the driver claude runs on in "):
            self.started("claude")
        self.nothing_was_made()

    def test_exams_still_make_their_speed_entries(self):
        """The entry of an exam is the one `batch.speed_entry` makes: the answer's variant against the driver's, on the exam's model, with the
        campaign's context in the options."""
        self.assertFalse(hasattr(exams, "_speed_entry"))  # the batch builds the entries now
        both = self.exam_data("fa", speed=speed(workloads=("u2", "w5")))
        other = self.port_data("fc", speed=speed(OTHER, "llama-vulkan", 8192, ("u2",), options={"ubatch": 256}, config_patch=KV_PATCH))
        self.verified(both, other)
        self.campaigns()
        with mock.patch.object(batch, "speed_entry", wraps=batch.speed_entry) as built:
            self.started()
        self.assertEqual(built.call_count, 2)
        self.assertEqual(self.data("b1")["speed"],
                         [dict(batch.speed_entry("c1", "exams-e1-" + BRAIN, "exam-fa", "fa-answer", BRAIN, "strata-q4", {"max_context": 4096}, ["u2", "w5"],
                                                 exam="fa"), state="waiting", why=None),
                          dict(batch.speed_entry("c2", "exams-e1-" + OTHER, "exam-fc", "fc-answer", OTHER, "llama-vulkan", {"max_context": 8192, "ubatch": 256},
                                                 ["u2"], exam="fc", config_patch=KV_PATCH), state="waiting", why=None)])

    def test_the_batch_has_the_budget_the_run_was_given(self):
        self.verified(self.exam_data("fa"))
        self.campaigns()
        run_id = self.started(budget_minutes=45)
        self.assertEqual(self.data(self.run_record(run_id)["batch"])["budget_minutes"], 45)
        self.assertEqual(self.data("b1")["budget_minutes"], 45)
        for bad in (0, -5, True, 1.5, "60", None):
            with self.subTest(budget=bad):
                with self.assertRaisesRegex(batch.BatchError, "whole number of minutes"):
                    self.started(budget_minutes=bad)
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "code"))), ["c1"])  # a budget that is refused is refused before any job is made
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "exams"))), ["e1"])

    def test_only_picks_exams_and_claude_may_attempt_each_once_more_than_the_run_has_exams(self):
        self.verified(self.exam_data("fa"), self.exam_data("fb"), self.exam_data("fc"))
        self.campaigns()
        run_id = self.started("claude", ["fc", "fa"])
        record = self.run_record(run_id)
        self.assertEqual((record["driver"], record["exams"], record["codes"]), ("claude", ["fa", "fc"], {"fa": "c1", "fc": "c2"}))
        self.assertEqual([code.load(code_id)["drivers"] for code_id in ("c1", "c2")], [["claude"], ["claude"]])
        self.assertEqual(self.data("b1")["claude_cap"], 2)
        self.assertEqual(self.data("b1")["speed"], [])
        self.assertEqual(self.asked, [])  # no exam has a speed block: no model is hashed
        self.assertEqual(self.engine.asked("/api/gpu/reserve"), [])  # and the GPU is not touched

    def test_a_campaign_of_the_same_slug_is_reused_when_it_is_the_same_model_at_the_same_context(self):
        self.verified(self.exam_data("fa", speed=speed()))
        asked = self.campaigns()
        Campaign.create(paths.campaign_root(), self.brain_file, "Q8_0", 4096, "exams-e1-" + BRAIN).record_files(
            [{"path": self.brain_file, "size": 1, "mtime_ns": 1, "sha256": "0" * 64}])
        self.assertEqual(self.started(), "e1")
        self.assertEqual(asked, [])
        self.assertEqual(self.data("b1")["speed"][0]["campaign"], "exams-e1-" + BRAIN)

    def test_a_campaign_of_the_same_slug_for_another_context_is_refused_and_the_run_is_not_left_half_made(self):
        self.verified(self.exam_data("fa", speed=speed()))
        self.campaigns()
        Campaign.create(paths.campaign_root(), self.brain_file, "Q8_0", 2048, "exams-e1-" + BRAIN)
        with self.assertRaisesRegex(exams.ExamError, "context"):
            self.started()
        self.assertFalse(os.path.exists(os.path.join(self.lab, "exams", "e1")))
        self.assertFalse(os.path.exists(os.path.join(self.lab, "code")))

    def test_one_model_at_two_contexts_is_refused(self):
        self.verified(self.exam_data("fa", speed=speed()), self.exam_data("fb", speed=speed(context=8192)))
        self.campaigns()
        with self.assertRaisesRegex(exams.ExamError, "fa.*fb.*context"):
            self.started()
        self.nothing_was_made()

    def test_a_model_that_is_not_registered_leaves_no_run(self):
        self.verified(self.exam_data("fa", speed=speed("not-registered")))
        with self.assertRaisesRegex(exams.ExamError, "not-registered"):
            self.started()
        self.assertFalse(os.path.exists(os.path.join(self.lab, "exams", "e1")))
        self.assertFalse(os.path.exists(os.path.join(self.lab, "code")))

    def test_a_failure_after_the_campaigns_frees_the_run_number(self):
        self.verified(self.exam_data("fa", speed=speed()))
        self.campaigns()
        with mock.patch.object(code, "new", side_effect=code.CodeError("no tree today")):
            with self.assertRaisesRegex(code.CodeError, "no tree today"):
                self.started()
        self.assertFalse(os.path.exists(os.path.join(self.lab, "exams", "e1")))
        self.assertEqual(len(self.asked), 1)  # the campaign was made, and the next run of the number uses it again
        self.assertEqual(self.started(), "e1")
        self.assertEqual(len(self.asked), 1)

    def test_what_the_run_would_stop_on_later_is_refused_before_a_campaign_is_made_or_a_model_hashed(self):
        asked = self.campaigns()
        self.verified(self.exam_data("fa", speed=speed(workloads=("u2", "no-such-workload"))))
        with self.assertRaisesRegex(exams.ExamError, "fa: speed.workloads names no-such-workload.*not a workload"):
            self.started()
        self.edit_sealed(self.exam_data("fa", speed=speed(workloads=("x3",)), verified=exams.load("fa")["verified"]))  # a probe on a Strata engine
        with self.assertRaisesRegex(exams.ExamError, "fa: its speed arm would be refused: .*x3"):
            self.started()
        self.edit_sealed(self.exam_data("fa", speed=speed(engine="no-such-engine"), verified=exams.load("fa")["verified"]))
        with self.assertRaisesRegex(exams.ExamError, "fa: its speed arm would be refused"):
            self.started()
        self.edit_sealed(self.exam_data("fa", speed=speed(config_patch={"gpu": 1}), verified=exams.load("fa")["verified"]))
        with self.assertRaisesRegex(exams.ExamError, "fa: its speed arm would be refused"):
            self.started()
        self.assertEqual(asked, [])
        self.nothing_was_made()

    def test_a_goal_or_an_old_version_that_cannot_be_had_is_refused_before_anything_is_made(self):
        asked = self.campaigns()
        self.verified(self.exam_data("fa", speed=speed()), self.port_data("fb"))
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT.replace("\n---\n", "\n"))
        # an answer edited after the verification is not the file the variant was built from: that is refused before its goal is read (it passed as it was verified)
        with self.assertRaisesRegex(exams.ExamError, "its patch .* is not the file it was made with"):
            self.started()
        write(self.repo, "scripts/fake-patches/" + ANSWER, ANSWER_TEXT)
        write(self.exams_dir, "fb/" + OLD, OLD_TEXT.replace("\n---\n", "\n"))
        self.edit_sealed(exams.load("fb"))
        with self.assertRaisesRegex(exams.ExamError, "the old version of the patch, .* has no line of three dashes"):
            self.started()
        self.assertEqual(asked, [])
        self.nothing_was_made()



DIFF = ("diff --git a/src/core.c b/src/core.c\n--- a/src/core.c\n+++ b/src/core.c\n@@ -1,3 +1,3 @@\n int one(void);\n-int two(void);\n+int two(int);\n"
        "+int five(void);\n int three(void);\n")
FAILED_CHECK = {"name": "five", "passed": False, "exit": 1, "seconds": 0.1, "log": None, "why": "exited 1, expected 0"}
PASSED_CHECK = {"name": "five", "passed": True, "exit": 0, "seconds": 0.1, "log": None, "why": None}
NOT_PASSED = "the code job did not pass"


class ReportBase(ExamsBase):
    """A run that is crafted: its jobs have the states and attempts the test gives them, and its series the verdicts it writes."""

    def setUp(self):
        super().setUp()
        self.slug = "exams-e1-" + BRAIN
        self.campaign_dir = Campaign.create(paths.campaign_root(), "/m/brain.gguf", "Q8_0", 4096, self.slug).dir
        self.crafted: dict = {}  # exam id -> (code job id, its speed entry or None, the entry's state and reason, the series' verdict words or None)

    @staticmethod
    def attempt(outcome, why=None, seconds=60.0, checks_=(), diff=""):
        return {"outcome": outcome, "why": why, "seconds": seconds, "checks": list(checks_), "diff": diff}

    def add(self, exam_id, state, attempts=(), words=None, speed_state="done", why=None, with_speed=True, **fields) -> str:
        """A job for the exam `exam_id`, in `state`, with the given attempts (the files an attempt leaves: result.json and diff.patch), and, with
        `with_speed`, its speed entry in `speed_state`; `words` (workload -> verdict word) are the series' RESULT.json."""
        job = self.make(label=exam_id, **fields)
        job_id = job["id"]
        for n, each in enumerate(attempts, 1):
            directory = os.path.join(code.job_dir(job_id), "attempts", str(n))
            os.makedirs(directory)
            fsio.write_json(os.path.join(directory, "result.json"), {"n": n, "driver": "local", "outcome": each["outcome"], "why": each["why"],
                                                                      "seconds": each["seconds"], "checks": each["checks"]})
            write(directory, "diff.patch", each["diff"])
            job["attempts"].append({"n": n, "driver": "local", "outcome": each["outcome"], "why": each["why"]})
        code.save(job)
        code.set_state(job, state)
        entry = None
        if with_speed:
            entry = self.speed_entry(job_id, sid="exam-" + exam_id, campaign=self.slug, old_variant=exam_id + "-answer", exam=exam_id)
            entry["spec"] = {**entry["spec"], "workloads": ["u2", "w5"]}
        self.crafted[exam_id] = (job_id, entry, speed_state, why, words)
        return job_id

    def finish(self, driver="local", state="done", **record) -> str:
        """The batch and RUN.json of the jobs crafted so far, with the keys `record` besides those that every run ever made has; the directory of the run."""
        codes = [job_id for job_id, _, _, _, _ in self.crafted.values()]
        found = [(entry, speed_state, why, words) for _, entry, speed_state, why, words in self.crafted.values() if entry]
        batch_id = batch.new(codes, [entry for entry, _, _, _ in found], 60, 0)
        dossier = batch.Batch.open(batch_id)
        data = dossier.read()
        for each, (entry, speed_state, why, words) in zip(data["speed"], found):
            each.update(state=speed_state, why=why)
            if words is not None:  # the series' result, made after `batch.new`, which refuses a series that exists
                directory = os.path.join(self.campaign_dir, "series", entry["sid"])
                os.makedirs(directory)
                fsio.write_json(os.path.join(directory, "RESULT.json"),
                                {"sid": entry["sid"], "compare": [{name: {"word": word} for name, word in words.items()}]})
        data.update(state=state)
        dossier.write(data)
        directory = os.path.join(self.lab, "exams", "e1")
        os.makedirs(directory)
        fsio.write_json(os.path.join(directory, "RUN.json"), {"id": "e1", "driver": driver, "exams": list(self.crafted),
                                                              "codes": {exam: found[0] for exam, found in self.crafted.items()},
                                                              "batch": batch_id, "campaigns": {BRAIN: self.slug}, **record})
        return directory

    @staticmethod
    def table(text: str, heading: str) -> dict:
        """The rows of the table under the heading `heading`, by their first cell, each a list of cells."""
        lines = text.split("\n")
        rows = {}
        for line in lines[lines.index(heading) + 1:]:
            if not line.startswith("|"):
                if rows:
                    break
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells[0] not in ("Exam", "Kind") and set(cells[0]) != {"-"}:
                rows[cells[0]] = cells
        return rows

    def passed(self, exam_id, **fields) -> str:
        return self.add(exam_id, "passed", [self.attempt("passed", checks_=[PASSED_CHECK], diff=DIFF)], **fields)


class ReportTest(ReportBase):
    def test_report_grades(self):
        # grade 0: nothing builds (no change, then a build that fails); a job the precheck refused has no grade
        self.add("g0", "failed", [self.attempt("failed", "no change"), self.attempt("failed", "the build of variant c1 failed (the script exited 3)")],
                 speed_state="skipped", why=NOT_PASSED)
        self.add("refused", "refused", speed_state="skipped", why=NOT_PASSED)
        # grade 1: an attempt built and its checks failed
        self.add("g1", "failed", [self.attempt("failed", "checks failed: five", checks_=[FAILED_CHECK], diff=DIFF)], speed_state="skipped", why=NOT_PASSED)
        # grade 1 too: the job passed and its variant is slower than the answer (below: it is no success of the driver)
        self.passed("g1-slower", words={"u2": stats.FASTER, "w5": stats.SLOWER})
        # grade 2: the checks passed, and the speed grade is not evaluated, not made, not run yet, or there is none

        self.passed("g2-open", words={"u2": stats.FASTER, "w5": "not evaluated (arm old1 failed)"})
        self.passed("g2-short", words={"u2": stats.FASTER})  # a workload without a verdict is no grade 3
        self.passed("g2-skipped", speed_state="skipped", why="the series was refused")
        self.passed("g2-waiting", speed_state="created")
        self.passed("g2-none", with_speed=False)
        # grade 3: no workload slower and none not evaluated; the job passed at its second attempt
        self.add("g3", "passed", [self.attempt("failed", "no change", seconds=30.0), self.attempt("passed", seconds=90.0, checks_=[PASSED_CHECK], diff=DIFF)],
                 words={"u2": stats.NO_DIFFERENCE, "w5": stats.FASTER})
        directory = self.finish()
        text = exams.report("e1")
        self.assertEqual(read(directory, "EXAMS.md"), text)
        rows = self.table(text, "## Exams")
        self.assertEqual(list(rows), ["g0", "refused", "g1", "g1-slower", "g2-open", "g2-short", "g2-skipped", "g2-waiting", "g2-none", "g3"])
        self.assertEqual({exam: cells[3] for exam, cells in rows.items()},
                         {"g0": "0", "refused": "n/a", "g1": "1", "g1-slower": "1 (passed, slower)", "g2-open": "2", "g2-short": "2", "g2-skipped": "2",
                          "g2-waiting": "2", "g2-none": "2", "g3": "3"})
        # exam, kind, driver, grade, attempts, minutes, lines of the diff, speed, the job's state
        self.assertEqual(rows["g3"], ["g3", "patch", "local", "3", "2", "2.0", "3", "u2: no difference measured; w5: faster", "passed"])
        self.assertEqual(rows["g0"], ["g0", "patch", "local", "0", "2", "2.0", "0", "skipped: " + NOT_PASSED, "failed"])
        self.assertEqual(rows["refused"], ["refused", "patch", "local", "n/a", "0", "0.0", "0", "skipped: " + NOT_PASSED, "refused"])
        self.assertEqual(rows["g1"][3:7], ["1", "1", "1.0", "3"])
        self.assertEqual(rows["g1-slower"][7], "u2: faster; w5: slower")
        self.assertEqual(rows["g2-open"][7], "u2: faster; w5: not evaluated")
        self.assertEqual(rows["g2-short"][7], "u2: faster; w5: no verdict")
        self.assertEqual(rows["g2-skipped"][7], "skipped: the series was refused")
        self.assertEqual(rows["g2-waiting"][7], "not run yet")
        self.assertEqual(rows["g2-none"][7], "n/a")

    def port(self, exam_id, **fields) -> str:
        return self.passed(exam_id, kind="port", change=OLD_TEXT, patches=[PATCH_ONE], **fields)

    def test_a_job_that_passed_and_is_slower_than_the_answer_is_not_counted_with_the_successes(self):
        """The real run e1 counted `strata-q8h-dense-port` at grade 2 with its series "not evaluated"; its series made again
        said u5 -37.7 % and w4 -11.8 %, a port without the drafter. A passed job is a success of the driver only when its variant is not slower than the answer's."""
        self.port("fast", words={"u2": stats.NO_DIFFERENCE, "w5": stats.NO_DIFFERENCE})
        self.port("slow", words={"u2": stats.NO_DIFFERENCE, "w5": stats.SLOWER})
        job = self.crafted["slow"][0]
        self.finish()
        text = exams.report("e1")
        rows = self.table(text, "## Exams")
        self.assertEqual((rows["fast"][3], rows["slow"][3]), ("3", "1 (passed, slower)"))
        self.assertEqual(self.table(text, "## Kinds"), {"port": ["port", "2", "1", "50 %"]})
        self.assertIn("Passed, and slower than the answer (the workloads): slow (%s): w5. They are at grade 1, so not in the share of grade 2 or more." % job, text)
        self.assertEqual(exams.grade(code.load(job), [], {"u2": stats.FASTER, "w5": "not evaluated"}), 2)  # what was not measured is not slower

    def test_the_series_that_grades_an_exam_is_the_newest_finished_one_of_its_job_in_any_batch(self):
        """The run's batch measured the port once and its series was not evaluated; the same code job was measured again in a batch of its own: that is the grade's."""
        self.port("p1", words={"u2": "not evaluated (arm old1 disturbed)", "w5": "not evaluated (arm old1 disturbed)"})
        job_id, entry, _, _, _ = self.crafted["p1"]
        self.finish()
        again = dict(entry, sid="exam-p1-2")
        second = batch.new([job_id], [again], 60, 0)
        dossier = batch.Batch.open(second)
        data = dossier.read()
        data["speed"][0].update(state="done")
        dossier.write(data)
        directory = os.path.join(self.campaign_dir, "series", "exam-p1-2")
        os.makedirs(directory)
        fsio.write_json(os.path.join(directory, "RESULT.json"), {"sid": "exam-p1-2", "compare": [{"u2": {"word": stats.NO_DIFFERENCE}, "w5": {"word": stats.SLOWER}}]})
        text = exams.report("e1")
        row = self.table(text, "## Exams")["p1"]
        self.assertEqual((row[3], row[7]), ("1 (passed, slower)", "u2: no difference measured; w5: slower (series exam-p1-2 of batch %s)" % second))
        self.assertEqual(self.table(text, "## Kinds"), {"port": ["port", "1", "0", "0 %"]})
        # a measurement that is not finished, or has no verdict, or is of another job, does not take the place of the run's own
        data["speed"][0].update(state="created")
        dossier.write(data)
        self.assertEqual(self.table(exams.report("e1"), "## Exams")["p1"][7], "u2: not evaluated; w5: not evaluated")
        data["speed"][0].update(state="done", code="c99")
        dossier.write(data)
        self.assertEqual(self.table(exams.report("e1"), "## Exams")["p1"][7], "u2: not evaluated; w5: not evaluated")

    def test_a_paused_attempt_is_not_an_attempt_of_the_exam(self):
        """The user's pause (or the end of the window) stopped the session, and the driver has made one attempt fewer: the attempts and the minutes of the
        row leave it out, as the rules do. The attempts that are not paused (an interrupted one, which counts) are in."""
        self.add("pa", "passed", [self.attempt("paused", "SystemExit(143)", seconds=600.0), self.attempt("interrupted", "KeyboardInterrupt()", seconds=120.0),
                                  self.attempt("passed", seconds=60.0, checks_=[PASSED_CHECK], diff=DIFF)], with_speed=False)
        self.add("only-paused", "ready", [self.attempt("paused", "SystemExit(143)", seconds=300.0)], with_speed=False)
        self.finish()
        rows = self.table(exams.report("e1"), "## Exams")
        self.assertEqual(rows["pa"][3:7], ["2", "2", "3.0", "3"])  # two attempts and 3 minutes, not three and 13
        self.assertEqual(rows["only-paused"][3:7], ["0", "0", "0.0", "0"])

    def test_a_series_that_finished_without_its_file_is_not_a_grade_3(self):
        self.passed("p1")  # done, and no RESULT.json
        self.finish()
        self.assertEqual(self.table(exams.report("e1"), "## Exams")["p1"][3:8], ["2", "1", "1.0", "3", "no RESULT.json"])

    def test_the_report_ends_with_what_it_measured(self):
        """The shares. No line of it names a driver to set: the brain is the only one that overgear chooses by itself, whatever the grades are."""
        self.passed("p1", with_speed=False)
        self.passed("p2", with_speed=False)
        self.add("p3", "failed", [self.attempt("failed", "no change")], with_speed=False)
        self.finish()
        text = exams.report("e1")
        self.assertTrue(text.endswith("\n| patch | 3 | 2 | 67 % |\n"), text)
        self.assertNotIn('["drivers"]', text)

    def test_a_run_of_claude_names_its_driver(self):
        self.passed("p1", with_speed=False)
        self.finish(driver="claude")
        self.assertEqual(self.table(exams.report("e1"), "## Exams")["p1"][2], "claude")

    def test_the_kinds_are_the_jobs_own(self):
        self.passed("a", with_speed=False)
        self.add("b", "failed", with_speed=False, kind="port", change=OLD_TEXT, patches=[PATCH_ONE])
        self.finish()
        text = exams.report("e1")
        self.assertEqual(self.table(text, "## Kinds"), {"patch": ["patch", "1", "1", "100 %"], "port": ["port", "1", "0", "0 %"]})

    def test_a_job_refused_before_its_first_attempt_is_no_grade(self):
        """The runner's precheck refused it, for whatever reason: nothing was asked of the driver. Such a job is on a line of its own with its reason, and the share of its kind does not count
        it. A job that a session ended as refused was attempted, and has its grade."""
        self.passed("p1", with_speed=False)
        self.passed("p2", with_speed=False)
        whys = {"p3": batch.BASE_NOT_BUILT + "the build of variant x failed (the script exited 3)", "p4": "no check that can fail: check five passes on the unchanged base (x.log)"}
        refused = {exam_id: self.add(exam_id, "refused", with_speed=False) for exam_id in whys}
        for exam_id, code_id in refused.items():
            code.set_state(code.load(code_id), "refused", whys[exam_id])
        self.finish()
        text = exams.report("e1")
        rows = self.table(text, "## Exams")
        self.assertEqual([(rows[exam_id][3], rows[exam_id][8]) for exam_id in whys], [("n/a", "refused")] * 2)
        self.assertEqual(self.table(text, "## Kinds"), {"patch": ["patch", "2", "2", "100 %"]})
        self.assertIn("Not counted, because the runner refused the job before its first attempt (nothing was asked of the driver): p3 (%s): %s; p4 (%s): %s."
                      % (refused["p3"], whys["p3"], refused["p4"], whys["p4"]), text)
        self.assertEqual(exams.passed_kinds("e1"), {"patch": {"passed": True, "good": 2, "counted": 2}})

    def test_a_job_that_a_session_ended_as_refused_is_graded(self):
        self.add("p1", "refused", [self.attempt("failed", "checks failed: five", checks_=[FAILED_CHECK], diff=DIFF), self.attempt("failed", "CHECK-BROKEN: it is not")], with_speed=False)
        self.finish()
        self.assertEqual(self.table(exams.report("e1"), "## Exams")["p1"][3], "1")
        self.assertEqual(exams.passed_kinds("e1"), {"patch": {"passed": False, "good": 0, "counted": 1}})

    def test_a_kind_with_no_counted_exam_did_not_pass(self):
        self.passed("p1", with_speed=False)
        self.passed("p2", words={"u2": stats.NO_DIFFERENCE, "w5": stats.SLOWER})  # grade 1: it passed, and is slower than the answer
        self.add("p3", "failed", [self.attempt("failed", "no change")], with_speed=False)
        self.add("q1", "refused", with_speed=False, kind="port", change=OLD_TEXT, patches=[PATCH_ONE])
        self.finish()
        self.assertEqual(exams.passed_kinds("e1"), {"patch": {"passed": False, "good": 1, "counted": 3}})  # nothing is known of `port`
        text = exams.report("e1")
        self.assertEqual(self.table(text, "## Kinds"), {"patch": ["patch", "3", "1", "33 %"]})

    def test_an_exam_whose_speed_grade_nobody_measured_is_named(self):
        """The driver's variant may be a third slower than the answer, as the port of run e1 was."""
        self.passed("p1", with_speed=False)
        self.port("q1", with_speed=False)
        self.port("q2", with_speed=False)
        directory = self.finish(unmeasured=["q2"], left_out={})
        text = exams.report("e1")
        rows = self.table(text, "## Exams")
        self.assertEqual([rows[exam_id][7] for exam_id in ("p1", "q1", "q2")], ["n/a", "n/a", "speed not measured"])
        self.assertEqual(exams.passed_kinds("e1")["port"], {"passed": True, "good": 2, "counted": 2})  # it is at grade 2: the kind passed
        self.assertIn("Speed not measured, because the run made no series on the model of their speed grade (grade 2 at most): q2.", text)
        # a series that someone made of it afterwards is its speed grade
        second = batch.new([self.crafted["q2"][0]], [self.speed_entry(self.crafted["q2"][0], sid="exam-q2", campaign=self.slug, exam="q2")], 60, 0)
        data = batch.Batch.open(second).read()
        data["speed"][0].update(state="done")
        batch.Batch.open(second).write(data)
        os.makedirs(os.path.join(self.campaign_dir, "series", "exam-q2"))
        fsio.write_json(os.path.join(self.campaign_dir, "series", "exam-q2", "RESULT.json"), {"sid": "exam-q2", "compare": [{"u2": {"word": stats.FASTER}}]})
        text = exams.report("e1")
        self.assertEqual(self.table(text, "## Exams")["q2"][3:8:4], ["3", "u2: faster (series exam-q2 of batch %s)" % second])
        self.assertNotIn("Speed not measured", text)
        self.assertEqual(read(directory, "EXAMS.md"), text)

    def test_what_has_no_report_is_refused(self):
        for run_id, pattern in (("e9", "no run e9"), ("x", "no run 'x'"), ("../e1", "no run")):
            with self.subTest(run_id=run_id):
                with self.assertRaisesRegex(exams.ExamError, pattern):
                    exams.report(run_id)

    def test_a_run_that_is_not_over_is_reported_as_it_is(self):
        self.add("p1", "ready", [self.attempt("failed", "no change", seconds=None)], with_speed=False)
        self.finish(state="running")
        text = exams.report("e1")
        self.assertIn("batch b1 (running)", text)
        self.assertEqual(self.table(text, "## Exams")["p1"][3:], ["0", "1", "0.0", "0", "n/a", "ready"])


class UsableTest(ExamsBase):
    """The exams that can run now, and a run of those alone (`--usable-only`): what cannot run is left out by name, and what cannot be measured is said."""

    def on_model(self, exam_id: str, model_id: str) -> dict:
        """An exam with a check that needs the file of a registered model."""
        return self.exam_data(exam_id, checks=[self.check("five", True), self.check("reads-the-model", False, argv=["sh", "-c", "test -f \"$MODEL\""], env={"MODEL": "{model:%s}" % model_id})])

    def test_an_exam_whose_check_names_a_deleted_model_is_left_out(self):
        gone = self.installed("gone-q4")
        self.verified(self.on_model("fa", "gone-q4"), self.on_model("fb", BRAIN))
        self.write_exam(self.exam_data("fc"))
        os.unlink(gone)
        usable, whys = exams.usable(self.config)
        self.assertEqual((usable, list(whys)), (["fb"], ["fa", "fc"]))
        self.assertEqual(whys["fa"], "exam fa: its check reads-the-model needs the model gone-q4, which is no registered model whose file is on the disk")
        self.assertIn("exam fc is not verified", whys["fc"])
        with self.assertRaisesRegex(exams.ExamError, "^exam fa: its check reads-the-model needs the model gone-q4"):
            self.started()
        self.nothing_was_made()
        record = self.run_record(self.started(usable_only=True))
        self.assertEqual((record["exams"], record["left_out"]), (["fb"], whys))
        self.assertEqual(self.run_batch(record["batch"]), 0)
        text = exams.report("e1")
        self.assertEqual({exam_id: row[3] for exam_id, row in ReportBase.table(text, "## Exams").items()}, {"fb": "2"})
        self.assertIn("Left out, because they could not run:\n\n- %s\n- %s\n" % (whys["fa"], whys["fc"]), text)
        self.assertEqual(exams.passed_kinds("e1"), {"patch": {"passed": True, "good": 1, "counted": 1}})
        with self.assertRaisesRegex(exams.ExamError, "^no exam can run now: exam fa: its check .*; exam fc is not verified"):
            self.started(only=["fa", "fc"], usable_only=True)
        self.assertEqual(os.listdir(os.path.join(self.lab, "exams")), ["e1"])

    def test_a_missing_speed_model_refuses_the_run_without_the_flag(self):
        asked = self.campaigns()
        gone = self.installed("gone-q4")
        self.verified(self.exam_data("fa", speed=speed("gone-q4")), self.exam_data("fb", speed=speed()))
        os.unlink(gone)
        with self.assertRaisesRegex(exams.ExamError, "^exam fa: its speed grade is on the model gone-q4, which is no registered model whose file is on the disk; "
                                                     "`--usable-only` runs the exam without its series$"):
            self.started()
        self.assertEqual(asked, [])
        self.nothing_was_made()

    def test_with_the_flag_its_exams_have_no_series_and_the_report_says_so(self):
        asked = self.campaigns()
        gone = self.installed("gone-q4")
        self.verified(self.exam_data("fa", speed=speed("gone-q4", context=8192)), self.exam_data("fb", speed=speed()))
        os.unlink(gone)
        self.assertEqual(exams.usable(self.config), (["fa", "fb"], {}))  # its checks can run, and they judge the driver
        record = self.run_record(self.started(usable_only=True))
        self.assertEqual((record["exams"], record["left_out"], record["unmeasured"]), (["fa", "fb"], {}, ["fa"]))
        self.assertEqual(record["exam_sha256"]["fa"], exams.exam_sha256(exams.load("fa")))
        self.assertEqual(([entry["exam"] for entry in self.data("b1")["speed"]], asked), (["fb"], [(BRAIN, 4096, "exams-e1-" + BRAIN)]))
        code.set_state(code.load(record["codes"]["fa"]), "passed")
        text = exams.report("e1")
        self.assertEqual(ReportBase.table(text, "## Exams")["fa"][3:8:4], ["2", "speed not measured"])
        self.assertIn("(grade 2 at most): fa.", text)

    def test_with_the_flag_a_model_larger_than_the_card_and_the_ram_has_no_series_either(self):
        """Its weights are read from the disk all the time: such a series held the GPU for hours. A run without the flag measures it."""
        self.campaigns()
        self.installed("large-q1", size=(24 + 60 - 16 << 30) + 1)
        self.installed("fits-q1", size=24 + 60 - 16 << 30)
        self.verified(self.exam_data("fa", speed=speed("large-q1")), self.exam_data("fb", speed=speed("fits-q1")))
        self.assertEqual(self.run_record(self.started(usable_only=True))["unmeasured"], ["fa"])
        self.assertIn("exam fa: no speed series: its model large-q1 is larger than the card and the RAM, and the series would hold the GPU for hours", self.notes)
        self.assertEqual(self.run_record(self.started())["unmeasured"], [])
        self.assertEqual([entry["exam"] for entry in self.data("b2")["speed"]], ["fa", "fb"])

    def test_latest_needs_every_exam_run_or_still_not_usable(self):
        """A run speaks for today's exams when each of them was run as it is today, or could not run then and cannot now. That no exam can run now makes no old run good."""
        gone = self.installed("gone-q4")
        self.verified(self.on_model("fa", "gone-q4"), self.exam_data("fb"))
        os.unlink(gone)

        def latest(model_id=BRAIN):
            return exams.latest(model_id, self.config)

        self.assertIsNone(latest())
        self.started(usable_only=True)
        self.assertIsNone(latest())  # its batch has not run
        self.assertEqual(self.run_batch("b1"), 0)
        self.assertEqual((latest(), latest(OTHER)), ("e1", None))
        self.started(usable_only=True)
        self.assertEqual(latest(), "e1")  # the newer one is not done
        self.assertEqual(self.run_batch("b2"), 0)
        self.assertEqual(latest(), "e2")
        proved = exams.load("fb")
        self.write_exam(dict(proved, files_hint=["src/other.c"]))
        self.assertEqual(exams.usable(self.config)[0], [])
        self.assertIsNone(latest())  # fb cannot run now, and the runs ran another fb
        self.write_exam(dict(proved, verified=None))
        self.assertEqual(latest(), "e2")  # the record is not the exam
        new = self.write_exam(self.exam_data("fc"))
        self.assertIsNone(latest())  # nobody ran it or left it out
        os.unlink(exams.exam_path(new["id"]))
        Registry(self.config["data_dir"]).remove("gone-q4")
        self.installed("gone-q4")
        self.assertIsNone(latest())  # fa can run now
        os.unlink(gone)
        self.assertEqual(latest(), "e2")
        record = self.run_record("e2")
        del record["model"]  # a run that was made before RUN.json had it is nobody's
        fsio.write_json(os.path.join(self.lab, "exams", "e2", "RUN.json"), record)
        self.assertEqual(latest(), "e1")
        shutil.rmtree(os.path.join(self.lab, "batches", "b1"))
        self.assertIsNone(latest())

    def test_latest_passes_over_a_run_in_which_nothing_was_asked_in_a_kind(self):
        """A base that does not build (a broken toolchain, a full disk) refuses its jobs before their first attempt, and the batch is `done` all the same. When that took every exam of a kind the run says
        nothing of it, and the exams are to be run once the machine is mended. A kind that was judged on its other exams was judged: one exam that is refused every time does not repeat the hours."""
        real = variants.build

        def night(*broken) -> str:
            """A run of the catalog on a night when the bases with these patches do not build."""
            def build(family, tree, variant_id, *args, **kwargs):
                if variant_id.startswith("fake-x-") and [patch["name"] for patch in tree["patches"]] in broken:
                    raise variants.VariantError("the build of variant %s failed (build-fake.sh exited 3)" % variant_id)
                return real(family, tree, variant_id, *args, **kwargs)

            run_id = self.started()
            with mock.patch.object(variants, "build", build):
                self.assertEqual(self.run_batch(self.run_record(run_id)["batch"]), 0)
            return run_id

        on_one = {"base_patches": [PATCH_ONE], "answer": "scripts/fake-patches/" + PATCH_TWO, "goal": "four takes an int",
                  "checks": [self.check("four-int", True, argv=["grep", "-q", "four(int)", "{tree}/src/core.c"])]}
        self.verified(self.exam_data("fa"), self.exam_data("fb", **on_one))
        self.assertEqual(exams.passed_kinds(night([PATCH_ONE], [PATCH_ONE, PATCH_TWO])), {})
        self.assertIsNone(exams.latest(BRAIN, self.config))
        judged = night([PATCH_ONE])
        self.assertEqual(exams.passed_kinds(judged)["patch"]["counted"], 1)  # fa alone
        self.assertEqual(exams.latest(BRAIN, self.config), judged)
        self.verified(self.port_data("fc"))
        self.assertEqual(list(exams.passed_kinds(night([PATCH_ONE]))), ["patch"])
        self.assertIsNone(exams.latest(BRAIN, self.config))
        mended = night()
        self.assertEqual(list(exams.passed_kinds(mended)), ["patch", "port"])
        self.assertEqual(exams.latest(BRAIN, self.config), mended)
        shutil.rmtree(code.job_dir(self.run_record(mended)["codes"]["fb"]))  # nothing can be read of it any more
        self.assertIsNone(exams.latest(BRAIN, self.config))

    def test_a_kind_that_the_catalog_has_no_exam_of_follows_patch(self):
        self.write_exam(self.port_data("fa"))
        self.assertEqual([exams.judged_by(kind) for kind in ("port", "patch", "fix", "a-later-kind")], ["port", "patch", "patch", "patch"])
        os.unlink(exams.exam_path("fa"))
        self.assertEqual(exams.judged_by("port"), "patch")


class RefreshTest(ExamsBase):
    """`refresh`: the records that are gone or stale are made again before a run, in the catalog of the repository, whose files somebody may be editing."""

    def setUp(self):
        super().setUp()
        self.exams_dir = os.path.join(self.repo, "overgear", "exams")
        os.makedirs(self.exams_dir)
        patcher = mock.patch.object(exams, "EXAMS_DIR", self.exams_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def commit(self) -> None:
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "exams")

    def refresh(self) -> tuple:
        """(the ids of the exams that `refresh` verified, the ids whose files it returned)."""
        asked = []
        real = exams.verify

        def verify(exam_id, *args, **kwargs):
            asked.append(exam_id)
            with self.assertRaisesRegex(exams.ExamError, "^the refresh of the exams runs$"):  # no batch runs beside it
                with batch.hold_lab("another", lambda running: exams.ExamError("%s runs" % running)):
                    pass
            return real(exam_id, *args, **kwargs)

        with mock.patch.object(exams, "verify", verify):
            changed = exams.refresh(self.config, self.notes.append)
        with batch.hold_lab("the batch of the exams", lambda running: AssertionError(running)):
            pass
        self.assertEqual([os.path.dirname(path) for path in changed], [self.exams_dir] * len(changed))
        return asked, [os.path.basename(path)[:-len(".json")] for path in changed]

    def test_refresh_verifies_what_is_stale(self):
        self.verified(self.exam_data("fa"), self.exam_data("fb"), self.exam_data("fc"))
        stale = exams.load("fa")
        self.write_exam(dict(stale, verified=dict(stale["verified"], answer_variant_sha256="0" * 64)))  # its variants are not the ones that were verified
        shutil.rmtree(variants.variant_dir("fc-base"))  # gone: the same source builds the same engine again, and the record is as it was
        self.write_exam(self.exam_data("fd"))  # never verified
        os.unlink(self.installed("gone-q4"))
        self.write_exam(self.exam_data("fe", checks=[self.check("five", True, argv=["test", "-f", "{model:gone-q4}"])]))  # verified or not, it cannot run
        self.commit()
        self.assertEqual(self.refresh(), (["fa", "fc", "fd"], ["fa", "fd"]))
        self.assertEqual(exams.usable(self.config)[0], ["fa", "fb", "fc", "fd"])
        self.commit()
        self.assertEqual(self.refresh(), ([], []))

    def test_an_exam_that_fails_to_verify_is_left_out_of_the_run(self):
        passes_on_the_base = [self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"])]
        self.verified(self.exam_data("fb"))
        self.write_exam(self.exam_data("fa"))
        self.write_exam(dict(exams.load("fb"), checks=passes_on_the_base))
        self.write_exam(self.exam_data("fc", checks=passes_on_the_base))
        self.commit()
        self.assertEqual(self.refresh(), (["fa", "fb", "fc"], ["fa", "fb"]))  # the record of fb is taken away; fc had none
        self.assertTrue(any(re.match("exam fb is not verified: 1 rule is broken", note) for note in self.notes), self.notes)
        record = self.run_record(self.started(usable_only=True))
        self.assertEqual((record["exams"], list(record["left_out"])), (["fa"], ["fb", "fc"]))
        self.assertIn("exam fb is not verified", record["left_out"]["fb"])

    def test_a_check_that_the_machine_killed_leaves_the_exam_and_the_others_go_on(self):
        self.write_exam(self.exam_data("fa", checks=[self.check("five", True, argv=["sh", "-c", "kill -9 $$"])]))
        self.write_exam(self.exam_data("fb"))
        self.commit()
        self.assertEqual(self.refresh(), (["fa", "fb"], ["fb"]))
        self.assertTrue(any("killed by signal 9" in note for note in self.notes), self.notes)

    def test_a_launcher_that_does_not_give_the_card_ends_the_refresh(self):
        """That says nothing of an exam, and the next one that needs the GPU would meet it too."""
        self.write_exam(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.commit()
        with mock.patch.object(exams, "_prove", side_effect=launcher.LauncherError(409, "bench_running", "a benchmark runs")) as proved:
            with self.assertRaisesRegex(launcher.LauncherError, "a benchmark runs"):
                self.refresh()
        self.assertEqual(proved.call_count, 1)

    def test_refresh_leaves_an_edited_exam_alone(self):
        """Somebody is writing it: a record of what is half written would be committed with it."""
        for exam_id in ("fa", "fb"):
            self.write_wrong("takes-an-int.patch", exam_id=exam_id)
        wrong = {"checks": [self.check("five", True, argv=["grep", "-q", "five(void)", "{tree}/src/core.c"])], "wrong": ["takes-an-int.patch"]}
        self.write_exam(self.exam_data("fa", **wrong))
        self.write_exam(self.exam_data("fb", **wrong))
        self.commit()
        self.write_exam(self.exam_data("fa", files_hint=["src/other.c"], **wrong))
        self.write_wrong("takes-an-int.patch", "int five(long);", exam_id="fb")
        self.write_exam(self.exam_data("fc"))  # not in git yet
        before = {exam_id: self.exam_text(exam_id) for exam_id in ("fa", "fb", "fc")}
        self.assertEqual(self.refresh(), ([], []))
        self.assertEqual({exam_id: self.exam_text(exam_id) for exam_id in before}, before)
        self.assertEqual([note for note in self.notes if "uncommitted change" in note],
                         ["exam %s has an uncommitted change: it is not verified again, and a run leaves it out" % exam_id for exam_id in before])

    def test_a_refresh_that_was_cut_is_gone_on_with_and_no_record_is_forgotten(self):
        """The records that it had made are in the files and not committed: they are no edit of anybody, and they are committed with the others."""
        self.write_exam(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.commit()
        exams.verify("fa", self.config, note=self.notes.append)
        self.assertEqual(self.refresh(), (["fb"], ["fa", "fb"]))

    def test_an_exam_that_somebody_edits_while_another_is_verified_is_left_alone(self):
        """A refresh lasts as long as its verifications: whose work a file is was asked once, before the first."""
        self.verified(self.exam_data("fc"))
        self.write_exam(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.write_exam(self.exam_data("fd"))
        self.commit()
        saved = {}

        def edit():
            for exam_id in ("fb", "fc"):  # fb is to be verified, fc needs nothing
                self.write_exam(dict(exams.load(exam_id), files_hint=["src/other.c"]))
                saved[exam_id] = self.exam_text(exam_id)

        self.while_verifying("fa", edit)
        self.assertEqual(self.refresh(), (["fa", "fd"], ["fa", "fd"]))
        self.assertEqual({exam_id: self.exam_text(exam_id) for exam_id in saved}, saved)
        self.assertEqual([note for note in self.notes if "uncommitted change" in note],
                         ["exam %s has an uncommitted change: it is not verified again, and a run leaves it out" % exam_id for exam_id in ("fb", "fc")])

    def test_an_exam_that_somebody_edits_after_its_turn_is_not_returned(self):
        self.write_exam(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.commit()
        self.while_verifying("fb", lambda: self.write_exam(dict(exams.load("fa"), files_hint=["src/other.c"])))
        self.assertEqual(self.refresh(), (["fa", "fb"], ["fb"]))
        self.assertEqual(exams.load("fa")["files_hint"], ["src/other.c"])

    def test_an_exam_that_is_edited_during_its_own_verification_is_said_and_the_others_go_on(self):
        self.write_exam(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.commit()
        self.while_verifying("fa", lambda: self.write_exam(self.exam_data("fa", files_hint=["src/other.c"])))
        self.assertEqual(self.refresh(), (["fa", "fb"], ["fb"]))
        self.assertEqual((exams.load("fa")["files_hint"], exams.load("fa")["verified"]), (["src/other.c"], None))
        self.assertTrue(any(note.startswith("exam fa was changed while it was verified") for note in self.notes), self.notes)

    def test_an_exam_that_a_merge_changes_while_another_is_verified_is_nobodys_work(self):
        """The commit has moved, and the file with it."""
        self.write_exam(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.commit()

        def merge():
            self.write_exam(self.exam_data("fb", files_hint=["src/other.c"]))
            self.commit()

        self.while_verifying("fa", merge)
        self.assertEqual(self.refresh(), (["fa", "fb"], ["fa", "fb"]))
        self.assertEqual((exams.usable(self.config)[0], exams.load("fb")["files_hint"]), (["fa", "fb"], ["src/other.c"]))

    def test_an_exam_that_a_merge_changes_while_it_is_verified_is_verified_again(self):
        """What was tried is not the exam any more, and nobody is at work on it. Left out of the run it would be judged by no later one: `latest` takes a run that left it out."""
        def merge():
            self.write_exam(self.exam_data("fa", files_hint=["src/other.c"]))
            self.commit()

        for during in ("fa", "fb"):  # its own verification, and another's after its turn
            with self.subTest(during=during):
                self.write_exam(self.exam_data("fa"))
                self.write_exam(self.exam_data("fb"))
                self.commit()
                self.while_verifying(during, merge)
                self.assertEqual(self.refresh(), (["fa", "fb", "fa"], ["fa", "fb"]))
                self.assertEqual((exams.usable(self.config)[0], exams.load("fa")["files_hint"]), (["fa", "fb"], ["src/other.c"]))

    def test_an_exam_whose_patches_a_merge_changes_while_exams_are_verified_is_verified_again(self):
        """The exam's own file is what it was, and its variants are not what a tree made now would be. The patch is one that the exam's variants are built on, or the exam's own answer."""
        patch_dir = trees.FAMILIES["fake"].patch_dir
        turns_of = {"fa": ["fa", "fb", "fa"], "fb": ["fa", "fb", "fa", "fb"]}  # `fb` comes after the merge that its predecessor's verification met
        for during, changed, words in (("fa", PATCH_TWO, None), ("fb", PATCH_TWO, None), ("fb", ANSWER, ("Five is the function", "Five is still the function"))):
            turns = turns_of[during]
            with self.subTest(during=during, changed=changed):
                self.write_exam(self.exam_data("fa"))
                self.write_exam(self.exam_data("fb"))
                self.commit()

                def merge():
                    text = read(patch_dir, changed)
                    write(patch_dir, changed, text.replace(*words) if words else "The merge during %s.\n" % during + text)  # the answer keeps its mail header: a verification reads it
                    self.assertNotEqual(read(patch_dir, changed), text)
                    git(self.repo, "commit", "-q", "-m", "a merge", "--", patch_dir)

                self.while_verifying(during, merge)
                done = self.refresh()
                self.commit()
                self.assertEqual(done, (turns, ["fa", "fb"]))
                self.assertEqual(exams.usable(self.config), (["fa", "fb"], {}))

    def test_an_exam_whose_pin_a_merge_moves_after_its_turn_is_verified_again(self):
        self.write_exam(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.commit()

        def merge():
            write(self.checkout, "src/later.c", "int later(void);\n")
            git(self.checkout, "add", "src/later.c")
            git(self.checkout, "commit", "-q", "-m", "a later upstream", "--", "src/later.c")  # the checkout has the family's patches as uncommitted changes
            script = read(self.scratch, "scripts/build-fake.sh")
            write(self.scratch, "scripts/build-fake.sh", script.replace("PIN=" + self.pin, "PIN=" + git(self.checkout, "rev-parse", "HEAD").strip()))

        self.while_verifying("fb", merge)
        self.assertEqual(self.refresh(), (["fa", "fb", "fa", "fb"], ["fa", "fb"]))
        self.assertEqual(exams.usable(self.config), (["fa", "fb"], {}))

    def test_an_exam_whose_patch_changes_a_second_time_is_not_tried_for_ever(self):
        self.write_exam(self.exam_data("fa"))
        self.commit()
        patch_dir, asked = trees.FAMILIES["fake"].patch_dir, []
        real = checks.run

        def run(check, variant, config, out_dir, **options):
            asked.append(variant["id"])
            write(patch_dir, PATCH_TWO, "Merge %d.\n" % len(asked) + read(patch_dir, PATCH_TWO))
            git(self.repo, "commit", "-q", "-m", "a merge", "--", patch_dir)
            return real(check, variant, config, out_dir, **options)

        with mock.patch.object(checks, "run", run):
            self.assertEqual(self.refresh(), (["fa", "fa"], ["fa"]))
        self.assertEqual(list(exams.usable(self.config)[1]), ["fa"])

    def test_an_exam_that_a_merge_adds_while_another_is_verified_has_its_turn(self):
        """Left out of the run it would be judged by no later one, as an exam that changed. One that is half written by then is said, and ends nothing."""
        def merge():
            self.write_exam(self.exam_data("fb"))
            self.commit()
            write(self.exams_dir, "fc.json", '{"schema": 1, "id": "f')

        self.write_exam(self.exam_data("fa"))
        self.commit()
        self.while_verifying("fa", merge)
        self.assertEqual(self.refresh(), (["fa", "fb"], ["fa", "fb"]))
        self.assertEqual(len([note for note in self.notes if note.startswith("exam fc: cannot read ")]), 1, self.notes)

    def test_an_exam_that_was_half_written_at_its_turn_has_it_at_the_end(self):
        texts = {exam_id: json.dumps(self.write_exam(self.exam_data(exam_id))) for exam_id in ("fa", "fb", "fc")}
        self.commit()
        self.while_verifying("fa", lambda: write(self.exams_dir, "fb.json", texts["fb"][:-20]))
        self.while_verifying("fc", lambda: self.write_exam(json.loads(texts["fb"])))
        self.assertEqual(self.refresh(), (["fa", "fc", "fb"], ["fa", "fb", "fc"]))

    def test_an_exam_that_changes_a_second_time_is_not_tried_for_ever(self):
        self.write_exam(self.exam_data("fa"))
        self.commit()
        hints = iter(("src/a.c", "src/b.c", "src/c.c"))

        def merge(*args):
            self.write_exam(self.exam_data("fa", files_hint=[next(hints)]))
            self.commit()
            return {"date": "2026-12-22", **dict.fromkeys(exams.VERIFIED_KEYS[1:3], "0" * 64)}

        with mock.patch.object(exams, "_prove", side_effect=merge):
            self.assertEqual(self.refresh(), (["fa", "fa"], []))
        self.assertIsNone(exams.load("fa")["verified"])

    def test_an_exam_that_is_gone_or_half_written_is_said_and_no_record_is_forgotten(self):
        texts = {exam_id: json.dumps(self.write_exam(self.exam_data(exam_id))) for exam_id in ("fa", "fb", "fc")}
        self.commit()
        for what, act in (("no exam fb ", lambda: os.unlink(exams.exam_path("fb"))), ("exam fb: cannot read ", lambda: write(self.exams_dir, "fb.json", texts["fb"][:-20]))):
            with self.subTest(what=what):
                self.notes.clear()
                for exam_id, text in texts.items():
                    self.write_exam(json.loads(text))
                self.while_verifying("fa", act)
                self.assertEqual(self.refresh(), (["fa", "fc"], ["fa", "fc"]))
                self.assertEqual(len([note for note in self.notes if note.startswith(what)]), 1, self.notes)

    def test_a_refresh_waits_for_nobody(self):
        self.write_exam(self.exam_data("fa"))
        self.commit()
        with batch.hold_lab("b7", lambda running: AssertionError(running)):
            with self.assertRaisesRegex(exams.ExamError, "^batch b7 is being run by another process: the exams are verified again when it has ended$"):
                exams.refresh(self.config, self.notes.append)
        self.assertIsNone(exams.load("fa")["verified"])


class DocsTest(ExamsBase):
    """REFERENCE.md explains, in code font and under the heading of each file, every key of an exam file, of RUN.json and the columns of EXAMS.md,
    as the real files have them: a run that was started and reported."""

    def assertExplained(self, heading: str, names) -> None:
        told = section("REFERENCE.md", heading)
        self.assertEqual(sorted(name for name in set(names) if "`%s`" % name not in told), [], "REFERENCE.md, %s" % heading)

    def test_the_keys_of_the_files_of_an_exam_and_a_run(self):
        self.verified(self.exam_data("fa", speed=speed()), self.port_data("fb"))
        self.campaigns()
        run_id = self.started()
        text = exams.report(run_id)
        for each in exams.catalog():
            self.assertExplained("An exam file", each)
        self.assertExplained("An exam file", exams.SPEED_KEYS + exams.VERIFIED_KEYS)
        self.assertExplained("RUN.json", self.run_record(run_id))
        columns = [cell.strip() for line in text.splitlines() if line.startswith(("| Exam |", "| Kind |")) for cell in line.strip("|").split("|")]
        self.assertEqual(len(columns), 13)
        self.assertExplained("EXAMS.md", columns)
        for kind in exams.KINDS:
            self.assertIn("`%s`" % kind, section("REFERENCE.md", "An exam file"))
        for rule in (exams.RULE_ANSWER_PASSES, exams.RULE_FAILS_ON_BASE):
            self.assertIn(rule, flat(section("REFERENCE.md", "overgear exams")))


class CommandTest(ExamsBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code_ = cli.main(list(argv))
            except SystemExit as stop:
                code_ = stop.code
        return code_, out.getvalue(), err.getvalue()

    def test_list_says_what_each_exam_is_and_whether_it_is_verified(self):
        self.assertEqual(self.cli("exams", "list")[:2], (0, "no exams: %s holds none\n" % self.exams_dir))
        self.verified(self.exam_data("fa", speed=speed()))
        self.write_exam(self.port_data("fb"))
        code_, out, _ = self.cli("exams", "list")
        self.assertEqual(code_, 0)
        lines = out.splitlines()
        self.assertRegex(lines[0], r"^fa +patch +fake +%s +verified \d{4}-\d\d-\d\d$" % BRAIN)
        self.assertRegex(lines[1], r"^fb +port +fake +no speed grade +not verified$")

    def test_verify_succeeds_and_fails_with_a_message_and_exit_1(self):
        self.write_exam()
        code_, out, err = self.cli("exams", "verify", "fx")
        self.assertEqual((code_, err), (0, ""))
        self.assertIn("exam fx verified", out)
        self.write_exam(self.exam_data("fy", checks=[self.check("four", True, argv=["grep", "-q", "four", "{tree}/src/core.c"])]))
        code_, out, err = self.cli("exams", "verify", "fy")
        self.assertEqual(code_, 1)
        self.assertRegex(err, r"^overgear: exam fy is not verified")
        self.assertEqual(self.cli("exams", "verify", "nothing")[0], 1)
        self.write_exam(self.exam_data("fz", checks=[self.check("five", True, argv=["sh", "-c", "kill -9 $$"])]))
        code_, out, err = self.cli("exams", "verify", "fz")
        self.assertEqual((code_, len(err.splitlines())), (1, 1))
        self.assertRegex(err, r"^overgear: exam fz: check five was killed by signal 9 on fz-answer ")

    def test_run_prints_the_run_and_the_command_that_waits(self):
        self.verified(self.exam_data("fa", speed=speed()))
        self.campaigns()
        with mock.patch.object(jobs, "submit", return_value="j1") as submit, mock.patch.object(jobs, "announce") as announce:
            code_, out, err = self.cli("exams", "run", "--driver", "local", "--only", "fa")
            self.assertEqual((code_, err), (0, ""))
            self.assertIn("exams run e1: fa, driver local on %s; code jobs c1, batch b1\n" % BRAIN, out)
            self.assertIn("scripts/overgear exams report e1", out)
            self.assertEqual(announce.call_args.args[1], "j1")
            self.assertEqual(self.run_record()["exams"], ["fa"])
            code_, _, err = self.cli("exams", "run", "--driver", "nobody")
            self.assertEqual(code_, 2)  # the usage: the drivers are a choice
            code_, _, err = self.cli("exams", "run", "--driver", "local", "--only", "nothing")
            self.assertEqual(code_, 1)
            self.assertIn("no exam nothing", err)
            for empty in ("", ",", " , "):  # an empty `--only` names no exam: it does not mean all of them
                code_, _, err = self.cli("exams", "run", "--driver", "local", "--only", empty)
                self.assertEqual((code_, err), (1, "overgear: no exams selected: --only names none\n"), repr(empty))
            self.assertEqual(submit.call_count, 1)  # only the first run started a batch

    def test_run_takes_the_budget_of_its_batch(self):
        self.verified(self.exam_data("fa"))
        self.campaigns()
        with mock.patch.object(jobs, "submit", return_value="j1"), mock.patch.object(jobs, "announce"):
            self.assertEqual(self.cli("exams", "run", "--driver", "local", "--budget-minutes", "90")[0], 0)
            self.assertEqual(self.data("b1")["budget_minutes"], 90)
            self.assertEqual(self.cli("exams", "run", "--driver", "local")[0], 0)
            self.assertEqual(self.data("b2")["budget_minutes"], batch.DEFAULT_BUDGET_MINUTES)
            code_, _, err = self.cli("exams", "run", "--driver", "local", "--budget-minutes", "0")
            self.assertEqual(code_, 1)
            self.assertRegex(err, "^overgear: the time budget is a whole number of minutes")

    def test_run_takes_the_model_it_grades_and_the_exams_that_can_run(self):
        self.verified(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        with mock.patch.object(jobs, "submit", return_value="j1"), mock.patch.object(jobs, "announce"):
            code_, _, err = self.cli("exams", "run", "--driver", "local", "--model", OTHER)
            self.assertEqual((code_, err), (1, "overgear: exam fb is not verified: run `scripts/overgear exams verify fb` first\n"))
            code_, out, err = self.cli("exams", "run", "--driver", "local", "--model", OTHER, "--usable-only")
        self.assertEqual((code_, err), (0, ""))
        self.assertIn("left out: exam fb is not verified", out)
        self.assertEqual((self.run_record()["model"], self.run_record()["exams"], list(self.run_record()["left_out"])), (OTHER, ["fa"], ["fb"]))

    def test_report_prints_the_file_it_wrote(self):
        self.verified(self.exam_data("fa"))
        self.campaigns()
        self.started()
        code_, out, err = self.cli("exams", "report", "e1")
        self.assertEqual((code_, err), (0, ""))
        self.assertIn(os.path.join(self.lab, "exams", "e1", "EXAMS.md"), out)
        self.assertIn("| fa | patch | local | 0 |", out)
        self.assertEqual(self.cli("exams", "report", "e7")[0], 1)


if __name__ == "__main__":
    unittest.main()
