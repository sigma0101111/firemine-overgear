"""The catalog of exams: the files of `overgear/exams/`, as they are in the repository (not the fake ones of test_exams.py).

Nothing here builds a variant, runs a check or reads a model: the tests read the exam files and the patch directories. That a check fails on
the base and passes on the answer is for `overgear exams verify` on the GPU; these tests hold what can be known without it: every file is an exam
(`overgear.exams.load`, which validates the checks), the answer and the old version of a port are there, the base is made of patches that come
before the answer, and each kind of job that the brain may be given has an exam."""

from __future__ import annotations

import itertools
import json
import os
import re
import unittest

from overgear import checks, codejudge, exams, trees, variants, workloads

# What is left of the eight exams of 2026-12-09: the other four had a check that loads a model that was deleted. They were written before an exam named the mistakes that it must see and could have a
# goal of its own.
FIRST = ["llama-gdn-cache-port", "vk-rms-norm-scale", "vk-unary-mul-strided", "vk-gdn-gate"]
FIRST_SPEED = {"model_id": "huihui-qwen3-5-4b-abliterated-q8-0-be63b8", "engine": "llama-vulkan", "options": {"max_context": 262144}, "config_patch": None, "context": 262144}
# The kinds of job that the brain may be given: (name, family, kind, the numbers of the answers that fill it), each filled by an exam of its own. The row of
# 0020/0021 has no check that sees its effect (their saving is inside the mat-vec's node, which no Vulkan reporting counts), so 0012 fills it. The rows of a Strata feature (0001) and of a HIP
# kernel (0003) have no exam: what those patches of `strata` change shows only on a model of strata-inkling, and none is installed.
ROWS = [
    ("port, llama.cpp", "llama", "port", {3}),
    ("port, Strata", "strata-q4", "port", {1}),
    ("Vulkan fusion, 0004/0005/0012", "llama", "patch", {4, 5, 12}),
    ("Vulkan fusion, 0020/0021 (0012 in their place)", "llama", "patch", {12, 20, 21}),
    ("Vulkan fusion, 0028/0030", "llama", "patch", {28, 30}),
    ("model graph, 0011/0013/0017", "llama", "patch", {11, 13, 17}),
]


def number(name: str) -> int:
    return int(re.match(r"[0-9]+", os.path.basename(name)).group())


def touched(answer: str) -> tuple:
    """(the files the answer patch modifies, the files it creates), as its `diff --git` lines say. A modified file is in the tree the patch is
    applied to, that is at the pin plus the base patches (the patch would not apply to it otherwise); a created one is not."""
    with open(os.path.join(trees.REPO_ROOT, answer), encoding="utf-8", errors="surrogateescape") as stream:
        text = stream.read()
    created = set(re.findall(r"^diff --git a/\S+ b/(\S+)\nnew file mode", text, re.MULTILINE))
    every = re.findall(r"^diff --git a/(\S+) b/", text, re.MULTILINE)
    return [path for path in every if path not in created], sorted(created)


def added_names(answer: str) -> set:
    """The names of code (with an underscore, a digit or a capital inside) in the lines that the answer adds, comments and the preprocessor's lines left out: what a goal must not tell."""
    with open(os.path.join(trees.REPO_ROOT, answer), encoding="utf-8", errors="surrogateescape") as stream:
        text = stream.read()
    names = set()
    for each in codejudge._diff_files(text[text.index("diff --git"):]):
        for line in each["added"]:
            if codejudge._is_code(line):
                names.update(re.findall(r"[A-Za-z_]\w*", re.sub(r'//.*|"[^"]*"', "", line)))
    return {name for name in names if re.search(r"_|\d|[a-z][A-Z]", name) and len(name) > 3}


def assignment(rows: list, found: list):
    """A way to give every row a different exam that fits it (a dict row name -> exam id), or None."""
    def fits(row, exam):
        _, family, kind, numbers = row
        return exam["family"] == family and exam["kind"] == kind and number(exam["answer"]) in numbers
    for chosen in itertools.permutations(found, len(rows)):
        if all(fits(row, exam) for row, exam in zip(rows, chosen)):
            return {row[0]: exam["id"] for row, exam in zip(rows, chosen)}
    return None


class CatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = exams.catalog(record=False)  # `verified` is what `exams verify` writes on the GPU: what is in a file now is not for these tests
        cls.first = [exam for exam in cls.found if exam["id"] in FIRST]
        cls.later = [exam for exam in cls.found if exam["id"] not in FIRST]

    def test_no_check_needs_the_file_of_a_model(self):
        """The user deletes models, and an exam whose check loads one cannot run after it: four of the exams of 2026-12-09 ended so. The engines' own test programs stay, and
        `test-llama-archs` makes a small model with random weights for a change of a model's graph."""
        for exam in self.found:
            for check in exam["checks"]:
                with self.subTest(exam=exam["id"], check=check["name"]):
                    self.assertNotIn("{model:", json.dumps(check))

    def test_a_check_gives_the_driver_the_programs_it_runs(self):
        """A driver cannot read the repository, so a program that a check names with `{repo}` is in its `sources`, which `code.new` copies into the job."""
        for exam in self.found:
            for check in exam["checks"]:
                for path in re.findall(r"\{repo\}/([\w./-]+)", json.dumps(check["argv"])):
                    with self.subTest(exam=exam["id"], check=check["name"], path=path):
                        self.assertIn(path, check["sources"])
                for path in check.get("sources", []):
                    self.assertTrue(os.path.isfile(os.path.join(trees.REPO_ROOT, path)), "%s of %s is not in the repository" % (path, exam["id"]))

    def test_an_answer_would_not_be_refused_as_an_edit_of_what_judges_it(self):
        """`overgear.code` ends an attempt whose diff removes or changes a line of a judge (`tests/`, the CPU backend of llama.cpp). An exam whose own answer does so cannot be passed by a driver that makes the
        same change: llama 0038 is such a patch, and it is no exam."""
        def edits(family, answer):
            with open(os.path.join(trees.REPO_ROOT, answer), encoding="utf-8", errors="surrogateescape") as stream:
                text = stream.read()
            diff = re.sub(r"\n-- \n[\d.]+\s*\Z", "\n", text[text.index("diff --git"):])  # without the signature of `git format-patch`, whose dashes read as a removed line
            return codejudge._judge_edits({"family": family, "kind": "patch", "id": "exam"}, diff)[1]
        for exam in self.found:
            with self.subTest(exam=exam["id"]):
                self.assertEqual(edits(exam["family"], exam["answer"]), [])
        self.assertNotEqual(edits("llama", "scripts/llama-patches/0038-ggml-cpu-the-first-mul_mat_id-of-a-MoE-layer-reads-t.patch"), [])

    def test_an_exam_names_the_mistakes_it_can_tell_from_its_answer(self):
        """The first ones were proved before `wrong` was there. `verify` proves the patches on the engine; what is known without it: each says its mistake in words, is a diff of files
        that the answer touches too, and no file beside the exams is one that no exam names."""
        for exam in self.later:
            self.assertTrue(exam.get("wrong"), "%s names no wrong patch, so nothing shows that its checks can fail for one" % exam["id"])
            modified, created = touched(exam["answer"])
            for name in exam["wrong"]:
                with self.subTest(exam=exam["id"], wrong=name):
                    text = exams.patch_text(exam, name)
                    self.assertGreater(len(text[:text.index("diff --git")].split()), 10, "the mistake is not said in words before the diff")
                    paths = re.findall(r"^diff --git a/(\S+) b/", text, re.MULTILINE)
                    self.assertTrue(paths)
                    self.assertEqual([path for path in paths if path not in modified + created], [])
                    self.assertRegex(exams.wrong_id(exam, name), variants.VARIANT_ID.pattern + "$")
        beside = sorted("%s/%s" % (folder, name) for folder in os.listdir(exams.EXAMS_DIR) if os.path.isdir(os.path.join(exams.EXAMS_DIR, folder))
                        for name in os.listdir(os.path.join(exams.EXAMS_DIR, folder)))
        self.assertEqual(beside, sorted("%s/%s" % (exam["id"], name) for exam in self.found for name in exam.get("wrong", []) + ([exam["change"]] if exam["change"] else [])))

    def test_a_goal_does_not_name_what_the_answer_writes(self):
        """A driver that is told the function to call and the condition to write only has to place them. A name that the exam's checks use is the interface and may be told; a port is
        given the whole change. The messages of 0004, 0013, 0029 and 0037 tell their design, so those exams have goals of their own."""
        for exam in self.later:
            if exam["kind"] == "patch":
                with self.subTest(exam=exam["id"]):
                    told = set(re.findall(r"[A-Za-z_]\w*", exams.goal(exam))) & added_names(exam["answer"])
                    self.assertEqual(sorted(name for name in told if name not in json.dumps(exam["checks"])), [])
        with open(os.path.join(trees.REPO_ROOT, "scripts/llama-patches/0004-vulkan-fuse-MUL_MAT-and-ADD-for-up-to-mul_mat_vec_ma.patch"), encoding="utf-8") as stream:
            header = exams._header(stream.read(), "0004")
        self.assertIn("ggml_vk_mul_mat_vec_max_cols", set(re.findall(r"\w+", header)) & added_names("scripts/llama-patches/0004-vulkan-fuse-MUL_MAT-and-ADD-for-up-to-mul_mat_vec_ma.patch"))

    def test_a_check_of_the_numbers_has_a_side_that_the_change_cannot_touch(self):
        """`test-backend-ops -b CPU` compares the CPU backend with itself, and a changed graph is the same graph on the CPU and on the card: such a check passes whatever the change broke."""
        for exam in self.later:
            for check in exam["checks"]:
                if any("test-backend-ops" in word for word in check["argv"]):
                    with self.subTest(exam=exam["id"], check=check["name"]):
                        self.assertEqual(check["argv"][check["argv"].index("-b") + 1], "Vulkan0")
            if any(path.startswith("src/") for path in touched(exam["answer"])[0]):
                with self.subTest(exam=exam["id"]):
                    self.assertTrue(any(checks.uses_base_bin(check) for check in exam["checks"]), "a change of a model's graph is compared with the base's")

    def test_the_catalog_is_valid(self):
        names = sorted(name[:-len(".json")] for name in os.listdir(exams.EXAMS_DIR) if name.endswith(".json"))
        stray = sorted(name for name in os.listdir(exams.EXAMS_DIR) if not name.endswith(".json") and name != "README.md" and name + ".json" not in os.listdir(exams.EXAMS_DIR))
        self.assertEqual(stray, [], "only exam files, the directories of the patches that they bring and the README belong in overgear/exams")
        ids = [exam["id"] for exam in self.found]
        self.assertEqual(ids, names)  # every file loaded (`exams.load` validates the schema and every check), by id
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(sorted(set(FIRST) - set(ids)), [], "one of the first exams is missing")
        for exam in self.found:
            for variant_id in exams.variant_ids(exam):
                self.assertRegex(variant_id, variants.VARIANT_ID.pattern + "$")  # the exam's two variants are made under these ids
        for exam in self.found:
            with self.subTest(exam=exam["id"]):
                family = trees.FAMILIES[exam["family"]]
                answer = exam["answer"]
                self.assertTrue(os.path.isfile(os.path.join(trees.REPO_ROOT, answer)))
                # the base is made of patches of the family that come before the answer, in order, each once
                base = exam["base_patches"]
                self.assertEqual(base, sorted(base))
                self.assertEqual(len(set(base)), len(base))
                for name in base:
                    self.assertTrue(os.path.isfile(os.path.join(family.patch_dir, name)), "base patch %s is not in %s" % (name, family.patch_dir))
                    self.assertLess(name, exams.answer_name(exam), "base patch %s comes after the answer" % name)
                self.assertEqual([number(name) for name in base], sorted(set(number(name) for name in base)))
                # every exam can fail: a took-effect check, and nothing in a check names this machine's home (`{repo}` is the repository)
                valid = [checks.validate(check) for check in exam["checks"]]
                checks.require_took_effect(valid)
                self.assertNotIn("/home/", json.dumps(exam["checks"]))
                # the goal: the header of the answer, or of the old version of a port, is there to be read
                self.assertTrue(exams.goal(exam).strip())
                # the files a driver is pointed at are files of the base tree: a file the answer creates would give its design away
                modified, created = touched(answer)
                self.assertTrue(exam["files_hint"], "an exam points the driver at some file")
                for path in exam["files_hint"]:
                    self.assertFalse(os.path.isabs(path), path)
                    self.assertNotIn(path, created, "files_hint names %s, a file the answer creates" % path)
                    self.assertIn(path, modified, "files_hint names %s, a file the answer does not modify (not in the base tree)" % path)

    def test_the_rows_of_the_table_are_covered(self):
        chosen = assignment(ROWS, self.found)
        self.assertIsNotNone(chosen, "no way to give each of the rows %s an exam of its own among %s"
                             % ([row[0] for row in ROWS], [(exam["id"], exam["family"], exam["kind"], number(exam["answer"])) for exam in self.found]))
        for exam in self.found:
            if exam["kind"] == "port":  # it starts from the patch as it was before the pin moved
                with open(os.path.join(trees.REPO_ROOT, exam["answer"]), encoding="utf-8", errors="surrogateescape") as stream:
                    self.assertNotEqual(exams.change_text(exam), stream.read(), exam["id"])

    def test_the_speed_grades_name_the_speed_models(self):
        for exam in self.first:
            speed = exam["speed"]
            with self.subTest(exam=exam["id"]):
                if exam["id"] == "vk-unary-mul-strided":  # it changes the graph of two tokens or more, and a model with no drafts decodes one at a time
                    self.assertIsNone(speed)
                    continue
                self.assertEqual({key: speed[key] for key in FIRST_SPEED}, FIRST_SPEED)
                self.assertTrue({"u2", "u5"} <= set(speed["workloads"]), speed["workloads"])
                for name in speed["workloads"]:
                    self.assertIn(name, workloads.WORKLOADS)
        exams._models(self.found)  # one context for a model: a run of the whole catalog is not refused

    def test_a_vulkan_check_pins_the_launchers_gpu(self):
        """Without DRI_PRIME the first Vulkan device of this machine can be the integrated one: a check that needs the GPU of a Vulkan variant
        sets it to `{vulkan_device}` (`overgear.checks`: the launcher's own selector), never to the address of one machine's card."""
        for exam in self.found:
            if exam["flavour"] != "vulkan":
                continue
            for check in exam["checks"]:
                if check.get("gpu"):
                    with self.subTest(exam=exam["id"], check=check["name"]):
                        self.assertEqual(check["env"]["DRI_PRIME"], "{vulkan_device}")


if __name__ == "__main__":
    unittest.main()
