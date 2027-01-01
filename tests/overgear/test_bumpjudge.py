"""overgear.bumpjudge: the reasons against an adoption."""

from __future__ import annotations

import inspect
import unittest

from firemine.registry import Registry
from overgear import batch, bump, bumpfile, bumpfinal, bumpjudge, code, numerics

from .bumpbase import AdoptBase, LINES, OTHER, PROBE_ANSWER, VULKAN, read, with_line


class AdoptableTest(AdoptBase):
    def test_a_bump_that_passed_everything_is_adoptable(self):
        bump_id = self.mixed_bump()
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [])

    def test_adopt_refuses_a_slower_series(self):
        self.words = {"u2": "slower", "u5": "no difference measured"}
        bump_id = self.mixed_bump()
        with self.assertRaisesRegex(bumpfile.BumpError, "is not adoptable: model v: the series says slower on u2"):
            self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"], bumpfile.load(bump_id)["state"]), ([], [], None, "replayed"))
        self.assertEqual(read(self.repo, "scripts/build-fake.sh"), self.script_text)

    def test_every_reason_is_said(self):
        """What makes a bump not adoptable: a job that did not pass, a series that did not evaluate a workload, a numerics that failed or was not made, a batch that is not done, no
        final batch at all, and a bump that is not replayed."""
        self.job_state = "failed"
        self.words = {"u2": "not evaluated (arm old disturbed)", "u5": "faster"}
        self.numerics = {"v": ("failed", "FAIL: mean KL20 1.43 times the base's (limit 1.1)")}
        bump_id = self.mixed_bump()
        reasons = bumpjudge.adoptable(bumpfile.load(bump_id))
        self.assertEqual(len(reasons), 4, reasons)
        vulkan, hip = self.final_job(bump_id), self.final_job(bump_id, "hip")
        for words in (f"the final job {vulkan} (vulkan) is failed, not passed", f"the final job {hip} (hip) is failed, not passed", "the series did not evaluate u2 (arm old disturbed)",
                      "the numerics failed (FAIL: mean KL20 1.43"):
            self.assertTrue(any(words in reason for reason in reasons), words)
        data = bumpfile.load(bump_id)
        found = batch.Batch.open(data["final"]["batch"])
        stored = found.read()
        stored["state"] = "stopped"
        found.write(stored)
        self.assertTrue(any(reason.startswith(f"the final batch {data['final']['batch']} is stopped, not done") for reason in bumpjudge.adoptable(data)))
        data["final"] = {**data["final"], "series": {}, "cells": {}, "numerics": {}}
        self.assertTrue(any("has no recorded result" in reason for reason in bumpjudge.adoptable(data)))
        data["final"] = None
        self.assertEqual(bumpjudge.adoptable(data), [f"bump {bump_id} has no final batch: `scripts/overgear bump run {bump_id}` makes and runs it"])
        data["state"] = "conflict"
        self.assertIn("is conflict", bumpjudge.adoptable(data)[0])

    def test_a_bump_whose_hip_build_fails_is_not_adoptable(self):
        """llama.cpp's two builds share one pin: the HIP job has to pass as the Vulkan one does, whatever the models run on."""
        bump_id = self.mixed_bump()
        hip = self.final_job(bump_id, "hip")
        job = code.load(hip)
        code.set_state(job, "failed", "the HIP build does not compile")
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [f"the final job {hip} (hip) is failed, not passed"])
        with self.assertRaisesRegex(bumpfile.BumpError, f"is not adoptable: the final job {hip} .hip. is failed"):
            self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds), ([], []))

    def test_a_final_job_that_a_driver_worked_on_is_not_adoptable(self):
        """What the series and the numerics measured is the final job's variant, and `adopt` installs the patch files: a job that passed after a driver's attempt measured a tree that
        the files do not make, so it is refused, nothing is written and no build runs."""
        bump_id = self.mixed_bump()
        vulkan = self.final_job(bump_id)
        job = code.load(vulkan)
        job["attempts"].append({"n": 2, "driver": "local", "outcome": "built", "why": None})
        code.save(job)
        reasons = bumpjudge.adoptable(bumpfile.load(bump_id))
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn(f"the final job {vulkan} (vulkan) passed after a driver changed its tree (attempt 2)", reasons[0])
        with self.assertRaisesRegex(bumpfile.BumpError, "is not adoptable: the final job c[0-9]+ .vulkan. passed after a driver changed its tree"):
            self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_a_series_with_no_verdict_and_an_unknown_word_are_reasons(self):
        self.assertEqual(bumpjudge._series_reasons("v", ["no series: the code job c1 is refused"]), ["model v has no series verdict (no series: the code job c1 is refused)"])
        self.assertEqual(bumpjudge._series_reasons("v", ["compare 1: old a, new b", "  u2: faster (new minus old +5.00 tok/s)", "  u5: no difference measured (x); target 100: reached"]), [])
        self.assertEqual(bumpjudge._series_reasons("v", ["  u2: slower (x)", "  u5: somewhat", "  w4: not evaluated"]),
                         ["model v: the series says slower on u2", "model v: the series did not evaluate w4 (no reason given)",
                          "model v: the series has a verdict that adopt does not know (u5: somewhat)"])

    READ_UNJUDGED = ("not evaluated (0 of 1 w4 cold read requests left to judge in all 4 arms, at least 1 needed; paused by the graphics driver: a2 1 of 1)")

    def test_a_read_cell_that_was_not_evaluated_refuses_nothing_and_adopt_says_it(self):
        """The cold read of `w4` is one request an arm, and a pause of 128 ms in one of four arms leaves none to judge (4 of the first 12 real cold reads of `w4` had one): every bump series has
        a `w4.read` cell, so a bump that the decode judged must not be refused for it, and the figures of the other cells stay in the record (a null arm used to empty the whole list)."""
        self.words = {"u2": "faster", "u5": "no difference measured", "w4": "no difference measured", "w4.read": self.READ_UNJUDGED}
        self.figures = {"w4.read": {"old": (None, None), "new": (None, None)}}
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        self.assertEqual(bumpjudge.adoptable(data), [])
        cells = data["final"]["cells"]["v"][0]
        self.assertEqual(cells["u2"]["old"], {"old1": 100.0, "old2": 101.0})
        self.assertEqual(cells["w4.read"], {"word": self.READ_UNJUDGED, "rel": None, "old": {"old1": None, "old2": None}, "new": {"new1": None, "new2": None}})
        self.assertIn("    w4.read: not evaluated (0 of 1 w4 cold read requests left to judge in all 4 arms, at least 1 needed; paused by the graphics driver: a2 1 of 1), "
                      "new against old no figure; medians (tok/s) old no figure; new no figure\n", bump.summary(bump_id))
        self.adopt(bump_id)
        said = [note for note in self.notes if "did not evaluate w4.read" in note]
        self.assertEqual(len(said), 1, self.notes)
        self.assertIn("model v: the series did not evaluate w4.read (0 of 1 w4 cold read requests left to judge", said[0])
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_a_read_cell_that_was_not_evaluated_does_not_hide_a_loss_of_another_cell(self):
        self.words = {"u2": "faster", "u5": "no difference measured", "w4.read": self.READ_UNJUDGED}
        self.figures = {"u5": {"rel": -0.024, "old": (100.0, 101.0), "new": (99.0, 100.5)}, "w4.read": {"old": (None, None), "new": (None, None)}}
        reasons = bumpjudge.adoptable(bumpfile.load(self.mixed_bump()))
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn("model v: the series says no difference measured on u5, and the new commit is -2.4 % against the pinned engine", reasons[0])

    def test_a_read_cell_that_says_slower_refuses_like_any_slower_and_a_decode_cell_not_evaluated_still_does(self):
        self.words = {"u2": "faster", "u5": "no difference measured", "w4.read": "slower"}
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(self.mixed_bump())), ["model v: the series says slower on w4.read"])
        self.assertEqual(bumpjudge._series_reasons("v", ["  u2: faster (x)", "  w4.read: not evaluated (paused)"]), [])
        self.assertEqual(bumpjudge._series_reasons("v", ["  u2: faster (x)", "  w4: not evaluated (arm a2 failed)", "  w4.read: not evaluated (paused)"]),
                         ["model v: the series did not evaluate w4 (arm a2 failed)"])
        self.assertEqual(bumpjudge._unjudged_reads("v", ["  u2: not evaluated (x)", "  w4.read: not evaluated (paused)", "  u5.read: faster (x)"]),
                         ["model v: the series did not evaluate w4.read (paused): the adoption does not wait for a prompt reading, and its row is in the record as the series said it"])

    def test_skipped_numerics_of_llama_needs_a_probe_or_the_owners_words(self):
        why = f"the plan was refused: arm 'c1' runs variant c1, which changes include/llama.h: {bumpjudge.HEADERS_CHANGED}"
        self.numerics = {"v": ("skipped", why)}
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        reasons = bumpjudge.adoptable(data)
        self.assertEqual(len(reasons), 1)
        self.assertIn("the numerics was skipped because the headers changed", reasons[0])
        self.assertIn("--probe", reasons[0])
        self.assertEqual(bumpjudge.adoptable(data, numerics_skipped_ok="the user said so"), [])
        self.assertTrue(bumpjudge.adoptable(data, numerics_skipped_ok="  "))  # no words

    def test_the_text_that_the_probe_stands_in_for_is_what_the_numerics_says(self):
        self.assertIn(bumpjudge.HEADERS_CHANGED, inspect.getsource(numerics.variant_tool))

    def test_a_numerics_that_was_skipped_for_another_reason_takes_only_the_owners_words(self):
        self.numerics = {"v": ("skipped", "the plan was refused: not enough memory")}
        bump_id = self.mixed_bump()
        self.arm(f"bump-{bump_id}-v", "pinned", None)
        self.arm(f"bump-{bump_id}-v", "variant", self.final_job(bump_id))
        data = bumpfile.load(bump_id)
        probe = [(f"bump-{bump_id}-v", "probes/pinned", "probes/variant")]
        reasons = bumpjudge.adoptable(data, probes=probe)
        self.assertEqual(len(reasons), 1)
        self.assertIn("only the user's words", reasons[0])
        self.assertEqual(bumpjudge.adoptable(data, probes=probe, numerics_skipped_ok="memory is short, the user accepts"), [])


class AdoptProbeTest(AdoptBase):
    def setUp(self):
        super().setUp()
        self.numerics = {"v": ("skipped", f"the plan was refused: arm 'c1' runs variant c1, which changes include/llama.h: {bumpjudge.HEADERS_CHANGED}")}

    def probe(self, bump_id, pinned=None, variant=None, **fields):
        slug = f"bump-{bump_id}-v"
        self.arm(slug, "pinned", None, **(pinned or {}))
        self.arm(slug, "variant", self.final_job(bump_id), **(variant or {}), **fields)
        return [(slug, "probes/pinned", "probes/variant")]

    def test_adopt_takes_an_identical_probe_for_skipped_llama_numerics(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id, probes=self.probe(bump_id))
        data = bumpfile.load(bump_id)
        self.assertEqual(data["state"], "adopted")
        self.assertRegex(data["adopt"]["basis"]["v"], r"^skipped \(the plan was refused.*\); accepted because the x3 probe of the pinned build and the final job's variant is identical$")
        self.assertIn("accepted because the x3 probe", read(self.repo, "docs/amd-rdna3.md"))

    def test_a_probe_that_differs_is_refused_and_nothing_is_written(self):
        bump_id = self.mixed_bump()
        other = [{**PROBE_ANSWER, "tokens": [["The", -0.1, [["The", -0.1], ["A", -2.0]]], [" answer", -0.30001, [[" answer", -0.3], [" reply", -1.5]]]]}]
        slug = f"bump-{bump_id}-v"
        self.arm(slug, "pinned", None)
        self.arm(slug, "variant", self.final_job(bump_id), answers=other)
        with self.assertRaisesRegex(bumpfile.BumpError, "its x3 probe is not identical .the answers differ from the pinned build's"):
            self.adopt(bump_id, probes=[(slug, "probes/pinned", "probes/variant")])
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_a_probe_must_be_of_the_pinned_build_and_the_final_jobs_variant(self):
        bump_id = self.mixed_bump()
        slug = f"bump-{bump_id}-v"
        final = self.final_job(bump_id)
        self.arm(slug, "pinned", "c9")
        self.arm(slug, "variant", final)
        self.arm(slug, "failed", final, failed="the engine died")
        self.arm(slug, "other", final, options={"max_context": 1})
        self.arm(slug, "stranger", final, model_id="nosuch")
        self.arm(slug, "pinned2", None)
        for first, second, words in (("pinned", "variant", "the first arm must run the pinned build"), ("pinned2", "failed", "the engine died"),
                                     ("pinned2", "other", r"the two arms must differ in their variant alone, and they differ in options\.max_context, options\.spec"),
                                     ("pinned2", "stranger", "which the final batch of bump p1 did not measure"),
                                     ("pinned2", "missing", "no arm probes/missing")):
            with self.subTest(second), self.assertRaisesRegex(bumpfile.BumpError, words):
                self.adopt(bump_id, probes=[(slug, f"probes/{first}", f"probes/{second}")])
        with self.assertRaisesRegex(bumpfile.BumpError, "no campaign|campaign"):
            self.adopt(bump_id, probes=[("no-such-campaign", "probes/pinned2", "probes/variant")])
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_a_probe_without_the_patch_of_the_start_is_refused(self):
        """The arguments and the variables of a start choose its kernels as its options do: two identical answers of a start that lacks them are of another path of the engine, and a pin went through on them."""
        patch = {"llama": {"llama-vulkan": {"env": {"GGML_VK_FORCE_MMVQ": "1"}}}}
        registry = Registry(self.data_dir)
        registry.set_start("v", {**registry.get("v")["options"]["start"], "config_patch": patch})
        bump_id = self.mixed_bump()
        slug, final = f"bump-{bump_id}-v", self.final_job(bump_id)
        for name, variant, fields in (("pinned", None, {}), ("variant", final, {}), ("pinned-start", None, {"config_patch": patch}), ("variant-start", final, {"config_patch": patch})):
            self.arm(slug, name, variant, **fields)
        for first, second, words in (("pinned", "variant", r"do not run the start that the final batch measured \(config_patch: the start has \{.*GGML_VK_FORCE_MMVQ.*\}, the arms null\)"),
                                     ("pinned", "variant-start", r"the two arms must differ in their variant alone, and they differ in config_patch")):
            with self.subTest(second), self.assertRaisesRegex(bumpfile.BumpError, words):
                self.adopt(bump_id, probes=[(slug, f"probes/{first}", f"probes/{second}")])
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))
        self.adopt(bump_id, probes=[(slug, "probes/pinned-start", "probes/variant-start")])
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_a_variable_or_an_argument_that_one_arm_alone_adds_is_refused(self):
        """An arm file can add variables (`env`) and arguments (`extra_argv`) to what the launcher gives its engine. They choose kernels as the patch of the start does, and `arm.json` has them among those of the
        launch and nowhere else: identical answers of a new build that ran with a fusion switched off say nothing of the build at the start. A variable that one probe had from the shell it was run in is no different."""
        bump_id = self.mixed_bump()
        slug, final = f"bump-{bump_id}-v", self.final_job(bump_id)
        self.arm(slug, "pinned", None)
        self.arm(slug, "variable", final, env_set={"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "GGML_VK_DISABLE_FUSION": "1"})
        self.arm(slug, "argument", final, extra_argv=["--flash-attn", "off"])
        self.arm(slug, "inherited", final, engine_env={"GGML_VK_DISABLE_FUSION": "1"})
        for second, words in (("variable", r"the two arms must differ in their variant alone, and they differ in env_set\.GGML_VK_DISABLE_FUSION;"),
                              ("inherited", r"the two arms must differ in their variant alone, and they differ in engine_env\.GGML_VK_DISABLE_FUSION;"),
                              ("argument", r"the two arms must differ in their variant alone, and they differ in argv;")):
            with self.subTest(second), self.assertRaisesRegex(bumpfile.BumpError, words):
                self.adopt(bump_id, probes=[(slug, "probes/pinned", f"probes/{second}")])
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_a_probe_with_another_context_than_the_start_is_refused(self):
        bump_id = self.mixed_bump()
        shorter = {"options": {"max_context": 2048, "spec": 3}}
        with self.assertRaisesRegex(bumpfile.BumpError, r"do not run the start that the final batch measured \(options\.max_context: the start has 4096, the arms 2048\)"):
            self.adopt(bump_id, probes=self.probe(bump_id, pinned=shorter, variant=shorter))
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_the_options_that_the_launcher_adds_to_a_probe_are_no_difference(self):
        """`arm.json` holds the options that the engine was started with: those that the arm file names and those of the matrix's row beside them, which are the row's for an option that the file gives as
        null too (`EngineAdapter.check_options` drops it)."""
        registry = Registry(self.data_dir)
        registry.set_start("v", {"engine": "llama-vulkan", "options": {"max_context": 4096, "spec": 3, "drafter": None, "ubatch": None}})
        bump_id = self.mixed_bump()
        chosen = {"options": {"max_context": 4096, "spec": 3, "cpu_moe_layers": 12, "drafter": "dflash2"}}
        self.adopt(bump_id, probes=self.probe(bump_id, pinned=chosen, variant=chosen))
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_the_owners_words_stand_in_for_every_skipped_numerics_and_are_in_the_record(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id, numerics_skipped_ok="the user read the plan and accepts it")
        self.assertIn("accepted on the user's words: \"the user read the plan and accepts it\"", bumpfile.load(bump_id)["adopt"]["basis"]["v"])


class UnprovenDropTest(AdoptBase):
    """A port job that ends with no change, with a note that says the new commit has the change, makes the patch `upstream` (dropped) or the hunks that applied the whole of it
    (shortened). Only the local model's note says so: nothing after it can see a wrong drop (the checks and the numerics pass on a patch that was never needed, a speed
    patch does not change an answer, and the series sees a gain of 3 %). Git's own proof is that the original applies in reverse to the final tree."""

    def wrongly_dropped(self):
        """Upstream changed line 8 of the Vulkan file, the context of the second patch's line 10, and not line 10: the patch conflicts, and the driver says upstream has it."""
        self.repo_git("init", "-q", "-b", "main")
        self.three_patches()
        self.commit_repo()
        self.moves_on(self.NEW_TAG, {VULKAN: with_line(LINES, 8, "line 8 changed upstream"), "common/arg.cpp": "flags\n"}, "upstream moves on")
        bump_id = bump.new(self.FAMILY, to=self.NEW_TAG, note=self.notes.append)
        self.outcomes = [self.changes_nothing(note="Upstream has this change in the vulkan helper.", undo=True)]
        self.assertEqual(bumpfinal.run(bump_id, [self.MEASURED], "local", note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "upstream"), (self.c, "clean")])
        return bump_id

    def test_a_patch_dropped_on_a_note_that_the_tree_does_not_bear_out_is_refused_until_the_owner_says_so(self):
        bump_id = self.wrongly_dropped()
        self.assertTrue(bumpfile.load(bump_id)["patches"][1]["unproven"])
        reasons = bumpjudge.adoptable(bumpfile.load(bump_id))
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn(f"patch {self.b} was dropped on the driver's note alone", reasons[0])
        self.assertIn("the original does not apply in reverse to the final tree", reasons[0])
        self.assertIn('--drops-ok "<words>"', reasons[0])
        with self.assertRaisesRegex(bumpfile.BumpError, "is not adoptable: patch 0002-vulkan-second.patch was dropped on the driver's note alone"):
            self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_the_owners_words_accept_it_and_the_record_keeps_them(self):
        bump_id = self.wrongly_dropped()
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id), drops_ok="I read upstream's helper: line 10 is there"), [])
        self.assertTrue(bumpjudge.adoptable(bumpfile.load(bump_id), drops_ok="   "), "no words")
        self.adopt(bump_id, drops_ok="I read upstream's helper: line 10 is there")
        data = bumpfile.load(bump_id)
        self.assertEqual(list(data["adopt"]["accepted"]), [f"patch {self.b}"])
        self.assertIn("accepted on the user's words: \"I read upstream's helper: line 10 is there\"", data["adopt"]["accepted"][f"patch {self.b}"])
        self.assertIn("the original does not apply in reverse to the final tree", data["adopt"]["accepted"][f"patch {self.b}"])
        report = read(bumpfile.bump_dir(bump_id), "BUMP.md")
        self.assertIn("Accepted although a rule refuses it without proof or words:", report)
        self.assertIn(f"- patch {self.b}: dropped on the port job's note", report)

    def test_a_note_that_the_tree_bears_out_needs_no_words(self):
        """The original applies in reverse to the final tree: git says the change is there, so the note's word is no longer the only one."""
        bump_id = self.mixed_bump()  # the third patch is upstream's: `replay` found that by `git apply -R`, which is no note
        self.assertNotIn("unproven", self.entry(bump_id, self.c))
        data = bumpfile.load(bump_id)
        data["patches"][2]["unproven"] = True  # as if a port job had said it
        self.assertEqual(bumpjudge.adoptable(data), [])
        _, _, accepted = bumpjudge._judge(data, None, None)
        self.assertEqual(list(accepted), [f"patch {self.c}"])
        self.assertIn("the original applies in reverse to the final tree", accepted[f"patch {self.c}"])

    def test_a_patch_that_is_cut_down_to_the_hunks_that_applied_is_judged_the_same_way(self):
        """The patch has two hunks. Upstream changed the context of the first and not the hunk; the second applies. The driver keeps the second and says upstream has the first."""
        self.repo_git("init", "-q", "-b", "main")
        self.make_patch(self.a, {OTHER: with_line(with_line(read(self.patch_repo, OTHER), 5, "line 5 by firemine"), 25, "line 25 by firemine")}, "other: two hunks")
        self.commit_repo()
        self.moves_on(self.NEW_TAG, {OTHER: with_line(LINES, 4, "line 4 changed upstream"), "common/arg.cpp": "flags\n"}, "upstream moves on")
        bump_id = bump.new(self.FAMILY, to=self.NEW_TAG, note=self.notes.append)
        self.outcomes = [self.changes_nothing(note="The new commit has the first hunk.")]
        self.assertEqual(bumpfinal.run(bump_id, [self.MEASURED], "local", note=self.notes.append), "replayed")
        entry = self.entry(bump_id, self.a)
        self.assertEqual((entry["status"], entry["unproven"]), ("ported", True))
        reasons = bumpjudge.adoptable(bumpfile.load(bump_id))
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn(f"patch {self.a} was shortened to the hunks that applied on the driver's note alone", reasons[0])
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id), drops_ok="the user checked the first hunk"), [])

    def test_a_port_that_passed_its_checks_is_not_a_drop(self):
        bump_id = self.mixed_bump()  # the second patch was ported by a job that passed
        self.assertIs(self.entry(bump_id, self.b)["unproven"], False)
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id)), [])


class LossTest(AdoptBase):
    """The verdict of a series is `no difference measured` below 3 %: a pin bump is held to never trade speed for the new version, and a loss between 1 and 3 % is a result the
    verdict cannot see (report 01: a 2.4 % loss was `no difference measured`). The point estimates are in the record and `bump show` prints them."""

    def test_a_cell_of_no_difference_whose_pooled_estimate_is_a_loss_of_more_than_one_percent_is_refused(self):
        self.words = {"u2": "faster", "u5": "no difference measured"}
        self.figures = {"u5": {"rel": -0.024, "old": (100.0, 101.0), "new": (99.0, 100.5)}}
        bump_id = self.mixed_bump()
        reasons = bumpjudge.adoptable(bumpfile.load(bump_id))
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn("model v: the series says no difference measured on u5, and the new commit is -2.4 % against the pinned engine", reasons[0])
        self.assertIn('--loss-ok "<words>"', reasons[0])
        with self.assertRaisesRegex(bumpfile.BumpError, "is not adoptable: model v: the series says no difference measured on u5"):
            self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_every_new_arm_below_every_old_arm_is_a_loss_whatever_the_pooled_figure_says(self):
        self.words = {"u2": "no difference measured", "u5": "no difference measured"}
        self.figures = {"u2": {"rel": -0.004, "old": (100.0, 101.0), "new": (98.0, 99.0)}, "u5": {"rel": -0.004, "old": (100.0, 101.0), "new": (99.5, 100.5)}}
        bump_id = self.mixed_bump()
        reasons = bumpjudge.adoptable(bumpfile.load(bump_id))
        self.assertEqual(len(reasons), 1, "u5's arms overlap: no loss, though the estimate is below")
        self.assertIn("on u2, and every new arm is below every old arm (the best new median 99.0 tok/s, the worst old one 100.0)", reasons[0])

    def test_a_loss_within_a_percent_that_overlaps_is_not_one(self):
        self.words = {"u2": "no difference measured", "u5": "no difference measured"}
        self.figures = {"u2": {"rel": -0.01, "old": (100.0, 101.0), "new": (99.0, 100.5)}, "u5": {"rel": 0.02, "old": (100.0, 101.0), "new": (101.0, 103.0)}}
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(self.mixed_bump())), [])

    def test_a_read_cell_is_not_held_to_the_loss_rule(self):
        """One cold read an arm, and arms with the same prefill settings differ by 2 % in it (132.3 to 135.0 s on `w4`): an equal build has both new reads below both old ones one time in six,
        and `-1.1 %` was a loss by the medians. A reading that is a loss the verdict sees says `slower`."""
        self.words = {"u2": "faster", "u5": "no difference measured", "w4.read": "no difference measured"}
        self.figures = {"w4.read": {"rel": -0.011, "old": (680.0, 690.0), "new": (670.0, 676.0)}}
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(self.mixed_bump())), [])
        self.assertEqual(bumpjudge._loss_reasons([{"w4.read": {"word": "no difference measured", "rel": -0.05, "old": {"a": 680.0}, "new": {"b": 600.0}}}]), [])
        self.assertEqual(len(bumpjudge._loss_reasons([{"w4": {"word": "no difference measured", "rel": -0.05, "old": {"a": 680.0}, "new": {"b": 600.0}}}])), 1)

    def test_a_faster_or_a_slower_word_is_the_verdicts_own(self):
        """The floor is for the one word that says nothing: `slower` has its own reason and `faster` is a gain whatever one arm does."""
        self.words = {"u2": "faster", "u5": "slower"}
        self.figures = {"u2": {"rel": -0.05, "old": (100.0, 101.0), "new": (90.0, 91.0)}}
        reasons = bumpjudge.adoptable(bumpfile.load(self.mixed_bump()))
        self.assertEqual(reasons, ["model v: the series says slower on u5"])

    def test_the_owners_words_accept_a_loss_and_the_record_keeps_them(self):
        self.words = {"u2": "faster", "u5": "no difference measured"}
        self.figures = {"u5": {"rel": -0.024, "old": (100.0, 101.0), "new": (99.0, 100.5)}}
        bump_id = self.mixed_bump()
        self.assertEqual(bumpjudge.adoptable(bumpfile.load(bump_id), loss_ok="2.4 % is the price of the new commit's other fixes, the user decided"), [])
        self.adopt(bump_id, loss_ok="the user accepts 2.4 %")
        data = bumpfile.load(bump_id)
        self.assertEqual(list(data["adopt"]["accepted"]), ["model v u5"])
        self.assertIn('accepted on the user\'s words: "the user accepts 2.4 %"', data["adopt"]["accepted"]["model v u5"])
        self.assertIn("- model v u5: no difference measured, and the new commit is -2.4 % against the pinned engine", read(bumpfile.bump_dir(bump_id), "BUMP.md"))

    def test_the_point_estimates_are_recorded_and_shown(self):
        self.figures = {"u2": {"rel": 0.05, "old": (100.0, 101.0), "new": (105.0, 106.0)}}
        bump_id = self.mixed_bump()
        cells = bumpfile.load(bump_id)["final"]["cells"]
        self.assertEqual(cells["v"][0]["u2"], {"word": "faster", "rel": 0.05, "old": {"old1": 100.0, "old2": 101.0}, "new": {"new1": 105.0, "new2": 106.0}})
        shown = bump.summary(bump_id)
        self.assertIn("    u2: faster, new against old +5.0 %; medians (tok/s) old old1 100.0, old2 101.0; new new1 105.0, new2 106.0\n", shown)
        self.assertIn("  u2: faster, new against old +5.0 %; medians (tok/s) old old1 100.0, old2 101.0; new new1 105.0, new2 106.0\n", read(bumpfile.bump_dir(bump_id), "BUMP.md"))

    def test_a_record_with_no_point_estimates_cannot_hold_a_verdict_to_them(self):
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        data["final"]["cells"] = {}
        reasons = bumpjudge.adoptable(data)
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn("the point estimates of its series are not in the record", reasons[0])
        self.assertIn(f"bump run {bump_id}", reasons[0])


if __name__ == "__main__":
    unittest.main()
