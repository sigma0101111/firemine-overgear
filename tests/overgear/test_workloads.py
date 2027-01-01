from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from firemine import bench
from overgear import paths, workloads


def prompt_text(name: str) -> str:
    with open(os.path.join(workloads.PROMPT_DIR, name), encoding="utf-8") as handle:
        return handle.read()


class ShippedPromptsTest(unittest.TestCase):
    def test_prompt_files_match_sums(self):
        workloads.verify_prompts()

    def test_the_probe_prompts_are_the_lab_files_byte_for_byte(self):
        sums = workloads._sums()
        self.assertEqual(sums["quick.txt"], "4c9291ee22ab45c60bb8b095403e4acc41dfbbf43b5fe0feb22cedf33e7c7649")
        self.assertEqual(sums["math.txt"], "6afb80efb0c2ec6dab80d9829397179eb4b7a2e4d1f2759f154ad0c15ada5dcf")
        for name in ("quick.txt", "code.txt", "italiano.txt", "math.txt"):
            self.assertIn(name, sums)


class ConfirmSetTest(unittest.TestCase):
    def test_the_confirm_is_one_fixed_set_with_the_long_prompt_added_for_a_context_that_holds_it(self):
        self.assertEqual(workloads.CONFIRM_WORKLOADS, ("w1", "u2", "u5"))
        self.assertEqual(workloads.W4_MIN_CONTEXT, 98304)
        self.assertEqual(workloads.confirm_set(workloads.W4_MIN_CONTEXT - 1), ["w1", "u2", "u5"])
        self.assertEqual(workloads.confirm_set(workloads.W4_MIN_CONTEXT), ["w1", "u2", "u5", "w4"])
        self.assertEqual(workloads.confirm_set(1048576), ["w1", "u2", "u5", "w4"])
        for context in (4096, 1048576):
            self.assertTrue(set(workloads.confirm_set(context)) <= set(workloads.WORKLOADS))
            self.assertTrue(set(workloads.confirm_set(context)) >= {"u2", "u5"})  # what `confirm` demands


class VerifyPromptsTest(unittest.TestCase):
    """Edits a temporary copy of prompts/ and points the module at it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = os.path.join(tmp.name, "prompts")
        shutil.copytree(workloads.PROMPT_DIR, self.dir)
        patch = mock.patch.object(workloads, "PROMPT_DIR", self.dir)
        patch.start()
        self.addCleanup(patch.stop)

    def edit(self, name: str) -> None:
        with open(os.path.join(self.dir, name), "a", encoding="utf-8") as handle:
            handle.write(" ")

    def test_an_unedited_copy_passes(self):
        workloads.verify_prompts()

    def test_the_deep_texts_are_frozen(self):
        """Two windows of 12,801 tokens each: a text shorter than 100,000 bytes would not hold them."""
        names = sorted(name for name in os.listdir(self.dir) if name.startswith("deep_"))
        self.assertEqual(names, ["deep_italian.txt", "deep_javascript.txt", "deep_procedure.txt", "deep_prose.txt", "deep_python.txt"])
        for name in names:
            self.assertGreaterEqual(os.path.getsize(os.path.join(self.dir, name)), 100_000)
            self.edit(name)
        with self.assertRaises(ValueError) as caught:
            workloads.verify_prompts()
        for name in names:
            self.assertIn("%s differs from SHA256SUMS" % name, str(caught.exception))

    def test_every_changed_file_is_named(self):
        self.edit("italiano.txt")
        self.edit("u5_07.txt")
        with self.assertRaises(ValueError) as caught:
            workloads.verify_prompts()
        self.assertIn("italiano.txt", str(caught.exception))
        self.assertIn("u5_07.txt", str(caught.exception))
        self.assertNotIn("code.txt", str(caught.exception))

    def test_a_missing_file_is_named(self):
        os.remove(os.path.join(self.dir, "u2_03.txt"))
        with self.assertRaisesRegex(ValueError, "u2_03.txt is missing"):
            workloads.verify_prompts()

    def test_a_workload_file_without_a_sum_is_named(self):
        sums = os.path.join(self.dir, "SHA256SUMS")
        with open(sums, encoding="utf-8") as handle:
            lines = [line for line in handle if not line.endswith("  code.txt\n")]
        with open(sums, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
        with self.assertRaisesRegex(ValueError, "code.txt is not in SHA256SUMS"):
            workloads.verify_prompts()

    def test_plan_refuses_a_changed_prompt(self):
        self.edit("code.txt")
        with self.assertRaisesRegex(ValueError, "code.txt differs from SHA256SUMS"):
            workloads.plan_requests(["w5"], runs=5, warmup=1, w4_runs=3)

    def test_plan_ignores_a_change_in_a_prompt_it_does_not_use(self):
        self.edit("italiano.txt")
        workloads.plan_requests(["w5"], runs=5, warmup=1, w4_runs=3)


class PlanRequestsTest(unittest.TestCase):
    def test_plan_w2_has_warmup_then_runs(self):
        reqs = workloads.plan_requests(["w2"], runs=5, warmup=1, w4_runs=3)
        self.assertEqual([r.timed for r in reqs], [False, True, True, True, True, True])
        self.assertEqual(reqs[0].max_tokens, 256)

    def test_unseen_rotation_is_ten_distinct_prompts_after_its_warm_up(self):
        reqs = workloads.plan_requests(["u5"], runs=5, warmup=1, w4_runs=3)
        self.assertEqual([r.timed for r in reqs], [False] + [True] * 10)
        timed = [r for r in reqs if r.timed]
        self.assertEqual(len({r.prompt for r in timed}), 10)
        self.assertNotIn(reqs[0].prompt, {r.prompt for r in timed})  # the warm-up is no repeat: no request of the rotation is a cache hit

    def test_a_rotation_is_warmed_up_with_a_prompt_of_its_kind_that_is_not_in_it(self):
        """The first request of a rotation ran 15 to 21 % under the arm's median on strata-q4 (the first `u2` hit the expert cache 82 % of the time, the
        first `u5` 73 %, against 94 % and 90 % for the second): the engine had not yet adapted to the kind of text. Prose is warmed with prose, code with code."""
        for name, warm in (("u2", "italiano.txt"), ("u5", "code.txt")):
            with self.subTest(name):
                reqs = workloads.plan_requests([name], runs=5, warmup=1, w4_runs=3)
                self.assertEqual((reqs[0].prompt, reqs[0].timed, reqs[0].workload), (prompt_text(warm), False, name))
                self.assertEqual((reqs[0].max_tokens, reqs[0].thinking), (workloads.WORKLOADS[name].max_tokens, False))
                self.assertNotIn(warm, workloads.WORKLOADS[name].files)

    def test_a_rotation_has_as_many_warm_ups_as_the_series_rule_says_and_none_at_zero(self):
        for warmup in (0, 1, 3):
            reqs = workloads.plan_requests(["u2"], runs=5, warmup=warmup, w4_runs=3)
            self.assertEqual([r.timed for r in reqs], [False] * warmup + [True] * 10, warmup)

    def test_w4_has_no_warmup(self):
        self.assertEqual(len(workloads.plan_requests(["w4"], 5, 1, 3)), 3)

    def test_counts_follow_the_arguments(self):
        self.assertEqual(len(workloads.plan_requests(["w5"], runs=7, warmup=2, w4_runs=1)), 9)
        self.assertEqual([r.timed for r in workloads.plan_requests(["w5"], 2, 0, 1)], [True, True])
        self.assertEqual(len(workloads.plan_requests(["w4"], 5, 1, 6)), 6)
        # a rotation is one timed request per file, whatever runs and w4_runs say, and `warmup` untimed ones before them
        self.assertEqual([r.timed for r in workloads.plan_requests(["u2"], 9, 4, 8)], [False] * 4 + [True] * 10)

    def test_fixed_workloads_repeat_one_prompt(self):
        for name in ("w1", "w2", "w5", "w4"):
            reqs = workloads.plan_requests([name], runs=4, warmup=1, w4_runs=3)
            self.assertEqual(len({r.prompt for r in reqs}), 1, name)
            self.assertTrue(all(r.workload == name for r in reqs), name)

    def test_workload_specs(self):
        plan = lambda name: workloads.plan_requests([name], runs=1, warmup=0, w4_runs=1)[0]
        w1 = plan("w1")
        self.assertEqual((w1.prompt, w1.max_tokens, w1.thinking), (bench.DECODE_PROMPT, 128, None))
        w2 = plan("w2")
        self.assertEqual((w2.prompt, w2.max_tokens, w2.thinking), (prompt_text("italiano.txt"), 256, False))
        w5 = plan("w5")
        self.assertEqual((w5.prompt, w5.max_tokens, w5.thinking), (prompt_text("code.txt"), 512, False))
        w4 = plan("w4")
        self.assertEqual((w4.prompt, w4.max_tokens, w4.thinking), (prompt_text("long64k.txt"), 128, False))
        u2 = plan("u2")
        self.assertEqual((u2.prompt, u2.max_tokens, u2.thinking), (prompt_text("u2_01.txt"), 256, False))
        u5 = plan("u5")
        self.assertEqual((u5.prompt, u5.max_tokens, u5.thinking), (prompt_text("u5_01.txt"), 512, False))

    def test_rotations_follow_file_order(self):
        for name in ("u2", "u5"):
            reqs = workloads.plan_requests([name], runs=1, warmup=0, w4_runs=1)
            self.assertEqual([r.prompt for r in reqs], [prompt_text("%s_%02d.txt" % (name, i)) for i in range(1, 11)])

    def test_workloads_keep_the_order_given(self):
        reqs = workloads.plan_requests(["w5", "w1"], runs=2, warmup=1, w4_runs=3)
        self.assertEqual([r.workload for r in reqs], ["w5"] * 3 + ["w1"] * 3)

    def test_unknown_workload_is_named(self):
        with self.assertRaisesRegex(ValueError, "unknown workload 'w9'"):
            workloads.plan_requests(["w2", "w9"], runs=5, warmup=1, w4_runs=3)

    def test_invalid_counts_are_refused(self):
        for runs, warmup, w4_runs in ((0, 1, 3), (5, -1, 3), (5, 1, 0)):
            with self.assertRaises(ValueError, msg=(runs, warmup, w4_runs)):
                workloads.plan_requests(["w2"], runs, warmup, w4_runs)

    def test_probe_requests_come_first_cold_then_cached(self):
        reqs = workloads.plan_requests(["w2", "x3"], runs=1, warmup=0, w4_runs=1)
        self.assertEqual([r.label for r in reqs[:6]], ["quick-cold", "quick-cached", "code-cold", "code-cached",
                                                       "italiano-cold", "italiano-cached"])
        self.assertFalse(any(r.timed for r in reqs[:6]))
        self.assertEqual([r.workload for r in reqs], ["x3"] * 6 + ["w2"])

    def test_the_probe_goes_first_whatever_the_order_of_the_names(self):
        reqs = workloads.plan_requests(["w5", "w2", "x3", "w1"], runs=1, warmup=1, w4_runs=1)
        self.assertEqual([r.workload for r in reqs], ["x3"] * 6 + ["w5", "w5", "w2", "w2", "w1", "w1"])

    def test_the_probe_alone_is_six_requests_and_asking_twice_does_not_repeat_it(self):
        self.assertEqual(len(workloads.plan_requests(["x3"], runs=5, warmup=2, w4_runs=3)), 6)
        self.assertEqual(len(workloads.plan_requests(["x3", "x3"], runs=5, warmup=2, w4_runs=3)), 6)

    def test_a_probe_request_is_the_file_asked_twice_with_the_probes_own_limits(self):
        reqs = workloads.plan_requests(["x3"], runs=5, warmup=2, w4_runs=3)
        for index, name in enumerate(("quick", "code", "italiano")):
            cold, cached = reqs[2 * index], reqs[2 * index + 1]
            self.assertEqual(cold.prompt, prompt_text(name + ".txt"))
            self.assertEqual(cached.prompt, cold.prompt)
            self.assertEqual((cold.max_tokens, cold.thinking, cold.timed, cold.workload), (128, False, False, "x3"))

    def test_the_other_requests_have_no_label_and_keep_their_counts(self):
        reqs = workloads.plan_requests(["w2", "u2"], runs=3, warmup=1, w4_runs=1)
        self.assertEqual({r.label for r in reqs}, {""})
        self.assertEqual(len(reqs), 4 + 11)

    def test_the_probe_spec(self):
        self.assertEqual(workloads.WORKLOADS["x3"], workloads.Workload(kind=workloads.PROBE, max_tokens=128, thinking=False,
                                                                       files=("quick.txt", "code.txt", "italiano.txt")))

    def test_a_probe_prompt_that_changed_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = os.path.join(scratch, "prompts")
            shutil.copytree(workloads.PROMPT_DIR, directory)
            with open(os.path.join(directory, "quick.txt"), "a", encoding="utf-8") as handle:
                handle.write(" ")
            with mock.patch.object(workloads, "PROMPT_DIR", directory), self.assertRaisesRegex(ValueError, "quick.txt differs from SHA256SUMS"):
                workloads.plan_requests(["x3"], runs=1, warmup=0, w4_runs=1)

    def test_sampled_policy_omits_the_sampling_fields(self):
        self.assertEqual(workloads.SAMPLED_POLICY, "omit")

    def test_a_sampled_request_carries_a_seed_that_depends_on_its_prompt_alone(self):
        """A request that names no seed is drawn a new one by both engines, so two arms would sample two different answers to one prompt and the
        acceptance of a drafter would carry the dice. The seed is the same for the same prompt on every arm and every run."""
        first, second = workloads.plan_requests(["u2"], runs=1, warmup=0, w4_runs=1)[:2]
        self.assertEqual(workloads.sampling_seed(first), workloads.sampling_seed(first))
        self.assertNotEqual(workloads.sampling_seed(first), workloads.sampling_seed(second))
        again = workloads.plan_requests(["u2"], runs=7, warmup=2, w4_runs=3)[2]  # the same prompt in another plan
        self.assertEqual(again.prompt, first.prompt)
        self.assertEqual(workloads.sampling_seed(again), workloads.sampling_seed(first))
        for request in workloads.plan_requests(["u2", "u5", "w1"], runs=1, warmup=0, w4_runs=1):
            self.assertTrue(1 <= workloads.sampling_seed(request) < workloads.SEED_MODULUS)


class MessagesWorkloadTest(unittest.TestCase):
    """The workload `cc`: the brain's own requests, frozen in the lab (`<lab>/workloads/cc/NN.json` and SHA256SUMS), never in the repository."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lab = os.path.join(tmp.name, "lab")
        patch = mock.patch.object(paths, "lab_root", return_value=self.lab)
        patch.start()
        self.addCleanup(patch.stop)
        self.dir = os.path.join(self.lab, "workloads", "cc")

    def body(self, text: str) -> str:
        return json.dumps({"model": "m", "max_tokens": 32000, "messages": [{"role": "user", "content": text}]})

    def freeze(self, bodies: dict, sums: dict | None = None) -> None:
        """Write the files of `bodies` (name -> text) and a SHA256SUMS that lists them, or exactly `sums` (name -> digest) when given."""
        os.makedirs(self.dir)
        for name, text in bodies.items():
            with open(os.path.join(self.dir, name), "w", encoding="utf-8") as stream:
                stream.write(text)
        listed = sums if sums is not None else {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in bodies.items()}
        with open(os.path.join(self.dir, "SHA256SUMS"), "w", encoding="utf-8") as stream:
            stream.writelines("%s  %s\n" % (digest, name) for name, digest in listed.items())

    def test_the_spec(self):
        self.assertEqual(workloads.MESSAGES, "messages")
        self.assertEqual(workloads.WORKLOADS["cc"], workloads.Workload(kind=workloads.MESSAGES, max_tokens=1024, thinking=None))

    def test_the_plan_is_every_body_in_file_order_and_the_first_warmup_of_them_are_not_timed(self):
        """The first body ran 21 % under the arm's median on strata-q4 (66 % expert cache hits against 87 % for the second): the engine had not yet adapted to
        the session. Its warm-up is the first body itself, so that every later body reuses the cache of the one before as it did, and every arm times the
        same bodies."""
        bodies = {"01.json": self.body("one"), "02.json": self.body("two"), "10.json": self.body("ten")}
        self.freeze(dict(reversed(list(bodies.items()))))  # written in another order than the files' own
        reqs = workloads.plan_requests(["cc"], runs=5, warmup=1, w4_runs=3)
        self.assertEqual([r.prompt for r in reqs], list(bodies.values()))
        self.assertEqual([r.label for r in reqs], ["01.json", "02.json", "10.json"])
        self.assertEqual([r.timed for r in reqs], [False, True, True])
        self.assertTrue(all(r.workload == "cc" and r.max_tokens == 1024 and r.thinking is None for r in reqs))
        self.assertTrue(all(workloads.is_messages(r) for r in reqs))
        self.assertFalse(any(workloads.is_messages(r) for r in workloads.plan_requests(["w2"], 1, 0, 1)))

    def test_warmup_counts_the_untimed_bodies_and_the_last_body_is_always_timed(self):
        self.freeze({"%02d.json" % number: self.body(str(number)) for number in range(1, 5)})
        for warmup, untimed in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 3), (9, 3)):
            reqs = workloads.plan_requests(["cc"], runs=5, warmup=warmup, w4_runs=3)
            self.assertEqual([r.timed for r in reqs], [False] * untimed + [True] * (4 - untimed), warmup)

    def test_the_files_are_ordered_by_their_number_not_their_text(self):
        self.freeze({"%02d.json" % number: self.body(str(number)) for number in (100, 9, 10, 2)})
        self.assertEqual([r.label for r in workloads.plan_requests(["cc"], 1, 0, 1)], ["02.json", "09.json", "10.json", "100.json"])

    def test_cc_goes_where_it_is_named_among_the_other_workloads(self):
        self.freeze({"01.json": self.body("one")})
        reqs = workloads.plan_requests(["w5", "cc", "w1"], runs=1, warmup=0, w4_runs=1)
        self.assertEqual([r.workload for r in reqs], ["w5", "cc", "w1"])

    def test_a_changed_body_refuses_the_series(self):
        self.freeze({"01.json": self.body("one"), "02.json": self.body("two")})
        with open(os.path.join(self.dir, "02.json"), "a", encoding="utf-8") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "workload cc: 02.json differs from SHA256SUMS"):
            workloads.plan_requests(["cc"], runs=1, warmup=0, w4_runs=1)
        with self.assertRaisesRegex(ValueError, "02.json differs from SHA256SUMS"):
            workloads.verify_frozen("cc")

    def test_the_effort_of_a_frozen_body_is_found_by_its_sum(self):
        """The record of a request has the sum of its body and not the body."""
        bodies = {"01.json": '{"messages": [], "output_config": {"effort": "high"}}', "02.json": '{"messages": [], "output_config": {"effort": "max"}}', "03.json": self.body("three")}
        self.freeze(bodies)
        high, highest, none = (hashlib.sha256(text.encode("utf-8")).hexdigest() for text in bodies.values())
        self.assertEqual([workloads.frozen_effort("cc", digest) for digest in (high, highest, none, "0" * 64)], ["high", "max", None, None])
        self.assertIsNone(workloads.frozen_effort("ccn", high))  # not frozen in this lab
        with open(os.path.join(self.dir, "01.json"), "a", encoding="utf-8") as stream:
            stream.write(" ")
        self.assertIsNone(workloads.frozen_effort("cc", high))  # no longer the body that was sent

    def test_a_missing_body_and_a_body_without_a_sum_are_both_named(self):
        self.freeze({"01.json": self.body("one"), "03.json": self.body("three")}, sums={
            "01.json": hashlib.sha256(self.body("one").encode()).hexdigest(), "02.json": "0" * 64})
        with self.assertRaises(ValueError) as caught:
            workloads.plan_requests(["cc"], runs=1, warmup=0, w4_runs=1)
        self.assertIn("02.json is missing", str(caught.exception))
        self.assertIn("03.json is not in SHA256SUMS", str(caught.exception))
        self.assertNotIn("01.json", str(caught.exception))

    def test_a_workload_that_was_never_frozen_is_refused_with_the_command_that_freezes_it(self):
        with self.assertRaisesRegex(ValueError, r"workload cc is not frozen.*workload freeze cc"):
            workloads.plan_requests(["cc"], runs=1, warmup=0, w4_runs=1)
        os.makedirs(self.dir)
        with self.assertRaisesRegex(ValueError, "workload cc is not frozen"):
            workloads.verify_frozen("cc")  # a directory with no bodies is not a frozen workload either

    def test_a_directory_without_sums_is_refused(self):
        self.freeze({"01.json": self.body("one")})
        os.remove(os.path.join(self.dir, "SHA256SUMS"))
        with self.assertRaisesRegex(ValueError, "SHA256SUMS is missing"):
            workloads.plan_requests(["cc"], runs=1, warmup=0, w4_runs=1)

    def test_a_sums_file_that_is_not_in_the_format_of_sha256sum_is_refused(self):
        self.freeze({"01.json": self.body("one")})
        with open(os.path.join(self.dir, "SHA256SUMS"), "w", encoding="utf-8") as stream:
            stream.write("01.json\n")
        with self.assertRaisesRegex(ValueError, "workload cc: SHA256SUMS .* is not in the format of sha256sum"):
            workloads.plan_requests(["cc"], runs=1, warmup=0, w4_runs=1)

    def test_a_listed_file_that_is_not_a_numbered_body_is_refused(self):
        self.freeze({"01.json": self.body("one"), "notes.txt": "x"})
        with self.assertRaisesRegex(ValueError, r"notes.txt is not a body \(NN.json\)"):
            workloads.plan_requests(["cc"], runs=1, warmup=0, w4_runs=1)

    def test_a_body_that_is_not_a_request_is_refused_even_when_its_sum_is_right(self):
        self.freeze({"01.json": "not json", "02.json": json.dumps({"model": "m"}), "03.json": json.dumps([1])})
        with self.assertRaises(ValueError) as caught:
            workloads.verify_frozen("cc")
        for name in ("01.json is not JSON", "02.json has no messages", "03.json is not a JSON object"):
            self.assertIn(name, str(caught.exception))

    def test_only_a_workload_of_kind_messages_is_frozen_in_the_lab(self):
        with self.assertRaisesRegex(ValueError, "workload w2 is not a workload of frozen requests"):
            workloads.verify_frozen("w2")


if __name__ == "__main__":
    unittest.main()


class BrainWorkloadsTest(unittest.TestCase):
    """`cc` and `ccn`: the same requests of Claude Code under two names, because the figures of the models of `nemochonk` are under the second and those of every other model under the first."""

    def test_ccn_is_a_workload_of_frozen_requests_like_cc_and_is_never_a_default(self):
        self.assertEqual(workloads.WORKLOADS["ccn"], workloads.WORKLOADS["cc"])
        self.assertEqual(workloads.WORKLOADS["ccn"].kind, workloads.MESSAGES)
        self.assertTrue(workloads.is_messages_workload("ccn"))
        from overgear import phases
        self.assertNotIn("ccn", phases.resolve_workloads(None, 1048576))
        with mock.patch.object(paths, "lab_root", return_value="/lab"):
            self.assertEqual(workloads.frozen_dir("ccn"), "/lab/workloads/ccn")

    def test_the_architecture_says_the_workload(self):
        self.assertEqual(workloads.brain_workload("nemochonk"), "ccn")
        for arch in ("qwen4exp", "qwen35moe", "gemma4", None):
            self.assertEqual(workloads.brain_workload(arch), "cc", arch)

    def test_cc_is_refused_for_nemochonk_with_a_sentence_that_names_ccn(self):
        with mock.patch.object(workloads, "frozen_exists", return_value=False):
            with self.assertRaisesRegex(ValueError, r"workload cc is not the one of a model of architecture nemochonk, whose figures are under ccn: use ccn \(not frozen yet: "
                                                    r"`scripts/overgear workload freeze ccn <transcript>... --arch nemochonk`\)"):
                workloads.check_brain_workload("cc", "nemochonk")
        with mock.patch.object(workloads, "frozen_exists", return_value=True):
            with self.assertRaisesRegex(ValueError, r"use ccn$"):
                workloads.check_brain_workload("cc", "nemochonk")

    def test_ccn_is_refused_for_any_other_architecture(self):
        with mock.patch.object(workloads, "frozen_exists", return_value=True):
            with self.assertRaisesRegex(ValueError, r"workload ccn is not the one of a model of architecture qwen4exp, whose figures are under cc: use cc$"):
                workloads.check_brain_workload("ccn", "qwen4exp")

    def test_the_right_workload_and_every_other_pass(self):
        workloads.check_brain_workload("ccn", "nemochonk")
        workloads.check_brain_workload("cc", "qwen4exp")
        workloads.check_brain_workload("cc", None)    # no model known: nothing to say
        workloads.check_brain_workload("ccn", None)
        workloads.check_brain_workload("w1", "nemochonk")
        workloads.check_brain_workload("u5", "nemochonk")

    def test_the_freeze_hint_of_an_unfrozen_ccn_names_the_architecture(self):
        with mock.patch.object(paths, "lab_root", return_value="/nonexistent-lab"):
            with self.assertRaisesRegex(ValueError, r"workload ccn is not frozen: .*workload freeze ccn <transcript>\.\.\. --arch"):
                workloads.verify_frozen("ccn")

