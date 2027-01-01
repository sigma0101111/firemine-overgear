"""Tests of the exactness probe's comparison: `exact.compare` (token by token, logprobs included), `exact.describe` (the lines of the
command), `exact.load` (an arm's probe.json) and the `exact` command with its exit codes.

The probes here are made by hand; tests/overgear/test_arms.py runs real arms on the timing engine and compares what they saved."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from overgear import campaign, cli, exact, fsio, paths


def probe(label: str, tokens: list, logprobs: list, alts: list | None = None, text: str | None = None, reasoning: str = "",
          sha: str | None = None, draft: dict | None = None) -> dict:
    """One record of probe.json. `alts` gives the two alternatives' logprobs of each token (default: the token itself, then a
    rival one nat below); the alternative's name is the token's with a tilde."""
    alts = alts or [[logprob, logprob - 1.0] for logprob in logprobs]
    rows = [[token, logprob, [[token, pair[0]], ["~" + token, pair[1]]]] for token, logprob, pair in zip(tokens, logprobs, alts)]
    return {"label": label, "prompt_sha": sha or label.ljust(64, "0"), "text": "".join(tokens) if text is None else text,
            "reasoning": reasoning, "tokens": rows, "draft": draft}


class CompareTest(unittest.TestCase):
    def test_identical_probes(self):
        a = [probe("quick-cold", ["The", " hash"], [-0.1, -0.2])]
        result = exact.compare(a, copy.deepcopy(a))
        self.assertEqual(result["verdict"], "identical")
        cell = result["prompts"][0]
        self.assertEqual((cell["label"], cell["identical"], cell["logprobs_identical"], cell["prefix"], cell["tokens"]),
                         ("quick-cold", True, True, 2, [2, 2]))
        self.assertIsNone(cell["first_divergence"])
        self.assertEqual(cell["max_gap_before"], 0.0)

    def test_first_divergence_reports_index_gaps_and_prefix_noise(self):
        a = [probe("quick-cold", ["A", "B", "C"], [-0.1, -0.5, -0.2], alts=[[-0.1, -3.0], [-0.5, -0.9], [-0.2, -2.0]])]
        b = [probe("quick-cold", ["A", "B", "D"], [-0.1, -0.4, -0.3], alts=[[-0.1, -3.0], [-0.4, -1.0], [-0.3, -0.35]])]
        result = exact.compare(a, b)
        p = result["prompts"][0]
        self.assertEqual(result["verdict"], "differs")
        self.assertEqual((p["identical"], p["logprobs_identical"], p["prefix"], p["tokens"]), (False, False, 2, [3, 3]))
        self.assertEqual(p["first_divergence"]["index"], 2)
        self.assertEqual(p["first_divergence"]["after"], "AB")
        self.assertAlmostEqual(p["first_divergence"]["old"]["gap"], 1.8)
        self.assertAlmostEqual(p["first_divergence"]["new"]["gap"], 0.05)
        self.assertEqual((p["first_divergence"]["old"]["token"], p["first_divergence"]["new"]["token"]), ("C", "D"))
        self.assertEqual((p["first_divergence"]["old"]["logprob"], p["first_divergence"]["new"]["logprob"]), (-0.2, -0.3))
        self.assertAlmostEqual(p["max_gap_before"], 0.1)

    def test_a_divergence_names_the_alternatives_of_each_side(self):
        a = [probe("code-cold", ["x"], [-0.4], alts=[[-0.4, -0.9]])]
        b = [probe("code-cold", ["y"], [-0.5], alts=[[-0.5, -0.6]])]
        divergence = exact.compare(a, b)["prompts"][0]["first_divergence"]
        self.assertEqual(divergence["old"]["top"], [["x", -0.4], ["~x", -0.9]])
        self.assertEqual(divergence["new"]["top"], [["y", -0.5], ["~y", -0.6]])

    def test_after_is_the_last_six_tokens_before_the_divergence_joined(self):
        tokens = [" t%d" % number for number in range(9)]
        a = [probe("quick-cold", tokens + ["X"], [-0.1] * 10)]
        b = [probe("quick-cold", tokens + ["Y"], [-0.1] * 10)]
        divergence = exact.compare(a, b)["prompts"][0]["first_divergence"]
        self.assertEqual(divergence["index"], 9)
        self.assertEqual(divergence["after"], " t3 t4 t5 t6 t7 t8")

    def test_a_divergence_at_the_first_token_has_nothing_before_it(self):
        a, b = [probe("quick-cold", ["A"], [-0.1])], [probe("quick-cold", ["B"], [-0.1])]
        p = exact.compare(a, b)["prompts"][0]
        self.assertEqual((p["first_divergence"]["index"], p["first_divergence"]["after"], p["prefix"], p["max_gap_before"]), (0, "", 0, 0.0))

    def test_a_logprob_difference_alone_is_not_identical(self):
        a = [probe("quick-cold", ["A", "B"], [-0.1, -0.5])]
        b = [probe("quick-cold", ["A", "B"], [-0.1, -0.5000001])]
        result = exact.compare(a, b)
        p = result["prompts"][0]
        self.assertEqual(result["verdict"], "differs")
        self.assertEqual((p["identical"], p["logprobs_identical"], p["prefix"]), (False, False, 2))
        self.assertIsNone(p["first_divergence"])  # the tokens are the same: there is no divergence, only noise
        self.assertAlmostEqual(p["max_gap_before"], 1e-7)

    def test_the_comparison_is_exact_float_equality(self):
        a = [probe("quick-cold", ["A"], [-0.1])]
        b = [probe("quick-cold", ["A"], [-0.1 - 1e-15])]
        self.assertEqual(exact.compare(a, b)["verdict"], "differs")

    def test_an_alternative_that_differs_alone_is_not_identical(self):
        a = [probe("quick-cold", ["A"], [-0.1], alts=[[-0.1, -2.0]])]
        b = [probe("quick-cold", ["A"], [-0.1], alts=[[-0.1, -2.5]])]
        p = exact.compare(a, b)["prompts"][0]
        self.assertEqual((p["identical"], p["logprobs_identical"], p["max_gap_before"]), (False, False, 0.0))
        self.assertIsNone(p["first_divergence"])

    def test_the_text_and_the_reasoning_count(self):
        a = [probe("quick-cold", ["A"], [-0.1])]
        for change in ({"text": "B"}, {"reasoning": "thought"}):
            with self.subTest(change=change):
                b = [{**copy.deepcopy(a[0]), **change}]
                p = exact.compare(a, b)["prompts"][0]
                self.assertEqual((p["identical"], p["logprobs_identical"]), (False, True))
                self.assertEqual(exact.compare(a, b)["verdict"], "differs")

    def test_the_drafter_counts_are_not_part_of_the_answer(self):
        a = [probe("quick-cold", ["A"], [-0.1], draft={"accepted": 5, "generated": 10})]
        b = [probe("quick-cold", ["A"], [-0.1], draft={"accepted": 4, "generated": 10})]
        self.assertEqual(exact.compare(a, b)["verdict"], "identical")

    def test_an_answer_that_ends_early_diverges_where_it_ends(self):
        a = [probe("quick-cold", ["A", "B"], [-0.1, -0.2])]
        b = [probe("quick-cold", ["A", "B", "C"], [-0.1, -0.2, -0.3])]
        p = exact.compare(a, b)["prompts"][0]
        self.assertEqual((p["prefix"], p["tokens"], p["identical"]), (2, [2, 3], False))
        self.assertEqual((p["first_divergence"]["index"], p["first_divergence"]["after"]), (2, "AB"))
        self.assertIsNone(p["first_divergence"]["old"])  # it had no third token
        self.assertEqual(p["first_divergence"]["new"]["token"], "C")
        reverse = exact.compare(b, a)["prompts"][0]["first_divergence"]
        self.assertEqual((reverse["old"]["token"], reverse["new"]), ("C", None))

    def test_the_verdict_is_differs_when_one_prompt_differs_and_every_prompt_is_reported(self):
        a = [probe("quick-cold", ["A"], [-0.1]), probe("quick-cached", ["B"], [-0.1]), probe("code-cold", ["C"], [-0.1])]
        b = copy.deepcopy(a)
        b[1] = probe("quick-cached", ["X"], [-0.1])
        result = exact.compare(a, b)
        self.assertEqual(result["verdict"], "differs")
        self.assertEqual([(p["label"], p["identical"]) for p in result["prompts"]],
                         [("quick-cold", True), ("quick-cached", False), ("code-cold", True)])

    def test_other_labels_are_not_comparable(self):
        one, two = probe("quick-cold", ["A"], [-0.1]), probe("code-cold", ["A"], [-0.1])
        for name, old, new in (("another label", [one], [probe("quick-cached", ["A"], [-0.1])]), ("fewer probes", [one], []),
                               ("more probes", [one], [one, two]), ("the order", [one, two], [two, one])):
            with self.subTest(name):
                result = exact.compare(old, new)
                self.assertEqual(result["verdict"], "not comparable")
                self.assertEqual(result["prompts"], [])
                self.assertIn("labels", result["why"])

    def test_the_same_label_over_another_prompt_is_not_comparable(self):
        a = [probe("quick-cold", ["A"], [-0.1], sha="a" * 64)]
        b = [probe("quick-cold", ["A"], [-0.1], sha="b" * 64)]
        result = exact.compare(a, b)
        self.assertEqual(result["verdict"], "not comparable")
        self.assertIn("quick-cold", result["why"])
        self.assertEqual(result["prompts"], [])

    def test_no_probe_on_either_side_is_not_comparable(self):
        self.assertEqual(exact.compare([], [])["verdict"], "not comparable")

    def test_the_arguments_are_not_changed(self):
        a = [probe("quick-cold", ["A", "B"], [-0.1, -0.2])]
        b = [probe("quick-cold", ["A", "C"], [-0.1, -0.3])]
        before = copy.deepcopy((a, b))
        exact.compare(a, b)
        self.assertEqual((a, b), before)

    def test_a_result_is_json(self):
        a = [probe("quick-cold", ["A", "B"], [-0.1, -0.2])]
        b = [probe("quick-cold", ["A", "C"], [-0.1, -0.3])]
        result = exact.compare(a, b)
        self.assertEqual(json.loads(json.dumps(result)), result)


class DescribeTest(unittest.TestCase):
    def test_an_identical_result_says_so_per_prompt_and_in_the_end(self):
        a = [probe("quick-cold", ["A", "B"], [-0.1, -0.2]), probe("quick-cached", ["A", "B"], [-0.1, -0.2])]
        lines = exact.describe(exact.compare(a, copy.deepcopy(a)))
        self.assertEqual(lines[0], "== quick-cold: IDENTICAL, common prefix 2 of 2 / 2 tokens")
        self.assertEqual(lines[1], "== quick-cached: IDENTICAL, common prefix 2 of 2 / 2 tokens")
        self.assertEqual(lines[-1], "verdict: identical (2 of 2 prompts identical)")

    def test_a_difference_is_laid_out_as_compare_exact_does(self):
        a = [probe("code-cold", ["#", "x"], [-0.8445, -0.2])]
        b = [probe("code-cold", ["```", "x"], [-0.8543, -0.2])]
        a[0]["tokens"][0][2] = [["#", -0.8445], ["```", -0.8747]]  # the real alternatives of the lab's run
        b[0]["tokens"][0][2] = [["```", -0.8543], ["#", -0.8890]]
        lines = exact.describe(exact.compare(a, b))
        self.assertEqual(lines, [
            "== code-cold: differs, common prefix 0 of 2 / 2 tokens",
            "   first difference at token 0 after ''",
            "   old chose '#' lp -0.8445   top: '#' -0.8445 | '```' -0.8747",
            "   new chose '```' lp -0.8543   top: '```' -0.8543 | '#' -0.8890",
            "   top-1/top-2 gap: old 0.0302, new 0.0347 (nats)",
            "verdict: differs (1 of 1 prompts differ)",
        ])

    def test_the_noise_before_a_divergence_is_given_when_there_is_a_prefix(self):
        a = [probe("quick-cold", ["A", "B", "C"], [-0.1, -0.5, -0.2])]
        b = [probe("quick-cold", ["A", "B", "D"], [-0.1, -0.4, -0.3])]
        lines = exact.describe(exact.compare(a, b))
        self.assertEqual(lines[-2], "   top-1/top-2 gap: old 1.0000, new 1.0000 (nats); largest logprob difference before it 0.1000")

    def test_a_logprob_difference_without_a_divergence_is_named(self):
        a = [probe("quick-cold", ["A"], [-0.1])]
        b = [probe("quick-cold", ["A"], [-0.11])]
        lines = exact.describe(exact.compare(a, b))
        self.assertEqual(lines[0], "== quick-cold: differs, common prefix 1 of 1 / 1 tokens")
        self.assertEqual(lines[1], "   the tokens are the same; the logprobs or the alternatives differ, the chosen tokens' logprobs by at most 0.0100")
        self.assertEqual(lines[-1], "verdict: differs (1 of 1 prompts differ)")

    def test_a_text_difference_with_the_same_tokens_is_named(self):
        a = [probe("quick-cold", ["A"], [-0.1])]
        b = [{**copy.deepcopy(a[0]), "reasoning": "x"}]
        lines = exact.describe(exact.compare(a, b))
        self.assertEqual(lines[1], "   the tokens and logprobs are the same; the text or the reasoning differs")

    def test_an_answer_that_ended_is_named(self):
        a = [probe("quick-cold", ["A"], [-0.1])]
        b = [probe("quick-cold", ["A", "B"], [-0.1, -0.2])]
        lines = exact.describe(exact.compare(a, b))
        self.assertEqual(lines[1], "   first difference at token 1 after 'A'")
        self.assertEqual(lines[2], "   old ended")
        self.assertTrue(lines[3].startswith("   new chose 'B' lp -0.2000"))

    def test_not_comparable_gives_the_reason(self):
        lines = exact.describe(exact.compare([probe("quick-cold", ["A"], [-0.1])], [probe("code-cold", ["A"], [-0.1])]))
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("verdict: not comparable: "))
        self.assertIn("quick-cold", lines[0])
        self.assertIn("code-cold", lines[0])

    def test_the_text_of_a_token_is_shown_as_python_shows_it(self):
        a = [probe("quick-cold", ["\n"], [-0.1])]
        b = [probe("quick-cold", [" the"], [-0.1])]
        lines = exact.describe(exact.compare(a, b))
        self.assertIn("old chose '\\n'", lines[2])


class LoadTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.arm = scratch.name

    def write(self, data) -> None:
        fsio.write_json(os.path.join(self.arm, "probe.json"), data)

    def test_the_probe_of_an_arm_is_read_back(self):
        probes = [probe("quick-cold", ["A", "B"], [-0.1, -0.2], draft={"accepted": 1, "generated": 2})]
        self.write(probes)
        self.assertEqual(exact.load(self.arm), probes)

    def test_an_arm_without_a_probe_says_how_to_get_one(self):
        with self.assertRaisesRegex(exact.ExactError, r"has no probe\.json.*workload x3"):
            exact.load(self.arm)

    def test_a_file_that_is_not_a_probe_is_refused(self):
        good = probe("quick-cold", ["A"], [-0.1])
        for name, data in (("an object", {"label": "quick-cold"}), ("an empty list", []), ("not records", ["x"]),
                           ("no label", [{k: v for k, v in good.items() if k != "label"}]),
                           ("no tokens", [{k: v for k, v in good.items() if k != "tokens"}]),
                           ("a token of the wrong shape", [{**good, "tokens": [["A", -0.1]]}]),
                           ("a logprob that is text", [{**good, "tokens": [["A", "x", [["A", -0.1], ["B", -0.2]]]]}]),
                           ("a text that is a number", [{**good, "text": 5}])):
            with self.subTest(name):
                self.write(data)
                with self.assertRaisesRegex(exact.ExactError, "probe.json"):
                    exact.load(self.arm)

    def test_a_file_that_is_not_json_is_refused(self):
        with open(os.path.join(self.arm, "probe.json"), "w", encoding="utf-8") as stream:
            stream.write("{")
        with self.assertRaisesRegex(exact.ExactError, "probe.json is not valid JSON"):
            exact.load(self.arm)


class CommandTest(unittest.TestCase):
    """`exact <slug> <sid>/<arm> <sid>/<arm>` on a dossier whose arms hold hand-made probes."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": scratch.name})
        patch.start()
        self.addCleanup(patch.stop)
        self.c = campaign.Campaign.create(paths.campaign_root(), "/m/a.gguf", "Q8_0", 32768, slug="t1")
        self.same = [probe("quick-cold", ["A", "B"], [-0.1, -0.2]), probe("quick-cached", ["A", "B"], [-0.1, -0.2])]

    def put(self, sid: str, arm: str, probes) -> None:
        directory = os.path.join(self.c.dir, "series", sid, "arms", arm)
        os.makedirs(directory, exist_ok=True)
        if probes is not None:
            fsio.write_json(os.path.join(directory, "probe.json"), probes)

    def run_exact(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(["exact", *argv])
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def test_identical_probes_exit_0_and_print_the_description(self):
        self.put("s1", "A1", self.same)
        self.put("s1", "B1", copy.deepcopy(self.same))
        code, out, err = self.run_exact("t1", "s1/A1", "s1/B1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), exact.describe(exact.compare(self.same, self.same)))
        self.assertIn("verdict: identical", out)

    def test_a_probe_made_outside_a_series_is_probes_slash_its_name(self):
        """`overgear probe` keeps the answers of `<name>` in series/probes/arms/<name>, which has no SERIES.json: `probes` is read as any series is."""
        self.put("baseline", "llama-vulkan", self.same)
        self.put("probes", "ra1", copy.deepcopy(self.same))
        code, out, err = self.run_exact("t1", "baseline/llama-vulkan", "probes/ra1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("verdict: identical", out)
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "series", "probes", "SERIES.json")))
        self.put("probes", "ra2", [self.same[0], probe("quick-cached", ["A", "C"], [-0.1, -0.2])])
        self.assertEqual(self.run_exact("t1", "probes/ra1", "probes/ra2")[0], 4)

    def test_probes_that_differ_exit_4(self):
        self.put("s1", "A1", self.same)
        self.put("s2", "B1", [self.same[0], probe("quick-cached", ["A", "C"], [-0.1, -0.2])])  # another series is as good
        code, out, err = self.run_exact("t1", "s1/A1", "s2/B1")
        self.assertEqual((code, err), (4, ""))
        self.assertIn("first difference at token 1 after 'A'", out)
        self.assertIn("verdict: differs (1 of 2 prompts differ)", out)

    def test_probes_that_cannot_be_compared_exit_1_with_the_reason_on_stdout(self):
        self.put("s1", "A1", self.same)
        self.put("s1", "B1", self.same[:1])
        code, out, err = self.run_exact("t1", "s1/A1", "s1/B1")
        self.assertEqual(code, 1)
        self.assertIn("verdict: not comparable", out)

    def test_an_arm_without_a_probe_is_an_error_naming_it(self):
        self.put("s1", "A1", self.same)
        self.put("s1", "B1", None)
        code, out, err = self.run_exact("t1", "s1/A1", "s1/B1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"overgear: .*s1/arms/B1.*no probe\.json")

    def test_an_arm_that_does_not_exist_is_an_error(self):
        self.put("s1", "A1", self.same)
        code, out, err = self.run_exact("t1", "s1/A1", "s1/B9")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("s1/B9", err)

    def test_an_arm_is_written_series_slash_arm_and_nothing_else(self):
        self.put("s1", "A1", self.same)
        for bad in ("A1", "s1/", "/A1", "s1/A1/x", "../s1/A1", "s1/..", ""):
            with self.subTest(bad):
                code, out, err = self.run_exact("t1", "s1/A1", bad)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("<sid>/<arm>", err)

    def test_an_unknown_campaign_is_an_error(self):
        code, out, err = self.run_exact("nope", "s1/A1", "s1/B1")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("nope", err)

    def test_the_command_is_registered(self):
        cli.build_parser()
        self.assertIn("exact", cli.COMMANDS)


if __name__ == "__main__":
    unittest.main()
