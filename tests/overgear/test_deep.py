"""Tests of the judge of a patch on deep texts: the rule, on numbers made here (`JudgeTest`), and the runs in the numerics of a plan, with the fake reference tool and small windows (`RunTest`). No GPU and no model."""

from __future__ import annotations

import os
import random
import re
import shutil
import unittest

from overgear import deep, kl, numerics, rules, variants, workloads

from . import test_numerics
from .test_arms import CONTEXT
from .test_series import read_json

LIMITS = rules.DEFAULTS["deep"]
NAMES = [os.path.splitext(file)[0] for file in deep.TEXTS]


def texts(shift: float = 0.0, own: float = 0.0, spread: float = 0.02, base: float = 0.03, names=NAMES, alone: dict | None = None, seed: int = 1) -> dict:
    """The positions of each text: a base at about `base` nats from the reference, and an arm `shift` further away (`alone`: another shift for one text) whose own tokens cost `own` nats more, both with noise that has
    no mean over 64 positions (each number has its opposite in its block)."""
    rng, found = random.Random(seed), {}
    for name in names:
        rows = []
        for _ in range(LIMITS["scored_tokens"] // 2):
            noise, other, at, lp = rng.uniform(-spread, spread), rng.uniform(-spread, spread), base * rng.uniform(0.8, 1.2), -rng.uniform(0.5, 3)
            far = (alone or {}).get(name, shift)
            rows += [(at, at + far + noise, lp, lp - own - other), (at, at + far - noise, lp, lp - own + other)]
        found[name] = rows
    return found


def outliers(arm: int, base: int) -> dict:
    """An arm that is as near as its base, but for `arm` positions above 1 nat in it only and `base` in the base only."""
    found = texts(spread=0.0)
    for number in range(arm + base):
        rows = found[NAMES[number % 5]]
        one = rows[100 * (number // 5) + 7]
        rows[100 * (number // 5) + 7] = (0.99, 1.01, *one[2:]) if number < arm else (1.01, 0.99, *one[2:])
    return found


class JudgeTest(unittest.TestCase):
    def test_the_rule_says_what_it_said_by_hand(self):
        """The words of 2026-12-22 on numbers of the same size: the set of patches of that day, and the pinned build with narrower batches, which lost by one text alone."""
        patches = deep.judge(texts(shift=-0.0009, own=0.0025, spread=0.05), LIMITS)
        self.assertEqual((patches["says"], patches["reasons"]), ("no loss", ["the text's own tokens: %s nat a token, limit 0.015: worse beyond doubt, and within the limit" % deep.figures(patches["own"])]))
        self.assertAlmostEqual(patches["distance"]["mean"], -0.0009, 9)
        self.assertLess(patches["distance"]["low"], patches["distance"]["mean"])
        narrow = deep.judge(texts(alone={"deep_italian": 0.03}, shift=0.002), LIMITS)
        self.assertEqual(narrow["says"], "loss")
        self.assertLess(narrow["distance"]["low"], LIMITS["distance_nats"])  # all the texts together do not say it
        self.assertRegex(narrow["reasons"][0], r"^the distance from the reference on deep_italian alone: \+0\.0300 \[\+0\.0\d+ \+0\.0\d+\] nat a token, limit 0\.005$")

    def test_one_text_alone_can_be_a_loss(self):
        found = deep.judge(texts(alone={"deep_python": 0.02}), LIMITS)
        self.assertEqual(found["says"], "loss")
        self.assertEqual([name for name, each in found["texts"].items() if each["low"] > LIMITS["distance_nats"]], ["deep_python"])
        self.assertEqual(deep.judge(texts(alone={"deep_python": 0.004}), LIMITS)["says"], "no loss")

    def test_each_measure_that_is_worse_beyond_its_limit_is_a_loss(self):
        for given, words in ((dict(shift=0.01), "the distance from the reference: +0.0100"), (dict(own=0.02), "the text's own tokens: +0.0200")):
            found = deep.judge(texts(**given), LIMITS)
            self.assertEqual(found["says"], "loss")
            self.assertTrue(found["reasons"][0].startswith(words), found["reasons"])

    def test_a_position_counts_for_one_nat_of_distance_at_most_and_for_all_of_its_own_token(self):
        given = texts(spread=0.0)
        given["deep_prose"][5] = (0.5, 40.0, -1.0, -3.0)
        found = deep.judge(given, LIMITS)
        self.assertAlmostEqual(found["distance"]["mean"], 0.5 / 2560)
        self.assertAlmostEqual(found["own"]["mean"], 2.0 / 2560)

    def test_an_excess_of_outliers_is_a_loss(self):
        few, many = deep.judge(outliers(8, 3), LIMITS), deep.judge(outliers(12, 2), LIMITS)
        self.assertEqual((few["says"], few["outliers"]["arm"], few["outliers"]["base"]), ("no loss", 8, 3))
        self.assertAlmostEqual(few["outliers"]["chance"], 232 / 2048)
        self.assertEqual((many["says"], many["outliers"]["chance"]), ("loss", 106 / 16384))
        self.assertIn("12 positions are above 1 nat from the reference in the arm only and 2 in the base only", many["reasons"][0])
        self.assertEqual(deep.judge(outliers(2, 12), LIMITS)["says"], "no loss")

    def test_three_texts_settle_nothing(self):
        found = deep.judge(texts(names=NAMES[:3]), LIMITS)
        self.assertEqual((found["says"], found["reasons"]), ("not settled", ["3 whole texts, and fewer than 4 settle nothing"]))
        cut = texts()
        for name in NAMES[:2]:
            del cut[name][-1]
        self.assertEqual(deep.judge(cut, LIMITS)["says"], "not settled")  # a text that lacks a position is no whole one
        self.assertEqual(deep.judge(texts(names=NAMES[:4]), LIMITS)["says"], "no loss")
        self.assertEqual(deep.judge(texts(names=NAMES[:3], shift=0.05), LIMITS)["says"], "loss")

    def test_an_upper_end_above_the_limit_is_not_settled(self):
        wide = texts()
        for number, rows in enumerate(wide.values()):
            for at, (base, arm, one, other) in enumerate(rows):
                rows[at] = (base, arm, one, other + (0.2 if (at // 64 + number) % 2 else -0.2))  # blocks that go both ways
        found = deep.judge(wide, LIMITS)
        self.assertEqual(found["says"], "not settled")
        self.assertRegex(found["reasons"][0], r"^the text's own tokens: .* limit 0\.015$")

    def test_a_small_loss_within_the_limit_is_said_and_passes(self):
        found = deep.judge(texts(shift=0.003), LIMITS)
        self.assertEqual(found["says"], "no loss")
        self.assertRegex(found["reasons"][0], r"^the distance from the reference: \+0\.0030 .* limit 0\.005: worse beyond doubt, and within the limit$")

    def test_a_base_in_f16_is_judged_by_its_own_tokens(self):
        found = deep.judge(texts(base=0.0, shift=0.05, spread=0.0), LIMITS)
        self.assertEqual((found["says"], round(found["distance"]["mean"], 4)), ("no loss", 0.05))
        self.assertIn("its own reference", found["reasons"][0])
        self.assertEqual(deep.judge(texts(base=0.0, shift=0.05, own=0.03), LIMITS)["says"], "loss")
        far = texts(base=0.0, shift=0.05, spread=0.0)
        for at in range(6):
            far["deep_prose"][at] = (0.0, 1.5, *far["deep_prose"][at][2:])
        self.assertEqual(deep.judge(far, LIMITS)["says"], "loss")  # six positions above 1 nat and none in the base

    def test_an_exact_build_is_identical_and_no_loss(self):
        found = deep.judge(texts(spread=0.0), LIMITS)
        self.assertEqual((found["says"], found["identical"], found["reasons"], found["distance"]), ("no loss", True, [], {"mean": 0.0, "low": 0.0, "high": 0.0}))
        self.assertFalse(deep.judge(texts(), LIMITS)["identical"])


class PartsTest(unittest.TestCase):
    ROW = {"name": "t", "file": "t.txt", "ids": [1, 10, 11], "cont": list(range(12, 26)), "special": [1]}
    SMALL = {"prompt_tokens": 3, "scored_tokens": 4}

    def test_the_second_window_begins_where_the_first_ends_and_has_the_special_tokens(self):
        self.assertEqual(deep.window(self.ROW, 1, self.SMALL), [1, 10, 11, 12, 13, 14, 15, 16])
        self.assertEqual(deep.window(self.ROW, 2, self.SMALL), [1, 17, 18, 19, 20, 21, 22, 23])
        self.assertIsNone(deep.window({**self.ROW, "cont": self.ROW["cont"][:8]}, 2, self.SMALL))

    def test_the_row_of_the_prompts_last_token_is_not_judged_and_two_windows_are_one_text(self):
        def rows(shift: float) -> dict:
            return {name: [kl.Row(pos, 5, -1.0 - shift, 5, -0.5, {5: -0.5 - shift, 6: -1.0}) for pos in (2, 3, 4)] for name in ("t", "t.2")}
        found = deep.positions(rows(0), rows(0), rows(0.1), 3, 20)
        self.assertEqual({name: len(points) for name, points in found.items()}, {"t": 4})
        self.assertEqual([found["t"][0][index] for index in (0, 2, 3)], [0.0, -1.0, -1.1])
        other = rows(0)
        other["t"][1] = kl.Row(3, 6, -1.0, 5, -0.5, {5: -0.5, 6: -1.0})
        with self.assertRaisesRegex(kl.KLError, "did not score the same positions of t; "):
            deep.positions(rows(0), rows(0), other, 3, 20)

    def test_a_loss_is_said_before_what_is_open(self):
        def said(reading: str, step: str) -> list:
            return deep.reasons({"reading": {"a": {"says": reading, "reasons": ["r"]}}, "step": {"a": {"says": step, "reasons": ["s"]}}}, "a")
        self.assertEqual(said("no loss", "no loss"), [])
        self.assertEqual(said("not settled", "loss"), ["on deep texts the step is a loss: s", "not settled: on deep texts the reading, over both windows: r"])
        self.assertEqual(said("loss", "loss"), ["on deep texts the reading is a loss: r", "on deep texts the step is a loss: s"])


class RunTest(test_numerics.VariantBase):
    """Plans of a base with a q8_0 cache against variants of it. The fake tool gives such a cache a noise of its own in the deep runs, and an arm the noise that its variables say."""

    DEEP = {"prompt_tokens": 600, "scored_tokens": 64, "block_tokens": 8, "bootstrap": 400}
    REFERENCE, BASE = ("f16", None), ("q8_0", None)

    def setUp(self):
        super().setUp()
        for name in ("v1", "v2"):
            self.variant(name)

    @staticmethod
    def arm_options(**more) -> dict:
        return {"max_context": CONTEXT, **more}  # no experts in the RAM

    def arm(self, name: str, variant: str | None = None, kv: str | None = "q8_0", options: dict | None = None, extra: list | None = None, **env) -> str:
        return self.spec_file(name, env={"FAKE_SHIFT": "0.02", **env}, options=self.arm_options(**(options or {})), variant=variant, extra_argv=extra or [],
                              **({"config_patch": test_numerics.kv_patch(kv)} if kv else {}))

    def judged(self, name: str = "numerics-a", variant: str = "v1", base: str | None = None, limits: dict | None = None, **env) -> dict:
        """The report of the plan `name`: the variant against the base."""
        self.plan(name=name, base=base or self.arm("base"), arm_files=[self.arm("new", variant, **env)], rules_={"kl": {"bootstrap": 40}, "deep": {**self.DEEP, **(limits or {})}})
        return self.run_job(name=name)

    def deep_calls(self, after: int = 0) -> list:
        return [call for call in self.fake_calls()[after:] if "--ctx" in call["args"]]

    def test_an_honest_change_of_rounding_passes(self):
        found = self.judged(FAKE_ROUND="other")
        self.assertTrue(found["arms"]["new"]["pass"], found["arms"]["new"]["reasons"])
        self.assertEqual((found["deep"]["texts"], found["deep"]["windows"]), (list(deep.TEXTS), 1))
        for path in ("reading", "step"):
            verdict = found["deep"][path]["new"]
            self.assertEqual((verdict["says"], verdict["identical"]), ("no loss", False))
            self.assertNotEqual(verdict["distance"]["mean"], 0)
        self.assertRegex(numerics.figures_sentence(found, "new"), r"; on deep texts the reading [+-]0\.\d{4} \[.*\] nat a token from the reference and .* of the text's own tokens, the step [+-]")
        report = test_numerics.slurp(self.directory("NUMERICS.md", name="numerics-a"))
        self.assertIn("## The deep texts", report)
        self.assertIn("| new | reading | deep_italian |", report)

    def test_a_build_that_is_wrong_in_the_depth_fails(self):
        """The short prompts are shorter than the batch that is wrong, so today's gate sees nothing."""
        found = self.judged(FAKE_WIDE="512:1.5")
        gate = found["arms"]["new"]
        self.assertEqual((gate["ratio"], gate["pass"], found["deep"]["reading"]["new"]["says"]), (1.0, False, "loss"))
        self.assertRegex(gate["reasons"][0], r"^on deep texts the reading is a loss: the distance from the reference: \+0\.\d+ \[\+0\.\d+ \+0\.\d+\] nat a token, limit 0\.005")
        self.assertTrue(numerics.verdict_text(gate).startswith("FAIL: on deep texts the reading"))
        self.assertEqual(found["deep"]["windows"], 1)  # a loss is settled

    def test_the_reference_is_the_base_with_an_f16_cache(self):
        self.judged()
        calls = self.deep_calls()
        self.assertEqual([(self.option(call, "--ctk"), self.option(call, "--ctv"), self.option(call, "--mode")) for call in calls],
                         [(kv, kv, mode) for mode in ("score", "score1") for kv in ("f16", "q8_0", "q8_0")])
        self.assertEqual({(self.option(call, "--dev"), self.option(call, "--ctx")) for call in calls}, {("gpu", "1024")})
        self.assertEqual([call["library_path"] for call in calls], [None, None, self.library_dir(variants.load("v1"))] * 2)
        with open(self.option(calls[0], "--in"), encoding="utf-8") as stream:
            sizes = [[len(field.split(",")) for field in line.split("\t")[2:4]] for line in stream]
        self.assertEqual(sizes, [[600, 65]] * 5)

        def words(call: dict) -> list:
            args = list(call["args"])
            for name in ("--out", "--ctk", "--ctv"):
                del args[args.index(name):args.index(name) + 2]
            return sorted(args)
        self.assertEqual(words(calls[0]), words(calls[1]))

    def test_a_base_of_its_own_build_has_a_reference_of_the_pinned_one(self):
        self.judged(base=self.arm("base", "v2"))
        self.assertEqual([call["library_path"] for call in self.deep_calls()[:3]], [None, self.library_dir(variants.load("v2")), self.library_dir(variants.load("v1"))])

    def test_a_base_in_f16_is_its_own_reference(self):
        found = self.judged(base=self.arm("base", kv=None), FAKE_ROUND="other")
        self.assertEqual([call["library_path"] for call in self.deep_calls()], [None, self.library_dir(variants.load("v1"))] * 2)
        self.assertIn("its own reference", found["deep"]["reading"]["new"]["reasons"][-1])

    def test_the_step_has_the_arms_window_and_the_reading_none(self):
        doc = {"base": {"name": "base", "variant": None, "args": ["--ctk", "q8_0", "--ctv", "q8_0", "--window", "3"], "env": {}, "argv": []}, "files": [{"sha256": "m"}], "model": "m.gguf",
               "arms": [{"name": "new", "variant": "v1", "args": ["--ctk", "q8_0", "--ctv", "q8_0", "--window", "5"], "env": {}, "argv": []}], "deep": {"texts": [], "arms": ["new"], "note": ""}}
        runs = deep.Runs(doc, rules.DEFAULTS, lambda entry: self.tool, lambda entry: "x", None, print)
        found = [(run["args"][run["args"].index("--mode") + 1], run["args"][run["args"].index("--window") + 1] if "--window" in run["args"] else None) for run in runs.missing()]
        self.assertEqual(found, [("score", None)] * 3 + [("score1", "3"), ("score1", "3"), ("score1", "5")])
        self.assertTrue(all(run["args"][run["args"].index("--ctx") + 1] == "13312" for run in runs.missing()))

    def test_the_runs_of_the_base_are_made_once_for_two_patches(self):
        self.judged("numerics-a")
        self.assertEqual(len(self.deep_calls()), 6)
        before = len(self.fake_calls())
        self.judged("numerics-b", "v2", FAKE_ROUND="other")
        libraries = [call["library_path"] for call in self.deep_calls(before)]
        self.assertEqual(libraries, [self.library_dir(variants.load("v2"))] * 2)
        kept = sorted(os.listdir(deep.directory()))
        self.assertTrue(all(re.fullmatch("[0-9a-f]{16}", name) for name in kept), kept)
        self.assertEqual(len(kept), 9)  # eight runs and the ids, which are made once too
        self.assertEqual(sum("the ids of the deep texts" in note for note in self.notes), 1)
        self.assertEqual({read_json(os.path.join(deep.directory(), name, "KEY.json"))["model"][0] for name in kept}, {self.c.state["invariants"]["files"][0]["sha256"]})

    def test_a_build_that_changed_is_no_run_of_the_one_before(self):
        self.judged("numerics-a")
        self.build_variant_again(variants.load("v1"))
        before = len(self.fake_calls())
        self.judged("numerics-b")
        self.assertEqual(len(self.deep_calls(before)), 2)

    def test_an_open_verdict_asks_the_second_window_once(self):
        found = self.judged(limits={"own_nats": 0}, FAKE_ROUND="other")
        calls = self.deep_calls()
        self.assertEqual(len(calls), 12)  # both paths are open: three runs more of each
        with open(self.option(calls[-1], "--in"), encoding="utf-8") as stream:
            names = [line.split("\t")[0] for line in stream]
        self.assertEqual(names, [name + more for name in NAMES for more in ("", ".2")])
        gate = found["arms"]["new"]
        self.assertEqual((found["deep"]["windows"], gate["pass"]), (2, False))
        self.assertEqual(list(found["deep"]["reading"]["new"]["texts"]), NAMES)
        self.assertRegex(numerics.verdict_text(gate), r"^not settled: on deep texts the ")
        self.run_job(name="numerics-a")
        self.assertEqual(len(self.deep_calls()), 12)  # once: nothing is asked again

    def test_a_change_of_settings_has_no_deep_part(self):
        self.plan(name="numerics-a", base=self.arm("base", "v1"), arm_files=[self.arm("flash", "v1", kv="q4_0"), self.arm("pinned")], rules_={"kl": {"bootstrap": 40}})
        self.assertNotIn("deep", read_json(self.directory("PLAN.json", name="numerics-a")))
        found = self.run_job(name="numerics-a")
        self.assertEqual((self.deep_calls(), "deep" in found, "not_in_depth" in found), ([], False, False))

    def test_a_base_with_experts_in_the_ram_has_none_and_says_so(self):
        self.plan(name="numerics-a", base=self.arm("base", options={"cpu_moe_layers": 3}), arm_files=[self.arm("new", "v1", options={"cpu_moe_layers": 3})], rules_={"kl": {"bootstrap": 40}})
        self.assertNotIn("deep", read_json(self.directory("PLAN.json", name="numerics-a")))
        found = self.run_job(name="numerics-a")
        self.assertTrue(found["arms"]["new"]["pass"])
        self.assertEqual((self.deep_calls(), found["not_in_depth"]), ([], {"new": "not judged in the depth: experts are in the RAM"}))
        self.assertIn("not judged in the depth: experts are in the RAM", test_numerics.slurp(self.directory("NUMERICS.md", name="numerics-a")))
        self.assertIn("not judged in the depth: experts are in the RAM", numerics.figures_sentence(found, "new"))

    def test_an_arm_with_its_own_tool_is_scored_by_it(self):
        self.variant("v3", header=self.OTHER_HEADER)
        self.plan(name="numerics-a", base=self.arm("base"), arm_files=[self.arm("new", "v3")], rules_={"kl": {"bootstrap": 40}, "deep": self.DEEP})
        ran = self.tools_run(name="numerics-a")
        self.assertEqual(ran[-6:], [self.tool, self.tool, self.own_tool("v3")] * 2)

    def test_a_run_that_was_cut_is_made_again_alone(self):
        self.judged("numerics-a")
        cut = self.option(self.deep_calls()[4], "--out").removesuffix(".part")
        os.rename(cut, cut + ".part")  # what a power-off leaves
        before = len(self.fake_calls())
        self.assertTrue(self.run_job(name="numerics-a")["arms"]["new"]["pass"])
        self.assertEqual([self.option(call, "--out") for call in self.fake_calls()[before:]], [cut + ".part"])

    def test_the_deep_runs_are_made_in_the_hold_of_the_arms(self):
        held = []
        real = numerics.launcher.check_held
        self.patch(numerics.launcher, "check_held", lambda rid: (held.append(rid), real(rid)))
        self.judged()
        self.assertEqual(len(held), 3 + 4 + 6)  # three steps of the reference, the floor with the two arms, the deep runs
        self.assertEqual(len(set(held[3:])), 1)

    def test_a_text_that_is_too_short_for_a_window_is_refused_with_the_way_out(self):
        prompts = os.path.join(self.work, "prompts")
        shutil.copytree(workloads.PROMPT_DIR, prompts)
        self.patch(workloads, "PROMPT_DIR", prompts)
        self.plan(name="numerics-a", base=self.arm("base"), arm_files=[self.arm("new", "v1")], rules_={"kl": {"bootstrap": 40}, "deep": {"prompt_tokens": 40000}})
        with self.assertRaisesRegex(numerics.NumericsError, r"^deep_prose\.txt is \d+ tokens of this model, fewer than a deep window takes; .* smaller --rule deep\.prompt_tokens"):
            self.run_job(name="numerics-a")
