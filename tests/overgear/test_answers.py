"""Tests of `overgear.answers`: a speed counts only when the answers are still the model's.

On 2026-12-19 an engine variant of Mistral 5 Nano (`nc-fu1`) read +24 % on prose. A joined launch dropped the output of the model's 8 attention blocks: every unit test of the new kernel passed, the arm
reported no failure, and a series would have said `faster`. What gave it away was the lengths of the answers (all at temperature 0, the same prompts): `fixtures/answers-lengths.json` has the
`completion_tokens` of every request of the two arms of the broken variant, of the seven arms that compute the model (the pinned engine twice, the AVX-512 build twice, and three more variants of the
exploration) and of three more explorations, cut from the records of that campaign. The rule is checked against all of them: it must fire on the broken arm against each of the good ones, in both
directions, and never on two good arms against each other.

`RepetitionTest` is the other rule of the module: an engine that loads a model wrongly may write to the cap with nothing in it, the same words again and again, and an arm alone must say so.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import unittest

from overgear import answers, rules, series

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "answers-lengths.json")
with open(FIXTURE, encoding="utf-8") as _stream:
    REAL = json.load(_stream)

LIMITS = rules.DEFAULTS["answers"]
GOOD = ("ncpin1", "ncpin2", "ncavp1", "ncavp2", "p5", "v32", "v65")
OTHERS = ("el4", "el", "el2")  # explorations that ran the same prompts, `ccn` and `w4` too
ARGV = ["/bin/server", "--port", "18110", "--config", "/arms/A1/config.json", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--model", "/models/a.gguf"]  # what `arm.json` keeps of a launch


def real_arm(name: str, **fields) -> dict:
    """The record of a real arm of the fixture, as far as `answers` reads one: its requests (workload, prompt, tokens) and whether it was sampled."""
    found = REAL["arms"][name]
    requests = []
    for workload, prompts in REAL["prompts"].items():
        for number, tokens in enumerate(found.get(workload, [])):
            requests.append({"workload": workload, "prompt_sha": prompts[number] if workload != "w4" else prompts[0], "timed": True, "completion_tokens": tokens})
    arm = {"name": name, "sampled": found["sampled"], "failed": None, "requests": requests, "options": {}, "config_patch": None, "env_set": {}, "engine_env": {}, "argv": ARGV, "engine_argv": ARGV}
    arm.update(fields)
    return arm


def made_up(name: str, lengths: dict, sampled: bool = False, **fields) -> dict:
    """An arm of `lengths` ({workload: [tokens of each request, in order]}) whose prompts are named by workload and place (`u2-3`): two arms of one plan answer the same prompts."""
    requests = [{"workload": workload, "prompt_sha": "%s-%d" % (workload, number), "timed": True, "completion_tokens": tokens} for workload, values in lengths.items()
                for number, tokens in enumerate(values)]
    arm = {"name": name, "sampled": sampled, "failed": None, "requests": requests, "options": {}, "config_patch": None, "env_set": {}, "engine_env": {}, "argv": ARGV, "engine_argv": ARGV}
    arm.update(fields)
    return arm


FULL = {"u2": [256] * 10, "u5": [512] * 10}


class SignTest(unittest.TestCase):
    def test_the_exact_two_sided_p_of_a_sign_test(self):
        for more, fewer, expected in ((0, 0, 1.0), (1, 0, 1.0), (1, 1, 1.0), (2, 0, 0.5), (3, 0, 0.25), (4, 0, 0.125), (5, 0, 0.0625), (6, 0, 0.03125), (6, 1, 0.125), (7, 1, 0.0703125),
                                      (8, 1, 0.0390625), (10, 0, 2 / 1024)):
            with self.subTest(more=more, fewer=fewer):
                self.assertAlmostEqual(answers.sign_p(more, fewer), expected)
                self.assertAlmostEqual(answers.sign_p(fewer, more), expected)  # the test has no direction


class WhatCountsTest(unittest.TestCase):
    def test_only_a_workload_whose_answers_run_to_a_cap_is_read(self):
        """The answers of u2, u5, w1, w2, w4 and w5 run to the cap of the workload; those of `cc` and `ccn` end where the agent's turn ends, and the probe's are `exact`'s."""
        self.assertEqual([answers.cap_of(name) for name in ("u2", "u5", "w1", "w2", "w4", "w5")], [256, 512, 128, 256, 128, 512])
        self.assertEqual([answers.cap_of(name) for name in ("cc", "ccn", "x3", "no-such")], [None, None, None, None])

    def test_an_answer_ended_early_when_it_is_shorter_than_the_share_of_its_cap(self):
        self.assertFalse(answers.ended_early(256, 256, 0.9))
        self.assertFalse(answers.ended_early(231, 256, 0.9))  # 230.4 is the line: the 255 and 249 of the arms that compute the model are no early end
        self.assertTrue(answers.ended_early(230, 256, 0.9))
        self.assertTrue(answers.ended_early(16, 512, 0.9))

    def test_a_prompt_that_an_arm_answered_more_than_once_is_one_unit_with_the_share_of_its_answers_that_ended_early(self):
        arm = made_up("A1", {"w2": [256, 256, 100, 256, 256, 256]})
        arm["requests"] = [{**request, "prompt_sha": "same"} for request in arm["requests"]]
        self.assertEqual(answers.early_by_prompt(arm, "w2", 0.9), {"same": 1 / 6})
        arm["requests"][0]["completion_tokens"] = None  # no count: not an answer of the unit
        arm["requests"][1]["completion_tokens"] = True
        self.assertEqual(answers.early_by_prompt(arm, "w2", 0.9), {"same": 1 / 4})

    def test_a_request_is_read_whether_or_not_it_was_timed(self):
        """A warm-up is an answer of the model like any other (the broken arm's 257 tokens for a cap of 512 was one), and no speed is judged here."""
        arm = made_up("A1", {"u2": [100, 256]})
        arm["requests"][0]["timed"] = False
        self.assertEqual(answers.early_by_prompt(arm, "u2", 0.9), {"u2-0": 1.0, "u2-1": 0.0})


class TheRealArmsTest(unittest.TestCase):
    """The rule against the records of 2026-12-19: 22 answers (u2 and u5, 11 prompts each, the warm-up's too), and the third and fourth workloads of the arms that ran them."""

    def pair(self, old: str, new: str, **limits) -> dict:
        found = answers.compare(real_arm(old), real_arm(new), ["u2", "u5", "ccn", "w4"], {**LIMITS, **limits})
        return found

    def test_the_broken_variant_is_caught_against_each_arm_that_computes_the_model_in_both_directions(self):
        for good in GOOD:
            with self.subTest(good=good):
                found = self.pair(good, "fu1")
                self.assertEqual(found["units"], 22)
                self.assertTrue(found["fires"], found)
                self.assertGreaterEqual(found["new_only"], 6)
                self.assertEqual(found["old_only"], 0)
                self.assertLessEqual(found["p"], 0.05)
                backwards = self.pair("fu1", good)
                self.assertTrue(backwards["fires"])
                self.assertEqual((backwards["old_only"], backwards["new_only"]), (found["new_only"], 0))

    def test_the_numbers_of_the_broken_variant_against_the_pinned_engine(self):
        found = self.pair("ncpin1", "fu1")
        self.assertEqual((found["units"], found["new_only"], found["old_only"]), (22, 7, 0))
        self.assertAlmostEqual(found["p"], 2 / 128)
        self.assertEqual(found["workloads"], {"u2": [11, 3, 0], "u5": [11, 4, 0]})  # [units, answers that ended early in the new arm only, in the old arm only]
        self.assertTrue(found["says"].startswith("7 of 22 answers ended before the token limit more often in fu1 than in ncpin1 (0 more often in ncpin1; sign test p 0.016): "), found["says"])

    def test_no_two_arms_that_compute_the_model_are_ever_told_apart(self):
        worst = (0, 0)
        for old, new in itertools.permutations(GOOD + OTHERS, 2):
            with self.subTest(old=old, new=new):
                found = self.pair(old, new)
                self.assertFalse(found["fires"], (old, new, found))
                self.assertIsNone(found["says"])
                worst = max(worst, (max(found["new_only"], found["old_only"]), min(found["new_only"], found["old_only"])))
        self.assertEqual(worst, (1, 0))  # the widest gap between two good arms is one answer that ended early in one and not in the other: the broken variant has seven

    def test_the_answers_of_the_agent_and_of_the_long_prompt_are_in_no_count_but_the_long_prompts_own(self):
        """`ccn` ends where a turn ends (the broken arm's 54 tokens against another's 190 is no sign) and is read by no one; `w4` runs to 128 and is read."""
        found = self.pair("ncpin1", "fu1")
        self.assertEqual(sorted(found["workloads"]), ["u2", "u5"])  # `ccn` is read by no one, and `w4` has no unit in common: the broken arm did not run it
        self.assertEqual(found["workloads"]["u2"][0] + found["workloads"]["u5"][0], found["units"])
        long_only = answers.compare(real_arm("el4"), real_arm("el"), ["w4"], LIMITS)
        self.assertEqual((long_only["units"], long_only["new_only"], long_only["old_only"]), (1, 0, 0))  # three answers of one prompt: one unit, never a count of three

    def test_a_sampled_arm_is_not_compared_with_a_greedy_one(self):
        """`fu1s` is the broken variant sampled. Beside the greedy arms it has 6 units against 1 (p 0.125: sampling also gives the long answer to a prompt that ends early at temperature 0), and no
        good sampled arm exists to put beside it. Sampled and greedy answers are not of one question, so the pair is left out and said to be."""
        for good in GOOD:
            found = answers.check({good: real_arm(good)}, {"fu1s": real_arm("fu1s")}, ["u2", "u5"], LIMITS)
            self.assertIsNone(found["says"])
            self.assertEqual(found["pairs"], [])
            self.assertEqual(found["not_compared"], ["%s ran greedy and fu1s sampled: their answers are not of one question" % good])
        self.assertEqual((self.pair("ncpin1", "fu1s")["new_only"], self.pair("ncpin1", "fu1s")["old_only"]), (6, 1))

    def test_two_sampled_arms_are_compared(self):
        old, new = real_arm("fu1s"), real_arm("fu1s")
        new["name"] = "again"
        found = answers.check({"fu1s": old}, {"again": new}, ["u2", "u5"], LIMITS)
        self.assertEqual(len(found["pairs"]), 1)
        self.assertFalse(found["pairs"][0]["fires"])

    def test_a_two_by_two_series_where_one_new_arm_is_broken_says_which(self):
        old = {name: real_arm(name) for name in ("ncpin1", "ncpin2")}
        new = {"ncavp1": real_arm("ncavp1"), "fu1": real_arm("fu1")}
        found = answers.check(old, new, ["u2", "u5"], LIMITS)
        self.assertEqual([(pair["old"], pair["new"], pair["fires"]) for pair in found["pairs"]],
                         [("ncpin1", "ncavp1", False), ("ncpin1", "fu1", True), ("ncpin2", "ncavp1", False), ("ncpin2", "fu1", True)])
        self.assertIn("more often in fu1 than in ncpin1 ", found["says"])  # the pair with the least p, the first of two that are alike
        self.assertTrue(found["says"].endswith(": the engine may no longer compute the model; run its numerics before any speed counts (1 more pair of arms says the same)"), found["says"])

    def test_a_two_by_two_series_of_the_real_good_arms_has_no_word(self):
        found = answers.check({name: real_arm(name) for name in ("ncpin1", "ncpin2")}, {name: real_arm(name) for name in ("ncavp1", "ncavp2")}, ["u2", "u5", "ccn", "w4"], LIMITS)
        self.assertIsNone(found["says"])
        self.assertEqual(len(found["pairs"]), 4)
        self.assertEqual(found["not_compared"], [])

    def test_when_the_old_arm_is_the_broken_one_the_sentence_does_not_blame_the_new(self):
        found = answers.check({"fu1": real_arm("fu1")}, {"ncpin1": real_arm("ncpin1")}, ["u2", "u5"], LIMITS)
        self.assertIn("more often in fu1 than in ncpin1", found["says"])
        self.assertTrue(found["says"].endswith(": one of the two engines may no longer compute the model; run its numerics before any speed counts"), found["says"])


class TheRuleTest(unittest.TestCase):
    """The rule on arms that the test makes up: where it fires, where it must not."""

    def fires(self, old_lengths: dict, new_lengths: dict, **limits) -> bool:
        return answers.compare(made_up("A1", old_lengths), made_up("B1", new_lengths), list(old_lengths), {**LIMITS, **limits})["fires"]

    def ending(self, places: tuple, tokens: int = 100) -> dict:
        return {"u2": [tokens if number in places else 256 for number in range(10)], "u5": [512] * 10}

    def test_six_answers_that_ended_early_in_one_arm_and_in_no_other_fire_and_five_do_not(self):
        self.assertTrue(self.fires(FULL, {"u2": [100] * 6 + [256] * 4, "u5": [512] * 10}))
        self.assertFalse(self.fires(FULL, {"u2": [100] * 5 + [256] * 5, "u5": [512] * 10}))  # p 0.0625
        self.assertTrue(self.fires(FULL, {"u2": [100] * 5 + [256] * 5, "u5": [512] * 10}, max_p=0.07))  # the limit is a rule of the series

    def test_an_early_end_that_both_arms_have_is_no_difference(self):
        self.assertFalse(self.fires(self.ending(tuple(range(8))), self.ending(tuple(range(8)))))
        self.assertFalse(self.fires(self.ending(tuple(range(8))), self.ending(tuple(range(8)), tokens=200)))  # shorter or longer than the other: both ended early

    def test_the_two_directions_cancel_where_they_are_as_many(self):
        self.assertFalse(self.fires(self.ending((0, 1, 2, 3, 4, 5)), self.ending((4, 5, 6, 7, 8, 9))))

    def test_six_against_one_does_not_fire(self):
        self.assertFalse(self.fires(self.ending((9,)), self.ending((0, 1, 2, 3, 4, 5))))
        self.assertTrue(self.fires(self.ending((9,)), self.ending((0, 1, 2, 3, 4, 5, 6, 7, 8))))  # 9 against 1: p 0.021

    def test_the_share_of_the_cap_is_a_rule_of_the_series(self):
        slightly = {"u2": [240] * 10, "u5": [512] * 10}  # 94 % of the cap: not early at 0.9, early at 0.95
        self.assertFalse(self.fires(FULL, slightly))
        self.assertTrue(self.fires(FULL, slightly, early_share=0.95))

    def test_a_prompt_answered_again_and_again_is_one_unit_and_cannot_fire_alone(self):
        """`w2` asks one prompt six times: the answers of a prompt that sits at its cap are one fact, not six."""
        new = made_up("B1", {"w2": [240] * 6})
        old = made_up("A1", {"w2": [256] * 6})
        for arm in (old, new):
            arm["requests"] = [{**request, "prompt_sha": "italiano"} for request in arm["requests"]]
        found = answers.compare(old, new, ["w2"], {**LIMITS, "early_share": 0.95})
        self.assertEqual((found["units"], found["new_only"], found["old_only"], found["fires"]), (1, 1, 0, False))

    def test_the_arms_are_paired_by_prompt_and_not_by_place(self):
        new = made_up("B1", {"u2": [256] * 10, "u5": [512] * 10})
        old = made_up("A1", {"u2": [100] * 10, "u5": [100] * 10})
        old["requests"].reverse()
        found = answers.compare(old, new, ["u2", "u5"], LIMITS)
        self.assertEqual((found["units"], found["old_only"], found["new_only"], found["fires"]), (20, 20, 0, True))

    def test_another_prompt_set_is_not_compared(self):
        new = made_up("B1", {"u2": [100] * 10, "u5": [100] * 10})
        for request in new["requests"]:
            request["prompt_sha"] = "other-" + request["prompt_sha"]
        found = answers.check({"A1": made_up("A1", FULL)}, {"B1": new}, ["u2", "u5"], LIMITS)
        self.assertIsNone(found["says"])
        self.assertEqual(found["pairs"], [])
        self.assertEqual(found["not_compared"], ["A1 and B1 answered no prompt of u2, u5 in common"])

    def test_an_arm_with_no_count_of_tokens_has_no_answers_to_compare_and_nothing_is_said(self):
        """A server that sent no usage, or a record that is older than the count: the arm has requests and no `completion_tokens`."""
        bare = made_up("B1", {"u2": [None] * 10, "u5": [None] * 10})
        found = answers.check({"A1": made_up("A1", FULL)}, {"B1": bare}, ["u2", "u5"], LIMITS)
        self.assertEqual(found, {"says": None, "pairs": [], "not_compared": []})
        self.assertEqual(answers.check({"A1": bare}, {"B1": bare}, ["u2", "u5"], LIMITS), found)

    def test_the_prompts_that_both_arms_answered_are_compared_and_the_others_left(self):
        new = made_up("B1", {"u2": [100] * 10, "u5": [512] * 10})
        found = answers.compare(made_up("A1", {"u2": [256] * 6, "u5": [512] * 10}), new, ["u2", "u5"], LIMITS)
        self.assertEqual((found["units"], found["new_only"]), (16, 6))

    def test_a_workload_that_runs_to_no_cap_is_left_out_and_an_entry_of_none_has_nothing_to_say(self):
        arm = made_up("A1", {"cc": [10] * 5})
        found = answers.check({"A1": arm}, {"B1": made_up("B1", {"cc": [900] * 5})}, ["cc"], LIMITS)
        self.assertEqual(found, {"says": None, "pairs": [], "not_compared": []})

    def test_a_request_with_no_count_is_not_an_answer(self):
        new = made_up("B1", {"u2": [None] * 10, "u5": [512] * 10})
        found = answers.compare(made_up("A1", FULL), new, ["u2", "u5"], LIMITS)
        self.assertEqual((found["units"], found["new_only"]), (10, 0))

    def test_an_arm_that_failed_is_not_compared(self):
        found = answers.check({"A1": made_up("A1", FULL)}, {"B1": made_up("B1", {"u2": [10] * 10, "u5": [10] * 10}, failed="the engine died")}, ["u2", "u5"], LIMITS)
        self.assertEqual((found["says"], found["pairs"], found["not_compared"]), (None, [], []))

    def test_the_record_is_json(self):
        found = answers.check({"A1": real_arm("ncpin1")}, {"B1": real_arm("fu1")}, ["u2", "u5", "ccn"], LIMITS)
        self.assertEqual(json.loads(json.dumps(found)), found)
        self.assertEqual(sorted(found), ["not_compared", "pairs", "says"])
        self.assertEqual(sorted(found["pairs"][0]), ["acceptance", "fires", "new", "new_only", "old", "old_only", "p", "says", "units", "workloads"])


def drafting(name: str, accepted: int, generated: int, count: int = 10, **fields) -> dict:
    """An arm of `count` requests of u2 that each had `generated` drafts and `accepted` of them taken (the engine's own counts of the request)."""
    arm = made_up(name, {"u2": [256] * count}, **fields)
    for request in arm["requests"]:
        request["engine"] = {"requests": 1, "draft_accepted": accepted, "draft_generated": generated}
    return arm


class DraftsTest(unittest.TestCase):
    """The engine's own sign: the share of drafts accepted moves far while nothing the arm was asked for touches the drafts. It is read only where an arm has the counts, which
    those of strata-nemochonk from before `arms.request_drafts` have not, and a series of the real campaigns never moved it by more than 0.021 for a change that was only the build."""

    def test_a_share_that_moved_by_more_than_the_limit_with_the_same_inputs_fires(self):
        found = answers.compare(drafting("A1", 76, 100), drafting("B1", 50, 100), ["u2"], LIMITS)
        self.assertTrue(found["fires"])
        self.assertEqual(found["acceptance"], {"old": 0.76, "new": 0.5, "drafts": 1000})
        self.assertEqual(found["says"], "the share of drafts accepted moved from 0.76 in A1 to 0.50 in B1 with the same options and environment: the engine may no longer compute the model; "
                                        "run its numerics before any speed counts")

    def test_a_move_of_the_limit_or_less_does_not(self):
        self.assertFalse(answers.compare(drafting("A1", 76, 100), drafting("B1", 57, 100), ["u2"], LIMITS)["fires"])  # 0.19
        self.assertFalse(answers.compare(drafting("A1", 76, 100), drafting("B1", 75, 100), ["u2"], LIMITS)["fires"])
        self.assertFalse(answers.compare(drafting("A1", 75, 100), drafting("B1", 50, 100), ["u2"], {**LIMITS, "accept_shift": 0.25})["fires"])  # 0.25 exactly: strict
        self.assertTrue(answers.compare(drafting("A1", 75, 100), drafting("B1", 49, 100), ["u2"], {**LIMITS, "accept_shift": 0.25})["fires"])
        self.assertTrue(answers.compare(drafting("A1", 76, 100), drafting("B1", 56, 100), ["u2"], {**LIMITS, "accept_shift": 0.1})["fires"])

    def test_the_broken_variant_of_strata_nemochonk_moved_its_drafts_by_less_than_the_limit(self):
        """The variant whose attention was lost, over `u2` and `u5`: 0.697 of its drafts accepted, against 0.62 to 0.64 of eight good arms (the shares of the engine's own step timers). The lengths of
        its answers are what tells it (`compare`'s other sign), and the drafts alone would have let it pass."""
        good, broken = drafting("p5", 627, 1000), drafting("fu1", 697, 1000)
        self.assertEqual(answers.acceptance(good, broken, ["u2"], LIMITS), {"old": 0.627, "new": 0.697, "drafts": 10000})
        self.assertFalse(answers.compare(good, broken, ["u2"], LIMITS)["fires"])

    def test_it_moves_up_as_well_as_down(self):
        self.assertTrue(answers.compare(drafting("A1", 50, 100), drafting("B1", 80, 100), ["u2"], LIMITS)["fires"])

    def test_a_change_that_is_asked_for_is_no_sign(self):
        """spec 3 against spec 1 (the real c1-spec3: 0.763 to 0.503), `--spec-draft-p-min 0.5` (the real pmin05: 0.769 to 0.898), another drafter, a switch of the environment: whatever the arms were asked
        for differs, and the drafts may differ with it."""
        for field, value in (("options", {"spec": 1}), ("config_patch", {"a": 1}), ("env_set", {"X": "1"}), ("engine_env", {"X": "1"}), ("argv", ARGV + ["--spec-draft-p-min", "0.5"]),
                             ("engine_argv", [word if word != "1" else "3" for word in ARGV])):
            with self.subTest(field=field):
                found = answers.compare(drafting("A1", 76, 100), drafting("B1", 50, 100, **{field: value}), ["u2"], LIMITS)
                self.assertFalse(found["fires"])
                self.assertIsNone(found["acceptance"])
        routed = drafting("B1", 50, 100)
        for request in routed["requests"]:
            request["draft"] = "mtp"  # the requests name another drafter
        self.assertIsNone(answers.compare(drafting("A1", 76, 100), routed, ["u2"], LIMITS)["acceptance"])

    def test_the_port_the_config_file_the_alias_and_the_paths_are_no_choice_of_the_arm(self):
        """Two arms of one configuration differ in them (the real `argv` of two arms has `--port 18110` and `--port 18111`), and so do an engine's two builds in the path of their binary."""
        other = ["/other/server", "--port", "18111", "--alias", "b", "--config", "/arms/B1/config.json", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--model", "/models/b.gguf"]
        found = answers.compare(drafting("A1", 76, 100), drafting("B1", 50, 100, argv=other, engine_argv=other), ["u2"], LIMITS)
        self.assertTrue(found["fires"])
        self.assertEqual(answers.flags_of(ARGV), [("--spec-type", "draft-mtp"), ("--spec-draft-n-max", "1"), ("--model", None)])
        self.assertEqual(answers.flags_of(None), [])

    def test_too_few_drafts_are_no_share(self):
        found = answers.compare(drafting("A1", 7, 10, count=5), drafting("B1", 2, 10, count=5), ["u2"], LIMITS)  # 50 drafts of 200 needed
        self.assertFalse(found["fires"])
        self.assertIsNone(found["acceptance"])

    def test_an_arm_without_the_counts_has_no_share(self):
        self.assertIsNone(answers.compare(made_up("A1", FULL), made_up("B1", FULL), ["u2"], LIMITS)["acceptance"])
        half = drafting("B1", 50, 100)
        for request in half["requests"][:5]:
            del request["engine"]
        self.assertEqual(answers.compare(drafting("A1", 76, 100), half, ["u2"], LIMITS)["acceptance"]["drafts"], 500)  # the requests that both have a count of

    def test_the_shares_are_of_the_requests_that_both_arms_have(self):
        old, new = drafting("A1", 76, 100), drafting("B1", 74, 100)
        new["requests"][0]["engine"]["draft_accepted"] = 0
        new["requests"][0]["prompt_sha"] = "other"  # the arms do not share it: it is not in either share
        found = answers.compare(old, new, ["u2"], LIMITS)
        self.assertEqual(found["acceptance"], {"old": 0.76, "new": 0.74, "drafts": 900})

    def test_both_signs_are_said_in_one_sentence(self):
        old, new = drafting("A1", 76, 100), drafting("B1", 50, 100)
        for request in new["requests"][:6]:
            request["completion_tokens"] = 50
        found = answers.compare(old, new, ["u2"], LIMITS)
        self.assertTrue(found["says"].startswith("6 of 10 answers ended before the token limit more often in B1 than in A1 (0 more often in A1; sign test p 0.031); the share of drafts accepted moved"), found["says"])
        self.assertEqual(found["says"].count("may no longer compute the model"), 1)


def said(prompt: str, text: str, workload: str = "u5", tokens: int | None = None) -> dict:
    """The record of a request whose answer was `text`, as far as `endless` reads one: `tokens` is what the server counted, by default one for each piece."""
    repeat = answers.repeat_of(text)
    return {"workload": workload, "prompt_sha": prompt, "completion_tokens": repeat["pieces"] if tokens is None else tokens, "repeat": repeat}


def prose(number: int, words: int = 250) -> str:
    """An answer of `words` words that says nothing twice, another for each `number`."""
    return " ".join("w%dx%d" % (number, word) for word in range(words))


def circle(words: int = 250) -> str:
    """An answer of `words` words that turns in a circle of five."""
    return " ".join(("the", "same", "five", "words", "again")[word % 5] for word in range(words))


def answered(workload: str, turning: int, prompts: int, pieces: int, tokens: int) -> list:
    """The records of a workload of `prompts` different prompts whose answers are all of `tokens` tokens: the first `turning` of them turn in a circle, and a healthy one has `pieces` pieces."""
    return [said("%s-%d" % (workload, n), circle(tokens) if n < turning else prose(n, pieces), workload, tokens) for n in range(prompts)]


def u2(turning: int) -> list:
    """The eleven answers of `u2`, at its cap of 256 tokens, of a model that writes healthy Italian in 178 pieces for as many tokens (by the saved probes 164 to 246, from model to model)."""
    return answered("u2", turning, 11, 178, 256)


def u5(turning: int) -> list:
    """The eleven answers of `u5`, at its cap of 512 tokens."""
    return answered("u5", turning, 11, 490, 512)


def cc(turning: int, prompts: int) -> list:
    """`prompts` answers of the coding sessions that are long, at their cap of 1,024 tokens."""
    return answered("cc", turning, prompts, 700, 1024)


class RepetitionTest(unittest.TestCase):
    """A model that repeats itself without end: the share of an answer that already stood in it, and how many answers of an arm, or of one workload, must have a high one."""

    def test_a_text_that_turns_in_a_circle_has_a_high_share(self):
        self.assertGreaterEqual(answers.repeated_share("The cache is full, so the engine reads the file again. " * 40), 0.9)
        self.assertGreaterEqual(answers.repeated_share("a" * 3000), 0.9)  # one word of 3,000 letters is 188 pieces of 16 at most
        self.assertGreaterEqual(answers.repeated_share("!" * 300), 0.9)
        self.assertGreaterEqual(answers.repeated_share(prose(1, 200) + " " + circle(2500)), 0.9)  # it began well

    def test_the_share_is_of_the_runs_of_sixteen_pieces_that_stood_earlier(self):
        for text, share in (("", 0.0), (" \n\t ", 0.0), ("a " * 16, 0.0), ("a " * 17, 0.5), ("a " * 25, 0.9), (prose(1), 0.0), (circle(20), 0.0), (circle(21), 1 / 6)):
            with self.subTest(text=text[:20], pieces=answers.repeat_of(text)["pieces"]):
                self.assertAlmostEqual(answers.repeated_share(text), share)
        self.assertEqual(answers.repeat_of("a " * 17), {"pieces": 17, "share": 0.5})
        self.assertEqual(answers.repeat_of("x" * 40 + ", (y)")["pieces"], 7)  # 16, 16 and 8 letters, and every sign alone

    def test_a_text_that_is_said_twice_is_no_circle(self):
        """A thought that drafts the whole answer and the answer after it are the same text twice: (n - 15) of 2n - 15 runs, which is under the half however long it is. Three times is over it."""
        for words in (100, 1000, 5000):
            with self.subTest(words=words):
                self.assertAlmostEqual(answers.repeated_share(" ".join([prose(1, words)] * 2)), (words - 15) / (2 * words - 15))
                self.assertLess(answers.repeated_share(" ".join([prose(1, words)] * 2)), answers.REPEAT_SHARE)
                self.assertGreater(answers.repeated_share(" ".join([prose(1, words)] * 3)), answers.REPEAT_SHARE)

    def test_an_ordinary_program_with_repeated_lines_passes(self):
        with open(series.__file__, encoding="utf-8") as stream:
            self.assertLess(answers.repeated_share(stream.read()), answers.REPEAT_SHARE)
        same = "    if err != nil {\n        return nil, fmt.Errorf(\"read: %w\", err)\n    }\n"  # the four lines that a Go program has after every call
        self.assertLess(answers.repeated_share("".join("    a%d, err := step%d(a%d)\n%s" % (n + 1, n, n, same) for n in range(60))), answers.REPEAT_SHARE)

    def test_a_good_small_model_that_loops_in_one_answer_of_ten_passes(self):
        self.assertIsNone(answers.endless([said("p%d" % n, circle() if n == 7 else prose(n)) for n in range(10)]))

    def test_half_of_the_prompts_and_two_at_least(self):
        def arm(circling: int, long: int) -> list:
            # the healthy ones are of a workload that the sentence does not name
            return [said("p%d" % n, circle(), "u2" if n % 2 else "u5") if n < circling else said("p%d" % n, prose(n), "cc") for n in range(long)]

        self.assertIsNone(answers.endless([]))
        self.assertIsNone(answers.endless(arm(1, 1)))
        self.assertIsNone(answers.endless(arm(1, 2)))
        self.assertIsNone(answers.endless(arm(2, 5)))
        self.assertEqual(answers.endless(arm(2, 4)), "the model repeats itself without end: 2 of 4 long answers turn in a circle (u5, u2), so its speed is no speed")
        self.assertEqual(answers.endless([said("p%d" % n, circle(), "ccn") for n in range(3)]),
                         "the model repeats itself without end: 3 of 3 long answers turn in a circle (ccn), so its speed is no speed")
        self.assertTrue(answers.endless(arm(2, 4)).startswith(answers.ENDLESS + ": "))  # how whoever reads `failed` knows this reason from the others

    def test_a_share_of_the_half_turns_and_one_under_it_does_not(self):
        for share, turns in ((0.5, True), (0.4999, False)):
            with self.subTest(share=share):
                found = answers.endless([{**said("p%d" % n, prose(n)), "repeat": {"pieces": 400, "share": share}} for n in range(2)])
                self.assertEqual(found is not None, turns)

    def test_a_prompt_asked_five_times_counts_once(self):
        """`w2` asks one prompt again and again: a circle there is one answer of the model, not six."""
        again = [said("italiano", circle(), "w2") for _ in range(5)]
        self.assertIsNone(answers.endless(again))
        self.assertIsNone(answers.endless(again + [said("p%d" % n, prose(n)) for n in range(2)]))
        self.assertIn(": 2 of 2 long answers turn in a circle (w2, u5), ", answers.endless(again + [said("p1", circle())]))
        self.assertIsNone(answers.endless([said("italiano", prose(1)), said("italiano", circle()), said("p1", circle())]))  # the first answer of a prompt is the one that counts

    def test_a_workload_that_turns_alone_fails_the_arm(self):
        """A model that computes a short context and not a long one: every answer of the coding sessions turns, and all the prompts together are 10 of 32."""
        found = answers.endless(u2(0) + u5(0) + cc(10, 10))
        self.assertEqual(found, "the model repeats itself without end: 10 of 10 long answers of cc turn in a circle, so its speed is no speed")
        self.assertTrue(found.startswith(answers.ENDLESS + ": "))
        self.assertIn(": 8 of 10 long answers of cc turn ", answers.endless(cc(8, 10) + u2(0) + u5(0)))
        self.assertIn(": 9 of 11 long answers of u2 turn ", answers.endless(u2(9) + u5(0)))
        self.assertIn(": 19 of 32 long answers turn in a circle (u2, cc), ", answers.endless(u2(9) + u5(0) + cc(10, 10)))  # all the prompts together say more, and come first

    def test_a_good_model_that_loops_in_half_of_one_workload_passes(self):
        """Three quarters and not half: ten answers are few, and a good model that loops in 5 of 18 of them has five or more loops in one of nine such arms."""
        self.assertEqual((answers.REPEAT_OF_ONE, answers.REPEAT_LEAST), (0.75, 4))
        for turning in (5, 7):
            with self.subTest(turning=turning):
                self.assertIsNone(answers.endless(u2(0) + u5(0) + cc(turning, 10)))
        self.assertIsNone(answers.endless(u2(6) + u5(0)))
        self.assertIsNone(answers.endless(u2(8) + u5(0)))

    def test_three_long_answers_of_a_workload_say_nothing(self):
        healthy = u2(0) + u5(0)
        self.assertIsNone(answers.endless(healthy + cc(3, 3)))
        self.assertIsNone(answers.endless(healthy + cc(3, 3) + [said("call%d" % n, "Reading.", "cc", tokens=90) for n in range(7)]))  # ten answers, and three of them long
        self.assertIsNone(answers.endless(healthy + [said("italiano", circle(256), "w2", tokens=256) for _ in range(6)]))  # one prompt asked six times is one answer
        self.assertIn(": 4 of 4 long answers of cc turn ", answers.endless(healthy + cc(4, 4)))
        self.assertIn(": 3 of 4 long answers of cc turn ", answers.endless(healthy + cc(3, 4)))
        self.assertIsNone(answers.endless(healthy + cc(3, 5)))

    def test_the_answer_to_a_prompt_that_another_workload_asked_too_is_of_both(self):
        """The warm-up of `u2` is the prompt of `w2`: all together it is one prompt, and each workload alone has its own answer to it."""
        shared = [said("italiano", circle(256), workload, tokens=256) for workload in ("w2", "u2")]
        self.assertIn(": 4 of 4 long answers of u2 turn ", answers.endless(shared + cc(0, 9) + answered("u2", 3, 3, 178, 256)))
        self.assertIsNone(answers.endless(shared + cc(0, 2)))  # 1 of 3

    def test_answers_that_do_not_say_their_workload_are_judged_in_the_whole_only(self):
        def silent(records: list) -> list:
            return [{key: value for key, value in record.items() if key != "workload"} for record in records]

        self.assertIsNone(answers.endless(u2(0) + u5(0) + silent(cc(10, 10))))
        self.assertIsNone(answers.endless(u2(0) + u5(0) + [{**record, "workload": None} for record in cc(10, 10)]))
        self.assertEqual(answers.endless(silent(cc(10, 10))), "the model repeats itself without end: 10 of 10 long answers turn in a circle, so its speed is no speed")
        self.assertIn(": 12 of 12 long answers turn in a circle (u5), ", answers.endless(answered("u5", 2, 2, 490, 512) + silent(cc(10, 10))))

    def test_a_healthy_answer_is_as_long_as_one_that_turns(self):
        """256 tokens of healthy Italian can be fewer than 200 pieces: counted by its pieces alone such an answer would say nothing, and the few that turn would be all the long answers that there are."""
        self.assertIsNone(answers.endless(u2(2)))  # 2 of 11, and not 2 of 2
        self.assertIsNone(answers.endless(u2(3) + u5(4)))  # 7 of 22, and not 7 of 14
        self.assertIsNone(answers.endless(u2(4)))  # 4 of 11 of one workload, and not 4 of 4
        self.assertIsNone(answers.endless(u2(4) + u5(0)))
        self.assertIsNone(answers.endless(u2(5)))
        self.assertIn(": 6 of 11 long answers turn in a circle (u2), ", answers.endless(u2(6)))
        self.assertIn(": 11 of 22 long answers turn in a circle (u2, u5), ", answers.endless(u2(5) + u5(6)))

    def test_the_call_of_a_tool_with_a_sentence_is_a_long_answer_too(self):
        """Its tokens are of arguments that nobody looks at, and it is a good answer like any other: an answer is long by its pieces or by its tokens, whatever the one is of the other."""
        for pieces, tokens, long in ((2, 700, True), (74, 300, True), (30, 200, True), (30, 199, False), (199, 199, False), (200, 1024, True), (200, 150, True)):
            with self.subTest(pieces=pieces, tokens=tokens):
                found = answers.endless(answered("u5", 2, 2, 490, 512) + [said("q%d" % n, prose(n, pieces), "cc", tokens=tokens) for n in range(3)])
                self.assertEqual(found is None, long, found)  # 2 of 5, or 2 of 2

    def test_a_good_model_whose_long_session_answers_are_calls_of_tools_passes(self):
        """A model that writes no thinking: a file or a command, with one sentence before it. Left out of the count they would leave it to the few that turn, which are always in it."""
        calls = [said("call%d" % n, prose(n, 30), "cc", tokens=300) for n in range(14)]
        self.assertIsNone(answers.endless(u2(0) + u5(0) + calls + cc(4, 4)))  # 4 of 18, and not 4 of 4
        self.assertIsNone(answers.endless(calls + cc(4, 4)))
        self.assertIn(": 14 of 18 long answers of cc turn ", answers.endless(u2(0) + u5(0) + calls[:4] + cc(14, 14)))

    def test_short_answers_say_nothing(self):
        """An answer of fewer than 200 pieces and 200 tokens is no long one, whatever it says: the answers of 128 tokens of `w1`, `w4` and the probe."""
        self.assertIsNone(answers.endless([said("p%d" % n, circle(199)) for n in range(10)]))
        self.assertIsNotNone(answers.endless([said("p%d" % n, circle(200)) for n in range(10)]))
        self.assertIn(": 2 of 2 long ", answers.endless([said("p%d" % n, prose(n, 199)) for n in range(5)] + [said("q%d" % n, circle(200)) for n in range(2)]))  # nor is it a good one

    def test_one_letter_without_end_is_long_by_its_tokens(self):
        """One letter for each token, up to the cap: 512 tokens are 32 pieces, and it is what an engine that computes nothing writes. An answer is long from 200 tokens, however few its pieces; at the cap of `u2` they
        are 16, which is one run, and a run that stands alone turns nowhere."""
        self.assertEqual(answers.repeat_of("G" * 512), {"pieces": 32, "share": 0.9412})
        self.assertIn(": 2 of 2 long answers turn in a circle (u5), ", answers.endless([said("p%d" % n, "G" * 512, tokens=512) for n in range(2)]))
        self.assertIsNone(answers.endless([said("p%d" % n, "G" * 512, tokens=199) for n in range(2)]))
        self.assertEqual(answers.repeat_of("G" * 256), {"pieces": 16, "share": 0.0})
        self.assertIsNone(answers.endless([said("p%d" % n, "G" * 256, "u2", tokens=256) for n in range(11)]))
        self.assertIsNone(answers.endless([said("p%d" % n, "G" * 512, tokens=512) for n in range(2)] + [said("q%d" % n, prose(n)) for n in range(3)]))  # 2 of 5

    def test_what_a_request_keeps_of_its_answer_is_two_numbers(self):
        kept = answers.repeat_of("the secret words of the user " * 60)
        self.assertEqual(kept, {"pieces": 360, "share": 0.9826})
        self.assertEqual(json.loads(json.dumps(kept)), kept)


class MarkTest(unittest.TestCase):
    def test_the_name_of_a_last_token_is_seen_at_the_end_alone(self):
        for mark in ("<|END_OF_TURN_TOKEN|>", "<|im_end|>", "<\uff5cend\u2581of\u2581sentence\uff5c>", "</s>", "<end_of_turn>", "<turn|>", "[/INST]"):
            with self.subTest(mark):
                self.assertEqual(answers.mark_of("Roma." + mark), mark)
                self.assertEqual(answers.mark_of("Roma.\n" + mark + " \n"), mark)
                self.assertIsNone(answers.mark_of("The token " + mark + " ends a turn."))

    def test_words_and_programs_have_none(self):
        for text in ("", "Roma.", "a <| b |> c", "if a < b || c > d", "<p>one</p>", "x = [1, 2]", "f <| x\n|>"):
            with self.subTest(text):
                self.assertIsNone(answers.mark_of(text))


class LimitsTest(unittest.TestCase):
    def test_the_limits_are_rules_of_a_series(self):
        self.assertEqual(rules.DEFAULTS["answers"], {"early_share": 0.9, "max_p": 0.05, "accept_shift": 0.2, "accept_min_drafts": 200})
        rules.validate({**copy.deepcopy(rules.DEFAULTS), "written": "now"})
        self.assertEqual(rules.resolve({"answers": {"max_p": 0.1}})["answers"]["max_p"], 0.1)

    def test_a_limit_that_is_no_share_is_refused(self):
        for name, value in (("early_share", 0), ("early_share", 1.5), ("max_p", 0), ("max_p", 1.1), ("accept_shift", 0), ("accept_shift", 2), ("accept_min_drafts", 0), ("accept_min_drafts", 1.5),
                            ("early_share", True), ("accept_shift", float("nan"))):
            with self.subTest(name=name, value=value), self.assertRaises(rules.RulesError):
                rules.resolve({"answers": {name: value}})

    def test_an_unknown_limit_is_refused(self):
        with self.assertRaises(rules.RulesError):
            rules.resolve({"answers": {"minimum": 1}})


if __name__ == "__main__":
    unittest.main()
