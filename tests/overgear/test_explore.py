"""Tests of `explore` and its job `explore-run`: one arm outside a series, beside the figures of one that ran, and no verdict.

The judging (`explore.judge`) runs on arms that the tests make up, request by request; the base is a finished series that the tests write whole (SERIES.json, the frozen rules and one
`arm.json` for each arm); the exploration's arm is run by a stand-in for `arms.run_arm` that writes the record it is given where the real one would, so that nothing starts an engine.
The hold of the GPU is the real one of the other tests (a launcher nobody answers at, a lock of the test's own).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import unittest
from unittest import mock

from overgear import arms, cli, explore, fsio, gate, handoff, jobs, launcher, rules, same, series, stats, workloads
from tests.launcher import fixtures

from .test_arms import CONTEXT
from .test_phases import PhasesBase

MODEL = "nano-test"
RUN_ARM = arms.run_arm  # the real one, which the stand-in of `RunBase` takes the place of


def request(workload: str, index: int, speed: float | None, read: float | None = None, evicted: int = 0, tokens: int = 78_000) -> dict:
    """One timed request of a made-up arm: its decode speed, and, when `read` is given, a cold read at that many tokens a second."""
    found = {"workload": workload, "prompt_sha": "%s-%d" % (workload, index), "timed": True, "decode_tok_s": speed, "engine": {}, "kfd_evicted_ms": {"1": evicted} if evicted else {}}
    if read is not None:
        found["read"] = {"tokens": tokens, "seconds": tokens / read, "tok_s": read, "source": "client"}
    return found


def made_up(name: str, speeds: dict, reads: dict | None = None, **fields) -> dict:
    """The `arm.json` of an arm that ran: `speeds` is {workload: [tok/s of each timed request]}, `reads` {workload: [tok/s of each cold read]}."""
    requests = []
    for workload, values in speeds.items():
        for index, value in enumerate(values):
            requests.append(request(workload, index, value, (reads or {}).get(workload, [None] * len(values))[index]))
    arm = {"name": name, "engine": "strata-nemochonk", "model_id": MODEL, "options": {"max_context": CONTEXT, "kv": "q4_0"}, "config_patch": None, "variant": None,
           "binary_sha256": "b1", "server_sha256": "s1", "engine_context": {"asked": CONTEXT, "served": CONTEXT, "source": "/health"}, "failed": None, "requests": requests,
           "summary": {workload: stats.describe([value for value in values if value is not None]) for workload, values in speeds.items() if any(value is not None for value in values)},
           "cpu_others": {"cores_max": 0.4, "process": [1, "bash"], "process_cores": 0.4, "requests": [2, 3], "confined_max": 9.5, "samples": 50}, "quiet_before": {"ok": True}, "ready_s": 100.0,
           "started": "2026-12-19T18:00:00+01:00", "argv": ["server"], "vram_before": 1_000_000, "machine_state": {"governor": "performance"}, "engine_files": []}
    arm.update(fields)
    return arm


# Where the memory of an arm was that the card had room for (muse-glimmer-1-5-q4-k-m-1m, series short3, arm steps20481, 2026-12-29), and what is said of it.
OFF_CARD = {"requested": 24125730816, "vram": 23054499840, "gtt": 1658187776, "evicted": 0, "short": 1071230976, "free": 2135973888, "request": 17, "samples": 155, "samples_off": 82}
OFF_CARD_SAYS = ("not all on the card, which had room for it: 1021 MiB of the 23008 MiB that the engine asked of the card were in the PC's memory, with 2037 MiB of the card free "
                 "(82 of 155 samples)")


def around(centre: float, spread: float = 0.5, count: int = 6) -> list:
    """`count` speeds alternating around `centre` by `spread`: their median is `centre` for an even count (the two middle ones are centre - spread and centre + spread)."""
    return [centre + (spread if index % 2 else -spread) for index in range(count)]


def sent(requests: list, stop) -> tuple:
    """(the requests that an arm sends, the sentence that ended them): `requests`, up to the first one after which `stop` says something, as `arms.run_arm` asks it (None: it is not asked)."""
    for count in range(1, len(requests) + 1):
        sentence = stop(requests[:count]) if stop else None
        if sentence:
            return requests[:count], sentence
    return requests, None


class RegisteredTest(unittest.TestCase):
    def test_the_commands_are_registered(self):
        self.assertIn("explore", cli.MODULES)
        cli.build_parser()
        for name in ("explore", "explore-run"):
            self.assertIn(name, cli.COMMANDS)


class JudgeTest(unittest.TestCase):
    """The words: `better` over the base's highest arm median by more than the base's spread and 2 %, `worse` the same way down, else `unclear`."""

    def judge(self, explored: dict, base: dict, twins: tuple = (), workloads: tuple = ("u2",)) -> dict:
        return explore.judge(explored, base, list(twins), list(workloads))

    def test_an_arm_over_the_highest_base_arm_by_more_than_the_spread_and_2_percent_is_better(self):
        found = self.judge(made_up("x", {"u2": around(85)}), made_up("A1", {"u2": around(78)}), (made_up("A2", {"u2": around(78.5)}),))
        cell = found["cells"]["u2"]
        self.assertEqual(cell["says"], "better")
        self.assertEqual(found["says"], "better")
        self.assertEqual((cell["median"], cell["n"]), (85.0, 6))
        self.assertEqual((cell["base_median"], cell["base_highest"], cell["base_lowest"]), (78.0, 78.5, 78.0))
        self.assertEqual(cell["base_arms"], {"A1": 78.0, "A2": 78.5})
        self.assertAlmostEqual(cell["spread"], 0.5)
        self.assertEqual(cell["spread_source"], "twin A2")
        self.assertAlmostEqual(cell["vs_base"], 85 / 78.25 - 1)

    def test_an_arm_under_the_lowest_base_arm_by_more_than_the_spread_and_2_percent_is_worse(self):
        found = self.judge(made_up("x", {"u2": around(72)}), made_up("A1", {"u2": around(78)}), (made_up("A2", {"u2": around(78.5)}),))
        self.assertEqual((found["cells"]["u2"]["says"], found["says"]), ("worse", "worse"))

    def test_an_arm_inside_the_spread_of_the_base_is_unclear_though_it_is_over_2_percent(self):
        found = self.judge(made_up("x", {"u2": around(85)}), made_up("A1", {"u2": around(78)}), (made_up("A2", {"u2": around(82)}),))  # 3 over the highest, 3.7 %, the arms 4 apart
        self.assertEqual(found["cells"]["u2"]["says"], "unclear")
        self.assertEqual(found["says"], "unclear")

    def test_an_arm_over_the_spread_and_under_2_percent_is_unclear(self):
        found = self.judge(made_up("x", {"u2": around(79.5)}), made_up("A1", {"u2": around(78)}), (made_up("A2", {"u2": around(78.1)}),))  # 1.4 over the highest, 1.8 %
        self.assertEqual(found["cells"]["u2"]["says"], "unclear")

    def test_the_line_is_the_highest_arm_and_not_the_mean_of_the_arms(self):
        base, twin = made_up("A1", {"u2": around(78)}), made_up("A2", {"u2": around(80)})
        self.assertEqual(self.judge(made_up("x", {"u2": around(82.5)}), base, (twin,))["cells"]["u2"]["says"], "better")  # 2.5 over 80, spread 2, 3.1 %: better, and 3.5 over the mean
        self.assertEqual(self.judge(made_up("x", {"u2": around(81.9)}), base, (twin,))["cells"]["u2"]["says"], "unclear")  # 1.9 over 80: under the spread of 2

    def test_a_comparison_is_strict(self):
        base, twin = made_up("A1", {"u2": around(100)}), made_up("A2", {"u2": around(100)})  # the spread is 0
        self.assertEqual(self.judge(made_up("x", {"u2": around(102.5)}), base, (twin,))["cells"]["u2"]["says"], "better")  # 2.5 % over
        self.assertEqual(self.judge(made_up("x", {"u2": around(102)}), base, (twin,))["cells"]["u2"]["says"], "unclear")  # 2.0 % exactly
        self.assertEqual(self.judge(made_up("x", {"u2": around(98)}), base, (twin,))["cells"]["u2"]["says"], "unclear")
        self.assertEqual(self.judge(made_up("x", {"u2": around(97.5)}), base, (twin,))["cells"]["u2"]["says"], "worse")

    def test_with_one_arm_only_the_spread_is_half_the_range_of_its_requests_over_the_root_of_their_number(self):
        base = made_up("A1", {"u2": [70.0, 90.0, 70.0, 90.0]})  # median 80, range 20: half 10 over the root of 4 is 5, more than 2 % of 80
        found = self.judge(made_up("x", {"u2": around(87)}), base)
        cell = found["cells"]["u2"]
        self.assertEqual((cell["spread"], cell["spread_source"]), (5.0, "half the range of its 4 requests over the root of their number"))
        self.assertEqual(cell["says"], "better")  # 7 over, more than 5 and 8.8 %
        self.assertEqual(self.judge(made_up("x", {"u2": around(84)}), base)["cells"]["u2"]["says"], "unclear")  # 4 over: inside the spread

    def test_with_one_quiet_arm_only_the_spread_is_2_percent(self):
        found = self.judge(made_up("x", {"u2": around(83)}), made_up("A1", {"u2": around(80, 0.1)}))
        cell = found["cells"]["u2"]
        self.assertAlmostEqual(cell["spread"], 1.6)
        self.assertEqual(cell["spread_source"], "2 % of its median (the range of its requests is smaller)")
        self.assertEqual(cell["says"], "better")

    def test_a_twin_that_lacks_the_workload_is_not_used_and_the_spread_says_so(self):
        found = self.judge(made_up("x", {"u2": around(85)}), made_up("A1", {"u2": around(78)}), (made_up("A2", {"w2": around(78)}),))
        cell = found["cells"]["u2"]
        self.assertEqual(cell["base_arms"], {"A1": 78.0})
        self.assertTrue(cell["spread_source"].startswith(("half the range", "2 %")), cell["spread_source"])
        self.assertTrue(any("A2" in note and "u2" in note for note in found["notes"]), found["notes"])

    def test_the_arms_are_judged_on_the_requests_that_all_of_them_have_and_that_were_not_paused(self):
        explored = made_up("x", {"u2": around(85)})
        explored["requests"][0] = request("u2", 0, 20.0, evicted=400)  # a pause of the graphics driver: the request is in no median
        found = self.judge(explored, made_up("A1", {"u2": around(78)}), (made_up("A2", {"u2": around(78.5)}),))
        cell = found["cells"]["u2"]
        self.assertEqual(cell["n"], 5)
        self.assertEqual(cell["says"], "better")
        self.assertEqual(cell["requests"]["explored"]["paused"], 1)
        self.assertTrue(any("1 of 6" in note and "u2" in note and "paused" in note for note in found["notes"]), found["notes"])

    def test_an_arm_with_fewer_requests_than_the_base_is_judged_on_those_in_common(self):
        found = self.judge(made_up("x", {"u2": around(85, count=4)}), made_up("A1", {"u2": around(78, count=10)}))
        self.assertEqual(found["cells"]["u2"]["n"], 4)
        self.assertEqual(found["cells"]["u2"]["base_n"], 4)

    def test_no_request_in_common_is_unclear_and_says_why(self):
        found = self.judge(made_up("x", {"u2": [None, None]}), made_up("A1", {"u2": around(78)}))
        cell = found["cells"]["u2"]
        self.assertEqual(cell["says"], "unclear")
        self.assertIn("no request", cell["why"])

    def test_each_workload_has_its_own_word_and_a_mixed_exploration_is_unclear(self):
        explored = made_up("x", {"u2": around(85), "ccn": around(90)})
        base = made_up("A1", {"u2": around(78), "ccn": around(100)})
        twin = made_up("A2", {"u2": around(78.5), "ccn": around(100.5)})
        found = self.judge(explored, base, (twin,), ("u2", "ccn"))
        self.assertEqual((found["cells"]["u2"]["says"], found["cells"]["ccn"]["says"], found["says"]), ("better", "worse", "unclear"))

    def test_better_on_one_and_unclear_on_the_other_is_better(self):
        explored = made_up("x", {"u2": around(85), "ccn": around(100.2)})
        base, twin = made_up("A1", {"u2": around(78), "ccn": around(100)}), made_up("A2", {"u2": around(78.5), "ccn": around(100.5)})
        found = self.judge(explored, base, (twin,), ("u2", "ccn"))
        self.assertEqual((found["cells"]["ccn"]["says"], found["says"]), ("unclear", "better"))

    def test_a_cold_read_has_a_cell_of_its_own_when_every_arm_has_one(self):
        explored = made_up("x", {"w4": [70.0, 71.0]}, reads={"w4": [1030.0, 1040.0]})
        base = made_up("A1", {"w4": [70.0, 71.0]}, reads={"w4": [600.0, 610.0]})
        twin = made_up("A2", {"w4": [70.0, 71.0]}, reads={"w4": [601.0, 611.0]})
        found = self.judge(explored, base, (twin,), ("w4",))
        self.assertEqual(found["cells"]["w4.read"]["says"], "better")
        self.assertEqual(found["cells"]["w4"]["says"], "unclear")
        self.assertEqual(found["says"], "better")

    def test_a_workload_that_some_arms_have_no_cold_read_of_has_no_read_cell(self):
        explored = made_up("x", {"w4": [70.0, 71.0]}, reads={"w4": [1030.0, 1040.0]})
        found = self.judge(explored, made_up("A1", {"w4": [70.0, 71.0]}), (), ("w4",))
        self.assertNotIn("w4.read", found["cells"])

    def test_another_process_on_more_than_2_cores_is_noted_and_changes_no_word(self):
        explored = made_up("x", {"u2": around(85)}, cpu_others={"cores_max": 3.1, "process": [4242, "firefox"], "process_cores": 3.0, "samples": 40})
        found = self.judge(explored, made_up("A1", {"u2": around(78)}), (made_up("A2", {"u2": around(78.5)}),))
        self.assertEqual(found["says"], "better")
        self.assertTrue(any("3.1 cores" in note and "firefox" in note for note in found["notes"]), found["notes"])
        quiet = self.judge(made_up("x", {"u2": around(85)}), made_up("A1", {"u2": around(78)}))
        self.assertFalse(any("cores" in note for note in quiet["notes"]))

    def test_a_paused_cold_read_is_noted_and_left_out(self):
        explored = made_up("x", {"w4": [70.0, 71.0]}, reads={"w4": [1030.0, 1040.0]})
        explored["requests"][0]["kfd_evicted_ms"] = {"1": 4000}  # 4 s of eviction in a read of 76 s
        base = made_up("A1", {"w4": [70.0, 71.0]}, reads={"w4": [600.0, 610.0]})
        found = self.judge(explored, base, (), ("w4",))
        self.assertEqual(found["cells"]["w4.read"]["n"], 1)
        self.assertTrue(any("paused" in note and "w4" in note for note in found["notes"]), found["notes"])


class FarWorseTest(unittest.TestCase):
    """The rule that ends an exploration which can no longer be `better` (`explore.far_worse`): one whole workload far under the base's lowest arm, with another still to come."""

    PLANNED = {"u2": 10, "u5": 10, "cc": 4}
    BASE = {"u2": 67.7, "u5": 87.0, "cc": 60.0}

    def base(self, first: dict | None = None, second: dict | None = None, reads: dict | None = None) -> explore.Base:
        """The base A1 and its twin A2, their arms at the centres of `BASE` (A2's `u2` at 67.8) unless the test gives others."""
        arm, twin = (made_up(name, {workload: around(centre, count=self.PLANNED[workload]) for workload, centre in {**self.BASE, **centres}.items()}, reads)
                     for name, centres in (("A1", first or {}), ("A2", {"u2": 67.8, **(second or {})})))
        return explore.Base("s1/A1", "s1", "A1", arm, [("A2", twin)], {}, [])

    def explore(self, speeds: dict, base: explore.Base | None = None, reads: dict | None = None, planned: dict | None = None) -> tuple:
        """An arm of these speeds, asked after each request whether to go on: ({workload: how many requests were sent}, the sentence that ended them or None, what `judge` says of it)."""
        base, planned = base or self.base(), planned or {workload: self.PLANNED[workload] for workload in speeds}
        explored = made_up("x", speeds, reads)
        explored["requests"], explored["stopped"] = sent(explored["requests"], explore.far_worse(base, list(planned), planned))
        counts = {workload: sum(record["workload"] == workload for record in explored["requests"]) for workload in planned}
        return counts, explored["stopped"], explore.judge(explored, base.arm, [twin for _, twin in base.twins], list(planned))

    def test_a_finished_workload_far_worse_stops_the_arm(self):
        counts, stopped, found = self.explore({"u2": around(61.9, count=10), "u5": around(95, count=10), "cc": around(66, count=4)})
        self.assertEqual(counts, {"u2": 10, "u5": 0, "cc": 0})
        self.assertEqual(stopped, "u2 is 8.6 % under the base's lowest arm (61.90 tok/s against 67.70), more than 6 %: the exploration can no longer be better")
        self.assertEqual((found["says"], found["cells"]["u2"]["says"]), ("worse", "worse"))
        for workload in ("u5", "cc"):
            self.assertEqual(found["cells"][workload], {"says": "unclear", "why": "not run: " + stopped, "requests": {}})
        self.assertEqual(found["notes"], [])

    def test_it_can_stop_after_the_second_workload(self):
        counts, stopped, found = self.explore({"u2": around(68.7, count=10), "u5": around(79.1, count=10), "cc": around(66, count=4)})
        self.assertEqual(counts, {"u2": 10, "u5": 10, "cc": 0})
        self.assertTrue(stopped.startswith("u5 is 9.1 % under the base's lowest arm (79.10 tok/s against 87.00)"), stopped)
        self.assertEqual((found["says"], [cell["says"] for cell in found["cells"].values()]), ("worse", ["unclear", "worse", "unclear"]))

    def test_half_a_workload_never_stops_it(self):
        speeds = [62.6] * 5 + [74.8] * 5  # -7.5 % after the first five, +1.5 % after the ten
        self.assertLess(stats.median(speeds[:5]) / 67.7 - 1, -0.07)
        counts, stopped, found = self.explore({"u2": speeds, "u5": around(87, count=10)})
        self.assertEqual((counts, stopped, found["cells"]["u2"]["says"]), ({"u2": 10, "u5": 10}, None, "unclear"))

    def test_the_warm_ups_are_requests_of_their_workload(self):
        """An arm of nine timed requests and a warm-up is not whole at the ninth: the count is of every request that the plan sends."""
        base = self.base()
        records = made_up("x", {"u2": around(61.9, count=10)})["requests"]
        records[0]["timed"] = False
        stop = explore.far_worse(base, ["u2", "u5"], {"u2": 10, "u5": 10})
        self.assertEqual([stop(records[:count]) is None for count in range(1, 11)], [True] * 9 + [False])

    def test_worse_by_less_than_six_percent_goes_on(self):
        for median, goes_on in ((63.7, True), (63.6, False)):  # -5.9 and -6.1 %: the margin is twice the 3 % that a verdict asks for
            with self.subTest(median):
                counts, stopped, found = self.explore({"u2": around(median, count=10), "u5": around(87, count=10)})
                self.assertEqual((counts["u5"], stopped is None, found["cells"]["u2"]["says"]), (10 if goes_on else 0, goes_on, "worse"))
        self.assertEqual((explore.STOP_MARGIN, stats.MIN_REL), (2, 0.03))

    def test_a_spread_larger_than_the_loss_goes_on(self):
        counts, stopped, found = self.explore({"u2": around(55, count=10), "u5": around(87, count=10)}, self.base({"u2": 60.0}, {"u2": 68.0}))
        self.assertEqual((counts["u5"], stopped, found["cells"]["u2"]["says"]), (10, None, "unclear"))  # 8.3 % under the lowest, and the two arms of the base are 8 tok/s apart

    def test_better_on_one_and_far_worse_on_the_next_stops_and_is_unclear(self):
        counts, stopped, found = self.explore({"u2": around(75, count=10), "u5": around(79.1, count=10), "cc": around(66, count=4)})
        self.assertEqual((counts["cc"], stopped is None), (0, False))
        self.assertEqual((found["says"], [cell["says"] for cell in found["cells"].values()]), ("unclear", ["better", "worse", "unclear"]))

    def test_a_workload_with_no_request_to_judge_goes_on(self):
        """The first workload has nothing that every arm can be judged on: the graphics driver paused all its requests, or none has a figure."""
        paused = [request("u2", index, 20.0, evicted=400) for index in range(10)]
        for name, records in (("paused", paused), ("no figure", [request("u2", index, None) for index in range(10)])):
            with self.subTest(name):
                stop = explore.far_worse(self.base(), ["u2", "u5", "cc"], self.PLANNED)
                self.assertEqual(sent(records, stop), (records, None))
                later = records + made_up("x", {"u5": around(79.1, count=10)})["requests"]
                self.assertEqual(sent(later, stop)[1][:2], "u5")  # and the next one is judged as ever

    def test_the_last_workload_has_nothing_to_stop(self):
        for speeds in ({"u2": around(61.9, count=10)}, {"u2": around(68, count=10), "u5": around(87, count=10), "cc": around(40, count=4)}):
            counts, stopped, found = self.explore(speeds)
            self.assertEqual((counts, stopped, found["says"]), ({workload: self.PLANNED[workload] for workload in speeds}, None, "worse"))

    def test_a_cold_read_far_worse_never_stops_it(self):
        reads = {"cc": [1000.0] * 4}
        counts, stopped, found = self.explore({"cc": around(60, count=4), "u2": around(68, count=10)}, self.base(reads=reads), {"cc": [500.0] * 4})
        self.assertEqual((counts, stopped), ({"cc": 4, "u2": 10}, None))
        self.assertEqual((found["cells"]["cc"]["says"], found["cells"]["cc.read"]["says"]), ("unclear", "worse"))

    def test_requests_that_the_driver_paused_are_no_loss(self):
        records = [request("u2", index, 20.0, evicted=400) for index in range(6)] + [request("u2", index, 67.7) for index in range(6, 10)]
        self.assertEqual(sent(records, explore.far_worse(self.base(), ["u2", "u5"], {"u2": 10, "u5": 10})), (records, None))

    def test_a_twin_that_lacks_the_workload_is_not_used_as_in_the_judgement(self):
        base = self.base()
        base.twins.append(("A3", made_up("A3", {"w2": around(100)})))  # with it no request would be in every arm, and nothing would ever stop
        counts, stopped, _ = self.explore({"u2": around(61.9, count=10), "u5": around(95, count=10)}, base)
        self.assertEqual((counts["u5"], stopped is None), (0, False))


class ComparableTest(unittest.TestCase):
    """What an exploration may be compared with: the same model, context, K/V type, engine binary and word of the effort."""

    def test_the_same_model_context_kv_and_binary_are_comparable(self):
        base = made_up("A1", {"u2": [80.0]})
        self.assertEqual(explore.incomparable(base, made_up("x", {"u2": [80.0]})), [])

    def test_another_model_is_refused(self):
        why = explore.incomparable(made_up("A1", {"u2": [80.0]}), made_up("x", {"u2": [80.0]}, model_id="other"))
        self.assertEqual(len(why), 1)
        self.assertIn("model", why[0])
        self.assertIn("other", why[0])

    def test_another_context_is_refused_whether_it_was_asked_or_served(self):
        base = made_up("A1", {"u2": [80.0]})
        self.assertIn("context", explore.incomparable(base, made_up("x", {"u2": [80.0]}, options={"max_context": CONTEXT * 2, "kv": "q4_0"}))[0])
        served = made_up("x", {"u2": [80.0]}, engine_context={"asked": CONTEXT, "served": CONTEXT * 2, "source": "/health"})
        self.assertIn("context", explore.incomparable(base, served)[0])

    def test_another_kv_type_is_refused_from_the_option_the_patch_or_the_command_line(self):
        base = made_up("A1", {"u2": [80.0]})
        self.assertIn("K/V", explore.incomparable(base, made_up("x", {"u2": [80.0]}, options={"max_context": CONTEXT, "kv": "q8_0"}))[0])
        plain = {"options": {"max_context": CONTEXT}}
        patched = made_up("x", {"u2": [80.0]}, **plain, config_patch={"llama": {"llama-vulkan": {"kv_type": "q8_0"}}})
        self.assertIn("K/V", explore.incomparable(made_up("A1", {"u2": [80.0]}, **plain), patched)[0])
        command = made_up("x", {"u2": [80.0]}, **plain, argv=["llama-server", "-ctk", "q8_0", "-ctv", "q8_0"])
        self.assertIn("K/V", explore.incomparable(made_up("A1", {"u2": [80.0]}, **plain, argv=["llama-server", "-ctk", "f16", "-ctv", "f16"]), command)[0])
        self.assertEqual(explore.incomparable(made_up("A1", {"u2": [80.0]}, **plain, argv=["llama-server"]), made_up("x", {"u2": [80.0]}, **plain, argv=["llama-server"])), [])

    def test_the_engine_binary_that_changed_under_the_same_variant_is_refused(self):
        base = made_up("A1", {"u2": [80.0]})
        why = explore.incomparable(base, made_up("x", {"u2": [80.0]}, binary_sha256="b2"))
        self.assertEqual(len(why), 1)
        self.assertIn("binary", why[0])
        self.assertIn("server", explore.incomparable(base, made_up("x", {"u2": [80.0]}, server_sha256="s2"))[0])

    def test_another_variant_is_the_change_under_exploration_and_its_binary_may_differ(self):
        base = made_up("A1", {"u2": [80.0]})
        self.assertEqual(explore.incomparable(base, made_up("x", {"u2": [80.0]}, variant="nc-el1", binary_sha256="b2")), [])

    def test_two_arms_asked_with_different_words_are_not_compared(self):
        """Claude Code's requests at another effort are other work: the model thinks more, or less."""
        def asked(name: str, word: str | None, workload: str = "cc") -> dict:
            arm = made_up(name, {workload: [80.0, 81.0]})
            for record in arm["requests"]:
                record["effort"] = word
            return arm

        base = asked("A1", "xhigh")
        self.assertEqual(explore.incomparable(base, asked("x", "high")), ["effort: the base was asked for xhigh and the arm for high"])
        for other in (asked("x", "xhigh"), asked("x", None), asked("x", "high", "ccn"), made_up("x", {"u2": [80.0]})):  # the same word, one that nobody knows, no workload in both
            self.assertEqual(explore.incomparable(base, other), [])
        self.assertEqual(explore.incomparable(base, {"model_id": MODEL, "options": base["options"]}, planned=True), [])  # a plan has sent nothing

    def test_the_reasons_are_all_given(self):
        why = explore.incomparable(made_up("A1", {"u2": [80.0]}), made_up("x", {"u2": [80.0]}, model_id="other", binary_sha256="b2", options={"max_context": CONTEXT * 2, "kv": "q8_0"}))
        self.assertEqual(len(why), 4)


class BaseTestCase(PhasesBase):
    """A campaign with its intake done and a finished series written whole: `s1`, an A-B-B-A of A (A1, A2) and B (B1, B2), and `sweep`, a sweep of one arm."""

    def setUp(self):
        super().setUp()
        self.c.start_phase("intake")
        self.c.decide("intake", "ok")
        self.make_series("s1", "abba", {"A1": around(78), "A2": around(78.5), "B1": around(80), "B2": around(80.5)}, ["A1", "B1", "B2", "A2"],
                         [{"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["u2"], "targets": {}}])
        self.make_series("sweep", "sweep", {"only": around(78)}, ["only"], [])
        self.arm_file = self.spec_file("trial", workloads=["u2"])

    def make_series(self, sid: str, kind: str, speeds: dict, order: list, compare: list, workload: str = "u2", planned: tuple = ()) -> str:
        directory = os.path.join(self.c.dir, "series", sid)
        os.makedirs(os.path.join(directory, "arms"))
        fsio.write_json(os.path.join(directory, "SERIES.json"), {"sid": sid, "kind": kind, "arms": list(planned), "order": order, "compare": compare})
        path = os.path.join(directory, "RULES.json")
        rules.write(path, {"runs": 3, "warmup": 0})
        rules.freeze(path)
        for name, values in speeds.items():
            self.write_arm(sid, made_up(name, {workload: values}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan"))
        return directory

    def write_arm(self, sid: str, arm: dict) -> None:
        directory = os.path.join(self.c.dir, "series", sid, "arms", arm["name"])
        os.makedirs(directory, exist_ok=True)
        fsio.write_json(os.path.join(directory, "arm.json"), arm)

    def explore_dir(self, name: str = "t1x") -> str:
        return os.path.join(self.c.dir, "explore", name)

    def series_listing(self) -> list:
        found = []
        for base, _, names in os.walk(os.path.join(self.c.dir, "series")):
            found += [os.path.relpath(os.path.join(base, name), self.c.dir) for name in names]
        return sorted(found)


class BaseTest(BaseTestCase):
    def test_an_arm_is_written_sid_slash_arm(self):
        for text in ("s1", "s1/", "/A1", "s1/A1/x", "s 1/A1", "../A1"):
            with self.subTest(text), self.assertRaisesRegex(explore.ExploreError, "<sid>/<arm>"):
                explore.parse_against(text)
        self.assertEqual(explore.parse_against("s1/A1"), ("s1", "A1"))

    def test_the_twin_is_the_other_arm_of_the_same_side_of_the_a_b_b_a(self):
        base = explore.load_base(self.c, "s1/A1", ["u2"])
        self.assertEqual((base.name, [name for name, _ in base.twins]), ("A1", ["A2"]))
        self.assertEqual([name for name, _ in explore.load_base(self.c, "s1/B2", ["u2"]).twins], ["B1"])
        self.assertEqual(base.rules["runs"], 3)

    def test_a_sweep_has_no_twin(self):
        self.assertEqual(explore.load_base(self.c, "sweep/only", ["u2"]).twins, [])

    def test_the_twins_of_an_arm_of_a_sweep_are_the_arms_that_are_the_same_arm_under_another_name(self):
        """`base1` and `base2` of a screen, and the pair of one arm that `improve` makes when no series of it exists: two runs of one configuration say how far apart two runs of it are."""
        planned = [{"name": "base1", "engine": "e", "options": {"max_context": CONTEXT}, "workloads": ["u2"]}, {"name": "knob", "engine": "e", "options": {"spec": 4}, "workloads": ["u2"]},
                   {"name": "base2", "engine": "e", "options": {"max_context": CONTEXT}, "workloads": ["u2", "w4"]}]
        self.make_series("pair", "sweep", {"base1": around(78), "knob": around(90), "base2": around(79)}, ["base1", "knob", "base2"],
                         [{"old": ["base1", "base2"], "new": ["knob"], "workloads": ["u2"], "targets": {}}], planned=tuple(planned))
        self.make_series("alone", "sweep", {"base1": around(78), "knob": around(90), "base2": around(79)}, ["base1", "knob", "base2"], [], planned=tuple(planned))
        for sid in ("pair", "alone"):
            self.assertEqual([name for name, _ in explore.load_base(self.c, sid + "/base1", ["u2"]).twins], ["base2"], sid)
            self.assertEqual(explore.load_base(self.c, sid + "/knob", ["u2"]).twins, [], sid)

    def test_a_series_or_an_arm_that_is_not_there_is_refused_with_its_path(self):
        with self.assertRaisesRegex(explore.ExploreError, "no series nope"):
            explore.load_base(self.c, "nope/A1", ["u2"])
        with self.assertRaisesRegex(explore.ExploreError, "no arm s1/Z9"):
            explore.load_base(self.c, "s1/Z9", ["u2"])

    def test_a_series_that_was_never_run_has_no_frozen_rules_and_is_refused(self):
        os.unlink(os.path.join(self.c.dir, "series", "s1", "RULES.lock"))
        with self.assertRaisesRegex(explore.ExploreError, "frozen rules"):
            explore.load_base(self.c, "s1/A1", ["u2"])

    def test_an_arm_that_failed_is_no_base(self):
        self.write_arm("s1", made_up("A1", {"u2": around(78)}, failed="engine did not start", model_id=self.model_id))
        with self.assertRaisesRegex(explore.ExploreError, "failed: engine did not start"):
            explore.load_base(self.c, "s1/A1", ["u2"])

    def test_an_arm_off_a_card_with_room_is_no_base_and_no_twin(self):
        """Beside a base that where a buffer went slowed down every arm would read better."""
        self.write_arm("s1", made_up("A1", {"u2": around(60)}, model_id=self.model_id, engine_memory=OFF_CARD))
        with self.assertRaisesRegex(explore.ExploreError, re.escape("the base s1/A1 was %s: it measured nothing to be compared with" % OFF_CARD_SAYS)):
            explore.load_base(self.c, "s1/A1", ["u2"])
        base = explore.load_base(self.c, "s1/A2", ["u2"])
        self.assertEqual((base.twins, base.notes), ([], ["the twin s1/A1 was %s: the spread is not taken from it" % OFF_CARD_SAYS]))
        self.write_arm("s1", made_up("A1", {"u2": around(60)}, model_id=self.model_id, engine_memory={**OFF_CARD, "free": OFF_CARD["short"] - 1}))  # a full card: that is the start's own speed
        self.assertEqual([name for name, _ in explore.load_base(self.c, "s1/A2", ["u2"]).twins], ["A1"])

    def test_a_base_whose_workloads_lack_one_asked_for_is_refused_naming_it(self):
        with self.assertRaisesRegex(explore.ExploreError, "w2"):
            explore.load_base(self.c, "s1/A1", ["u2", "w2"])

    def test_a_base_that_ran_on_a_machine_that_was_not_quiet_is_noted(self):
        self.write_arm("s1", made_up("A1", {"u2": around(78)}, model_id=self.model_id, quiet_before={"ok": False, "why": ["cpu busy"]}))
        base = explore.load_base(self.c, "s1/A1", ["u2"])
        self.assertEqual(base.notes, ["the base s1/A1 did not have the machine to itself (cpu busy): its figures may be low"])


    def test_a_base_and_a_twin_that_their_series_called_disturbed_are_noted_with_the_reason(self):
        """What the note read was the arm's own first sample: an arm whose reservation the launcher dropped, or beside which another program held the card, was said to be fine."""
        fsio.write_json(os.path.join(self.c.dir, "series", "s1", "progress.json"),
                        {"finished": ["A1", "B1", "B2", "A2"], "timing": {}, "disturbed": {"A1": {"ok": False, "why": ["the launcher holds no reservation"]}}, "running": None})
        self.write_arm("s1", made_up("A2", {"u2": around(78.5)}, model_id=self.model_id, gpu={"others_ms": 0.0, "other_kfd": [[31000, "ComfyUI"]]}))
        notes = explore.load_base(self.c, "s1/A1", ["u2"]).notes
        self.assertEqual(notes, ["the base s1/A1 did not have the machine to itself (the launcher holds no reservation): its figures may be low",
                                 "the twin s1/A2 did not have the machine to itself (another process held the card while the arm ran: ComfyUI (31000)): its figures may be low"])


class RunBase(BaseTestCase):
    """`explore.run` with the arm's run replaced by a stand-in that writes the record where `arms.run_arm` would."""

    def setUp(self):
        super().setUp()
        self.specs: list = []
        self.rules_given: list = []
        self.result = {"u2": around(85)}
        self.fields: dict = {}
        patch = mock.patch.object(arms, "run_arm", side_effect=self.fake_run_arm)
        patch.start()
        self.addCleanup(patch.stop)
        self.held: list = []
        self.arm_dict = {"model_id": self.model_id, "engine": "llama-vulkan", "options": {"max_context": CONTEXT}, "extra_argv": ["--flag"]}

    def fake_run_arm(self, spec, out_dir, rules_given, config, root="/", note=print, invariants=None, stop=None, **kwargs):
        self.specs.append(spec)
        self.rules_given.append(rules_given)
        arm = made_up(spec.name, self.result, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan", **self.fields)
        arm["requests"], arm["stopped"] = sent(arm["requests"], stop)
        directory = os.path.join(out_dir, spec.name)
        os.makedirs(directory, exist_ok=True)
        fsio.write_json(os.path.join(directory, "arm.json"), arm)
        return arm

    def explore(self, name: str = "t1x", against: str = "s1/A1", workloads: tuple = ("u2",), arm: dict | None = None, **more) -> dict:
        return explore.run(self.c, self.cfg, arm or self.arm_dict, against, list(workloads), name, root=self.root, note=self.notes.append, **more)


class ApartTest(BaseTestCase):
    """`explore.apart`: whether two runs of one arm say how fast it is."""

    def apart(self, first: float, second: float) -> str | None:
        self.write_arm("s1", made_up("A1", {"u2": around(first)}))
        self.write_arm("s1", made_up("A2", {"u2": around(second)}))
        return explore.apart(explore.load_base(self.c, "s1/A1", ["u2"]), ["u2"])

    def test_two_runs_within_two_percent_agree(self):
        self.assertIsNone(self.apart(99.71, 99.34))

    def test_a_run_that_was_slow_is_apart_whichever_it_was(self):
        self.assertEqual(self.apart(93.94, 99.54), "s1/A2 and s1/A1 are the same arm and are apart (u2 +6.0 %)")
        self.assertEqual(self.apart(99.54, 93.94), "s1/A2 and s1/A1 are the same arm and are apart (u2 -5.6 %)")

    def test_an_arm_that_ran_once_says_nothing(self):
        self.assertEqual(explore.apart(explore.load_base(self.c, "sweep/only", ["u2"]), ["u2"]), "sweep/only ran once")


class RunTest(RunBase):
    def test_it_writes_the_two_files_and_the_arm_into_the_explore_directory_and_nothing_into_the_series(self):
        before = self.series_listing()
        found = self.explore()
        self.assertEqual(self.series_listing(), before)
        self.assertEqual(sorted(os.listdir(self.explore_dir())), ["EXPLORE.json", "EXPLORE.md", "arm.json"])
        with open(os.path.join(self.explore_dir(), "EXPLORE.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), json.loads(json.dumps(found)))
        self.assertEqual(found["says"], "better")
        self.assertEqual(found["cells"]["u2"]["says"], "better")
        self.assertEqual((found["name"], found["against"], found["twins"], found["workloads"]), ("t1x", "s1/A1", ["s1/A2"], ["u2"]))
        self.assertIsNone(found["failed"])

    def test_the_arm_runs_under_the_name_the_workloads_and_the_rules_the_base_series_froze(self):
        self.explore(workloads=("u2",))
        spec = self.specs[0]
        self.assertEqual((spec.name, spec.workloads, spec.extra_argv, spec.model_id), ("t1x", ["u2"], ["--flag"], self.model_id))
        self.assertEqual((self.rules_given[0]["runs"], self.rules_given[0]["warmup"]), (3, 0))

    def test_the_workloads_of_the_arm_file_are_replaced_by_the_asked_ones(self):
        self.explore(arm={**self.arm_dict, "workloads": ["w4", "u5"]})
        self.assertEqual(self.specs[0].workloads, ["u2"])

    def test_the_markdown_is_a_table_that_says_it_judges_nothing(self):
        self.explore()
        with open(os.path.join(self.explore_dir(), "EXPLORE.md"), encoding="utf-8") as stream:
            text = stream.read()
        for words in ("t1x", "s1/A1", "u2", "better", "85.00", "78.00", "twin A2", "no verdict", "A-B-B-A"):
            self.assertIn(words, text)

    def test_in_the_hold_of_its_caller_it_asks_for_nothing_and_needs_no_intake(self):
        self.c.state["phases"]["intake"]["status"] = "pending"
        with self.assertRaisesRegex(explore.ExploreError, "intake is pending"):
            self.explore()
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            self.assertEqual(self.explore(held=True)["says"], "better")

    def test_a_reservation_of_the_caller_that_was_dropped_runs_no_arm(self):
        gone = launcher.LauncherError(409, "reservation_lost", "gone")
        with mock.patch.object(launcher, "check_held", side_effect=gone), self.assertRaises(launcher.LauncherError):
            self.explore(held=True)
        self.assertEqual(self.specs, [])

    def test_the_gpu_is_held_while_the_arm_runs_and_the_exploration_is_journaled(self):
        with mock.patch.object(series, "gpu_hold", wraps=series.gpu_hold) as hold:
            self.explore()
        self.assertEqual(hold.call_count, 1)
        self.assertIn("explore t1x", hold.call_args.args[2])
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as stream:
            journal = stream.read()
        self.assertIn("explore", journal)
        self.assertIn("t1x", journal)

    def test_a_worse_arm_says_worse(self):
        self.result = {"u2": around(70)}
        self.assertEqual(self.explore()["says"], "worse")

    def test_an_arm_inside_the_spread_says_unclear(self):
        self.result = {"u2": around(78.7)}
        self.assertEqual(self.explore()["says"], "unclear")

    def test_a_base_of_one_arm_gives_its_spread_and_says_which_was_used(self):
        found = self.explore(against="sweep/only")
        self.assertEqual(found["twins"], [])
        self.assertTrue(found["cells"]["u2"]["spread_source"].startswith("2 % of its median"), found["cells"]["u2"]["spread_source"])

    def test_a_name_that_is_done_is_not_run_again_and_takes_no_hold(self):
        first = self.explore()
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            again = self.explore()
        self.assertEqual(again, first)
        self.assertEqual(len(self.specs), 1)
        self.assertTrue(any("done before" in note for note in self.notes), self.notes)

    def test_a_result_that_another_job_wrote_while_this_one_waited_for_the_gpu_is_not_written_over(self):
        """The same command given twice: `explore` takes it while the first job waits between the two runs of a disturbed arm, when the directory of the name holds `disturbed/` alone."""
        real, first = series.gpu_hold, []

        @contextlib.contextmanager
        def behind_the_other(*args, **kwargs):
            if not first:
                with mock.patch.object(series, "gpu_hold", real):
                    first.append(self.explore())
            with real(*args, **kwargs) as rid:
                yield rid

        with mock.patch.object(series, "gpu_hold", behind_the_other):
            again = self.explore()
        self.assertEqual((again, len(self.specs)), (first[0], 1))
        self.assertTrue(any("done by another job" in note for note in self.notes), self.notes)

    def test_an_arm_that_has_its_record_and_no_judgement_is_judged_without_running_again(self):
        os.makedirs(self.explore_dir())
        fsio.write_json(os.path.join(self.explore_dir(), "arm.json"), made_up("t1x", self.result, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan"))
        found = self.explore()
        self.assertEqual((found["says"], self.specs), ("better", []))

    def test_an_arm_that_failed_says_unclear_with_its_reason_and_keeps_its_files(self):
        self.fields = {"failed": "engine exited before it was ready: unknown flag --flag"}
        found = self.explore()
        self.assertEqual((found["says"], found["cells"]), ("unclear", {}))
        self.assertIn("unknown flag", found["failed"])
        self.assertTrue(os.path.exists(os.path.join(self.explore_dir(), "EXPLORE.json")))

    def test_figures_of_another_engine_binary_are_not_compared(self):
        self.fields = {"binary_sha256": "rebuilt"}
        found = self.explore()
        self.assertEqual((found["says"], found["cells"]), ("unclear", {}))
        self.assertEqual(len(found["incomparable"]), 1)
        self.assertIn("binary", found["incomparable"][0])

    def test_a_variant_may_have_another_binary_and_is_noted(self):
        self.fields = {"binary_sha256": "variant-build", "variant": "nc-el1"}
        found = self.explore(arm={**self.arm_dict, "variant": "nc-el1"})
        self.assertEqual((found["says"], found["incomparable"]), ("better", []))
        self.assertTrue(any("nc-el1" in note for note in found["notes"]), found["notes"])

    def test_a_change_of_the_clock_limits_since_the_base_ran_withholds_the_word_and_a_base_that_did_not_record_them_is_noted(self):
        """A series gives no word to arms of two machines, and `improve` reads the word of an exploration and not its notes: a round of it that is open while the levers of `scripts/gpu-stability.sh` change (2026-12-20,
        23:38) goes on beside the base that it had."""
        now = {"governor": "performance", "gpu_sclk_max_mhz": 2500, "cpu_max_mhz": 4300.0}
        self.fields, self.result = {"machine_state": now}, {"u2": around(70)}
        self.write_arm("s1", made_up("A1", {"u2": around(78)}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan",
                                     machine_state={**now, "gpu_sclk_max_mhz": 3200, "cpu_max_mhz": 5998.32}))
        found = self.explore()
        self.assertEqual((found["says"], found["cells"]["u2"]["says"]), ("unclear", "worse"), "the figures stay in the record: only the word is withheld")
        self.assertEqual(found["withheld"], "machine regime differs: cpu_max_mhz is 5998.32 in base, 4300.0 in explored; machine regime differs: gpu_sclk_max_mhz is 3200 in base, 2500 in explored")
        self.assertIn("the word is withheld: " + found["withheld"], found["notes"])
        self.write_arm("s1", made_up("A1", {"u2": around(78)}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan"))  # {"governor": ...} alone
        found = self.explore(name="t2x")
        self.assertEqual((found["says"], found["withheld"]), ("worse", None))
        lacks = "the record of s1/A1 does not have these figures of the machine (they were not recorded yet, or the card's link was asleep), so a change of them since then does not show: %s"
        self.assertIn(lacks % "cpu_max_mhz, gpu_sclk_max_mhz", found["notes"])
        self.write_arm("s1", made_up("A1", {"u2": around(78)}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan", machine_state=dict(now)))
        self.assertFalse(any("figures of the machine" in note or "machine regime" in note for note in self.explore(name="t3x")["notes"]))
        self.fields = {"machine_state": {**now, "gpu_link": "16.0 GT/s PCIe x16"}}  # the same code recorded the base, while the card's link slept
        self.assertIn(lacks % "gpu_link", self.explore(name="t4x")["notes"])

    def test_a_machine_that_was_not_quiet_when_the_arm_started_is_unclear(self):
        with mock.patch.object(series, "_wait_for_quiet", return_value={"ok": False, "why": ["cpu busy"]}):
            found = self.explore()
        self.assertEqual(found["says"], "unclear")
        self.assertEqual(found["cells"]["u2"]["says"], "better", "the figures stay in the record: only the word is withheld")
        self.assertTrue(any("not quiet" in note for note in found["notes"]), found["notes"])

    def test_a_reservation_that_was_lost_while_the_arm_ran_is_unclear(self):
        with mock.patch.object(launcher, "confirm", return_value="the launcher holds no reservation"):
            found = self.explore()
        self.assertEqual(found["says"], "unclear")
        self.assertTrue(any("reservation" in note for note in found["notes"]), found["notes"])

    def test_another_process_on_more_than_2_cores_is_noted_in_the_record(self):
        self.fields = {"cpu_others": {"cores_max": 3.5, "process": [9, "cc1plus"], "process_cores": 3.4, "requests": [4, 4], "confined_max": 0.0, "samples": 30}}
        found = self.explore()
        self.assertEqual((found["says"], found["withheld"]), ("better", None))
        self.assertTrue(any("cc1plus" in note for note in found["notes"]), found["notes"])

    # The signs of a machine that was not the arm's alone, as `arms.run_arm` writes them into its own record, and what `withheld` says of each.
    SIGNS = (({"quiet_before": {"ok": False, "why": ["disk 2500 KiB/s, sda 2500 (limit 2048)"]}}, "the machine was not quiet when the arm started ("),
             ({"gpu": {"others_ms": 0.0, "other_kfd": [[31000, "ComfyUI"]]}}, "the arm was disturbed: another process held the card while the arm ran: ComfyUI (31000)"),
             ({"cpu_others": {"cores_max": 21.11, "process": [1220298, "ffmpeg"], "process_cores": 9.88, "requests": [54, 54], "confined_max": 0.0, "samples": 152}},
              "the arm was disturbed: other programs used 21.1 CPU cores while the arm ran, during request 54, the busiest ffmpeg with 9.9 (limit 4)"))

    def test_an_arm_whose_own_record_says_that_the_machine_was_not_its_alone_has_no_word_as_in_a_series(self):
        """The series' wait saw a quiet machine, and the arm's own sample, seconds later, or something that began while it ran, did not: a series marks such an arm DISTURBED, and the exploration said
        `worse` with nothing withheld, which the loop takes for a finding about the cure."""
        for number, (fields, says) in enumerate(self.SIGNS):
            with self.subTest(says):
                self.fields, self.result = fields, {"u2": around(70)}
                found = self.explore(name="d%d" % number)
                self.assertEqual((found["says"], found["cells"]["u2"]["says"]), ("unclear", "worse"))
                self.assertTrue(found["withheld"].startswith(says), found["withheld"])
                self.assertIn("the word is withheld: " + found["withheld"], found["notes"])

    def test_an_exploration_that_was_killed_before_its_judgement_reads_the_signs_from_the_record_of_the_arm(self):
        for number, (fields, says) in enumerate(self.SIGNS):
            with self.subTest(says):
                name = "k%d" % number
                os.makedirs(self.explore_dir(name))
                fsio.write_json(os.path.join(self.explore_dir(name), "arm.json"), {"started": None})
                arms.keep_disturbed(self.explore_dir(name), {"ok": False, "why": ["CPU 3.00 cores (limit 0.5)"], "start": 1.0, "end": 2.0})  # the arm had its second run already
                fsio.write_json(os.path.join(self.explore_dir(name), "arm.json"),
                                made_up(name, self.result, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan", **fields))
                found = self.explore(name=name)
                self.assertEqual((found["says"], self.specs), ("unclear", []))
                self.assertTrue(found["withheld"].startswith(says), found["withheld"])
                self.assertTrue(any("never asked" in note for note in found["notes"]), found["notes"])  # whether the reservation was held to the end cannot be known any more

    def test_an_arm_off_a_card_with_room_has_no_word_and_one_on_a_full_card_has(self):
        self.result = {"u2": around(70)}
        for name, free, says, withheld in (("room", OFF_CARD["free"], "unclear", "the arm was " + OFF_CARD_SAYS), ("full", OFF_CARD["short"] - 1, "worse", None)):
            with self.subTest(name):
                self.fields = {"engine_memory": {**OFF_CARD, "free": free}}
                found = self.explore(name=name)
                self.assertEqual((found["says"], found["cells"]["u2"]["says"], found["withheld"]), (says, "worse", withheld))

    def test_the_limit_on_other_programs_is_the_one_that_the_base_series_froze(self):
        os.remove(os.path.join(self.c.dir, "series", "s1", "RULES.lock"))
        path = os.path.join(self.c.dir, "series", "s1", "RULES.json")
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        data["verdict"]["max_others_cores"] = 32
        fsio.write_json(path, data)
        rules.freeze(path)
        self.fields = self.SIGNS[2][0]
        self.assertEqual(self.explore()["says"], "better")

    def test_a_machine_that_was_not_quiet_and_a_reservation_that_was_lost_are_both_said(self):
        with mock.patch.object(series, "_wait_for_quiet", return_value={"ok": False, "why": ["cpu busy"]}), mock.patch.object(launcher, "confirm", return_value="no such reservation"):
            withheld = self.explore()["withheld"]
        self.assertIn("the machine was not quiet when the arm started", withheld)
        self.assertIn("; the launcher no longer held the GPU reservation when the arm ended: no such reservation", withheld)

    def test_the_context_the_arm_asked_is_checked_before_the_gpu_is_held(self):
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            with self.assertRaisesRegex(explore.ExploreError, "context"):
                self.explore(arm={**self.arm_dict, "options": {"max_context": CONTEXT * 2}})
        self.assertFalse(os.path.exists(self.explore_dir()))

    def test_another_model_is_refused_before_the_gpu_is_held(self):
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            with self.assertRaisesRegex(explore.ExploreError, "model"):
                self.explore(arm={**self.arm_dict, "model_id": "another"})

    def test_a_kv_type_in_the_patch_that_differs_from_the_base_is_refused_before_the_gpu_is_held(self):
        self.write_arm("s1", made_up("A1", {"u2": around(78)}, model_id=self.model_id, options={"max_context": CONTEXT, "kv": "q4_0"}, engine="llama-vulkan"))
        patch = {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            with self.assertRaisesRegex(explore.ExploreError, "K/V"):
                self.explore(arm={**self.arm_dict, "config_patch": patch})

    def test_a_base_arm_whose_workloads_lack_one_is_refused_before_the_gpu_is_held(self):
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            with self.assertRaisesRegex(explore.ExploreError, "w2"):
                self.explore(workloads=("u2", "w2"))

    def test_the_intake_must_be_done(self):
        other = self.second_campaign("m2")
        with self.assertRaisesRegex(explore.ExploreError, "intake is pending"):
            explore.run(other, self.cfg, self.arm_dict, "s1/A1", ["u2"], "t1x", root=self.root, note=self.notes.append)

    def test_a_name_that_is_not_a_directory_name_is_refused(self):
        for name in ("a b", "../x", ".x", "a/b", ""):
            with self.subTest(name), self.assertRaises(arms.ArmError):
                self.explore(name=name)

    def test_the_model_that_drives_the_command_is_refused_when_it_is_the_campaigns_own(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.own_id()}):
            with self.assertRaises(handoff.HandoffError):
                self.explore()
        self.assertEqual(self.specs, [])


class StopTest(RunBase):
    """An exploration that `far_worse` ends: what `explore.run` gives the arm, and what its files say of the workloads that were not run."""

    WHY = "u2 is 8.6 % under the base's lowest arm (61.90 tok/s against 67.70), more than 6 %: the exploration can no longer be better"

    def setUp(self):
        super().setUp()
        for name, centre in (("A1", 67.7), ("A2", 67.8)):
            self.write_arm("s1", self.arm_of(name, {"u2": around(centre, count=10), "u5": around(87, count=10), "w2": around(100, count=3)}))
        self.result = {"u2": around(61.9, count=10), "u5": around(95, count=10), "w2": around(110, count=3)}

    def arm_of(self, name: str, speeds: dict, **fields) -> dict:
        return made_up(name, speeds, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan", **fields)

    def explore(self, name: str = "t1x", workloads: tuple = ("u2", "u5", "w2"), **kwargs) -> dict:
        return super().explore(name=name, workloads=workloads, **kwargs)

    def on_disk(self, file: str, name: str = "t1x"):
        with open(os.path.join(self.explore_dir(name), file), encoding="utf-8") as stream:
            return json.load(stream) if file.endswith(".json") else stream.read()

    def test_the_arm_is_stopped_and_the_files_say_what_was_not_run(self):
        found = self.explore()
        self.assertEqual((found["says"], found["stopped"], found["failed"], found["withheld"]), ("worse", self.WHY, None, None))
        self.assertEqual([record["workload"] for record in self.on_disk("arm.json")["requests"]], ["u2"] * 10)
        self.assertEqual([found["cells"][workload] for workload in ("u5", "w2")], [{"says": "unclear", "why": "not run: " + self.WHY, "requests": {}}] * 2)
        self.assertEqual(self.on_disk("EXPLORE.json"), found)
        text = self.on_disk("EXPLORE.md")
        self.assertIn("**t1x: worse.** The arm was stopped: %s." % self.WHY, text)
        self.assertIn("| w2 | - | - | - | - | unclear: not run: %s |" % self.WHY, text)
        lines = explore.describe(found, "/f")
        self.assertIn("  the arm was stopped: " + self.WHY, lines)
        self.assertIn("  u5: unclear: not run: " + self.WHY, lines)

    def test_an_arm_that_ran_whole_has_a_null(self):
        self.result["u2"] = around(68, count=10)
        found = self.explore()
        self.assertEqual((found["stopped"], found["says"], len(self.on_disk("arm.json")["requests"])), (None, "better", 23))
        self.assertNotIn("stopped", self.on_disk("EXPLORE.md"))
        self.assertFalse([line for line in explore.describe(found, "/f") if "stopped" in line])

    def test_a_whole_one_runs_to_its_end_whatever_its_speed(self):
        """`improve` starts its base so when it asks whether the card still computes: an arm that is slow today has to show all of its answers."""
        found = self.explore(whole=True)
        self.assertEqual((found["stopped"], found["cells"]["u2"]["says"], found["cells"]["u5"]["says"]), (None, "worse", "better"))
        self.assertEqual(len(self.on_disk("arm.json")["requests"]), 23)

    def test_a_workload_alone_has_nothing_to_stop(self):
        self.result = {"u2": around(61.9, count=10)}
        found = self.explore(workloads=("u2",))
        self.assertEqual((found["says"], found["stopped"]), ("worse", None))

    def test_the_requests_of_a_workload_are_those_of_the_rules_that_the_base_froze(self):
        """`w2` is one prompt asked `runs` times after `warmup` requests that are not timed: with 3 and 0 it is whole after 3 requests, with 2 and 2 after 4."""
        self.result = {"w2": around(80, count=4), "u5": around(95, count=10)}
        for name, changed, whole in (("t1x", {}, 3), ("t2x", {"runs": 2, "warmup": 2}, 4)):
            with self.subTest(name):
                self.freeze_again(**changed)
                self.assertTrue(self.explore(name=name, workloads=("w2", "u5"))["stopped"].startswith("w2 is "))
                self.assertEqual(len(self.on_disk("arm.json", name)["requests"]), whole)

    def freeze_again(self, **changed) -> None:
        path = os.path.join(self.c.dir, "series", "s1", "RULES.json")
        os.remove(os.path.join(self.c.dir, "series", "s1", "RULES.lock"))
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        fsio.write_json(path, {**data, **changed})
        rules.freeze(path)

    def test_a_stopped_arm_that_was_not_judged_before_the_job_died_is_judged_from_its_record(self):
        whole = self.explore()
        os.remove(os.path.join(self.explore_dir(), "EXPLORE.json"))
        again = self.explore()
        self.assertEqual(len(self.specs), 1)
        self.assertEqual({key: again[key] for key in ("says", "stopped", "cells")}, {key: whole[key] for key in ("says", "stopped", "cells")})

    def test_an_arm_that_failed_or_was_not_run_has_a_null(self):
        self.fields = {"failed": "memory guard stopped the engine (mem_available)"}  # the guard ended the engine as the last request of the workload did the requests
        found = self.explore()
        self.assertEqual((self.on_disk("arm.json")["stopped"], found["stopped"], found["cells"]), (self.WHY, None, {}))
        self.fields = {}
        with mock.patch.object(same, "verify", side_effect=same.SameError("the engine did not start")):
            self.assertIsNone(self.explore(name="t2x")["stopped"])

    def test_a_stopped_arm_that_the_machine_disturbed_has_no_word_as_ever(self):
        self.fields = {"gpu": {"others_ms": 0.0, "other_kfd": [[31000, "ComfyUI"]]}}
        found = self.explore()
        self.assertEqual((found["says"], found["stopped"], found["cells"]["u2"]["says"]), ("unclear", self.WHY, "worse"))
        self.assertTrue(found["withheld"].startswith("the arm was disturbed: another process held the card"), found["withheld"])


class EffortTest(RunBase):
    """An exploration on the brain's requests. Their sessions asked for the effort `max`, which is `xhigh` in the words of the model's chat template: a base that was asked for `max`, before the template was read so, did
    other work than an arm does now."""

    MODEL_METADATA = {"tokenizer.chat_template": fixtures.chat_template("muse-glimmer")}

    def setUp(self):
        super().setUp()
        body = json.dumps({"model": "brain", "output_config": {"effort": "max"}, "messages": [{"role": "user", "content": "Write the function."}]})
        os.makedirs(workloads.frozen_dir("cc"))
        for name, text in (("01.json", body), ("SHA256SUMS", "%s  01.json\n" % hashlib.sha256(body.encode("utf-8")).hexdigest())):
            fsio.write_text(os.path.join(workloads.frozen_dir("cc"), name), text)
        self.make_series("s2", "sweep", {}, ["only"], [])
        self.result = {"cc": around(85)}

    def asked(self, name: str, speed: float, word: str) -> dict:
        """The record of an arm whose requests asked for that word."""
        arm = made_up(name, {"cc": around(speed)}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan")
        for record in arm["requests"]:
            record["effort"] = word
        return arm

    def explore(self, **kwargs) -> dict:
        return super().explore(against="s2/only", workloads=("cc",), **kwargs)

    def test_a_base_that_was_asked_for_another_effort_is_refused_before_the_gpu_is_held(self):
        self.write_arm("s2", self.asked("only", 78, "max"))
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            with self.assertRaisesRegex(explore.ExploreError, "^the arm cannot be compared with s2/only: effort: the base was asked for max and the arm for xhigh$"):
                self.explore()
        self.assertFalse(os.path.exists(self.explore_dir()))
        self.write_arm("s2", self.asked("only", 78, "xhigh"))
        self.assertEqual(self.explore()["says"], "better")

    def test_the_command_refuses_it_with_no_job(self):
        self.write_arm("s2", self.asked("only", 78, "max"))
        with mock.patch.object(jobs, "submit", side_effect=AssertionError("a job was submitted")):
            found = self.cli("explore", "t1", self.arm_file, "--against", "s2/only", "--workloads", "cc", "--name", "t1x", "--root", self.root)
        self.assertEqual(found, (1, "", "overgear: the arm cannot be compared with s2/only: effort: the base was asked for max and the arm for xhigh\n"))

    def test_an_arm_that_ran_before_the_words_changed_is_judged_by_the_word_that_it_sent(self):
        """The arm of a job that was killed before its judgement, and then the finished exploration, which is read again: both were asked for what the base was, and no arm runs."""
        self.write_arm("s2", self.asked("only", 78, "max"))
        os.makedirs(self.explore_dir())
        fsio.write_json(os.path.join(self.explore_dir(), "arm.json"), self.asked("t1x", 85, "max"))
        found = self.explore()
        self.assertEqual((found["says"], found["incomparable"], self.specs), ("better", [], []))
        self.assertEqual(self.explore(), found)


class CardTest(RunBase):
    """The finding og-loop-4: a card that is not free is the machine's fault, which the loop waits for and tries again (`improve.MACHINE_FAULTS`), and no finding about the arm; and the engine that a killed
    exploration left on the card is stopped by the next one."""

    def test_a_card_that_is_not_free_is_an_error_of_the_machine_and_leaves_no_record_of_the_arm(self):
        self.write_vram(20_100_000_000)
        with self.assertRaisesRegex(series.SeriesError, r"card not free after 0\.3 s: 20\.10 GB"):
            self.explore()
        self.assertEqual(self.specs, [])
        self.assertFalse(os.path.exists(os.path.join(self.explore_dir(), "EXPLORE.json")))
        self.write_vram(700_000_000)
        self.assertEqual(self.explore()["says"], "better")  # the same name, once the card is free

    def test_a_card_that_was_taken_while_the_machine_was_waited_for_is_one_too(self):
        with mock.patch.object(series, "_wait_for_quiet", side_effect=lambda *args: self.write_vram(9_000_000_000)):
            with self.assertRaisesRegex(series.SeriesError, r"card not free after 0\.3 s: 9\.00 GB"):
                self.explore()
        self.assertEqual(self.specs, [])

    def test_a_card_that_was_taken_and_given_back_is_followed_by_another_wait_for_a_quiet_machine(self):
        """What made the machine loud was the program that took the card: with it gone, the word of the exploration was withheld for a noise that its arm did not run beside."""
        samples = [{"ok": False, "why": ["CPU 3.00 cores (limit 0.5)"]}, None]

        def quiet(root, name, note):
            sample = samples.pop(0)
            if sample:
                self.write_vram(9_000_000_000)
            return sample

        def note(text):
            self.notes.append(text)
            if "waiting for the card" in text:
                self.write_vram(700_000_000)

        with mock.patch.object(series, "_wait_for_quiet", quiet):
            found = explore.run(self.c, self.cfg, self.arm_dict, "s1/A1", ["u2"], "t1x", root=self.root, note=note)
        self.assertEqual((found["says"], found["withheld"], samples, len(self.specs)), ("better", None, [], 1))
        self.assertIn("arm t1x: another program took the card while a quiet machine was waited for: it has given it back, and a quiet machine is waited for again", self.notes)

    def test_a_card_that_the_arm_itself_finds_taken_leaves_no_record_either(self):
        """`arms.run_arm` looks at the card once more right before its engine starts."""
        with mock.patch.object(arms, "run_arm", side_effect=gate.GateError("card not free after 300 s: 9.00 GB of VRAM in use")), self.assertRaises(gate.GateError):
            self.explore()
        self.assertFalse(os.path.exists(os.path.join(self.explore_dir(), "EXPLORE.json")))
        self.assertEqual(self.explore()["says"], "better")  # the same name, once the card is free

    def running(self, name: str = "t1x") -> str:
        return os.path.join(self.explore_dir(name), explore.RUNNING)

    def test_the_engine_is_named_beside_the_arm_while_it_runs_and_forgotten_when_it_is_gone(self):
        named = []

        def run_arm(spec, *args, on_start=None, **kwargs):
            os.makedirs(self.explore_dir())  # as the real one does before it starts the engine
            engine = self.spawn()
            on_start(engine.pid, gate.start_ticks(engine.pid))
            with open(self.running(), encoding="utf-8") as stream:
                named.append((json.load(stream), engine.pid, gate.start_ticks(engine.pid)))
            engine.kill()
            engine.wait()
            return self.fake_run_arm(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", run_arm):
            self.assertEqual(self.explore()["says"], "better")
        entry, pid, ticks = named[0]
        self.assertEqual(entry, {"arm": "t1x", "pgid": pid, "start_ticks": ticks})
        self.assertFalse(os.path.exists(self.running()))

    def left_behind(self, name: str, ticks_added: int = 0):
        """The engine that an exploration `name` left when its process was killed, and the file that names it."""
        engine = self.spawn()
        os.makedirs(self.explore_dir(name), exist_ok=True)
        fsio.write_json(self.running(name), {"arm": name, "pgid": engine.pid, "start_ticks": gate.start_ticks(engine.pid) + ticks_added})
        return engine

    def test_the_engine_that_a_killed_exploration_left_is_stopped_before_the_card_is_waited_for(self):
        """The loop was killed during `t1x`: its engine holds 20 GB, and the next exploration, of any name, meets it."""
        for name in ("t1x", "t2x"):
            with self.subTest(name):
                engine = self.left_behind("t1x")
                self.write_vram(20_100_000_000)
                real, seen = series.wait_for_card, []

                def wait(root, note):
                    seen.append(gate.group_alive(engine.pid))
                    self.write_vram(700_000_000)  # its memory comes back with it
                    return real(root, note)

                with mock.patch.object(series, "wait_for_card", wait):
                    self.assertEqual(self.explore(name=name)["says"], "better")
                self.assertEqual(seen[0], False)
                self.assertFalse(os.path.exists(self.running()))
                self.assertIn("leftover explore t1x: stopped", self.notes)
                self.assertIn("leftover explore t1x: stopped", self.diario())

    def test_the_vram_of_others_is_read_with_the_engine_that_a_killed_exploration_left_stopped(self):
        """`improve` reads it before it looks for a base: with the leftover still on the card it would wait for a card that nobody gives back."""
        engine = self.left_behind("t0x")
        self.write_vram(20_100_000_000)

        def note(text):
            self.notes.append(text)
            if "leftover explore t0x: stopped" in text:
                self.write_vram(700_000_000)  # its memory comes back with it

        self.assertEqual(explore.vram_of_others(self.c, self.root, note), 700_000_000)
        self.assertFalse(gate.group_alive(engine.pid))

    def test_the_vram_of_others_is_what_the_card_holds_once_an_engine_that_ended_has_given_its_own_back(self):
        """The first figure under `gate.FREE_VRAM_BYTES` is not that of other programs: the launcher's engine was stopped for the hold a moment ago."""
        given_back = [20_000_000_000, 1_400_000_000, 1_100_000_000, 600_000_000, 28_311_552, 28_311_552]
        with mock.patch.object(gate, "card", side_effect=lambda root: {"card": "card1", "vram_used": given_back.pop(0), "gtt_used": 0}):
            self.assertEqual(explore.vram_of_others(self.c, self.root, self.notes.append), 28_311_552)
        self.assertEqual(given_back, [])

    def test_a_process_that_only_has_the_same_id_is_left_alone(self):
        engine = self.left_behind("t0x", ticks_added=1)
        self.explore()
        self.assertTrue(gate.group_alive(engine.pid))
        self.assertIn("leftover explore t0x: not ours", self.notes)
        self.assertFalse(os.path.exists(self.running("t0x")))

    def test_the_engine_of_an_exploration_that_still_runs_is_not_touched_by_one_that_waits_for_the_gpu(self):
        """What is named is a leftover only for whoever holds the GPU: the one that runs an engine holds it."""
        engine, held = self.left_behind("t0x"), []
        real = gate.gpu_lock

        def lock(*args, **kwargs):
            held.append(gate.group_alive(engine.pid))
            return real(*args, **kwargs)

        with mock.patch.object(gate, "gpu_lock", lock):
            self.explore()
        self.assertEqual(held, [True])  # alive until the lock was taken, stopped after
        self.assertFalse(gate.group_alive(engine.pid))


class RepeatTest(RunBase):
    """The word of an exploration whose arm was disturbed is withheld, and the loop asks the same question again in a later round: the arm is run again at once, one time, as that of a series is
    (`series.run_again`), and the second run is the exploration's."""

    BURST, SAYS = RunTest.SIGNS[2]
    SAYS = SAYS.partition(": ")[2]

    def setUp(self):
        super().setUp()
        self.runs = [({"u2": around(40)}, self.BURST), ({"u2": around(85)}, {})]  # the speeds and the fields of the record of each run

    def fake_run_arm(self, *args, **kwargs):
        self.result, self.fields = self.runs.pop(0)
        return super().fake_run_arm(*args, **kwargs)

    def on_disk(self, *parts: str) -> dict:
        with open(os.path.join(self.explore_dir(), *parts), encoding="utf-8") as stream:
            return json.load(stream)

    def test_an_exploration_repeats_its_disturbed_arm(self):
        with mock.patch.object(series, "gpu_hold", wraps=series.gpu_hold) as hold, mock.patch.object(same, "verify", wraps=same.verify) as verify:
            found = self.explore()
        self.assertEqual((len(self.specs), hold.call_count, verify.call_count), (2, 1, 1))  # in the same hold, and its engine was checked once
        self.assertEqual((found["says"], found["withheld"], found["cells"]["u2"]["median"]), ("better", None, 85.0))
        self.assertEqual((found["repeated"]["kept"], found["repeated"]["why"]), ("disturbed", [self.SAYS]))
        self.assertEqual([self.on_disk(*where, "arm.json")["summary"]["u2"]["median"] for where in (("disturbed",), ())], [40.0, 85.0])
        self.assertEqual(sorted(os.listdir(self.explore_dir())), ["EXPLORE.json", "EXPLORE.md", "arm.json", "disturbed"])
        said = "the arm was run again, because its first run was disturbed: %s; that run is kept in disturbed, and no figure here is of it" % self.SAYS
        self.assertIn(said, found["notes"])
        with open(os.path.join(self.explore_dir(), "EXPLORE.md"), encoding="utf-8") as stream:
            self.assertIn("- " + said, stream.read())
        self.assertIn("  note: " + said, explore.describe(found, "/f"))
        self.assertIn("arm t1x: DISTURBED: %s: it is run again, once; the run that was disturbed is kept in %s" % (self.SAYS, os.path.join(self.explore_dir(), "disturbed")), self.notes)

    def test_an_arm_that_ran_once_has_a_null(self):
        self.runs = [({"u2": around(85)}, {})]
        found = self.explore()
        self.assertEqual((found["says"], found["repeated"]), ("better", None))

    def test_a_second_disturbance_withholds_the_word_as_today(self):
        self.runs = [({"u2": around(40)}, self.BURST), ({"u2": around(85)}, self.BURST)]
        found = self.explore()
        self.assertEqual((len(self.specs), found["says"], found["withheld"]), (2, "unclear", "the arm was disturbed: " + self.SAYS))
        self.assertEqual((found["cells"]["u2"]["median"], found["repeated"]["why"]), (85.0, [self.SAYS]))

    def test_the_rule_is_that_of_the_base_series(self):
        path = os.path.join(self.c.dir, "series", "s1", "RULES.json")
        os.remove(os.path.join(self.c.dir, "series", "s1", "RULES.lock"))
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        fsio.write_json(path, {**data, "repeat_disturbed": 0})
        rules.freeze(path)
        found = self.explore()
        self.assertEqual((len(self.specs), found["says"], found["withheld"], found["repeated"]), (1, "unclear", "the arm was disturbed: " + self.SAYS, None))

    def test_an_arm_that_failed_is_not_run_again(self):
        self.runs = [({"u2": around(40)}, {**self.BURST, "failed": "memory guard stopped the engine (mem_available)"})]
        found = self.explore()
        self.assertEqual((len(self.specs), found["repeated"], os.listdir(self.explore_dir()).count("disturbed")), (1, None, 0))

    def test_a_reservation_that_was_lost_while_the_arm_ran_has_it_run_again_in_a_new_hold(self):
        self.runs[0] = ({"u2": around(40)}, {})
        with mock.patch.object(series, "gpu_hold", wraps=series.gpu_hold) as hold, mock.patch.object(launcher, "confirm", side_effect=["the launcher holds no reservation", None]):
            found = self.explore()
        self.assertEqual((len(self.specs), hold.call_count, found["says"], found["withheld"]), (2, 2, "better", None))
        self.assertEqual(found["repeated"]["why"], ["the launcher holds no reservation"])

    def test_an_exploration_that_was_killed_around_the_repeat_makes_it_once(self):
        """Killed before the first run was put aside, before the last of its files was, during the second and after it: the arm has two runs in all, and the kept one is the first."""
        real, runs, rename = self.fake_run_arm, list(self.runs), os.rename

        def killed_before_the_record_is_moved(source, target):
            if os.path.basename(source) == "arm.json":
                raise KeyboardInterrupt
            return rename(source, target)

        def killed_in_the_second(*args, **kwargs):
            if len(self.runs) == 1:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        for name, cut in (("k0", mock.patch.object(arms, "keep_disturbed", side_effect=KeyboardInterrupt)), ("k1", mock.patch.object(os, "rename", killed_before_the_record_is_moved)),
                          ("k2", mock.patch.object(arms, "run_arm", killed_in_the_second)), ("k3", mock.patch.object(explore, "_judged", side_effect=KeyboardInterrupt))):
            with self.subTest(name):
                self.runs, self.specs = list(runs), []
                with cut, self.assertRaises(KeyboardInterrupt):
                    self.explore(name=name)
                found = self.explore(name=name)
                self.assertEqual((len(self.specs), self.runs, found["says"], found["repeated"]["why"]), (2, [], "better", [self.SAYS]))
                with open(os.path.join(self.explore_dir(name), "disturbed", "arm.json"), encoding="utf-8") as stream:
                    self.assertEqual(json.load(stream)["summary"]["u2"]["median"], 40.0)
                self.assertEqual(arms.kept_disturbed(self.explore_dir(name))["asked"]["against"], "s1/A1")  # whichever of the two put it aside: `submit` knows the run by it

    def test_an_arm_that_is_refused_when_the_exploration_goes_on_is_not_said_to_have_run_again(self):
        """It was stopped before the second run, and the check of the engine, which comes before a run, fails now: the record has no figure of either run."""
        with mock.patch.object(series, "wait_for_card", side_effect=[None, None, series.SeriesError("card not free after 300 s")]), self.assertRaises(series.SeriesError):
            self.explore()
        self.assertEqual((len(self.specs), os.listdir(self.explore_dir())), (1, ["disturbed"]))
        with mock.patch.object(same, "verify", side_effect=same.SameError("the engine did not start")):
            found = self.explore()
        self.assertEqual((len(self.specs), found["says"], found["repeated"]), (1, "unclear", None))
        self.assertIn("the engine did not start", found["failed"])
        self.assertFalse([note for note in found["notes"] if "run again" in note])

    def test_an_engine_that_could_not_be_stopped_stays_named_where_the_next_exploration_looks(self):
        """The stop of the first run's engine did not end it: the repeat finds the card taken, which is the machine's error, and the exploration that is called next stops the engine and goes on."""
        engine = self.spawn()

        def run_arm(spec, *args, on_start=None, **kwargs):
            if not self.specs:
                os.makedirs(self.explore_dir())
                on_start(engine.pid, gate.start_ticks(engine.pid))
                self.write_vram(20_100_000_000)
            return self.fake_run_arm(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", run_arm), self.assertRaisesRegex(series.SeriesError, "card not free"):
            self.explore()
        self.assertTrue(gate.group_alive(engine.pid) and os.path.exists(os.path.join(self.explore_dir(), explore.RUNNING)))
        self.write_vram(700_000_000)
        self.assertEqual(self.explore()["says"], "better")
        self.assertFalse(gate.group_alive(engine.pid))


class AnswersTest(RunBase):
    """A speed counts only when the answers are still the model's (`overgear.answers`): the explored arm's answers are looked at beside the base's and its twin's. On 2026-12-19 `nc-fu1` read +24 %
    on prose with six of 20 answers that ended early where the base's did not; an exploration says `unclear` for it, with the sentence, and keeps the figures."""

    GOOD = [256, 256, 256, 256, 200, 256, 256, 256, 256, 256]
    SIX = [150, 100, 100, 256, 200, 100, 100, 256, 100, 256]  # six prompts that ended early here and not in the base; the fifth ends early in both

    def setUp(self):
        super().setUp()
        for name, centre in (("A1", 78), ("A2", 78.5), ("B1", 80), ("B2", 80.5)):  # the base's arms again, with ten prompts and their answers
            self.write_arm("s1", self.arm_of(name, around(centre, count=10), self.GOOD))
        self.result = {"u2": around(85, count=10)}
        self.tokens = list(self.GOOD)
        self.engine: dict = {}  # what the engine's log said of each request

    def arm_of(self, name: str, speeds: list, tokens: list, **fields) -> dict:
        arm = made_up(name, {"u2": speeds}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan", **fields)
        for request, count in zip(arm["requests"], tokens):
            request["completion_tokens"] = count
        return arm

    def fake_run_arm(self, spec, out_dir, rules_given, config, **kwargs):
        arm = super().fake_run_arm(spec, out_dir, rules_given, config, **kwargs)
        for request, count in zip(arm["requests"], self.tokens):
            request.update(completion_tokens=count, engine=dict(self.engine))
        fsio.write_json(os.path.join(out_dir, spec.name, "arm.json"), arm)
        return arm

    def test_answers_that_are_the_models_leave_the_word_alone_and_the_record_says_what_was_looked_at(self):
        found = self.explore()
        self.assertEqual((found["says"], found["withheld"]), ("better", None))
        self.assertEqual(found["answers"]["says"], None)
        self.assertEqual([(pair["old"], pair["new"], pair["units"], pair["new_only"], pair["old_only"]) for pair in found["answers"]["pairs"]],
                         [("s1/A1", "t1x", 10, 0, 0), ("s1/A2", "t1x", 10, 0, 0)])  # the base and its twin

    def test_an_arm_whose_answers_ended_early_is_unclear_in_every_cell_with_the_sentence_and_its_figures(self):
        self.tokens = self.SIX
        found = self.explore()
        sentence = found["answers"]["says"]
        self.assertTrue(sentence.startswith("6 of 10 answers ended before the token limit more often in t1x than in s1/A1 (0 more often in s1/A1; sign test p 0.031): "), sentence)
        self.assertTrue(sentence.endswith("the engine may no longer compute the model; run its numerics before any speed counts (1 more pair of arms says the same)"), sentence)
        self.assertEqual((found["says"], found["withheld"]), ("unclear", sentence))
        self.assertEqual((found["cells"]["u2"]["says"], found["cells"]["u2"]["why"]), ("unclear", sentence))
        self.assertAlmostEqual(found["cells"]["u2"]["median"], 85.0, delta=0.6)  # the figures stay: only the word is withheld
        self.assertIn("the word is withheld: " + sentence, found["notes"])
        with open(os.path.join(self.explore_dir(), "EXPLORE.md"), encoding="utf-8") as stream:
            self.assertIn(sentence, stream.read())

    def test_the_sentence_and_another_reason_are_both_said(self):
        self.tokens = self.SIX
        with mock.patch.object(series, "_wait_for_quiet", return_value={"ok": False, "why": ["cpu busy"]}):
            found = self.explore()
        self.assertTrue(found["withheld"].startswith("6 of 10 answers ended"), found["withheld"])
        self.assertIn("; the machine was not quiet when the arm started", found["withheld"])

    def test_the_arms_of_the_base_are_compared_one_by_one_so_a_twin_cannot_hide_the_arm(self):
        self.write_arm("s1", self.arm_of("A2", around(78.5, count=10), self.SIX))  # the twin is the one that ended early; the explored arm is as the base
        found = self.explore()
        self.assertEqual([pair["fires"] for pair in found["answers"]["pairs"]], [False, True])
        self.assertIn("more often in s1/A2 than in t1x", found["answers"]["says"])
        self.assertEqual(found["says"], "unclear")

    def test_an_arm_of_another_sampling_is_not_compared_and_the_note_says_so(self):
        self.tokens = self.SIX
        self.fields = {"sampled": True}
        found = self.explore()
        self.assertEqual(found["says"], "better")
        self.assertEqual(found["answers"]["pairs"], [])
        self.assertIn("answers not compared: s1/A1 ran greedy and t1x sampled: their answers are not of one question", found["notes"])

    def two_workloads(self) -> None:
        """The base's arms with `w2` after `u2`, and nine drafts of ten accepted."""
        self.engine = {"draft_accepted": 180, "draft_generated": 200}
        for name, centre in (("A1", 78), ("A2", 78.5)):
            arm = made_up(name, {"u2": around(centre, count=10), "w2": around(100, count=3)}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan")
            for record, count in zip(arm["requests"], self.GOOD + [256] * 3):
                record.update(completion_tokens=count, engine=dict(self.engine))
            self.write_arm("s1", arm)

    def test_a_stopped_arm_whose_answers_ended_early_has_its_word_withheld(self):
        self.two_workloads()
        self.result, self.tokens = {"u2": around(65, count=10), "w2": around(100, count=3)}, self.SIX
        found = self.explore(workloads=("u2", "w2"))
        sentence = found["answers"]["says"]
        self.assertTrue(sentence.startswith("6 of 10 answers ended before the token limit more often in t1x than in s1/A1"), sentence)
        self.assertEqual((found["says"], found["withheld"], found["stopped"][:5]), ("unclear", sentence, "u2 is"))
        self.assertEqual((found["cells"]["u2"]["says"], found["cells"]["u2"]["why"]), ("unclear", sentence))
        self.assertEqual(found["cells"]["w2"]["why"], "not run: " + found["stopped"])

    def test_the_drafts_of_a_stopped_arm_are_not_compared(self):
        """What a stop costs: the drafts are compared only between arms that were asked the same workloads."""
        self.two_workloads()
        self.engine = {"draft_accepted": 100, "draft_generated": 200}  # half of them, on the same start: the sign of an engine that may not compute the model
        self.tokens = self.GOOD + [256] * 3
        for name, speed, stopped in (("t1x", 79.0, False), ("t2x", 65.0, True)):
            with self.subTest(name):
                self.result = {"u2": around(speed, count=10), "w2": around(100, count=3)}
                found = self.explore(name=name, workloads=("u2", "w2"))
                self.assertEqual((found["stopped"] is not None, found["says"], bool(found["withheld"])), (stopped, "worse" if stopped else "unclear", not stopped))
                self.assertEqual([pair["acceptance"] is None for pair in found["answers"]["pairs"]], [stopped, stopped])

    def test_an_arm_that_failed_or_that_was_not_compared_has_no_look(self):
        self.fields = {"failed": "engine exited before it was ready"}
        self.assertIsNone(self.explore()["answers"])
        self.fields = {"binary_sha256": "rebuilt"}
        self.assertIsNone(self.explore(name="t2x")["answers"])

    def test_the_limits_are_those_that_the_base_series_froze(self):
        self.tokens = self.SIX
        path = os.path.join(self.c.dir, "series", "s1", "RULES.json")
        os.remove(os.path.join(self.c.dir, "series", "s1", "RULES.lock"))
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        data["answers"]["max_p"] = 0.001
        fsio.write_json(path, data)
        rules.freeze(path)
        self.assertEqual(self.explore()["says"], "better")


class CommandTest(RunBase):
    def patch_jobs(self) -> list:
        started = []
        for patch in (mock.patch.object(jobs, "submit", side_effect=lambda dossier, argv: started.append((dossier.state["slug"], list(argv))) or "j1"),
                      mock.patch.object(jobs, "announce", side_effect=lambda dossier, job, command="wait": print("announced %s %s" % (dossier.state["slug"], job)))):
            patch.start()
            self.addCleanup(patch.stop)
        return started

    def command(self, *extra: str, name: str = "t1x", against: str = "s1/A1", workloads: str = "u2") -> tuple:
        return self.cli("explore", "t1", self.arm_file, "--against", against, "--workloads", workloads, "--name", name, "--root", self.root, *extra)

    def test_it_submits_the_job_explore_run_with_everything_it_needs(self):
        started = self.patch_jobs()
        code, out, err = self.command()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(started, [("t1", ["explore-run", "t1", os.path.abspath(self.arm_file), "--against", "s1/A1", "--workloads", "u2", "--name", "t1x"])])
        self.assertIn("announced t1 j1", out)

    def test_the_name_the_base_and_the_workloads_are_required(self):
        started = self.patch_jobs()
        for argv in (("explore", "t1", self.arm_file, "--workloads", "u2", "--name", "t1x"), ("explore", "t1", self.arm_file, "--against", "s1/A1", "--name", "t1x"),
                     ("explore", "t1", self.arm_file, "--against", "s1/A1", "--workloads", "u2")):
            with self.subTest(argv):
                code, _, err = self.cli(*argv, "--root", self.root)
                self.assertEqual(code, 2)
                self.assertRegex(err, r"--(name|against|workloads)")
        self.assertEqual(started, [])

    def refused(self, pattern: str, **kwargs) -> None:
        started = self.patch_jobs()
        code, out, err = self.command(**kwargs)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*%s" % pattern)
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(started, [])
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "explore")))

    def test_a_base_that_is_not_there_is_refused_with_no_job_and_no_directory(self):
        self.refused("no arm s1/Z9", against="s1/Z9")

    def test_a_base_that_lacks_a_workload_is_refused(self):
        self.refused("w2", workloads="u2,w2")

    def test_a_name_whose_directory_holds_a_result_or_what_a_killed_job_left_is_refused(self):
        started = self.patch_jobs()
        for name, files in (("done", ("arm.json", "EXPLORE.json")), ("killed", ("engine.log",)), ("again", ("disturbed/arm.json", "engine.log")), ("judged", ("disturbed/arm.json", "arm.json"))):
            with self.subTest(name):
                for file in files:
                    path = os.path.join(self.explore_dir(name), file)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    fsio.write_json(path, {})
                code, _, err = self.command(name=name)
                self.assertEqual(code, 1)
                self.assertRegex(err, r"explore '%s' exists" % name)
        self.assertEqual(started, [])

    def test_the_same_command_goes_on_after_a_card_that_was_taken_before_the_second_run(self):
        """The first run was disturbed and is in `disturbed/`; the job then ends as one does for the machine's fault, and what its command promises is that it can be given again."""
        started, runs = self.patch_jobs(), []

        def run_arm(spec, *args, **kwargs):
            runs.append(spec.name)
            self.fields = RepeatTest.BURST if len(runs) == 1 else {}
            if len(runs) == 1:
                self.write_vram(20_100_000_000)  # a program takes the card while the arm runs, and holds it when the arm has ended
            return self.fake_run_arm(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", run_arm):
            self.assertEqual(self.command()[0], 0)
            code, _, err = self.run_job()
            self.assertEqual((code, os.listdir(self.explore_dir())), (1, ["disturbed"]))
            self.assertRegex(err, "^overgear: card not free after ")
            self.write_vram(700_000_000)
            self.assertEqual(self.command()[::2], (0, ""))
            self.assertEqual(self.run_job()[0], 0)
        self.assertEqual((len(started), started[0]), (2, started[1]))
        with open(os.path.join(self.explore_dir(), "EXPLORE.json"), encoding="utf-8") as stream:
            found = json.load(stream)
        self.assertEqual((len(runs), found["says"], found["withheld"], found["repeated"]["why"]), (2, "better", None, [RepeatTest.SAYS]))
        self.assertRegex(self.command()[2], "explore 't1x' exists")  # it has its result now

    def test_the_same_command_goes_on_after_a_card_that_was_taken_while_the_first_run_got_ready(self):
        """`arms.run_arm` made the arm's directory before its own look at the card: there is nothing in it."""
        started = self.patch_jobs()

        def run_arm(spec, out_dir, *args, **kwargs):
            os.makedirs(os.path.join(out_dir, spec.name))
            raise gate.GateError("card not free after 300 s: 20.10 GB of VRAM in use")

        with mock.patch.object(arms, "run_arm", run_arm):
            self.assertEqual((self.run_job()[0], os.listdir(self.explore_dir())), (1, []))
        self.assertEqual((self.command()[::2], len(started)), ((0, ""), 1))

    def test_the_same_command_goes_on_after_a_card_that_was_taken_from_an_engine_whose_plan_writes_files(self):
        """The strata-inkling adapter exports its tokenizer into the arm's `state/` while the launch is planned, and the card is taken in the arm's own wait, after that: the name was refused as one that a killed job
        had left."""
        started, real = self.patch_jobs(), arms._plan_launch

        def exporting(spec, arm_dir, *args, **kwargs):
            os.makedirs(os.path.join(arm_dir, "state", "inkling-tokenizer"))
            self.write_vram(20_100_000_000)
            return real(spec, arm_dir, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", RUN_ARM), mock.patch.object(arms, "_plan_launch", side_effect=exporting) as planned:
            code, _, err = self.run_job()
        self.assertEqual((code, planned.call_count), (1, 1))
        self.assertRegex(err, "^overgear: card not free after ")
        self.write_vram(700_000_000)
        self.assertEqual((self.command()[::2], len(started)), ((0, ""), 1))
        self.assertEqual((self.run_job()[0], self.on_disk_says()), (0, "better"))

    def on_disk_says(self) -> str:
        with open(os.path.join(self.explore_dir(), "EXPLORE.json"), encoding="utf-8") as stream:
            return json.load(stream)["says"]

    def test_a_name_whose_first_run_is_of_another_command_is_refused(self):
        """The first run was disturbed, and the card taken before the second. Another arm, another base or other workloads under that name would have that run said to be their own first one, and get no second run when
        they are disturbed."""
        for name in ("A1", "A2", "B1", "B2"):
            self.write_arm("s1", made_up(name, {"u2": around(78), "w2": around(100)}, model_id=self.model_id, options={"max_context": CONTEXT}, engine="llama-vulkan"))
        started, first = self.patch_jobs(), self.arm_file

        def run_arm(spec, *args, **kwargs):
            self.fields = RepeatTest.BURST
            self.write_vram(20_100_000_000)
            return self.fake_run_arm(spec, *args, **kwargs)

        with mock.patch.object(arms, "run_arm", run_arm):
            self.assertEqual((self.run_job()[0], os.listdir(self.explore_dir())), (1, ["disturbed"]))
        self.write_vram(700_000_000)
        other = self.spec_file("other", options={"max_context": CONTEXT, "threads": 3}, workloads=["u2"])
        for what, arm_file, asked in (("arm", other, {}), ("base", first, {"against": "s1/B1"}), ("workloads", first, {"workloads": "u2,w2"})):
            with self.subTest(what):
                self.arm_file = arm_file
                code, _, err = self.command(**asked)
                self.assertEqual((code, started), (1, []))
                self.assertRegex(err, "^overgear: explore 't1x' exists: ")
        self.arm_file = first
        self.assertEqual((self.command()[::2], len(started)), ((0, ""), 1))
        kept = arms.kept_disturbed(self.explore_dir())["asked"]
        self.assertEqual((kept["against"], kept["arm"]["options"], kept["arm"]["workloads"], kept["arm"]["extra_argv"]), ("s1/A1", {"max_context": CONTEXT}, ["u2"], []))

    def test_an_arm_file_that_cannot_be_read_or_is_not_an_arm_is_refused(self):
        self.patch_jobs()
        code, _, err = self.cli("explore", "t1", os.path.join(self.work, "none.json"), "--against", "s1/A1", "--workloads", "u2", "--name", "t1x", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertRegex(err, r"none\.json")
        code, _, err = self.cli("explore", "t1", self.spec_file("typo", optons={}), "--against", "s1/A1", "--workloads", "u2", "--name", "t1x", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertRegex(err, "unknown field")

    def test_an_unknown_campaign_is_refused(self):
        started = self.patch_jobs()
        code, _, err = self.cli("explore", "nope", self.arm_file, "--against", "s1/A1", "--workloads", "u2", "--name", "t1x", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertRegex(err, "nope")
        self.assertEqual(started, [])

    def test_the_intake_must_be_done(self):
        other = self.second_campaign("m2")
        started = self.patch_jobs()
        code, _, err = self.cli("explore", "m2", self.arm_file, "--against", "s1/A1", "--workloads", "u2", "--name", "t1x", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertRegex(err, "intake is pending")
        self.assertEqual(started, [])
        self.assertTrue(other)

    def run_job(self, *extra: str, arm_file: str | None = None) -> tuple:
        with mock.patch("firemine.config.load", return_value=self.cfg):
            return self.cli("explore-run", "t1", arm_file or self.arm_file, "--against", "s1/A1", "--workloads", "u2", "--name", "t1x", "--root", self.root, *extra)

    def test_the_job_prints_the_words_and_the_files_and_exits_0(self):
        code, out, err = self.run_job()
        self.assertEqual((code, err), (0, ""))
        for words in ("explore t1x: better", "u2: better", "85.0", "78.0", os.path.join(self.explore_dir(), "EXPLORE.json"), "no verdict"):
            self.assertIn(words, out)

    def test_the_job_of_an_arm_that_failed_exits_1(self):
        self.fields = {"failed": "engine exited"}
        code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("failed: engine exited", out)

    def test_the_job_of_figures_that_cannot_be_compared_exits_1(self):
        self.fields = {"binary_sha256": "rebuilt"}
        code, out, _ = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("not compared", out)

    def test_an_unclear_or_a_worse_arm_is_not_a_failed_job(self):
        self.result = {"u2": around(70)}
        code, out, _ = self.run_job()
        self.assertEqual(code, 0)
        self.assertIn("explore t1x: worse", out)


if __name__ == "__main__":
    unittest.main()
