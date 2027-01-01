"""The KL maths and the answer-changing gate: KL20 of one position, the points of a run against a reference, their summary, the bootstrap
interval over prompts, the paired difference, the noise floor and the gate. Pure arithmetic on rows: no engine, no GPU, no file but a temporary one.

The expectations are written independently of `overgear/kl.py`: by hand (KL of two small distributions), from the numbers of the lab's study (the gate
of 2026-12-05, `numerics.md` 1.6) or from a second, plain implementation of the rule in the test itself (the bootstrap of the lab's `nlib._boot`)."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest

from overgear import kl, rules

RULES_KL = rules.DEFAULTS["kl"]


def row(top: dict, pos: int = 0, target: int = 0, argmax: int | None = None) -> kl.Row:
    """A Row listing `top` (id: logprob) in the order given; its argmax is the most likely id unless `argmax` is."""
    if argmax is None:
        argmax = max(top, key=top.get)
    return kl.Row(pos, target, top.get(target, -9.0), argmax, top[argmax], dict(top))


# 25 listed ids, most likely first, like a row of ref_tool: the reference's 20 most likely ids are the first 20.
ROW = row({100 + i: -0.1 - 0.35 * i for i in range(25)})


def expected_by_hand(ref: kl.Row, eng: kl.Row, floor: float) -> float:
    """KL(ref || eng) over the ids `ref` lists, both renormalised, an id the engine does not list taken at `floor`: plain sums, nothing shared with kl."""
    ids = list(ref.top)
    p = [math.exp(ref.top[i]) for i in ids]
    q = [math.exp(eng.top.get(i, floor)) for i in ids]
    p = [x / sum(p) for x in p]
    q = [x / sum(q) for x in q]
    return sum(a * math.log(a / b) for a, b in zip(p, q))


def point(name: str, pos: int, value: float, top1: bool = True, flip: bool = False, first: bool = False) -> dict:
    return {"name": name, "pos": pos, "first": first, "kl": value, "top1": top1, "dlp1": 0.0, "flip": flip}


def points_for(values: dict, **flags) -> list:
    """Continuation points: for each prompt name, its KL values at positions 10, 11, ..."""
    return [point(name, 10 + index, value, **flags) for name, series in values.items() for index, value in enumerate(series)]


def scaled_points(mean: float, top1: float, prompts: int = 20, per_prompt: int = 500) -> list:
    """Continuation points whose summary has exactly this mean KL and this top-1 rate (percent). 10000 positions make any rate of two decimals a whole
    number of positions. The KL values have the lab's heavy tail (4 % of the positions carry four fifths of the mass), scaled to the mean."""
    total = prompts * per_prompt
    hits = round(top1 * total / 100)
    assert hits * 100 / total == top1, "the rate must be a whole number of positions"
    weights = [20.2 if j % 25 == 0 else 0.2 for _ in range(prompts) for j in range(per_prompt)]
    scale = mean / (math.fsum(weights) / total)
    found = []
    for index, weight in enumerate(weights):
        hit = (index * hits) // total != ((index + 1) * hits) // total  # Bresenham: exactly `hits` positions agree
        found.append(point("p%02d" % (index // per_prompt), 100 + index % per_prompt, scale * weight, hit))
    return found


# The floor of the lab's study, the mean of its two Vulkan rows (numerics.md 1.6).
FLOOR = {"mean": 0.0199, "p95": 0.0867, "top1": 96.1}


class RowTest(unittest.TestCase):
    def test_lp_gives_the_listed_logprob_and_floors_an_unlisted_id_at_the_lowest_listed(self):
        r = row({5: -0.5, 6: -2.0, 7: -4.25})
        self.assertEqual(r.lp(6), -2.0)
        self.assertEqual(r.lp(999), -4.25)

    def test_a_row_cannot_be_changed(self):
        with self.assertRaises(Exception):
            ROW.pos = 3


class Kl20Test(unittest.TestCase):
    def test_kl20_of_a_row_against_itself_is_zero(self):
        self.assertEqual(kl.kl20(ROW, ROW), 0.0)

    def test_kl20_of_two_distributions_worked_by_hand(self):
        # p = (1/2, 1/2), q = (1/4, 3/4): KL = 1/2 ln 2 + 1/2 ln (2/3) = 1/2 ln (4/3)
        ref = row({1: math.log(0.5), 2: math.log(0.5)})
        eng = row({1: math.log(0.25), 2: math.log(0.75)})
        self.assertAlmostEqual(kl.kl20(ref, eng), 0.5 * math.log(4 / 3), places=12)

    def test_kl20_floors_an_unlisted_id_at_the_lowest_listed_logprob(self):
        ref = row({1: -0.1, 2: -2.5, 3: -4.0})
        eng = row({1: -0.2, 2: -2.0})  # id 3 missing: taken as -2.0
        self.assertAlmostEqual(kl.kl20(ref, eng, k=3), expected_by_hand(ref, eng, floor=-2.0), places=12)

    def test_both_distributions_are_renormalised_over_the_ids(self):
        # the listed mass is 0.4 for the reference and 0.8 for the engine, but the shares are the same: the distance is nothing
        ref = row({1: math.log(0.3), 2: math.log(0.1)})
        eng = row({1: math.log(0.6), 2: math.log(0.2)})
        self.assertAlmostEqual(kl.kl20(ref, eng), 0.0, places=12)

    def test_only_the_reference_most_likely_ids_count(self):
        eng_top = dict(ROW.top)
        for index in range(20, 25):  # the 21st to 25th ids of the reference are not looked at
            eng_top[100 + index] = -30.0
        self.assertEqual(kl.kl20(ROW, row(eng_top)), 0.0)
        eng_top[100 + 19] = -1.0  # the 20th is
        first_twenty = row({i: ROW.top[i] for i in list(ROW.top)[:20]})
        self.assertGreater(kl.kl20(ROW, row(eng_top)), 1e-3)
        self.assertAlmostEqual(kl.kl20(ROW, row(eng_top)), expected_by_hand(first_twenty, row(eng_top), floor=-30.0), places=12)

    def test_k_is_the_number_of_ids_looked_at(self):
        eng_top = dict(ROW.top)
        eng_top[100 + 5] = -9.0
        eng = row(eng_top)
        self.assertEqual(kl.kl20(ROW, eng, k=5), 0.0)
        self.assertAlmostEqual(kl.kl20(ROW, eng, k=6), expected_by_hand(row({i: ROW.top[i] for i in list(ROW.top)[:6]}), eng, floor=-9.0), places=12)

    def test_a_row_with_fewer_ids_than_k_is_renormalised_over_the_ids_it_has(self):
        ref = row({1: -0.1, 2: -2.5, 3: -4.0})
        eng = row({1: -0.3, 2: -2.0, 3: -3.0, 4: -5.0})
        self.assertEqual(kl.kl20(ref, eng), kl.kl20(ref, eng, k=3))

    def test_the_value_is_the_lab_formula_on_real_rows(self):
        # two real rows of the lab's ref_tool (numerics.md 1.2), cut after 3 ids: the shares over the three
        ref = row({2: -0.000015, 653: -12.827438, 40: -13.965248})
        eng = row({2: -0.000090, 653: -11.5, 40: -14.0})
        self.assertAlmostEqual(kl.kl20(ref, eng), expected_by_hand(ref, eng, floor=-14.0), places=14)

    def test_a_row_without_ids_has_no_distribution(self):
        empty = kl.Row(0, 0, 0.0, 0, 0.0, {})
        with self.assertRaises(kl.KLError):
            kl.kl20(empty, ROW)
        with self.assertRaises(kl.KLError):
            kl.kl20(ROW, empty)

    def test_k_below_one_is_refused(self):
        with self.assertRaises(kl.KLError):
            kl.kl20(ROW, ROW, k=0)

    def test_a_huge_gap_does_not_overflow(self):
        # the max is taken out before the exponentials: logprobs of -800 are not 0.0
        ref = row({1: -800.0, 2: -801.0})
        eng = row({1: -801.0, 2: -800.0})
        self.assertGreater(kl.kl20(ref, eng), 0.0)
        self.assertEqual(kl.kl20(ref, ref), 0.0)


class PercentileTest(unittest.TestCase):
    def test_percentile_matches_numpy_linear(self):
        self.assertAlmostEqual(kl.percentile([1, 2, 3, 4, 10], 95), 8.8)

    def test_the_points_of_the_range(self):
        values = [4.0, 1.0, 10.0, 2.0, 3.0]  # not sorted
        self.assertEqual(kl.percentile(values, 0), 1.0)
        self.assertEqual(kl.percentile(values, 100), 10.0)
        self.assertEqual(kl.percentile(values, 50), 3.0)
        self.assertEqual(kl.percentile(values, 25), 2.0)

    def test_an_even_count_interpolates_between_the_two_middle_values(self):
        self.assertEqual(kl.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(kl.percentile([0.0, 0.1, 0.2, 0.4], 95), 0.2 + 0.2 * 0.85)  # index 3 * 0.95 = 2.85

    def test_one_value_is_every_percentile(self):
        self.assertEqual(kl.percentile([7.5], 95), 7.5)

    def test_the_input_is_not_changed(self):
        values = [3, 1, 2]
        kl.percentile(values, 50)
        self.assertEqual(values, [3, 1, 2])

    def test_nothing_to_measure_and_a_percent_out_of_range_are_refused(self):
        for values, q in (([], 50), ([1.0], -1), ([1.0], 100.5)):
            with self.subTest(values=values, q=q):
                with self.assertRaises(kl.KLError):
                    kl.percentile(values, q)


class ReadRowsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "rows.tsv")

    def write(self, *lines: str, end: str = "\n") -> str:
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + end if lines else "")
        return self.path

    def test_the_rows_of_a_ref_tool_file_by_prompt_name_in_file_order(self):
        found = kl.read_rows(self.write(
            "wx_quick\t47\t2\t-0.000015020\t2\t-0.000015020\t2:-0.000015\t653:-12.827438\t40:-13.965248",
            "eog\t13\t7676\t-0.000000058\t7676\t-0.000000058\t7676:-0.000000\t107348:-17.510734\t22736:-17.771986",
            "wx_quick\t48\t653\t-12.827438000\t2\t-0.000015020\t2:-0.000015\t653:-12.827438"))
        self.assertEqual(list(found), ["wx_quick", "eog"])
        self.assertEqual([r.pos for r in found["wx_quick"]], [47, 48])
        first = found["wx_quick"][0]
        self.assertEqual((first.pos, first.target, first.lp_target, first.argmax, first.lp_argmax), (47, 2, -0.00001502, 2, -0.00001502))
        self.assertEqual(first.top, {2: -0.000015, 653: -12.827438, 40: -13.965248})
        self.assertEqual(list(first.top), [2, 653, 40])  # the printed order, which is the order of the logits
        self.assertEqual(found["eog"][0].top, {7676: -0.0, 107348: -17.510734, 22736: -17.771986})

    def test_a_row_of_the_full_width_has_all_its_ids(self):
        pairs = ["%d:%.6f" % (1000 + i, -0.01 * i) for i in range(64)]
        found = kl.read_rows(self.write("\t".join(["p", "5", "1001", "-0.01", "1000", "0", *pairs])))
        self.assertEqual(len(found["p"][0].top), 64)

    def test_no_target_is_a_nan_logprob_and_is_read(self):
        found = kl.read_rows(self.write("p\t5\t0\tnan\t7\t-0.1\t7:-0.1\t8:-3.0"))
        self.assertTrue(math.isnan(found["p"][0].lp_target))

    def test_an_empty_file_gives_no_rows(self):
        self.assertEqual(kl.read_rows(self.write()), {})
        self.assertEqual(kl.read_rows(self.write("", "")), {})

    def test_a_row_with_fewer_ids_than_k_is_read(self):
        found = kl.read_rows(self.write("p\t5\t7\t-0.1\t7\t-0.1\t7:-0.1\t8:-3.0"))
        self.assertEqual(len(found["p"][0].top), 2)

    def test_a_file_without_a_final_newline_is_read(self):
        found = kl.read_rows(self.write("p\t5\t7\t-0.1\t7\t-0.1\t7:-0.1", end=""))
        self.assertEqual(len(found["p"]), 1)

    def test_a_malformed_line_is_refused_naming_the_file_and_the_line(self):
        good = "p\t5\t7\t-0.1\t7\t-0.1\t7:-0.1\t8:-3.0"
        bad = {
            "too few fields": "p\t5\t7\t-0.1\t7",
            "no ids": "p\t5\t7\t-0.1\t7\t-0.1",
            "the output of gen mode": "p\t12,13,14",
            "a position that is no number": "p\tfive\t7\t-0.1\t7\t-0.1\t7:-0.1",
            "a target that is no number": "p\t5\tx\t-0.1\t7\t-0.1\t7:-0.1",
            "an argmax that is no number": "p\t5\t7\t-0.1\t7.5\t-0.1\t7:-0.1",
            "a logprob that is no number": "p\t5\t7\t-0.1\t7\tlow\t7:-0.1",
            "a pair without its colon": "p\t5\t7\t-0.1\t7\t-0.1\t7-0.1",
            "a pair with an id that is no number": "p\t5\t7\t-0.1\t7\t-0.1\tseven:-0.1",
            "a pair with a logprob that is no number": "p\t5\t7\t-0.1\t7\t-0.1\t7:high",
            "a pair that is not finite": "p\t5\t7\t-0.1\t7\t-0.1\t7:nan",
            "an id listed twice": "p\t5\t7\t-0.1\t7\t-0.1\t7:-0.1\t7:-0.2",
            "no name": "\t5\t7\t-0.1\t7\t-0.1\t7:-0.1",
        }
        for why, line in bad.items():
            with self.subTest(why):
                path = self.write(good, good.replace("\t5\t", "\t6\t"), line)
                with self.assertRaises(kl.KLError) as raised:
                    kl.read_rows(path)
                self.assertIn(path + ":3:", str(raised.exception))

    def test_the_same_prompt_and_position_twice_is_refused_not_overwritten(self):
        line = "p\t5\t7\t-0.1\t7\t-0.1\t7:-0.1"
        path = self.write(line, "q\t5\t7\t-0.1\t7\t-0.1\t7:-0.1", line)
        with self.assertRaisesRegex(kl.KLError, "rows.tsv:3: .*p.* position 5 appears twice"):
            kl.read_rows(path)

    def test_a_file_that_is_not_there_is_refused_naming_it(self):
        missing = os.path.join(self.tmp.name, "gone.tsv")
        with self.assertRaisesRegex(kl.KLError, "gone.tsv"):
            kl.read_rows(missing)

    def test_a_file_that_is_not_text_is_refused_naming_it(self):
        with open(self.path, "wb") as handle:
            handle.write(b"p\t5\t7\xff\xfe\n")
        with self.assertRaisesRegex(kl.KLError, "rows.tsv"):
            kl.read_rows(self.path)


class PositionsTest(unittest.TestCase):
    """A prompt of 3 tokens: its rows are at positions 2 (the first token), 3 and 4 (the continuation)."""

    LENGTHS = {"a": 3}

    def pair(self, ref_rows, eng_rows, margin=1.0, lengths=None, **kwargs):
        return kl.positions({"a": ref_rows}, {"a": eng_rows}, lengths or self.LENGTHS, margin, **kwargs)

    def test_one_point_per_position_with_its_numbers(self):
        ref = [row({5: -0.1, 6: -3.0}, pos=2, target=9), row({5: -0.2, 6: -2.0}, pos=3, target=8), row({6: -0.3, 5: -1.5}, pos=4, target=7)]
        eng = [row({5: -0.1, 6: -3.0}, pos=2, target=9), row({5: -0.4, 6: -1.5}, pos=3, target=8), row({6: -0.3, 5: -1.5}, pos=4, target=7)]
        found = self.pair(ref, eng)
        self.assertEqual([(p["name"], p["pos"], p["first"]) for p in found], [("a", 2, True), ("a", 3, False), ("a", 4, False)])
        self.assertEqual([p["kl"] for p in found], [kl.kl20(r, e) for r, e in zip(ref, eng)])
        self.assertEqual(found[0]["kl"], 0.0)
        self.assertGreater(found[1]["kl"], 0.0)
        self.assertEqual([p["top1"] for p in found], [True, True, True])
        self.assertEqual([p["flip"] for p in found], [False, False, False])
        # dlp1 is the gap of the logprob of the reference's best id: |-0.2 - (-0.4)| at position 3
        self.assertEqual(found[0]["dlp1"], 0.0)
        self.assertAlmostEqual(found[1]["dlp1"], 0.2, places=12)

    def test_the_ids_kl20_looks_at_are_the_k_of_the_rules_and_default_to_20(self):
        # 25 listed ids: the engine disagrees only on the 25th, which the reference's 20 most likely ids never include
        ref_row = row({100 + i: -0.1 - 0.35 * i for i in range(25)}, pos=3)
        changed = dict(ref_row.top)
        changed[124] = -9.0
        eng_row = row(changed, pos=3)
        self.assertEqual(self.pair([ref_row], [eng_row])[0]["kl"], kl.kl20(ref_row, eng_row))
        self.assertEqual(self.pair([ref_row], [eng_row])[0]["kl"], self.pair([ref_row], [eng_row], k=20)[0]["kl"])
        self.assertEqual(self.pair([ref_row], [eng_row], k=20)[0]["kl"], 0.0)
        wide = self.pair([ref_row], [eng_row], k=25)[0]["kl"]
        self.assertEqual(wide, kl.kl20(ref_row, eng_row, 25))
        self.assertGreater(wide, 0.0)
        # the engine's 5th and 6th ids swap places: a k of 5 sees none of it, a k of 6 does
        swapped = dict(ref_row.top)
        swapped[104], swapped[105] = swapped[105], swapped[104]
        other = row(swapped, pos=3, argmax=100)
        self.assertEqual(self.pair([ref_row], [other], k=4)[0]["kl"], 0.0)
        self.assertGreater(self.pair([ref_row], [other], k=6)[0]["kl"], 0.0)

    def test_a_k_below_one_is_refused(self):
        ref_row = row({5: -0.1, 6: -2.0}, pos=3)
        with self.assertRaisesRegex(kl.KLError, "at least one id"):
            self.pair([ref_row], [ref_row], k=0)

    def test_first_is_the_last_token_of_the_prompt(self):
        ref = [row({5: -0.1}, pos=pos) for pos in (2, 3)]
        self.assertEqual([p["first"] for p in self.pair(ref, ref)], [True, False])
        self.assertEqual([p["first"] for p in self.pair(ref, ref, lengths={"a": 4})], [False, True])
        self.assertEqual([p["first"] for p in self.pair(ref, ref, lengths={"a": 9})], [False, False])

    def test_a_flip_needs_other_argmaxes_and_a_reference_margin_above_the_threshold(self):
        ref_row = row({5: -0.1, 6: -3.0, 4: -0.6}, pos=3)
        cases = {
            "the reference is sure and the engine took 6": (row({6: -0.2, 5: -1.9}, pos=3), True),   # -0.1 - -3.0 = 2.9
            "an id the reference does not list: floored at its lowest, -3.0": (row({8: -0.2, 5: -1.9}, pos=3), True),
            "the reference was nearly tied (margin 0.5)": (row({4: -0.2, 5: -1.9}, pos=3), False),
            "the same argmax": (row({5: -0.2, 6: -1.9}, pos=3), False),
        }
        for why, (eng_row, flips) in cases.items():
            with self.subTest(why):
                found = self.pair([ref_row], [eng_row])
                self.assertEqual(found[0]["flip"], flips)
                self.assertEqual(found[0]["top1"], eng_row.argmax == ref_row.argmax)

    def test_a_margin_of_exactly_the_threshold_is_not_a_flip(self):
        ref_row = row({5: -0.5, 6: -1.5}, pos=3)
        eng_row = row({6: -0.1, 5: -2.0}, pos=3)
        self.assertFalse(self.pair([ref_row], [eng_row], margin=1.0)[0]["flip"])
        self.assertTrue(self.pair([ref_row], [eng_row], margin=0.99)[0]["flip"])

    def test_the_first_token_is_never_a_flip(self):
        ref_row = row({5: -0.1, 6: -9.0}, pos=2)
        eng_row = row({6: -0.1, 5: -9.0}, pos=2)
        found = self.pair([ref_row], [eng_row])
        self.assertEqual((found[0]["first"], found[0]["top1"], found[0]["flip"]), (True, False, False))

    def test_a_position_missing_on_the_engine_side_is_an_error_naming_it(self):
        ref = [row({5: -0.1}, pos=pos) for pos in (2, 3, 4)]
        with self.assertRaisesRegex(kl.KLError, "a.*position 3.*engine"):
            self.pair(ref, [ref[0], ref[2]])

    def test_a_position_missing_on_the_reference_side_is_an_error_naming_it(self):
        ref = [row({5: -0.1}, pos=pos) for pos in (2, 3, 4)]
        with self.assertRaisesRegex(kl.KLError, "a.*position 4.*reference"):
            self.pair(ref[:2], ref)

    def test_a_prompt_on_one_side_only_is_an_error_naming_it(self):
        ref = [row({5: -0.1}, pos=2)]
        with self.assertRaisesRegex(kl.KLError, "b.*engine"):
            kl.positions({"a": ref, "b": ref}, {"a": ref}, {"a": 3, "b": 3}, 1.0)
        with self.assertRaisesRegex(kl.KLError, "b.*reference"):
            kl.positions({"a": ref}, {"a": ref, "b": ref}, {"a": 3, "b": 3}, 1.0)

    def test_a_prompt_without_its_length_is_an_error(self):
        ref = [row({5: -0.1}, pos=2)]
        with self.assertRaisesRegex(kl.KLError, "a.*length"):
            kl.positions({"a": ref}, {"a": ref}, {}, 1.0)

    def test_the_two_runs_must_have_been_given_the_same_text(self):
        ref = [row({5: -0.1}, pos=2, target=9)]
        eng = [row({5: -0.1}, pos=2, target=8)]
        with self.assertRaisesRegex(kl.KLError, "a.*position 2.*9.*8"):
            self.pair(ref, eng)

    def test_a_position_listed_twice_is_an_error(self):
        ref = [row({5: -0.1}, pos=2), row({5: -0.1}, pos=2)]
        with self.assertRaisesRegex(kl.KLError, "a.*twice"):
            self.pair(ref, ref)

    def test_several_prompts_come_in_the_reference_order(self):
        rows = {name: [row({5: -0.1}, pos=pos) for pos in (2, 3)] for name in ("z", "a")}
        found = kl.positions(rows, rows, {"z": 3, "a": 3}, 1.0)
        self.assertEqual([(p["name"], p["pos"]) for p in found], [("z", 2), ("z", 3), ("a", 2), ("a", 3)])


class SummaryTest(unittest.TestCase):
    def test_the_continuation_rows_are_the_summary_and_the_first_rows_are_apart(self):
        found = (points_for({"a": [0.1, 0.3], "b": [0.2, 0.4]}) + [point("a", 9, 1.0, top1=False, first=True), point("b", 9, 3.0, first=True)])
        found[1]["top1"] = False
        found[2]["flip"] = True
        s = kl.summary(found)
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["mean"], 0.25, places=12)
        self.assertAlmostEqual(s["median"], 0.25, places=12)
        self.assertAlmostEqual(s["p95"], 0.3 + 0.1 * 0.85, places=12)  # index 3 * 0.95 = 2.85 of 0.1 0.2 0.3 0.4
        self.assertEqual(s["max"], 0.4)
        self.assertEqual(s["top1"], 75.0)
        self.assertEqual(s["flips"], 1)
        self.assertEqual(s["first"], {"n": 2, "mean": 2.0, "top1": 50.0})
        self.assertEqual(set(s), {"n", "mean", "median", "p95", "max", "top1", "flips", "target_lp_change", "outside_mass", "ref_outside_mass", "first"})

    def test_a_flip_on_a_first_row_is_not_counted(self):
        found = points_for({"a": [0.1]}) + [point("a", 9, 0.1, first=True, flip=True)]
        self.assertEqual(kl.summary(found)["flips"], 0)

    def test_top1_is_a_percent_of_the_positions(self):
        found = points_for({"a": [0.1] * 4})
        found[0]["top1"] = False
        self.assertEqual(kl.summary(found)["top1"], 75.0)

    def test_the_percent_of_a_rate_with_two_decimals_is_the_rate(self):
        s = kl.summary(scaled_points(mean=0.03424, top1=94.77))
        self.assertEqual(s["top1"], 94.77)
        self.assertAlmostEqual(s["mean"], 0.03424, places=12)

    def test_without_first_rows_their_numbers_are_none(self):
        self.assertEqual(kl.summary(points_for({"a": [0.1]}))["first"], {"n": 0, "mean": None, "top1": None})

    def test_without_a_continuation_row_there_is_nothing_to_summarise(self):
        for found in ([], [point("a", 2, 0.1, first=True)]):
            with self.subTest(found=found):
                with self.assertRaises(kl.KLError):
                    kl.summary(found)

    def test_the_mean_is_the_exact_sum(self):
        # 0.1 added ten times is 0.9999999999999999 in plain sums
        self.assertEqual(kl.summary(points_for({"a": [0.1] * 10}))["mean"], 0.1)

    def test_mean_of_is_the_mean_kl_of_the_points(self):
        self.assertAlmostEqual(kl.mean_of(points_for({"a": [0.1, 0.2], "b": [0.6]})), 0.3, places=12)


class BootstrapTest(unittest.TestCase):
    @staticmethod
    def lab_bootstrap(values_by_prompt: dict, stat, n: int, seed: int):
        """The lab's `nlib._boot`, as numerics.md 1.5 gives it, written again."""
        rng = random.Random(seed)
        keys = list(values_by_prompt)
        results = []
        for _ in range(n):
            pool = []
            for key in (rng.choice(keys) for _ in keys):
                pool += values_by_prompt[key]
            results.append(stat(pool))
        results.sort()
        return results[int(0.025 * n)], results[int(0.975 * n) - 1]

    def test_bootstrap_is_seeded_and_over_prompts(self):
        pts = points_for({"a": [0.1, 0.2], "b": [0.0], "c": [0.4]})
        self.assertEqual(kl.bootstrap(pts, kl.mean_of, 2000, 7), kl.bootstrap(pts, kl.mean_of, 2000, 7))

    def test_it_is_the_lab_procedure_with_the_same_seed(self):
        values = {"a": [0.1, 0.2], "b": [0.0], "c": [0.4], "d": [0.05, 0.05, 0.9], "e": [0.3]}
        expected = self.lab_bootstrap(values, lambda pool: sum(pool) / len(pool), 2000, 7)
        found = kl.bootstrap(points_for(values), kl.mean_of, 2000, 7)
        self.assertAlmostEqual(found[0], expected[0], places=12)
        self.assertAlmostEqual(found[1], expected[1], places=12)

    def test_another_seed_gives_another_interval(self):
        pts = points_for({"a": [0.1, 0.2], "b": [0.0], "c": [0.4], "d": [0.05, 0.9], "e": [0.3]})
        self.assertNotEqual(kl.bootstrap(pts, kl.mean_of, 200, 7), kl.bootstrap(pts, kl.mean_of, 200, 8))

    def test_the_interval_is_the_sorted_results_at_the_given_places(self):
        for n, low, high in ((2000, 50, 1949), (100, 2, 96), (40, 1, 38), (10, 0, 8)):
            with self.subTest(n=n):
                calls = []

                def count_down(_pool):
                    calls.append(None)
                    return float(n - len(calls))  # n-1, n-2, ..., 0: the sorted results are 0..n-1

                self.assertEqual(kl.bootstrap(points_for({"a": [0.1], "b": [0.2]}), count_down, n, 7), (float(low), float(high)))

    def test_a_resample_takes_whole_prompts_not_positions(self):
        # one prompt of three zeros and one of a single 1: a resample of two prompts has a mean of 0, 1/4 or 1, never 1/2 or 3/4
        seen = set()
        kl.bootstrap(points_for({"a": [0.0, 0.0, 0.0], "b": [1.0]}), lambda pool: seen.add(kl.mean_of(pool)) or kl.mean_of(pool), 300, 7)
        self.assertEqual(seen, {0.0, 0.25, 1.0})

    def test_a_single_prompt_has_no_spread(self):
        low, high = kl.bootstrap(points_for({"a": [0.1, 0.3]}), kl.mean_of, 100, 7)
        self.assertAlmostEqual(low, 0.2, places=12)
        self.assertAlmostEqual(high, 0.2, places=12)

    def test_the_statistic_gets_the_points_and_the_input_is_not_changed(self):
        pts = points_for({"a": [0.1], "b": [0.2]})
        before = [dict(p) for p in pts]
        kl.bootstrap(pts, lambda pool: float(all(isinstance(p, dict) for p in pool)), 10, 7)
        self.assertEqual(pts, before)

    def test_no_points_and_no_resamples_are_refused(self):
        with self.assertRaises(kl.KLError):
            kl.bootstrap([], kl.mean_of, 10, 7)
        with self.assertRaises(kl.KLError):
            kl.bootstrap(points_for({"a": [0.1]}), kl.mean_of, 0, 7)
        with self.assertRaises(kl.KLError):
            kl.mean_of([])


class PairedTest(unittest.TestCase):
    def test_the_difference_of_each_shared_position_averaged(self):
        arm = points_for({"a": [0.5, 0.7], "b": [0.4]})
        base = points_for({"a": [0.1, 0.1], "b": [0.2]})
        found = kl.paired(arm, base, 500, 7)
        self.assertEqual(set(found), {"mean", "low", "high"})
        self.assertAlmostEqual(found["mean"], (0.4 + 0.6 + 0.2) / 3, places=12)
        self.assertGreaterEqual(found["low"], 0.2 - 1e-12)  # a resample of prompts has a mean between the lowest prompt's (0.2) and the highest's (0.5)
        self.assertLessEqual(found["low"], found["high"])
        self.assertLessEqual(found["high"], 0.5 + 1e-12)

    def test_paired_averages_several_base_runs_per_position(self):
        arm = points_for({"a": [0.5, 0.5], "b": [0.5, 0.5]})
        run_one = points_for({"a": [0.1, 0.1], "b": [0.1, 0.1]})
        run_two = points_for({"a": [0.3, 0.3], "b": [0.3, 0.3]})
        found = kl.paired(arm, run_one + run_two, 200, 7)
        # the base is 0.2 at every position: 0.3 apart. The last run alone (the lab's bug) would give 0.2, the first alone 0.4.
        self.assertAlmostEqual(found["mean"], 0.3, places=12)
        self.assertAlmostEqual(found["low"], 0.3, places=12)
        self.assertAlmostEqual(found["high"], 0.3, places=12)
        self.assertEqual(kl.paired(arm, run_two + run_one, 200, 7)["mean"], found["mean"])  # the order of the runs does not matter

    def test_the_runs_of_the_arm_each_count(self):
        arm = points_for({"a": [0.5]}) + points_for({"a": [0.7]})
        base = points_for({"a": [0.1]})
        self.assertAlmostEqual(kl.paired(arm, base, 100, 7)["mean"], 0.5, places=12)  # (0.4 + 0.6) / 2

    def test_a_position_only_one_side_has_is_left_out(self):
        arm = points_for({"a": [0.5, 9.0], "b": [0.5]})
        base = points_for({"a": [0.1], "c": [0.0]})
        self.assertAlmostEqual(kl.paired(arm, base, 100, 7)["mean"], 0.4, places=12)

    def test_no_shared_position_is_refused(self):
        with self.assertRaisesRegex(kl.KLError, "shared"):
            kl.paired(points_for({"a": [0.5]}), points_for({"b": [0.1]}), 10, 7)

    def test_the_interval_is_over_prompts_and_is_seeded(self):
        arm = points_for({"a": [0.9], "b": [0.1], "c": [0.5], "d": [0.5]})
        base = points_for({"a": [0.1], "b": [0.1], "c": [0.1], "d": [0.1]})
        found = kl.paired(arm, base, 2000, 7)
        self.assertEqual(found, kl.paired(arm, base, 2000, 7))
        values = {"a": [0.8], "b": [0.0], "c": [0.4], "d": [0.4]}
        expected = BootstrapTest.lab_bootstrap(values, lambda pool: sum(pool) / len(pool), 2000, 7)
        self.assertAlmostEqual(found["low"], expected[0], places=12)
        self.assertAlmostEqual(found["high"], expected[1], places=12)

    def test_the_points_given_are_the_ones_compared(self):
        # the caller chooses the rows: first-token rows alone give the first-token difference
        arm = points_for({"a": [0.5]}) + [point("a", 9, 0.9, first=True)]
        base = points_for({"a": [0.1]}) + [point("a", 9, 0.3, first=True)]
        self.assertAlmostEqual(kl.paired([p for p in arm if p["first"]], [p for p in base if p["first"]], 20, 7)["mean"], 0.6, places=12)


class FlipDifferenceTest(unittest.TestCase):
    @staticmethod
    def flips(per_prompt: dict) -> list:
        """Points of 10 positions per prompt; `per_prompt` gives how many of them are confident flips."""
        found = []
        for name, count in per_prompt.items():
            for j in range(10):
                flipped = j < count
                found.append(point(name, 10 + j, 0.1, top1=not flipped, flip=flipped))
        return found

    def test_the_counts_their_difference_and_an_interval(self):
        arm = self.flips({"a": 2, "b": 3, "c": 0, "d": 1})
        base = self.flips({"a": 1, "b": 0, "c": 0, "d": 1})
        found = kl.flip_difference(arm, base, 500, 7)
        self.assertEqual(set(found), {"arm", "base", "diff", "low", "high"})
        self.assertEqual((found["arm"], found["base"], found["diff"]), (6, 2, 4))
        self.assertLessEqual(found["low"], found["high"])

    def test_the_interval_comes_from_resampling_prompts_by_the_same_rule(self):
        arm = self.flips({"a": 2, "b": 3, "c": 0, "d": 1})
        base = self.flips({"a": 1, "b": 0, "c": 0, "d": 1})
        found = kl.flip_difference(arm, base, 2000, 7)
        expected = BootstrapTest.lab_bootstrap({"a": [1], "b": [3], "c": [0], "d": [0]}, sum, 2000, 7)
        self.assertEqual((found["low"], found["high"]), expected)

    def test_one_extra_flip_is_not_beyond_the_interval(self):
        arm = self.flips({"p%d" % i: (1 if i == 0 else 0) for i in range(20)})
        base = self.flips({"p%d" % i: 0 for i in range(20)})
        found = kl.flip_difference(arm, base, 2000, 7)
        self.assertEqual(found["diff"], 1)
        self.assertLessEqual(found["low"], 0)

    def test_many_extra_flips_over_many_prompts_are_beyond_it(self):
        arm = self.flips({"p%d" % i: (1 if i % 2 == 0 else 0) for i in range(20)})
        base = self.flips({"p%d" % i: 0 for i in range(20)})
        found = kl.flip_difference(arm, base, 2000, 7)
        self.assertEqual(found["diff"], 10)
        self.assertGreater(found["low"], 0)

    def test_fewer_flips_than_the_base_is_a_negative_difference(self):
        arm = self.flips({"a": 0, "b": 0})
        base = self.flips({"a": 3, "b": 2})
        self.assertEqual(kl.flip_difference(arm, base, 100, 7)["diff"], -5)

    def test_several_runs_of_a_side_count_as_their_mean_per_position(self):
        base_one = self.flips({"a": 2, "b": 0})
        base_two = self.flips({"a": 0, "b": 0})
        arm = self.flips({"a": 1, "b": 0})
        found = kl.flip_difference(arm, base_one + base_two, 100, 7)
        self.assertEqual((found["arm"], found["base"], found["diff"]), (1, 1, 0))  # the base's two flips are in one run of two: 1 per run

    def test_no_shared_position_is_refused(self):
        with self.assertRaisesRegex(kl.KLError, "shared"):
            kl.flip_difference(self.flips({"a": 1}), self.flips({"b": 1}), 10, 7)


class FloorTest(unittest.TestCase):
    def test_floor_is_the_mean_of_the_batch_and_the_decode_summaries(self):
        # the two Vulkan rows of the lab's table (numerics.md 1.6): 0.0194 / 0.0204, 0.0832 / 0.0903, 95.9 / 96.3
        found = kl.floor({"mean": 0.0194, "p95": 0.0832, "top1": 95.9}, {"mean": 0.0204, "p95": 0.0903, "top1": 96.3})
        self.assertEqual(set(found), {"mean", "p95", "top1"})
        self.assertAlmostEqual(found["mean"], 0.0199, places=12)
        self.assertAlmostEqual(found["p95"], 0.08675, places=12)
        self.assertAlmostEqual(found["top1"], 96.1, places=12)

    def test_a_whole_summary_may_be_given(self):
        found = kl.floor(kl.summary(points_for({"a": [0.1, 0.3]})), kl.summary(points_for({"a": [0.3, 0.5]})))
        self.assertAlmostEqual(found["mean"], 0.3, places=12)

    # a floor with exact binary values, so that the edges of the rule are exact too
    EXACT = {"mean": 0.25, "p95": 0.5, "top1": 96.0}

    def summary(self, mean=0.25, p95=0.5, top1=96.0) -> dict:
        return {"n": 100, "mean": mean, "median": 0.0, "p95": p95, "max": 1.0, "top1": top1, "flips": 0, "first": {"n": 0, "mean": None, "top1": None}}

    def test_floor_class_within_worse_degraded(self):
        cases = (
            ("the floor itself", self.summary(), "within"),
            ("mean exactly 2 times the floor's", self.summary(mean=0.5), "within"),
            ("p95 exactly 2 times", self.summary(p95=1.0), "within"),
            ("top-1 exactly 2 points below", self.summary(top1=94.0), "within"),
            ("better than the floor", self.summary(mean=0.1, p95=0.2, top1=99.0), "within"),
            ("mean just above 2 times", self.summary(mean=0.5000001), "worse"),
            ("p95 just above 2 times", self.summary(p95=1.0000001), "worse"),
            ("top-1 just below 2 points under", self.summary(top1=93.9), "worse"),
            ("mean exactly 5 times: not above it", self.summary(mean=1.25), "worse"),
            ("top-1 exactly 5 points under: not below it", self.summary(top1=91.0), "worse"),
            ("mean above 5 times", self.summary(mean=1.2500001), "degraded"),
            ("top-1 below 5 points under", self.summary(top1=90.9), "degraded"),
            ("a p95 far above does not make it degraded", self.summary(p95=50.0), "worse"),
            ("degraded by the mean while the top-1 is fine", self.summary(mean=3.0, top1=99.0), "degraded"),
        )
        for why, summary, word in cases:
            with self.subTest(why):
                self.assertEqual(kl.floor_class(summary, self.EXACT, RULES_KL), word)

    def test_the_numbers_come_from_the_rules(self):
        loose = dict(RULES_KL, floor_within=3.0, floor_degraded=10.0, floor_top1_points=4.0, degraded_top1_points=8.0)
        self.assertEqual(kl.floor_class(self.summary(mean=0.75, p95=1.5, top1=92.0), self.EXACT, loose), "within")
        self.assertEqual(kl.floor_class(self.summary(mean=2.5), self.EXACT, loose), "worse")
        self.assertEqual(kl.floor_class(self.summary(mean=2.6), self.EXACT, loose), "degraded")
        self.assertEqual(kl.floor_class(self.summary(top1=87.9), self.EXACT, loose), "degraded")

    def test_the_lab_numbers(self):
        # Strata default q4_0 against the floor of the lab (numerics.md 1.6): mean 0.0328 = 1.65x, p95 0.1522 = 1.76x, top-1 95.1: within.
        # WMMA off: mean 0.0372 = 1.87x, p95 0.1671 = 1.93x, top-1 94.6 (floor 96.1 - 1.5): within too.
        for mean, p95, top1 in ((0.0328, 0.1522, 95.1), (0.0372, 0.1671, 94.6)):
            self.assertEqual(kl.floor_class(self.summary(mean, p95, top1), FLOOR, RULES_KL), "within")
        self.assertEqual(kl.floor_class(self.summary(0.0328 * 2, 0.1522, 95.1), FLOOR, RULES_KL), "worse")


class GateTest(unittest.TestCase):
    def test_gate_arithmetic_of_the_lab(self):
        # the gate of 2026-12-05, arm B against the blocking arms (numerics.md 1.6): ratio 0.992, top-1 -0.38 points, PASS
        g = kl.gate(scaled_points(mean=0.03424, top1=94.77), scaled_points(mean=0.03453, top1=95.15), FLOOR, rules.DEFAULTS["kl"])
        self.assertAlmostEqual(g["ratio"], 0.992, places=3)
        self.assertAlmostEqual(g["top1_points"], -0.38, places=2)
        self.assertTrue(g["pass"])
        self.assertEqual(g["reasons"], [])
        self.assertAlmostEqual(g["arm"]["mean"], 0.03424, places=12)
        self.assertAlmostEqual(g["base"]["mean"], 0.03453, places=12)
        self.assertAlmostEqual(g["arm"]["top1"], 94.77, places=9)
        self.assertAlmostEqual(g["base"]["top1"], 95.15, places=9)
        self.assertAlmostEqual(g["p95_ratio"], 0.03424 / 0.03453, places=9)  # the two runs have the same shape
        self.assertEqual(g["floor"], "within")
        self.assertEqual((g["flips"]["arm"], g["flips"]["base"], g["flips"]["diff"]), (0, 0, 0))
        self.assertLess(g["paired"]["mean"], 0.0)  # the arm is a little closer to the reference than the base
        self.assertEqual(set(g), {"pass", "reasons", "ratio", "p95_ratio", "top1_points", "flips", "paired", "floor", "arm", "base", "limits", "spread", "within_noise", "exact"})

    def test_the_second_arm_of_the_lab(self):
        g = kl.gate(scaled_points(mean=0.03368, top1=95.05), scaled_points(mean=0.03453, top1=95.15), FLOOR, RULES_KL)
        self.assertAlmostEqual(g["ratio"], 0.975, places=3)
        self.assertAlmostEqual(g["top1_points"], -0.10, places=2)
        self.assertTrue(g["pass"])

    @staticmethod
    def uniform(per_prompt_values: list, prompts: int = 10, **flags) -> list:
        """`prompts` prompts, each with `per_prompt_values` as its KL at positions 10, 11, ..."""
        return [point("p%d" % i, 10 + j, value, **flags) for i in range(prompts) for j, value in enumerate(per_prompt_values)]

    def test_gate_fails_on_p95_alone(self):
        base = self.uniform([0.02] * 10)
        arm = self.uniform([0.01] * 9 + [0.11])  # the same mean, 0.02: ten of the 100 positions carry it
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertAlmostEqual(g["ratio"], 1.0, places=9)
        self.assertGreater(g["p95_ratio"], 1.1)
        self.assertEqual(g["top1_points"], 0.0)
        self.assertFalse(g["pass"])
        self.assertEqual(len(g["reasons"]), 1)
        self.assertIn("p95", g["reasons"][0])

    def test_gate_fails_on_the_mean_ratio_alone(self):
        # the tail of 10 positions in 100 is the same, so the p95 does not move; the 90 others are 30 % higher
        base = self.uniform([0.01] * 9 + [0.1])
        arm = self.uniform([0.013] * 9 + [0.1])
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertAlmostEqual(g["ratio"], 0.0217 / 0.019, places=9)
        self.assertGreater(g["ratio"], 1.1)
        self.assertAlmostEqual(g["p95_ratio"], 1.0, places=12)
        self.assertEqual(g["top1_points"], 0.0)
        self.assertFalse(g["pass"])
        self.assertEqual(len(g["reasons"]), 1)
        self.assertIn("mean", g["reasons"][0])

    def test_gate_fails_on_top1_alone(self):
        base = self.uniform([0.02] * 10)
        arm = self.uniform([0.02] * 10)
        for found in arm[:8]:  # 8 of 100 positions disagree: -8 points
            found["top1"] = False
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertEqual((g["ratio"], g["p95_ratio"], g["top1_points"]), (1.0, 1.0, -8.0))
        self.assertFalse(g["pass"])
        self.assertEqual(len(g["reasons"]), 1)
        self.assertIn("top-1", g["reasons"][0])

    def test_top1_exactly_at_the_rule_passes_and_below_it_fails(self):
        base = self.uniform([0.02] * 20)  # 200 positions: one position is 0.5 points
        arm = self.uniform([0.02] * 20)
        arm[0]["top1"] = False
        self.assertTrue(kl.gate(arm, base, FLOOR, RULES_KL)["pass"])  # -0.5 points
        arm[1]["top1"] = False
        self.assertFalse(kl.gate(arm, base, FLOOR, RULES_KL)["pass"])  # -1.0 points

    def test_a_ratio_exactly_at_the_rule_passes_and_above_it_fails(self):
        # 0.625 / 0.5 is 1.25 exactly in binary, so the edge of the rule is the edge of the arithmetic
        rules_kl = dict(RULES_KL, max_ratio=1.25, max_p95_ratio=1.25)
        base = self.uniform([0.5] * 10)
        g = kl.gate(self.uniform([0.625] * 10), base, FLOOR, rules_kl)
        self.assertEqual((g["ratio"], g["p95_ratio"]), (1.25, 1.25))
        self.assertTrue(g["pass"], g["reasons"])
        self.assertFalse(kl.gate(self.uniform([0.6250001] * 10), base, FLOOR, rules_kl)["pass"])

    def test_the_numbers_of_the_rules_are_the_ones_used(self):
        base = self.uniform([0.5] * 10)
        arm = self.uniform([0.55] * 10)
        self.assertFalse(kl.gate(arm, base, FLOOR, dict(RULES_KL, max_ratio=1.09, max_p95_ratio=1.2))["pass"])
        self.assertFalse(kl.gate(arm, base, FLOOR, dict(RULES_KL, max_ratio=1.2, max_p95_ratio=1.09))["pass"])
        self.assertTrue(kl.gate(arm, base, FLOOR, dict(RULES_KL, max_ratio=1.2, max_p95_ratio=1.2))["pass"])
        worse = self.uniform([0.5] * 10)
        for found in worse[:3]:  # 3 of 100 positions: -3 points
            found["top1"] = False
        self.assertFalse(kl.gate(worse, base, FLOOR, RULES_KL)["pass"])
        self.assertTrue(kl.gate(worse, base, FLOOR, dict(RULES_KL, top1_points=3.0))["pass"])

    def test_gate_fails_when_flips_rise_beyond_the_interval(self):
        # 20 prompts, a confident flip at the first position of 12 of them for the arm and none for the base. The top-1 agreement is the same on
        # both sides (the base's argmaxes differ there too, but by less than a nat), so the flips are what is left.
        arm = self.uniform([0.02] * 10, prompts=20)
        base = self.uniform([0.02] * 10, prompts=20)
        for found in arm:
            if found["pos"] == 10 and int(found["name"][1:]) < 12:
                found.update(top1=False, flip=True)
        for found in base:
            if found["pos"] == 10 and int(found["name"][1:]) < 12:
                found.update(top1=False)
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertEqual((g["flips"]["arm"], g["flips"]["base"], g["flips"]["diff"]), (12, 0, 12))
        self.assertGreater(g["flips"]["low"], 0)
        self.assertEqual((g["ratio"], g["p95_ratio"], g["top1_points"]), (1.0, 1.0, 0.0))
        self.assertFalse(g["pass"])
        self.assertEqual(len(g["reasons"]), 1)
        self.assertIn("flips", g["reasons"][0])

    def test_one_flip_more_is_inside_the_interval_and_passes(self):
        base = self.uniform([0.02] * 10)
        arm = self.uniform([0.02] * 10)
        arm[0].update(top1=False, flip=True)
        base[0].update(top1=False)
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertEqual(g["flips"]["diff"], 1)
        self.assertLessEqual(g["flips"]["low"], 0)
        self.assertTrue(g["pass"], g["reasons"])

    def test_every_failed_check_has_a_reason(self):
        base = self.uniform([0.02] * 10, prompts=20)
        arm = self.uniform([0.04] * 10, prompts=20)
        for found in arm:
            found["top1"] = found["pos"] != 10
            found["flip"] = found["pos"] == 10
        for found in base:
            found["top1"] = found["pos"] != 10
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertFalse(g["pass"])
        self.assertEqual(len(g["reasons"]), 3)  # the mean, the p95 and the flips (the top-1 is the same on both sides)
        self.assertEqual(g["top1_points"], 0.0)

    def test_the_floor_is_reported_and_does_not_decide(self):
        base = self.uniform([0.02] * 10)
        arm = self.uniform([0.02] * 10)
        far = {"mean": 0.001, "p95": 0.001, "top1": 99.9}  # the arm is degraded by the floor, and the same as its base
        g = kl.gate(arm, base, far, RULES_KL)
        self.assertEqual(g["floor"], "degraded")
        self.assertTrue(g["pass"])

    def test_the_first_token_rows_are_reported_and_not_judged(self):
        base = self.uniform([0.02] * 10) + [point("p%d" % i, 9, 0.05, first=True) for i in range(10)]
        arm = self.uniform([0.02] * 10) + [point("p%d" % i, 9, 5.0, top1=False, first=True) for i in range(10)]
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertTrue(g["pass"])
        self.assertEqual((g["arm"]["first"]["n"], g["arm"]["first"]["mean"], g["arm"]["first"]["top1"]), (10, 5.0, 0.0))
        self.assertEqual(g["base"]["first"]["mean"], 0.05)

    def disagreeing(self, positions: int, value: float = 0.0) -> list:
        """100 positions at `value` whose first `positions` have another argmax (so a top-1 rate of 100 - positions percent), and no confident flip."""
        found = self.uniform([value] * 10)
        for point_ in found[:positions]:
            point_["top1"] = False
        return found

    def test_a_baseline_that_is_exact_is_judged_by_absolute_limits_not_by_ratios(self):
        """A baseline of exactly 0 (a strata-q4 base that repeated itself bit for bit) gives no scale: its ratios are undefined, so
        the gate asks for a mean KL20 of at most `zero_floor_kl_max` and a top-1 rate of at least `zero_floor_top1_min_pct` instead (the gate of the user's route-prior
        study of 2026-11-29: 0.01 and 97 %), and the confident flips are judged as always."""
        exact = self.uniform([0.0] * 10)
        g = kl.gate(self.disagreeing(2, 0.005), exact, FLOOR, RULES_KL)  # mean 0.005, top-1 98 %
        self.assertEqual((g["pass"], g["reasons"], g["ratio"], g["p95_ratio"], g["top1_points"]), (True, [], None, None, -2.0))
        json.dumps(g, allow_nan=False)  # a file never holds Infinity or NaN
        g = kl.gate(self.disagreeing(2, 0.02), exact, FLOOR, RULES_KL)  # mean 0.02: above the limit
        self.assertEqual((g["pass"], len(g["reasons"])), (False, 1))
        self.assertEqual(g["reasons"][0], "the mean KL20 is 0.02, above the limit of 0.01 that a baseline that reproduced itself exactly has (kl.zero_floor_kl_max)")
        g = kl.gate(self.disagreeing(4, 0.005), exact, FLOOR, RULES_KL)  # top-1 96 %: below the limit
        self.assertEqual((g["pass"], len(g["reasons"])), (False, 1))
        self.assertEqual(g["reasons"][0], "the top-1 agreement is 96.00 %, below the limit of 97 % that a baseline that reproduced itself exactly has (kl.zero_floor_top1_min_pct)")
        g = kl.gate(self.disagreeing(4, 0.02), exact, FLOOR, RULES_KL)
        self.assertEqual([reason.split(" is ")[0] for reason in g["reasons"]], ["the mean KL20", "the top-1 agreement"])
        json.dumps(g, allow_nan=False)

    def test_an_arm_that_is_exact_too_passes_with_the_ratio_one_and_the_limits_are_inclusive(self):
        exact = self.uniform([0.0] * 10)
        g = kl.gate(exact, exact, FLOOR, RULES_KL)
        self.assertEqual((g["ratio"], g["p95_ratio"], g["pass"], g["reasons"]), (1.0, 1.0, True, []))
        self.assertTrue(kl.gate(self.disagreeing(3, 0.01), exact, FLOOR, RULES_KL)["pass"])  # exactly 0.01 and exactly 97 %
        self.assertFalse(kl.gate(self.disagreeing(3, 0.0100001), exact, FLOOR, RULES_KL)["pass"])
        self.assertFalse(kl.gate(self.disagreeing(4, 0.01), exact, FLOOR, RULES_KL)["pass"])

    def test_the_limits_are_the_rules(self):
        exact = self.uniform([0.0] * 10)
        arm = self.disagreeing(4, 0.02)
        self.assertFalse(kl.gate(arm, exact, FLOOR, RULES_KL)["pass"])
        self.assertTrue(kl.gate(arm, exact, FLOOR, dict(RULES_KL, zero_floor_kl_max=0.02, zero_floor_top1_min_pct=96.0))["pass"])
        self.assertFalse(kl.gate(arm, exact, FLOOR, dict(RULES_KL, zero_floor_kl_max=0.02, zero_floor_top1_min_pct=96.5))["pass"])
        self.assertFalse(kl.gate(arm, exact, FLOOR, dict(RULES_KL, zero_floor_kl_max=0.019, zero_floor_top1_min_pct=96.0))["pass"])

    def test_the_confident_flips_are_judged_beside_the_limits_of_an_exact_baseline(self):
        exact = self.uniform([0.0] * 10, prompts=20)
        arm = self.uniform([0.001] * 10, prompts=20)  # inside both limits
        for found in arm:
            if found["pos"] == 10 and int(found["name"][1:]) < 12:  # a confident flip at the first position of 12 of 20 prompts: 6 % of the positions
                found.update(top1=False, flip=True)
        g = kl.gate(arm, exact, FLOOR, RULES_KL)
        self.assertEqual((g["flips"]["arm"], g["flips"]["base"]), (12, 0))
        self.assertGreater(g["flips"]["low"], 0)
        self.assertFalse(g["pass"])
        self.assertEqual(sorted(reason.split(" ")[1] for reason in g["reasons"]), ["flips", "top-1"])  # the top-1 is at 94 %: its limit is named too

    def test_a_baseline_that_is_not_exact_keeps_the_ratio_rules(self):
        """A floor of 0.0001 is a scale: 0.005 is 50 times it, whatever the absolute limits would say."""
        base = self.uniform([0.0001] * 10)
        g = kl.gate(self.uniform([0.005] * 10), base, FLOOR, RULES_KL)
        self.assertFalse(g["pass"])
        self.assertAlmostEqual(g["ratio"], 50.0, places=9)
        self.assertTrue(all("zero_floor" not in reason for reason in g["reasons"]))
        self.assertTrue(any("times the baseline's" in reason for reason in g["reasons"]))
        self.assertTrue(kl.gate(self.uniform([0.00011] * 10), base, FLOOR, RULES_KL)["pass"])
        tiny = kl.gate(self.disagreeing(2, 0.0001), base, FLOOR, RULES_KL)  # 98 % is inside the absolute limit and outside the relative one
        self.assertFalse(tiny["pass"])
        self.assertRegex(tiny["reasons"][0], "top-1 agreement is 2.00 points below the baseline's")

    def test_the_floor_class_against_a_floor_of_zero_is_read_from_the_limits(self):
        zero = {"mean": 0.0, "p95": 0.0, "top1": 100.0}
        inside = kl.summary(self.disagreeing(2, 0.005))
        outside = kl.summary(self.disagreeing(2, 0.02))
        self.assertEqual((kl.floor_class(kl.summary(self.uniform([0.0] * 10)), zero, RULES_KL), kl.floor_class(inside, zero, RULES_KL),
                          kl.floor_class(outside, zero, RULES_KL)), ("within", "within", "degraded"))

    def test_a_baseline_whose_p95_alone_is_zero_has_no_p95_ratio_for_a_worse_arm_but_a_mean_ratio(self):
        def run(zeros: int) -> list:  # 100 positions: `zeros` exact ones, the others 0.5
            return [point("p%d" % (i % 10), i, 0.0 if i < zeros else 0.5) for i in range(100)]

        base = run(98)  # mean 0.01, and the p95 sits among the zeros
        g = kl.gate(base, base, FLOOR, RULES_KL)
        self.assertEqual((g["base"]["p95"], g["p95_ratio"], g["pass"]), (0.0, 1.0, True))
        g = kl.gate(run(90), base, FLOOR, RULES_KL)  # mean 0.05, p95 0.5
        self.assertEqual((g["p95_ratio"], g["pass"]), (None, False))
        self.assertAlmostEqual(g["ratio"], 5.0, places=9)
        self.assertEqual(len(g["reasons"]), 2)
        self.assertTrue(any("mean KL20 is 5" in reason for reason in g["reasons"]))
        self.assertTrue(any("baseline's p95 KL20 is 0" in reason and "undefined" in reason for reason in g["reasons"]))
        json.dumps(g, allow_nan=False)

    def test_several_base_runs_pooled_are_averaged_for_the_paired_difference(self):
        arm = self.uniform([0.3] * 10)
        run_one = self.uniform([0.1] * 10)
        run_two = self.uniform([0.3] * 10)
        g = kl.gate(arm, run_one + run_two, FLOOR, RULES_KL)
        self.assertAlmostEqual(g["paired"]["mean"], 0.1, places=12)  # 0.3 against the base's 0.2, not against the last run's 0.3
        self.assertAlmostEqual(g["ratio"], 0.3 / 0.2, places=12)

    def test_the_rules_set_the_bootstrap(self):
        base = self.uniform([0.02, 0.03] * 5)
        arm = self.uniform([0.03, 0.02] * 5)
        small = dict(RULES_KL, bootstrap=40, seed=3)
        self.assertEqual(kl.gate(arm, base, FLOOR, small)["paired"], kl.paired(arm, base, 40, 3))
        self.assertEqual(kl.gate(arm, base, FLOOR, small)["flips"], kl.flip_difference(arm, base, 40, 3))

    def test_the_gate_is_repeatable(self):
        base = self.uniform([0.02, 0.03] * 5)
        arm = self.uniform([0.03, 0.02] * 5)
        self.assertEqual(kl.gate(arm, base, FLOOR, RULES_KL), kl.gate(arm, base, FLOOR, RULES_KL))

    def test_the_inputs_are_not_changed(self):
        base = self.uniform([0.02, 0.03] * 5)
        arm = self.uniform([0.03, 0.02] * 5)
        before = ([dict(p) for p in arm], [dict(p) for p in base])
        kl.gate(arm, base, FLOOR, RULES_KL)
        self.assertEqual((arm, base), before)

    def test_an_arm_and_a_base_over_other_positions_are_not_compared(self):
        base = self.uniform([0.02] * 10)
        with self.assertRaisesRegex(kl.KLError, "same positions"):
            kl.gate(base[:-1], base, FLOOR, RULES_KL)
        with self.assertRaisesRegex(kl.KLError, "same positions"):
            kl.gate(base, base[1:], FLOOR, RULES_KL)

    def test_the_result_is_plain_data(self):
        import json

        g = kl.gate(self.uniform([0.03, 0.02] * 5), self.uniform([0.02, 0.03] * 5), FLOOR, RULES_KL)
        self.assertEqual(json.loads(json.dumps(g)), g)


class WhatKl20DoesNotSeeTest(unittest.TestCase):
    """The finding of 2026-12-18 (07, 7): KL20 renormalises over the reference's top 20, so mass that an engine moves to an id outside them, an end-of-text or a garbage token
    for example, does not show in it. Each point has the change of the logprob of the reference's own next token and the mass outside; `summary` has their means."""

    def pair(self, ref_top: dict, eng_top: dict, target: int = 100):
        ref_row, eng_row = row(ref_top, pos=3, target=target), row(eng_top, pos=3, target=target)
        found = kl.positions({"a": [ref_row]}, {"a": [eng_row]}, {"a": 3}, 1.0)[0]
        return ref_row, eng_row, found

    def test_an_engine_that_moves_thirty_percent_of_its_mass_outside_the_top_20_has_a_kl20_of_zero(self):
        weights = [math.exp(-0.35 * i) for i in range(25)]
        norm = math.fsum(weights) / 0.97  # 97 % of the reference's mass is in the 25 ids its row lists, 3 % is the tail it does not
        ref_top = {100 + i: math.log(weight / norm) for i, weight in enumerate(weights)}  # the first 20 are the reference's top 20
        top20 = math.fsum(math.exp(lp) for lp in list(ref_top.values())[:20])
        # the engine keeps the reference's top 20 in proportion at 70 % of the mass and spreads 30 % over ten ids that the reference does not list: no id of them is its argmax
        eng_top = {id_: lp + math.log(0.7 / top20) for id_, lp in list(ref_top.items())[:20]}
        eng_top.update({900 + i: math.log(0.03) for i in range(10)})
        ref_row, eng_row, found = self.pair(ref_top, eng_top)
        self.assertLess(found["kl"], 1e-12)  # KL20 cannot see it
        self.assertTrue(found["top1"] and not found["flip"])  # nor can the top-1 or the flips
        self.assertAlmostEqual(found["outside"], 0.3, places=9)
        self.assertAlmostEqual(found["ref_outside"], 1.0 - top20, places=12)
        self.assertLess(found["ref_outside"], 0.1)  # the reference's own mass outside its top 20 is the tail
        self.assertAlmostEqual(found["dlp_target"], math.log(0.7 / top20), places=12)  # the reference's own token lost its mass in proportion
        self.assertLess(found["dlp_target"], -0.3)

    def test_a_row_that_is_the_references_has_no_change_and_the_same_outside_mass(self):
        top = {100 + i: -0.1 - 0.35 * i for i in range(25)}
        _, _, found = self.pair(top, dict(top))
        self.assertEqual((found["kl"], found["dlp_target"], found["outside"]), (0.0, 0.0, found["ref_outside"]))

    def test_the_outside_mass_is_what_the_listed_top_ids_leave_and_never_below_zero(self):
        ref_top = {1: -0.5, 2: -1.0, 3: -2.0}
        eng_top = {1: -0.5, 2: -1.0, 3: -0.2, 4: -9.0}  # more than 1 in all: float noise must not give a negative mass
        _, _, found = self.pair(ref_top, eng_top, target=1)
        self.assertEqual(found["outside"], 0.0)
        self.assertAlmostEqual(found["ref_outside"], max(0.0, 1.0 - math.exp(-0.5) - math.exp(-1.0) - math.exp(-2.0)), places=12)

    def test_a_row_with_no_target_has_no_change_of_it(self):
        ref_row = kl.Row(3, 7, math.nan, 1, -0.5, {1: -0.5, 2: -1.0})
        eng_row = kl.Row(3, 7, math.nan, 1, -0.5, {1: -0.5, 2: -1.0})
        found = kl.positions({"a": [ref_row]}, {"a": [eng_row]}, {"a": 3}, 1.0)[0]
        self.assertIsNone(found["dlp_target"])
        self.assertIsNone(kl.summary([found, {**found, "first": True}])["target_lp_change"])

    def test_the_summary_has_the_means_over_the_continuation_only(self):
        found = [{**point("a", 10, 0.1), "dlp_target": -0.2, "outside": 0.1, "ref_outside": 0.02}, {**point("a", 11, 0.1), "dlp_target": -0.4, "outside": 0.3, "ref_outside": 0.04},
                 {**point("a", 9, 5.0, first=True), "dlp_target": -9.0, "outside": 0.9, "ref_outside": 0.9}]
        found = kl.summary(found)
        self.assertAlmostEqual(found["target_lp_change"], -0.3, places=12)
        self.assertAlmostEqual(found["outside_mass"], 0.2, places=12)
        self.assertAlmostEqual(found["ref_outside_mass"], 0.03, places=12)

    def test_points_without_the_numbers_give_none_not_an_error(self):
        found = kl.summary(points_for({"a": [0.1, 0.2]}))
        self.assertEqual((found["target_lp_change"], found["outside_mass"], found["ref_outside_mass"]), (None, None, None))


class PartsTest(unittest.TestCase):
    """A model that thinks whatever the request says has a reference continuation of a thought and an answer. `by_part` cuts the points of a run at the closing marker."""

    LENGTHS = {"a": 3, "b": 5}

    def points(self) -> list:
        # a: P = 3, rows at 2 (the first token), 3, 4, 5, 6; b: P = 5, rows at 4 (first), 5, 6
        return ([point("a", pos, 0.1 * pos, first=pos == 2) for pos in range(2, 7)] + [point("b", pos, 0.2, first=pos == 4) for pos in range(4, 7)])

    def test_the_closing_marker_is_the_last_token_of_the_thought_and_the_rest_is_the_answer(self):
        # a's continuation: [open, t, t, close, answer, answer, ...]: the marker is at index 3, whose row is at position P - 1 + 3 = 5
        found = kl.by_part(self.points(), self.LENGTHS, {"a": 3})
        self.assertEqual([(p["name"], p["pos"]) for p in found["thought"]], [("a", 2), ("a", 3), ("a", 4), ("a", 5)])
        self.assertEqual([(p["name"], p["pos"]) for p in found["answer"]], [("a", 6), ("b", 4), ("b", 5), ("b", 6)])  # b has no thought: all of it is answer

    def test_no_closes_is_all_answer(self):
        found = kl.by_part(self.points(), self.LENGTHS, {})
        self.assertEqual((len(found["thought"]), len(found["answer"])), (0, 8))

    def test_a_thought_that_never_closed_is_all_thought(self):
        found = kl.by_part(self.points(), self.LENGTHS, {"a": 4, "b": 2})  # the index of the last token of each continuation
        self.assertEqual(len(found["answer"]), 0)

    def test_a_prompt_without_a_length_is_an_error(self):
        with self.assertRaisesRegex(kl.KLError, "prompt 'a' has no prompt length"):
            kl.by_part(self.points(), {"b": 5}, {})

    def test_each_part_has_its_own_summary(self):
        found = kl.by_part(self.points(), self.LENGTHS, {"a": 3})
        self.assertAlmostEqual(kl.summary(found["thought"])["mean"], math.fsum([0.3, 0.4, 0.5]) / 3, places=12)  # the first row is apart
        self.assertEqual(kl.summary(found["answer"])["n"], 3)  # the answer's rows: a's last and b's two (b's first row is apart)


class WhatTheOwnerReadsTest(unittest.TestCase):
    """The limits are the user's to set, model by model. The gate keeps its verdicts and says, beside them, each check with its limit, whether an arm that is exact is exact,
    how far apart the floor's two correct runs are and whether the arm is within that distance."""

    def uniform(self, values, prompts=10, top1=True):
        return [point("p%d" % p, 10 + i, value, top1=top1) for p in range(prompts) for i, value in enumerate(values)]

    def test_every_check_is_listed_with_its_value_its_limit_and_its_rule(self):
        g = kl.gate(self.uniform([0.03, 0.04] * 5), self.uniform([0.02, 0.03] * 5), FLOOR, RULES_KL)
        checks = {item["check"]: item for item in g["limits"]}
        self.assertEqual(list(checks), ["mean", "p95", "top1", "flips"])
        self.assertAlmostEqual(checks["mean"]["value"], 0.035 / 0.025, places=12)
        self.assertEqual((checks["mean"]["op"], checks["mean"]["limit"], checks["mean"]["rule"], checks["mean"]["pass"]), ("<=", 1.1, "kl.max_ratio", False))
        self.assertEqual((checks["p95"]["rule"], checks["p95"]["limit"]), ("kl.max_p95_ratio", 1.1))
        self.assertEqual((checks["top1"]["value"], checks["top1"]["limit"], checks["top1"]["rule"], checks["top1"]["pass"]), (0.0, 0.5, "kl.top1_points", True))
        self.assertTrue(checks["flips"]["pass"])
        self.assertEqual([item["check"] for item in g["limits"] if not item["pass"]], ["mean", "p95"])
        self.assertEqual(len(g["reasons"]), 2)
        json.dumps(g, allow_nan=False)

    def test_the_checks_of_an_exact_baseline_are_the_absolute_limits(self):
        exact = self.uniform([0.0] * 10)
        arm = self.uniform([0.037] * 10, top1=True)
        for index, found in enumerate(arm):
            if index % 25 == 0:  # 4 % of the positions disagree: 96 %
                found["top1"] = False
        g = kl.gate(arm, exact, FLOOR, RULES_KL)
        checks = {item["check"]: item for item in g["limits"]}
        self.assertEqual(list(checks), ["mean", "top1", "flips"])
        self.assertEqual((checks["mean"]["limit"], checks["mean"]["rule"], checks["mean"]["pass"]), (0.01, "kl.zero_floor_kl_max", False))
        self.assertEqual((checks["top1"]["op"], checks["top1"]["limit"], checks["top1"]["rule"], checks["top1"]["pass"]), (">=", 97.0, "kl.zero_floor_top1_min_pct", False))
        self.assertEqual((g["spread"], g["within_noise"]), (None, None))  # a floor of one run against another has no spread

    def test_an_arm_that_is_exact_against_an_exact_baseline_says_so_and_one_that_is_merely_inside_the_limits_does_not(self):
        exact = self.uniform([0.0] * 10)
        self.assertIs(kl.gate(exact, exact, FLOOR, RULES_KL)["exact"], True)
        close = kl.gate(self.uniform([0.001] * 10), exact, FLOOR, RULES_KL)  # inside both limits, and not exact
        self.assertEqual((close["pass"], close["exact"]), (True, False))
        self.assertIsNone(kl.gate(self.uniform([0.03] * 10), self.uniform([0.02] * 10), FLOOR, RULES_KL)["exact"])  # a baseline that is not exact: nothing to be exact against

    def test_an_undefined_ratio_is_a_check_that_failed_and_has_no_value(self):
        base = [point("p%d" % (i % 10), i, 0.0 if i < 98 else 0.5) for i in range(100)]  # the p95 sits among the zeros: the baseline's p95 is 0
        arm = [point("p%d" % (i % 10), i, 0.0 if i < 90 else 0.5) for i in range(100)]
        g = kl.gate(arm, base, FLOOR, RULES_KL)
        checks = {item["check"]: item for item in g["limits"]}
        self.assertEqual((checks["p95"]["value"], checks["p95"]["pass"], checks["p95"]["rule"]), (None, False, "kl.max_p95_ratio"))
        json.dumps(g, allow_nan=False)

    def test_the_spread_is_how_far_apart_the_floors_two_runs_are(self):
        batch = {"n": 10, "mean": 0.0194, "median": 0.0, "p95": 0.0832, "max": 1.0, "top1": 95.9, "flips": 0}
        decode = {"n": 10, "mean": 0.0204, "median": 0.0, "p95": 0.0903, "max": 1.0, "top1": 96.3, "flips": 0}
        floor = {**kl.floor(batch, decode), "batch": batch, "decode": decode}
        g = kl.gate(self.uniform([0.02, 0.03] * 5), self.uniform([0.02, 0.03] * 5), floor, RULES_KL)
        self.assertAlmostEqual(g["spread"]["mean"], 0.001, places=12)
        self.assertAlmostEqual(g["spread"]["p95"], 0.0071, places=12)
        self.assertAlmostEqual(g["spread"]["top1"], 0.4, places=9)

    def test_a_correct_reordering_that_the_limits_fail_is_within_the_noise_of_the_floor(self):
        """The finding of 2026-12-18 (05, 3): on gemma-4-26b the file's own batch run, as the arm, fails the gate against its token by token run (mean 1.154 times, p95
        1.142 times, limits 1.1) although both are correct engines. The verdict stays the user's limits; `within_noise` says that the arm is no further from the baseline
        than the two runs are from each other."""
        batch = {"n": 10, "mean": 0.0462, "median": 0.0, "p95": 0.2054, "max": 1.0, "top1": 95.0, "flips": 0}
        decode = {"n": 10, "mean": 0.0400, "median": 0.0, "p95": 0.1800, "max": 1.0, "top1": 95.2, "flips": 0}
        floor = {**kl.floor(batch, decode), "batch": batch, "decode": decode}
        arm = [{**found, "kl": found["kl"] * 1.154} for found in self.uniform([0.04] * 10)]  # the baseline's mean is 0.04: the arm's is 0.04616
        base = self.uniform([0.04] * 10)
        g = kl.gate(arm, base, floor, RULES_KL)
        self.assertFalse(g["pass"])
        self.assertAlmostEqual(g["ratio"], 1.154, places=9)
        self.assertTrue(g["within_noise"])  # the spread of the mean is 0.0062: the arm is 0.00616 above the baseline
        far = [{**found, "kl": found["kl"] * 1.4} for found in self.uniform([0.04] * 10)]  # 0.016 above: three times what the two runs differ by
        self.assertFalse(kl.gate(far, base, floor, RULES_KL)["within_noise"])

    def test_the_top1_drop_is_read_against_the_spread_too(self):
        batch = {"n": 10, "mean": 0.02, "median": 0.0, "p95": 0.08, "max": 1.0, "top1": 96.0, "flips": 0}
        decode = {"n": 10, "mean": 0.02, "median": 0.0, "p95": 0.08, "max": 1.0, "top1": 95.2, "flips": 0}  # 0.8 points apart
        floor = {**kl.floor(batch, decode), "batch": batch, "decode": decode}
        base = self.uniform([0.02] * 10)
        arm = self.uniform([0.02] * 10)
        for index, found in enumerate(arm):
            if index % 50 == 0:  # 2 % of the positions disagree: 2 points below the base's 100 %
                found["top1"] = False
        g = kl.gate(arm, base, floor, RULES_KL)
        self.assertFalse(g["pass"])
        self.assertFalse(g["within_noise"])  # 2 points are more than 0.8 and more than the 0.5 of the rule


if __name__ == "__main__":
    unittest.main()
