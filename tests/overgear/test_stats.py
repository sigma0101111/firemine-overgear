from __future__ import annotations

import itertools
import unittest

from overgear import stats


class MedianTest(unittest.TestCase):
    def test_odd_and_even_counts(self):
        self.assertEqual(stats.median([5, 1, 3]), 3)
        self.assertEqual(stats.median([4, 1, 3, 2]), 2.5)

    def test_returns_a_float(self):
        self.assertIsInstance(stats.median([5, 1, 3]), float)


class DescribeTest(unittest.TestCase):
    def test_describe_reports_worst(self):
        self.assertEqual(stats.describe([5, 1, 3]), {"n": 3, "median": 3, "min": 1, "max": 5, "worst": 1})

    def test_one_run(self):
        self.assertEqual(stats.describe([42.0]), {"n": 1, "median": 42.0, "min": 42.0, "max": 42.0, "worst": 42.0})


class VerdictTest(unittest.TestCase):
    def test_df2_code_is_faster(self):        # w5 F: MTP 125.7/125.6 vs DF2 172.8/163.8
        v = stats.verdict([[125.7], [125.6]], [[172.8], [163.8]])
        self.assertEqual(v["word"], "faster")
        self.assertAlmostEqual(v["pooled_diff"], 42.65, places=2)

    def test_df2_italian_r2_is_slower(self):  # w2 R2: MTP 82.0/88.1 vs DF2 73.3/75.9
        v = stats.verdict([[82.0], [88.1]], [[73.3], [75.9]])
        self.assertEqual(v["word"], "slower")
        self.assertAlmostEqual(v["pooled_diff"], -10.45, places=2)

    def test_w4_is_no_difference(self):       # w4 F: MTP 87.1/83.6 vs DF2 87.7/81.7
        self.assertEqual(stats.verdict([[87.1], [83.6]], [[87.7], [81.7]])["word"], "no difference measured")

    def test_gap_larger_than_gain_is_no_difference(self):
        self.assertEqual(stats.verdict([[100], [110]], [[112], [113]])["word"], "no difference measured")

    def test_new_gap_larger_than_gain_is_no_difference(self):
        self.assertEqual(stats.verdict([[100], [101]], [[110], [130]])["word"], "no difference measured")

    def test_three_percent_floor(self):
        self.assertEqual(stats.verdict([[100.0], [100.1]], [[102.0], [102.1]])["word"], "no difference measured")

    def test_three_percent_floor_is_a_parameter(self):
        v = stats.verdict([[100.0], [100.1]], [[102.0], [102.1]], min_rel=0.01)
        self.assertEqual(v["word"], "faster")

    def test_slower_has_the_same_floor(self):
        self.assertEqual(stats.verdict([[102.0], [102.1]], [[100.0], [100.1]])["word"], "no difference measured")

    def test_overlapping_arms_are_no_difference(self):
        # the pooled gain is large but one new arm sits under one old arm
        self.assertEqual(stats.verdict([[100], [120]], [[90], [160]])["word"], "no difference measured")

    def test_medians_of_runs_decide_not_single_runs(self):
        # the outlier comes first, so the first run, the mean and the median of every arm all differ
        v = stats.verdict([[300, 100, 100], [300, 101, 101]], [[10, 130, 131], [10, 131, 132]])
        self.assertEqual(v["word"], "faster")
        self.assertAlmostEqual(v["pooled_diff"], 30.0)

    def test_slower_blocked_by_the_old_gap(self):
        # pooled -19.5, old gap 20, new gap 1: only the old gap blocks
        v = stats.verdict([[100], [120]], [[90], [91]])
        self.assertAlmostEqual(v["pooled_diff"], -19.5)
        self.assertEqual(v["word"], "no difference measured")

    def test_slower_blocked_by_the_new_gap(self):
        # pooled -25.5, old gap 1, new gap 30: only the new gap blocks
        v = stats.verdict([[100], [101]], [[60], [90]])
        self.assertAlmostEqual(v["pooled_diff"], -25.5)
        self.assertEqual(v["word"], "no difference measured")

    def test_faster_overlap_alone_blocks_with_three_arms(self):
        # pooled +31.7 beats both gaps (30 and 25) and 3 %, but the new arm at 125 sits under the old arm at 130
        v = stats.verdict([[100], [100], [130]], [[125], [150], [150]])
        self.assertGreater(v["pooled_diff"], max(v["old_gap"], v["new_gap"]))
        self.assertGreater(v["rel"], stats.MIN_REL)
        self.assertEqual(v["word"], "no difference measured")

    def test_slower_overlap_alone_blocks_with_three_arms(self):
        # the mirror: pooled -31.7 beats both gaps (25 and 30) and 3 %, but the new arm at 130 sits over the old arm at 125
        v = stats.verdict([[125], [150], [150]], [[100], [100], [130]])
        self.assertGreater(-v["pooled_diff"], max(v["old_gap"], v["new_gap"]))
        self.assertLess(v["rel"], -stats.MIN_REL)
        self.assertEqual(v["word"], "no difference measured")

    def test_three_arms_clear_of_each_other_are_faster_and_slower(self):
        self.assertEqual(stats.verdict([[100], [101], [102]], [[130], [131], [132]])["word"], "faster")
        self.assertEqual(stats.verdict([[130], [131], [132]], [[100], [101], [102]])["word"], "slower")

    def test_a_gain_equal_to_the_old_gap_is_no_difference(self):
        # pooled 10.0 == old gap 10.0: "exceeds" is strict
        v = stats.verdict([[100], [110]], [[114], [116]])
        self.assertEqual((v["pooled_diff"], v["old_gap"]), (10.0, 10.0))
        self.assertEqual(v["word"], "no difference measured")
        v = stats.verdict([[114], [116]], [[100], [110]])
        self.assertEqual((v["pooled_diff"], v["old_gap"], v["new_gap"]), (-10.0, 2.0, 10.0))
        self.assertEqual(v["word"], "no difference measured")

    def test_a_gain_equal_to_the_new_gap_is_no_difference(self):
        # pooled 14.0 == new gap 14.0
        v = stats.verdict([[100], [102]], [[108], [122]])
        self.assertEqual((v["pooled_diff"], v["new_gap"]), (14.0, 14.0))
        self.assertEqual(v["word"], "no difference measured")
        v = stats.verdict([[108], [122]], [[100], [102]])
        self.assertEqual((v["pooled_diff"], v["old_gap"]), (-14.0, 14.0))
        self.assertEqual(v["word"], "no difference measured")

    def test_a_gain_of_exactly_three_percent_is_no_difference(self):
        # the gain must exceed 3 % of the old value
        v = stats.verdict([[100.0], [100.0]], [[103.0], [103.0]])
        self.assertEqual(v["rel"], 0.03)
        self.assertEqual(v["word"], "no difference measured")
        v = stats.verdict([[100.0], [100.0]], [[97.0], [97.0]])
        self.assertEqual(v["rel"], -0.03)
        self.assertEqual(v["word"], "no difference measured")
        self.assertEqual(stats.verdict([[100.0], [100.0]], [[97.0], [97.0]], min_rel=0.02)["word"], "slower")

    def test_a_new_arm_equal_to_an_old_arm_is_no_difference(self):
        # the new arm at 130 equals the old arm at 130: "above every old arm" is strict. Both gaps and 3 % are beaten.
        v = stats.verdict([[100], [100], [130]], [[130], [150], [150]])
        self.assertGreater(v["pooled_diff"], max(v["old_gap"], v["new_gap"]))
        self.assertEqual(v["word"], "no difference measured")
        v = stats.verdict([[130], [150], [150]], [[100], [100], [130]])
        self.assertGreater(-v["pooled_diff"], max(v["old_gap"], v["new_gap"]))
        self.assertEqual(v["word"], "no difference measured")

    def test_reports_gaps_and_relative_change(self):
        v = stats.verdict([[100.0], [110.0]], [[150.0], [160.0]])
        self.assertEqual(set(v), {"word", "pooled_diff", "old_gap", "new_gap", "rel"})
        self.assertAlmostEqual(v["old_gap"], 10.0)
        self.assertAlmostEqual(v["new_gap"], 10.0)
        self.assertAlmostEqual(v["pooled_diff"], 50.0)
        self.assertAlmostEqual(v["rel"], 50.0 / 105.0)

    def test_empty_arms_are_refused_with_the_guard_message(self):
        # the guard's own message, not the StatisticsError (also a ValueError) of the fallback
        for old, new in (([], [[1.0]]), ([[1.0]], []), ([[]], [[1.0]]), ([[1.0]], [[]])):
            with self.assertRaisesRegex(ValueError, "at least one run"):
                stats.verdict(old, new)


class DecisionRuleTest(unittest.TestCase):
    """PROCEDURE.md, the decision rule of a campaign: keep a change only when the verdict is `faster` on a primary workload (`u2` or `u5`) and no other compared workload is `slower`.
    Of the 38 real A-B-B-A series with `u2` and `u5` evaluated, 7 had a different decision when the judged set was `w2,u2` than when it was the whole set."""

    def test_the_primary_workloads_are_the_owners_own_prose_and_code(self):
        self.assertEqual(stats.PRIMARY_WORKLOADS, ("u2", "u5"))

    def test_faster_on_a_primary_and_slower_on_none_keeps_the_change(self):
        for words in ({"u2": "faster", "u5": "no difference measured"}, {"u5": "faster"}, {"w1": "faster", "u2": "no difference measured", "u5": "faster", "w4": "no difference measured"},
                      {"u2": "faster", "u5": "not evaluated"}):
            with self.subTest(words):
                self.assertIsNone(stats.decision_problem(words))

    def test_a_slower_anywhere_refuses_it_even_when_a_primary_is_faster(self):
        """exams-e1-inkling's exam-strata-q8h-dense-port-2: `u2` +4.6 % faster, `u5` -37.7 % and `w4` -11.8 % slower."""
        self.assertEqual(stats.decision_problem({"u2": "faster", "u5": "slower", "w4": "slower"}), "the series says slower on u5, w4")
        self.assertEqual(stats.decision_problem({"u2": "faster", "w4": "slower"}), "the series says slower on w4")

    def test_a_faster_that_is_on_no_primary_does_not_keep_it(self):
        """A gain on `w5` or `w4` alone is the frozen prompt or the long one flattering the change (a real job got its numerics for +3.3 % on `w4`)."""
        self.assertEqual(stats.decision_problem({"u2": "no difference measured", "u5": "no difference measured", "w4": "faster"}),
                         "the series says faster on w4 alone, which is no primary workload (u2 and u5 are) and no prompt reading (a `.read` cell): u2: no difference measured, u5: no difference measured, w4: faster")
        self.assertEqual(stats.decision_problem({"u2": "no difference measured", "u5": "no difference measured"}),
                         "the series says faster on no workload (u2: no difference measured, u5: no difference measured)")
        self.assertEqual(stats.decision_problem({"u2": "not evaluated"}), "the series says faster on no workload (u2: not evaluated)")
        self.assertEqual(stats.decision_problem({}), "the series says faster on no workload ()")

    def test_a_read_cell_has_the_suffix_of_its_workload(self):
        self.assertEqual(stats.READ_SUFFIX, ".read")

    def test_a_faster_read_keeps_a_change_that_decode_does_not_move(self):
        """The user's wait on his coding load is 64 to 75 % the wait for the first token, and the prefill chunk acts on that alone: `chunk` was judged on decode and read `no difference
        measured` where its prompt reading moved."""
        for words in ({"u2": "no difference measured", "u5": "no difference measured", "w4": "no difference measured", "w4.read": "faster"},
                      {"w4.read": "faster"}, {"u2": "no difference measured", "u5": "no difference measured", "cc.read": "faster"},
                      {"u2": "faster", "u5": "no difference measured", "w4.read": "no difference measured"}, {"u2": "no difference measured", "w4.read": "faster", "cc.read": "not evaluated"}):
            with self.subTest(words):
                self.assertIsNone(stats.decision_problem(words))

    def test_a_slower_read_drops_a_change_that_decode_calls_faster(self):
        self.assertEqual(stats.decision_problem({"u2": "faster", "u5": "no difference measured", "w4": "no difference measured", "w4.read": "slower"}), "the series says slower on w4.read")
        self.assertEqual(stats.decision_problem({"u2": "faster", "w4.read": "slower", "cc.read": "slower"}), "the series says slower on w4.read, cc.read")
        self.assertEqual(stats.decision_problem({"w4.read": "faster", "u2": "slower"}), "the series says slower on u2")  # a faster read does not pay for a slower decode

    def test_a_read_that_was_not_evaluated_decides_nothing(self):
        self.assertEqual(stats.decision_problem({"u2": "no difference measured", "u5": "no difference measured", "w4.read": "not evaluated"}),
                         "the series says faster on no workload (u2: no difference measured, u5: no difference measured, w4.read: not evaluated)")
        self.assertIsNone(stats.decision_problem({"u2": "faster", "w4.read": "not evaluated"}))


class ReachedTest(unittest.TestCase):
    def test_reached_needs_every_arm(self):
        self.assertTrue(stats.reached([[172.8, 170], [163.8, 165]], 160))
        self.assertFalse(stats.reached([[172.8], [158.0]], 160))

    def test_reached_uses_the_median_of_the_runs(self):
        # the outlier comes first: the first run and the mean are under 160, the median is over it
        self.assertTrue(stats.reached([[100, 172.8, 170], [100, 163.8, 165]], 160))
        # the first run and the best run are over 160, the median is under it
        self.assertFalse(stats.reached([[172.8, 100, 100], [172.8, 170, 171]], 160))

    def test_target_equal_to_the_median_counts(self):
        self.assertTrue(stats.reached([[160.0], [161.0]], 160.0))

    def test_no_arms_reach_nothing(self):
        self.assertFalse(stats.reached([], 160))

    def test_an_arm_without_runs_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least one run"):
            stats.reached([[]], 1)
        with self.assertRaisesRegex(ValueError, "at least one run"):
            stats.reached([[170.0], []], 160)


class BootstrapTest(unittest.TestCase):
    def test_bootstrap_is_reproducible(self):
        self.assertEqual(stats.bootstrap_ci([1, 2, 3, 4, 5]), stats.bootstrap_ci([1, 2, 3, 4, 5]))

    def test_cut_points_are_the_2_5_and_97_5_percent_draws(self):
        # a counting statistic makes the draws 0..1999 in order: the points are the 51st and the 1950th
        counter = itertools.count()
        self.assertEqual(stats.bootstrap_ci([1, 2, 3], stat=lambda xs: next(counter)), (50, 1949))
        counter = itertools.count()
        self.assertEqual(stats.bootstrap_ci([1, 2, 3], stat=lambda xs: next(counter), n=400), (10, 389))

    def test_interval_is_ordered_and_inside_the_data(self):
        low, high = stats.bootstrap_ci([10.0, 12.0, 11.0, 15.0, 9.0, 13.0])
        self.assertLessEqual(low, high)
        self.assertGreaterEqual(low, 9.0)
        self.assertLessEqual(high, 15.0)

    def test_constant_data_gives_a_point(self):
        self.assertEqual(stats.bootstrap_ci([7.0, 7.0, 7.0]), (7.0, 7.0))

    def test_statistic_is_a_parameter(self):
        values = [1.0, 2.0, 3.0, 4.0, 50.0, 6.0, 7.0, 8.0]
        low, high = stats.bootstrap_ci(values, stat=lambda xs: sum(xs) / len(xs))
        self.assertNotEqual((low, high), stats.bootstrap_ci(values))
        self.assertLess(low, 10.0)
        self.assertGreater(high, 10.0)

    def test_seed_is_a_parameter(self):
        values = [1.0, 2.0, 3.0, 4.0, 50.0, 6.0, 7.0, 8.0]
        mean = lambda xs: sum(xs) / len(xs)  # a continuous statistic, so two seeds do not land on the same point
        self.assertNotEqual(stats.bootstrap_ci(values, stat=mean, seed=1), stats.bootstrap_ci(values, stat=mean, seed=2))


if __name__ == "__main__":
    unittest.main()
