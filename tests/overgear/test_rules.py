from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import unittest
from datetime import datetime
from unittest import mock

from overgear import rules


class RulesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = os.path.join(self.tmp.name, "RULES.json")
        self.lock = os.path.join(self.tmp.name, "RULES.lock")

    def edit(self, change):
        with open(self.p, encoding="utf-8") as handle:
            data = json.load(handle)
        change(data)
        with open(self.p, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def sha(self):
        with open(self.p, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()


class WriteTest(RulesTest):
    def test_defaults_are_written_with_overrides(self):
        r = rules.write(self.p, {"targets": {"u2": 100}})
        self.assertEqual(r["targets"], {"u2": 100})
        self.assertEqual(r["max_hold_minutes"], 120)
        self.assertEqual(r["guard"]["mem_available_min_gib"], 3.0)

    def test_the_guard_defaults_are_the_ones_of_the_swap_in_rule(self):
        # 256 MiB/s since 2026-12-10: 32 stopped three arms that decoded at full speed on a zram swap (PITFALLS, "The swap guard stopped arms")
        self.assertEqual(rules.DEFAULTS["guard"], {"mem_available_min_gib": 3.0, "swap_in_max_mib_s": 256, "swap_in_window_s": 15, "swap_in_mem_gib": 6.0})

    def test_the_file_holds_what_write_returns(self):
        r = rules.write(self.p, {"runs": 7})
        with open(self.p, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), r)
        self.assertEqual(r["runs"], 7)

    def test_written_is_an_iso_time_and_is_the_only_extra_key(self):
        r = rules.write(self.p, {})
        datetime.fromisoformat(r["written"])
        self.assertEqual(set(r) - {"written"}, set(rules.DEFAULTS))

    def test_a_nested_override_keeps_the_other_defaults(self):
        r = rules.write(self.p, {"guard": {"swap_in_max_mib_s": 64}, "verdict": {"min_rel": 0.05}})
        self.assertEqual(r["guard"], {"mem_available_min_gib": 3.0, "swap_in_max_mib_s": 64, "swap_in_window_s": 15, "swap_in_mem_gib": 6.0})
        self.assertEqual(r["verdict"], {"min_rel": 0.05, "min_unpaused_share": 0.4, "max_vram_before_gap_mib": 256, "max_arm_gap_minutes": 20, "max_others_cores": 4})

    def test_overrides_do_not_change_the_defaults(self):
        before = copy.deepcopy(rules.DEFAULTS)
        overrides = {"targets": {"u2": 100}, "guard": {"mem_available_min_gib": 4.0}}
        r = rules.write(self.p, overrides)
        r["targets"]["w2"] = 1
        self.assertEqual(rules.DEFAULTS, before)
        self.assertEqual(overrides, {"targets": {"u2": 100}, "guard": {"mem_available_min_gib": 4.0}})

    def test_a_misspelled_key_is_refused_and_nothing_is_written(self):
        with self.assertRaisesRegex(rules.RulesError, "max_hold_minute"):
            rules.write(self.p, {"max_hold_minute": 60})
        with self.assertRaisesRegex(rules.RulesError, "guard.mem_min"):
            rules.write(self.p, {"guard": {"mem_min": 1}})
        self.assertFalse(os.path.exists(self.p))

    def test_an_object_cannot_become_a_scalar(self):
        with self.assertRaisesRegex(rules.RulesError, "guard"):
            rules.write(self.p, {"guard": 3})

    def test_write_after_freeze_is_refused_and_keeps_the_file(self):
        rules.write(self.p, {})
        h = rules.freeze(self.p)
        with self.assertRaisesRegex(rules.RulesError, "frozen"):
            rules.write(self.p, {"runs": 9})
        self.assertEqual(self.sha(), h)


class FreezeTest(RulesTest):
    def test_freeze_stores_the_hash_and_time_next_to_the_file(self):
        rules.write(self.p, {})
        h = rules.freeze(self.p)
        self.assertEqual(h, self.sha())
        with open(self.lock, encoding="utf-8") as handle:
            stored = json.load(handle)
        self.assertEqual(set(stored), {"sha256", "frozen_at"})
        self.assertEqual(stored["sha256"], h)
        datetime.fromisoformat(stored["frozen_at"])

    def test_a_second_freeze_returns_the_same_hash_and_keeps_the_first_time(self):
        rules.write(self.p, {})
        first_time, later_time = "2026-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00"
        with mock.patch.object(rules, "_now", side_effect=[first_time, later_time]):
            h = rules.freeze(self.p)
            with open(self.lock, "rb") as handle:
                first = handle.read()
            self.assertEqual(rules.freeze(self.p), h)
        with open(self.lock, "rb") as handle:
            self.assertEqual(handle.read(), first)
        self.assertEqual(json.loads(first)["frozen_at"], first_time)

    def test_freeze_refuses_a_file_that_is_not_a_json_object_and_writes_no_lock(self):
        for text, message in (("{", "not valid JSON"), ("[1, 2]", "not a JSON object"), ("", "not valid JSON")):
            with self.subTest(text=text):
                with open(self.p, "w", encoding="utf-8") as handle:
                    handle.write(text)
                with self.assertRaisesRegex(rules.RulesError, message):
                    rules.freeze(self.p)
                self.assertFalse(os.path.exists(self.lock))

    def test_freeze_then_edit_is_refused(self):
        rules.write(self.p, {})
        h = rules.freeze(self.p)
        self.assertEqual(rules.freeze(self.p), h)
        self.edit(lambda d: d["verdict"].update(min_rel=0.01))
        with self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
            rules.check(self.p)

    def test_freeze_after_an_edit_is_refused_and_keeps_the_lock(self):
        rules.write(self.p, {})
        h = rules.freeze(self.p)
        self.edit(lambda d: d.update(runs=9))
        with self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
            rules.freeze(self.p)
        with open(self.lock, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["sha256"], h)

    def test_the_refusal_prints_both_hashes(self):
        rules.write(self.p, {})
        frozen = rules.freeze(self.p)
        self.edit(lambda d: d.update(runs=9))
        now = self.sha()
        self.assertNotEqual(frozen, now)
        with self.assertRaises(rules.RulesError) as caught:
            rules.check(self.p)
        self.assertEqual(str(caught.exception), f"rules changed after the first arm: frozen {frozen}, now {now}")

    def test_freeze_without_a_rules_file_is_refused(self):
        with self.assertRaisesRegex(rules.RulesError, "no rules file"):
            rules.freeze(self.p)


class CheckTest(RulesTest):
    def test_check_before_freeze_is_refused(self):
        rules.write(self.p, {})
        with self.assertRaisesRegex(rules.RulesError, "not frozen"):
            rules.check(self.p)

    def test_check_returns_the_rules_while_they_are_unchanged(self):
        written = rules.write(self.p, {"targets": {"u5": 150}})
        rules.freeze(self.p)
        self.assertEqual(rules.check(self.p), written)

    def test_a_damaged_lock_is_refused(self):
        rules.write(self.p, {})
        with open(self.lock, "w", encoding="utf-8") as handle:
            handle.write("{")
        with self.assertRaisesRegex(rules.RulesError, "RULES.lock"):
            rules.check(self.p)

    def test_a_lock_without_a_hash_is_damaged_not_missing(self):
        # A lock that exists but holds no hash must never read as "not frozen": freeze would write a new one.
        rules.write(self.p, {})
        for text in ('{"sha256": null}', '{"sha256": ""}', '{"sha256": 7}', "{}", "[]", '["x"]', "null", '"x"'):
            with self.subTest(lock=text):
                with open(self.lock, "w", encoding="utf-8") as handle:
                    handle.write(text)
                for call in (rules.check, rules.freeze):
                    with self.assertRaisesRegex(rules.RulesError, "RULES.lock is damaged"):
                        call(self.p)
                with open(self.lock, encoding="utf-8") as handle:
                    self.assertEqual(handle.read(), text)

    def test_the_hash_covers_the_bytes_not_the_parsed_content(self):
        rules.write(self.p, {})
        rules.freeze(self.p)
        with open(self.p, "rb") as handle:
            content = handle.read()
        for name, edited in (("trailing newline", content + b"\n"),
                             ("reindented", json.dumps(json.loads(content), indent=4).encode())):
            with self.subTest(edit=name):
                self.assertEqual(json.loads(edited), json.loads(content))
                with open(self.p, "wb") as handle:
                    handle.write(edited)
                for call in (rules.check, rules.freeze):
                    with self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
                        call(self.p)

    def test_a_frozen_file_that_is_not_json_is_a_rules_error(self):
        raw = b"{"
        with open(self.p, "wb") as handle:
            handle.write(raw)
        with open(self.lock, "w", encoding="utf-8") as handle:
            json.dump({"sha256": hashlib.sha256(raw).hexdigest(), "frozen_at": "2026-01-01T00:00:00+00:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "not valid JSON"):
            rules.check(self.p)

    def test_check_returns_the_content_that_was_hashed(self):
        rules.write(self.p, {"targets": {"u5": 150}})
        rules.freeze(self.p)
        real_read = rules._read

        def read_then_edit(path):
            raw = real_read(path)
            self.edit(lambda d: d.update(runs=9))
            return raw

        with mock.patch.object(rules, "_read", side_effect=read_then_edit):
            self.assertEqual(rules.check(self.p)["runs"], 5)


class FrozenBeforeAKeyTest(RulesTest):
    """The series that was frozen before a rule existed is resumed under the default of that rule: a new key must not make every started series and every numerics run
    that was cut at the end of a night impossible to resume (the batch then dropped the job for good)."""

    def freeze_without(self, *names) -> None:
        """RULES.json as an overgear without the dotted `names` wrote it, frozen by the lock of its bytes."""
        if os.path.exists(self.lock):
            os.remove(self.lock)
        rules.write(self.p, {"runs": 3})

        def remove(data):
            for name in names:
                outer, _, inner = name.partition(".")
                if inner:
                    del data[outer][inner]
                else:
                    del data[outer]

        self.edit(remove)
        with open(self.lock, "w", encoding="utf-8") as handle:
            json.dump({"sha256": self.sha(), "frozen_at": "2026-12-01T10:00:00+01:00"}, handle)

    def test_a_key_that_the_file_lacks_has_its_default_and_is_named(self):
        self.freeze_without("quality", "verdict.min_unpaused_share", "notes")
        found = rules.check(self.p)
        self.assertEqual(found["quality"], {"refusals_max": 10})
        self.assertEqual((found["verdict"]["min_unpaused_share"], found["notes"], found["runs"]), (0.4, "", 3))  # what the file says stays
        self.assertEqual(rules.added_later(self.p), ["verdict.min_unpaused_share", "quality.refusals_max", "notes"])  # the order of the defaults
        self.assertEqual(rules.differences(found), {"runs": {"value": 3, "default": 5}})  # a default taken is no difference from the defaults

    def test_a_series_frozen_before_the_arm_gap_rule_is_resumed_under_its_default(self):
        self.freeze_without("verdict.max_arm_gap_minutes")
        self.assertEqual(rules.check(self.p)["verdict"]["max_arm_gap_minutes"], 20)
        self.assertEqual(rules.added_later(self.p), ["verdict.max_arm_gap_minutes"])

    def test_a_series_frozen_before_the_rule_on_other_programs_is_resumed_under_its_default(self):
        self.freeze_without("verdict.max_others_cores")
        self.assertEqual(rules.check(self.p)["verdict"]["max_others_cores"], 4)
        self.assertEqual(rules.added_later(self.p), ["verdict.max_others_cores"])

    def test_a_series_frozen_before_the_repeat_of_a_disturbed_arm_is_resumed_under_its_default(self):
        self.freeze_without("repeat_disturbed")
        self.assertEqual(rules.check(self.p)["repeat_disturbed"], 1)
        self.assertEqual(rules.added_later(self.p), ["repeat_disturbed"])

    def test_a_file_frozen_before_the_deep_limits_takes_them(self):
        """A batch whose numerics was cut before the judge on deep texts existed goes on, under its defaults."""
        self.freeze_without("deep")
        found = rules.check(self.p)["deep"]
        self.assertEqual(found, {"prompt_tokens": 12288, "scored_tokens": 512, "texts_min": 4, "block_tokens": 64, "cap_nats": 1.0, "distance_nats": 0.005, "own_nats": 0.015, "outlier_chance": 0.025,
                                 "bootstrap": 10000, "seed": 20261222})
        self.assertEqual(rules.added_later(self.p), ["deep." + key for key in found])

    def test_the_hash_is_still_the_hash_of_the_bytes_of_the_file(self):
        self.freeze_without("quality")
        with open(self.p, "rb") as handle:
            before = handle.read()
        rules.check(self.p)
        with open(self.p, "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.edit(lambda d: d.update(runs=9))
        with self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
            rules.check(self.p)

    def test_a_series_frozen_now_has_nothing_added_later(self):
        rules.write(self.p, {})
        rules.freeze(self.p)
        self.assertEqual(rules.added_later(self.p), [])

    def test_a_series_frozen_before_the_stall_limit_and_the_start_failure_count_resumes_under_their_defaults(self):
        """A series of the nights before `request_stall_s` and `max_start_failures` has neither: it is resumed under 600 s and 2 arms, and the rules say so."""
        self.freeze_without("request_stall_s", "max_start_failures")
        found = rules.check(self.p)
        self.assertEqual((found["request_stall_s"], found["max_start_failures"]), (600, 2))
        self.assertEqual(rules.added_later(self.p), ["request_stall_s", "max_start_failures"])

    def test_a_whole_object_that_is_missing_is_named_by_its_leaves(self):
        self.freeze_without("guard")
        self.assertEqual(rules.added_later(self.p), ["guard.mem_available_min_gib", "guard.swap_in_max_mib_s", "guard.swap_in_window_s", "guard.swap_in_mem_gib"])

    def test_what_an_older_overgear_froze_for_other_rules_is_still_refused(self):
        self.freeze_without("kl.zero_floor_kl_max")
        with self.assertRaisesRegex(rules.RulesError, "older overgear"):
            rules.check(self.p)
        older = copy.deepcopy(rules.DEFAULTS)
        older["guard"] = {"mem_available_min_gib": 3.0, "swap_growth_max_gib": 2.0}
        with open(self.p, "w", encoding="utf-8") as handle:
            json.dump(older, handle)
        with open(self.lock, "w", encoding="utf-8") as handle:
            json.dump({"sha256": self.sha(), "frozen_at": "2026-12-08T10:00:01+01:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "swap_growth_max_gib"):
            rules.check(self.p)

    def test_an_unknown_key_and_a_value_of_the_wrong_kind_are_still_refused(self):
        self.freeze_without("quality")
        self.edit(lambda d: d.update(max_hold_minute=240))
        with open(self.lock, "w", encoding="utf-8") as handle:
            json.dump({"sha256": self.sha(), "frozen_at": "2026-12-01T10:00:00+01:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "unknown rules key max_hold_minute"):
            rules.check(self.p)
        self.freeze_without("quality")
        self.edit(lambda d: d["verdict"].update(min_unpaused_share=2))
        with open(self.lock, "w", encoding="utf-8") as handle:
            json.dump({"sha256": self.sha(), "frozen_at": "2026-12-01T10:00:00+01:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "verdict.min_unpaused_share must be a number at least 0 and at most 1"):
            rules.check(self.p)

    def test_the_freeze_takes_a_missing_key_from_the_defaults_as_the_check_does_and_names_it(self):
        """The review of 2026-12-19 (M5): a RULES.json written before `request_stall_s` and `max_start_failures` and never run was refused at `run` ("rules key request_stall_s is
        missing"), while the same file frozen a day earlier was resumed under their defaults. One behaviour: the file is frozen as it is, and the defaults are the keys' values."""
        rules.write(self.p, {"runs": 3})
        self.edit(lambda d: (d.pop("quality"), d.pop("request_stall_s"), d.pop("max_start_failures"), d["verdict"].pop("max_arm_gap_minutes")))
        raw = open(self.p, "rb").read()
        self.assertEqual(rules.freeze(self.p), hashlib.sha256(raw).hexdigest())
        self.assertEqual(open(self.p, "rb").read(), raw)  # the file is frozen as it is
        found = rules.check(self.p)
        self.assertEqual((found["runs"], found["quality"], found["request_stall_s"], found["max_start_failures"], found["verdict"]["max_arm_gap_minutes"]), (3, {"refusals_max": 10}, 600, 2, 20))
        self.assertEqual(rules.added_later(self.p), ["verdict.max_arm_gap_minutes", "request_stall_s", "max_start_failures", "quality.refusals_max"])

    def test_fill_gives_a_plans_rules_their_defaults_for_a_missing_key_and_refuses_the_rest(self):
        plan = copy.deepcopy(rules.DEFAULTS)
        plan["written"] = "2026-12-18T10:00:00+01:00"
        del plan["request_stall_s"], plan["quality"], plan["verdict"]["max_arm_gap_minutes"]
        found = rules.fill(plan)
        self.assertEqual((found["request_stall_s"], found["quality"], found["verdict"]["max_arm_gap_minutes"]), (600, {"refusals_max": 10}, 20))
        self.assertNotIn("request_stall_s", plan)  # a copy
        for broken, pattern in (({**plan, "typo": 1}, "unknown rules key typo"), ({**plan, "runs": 2.5}, "runs must be an integer"), ("rules", "not a JSON object")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(rules.RulesError, pattern):
                rules.fill(broken)


class ValidateTest(RulesTest):
    """A RULES.json edited by hand is held to the keys and kinds of the defaults when it is frozen."""

    def test_the_defaults_and_what_write_makes_are_valid(self):
        rules.validate(copy.deepcopy(rules.DEFAULTS))
        rules.validate(rules.write(self.p, {"targets": {"u2": 100, "w5": 12.5}, "runs": 3, "notes": "x"}))

    def test_a_typo_is_not_frozen_and_a_deleted_key_is_the_defaults(self):
        rules.write(self.p, {})

        def typo(data):
            data["max_hold_minute"] = 240  # the finding: this froze, and the default 120 stayed in force
            del data["runs"]

        self.edit(typo)
        with self.assertRaisesRegex(rules.RulesError, "unknown rules key max_hold_minute"):
            rules.freeze(self.p)
        self.assertFalse(os.path.exists(self.lock))
        self.edit(lambda d: d.pop("max_hold_minute"))
        rules.freeze(self.p)  # the deleted `runs` is the default's now: only what is not a rule is refused
        self.assertEqual(rules.check(self.p)["runs"], 5)

    OLDER = "RULES.json was frozen by an older overgear (guard.swap_growth_max_gib): its series cannot be resumed; start a new series"

    def older_rules(self) -> dict:
        """The rules of an overgear before the swap-in rule: the guard has the swap growth in place of the three swap-in numbers."""
        older = copy.deepcopy(rules.DEFAULTS)
        older["guard"] = {"mem_available_min_gib": 3.0, "swap_growth_max_gib": 2.0}
        return older

    def test_old_rules_are_refused(self):
        with self.assertRaises(rules.RulesError) as caught:
            rules.validate(self.older_rules())
        self.assertEqual(str(caught.exception), self.OLDER)  # said before the three swap-in keys are missing and this one is unknown
        both = copy.deepcopy(rules.DEFAULTS)
        both["guard"]["swap_growth_max_gib"] = 2.0
        with self.assertRaises(rules.RulesError) as caught:
            rules.validate(both)
        self.assertEqual(str(caught.exception), self.OLDER)  # it is the old key that says which overgear wrote the file

    def test_an_old_rules_file_is_refused_at_the_freeze_and_when_it_is_checked(self):
        with open(self.p, "w", encoding="utf-8") as handle:
            json.dump({**self.older_rules(), "written": "2026-12-08T10:00:00+01:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "RULES.json: " + re.escape(self.OLDER)):
            rules.freeze(self.p)
        self.assertFalse(os.path.exists(self.lock))
        with open(self.lock, "w", encoding="utf-8") as handle:  # a series that froze it before: its resume reads the rules through `check`
            json.dump({"sha256": self.sha(), "frozen_at": "2026-12-08T10:00:01+01:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "older overgear"):
            rules.check(self.p)

    OLDER_KL = ("RULES.json was frozen by an older overgear (it has no kl.zero_floor_kl_max and kl.zero_floor_top1_min_pct): what it was frozen for cannot be resumed; "
                "make it again")

    def test_rules_frozen_before_the_limits_of_an_exact_baseline_are_refused_in_one_line(self):
        older = copy.deepcopy(rules.DEFAULTS)
        del older["kl"]["zero_floor_kl_max"], older["kl"]["zero_floor_top1_min_pct"]
        with self.assertRaises(rules.RulesError) as caught:
            rules.validate(older)
        self.assertEqual(str(caught.exception), self.OLDER_KL)
        with open(self.p, "w", encoding="utf-8") as handle:
            json.dump({**older, "written": "2026-12-09T10:00:00+01:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "RULES.json: " + re.escape(self.OLDER_KL)):
            rules.freeze(self.p)
        self.assertFalse(os.path.exists(self.lock))
        with open(self.lock, "w", encoding="utf-8") as handle:  # frozen before: the resume reads the rules through `check`
            json.dump({"sha256": self.sha(), "frozen_at": "2026-12-09T10:00:01+01:00"}, handle)
        with self.assertRaisesRegex(rules.RulesError, "older overgear"):
            rules.check(self.p)

    def test_one_missing_limit_is_the_same_refusal_and_a_new_file_has_both(self):
        for key in ("zero_floor_kl_max", "zero_floor_top1_min_pct"):
            older = copy.deepcopy(rules.DEFAULTS)
            del older["kl"][key]
            with self.assertRaisesRegex(rules.RulesError, "older overgear \\(it has no kl.%s\\)" % key):
                rules.validate(older)
        written = rules.write(self.p, {})
        self.assertEqual(rules.validate(written), written)

    def test_the_old_key_is_no_rule_of_a_new_series(self):
        with self.assertRaisesRegex(rules.RulesError, "unknown rules key guard.swap_growth_max_gib"):
            rules.resolve({"guard": {"swap_growth_max_gib": 4}})

    def test_every_key_and_kind_is_checked_at_the_freeze(self):
        wrong = (("runs", 2.5), ("warmup", -1), ("w4_runs", True), ("max_hold_minutes", 0), ("ready_timeout_s", "900"), ("notes", 3),
                 ("request_stall_s", 0), ("request_stall_s", "600"), ("request_stall_s", True), ("max_start_failures", 0), ("max_start_failures", 2.5), ("max_start_failures", True),
                 ("repeat_disturbed", 2), ("repeat_disturbed", -1), ("repeat_disturbed", 0.5), ("repeat_disturbed", True),
                 ("verdict", 3), ("targets", []), ("written", 4), ("verdict.min_rel", -0.1), ("verdict.min_unpaused_share", 1.5), ("verdict.min_unpaused_share", -0.1),
                 ("verdict.max_vram_before_gap_mib", -1), ("verdict.max_arm_gap_minutes", 0), ("verdict.max_arm_gap_minutes", "20"), ("verdict.max_others_cores", 0), ("verdict.max_others_cores", "4"),
                 ("guard.mem_available_min_gib", "3"),
                 ("guard.swap_in_max_mib_s", None), ("guard.swap_in_max_mib_s", 0),
                 ("guard.swap_in_window_s", 0), ("guard.swap_in_window_s", "15"), ("guard.swap_in_mem_gib", -1), ("guard.extra", 1), ("targets.u2", 0), ("targets.u2", "fast"),
                 ("kl", 3), ("kl.extra", 1), ("kl.max_ratio", 0), ("kl.max_p95_ratio", "1.1"), ("kl.top1_points", -0.5),
                 ("kl.flip_margin_nats", True), ("kl.floor_within", 0), ("kl.floor_degraded", -5), ("kl.floor_top1_points", None),
                 ("kl.degraded_top1_points", -1), ("kl.zero_floor_kl_max", -0.01), ("kl.zero_floor_top1_min_pct", "97"), ("kl.zero_floor_top1_min_pct", True), ("kl.topk", 20.5), ("kl.topk", 0), ("kl.continuation_tokens", 1), ("kl.bootstrap", 0),
                 ("kl.bootstrap", 2000.0), ("kl.seed", True), ("kl.seed", -1),
                 ("kl.floor_kl_max", 0), ("kl.floor_kl_max", "0.03"), ("kl.floor_top1_min_pct", 101), ("kl.floor_top1_min_pct", -1), ("kl.window_rows_min", 0), ("kl.window_rows_min", 1.5))
        for path, value in wrong:
            with self.subTest(path=path, value=value):
                rules.write(self.p, {})  # a fresh file each time: nothing was frozen
                outer, _, inner = path.partition(".")
                self.edit(lambda d: d[outer].update({inner: value}) if inner else d.update({outer: value}))
                with self.assertRaisesRegex(rules.RulesError, path):
                    rules.freeze(self.p)
                self.assertFalse(os.path.exists(self.lock))
        rules.write(self.p, {})
        self.assertEqual(rules.freeze(self.p), self.sha())  # and what is right still freezes

    def test_a_refusal_names_the_file(self):
        rules.write(self.p, {})
        self.edit(lambda d: d.update(runs=2.5))
        with self.assertRaisesRegex(rules.RulesError, "RULES.json: rules key runs must be an integer"):
            rules.freeze(self.p)

    def test_write_refuses_a_value_of_the_wrong_kind_and_writes_nothing(self):
        for overrides in ({"runs": 2.5}, {"runs": 0}, {"max_hold_minutes": -1}, {"guard": {"mem_available_min_gib": "x"}},
                          {"targets": {"u2": 0}}, {"notes": 1}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(rules.RulesError):
                    rules.write(self.p, overrides)
                self.assertFalse(os.path.exists(self.p))

    def test_the_kl_rules_are_the_numbers_of_the_gate(self):
        self.assertEqual(rules.DEFAULTS["kl"], {
            "max_ratio": 1.1, "max_p95_ratio": 1.1, "top1_points": 0.5, "flip_margin_nats": 1.0, "floor_within": 2.0, "floor_degraded": 5.0,
            "floor_top1_points": 2.0, "degraded_top1_points": 5.0, "zero_floor_kl_max": 0.01, "zero_floor_top1_min_pct": 97.0, "topk": 20, "continuation_tokens": 64,
            "bootstrap": 2000, "seed": 7, "floor_kl_max": 0.03, "floor_top1_min_pct": 90.0, "window_rows_min": 100})
        written = rules.write(self.p, {})
        self.assertEqual(written["kl"], rules.DEFAULTS["kl"])
        self.assertEqual(rules.validate(written), written)

    def test_a_kl_rule_is_set_for_one_series_and_is_logged_as_a_difference(self):
        words = ["kl.max_ratio=1.25", "kl.seed=11", "kl.top1_points=0"]
        written = rules.write(self.p, rules.parse_overrides(words))
        self.assertEqual((written["kl"]["max_ratio"], written["kl"]["seed"], written["kl"]["top1_points"]), (1.25, 11, 0))
        self.assertEqual(written["kl"]["bootstrap"], 2000)  # the others keep their defaults
        self.assertEqual(rules.describe(rules.differences(written)), "kl.max_ratio 1.25 (default 1.1); kl.seed 11 (default 7); kl.top1_points 0 (default 0.5)")

    def test_a_misspelled_kl_rule_is_refused_and_nothing_is_written(self):
        for overrides in ({"kl": {"max_ratios": 1.2}}, {"kl": {"topk": 2.5}}, {"kl": 3}, {"kl": {"bootstrap": 0}}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(rules.RulesError):
                    rules.write(self.p, overrides)
                self.assertFalse(os.path.exists(self.p))

    def test_a_fraction_of_a_minute_is_a_hold_cap(self):
        self.assertEqual(rules.write(self.p, {"max_hold_minutes": 0.0001})["max_hold_minutes"], 0.0001)

    def test_resolve_checks_what_write_would_write_and_changes_nothing(self):
        before = copy.deepcopy(rules.DEFAULTS)
        self.assertEqual(rules.resolve({"runs": 3})["runs"], 3)
        with self.assertRaises(rules.RulesError):
            rules.resolve({"runs": "3"})
        self.assertEqual(rules.DEFAULTS, before)


class StallAndStartFailureRulesTest(RulesTest):
    """The two rules that the arm and the series read: how long a streamed request may be silent (a hung GPU holds the lock and the reservation for that long and not for the
    hour of the socket's timeout), and how many arms in a row may fail to start before the series stops. Both are the user's values; the defaults are the report's."""

    def test_the_defaults_are_600_seconds_and_2_arms(self):
        self.assertEqual((rules.DEFAULTS["request_stall_s"], rules.DEFAULTS["max_start_failures"]), (600, 2))

    def test_a_series_sets_them_with_a_rule_and_the_difference_is_logged(self):
        written = rules.write(self.p, rules.parse_overrides(["request_stall_s=900", "max_start_failures=3"]))
        self.assertEqual((written["request_stall_s"], written["max_start_failures"]), (900, 3))
        self.assertEqual(rules.differences(written), {"max_start_failures": {"value": 3, "default": 2}, "request_stall_s": {"value": 900, "default": 600}})

    def test_a_stall_limit_may_be_a_fraction_of_a_second_and_a_count_must_be_whole(self):
        self.assertEqual(rules.resolve({"request_stall_s": 0.5})["request_stall_s"], 0.5)
        with self.assertRaisesRegex(rules.RulesError, "max_start_failures must be an integer at least 1"):
            rules.resolve({"max_start_failures": 0})


class DifferencesTest(RulesTest):
    def test_the_defaults_differ_in_nothing(self):
        self.assertEqual(rules.differences(rules.write(self.p, {})), {})
        self.assertEqual(rules.describe({}), "the defaults")

    def test_what_differs_is_listed_with_its_default(self):
        written = rules.write(self.p, {"runs": 3, "guard": {"mem_available_min_gib": 4.0}, "targets": {"u2": 100}, "notes": "try"})
        found = rules.differences(written)
        self.assertEqual(found, {"guard.mem_available_min_gib": {"value": 4.0, "default": 3.0}, "notes": {"value": "try", "default": ""},
                                 "runs": {"value": 3, "default": 5}, "targets.u2": {"value": 100, "default": None}})
        self.assertEqual(rules.describe(found), 'guard.mem_available_min_gib 4.0 (default 3.0); notes "try" (default ""); '
                                                'runs 3 (default 5); targets.u2 100')

    def test_a_value_equal_to_its_default_is_not_a_difference(self):
        self.assertEqual(rules.differences(rules.write(self.p, {"runs": 5, "verdict": {"min_rel": 0.03}})), {})


class ParseOverridesTest(unittest.TestCase):
    def test_words_become_the_nested_object_write_takes(self):
        self.assertEqual(rules.parse_overrides(["runs=3", "guard.mem_available_min_gib=4", "targets.u2=100", "verdict.min_rel=0.05",
                                                "notes=hello world", 'targets.w2="7"']),
                         {"runs": 3, "guard": {"mem_available_min_gib": 4}, "targets": {"u2": 100, "w2": "7"}, "verdict": {"min_rel": 0.05},
                          "notes": "hello world"})
        self.assertEqual(rules.parse_overrides([]), {})

    def test_a_word_that_is_not_key_value_is_refused(self):
        for word in ("runs", "=3", "runs3", ".x=1", "x.=1", "a..b=1"):
            with self.subTest(word=word):
                with self.assertRaisesRegex(rules.RulesError, "key=value"):
                    rules.parse_overrides([word])

    def test_a_name_given_twice_or_as_both_value_and_object_is_refused(self):
        for words in (["runs=3", "runs=4"], ["guard=1", "guard.mem_available_min_gib=4"], ["guard.mem_available_min_gib=4", "guard=1"]):
            with self.subTest(words=words):
                with self.assertRaises(rules.RulesError):
                    rules.parse_overrides(words)

    def test_the_parsed_words_are_checked_by_resolve(self):
        with self.assertRaisesRegex(rules.RulesError, "unknown rules key max_hold_minute"):
            rules.resolve(rules.parse_overrides(["max_hold_minute=240"]))
        with self.assertRaisesRegex(rules.RulesError, "runs must be an integer"):
            rules.resolve(rules.parse_overrides(["runs=3.5"]))


if __name__ == "__main__":
    unittest.main()
