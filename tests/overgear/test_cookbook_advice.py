"""overgear.cookbook_advice: which knob values and patch families a recipe leaves out for a campaign, and why.

Pure functions over dictionaries: no dossier, no repository and no GPU. The intakes and entries are made here in the shape of the real ones (an intake.json of the
campaigns huihui-qwen3-5-4b-abliterated-q8-0 and gemma-4-26b-a4b-it-ud-iq3-s; the entry format of overgear/docs/REFERENCE.md), and the
family ids are read from overgear/families/*.json."""

from __future__ import annotations

import copy
import dataclasses
import glob
import json
import os
import tempfile
import unittest
from unittest import mock

from overgear import changes, conditions, cookbook_advice, stats
from overgear.cookbook_advice import Advice, Subject, advise, stale, subject_of

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CARD = "AMD GPU [1002:744c]|gfx1100|24560 MiB|60 GiB"
OTHER_CARD = "AMD GPU [1002:7551]|gfx1201|32624 MiB|60 GiB"
BUILD = {"family": "llama", "pin": "b9001", "patches": "a" * 64}
OTHER_BUILD = {"family": "llama", "pin": "b9002", "patches": "a" * 64}
WEIGHTS = 4_471_435_264


def intake(slug: str = "huihui-qwen3-5-4b-abliterated-q8-0", **changes) -> dict:
    """An intake.json as the dossier of a 4B Q8_0 model has it (the keys that `subject_of` does not read are those of the real file, abridged)."""
    made = {"slug": slug, "written": "2026-12-17T10:00:00", "context": 262144, "hardware_key": CARD,
            "model": {"label": "Huihui-Qwen3.5-4B-abliterated.Q8_0",
                      "quant": {"label": "Huihui-Qwen3.5-4B-abliterated.Q8_0", "formats": {"F32": 3_846_144, "Q8_0": 4_467_589_120},
                                "expert_gate_up": [], "expert_down": []}},
            "sizes": {"files_bytes": 4_482_403_648, "weights_bytes": WEIGHTS, "experts_bytes": 0, "vram_bytes": 25_753_026_560},
            "engines": {}}
    made.update(changes)
    return made


BASE = {"drafter": "mtp", "spec": 1, "kv_type": "q4_0", "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "flags": ["--jinja", "--offline", "-fa on"], "ram_share": 0.0}
SAME, FASTER_WORD, SLOWER_WORD = "no difference measured", "faster", "slower"
NO_CLASS = {"exact": None, "numerics": None}  # the class of a cure that no loop gave one
TRAITS = {"moe": False, "drafter": "mtp", "swa": False}  # the model of the campaign, and of the entries unless a test says otherwise


def subject(**changes) -> Subject:
    made = dict(build=BUILD, card=CARD, format="Q8_0", context=262144, weights_bytes=WEIGHTS, base=copy.deepcopy(BASE), traits=dict(TRAITS), campaign="mine")
    made.update(changes)
    return Subject(**made)


def value(name: str, outcome: str, change_pct: dict | None = None, knob: str = "nodes", verdicts: dict | None = None, change: dict | None = None) -> dict:
    """A value of an entry. Its verdicts are those of its outcome over the workloads of `change_pct` (u2 and u5 without any): the first workload is the one that was faster or
    slower, the second (of `mixed`) the one that was the other, and the others made no difference."""
    change_pct = {} if change_pct is None else change_pct
    names = list(change_pct) or ["u2", "u5"]
    words = {name_: SAME for name_ in names}
    if outcome in ("faster", "mixed"):
        words[names[0]] = FASTER_WORD
    if outcome == "slower":
        words[names[0]] = SLOWER_WORD
    if outcome == "mixed":
        words[names[1]] = SLOWER_WORD
    return {"name": name, "knob": knob, "change": {"options": {"x": name}} if change is None else change, "verdicts": words if verdicts is None else verdicts,
            "change_pct": change_pct, "outcome": outcome}


def patch(name: str, outcome: str, series: str = "s1") -> dict:
    return {"name": name, "series": series, "verdicts": {}, "outcome": outcome}


def entry(campaign: str = "huihui", learned: str = "2026-12-17", values: list | None = None, patches: list | None = None, **changes) -> dict:
    """A fresh entry for `subject()`, unless `changes` make it differ. `learned` is the day it was measured: its screen and its research night both ran then (the time of the
    one that has nothing in it is null)."""
    moment = learned + "T10:00:00+01:00"
    made = {"campaign": campaign, "measured": moment, "values_measured": moment if values else None, "patches_measured": moment if patches else None, "cures_measured": None,
            "model": "Huihui-Qwen3.5-4B-abliterated.Q8_0", "traits": dict(TRAITS), "weights_bytes": WEIGHTS, "format": "Q8_0",
            "context": 262144, "card": CARD, "build": copy.deepcopy(BUILD), "base": copy.deepcopy(BASE), "base_gap_pct": {"u2": 0.5, "u5": 0.6}, "values": values or [],
            "patches": patches or [], "cures": [], "tried": [], "closed_under": [], "singles": [], "baseline": {"llama-vulkan": {"u2": 100.0}}, "adopted": None, "phase_minutes": {}}
    made.update(changes)
    return made


class SubjectOfTest(unittest.TestCase):
    def test_reads_the_card_the_format_with_most_bytes_the_context_and_the_weights(self):
        result = subject_of(intake(), "llama-vulkan", BUILD)
        self.assertEqual(result, Subject(build=BUILD, card=CARD, format="Q8_0", context=262144, weights_bytes=WEIGHTS, base=None, traits=None, campaign="huihui-qwen3-5-4b-abliterated-q8-0"))
        self.assertEqual(subject_of(intake(), "llama-vulkan", BUILD, traits=TRAITS).traits, TRAITS)
        self.assertEqual(subject_of(intake(), "llama-vulkan", BUILD, BASE).base, BASE)

    def test_the_format_is_the_type_with_the_most_bytes_not_the_last_or_the_first(self):
        # gemma-4-26b-a4b-it-ud-iq3-s: IQ2_S has the most bytes though the file is named IQ3_S.
        formats = {"F32": 46_057_408, "IQ2_S": 4_714_299_392, "IQ3_S": 218_071_040, "IQ4_NL": 4_282_122_240, "Q6_K": 1_759_000_320, "Q8_0": 254_296_064}
        made = intake("gemma-4-26b-a4b-it-ud-iq3-s", context=131072)
        made["model"]["quant"]["formats"] = formats
        made["sizes"]["weights_bytes"] = 11_273_846_464
        result = subject_of(made, "llama-vulkan", BUILD)
        self.assertEqual((result.format, result.context, result.weights_bytes), ("IQ2_S", 131072, 11_273_846_464))

    def test_the_engine_does_not_change_the_subject(self):
        self.assertEqual(subject_of(intake(), "strata-q4", BUILD), subject_of(intake(), "llama-vulkan", BUILD))

    def test_a_build_that_is_not_known_stays_none(self):
        self.assertIsNone(subject_of(intake(), "llama-vulkan", None).build)

    def test_a_missing_key_raises_and_names_the_campaign(self):
        for path in (("hardware_key",), ("context",), ("sizes",), ("model",), ("sizes", "weights_bytes"), ("model", "quant", "formats")):
            with self.subTest(path=path):
                made = intake("broken-one")
                holder = made
                for key in path[:-1]:
                    holder = holder[key]
                del holder[path[-1]]
                with self.assertRaisesRegex(ValueError, "broken-one"):
                    subject_of(made, "llama-vulkan", BUILD)

    def test_formats_that_are_empty_or_wrong_raise_and_name_the_campaign(self):
        for formats in ({}, [], "Q8_0", {"Q8_0": "many"}, {"Q8_0": True}):
            with self.subTest(formats=formats):
                made = intake("broken-two")
                made["model"]["quant"]["formats"] = formats
                with self.assertRaisesRegex(ValueError, "broken-two"):
                    subject_of(made, "llama-vulkan", BUILD)

    def test_a_context_or_weights_that_is_not_a_positive_integer_raises(self):
        for key, bad in (("context", "262144"), ("context", 0), ("context", True), ("context", 1.5)):
            with self.subTest(key=key, bad=bad):
                with self.assertRaisesRegex(ValueError, "broken-three"):
                    subject_of(intake("broken-three", **{key: bad}), "llama-vulkan", BUILD)
        for bad in ("big", 0, -5, True, 4.5):
            with self.subTest(weights=bad):
                made = intake("broken-three")
                made["sizes"]["weights_bytes"] = bad
                with self.assertRaisesRegex(ValueError, "broken-three"):
                    subject_of(made, "llama-vulkan", BUILD)

    def test_a_card_that_is_not_a_string_raises(self):
        with self.assertRaisesRegex(ValueError, "broken-four"):
            subject_of(intake("broken-four", hardware_key=None), "llama-vulkan", BUILD)


class StaleTest(unittest.TestCase):
    def test_an_entry_that_agrees_in_everything_is_fresh(self):
        self.assertEqual(stale(entry(), subject()), [])

    def test_weights_within_a_factor_of_one_and_a_half_are_fresh_in_both_directions(self):
        for weights in (WEIGHTS * 3 // 2, WEIGHTS * 2 // 3 + 1, WEIGHTS // 2 * 3 // 2):
            with self.subTest(weights=weights):
                self.assertEqual(stale(entry(weights_bytes=weights), subject()), [])

    def test_a_factor_of_exactly_one_and_a_half_is_fresh(self):
        self.assertEqual(stale(entry(weights_bytes=300), subject(weights_bytes=200)), [])
        self.assertEqual(stale(entry(weights_bytes=200), subject(weights_bytes=300)), [])

    def test_a_factor_just_over_one_and_a_half_is_stale_in_both_directions(self):
        for there, here in ((301, 200), (200, 301)):
            with self.subTest(there=there, here=here):
                reasons = stale(entry(weights_bytes=there), subject(weights_bytes=here))
                self.assertEqual(len(reasons), 1)
                self.assertIn("weights", reasons[0])
                self.assertIn("1.5", reasons[0])

    def test_the_weights_reason_gives_both_sizes(self):
        reasons = stale(entry(weights_bytes=4 * 1024 ** 3), subject(weights_bytes=11 * 1024 ** 3))
        self.assertEqual(reasons, ["the weights differ by more than a factor of 1.5 (4.0 GiB there, 11.0 GiB here)"])

    def test_the_build_of_the_entry_not_known_is_stale(self):
        self.assertEqual(stale(entry(build=None), subject()), ["its build is not known"])

    def test_the_build_of_the_subject_not_known_is_stale(self):
        self.assertEqual(stale(entry(), subject(build=None)), ["the build of this campaign is not known"])

    def test_both_builds_not_known_give_both_reasons(self):
        self.assertEqual(stale(entry(build=None), subject(build=None)), ["its build is not known", "the build of this campaign is not known"])

    def test_another_pin_is_stale_and_says_the_pins(self):
        self.assertEqual(stale(entry(), subject(build=OTHER_BUILD)), ["the build differs (pin b9001 there, b9002 here)"])

    def test_other_patches_are_stale_and_say_so(self):
        reasons = stale(entry(), subject(build=dict(BUILD, patches="b" * 64)))
        self.assertEqual(reasons, ["the build differs (patches aaaaaaaaaaaa there, bbbbbbbbbbbb here)"])

    def test_another_family_is_stale_and_says_so(self):
        reasons = stale(entry(), subject(build=dict(BUILD, family="strata")))
        self.assertEqual(reasons, ["the build differs (family llama there, strata here)"])

    def test_a_build_that_differs_in_two_parts_says_both_in_one_reason(self):
        reasons = stale(entry(), subject(build=dict(BUILD, pin="b9002", patches="b" * 64)))
        self.assertEqual(reasons, ["the build differs (pin b9001 there, b9002 here; patches aaaaaaaaaaaa there, bbbbbbbbbbbb here)"])

    def test_another_card_is_stale(self):
        self.assertEqual(stale(entry(), subject(card=OTHER_CARD)), [f"the card differs ({CARD} there, {OTHER_CARD} here)"])

    def test_another_format_is_stale(self):
        self.assertEqual(stale(entry(), subject(format="IQ3_S")), ["the format differs (Q8_0 there, IQ3_S here)"])

    def test_another_context_is_stale(self):
        self.assertEqual(stale(entry(), subject(context=131072)), ["the context differs (262144 there, 131072 here)"])

    def test_every_reason_together_in_a_fixed_order(self):
        reasons = stale(entry(build=None, weights_bytes=100), subject(build=OTHER_BUILD, card=OTHER_CARD, format="IQ3_S", context=131072, weights_bytes=1000))
        self.assertEqual(len(reasons), 5)
        self.assertEqual([reason.split(" (")[0] for reason in reasons],
                         ["its build is not known", "the card differs", "the format differs", "the context differs",
                          "the weights differ by more than a factor of 1.5"])

    def test_reasons_together_when_the_builds_differ_too(self):
        reasons = stale(entry(), subject(build=OTHER_BUILD, card=OTHER_CARD, format="IQ3_S", context=131072, weights_bytes=WEIGHTS * 2))
        self.assertEqual([reason.split(" (")[0] for reason in reasons],
                         ["the build differs", "the card differs", "the format differs", "the context differs",
                          "the weights differ by more than a factor of 1.5"])

    def test_two_reasons_together(self):
        reasons = stale(entry(), subject(format="IQ3_S", context=131072))
        self.assertEqual(reasons, ["the format differs (Q8_0 there, IQ3_S here)", "the context differs (262144 there, 131072 here)"])

    def test_a_malformed_entry_raises_and_names_the_campaign(self):
        for key, bad in (("weights_bytes", "many"), ("weights_bytes", 0), ("context", None), ("card", 3), ("format", None), ("build", "b9001"),
                         ("measured", None)):
            with self.subTest(key=key, bad=bad):
                with self.assertRaisesRegex(ValueError, "nodes-night"):
                    stale(entry("nodes-night", **{key: bad}), subject())

    def test_a_missing_key_raises_and_names_the_campaign(self):
        for key in ("weights_bytes", "context", "card", "format", "build", "measured", "values", "patches"):
            with self.subTest(key=key):
                broken = entry("nodes-night")
                del broken[key]
                with self.assertRaisesRegex(ValueError, "nodes-night"):
                    stale(broken, subject())


class TraitsOfTheModelTest(unittest.TestCase):
    """A value that lost on a model is left out for a model of the same kind alone: a dense one says nothing of one with experts, and a kind that nobody knows is like no other."""

    def test_an_entry_of_another_kind_of_model_or_of_a_kind_that_is_not_known_leaves_nothing_out(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0})], patches=[patch("family-vk-moe-matmul-c4", "slower")])
        self.assertEqual((list(advise([found], subject()).skip_values), list(advise([found], subject()).skip_families)), (["v"], ["vk-moe-matmul"]))
        here = "dense, mtp, no window"
        for there, ours, why in (({**TRAITS, "moe": True}, TRAITS, "the model is of another kind (moe, mtp, no window there, %s here)" % here),
                                 ({**TRAITS, "drafter": "none"}, TRAITS, "the model is of another kind (dense, no drafter, no window there, %s here)" % here),
                                 ({**TRAITS, "swa": True}, TRAITS, "the model is of another kind (dense, mtp, window there, %s here)" % here),
                                 (None, TRAITS, "the traits of its model are not known"), (TRAITS, None, "the traits of this campaign's model are not known"),
                                 (None, None, "the traits of its model are not known and the traits of this campaign's model are not known")):
            with self.subTest(there=there, here=ours):
                result = advise([{**found, "traits": there}], subject(traits=ours))
                self.assertEqual((result.skip_values, result.skip_families), ({}, {}))
                self.assertIn("is stale for this campaign because %s; it found nothing faster" % why, result.hints[0])

    def test_the_campaigns_own_entry_is_of_its_own_model_whatever_is_known_of_it(self):
        found = entry("mine", values=[value("v", "slower", {"u2": -8.0})], traits=None)
        self.assertEqual(list(advise([found], subject(traits=None)).skip_values), ["v"])


class AdviseTest(unittest.TestCase):
    def test_an_empty_recipe_advises_nothing(self):
        self.assertEqual(advise([], subject()), Advice(skip_values={}, skip_families={}, known_values={}, hints=[]))

    def test_an_entry_with_nothing_in_it_advises_nothing(self):
        self.assertEqual(advise([entry()], subject()), Advice(skip_values={}, skip_families={}, known_values={}, hints=[]))

    def test_the_advice_is_frozen(self):
        with self.assertRaises(Exception):
            advise([], subject()).hints = ["x"]  # type: ignore[misc]

    # ---------------------------------------------------------------- outcomes

    def test_a_value_that_was_slower_is_skipped_with_the_campaign_the_date_and_the_largest_change(self):
        found = entry("huihui-q8", "2026-12-17", values=[value("nodes200", "slower", {"u2": -8.7, "u5": -2.1})])
        result = advise([found], subject())
        self.assertEqual(result.skip_values, {"nodes200": "nodes200 was slower in huihui-q8 (2026-12-17, u2 -8.7 %)"})
        self.assertEqual(result.known_values, {"nodes200": "slower"})
        self.assertEqual(result.skip_families, {})
        self.assertEqual(result.hints, [])

    def test_a_value_that_made_no_difference_is_skipped(self):
        found = entry("huihui-q8", "2026-12-17", values=[value("nodes400", "none", {"u2": 0.4, "u5": -1.2})])
        result = advise([found], subject())
        self.assertEqual(result.skip_values, {"nodes400": "nodes400 made no difference in huihui-q8 (2026-12-17, u5 -1.2 %)"})
        self.assertEqual(result.known_values, {"nodes400": "none"})

    def test_a_value_that_was_faster_is_never_skipped(self):
        found = entry(values=[value("nodes100", "faster", {"u2": 9.5})])
        result = advise([found], subject())
        self.assertEqual(result.skip_values, {})
        self.assertEqual(result.known_values, {"nodes100": "faster"})

    def test_a_value_that_was_mixed_is_never_skipped(self):
        found = entry(values=[value("nodes150", "mixed", {"u2": 6.0, "u5": -4.0})])
        result = advise([found], subject())
        self.assertEqual(result.skip_values, {})
        self.assertEqual(result.known_values, {"nodes150": "mixed"})

    def test_every_outcome_in_one_entry(self):
        found = entry(values=[value("a", "faster", {"u2": 4.0}), value("b", "slower", {"u2": -4.0}), value("c", "mixed", {"u2": 4.0, "u5": -4.0}),
                              value("d", "none", {"u2": 0.1})])
        result = advise([found], subject())
        self.assertEqual(sorted(result.skip_values), ["b", "d"])
        self.assertEqual(result.known_values, {"a": "faster", "b": "slower", "c": "mixed", "d": "none"})

    def test_a_reason_without_a_change_has_only_the_campaign_and_the_date(self):
        for pct in ({}, {"u2": None}, {"u2": None, "u5": None}):
            with self.subTest(change_pct=pct):
                found = entry("huihui-q8", "2026-12-17", values=[value("nodes200", "slower", pct)])
                self.assertEqual(advise([found], subject()).skip_values, {"nodes200": "nodes200 was slower in huihui-q8 (2026-12-17)"})

    def test_the_change_quoted_is_the_one_of_the_workload_that_decided_not_the_largest(self):
        """u2 was slower by 3.0 and u5 made no difference whatever its change: the value was left out for u2."""
        found = entry("c", "2026-12-17", values=[value("v", "slower", {"u2": -3.0, "u5": 7.3, "code": None}, verdicts={"u2": SLOWER_WORD, "u5": SAME, "code": SAME})])
        self.assertEqual(advise([found], subject()).skip_values["v"], "v was slower in c (2026-12-17, u2 -3.0 %)")

    def test_when_two_workloads_were_slower_the_larger_change_of_those_is_quoted_and_keeps_its_sign(self):
        found = entry("c", "2026-12-17", values=[value("v", "slower", {"u2": -3.0, "u5": -7.3, "code": 20.0}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD, "code": SAME})])
        self.assertEqual(advise([found], subject()).skip_values["v"], "v was slower in c (2026-12-17, u5 -7.3 %)")

    def test_a_value_that_made_no_difference_quotes_the_largest_change_of_all_its_workloads(self):
        found = entry("c", "2026-12-17", values=[value("v", "none", {"u2": 2.0, "u5": -2.9})])
        self.assertEqual(advise([found], subject()).skip_values["v"], "v made no difference in c (2026-12-17, u5 -2.9 %)")

    def test_a_change_that_rounds_to_zero_has_no_sign(self):
        found = entry("c", "2026-12-17", values=[value("v", "none", {"u2": -0.04})])
        self.assertEqual(advise([found], subject()).skip_values["v"], "v made no difference in c (2026-12-17, u2 0.0 %)")

    def test_an_unknown_outcome_raises_and_names_the_campaign(self):
        for word in ("no difference measured", "not decidable", "unevaluated", "Faster", "", None, 3):
            with self.subTest(word=word):
                with self.assertRaisesRegex(ValueError, "night-one"):
                    advise([entry("night-one", values=[value("nodes200", word)])], subject())
        with self.assertRaisesRegex(ValueError, "night-one"):
            advise([entry("night-one", patches=[patch("family-hip-fewer-launches-c1", "great")])], subject())

    def test_an_unknown_outcome_raises_even_in_a_stale_entry(self):
        with self.assertRaisesRegex(ValueError, "night-one"):
            advise([entry("night-one", context=1, values=[value("nodes200", "great")])], subject())

    def test_a_verdict_that_is_not_a_word_or_a_change_that_is_not_an_object_raises_and_names_the_campaign(self):
        broken = (entry("night-two", values=[value("nodes200", "slower", verdicts={"u2": "better"})]), entry("night-two", values=[value("nodes200", "slower", verdicts=[])]),
                  entry("night-two", values=[value("nodes200", "slower", change="-ub 128")]), entry("night-two", values=[{k: v for k, v in value("v", "slower").items() if k != "change"}]),
                  entry("night-two", base="mtp"), entry("night-two", base={**BASE, "flags": "-fa on"}), entry("night-two", base_gap_pct=[]), entry("night-two", base_gap_pct={"u2": "0.5"}),
                  {k: v for k, v in entry("night-two").items() if k != "base"}, {k: v for k, v in entry("night-two").items() if k != "base_gap_pct"},
                  entry("night-two", measured="2026-12-17"), entry("night-two", measured="2026-12-17T10:00:00"))
        for number, found in enumerate(broken):
            with self.subTest(number=number):
                with self.assertRaisesRegex(ValueError, "night-two"):
                    advise([found], subject())

    def test_the_message_names_the_value_with_the_unknown_outcome(self):
        with self.assertRaisesRegex(ValueError, "night-one.*nodes200|nodes200.*night-one"):
            advise([entry("night-one", values=[value("nodes200", "great")])], subject())

    def test_a_malformed_entry_raises_and_names_the_campaign(self):
        broken = (entry("night-two", values="nodes200"), entry("night-two", patches={"a": "slower"}), entry("night-two", values=["nodes200"]),
                  entry("night-two", values=[{"name": "nodes200", "outcome": "slower"}]),  # no change_pct
                  entry("night-two", values=[value("nodes200", "slower", {"u2": "much"})]),
                  entry("night-two", values=[value("nodes200", "slower", [])]),
                  entry("night-two", values=[{"knob": "nodes", "change_pct": {}, "outcome": "slower"}]),  # no name
                  entry("night-two", values=[value("nodes200", "slower"), value("nodes200", "none")]),  # the same name twice
                  entry("night-two", patches=[{"series": "s1", "outcome": "slower"}]),
                  entry("night-two", patches=[patch("family-", "slower")]),
                  entry("night-two", weights_bytes=None))
        for found in broken:
            with self.subTest(found=found):
                with self.assertRaisesRegex(ValueError, "night-two"):
                    advise([found], subject())

    def test_an_entry_that_is_not_an_object_raises(self):
        with self.assertRaisesRegex(ValueError, "entry 1"):
            advise([entry(), "huihui"], subject())  # type: ignore[list-item]

    def test_an_entry_without_a_campaign_is_named_by_its_position(self):
        broken = entry()
        del broken["campaign"]
        with self.assertRaisesRegex(ValueError, "entry 1"):
            advise([entry(), broken], subject())

    def test_a_malformed_entry_is_not_skipped_silently_when_another_would_have_answered(self):
        with self.assertRaisesRegex(ValueError, "night-two"):
            advise([entry("night-one", values=[value("nodes200", "slower")]), entry("night-two", values="broken")], subject())

    # ---------------------------------------------------------------- newest wins, value by value

    def test_the_newest_fresh_entry_wins_when_it_says_faster_over_an_older_slower(self):
        older = entry("older", "2026-12-01", values=[value("nodes200", "slower", {"u2": -5.0})])
        newer = entry("newer", "2026-12-10", values=[value("nodes200", "faster", {"u2": 5.0})])
        result = advise([older, newer], subject())
        self.assertEqual(result.skip_values, {})
        self.assertEqual(result.known_values, {"nodes200": "faster"})

    def test_the_newest_fresh_entry_wins_when_it_says_slower_over_an_older_faster(self):
        older = entry("older", "2026-12-01", values=[value("nodes200", "faster", {"u2": 5.0})])
        newer = entry("newer", "2026-12-10", values=[value("nodes200", "slower", {"u2": -5.0})])
        result = advise([older, newer], subject())
        self.assertEqual(result.skip_values, {"nodes200": "nodes200 was slower in newer (2026-12-10, u2 -5.0 %)"})
        self.assertEqual(result.known_values, {"nodes200": "slower"})

    def test_none_over_mixed_and_mixed_over_none(self):
        small = {"u2": 0.1, "u5": 0.2}
        none_first = advise([entry("a", values=[value("v", "none", small)]), entry("b", values=[value("v", "mixed", {"u2": 4.0, "u5": -4.0})])], subject())
        self.assertEqual((none_first.skip_values, none_first.known_values), ({}, {"v": "mixed"}))
        mixed_first = advise([entry("a", values=[value("v", "mixed", {"u2": 4.0, "u5": -4.0})]), entry("b", values=[value("v", "none", small)])], subject())
        self.assertEqual(list(mixed_first.skip_values), ["v"])
        self.assertEqual(mixed_first.known_values, {"v": "none"})

    def test_the_order_is_the_time_of_the_measurement_and_the_position_only_for_one_moment(self):
        first = entry("first", "2026-12-17", values=[value("v", "faster", {"u2": 5.0})])
        last = entry("last", "2026-12-01", values=[value("v", "slower", {"u2": -5.0})])
        self.assertEqual(advise([first, last], subject()).skip_values, {})  # the 17th is newer than the 1st, whatever the list says
        self.assertEqual(advise([last, first], subject()).skip_values, {})
        later = entry("later", "2026-12-20", values=[value("v", "slower", {"u2": -5.0})])
        self.assertEqual(advise([first, later], subject()).skip_values, {"v": "v was slower in later (2026-12-20, u2 -5.0 %)"})

    def test_an_older_fresh_entry_still_speaks_for_a_value_the_newer_one_does_not_have(self):
        older = entry("older", "2026-12-01", values=[value("nodes200", "slower", {"u2": -5.0}), value("nodes400", "none", {"u2": 0.2})])
        newer = entry("newer", "2026-12-10", values=[value("nodes400", "faster", {"u2": 5.0}), value("nodes800", "slower", {"u2": -9.0})])
        result = advise([older, newer], subject())
        self.assertEqual(sorted(result.skip_values), ["nodes200", "nodes800"])
        self.assertEqual(result.skip_values["nodes200"], "nodes200 was slower in older (2026-12-01, u2 -5.0 %)")
        self.assertEqual(result.skip_values["nodes800"], "nodes800 was slower in newer (2026-12-10, u2 -9.0 %)")
        self.assertEqual(result.known_values, {"nodes200": "slower", "nodes400": "faster", "nodes800": "slower"})

    def test_a_stale_newest_entry_does_not_hide_a_fresh_older_one(self):
        older = entry("older", "2026-12-01", values=[value("nodes200", "slower", {"u2": -5.0})])
        newer = entry("newer", "2026-12-10", context=131072, values=[value("nodes200", "faster", {"u2": 5.0})])
        result = advise([older, newer], subject())
        self.assertEqual(result.skip_values, {"nodes200": "nodes200 was slower in older (2026-12-01, u2 -5.0 %)"})
        self.assertEqual(result.known_values, {"nodes200": "slower"})
        self.assertEqual(len(result.hints), 1)
        self.assertTrue(result.hints[0].startswith("newer (2026-12-10)"))

    def test_a_stale_newest_entry_that_says_slower_skips_nothing_over_a_fresh_older_faster_one(self):
        older = entry("older", "2026-12-01", values=[value("nodes200", "faster", {"u2": 5.0})])
        newer = entry("newer", "2026-12-10", format="IQ3_S", values=[value("nodes200", "slower", {"u2": -5.0})])
        result = advise([older, newer], subject())
        self.assertEqual(result.skip_values, {})
        self.assertEqual(result.known_values, {"nodes200": "faster"})

    # ---------------------------------------------------------------- stale entries

    def test_stale_entries_skip_nothing(self):
        for changes in ({"build": None}, {"build": OTHER_BUILD}, {"card": OTHER_CARD}, {"format": "IQ3_S"}, {"context": 131072}, {"weights_bytes": WEIGHTS * 2}):
            with self.subTest(changes=changes):
                found = entry(values=[value("nodes200", "slower", {"u2": -5.0})], patches=[patch("family-hip-fewer-launches-c1", "slower")], **changes)
                result = advise([found], subject())
                self.assertEqual((result.skip_values, result.skip_families, result.known_values), ({}, {}, {}))
                self.assertEqual(len(result.hints), 1)

    def test_a_stale_entry_with_the_subjects_build_not_known_skips_nothing(self):
        found = entry(values=[value("nodes200", "slower", {"u2": -5.0})])
        result = advise([found], subject(build=None))
        self.assertEqual((result.skip_values, result.known_values), ({}, {}))
        self.assertIn("the build of this campaign is not known", result.hints[0])

    def test_the_hint_says_why_the_entry_is_stale_and_what_was_faster(self):
        found = entry("gemma-night", "2026-12-12", format="IQ2_S", context=131072,
                      values=[value("nodes100", "faster", {"u2": 9.5, "u5": 1.0}), value("nodes200", "slower", {"u2": -8.0}), value("nodes300", "none"),
                              value("nodes150", "mixed", {"u2": 6.0, "u5": -4.0})],
                      patches=[patch("family-hip-fewer-launches-c19", "faster"), patch("family-vk-moe-matmul-c4", "none")])
        result = advise([found], subject())
        self.assertEqual(result.hints, [
            "gemma-night (2026-12-12) is stale for this campaign because the format differs (IQ2_S there, Q8_0 here) and the context differs "
            "(131072 there, 262144 here); it found nodes100 faster (u2 +9.5 %), nodes150 mixed (u2 +6.0 %) and family-hip-fewer-launches-c19 faster."])

    def test_the_hint_of_an_entry_with_nothing_faster_says_so(self):
        found = entry("gemma-night", "2026-12-12", card=OTHER_CARD, values=[value("nodes200", "slower", {"u2": -8.0}), value("nodes300", "none")])
        self.assertEqual(advise([found], subject()).hints,
                         [f"gemma-night (2026-12-12) is stale for this campaign because the card differs ({OTHER_CARD} there, {CARD} here); it found nothing faster."])

    def test_the_hint_of_an_entry_with_one_reason_and_one_faster_value(self):
        found = entry("a", "2026-12-12", build=None, values=[value("nodes100", "faster", {"u2": 9.5})])
        self.assertEqual(advise([found], subject()).hints,
                         ["a (2026-12-12) is stale for this campaign because its build is not known; it found nodes100 faster (u2 +9.5 %)."])

    def test_a_faster_value_without_a_gain_in_its_changes_has_no_figure(self):
        found = entry("a", "2026-12-12", build=None, values=[value("nodes100", "faster", {"u2": None})])
        self.assertEqual(advise([found], subject()).hints,
                         ["a (2026-12-12) is stale for this campaign because its build is not known; it found nodes100 faster."])

    def test_one_hint_for_each_stale_entry_in_the_order_of_the_entries(self):
        entries = [entry("one", "2026-12-01", context=1), entry("fresh", "2026-12-02"), entry("two", "2026-12-03", context=2), entry("three", "2026-12-04", card="x")]
        hints = advise(entries, subject()).hints
        self.assertEqual([hint.split(" ")[0] for hint in hints], ["one", "two", "three"])

    def test_fresh_entries_give_no_hints(self):
        self.assertEqual(advise([entry("a", values=[value("v", "faster", {"u2": 5.0})]), entry("b")], subject()).hints, [])

    # ---------------------------------------------------------------- patch families

    def test_a_family_that_was_slower_is_skipped_by_its_id(self):
        found = entry("night", "2026-12-17", patches=[patch("family-hip-fewer-launches-c19", "slower")])
        result = advise([found], subject())
        self.assertEqual(result.skip_families, {"hip-fewer-launches": "family-hip-fewer-launches-c19 was slower in night (2026-12-17)"})
        self.assertEqual(result.skip_values, {})
        self.assertEqual(result.known_values, {})

    def test_a_family_that_made_no_difference_is_not_skipped_and_the_hint_says_a_series_could_not_see_it(self):
        found = entry("night", "2026-12-17", patches=[patch("family-vk-moe-matmul-c4", "none")])
        result = advise([found], subject())
        self.assertEqual(result.skip_families, {})
        self.assertEqual(result.hints, ["family-vk-moe-matmul-c4 made no difference in night (2026-12-17): the effect was too small for one series to see (a series judges a change "
                                        "of 3 % or more), so the family is not left out."])

    def test_a_family_with_a_variant_that_made_no_difference_among_slower_ones_is_not_skipped(self):
        found = entry("night", "2026-12-17", patches=[patch("family-vk-moe-matmul-c4", "none"), patch("family-vk-moe-matmul-c5", "slower"), patch("family-vk-moe-matmul-c6", "slower")])
        result = advise([found], subject())
        self.assertEqual(result.skip_families, {})
        self.assertEqual(len(result.hints), 1)
        self.assertTrue(result.hints[0].startswith("family-vk-moe-matmul-c4 made no difference in night"), result.hints)

    def test_a_family_whose_variants_were_all_slower_is_skipped_and_the_reason_names_them_all(self):
        found = entry("night", "2026-12-17", patches=[patch("family-vk-moe-matmul-c5", "slower"), patch("family-vk-moe-matmul-c6", "slower")])
        result = advise([found], subject())
        self.assertEqual(result.skip_families, {"vk-moe-matmul": "family-vk-moe-matmul-c5 and family-vk-moe-matmul-c6 were slower in night (2026-12-17)"})
        self.assertEqual(result.hints, [])

    def test_a_family_that_made_no_difference_with_a_faster_variant_has_no_hint(self):
        found = entry("night", patches=[patch("family-vk-moe-matmul-c4", "none"), patch("family-vk-moe-matmul-c5", "faster")])
        result = advise([found], subject())
        self.assertEqual((result.skip_families, result.hints), ({}, []))

    def test_the_hint_of_a_family_that_made_no_difference_names_every_variant_that_did(self):
        found = entry("night", "2026-12-17", patches=[patch("family-vk-moe-matmul-c4", "none"), patch("family-vk-moe-matmul-c5", "none"), patch("family-hip-fewer-launches-c9", "none")])
        self.assertEqual([hint.split(":")[0] for hint in advise([found], subject()).hints],
                         ["family-vk-moe-matmul-c4 and family-vk-moe-matmul-c5 made no difference in night (2026-12-17)", "family-hip-fewer-launches-c9 made no difference in night (2026-12-17)"])

    def test_a_family_that_was_faster_or_mixed_is_never_skipped(self):
        for outcome in ("faster", "mixed"):
            with self.subTest(outcome=outcome):
                found = entry(patches=[patch("family-vk-moe-matmul-c4", outcome)])
                self.assertEqual(advise([found], subject()).skip_families, {})

    def test_the_newest_fresh_entry_decides_a_family_in_both_directions(self):
        """The newest is the night that ran last, in whatever order the file lists the entries."""
        slower = entry("slower", "2026-12-01", patches=[patch("family-vk-moe-matmul-c4", "slower")])
        faster = entry("faster", "2026-12-10", patches=[patch("family-vk-moe-matmul-c9", "faster")])
        self.assertEqual(advise([slower, faster], subject()).skip_families, {})
        self.assertEqual(advise([faster, slower], subject()).skip_families, {})
        later_slower = entry("slower", "2026-12-12", patches=[patch("family-vk-moe-matmul-c4", "slower")])
        self.assertEqual(list(advise([faster, later_slower], subject()).skip_families), ["vk-moe-matmul"])
        self.assertEqual(list(advise([later_slower, faster], subject()).skip_families), ["vk-moe-matmul"])

    def test_an_older_fresh_entry_still_speaks_for_a_family_the_newer_one_does_not_have(self):
        older = entry("older", "2026-12-01", patches=[patch("family-hip-fewer-launches-c1", "slower")])
        newer = entry("newer", "2026-12-10", patches=[patch("family-vk-moe-matmul-c9", "slower")])
        self.assertEqual(sorted(advise([older, newer], subject()).skip_families), ["hip-fewer-launches", "vk-moe-matmul"])

    def test_a_stale_entry_skips_no_family(self):
        found = entry(context=1, patches=[patch("family-vk-moe-matmul-c4", "slower")])
        self.assertEqual(advise([found], subject()).skip_families, {})

    def test_two_variants_of_one_family_in_an_entry_one_faster_do_not_skip_it(self):
        found = entry(patches=[patch("family-vk-moe-matmul-c4", "slower"), patch("family-vk-moe-matmul-c5", "faster")])
        self.assertEqual(advise([found], subject()).skip_families, {})

    def test_a_patch_that_is_not_a_family_variant_skips_nothing(self):
        found = entry(patches=[patch("exam-vk-gdn-gate", "slower"), patch("fa-variant", "none"), patch("familiar-c3", "slower")])
        self.assertEqual((advise([found], subject()).skip_families, advise([found], subject()).hints), ({}, []))

    def test_the_family_id_is_the_name_without_family_and_a_trailing_job_number(self):
        cases = {"family-hip-fewer-launches-c19": "hip-fewer-launches", "family-hip-fewer-launches-19": "hip-fewer-launches",
                 "family-hip-fewer-launches": "hip-fewer-launches", "family-vk-moe-matmul-c4": "vk-moe-matmul", "family-vk-moe-matmul": "vk-moe-matmul",
                 "family-vk-fuse-small-ops-c1": "vk-fuse-small-ops", "family-vk-fuse-small-ops-12": "vk-fuse-small-ops"}
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(list(advise([entry(patches=[patch(name, "slower")])], subject()).skip_families), [expected])

    def test_only_one_trailing_number_is_removed(self):
        self.assertEqual(list(advise([entry(patches=[patch("family-x-3-c4", "slower")])], subject()).skip_families), ["x-3"])

    def test_a_family_id_that_has_digits_inside_is_not_cut(self):
        for name, expected in (("family-q4-lite-c2", "q4-lite"), ("family-vk-q4-c2", "vk-q4"), ("family-gemm-v2x-3", "gemm-v2x"), ("family-c3", "c3")):
            with self.subTest(name=name):
                self.assertEqual(list(advise([entry(patches=[patch(name, "slower")])], subject()).skip_families), [expected])

    def test_an_id_that_is_the_prefix_of_another_stays_distinct(self):
        found = entry(patches=[patch("family-vk-fuse-c1", "slower"), patch("family-vk-fuse-small-ops-c2", "slower"), patch("family-vk-fuse-small-ops-extra-c3", "slower")])
        self.assertEqual(sorted(advise([found], subject()).skip_families), ["vk-fuse", "vk-fuse-small-ops", "vk-fuse-small-ops-extra"])

    def test_the_real_family_ids_come_back_whole_from_a_variant_name_with_a_job_id(self):
        ids = []
        for path in sorted(glob.glob(os.path.join(REPO, "overgear", "families", "*.json"))):
            with open(path, encoding="utf-8") as handle:
                ids += [row["id"] for row in json.load(handle)["families"]]
        self.assertGreaterEqual(len(ids), 3)  # vk-fuse-small-ops, vk-moe-matmul and hip-fewer-launches at the time of writing
        for family_id in ids:
            for tail in ("", "-c1", "-c19", "-7"):
                with self.subTest(family_id=family_id, tail=tail):
                    found = entry(patches=[patch(f"family-{family_id}{tail}", "slower")])
                    self.assertEqual(list(advise([found], subject()).skip_families), [family_id])

    def test_the_real_family_ids_do_not_end_in_a_number_or_in_c_and_a_number(self):
        # The advice cannot tell a job number from the end of an id: the day an id ends so, this test fails and the rule has to change.
        for path in sorted(glob.glob(os.path.join(REPO, "overgear", "families", "*.json"))):
            with open(path, encoding="utf-8") as handle:
                for row in json.load(handle)["families"]:
                    self.assertNotRegex(row["id"], r"-c?\d+$", path)

    def test_the_hint_names_a_family_variant_that_was_faster(self):
        found = entry("a", "2026-12-12", build=None, patches=[patch("family-vk-moe-matmul-c4", "faster")])
        self.assertIn("it found family-vk-moe-matmul-c4 faster.", advise([found], subject()).hints[0])

    # ---------------------------------------------------------------- the module

    def test_the_inputs_are_not_changed(self):
        entries = [entry("a", values=[value("v", "slower", {"u2": -5.0})], patches=[patch("family-vk-moe-matmul-c4", "none")]), entry("b", context=1)]
        mine, theirs = copy.deepcopy(entries), subject()
        advise(entries, theirs)
        self.assertEqual(entries, mine)

    def test_the_names_the_other_modules_use_exist(self):
        for name in ("Subject", "Advice", "subject_of", "stale", "advise", "ask"):
            self.assertTrue(hasattr(cookbook_advice, name), name)
        self.assertEqual([field.name for field in dataclasses.fields(Advice)], ["skip_values", "skip_families", "known_values", "hints"])
        self.assertEqual([field.name for field in dataclasses.fields(Subject)], ["build", "card", "format", "context", "weights_bytes", "base", "traits", "campaign", "now"])


class JudgedWorkloadsTest(unittest.TestCase):
    """A value is skipped only when the entry judged every workload the new screen judges, and the outcome is the one over those workloads."""

    def test_an_entry_that_judged_fewer_workloads_than_the_screen_says_nothing(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0})])  # judged u2 alone
        self.assertEqual(advise([found], subject(), ["u2", "u5"]).skip_values, {})
        self.assertEqual(advise([found], subject(), ["u2", "u5"]).known_values, {})
        self.assertEqual(list(advise([found], subject(), ["u2"]).skip_values), ["v"])

    def test_an_entry_that_judged_more_workloads_than_the_screen_does_speak(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0, "u5": -7.0, "w2": -1.0}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD, "w2": SAME})])
        self.assertEqual(list(advise([found], subject(), ["u2", "u5"]).skip_values), ["v"])

    def test_the_outcome_is_taken_over_the_workloads_the_screen_judges(self):
        found = entry("a", values=[value("v", "mixed", {"u2": -8.0, "u5": -2.0, "w2": 0.1}, verdicts={"u2": SLOWER_WORD, "u5": FASTER_WORD, "w2": SAME})])
        # u5 was faster: a screen that does not ask for it hears the other words, and the value is not left out all the same (`FasterElsewhereTest`)
        for judged, outcome in ((["u2"], "slower"), (["u5"], "faster"), (["u2", "u5"], "mixed"), (["u2", "w2"], "slower"), (["u5", "w2"], "faster")):
            with self.subTest(judged=judged):
                result = advise([found], subject(), judged)
                self.assertEqual(result.skip_values, {})
                self.assertEqual(result.known_values, {} if outcome == "slower" else {"v": outcome})
        slower_only = entry("b", values=[value("v", "slower", {"u2": -8.0, "u5": -2.0, "w2": 0.1}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD, "w2": SAME})])
        for judged, outcome, skipped in ((["u2"], "slower", True), (["u5", "w2"], "slower", True), (["u2", "u5"], "slower", True), (["w2"], "none", False)):
            with self.subTest(judged=judged, only="slower"):
                result = advise([slower_only], subject(), judged)
                self.assertEqual(list(result.skip_values), ["v"] if skipped else [])
                self.assertEqual(result.known_values, {"v": outcome} if skipped else {})

    def test_the_reason_quotes_the_workload_that_decided_among_the_judged_ones(self):
        found = entry("a", "2026-12-17", values=[value("v", "mixed", {"u2": -8.0, "u5": -2.0, "w2": 0.1}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD, "w2": SAME})])
        self.assertEqual(advise([found], subject(), ["u5", "w2"]).skip_values["v"], "v was slower in a (2026-12-17, u5 -2.0 %)")

    def test_an_older_entry_that_judged_them_all_speaks_when_the_newer_one_judged_fewer(self):
        older = entry("older", "2026-12-01", values=[value("v", "slower", {"u2": -8.0, "u5": -7.0}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD})])
        newer = entry("newer", "2026-12-10", values=[value("v", "faster", {"u2": 9.0})])
        result = advise([older, newer], subject(), ["u2", "u5"])
        self.assertEqual(result.skip_values, {"v": "v was slower in older (2026-12-01, u2 -8.0 %)"})
        self.assertEqual(advise([older, newer], subject(), ["u2"]).skip_values, {})

    def test_the_newest_entry_that_judged_them_all_decides(self):
        older = entry("older", "2026-12-01", values=[value("v", "faster", {"u2": 9.0, "u5": 8.0}, verdicts={"u2": FASTER_WORD, "u5": FASTER_WORD})])
        newer = entry("newer", "2026-12-10", values=[value("v", "slower", {"u2": -9.0, "u5": -8.0}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD})])
        self.assertEqual(list(advise([older, newer], subject(), ["u2", "u5"]).skip_values), ["v"])
        self.assertEqual(list(advise([newer, older], subject(), ["u2", "u5"]).skip_values), ["v"])  # the 10th is the newest, in either order

    def test_without_workloads_the_entry_speaks_for_all_it_judged(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0})])
        self.assertEqual(list(advise([found], subject()).skip_values), ["v"])
        self.assertEqual(list(advise([found], subject(), None).skip_values), ["v"])

    def test_no_judged_workload_leaves_everything_in(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0})])
        self.assertEqual(advise([found], subject(), []).skip_values, {})

    def test_the_workloads_do_not_change_what_families_say(self):
        fresh = entry("b", patches=[patch("family-vk-moe-matmul-c4", "slower")])
        self.assertEqual(list(advise([fresh], subject(), ["u2", "u5"]).skip_families), ["vk-moe-matmul"])


class NothingSeenTest(unittest.TestCase):
    """`none` is no reason to leave a value out unless the screen could have seen a gain: every change and the gap between its base arms, on every judged workload, within the minimum
    relative effect of a verdict (3 percent)."""

    def none(self, change_pct: dict, gaps: dict | None = None, campaign: str = "a", day: str = "2026-12-17", **changes):
        found = entry(campaign, day, values=[value("v", "none", change_pct)], **changes)
        if gaps is not None:
            found["base_gap_pct"] = gaps
        return found

    def test_small_changes_and_a_small_gap_leave_the_value_out(self):
        result = advise([self.none({"u2": 1.2, "u5": -2.9}, {"u2": 0.5, "u5": 2.9})], subject())
        self.assertEqual(list(result.skip_values), ["v"])
        self.assertEqual(result.known_values, {"v": "none"})

    def test_the_minimum_effect_itself_is_within(self):
        self.assertEqual(list(advise([self.none({"u2": 3.0, "u5": -3.0}, {"u2": 3.0, "u5": 3.0})], subject()).skip_values), ["v"])

    def test_the_minimum_effect_is_the_one_of_overgear_stats(self):
        from overgear import stats
        self.assertEqual(cookbook_advice.cookbook.MIN_EFFECT_PCT, stats.MIN_REL * 100)
        just_over = stats.MIN_REL * 100 + 0.01
        self.assertEqual(advise([self.none({"u2": just_over, "u5": 0.0}, {"u2": 0.5, "u5": 0.5})], subject()).skip_values, {})

    def test_a_change_beyond_the_minimum_effect_is_tried_again(self):
        """swaps24 on u2 of the real qwen4-q8-1m screen: +4.1 percent and no difference measured, because its base arms were far apart."""
        for pct in ({"u2": 4.1, "u5": 0.2}, {"u2": 0.2, "u5": -3.2}, {"u2": 6.7, "u5": 2.1}):
            with self.subTest(change_pct=pct):
                result = advise([self.none(pct, {"u2": 0.5, "u5": 0.5})], subject())
                self.assertEqual((result.skip_values, result.known_values), ({}, {}))

    def test_a_gap_between_the_base_arms_beyond_the_minimum_effect_is_tried_again(self):
        for gaps in ({"u2": 3.1, "u5": 0.5}, {"u2": 0.5, "u5": 9.0}):
            with self.subTest(gaps=gaps):
                self.assertEqual(advise([self.none({"u2": 0.4, "u5": 0.2}, gaps)], subject()).skip_values, {})

    def test_a_change_or_a_gap_that_is_not_known_is_tried_again(self):
        for pct, gaps in (({"u2": None, "u5": 0.2}, {"u2": 0.5, "u5": 0.5}), ({"u2": 0.4, "u5": 0.2}, {"u2": None, "u5": 0.5}), ({"u2": 0.4, "u5": 0.2}, {"u2": 0.5}),
                          ({"u2": 0.4, "u5": 0.2}, {}), ({}, {"u2": 0.5, "u5": 0.5})):
            with self.subTest(change_pct=pct, gaps=gaps):
                found = entry("a", values=[value("v", "none", pct, verdicts={"u2": SAME, "u5": SAME})])
                found["base_gap_pct"] = gaps
                self.assertEqual(advise([found], subject()).skip_values, {})

    def test_only_the_judged_workloads_count(self):
        found = entry("a", values=[value("v", "none", {"u2": 0.4, "u5": 0.2, "w2": 9.0}, verdicts={"u2": SAME, "u5": SAME, "w2": SAME})])
        found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5, "w2": 9.0}
        self.assertEqual(list(advise([found], subject(), ["u2", "u5"]).skip_values), ["v"])
        self.assertEqual(advise([found], subject(), ["u2", "w2"]).skip_values, {})
        self.assertEqual(advise([found], subject()).skip_values, {})  # no workloads: all the entry judged

    def test_slower_needs_no_such_proof(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0, "u5": 0.2})])
        found["base_gap_pct"] = {"u2": 9.0, "u5": None}
        self.assertEqual(list(advise([found], subject()).skip_values), ["v"])

    def test_the_newest_entry_that_judged_the_value_decides_even_when_it_saw_nothing(self):
        older = entry("older", "2026-12-01", values=[value("v", "slower", {"u2": -8.0, "u5": -7.0}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD})])
        newer = self.none({"u2": 4.1, "u5": 0.2}, {"u2": 0.5, "u5": 0.5}, campaign="newer", day="2026-12-10")
        self.assertEqual(advise([older, newer], subject()).skip_values, {})
        self.assertEqual(advise([older, newer], subject()).known_values, {})


class ActsAtFillTest(unittest.TestCase):
    """A value of a knob that acts at a filled context (`acts_at_fill` of the catalog: K/V type, micro-batch, prefill) is never left out on the verdict of prompts of 100 tokens: the
    entry must have judged it on w4 or cc, and the outcome counts that workload too."""

    FILL = {"kvq8"}

    def kv(self, outcome: str, change_pct: dict, **kwargs):
        return value("kvq8", outcome, change_pct, knob="kv", **kwargs)

    def test_a_value_judged_on_short_prompts_only_is_never_left_out(self):
        for outcome in ("slower", "none"):
            with self.subTest(outcome=outcome):
                found = entry("a", values=[self.kv(outcome, {"u2": -8.0 if outcome == "slower" else 0.3, "u5": -7.0 if outcome == "slower" else 0.2})])
                result = advise([found], subject(), ["u2", "u5"], None, self.FILL)
                self.assertEqual((result.skip_values, result.known_values), ({}, {}))

    def test_the_same_verdict_leaves_out_a_value_that_does_not_act_at_fill(self):
        found = entry("a", values=[self.kv("slower", {"u2": -8.0, "u5": -7.0})])
        self.assertEqual(list(advise([found], subject(), ["u2", "u5"], None, set()).skip_values), ["kvq8"])
        self.assertEqual(list(advise([found], subject(), ["u2", "u5"], None, None).skip_values), ["kvq8"])
        self.assertEqual(list(advise([found], subject(), ["u2", "u5"], None, {"other"}).skip_values), ["kvq8"])

    def test_a_value_judged_at_w4_or_cc_is_left_out_when_slower_there(self):
        for fill in ("w4", "cc"):
            with self.subTest(fill=fill):
                found = entry("a", "2026-12-17", values=[self.kv("slower", {"u2": 0.5, "u5": 0.3, fill: -9.5}, verdicts={"u2": SAME, "u5": SAME, fill: SLOWER_WORD})])
                found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5, fill: 1.0}
                result = advise([found], subject(), ["u2", "u5"], None, self.FILL)
                self.assertEqual(result.skip_values, {"kvq8": "kvq8 was slower in a (2026-12-17, %s -9.5 %%)" % fill})

    def test_a_value_that_reads_a_long_prompt_faster_is_not_left_out_as_none(self):
        """A prefill chunk moves the reading of w4 and nothing else: an outcome of the decode words alone would be `none`, and the next campaign would skip the one value that helps."""
        verdicts = {"u2": SAME, "u5": SAME, "w4": SAME, "w4.read": FASTER_WORD}
        found = entry("a", values=[self.kv("none", {"u2": 0.1, "u5": 0.2, "w4": 0.3, "w4.read": 12.0}, verdicts=verdicts)])
        found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5, "w4": 1.0, "w4.read": 1.0}
        self.assertEqual(advise([found], subject(), ["u2", "u5"], None, self.FILL).skip_values, {})
        slower = entry("a", values=[self.kv("slower", {"u2": 0.1, "u5": 0.2, "w4": 0.3, "w4.read": -12.0}, verdicts={**verdicts, "w4.read": SLOWER_WORD})])
        slower["base_gap_pct"] = found["base_gap_pct"]
        self.assertEqual(list(advise([slower], subject(), ["u2", "u5"], None, self.FILL).skip_values), ["kvq8"])

    def test_the_reading_of_a_workload_that_the_campaign_judges_is_judged_for_a_value_that_does_not_act_at_fill(self):
        """Review3 M6: `threads16` read w4 in 121.6 s against 133.0 and the screen has w4: the faster reading was `faster on w4.read, which this screen does not judge`, and a slower one was
        told as `made no difference`."""
        verdicts = {"u2": SAME, "u5": SAME, "w4": SAME, "w4.read": FASTER_WORD}
        found = entry("a", "2026-12-17", values=[self.kv("faster", {"u2": 0.1, "u5": 0.2, "w4": 0.3, "w4.read": 9.0}, verdicts=verdicts)])
        found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5, "w4": 1.0, "w4.read": 1.0}
        result = advise([found], subject(), ["u2", "u5", "w4"], None, set())
        self.assertEqual((result.skip_values, result.known_values, result.hints), ({}, {"kvq8": "faster"}, []))
        slower = entry("a", "2026-12-17", values=[self.kv("slower", {"u2": 0.1, "u5": 0.2, "w4": 0.3, "w4.read": -12.0}, verdicts={**verdicts, "w4.read": SLOWER_WORD})])
        slower["base_gap_pct"] = found["base_gap_pct"]
        self.assertEqual(advise([slower], subject(), ["u2", "u5", "w4"], None, set()).skip_values, {"kvq8": "kvq8 was slower in a (2026-12-17, w4.read -12.0 %)"})
        self.assertIn("w4.read +9.0 %, which this screen does not judge", advise([found], subject(), ["u2", "u5"], None, set()).hints[0])  # a campaign without w4 does not judge its reading

    def test_the_fill_workload_counts_in_the_outcome_even_when_the_screen_does_not_ask_for_it(self):
        """f16 K/V: +4 percent on short prompts, -7 percent at fill: the entry says mixed, which is never left out."""
        found = entry("a", values=[self.kv("mixed", {"u2": 4.7, "u5": 4.1, "w4": -6.7}, verdicts={"u2": FASTER_WORD, "u5": FASTER_WORD, "w4": SLOWER_WORD})])
        result = advise([found], subject(), ["u2", "u5"], None, self.FILL)
        self.assertEqual((result.skip_values, result.known_values), ({}, {"kvq8": "mixed"}))

    def test_a_none_at_fill_is_left_out_only_when_the_screen_could_have_seen_a_gain_there(self):
        found = entry("a", values=[self.kv("none", {"u2": 0.3, "u5": 0.2, "w4": 1.1})])
        found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5, "w4": 1.0}
        self.assertEqual(list(advise([found], subject(), ["u2", "u5"], None, self.FILL).skip_values), ["kvq8"])
        found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5, "w4": 5.7}  # w4's smallest effect is about 5.7 percent: this screen could not see a gain at fill
        self.assertEqual(advise([found], subject(), ["u2", "u5"], None, self.FILL).skip_values, {})
        found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5}
        self.assertEqual(advise([found], subject(), ["u2", "u5"], None, self.FILL).skip_values, {})

    def test_an_older_entry_judged_at_fill_speaks_when_the_newer_one_did_not(self):
        older = entry("older", "2026-12-01", values=[self.kv("slower", {"u2": 0.5, "u5": 0.3, "w4": -9.5}, verdicts={"u2": SAME, "u5": SAME, "w4": SLOWER_WORD})])
        newer = entry("newer", "2026-12-10", values=[self.kv("faster", {"u2": 9.0, "u5": 8.0})])
        result = advise([older, newer], subject(), ["u2", "u5"], None, self.FILL)
        self.assertEqual(result.skip_values, {"kvq8": "kvq8 was slower in older (2026-12-01, w4 -9.5 %)"})
        self.assertEqual(advise([older, newer], subject(), ["u2", "u5"], None, set()).skip_values, {})

    def test_the_hint_of_a_stale_entry_is_the_same(self):
        found = entry("a", build=None, values=[self.kv("faster", {"u2": 9.0, "u5": 8.0})])
        self.assertEqual(len(advise([found], subject(), ["u2", "u5"], None, self.FILL).hints), 1)

    def test_every_knob_of_the_catalog_that_the_owner_named_acts_at_fill(self):
        from overgear import knobs
        acts = {found["id"] for engine in knobs.ENGINES for found in knobs.load(engine) if found.get("acts_at_fill")}
        self.assertEqual(acts, {"ub", "kv", "draft_ub", "prefill", "kv_fp16", "ub_moe", "ub_cache", "chunk", "short_ubatch", "short_ubatch_off"})  # `chunk` is strata-nemochonk's prefill chunk, as `prefill` is strata-q4's


class SameChangeTest(unittest.TestCase):
    """A value is the change the catalog gives it, whatever its name: a name that stands for another change now is unknown."""

    def test_the_same_change_under_the_same_name_is_the_value(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0}, change={"options": {"ubatch": 128}})])
        self.assertEqual(list(advise([found], subject(), None, {"v": {"options": {"ubatch": 128}}}).skip_values), ["v"])

    def test_another_change_under_the_same_name_is_unknown(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0}, change={"options": {"ubatch": 128}})])
        result = advise([found], subject(), None, {"v": {"options": {"ubatch": 256}}})
        self.assertEqual((result.skip_values, result.known_values), ({}, {}))

    def test_a_name_the_catalog_does_not_have_now_is_unknown(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0})])
        self.assertEqual(advise([found], subject(), None, {"other": {"options": {"x": "other"}}}).skip_values, {})

    def test_without_the_catalog_the_change_is_not_compared(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0})])
        self.assertEqual(list(advise([found], subject(), None, None).skip_values), ["v"])

    def test_an_older_entry_with_the_change_of_now_speaks_when_the_newer_one_has_another(self):
        older = entry("older", "2026-12-01", values=[value("v", "slower", {"u2": -8.0}, change={"options": {"ubatch": 128}})])
        newer = entry("newer", "2026-12-10", values=[value("v", "faster", {"u2": 9.0}, change={"options": {"ubatch": 64}})])
        result = advise([older, newer], subject(), None, {"v": {"options": {"ubatch": 128}}})
        self.assertEqual(result.skip_values, {"v": "v was slower in older (2026-12-01, u2 -8.0 %)"})

    def test_the_comparison_is_of_the_whole_change(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0}, change={"env": {"A": "1"}, "extra_argv": ["-t", "8"]})])
        self.assertEqual(list(advise([found], subject(), None, {"v": {"extra_argv": ["-t", "8"], "env": {"A": "1"}}}).skip_values), ["v"])
        self.assertEqual(advise([found], subject(), None, {"v": {"extra_argv": ["-t", "8"]}}).skip_values, {})


class SameBaseTest(unittest.TestCase):
    """The values were judged on a base arm: an entry whose base is not the base of the campaign that asks has its values left unheard (its patches are not about the base)."""

    def values(self):
        return [value("v", "slower", {"u2": -8.0}, change={"options": {"x": "v"}})]

    def test_the_same_base_speaks(self):
        self.assertEqual(list(advise([entry("a", values=self.values())], subject()).skip_values), ["v"])

    def test_another_drafter_spec_or_kv_type_is_another_base(self):
        for key, other in (("drafter", None), ("drafter", "dflash2"), ("spec", 2), ("spec", None), ("kv_type", "f16")):
            with self.subTest(key=key, other=other):
                result = advise([entry("a", "2026-12-17", values=self.values())], subject(base={**BASE, key: other}))
                self.assertEqual((result.skip_values, result.known_values), ({}, {}))
                self.assertEqual(len(result.hints), 1)
                self.assertIn(f"{key} {BASE[key] if BASE[key] is not None else 'none'} there, {other if other is not None else 'none'} here", result.hints[0])

    def test_another_environment_is_another_base(self):
        for env, text in (({}, "env GGML_VK_ALLOW_GRAPHICS_QUEUE 1 there, not set here"), ({"GGML_VK_ALLOW_GRAPHICS_QUEUE": "0"}, "env GGML_VK_ALLOW_GRAPHICS_QUEUE 1 there, 0 here"),
                          ({"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "X": "1"}, "env X not set there, 1 here")):
            with self.subTest(env=env):
                result = advise([entry("a", values=self.values())], subject(base={**BASE, "env": env}))
                self.assertEqual(result.skip_values, {})
                self.assertIn(text, result.hints[0])

    def test_other_flags_are_another_base(self):
        result = advise([entry("a", values=self.values())], subject(base={**BASE, "flags": ["--jinja", "--offline", "-fa off", "--no-mmap"]}))
        self.assertEqual(result.skip_values, {})
        self.assertIn("flag -fa on only there", result.hints[0])
        self.assertIn("flag -fa off only here", result.hints[0])
        self.assertIn("flag --no-mmap only here", result.hints[0])

    def test_the_order_of_the_flags_does_not_matter(self):
        result = advise([entry("a", values=self.values())], subject(base={**BASE, "flags": ["-fa on", "--offline", "--jinja"]}))
        self.assertEqual(list(result.skip_values), ["v"])

    def test_an_entry_with_no_base_is_another_base(self):
        result = advise([entry("a", values=self.values(), base=None)], subject())
        self.assertEqual(result.skip_values, {})
        self.assertIn("its base is not known", result.hints[0])

    def test_a_campaign_that_has_no_base_to_compare_does_not_compare(self):
        """The research night asks for families: no base, and the values are not read."""
        result = advise([entry("a", values=self.values(), patches=[patch("family-vk-moe-matmul-c4", "slower")], base=None)], subject(base=None))
        self.assertEqual(list(result.skip_families), ["vk-moe-matmul"])
        self.assertEqual(result.hints, [])

    def test_the_patches_of_an_entry_on_another_base_still_speak(self):
        found = entry("a", "2026-12-17", values=self.values(), patches=[patch("family-vk-moe-matmul-c4", "slower")])
        result = advise([found], subject(base={**BASE, "spec": 3}))
        self.assertEqual(result.skip_values, {})
        self.assertEqual(list(result.skip_families), ["vk-moe-matmul"])

    def test_an_older_entry_on_the_same_base_speaks_when_the_newer_one_is_on_another(self):
        older = entry("older", "2026-12-01", values=self.values())
        newer = entry("newer", "2026-12-10", values=[value("v", "faster", {"u2": 9.0}, change={"options": {"x": "v"}})], base={**BASE, "spec": 3})
        result = advise([older, newer], subject())
        self.assertEqual(result.skip_values, {"v": "v was slower in older (2026-12-01, u2 -8.0 %)"})

    def test_the_hint_of_another_base_says_what_the_entry_found_faster_and_that_it_skips_nothing(self):
        found = entry("a", "2026-12-17", values=[value("v", "faster", {"u2": 9.5})])
        result = advise([found], subject(base={**BASE, "spec": 3}))
        self.assertEqual(result.hints, ["a (2026-12-17) does not judge the values of this campaign because its values were judged on another base (spec 1 there, 3 here); "
                                        "it found v faster (u2 +9.5 %)."])

    def test_a_stale_entry_is_not_asked_about_its_base_and_has_one_hint(self):
        result = advise([entry("a", values=self.values(), context=1)], subject(base={**BASE, "spec": 3}))
        self.assertEqual(len(result.hints), 1)
        self.assertIn("is stale", result.hints[0])


class MeasuredTest(unittest.TestCase):
    def test_the_reasons_and_the_hints_print_the_day_not_the_time(self):
        found = entry("a", "2026-12-17", values=[value("v", "slower", {"u2": -8.0})], patches=[patch("family-vk-moe-matmul-c4", "slower")])
        found["measured"] = found["values_measured"] = found["patches_measured"] = "2026-12-17T23:59:58+01:00"
        result = advise([found], subject())
        self.assertEqual(result.skip_values["v"], "v was slower in a (2026-12-17, u2 -8.0 %)")
        self.assertEqual(result.skip_families["vk-moe-matmul"], "family-vk-moe-matmul-c4 was slower in a (2026-12-17)")
        stale_one = dict(found, build=None)
        self.assertTrue(advise([stale_one], subject()).hints[0].startswith("a (2026-12-17) is stale"))


class EachOwnTimeTest(unittest.TestCase):
    """The newest word about a value is the screen that ran last, and about a family the night that ran last: a night after an old screen does not make the screen new."""

    def two(self, screen_day: str, night_day: str, **kwargs):
        return entry("a", screen_day, values=[value("v", "slower", {"u2": -8.0})], patches=[patch("family-vk-moe-matmul-c4", "slower")],
                     measured=night_day + "T10:00:00+01:00", patches_measured=night_day + "T10:00:00+01:00", **kwargs)

    def test_an_old_screen_with_a_later_night_is_not_newer_than_a_screen_between_them(self):
        """The reviewer's case. `a` screened on the 10th and ran a night on the 20th; `b` screened on the 15th. For the value, `b` is the newest."""
        a = self.two("2026-12-10", "2026-12-20")
        b = entry("b", "2026-12-15", values=[value("v", "faster", {"u2": 9.0})])
        for entries in ([a, b], [b, a]):
            result = advise(entries, subject())
            self.assertEqual((result.skip_values, result.known_values), ({}, {"v": "faster"}))
        a_screen_alone = entry("a", "2026-12-10", values=[value("v", "slower", {"u2": -8.0})])
        self.assertEqual(list(advise([a_screen_alone, b], subject()).skip_values), [])

    def test_the_family_is_judged_by_the_night_not_by_the_screen(self):
        a = self.two("2026-12-10", "2026-12-20")
        b = entry("b", "2026-12-15", values=[value("v", "faster", {"u2": 9.0})], patches=[patch("family-vk-moe-matmul-c9", "faster")])
        result = advise([b, a], subject())  # file order: by `measured`, b (15th), a (20th)
        self.assertEqual(list(result.skip_families), ["vk-moe-matmul"])  # a's night is the newest
        c = entry("c", "2026-12-19", patches=[patch("family-vk-moe-matmul-c12", "faster")])
        self.assertEqual(advise([a, c], subject()).skip_families, {"vk-moe-matmul": "family-vk-moe-matmul-c4 was slower in a (2026-12-20)"})  # a's night after c's: a is the newest

    def test_each_reason_says_the_day_of_its_own_time(self):
        a = self.two("2026-12-10", "2026-12-20")
        result = advise([a], subject())
        self.assertEqual(result.skip_values["v"], "v was slower in a (2026-12-10, u2 -8.0 %)")
        self.assertEqual(result.skip_families["vk-moe-matmul"], "family-vk-moe-matmul-c4 was slower in a (2026-12-20)")

    def test_an_entry_with_no_screen_has_no_word_on_values_and_one_with_no_night_none_on_families(self):
        only_night = entry("a", patches=[patch("family-vk-moe-matmul-c4", "slower")])
        only_screen = entry("b", values=[value("v", "slower", {"u2": -8.0})])
        result = advise([only_night, only_screen], subject())
        self.assertEqual((list(result.skip_values), list(result.skip_families)), (["v"], ["vk-moe-matmul"]))

    def test_the_hint_of_a_stale_entry_says_the_day_it_was_last_measured(self):
        a = self.two("2026-12-10", "2026-12-20", build=None)
        self.assertTrue(advise([a], subject()).hints[0].startswith("a (2026-12-20) is stale"))

    def test_entries_of_one_moment_keep_their_order_in_the_file(self):
        first = entry("first", "2026-12-10", values=[value("v", "slower", {"u2": -8.0})])
        second = entry("second", "2026-12-10", values=[value("v", "faster", {"u2": 9.0})])
        self.assertEqual(advise([first, second], subject()).skip_values, {})
        self.assertEqual(list(advise([second, first], subject()).skip_values), ["v"])


class FasterElsewhereTest(unittest.TestCase):
    """A value that was faster on any workload the entry judged is never left out, the workload being asked for or not: the hint says the gain."""

    def judged(self, **verdicts):
        words = {"u2": SLOWER_WORD, "u5": SLOWER_WORD, **verdicts}
        return entry("a", "2026-12-17", values=[value("v", "mixed", {name: -8.0 if word == SLOWER_WORD else 6.0 if word == FASTER_WORD else 0.1 for name, word in words.items()},
                                                      verdicts=words)])

    def test_a_value_faster_on_a_workload_the_screen_does_not_judge_is_not_left_out_and_the_hint_says_the_gain(self):
        """kvf16 of the real campaigns: slower on u2 and u5, faster at w4 (or the other way): the screen of u2 and u5 must still make it."""
        result = advise([self.judged(w2=FASTER_WORD)], subject(), ["u2", "u5"])
        self.assertEqual((result.skip_values, result.known_values), ({}, {}))
        self.assertEqual(result.hints, ["v was faster in a (2026-12-17) on w2 +6.0 %, which this screen does not judge, so it is not left out whatever it did on the others."])

    def test_several_workloads_and_a_gain_that_is_not_known_are_said(self):
        found = entry("a", "2026-12-17", values=[value("v", "mixed", {"u2": -8.0, "u5": -7.0, "w2": 6.0, "w5": None}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD, "w2": FASTER_WORD,
                                                                                                                              "w5": FASTER_WORD})])
        self.assertEqual(advise([found], subject(), ["u2", "u5"]).hints,
                         ["v was faster in a (2026-12-17) on w2 +6.0 % and w5, which this screen does not judge, so it is not left out whatever it did on the others."])

    def test_the_same_value_is_left_out_when_it_was_never_faster(self):
        found = entry("a", values=[value("v", "slower", {"u2": -8.0, "u5": -7.0, "w2": -1.0}, verdicts={"u2": SLOWER_WORD, "u5": SLOWER_WORD, "w2": SAME})])
        result = advise([found], subject(), ["u2", "u5"])
        self.assertEqual(list(result.skip_values), ["v"])
        self.assertEqual(result.hints, [])

    def test_a_value_faster_on_a_workload_that_is_asked_for_is_a_mixed_or_faster_value_as_before(self):
        result = advise([self.judged(u5=FASTER_WORD)], subject(), ["u2", "u5"])
        self.assertEqual((result.skip_values, result.known_values, result.hints), ({}, {"v": "mixed"}, []))

    def test_without_the_workloads_the_value_is_judged_on_all_it_has(self):
        self.assertEqual(advise([self.judged(w2=FASTER_WORD)], subject()).skip_values, {})

    def test_a_none_that_is_faster_elsewhere_is_not_left_out_either(self):
        found = entry("a", values=[value("v", "none", {"u2": 0.1, "u5": 0.2, "w4": 5.9}, verdicts={"u2": SAME, "u5": SAME, "w4": FASTER_WORD})])
        found["base_gap_pct"] = {"u2": 0.5, "u5": 0.5, "w4": 1.0}
        result = advise([found], subject(), ["u2", "u5"])
        self.assertEqual(result.skip_values, {})
        self.assertIn("w4 +5.9 %", result.hints[0])

    def test_the_newest_entry_decides_and_an_older_gain_elsewhere_does_not_stop_a_newer_slower(self):
        older = entry("older", "2026-12-01", values=[value("v", "mixed", {"u2": -8.0, "w2": 6.0}, verdicts={"u2": SLOWER_WORD, "w2": FASTER_WORD})])
        newer = entry("newer", "2026-12-10", values=[value("v", "slower", {"u2": -8.0})])
        self.assertEqual(list(advise([older, newer], subject(), ["u2"]).skip_values), ["v"])


class ExpertsInRamTest(unittest.TestCase):
    """A value of a knob that depends on the experts the host holds is heard only from an entry whose share of layers with their experts in RAM is within 10 points."""

    RAM = {"v"}

    def at(self, share, **kwargs):
        return entry("a", "2026-12-17", values=[value("v", "slower", {"u2": -8.0})], **{"base": {**BASE, "ram_share": share}, **kwargs})

    def ask(self, entries, here, ram=RAM):
        return advise(entries, subject(base={**BASE, "ram_share": here}), None, None, None, ram)

    def test_a_share_within_ten_points_is_heard(self):
        for there, here in ((0.50, 0.50), (0.50, 0.60), (0.60, 0.50), (0.0, 0.10), (0.9, 1.0), (0.333, 0.433)):
            with self.subTest(there=there, here=here):
                self.assertEqual(list(self.ask([self.at(there)], here).skip_values), ["v"])

    def test_a_share_further_apart_is_not_heard(self):
        for there, here in ((0.50, 0.61), (0.61, 0.50), (0.0, 0.11), (0.0, 0.75), (0.25, 0.75), (1.0, 0.0), (0.5, 0.05), (0.05, 0.5)):  # the last two: 20 of 40 layers on the card against 38
            with self.subTest(there=there, here=here):
                result = self.ask([self.at(there)], here)
                self.assertEqual((result.skip_values, result.known_values), ({}, {}))

    def test_the_reviewers_case_a_screen_with_nothing_in_ram_does_not_speak_for_one_with_thirty_of_forty_layers(self):
        """threads, lazy loading, the experts' read-ahead: what they do depends on how much of the experts the host holds."""
        self.assertEqual(self.ask([self.at(0.0)], 0.75).skip_values, {})

    def test_a_value_of_another_kind_is_heard_whatever_the_share(self):
        self.assertEqual(list(self.ask([self.at(0.0)], 0.75, ram=set()).skip_values), ["v"])
        self.assertEqual(list(self.ask([self.at(0.0)], 0.75, ram=None).skip_values), ["v"])
        self.assertEqual(list(self.ask([self.at(0.0)], 0.75, ram={"other"}).skip_values), ["v"])

    def test_a_share_that_cannot_be_known_on_a_llama_cpp_engine_is_not_close(self):
        """The intake has no `layers`: nothing says how much of the model the host holds, so no entry speaks for such a value, unknown on both sides included."""
        for there, here in ((None, None), (None, 0.5), (0.5, None), (None, 0.0), (0.0, None)):
            with self.subTest(there=there, here=here):
                result = self.ask([self.at(there)], here)
                self.assertEqual((result.skip_values, result.known_values), ({}, {}))

    def test_an_engine_that_has_no_such_share_by_its_nature_is_alike_on_both_sides_and_one_that_has_it_on_one_side_is_not(self):
        """Strata places its experts by its own rules: its bases have none, and an entry of the same build speaks for them."""
        strata = {"family": "strata-q4", "pin": "c" * 40, "patches": "d" * 64}
        both = lambda there, here: advise([entry("a", values=[value("v", "slower", {"u2": -8.0})], build=dict(strata), base={**BASE, "ram_share": there})],
                                          subject(build=dict(strata), base={**BASE, "ram_share": here}), None, None, None, {"v"})
        self.assertEqual(list(both(None, None).skip_values), ["v"])
        self.assertEqual(both(None, 0.5).skip_values, {})
        self.assertEqual(both(0.5, None).skip_values, {})
        self.assertEqual(list(both(0.5, 0.55).skip_values), ["v"])

    def test_the_share_does_not_make_the_base_another_base_for_the_other_values(self):
        """It is a tolerance, not an equality: the flags and the variables are what the bases are compared on."""
        other = entry("a", values=[value("v", "slower", {"u2": -8.0}), value("w", "slower", {"u2": -8.0})], base={**BASE, "ram_share": 0.0})
        result = self.ask([other], 0.75, ram={"v"})
        self.assertEqual((list(result.skip_values), result.hints), (["w"], []))

    def test_an_older_entry_with_a_close_share_speaks_when_the_newer_one_has_a_far_one(self):
        older = entry("older", "2026-12-01", values=[value("v", "slower", {"u2": -8.0})], base={**BASE, "ram_share": 0.7})
        newer = entry("newer", "2026-12-10", values=[value("v", "faster", {"u2": 9.0})], base={**BASE, "ram_share": 0.0})
        self.assertEqual(self.ask([older, newer], 0.75).skip_values, {"v": "v was slower in older (2026-12-01, u2 -8.0 %)"})

    def test_the_gap_is_the_one_of_the_cookbook(self):
        self.assertEqual(cookbook_advice.cookbook.MAX_RAM_SHARE_GAP, 0.10)

    def test_an_entry_with_no_base_is_not_heard_for_such_a_value(self):
        self.assertEqual(self.ask([self.at(0.5, base=None)], 0.5).skip_values, {})


class ConditionsTest(unittest.TestCase):
    """What was closed under other conditions than those of now is not left out."""

    def test_a_value_and_a_family_are_tried_again_and_the_value_says_why(self):
        found = entry("old", values=[value("v1", "slower", {"u2": -8.0}), value("v2", "slower", {"u2": -8.0})], patches=[patch("family-x-c1", "slower"), patch("family-y-c2", "slower")],
                      closed_under=[{"levers": ["v1", "patch family-x-c1"], "copy_queue": "compute"}, {"levers": ["v2", "patch family-y-c2"], "copy_queue": "universal"}])
        result = advise([found], subject(now={"copy_queue": "universal"}), ["u2"])
        self.assertEqual((list(result.skip_values), list(result.skip_families), result.known_values), (["v2"], ["y"], {"v2": "slower"}))
        self.assertEqual(result.hints, ["v1 is tried again: it was slower in old (2026-12-17), but under other conditions: compute queue then, universal queue now."])
        result = advise([found], subject(), ["u2"])  # what this PC is like is not known: every word stands
        self.assertEqual((list(result.skip_values), list(result.skip_families), result.hints), (["v1", "v2"], ["x", "y"], []))


class AskTest(unittest.TestCase):
    """`ask`: the recipe of an intake and an engine in a repository, and what it says to a campaign with a base."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = tmp.name
        self.intake = intake()
        self.intake["model"]["arch"] = "qwen35"
        self.intake["engines"] = {"llama-vulkan": {"usable": True, "config": {"max_context": 262144}}}
        self.key = {"arch": "qwen35", "engine": "llama-vulkan", "memory": "vram"}
        patcher = mock.patch.object(cookbook_advice.cookbook, "build_of", return_value=copy.deepcopy(BUILD))
        patcher.start()
        self.addCleanup(patcher.stop)

    def recipe(self, *entries):
        for found in entries:
            cookbook_advice.cookbook.put(self.key, found, self.repo)

    def test_a_recipe_with_entries_gives_its_key_and_its_advice(self):
        self.recipe(entry("a", values=[value("v", "slower", {"u2": -8.0}, change={"options": {"x": "v"}})]))
        key, advice = cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE, {"v": {"options": {"x": "v"}}})
        self.assertEqual(key, self.key)
        self.assertEqual(list(advice.skip_values), ["v"])

    def test_the_workloads_the_base_the_changes_and_the_knobs_that_act_at_fill_reach_the_advice(self):
        self.recipe(entry("a", values=[value("v", "slower", {"u2": -8.0}, change={"options": {"x": "v"}})]))
        same = {"v": {"options": {"x": "v"}}}
        self.assertEqual(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2", "u5"], BASE, same)[1].skip_values, {})
        self.assertEqual(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], {**BASE, "spec": 4}, same)[1].skip_values, {})
        self.assertEqual(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE, {"v": {"options": {"x": "other"}}})[1].skip_values, {})
        self.assertEqual(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE, same, {"v"})[1].skip_values, {})
        self.assertEqual(list(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE, same, set())[1].skip_values), ["v"])

    def test_the_conditions_of_now_reach_the_advice(self):
        self.recipe(entry("a", values=[value("v", "slower", {"u2": -8.0})], closed_under=[{"levers": ["v"], "copy_queue": "compute"}]))
        with mock.patch.object(conditions, "now", return_value={"copy_queue": "universal"}) as now:
            for config, skipped in ((None, ["v"]), ({"llama": {}}, [])):
                self.assertEqual(list(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE, config=config)[1].skip_values), skipped)
        now.assert_called_once_with({"llama": {}}, self.intake, "llama-vulkan")

    def test_the_values_that_depend_on_the_experts_in_ram_reach_the_advice(self):
        self.recipe(entry("a", values=[value("v", "slower", {"u2": -8.0}, change={"options": {"x": "v"}})], base={**BASE, "ram_share": 0.0}))
        same = {"v": {"options": {"x": "v"}}}
        far = {**BASE, "ram_share": 0.75}
        self.assertEqual(list(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], far, same, None, set())[1].skip_values), ["v"])
        self.assertEqual(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], far, same, None, {"v"})[1].skip_values, {})
        self.assertEqual(list(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], {**BASE, "ram_share": 0.05}, same, None, {"v"})[1].skip_values), ["v"])

    def test_the_base_may_be_a_function_that_is_called_only_when_there_is_something_to_compare(self):
        calls = []
        self.assertEqual(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], lambda: calls.append(1) or BASE), (self.key, None))
        self.assertEqual(calls, [], "no recipe: the launch of the base arm is not even planned")
        self.recipe(entry("a", values=[value("v", "slower", {"u2": -8.0})]))
        cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], lambda: calls.append(1) or BASE)
        self.assertEqual(calls, [1])

    def test_with_no_recipe_file_it_never_refuses_whatever_else_is_wrong(self):
        broken = intake()
        broken["model"]["arch"] = "qwen35"
        broken["engines"] = self.intake["engines"]
        del broken["sizes"]  # the subject cannot be read, and nobody asks it
        with mock.patch.object(cookbook_advice.cookbook, "build_of", side_effect=cookbook_advice.cookbook.CookbookError("no stamp that can be read")):
            self.assertEqual(cookbook_advice.ask(broken, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE), (self.key, None))
        self.assertEqual(cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS), (self.key, None))

    def test_an_intake_that_names_no_recipe_has_none_to_ask(self):
        for engine in ("llama-hip", "strata-q4"):
            self.assertEqual(cookbook_advice.ask(self.intake, engine, self.repo, TRAITS, ["u2"], BASE), (None, None))
        no_arch = intake()
        self.assertEqual(cookbook_advice.ask(no_arch, "llama-vulkan", self.repo, TRAITS), (None, None))

    def test_a_recipe_file_that_cannot_be_read_refuses(self):
        path = os.path.join(self.repo, cookbook_advice.cookbook.path_of(self.key))
        os.makedirs(os.path.dirname(path))
        for data in (b"not json", b"\xff\xfe not utf-8"):
            with self.subTest(data=data):
                with open(path, "wb") as handle:
                    handle.write(data)
                with self.assertRaisesRegex(cookbook_advice.cookbook.CookbookError, "qwen35--llama-vulkan--vram.json"):
                    cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE)

    def test_a_recipe_that_cannot_be_judged_is_a_cookbook_error_with_the_message(self):
        self.recipe(entry("a", values=[value("v", "slower", {"u2": -8.0})]))
        broken = copy.deepcopy(self.intake)
        del broken["sizes"]
        with self.assertRaisesRegex(cookbook_advice.cookbook.CookbookError, "weights|sizes"):
            cookbook_advice.ask(broken, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE)

    def test_the_build_of_the_asking_side_is_the_stamp_beside_its_binary(self):
        self.recipe(entry("a", values=[value("v", "slower", {"u2": -8.0})]))
        with mock.patch.object(cookbook_advice.cookbook, "build_of", return_value=None) as build:
            advice = cookbook_advice.ask(self.intake, "llama-vulkan", self.repo, TRAITS, ["u2"], BASE)[1]
        build.assert_called_once_with("llama-vulkan")
        self.assertEqual(advice.skip_values, {})
        self.assertIn("the build of this campaign is not known", advice.hints[0])


class CuresThatWorkedTest(unittest.TestCase):
    """`cures_that_worked`: what the loop of `improve` tries first, because a series called it faster on this engine and memory placement."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = tmp.name
        self.intake = intake()
        self.intake["model"]["arch"] = "qwen35"
        self.intake["engines"] = {"llama-vulkan": {"usable": True, "config": {"max_context": 262144}}}

    def recipe(self, arch: str, campaign: str, day: str, *cures: tuple, engine: str = "llama-vulkan", memory: str = "vram") -> None:
        moment = day + "T10:00:00+01:00"
        made = [{"cure": words, "key": key, "change": None, "class": NO_CLASS, "findings": ["f"], "with": with_, "series": "improve-r1-best", "verdicts": verdicts, "change_pct": {workload: 6.0 if word == stats.FASTER else -4.0 for workload, word in verdicts.items()},
                 "outcome": cookbook_advice.cookbook.outcome_of(verdicts)} for key, words, verdicts, with_ in cures]
        cookbook_advice.cookbook.put({"arch": arch, "engine": engine, "memory": memory}, entry(campaign, day, measured=moment, cures=made, cures_measured=moment, base=None, base_gap_pct={}), self.repo)

    def worked(self) -> dict:
        return cookbook_advice.cures_that_worked(self.intake, "llama-vulkan", self.repo)

    def test_a_cure_that_was_faster_is_told_with_the_campaign_the_day_and_the_gain(self):
        self.recipe("qwen35", "c1", "2026-12-19", ("arm --elastic", "--elastic 1", {"u2": stats.FASTER, "u5": stats.NO_DIFFERENCE}, []), ("arm --lookup", "--lookup 3", {"u2": stats.NO_DIFFERENCE}, []),
                    ("arm --graph", "--graph 1", {"u2": stats.FASTER, "u5": stats.SLOWER}, []))
        self.assertEqual(self.worked(), {"arm --elastic": "`--elastic 1` was faster in c1 (2026-12-19, u2 +6.0 %)"})

    def test_a_cure_that_was_judged_with_others_says_so(self):
        self.recipe("qwen35", "c1", "2026-12-19", ("arm --elastic", "--elastic 1", {"u2": stats.FASTER}, ["make draft_vocab"]))
        self.assertIn("together with make draft_vocab", self.worked()["arm --elastic"])

    def test_another_architecture_counts_on_the_same_engine_and_memory_and_no_other_engine_does(self):
        self.recipe("gemma", "c1", "2026-12-19", ("arm --a", "--a 1", {"u2": stats.FASTER}, []))
        self.recipe("gemma", "c2", "2026-12-19", ("arm --b", "--b 1", {"u2": stats.FASTER}, []), engine="llama-hip")
        self.recipe("gemma", "c3", "2026-12-19", ("arm --c", "--c 1", {"u2": stats.FASTER}, []), memory="ram")
        self.assertEqual(list(self.worked()), ["arm --a"])

    def test_the_word_of_the_same_architecture_is_the_one_and_then_the_newest(self):
        self.recipe("qwen35", "c1", "2026-12-10", ("arm --a", "--a 1", {"u2": stats.SLOWER}, []), ("arm --b", "--b 1", {"u2": stats.FASTER}, []))
        self.recipe("gemma", "c2", "2026-12-19", ("arm --a", "--a 1", {"u2": stats.FASTER}, []))
        self.recipe("qwen35", "c3", "2026-12-12", ("arm --b", "--b 1", {"u2": stats.NO_DIFFERENCE}, []))
        self.assertEqual(self.worked(), {})

    def test_no_recipe_and_an_engine_that_the_intake_cannot_run_give_nothing(self):
        self.assertEqual(self.worked(), {})
        self.assertEqual(cookbook_advice.cures_that_worked(self.intake, "strata", self.repo), {})

    def test_a_recipe_that_cannot_be_read_is_an_error(self):
        os.makedirs(os.path.join(self.repo, "overgear", "recipes"))
        with open(os.path.join(self.repo, "overgear", "recipes", "qwen35--llama-vulkan--vram.json"), "w", encoding="utf-8") as stream:
            stream.write("not json")
        with self.assertRaises(cookbook_advice.cookbook.CookbookError):
            self.worked()


class CuresTriedTest(unittest.TestCase):
    """`cures_tried`: what the loop of `improve` tries later, because an exploration of it on this engine and memory placement gave nothing or was worse. It leaves nothing out."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = tmp.name
        self.intake = intake()
        self.intake["model"]["arch"] = "qwen35"
        self.intake["engines"] = {"llama-vulkan": {"usable": True, "config": {"max_context": 262144}}}

    def recipe(self, arch: str, campaign: str, day: str, cures: tuple = (), tried: tuple = (), engine: str = "llama-vulkan", memory: str = "vram") -> None:
        """`cures` are (key, words, verdicts); `tried` are (key, words, says, change_pct, day of the exploration)."""
        moment = day + "T10:00:00+01:00"
        made = [{"cure": words, "key": key, "change": None, "class": NO_CLASS, "findings": ["f"], "with": [], "series": "s", "verdicts": verdicts, "change_pct": {workload: 6.0 for workload in verdicts},
                 "outcome": cookbook_advice.cookbook.outcome_of(verdicts)} for key, words, verdicts in cures]
        seen = [{"cure": words, "key": key, "with": [], "says": says, "change_pct": figures, "source": "improve-r1-e1", "at": at + "T11:00:00+01:00"} for key, words, says, figures, at in tried]
        cookbook_advice.cookbook.put({"arch": arch, "engine": engine, "memory": memory}, entry(campaign, day, measured=moment, cures=made, cures_measured=moment if made else None, tried=seen, base=None,
                                                                                               base_gap_pct={}, values=[value("v1", "none")] if not made else None), self.repo)

    def tried(self) -> dict:
        return cookbook_advice.cures_tried(self.intake, "llama-vulkan", self.repo)

    def test_a_cure_that_was_worse_or_saw_nothing_is_told_with_the_campaign_the_day_and_the_figures(self):
        self.recipe("qwen35", "c1", "2026-12-19", tried=(("arm --heat", "--expert-heat 64", "worse", {"u2": -5.26, "u5": 0.0}, "2026-12-19"), ("arm --lookup", "--lookup 3", "unclear", {"u2": 0.4}, "2026-12-19")))
        self.assertEqual(self.tried(), {"arm --heat": "`--expert-heat 64` was worse in c1 (2026-12-19, u2 -5.3 %)", "arm --lookup": "`--lookup 3` gave nothing in c1 (2026-12-19, u2 +0.4 %)"})

    def test_a_later_word_about_the_cure_stands_over_an_earlier_one_whichever_it_is(self):
        self.recipe("qwen35", "c1", "2026-12-10", cures=(("arm --a", "--a 1", {"u2": stats.FASTER}),), tried=(("arm --b", "--b 1", "worse", {"u2": -3.0}, "2026-12-10"),))
        self.recipe("qwen35", "c2", "2026-12-12", tried=(("arm --a", "--a 1", "unclear", {"u2": 0.1}, "2026-12-12"),), cures=(("arm --b", "--b 1", {"u2": stats.FASTER}),))
        self.assertEqual(self.tried(), {"arm --a": "`--a 1` gave nothing in c2 (2026-12-12, u2 +0.1 %)"})  # --b was worse and then faster: the worked ones are not here
        self.assertEqual(cookbook_advice.cures_that_worked(self.intake, "llama-vulkan", self.repo), {"arm --b": "`--b 1` was faster in c2 (2026-12-12, u2 +6.0 %)"})

    def test_another_architecture_counts_on_the_same_engine_and_memory_and_the_same_architectures_word_stands(self):
        self.recipe("gemma", "g1", "2026-12-19", tried=(("arm --a", "--a 1", "worse", {"u2": -1.0}, "2026-12-19"),))
        self.recipe("gemma", "g2", "2026-12-19", tried=(("arm --b", "--b 1", "worse", {"u2": -1.0}, "2026-12-19"),), engine="llama-hip")
        self.recipe("gemma", "g3", "2026-12-19", tried=(("arm --c", "--c 1", "worse", {"u2": -1.0}, "2026-12-19"),), memory="ram")
        self.assertEqual(list(self.tried()), ["arm --a"])
        self.recipe("qwen35", "q1", "2026-12-10", cures=(("arm --a", "--a 1", {"u2": stats.FASTER}),))
        self.assertEqual(self.tried(), {})  # the same architecture's word, older, stands over the other's

    def test_no_recipe_and_an_engine_that_the_intake_cannot_run_give_nothing(self):
        self.assertEqual(self.tried(), {})
        self.assertEqual(cookbook_advice.cures_tried(self.intake, "strata", self.repo), {})


class SameTraitsTest(unittest.TestCase):
    """What the recipes say to a campaign whose model has the traits of another architecture's: the order of the words about a cure (`cures_that_worked`, `cures_tried`), the winners to try first
    (`seeds`), what lost (`lost`) and the families that won (`families_that_won`)."""

    TRAITS = {"moe": False, "drafter": "dflash2", "swa": True}
    OTHER_TRAITS = {"moe": True, "drafter": "mtp", "swa": False}
    SPEC_5, SPEC_3 = {"options": {"spec": 5}}, {"options": {"spec": 3}}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = tmp.name
        self.intake = intake("mine")
        self.intake["model"]["arch"] = "qwen35"
        self.intake["engines"] = {"llama-vulkan": {"usable": True, "config": {"max_context": 262144}}}

    def recipe(self, campaign: str, *cures: dict, arch: str = "gemma", day: str = "2026-12-19", traits: dict | None = TRAITS, tried: tuple = (), patches: tuple = (), **facts) -> None:
        """An entry of `campaign`, fresh for the campaign that asks but for `facts`, with the `cures` that series judged on that `day`, what was `tried` ((key, words, says) of explorations) and `patches`
        ((name, outcome)); a `mixed` one was faster on u2 and slower on u5."""
        moment = day + "T10:00:00+01:00"
        seen = [{"cure": words, "key": key, "with": [], "says": says, "change_pct": {"u2": -5.0 if says == "worse" else 0.1}, "source": "improve-r1-e1", "at": moment} for key, words, says in tried]
        made = [{**patch(name, outcome), "verdicts": {"none": {"u2": stats.NO_DIFFERENCE}, "mixed": {"u2": stats.FASTER, "u5": stats.SLOWER}}.get(outcome, {"u2": outcome})} for name, outcome in patches]
        found = entry(campaign, day, patches=made, cures=list(cures), cures_measured=moment if cures else None, tried=seen, base=None, base_gap_pct={}, traits=traits,
                      values=None if cures or made else [value("v1", "none")], **facts)
        cookbook_advice.cookbook.put({"arch": arch, "engine": "llama-vulkan", "memory": "vram"}, found, self.repo)

    @staticmethod
    def cure(change: dict | None, figures: dict, key: str | None = None, **more) -> dict:
        """A cure as a series judged it: `figures` are its changes in percent, and 3 percent decides."""
        verdicts = {workload: stats.FASTER if pct > 3 else stats.SLOWER if pct < -3 else stats.NO_DIFFERENCE for workload, pct in figures.items()}
        return {"cure": " ".join(changes.words(change)) if change else "a patch", "key": key or cookbook_advice.cookbook.cure_key({"kind": "arm", **change}), "change": change,
                "class": {"exact": "rounding", "numerics": None}, "findings": ["f"], "with": [], "series": "improve-r1-best", "verdicts": verdicts, "change_pct": figures,
                "outcome": cookbook_advice.cookbook.outcome_of(verdicts), **more}

    def test_what_was_closed_under_other_conditions_leaves_nothing_out(self):
        slow = [{"levers": ["arm NAME"], "copy_queue": "compute"}]
        self.recipe("c1", self.cure({"env": {"NAME": "1"}}, {"u2": -9.0}), closed_under=slow)
        ask = lambda now: cookbook_advice.lost(self.intake, "llama-vulkan", self.repo, self.TRAITS, BUILD, ["u2"], now)
        self.assertEqual([len(ask(now)) for now in (None, {}, {"copy_queue": "compute"}, {"copy_queue": "universal"})], [1, 1, 1, 0])

    def reopened(self, now: dict) -> list:
        return cookbook_advice.reopened(self.intake, "llama-vulkan", self.repo, now)

    def test_the_campaign_tries_again_what_it_closed_under_other_conditions_and_did_not_judge_since(self):
        """A value of the screen and a cure that an exploration tried come back; the K/V type is no loop's to change, a value that the loop judged later under the conditions of now is known, and a patch is a research night's."""
        found = [value("threads16", "none", change={"options": {"cpu_threads": 16}}), value("kvf16", "slower", change={"config_patch": {"llama": {"<engine>": {"kv_type": "f16"}}}}),
                 value("depth5", "slower", change={"options": {"spec": 5}}), value("bigger", "none", change={"options": {"ubatch": {"row": "ubatch"}}}), value("good", "faster", {"u2": 9.0})]
        then = {"ram_free_gib": 40, "copy_queue": "universal"}
        moment = "2026-12-19T10:00:00+01:00"
        made = entry("mine", "2026-12-19", values=found, patches=[{**patch("family-x-c1", "slower"), "verdicts": {"u2": "slower"}}], cures=[self.cure(self.SPEC_5, {"u2": 0.1})], cures_measured=moment,
                     tried=[{"cure": "--lookup 3", "key": "arm --lookup", "with": [], "says": "worse", "change_pct": {"u2": -5.0}, "source": "improve-r1-e1", "at": moment}],
                     closed_under=[{"levers": ["threads16", "kvf16", "depth5", "bigger", "patch family-x-c1", "arm --lookup"], **then}, {"levers": ["arm spec"], "ram_free_gib": 55}])
        cookbook_advice.cookbook.put({"arch": "qwen35", "engine": "llama-vulkan", "memory": "vram"}, made, self.repo)
        self.assertEqual(self.reopened({"ram_free_gib": 44}), [])
        again = self.reopened({"ram_free_gib": 54, "copy_queue": "universal"})
        self.assertEqual([(item["lever"], item["key"], item["change"]) for item in again],
                         [("threads16", "arm cpu_threads", {"options": {"cpu_threads": 16}}), ("bigger", "arm ubatch", None), ("arm --lookup", "arm --lookup", None)])
        self.assertEqual([item["why"] for item in again][::2], ["threads16 made no difference in mine (2026-12-19), but under other conditions: 40 GiB of RAM free then, 54 GiB of RAM free now",
                                                               "arm --lookup was worse in mine (2026-12-19), but under other conditions: 40 GiB of RAM free then, 54 GiB of RAM free now"])
        self.assertEqual(again[0]["changed"], {"ram_free_gib": (40, 54)})
        self.intake["slug"] = "another"
        self.assertEqual(self.reopened({"ram_free_gib": 54}), [])

    def test_single_runs_of_other_conditions_ask_for_a_measurement_until_there_is_a_word(self):
        single = {"what": "a cache of the experts", "key": "arm --cache", "figures": {"without": 113.3, "with": 94.1}, "unit": "ms a token", "source": "a", "at": "2026-12-28T20:00:00+01:00", "under": {"copy_queue": "compute"}}
        self.recipe("mine", self.cure(self.SPEC_5, {"u2": 9.0}), arch="qwen35", singles=[single, {**single, "source": "b"}])
        self.assertEqual(self.reopened({"copy_queue": "compute"}), [])
        (found,) = self.reopened({"copy_queue": "universal"})
        self.assertEqual((found["lever"], found["change"], found["why"]), ("arm --cache", None, "a cache of the experts has single runs alone (2026-12-28), under other conditions: compute queue then, universal queue now"))
        self.recipe("mine", self.cure(self.SPEC_5, {"u2": 9.0}), arch="qwen35", singles=[single], tried=(("arm --cache", "--cache 3", "unclear"),))
        self.assertEqual(self.reopened({"copy_queue": "universal"}), [])

    def worked(self, traits: dict | None = TRAITS) -> dict:
        return cookbook_advice.cures_that_worked(self.intake, "llama-vulkan", self.repo, traits)

    def tried(self, traits: dict | None = TRAITS) -> dict:
        return cookbook_advice.cures_tried(self.intake, "llama-vulkan", self.repo, traits)

    def seeds(self, traits: dict | None = TRAITS) -> list:
        return cookbook_advice.seeds(self.intake, "llama-vulkan", self.repo, traits)

    def lost(self, traits: dict | None = TRAITS, build: dict | None = BUILD, workloads: tuple = ("u2", "u5", "cc")) -> list:
        return cookbook_advice.lost(self.intake, "llama-vulkan", self.repo, traits, build, list(workloads))

    def won(self, traits: dict | None = TRAITS) -> dict:
        return cookbook_advice.families_that_won(self.intake, "llama-vulkan", self.repo, traits)

    # -------------------------------------------------------------- whose word stands

    def test_the_same_traits_stand_between_the_own_architecture_and_the_others(self):
        self.recipe("stranger", self.cure(self.SPEC_5, {"u2": 9.0}), arch="phi", day="2026-12-21", traits=self.OTHER_TRAITS)  # the newest of the three
        self.assertEqual(self.worked(), {"arm spec": "`spec=5` was faster in stranger (2026-12-21, u2 +9.0 %)"})  # nothing nearer says anything
        self.recipe("cousin", tried=(("arm spec", "spec=5", "worse"),), day="2026-12-20")
        self.assertEqual((self.worked(), self.tried()), ({}, {"arm spec": "`spec=5` was worse in cousin (2026-12-20, u2 -5.0 %)"}))
        self.assertEqual((self.worked(None), self.tried(None)), ({"arm spec": "`spec=5` was faster in stranger (2026-12-21, u2 +9.0 %)"}, {}))  # with no traits of its own the newest of the others stands
        self.assertEqual(self.tried(self.OTHER_TRAITS), {})
        self.recipe("brother", self.cure({"options": {"spec": 4}}, {"u2": 6.0}), arch="qwen35", day="2026-12-10", traits=self.OTHER_TRAITS)  # the oldest, whatever its traits
        self.assertEqual((self.worked(), self.tried()), ({"arm spec": "`spec=4` was faster in brother (2026-12-10, u2 +6.0 %)"}, {}))

    def test_entries_whose_traits_are_not_known_are_of_no_kind(self):
        self.recipe("unknown", self.cure(self.SPEC_5, {"u2": 9.0}), traits=None)  # its model was deleted, or nobody looked for its drafter
        self.recipe("stranger", tried=(("arm spec", "spec=5", "worse"),), arch="phi", day="2026-12-20", traits=self.OTHER_TRAITS)
        for traits in (None, self.TRAITS):
            with self.subTest(traits=traits):  # two models that nothing is known of are not alike: the newest of the two others stands
                self.assertEqual((self.worked(traits), list(self.tried(traits)), self.seeds(traits)), ({}, ["arm spec"], []))

    def test_a_word_about_one_value_does_not_hide_what_another_value_won(self):
        """Recorded: spec=3 was mixed in qwen3-5-4b-mtp (2026-12-08) and spec=5 faster by 15.8 % on cc in the Muse campaign. For every campaign of the first one's architecture the cure was no longer one that had worked."""
        won = {"arm spec": "`spec=5` was faster in stranger (2026-12-19, cc +15.8 %)"}
        self.recipe("stranger", self.cure(self.SPEC_5, {"u2": 0.9, "cc": 15.8}), arch="phi", traits=self.OTHER_TRAITS)
        self.recipe("brother", self.cure(self.SPEC_3, {"u2": 9.0, "u5": -4.2}), arch="qwen35", day="2026-12-08", traits=None)
        self.assertEqual((self.worked(), self.tried(), self.seeds()), (won, {}, []))  # the winner is of a model that is not like this one: an order, and no seed
        self.recipe("brother", tried=(("arm spec", "spec=3/7 (one of 2 parts that changed together in the exploration x: nothing tells the parts apart)", "worse"),), arch="qwen35", day="2026-12-20")
        self.assertEqual((self.worked(), self.tried()), (won, {}))
        for words in ("spec=5", "spec=3/5"):  # the value that won was judged again by a nearer one: its word stands
            with self.subTest(words=words):
                self.recipe("brother", tried=(("arm spec", words, "unclear"),), arch="qwen35", day="2026-12-20")
                self.assertEqual((self.worked(), list(self.tried())), ({}, ["arm spec"]))
        self.recipe("brother", self.cure(self.SPEC_3, {"u2": -4.2}), arch="qwen35")  # a loss of its own value is one all the same
        self.assertEqual((self.worked(), [loss["settings"] for loss in self.lost()]), (won, [{"spec": 3}]))

    def test_a_patch_has_no_value_and_the_newest_word_about_it_stands_whatever_its_words(self):
        key = "port 0044-norm.patch"
        self.recipe("cousin", self.cure(None, {"u2": 9.0}, key=key, cure="patch 0044-norm.patch added (one of 3 parts that changed together in series a: nothing tells the parts apart)"), day="2026-12-18")
        self.assertEqual(list(self.worked()), [key])
        self.recipe("friend", self.cure(None, {"u2": 0.1}, key=key, cure="patch 0044-norm.patch changed"), arch="llama4", day="2026-12-20")
        self.assertEqual(self.worked(), {})

    # -------------------------------------------------------------- the winners

    def test_seeds_are_the_winners_of_the_same_traits_the_largest_gain_first(self):
        self.recipe("cousin", self.cure({"options": {"ubatch": 2048}}, {"u2": 0.4, "cc": 5.6}), self.cure({"env": {"NAME": "1"}}, {"u2": 9.0, "cc": -4.0}),
                    self.cure(None, {"u2": 30.0}, key="port 0001-fuse.patch"), self.cure({"extra_args": ["--threads", "8"]}, {"u2": 1.0}), tried=(("arm --x", "--x 1", "worse"),))
        self.recipe("friend", self.cure(self.SPEC_5, {"u2": 0.9, "cc": 14.5, "w4": 2.1}, **{"class": {"exact": None, "numerics": None}, "with": ["arm --y"]}), arch="llama4", day="2026-12-20")
        self.recipe("stranger", self.cure({"options": {"stranger": 1}}, {"u2": 40.0}), arch="phi", traits=self.OTHER_TRAITS)
        self.recipe("unknown", self.cure({"options": {"unknown": 1}}, {"u2": 40.0}), arch="glm", traits=None)
        self.recipe("mine", self.cure({"options": {"mine": 1}}, {"u2": 40.0}), arch="qwen35")  # its own loop measured it
        self.recipe("brother", self.cure({"options": {"brother": 1}}, {"u2": 7.0}), arch="qwen35", traits=None)  # its own architecture, whatever the traits
        self.assertEqual(self.seeds(), [
            {"key": "arm spec", "change": self.SPEC_5, "class": {"exact": None, "numerics": None}, "what": "what a series called faster in friend",
             "why": "`spec=5` was faster in friend (2026-12-20, cc +14.5 %), together with arm --y"},
            {"key": "arm brother", "change": {"options": {"brother": 1}}, "class": {"exact": "rounding", "numerics": None}, "what": "what a series called faster in brother",
             "why": "`brother=1` was faster in brother (2026-12-19, u2 +7.0 %)"},
            {"key": "arm ubatch", "change": {"options": {"ubatch": 2048}}, "class": {"exact": "rounding", "numerics": None}, "what": "what a series called faster in cousin",
             "why": "`ubatch=2048` was faster in cousin (2026-12-19, cc +5.6 %)"}])
        self.assertEqual([seed["key"] for seed in self.seeds(None)], ["arm brother"])  # with no traits of its own: its architecture's
        self.assertEqual(cookbook_advice.seeds(self.intake, "strata", self.repo, self.TRAITS), [])  # an engine that the intake has no row for

    def test_a_cure_that_a_nearer_or_a_newer_word_calls_otherwise_is_no_seed(self):
        self.recipe("cousin", self.cure(self.SPEC_5, {"u2": 9.0}), self.cure({"options": {"ubatch": 2048}}, {"u2": 8.0}), day="2026-12-18")
        self.recipe("friend", self.cure({"options": {"ubatch": 2048}}, {"u2": 0.2}), arch="llama4", day="2026-12-20")  # newer: it gave nothing
        self.recipe("mine", tried=(("arm spec", "spec=5", "unclear"),), arch="qwen35", day="2026-12-10")  # nearer: the campaign's own
        self.assertEqual(self.seeds(), [])

    def test_a_winner_with_no_figure_is_the_last_seed(self):
        self.recipe("cousin", self.cure({"options": {"a": 1}}, {"u2": 4.0}, change_pct={"u2": None}), self.cure({"options": {"b": 1}}, {"u2": 4.0}))
        self.assertEqual([seed["why"] for seed in self.seeds()], ["`b=1` was faster in cousin (2026-12-19, u2 +4.0 %)", "`a=1` was faster in cousin (2026-12-19)"])

    # -------------------------------------------------------------- the losers

    def test_a_loss_is_a_series_of_the_cure_alone_in_a_fresh_entry(self):
        slower = self.cure(self.SPEC_3, {"u2": 0.5, "u5": -4.2, "cc": -3.1})
        found = [{"settings": {"spec": 3}, "why": "`spec=3` was slower in cousin (2026-12-19, u5 -4.2 %)", "skips": True}]
        self.recipe("cousin", slower)
        self.assertEqual(self.lost(), found)
        self.recipe("cousin", self.cure({"extra_args": ["--depth", "5"], "env": {"NAME": "1"}}, {"u2": -9.0}))
        self.assertEqual([loss["settings"] for loss in self.lost()], [{"--depth": ("5",), "NAME": "1"}])  # as `changes.settings` has them
        for name, cures, tried in (("with another cure", [{**slower, "with": ["arm --y"]}], ()), ("mixed", [self.cure(self.SPEC_3, {"u2": 9.0, "u5": -4.2})], ()), ("none", [self.cure(self.SPEC_3, {"u2": -1.0})], ()),
                                   ("an exploration", [], (("arm spec", "spec=3", "worse"),)), ("no change that another model can be given", [{**slower, "change": None}], ())):
            with self.subTest(name):
                self.recipe("cousin", *cures, tried=tried)
                self.assertEqual(self.lost(), [])
        self.recipe("cousin", slower)
        self.assertEqual(self.lost(build=OTHER_BUILD), [])
        self.assertEqual(self.lost(build=None), [])  # the build of this campaign is not known
        for name, facts in (("another build", {"build": OTHER_BUILD}), ("a null build", {"build": None}), ("another card", {"card": OTHER_CARD})):
            with self.subTest(name):
                self.recipe("cousin", slower, **facts)
                self.assertEqual((self.lost(), self.lost(build=None)), ([], []))  # two builds that are not known are not the same one
        for name, facts, why in (("another context", {"context": 131072}, "the context differs (131072 there, 262144 here)"), ("another format", {"format": "Q4_K"}, "the format differs (Q4_K there, Q8_0 here)"),
                                 ("other traits", {"traits": self.OTHER_TRAITS}, "the model is of another kind (moe, mtp, no window there, dense, dflash2, window here)")):
            with self.subTest(name):  # it shares the build and the card: the cure is not left out, it goes to the end
                self.recipe("cousin", slower, **facts)
                self.assertEqual(self.lost(), [{**found[0], "skips": False, "why": found[0]["why"] + ", but " + why}])

    def test_a_loss_is_heard_by_a_loop_that_judges_on_a_workload_that_was_slower(self):
        """A loop keeps nothing that is slower anywhere, so one of its workloads is enough; to a loop that judges on none of those that were slower the series says nothing. The reading of a prompt is of its workload."""
        slower = self.cure(self.SPEC_3, {"u2": 0.5, "u5": -4.2, "cc": 1.0, "cc.read": -6.0})
        for facts, skips in (({}, True), ({"context": 131072}, False)):
            self.recipe("cousin", slower, **facts)
            for workloads, change in ((("u2",), None), (("w4", "ccn"), None), ((), None), (("u5",), "u5 -4.2 %"), (("u2", "w4", "u5"), "u5 -4.2 %"), (("cc",), "cc.read -6.0 %"), (("u2", "u5", "cc"), "cc.read -6.0 %")):
                with self.subTest(facts=facts, workloads=workloads):
                    found = self.lost(workloads=workloads)
                    self.assertEqual([loss["skips"] for loss in found], [] if change is None else [skips])
                    self.assertTrue(all(loss["why"].startswith("`spec=3` was slower in cousin (2026-12-19, %s)" % change) for loss in found), found)  # the figure is one that this loop judges

    def test_the_campaigns_own_entry_loses_too_and_a_faster_word_stands_over_a_loss(self):
        self.recipe("mine", self.cure(self.SPEC_3, {"u2": -4.2}), arch="qwen35", traits=None, day="2026-12-10")
        self.assertEqual([(loss["settings"], loss["skips"]) for loss in self.lost()], [({"spec": 3}, True)])
        self.recipe("brother", self.cure({"options": {"spec": 4}}, {"u2": 9.0}), arch="qwen35")  # newer, of the same architecture: the cure is faster now
        self.assertEqual(self.lost(), [])

    def test_a_loss_far_from_the_campaign_says_every_difference_and_the_weights_count_like_a_values(self):
        slower = self.cure(self.SPEC_3, {"u2": -4.2})
        for weights, skips in ((WEIGHTS * 3 // 2, True), (WEIGHTS * 2, False)):
            with self.subTest(weights=weights):
                self.recipe("cousin", slower, weights_bytes=weights)
                self.assertEqual([loss["skips"] for loss in self.lost()], [skips])
        self.recipe("uncle", slower, context=131072, traits=None, arch="qwen35")
        self.assertEqual(self.lost()[0]["why"], "`spec=3` was slower in uncle (2026-12-19, u2 -4.2 %), but the context differs (131072 there, 262144 here) and the traits of its model are not known")

    def test_a_loss_on_the_same_architecture_leaves_nothing_out_for_a_model_of_another_kind(self):
        """Two Qwen3.5 of 2B and 4B are one architecture, and one of them had its MTP head cut off: what a deeper draft lost on one says nothing of the other."""
        self.recipe("brother", self.cure(self.SPEC_3, {"u2": -4.2}), arch="qwen35", traits={**self.TRAITS, "drafter": "none"})
        self.assertEqual([(loss["skips"], loss["why"].partition(", but ")[2]) for loss in self.lost()], [(False, "the model is of another kind (dense, no drafter, window there, dense, dflash2, window here)")])

    def test_an_intake_that_cannot_be_compared_is_an_error_only_when_something_lost(self):
        del self.intake["hardware_key"]
        self.assertEqual(self.lost(), [])
        self.recipe("cousin", self.cure(self.SPEC_3, {"u2": -4.2}))
        with self.assertRaisesRegex(cookbook_advice.cookbook.CookbookError, "'mine' lacks 'hardware_key'"):
            self.lost()

    # -------------------------------------------------------------- the families

    def test_the_families_that_won_are_those_that_a_series_called_faster_on_the_same_traits(self):
        self.recipe("cousin", patches=(("family-vk-moe-matmul-c4", "faster"), ("family-vk-moe-matmul-c5", "slower"), ("family-vk-matvec-c6", "none"), ("family-ssd-read-c3", "mixed"), ("c7", "faster")))
        self.recipe("stranger", patches=(("family-vk-matvec-c8", "faster"),), arch="phi", traits=self.OTHER_TRAITS)
        self.assertEqual(self.won(), {"vk-moe-matmul": "family-vk-moe-matmul-c4 was faster in cousin (2026-12-19)"})
        self.assertEqual(self.won(None), {})
        self.recipe("friend", patches=(("family-vk-moe-matmul-c9", "none"),), arch="llama4", day="2026-12-20")  # newer: it made no difference
        self.assertEqual(self.won(), {})
        self.recipe("brother", patches=(("family-vk-moe-matmul-c2", "faster"), ("family-vk-moe-matmul-c3", "faster")), arch="qwen35", day="2026-12-10", traits=None)  # its own architecture's word stands
        self.assertEqual(self.won(), {"vk-moe-matmul": "family-vk-moe-matmul-c2 and family-vk-moe-matmul-c3 were faster in brother (2026-12-10)"})
        self.assertEqual(cookbook_advice.families_that_won(self.intake, "strata", self.repo, self.TRAITS), {})


if __name__ == "__main__":
    unittest.main()
