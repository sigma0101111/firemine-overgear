"""Tests of phase 7, screen: the plan that makes the series `screen` from the knob catalog and the report that reads its result and probes.

The plan runs on the fake machine of test_phases.py: no GPU, no engine, no job (the submit is patched). The catalog is patched in
(`knobs.load`), a small one of valid llama.cpp knobs, except where a test is about the shipped one. The report runs on a result written by hand
where the fake engine cannot make the words it needs ("faster" needs speeds that differ), and, in `RunTest`, on a series that really ran on the
timing engine of test_arms.py, whose probe a flag makes differ at a chosen token.

The cookbook (`overgear.cookbook`, `overgear.cookbook_advice`) is mocked in every test: its own tests prove what a recipe says, and these prove what the
screen does with the advice. By default the recipe of the fake engine has no entry, so nothing is left out by it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import re
import shutil
import types
import unittest
from unittest import mock

from firemine import matrix
from firemine.registry import Registry
from overgear import arms, campaign, cli, conditions, cookbook, cookbook_advice, flags, fsio, handoff, hours, jobs, knobs, logs, phases, quantword, screen, series, stats, trees
from overgear.campaign import Campaign

from tests.launcher import helpers

from .test_arms import CONTEXT, stat_record
from .test_exact import probe
from .test_knobs import PROMOTE, knob
from .test_phases import PhasesBase
from .test_series import read_json, unused_port

LABELS = ["quick-cold", "quick-cached", "code-cold", "code-cached", "italiano-cold", "italiano-cached"]
UB = knob(id="ub", exact="rounding", numerics="kl", values=[{"name": "ub256", "change": {"options": {"ubatch": 256}}}])
THREADS = knob(id="threads", exact="bitwise", numerics="a bitwise knob has no KL numerics", depends_on_ram=True,
               values=[{"name": "t8", "change": {"options": {"threads": 8}}}])
KV = knob(id="kv", exact="changes", numerics="kl", acts_at_fill=True,
          values=[{"name": "kvq8", "change": {"config_patch": {"llama": {"<engine>": {"kv_type": "q8_0"}}}}}])
CHUNK = knob(id="chunk", exact="rounding", numerics="kl", acts_at_fill=True, values=[{"name": "chunk1024", "change": {"options": {"ubatch": 1024}}}])  # the prefill chunk acts on the wait for the first token
NEEDS_MTP = knob(id="mtp_only", requires=["mtp"], values=[{"name": "mt1", "change": {"options": {"ubatch": 64}}}])
DRAFT_KV = knob(id="kvd", values=[{"name": "kvd_q8", "change": {"extra_argv": ["-ctkd", "q8_0", "-ctvd", "q8_0"]}}])
BAD_OPTION = knob(id="bad", values=[{"name": "bad1", "change": {"options": {"nope": 1}}}])
CATALOG = [UB, THREADS, KV]
KEY = {"arch": "fakearch", "engine": "llama-vulkan", "memory": "vram"}
BUILD = {"family": "llama", "pin": "a" * 40, "patches": "b" * 64}
SUBJECT = cookbook_advice.Subject(build=BUILD, card="the card", format="Q8_0", context=CONTEXT, weights_bytes=1)
CHANGES = {"ub256": {"options": {"ubatch": 256}}, "t8": {"options": {"threads": 8}}, "kvq8": {"config_patch": {"llama": {"<engine>": {"kv_type": "q8_0"}}}}}
ENTRY = {"campaign": "earlier"}  # the screen reads nothing of an entry: the advice does


def advice(skip: dict | None = None, hints: list | None = None) -> cookbook_advice.Advice:
    return cookbook_advice.Advice(skip_values=skip or {}, skip_families={}, known_values={}, hints=hints or [])


def kv_patch(kv_type: str) -> dict:
    return {"llama": {"llama-vulkan": {"kv_type": kv_type}}}


def no_plan(config, spec, reading) -> tuple:
    """`screen._planned` where the fake machine has no row of the engine (a Strata arm on the llama.cpp model of the fake machine): nothing is chosen and nothing is planned."""
    return {}, {}, {"gates": [], "warnings": []}


def own_launch(config, spec, campaign, root) -> str:
    """`screen._launch_key` where the launch is not the point of the test: every arm has a launch of its own."""
    return spec.name


class ScreenBase(PhasesBase):
    """A campaign whose phases before `screen` are closed (the intake ran: `intake.json` is there), a catalog of three knobs and a job that is
    not started."""

    CATALOG: list | None = CATALOG

    def setUp(self):
        super().setUp()
        self.submitted: list = []

        def fake_submit(campaign_, argv):
            self.submitted.append(list(argv))
            campaign_.add_job("j%d" % len(self.submitted))
            return "j%d" % len(self.submitted)

        self.recipe = types.SimpleNamespace(
            entries=[], advice=advice(), key_of=mock.Mock(return_value=KEY), build_of=mock.Mock(return_value=BUILD),
            subject_of=mock.Mock(return_value=SUBJECT))
        self.recipe.read = mock.Mock(side_effect=lambda key, repo: list(self.recipe.entries))
        self.recipe.advise = mock.Mock(side_effect=lambda entries, subject, workloads=None, changes=None, at_fill=None, by_ram=None: self.recipe.advice)
        patches = [mock.patch.object(jobs, "submit", fake_submit),
                   mock.patch.object(jobs, "announce", lambda campaign_, job_id: print("announced %s" % job_id)),
                   mock.patch.object(cookbook, "key_of", self.recipe.key_of), mock.patch.object(cookbook, "read", self.recipe.read),
                   mock.patch.object(cookbook, "build_of", self.recipe.build_of),
                   mock.patch.object(cookbook_advice, "subject_of", self.recipe.subject_of),
                   mock.patch.object(cookbook_advice, "advise", self.recipe.advise)]
        if self.CATALOG is not None:
            self.catalog = list(self.CATALOG)
            patches.append(mock.patch.object(knobs, "load", lambda engine=None: list(self.catalog)))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.open_phase("screen")

    def planned_with(self, **by_arm):
        """`screen._planned` of the fake machine with what the matrix plans and what the arm would start with changed for the arms named in `by_arm`:
        `{arm: {"planned": {key: value}, "chosen": {key: value}, "warnings": [...], "gates": [...]}}`, each part as the real one without it."""
        real = screen._planned

        def planned(config, spec, reading):
            chosen, plan, row = real(config, spec, reading)
            over = by_arm.get(spec.name, {})
            return ({**chosen, **over.get("chosen", {})}, {**plan, **over.get("planned", {})},
                    {**row, "warnings": over.get("warnings", row["warnings"]), "gates": row["gates"] + over.get("gates", [])})

        patch = mock.patch.object(screen, "_planned", planned)
        patch.start()
        self.addCleanup(patch.stop)

    def write_intake(self, **model) -> None:
        path = os.path.join(self.c.dir, "intake.json")
        doc = read_json(path)
        doc["model"].update(model)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(doc, stream)

    def plan(self, ids=None, names=None, base: str | None = None, config=None, **kwargs) -> dict:
        return screen.plan(self.c, config or self.cfg, base or self.spec_file("base"), ids, names, root=self.root, **kwargs)

    def made(self) -> dict:
        return read_json(self.series_file("screen"))

    def candidates(self) -> dict:
        return read_json(os.path.join(self.c.dir, screen.CANDIDATES_FILE))

    def spared(self) -> dict:
        """What the hours of the campaign say that the rules spared of its screen."""
        return dict(hours.by_arm(self.c, []).get(("screen", "-"), {"spared": {}})["spared"])

    def refused(self, pattern: str, exception=phases.ERRORS, kept: bool = False, **kwargs) -> None:
        """The plan is refused and makes nothing; `kept`: but the file that says what it left out."""
        with self.assertRaisesRegex(exception, pattern):
            self.plan(**kwargs)
        self.assertFalse(os.path.exists(self.series_dir("screen")))
        self.assertEqual(os.path.exists(os.path.join(self.c.dir, screen.CANDIDATES_FILE)), kept)
        self.assertEqual((self.submitted, self.stato()["jobs"], self.stato()["phases"]["screen"]["status"]), ([], [], "pending"))


class PlanTest(ScreenBase):
    """What `screen` makes of a base arm and the catalog."""

    def test_screen_runs_base_knobs_base_with_the_probe_first(self):
        result = self.plan(["ub", "threads"])
        self.assertEqual((result["sid"], result["job"], result["arms"]), ("screen", "j1", ["base1", "ub256", "t8", "base2"]))
        data = self.made()
        self.assertEqual((data["sid"], data["kind"], data["order"]), ("screen", "sweep", ["base1", "ub256", "t8", "base2"]))
        self.assertEqual([arm["workloads"][0] for arm in data["arms"]], ["x3"] * 4)
        self.assertEqual([arm["workloads"] for arm in data["arms"]], [["x3", "u2", "u5"]] * 4)
        self.assertEqual(self.submitted, [["series", "run", "t1", "screen"]])
        self.assertEqual(self.stato()["jobs"], ["j1"])
        self.assertEqual(self.stato()["phases"]["screen"]["status"], "running")

    def test_every_arm_is_the_base_with_the_change_of_its_value_and_the_bases_are_copies(self):
        self.plan(["ub", "threads"], base=self.spec_file("any-name", "-b", "512", env={"KEEP": "1"}, config_patch=kv_patch("f16")))
        by_name = {arm["name"]: arm for arm in self.made()["arms"]}
        for name in ("base1", "base2"):
            self.assertEqual((by_name[name]["extra_argv"], by_name[name]["env"], by_name[name]["options"]),
                             (["-b", "512"], {"KEEP": "1"}, {"max_context": CONTEXT}))
        self.assertEqual({key: value for key, value in by_name["base1"].items() if key != "name"},
                         {key: value for key, value in by_name["base2"].items() if key != "name"})
        self.assertEqual(by_name["ub256"]["options"], {"max_context": CONTEXT, "ubatch": 256})
        self.assertEqual(by_name["ub256"]["extra_argv"], ["-b", "512"])
        self.assertEqual((by_name["t8"]["extra_argv"], by_name["t8"]["options"]), (["-b", "512"], {"max_context": CONTEXT, "threads": 8}))
        self.assertEqual(by_name["t8"]["env"], {"KEEP": "1"})
        self.assertEqual(by_name["t8"]["config_patch"], kv_patch("f16"))

    def test_one_compare_entry_for_each_knob_arm_against_both_bases_on_the_judged_workloads_without_the_probe(self):
        self.plan()
        compare = self.made()["compare"]
        self.assertEqual([(entry["old"], entry["new"]) for entry in compare],
                         [(["base1", "base2"], ["ub256"]), (["base1", "base2"], ["t8"]), (["base1", "base2"], ["kvq8"])])
        self.assertEqual([entry["workloads"] for entry in compare], [["u2", "u5"]] * 3)
        self.assertEqual([entry["targets"] for entry in compare], [{}] * 3)

    def test_the_workloads_default_to_the_unseen_judges(self):
        result = self.plan(["ub"])
        self.assertEqual(result["workloads"], ["u2", "u5"])
        self.assertEqual(self.made()["compare"][0]["workloads"], ["u2", "u5"])

    def test_workloads_asked_for_are_judged_and_the_probe_still_goes_first(self):
        result = self.plan(["ub"], ["w2", "u2"], base=self.spec_file("base", workloads=["w5"]))  # the file's own workloads are replaced
        self.assertEqual(result["workloads"], ["w2", "u2"])
        self.assertEqual([arm["workloads"] for arm in self.made()["arms"]], [["x3", "w2", "u2"]] * 3)
        self.assertEqual(self.made()["compare"][0]["workloads"], ["w2", "u2"])

    def test_the_workloads_are_checked_and_the_probe_is_not_one_to_judge(self):
        self.refused("unknown workload 'w9'", names=["w9"])
        self.refused("no workload", names=[])
        self.refused("workload x3 is the exactness probe: the screen runs it first", names=["u2", "x3"])

    def test_the_rules_are_the_defaults_with_the_overrides_and_a_bad_one_leaves_the_phase_pending(self):
        self.plan(["ub"], rule_overrides={"runs": 3})
        written = read_json(os.path.join(self.series_dir("screen"), "RULES.json"))
        self.assertEqual((written["runs"], written["warmup"]), (3, 1))

    def test_a_rule_that_is_refused_leaves_the_phase_pending(self):
        self.refused("runs", rule_overrides={"runs": 0})

    def test_candidates_json_holds_what_the_series_cannot(self):
        self.plan()  # the whole catalog
        found = self.candidates()
        self.assertEqual(found["arms"], [{"name": "ub256", "knob": "ub", "moved": {}}, {"name": "t8", "knob": "threads", "moved": {}}, {"name": "kvq8", "knob": "kv", "moved": {}}])
        self.assertEqual(found["workloads"], ["u2", "u5"])
        self.assertEqual(found["left_out"], [])
        self.assertEqual(found["not_applicable"], [])
        self.assertEqual((found["by_recipe"], found["hints"]), ([], []))
        self.assertEqual(list(found), ["base", "row", "workloads", "arms", "left_out", "not_applicable", "by_recipe", "hints", "without"])
        self.assertEqual(found["base"]["engine"], "llama-vulkan")
        self.assertNotIn("name", found["base"])
        self.assertNotIn("workloads", found["base"])
        self.assertEqual(found["row"]["max_context"], CONTEXT)
        self.assertEqual(found["row"]["kv_type"], "f16")


class FillPlanTest(ScreenBase):
    """A knob that acts at a filled context is judged on the long prompt `w4` too, whatever `--workloads` says: its verdict on prompts of 75 to 100 tokens says nothing of the context it acts at
    (15 of 15 `ub` arms on five screens read `no difference measured` there), and `w4`'s cold read of 89,516 tokens is where the prefill chunk shows. The two base arms run it too: they are
    the old side of the knob's comparison. A knob that does not act at fill keeps the workloads it was asked for."""

    CATALOG = [UB, CHUNK]
    LONG = 131072  # holds the prompt of w4 (`workloads.W4_MIN_CONTEXT`)

    def long_context(self) -> str:
        self.c.state["invariants"]["context"] = self.LONG
        self.c.save()
        return self.spec_file("base", options={"max_context": self.LONG})

    def test_an_arm_of_a_knob_that_acts_at_fill_runs_w4_whatever_the_workloads_say_and_so_do_the_bases(self):
        result = self.plan(base=self.long_context())
        self.assertEqual(result["workloads"], ["u2", "u5"])  # what was asked for
        by_name = {arm["name"]: arm["workloads"] for arm in self.made()["arms"]}
        self.assertEqual(by_name, {"base1": ["x3", "u2", "u5", "w4"], "ub256": ["x3", "u2", "u5"], "chunk1024": ["x3", "u2", "u5", "w4"], "base2": ["x3", "u2", "u5", "w4"]})
        self.assertEqual([(entry["new"], entry["workloads"]) for entry in self.made()["compare"]], [(["ub256"], ["u2", "u5"]), (["chunk1024"], ["u2", "u5", "w4"])])
        self.assertEqual(self.candidates()["workloads"], ["u2", "u5"])

    def test_w4_asked_for_is_not_added_twice_and_the_bases_run_it_only_for_the_arm_that_needs_it(self):
        self.plan(["ub", "chunk"], ["u2", "w4"], base=self.long_context())
        self.assertEqual([arm["workloads"] for arm in self.made()["arms"]], [["x3", "u2", "w4"]] * 4)
        self.assertEqual([entry["workloads"] for entry in self.made()["compare"]], [["u2", "w4"]] * 2)

    def test_no_arm_that_needs_it_no_w4(self):
        self.plan(["ub"], base=self.long_context())
        self.assertEqual([arm["workloads"] for arm in self.made()["arms"]], [["x3", "u2", "u5"]] * 3)

    def test_a_context_that_cannot_hold_the_long_prompt_is_not_given_it(self):
        """The prompt of w4 is about 89,000 tokens: an arm of a shorter context would fail on its first request."""
        self.plan()
        self.assertEqual([arm["workloads"] for arm in self.made()["arms"]], [["x3", "u2", "u5"]] * 4)
        self.assertEqual(self.c.state["invariants"]["context"], CONTEXT)


class KnobSelectionTest(ScreenBase):
    def test_knobs_asked_for_are_the_only_ones_and_stay_in_catalog_order(self):
        self.assertEqual(self.plan(["kv", "ub"])["arms"], ["base1", "ub256", "kvq8", "base2"])

    def test_every_knob_of_the_catalog_without_the_option(self):
        self.assertEqual(self.plan()["arms"], ["base1", "ub256", "t8", "kvq8", "base2"])

    def test_an_unknown_knob_is_refused_with_the_list_and_a_knob_named_twice_too(self):
        self.refused(r"'nope' is not a knob of llama-vulkan \(its knobs are ub, threads, kv\)", ids=["ub", "nope"])
        self.refused("knob 'ub' is named twice", ids=["ub", "ub"])
        self.refused("--knobs names no knob", ids=[])

    def test_an_unknown_knob_is_refused(self):
        self.refused(r"'nope' is not a knob of llama-vulkan \(its knobs are ub, threads, kv\)", without=["ub", "nope"])
        self.refused("knob 'ub' is named twice in --without", without=["ub", "ub"])
        self.refused("--without names no knob", without=[])

    def test_without_is_refused_beside_knobs_and_again(self):
        self.refused("^--without leaves knobs out of the whole catalog, and --knobs says which ones are tried: give one of the two$", ids=["ub"], without=["kv"])
        self.refused("^--without leaves knobs out of the whole catalog, and --again says which ones are tried: give one of the two$", again="a", without=["kv"])

    def test_a_screen_without_any_knob_is_a_refusal_that_says_which_ones_were_not_tried(self):
        self.refused(r"^no knob arm to try on llama-vulkan: ub was not tried \(--without\); threads was not tried \(--without\); kv was not tried \(--without\)$", kept=True, without=["ub", "threads", "kv"])
        self.assertEqual((self.candidates()["arms"], self.candidates()["without"]), ([], ["ub", "threads", "kv"]))
        self.assertEqual(self.spared(), {hours.BY_LOOP: 3})

    def test_a_knob_that_does_not_apply_is_recorded_with_its_reason_and_is_not_left_out(self):
        self.catalog = [UB, NEEDS_MTP, THREADS]
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "ub256", "t8", "base2"])
        self.assertEqual(result["not_applicable"], [{"knob": "mtp_only", "reason": "needs mtp"}])
        self.assertEqual(result["left_out"], [])
        self.assertEqual(self.candidates()["not_applicable"], result["not_applicable"])

    def test_a_knob_whose_values_are_all_the_bases_is_not_applicable(self):
        base = self.spec_file("base", options={"max_context": CONTEXT, "ubatch": 256})
        self.catalog = [UB, THREADS]
        result = self.plan(base=base)
        self.assertEqual(result["arms"], ["base1", "t8", "base2"])
        self.assertEqual(result["not_applicable"], [{"knob": "ub", "reason": "every value is what the base arm has already"}])

    def test_no_arm_to_try_is_a_refusal_that_gives_the_reason_of_every_knob(self):
        self.catalog = [NEEDS_MTP]
        self.refused(r"^no knob arm to try on llama-vulkan: mtp_only does not apply \(needs mtp\)$")

    def test_a_catalog_row_it_cannot_resolve_is_not_applicable_with_the_catalogs_message(self):
        delta = knob(id="delta", values=[{"name": "more", "change": {"options": {"cpu_moe_layers": {"row_delta": 2}}}}])
        self.catalog = [delta, THREADS]
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "t8", "base2"])
        self.assertEqual(len(result["not_applicable"]), 1)
        self.assertEqual(result["not_applicable"][0]["knob"], "delta")
        self.assertRegex(result["not_applicable"][0]["reason"], "the row has no cpu_moe_layers to add \\+2 to")


class RowTest(ScreenBase):
    """The row the knobs are judged on: the matrix's row with the base's options and the K/V type of the base's target."""

    def judged_rows(self, **plan_kwargs) -> list:
        with mock.patch.object(knobs, "applicable", wraps=knobs.applicable) as spy:
            self.plan(**plan_kwargs)
        return [call.args[3] for call in spy.call_args_list]

    def test_the_row_has_the_configured_kv_type_and_the_base_options_on_top_of_the_matrix_row(self):
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q8_0"
        rows = self.judged_rows(base=self.spec_file("base", options={"max_context": CONTEXT, "ubatch": 128}))
        self.assertEqual({row["kv_type"] for row in rows}, {"q8_0"})
        self.assertEqual({(row["max_context"], row["ubatch"]) for row in rows}, {(CONTEXT, 128)})

    def test_the_bases_own_config_patch_wins_over_the_configured_kv_type(self):
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q8_0"
        rows = self.judged_rows(base=self.spec_file("base", config_patch=kv_patch("f16")))
        self.assertEqual({row["kv_type"] for row in rows}, {"f16"})

    def test_the_row_has_the_cache_that_fits_in_the_place_of_its_layers(self):
        """The size of the arms of the knob `moe_cache` comes from it: the matrix says it beside the row's settings, which are the start's."""
        with mock.patch.object(matrix, "_llama_cache_room", return_value=6464):
            self.assertEqual({row["cache_room_mib"] for row in self.judged_rows()}, {6464})
        base = arms.ArmSpec("base1", self.model_id, "llama-vulkan", {"max_context": CONTEXT}, [], {}, ["u2"])
        self.assertIsNone(screen.base_row(self.cfg, base, self.root)["cache_room_mib"])  # the model is whole on the card

    def test_the_row_has_the_measured_steps_of_its_kind_of_start(self):
        """They are an arm of the knob `short_ubatch`: the matrix gives them only to a start with experts in the RAM."""
        figures = {**matrix.llama_steps_with(2.0, {}), "context": CONTEXT, "steps": [[1024, 4096], [2048, 1024]]}
        self.assertEqual({row["measured_steps"] for row in self.judged_rows()}, {None})
        Registry(self.cfg["data_dir"]).set_steps(self.model_id, "llama-vulkan", figures)
        base = arms.ArmSpec("base1", self.model_id, "llama-vulkan", {"max_context": CONTEXT}, [], {}, ["u2"])
        row = screen.base_row(self.cfg, base, self.root)
        self.assertEqual((row["measured_steps"], row.get("short_ubatch")), ("1024:4096,2048:1024", None))
        self.assertIsNone(screen.base_row(self.cfg, dataclasses.replace(base, options={"max_context": CONTEXT, "ubatch": 256}), self.root)["measured_steps"])


class KvTypeOfTheModelTest(ScreenBase):
    """A model with heads of 80 values, which llama.cpp cannot pack in the blocks of a quantized type: its cache is f16 whatever the configuration says, and the shipped knob `kv` proposes no other."""

    CATALOG = None
    MODEL_METADATA = {"llama.embedding_length": 2560, "llama.attention.head_count": 32}

    def test_the_knob_of_the_kv_type_does_not_apply_and_the_others_go_on(self):
        for kv_type in ("f16", "q4_0"):
            self.cfg["llama"]["llama-vulkan"]["kv_type"] = kv_type
            with self.subTest(kv_type=kv_type):
                self.refused(r"^no knob arm to try on llama-vulkan: kv does not apply \(not with kv_f16_only\)$", ids=["kv"])
        result = self.plan(["kv", "ub"])
        self.assertEqual((result["arms"][:2], result["not_applicable"]), (["base1", "ub128"], [{"knob": "kv", "reason": "not with kv_f16_only"}]))
        self.assertEqual((self.candidates()["row"]["kv_type"], self.candidates()["row"]["kv_f16_only"]), ("f16", True))

    def test_a_base_that_asks_for_a_quantized_type_is_refused_before_anything_is_made(self):
        self.refused(r"^arm 'base1': config_patch llama\.llama-vulkan\.kv_type q8_0 is refused: llama\.cpp packs .* has 80$", ids=["ub"], base=self.spec_file("base", config_patch=kv_patch("q8_0")))


class ShippedCatalogTest(ScreenBase):
    """The shipped catalog on the fake model: the K/V type of the base decides which `kv` arm is the base, and a knob of the drafts needs a model that drafts."""

    CATALOG = None

    def test_a_base_whose_configured_kv_type_is_q8_0_gets_no_kvq8_arm_because_that_arm_would_be_the_base(self):
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q8_0"
        result = self.plan(["kv"])
        self.assertEqual(result["arms"], ["base1", "kvf16", "base2"])
        self.assertEqual((result["not_applicable"], result["left_out"]), ([], []))

    def test_the_same_when_the_bases_own_config_patch_sets_the_q8_0_type(self):
        result = self.plan(["kv"], base=self.spec_file("base", config_patch=kv_patch("q8_0")))
        self.assertEqual(result["arms"], ["base1", "kvf16", "base2"])

    def test_a_model_without_an_mtp_head_gets_no_arm_of_the_drafts(self):
        self.refused("no knob arm to try on llama-vulkan: draft_ub does not apply \\(needs mtp\\)", ids=["draft_ub"])

    def test_a_base_that_drafts_no_more_gets_no_arm_that_changes_how_it_drafts(self):
        """`draft_ub` needed `mtp` and not `drafts`: with spec 0 its arm and the base start the same engine."""
        self.write_intake(mtp=True)
        self.refused("no knob arm to try on llama-vulkan: draft_ub does not apply \\(needs drafts\\)", ids=["draft_ub"],
                     base=self.spec_file("base", options={"max_context": CONTEXT, "spec": 0}))


class CampaignTest(ScreenBase):
    """Every check of an arm is made with the campaign (`phases.check_arms` has it required): what the campaign promised is held at the plan, not in the hold."""

    def test_the_base_and_every_candidate_are_checked_with_the_campaign(self):
        real, seen = phases.check_arms, []

        def spy(config, specs, root, campaign):
            seen.append(([spec.name for spec in specs], campaign))
            return real(config, specs, root, campaign)

        with mock.patch.object(phases, "check_arms", spy):
            self.plan(["ub", "threads"])
        self.assertEqual([names for names, _ in seen], [["base1"], ["ub256"], ["t8"]])
        self.assertTrue(all(campaign is self.c for _, campaign in seen))

    def test_a_base_that_breaks_what_the_campaign_promised_is_refused_before_the_phase_starts(self):
        self.refused(r"^context: .* is %d, the campaign's context is %d$" % (CONTEXT * 2, CONTEXT), base=self.spec_file("base", options={"max_context": CONTEXT * 2}))
        self.assertEqual((self.submitted, self.stato()["phases"]["screen"]["status"]), ([], "pending"))


class LeftOutTest(ScreenBase):
    """A candidate that applies and is refused is left out with the reason, and the screen goes on (Review Focus 4)."""

    def refuse_named(self, name: str, text: str):
        real = phases.check_arms

        def check(config, specs, root, campaign):
            if specs[0].name == name:
                raise phases.PhaseError(text)
            return real(config, specs, root, campaign)

        patch = mock.patch.object(phases, "check_arms", check)
        patch.start()
        self.addCleanup(patch.stop)

    def test_an_arm_that_does_not_fit_is_left_out_with_the_reason(self):
        self.refuse_named("kvq8", "llama-vulkan cannot run m: max_context 8192 does not fit: the K/V cache needs 3.1 GB and 2.0 GB are left")
        result = self.plan(["ub", "kv"])
        self.assertEqual(result["arms"], ["base1", "ub256", "base2"])
        self.assertEqual(len(result["left_out"]), 1)
        self.assertEqual(result["left_out"][0]["knob"], "kv")
        self.assertEqual(result["left_out"][0]["value"], "kvq8")
        self.assertRegex(result["left_out"][0]["reason"], "memory|fit")
        self.assertEqual(self.candidates()["left_out"], result["left_out"])
        self.assertEqual([entry["new"] for entry in self.made()["compare"]], [["ub256"]])  # nothing is compared that was not made

    def test_an_option_the_engine_does_not_have_is_left_out_with_the_adapters_words(self):
        self.catalog = [UB, BAD_OPTION]
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "ub256", "base2"])
        self.assertEqual(result["left_out"], [{"knob": "bad", "value": "bad1", "reason": "options: unknown llama-vulkan option 'nope'"}])

    def test_a_draft_kv_flag_on_a_target_that_is_not_f16_is_left_out_at_plan_time(self):
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q8_0"
        self.catalog = [UB, DRAFT_KV]
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "ub256", "base2"])
        self.assertEqual(len(result["left_out"]), 1)
        self.assertEqual((result["left_out"][0]["knob"], result["left_out"][0]["value"]), ("kvd", "kvd_q8"))
        self.assertRegex(result["left_out"][0]["reason"], r"-ctkd is refused: .*; the K/V type of this arm is q8_0$")

    def test_the_same_flag_goes_with_an_f16_target(self):
        self.catalog = [UB, DRAFT_KV]
        self.assertEqual(self.plan()["arms"], ["base1", "ub256", "kvd_q8", "base2"])

    def test_an_engine_that_an_update_breaks_while_the_screen_is_planned_leaves_no_candidate_out(self):
        """The check of the base found it whole. What a report calls left out is never tried: the value cannot run on this engine."""
        real = phases.check_arms

        def check(config, specs, root, campaign):
            if specs[0].name == "ub256":
                self.break_engine()
            return real(config, specs, root, campaign)

        with mock.patch.object(phases, "check_arms", check):
            self.refused("manca la libreria libvulkan.so.1", exception=arms.EngineBroken)

    def test_every_candidate_refused_is_the_refusal_of_the_screen(self):
        self.catalog = [BAD_OPTION]
        self.refused(r"^no knob arm to try on llama-vulkan: bad1 was left out \(options: unknown llama-vulkan option 'nope'\)$")


class ArmGuardTest(ScreenBase):
    """An arm must test what its name says: the plan refuses, before any GPU time, an arm that is the base against the base, one whose layers on the host the matrix says are
    too few for its plan and one whose cache does not fit, and records what else an arm moves (`screen._arm_problem`)."""

    MODEL_METADATA = {"llama.nextn_predict_layers": 1}  # the model stores an MTP head, as the intake says (`mtp` true): its arms ask for drafts (`spec`), which a model with nothing to draft with is refused

    def test_an_arm_that_starts_what_base1_starts_is_left_out_as_the_base_against_the_base(self):
        """The 09 report: 15 of 15 real arms of three knobs ran the base's engine the base's way (`t8`, `t12`, `lazy_off`, `dub128` on models whole on the card)."""
        same = knob(id="same", values=[{"name": "same1", "change": {"env": {"KEEP": "1"}}}, {"name": "other", "change": {"env": {"KEEP": "2"}}}])
        self.catalog = [same]
        result = self.plan(base=self.spec_file("base", env={"KEEP": "1"}))
        self.assertEqual(result["arms"], ["base1", "other", "base2"])
        self.assertEqual(len(result["left_out"]), 1)
        self.assertEqual((result["left_out"][0]["knob"], result["left_out"][0]["value"]), ("same", "same1"))
        self.assertRegex(result["left_out"][0]["reason"], "starts the same engine in the same way as base1 .*the base against the base")
        self.assertEqual(self.candidates()["left_out"], result["left_out"])
        self.assertEqual([entry["new"] for entry in self.made()["compare"]], [["other"]])  # nothing is compared that was not made

    def test_a_launch_that_differs_in_a_flag_or_a_variable_is_not_the_base(self):
        self.catalog = [UB, THREADS]
        self.assertEqual(self.plan()["arms"], ["base1", "ub256", "t8", "base2"])

    def test_an_arm_with_fewer_layers_on_the_host_than_the_matrix_plans_is_left_out_with_the_matrixs_words_and_one_with_more_is_not(self):
        """`moe_less` on a base at the matrix's own count (the 09 report): N-1 layers is more than the matrix computed to fit, and the matrix's row for the arm says so (the gate
        `host_layers`: the plan is made for the layers an arm asks for, `tests.overgear.test_knobs.PlannedPlacementTest` pins it on a real row)."""
        said = ("--n-cpu-moe 4 keeps the experts of 4 layers on the host and the plan needs at least 5: 5 layers are the fewest whose experts leave room on the card for the weights "
                "that stay on it and for this context at -ub 128")
        refusal = {"code": "host_layers", "ok": False, "kind": "resource", "params": {"asked": 4, "needed": 5, "ubatch": 128}, "message": said}
        self.planned_with(**{name: {"chosen": {"cpu_moe_layers": layers}, **({"gates": [refusal]} if layers == 4 else {})} for name, layers in (("base1", 5), ("moe_less", 4), ("moe_more", 6))})
        found = knob(id="moe_cpu", values=[{"name": "moe_less", "change": {"options": {"cpu_moe_layers": {"row_delta": -1}}}},
                                           {"name": "moe_more", "change": {"options": {"cpu_moe_layers": {"row_delta": 1}}}}])
        self.catalog = [found]
        result = self.plan(base=self.spec_file("base", options={"max_context": CONTEXT, "cpu_moe_layers": 5}))
        self.assertEqual(result["arms"], ["base1", "moe_more", "base2"])
        self.assertEqual([(item["knob"], item["value"], item["reason"]) for item in result["left_out"]], [("moe_cpu", "moe_less", said)])

    def test_a_larger_ubatch_that_the_plan_pays_for_with_layers_is_made_and_says_what_else_it_moves(self):
        """`ub1024` on Nano's whole-layers row: the matrix plans the `-ub` an arm asks for and puts the layers on the host that it needs, so the arm is made with the plan's own
        count (it used to be left out for "no layer more") and the report says that it also moved the layers; the pair that names its layers moves nothing else."""
        self.planned_with(**{name: {"chosen": chosen} for name, chosen in (
            ("base1", {"cpu_moe_layers": 31}), ("ub1024", {"cpu_moe_layers": 33, "ubatch": 1024}), ("ub1024p2", {"cpu_moe_layers": 33, "ubatch": 1024}))})
        found = knob(id="ub_moe", values=[{"name": "ub1024", "change": {"options": {"ubatch": 1024}}},
                                          {"name": "ub1024p2", "change": {"options": {"ubatch": 1024, "cpu_moe_layers": {"row_delta": 2}}}}])
        self.catalog = [found]
        result = self.plan(base=self.spec_file("base", options={"max_context": CONTEXT, "cpu_moe_layers": 31}))
        self.assertEqual((result["arms"], result["left_out"]), (["base1", "ub1024", "ub1024p2", "base2"], []))
        self.assertEqual({arm["name"]: arm["moved"] for arm in self.candidates()["arms"]}, {"ub1024": {"cpu_moe_layers": [31, 33]}, "ub1024p2": {}})

    def test_an_expert_cache_that_does_not_fit_is_left_out_with_the_matrixs_words(self):
        tight = {"code": "expert_cache_tight", "message": "the cache asked for (9000 MiB) is 2100 MiB over what the plan leaves with its 1024 MiB margin: HIP does not spill into system memory"}
        self.planned_with(mcache={"warnings": [tight]})
        found = knob(id="moe_cache", values=[{"name": "mcache", "change": {"options": {"moe_cache_mib": 9000}}}])
        self.catalog = [UB, found]
        self.cfg["llama"]["llama-vulkan"]["moe_cache"] = True
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "ub256", "base2"])
        self.assertEqual(result["left_out"], [{"knob": "moe_cache", "value": "mcache", "reason": tight["message"]}])

    def test_the_arm_of_a_memory_lever_is_made_only_when_the_matrix_plans_another_placement_with_it(self):
        lever = knob(id="draft_ub", memory_lever=True, requires=["mtp"], values=[{"name": "dub128", "change": {"options": {"draft_ubatch": 128}}}])
        self.write_intake(mtp=True)
        self.catalog = [lever]
        self.refused(r"^no knob arm to try on llama-vulkan: dub128 was left out \(it is a memory lever and the matrix plans the same placement with it as for base1: what it frees "
                     r"is not used, so it would be the base against the base\)$", base=self.spec_file("base", options={"max_context": CONTEXT, "spec": 2}))
        self.planned_with(dub128={"planned": {"cpu_moe_layers": 30}, "chosen": {"cpu_moe_layers": 30}})  # the freed VRAM keeps the experts of one layer more on the card
        result = self.plan(base=self.spec_file("base", options={"max_context": CONTEXT, "spec": 2}))
        self.assertEqual((result["arms"], result["left_out"]), (["base1", "dub128", "base2"], []))

    def test_what_else_an_arm_moves_is_recorded_for_the_arm_and_what_its_own_change_sets_is_not(self):
        """`kvf16` on Nano needs 7 more layers on the host: the arm is two changes, and the plan says so."""
        self.planned_with(kvq8={"planned": {"cpu_moe_layers": 38}, "chosen": {"cpu_moe_layers": 38}}, ub256={"chosen": {"ubatch": 256}})
        result = self.plan(["ub", "kv"])
        self.assertEqual(result["arms"], ["base1", "ub256", "kvq8", "base2"])
        moved = {arm["name"]: arm["moved"] for arm in self.candidates()["arms"]}
        self.assertEqual(moved, {"ub256": {}, "kvq8": {"cpu_moe_layers": [None, 38]}})  # ub256 set the ubatch itself: that is not "also"


class RecipeTest(ScreenBase):
    """What the screen does with the advice of a recipe: it leaves out the values the advice skips, says so with the reason, and measures all the rest.
    The recipe replaces no measurement: the base arms, the probe and the judged workloads are those of a screen without one."""

    SLOWER = "campaign earlier on 2026-12-10 measured it slower"

    def setUp(self):
        super().setUp()
        launches = mock.patch.object(screen, "_launch_key", own_launch)  # these tests look at the launches `arms.plan_launch` is asked for: the base's, for its facts
        now = mock.patch.object(conditions, "now", return_value={"copy_queue": "universal"})
        for patch in (launches, now):
            self.now = patch.start()
            self.addCleanup(patch.stop)

    def know(self, skip: dict, hints: list | None = None) -> None:
        """The recipe of the engine has an entry, and the advice of the entries is `skip` (value name to reason) and `hints`."""
        self.recipe.entries = [ENTRY]
        self.recipe.advice = advice(skip, hints)

    def intake(self) -> dict:
        return read_json(os.path.join(self.c.dir, "intake.json"))

    def test_a_value_the_recipe_skips_gets_no_arm_and_is_said_with_its_reason(self):
        self.know({"t8": self.SLOWER})
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "ub256", "kvq8", "base2"])
        self.assertEqual(result["by_recipe"], [{"knob": "threads", "value": "t8", "reason": self.SLOWER}])
        self.assertEqual((result["left_out"], result["not_applicable"]), ([], []))  # a skipped value is neither left out nor not applicable
        self.assertEqual([arm["name"] for arm in self.made()["arms"]], ["base1", "ub256", "kvq8", "base2"])
        self.assertEqual([entry["new"] for entry in self.made()["compare"]], [["ub256"], ["kvq8"]])  # nothing is compared that was not made

    def test_a_knob_left_out_is_not_tried_and_the_recipe_is_read_as_before(self):
        self.know({"t8": self.SLOWER})
        result = self.plan(without=["ub"])
        self.assertEqual((result["arms"], result["without"], self.candidates()["without"]), (["base1", "kvq8", "base2"], ["ub"], ["ub"]))
        self.assertEqual(self.candidates()["by_recipe"], [{"knob": "threads", "value": "t8", "reason": self.SLOWER}])
        self.assertEqual((result["left_out"], result["not_applicable"]), ([], []))

    def test_the_command_says_which_knobs_it_did_not_try(self):
        code, out, _ = self.cli("screen", "t1", "--base", self.spec_file("base"), "--without", "ub,kv", "--root", self.root)
        self.assertEqual((code, [line for line in out.splitlines() if line.startswith("not tried")], [arm["name"] for arm in self.made()["arms"]]),
                         (0, ["not tried: ub (--without)", "not tried: kv (--without)"], ["base1", "t8", "base2"]))

    def test_candidates_json_keeps_what_the_recipe_left_out_and_its_hints(self):
        self.know({"t8": self.SLOWER, "kvq8": "campaign earlier on 2026-12-10 found no difference"}, ["an older entry found ubatch faster"])
        result = self.plan()
        found = self.candidates()
        self.assertEqual(found["arms"], [{"name": "ub256", "knob": "ub", "moved": {}}])
        self.assertEqual(found["by_recipe"], [{"knob": "threads", "value": "t8", "reason": self.SLOWER},
                                              {"knob": "kv", "value": "kvq8", "reason": "campaign earlier on 2026-12-10 found no difference"}])  # catalog order
        self.assertEqual(found["hints"], ["an older entry found ubatch faster"])
        self.assertEqual((result["by_recipe"], result["hints"]), (found["by_recipe"], found["hints"]))

    def test_the_recipe_is_the_one_of_the_intake_and_the_base_engine_in_the_repository(self):
        self.know({})
        self.plan()
        self.recipe.key_of.assert_called_once_with(self.intake(), "llama-vulkan")
        self.recipe.read.assert_called_once_with(KEY, trees.REPO_ROOT)
        self.recipe.build_of.assert_called_once_with("llama-vulkan")
        self.assertEqual(self.recipe.subject_of.call_args.args[:3], (self.intake(), "llama-vulkan", BUILD))
        self.assertEqual(self.recipe.advise.call_args.args[:2], ([ENTRY], dataclasses.replace(SUBJECT, now={"copy_queue": "universal"})))
        self.now.assert_called_once_with(mock.ANY, self.intake(), "llama-vulkan")

    def test_the_recipe_is_told_what_kind_of_model_the_campaign_is_of(self):
        """An entry of another campaign leaves something out only for a model with the same traits: a screen that did not say them would measure everything again, and nobody would see why."""
        self.know({})
        traits = {"moe": False, "drafter": "dflash2", "swa": True}
        with mock.patch.object(cookbook, "traits_of", return_value=traits) as asked:
            self.plan()
        self.assertEqual(self.recipe.subject_of.call_args.args[4], traits)
        self.assertEqual((asked.call_args.args[0].state["slug"], asked.call_args.args[1]), ("t1", self.cfg["data_dir"]))

    def test_the_recipe_is_asked_what_the_screen_judges_what_the_values_are_and_which_act_at_fill(self):
        """The workloads (the default, or --workloads), the change the catalog gives each value now, and the values of the knobs that act at a filled context."""
        self.know({})
        self.plan()
        self.assertEqual(self.recipe.advise.call_args.args[2:], (["u2", "u5"], CHANGES, {"kvq8"}, {"t8"}))
        self.plan_again(names=["u2", "w4"])
        self.assertEqual(self.recipe.advise.call_args.args[2], ["u2", "w4"])

    def plan_again(self, **kwargs) -> None:
        shutil.rmtree(self.series_dir("screen"))
        os.unlink(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        self.c.state["phases"]["screen"].update(status="pending")
        self.c.save()
        self.plan(**kwargs)

    def test_the_base_of_the_recipe_is_the_facts_of_the_launch_the_base_arm_would_make_and_of_its_row(self):
        self.know({})
        with mock.patch.object(arms, "plan_launch", wraps=arms.plan_launch) as launched:
            self.plan()
        (call,) = self.plans_of_the_screen(launched)
        spec, arm_dir, config, root, invariants = call.args
        self.assertEqual((spec.name, arm_dir, invariants, call.kwargs), ("base1", os.path.join(self.c.dir, "series", "screen", "arms", "base1"), None, {"memory": False}))
        planned = arms.plan_launch(spec, arm_dir, config, root, None, memory=False)
        row = self.candidates()["row"]
        layers = self.intake()["model"].get("layers")
        self.assertEqual(self.recipe.subject_of.call_args.args[3], cookbook.base_facts(row, planned["argv"], planned["env_set"], arms.run_configs(planned["files"]), layers))

    def test_the_run_config_of_a_strata_engine_in_the_files_of_the_launch_is_part_of_the_base_facts(self):
        """The server's command line alone says the same of two Strata bases whose engines differ: the engine's arguments and variables are in the run config."""
        self.know({})
        run = {"args": ["--adapt-swaps", "96", "--pack", "/m/pack"], "env": {"STRATA_ROUTE_WIN": "1"}, "log": "/x.log"}
        launched = {"argv": ["python", "server.py", "--config", "/state/run/x.json", "--port", "1"], "env": {}, "env_set": {"X": "1"}, "files": {"/state/run/x.json": json.dumps(run)}, "entry": {}}
        with mock.patch.object(arms, "plan_launch", return_value=launched):
            self.plan()
        found = self.recipe.subject_of.call_args.args[3]
        self.assertIn("--adapt-swaps 96", found["flags"])
        self.assertEqual(found["env"], {"STRATA_ROUTE_WIN": "1", "X": "1"})
        self.assertNotIn("--pack /m/pack", found["flags"])
        launched["files"] = {"/state/run/x.json": json.dumps({**run, "args": ["--adapt-swaps", "24"]})}
        shutil.rmtree(self.series_dir("screen"))
        os.unlink(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        self.c.state["phases"]["screen"].update(status="pending")
        self.c.save()
        with mock.patch.object(arms, "plan_launch", return_value=launched):
            self.plan()
        self.assertNotEqual(self.recipe.subject_of.call_args.args[3], found)

    def plans_of_the_screen(self, launched) -> list:
        """The calls of `arms.plan_launch` that the screen makes for the recipe and the series, and not the ones that `phases.check_launch` makes for what the campaign promised (the
        arm's directory is under `<campaign>/check/`)."""
        check = os.path.join(self.c.dir, "check") + os.sep
        return [call for call in launched.call_args_list if not call.args[1].startswith(check)]

    def test_nothing_is_planned_for_a_recipe_that_has_no_entry_and_nothing_is_written_by_the_plan(self):
        with mock.patch.object(arms, "plan_launch") as launched:
            self.plan()
        self.assertEqual(self.plans_of_the_screen(launched), [])
        self.assertFalse(os.path.exists(os.path.join(self.series_dir("screen"), "arms")))

    def test_a_base_that_cannot_be_planned_refuses_with_the_arm_error_as_a_phase_error(self):
        self.know({})
        with mock.patch.object(arms, "plan_launch", side_effect=arms.ArmError("cannot build the launch of llama-vulkan: no port")):
            self.refused("^cannot build the launch of llama-vulkan: no port$")

    def test_an_engine_with_no_recipe_changes_nothing_and_asks_for_no_build(self):
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "ub256", "t8", "kvq8", "base2"])
        self.assertEqual((result["by_recipe"], result["hints"], result["recipe_note"]), ([], [], None))
        self.recipe.read.assert_called_once()
        for asked in (self.recipe.build_of, self.recipe.subject_of, self.recipe.advise, self.now):
            asked.assert_not_called()

    def test_a_value_the_advice_names_that_is_not_a_candidate_is_ignored(self):
        self.know({"nodes200": self.SLOWER})
        result = self.plan()
        self.assertEqual((result["arms"], result["by_recipe"]), (["base1", "ub256", "t8", "kvq8", "base2"], []))

    def test_a_candidate_the_matrix_refuses_stays_left_out_and_is_not_said_twice(self):
        self.know({"bad1": self.SLOWER, "t8": self.SLOWER})
        self.catalog = [UB, BAD_OPTION, THREADS]
        result = self.plan()
        self.assertEqual(result["arms"], ["base1", "ub256", "base2"])
        self.assertEqual([item["value"] for item in result["left_out"]], ["bad1"])
        self.assertEqual([item["value"] for item in result["by_recipe"]], ["t8"])

    def test_the_arm_of_a_skipped_value_has_no_memory_warning(self):
        self.know({"t8": self.SLOWER})
        self.short_of_memory()
        self.card_in_use()
        warned = self.plan()["warnings"]
        self.assertIn("ub256", warned)
        self.assertNotIn("t8", warned)

    def test_no_recipe_runs_every_arm_and_does_not_read_the_recipe(self):
        self.know({"t8": self.SLOWER}, ["a hint"])
        result = self.plan(no_recipe=True)
        self.assertEqual(result["arms"], ["base1", "ub256", "t8", "kvq8", "base2"])
        self.assertEqual((result["by_recipe"], result["hints"], result["recipe_note"]), ([], [], None))
        self.assertEqual((self.candidates()["by_recipe"], self.candidates()["hints"]), ([], []))
        for asked in (self.recipe.key_of, self.recipe.read, self.recipe.advise):
            asked.assert_not_called()

    def test_the_knobs_named_are_never_filtered(self):
        self.know({"t8": self.SLOWER})
        result = self.plan(["threads", "ub"])
        self.assertEqual((result["arms"], result["by_recipe"]), (["base1", "ub256", "t8", "base2"], []))
        self.recipe.read.assert_not_called()

    def test_a_recipe_that_is_broken_refuses_with_its_message_before_the_phase_starts(self):
        self.recipe.read.side_effect = cookbook.CookbookError("overgear/recipes/fakearch--llama-vulkan--vram.json is not a recipe: it has no schema")
        self.refused(r"^overgear/recipes/fakearch--llama-vulkan--vram.json is not a recipe: it has no schema$", exception=cookbook.CookbookError)

    def test_a_value_error_of_the_recipe_is_a_cookbook_error_with_the_same_message(self):
        self.recipe.read.side_effect = ValueError("Expecting value: line 1 column 1 (char 0)")
        self.refused(r"^Expecting value: line 1 column 1 \(char 0\)$", exception=cookbook.CookbookError)

    def test_an_intake_the_recipe_cannot_be_named_from_has_no_recipe_and_refuses_nothing(self):
        self.recipe.key_of.side_effect = cookbook.CookbookError("intake.json has no row with a config for llama-vulkan")
        self.assertEqual(self.plan()["by_recipe"], [])
        self.recipe.read.assert_not_called()

    def test_advice_that_cannot_be_made_refuses(self):
        self.know({})
        self.recipe.build_of.side_effect = cookbook.CookbookError("llama-vulkan is not built")
        self.refused("^llama-vulkan is not built$", exception=cookbook.CookbookError)

    def test_the_refusal_of_a_broken_recipe_is_the_one_line_of_the_command(self):
        self.recipe.read.side_effect = cookbook.CookbookError("the recipe is broken")
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--root", self.root)
        self.assertEqual((code, out, err), (1, "", "overgear: the recipe is broken\n"))
        self.assertEqual(self.stato()["phases"]["screen"]["status"], "pending")

    def not_plain(self, ending: str, *extra: str, **fields) -> None:
        """A plan of a base with `fields` (and the arguments `extra`) leaves nothing out, whatever the recipe skips, and the note names `ending`."""
        self.know({"t8": self.SLOWER}, ["a hint"])
        result = self.plan(base=self.spec_file("base", *extra, **fields))
        self.assertEqual(result["arms"], ["base1", "ub256", "t8", "kvq8", "base2"])
        self.assertEqual((result["by_recipe"], result["hints"]), ([], []))
        self.assertEqual(result["recipe_note"], "the base arm has %s: the recipe of fakearch on llama-vulkan (memory vram) judged the values against a plain "
                                                "base and leaves nothing out" % ending)
        self.assertEqual((self.candidates()["by_recipe"], self.candidates()["hints"]), ([], []))

    def test_a_base_with_options_of_its_own_is_screened_whole_and_the_note_says_why(self):
        self.not_plain("options ubatch", options={"max_context": CONTEXT, "ubatch": 128})

    def test_a_base_with_extra_arguments_is_screened_whole(self):
        self.not_plain("extra_argv", "-b", "512")

    def test_a_base_with_an_environment_is_screened_whole(self):
        self.not_plain("env", env={"KEEP": "1"})

    def test_a_base_with_a_config_patch_is_screened_whole(self):
        self.not_plain("a config_patch", config_patch=kv_patch("f16"))

    def test_a_sampled_base_is_screened_whole_and_the_note_says_why(self):
        self.not_plain("sampling", sampled=True)

    def test_the_test_of_the_base_is_the_cookbooks_and_the_screen_has_none_of_its_own(self):
        self.assertFalse(hasattr(screen, "beyond_plain"))
        self.know({"t8": self.SLOWER})
        with mock.patch.object(cookbook, "beyond_plain", return_value=["something else"]) as test:
            result = self.plan()
        test.assert_called_once()
        self.assertEqual(result["recipe_note"], "the base arm has something else: the recipe of fakearch on llama-vulkan (memory vram) judged the values against a plain base and "
                                                "leaves nothing out")

    def test_every_candidate_skipped_refuses_the_screen_and_gives_the_line_that_skips_the_phase_and_the_way_to_screen_them_anyway(self):
        self.know({"ub256": "r1", "t8": "r2", "kvq8": "r3"})
        name = "the recipe of fakearch on llama-vulkan (memory vram)"
        line = 'scripts/overgear skip t1 screen "%s judged every knob value slower or without effect"' % name
        self.refused("^%s$" % re.escape(
            "no knob arm to try on llama-vulkan: ub256 was left out by the recipe (r1); t8 was left out by the recipe (r2); kvq8 was left out by the recipe (r3). "
            "Every value that applies was left out by %s: to skip the phase with the recipe as the reason, run: %s; to screen them anyway, run this command "
            "again with --no-recipe" % (name, line)), kept=True)

    def test_a_screen_with_nothing_left_to_try_keeps_what_was_left_out_for_the_hours_of_the_campaign(self):
        """The phase is skipped and has no series: the file is all that says how many arms the recipe spared."""
        self.know({"t8": "r2", "kvq8": "r3"}, ["an older entry found ubatch faster"])
        self.refused("^no knob arm to try on llama-vulkan: ", kept=True, without=["ub"])
        found = self.candidates()
        self.assertEqual((found["arms"], found["by_recipe"], found["hints"], found["without"]),
                         ([], [{"knob": "threads", "value": "t8", "reason": "r2"}, {"knob": "kv", "value": "kvq8", "reason": "r3"}], ["an older entry found ubatch faster"], ["ub"]))
        self.assertEqual((found["base"]["options"], found["row"]["max_context"], found["workloads"]), ({"max_context": CONTEXT}, CONTEXT, ["u2", "u5"]))
        self.c.skip("screen", "the recipe of fakearch on llama-vulkan (memory vram) judged every knob value slower or without effect")
        self.assertEqual(self.spared(), {hours.BY_RECIPE: 2, hours.BY_LOOP: 1})

    def test_the_plan_of_a_screen_that_was_made_is_not_replaced_by_a_refusal(self):
        self.plan()
        made = self.candidates()
        self.know({"ub256": "r1", "t8": "r2", "kvq8": "r3"})
        with self.assertRaisesRegex(phases.PhaseError, "^no knob arm to try on llama-vulkan: "):
            self.plan()
        self.assertEqual(self.candidates(), made)

    def test_the_other_reasons_to_try_nothing_stay_in_that_refusal(self):
        self.catalog = [UB, NEEDS_MTP, BAD_OPTION]
        self.know({"ub256": "r1"})
        self.refused(r"^no knob arm to try on llama-vulkan: mtp_only does not apply \(needs mtp\); bad1 was left out \(options: unknown llama-vulkan option 'nope'\); "
                     r"ub256 was left out by the recipe \(r1\)\. Every value that applies was left out by the recipe of fakearch", kept=True)

    def test_the_refusal_of_a_skipped_screen_is_one_line_of_the_command_and_leaves_the_phase_pending(self):
        self.know({"ub256": "r1", "t8": "r2", "kvq8": "r3"})
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r'^overgear: no knob arm to try on llama-vulkan: .*run: scripts/overgear skip t1 screen "the recipe of fakearch .* judged every '
                              r'knob value slower or without effect"; to screen them anyway, run this command again with --no-recipe\n$')
        self.assertEqual((self.stato()["phases"]["screen"]["status"], self.submitted), ("pending", []))

    def test_with_no_recipe_the_same_screen_is_made(self):
        self.know({"ub256": "r1", "t8": "r2", "kvq8": "r3"})
        self.refused("^no knob arm to try on llama-vulkan: ", kept=True)
        self.assertEqual(self.plan(no_recipe=True)["arms"], ["base1", "ub256", "t8", "kvq8", "base2"])
        self.assertEqual(self.spared(), {})  # nothing is left out of this one

class BaseAndPhaseTest(ScreenBase):
    def test_a_base_that_the_first_hold_would_refuse_is_refused_and_nothing_is_made(self):
        self.refused("no usable registered model 'nonexistent'", base=self.spec_file("base", model_id="nonexistent"))
        self.refused("llama-hip cannot run .*: llama-hip is not built", base=self.spec_file("base", engine="llama-hip"))
        self.refused("options: unknown llama-vulkan option 'nope'", base=self.spec_file("base", options={"max_context": CONTEXT, "nope": 1}))

    def test_an_engine_without_a_catalog_is_refused(self):
        self.refused(r"^strata has no knob catalog \(the engines that have one are llama-vulkan, llama-hip, llama-next-vulkan, llama-next-hip, llama-fm-vulkan, llama-fm-hip, strata-q4, strata-inkling, strata-nemochonk\)$",
                     base=self.spec_file("base", engine="strata"))
        self.refused("comfyui has no knob catalog", base=self.spec_file("base", engine="comfyui"))

    def test_a_base_file_that_cannot_be_read_is_refused(self):
        self.refused("cannot read .*missing.json", base=os.path.join(self.work, "missing.json"))

    def test_the_intake_must_be_there(self):
        os.remove(os.path.join(self.c.dir, "intake.json"))
        self.refused(r"intake.json is missing: the knobs are judged on the model's intake \(scripts/overgear intake t1\)")

    def test_the_own_model_as_driver_is_refused_before_anything_else_and_nothing_is_made(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            with self.assertRaisesRegex(handoff.HandoffError, "the model that drives you"):
                self.plan()
        self.assertEqual((self.submitted, self.stato()["phases"]["screen"]["status"]), ([], "pending"))
        self.assertFalse(os.path.exists(self.series_dir("screen")))

    def test_a_second_screen_is_refused_because_the_series_exists(self):
        self.plan()
        with self.assertRaisesRegex(series.SeriesError, "series 'screen' exists"):
            self.plan()
        self.assertEqual(self.submitted, [["series", "run", "t1", "screen"]])

    def test_an_earlier_phase_without_a_decision_refuses_and_makes_nothing(self):
        c = self.second_campaign("other")
        own = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)["model"]["id"]  # intake is running; its model is registered, and the arms are held to it
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            screen.plan(c, self.cfg, self.spec_file("base", model_id=own), None, None, root=self.root)
        self.assertEqual(self.submitted, [])

    def test_what_the_memory_left_now_says_against_the_base_refuses_it_when_the_card_is_free_and_is_a_warning_when_it_is_not(self):
        self.short_of_memory()
        self.refused("llama-vulkan cannot run .*: .* of weights do not fit")
        self.card_in_use()
        result = self.plan(["ub", "threads"])
        self.assertEqual(sorted(result["warnings"]), ["base1", "t8", "ub256"])
        self.assertEqual(self.stato()["phases"]["screen"]["status"], "running")

    def test_a_card_with_enough_memory_has_no_warning(self):
        self.assertEqual(self.plan()["warnings"], {})


class StrataPlanTest(ScreenBase):
    """A Strata base gets no probe. The matrix of the fake machine has no strata-q4 to run, so the checks that need it are patched."""

    CATALOG = None

    def test_a_strata_arm_has_the_judged_workloads_alone(self):
        for target, value in ((phases, ("check_arms", lambda config, specs, root, campaign: {})), (screen, ("base_row", lambda config, base, root: {"spec": 4, "kv_type": "q4_0"})),
                              (screen, ("_planned", no_plan)), (screen, ("_launch_key", own_launch))):
            patch = mock.patch.object(target, value[0], value[1])
            patch.start()
            self.addCleanup(patch.stop)
        result = self.plan(["pcie_direct"], base=self.spec_file("base", engine="strata-q4"))
        self.assertEqual(result["arms"], ["base1", "pcie_direct", "base2"])
        data = self.made()
        self.assertEqual([arm["workloads"] for arm in data["arms"]], [["u2", "u5"]] * 3)
        self.assertEqual(data["compare"][0]["workloads"], ["u2", "u5"])
        self.assertEqual(logs.family("strata-q4"), "strata")


class StrataMemoryTest(ScreenBase):
    """The K/V type of a Strata arm goes through `config_patch`, which the matrix sizes (the option `kv` does not reach it). The row is a real
    strata-q4 row, no refusal is mocked: a two-shard Qwen4-35B-A3B file with its prepared files (tests/launcher/helpers.py), a card of 6,600 MiB where
    1,048,576 tokens of q4_0 K/V fit and the same of fp16 K/V do not (at 24,560 MiB both fit)."""

    CATALOG = None
    TOKENS = 1048576

    def setUp(self):
        super().setUp()
        model = helpers.q4_model(self.work)
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.q4_id = model["id"]
        built = helpers.q4_adapter(self.work)
        self.cfg["strata_q4"].update(exe=built.exe, python=built.python, root=built.root)
        self.vram(6600)
        # the campaign is the q4 model's, at the context these arms ask for: `phases.check_arms` holds every arm to what the campaign promised (`phases.check_launch`)
        self.c.state["invariants"] = {"model": model["path"], "quant": quantword.quant_of(model["path"]), "context": self.TOKENS,
                                      "files": [stat_record(path) for path in model["descriptor"]["files"]]}

    def vram(self, mib: int) -> None:
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (mib << 20))

    def base(self, **fields) -> str:
        return self.spec_file("base", engine="strata-q4", model_id=self.q4_id, options={"max_context": self.TOKENS}, **fields)

    def patch(self, **keys) -> dict:
        return {"strata_q4": keys}

    def test_the_matrix_fits_the_q4_0_k_v_and_refuses_the_fp16_one_at_a_large_context(self):
        def spec(**kv):
            return arms.ArmSpec("x", self.q4_id, "strata-q4", {"max_context": self.TOKENS}, [], {}, ["u2"], config_patch=self.patch(**kv))

        self.assertEqual(phases.check_arms(self.cfg, [spec(kv_type="q4_0")], self.root, self.c), {})
        with self.assertRaisesRegex(phases.PhaseError, r"^strata-q4 cannot run .*: max_context 1048576 does not fit: 1048576 tokens are wanted and "
                                                       r"\d+ is the most strata-q4 serves here"):
            phases.check_arms(self.cfg, [spec(kv_type="fp16")], self.root, self.c)
        self.vram(24560)
        self.assertEqual(phases.check_arms(self.cfg, [spec(kv_type="fp16")], self.root, self.c), {})

    def test_the_kv_fp16_candidate_that_does_not_fit_is_left_out_with_the_matrixs_reason_and_the_screen_goes_on(self):
        result = self.plan(["kv_fp16", "pcie_direct"], base=self.base())
        self.assertEqual(result["arms"], ["base1", "pcie_direct", "base2"])
        self.assertEqual([(item["knob"], item["value"]) for item in result["left_out"]], [("kv_fp16", "kv_fp16")])
        self.assertRegex(result["left_out"][0]["reason"], r"^strata-q4 cannot run .*: max_context 1048576 does not fit: .*K/V cells and the index")
        self.assertEqual(result["not_applicable"], [])
        data = self.made()
        self.assertEqual([arm["workloads"] for arm in data["arms"]], [["u2", "u5"]] * 3)  # a Strata arm has no probe
        self.assertEqual([entry["new"] for entry in data["compare"]], [["pcie_direct"]])
        self.assertEqual(self.candidates()["row"]["kv_type"], "q4_0")

    def test_with_the_room_the_kv_fp16_arm_is_made_with_the_patch_and_no_kv_option(self):
        self.vram(24560)
        result = self.plan(["kv_fp16"], base=self.base())
        self.assertEqual((result["arms"], result["left_out"]), (["base1", "kv_fp16", "base2"], []))
        by_name = {arm["name"]: arm for arm in self.made()["arms"]}
        self.assertEqual(by_name["kv_fp16"]["config_patch"], self.patch(kv_type="fp16"))
        self.assertEqual(by_name["kv_fp16"]["options"], {"max_context": self.TOKENS})
        self.assertIsNone(by_name["base1"]["config_patch"])

    def test_a_base_that_runs_fp16_already_is_judged_on_it_and_gets_no_kv_fp16_arm(self):
        self.vram(24560)
        result = self.plan(["kv_fp16", "pcie_direct"], base=self.base(config_patch=self.patch(kv_type="fp16")))
        self.assertEqual(result["arms"], ["base1", "pcie_direct", "base2"])
        self.assertEqual(result["not_applicable"], [{"knob": "kv_fp16", "reason": "every value is what the base arm has already"}])
        self.assertEqual(self.candidates()["row"]["kv_type"], "fp16")
        self.assertEqual(self.candidates()["row"]["kv"], "fp16")  # the matrix's own row saw the patched type too

    def test_a_base_file_with_the_kv_option_is_refused_before_anything_is_made(self):
        self.vram(24560)
        self.refused(r"option kv is refused: the K/V type is config_patch strata_q4.kv_type, which the matrix sizes",
                     base=self.spec_file("base", engine="strata-q4", model_id=self.q4_id, options={"max_context": self.TOKENS, "kv": "fp16"}))


class CommandTest(ScreenBase):
    def test_it_prints_the_series_the_workloads_the_left_out_and_the_not_applicable_and_the_job(self):
        self.catalog = [UB, NEEDS_MTP, BAD_OPTION]
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("created series screen: sweep, order base1 ub256 base2\n", out)
        self.assertIn("workloads: u2 u5\n", out)
        self.assertIn("left out: bad1 (bad): options: unknown llama-vulkan option 'nope'\n", out)
        self.assertIn("not applicable: mtp_only (needs mtp)\n", out)
        self.assertIn(self.series_file("screen"), out)
        self.assertIn("announced j1", out)

    def test_it_prints_what_the_recipe_left_out_and_its_hints(self):
        self.recipe.entries = [ENTRY]
        self.recipe.advice = advice({"t8": "campaign earlier on 2026-12-10 measured it slower"}, ["an older entry found ubatch faster", "another found nothing"])
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("order base1 ub256 kvq8 base2\n", out)
        self.assertIn("left out by the recipe: t8 (threads): campaign earlier on 2026-12-10 measured it slower\n", out)
        self.assertIn("recipe hint: an older entry found ubatch faster\nrecipe hint: another found nothing\n", out)
        self.assertNotIn("not applicable", out)

    def test_a_base_that_is_not_plain_prints_one_line_that_says_the_recipe_left_nothing_out(self):
        self.recipe.entries = [ENTRY]
        self.recipe.advice = advice({"t8": "slower"})
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base", env={"KEEP": "1"}), "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("order base1 ub256 t8 kvq8 base2\n", out)
        self.assertEqual([line for line in out.splitlines() if line.startswith("recipe:")],
                         ["recipe: the base arm has env: the recipe of fakearch on llama-vulkan (memory vram) judged the values against a plain base and "
                          "leaves nothing out"])
        self.assertNotIn("left out by the recipe", out)

    def test_no_recipe_screens_every_value_and_prints_nothing_of_the_recipe(self):
        self.recipe.entries = [ENTRY]
        self.recipe.advice = advice({"t8": "slower"}, ["a hint"])
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--no-recipe", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("order base1 ub256 t8 kvq8 base2\n", out)
        self.assertNotIn("recipe", out)

    def test_the_options_reach_the_plan(self):
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--knobs", "threads,ub", "--workloads", "w2,u2", "--rule", "runs=3",
                                  "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("order base1 ub256 t8 base2\n", out)
        self.assertIn("workloads: w2 u2\n", out)
        self.assertEqual(read_json(os.path.join(self.series_dir("screen"), "RULES.json"))["runs"], 3)

    def test_a_warning_of_the_memory_left_now_is_printed_with_the_arm(self):
        self.short_of_memory()
        self.card_in_use()
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--knobs", "ub", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^warning: arm base1: llama-vulkan cannot run .*: .* are usable; other programs hold 20027 MiB of the card \(judged on the memory left now")

    def test_the_base_is_required(self):
        code, out, err = self.cli("screen", "t1")
        self.assertEqual(code, 2)
        self.assertIn("--base", err)

    def test_what_cannot_go_on_is_one_line_and_code_1(self):
        code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base", engine="strata"), "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: strata has no knob catalog \(the engines that have one are .*\)\n$")

    def test_the_own_model_as_driver_is_refused_at_once(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            code, out, err = self.cli("screen", "t1", "--base", self.spec_file("base"), "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the model that drives you \(%s\) is this campaign's own model" % self.model_id)

    def test_the_root_option_is_not_in_the_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["screen", "--help"])
        self.assertNotIn("--root", out.getvalue())
        for option in ("--base", "--knobs", "--workloads", "--rule", "--no-recipe"):
            self.assertIn(option, out.getvalue())

    def test_the_command_line_next_prints_is_one_the_parser_accepts(self):
        line = campaign.COMMAND_LINES["screen"].format(slug="t1").replace("<arm.json>", self.spec_file("base"))
        self.assertEqual(line.split()[0], "screen")
        code, out, err = self.cli(*line.split(), "--root", self.root)
        self.assertEqual((code, err), (0, ""))


# ------------------------------------------------------------------ the report

def records(shift=None) -> list:
    """The six answers of a probe: the same tokens for every arm; `shift` an index whose token another arm chose differently, or "logprob"
    for the same tokens with one logprob that moved in the last digit."""
    found = []
    for label in LABELS:
        tokens = ["a", "b", "c", "d", "e", "f", "g"]
        logprobs = [-0.1 * (index + 1) for index in range(7)]
        if shift == "logprob":
            logprobs[3] -= 1e-9
        elif isinstance(shift, int):
            tokens[shift] = tokens[shift] + "'"
        found.append(probe(label, tokens, logprobs))
    return found


def described(median: float) -> dict:
    return {"n": 5, "median": median, "min": median, "max": median, "worst": median}


class FinishedScreenBase(ScreenBase):
    """A series `screen` that has run: what an arm and the series write is written by hand, where the fake engine cannot make it."""

    def finish(self, verdicts=None, medians=None, shifts=None, failed=None, missing_probe=(), disturbed=(), off_card=None) -> None:
        """probe.json of every arm that has workload x3 (its tokens shifted as `shifts` says, by arm) and RESULT.json: for each compare entry
        and workload the word of `verdicts[arm][workload]` (default "no difference measured") and the medians of `medians[arm][workload]`
        as `(old, new)` (default 100 and 100); an arm in `failed` has no median and a word that says so."""
        data = self.made()
        directory = self.series_dir("screen")
        for arm in data["arms"]:
            if "x3" in arm["workloads"] and arm["name"] not in missing_probe:
                os.makedirs(os.path.join(directory, "arms", arm["name"]), exist_ok=True)
                with open(os.path.join(directory, "arms", arm["name"], "probe.json"), "w", encoding="utf-8") as stream:
                    json.dump(records((shifts or {}).get(arm["name"])), stream)
        compare = []
        for entry in data["compare"]:
            name = entry["new"][0]
            cells = {}
            for workload in entry["workloads"] + [word for word in ((verdicts or {}).get(name) or {}) if word.endswith(stats.READ_SUFFIX)]:  # a read cell is made when the verdicts name it
                old, new = ((medians or {}).get(name) or {}).get(workload, (100.0, 100.0))
                bad = [arm for arm in entry["old"] + entry["new"] if arm in (failed or {})]
                word = "not evaluated (%s)" % ", ".join("arm %s failed" % arm for arm in bad) if bad else \
                    ((verdicts or {}).get(name) or {}).get(workload, stats.NO_DIFFERENCE)
                cells[workload] = {"word": word, "target": None, "reached": None,
                                   "old": {arm: None if arm in (failed or {}) else described(old) for arm in entry["old"]},
                                   "new": {arm: None if arm in (failed or {}) else described(new) for arm in entry["new"]}}
            compare.append(cells)
        arms_result = {name: {"failed": (failed or {}).get(name), "disturbed": name in disturbed, "off_card": (off_card or {}).get(name), "summary": {}} for name in data["order"]}
        with open(os.path.join(directory, "RESULT.json"), "w", encoding="utf-8") as stream:
            json.dump({"sid": "screen", "kind": "sweep", "order": data["order"], "arms": arms_result, "compare": compare}, stream)

    def md(self) -> str:
        with open(screen.report_files(self.c)[1], encoding="utf-8") as stream:
            return stream.read()


class ReportTest(FinishedScreenBase):
    def setUp(self):
        super().setUp()
        self.plan(["ub", "threads", "kv"])

    def arm(self, doc: dict, name: str) -> dict:
        return next(arm for arm in doc["arms"] if arm["name"] == name)

    def test_report_marks_survivors_numerics_and_contradictions(self):
        self.finish(verdicts={"ub256": {"u2": "faster", "u5": "no difference measured"}, "t8": {"u2": "faster", "u5": "faster"},
                              "kvq8": {"u2": "faster", "u5": "slower"}},
                    shifts={"t8": 5})  # the bitwise knob's probe differs at token 5
        doc = screen.report(self.c)
        t8 = self.arm(doc, "t8")
        self.assertEqual(t8["contradiction"], "the catalog says bitwise and the probe differs at token 5")
        self.assertEqual((t8["probe"], t8["first_divergence"], t8["survivor"], t8["needs_numerics"]), ("differs", 5, True, False))
        ub = self.arm(doc, "ub256")
        self.assertEqual((ub["probe"], ub["first_divergence"], ub["survivor"], ub["needs_numerics"], ub["contradiction"]),
                         ("identical", None, True, True, None))
        kv = self.arm(doc, "kvq8")
        self.assertEqual((kv["survivor"], kv["needs_numerics"], kv["contradiction"]), (False, False, None))  # faster on one, slower on the other

    def test_the_keys_of_the_document_and_of_an_arm(self):
        self.finish()
        doc = screen.report(self.c)
        self.assertEqual(list(doc), ["base", "base_probe", "series", "arms", "left_out", "not_applicable", "by_recipe", "next_arms", "short_only", "flags", "warnings"])
        self.assertEqual(doc["series"], ["screen"])
        self.assertEqual(list(doc["arms"][0]), ["name", "knob", "exact_class", "numerics", "verdicts", "medians", "probe", "first_divergence",
                                                "survivor", "needs_numerics", "contradiction", "moved"])
        self.assertEqual([arm["name"] for arm in doc["arms"]], ["ub256", "t8", "kvq8"])
        self.assertEqual(doc["base_probe"], "identical")
        self.assertEqual(doc["base"], self.candidates()["base"])

    def test_the_verdicts_and_the_medians_are_those_of_the_compare_entry(self):
        self.finish(verdicts={"ub256": {"u2": "faster"}}, medians={"ub256": {"u2": (100.0, 104.5), "u5": (200.0, 190.0)}})
        ub = self.arm(screen.report(self.c), "ub256")
        self.assertEqual(ub["verdicts"], {"u2": "faster", "u5": "no difference measured"})
        self.assertEqual(ub["medians"], {"u2": {"old": 100.0, "new": 104.5}, "u5": {"old": 200.0, "new": 190.0}})

    def test_the_old_median_is_the_mean_of_the_two_base_arms(self):
        self.finish()
        path = os.path.join(self.series_dir("screen"), "RESULT.json")
        result = read_json(path)
        result["compare"][0]["u2"]["old"] = {"base1": described(100.0), "base2": described(103.0)}
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(result, stream)
        self.assertEqual(self.arm(screen.report(self.c), "ub256")["medians"]["u2"]["old"], 101.5)

    def test_a_survivor_is_a_faster_workload_and_no_slower_one(self):
        self.finish(verdicts={"ub256": {"u2": "faster"}, "t8": {"u2": "slower"}, "kvq8": {"u2": "faster", "u5": "slower"}})
        doc = screen.report(self.c)
        self.assertEqual([arm["survivor"] for arm in doc["arms"]], [True, False, False])

    def test_the_base_probes_that_differ_make_every_probe_not_decidable(self):
        self.finish(verdicts={"ub256": {"u2": "faster"}, "t8": {"u2": "faster"}}, shifts={"base2": 2, "t8": 5})
        doc = screen.report(self.c)
        self.assertEqual(doc["base_probe"], "differs")
        self.assertEqual({arm["probe"] for arm in doc["arms"]}, {"not decidable"})
        self.assertEqual([arm["first_divergence"] for arm in doc["arms"]], [None, None, None])
        self.assertEqual([arm["contradiction"] for arm in doc["arms"]], [None, None, None])  # nothing can be called a contradiction
        self.assertTrue(self.arm(doc, "ub256")["needs_numerics"])  # a rounding knob with a kl gate still needs it
        self.assertRegex(" ".join(doc["warnings"]), "base1 and base2 answered differently")

    def test_a_missing_probe_of_a_base_arm_is_said_and_decides_nothing(self):
        self.finish(missing_probe=("base2",), failed={"base2": "engine exited with code 1 before it was ready"})
        doc = screen.report(self.c)
        self.assertIsNone(doc["base_probe"])
        self.assertEqual({arm["probe"] for arm in doc["arms"]}, {"not decidable"})
        self.assertIn("arm base2 failed: engine exited with code 1 before it was ready", doc["warnings"])
        self.assertTrue(all(arm["verdicts"][w].startswith("not evaluated") for arm in doc["arms"] for w in arm["verdicts"]))
        self.assertEqual([arm["survivor"] for arm in doc["arms"]], [False] * 3)

    def test_a_failed_knob_arm_is_not_evaluated_and_has_no_probe_to_compare(self):
        self.finish(missing_probe=("t8",), failed={"t8": "memory guard stopped the engine"})
        doc = screen.report(self.c)
        t8 = self.arm(doc, "t8")
        self.assertEqual((t8["probe"], t8["survivor"], t8["medians"]["u2"]), ("not decidable", False, {"old": 100.0, "new": None}))
        self.assertEqual(self.arm(doc, "ub256")["probe"], "identical")
        self.assertEqual(doc["warnings"], ["arm t8 failed: memory guard stopped the engine"])

    def test_a_disturbed_arm_is_said(self):
        self.finish(disturbed=("ub256",))
        self.assertEqual(screen.report(self.c)["warnings"], ["arm ub256 ran on a machine that was not quiet: its verdicts are not evaluated"])

    def test_an_arm_off_a_card_with_room_is_said(self):
        self.finish(off_card={"ub256": "not all on the card, which had room for it: 1024 MiB of ..."})
        self.assertEqual(screen.report(self.c)["warnings"], ["arm ub256 was not all on the card, which had room for it: 1024 MiB of ...: its verdicts are not evaluated"])

    def test_a_bitwise_knob_whose_logprob_alone_moved_is_a_contradiction_without_a_token(self):
        self.finish(shifts={"t8": "logprob"})
        t8 = self.arm(screen.report(self.c), "t8")
        self.assertEqual((t8["probe"], t8["first_divergence"]), ("differs", None))
        self.assertEqual(t8["contradiction"], "the catalog says bitwise and the probe differs in a logprob, with every token the same")

    def test_the_earliest_token_of_the_prompts_that_differ_is_the_first_divergence(self):
        self.finish(shifts={"ub256": 5})
        self.assertEqual(self.arm(screen.report(self.c), "ub256")["first_divergence"], 5)  # the shifted token is index 5 in every one of the six answers

    def test_left_out_and_not_applicable_are_the_plans(self):
        self.finish()
        doc = screen.report(self.c)
        self.assertEqual((doc["left_out"], doc["not_applicable"]), (self.candidates()["left_out"], self.candidates()["not_applicable"]))

    def test_the_class_and_the_numerics_are_the_catalogs_when_the_report_is_made_so_a_fixed_class_clears_the_contradiction(self):
        self.finish(verdicts={"t8": {"u2": "faster"}}, shifts={"t8": 5})
        self.assertIsNotNone(self.arm(screen.report(self.c), "t8")["contradiction"])
        self.catalog = [UB, knob(id="threads", exact="rounding", numerics="kl", values=THREADS["values"]), KV]  # the class fixed, with evidence
        t8 = self.arm(screen.report(self.c), "t8")
        self.assertEqual((t8["exact_class"], t8["contradiction"], t8["needs_numerics"]), ("rounding", None, True))
        self.assertNotIn("STOP", self.md())

    def test_a_knob_that_is_not_in_the_catalog_any_more_is_refused_with_the_reason(self):
        self.finish()
        self.catalog = [UB, KV]
        with self.assertRaisesRegex(phases.PhaseError, r"arm t8 was made from knob threads, which has no such value in the catalog now"):
            screen.report(self.c)
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "screen", "SCREEN.json")))


class ReportExtrasTest(FinishedScreenBase):
    """What the report says beyond the verdicts: what else an arm moved, the values past the end of a ladder, and the survivor that nothing clears."""

    LADDER = knob(id="ub", exact="rounding", numerics="kl", acts_at_fill=True, ladder={"option": "ubatch", "default": 512, "beyond": [2048]},
                  values=[{"name": "ub128", "change": {"options": {"ubatch": 128}}}, {"name": "ub256", "change": {"options": {"ubatch": 256}}},
                          {"name": "ub1024", "change": {"options": {"ubatch": 1024}}}])
    CATALOG = [LADDER, KV]

    def setUp(self):
        super().setUp()
        self.planned_with(kvq8={"planned": {"cpu_moe_layers": 38}, "chosen": {"cpu_moe_layers": 38}})
        self.plan()

    def test_what_else_an_arm_moved_is_in_the_report_and_its_words(self):
        self.finish(verdicts={"kvq8": {"u2": "faster"}})
        doc = screen.report(self.c)
        self.assertEqual({arm["name"]: arm["moved"] for arm in doc["arms"]}, {"ub128": {}, "ub256": {}, "ub1024": {}, "kvq8": {"cpu_moe_layers": [None, 38]}})
        text = self.md()
        section = text[text.index("## Also moved"):text.index("## Judged on short prompts only")]
        self.assertIn("| kvq8 | kv | cpu_moe_layers None to 38 |", section)
        self.assertNotIn("ub128", section)

    def test_a_screen_where_no_arm_moved_anything_has_no_such_section(self):
        self.catalog = [self.LADDER]
        shutil.rmtree(self.series_dir("screen"))
        os.unlink(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        self.c.state["phases"]["screen"].update(status="pending")
        self.c.save()
        self.plan()
        self.finish()
        screen.report(self.c)
        self.assertNotIn("## Also moved", self.md())

    def test_the_fastest_arm_at_the_end_of_a_ladder_names_the_next_values_and_one_that_is_not_at_the_end_does_not(self):
        """qwen3-5-4b-mtp-q8-0: `spec3` was the fastest and the last value tried, and nothing said that 4 and 5 were left."""
        self.finish(verdicts={"ub1024": {"u2": "faster"}, "ub256": {"u2": "faster"}}, medians={"ub1024": {"u2": (100.0, 112.0)}, "ub256": {"u2": (100.0, 103.0)}})
        doc = screen.report(self.c)
        self.assertEqual(doc["next_arms"], [{"knob": "ub", "after": "ub1024", "option": "ubatch", "values": [2048]}])
        text = self.md()
        self.assertIn("## Next values to try", text)
        self.assertIn("| ub | ub1024 | ubatch | 2048 |", text)
        self.finish(verdicts={"ub256": {"u2": "faster"}, "ub1024": {"u2": "faster"}}, medians={"ub1024": {"u2": (100.0, 101.0)}, "ub256": {"u2": (100.0, 108.0)}})
        doc = screen.report(self.c)
        self.assertEqual(doc["next_arms"], [])  # ub256 is the fastest and has ub1024 and the base's 512 above it
        self.assertNotIn("## Next values to try", self.md())

    def test_the_arms_of_a_knob_that_acts_at_a_filled_context_are_said_to_be_judged_on_short_prompts_when_w4_and_cc_were_not(self):
        """15 of 15 `ub` arms on five screens read `no difference measured` on prompts of 75 to 100 tokens, where a micro-batch cannot show."""
        self.finish()
        doc = screen.report(self.c)
        self.assertEqual(doc["short_only"], ["ub128", "ub256", "ub1024", "kvq8"])  # the K/V type acts at fill too: kvf16 read +4.7 % on short prompts and -6.7 % on w4
        text = self.md()
        self.assertIn("## Judged on short prompts only", text)
        self.assertIn("ub128, ub256, ub1024", text[text.index("## Judged on short prompts only"):text.index("## Left out")])

    def test_it_says_nothing_when_a_long_prompt_was_judged(self):
        shutil.rmtree(self.series_dir("screen"))
        os.unlink(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        self.c.state["phases"]["screen"].update(status="pending")
        self.c.save()
        self.plan(["ub"], ["u2", "w4"])
        self.finish()
        self.assertEqual(screen.report(self.c)["short_only"], [])
        self.assertNotIn("## Judged on short prompts only", self.md())

    def test_a_knob_whose_arms_all_lost_has_nothing_to_extend(self):
        self.finish(verdicts={"ub1024": {"u2": "slower"}})
        self.assertEqual(screen.report(self.c)["next_arms"], [])

    def test_a_survivor_whose_sentence_is_not_the_drafters_is_not_cleared(self):
        self.catalog = [knob(id="odd", exact="rounding", numerics="KL does not apply: the reference tool has no flag for it", values=[{"name": "odd1", "change": {"options": {"ubatch": 64}}}])]
        shutil.rmtree(self.series_dir("screen"))
        os.unlink(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        self.c.state["phases"]["screen"].update(status="pending")
        self.c.save()
        self.plan()
        self.finish(verdicts={"odd1": {"u2": "faster"}})
        screen.report(self.c)
        lines = self.md().splitlines()
        self.assertTrue(next(line for line in lines if line.startswith("| odd1 |")).endswith("| yes | not measured |"))
        self.assertTrue(next(line for line in lines if line.startswith("- `odd1`")).endswith("; needs numerics: KL does not apply: the reference tool has no flag for it"))

    def test_a_candidates_file_without_moved_is_refused_with_the_command_that_makes_it_again(self):
        self.finish()
        path = os.path.join(self.c.dir, screen.CANDIDATES_FILE)
        found = read_json(path)
        for arm in found["arms"]:
            del arm["moved"]
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(found, stream)
        with self.assertRaisesRegex(phases.PhaseError, r"arm ub128 has no `moved` in screen/CANDIDATES.json: that screen was made by an older `overgear screen`"):
            screen.report(self.c)


class ReportReadTest(FinishedScreenBase):
    """The report reads the read cells (`<workload>.read`) of a knob arm as it reads the others: a survivor is a cell faster and none slower, and the table has a column for each."""

    CATALOG = [UB, CHUNK]

    def setUp(self):
        super().setUp()
        self.c.state["invariants"]["context"] = FillPlanTest.LONG
        self.c.save()
        self.plan(base=self.spec_file("base", options={"max_context": FillPlanTest.LONG}))

    def arm(self, doc: dict, name: str) -> dict:
        return next(arm for arm in doc["arms"] if arm["name"] == name)

    def test_a_chunk_arm_that_reads_the_long_prompt_faster_survives_though_its_decode_does_not_move(self):
        self.finish(verdicts={"chunk1024": {"w4": "no difference measured", "w4.read": "faster"}}, medians={"chunk1024": {"w4.read": (677.0, 846.0)}})
        doc = screen.report(self.c)
        chunk = self.arm(doc, "chunk1024")
        self.assertEqual(chunk["verdicts"], {"u2": "no difference measured", "u5": "no difference measured", "w4": "no difference measured", "w4.read": "faster"})
        self.assertEqual(chunk["medians"]["w4.read"], {"old": 677.0, "new": 846.0})
        self.assertTrue(chunk["survivor"])
        self.assertFalse(self.arm(doc, "ub256")["survivor"])
        self.assertEqual(doc["short_only"], [])  # `chunk1024` was judged on the long prompt, and `ub256` is not a knob of that kind in this catalog
        self.assertIn("- `chunk1024` (knob `chunk`, rounding): u2 no difference measured, u5 no difference measured, w4 no difference measured, w4.read faster", self.md())

    def test_a_slower_read_is_a_loss_whatever_the_decode_says(self):
        self.finish(verdicts={"chunk1024": {"u2": "faster", "w4.read": "slower"}})
        self.assertFalse(self.arm(screen.report(self.c), "chunk1024")["survivor"])

    def test_the_table_has_a_column_for_the_long_prompt_and_for_its_read(self):
        self.finish(verdicts={"chunk1024": {"w4.read": "faster"}}, medians={"chunk1024": {"w4.read": (677.0, 846.0)}})
        screen.report(self.c)
        lines = self.md().splitlines()
        self.assertIn("| arm | knob | class | probe | u2 | u5 | w4 | w4.read | survivor | needs numerics |", lines)
        row = next(line for line in lines if line.startswith("| chunk1024 |"))
        self.assertIn("| faster (677.0 to 846.0 tok/s, +25.0 %) |", row)
        self.assertTrue(next(line for line in lines if line.startswith("| ub256 |")).endswith("| no difference measured (100.0 to 100.0 tok/s, +0.0 %) | - | - | no | no |"))  # no w4 columns for an arm of another knob
        text = self.md()
        self.assertLess(text.index("## Arms"), text.index("An arm of a knob that acts at a filled context was also judged on w4"))
        self.assertLess(text.index("An arm of a knob that acts at a filled context was also judged on w4"), text.index("| arm | knob |"))

    def test_a_screen_judged_on_short_prompts_alone_has_the_columns_it_had(self):
        self.refind = shutil.rmtree(self.series_dir("screen"))
        os.unlink(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        self.c.state["phases"]["screen"].update(status="pending")
        self.c.state["invariants"]["context"] = CONTEXT
        self.c.save()
        self.plan()
        self.finish()
        doc = screen.report(self.c)
        self.assertEqual(doc["short_only"], ["chunk1024"])  # the context cannot hold the long prompt: the report says what it said before
        self.assertIn("| arm | knob | class | probe | u2 | u5 | survivor | needs numerics |", self.md().splitlines())
        self.assertNotIn("also judged on", self.md())


class ReportNeedsTest(unittest.TestCase):
    """`needs_numerics` and `contradiction`, the two rules of the report, on their own."""

    def test_needs_numerics_is_a_survivor_whose_answers_may_differ_and_whose_numerics_is_kl(self):
        for survivor, exact_class, probe_word, numerics, wanted in (
                (True, "rounding", "identical", "kl", True), (True, "changes", "not decidable", "kl", True), (True, "bitwise", "differs", "kl", True),
                (True, "bitwise", "identical", "kl", False), (True, "bitwise", "not decidable", "kl", False),
                (True, "rounding", "differs", "KL does not apply: x", False), (False, "rounding", "differs", "kl", False)):
            with self.subTest(survivor=survivor, exact_class=exact_class, probe=probe_word, numerics=numerics):
                self.assertEqual(screen.needs_numerics(survivor, exact_class, probe_word, numerics), wanted)

    def test_a_contradiction_needs_a_bitwise_class_and_a_probe_that_differs(self):
        self.assertEqual(screen.contradiction("bitwise", "differs", 5), "the catalog says bitwise and the probe differs at token 5")
        for exact_class, probe_word in (("rounding", "differs"), ("changes", "differs"), ("bitwise", "identical"), ("bitwise", "not decidable"),
                                         ("bitwise", "not probed")):
            self.assertIsNone(screen.contradiction(exact_class, probe_word, None))


class StrataScreenBase(FinishedScreenBase):
    CATALOG = None

    def setUp(self):
        super().setUp()
        for target, value in ((phases, ("check_arms", lambda config, specs, root, campaign: {})), (screen, ("base_row", lambda config, base, root: {"kv_type": "q4_0"})),
                              (screen, ("_planned", no_plan)), (screen, ("_launch_key", own_launch))):
            patch = mock.patch.object(target, value[0], value[1])
            patch.start()
            self.addCleanup(patch.stop)


class StrataReportTest(StrataScreenBase):
    def setUp(self):
        super().setUp()
        self.plan(["pcie_direct"], base=self.spec_file("base", engine="strata-q4"))

    def test_a_strata_screen_is_not_probed_and_has_no_contradiction(self):
        self.finish(verdicts={"pcie_direct": {"u2": "faster"}})
        doc = screen.report(self.c)
        self.assertIsNone(doc["base_probe"])
        arm = doc["arms"][0]
        self.assertEqual((arm["probe"], arm["first_divergence"], arm["contradiction"], arm["survivor"]), ("not probed", None, None, True))
        self.assertFalse(arm["needs_numerics"])  # a bitwise class, and nothing probes a Strata engine: the screen asks nothing of numerics for it
        self.assertEqual(doc["warnings"], [])
        self.assertFalse(os.path.exists(os.path.join(self.series_dir("screen"), "arms", "base1", "probe.json")))


class StrataNumericsTest(StrataScreenBase):
    """strata-q4 is judged by the engine's own teacher forcing (`overgear.numerics`): a survivor whose class is rounding or changes needs the KL gate, as a
    llama.cpp one does. strata-inkling's engine has no STRATA_FOLLOW: its survivor is not cleared by anything, and the report must not read as if it were
    (ledger T8 M4)."""

    INKLING = "numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW"

    def survivor(self, knob: str, name: str, engine: str = "strata-q4"):
        self.plan([knob], base=self.spec_file("base", engine=engine))
        self.finish(verdicts={name: {"u2": "faster"}})
        arm = screen.report(self.c)["arms"][0]
        lines = self.md().splitlines()
        return arm, next(line for line in lines if line.startswith("| %s |" % name)), next(line for line in lines if line.startswith("- `%s`" % name))

    def test_a_rounding_survivor_of_strata_q4_needs_the_kl_gate(self):
        arm, row, bullet = self.survivor("spec_min_p", "minp03")
        self.assertEqual((arm["name"], arm["survivor"], arm["exact_class"], arm["numerics"], arm["needs_numerics"]), ("minp03", True, "rounding", "kl", True))
        self.assertTrue(row.endswith("| yes | yes |"), row)
        self.assertTrue(bullet.endswith("; needs the KL gate (phase 9)"), bullet)

    def test_a_changes_survivor_of_strata_q4_needs_it_too(self):
        arm, row, bullet = self.survivor("kv_fp16", "kv_fp16")
        self.assertEqual((arm["exact_class"], arm["numerics"], arm["needs_numerics"]), ("changes", "kl", True))
        self.assertTrue(row.endswith("| yes | yes |"), row)
        self.assertTrue(bullet.endswith("; needs the KL gate (phase 9)"), bullet)

    def test_a_bitwise_survivor_asks_nothing_of_numerics(self):
        arm, row, bullet = self.survivor("pcie_direct", "pcie_direct")
        self.assertEqual(arm["exact_class"], "bitwise")  # the class is the catalog's word and the probe cannot run on Strata: the report says what is true
        self.assertFalse(arm["needs_numerics"])
        self.assertTrue(row.endswith("| yes | no |"), row)
        self.assertNotIn("numerics", bullet)

    def test_a_changes_survivor_of_strata_inkling_says_that_numerics_is_not_measured_and_why(self):
        found = knob(id="inkl", engines=["strata-inkling"], exact="changes", numerics=self.INKLING, values=[{"name": "inkl1", "change": {"env": {"STRATA_X": "1"}}}])
        with mock.patch.object(knobs, "load", lambda engine=None: [found]):  # the shipped catalog has no knob of that kind now: a bitwise one only
            arm, row, bullet = self.survivor("inkl", "inkl1", "strata-inkling")
        self.assertEqual((arm["survivor"], arm["exact_class"], arm["numerics"], arm["needs_numerics"]), (True, "changes", self.INKLING, False))
        self.assertTrue(row.endswith("| yes | not measured |"), row)
        self.assertTrue(bullet.endswith("; needs numerics: %s" % self.INKLING), bullet)

    def test_an_arm_that_did_not_survive_needs_no_numerics(self):
        self.plan(["spec_min_p"], base=self.spec_file("base", engine="strata-q4"))
        self.finish(verdicts={"minp03": {"u2": "slower"}, "minp07": {"u2": "slower"}})
        screen.report(self.c)
        row = next(line for line in self.md().splitlines() if line.startswith("| minp03 |"))
        self.assertTrue(row.endswith("| no | no |"), row)

    def test_a_llama_survivor_whose_numerics_sentence_says_the_target_verifies_the_drafts_is_left_as_it_was(self):
        """The sentence of a drafter knob says the target verifies every draft, so the speed verdict decides; it is not a gap of the tool, so the report adds nothing."""
        found = {item["id"]: item for item in knobs.load("llama-vulkan")}
        for name in ("spec", "p_min", "vocab_off", "draft_ub"):
            self.assertTrue(found[name]["numerics"].startswith(knobs.DRAFTS_VERIFIED), name)
            self.assertIsNone(screen.numerics_unmeasured({"survivor": True, "exact_class": "rounding", "numerics": found[name]["numerics"]}), name)

    def test_a_llama_survivor_with_any_other_sentence_is_not_cleared_either(self):
        """The 09 report: `moe_cache` said `KL does not apply`, `numerics_unmeasured` flagged Strata only, SCREEN.md said `needs numerics: no` and PIANO was told to adopt on speed."""
        sentence = "KL does not apply: the reference tool has no flag for the expert cache, so the speed verdict decides"
        arm = {"survivor": True, "exact_class": "rounding", "numerics": sentence}
        self.assertEqual(screen.numerics_unmeasured(arm), sentence)
        self.assertIsNone(screen.numerics_unmeasured({**arm, "survivor": False}))
        self.assertIsNone(screen.numerics_unmeasured({**arm, "exact_class": "bitwise"}))
        self.assertIsNone(screen.numerics_unmeasured({**arm, "numerics": "kl"}))


class ReportFilesTest(FinishedScreenBase):
    def setUp(self):
        super().setUp()
        self.catalog = [UB, THREADS, KV, NEEDS_MTP, BAD_OPTION]
        self.plan()
        self.finish(verdicts={"ub256": {"u2": "faster", "u5": "no difference measured"}, "t8": {"u2": "faster"}},
                    medians={"ub256": {"u2": (100.0, 104.5)}}, shifts={"t8": 5})

    def test_the_files_are_written_in_the_screen_directory_and_the_next_step_is_the_decision(self):
        self.assertEqual(self.c.next_step(), "scripts/overgear screen-report t1")  # the series has its result, the report is missing
        doc = screen.report(self.c)
        directory = os.path.join(self.c.dir, "screen")
        self.assertEqual(read_json(os.path.join(directory, "SCREEN.json")), json.loads(json.dumps(doc)))
        self.assertTrue(os.path.isfile(os.path.join(directory, "SCREEN.md")))
        self.assertTrue(os.path.isfile(os.path.join(self.c.dir, campaign.REPORT_STEPS["screen"][0])))
        self.assertEqual(self.c.next_step(), 'scripts/overgear decide t1 screen "<what you decided>"')

    def test_the_markdown_leads_with_the_stop_and_gives_the_table_the_survivors_and_what_was_not_tried(self):
        screen.report(self.c)
        text = self.md()
        self.assertTrue(text.startswith("# Screen of %s on llama-vulkan\n" % self.model_id))
        self.assertLess(text.index("## STOP: the catalog contradicts the probe"), text.index("## Arms"))
        self.assertIn("- t8 (knob threads): the catalog says bitwise and the probe differs at token 5", text)
        self.assertIn("| arm | knob | class | probe | u2 | u5 | survivor | needs numerics |", text)
        self.assertIn("| ub256 | ub | rounding | identical | faster (100.0 to 104.5 tok/s, +4.5 %) | no difference measured (100.0 to 100.0 tok/s, +0.0 %) | yes | yes |", text)
        self.assertIn("| t8 | threads | bitwise | differs at token 5 |", text)
        self.assertIn("## Survivors", text)
        self.assertIn("- `ub256` (knob `ub`, rounding): u2 faster, u5 no difference measured; needs the KL gate (phase 9)", text)
        self.assertIn("| bad | bad1 | options: unknown llama-vulkan option 'nope' |", text)
        self.assertIn("| mtp_only | needs mtp |", text)
        self.assertIn("The knobs were judged on the base's row: ", text)
        self.assertIn("kv_type f16", text)
        self.assertIn("`base1` and `base2` answered alike: the probe decides.", text)

    def test_a_report_without_a_contradiction_has_no_stop_section(self):
        self.finish(verdicts={"ub256": {"u2": "faster"}})
        screen.report(self.c)
        self.assertNotIn("STOP", self.md())

    def test_no_survivor_is_said(self):
        self.finish()
        screen.report(self.c)
        self.assertIn("No arm survived.", self.md())

    def test_the_report_is_in_the_journal(self):
        screen.report(self.c)
        diary = self.diario()
        self.assertRegex(diary, r"(?m)^## \S+ screen$")
        self.assertIn("3 knob arms, 2 survivors (ub256, t8)", diary)
        self.assertIn("needs numerics: ub256", diary)
        self.assertIn("STOP: t8 (knob threads): the catalog says bitwise and the probe differs at token 5", diary)
        self.assertIn(os.path.join(self.c.dir, "screen", "SCREEN.json"), diary)

    def test_a_screen_the_recipe_left_nothing_out_of_has_no_section_for_it_and_says_nothing_in_the_journal(self):
        screen.report(self.c)
        self.assertEqual(screen.report(self.c)["by_recipe"], [])
        self.assertNotIn("by the recipe", self.md())
        self.assertNotIn("by the recipe", self.diario())

    def test_the_candidates_of_a_screen_made_before_the_recipe_have_no_by_recipe_and_are_reported_as_if_nothing_was_left_out(self):
        path = os.path.join(self.c.dir, screen.CANDIDATES_FILE)
        found = read_json(path)
        del found["by_recipe"], found["hints"]
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(found, stream)
        doc = screen.report(self.c)
        self.assertEqual(doc["by_recipe"], [])
        self.assertEqual([arm["name"] for arm in doc["arms"]], ["ub256", "t8", "kvq8"])
        self.assertEqual(read_json(os.path.join(self.c.dir, "screen", "SCREEN.json"))["by_recipe"], [])
        self.assertNotIn("by the recipe", self.md())

    def test_the_report_can_be_made_again_and_is_the_same(self):
        first = screen.report(self.c)
        self.assertEqual(screen.report(self.c), first)

    def test_the_report_names_the_count_and_the_file_of_the_switches_the_engine_has_that_nothing_uses(self):
        """The `engines` phase wrote the list (`overgear.flags`); the screen's report says how many and where."""
        listed = {"engine": "llama-vulkan", "options": 268, "unused": [{"flags": ["--a"], "words": ["cache"]}, {"flags": ["--b"], "words": []}, {"flags": ["--c"], "words": ["moe", "expert"]}]}
        os.makedirs(os.path.dirname(flags.files_of("llama-vulkan", self.c)[0]))
        fsio.write_json(flags.files_of("llama-vulkan", self.c)[0], listed)
        doc = screen.report(self.c)
        self.assertEqual(doc["flags"], {"file": flags.files_of("llama-vulkan", self.c)[1], "options": 268, "unused": 3, "words": 2, "error": None})
        sentence = flags.sentence("llama-vulkan", doc["flags"])
        self.assertIn("llama-vulkan: 3 of the 268 options of its --help are written by no start option, no knob and no table of refused flags, 2 of them with a word", sentence)
        self.assertIn("see %s" % flags.files_of("llama-vulkan", self.c)[1], sentence)
        text = self.md()
        self.assertIn("## Switches of the engine that nothing uses", text)
        self.assertIn("- " + sentence, text)
        self.assertLess(text.index("## Switches of the engine that nothing uses"), text.index("## Warnings") if "## Warnings" in text else len(text))
        self.assertIn(sentence, self.diario())
        self.assertEqual(read_json(os.path.join(self.c.dir, "screen", "SCREEN.json"))["flags"], doc["flags"])

    def test_a_campaign_with_no_list_of_switches_is_told_which_command_makes_it(self):
        doc = screen.report(self.c)
        command = "scripts/overgear flags llama-vulkan --campaign t1"
        self.assertEqual((doc["flags"]["file"], doc["flags"]["unused"]), (None, None))
        self.assertEqual(doc["flags"]["error"], "no list was made (`%s` makes it)" % command)
        self.assertIn("llama-vulkan: the options of its --help that nothing uses were not listed: no list was made (`%s` makes it)" % command, self.md())

    def test_the_command_prints_the_report_the_files_the_stop_and_the_next_command(self):
        code, out, err = self.cli("screen-report", "t1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("# Screen of %s on llama-vulkan" % self.model_id, out)
        self.assertIn("file: %s" % os.path.join(self.c.dir, "screen", "SCREEN.json"), out)
        self.assertIn("file: %s" % os.path.join(self.c.dir, "screen", "SCREEN.md"), out)
        self.assertIn("STOP: t8 (knob threads): the catalog says bitwise and the probe differs at token 5\n", out)
        self.assertTrue(out.rstrip().endswith('next: scripts/overgear decide t1 screen "<what you decided>"'))


class ReportRecipeTest(FinishedScreenBase):
    """What the recipe left out goes from CANDIDATES.json to SCREEN.json and SCREEN.md."""

    SLOWER = "campaign earlier on 2026-12-10 measured it slower"

    def setUp(self):
        super().setUp()
        self.recipe.entries = [ENTRY]
        self.recipe.advice = advice({"t8": self.SLOWER})
        self.plan()
        self.finish()

    def test_the_report_carries_what_the_recipe_left_out(self):
        doc = screen.report(self.c)
        self.assertEqual(doc["by_recipe"], [{"knob": "threads", "value": "t8", "reason": self.SLOWER}])
        self.assertEqual([arm["name"] for arm in doc["arms"]], ["ub256", "kvq8"])
        self.assertEqual(doc["left_out"], [])
        self.assertEqual(read_json(os.path.join(self.c.dir, "screen", "SCREEN.json"))["by_recipe"], doc["by_recipe"])

    def test_the_markdown_has_a_short_section_with_the_values_and_their_reasons(self):
        screen.report(self.c)
        text = self.md()
        start, end = text.index("## Left out by the recipe"), text.index("## Not applicable")
        self.assertLess(text.index("## Left out\n"), start)
        self.assertLess(start, end)
        self.assertIn("| knob | value | reason |", text[start:end])
        self.assertIn("| threads | t8 | %s |" % self.SLOWER, text[start:end])
        self.assertIn("`--no-recipe`", text[start:end])

    def test_the_journal_counts_them(self):
        screen.report(self.c)
        self.assertIn("2 knob arms, 0 survivors (none); base probe identical; 0 left out, 0 knobs not applicable, 1 left out by the recipe", self.diario())

    def test_the_command_prints_the_section_with_the_report(self):
        code, out, err = self.cli("screen-report", "t1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("## Left out by the recipe", out)


class ReportRefusalTest(FinishedScreenBase):
    def test_no_series_at_all_says_to_run_screen(self):
        with self.assertRaisesRegex(phases.PhaseError, r"there is no screen series: scripts/overgear screen t1 --base <arm.json>"):
            screen.report(self.c)

    def test_the_report_is_refused_while_the_series_has_no_result(self):
        self.plan(["ub"])
        with mock.patch.object(Campaign, "_running_job", return_value="j1"):  # the job is still alive
            with self.assertRaisesRegex(phases.PhaseError, r"^the screen series has not finished: scripts/overgear wait t1 j1$"):
                screen.report(self.c)
        with self.assertRaisesRegex(phases.PhaseError, r"^the screen series has not finished: scripts/overgear run t1 -- series run t1 screen$"):
            screen.report(self.c)  # no job runs and the series never started
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "screen", "SCREEN.json")))

    def test_a_series_without_the_candidates_of_the_plan_is_refused(self):
        self.plan(["ub", "threads"])
        self.finish()
        os.remove(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        with self.assertRaisesRegex(phases.PhaseError, r"CANDIDATES.json is missing: `overgear screen` writes it when it makes the series"):
            screen.report(self.c)

    def test_a_series_whose_arms_are_not_those_of_the_candidates_is_refused(self):
        self.plan(["ub", "threads"])
        self.finish()
        path = os.path.join(self.c.dir, screen.CANDIDATES_FILE)
        candidates = read_json(path)
        candidates["arms"][0]["name"] = "other"
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(candidates, stream)
        with self.assertRaisesRegex(phases.PhaseError, r"the series screen is not the one `overgear screen` made: its arms are base1 ub256 t8 base2, "
                                                       r"not base1 other t8 base2"):
            screen.report(self.c)


# ------------------------------------------------------------------ a real run


class RunTest(FinishedScreenBase):
    """The series that `screen` makes runs to the end on the timing engine of test_arms.py, and the report reads what the arms wrote. The
    probe of the arm `t8` differs at token 5 because its argv says `--probe-shift 5` (the engine ignores every other word)."""

    CATALOG = None

    def run_it(self, shift: int | None) -> dict:
        self.at_the_engines_pace()
        t8 = ["-b", "8"] + (["--probe-shift", str(shift)] if shift is not None else [])
        self.catalog = [UB, knob(id="threads", exact="bitwise", numerics="a bitwise knob has no KL numerics",
                                 values=[{"name": "t8", "change": {"extra_argv": t8}}])]
        with mock.patch.object(knobs, "load", lambda engine=None: list(self.catalog)):  # the report reads the class from the catalog too
            self.plan(["ub", "threads"], ["w2"], rule_overrides=self.OVERRIDES)
            config = self.timing_config()
            config["port"] = unused_port()
            series.run(self.c, "screen", config, root=self.root, note=self.notes.append)
            return screen.report(self.c)

    def test_identical_arms_are_identical_and_a_bitwise_knob_that_differs_is_a_contradiction(self):
        doc = self.run_it(5)
        self.assertEqual(doc["base_probe"], "identical")
        by_name = {arm["name"]: arm for arm in doc["arms"]}
        self.assertEqual((by_name["ub256"]["probe"], by_name["ub256"]["contradiction"]), ("identical", None))
        self.assertEqual((by_name["t8"]["probe"], by_name["t8"]["first_divergence"]), ("differs", 5))
        self.assertEqual(by_name["t8"]["contradiction"], "the catalog says bitwise and the probe differs at token 5")
        self.assertEqual({arm["survivor"] for arm in doc["arms"]}, {False})  # the same speeds: nothing is faster
        self.assertEqual(doc["warnings"], [])
        self.assertEqual([list(arm["verdicts"]) for arm in doc["arms"]], [["w2"], ["w2"]])

    def test_with_no_shift_every_probe_is_identical(self):
        doc = self.run_it(None)
        self.assertEqual([arm["probe"] for arm in doc["arms"]], ["identical", "identical"])
        self.assertEqual([arm["contradiction"] for arm in doc["arms"]], [None, None])
        self.assertEqual(doc["base_probe"], "identical")


# ------------------------------------------------------------------ a second series of the screen: `--again`

class AgainBase(FinishedScreenBase):
    """The screen of a campaign whose fastest arm of a knob was the last of its numbers: the report names the next ones and `screen --again` makes them as a series of its own. Every
    series writes its result by hand, as `FinishedScreenBase.finish` does for the first (its probes too, for an arm that has the workload `x3`)."""

    def finish_series(self, sid: str, verdicts: dict | None = None, medians: dict | None = None, shifts: dict | None = None) -> None:
        data = read_json(self.series_file(sid))
        directory = self.series_dir(sid)
        for arm in data["arms"]:
            if "x3" in arm["workloads"]:
                os.makedirs(os.path.join(directory, "arms", arm["name"]), exist_ok=True)
                with open(os.path.join(directory, "arms", arm["name"], "probe.json"), "w", encoding="utf-8") as stream:
                    json.dump(records((shifts or {}).get(arm["name"])), stream)
        compare = []
        for entry in data["compare"]:
            name = entry["new"][0]
            cells = {}
            for workload in entry["workloads"]:
                old, new = ((medians or {}).get(name) or {}).get(workload, (100.0, 100.0))
                cells[workload] = {"word": ((verdicts or {}).get(name) or {}).get(workload, stats.NO_DIFFERENCE), "target": None, "reached": None,
                                   "old": {arm: described(old) for arm in entry["old"]}, "new": {arm: described(new) for arm in entry["new"]}}
            compare.append(cells)
        with open(os.path.join(directory, "RESULT.json"), "w", encoding="utf-8") as stream:
            json.dump({"sid": sid, "kind": "sweep", "order": data["order"], "compare": compare,
                       "arms": {name: {"failed": None, "disturbed": False, "summary": {}} for name in data["order"]}}, stream)

    @staticmethod
    def raw(path: str) -> bytes:
        with open(path, "rb") as stream:
            return stream.read()

    def candidates_of(self, sid: str) -> dict:
        return read_json(os.path.join(self.c.dir, screen.candidates_file(sid)))

    def reports(self) -> list:
        """The files of the report that are on the disk."""
        return [path for path in screen.report_files(self.c) if os.path.exists(path)]

    def refused_again(self, pattern: str, ids=("promote",), **kwargs) -> None:
        """`plan(..., again=...)` is refused with `pattern`, and nothing of it is left."""
        def state():
            series_dir, screen_dir = os.path.join(self.c.dir, "series"), os.path.join(self.c.dir, "screen")
            return (sorted(os.listdir(series_dir)) if os.path.isdir(series_dir) else [], sorted(os.listdir(screen_dir)) if os.path.isdir(screen_dir) else [], list(self.submitted))

        before = state()
        with self.assertRaisesRegex(phases.ERRORS, pattern):
            self.plan(list(ids) if ids is not None else None, **kwargs)
        self.assertEqual(state(), before)  # no series, no candidates file, no job, and the report that was there is still there


class AgainStrataBase(AgainBase):
    """strata-nemochonk's `promote`: a knob whose values are a flag in the engine's `extra_args`, with a ladder past its last value. The matrix and the launch are not the point
    here (the checks that need a real engine are patched, as for the other Strata screens)."""

    CATALOG = [PROMOTE]

    def setUp(self):
        super().setUp()
        for target, value in ((phases, ("check_arms", lambda config, specs, root, campaign: {})), (screen, ("base_row", lambda config, base, root: {"kv_type": "q4_0"})),
                              (screen, ("_planned", no_plan)), (screen, ("_launch_key", own_launch))):
            patch = mock.patch.object(target, value[0], value[1])
            patch.start()
            self.addCleanup(patch.stop)

    def base(self, **fields) -> str:
        return self.spec_file("base", engine="strata-nemochonk", **fields)

    def first_screen(self) -> dict:
        """The screen of 2026-12-19 as it ran: promote0 slower, promote8 faster by 4 %; the report is made."""
        self.plan(["promote"], base=self.base())
        self.finish_series("screen", {"promote0": {"u2": "slower", "u5": "slower"}, "promote8": {"u2": "faster", "u5": "faster"}},
                           {"promote8": {"u2": (75.5, 78.8), "u5": (104.7, 109.1)}})
        return screen.report(self.c, self.cfg)


class AgainTest(AgainStrataBase):
    def test_the_report_names_the_next_numbers_and_again_makes_them_as_a_series_of_its_own(self):
        doc = self.first_screen()
        self.assertEqual(doc["next_arms"], [{"knob": "promote", "after": "promote8", "extra_arg": "--promote", "values": [16, 32]}])
        self.assertIn("| promote | promote8 | --promote | 16, 32 |", self.md())
        first, first_candidates = self.raw(self.series_file("screen")), self.raw(os.path.join(self.c.dir, screen.CANDIDATES_FILE))
        result = self.plan(["promote"], base=self.base(), again="p")
        self.assertEqual((result["sid"], result["arms"], result["workloads"]), ("screen-p", ["base1", "promote16", "promote32", "base2"], ["u2", "u5"]))
        self.assertEqual(self.submitted[-1], ["series", "run", "t1", "screen-p"])
        again = read_json(self.series_file("screen-p"))
        self.assertEqual({arm["name"]: arm["config_patch"] for arm in again["arms"]},
                         {"base1": None, "base2": None, "promote16": {"strata_nemochonk": {"extra_args": ["--promote", "16"]}},
                          "promote32": {"strata_nemochonk": {"extra_args": ["--promote", "32"]}}})
        self.assertEqual([entry["new"] for entry in again["compare"]], [["promote16"], ["promote32"]])
        self.assertEqual(self.raw(self.series_file("screen")), first)  # the first series and its plan are as they were
        self.assertEqual(self.raw(os.path.join(self.c.dir, screen.CANDIDATES_FILE)), first_candidates)
        candidates = self.candidates_of("screen-p")
        self.assertEqual([(arm["name"], arm["knob"], arm["moved"]) for arm in candidates["arms"]], [("promote16", "promote", {}), ("promote32", "promote", {})])
        self.assertEqual((candidates["workloads"], candidates["base"], candidates["left_out"]), (["u2", "u5"], doc["base"], []))
        self.assertEqual(self.reports(), [], "the report that was made before the series is out of date: `next` says to make it again")

    def test_the_report_of_both_series_follows_the_ladder_on_until_an_end_was_tried_and_was_not_faster(self):
        self.first_screen()
        self.plan(["promote"], base=self.base(), again="p")
        self.finish_series("screen-p", {"promote16": {"u2": "faster", "u5": "no difference measured"}, "promote32": {"u2": "faster", "u5": "faster"}},
                           {"promote16": {"u2": (100.0, 104.0)}, "promote32": {"u2": (100.0, 109.0), "u5": (100.0, 108.0)}})
        doc = screen.report(self.c, self.cfg)
        self.assertEqual(doc["series"], ["screen", "screen-p"])
        self.assertEqual([arm["name"] for arm in doc["arms"]], ["promote0", "promote8", "promote16", "promote32"])
        self.assertEqual([arm["survivor"] for arm in doc["arms"]], [False, True, True, True])
        self.assertEqual(doc["next_arms"], [{"knob": "promote", "after": "promote32", "extra_arg": "--promote", "values": [64]}])  # 32 is the fastest, and the highest tried
        text = self.md()
        self.assertIn("screen-p", text)
        self.assertIn("| promote | promote32 | --promote | 64 |", text)
        self.finish_series("screen-p", {"promote16": {"u2": "faster"}, "promote32": {"u2": "no difference measured"}}, {"promote16": {"u2": (100.0, 120.0)}})
        self.assertEqual(screen.report(self.c, self.cfg)["next_arms"], [])  # 16 is the fastest of the knob now, and 32 was tried above it
        self.assertNotIn("## Next values to try", self.md())

    def test_numbers_that_were_tried_and_were_not_faster_leave_nothing_to_name(self):
        """The case of 2026-12-19: promote 16 against promote 8 made no difference (and 32 neither): 8 stays the value, and the report stops naming numbers."""
        self.first_screen()
        self.plan(["promote"], base=self.base(), again="p")
        self.finish_series("screen-p")  # promote16 and promote32: no difference measured
        doc = screen.report(self.c, self.cfg)
        self.assertEqual([(arm["name"], arm["survivor"]) for arm in doc["arms"]], [("promote0", False), ("promote8", True), ("promote16", False), ("promote32", False)])
        self.assertEqual(doc["next_arms"], [])
        self.assertEqual(self.c.next_step(), 'scripts/overgear decide t1 screen "<what you decided>"')

    def test_a_third_series_makes_the_numbers_the_two_reports_named_and_none_that_was_made(self):
        self.first_screen()
        self.plan(["promote"], base=self.base(), again="p")
        self.finish_series("screen-p", {"promote16": {"u2": "faster"}, "promote32": {"u2": "faster"}}, {"promote32": {"u2": (100.0, 110.0)}, "promote16": {"u2": (100.0, 103.0)}})
        screen.report(self.c, self.cfg)
        result = self.plan(["promote"], base=self.base(), again="q")
        self.assertEqual((result["sid"], result["arms"]), ("screen-q", ["base1", "promote64", "base2"]))  # 0, 8, 16 and 32 are not made again
        self.assertEqual(sorted(path for path in os.listdir(os.path.join(self.c.dir, "screen")) if path.startswith("CANDIDATES")),
                         ["CANDIDATES-p.json", "CANDIDATES-q.json", "CANDIDATES.json"])

    def test_the_catalog_values_that_an_earlier_series_made_are_not_made_again_and_nothing_to_make_is_a_refusal(self):
        self.plan(["promote"], base=self.base())
        self.finish_series("screen", {"promote0": {"u2": "slower"}})  # no arm is faster: the report names nothing
        self.assertEqual(screen.report(self.c, self.cfg)["next_arms"], [])
        self.refused_again(r"no knob arm to try on strata-nemochonk: promote does not apply \(every value was made in an earlier series of the screen\)", base=self.base(), again="p")

    def test_what_the_configuration_holds_is_the_base_and_makes_no_arm(self):
        """strata_nemochonk.extra_args `--promote 8` is on this machine since the adoption: `promote8` is the base. Laid over the configuration the arm would say `--promote 8 --promote 8`, which is
        not what base1 starts word for word, and the screen would have measured the base against itself."""
        self.cfg["strata_nemochonk"] = {"extra_args": ["--promote", "8"]}
        result = self.plan(["promote"], base=self.base())
        self.assertEqual((result["arms"], result["left_out"]), (["base1", "promote0", "base2"], []))
        self.finish_series("screen", {"promote0": {"u2": "slower"}})
        self.assertEqual(screen.report(self.c, self.cfg)["next_arms"], [])  # no survivor

    def test_the_report_of_a_screen_made_before_the_flag_was_adopted_names_the_same_numbers(self):
        """The real campaign: the screen ran with the engine's default 3 (promote0 slower, promote8 faster), then 8 was adopted. The ladder reads the configuration as it is when the report is
        made, and 8 is the highest of 0, 8 and the base's 8 as it was the highest of 0, 8 and 3."""
        self.first_screen()
        for held in ({}, {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}):
            with self.subTest(held=held):
                self.assertEqual(screen.report(self.c, {**self.cfg, **held})["next_arms"], [{"knob": "promote", "after": "promote8", "extra_arg": "--promote", "values": [16, 32]}])

    def test_the_report_reads_the_launcher_s_configuration_for_a_flag_ladder_when_it_is_not_given_one(self):
        self.first_screen()
        loaded = []
        with mock.patch.object(screen.firemine_config, "load", lambda: loaded.append(1) or {"strata_nemochonk": {"extra_args": ["--promote", "16"]}}):
            doc = screen.report(self.c)
        self.assertEqual(loaded, [1])
        self.assertEqual(doc["next_arms"], [])  # the base holds 16 here: 8 is not the highest number any more

    def test_the_arms_of_two_series_keep_their_own_base(self):
        self.first_screen()
        self.plan(["promote"], base=self.base(), again="p")
        self.finish_series("screen-p", medians={"promote16": {"u2": (90.0, 90.0)}})  # the base arms of the second series read 90, those of the first 75.5 and 104.7
        by_name = {arm["name"]: arm for arm in screen.report(self.c, self.cfg)["arms"]}
        self.assertEqual((by_name["promote8"]["medians"]["u2"], by_name["promote16"]["medians"]["u2"]), ({"old": 75.5, "new": 78.8}, {"old": 90.0, "new": 90.0}))

    def test_again_is_refused_without_the_knobs_it_is_for(self):
        self.first_screen()
        self.refused_again(r"--again needs --knobs", ids=None, base=self.base(), again="p")
        self.refused_again(r"--knobs names no knob", ids=(), base=self.base(), again="p")
        self.refused_again(r"'nope' is not a knob of strata-nemochonk", ids=("nope",), base=self.base(), again="p")

    def test_the_word_makes_the_name_of_a_series(self):
        self.first_screen()
        for word in ("", "Big", "a b", "a-b", "../x", "p.1"):
            with self.subTest(word=word):
                self.refused_again(r"--again names the series `screen-<word>`", base=self.base(), again=word)
        self.plan(["promote"], base=self.base(), again="p")
        self.finish_series("screen-p", {"promote32": {"u2": "faster"}}, {"promote32": {"u2": (100.0, 110.0)}})
        screen.report(self.c, self.cfg)  # 64 is named now
        self.refused_again(r"series 'screen-p' exists", base=self.base(), again="p")

    def test_again_follows_a_screen_that_was_made_and_finished_and_the_phase_that_runs(self):
        self.refused_again(r"there is no screen series to follow: scripts/overgear screen t1 --base <arm.json>", base=self.base(), again="p")
        self.plan(["promote"], base=self.base())
        self.refused_again(r"the screen series has not finished", base=self.base(), again="p")
        self.finish_series("screen", {"promote8": {"u2": "faster"}})
        screen.report(self.c, self.cfg)
        self.plan(["promote"], base=self.base(), again="p")
        self.refused_again(r"the screen series screen-p has not finished", base=self.base(), again="q")

    def test_a_decided_screen_is_reopened_first_and_the_report_of_the_series_it_made_is_what_next_and_decide_wait_for(self):
        """After `reopen`, `next` asks for the series (`--again`); once that command has put the old report away and made the series, the old report is gone and the mark of the reopening
        with it: `next` goes to the series and then to `screen-report`, and `decide` says the report is missing. They used to ask for another `screen --again` for ever (review3 I3)."""
        self.first_screen()
        self.c.decide("screen", "promote8 goes to confirm")
        self.refused_again(r"the screen is done: `scripts/overgear reopen t1 screen \"<why>\"` sets it back to running", base=self.base(), again="p")
        self.c.reopen("screen", "16 and 32 were not tried")
        self.assertEqual(self.c.next_step(), "scripts/overgear screen t1 --base <arm.json> --again <word> --knobs <knobs>")
        with self.assertRaisesRegex(campaign.CampaignError, "was reopened and its report is still the old one"):
            self.c.decide("screen", "again")
        self.plan(["promote"], base=self.base(), again="p")
        self.assertNotIn("reopened", self.c.state["phases"]["screen"])  # the old report is put away: the command that reopened the phase has done its work
        self.finish_series("screen-p")
        self.assertEqual(self.c.next_step(), "scripts/overgear screen-report t1")
        with self.assertRaisesRegex(campaign.CampaignError, r"screen has no report \(screen/SCREEN.json\): scripts/overgear screen-report t1"):
            self.c.decide("screen", "again")
        screen.report(self.c, self.cfg)
        self.assertNotIn("reopened", self.c.state["phases"]["screen"])
        self.c.decide("screen", "promote16 and promote32 no difference measured")
        self.assertEqual(self.c.state["phases"]["screen"]["status"], "done")

    def test_a_base_that_is_not_the_one_of_the_first_series_is_refused(self):
        self.first_screen()
        self.refused_again(r"the base arm is not the base of the series screen: --again judges new arms against that base", base=self.base(env={"GGML_X": "1"}), again="p")
        self.refused_again(r"the base arm is not the base of the series screen", base=self.base(config_patch={"strata_nemochonk": {"extra_args": ["--promote", "5"]}}), again="p")

    def test_again_keeps_the_workloads_of_the_first_series_unless_it_is_told_others(self):
        self.plan(["promote"], ["u2", "u5", "w4"], base=self.base())
        self.finish_series("screen", {"promote8": {"u2": "faster"}})
        screen.report(self.c, self.cfg)
        self.assertEqual(self.plan(["promote"], base=self.base(), again="p")["workloads"], ["u2", "u5", "w4"])
        self.finish_series("screen-p", {"promote32": {"u2": "faster"}}, {"promote32": {"u2": (100.0, 110.0)}})
        screen.report(self.c, self.cfg)
        self.assertEqual(self.plan(["promote"], ["u2"], base=self.base(), again="q")["workloads"], ["u2"])

    def test_the_command_takes_the_word_and_the_knobs_and_prints_the_series(self):
        self.first_screen()
        code, out, err = self.cli("screen", "t1", "--base", self.base(), "--again", "p", "--knobs", "promote", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("created series screen-p: sweep, order base1 promote16 promote32 base2\n", out)
        self.assertIn(self.series_file("screen-p"), out)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["screen", "--help"])
        self.assertIn("--again", out.getvalue())

    def test_the_command_line_a_reopened_screen_prints_is_one_the_parser_accepts(self):
        line = campaign.REOPENED_COMMAND_LINES["screen"].format(slug="t1", knobs="<knobs>").replace("<arm.json>", self.base()).replace("<word>", "p").replace("<knobs>", "promote")
        self.first_screen()
        code, out, err = self.cli(*line.split(), "--root", self.root)
        self.assertEqual((code, err), (0, ""))


class RealCampaignShapeTest(AgainStrataBase):
    """The screen of the campaign `nemochonk-nano-95b-a7b-heretic-mxfp4-moe` (2026-12-19), made again on the shipped catalog with the verdicts its real SCREEN.json has: eight arms of four knobs, the base with no
    patch, no `ladder` anywhere in its files. The catalog's chunk value of today, `chunk1024` (the launcher passes 2048 since patch 0005), is that base's own chunk and makes no arm. `promote8` was the faster of the two values of its knob and the last of the numbers tried (0, 8 and the engine's own 3), and `next_arms` was `[]`:
    promote 16 was run by hand as an A-B-B-A, and nothing said that 32 was left."""

    CATALOG = None
    ROW = {"max_context": 1048576, "kv": "q4_0", "spec": 3, "chunk": 1024, "vram_reserve_mib": 384, "gpu": 0, "kv_type": "q4_0"}  # the launcher's row of that morning
    VERDICTS = {"threads16": {}, "threads8": {}, "chunk256": {"w4": "faster"}, "chunk4096": {"u5": "slower"}, "depth5": {"u5": "slower"}, "depth1": {"u2": "slower", "u5": "slower", "w4": "faster"},
                "promote0": {"u2": "slower", "u5": "slower", "w4": "slower"}, "promote8": {"u2": "faster", "u5": "faster"}}
    MEDIANS = {"promote8": {"u2": (75.506, 78.8), "u5": (104.65, 109.1), "w4": (69.123, 69.2)}, "chunk256": {"w4": (69.123, 71.816)}}

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(screen, "base_row", lambda config, base, root: dict(self.ROW))
        patch.start()
        self.addCleanup(patch.stop)

    KNOBS = ["cpu_threads", "chunk", "mtp_depth", "promote"]  # the catalog of that morning: the knobs of patch 0003 came after it

    def screened(self) -> dict:
        self.plan(self.KNOBS, ["u2", "u5", "w4"], base=self.base())
        self.finish_series("screen", self.VERDICTS, self.MEDIANS)
        return screen.report(self.c, self.cfg)

    def test_the_real_screen_names_16_and_32_and_no_other_knob_has_a_next_number(self):
        doc = self.screened()
        self.assertEqual([arm["name"] for arm in doc["arms"]], list(self.VERDICTS))
        self.assertEqual([arm["name"] for arm in doc["arms"] if arm["survivor"]], ["chunk256", "promote8"])
        self.assertEqual(doc["next_arms"], [{"knob": "promote", "after": "promote8", "extra_arg": "--promote", "values": [16, 32]}])

    def test_with_the_value_that_was_adopted_in_the_configuration_the_same_report_names_the_same_numbers(self):
        """`strata_nemochonk.extra_args ["--promote", "8"]` has been in the launcher's configuration since the adoption: 8 is the base now, and still the highest of 0, 8 and 8."""
        self.screened()
        held = {**self.cfg, "strata_nemochonk": {"extra_args": ["--promote", "8"]}}
        self.assertEqual(screen.report(self.c, held)["next_arms"], [{"knob": "promote", "after": "promote8", "extra_arg": "--promote", "values": [16, 32]}])

    def test_the_second_series_of_that_screen_is_the_two_numbers_and_the_knobs_that_were_not_named_are_left_alone(self):
        self.screened()
        result = self.plan(["promote", "chunk"], base=self.base(), again="p")
        self.assertEqual(result["arms"], ["base1", "promote16", "promote32", "base2"])  # chunk has nothing new: its values were made, and its ladder is none
        self.assertEqual(result["not_applicable"], [{"knob": "chunk", "reason": "every value was made in an earlier series of the screen"}])
        self.assertEqual(result["workloads"], ["u2", "u5", "w4"])


class AgainLlamaTest(AgainBase):
    """The same on llama.cpp, whose arms run the exactness probe: the second series has probes of its own, judged against its own base arms."""

    LADDER = knob(id="ub", exact="rounding", numerics="kl", acts_at_fill=True, ladder={"option": "ubatch", "default": 512, "beyond": [2048]},
                  values=[{"name": "ub128", "change": {"options": {"ubatch": 128}}}, {"name": "ub1024", "change": {"options": {"ubatch": 1024}}}])
    CATALOG = [LADDER]

    def test_the_second_series_is_probed_against_its_own_base_and_the_report_says_so(self):
        self.plan(["ub"], ["u2", "w4"])
        self.finish_series("screen", {"ub1024": {"u2": "faster"}}, {"ub1024": {"u2": (100.0, 112.0)}})
        self.assertEqual(screen.report(self.c)["next_arms"], [{"knob": "ub", "after": "ub1024", "option": "ubatch", "values": [2048]}])
        result = self.plan(["ub"], again="p")
        self.assertEqual((result["sid"], result["arms"], result["workloads"]), ("screen-p", ["base1", "ub2048", "base2"], ["u2", "w4"]))
        self.assertEqual([arm["workloads"] for arm in read_json(self.series_file("screen-p"))["arms"]], [["x3", "u2", "w4"]] * 3)
        self.assertEqual(read_json(self.series_file("screen-p"))["arms"][1]["options"]["ubatch"], 2048)
        self.finish_series("screen-p", {"ub2048": {"u2": "faster"}}, {"ub2048": {"u2": (100.0, 105.0)}}, shifts={"ub2048": 3})
        doc = screen.report(self.c)
        by_name = {arm["name"]: arm for arm in doc["arms"]}
        self.assertEqual((by_name["ub1024"]["probe"], by_name["ub2048"]["probe"], by_name["ub2048"]["first_divergence"]), ("identical", "differs", 3))  # each against its own base1
        self.assertEqual((doc["base_probe"], doc["series"], doc["warnings"]), ("identical", ["screen", "screen-p"], []))
        self.assertEqual(doc["next_arms"], [])  # 2048 was tried and ub1024 is the fastest of the knob: it is not the end

    def test_a_base_probe_that_cannot_be_compared_is_a_warning_of_its_own_series(self):
        self.plan(["ub"])
        self.finish_series("screen", {"ub1024": {"u2": "faster"}}, {"ub1024": {"u2": (100.0, 112.0)}})
        screen.report(self.c)
        self.plan(["ub"], again="p")
        self.finish_series("screen-p")
        os.unlink(os.path.join(self.series_dir("screen-p"), "arms", "base2", "probe.json"))
        warnings = screen.report(self.c)["warnings"]
        self.assertEqual(warnings, ["the probes of base1 and base2 cannot be compared: no probe decides (series screen-p)"])


if __name__ == "__main__":
    unittest.main()
