"""Tests of the knob catalog (`overgear/knobs/`): what the data files must hold, which knobs apply to which base arm, the arms a knob
makes, the generated KNOBS.md and the command.

No GPU and no engine: the catalog is data, `arm_specs` makes `ArmSpec`s, and the arm checks of `overgear.arms` (`check_spec`,
`check_additions`, `_plan_launch` on the fake machine of test_arms) say whether the launcher would take them.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from firemine import classify, cli as firemine_cli, matrix
from firemine.engines import inkling, llama, strata_nemochonk, strata_q4
from firemine.registry import Registry
from overgear import arms, cli, knobs, numerics
from tests.launcher import fixtures, helpers

from .test_arms import CONTEXT, ArmsBase

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KNOBS_MD = os.path.join(REPO, "overgear", "docs", "KNOBS.md")
LLAMA = ("llama-vulkan", "llama-hip")
NEXT = ("llama-next-vulkan", "llama-next-hip")
WRITTEN = ("llama-fm-vulkan", "llama-fm-hip")  # the llama.cpp of the engines that overgear writes: the release of the second one, with other patches
# The knobs that act only through firemine's patches of the first llama.cpp (larger steps for a prompt, the draft vocabulary, the experts' read-ahead): the second one and the third have none of them.
PATCHED_ONLY = ("short_ubatch", "vocab_off", "readahead_off", "readahead_on", "short_ubatch_off")
BASE = arms.ArmSpec("base", "m1", "llama-vulkan", {"max_context": 8192}, [], {}, ["u2"])
# a row from which every shipped knob resolves: draft vocabulary, MTP drafts, experts on the CPU, an expert cache with its load mode and the room for one, the K/V type of the base, the measured steps of a prompt
ROW = {"max_context": 8192, "ubatch": 512, "spec": 1, "drafter": "mtp", "draft_vocab": "/lists/v.txt", "cpu_moe_layers": 4, "moe_cache_mib": 8000, "load_mode": "none", "kv_type": "f16",
       "cache_room_mib": 6464, "measured_steps": "1024:4096,2048:1024"}
INTAKE = {"model": {"mtp": True, "moe": True}}


def knob(**fields) -> dict:
    """A valid llama.cpp knob with `fields` laid over it."""
    found = {"id": "ub", "engines": list(LLAMA), "what": "w", "cost": "c", "exact": "rounding", "evidence": "e", "numerics": "kl",
             "requires": [], "excludes": [], "values": [{"name": "ub256", "change": {"options": {"ubatch": 256}}}], "history": "h", "source": "s"}
    found.update(fields)
    return found


def promote_change(number: int) -> dict:
    return {"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", str(number)]}}}


# A ladder of the third kind: the number after a flag of the engine's `extra_args`, as the shipped `promote` has it (`--promote N`, the engine's own default 3).
PROMOTE = knob(id="promote", engines=["strata-nemochonk"], numerics="a sentence", ladder={"extra_arg": "--promote", "default": 3, "below": [], "beyond": [16, 32, 64]},
               values=[{"name": "promote0", "change": promote_change(0)}, {"name": "promote8", "change": promote_change(8)}])
NEMOCHONK_BASE = arms.ArmSpec("base", "m1", "strata-nemochonk", {"max_context": 8192}, [], {}, ["u2"])


def read(path: str) -> str:
    with open(path, encoding="utf-8") as stream:
        return stream.read()


class ShippedCatalogTest(unittest.TestCase):
    def test_the_shipped_catalog_loads(self):
        ids = [k["id"] for k in knobs.load()]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("ub", [k["id"] for k in knobs.load("llama-vulkan")])

    def test_every_llama_cpp_engine_has_an_adapter_here_and_only_the_first_llama_cpp_has_the_knobs_of_its_patches(self):
        self.assertEqual(set(knobs.ADAPTERS), {*LLAMA, *NEXT, *WRITTEN, "strata-q4", "strata-inkling", "strata-nemochonk"})
        self.assertEqual(knobs.ENGINES, tuple(knobs.ADAPTERS))
        self.assertTrue(all(knobs.ADAPTERS[name] is llama.LlamaAdapter for name in (*LLAMA, *NEXT, *WRITTEN)), "one class serves the six engines")
        old = {k["id"] for k in knobs.load("llama-vulkan")}
        for engine in (*NEXT, *WRITTEN):
            with self.subTest(engine=engine):
                found = {k["id"] for k in knobs.load(engine)}
                self.assertEqual(found, old - set(PATCHED_ONLY))
                self.assertEqual(old & set(PATCHED_ONLY), set(PATCHED_ONLY))

    def test_a_rule_for_every_engine_names_six(self):
        """A knob of llama.cpp is of the program and not of one build of it: all but the five of firemine's own patches name the six engines, in the order of the launcher's table."""
        self.assertEqual(tuple(llama.FLAVOURS), (*LLAMA, *NEXT, *WRITTEN))
        of_llama = [found for found in knobs.load() if found["engines"][0].startswith("llama")]
        self.assertEqual([found["id"] for found in of_llama if found["engines"] == list(LLAMA)], list(PATCHED_ONLY))
        self.assertEqual([found["id"] for found in of_llama if found["engines"] == [*LLAMA, *NEXT, *WRITTEN]], [found["id"] for found in of_llama if found["id"] not in PATCHED_ONLY])

    def test_load_gives_the_knobs_of_one_engine_in_catalog_order(self):
        every = knobs.load()
        for engine in (*LLAMA, *NEXT, *WRITTEN, "strata-q4", "strata-inkling"):
            with self.subTest(engine=engine):
                found = knobs.load(engine)
                self.assertTrue(found)
                self.assertEqual(found, [k for k in every if engine in k["engines"]])
        self.assertNotIn("queue_off", [k["id"] for k in knobs.load("strata-q4")])

    def test_the_brief_s_knobs_are_there_with_the_brief_s_classes(self):
        wanted = {"ub": "rounding", "kv": "changes", "spec": "rounding", "vocab_off": "rounding", "p_min": "rounding",
                  "draft_ub": "rounding", "queue_off": "bitwise", "vk_nodes": "bitwise", "vk_mmvq": "rounding", "threads": "bitwise",
                  "moe_cpu": "rounding", "moe_cache": "rounding", "moe_nocache": "rounding", "adapt_swaps": "rounding", "pcie_direct": "bitwise",
                  "fuse_wait": "bitwise", "fuse_hits": "bitwise", "lookahead_off": "bitwise", "gdn_split_off": "bitwise",
                  "no_mmvq_rows2": "bitwise", "adapt_overlap": "changes", "spec_min_p": "rounding", "draft_conf": "rounding",
                  "prefill": "rounding", "kv_fp16": "changes", "drafter_off": "bitwise",
                  "readahead_off": "bitwise", "readahead_on": "bitwise", "short_ubatch_off": "rounding",
                  "cpu_pin": "bitwise", "poll": "bitwise", "ub_moe": "rounding", "ub_cache": "rounding", "moe_cache_hip": "rounding", "vk_xfer": "bitwise",
                  "hip_pinned_xfer": "bitwise", "short_ubatch": "rounding"}
        found = {k["id"]: k["exact"] for k in knobs.load()}
        for name, exact in wanted.items():
            self.assertEqual(found.get(name), exact, name)
        # the second `spec` of the brief's table (strata-q4's) has an id of its own: ids are unique across the files
        self.assertEqual(sorted(set(found) - set(wanted)), ["chunk", "cpu_threads", "cuda_graph", "elastic", "expert_heat", "lookup", "mtp_depth", "mtp_min_p", "promote",
                                                                  "q4_spec"])  # q4_spec is strata-q4's and those before it strata-nemochonk's

    def test_the_values_of_the_brief_s_table(self):
        values = {k["id"]: [v["name"] for v in k["values"]] for k in knobs.load()}
        self.assertEqual(values["ub"], ["ub128", "ub256", "ub1024"])
        self.assertEqual(values["spec"], ["spec0", "spec1", "spec2", "spec3"])  # one draft: what a DFlash2 start of three goes down to after two
        self.assertEqual(values["threads"], ["t12", "t14", "t15"])  # t8 was half the cores and one CCD's bandwidth: 10 of 10 arms flat
        self.assertEqual(values["moe_cpu"], ["moe_less", "moe_more"])
        self.assertEqual(values["q4_spec"], ["q4spec2", "q4spec6"])

    def test_the_strata_k_v_type_goes_through_config_patch_because_the_matrix_sizes_that_and_not_the_start_option(self):
        found = next(k for k in knobs.load() if k["id"] == "kv_fp16")
        self.assertEqual(found["values"], [{"name": "kv_fp16", "change": {"config_patch": {"strata_q4": {"kv_type": "fp16"}}}}])
        for knob_ in knobs.load():
            if knob_["engines"][0].startswith("strata"):
                for value in knob_["values"]:
                    self.assertNotIn("kv", value["change"].get("options", {}), "%s sets the option kv: a Strata arm is refused it" % value["name"])

    def test_a_strata_base_gets_the_kv_arm_unless_its_target_has_that_type_already(self):
        found = next(k for k in knobs.load() if k["id"] == "kv_fp16")
        base = arms.ArmSpec("base", "m1", "strata-q4", {"max_context": 8192}, [], {}, ["u2"])
        specs = knobs.arm_specs(base, found, {"kv_type": "q4_0"})
        self.assertEqual([(spec.name, spec.config_patch, spec.options) for spec in specs],
                         [("kv_fp16", {"strata_q4": {"kv_type": "fp16"}}, {"max_context": 8192})])
        self.assertEqual(knobs.arm_specs(base, found, {"kv_type": "fp16"}), [])  # it would be the base
        patched = dataclasses.replace(base, config_patch={"strata_q4": {"kv_type": "fp16", "spec": 3}})
        self.assertEqual([spec.config_patch for spec in knobs.arm_specs(patched, found, {"kv_type": "fp16"})], [])
        self.assertEqual([spec.config_patch for spec in knobs.arm_specs(patched, found, {"kv_type": "q4_0"})], [{"strata_q4": {"kv_type": "fp16", "spec": 3}}])

    def test_the_window_option_of_strata_q4_stays_an_option_because_the_matrix_does_not_size_it(self):
        found = next(k for k in knobs.load() if k["id"] == "q4_spec")
        self.assertEqual([value["change"] for value in found["values"]], [{"options": {"spec": 2}}, {"options": {"spec": 6}}])
        self.assertIn("firemine/matrix.py:697-698", found["history"])  # where the row takes it, and nothing else reads it
        self.assertIn("The matrix does not size the window", found["history"])

    def test_the_switches_that_could_not_test_what_their_name_says_are_not_in_the_catalog_and_the_document_says_why(self):
        """`kv_draft` needed an f16 target and every base of this machine has q4_0 (15 of 15 screens said `needs kv_f16`); `lazy_off` was the base against the base on 5 of 5 arms and, where a
        table is lazy, replaces the matrix's plan; `load_none` is the matrix's own choice with the cache; `shared_prefix` acts on a system message that no body overgear sends has."""
        present = {found["id"] for found in knobs.load()}
        for name in ("kv_draft", "lazy_off", "load_none", "shared_prefix"):
            with self.subTest(knob=name):
                self.assertNotIn(name, present)
                self.assertIn("- `%s`: " % name, knobs.markdown())
        self.assertNotIn("kv_f16", knobs.PREDICATES)  # the one knob that used it is gone
        self.assertIn("## Left out of the catalog on purpose", knobs.markdown())

    def test_every_shipped_value_that_needs_drafts_says_so(self):
        """`kv_draft` and `draft_ub` needed `mtp` and not `drafts`: a base with spec 0 made them the base against the base. Every knob of the drafts needs a base that drafts."""
        by_id = {k["id"]: k for k in knobs.load("llama-vulkan")}
        for name in ("spec", "vocab_off", "p_min", "draft_ub"):
            with self.subTest(knob=name):
                self.assertIn("drafts", by_id[name]["requires"])

    def test_vocab_off_removes_the_variable_from_the_arms_environment(self):
        found = next(k for k in knobs.load() if k["id"] == "vocab_off")
        self.assertEqual(found["values"][0]["change"], {"env": {"LLAMA_MTP_DRAFT_VOCAB_FILE": None}})
        self.assertEqual((found["requires"], found["excludes"]), (["draft_vocab", "drafts"], ["dflash2"]))  # a base with no drafts has no vocabulary to take out

    def test_the_readahead_knobs_switch_the_option_and_are_bitwise_because_no_value_changes(self):
        by_id = {k["id"]: k for k in knobs.load()}
        for name, value, option in (("readahead_off", "readahead_off", False), ("readahead_on", "readahead_on", True)):
            found = by_id[name]
            self.assertEqual(found["engines"], list(LLAMA), name)
            self.assertEqual(found["values"], [{"name": value, "change": {"options": {"expert_readahead": option}}}], name)
            self.assertEqual(found["exact"], "bitwise", name)  # the exactness probe must say identical: the hint moves when pages are read
            self.assertTrue(found["numerics"].startswith("not asked: a bitwise class is decided by the exactness probe"), name)
            self.assertIn("no value changes", found["numerics"], name)
            self.assertIn("ds41-iq1s", found["history"], name)  # the measurement that adopted it
        self.assertEqual((by_id["readahead_off"]["requires"], by_id["readahead_off"]["excludes"]), (["readahead"], []))
        self.assertEqual((by_id["readahead_on"]["requires"], by_id["readahead_on"]["excludes"]), (["experts_on_cpu"], ["readahead"]))

    def test_the_larger_steps_of_a_prompt_can_be_turned_off_where_the_matrix_gives_them(self):
        found = {k["id"]: k for k in knobs.load()}["short_ubatch_off"]
        self.assertEqual((found["engines"], found["requires"], found["exact"]), (list(LLAMA), ["short_ubatch"], "rounding"))
        self.assertIn("`short_ubatch` measures with `kl`", found["numerics"])  # its steps are the narrower ones: no prompt of the gate tells them from the base's
        self.assertEqual(found["values"], [{"name": "short_ubatch_off", "change": {"options": {"short_ubatch": ""}}}])

    def test_strata_q4_knobs_say_kl(self):
        """The engine teacher-forces itself (`overgear.numerics`), so every strata-q4 knob that may change the answers says `kl`, whatever its change; a bitwise one is
        claimed and not probed, and says what checks the claim. strata-inkling's engine has no STRATA_FOLLOW."""
        seen = set()
        for found in knobs.load():
            seen.update(found["engines"])
            if found["engines"] == ["strata-q4"] and found["exact"] != "bitwise":
                self.assertEqual(found["numerics"], "kl", found["id"])
            elif found["engines"] == ["strata-q4"]:
                self.assertTrue(found["numerics"].startswith("not asked: a bitwise class is claimed, not probed"), found["id"])
                self.assertIn("`overgear numerics`", found["numerics"], found["id"])
            elif found["engines"] == ["strata-inkling"]:
                self.assertEqual(found["numerics"], "numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW", found["id"])
        self.assertTrue({"strata-q4", "strata-inkling"} <= seen)
        self.assertEqual(sorted(k["id"] for k in knobs.load() if k["engines"] == ["strata-q4"] and k["numerics"] == "kl"),
                         ["adapt_overlap", "adapt_swaps", "draft_conf", "kv_fp16", "prefill", "q4_spec", "spec_min_p"])

    def test_strata_knobs_put_engine_flags_and_engine_variables_in_the_config_patch_and_server_variables_in_the_arm_env(self):
        """`extra_argv` reaches upstream's Python server, so no Strata knob has it. The engine's variables are in `config_patch` (the engine's
        environment); a variable that the server itself reads would be in the arm's `env` (`STRATA_INKLING_SHARED_PREFIX` was the one, with the knob `shared_prefix`, which is gone)."""
        server_variables = {}
        for found in knobs.load():
            if not found["engines"][0].startswith("strata"):
                continue
            for value in found["values"]:
                with self.subTest(knob=found["id"], value=value["name"]):
                    self.assertTrue(set(value["change"]) <= {"options", "config_patch", "env"}, value["change"])
                    if "env" in value["change"]:
                        server_variables[found["id"]] = value["change"]["env"]
        self.assertEqual(server_variables, {})

    def test_the_kl_gate_is_named_for_what_the_reference_tool_can_express_and_for_what_strata_q4_changes(self):
        llama = {"ub", "short_ubatch", "kv", "vk_mmvq", "moe_cpu", "ub_moe", "ub_cache", "moe_cache", "moe_nocache", "moe_cache_hip"}  # the expert cache is judged since ref_tool takes its two options
        strata_q4 = {"adapt_swaps", "adapt_overlap", "q4_spec", "spec_min_p", "draft_conf", "prefill", "kv_fp16"}
        self.assertEqual({k["id"] for k in knobs.load() if k["numerics"] == "kl"}, llama | strata_q4)

    def test_every_value_of_the_shipped_catalog_passes_the_arm_checks(self):
        """The arms a knob makes are accepted by what an arm may add: the names, the env, the patch and the flag tables. The base has an f16
        K/V type, which a draft K/V flag needs; the engine flags of Strata are checked against REFUSED_STRATA_FLAGS here."""
        checked = 0
        for found in knobs.load():
            for engine in found["engines"]:
                base = arms.ArmSpec("base", "m1", engine, {"max_context": 8192}, [], {}, ["u2"])
                specs = knobs.arm_specs(base, found, ROW)
                self.assertTrue(specs, "%s on %s makes no arm" % (found["id"], engine))
                for spec in specs:
                    with self.subTest(knob=found["id"], value=spec.name, engine=engine):
                        arms.check_spec(spec)
                        arms.check_additions(spec, {}, "f16")
                        checked += 1
        self.assertGreater(checked, 50)

    def test_every_option_key_a_knob_sets_is_an_option_of_the_adapter_of_its_engine(self):
        adapters = {**dict.fromkeys((*LLAMA, *NEXT, *WRITTEN), llama.LlamaAdapter), "strata-q4": strata_q4.StrataQ4Adapter, "strata-inkling": inkling.InklingAdapter,
                    "strata-nemochonk": strata_nemochonk.StrataNemochonkAdapter}
        for found in knobs.load():
            for engine in found["engines"]:
                for value in found["values"]:
                    for key in value["change"].get("options", {}):
                        self.assertIn(key, adapters[engine].OPTIONS, "%s of %s on %s" % (key, found["id"], engine))

    def test_the_options_of_every_value_are_accepted_by_the_adapter_of_its_engine(self):
        """The kind of each value too: a number where the adapter wants a number, a name of a K/V type or a drafter it knows."""
        adapters = {"strata-q4": object.__new__(strata_q4.StrataQ4Adapter), "strata-inkling": object.__new__(inkling.InklingAdapter),
                    "strata-nemochonk": object.__new__(strata_nemochonk.StrataNemochonkAdapter)}
        for engine in LLAMA:  # the adapters llama.cpp's engines have in the launcher: the pinned pair carries the patches, the second does not; `moe_cache` is the second's
            adapters[engine] = llama.LlamaAdapter(engine, "/bin/llama-server", moe_cache=True)  # (the first pair's refusal of the cache options is its own test)
        for engine in NEXT:
            adapters[engine] = llama.LlamaAdapter(engine, "/bin/llama-server", patched=False, defer_to=LLAMA, moe_cache=True)
        for engine in WRITTEN:
            adapters[engine] = llama.LlamaAdapter(engine, "/bin/llama-server", patched=False, moe_cache=True)
        for found in knobs.load():
            for engine in found["engines"]:
                base = arms.ArmSpec("base", "m1", engine, {"max_context": 8192}, [], {}, ["u2"])
                for spec in knobs.arm_specs(base, found, ROW):
                    with self.subTest(knob=found["id"], value=spec.name, engine=engine):
                        adapters[engine].check_options(spec.options)  # raises ValueError for a bad one

    def test_no_value_writes_a_flag_that_a_start_option_sets(self):
        """The 09 report: `mcache1024`, `t12` and `dub128` wrote `--moe-cache-mib`, `-t` and `--spec-draft-n-ubatch` in `extra_argv`, which comes after the adapter's own flags: on a Nano row
        that plans 8000 MiB of cache `mcache1024` shrank it to 1024 and was reported as the cache, and on the pair whose adapter refuses `moe_cache_mib` the flag started one anyway."""
        for found in knobs.load():
            for value in found["values"]:
                change = value["change"]
                sections = [section.get("extra_args", []) for section in (change.get("config_patch", {}).get("llama") or {}).values()]
                for word in list(change.get("extra_argv", [])) + [word for words in sections for word in words]:
                    with self.subTest(knob=found["id"], value=value["name"], word=word):
                        self.assertNotIn(arms._spelling(word), knobs.OPTION_FLAGS, "write the option, not the flag")

    def test_the_catalogs_table_of_option_flags_is_the_one_that_an_arm_file_is_refused_by(self):
        """One authority: the flags a start option sets are `arms.OPTION_FLAGS`, which `arms.REFUSED_LLAMA_FLAGS` holds, so a catalog value and an arm file are refused the same words."""
        self.assertIs(knobs.OPTION_FLAGS, arms.OPTION_FLAGS)
        self.assertTrue(set(knobs.OPTION_FLAGS) <= set(arms.REFUSED_LLAMA_FLAGS))

    def test_every_flag_of_the_table_is_the_flag_the_adapter_writes_for_its_option(self):
        """`OPTION_FLAGS` is the catalog's copy of what `LlamaAdapter.build_launch` writes: each option it names is an option of the adapter and each of its flags is on the command line
        the adapter makes for that option."""
        adapter = llama.LlamaAdapter("llama-next-hip", "/bin/llama-server", moe_cache=True)
        for flag, option in knobs.OPTION_FLAGS.items():
            self.assertIn(option, adapter.OPTIONS, flag)
        values = {"max_context": 4096, "ubatch": 256, "gpu_layers": 7, "cpu_moe_layers": 3, "no_repack": True, "spec": 2, "drafter": "mtp", "moe_cache_mib": 100,
                  "moe_cache_cpu_share": 0.5, "load_mode": "none", "threads": 8, "draft_ubatch": 64}
        model = {"id": "m", "path": "/m.gguf", "descriptor": {}}
        adapter.draft_model = lambda descriptor, kind: ({"path": "/d.gguf"}, None)  # the experts of a drafter are those of a file
        argv = adapter.build_launch(model, values, 18000).argv + adapter.build_launch(model, {"max_context": 4096, "spec": 2, "drafter": "dspark", "draft_cpu_moe": True}, 18000).argv
        for option, flags in {option: [flag for flag, name in knobs.OPTION_FLAGS.items() if name == option] for option in set(knobs.OPTION_FLAGS.values())}.items():
            if option in ("drafter",):  # `-md` is a drafter's file, which no option names
                continue
            with self.subTest(option=option):
                self.assertTrue(any(flag in argv for flag in flags), "%s: none of %s is on %s" % (option, flags, argv))

    def test_the_expert_cache_options_of_the_catalog_are_the_ones_numerics_maps_to_ref_tool(self):
        """A knob may say `kl` for an option only if `numerics.ref_args` hands it to `ref_tool`: the two options of the cache, the ubatch and the layers on the CPU. The load mode only
        says where host weights live, so it is not mapped (and must not be compared: see the report of the wave). The larger steps of a short context are a variable of the arm's launch, which the tool's own
        library reads (`numerics.tool_env`)."""
        mapped = set(numerics._MAPPED)
        for option in knobs._KL_OPTIONS:
            if option in ("load_mode", "short_ubatch"):
                continue
            with self.subTest(option=option):
                self.assertTrue(mapped & {flag for flag, name in knobs.OPTION_FLAGS.items() if name == option}, option)

    def test_the_expert_cache_knobs_are_rounding_and_the_kl_gate_judges_them(self):
        """The 09 report: `moe_cache` said `KL does not apply` while it moves every host expert from the CPU to the GPU, so a survivor was adopted on speed alone. `ref_tool` takes
        `--moe-cache-mib` and `--moe-cache-cpu-share` now."""
        by_id = {k["id"]: k for k in knobs.load("llama-next-hip")}
        for name in ("moe_cache", "moe_nocache", "moe_cache_hip"):
            with self.subTest(knob=name):
                self.assertEqual((by_id[name]["exact"], by_id[name]["numerics"]), ("rounding", "kl"))
                self.assertTrue(all(knobs._kl_expressible(value["change"]) for value in by_id[name]["values"]))
        self.assertIn("src/llama-moe-cache.cpp:185-186", by_id["moe_cache"]["evidence"])  # why: every expert of a cached layer is computed on the device

    def test_a_build_without_the_flag_refuses_the_cache_values_in_words_and_one_with_it_takes_them(self):
        """`moe_cache_mib` is an option, so the adapter refuses it on a build whose server does not take the flag: the screen leaves the value out with these words, and a raw flag in `extra_argv` could not be
        refused. A build that has the flag takes the option, whether the matrix plans a cache for it or not."""
        found = next(k for k in knobs.load() if k["id"] == "moe_cache")
        with tempfile.TemporaryDirectory() as build:
            server = os.path.join(build, "llama-server")
            with open(server, "wb") as stream:
                stream.write(b"\x7fELF --moe-cache-mib\0")
            for engine in LLAMA:
                for spec in knobs.arm_specs(dataclasses.replace(BASE, engine=engine), found, {"cpu_moe_layers": 4, "cache_room_mib": 6464}):
                    with self.subTest(engine=engine, value=spec.name):
                        with self.assertRaisesRegex(ValueError, "moe_cache_mib is the expert cache's, which %s does not have" % engine):
                            llama.LlamaAdapter(engine, "/bin/llama-server").check_options(spec.options)
                        self.assertEqual(llama.LlamaAdapter(engine, server).check_options(spec.options), spec.options)
                        self.assertEqual(llama.LlamaAdapter(engine, "/bin/llama-server", moe_cache=True).check_options(spec.options), spec.options)

    def test_the_depth_arms_of_nemochonk_are_the_depths_their_names_say(self):
        """`depth5` and `depth1` were the base's `spec` plus 2 and minus 2, so a base with 2 drafts made `depth5` a depth of 4."""
        found = next(k for k in knobs.load("strata-nemochonk") if k["id"] == "mtp_depth")
        for spec in (1, 2, 3, 4):
            base = arms.ArmSpec("base", "m1", "strata-nemochonk", {"max_context": 8192, "spec": spec}, [], {}, ["u2"])
            made = {s.name: s.options["spec"] for s in knobs.arm_specs(base, found, {"spec": spec})}
            self.assertEqual(made, {name: depth for name, depth in (("depth5", 5), ("depth1", 1)) if depth != spec}, spec)

    def test_the_pcie_direct_knob_says_what_numerics_does_with_the_pair_it_cannot_judge(self):
        """`overgear numerics` refuses an arm that differs from the base in `--pcie-mode` alone at the reproducible mode's `--pcie-frac 0` (`numerics.check_pcie_mode`), so the sentence
        that the screen prints for the knob says that, and the way out (the same non-zero share on both sides), and does not say that the check "cannot fail"."""
        found = next(k for k in knobs.load("strata-q4") if k["id"] == "pcie_direct")
        text = " ".join(found["numerics"].split())
        self.assertNotIn("cannot fail", text)
        self.assertIn("`overgear numerics` refuses such a pair before anything runs", text)
        self.assertIn("the same `--pcie-frac 0.15` in the `extra_args` of their `config_patch`", text)

    def test_knobs_md_is_the_generated_text(self):
        self.assertEqual(read(KNOBS_MD), knobs.markdown(), "regenerate it: scripts/overgear knobs --markdown > overgear/docs/KNOBS.md")


class ValidateTest(unittest.TestCase):
    def refused(self, found: dict, pattern: str):
        with self.assertRaisesRegex(knobs.KnobError, pattern):
            knobs.validate(found)

    def test_a_valid_knob_passes(self):
        self.assertIsNone(knobs.validate(knob()))

    def test_validate_refuses_an_unknown_class_predicate_or_strata_extra_argv(self):
        with self.subTest("class"):
            self.refused(knob(exact="exactish"), r"knob 'ub': exact 'exactish' is not one of bitwise, rounding, changes")
        with self.subTest("predicate"):
            self.refused(knob(requires=["gpu_is_fast"]), r"knob 'ub': requires 'gpu_is_fast' is not a predicate \(.*mtp")
        with self.subTest("strata extra_argv"):
            self.refused(knob(id="adapt", engines=["strata-q4"], exact="rounding", numerics="kl",
                              values=[{"name": "swaps24", "change": {"extra_argv": ["--adapt-swaps", "24"]}}]),
                         r"knob 'adapt': value 'swaps24': extra_argv reaches the Strata server, not the engine: use config_patch")

    def test_every_field_is_needed_and_no_other_is_allowed(self):
        for name in ("id", "engines", "what", "cost", "exact", "evidence", "numerics", "requires", "excludes", "values", "history", "source"):
            found = knob()
            del found[name]
            with self.subTest(missing=name):
                self.refused(found, "missing field %s" % name)
        self.refused(knob(extra=1), "knob 'ub': unknown field extra")

    def test_acts_at_fill_is_an_optional_boolean_and_absent_means_false(self):
        """A knob that acts at a filled context (K/V type, micro-batch, prefill): the recipe leaves a value of it out only when it was judged on w4 or cc."""
        knobs.validate(knob())
        knobs.validate(knob(acts_at_fill=True))
        knobs.validate(knob(acts_at_fill=False))
        for bad in ("yes", 1, 0, None, [], {}):
            with self.subTest(bad=bad):
                self.refused(knob(acts_at_fill=bad), "knob 'ub': acts_at_fill must be true or false")

    def test_the_knobs_that_act_at_a_filled_context_are_the_k_v_type_the_micro_batches_and_the_prefill_chunk(self):
        acts = {found["id"] for found in knobs.load() if found.get("acts_at_fill")}
        self.assertEqual(acts, {"ub", "short_ubatch", "short_ubatch_off", "kv", "draft_ub", "prefill", "kv_fp16", "ub_moe", "ub_cache", "chunk"})
        for found in knobs.load():
            with self.subTest(knob=found["id"]):
                if found.get("acts_at_fill"):
                    self.assertIn("acts at a filled context", found["cost"], "the reason is in the description of the knob")
                else:
                    self.assertNotIn("acts at a filled context", found["cost"])

    def test_depends_on_ram_is_an_optional_boolean(self):
        knobs.validate(knob(depends_on_ram=True))
        knobs.validate(knob(depends_on_ram=False))
        for bad in ("yes", 1, None, [], {}):
            with self.subTest(bad=bad):
                self.refused(knob(depends_on_ram=bad), "knob 'ub': depends_on_ram must be true or false")

    def test_a_knob_that_needs_the_experts_on_the_cpu_or_their_read_ahead_has_to_say_it_depends_on_them(self):
        for needs in (["experts_on_cpu"], ["readahead"], ["vulkan", "experts_on_cpu"]):
            with self.subTest(needs=needs):
                self.refused(knob(requires=needs), "depends_on_ram")
                knobs.validate(knob(requires=needs, depends_on_ram=True))

    def test_the_knobs_that_depend_on_the_experts_the_host_holds_are_the_threads_the_experts_on_the_cpu_and_the_cache(self):
        found = {k["id"] for k in knobs.load() if k.get("depends_on_ram")}
        self.assertEqual(found, {"threads", "moe_cpu", "readahead_off", "readahead_on", "short_ubatch_off", "moe_cache", "moe_nocache", "cpu_pin", "poll", "ub_moe", "ub_cache", "moe_cache_hip", "cpu_threads", "promote",
                                 "elastic", "expert_heat"})
        for k in knobs.load():
            with self.subTest(knob=k["id"]):
                if k.get("depends_on_ram"):
                    self.assertIn("It depends on the experts the host holds", k["cost"], "the reason is in the description of the knob")
                else:
                    self.assertNotIn("It depends on the experts the host holds", k["cost"])
                    self.assertFalse(set(k["requires"]) & {"experts_on_cpu", "readahead"})

    def test_the_texts_are_not_empty_and_the_engines_are_known(self):
        for name in ("what", "cost", "evidence", "numerics", "history", "source"):
            with self.subTest(name=name):
                self.refused(knob(**{name: " "}), "knob 'ub': %s must be a non-empty string" % name)
        self.refused(knob(engines=[]), "engines must be a non-empty list")
        self.refused(knob(engines=["strata"]), "engine 'strata' is not one of")  # no catalog for the engine without a model
        self.refused(knob(engines=["llama-vulkan", "strata-q4"]), "one family")

    def test_a_value_name_is_an_arm_name_and_not_a_name_of_the_screen(self):
        for name in ("", ".hidden", "a b", "a/b", "ub+1", "base", "base1", "base2"):
            with self.subTest(name=name):
                self.refused(knob(values=[{"name": name, "change": {"options": {"ubatch": 256}}}]), re.escape("value %r is not an arm name" % name))

    def test_the_class_decides_whether_numerics_can_be_kl(self):
        self.assertIsNone(knobs.validate(knob(exact="changes")))
        self.refused(knob(exact="bitwise"), "numerics 'kl' is for a rounding or changes knob")
        self.refused(knob(values=[{"name": "kvdq8", "change": {"extra_argv": ["-ctkd", "q8_0"]}}]), "the reference tool cannot express")
        self.refused(knob(values=[{"name": "mc", "change": {"options": {"gpu_layers": 3}}}]), "the reference tool cannot express")
        self.refused(knob(values=[{"name": "t", "change": {"options": {"threads": 12}}}]), "the reference tool cannot express")  # a thread count is not scored: bitwise knobs only

    def test_what_the_reference_tool_can_express_may_be_kl(self):
        for change in ({"options": {"ubatch": 256}}, {"options": {"cpu_moe_layers": {"row_delta": 1}}}, {"env": {"GGML_VK_FORCE_MMVQ": "1"}},
                       {"options": {"moe_cache_mib": 1024}}, {"options": {"moe_cache_mib": 0}}, {"options": {"moe_cache_cpu_share": 0.5, "load_mode": "none"}},
                       {"extra_argv": ["-fa", "off"]}, {"config_patch": {"llama": {"<engine>": {"kv_type": "q8_0"}}}},
                       {"config_patch": {"llama": {"<engine>": {"env": {"X": "1"}}}}}):
            with self.subTest(change=change):
                self.assertIsNone(knobs.validate(knob(values=[{"name": "v", "change": change}])))

    def test_kl_is_for_any_change_of_strata_q4_because_the_engine_follows_the_base_itself_and_for_none_of_strata_inkling(self):
        """The reference tool of llama.cpp expresses a few options only; strata-q4's engine takes any change an arm may make (an option the tool has no flag for, an env)."""
        change = {"config_patch": {"strata_q4": {"extra_args": ["--spec-min-p", "0.3"], "env": {"STRATA_X": "1"}}}, "options": {"spec": 3}}
        self.assertIsNone(knobs.validate(knob(engines=["strata-q4"], values=[{"name": "v", "change": change}])))
        self.refused(knob(engines=["strata-inkling"], values=[{"name": "v", "change": {"options": {"drafter": "off"}}}]),
                     "numerics 'kl' is built for strata-q4 only: strata-inkling's engine has no STRATA_FOLLOW")
        self.refused(knob(engines=["strata-q4"], exact="bitwise", values=[{"name": "v", "change": change}]), "numerics 'kl' is for a rounding or changes knob")

    def test_a_sentence_is_enough_for_numerics_that_are_not_kl(self):
        self.assertIsNone(knobs.validate(knob(exact="bitwise", numerics="the exactness probe decides: a bitwise class asks for no KL")))

    def test_an_option_the_adapter_does_not_have_is_refused_and_so_is_a_value_of_another_kind(self):
        self.refused(knob(values=[{"name": "v", "change": {"options": {"ubach": 256}}}]), "option 'ubach' is not an option of llama-vulkan")
        self.refused(knob(engines=["strata-q4"], exact="rounding", numerics="kl",
                          values=[{"name": "v", "change": {"options": {"ubatch": 256}}}]), "option 'ubatch' is not an option of strata-q4")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"ubatch": "big"}}}]), "option 'ubatch' must be a whole number")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"ubatch": True}}}]), "option 'ubatch' must be a whole number")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"draft_vocab": 3}}}]), "option 'draft_vocab' must be a string")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"expert_readahead": "false"}}}]), "option 'expert_readahead' must be true or false")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"expert_readahead": 0}}}]), "option 'expert_readahead' must be true or false")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"expert_readahead": None}}}]), "option 'expert_readahead' must be true or false")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"moe_cache_cpu_share": "0.9"}}}]), "option 'moe_cache_cpu_share' must be a number")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"moe_cache_cpu_share": True}}}]), "option 'moe_cache_cpu_share' must be a number")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"moe_cache_cpu_share": {"row_delta": 1}}}}]), "row_delta is for a whole-number option")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"draft_vocab": {"row_delta": 1}}}}]), "row_delta is for a whole-number option")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"ubatch": {"row_delta": "1"}}}}]), "row_delta must be a whole number")
        self.assertIsNone(knobs.validate(knob(numerics="a sentence", values=[{"name": "v", "change": {"options": {"short_ubatch": {"row": "measured_steps"}}}}])))
        self.assertIsNone(knobs.validate(knob(numerics="a sentence", values=[{"name": "v", "change": {"options": {"moe_cache_mib": {"row": "cache_room_mib"}}}}])))
        for bad in ({"moe_cache_cpu_share": {"row": "measured_steps"}}, {"expert_readahead": {"row": "measured_steps"}}, {"short_ubatch": {"row": 3}}):
            self.refused(knob(values=[{"name": "v", "change": {"options": bad}}]), "row names a key of the base row, for an option of text or a whole number")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"short_ubatch": {"row": "a", "row_delta": 1}}}}]), r'an object must be \{"row_delta": n\} or \{"row": key\}')

    def test_a_change_holds_only_options_extra_argv_env_and_config_patch(self):
        self.refused(knob(values=[{"name": "v", "change": {}}]), "value 'v': change is empty")
        self.refused(knob(values=[{"name": "v", "change": {"options": {"ubatch": 1}, "argv": []}}]), "value 'v': unknown key argv of change")
        self.refused(knob(values=[{"name": "v", "change": {"extra_argv": [1]}}]), "extra_argv must be a list of strings")
        self.refused(knob(values=[{"name": "v", "change": {"env": {"A": 1}}}]), "env must map names to strings or null")

    def test_a_catalog_patch_has_no_null_because_the_merge_would_drop_it(self):
        self.refused(knob(values=[{"name": "v", "change": {"config_patch": {"llama": {"<engine>": {"env": {"A": None}}}}}}]),
                     "config_patch holds a null")

    def test_the_engine_placeholder_is_for_the_llama_engines_under_llama(self):
        patch = {"llama": {"<engine>": {"kv_type": "q8_0"}}}
        self.assertIsNone(knobs.validate(knob(exact="changes", values=[{"name": "v", "change": {"config_patch": patch}}])))
        self.refused(knob(engines=["strata-q4"], exact="changes", numerics="kl",
                          values=[{"name": "v", "change": {"config_patch": {"strata_q4": {"<engine>": {}}}}}]), "<engine> stands for")

    def test_a_strata_knob_may_have_an_arm_env_for_a_variable_the_server_reads_but_not_extra_argv(self):
        strata = dict(engines=["strata-inkling"], numerics="numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW")
        self.assertIsNone(knobs.validate(knob(values=[{"name": "v", "change": {"env": {"STRATA_X": "1"}}}], **strata)))
        self.refused(knob(values=[{"name": "v", "change": {"env": {"STRATA_X": 1}}}], **strata), "env must map names to strings or null")
        self.refused(knob(values=[{"name": "v", "change": {"extra_argv": ["--x"]}}], **strata),
                     "extra_argv reaches the Strata server, not the engine: use config_patch")


class OptionFlagsAndFieldsTest(unittest.TestCase):
    """What the catalog refuses of a value (a flag that an option sets) and the two fields that say what a knob can show (`memory_lever`, `ladder`)."""

    def refused(self, found: dict, pattern: str):
        with self.assertRaisesRegex(knobs.KnobError, pattern):
            knobs.validate(found)

    def test_a_flag_that_a_start_option_sets_is_refused_in_extra_argv_and_in_the_engines_own_extra_args(self):
        for flag, option in knobs.OPTION_FLAGS.items():
            with self.subTest(flag=flag):
                self.refused(knob(values=[{"name": "v", "change": {"extra_argv": [flag, "1"]}}], numerics="a sentence", exact="bitwise"), "%s is the start option %s" % (re.escape(flag), option))
        patch = {"config_patch": {"llama": {"<engine>": {"extra_args": ["--threads=8"]}}}}
        self.refused(knob(values=[{"name": "v", "change": patch}], numerics="a sentence", exact="bitwise"), "--threads=8 is the start option threads")
        self.refused(knob(values=[{"name": "v", "change": {"extra_argv": ["--ubatch_size", "128"]}}], numerics="a sentence", exact="bitwise"), "is the start option ubatch")  # llama.cpp reads _ as -
        for words in (["--poll", "0"], ["-Cr", "0-15", "--cpu-strict", "1"], ["-lzm", "off"], ["--spec-draft-p-min", "0.5"]):  # no option has these: the flag stays the way
            self.assertIsNone(knobs.validate(knob(values=[{"name": "v", "change": {"extra_argv": words}}], numerics="a sentence", exact="bitwise")), words)

    def test_the_flags_of_a_strata_engine_are_not_the_llama_options(self):
        change = {"config_patch": {"strata_q4": {"extra_args": ["-t", "4"]}}}
        self.assertIsNone(knobs.validate(knob(engines=["strata-q4"], values=[{"name": "v", "change": change}])))

    def test_memory_lever_is_an_optional_boolean(self):
        knobs.validate(knob(memory_lever=True))
        knobs.validate(knob(memory_lever=False))
        for bad in ("yes", 1, None, [], {}):
            with self.subTest(bad=bad):
                self.refused(knob(memory_lever=bad), "knob 'ub': memory_lever must be true or false")

    def test_a_ladder_names_a_number_every_value_sets_and_the_values_past_its_ends(self):
        values = [{"name": "s0", "change": {"options": {"spec": 0}}}, {"name": "s3", "change": {"options": {"spec": 3}}}]
        knobs.validate(knob(values=values, numerics="a sentence", ladder={"option": "spec", "beyond": [4, 5]}))
        knobs.validate(knob(values=values, numerics="a sentence", ladder={"option": "spec", "default": 1, "below": [1], "beyond": [4]}))
        env = [{"name": "n50", "change": {"env": {"N": "50"}}}, {"name": "n200", "change": {"env": {"N": "200"}}}]
        knobs.validate(knob(values=env, exact="bitwise", numerics="not asked", ladder={"env": "N", "default": 100, "below": [25]}))
        for bad, pattern in (({"option": "spec"}, "ladder must be an object"), ({"beyond": [4]}, "ladder must be an object"), ({"option": "spec", "env": "N", "beyond": [4]}, "ladder must be an object"),
                             ({"option": "spec", "beyond": [4], "x": 1}, "ladder must be an object"), ({"option": "spec", "beyond": []}, "ladder names no number past either end"),
                             ({"option": "spec", "below": [], "beyond": []}, "ladder names no number past either end"),
                             ({"option": "spec", "beyond": [4, 0]}, "ladder beyond must be positive whole numbers"),
                             ({"option": "spec", "beyond": [True]}, "ladder beyond must be positive whole numbers"), ({"option": "spec", "beyond": [4], "default": 0}, "ladder default"),
                             ({"option": "draft_vocab", "beyond": [4]}, "is not a whole-number option of llama-vulkan"), ({"option": "ubatch", "beyond": [2048]}, "value 's0' does not set the ladder's option ubatch"),
                             ({"env": "M", "beyond": [4]}, "does not set the ladder's env M")):
            with self.subTest(bad=bad):
                self.refused(knob(values=values, numerics="a sentence", ladder=bad), pattern)
        rowdelta = [{"name": "more", "change": {"options": {"spec": {"row_delta": 1}}}}]
        self.refused(knob(values=rowdelta, numerics="a sentence", ladder={"option": "spec", "beyond": [4]}), "does not set the ladder's option spec to a whole number")  # a relative value has no place on the line


    def test_the_values_of_a_ladder_differ_in_its_number_alone(self):
        """The arm of a number that no value sets is made of the knob's own change: two values that set other things besides would be two such arms."""
        def values(*changes):
            return [{"name": "v%d" % number, "change": change} for number, change in enumerate(changes)]

        def words(*given):
            return {"config_patch": {"strata_nemochonk": {"extra_args": list(given)}}}

        self.assertIsNone(knobs.validate(dict(PROMOTE, values=values(words("--x", "1", "--promote", "4"), words("--x", "1", "--promote", "8")))))
        self.refused(dict(PROMOTE, values=values(words("--promote", "4"), words("--x", "1", "--promote", "8"))), "values 'v0' and 'v1' differ in more than the ladder's extra_arg --promote: ")
        self.refused(knob(values=values({"options": {"spec": 2}}, {"options": {"spec": 3, "ubatch": 256}}), numerics="a sentence", ladder={"option": "spec", "beyond": [4]}),
                     "values 'v0' and 'v1' differ in more than the ladder's option spec")
        self.refused(knob(values=values({"env": {"N": "1"}}, {"env": {"N": "2"}, "extra_argv": ["--y"]}), numerics="a sentence", ladder={"env": "N", "beyond": [4]}),
                     "values 'v0' and 'v1' differ in more than the ladder's env N")

    def test_a_side_with_nothing_past_it_may_be_empty_when_the_other_names_numbers(self):
        values = [{"name": "s0", "change": {"options": {"spec": 0}}}, {"name": "s3", "change": {"options": {"spec": 3}}}]
        self.assertIsNone(knobs.validate(knob(values=values, numerics="a sentence", ladder={"option": "spec", "below": [], "beyond": [4]})))

    def test_a_flag_ladder_names_a_flag_that_every_value_sets_to_a_whole_number_in_the_engines_extra_args(self):
        self.assertIsNone(knobs.validate(PROMOTE))
        other = {"config_patch": {"strata_nemochonk": {"extra_args": ["--other", "5"]}}}
        word = {"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "auto"]}}}
        elsewhere = {"config_patch": {"strata_q4": {"extra_args": ["--promote", "8"]}}}
        for ladder, values, pattern in (
                ({"extra_arg": "promote", "beyond": [16]}, None, "ladder extra_arg must be a flag"),
                ({"extra_arg": "", "beyond": [16]}, None, "ladder extra_arg must be a flag"),
                ({"extra_arg": "--promote", "option": "spec", "beyond": [16]}, None, "ladder must be an object"),
                ({"extra_arg": "--promote", "beyond": [16], "x": 1}, None, "ladder must be an object"),
                ({"extra_arg": "--promote", "below": [], "beyond": []}, None, "ladder names no number past either end"),
                ({"extra_arg": "--other", "beyond": [16]}, None, "value 'promote0' does not set the ladder's extra_arg --other to a whole number"),
                ({"extra_arg": "--promote", "beyond": [16]}, [{"name": "p1", "change": other}], "value 'p1' does not set the ladder's extra_arg --promote to a whole number"),
                ({"extra_arg": "--promote", "beyond": [16]}, [{"name": "p1", "change": word}], "value 'p1' does not set the ladder's extra_arg --promote to a whole number"),
                ({"extra_arg": "--promote", "beyond": [16]}, [{"name": "p1", "change": elsewhere}], "value 'p1' does not set the ladder's extra_arg --promote to a whole number"),
                ({"extra_arg": "--promote", "beyond": [16]}, [{"name": "p1", "change": {"options": {"spec": 1}}}], "value 'p1' does not set the ladder's extra_arg --promote")):
            with self.subTest(ladder=ladder):
                self.refused(dict(PROMOTE, ladder=ladder, **({"values": values} if values else {})), pattern)

    def test_a_flag_ladder_is_for_the_one_strata_engine_whose_section_of_the_configuration_holds_the_flag(self):
        llama = knob(values=[{"name": "p1", "change": {"config_patch": {"llama": {"<engine>": {"extra_args": ["--promote", "1"]}}}}}], numerics="a sentence",
                     ladder={"extra_arg": "--promote", "beyond": [16]})
        self.refused(llama, "an extra_arg ladder is for one Strata engine")
        two = dict(PROMOTE, engines=["strata-nemochonk", "strata-q4"])
        self.refused(two, "an extra_arg ladder is for one Strata engine")

    def test_a_number_a_ladder_names_is_the_arm_of_that_number_and_clashes_with_no_other_name(self):
        clash = dict(PROMOTE, values=[{"name": "promote16", "change": promote_change(8)}])
        self.refused(clash, "ladder number 16 would be the arm 'promote16', which is a value of the knob that sets 8")
        same = dict(PROMOTE, values=[{"name": "promote16", "change": promote_change(16)}])
        self.assertIsNone(knobs.validate(same))  # the catalog has the number already: the ladder skips it
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="knobs-"))
        path = os.path.join(directory, "f.json")

        def read(*found):
            with open(path, "w", encoding="utf-8") as stream:
                json.dump({"knobs": list(found)}, stream)
            return knobs.read_files([path])

        same_engine = knob(id="other", engines=["strata-nemochonk"], numerics="a sentence", values=[{"name": "promote16", "change": {"options": {"cpu_threads": 16}}}])
        for order in ((PROMOTE, same_engine), (same_engine, PROMOTE)):  # the later of the two is named, the earlier is the first of the pair
            with self.assertRaisesRegex(knobs.KnobError, r"f.json: value name 'promote16' is in two places: knob '%s' and knob '%s'" % tuple(found["id"] for found in order)):
                read(*order)
        another_engine = knob(id="other", values=[{"name": "promote16", "change": {"options": {"ubatch": 16}}}])  # llama.cpp is never screened with the Strata engine
        self.assertEqual(sorted(read(PROMOTE, another_engine)), ["f.json"])


class LoadAcrossFilesTest(unittest.TestCase):
    def files(self, *catalogs: dict) -> list:
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="knobs-"))
        paths = []
        for index, catalog in enumerate(catalogs):
            paths.append(os.path.join(directory, "f%d.json" % index))
            with open(paths[-1], "w", encoding="utf-8") as stream:
                json.dump(catalog, stream)
        return paths

    def test_an_id_or_a_value_name_used_twice_across_files_is_refused(self):
        other = knob(values=[{"name": "ub512", "change": {"options": {"ubatch": 512}}}])
        with self.assertRaisesRegex(knobs.KnobError, r"knob id 'ub' is in two places: f0.json and f1.json"):
            knobs.read_files(self.files({"knobs": [knob()]}, {"knobs": [other]}))
        same_name = knob(id="ub2")
        with self.assertRaisesRegex(knobs.KnobError, r"value name 'ub256' is in two places: knob 'ub' and knob 'ub2'"):
            knobs.read_files(self.files({"knobs": [knob(), same_name]}))

    def test_a_file_that_is_not_a_catalog_is_refused(self):
        for catalog, pattern in (([], "must be an object"), ({}, "needs a list under 'knobs'"), ({"knobs": [], "x": 1}, "unknown key x"),
                                 ({"knobs": ["ub"]}, "is not an object")):
            with self.subTest(catalog=catalog), self.assertRaisesRegex(knobs.KnobError, pattern):
                knobs.read_files(self.files(catalog))

    def test_a_file_that_is_not_json_is_refused_with_its_name(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="knobs-"))
        path = os.path.join(directory, "bad.json")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("{")
        with self.assertRaisesRegex(knobs.KnobError, "bad.json: not JSON"):
            knobs.read_files([path])


class PredicateTest(unittest.TestCase):
    def test_every_predicate_has_a_sentence_and_the_names_of_the_brief_are_there(self):
        self.assertEqual(set(knobs.PREDICATES), set(knobs.PREDICATE_TEXT))
        for name in ("mtp", "moe", "experts_on_cpu", "dflash2", "drafts", "draft_vocab", "resident", "arena", "vulkan", "hip", "cache", "pinned",
                     "readahead", "short_ubatch"):
            self.assertIn(name, knobs.PREDICATES)

    def test_the_predicates_read_the_intake_and_the_row(self):
        def holds(name: str, intake: dict, row: dict) -> bool:
            return knobs.PREDICATES[name](intake, row)

        for name, true, false in (
                ("mtp", ({"model": {"mtp": True}}, {}), ({"model": {"mtp": False}}, {})),
                ("moe", ({"model": {"moe": True}}, {}), ({"model": {"moe": False}}, {})),
                ("experts_on_cpu", ({}, {"cpu_moe_layers": 2}), ({}, {"cpu_moe_layers": 0})),
                ("dflash2", ({}, {"drafter": "dflash2"}), ({}, {"drafter": "mtp"})),
                ("dflash2", ({}, {"drafter": "dspark"}), ({}, {"drafter": None})),
                ("drafts", ({}, {"spec": 3}), ({}, {"spec": 0})),
                ("draft_vocab", ({}, {"draft_vocab": "/v.txt"}), ({}, {"draft_vocab": None})),
                ("readahead", ({}, {"expert_readahead": True}), ({}, {"expert_readahead": False})),
                ("short_ubatch", ({}, {"short_ubatch": "2048:180224"}), ({}, {"short_ubatch": ""})),
                ("resident", ({}, {"resident_experts": True}), ({}, {"resident_experts": None})),
                ("arena", ({}, {"resident_experts": None}), ({}, {"resident_experts": True})),
                ("vulkan", ({}, {"engine": "llama-vulkan"}), ({}, {"engine": "llama-hip"})),
                ("hip", ({}, {"engine": "llama-hip"}), ({}, {"engine": "llama-vulkan"})),
                ("vulkan", ({}, {"engine": "llama-next-vulkan"}), ({}, {"engine": "llama-next-hip"})),
                ("hip", ({}, {"engine": "llama-next-hip"}), ({}, {"engine": "llama-next-vulkan"})),
                ("vulkan", ({}, {"engine": "llama-vulkan"}), ({}, {"engine": "strata-q4"})),
                ("hip", ({}, {"engine": "llama-hip"}), ({}, {"engine": "strata"})),
                ("cache", ({}, {"moe_cache_mib": 8000}), ({}, {"moe_cache_mib": 0})),
                ("pinned", ({}, {"load_mode": "none"}), ({}, {"load_mode": "mmap"})),
                ("kv_f16_only", ({}, {"kv_f16_only": True}), ({}, {"kv_f16_only": False})),
                ("steps_unused", ({}, {"measured_steps": "1024:4096"}), ({}, {"measured_steps": "1024:4096", "short_ubatch": "1024:4096"})),
                ("steps_unused", ({}, {"measured_steps": "1024:4096", "short_ubatch": None}), ({}, {"measured_steps": ""}))):
            with self.subTest(name=name):
                self.assertTrue(holds(name, *true))
                self.assertFalse(holds(name, *false))

    def test_a_row_that_lacks_the_key_does_not_hold(self):
        for name in ("experts_on_cpu", "dflash2", "drafts", "draft_vocab", "resident", "cache", "pinned", "vulkan", "hip", "mtp", "moe", "readahead", "short_ubatch", "kv_f16_only", "steps_unused"):
            with self.subTest(name=name):
                self.assertFalse(knobs.PREDICATES[name]({}, {}))
        self.assertTrue(knobs.PREDICATES["arena"]({}, {}))  # a row without the resident mode is the arena's


class ApplicableTest(unittest.TestCase):
    KV_DRAFT = knob(id="kv_draft", requires=["mtp", "drafts"], excludes=["dflash2"], exact="rounding", numerics="the target verifies the drafts",
                    values=[{"name": "kvd_q8", "change": {"options": {"draft_ubatch": 128}}}])

    def test_applicable_says_why_not(self):
        self.assertEqual(knobs.applicable(self.KV_DRAFT, "llama-vulkan", {"model": {"mtp": False}}, {}), "needs mtp")

    def test_it_says_why_for_each_requirement_and_exclusion_in_order(self):
        intake = {"model": {"mtp": True}}
        self.assertEqual(knobs.applicable(self.KV_DRAFT, "llama-vulkan", intake, {"spec": 0}), "needs drafts")
        self.assertEqual(knobs.applicable(self.KV_DRAFT, "llama-vulkan", intake, {"spec": 2, "drafter": "dflash2"}), "not with dflash2")
        self.assertIsNone(knobs.applicable(self.KV_DRAFT, "llama-vulkan", intake, {"spec": 2, "drafter": "mtp"}))

    def test_a_knob_of_other_engines_says_so(self):
        self.assertEqual(knobs.applicable(knob(engines=["llama-vulkan"]), "llama-hip", {}, {}), "not for llama-hip (it is for llama-vulkan)")

    def test_the_vulkan_knobs_are_for_vulkan_and_say_it_on_hip(self):
        queue = next(k for k in knobs.load() if k["id"] == "queue_off")
        self.assertIsNone(knobs.applicable(queue, "llama-vulkan", {}, {}))
        self.assertEqual(knobs.applicable(queue, "llama-hip", {}, {}), "needs vulkan")

    def test_the_vulkan_knobs_of_the_other_llama_cpps_follow_their_backend_and_the_patch_knobs_are_not_for_them(self):
        queue = next(k for k in knobs.load() if k["id"] == "queue_off")
        for vulkan, hip in (NEXT, WRITTEN):
            self.assertIsNone(knobs.applicable(queue, vulkan, {}, {}))
            self.assertEqual(knobs.applicable(queue, hip, {}, {}), "needs vulkan")
        for name in PATCHED_ONLY:
            found = next(k for k in knobs.load() if k["id"] == name)
            for engine in (*NEXT, *WRITTEN):
                self.assertEqual(knobs.applicable(found, engine, {}, {"draft_vocab": "/v.txt", "cpu_moe_layers": 4, "expert_readahead": True}),
                                 "not for %s (it is for llama-vulkan, llama-hip)" % engine, name)

    def test_the_row_is_not_changed_by_the_check(self):
        row = {"spec": 2}
        knobs.applicable(self.KV_DRAFT, "llama-vulkan", {"model": {"mtp": True}}, row)
        self.assertEqual(row, {"spec": 2})

    def test_the_shipped_requirements_of_strata_q4(self):
        by_id = {k["id"]: k for k in knobs.load("strata-q4")}
        resident, arena = {"resident_experts": True}, {"resident_experts": None}
        self.assertIsNone(knobs.applicable(by_id["adapt_swaps"], "strata-q4", {}, resident))
        self.assertEqual(knobs.applicable(by_id["adapt_swaps"], "strata-q4", {}, arena), "needs resident")
        self.assertIsNone(knobs.applicable(by_id["adapt_overlap"], "strata-q4", {}, arena))
        self.assertEqual(knobs.applicable(by_id["adapt_overlap"], "strata-q4", {}, resident), "needs arena")
        self.assertEqual(knobs.applicable(by_id["spec_min_p"], "strata-q4", {}, {"drafter": "dflash2"}), "not with dflash2")
        self.assertEqual(knobs.applicable(by_id["draft_conf"], "strata-q4", {}, {"drafter": "mtp"}), "needs dflash2")

    def test_the_shipped_requirements_of_llama(self):
        by_id = {k["id"]: k for k in knobs.load("llama-vulkan")}
        self.assertEqual(knobs.applicable(by_id["moe_cpu"], "llama-vulkan", {}, {"cpu_moe_layers": 0}), "needs experts_on_cpu")
        self.assertEqual(knobs.applicable(by_id["spec"], "llama-vulkan", {}, {"spec": 0}), "needs drafts")
        self.assertEqual(knobs.applicable(by_id["vocab_off"], "llama-vulkan", {}, {"spec": 1}), "needs draft_vocab")
        self.assertIsNone(knobs.applicable(by_id["ub"], "llama-vulkan", {}, {}))
        self.assertEqual(knobs.applicable(by_id["short_ubatch"], "llama-vulkan", {}, {"measured_steps": None}), "needs steps_unused")  # nobody measured them, or none fits
        self.assertIsNone(knobs.applicable(by_id["short_ubatch"], "llama-vulkan", {}, {"measured_steps": "1024:4096"}))
        self.assertEqual(knobs.applicable(by_id["draft_ub"], "llama-vulkan", {"model": {"mtp": True}}, {"drafter": "dflash2", "spec": 2}), "not with dflash2")
        self.assertEqual(knobs.applicable(by_id["draft_ub"], "llama-vulkan", {"model": {"mtp": True}}, {"spec": 0}), "needs drafts")  # no drafts, no draft context: the arm was the base
        self.assertEqual(knobs.applicable(by_id["vocab_off"], "llama-vulkan", {}, {"spec": 0, "draft_vocab": "/v.txt"}), "needs drafts")
        self.assertEqual(knobs.applicable(by_id["threads"], "llama-vulkan", {}, {"cpu_moe_layers": None}), "needs experts_on_cpu")  # 10 of 10 arms were flat on models whole on the card
        # the cache: a base that has one is tried without it, a base that has none is tried with one, and the CPU share is for the pinned load of a HIP cache
        cache = {"cpu_moe_layers": 31, "moe_cache_mib": 8000, "load_mode": "none", "moe_cache_cpu_share": 0.9}
        self.assertEqual(knobs.applicable(by_id["moe_cpu"], "llama-next-hip", {}, cache), "not with cache")  # the cache plan keeps every block of the trunk on the host: one layer more is the MTP block's
        self.assertIsNone(knobs.applicable(by_id["moe_cpu"], "llama-next-hip", {}, {"cpu_moe_layers": 31}))
        self.assertEqual(knobs.applicable(by_id["moe_cache"], "llama-next-hip", {}, {**cache, "cache_room_mib": 6464}), "not with cache")
        self.assertIsNone(knobs.applicable(by_id["moe_cache"], "llama-next-hip", {}, {"cpu_moe_layers": 31, "cache_room_mib": 6464}))
        self.assertEqual(knobs.applicable(by_id["moe_cache"], "llama-next-hip", {}, {"cpu_moe_layers": 31, "cache_room_mib": None}), "needs cache_room")  # a cache of no use
        self.assertIsNone(knobs.applicable(by_id["moe_nocache"], "llama-next-hip", {}, cache))
        self.assertEqual(knobs.applicable(by_id["moe_nocache"], "llama-next-hip", {}, {"cpu_moe_layers": 31}), "needs cache")
        self.assertIsNone(knobs.applicable(by_id["moe_cache_hip"], "llama-next-hip", {}, cache))
        # a larger batch is paid for with layers on the host when the plan has no cache and with cache when it has one
        self.assertIsNone(knobs.applicable(by_id["ub_moe"], "llama-next-hip", {}, {"cpu_moe_layers": 31}))
        self.assertEqual(knobs.applicable(by_id["ub_moe"], "llama-next-hip", {}, cache), "not with cache")  # layers past the plan's every trunk block are no layers of experts
        self.assertIsNone(knobs.applicable(by_id["ub_cache"], "llama-next-hip", {}, cache))
        self.assertEqual(knobs.applicable(by_id["ub_cache"], "llama-next-hip", {}, {"cpu_moe_layers": 31}), "needs cache")
        self.assertEqual(knobs.applicable(by_id["moe_cache_hip"], "llama-next-vulkan", {}, cache), "needs hip")
        self.assertEqual(knobs.applicable(by_id["moe_cache_hip"], "llama-next-hip", {}, {**cache, "load_mode": "mmap"}), "needs pinned")
        self.assertEqual(knobs.applicable(by_id["moe_cache_hip"], "llama-next-hip", {}, {"cpu_moe_layers": 31}), "needs cache")

    def test_the_readahead_knobs_apply_to_a_base_with_the_option_or_to_one_with_experts_on_the_cpu_without_it(self):
        by_id = {k["id"]: k for k in knobs.load("llama-vulkan")}
        off, on = by_id["readahead_off"], by_id["readahead_on"]
        # a disk-backed row: the matrix gave it the option, so only the off arm is a change
        disk = {"cpu_moe_layers": 36, "expert_readahead": True}
        self.assertIsNone(knobs.applicable(off, "llama-vulkan", {}, disk))
        self.assertEqual(knobs.applicable(on, "llama-vulkan", {}, disk), "not with readahead")
        # experts on the CPU that the RAM holds: no option, so only the on arm is a change
        held = {"cpu_moe_layers": 4}
        self.assertEqual(knobs.applicable(off, "llama-vulkan", {}, held), "needs readahead")
        self.assertIsNone(knobs.applicable(on, "llama-vulkan", {}, held))
        # an explicit false is no read-ahead either
        self.assertEqual(knobs.applicable(off, "llama-vulkan", {}, {"cpu_moe_layers": 4, "expert_readahead": False}), "needs readahead")
        # no experts on the CPU (every layer on the card): nothing is read from a map, the hint has no use
        card = {"cpu_moe_layers": None}
        self.assertEqual(knobs.applicable(off, "llama-vulkan", {}, card), "needs readahead")
        self.assertEqual(knobs.applicable(on, "llama-vulkan", {}, card), "needs experts_on_cpu")
        self.assertEqual(knobs.applicable(on, "llama-vulkan", {}, {"cpu_moe_layers": 0}), "needs experts_on_cpu")
        # both llama.cpp engines, not Strata
        self.assertIsNone(knobs.applicable(off, "llama-hip", {}, disk))
        self.assertEqual(knobs.applicable(off, "strata-q4", {}, disk), "not for strata-q4 (it is for llama-vulkan, llama-hip)")


class PlannedPlacementTest(ArmsBase):
    """What the matrix computed to fit and an arm must not undo is the matrix's own answer: `knobs.placement_problem` is gone, and the arms of the catalog are planned for the `-ub`
    and the layers that they ask for (`adapter.plan_request`, `App.decide`), on a model of Qwen4-35B-A3B's shape (41 layers, 256 experts, an indexer) at 131,072 tokens, on a card
    where the plan keeps the experts of two layers on the host at `-ub 128`. A row that cannot hold what an arm asks for says so with the gate `host_layers`."""

    VRAM_MIB = 21456
    OPTIONS = {"max_context": 131072, "spec": 1}

    def setUp(self):
        super().setUp()
        self.moe = classify.classify(fixtures.qwen4_gguf(self.work, stem="moe"))
        Registry(os.path.join(self.work, "data")).add(self.moe)
        self.app = firemine_cli.local_app(self.config(self.fake_llama()))
        self.hardware = fixtures.fake_hardware(vram_mib=self.VRAM_MIB)

    def arm(self, name: str = "a1", **options) -> arms.ArmSpec:
        return arms.ArmSpec(name, self.moe["id"], "llama-vulkan", {**self.OPTIONS, **options}, [], {}, ["u2"])

    def row(self, spec: arms.ArmSpec, memory: bool = False) -> dict:
        return arms.check_arm(self.app, spec, self.hardware, memory)[3]

    def made(self, knob_id: str) -> dict:
        base = self.arm("base")
        found = next(k for k in knobs.load("llama-vulkan") if k["id"] == knob_id)
        return {spec.name: spec for spec in knobs.arm_specs(base, found, self.row(base)["config"])}

    def refusal(self, row: dict) -> str | None:
        return next((g["message"] for g in row["gates"] if g["code"] == "host_layers" and not g["ok"]), None)

    def test_the_plan_for_the_base_is_the_one_the_arms_are_judged_against(self):
        config = self.row(self.arm("base"))["config"]
        self.assertEqual((config["cpu_moe_layers"], config["ubatch"]), (2, 128))

    def test_one_layer_fewer_than_the_plan_is_refused_with_its_count_and_one_more_is_the_plan_with_a_layer_more(self):
        """The 09 report: `moe_less` is the row's count minus one, and the count is the fewest first layers whose real sizes make the rest fit, so N-1 is more than usable."""
        made = self.made("moe_cpu")
        self.assertEqual({name: spec.options["cpu_moe_layers"] for name, spec in made.items()}, {"moe_less": 1, "moe_more": 3})
        less, more = self.row(made["moe_less"]), self.row(made["moe_more"])
        self.assertEqual((less["eligible"], more["eligible"]), (False, True))
        self.assertRegex(self.refusal(less), r"--n-cpu-moe 1 keeps the experts of 1 layer on the host and the plan needs at least 2")
        self.assertIn("HIP does not spill into system memory", self.refusal(less))
        self.assertEqual(more["config"]["cpu_moe_layers"], 3)
        with self.assertRaisesRegex(arms.ArmError, "llama-vulkan cannot run .*--n-cpu-moe 1 keeps .* at least 2"):  # the hold refuses it too, with the same words
            self.row(made["moe_less"], memory=True)
        # a base arm that asks for more layers than the plan makes `moe_less` the plan's own count, which fits
        asks_more = self.arm("base", cpu_moe_layers=3)
        found = next(k for k in knobs.load("llama-vulkan") if k["id"] == "moe_cpu")
        fits = {spec.name: self.row(spec) for spec in knobs.arm_specs(asks_more, found, self.row(asks_more)["config"])}
        self.assertEqual({name: row["eligible"] for name, row in fits.items()}, {"moe_less": True, "moe_more": True})

    def test_the_pairs_of_ub_moe_carry_the_layers_that_the_plan_needs_for_their_ubatch(self):
        """`ub1024p2` is `-ub 1024` with two layers more: the plan's own count for -ub 1024 is 4 here, so 4 pays for it, and `ub2048p6` has 8 against the 7 that -ub 2048 needs."""
        made = self.made("ub_moe")
        self.assertEqual({name: (spec.options["ubatch"], spec.options["cpu_moe_layers"]) for name, spec in made.items()}, {"ub1024p2": (1024, 4), "ub2048p6": (2048, 8)})
        for name, needed in (("ub1024p2", 4), ("ub2048p6", 7)):
            alone = self.row(self.arm(ubatch=made[name].options["ubatch"]))  # the plan for the batch, with the layers left to it
            self.assertEqual((alone["config"]["cpu_moe_layers"], alone["config"]["ubatch"]), (needed, made[name].options["ubatch"]), name)
            row = self.row(made[name])
            self.assertEqual((row["eligible"], row["config"]["cpu_moe_layers"]), (True, made[name].options["cpu_moe_layers"]), name)
            short = self.row(self.arm(ubatch=made[name].options["ubatch"], cpu_moe_layers=needed - 1))  # one layer fewer than the batch needs
            self.assertEqual(short["eligible"], False, name)
            self.assertRegex(self.refusal(short), r"at least %d: .* at -ub %d" % (needed, made[name].options["ubatch"]), name)

    def test_the_arms_of_the_shipped_knobs_name_options_that_the_launcher_plans(self):
        """Every option of the catalog's llama values that decides how much of the card a start takes is one that `plan_request` forwards to the matrix, so that the row of an arm is
        made for it and not for the base's: the `-ub`, the layers on the host, the cache and the load mode."""
        adapter = llama.LlamaAdapter("llama-next-hip", "/bin/llama-server", moe_cache=True)
        memory = ("ubatch", "cpu_moe_layers", "moe_cache_mib", "load_mode")
        seen = set()
        for found in knobs.load("llama-next-hip"):
            for value in found["values"]:
                for key in value["change"].get("options", {}):
                    if key in memory:
                        seen.add(key)
                        self.assertIn(key, adapter.plan_request({key: 7}), (found["id"], key))
        self.assertEqual(seen, {"ubatch", "cpu_moe_layers", "moe_cache_mib"})  # the knobs of the placement: ub, ub_moe, ub_cache, moe_cpu, moe_cache


class LadderTest(unittest.TestCase):
    """`knobs.ladder_number` and `knobs.ladder_next`: the number an arm runs along a knob's ladder, and the next values when the fastest arm of a knob is at an end of the numbers tried."""

    def knob(self, name: str) -> dict:
        return next(k for k in knobs.load() if k["id"] == name)

    def tried(self, found: dict, row: dict | None = None, env: dict | None = None, config: dict | None = None, patch: dict | None = None, engine: str = "llama-vulkan") -> tuple:
        """What the screen reads: the number of each arm that the knob makes on a base with `row`, `env`, `config` and `patch`, by the arm's name, and the base's."""
        base = arms.ArmSpec("base", "m1", engine, {"max_context": 8192}, [], dict(env or {}), ["u2"], config_patch=patch)
        made = {spec.name: knobs.ladder_number(found, dataclasses.asdict(spec), row or {}, config) for spec in knobs.arm_specs(base, found, row or {}, config)}
        return made, knobs.ladder_number(found, dataclasses.asdict(base), row or {}, config)

    def next(self, found: dict, best: str, count: int = 2, **base) -> list:
        made, base_number = self.tried(found, **base)
        return knobs.ladder_next(found, [*made.values(), base_number], made.get(best), count) if best in made else []

    def test_the_fastest_spec_at_the_last_value_names_the_two_after_it(self):
        """qwen3-5-4b-mtp-q8-0: `spec3` +34.3 % on u5 and the last of 0, 1, 2, 3 (the base has 1): the gain was still rising."""
        self.assertEqual(self.next(self.knob("spec"), "spec3", row={"spec": 1}), [4, 5])

    def test_a_best_that_is_not_at_an_end_names_nothing(self):
        self.assertEqual(self.next(self.knob("spec"), "spec2", row={"spec": 1}), [])
        self.assertEqual(self.next(self.knob("spec"), "spec0", row={"spec": 1}), [])  # 0 is the lowest, but this ladder has nothing below
        self.assertEqual(self.next(self.knob("spec"), "spec3", row={"spec": 5}), [])  # the base has 5: spec3 is not the end

    def test_the_base_counts_in_the_numbers_tried(self):
        threads = self.knob("threads")
        self.assertEqual(self.next(threads, "t15", row={"threads": None}), [])  # the default 16 is above 15
        self.assertEqual(self.next(threads, "t12", row={"threads": 14}), [10, 8])  # 12 is the lowest of 12, 14, 15 and the base's 14: the nearest first
        self.assertEqual(self.next(threads, "t12", count=1, row={"threads": 16}), [10])

    def test_a_variable_ladder_reads_the_arm_file_s_env_and_the_default(self):
        nodes = self.knob("vk_nodes")
        self.assertEqual(self.next(nodes, "nodes50"), [25])  # 50 is under the default 100 and the 200 tried
        self.assertEqual(self.next(nodes, "nodes200"), [400])
        self.assertEqual(self.next(nodes, "nodes50", env={"GGML_VK_MAX_NODES_PER_SUBMIT": "25"}), [])  # the base has 25: 50 is not the end

    def test_a_knob_without_a_ladder_or_a_number_that_was_not_tried_names_nothing(self):
        self.assertEqual(knobs.ladder_next(self.knob("kv"), [0, 1], 1), [])
        self.assertEqual(knobs.ladder_next(self.knob("spec"), [0, 1, 2, 3], 9), [])  # the fastest is a number that no arm ran

    def test_a_ladder_with_nothing_beyond_the_numbers_tried_names_nothing(self):
        found = knob(values=[{"name": "s5", "change": {"options": {"spec": 5}}}], ladder={"option": "spec", "beyond": [4, 5]})
        self.assertEqual(self.next(found, "s5", row={"spec": 1}), [])

    def test_a_flag_ladder_reads_the_last_value_of_the_flag(self):
        """`strata_nemochonk.extra_args ["--promote", "8"]` is what the launcher holds on this machine since the adoption of 2026-12-19: the arm adds its own `--promote`, the engine
        takes the last of a repeated option, and the ladder reads that one."""
        def arm(patch=None):
            return {"engine": "strata-nemochonk", "options": {}, "env": {}, "config_patch": patch}

        def words(*given):
            return {"strata_nemochonk": {"extra_args": list(given)}}

        self.assertEqual(knobs.ladder_number(PROMOTE, arm(words("--promote", "8")), {}, words("--promote", "3")), 8)  # the configured 3, then the arm's 8
        self.assertEqual(knobs.ladder_number(PROMOTE, arm(), {}, words("--promote", "3")), 3)  # the arm adds none: the configuration's
        self.assertEqual(knobs.ladder_number(PROMOTE, arm(), {}, words("--promote", "8", "-x")), 8)
        self.assertEqual(knobs.ladder_number(PROMOTE, arm(words("--promote", "8")), {}, words("--promote", "16")), 8)  # a configuration that holds 16 and an arm that adds 8: 8
        self.assertEqual(knobs.ladder_number(PROMOTE, arm(words("--promote", "0")), {}, words("--promote", "8")), 0)
        self.assertEqual(knobs.ladder_number(PROMOTE, arm(), {}, {}), 3)  # the flag is nowhere: the knob's default
        self.assertEqual(knobs.ladder_number(PROMOTE, arm(), {}, None), 3)
        self.assertIsNone(knobs.ladder_number(PROMOTE, arm(), {}, words("--promote", "auto")))  # the flag is there and names no number
        self.assertIsNone(knobs.ladder_number(PROMOTE, arm(), {}, words("-x", "--promote")))

    def test_the_next_values_past_the_fastest_end(self):
        self.assertEqual(knobs.ladder_next(PROMOTE, [0, 3, 8], 8), [16, 32])  # the real screen of 2026-12-19: promote 8 was the fastest and the highest tried
        self.assertEqual(knobs.ladder_next(PROMOTE, [0, 3, 8, 16, 32], 32), [64])  # the numbers that were tried are not named again
        self.assertEqual(knobs.ladder_next(PROMOTE, [0, 3, 8, 16, 32], 16), [])  # 16 was tried and is not the end any more
        self.assertEqual(knobs.ladder_next(PROMOTE, [0, 3, 8], 3), [])
        self.assertEqual(knobs.ladder_next(PROMOTE, [0, 3, 8], 0), [])  # the lowest, and this ladder has nothing below
        self.assertEqual(knobs.ladder_next(PROMOTE, [0, 3, 8], 8, count=1), [16])

    def test_the_numbers_of_the_arms_of_a_flag_ladder_and_the_base_s(self):
        def words(*given):
            return {"strata_nemochonk": {"extra_args": list(given)}}

        self.assertEqual(self.tried(PROMOTE, config=words("--promote", "8"), engine="strata-nemochonk"), ({"promote0": 0}, 8))  # promote8 is what the base runs: no arm
        self.assertEqual(self.tried(PROMOTE, engine="strata-nemochonk"), ({"promote0": 0, "promote8": 8}, 3))
        self.assertEqual(self.tried(PROMOTE, config=words("--promote", "8"), patch=words("--promote", "16"), engine="strata-nemochonk"),
                         ({"promote0": 0, "promote8": 8}, 16))  # the base arm's own patch is laid over the configuration's
        self.assertEqual(self.next(PROMOTE, "promote8", config=words("--promote", "3"), engine="strata-nemochonk"), [16, 32])

    def test_the_shipped_ladders(self):
        ladders = {k["id"]: k["ladder"] for k in knobs.load() if "ladder" in k}
        self.assertEqual(ladders, {"ub": {"option": "ubatch", "default": 512, "beyond": [2048]}, "spec": {"option": "spec", "beyond": [4, 5]},
                                   "threads": {"option": "threads", "default": 16, "below": [8, 10]},
                                   "vk_nodes": {"env": "GGML_VK_MAX_NODES_PER_SUBMIT", "default": 100, "below": [25], "beyond": [400]},
                                   "promote": {"extra_arg": "--promote", "default": 3, "below": [], "beyond": [16, 32, 64]},
                                   "expert_heat": {"extra_arg": "--expert-heat", "below": [64]}, "elastic": {"extra_arg": "--kv-init", "below": [16384], "beyond": [65536, 131072]}})

    def test_the_nano_chunk_has_the_1024_value_and_the_heat_and_the_kv_init_have_their_ladders_as_arms(self):
        """The knobs of strata-nemochonk that the by-hand campaign found worth a try: the half-lives of the expert heat (64, 128, 256 and 512 rows) and the first context of
        an elastic start. The ladder's numbers that no value sets are arms all the same, named by the knob and the number (`ladder_value`). The chunk of 2048 is the
        launcher's own since patch 0005, so the knob's value is the earlier default, 1024."""
        found = {knob["id"]: knob for knob in knobs.load() if "strata-nemochonk" in knob["engines"]}
        self.assertEqual([value["name"] for value in found["chunk"]["values"]], ["chunk256", "chunk1024", "chunk4096"])
        self.assertEqual(found["chunk"]["values"][1]["change"], {"options": {"chunk": 1024}})
        self.assertEqual([value["name"] for value in found["expert_heat"]["values"]], ["heat128", "heat256", "heat512"])
        self.assertEqual([name for _, name in knobs._ladder_names(found["expert_heat"])], ["expert_heat64"])
        self.assertEqual([name for _, name in knobs._ladder_names(found["elastic"])], ["elastic16384", "elastic65536", "elastic131072"])
        for knob in ("chunk", "expert_heat", "elastic"):
            self.assertEqual(found[knob]["exact"], "rounding")  # the class of each is what it was: the same model computed in another order or place

    def test_every_value_of_the_nano_chunk_is_an_arm_against_the_launchers_row(self):
        """The base of a screen runs the chunk the launcher passes (`strata_nemochonk_chunk_tokens`): a value of the knob that sets that chunk would be the base again and makes no arm."""
        found = next(k for k in knobs.load("strata-nemochonk") if k["id"] == "chunk")
        row = {"max_context": 1048576, "kv": "q4_0", "spec": 3, "chunk": matrix.COST_CONSTANTS["strata_nemochonk_chunk_tokens"][0], "vram_reserve_mib": 384, "gpu": 0}
        self.assertEqual([spec.name for spec in knobs.arm_specs(NEMOCHONK_BASE, found, row)], [value["name"] for value in found["values"]])

    def test_the_shipped_promote_knob_follows_its_flag_past_the_end_of_its_list(self):
        found = next(k for k in knobs.load("strata-nemochonk") if k["id"] == "promote")
        self.assertEqual([value["name"] for value in found["values"]], ["promote0", "promote8"])  # 16 and 32 are the ladder's: `screen --again` makes them
        self.assertEqual(knobs.ladder_next(found, [0, 3, 8], 8), [16, 32])

    def test_one_draft_is_an_arm_beside_a_start_of_three_and_not_beside_a_start_of_one(self):
        """The launcher starts a DFlash2 drafter with 3 drafts and an MTP head with 1. No arm of the knob drafted one, so that `spec2` could be the fastest with 0 the lowest number tried."""
        found = self.knob("spec")
        self.assertEqual(self.tried(found, row={"spec": 3, "drafter": "dflash2"}), ({"spec0": 0, "spec1": 1, "spec2": 2}, 3))
        self.assertEqual(self.tried(found, row={"spec": 1, "drafter": "mtp"}), ({"spec0": 0, "spec2": 2, "spec3": 3}, 1))

    def test_a_number_of_the_ladder_keeps_what_the_knobs_values_set_beside_it(self):
        """`--kv-init` is read only with `--elastic 1`: over a base without it, `--kv-init 65536` alone was the base against itself, and the recipe could learn that 65536 gives nothing."""
        found = self.knob("elastic")
        self.assertEqual(knobs.ladder_value(found, 65536, "strata-nemochonk"),
                         {"name": "elastic65536", "change": {"config_patch": {"strata_nemochonk": {"extra_args": ["--elastic", "1", "--kv-init", "65536"]}}}})
        self.assertEqual(found["values"][0]["change"], {"config_patch": {"strata_nemochonk": {"extra_args": ["--elastic", "1", "--kv-init", "32768"]}}})  # the catalog's value is not changed
        for value in knobs.every_value(found):
            self.assertEqual(value["change"]["config_patch"]["strata_nemochonk"]["extra_args"][:2], ["--elastic", "1"], value["name"])
        (spec,) = [spec for spec in knobs.arm_specs(NEMOCHONK_BASE, found, {}, {}, [131072]) if spec.name == "elastic131072"]
        self.assertEqual(spec.config_patch, {"strata_nemochonk": {"extra_args": ["--elastic", "1", "--kv-init", "131072"]}})
        kept = knob(values=[{"name": "n1", "change": {"env": {"N": "1", "MODE": "x"}, "extra_argv": ["--y"]}}], numerics="a sentence", ladder={"env": "N", "beyond": [2]})
        self.assertEqual(knobs.ladder_value(kept, 2, "llama-vulkan")["change"], {"env": {"N": "2", "MODE": "x"}, "extra_argv": ["--y"]})
        twice = {"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "4", "--x", "--promote", "8"]}}}  # the engine reads the last
        self.assertEqual(knobs.ladder_value(dict(PROMOTE, values=[{"name": "p8", "change": twice}]), 16, "strata-nemochonk")["change"],
                         {"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "4", "--x", "--promote", "16"]}}})

    def test_a_number_that_the_ladder_names_is_a_value_made_as_the_knob_makes_its_own(self):
        self.assertEqual(knobs.ladder_value(PROMOTE, 16, "strata-nemochonk"), {"name": "promote16", "change": promote_change(16)})
        self.assertEqual(knobs.ladder_value(self.knob("spec"), 4, "llama-vulkan"), {"name": "spec4", "change": {"options": {"spec": 4}}})
        self.assertEqual(knobs.ladder_value(self.knob("vk_nodes"), 400, "llama-vulkan"),
                         {"name": "vk_nodes400", "change": {"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "400"}}})
        self.assertEqual(knobs.value_names(PROMOTE), ["promote0", "promote8", "promote16", "promote32", "promote64"])  # what a report may meet as an arm of the knob
        self.assertEqual(knobs.value_names(self.knob("kv")), [value["name"] for value in self.knob("kv")["values"]])

    def test_every_value_is_the_values_of_the_file_and_the_arms_that_only_the_ladder_makes(self):
        every = knobs.every_value(PROMOTE)
        self.assertEqual([value["name"] for value in every], ["promote0", "promote8", "promote16", "promote32", "promote64"])
        self.assertEqual(every[2:], [knobs.ladder_value(PROMOTE, number, "strata-nemochonk") for number in (16, 32, 64)])
        self.assertEqual(every[:2], PROMOTE["values"])
        self.assertEqual(knobs.every_value(self.knob("kv")), self.knob("kv")["values"])  # a knob with no ladder has the values of its file

    def test_a_number_that_the_catalog_has_or_the_base_runs_is_no_new_arm(self):
        def names(config, beyond):
            return [spec.name for spec in knobs.arm_specs(NEMOCHONK_BASE, PROMOTE, {}, config, beyond)]

        held = {"strata_nemochonk": {"extra_args": ["--promote", "16"]}}
        self.assertEqual(names({}, [16, 32]), ["promote0", "promote8", "promote16", "promote32"])
        self.assertEqual(names({}, [8, 16]), ["promote0", "promote8", "promote16"])  # 8 is a value of the catalog: made once
        self.assertEqual(names(held, [16, 32]), ["promote0", "promote8", "promote32"])  # the configuration holds 16: that is the base
        (spec,) = [spec for spec in knobs.arm_specs(NEMOCHONK_BASE, PROMOTE, {}, {}, [32]) if spec.name == "promote32"]
        self.assertEqual(spec.config_patch, {"strata_nemochonk": {"extra_args": ["--promote", "32"]}})


class ArmSpecsTest(unittest.TestCase):
    def test_arm_specs_resolves_row_delta_and_skips_the_base_value(self):
        found = knob(values=[{"name": "ub512", "change": {"options": {"ubatch": 512}}}, {"name": "ub256", "change": {"options": {"ubatch": 256}}}])
        specs = knobs.arm_specs(BASE, found, {"ubatch": 512, "max_context": 8192})
        self.assertEqual([s.name for s in specs], ["ub256"])
        deltas = knob(id="moe_cpu", values=[{"name": "moe_less", "change": {"options": {"cpu_moe_layers": {"row_delta": -1}}}},
                                           {"name": "moe_more", "change": {"options": {"cpu_moe_layers": {"row_delta": 1}}}}])
        specs = knobs.arm_specs(BASE, deltas, {"cpu_moe_layers": 4})
        self.assertEqual([(s.name, s.options["cpu_moe_layers"]) for s in specs], [("moe_less", 3), ("moe_more", 5)])
        self.assertEqual(knobs.arm_specs(BASE, deltas, {"cpu_moe_layers": 4})[0].options, {"max_context": 8192, "cpu_moe_layers": 3})

    def test_row_delta_is_the_base_arms_own_value_when_it_sets_one(self):
        base = arms.ArmSpec("base", "m1", "llama-vulkan", {"max_context": 8192, "cpu_moe_layers": 6}, [], {}, ["u2"])
        deltas = knob(values=[{"name": "moe_more", "change": {"options": {"cpu_moe_layers": {"row_delta": 1}}}}])
        self.assertEqual(knobs.arm_specs(base, deltas, {"cpu_moe_layers": 4})[0].options["cpu_moe_layers"], 7)

    def test_a_delta_that_goes_below_zero_makes_no_arm_and_a_row_without_the_key_is_an_error(self):
        less = knob(values=[{"name": "moe_less", "change": {"options": {"cpu_moe_layers": {"row_delta": -1}}}}])
        self.assertEqual(knobs.arm_specs(BASE, less, {"cpu_moe_layers": 0}), [])
        with self.assertRaisesRegex(knobs.KnobError, "knob 'ub': value 'moe_less': the row has no cpu_moe_layers to add -1 to"):
            knobs.arm_specs(BASE, less, {})

    def test_a_value_that_is_measured_of_each_model_is_what_the_row_says(self):
        found = knob(id="short_ubatch", values=[{"name": "short_ubatch", "change": {"options": {"short_ubatch": {"row": "measured_steps"}}}}])
        self.assertEqual([(s.name, s.options) for s in knobs.arm_specs(BASE, found, {"measured_steps": "1024:4096"})], [("short_ubatch", {"max_context": 8192, "short_ubatch": "1024:4096"})])
        self.assertEqual([knobs.arm_specs(BASE, found, row) for row in ({}, {"measured_steps": None}, {"measured_steps": ""})], [[], [], []])

    def test_a_value_that_changes_nothing_in_the_options_is_skipped_but_one_that_changes_more_is_not(self):
        same = knob(values=[{"name": "ub512", "change": {"options": {"ubatch": 512}}},
                            {"name": "ub512t", "change": {"options": {"ubatch": 512}, "extra_argv": ["-t", "8"]}}])
        self.assertEqual([s.name for s in knobs.arm_specs(BASE, same, {"ubatch": 512})], ["ub512t"])
        # the base's own option counts: a base that asks for 256 makes `ub256` the base
        base = arms.ArmSpec("base", "m1", "llama-vulkan", {"max_context": 8192, "ubatch": 256}, [], {}, ["u2"])
        self.assertEqual([s.name for s in knobs.arm_specs(base, knob(), {"ubatch": 512})], [])

    def test_a_null_option_is_dropped_as_the_adapter_drops_it(self):
        found = knob(values=[{"name": "v", "change": {"options": {"draft_vocab": None}}}])
        self.assertEqual(knobs.arm_specs(BASE, found, {"draft_vocab": None}), [])

    def test_the_arm_is_the_base_with_the_change_laid_over_it(self):
        base = arms.ArmSpec("base", "m1", "llama-hip", {"max_context": 8192, "spec": 2}, ["-t", "4"], {"A": "1"}, ["u2", "u5"], sampled=True,
                            draft_route={"u2": "mtp"}, config_patch={"llama": {"llama-hip": {"extra_args": ["-b", "512"], "env": {"K": "1"}}}})
        change = {"options": {"ubatch": 256}, "extra_argv": ["-lzm", "off"], "env": {"B": "2", "A": None},
                  "config_patch": {"llama": {"<engine>": {"kv_type": "q8_0", "extra_args": ["-t", "9"], "env": {"L": "3"}}}}}
        before = copy.deepcopy(base)
        (spec,) = knobs.arm_specs(base, knob(values=[{"name": "all", "change": change}]), {"max_context": 8192})
        self.assertEqual(spec.name, "all")
        self.assertEqual((spec.model_id, spec.engine, spec.workloads, spec.sampled, spec.draft_route), ("m1", "llama-hip", ["u2", "u5"], True, {"u2": "mtp"}))
        self.assertEqual(spec.options, {"max_context": 8192, "spec": 2, "ubatch": 256})
        self.assertEqual(spec.extra_argv, ["-t", "4", "-lzm", "off"])  # appended
        self.assertEqual(spec.env, {"A": None, "B": "2"})  # merged, a null kept: the arm's env applies it last
        self.assertEqual(spec.config_patch, {"llama": {"llama-hip": {"kv_type": "q8_0", "extra_args": ["-b", "512", "-t", "9"],
                                                                      "env": {"K": "1", "L": "3"}}}})  # deep-merged for the base's own engine
        self.assertEqual(base, before)  # the base is not changed
        self.assertIsNot(spec.workloads, base.workloads)

    def test_the_arms_of_two_values_share_nothing(self):
        found = knob(values=[{"name": "t8", "change": {"extra_argv": ["-t", "8"]}}, {"name": "t12", "change": {"extra_argv": ["-t", "12"]}}])
        first, second = knobs.arm_specs(BASE, found, {})
        first.extra_argv.append("x")
        first.workloads.append("w1")
        self.assertEqual((second.extra_argv, second.workloads, BASE.extra_argv), (["-t", "12"], ["u2"], []))

    def test_a_kv_value_equal_to_the_base_s_k_v_type_is_the_base_and_makes_no_arm(self):
        found = next(k for k in knobs.load() if k["id"] == "kv")
        names = lambda row: [s.name for s in knobs.arm_specs(BASE, found, row)]
        self.assertEqual(names({"kv_type": "q4_0"}), ["kvf16", "kvq8"])
        self.assertEqual(names({"kv_type": "f16"}), ["kvq8"])
        self.assertEqual(names({}), ["kvf16", "kvq8"])  # no K/V type in the row: nothing says a value is the base

    def test_a_base_of_another_engine_than_the_knob_s_is_an_error(self):
        base = arms.ArmSpec("base", "m1", "strata-q4", {}, [], {}, ["u2"])
        with self.assertRaisesRegex(knobs.KnobError, r"knob 'ub' is for llama-vulkan, llama-hip, not for strata-q4"):
            knobs.arm_specs(base, knob(), {})

    def test_the_placeholder_is_the_base_s_engine(self):
        found = next(k for k in knobs.load() if k["id"] == "kv")
        for engine in (*LLAMA, *NEXT, *WRITTEN):
            base = arms.ArmSpec("base", "m1", engine, {}, [], {}, ["u2"])
            self.assertEqual(knobs.arm_specs(base, found, {})[1].config_patch, {"llama": {engine: {"kv_type": "q8_0"}}})

    def test_a_base_patch_that_is_not_the_kind_the_catalog_gives_is_an_arm_error(self):
        base = arms.ArmSpec("base", "m1", "llama-vulkan", {}, [], {}, ["u2"], config_patch={"llama": {"llama-vulkan": "x"}})
        with self.assertRaisesRegex(arms.ArmError, "config_patch: llama.llama-vulkan is a str, the patch gives a dict"):
            knobs.arm_specs(base, next(k for k in knobs.load() if k["id"] == "kv"), {})

    def test_the_shipped_row_delta_knob_makes_the_arms_around_the_row(self):
        found = next(k for k in knobs.load() if k["id"] == "moe_cpu")
        self.assertEqual([(s.name, s.options["cpu_moe_layers"]) for s in knobs.arm_specs(BASE, found, {"cpu_moe_layers": 4})],
                         [("moe_less", 3), ("moe_more", 5)])


class NemochonkKnobsTest(unittest.TestCase):
    """The arms added for Mistral 5 Nano (`nemochonk`, llama-next-vulkan and llama-next-hip, 36.7 GiB of experts in RAM that the CPU computes): the
    catalog's own format says all of them, options and arguments together; every flag and variable was read in `common/arg.cpp` and
    `ggml-vulkan.cpp` of the second llama.cpp (b13448), and of the pinned first one for the flags that both list."""

    ROW = {"max_context": 1048576, "cpu_moe_layers": 31, "spec": 1, "drafter": "mtp", "kv_type": "q4_0"}
    NEW = {"cpu_pin": ["pin16"], "poll": ["poll0", "poll100"], "ub_moe": ["ub1024p2", "ub2048p6"], "moe_nocache": ["nocache"],
           "moe_cache_hip": ["mc_cs0", "mc_cs05"], "vk_xfer": ["xfer"]}

    def by_id(self) -> dict:
        return {k["id"]: k for k in knobs.load("llama-next-vulkan") + knobs.load("llama-next-hip")}

    def arms(self, knob_id: str, engine: str = "llama-next-vulkan", **options) -> dict:
        base = arms.ArmSpec("base", "m1", engine, {"max_context": 1048576, "cpu_moe_layers": 31, "spec": 1, **options}, [], {}, ["u2"])
        return {s.name: s for s in knobs.arm_specs(base, self.by_id()[knob_id], self.ROW)}

    def test_the_threads_knob_is_for_experts_on_the_cpu_and_has_the_arms_of_the_table(self):
        found = self.by_id()["threads"]
        self.assertEqual([v["name"] for v in found["values"]], ["t12", "t14", "t15"])
        self.assertEqual((found["requires"], found["exact"]), (["experts_on_cpu"], "bitwise"))
        self.assertEqual(knobs.applicable(found, "llama-next-vulkan", {}, {"cpu_moe_layers": 0}), "needs experts_on_cpu")
        self.assertIsNone(knobs.applicable(found, "llama-next-vulkan", {}, self.ROW))
        self.assertEqual({n: s.options["threads"] for n, s in self.arms("threads").items()}, {"t12": 12, "t14": 14, "t15": 15})  # the option, not the flag: the adapter writes `-t`
        self.assertTrue(all(not s.extra_argv for s in self.arms("threads").values()))

    def test_the_new_knobs_have_their_values_classes_and_needs(self):
        found = self.by_id()
        for knob_id, names in self.NEW.items():
            with self.subTest(knob=knob_id):
                self.assertEqual([v["name"] for v in found[knob_id]["values"]], names)
                self.assertEqual(found[knob_id]["engines"], [*LLAMA, *NEXT, *WRITTEN])
        self.assertEqual({k: found[k]["requires"] for k in self.NEW},
                         {"cpu_pin": ["experts_on_cpu"], "poll": ["experts_on_cpu"], "ub_moe": ["experts_on_cpu"], "moe_nocache": ["cache"],
                          "moe_cache_hip": ["hip", "cache", "pinned"], "vk_xfer": ["vulkan"]})
        self.assertEqual(found["ub_moe"]["numerics"], "kl")  # the reference tool expresses a ubatch and the layers on the CPU
        self.assertEqual(found["p_min"]["requires"], ["drafts"])
        self.assertEqual([v["name"] for v in found["p_min"]["values"]], ["pmin05", "pmin07", "s3pmin06"])

    def test_the_cpu_share_of_the_cache_is_for_hip_and_the_transfer_queue_for_vulkan(self):
        found = self.by_id()
        row = {**self.ROW, "moe_cache_mib": 8000, "load_mode": "none", "moe_cache_cpu_share": 0.9}  # what the matrix plans for Mistral 5 Nano on HIP
        self.assertEqual(knobs.applicable(found["moe_cache_hip"], "llama-next-vulkan", {}, row), "needs hip")
        self.assertIsNone(knobs.applicable(found["moe_cache_hip"], "llama-next-hip", {}, row))
        self.assertEqual(knobs.applicable(found["moe_cache_hip"], "llama-next-hip", {}, self.ROW), "needs cache")  # a base with no cache has no misses to share out
        self.assertIsNone(knobs.applicable(found["vk_xfer"], "llama-next-vulkan", {}, self.ROW))
        self.assertEqual(knobs.applicable(found["vk_xfer"], "llama-next-hip", {}, self.ROW), "needs vulkan")

    def test_the_pageable_lock_arm_is_for_the_hip_builds_and_is_where_a_campaign_sets_the_variable(self):
        # the launcher sets GPU_PINNED_MIN_XFER_SIZE for no llama.cpp build (it was measured under Strata only), so this arm is the one place it is set and measured there
        found = self.by_id()["hip_pinned_xfer"]
        self.assertEqual((found["engines"], found["requires"], found["excludes"], found["exact"]), ([*LLAMA, *NEXT, *WRITTEN], ["hip"], [], "bitwise"))
        self.assertEqual([v["name"] for v in found["values"]], ["pinned_xfer"])
        self.assertTrue(found["numerics"].startswith("not asked: a bitwise class is decided by the exactness probe"))
        for engine in ("llama-hip", "llama-next-hip"):
            self.assertIsNone(knobs.applicable(found, engine, {}, self.ROW), engine)
        for engine in ("llama-vulkan", "llama-next-vulkan"):
            self.assertEqual(knobs.applicable(found, engine, {}, self.ROW), "needs hip", engine)
        self.assertEqual({n: s.env for n, s in self.arms("hip_pinned_xfer", "llama-next-hip").items()}, {"pinned_xfer": {"GPU_PINNED_MIN_XFER_SIZE": "1048576"}})
        self.assertIn("never run on llama.cpp", found["history"].lower())  # the reason for the arm: Strata's measurement says nothing of this engine

    def test_the_transfer_queue_arm_is_the_last_of_the_catalog_because_it_touches_the_sdma_path(self):
        self.assertEqual(knobs.load("llama-next-vulkan")[-1]["id"], "vk_xfer")
        self.assertEqual({n: s.env for n, s in self.arms("vk_xfer").items()}, {"xfer": {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"}})

    def test_pinning_polling_and_the_draft_floors_are_arguments_of_the_server(self):
        self.assertEqual(self.arms("cpu_pin")["pin16"].extra_argv, ["-Cr", "0-15", "--cpu-strict", "1"])
        self.assertEqual({n: s.extra_argv for n, s in self.arms("poll").items()}, {"poll0": ["--poll", "0"], "poll100": ["--poll", "100"]})
        found = self.arms("p_min")
        self.assertEqual({n: s.extra_argv for n, s in found.items()}, {"pmin05": ["--spec-draft-p-min", "0.5"], "pmin07": ["--spec-draft-p-min", "0.7"],
                                                                      "s3pmin06": ["--spec-draft-p-min", "0.6"]})
        self.assertEqual({n: s.options["spec"] for n, s in found.items()}, {"pmin05": 1, "pmin07": 1, "s3pmin06": 3})

    def test_a_larger_batch_comes_with_the_layers_that_pay_for_it(self):
        found = self.arms("ub_moe")
        self.assertEqual({n: (s.options["ubatch"], s.options["cpu_moe_layers"]) for n, s in found.items()}, {"ub1024p2": (1024, 33), "ub2048p6": (2048, 37)})
        self.assertTrue(all(not s.extra_argv and not s.env for s in found.values()))

    def test_the_cache_arms_are_options_that_the_matrix_plans_and_not_flags_and_not_layers_of_their_own(self):
        """`mc_p1` and `lmnone` wrote `-lm none --moe-cache-mib 1100` after what the matrix planned and moved one layer by hand: the cache plan keeps every block of the trunk on the host
        and sizes the cache itself, so the arms ask for the share of the misses and for no cache, and the matrix makes the rest."""
        row = {**self.ROW, "moe_cache_mib": 8000, "load_mode": "none", "moe_cache_cpu_share": 0.9}
        base = arms.ArmSpec("base", "m1", "llama-next-hip", {"max_context": 1048576, "spec": 1}, [], {}, ["u2"])
        for knob_id, names in (("moe_cache_hip", {"mc_cs0": {"moe_cache_cpu_share": 0.0}, "mc_cs05": {"moe_cache_cpu_share": 0.5}}), ("moe_nocache", {"nocache": {"moe_cache_mib": 0}})):
            for name, spec in {s.name: s for s in knobs.arm_specs(base, self.by_id()[knob_id], row)}.items():
                with self.subTest(arm=name):
                    self.assertEqual(spec.options, {"max_context": 1048576, "spec": 1, **names[name]})
                    self.assertFalse(spec.extra_argv)
        made = {cache.name: (cache.options["moe_cache_mib"], cache.options.get("moe_cache_cpu_share"), cache.extra_argv) for cache in knobs.arm_specs(base, self.by_id()["moe_cache"], {**self.ROW, "cache_room_mib": 6464})}
        self.assertEqual(made, {"mcache": (6464, None, []), "mcache_cs09": (6464, 0.9, [])})  # as large as the room of the layers in whose place it is, whatever the model

    def test_the_batch_that_the_cache_pays_for_takes_the_gibibytes_of_the_scores_from_the_cache(self):
        """2.0 GiB of indexer scores more at `-ub` 1024 and 6.0 at 2048 for 1,048,576 tokens (4 bytes a token a row, 512 rows planned): the cache is that much smaller."""
        row = {**self.ROW, "moe_cache_mib": 8000, "load_mode": "none"}
        base = arms.ArmSpec("base", "m1", "llama-next-hip", {"max_context": 1048576, "spec": 1}, [], {}, ["u2"])
        made = {s.name: (s.options["ubatch"], s.options["moe_cache_mib"], s.extra_argv) for s in knobs.arm_specs(base, self.by_id()["ub_cache"], row)}
        self.assertEqual(made, {"ub1024c2": (1024, 5952, []), "ub2048c6": (2048, 1856, [])})
        small = {**row, "moe_cache_mib": 4096}  # a cache of 4 GiB cannot give up 6: that arm is not made, and the one of 2 GiB is
        self.assertEqual([s.name for s in knobs.arm_specs(base, self.by_id()["ub_cache"], small)], ["ub1024c2"])

    def test_no_arm_changes_the_model_the_quantization_the_context_or_turns_the_drafts_off(self):
        refused = {"-m", "--model", "-c", "--ctx-size", "-ctk", "-ctv", "--cache-type-k", "--cache-type-v", "-ot", "--override-tensor", "--moe-cache-fit"}
        for knob_id in (*self.NEW, "threads", "p_min", "moe_cache"):
            for engine in ("llama-next-vulkan", "llama-next-hip"):
                for name, spec in self.arms(knob_id, engine).items():
                    with self.subTest(arm=name, engine=engine):
                        self.assertEqual(spec.options["max_context"], 1048576)
                        self.assertGreater(spec.options["spec"], 0)
                        self.assertFalse(refused & set(spec.extra_argv))
                        self.assertNotIn("kv_type", (spec.config_patch or {}).get("llama", {}).get(engine, {}))
                        self.assertIsNone(spec.variant)

    def test_the_arm_checks_take_the_flags_and_the_variable(self):
        for knob_id in self.NEW:
            for engine in ("llama-next-vulkan", "llama-next-hip"):
                for name, spec in self.arms(knob_id, engine).items():
                    with self.subTest(arm=name, engine=engine):
                        arms.check_spec(spec)
                        arms.check_additions(spec, {}, "q4_0")
        # the one expert-cache flag that picks the rest from the free memory stays refused
        spec = dataclasses.replace(BASE, extra_argv=["--moe-cache-fit"])
        with self.assertRaisesRegex(arms.ArmError, "moe-cache-fit"):
            arms.check_additions(spec, {}, "f16")

    def test_every_new_knob_gives_its_reason_in_words(self):
        for knob_id, names in self.NEW.items():
            found = self.by_id()[knob_id]
            for field in ("what", "cost", "evidence", "history", "source"):
                self.assertGreater(len(found[field]), 40, "%s.%s" % (knob_id, field))
        self.assertIn("assumed", self.by_id()["ub_moe"]["cost"])


class PlanTest(ArmsBase):
    """The arms of the catalog on the fake machine of test_arms: the launch plan carries each change, and vocab_off really takes the
    draft vocabulary out of the server's environment."""

    MODEL_METADATA = {"llama.nextn_predict_layers": 1}  # the model stores an MTP head: its arms ask for drafts (`spec`), which a model with nothing to draft with is refused

    def plan(self, spec: arms.ArmSpec, config: dict | None = None):
        return arms._plan_launch(spec, os.path.join(self.out, spec.name), config or self.config(self.fake_llama()), self.root, None)

    def base(self, **options) -> arms.ArmSpec:
        return arms.ArmSpec("base", self.model_id, "llama-vulkan", {"max_context": CONTEXT, **options}, [], {}, ["w2"])

    def knob(self, name: str) -> dict:
        return next(k for k in knobs.load() if k["id"] == name)

    def test_the_argv_knobs_reach_the_command_line(self):
        config = self.config(self.fake_llama())
        config["llama"]["llama-vulkan"]["moe_cache"] = True  # the adapter of the second build, for which the matrix plans a cache
        for knob_id, value, words in (("ub", "ub256", ["-ub", "256"]), ("threads", "t12", ["-t", "12"]),
                                      ("p_min", "pmin05", ["--spec-draft-p-min", "0.5"]), ("draft_ub", "dub128", ["--spec-draft-n-ubatch", "128"]),
                                      ("moe_cache", "mcache", ["--moe-cache-mib", "1024"])):
            spec = next(s for s in knobs.arm_specs(self.base(spec=2), self.knob(knob_id), {"cpu_moe_layers": 2, "cache_room_mib": 1024}) if s.name == value)
            with self.subTest(knob=knob_id):
                argv = self.plan(spec, config).argv
                self.assertEqual(argv[argv.index(words[0]):argv.index(words[0]) + 2], words)
                self.assertEqual(argv.count(words[0]), 1, "the option and the flag are one: the flag is written once")

    def test_the_nemochonk_arms_reach_the_command_line_and_the_environment(self):
        config = self.config(self.fake_llama())
        config["llama"]["llama-vulkan"]["moe_cache"] = True
        for knob_id, value, words in (("cpu_pin", "pin16", ["-Cr", "0-15", "--cpu-strict", "1"]), ("poll", "poll0", ["--poll", "0"]),
                                      ("poll", "poll100", ["--poll", "100"]), ("moe_cache_hip", "mc_cs05", ["--moe-cache-cpu-share", "0.5"]),
                                      ("p_min", "s3pmin06", ["--spec-draft-p-min", "0.6"]), ("ub_moe", "ub1024p2", ["-ub", "1024"])):
            spec = next(s for s in knobs.arm_specs(self.base(spec=1, cpu_moe_layers=2), self.knob(knob_id), {"cpu_moe_layers": 2}) if s.name == value)
            with self.subTest(arm=value):
                argv = self.plan(spec, config).argv
                self.assertEqual(argv[argv.index(words[0]):argv.index(words[0]) + len(words)], words)
        two = next(s for s in knobs.arm_specs(self.base(spec=1, cpu_moe_layers=2), self.knob("ub_moe"), {"cpu_moe_layers": 2}) if s.name == "ub1024p2")
        argv = self.plan(two).argv
        self.assertEqual(argv[argv.index("--n-cpu-moe") + 1], "4")  # the row's 2 and 2 more
        three = next(s for s in knobs.arm_specs(self.base(spec=1), self.knob("p_min"), {"spec": 1}) if s.name == "s3pmin06")
        argv = self.plan(three).argv
        self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "3")
        xfer = knobs.arm_specs(self.base(), self.knob("vk_xfer"), {})[0]
        self.assertEqual(self.plan(xfer).env["GGML_VK_ASYNC_USE_TRANSFER_QUEUE"], "1")

    def test_the_experts_on_the_cpu_knob_reaches_the_command_line_as_the_row_plus_one(self):
        spec = next(s for s in knobs.arm_specs(self.base(cpu_moe_layers=2), self.knob("moe_cpu"), {"cpu_moe_layers": 2}) if s.name == "moe_more")
        argv = self.plan(spec).argv
        self.assertEqual(argv[argv.index("--n-cpu-moe") + 1], "3")

    def test_spec_reaches_the_command_line_and_spec_0_is_no_drafts(self):
        specs = {s.name: s for s in knobs.arm_specs(self.base(spec=2), self.knob("spec"), {"spec": 1})}
        argv = self.plan(specs["spec3"]).argv
        self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "3")
        self.assertNotIn("--spec-type", self.plan(specs["spec0"]).argv)

    def test_kv_makes_the_flags_once_and_the_matrix_sees_the_type(self):
        specs = {s.name: s for s in knobs.arm_specs(self.base(), self.knob("kv"), {})}
        plan = self.plan(specs["kvq8"])
        self.assertEqual(plan.argv.count("-ctk"), 1)
        self.assertEqual(plan.argv[plan.argv.index("-ctk") + 1], "q8_0")
        self.assertEqual(plan.adapter.kv_bytes_for(plan.entry["descriptor"]), llama.KV_TYPES["q8_0"])
        self.assertNotIn("-ctk", self.plan(specs["kvf16"]).argv)  # f16 is llama.cpp's own: the adapter emits no K/V flag

    def test_vocab_off_takes_the_draft_vocabulary_out_of_the_environment(self):
        # the row's list reaches the adapter as the option `draft_vocab`, which sets LLAMA_MTP_DRAFT_VOCAB_FILE; the arm's env is applied
        # after the adapter's, so a null there removes it (arms._plan_launch), as the brief's table says
        base = self.base(spec=2, draft_vocab="/lists/v.txt")
        self.assertEqual(self.plan(base).env["LLAMA_MTP_DRAFT_VOCAB_FILE"], "/lists/v.txt")
        spec = knobs.arm_specs(base, self.knob("vocab_off"), {"draft_vocab": "/lists/v.txt"})[0]
        plan = self.plan(spec)
        self.assertNotIn("LLAMA_MTP_DRAFT_VOCAB_FILE", plan.env)
        self.assertIsNone(plan.env_set["LLAMA_MTP_DRAFT_VOCAB_FILE"])  # and the record says it was removed on purpose

    def test_the_readahead_knobs_set_the_option_and_the_variable_follows(self):
        # the base of a disk-backed row has the option on (the row's config reaches the launch as the options of the arm): the off arm turns it
        # off and the adapter then sets no variable; the on arm turns it on for a row whose experts are in RAM
        on_row, held_row = {"cpu_moe_layers": 36, "expert_readahead": True}, {"cpu_moe_layers": 4}
        off = knobs.arm_specs(self.base(cpu_moe_layers=36, expert_readahead=True), self.knob("readahead_off"), on_row)
        self.assertEqual([(spec.name, spec.options["expert_readahead"]) for spec in off], [("readahead_off", False)])
        self.assertNotIn("GGML_CPU_MOE_WILLNEED", self.plan(off[0]).env_set)
        self.assertEqual(self.plan(self.base(cpu_moe_layers=36, expert_readahead=True)).env_set["GGML_CPU_MOE_WILLNEED"], "1")
        on = knobs.arm_specs(self.base(cpu_moe_layers=4), self.knob("readahead_on"), held_row)
        self.assertEqual([(spec.name, spec.options["expert_readahead"]) for spec in on], [("readahead_on", True)])
        plan = self.plan(on[0])
        self.assertEqual((plan.env["GGML_CPU_MOE_WILLNEED"], plan.env_set["GGML_CPU_MOE_WILLNEED"]), ("1", "1"))
        # a base that already has it makes no on arm: that arm would be the base
        self.assertEqual(knobs.arm_specs(self.base(cpu_moe_layers=36, expert_readahead=True), self.knob("readahead_on"), on_row), [])

    def test_the_measured_steps_reach_the_environment(self):
        spec, = knobs.arm_specs(self.base(), self.knob("short_ubatch"), {"measured_steps": "1024:4096,2048:1024"})
        self.assertEqual(self.plan(spec).env_set["LLAMA_UBATCH_SHORT"], "1024:4096,2048:1024")
        self.assertNotIn("LLAMA_UBATCH_SHORT", self.plan(self.base()).env_set)

    def test_the_pageable_lock_arm_puts_the_variable_in_the_environment_of_a_hip_start_and_no_other_start_has_it(self):
        config = self.config(self.fake_llama())
        config["llama"]["llama-hip"].update(server_bin=self.fake_llama(), extra_args=[], env={})
        base = arms.ArmSpec("base", self.model_id, "llama-hip", {"max_context": CONTEXT}, [], {}, ["w2"])
        with mock.patch.dict(os.environ):
            os.environ.pop("GPU_PINNED_MIN_XFER_SIZE", None)
            self.assertNotIn("GPU_PINNED_MIN_XFER_SIZE", self.plan(base, config).env_set)  # the launcher does not set it: the base is what was measured
            arm = knobs.arm_specs(base, self.knob("hip_pinned_xfer"), {})[0]
            plan = self.plan(arm, config)
        self.assertEqual((plan.env["GPU_PINNED_MIN_XFER_SIZE"], plan.env_set["GPU_PINNED_MIN_XFER_SIZE"]), ("1048576", "1048576"))
        config["llama"]["llama-hip"]["env"] = {"GPU_PINNED_MIN_XFER_SIZE": "1048576"}  # a configuration that sets it already makes the arm the base's own launch
        self.assertEqual(self.plan(arm, config).env_set, self.plan(base, config).env_set)

    def test_the_environment_knobs_of_vulkan(self):
        config = self.config(self.fake_llama())
        config["llama"]["llama-vulkan"]["env"] = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}
        queue = knobs.arm_specs(self.base(), self.knob("queue_off"), {})[0]
        self.assertNotIn("GGML_VK_ALLOW_GRAPHICS_QUEUE", self.plan(queue, config).env)
        self.assertEqual(self.plan(knobs.arm_specs(self.base(), self.knob("vk_nodes"), {})[1], config).env["GGML_VK_MAX_NODES_PER_SUBMIT"], "200")
        self.assertEqual(self.plan(knobs.arm_specs(self.base(), self.knob("vk_mmvq"), {})[1], config).env["GGML_VK_FORCE_MMVQ"], "1")


class InklingPlanTest(ArmsBase):
    """An arm's `env` on the fake machine with the real strata-inkling adapter: the planned launch carries the variable in the
    environment the server process is started with, which is where upstream's server reads it (`os.environ` in terminal/serve/server.py)."""

    def setUp(self):
        super().setUp()
        self.write_meminfo(avail_kb=56 * 1024 * 1024)
        fake = helpers.inkling_adapter(self.work)  # an engine that only exports the tokenizer, and a checkout with a server.py
        os.makedirs(os.path.join(self.work, "inkling"))
        model = helpers.inkling_model(os.path.join(self.work, "inkling"))
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.inkling_id = model["id"]
        self.config_inkling = self.config(self.fake_llama())
        self.config_inkling["strata_inkling"].update(exe=fake.exe, root=fake.root, python=fake.python)
        self.base = arms.ArmSpec("base", self.inkling_id, "strata-inkling", {"max_context": 65536}, [], {}, ["w2"])

    def plan(self, spec: arms.ArmSpec):
        return arms._plan_launch(spec, os.path.join(self.out, spec.name), self.config_inkling, self.root, None)

    def shared_prefix(self) -> arms.ArmSpec:
        """An arm that sets the variable that upstream's server reads (the catalog has no such knob now: see the section of KNOBS.md on what is left out)."""
        return dataclasses.replace(self.base, name="shared_prefix", env={"STRATA_INKLING_SHARED_PREFIX": "1"})

    def test_the_variable_is_in_the_environment_the_server_is_started_with(self):
        self.assertNotIn("STRATA_INKLING_SHARED_PREFIX", self.plan(self.base).env)
        plan = self.plan(self.shared_prefix())
        self.assertEqual(plan.env["STRATA_INKLING_SHARED_PREFIX"], "1")
        self.assertEqual(plan.env_set["STRATA_INKLING_SHARED_PREFIX"], "1")  # and the arm's record says it was set
        self.assertEqual(plan.argv[0], self.config_inkling["strata_inkling"]["python"])  # the process that gets it is upstream's server
        self.assertTrue(plan.argv[1].endswith(os.path.join("terminal", "serve", "server.py")))

    def test_the_arm_is_not_refused_for_a_variable_the_adapter_sets(self):
        """`check_additions` refuses an arm env key that the adapter sets itself; the Inkling adapter sets none of its own, and the
        launcher's configured env (empty here) is what the check reads."""
        plan = self.plan(self.base)
        self.assertNotIn("STRATA_INKLING_SHARED_PREFIX", plan.launch.env_set)
        self.assertNotIn("STRATA_INKLING_SHARED_PREFIX", arms._run_config_env(plan.launch.files))
        arms.check_additions(self.shared_prefix(), {**arms._run_config_env(plan.launch.files), **plan.launch.env_set})
        self.config_inkling["strata_inkling"]["env"] = {"STRATA_INKLING_SHARED_PREFIX": "0"}  # a configured one is the adapter's own: refused
        with self.assertRaisesRegex(arms.ArmError, "STRATA_INKLING_SHARED_PREFIX is set by the strata-inkling adapter"):
            self.plan(self.shared_prefix())

    def test_the_inkling_adapter_has_no_run_config_env_so_its_config_patch_env_reaches_the_server_too(self):
        spec = dataclasses.replace(self.base, config_patch={"strata_inkling": {"env": {"STRATA_INKLING_SHARED_PREFIX": "1"}}})
        plan = self.plan(spec)
        self.assertEqual(plan.env["STRATA_INKLING_SHARED_PREFIX"], "1")
        self.assertEqual(arms._run_config_env(plan.launch.files), {})


class MarkdownTest(unittest.TestCase):
    def setUp(self):
        self.text = knobs.markdown()

    def sections(self) -> list:
        return re.findall(r"^## (.+)$", self.text, flags=re.M)

    def test_the_sections_are_the_files_then_strata_then_what_is_left_out_then_refused(self):
        self.assertEqual(self.sections()[-6:], ["strata-q4", "strata-inkling", "strata-nemochonk", "strata", "Left out of the catalog on purpose", "Refused"])
        self.assertTrue(self.text.endswith("\n"))
        self.assertFalse(self.text.endswith("\n\n"))

    def test_the_strata_section_says_the_engine_has_had_no_model_and_where_its_history_is(self):
        section = self.text[self.text.index("\n## strata\n"):self.text.index("\n## Refused\n")]
        self.assertIn("2026-12-05", section)
        self.assertIn("no model", section)
        self.assertIn("docs/amd-rdna3.md", section)

    def test_the_refused_section_lists_every_refused_flag_and_variable_with_its_reason(self):
        section = self.text[self.text.index("\n## Refused\n"):]
        for table in (arms.REFUSED_LLAMA_FLAGS, arms.REFUSED_ENV, arms.REFUSED_STRATA_FLAGS, arms.DRAFT_KV_FLAGS):
            for flag, why in table.items():
                self.assertIn("`%s`" % flag, section)
                self.assertIn(why, section)

    def test_every_knob_and_every_value_is_in_the_text(self):
        for found in knobs.load():
            self.assertIn("### %s\n" % found["id"], self.text)
            for value in found["values"]:
                self.assertIn("`%s`" % value["name"], self.text)

    def test_every_predicate_is_explained(self):
        for name, sentence in knobs.PREDICATE_TEXT.items():
            self.assertIn("`%s`" % name, self.text)
            self.assertIn(sentence, self.text)

    def test_one_engine_gives_its_knobs_only(self):
        text = knobs.markdown("strata-inkling")
        self.assertIn("### drafter_off", text)
        self.assertNotIn("### ub\n", text)
        self.assertIn("## Refused", text)

    def test_it_is_the_same_text_every_time(self):
        self.assertEqual(self.text, knobs.markdown())


class CommandTest(unittest.TestCase):
    def run_knobs(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["knobs", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_the_command_is_registered(self):
        cli.build_parser()
        self.assertIn("knobs", cli.COMMANDS)

    def test_markdown_prints_the_generated_text_exactly(self):
        code, out, err = self.run_knobs("--markdown")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, knobs.markdown())

    def test_without_markdown_it_lists_one_line_a_knob(self):
        code, out, err = self.run_knobs()
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        self.assertEqual(len(lines), len(knobs.load()))
        self.assertTrue(any(line.startswith("ub ") and "rounding" in line and "ub128" in line for line in lines), lines)

    def test_an_engine_limits_the_list(self):
        code, out, err = self.run_knobs("--engine", "strata-inkling")
        self.assertEqual(code, 0)
        self.assertEqual([line.split()[0] for line in out.splitlines()], [k["id"] for k in knobs.load("strata-inkling")])

    def test_an_unknown_engine_is_a_message_and_exit_1(self):
        code, out, err = self.run_knobs("--engine", "llama-metal")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("overgear: engine 'llama-metal' is not one of", err)

    def test_the_engine_markdown_is_the_engine_s_part(self):
        code, out, err = self.run_knobs("--markdown", "--engine", "llama-hip")
        self.assertEqual((code, out), (0, knobs.markdown("llama-hip")))
        self.assertNotIn("### adapt_swaps", out)


if __name__ == "__main__":
    unittest.main()
