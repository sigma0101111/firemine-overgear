import itertools
import os
import tempfile
import unittest
from unittest import mock

from firemine import benchdb, classify, dflash2, matrix
from firemine.engines.llama import LlamaAdapter
from firemine.hardware import hardware_key

from . import fixtures

BUILT = {"strata": True}
ALL_BUILT = {name: True for name in matrix.ENGINES}
GIB = 1 << 30


def gate_codes(row, ok=None):
    return [g["code"] for g in row["gates"] if ok is None or g["ok"] == ok]


def warning_codes(row):
    return [w["code"] for w in row["warnings"]]


def warning_params(row, code):
    return next(w["params"] for w in row["warnings"] if w["code"] == code)


class MatrixTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def dense(self):
        return classify.classify(fixtures.dense_gguf(self.dir))

    def strata(self, pack=True, **kwargs):
        path = fixtures.qwen4exp_gguf(self.dir, name="F.gguf", **kwargs)
        if pack:
            experts = kwargs.get("metadata", {}).get("qwen4exp.expert_count", kwargs.get("experts", 512))
            fixtures.make_pack(os.path.join(self.dir, "F.pack"), experts=experts)
        return classify.classify(path, data_dir=self.dir)

    def evaluate(self, descriptor, hardware=None, builds=BUILT, **options):
        return matrix.evaluate(descriptor, hardware or fixtures.fake_hardware(), builds, options=options or None)


class SharedRowTest(MatrixTest):
    """Rules every engine row follows, shown on a dense model that only llama.cpp runs."""

    def test_dense_model_goes_to_llama(self):
        decision = self.evaluate(self.dense(), builds={"llama-vulkan": True})
        self.assertEqual((decision["choice"], decision["basis"]), ("llama-vulkan", "estimate"))
        row = decision["engines"]["llama-vulkan"]
        self.assertTrue(row["runnable"])
        self.assertEqual(row["gates"], [])
        self.assertEqual(row["config"]["max_context"] % 1024, 0)
        self.assertLessEqual(row["config"]["max_context"], 65536)
        strata = decision["engines"]["strata"]
        self.assertFalse(strata["supported"])
        self.assertEqual(gate_codes(strata), ["architecture"])
        self.assertEqual(decision["calibration"], {"needed": False, "pending": []})  # one built engine

    def test_no_eligible_engine(self):
        small = fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096)
        decision = self.evaluate(self.dense(), small)
        row = decision["engines"]["llama-hip"]
        self.assertEqual(gate_codes(row, ok=False), ["memory"])
        self.assertTrue(row["supported"])  # a fact about this machine, not about the file
        self.assertFalse(row["eligible"])
        self.assertIsNone(decision["choice"])
        self.assertEqual(decision["reason"]["code"], "no_eligible_engine")
        self.assertNotIn("held_mib", row["gates"][0]["params"])  # the card's use is not read
        held = self.evaluate(self.dense(), fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096, vram_used_mib=1058))["engines"]["llama-hip"]
        self.assertRegex(held["gates"][0]["message"], " are usable; other programs hold 1058 MiB of the card$")
        self.assertEqual((held["gates"][0]["params"]["held_mib"], held["gates"][0]["params"]["holders"]), (1058, []))
        self.assertEqual(decision["reason"]["params"],
                         {"strata": "architecture", "strata-inkling": "architecture", "strata-q4": "architecture", "strata-nemochonk": "architecture",
                          "llama-vulkan": "memory", "llama-hip": "memory", "llama-next-vulkan": "memory", "llama-next-hip": "memory",
                          "llama-fm-vulkan": "memory", "llama-fm-hip": "memory", "comfyui": "media_model", "sdcpp": "media_model"})

    def test_display_reserve_shrinks_the_context(self):
        plain = self.evaluate(self.dense())["engines"]["llama-hip"]
        with_display = self.evaluate(self.dense(), fixtures.fake_hardware(display=True))["engines"]["llama-hip"]
        self.assertIn("display_on_gpu", warning_codes(with_display))
        self.assertLess(with_display["config"]["max_context"], plain["config"]["max_context"])

    def test_unknown_hardware_is_not_a_failure(self):
        row = self.evaluate(self.dense(), fixtures.fake_hardware(vram_mib=0))["engines"]["llama-hip"]
        self.assertTrue(row["eligible"])
        self.assertIn("hardware_unknown", warning_codes(row))

    def test_not_built(self):
        row = self.evaluate(self.dense(), builds={})["engines"]["llama-hip"]
        self.assertTrue(row["eligible"])
        self.assertFalse(row["runnable"])
        self.assertIn("engine_not_built", warning_codes(row))

    def test_a_broken_engine_is_not_runnable_and_says_what_is_missing(self):
        """The launcher hands the engines that lost a part as not built, with what each of them lacks (`App.engine_problems`): that is said in place of `engine_not_built`."""
        text = "Il motore di Muse non parte dopo l'aggiornamento: manca la libreria libamdhip64.so.7."
        problem = {"part": "libraries", "names": ["libamdhip64.so.7"], "changed": ["ROCm da 7.2.4 a 7.3.0"], "text": text}
        decision = self.evaluate(self.dense(), builds={"llama-vulkan": True, "llama-hip": False}, engine_problems={"llama-hip": problem})
        row = decision["engines"]["llama-hip"]
        self.assertEqual((row["eligible"], row["runnable"]), (True, False))
        self.assertEqual([w for w in row["warnings"] if w["code"].startswith("engine_")],
                         [{"code": "engine_broken", "message": text, "params": {"engine": "llama-hip", "part": "libraries", "names": ["libamdhip64.so.7"]}}])
        self.assertEqual(decision["choice"], "llama-vulkan")  # the model goes on with an engine that starts
        self.assertIn("engine_not_built", warning_codes(decision["engines"]["llama-next-hip"]))
        self.assertEqual(warning_codes(decision["engines"]["llama-vulkan"]), warning_codes(self.evaluate(self.dense(), builds={"llama-vulkan": True})["engines"]["llama-vulkan"]))

    def test_constant_override(self):
        descriptor = self.strata()
        base = self.evaluate(descriptor)["engines"]["strata"]["estimate"]["decode_tok_s"]
        fast = self.evaluate(descriptor, constants={"host_expert_bandwidth_gbs": 40.0})["engines"]["strata"]
        self.assertGreater(fast["estimate"]["decode_tok_s"], base)


class StrataRowTest(MatrixTest):
    def test_runnable_with_pack(self):
        decision = self.evaluate(self.strata())
        self.assertEqual((decision["choice"], decision["basis"]), ("strata", "estimate"))  # llama.cpp reads it too
        self.assertEqual(decision["calibration"], {"needed": False, "pending": []})  # one built engine
        row = decision["engines"]["strata"]
        self.assertTrue(row["runnable"], row)
        self.assertEqual(gate_codes(row), ["architecture", "model_geometry", "tensor_set", "expert_quant", "vram_fit",
                                           "ram_budget"])
        self.assertEqual(row["config"]["resident_budget_gib"], 120 - 24)
        self.assertEqual(row["config"]["kv"], "int8")
        self.assertEqual(row["config"]["vram_reserve_mib"], 700)
        self.assertEqual(row["config"]["file_tier"], "auto")  # every expert is in VRAM or RAM
        self.assertEqual(row["config"]["conversation_cache_mib"], 8192)
        self.assertNotIn("ssd_streaming", warning_codes(row))
        # with nothing on the disk the per-layer table joins the RAM copy in the file cache
        descriptor = self.strata()
        where, memory = row["estimate"]["residency"], row["estimate"]["memory"]
        expected = descriptor["bytes"]["experts"] * where["ram"] + descriptor["bytes"]["host_only"]
        self.assertGreater(descriptor["bytes"]["host_only"], 0)
        self.assertAlmostEqual(memory["ram_gib"], expected / (1 << 30), delta=0.05)

    def test_pack_missing_blocks_running_only(self):
        row = self.evaluate(self.strata(pack=False))["engines"]["strata"]
        self.assertTrue(row["eligible"])
        self.assertFalse(row["runnable"])
        self.assertIn("strata_pack_missing", warning_codes(row))

    def test_display_reserve(self):
        # no reading of the card's use: the floor of a connected display is Strata's flag
        row = self.evaluate(self.strata(), fixtures.fake_hardware(display=True))["engines"]["strata"]
        self.assertEqual(row["config"]["vram_reserve_mib"], 3072)

    def test_a_card_that_is_read_keeps_the_engines_own_flag_and_loses_what_others_hold(self):
        descriptor = self.strata()
        idle = self.evaluate(descriptor, fixtures.fake_hardware(vram_used_mib=0))["engines"]["strata"]
        shown = self.evaluate(descriptor, fixtures.fake_hardware(vram_used_mib=800, display=True))["engines"]["strata"]
        self.assertEqual((idle["config"]["vram_reserve_mib"], shown["config"]["vram_reserve_mib"]), (700, 700))
        self.assertLessEqual(shown["estimate"]["memory"]["vram_gib"], idle["estimate"]["memory"]["vram_gib"] - 0.7)  # the 800 MiB are not the engine's

    def test_ram_budget_rules(self):
        descriptor = self.strata()
        small = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=64 * 1024))["engines"]["strata"]
        self.assertEqual(small["config"]["resident_budget_gib"], 40)
        # 53.3 GiB of experts: the 40 GiB budget holds those the VRAM cache does not
        self.assertNotIn("ssd_streaming", warning_codes(small))
        self.assertEqual(small["config"]["file_tier"], "auto")
        # 40 GiB: a 16 GiB budget would leave experts on the disk, so the files are read around the OS file cache
        # and the RAM that cache would have used goes to the budget, 40 - 10, which then holds them all
        absorbed = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=40 * 1024))["engines"]["strata"]
        self.assertEqual(absorbed["config"]["file_tier"], "direct")
        self.assertEqual(absorbed["config"]["resident_budget_gib"], 40 - 10)
        self.assertEqual(absorbed["config"]["conversation_cache_mib"], 0)  # the RAM goes to the experts
        self.assertNotIn("ssd_streaming", warning_codes(absorbed))
        less = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=30 * 1024))["engines"]["strata"]
        self.assertEqual(less["config"]["resident_budget_gib"], 30 - 10)
        self.assertIn("ssd_streaming", warning_codes(less))  # even 20 GiB leaves experts on the disk
        floor = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=16 * 1024))["engines"]["strata"]
        self.assertEqual(floor["config"]["resident_budget_gib"], 8)
        self.assertIn("ram_budget_floor", warning_codes(floor))
        self.assertTrue(floor["eligible"])

    def test_spill_caps_the_context(self):
        descriptor, long = self.strata(), {"context_cap_tokens": 262144, "strata_spill_context_tokens": 16384}
        fits = self.evaluate(descriptor, constants=long)["engines"]["strata"]
        spills = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=40 * 1024),
                               constants=long)["engines"]["strata"]
        self.assertGreater(fits["config"]["max_context"], 16384)
        self.assertEqual(spills["config"]["max_context"], 16384)  # the KV cache's VRAM holds experts instead
        tiny = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=10 * 1024))["engines"]["strata"]
        self.assertEqual(gate_codes(tiny, ok=False), ["ram_budget"])

    def test_kv_bytes_follow_the_engine(self):
        # generate.cpp's sizing for q4_0 with the MTP drafter: 9,431 bytes a token in VRAM, or streamed 1,815 in
        # VRAM and 7,488 pinned in RAM
        ctx = matrix.Context(fixtures.fake_hardware(), BUILT, matrix.constants({"strata_kv_resident_cells": 32768}),
                             options={"strata_kv": "q4_0", "strata_mtp_ready": True})
        memory = matrix._strata_memory(self.strata(), ctx)
        self.assertEqual(matrix._strata_kv_bytes(memory, 32768), (9431 * 32768, 0))  # not past the kept cells
        self.assertEqual(matrix._strata_kv_bytes(memory, 1 << 20), (1815 * (1 << 20) + 7488 * 32768, 7488 << 20))
        # DFlash2 loads no MTP layer: one attention layer's cell and indexer rows fewer a token
        ctx.options["strata_drafter"] = "dflash2"
        lean = matrix._strata_memory(self.strata(), ctx)
        self.assertEqual(memory["kv_per_token"] - lean["kv_per_token"], matrix.STRATA_KV_CELL_BYTES["q4_0"])
        self.assertEqual(memory["index_per_token"] - lean["index_per_token"], matrix.STRATA_INDEX_CELL_BYTES)

    def test_context_past_the_trained_length(self):
        descriptor = self.strata()  # context_length 262144
        trained = self.evaluate(descriptor, constants={"context_cap_tokens": 262144})["engines"]["strata"]
        self.assertEqual(trained["config"]["max_context"], 262144)
        self.assertNotIn("context_extended", warning_codes(trained))
        cap = {"context_cap_tokens": 1 << 20}
        longer = self.evaluate(descriptor, constants=cap)["engines"]["strata"]
        self.assertGreater(longer["config"]["max_context"], 262144)  # the VRAM room, past the trained length
        self.assertLess(longer["config"]["max_context"], 1 << 20)
        self.assertIn("context_extended", warning_codes(longer))
        q4 = self.evaluate(descriptor, constants=cap, strata_kv="q4_0")["engines"]["strata"]
        self.assertEqual(q4["config"]["kv"], "q4_0")
        self.assertGreater(q4["config"]["max_context"], longer["config"]["max_context"])  # 576 bytes a cell, not 1,056

    def test_kv_streaming(self):
        descriptor, cap = self.strata(), {"context_cap_tokens": 1 << 20, "strata_kv_resident_cells": 32768}
        row = self.evaluate(descriptor, constants=cap)["engines"]["strata"]
        self.assertEqual((row["config"]["max_context"], row["config"]["kv_resident"]), (1 << 20, 32768))
        # the K/V pinned in RAM comes out of the budget: 120 GiB - 24 - 12.4 of int8 K/V at 1M tokens
        self.assertEqual(row["config"]["resident_budget_gib"], 83)
        self.assertEqual(row["estimate"]["residency"]["ssd"], 0)
        # with 64 GiB the pinned K/V would push experts to the disk: the trained length instead, still streamed
        small = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=64 * 1024),
                              constants=cap)["engines"]["strata"]
        self.assertEqual((small["config"]["max_context"], small["config"]["kv_resident"]), (262144, 32768))
        self.assertEqual(small["estimate"]["residency"]["ssd"], 0)
        self.assertNotIn("context_extended", warning_codes(small))
        short = self.evaluate(descriptor, constants={"strata_kv_resident_cells": 65536})["engines"]["strata"]
        self.assertIsNone(short["config"]["kv_resident"])  # a context of no more cells than kept is not streamed

    def test_ram_budget_holds_experts_beside_the_vram_cache(self):
        descriptor = self.strata()
        row = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=30 * 1024))["engines"]["strata"]
        where, budget = row["estimate"]["residency"], row["config"]["resident_budget_gib"]
        self.assertGreater(where["vram"], 0)
        self.assertGreater(where["ssd"], 0)
        self.assertAlmostEqual(where["ram"], budget * (1 << 30) / descriptor["bytes"]["experts"], places=2)
        self.assertAlmostEqual(where["vram"] + where["ram"] + where["ssd"], 1.0, places=2)
        # the host-only table is not counted in RAM while experts are read from the disk
        self.assertAlmostEqual(row["estimate"]["memory"]["ram_gib"], budget, delta=0.5)

    def test_more_ram_means_faster_estimate(self):
        descriptor = self.strata()
        slow = self.evaluate(descriptor, fixtures.fake_hardware(ram_available_mib=30 * 1024))["engines"]["strata"]
        fast = self.evaluate(descriptor)["engines"]["strata"]
        self.assertGreater(slow["estimate"]["residency"]["ssd"], 0)
        self.assertEqual(fast["estimate"]["residency"]["ssd"], 0)
        self.assertGreater(fast["estimate"]["decode_tok_s"], slow["estimate"]["decode_tok_s"])

    def test_wrong_architecture(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "llama.gguf"), {"general.architecture": "llama"},
                                   [("token_embd.weight", (4096, 32000), "Q8_0")])
        decision = self.evaluate(classify.classify(path))
        row = decision["engines"]["strata"]
        self.assertEqual(gate_codes(row, ok=False), ["architecture"])
        self.assertIn("'llama' is not supported", row["gates"][0]["message"])
        self.assertEqual(decision["choice"], "llama-vulkan")  # llama.cpp runs any GGUF architecture

    def test_wrong_geometry(self):
        row = self.evaluate(self.strata(metadata={"qwen4exp.block_count": 40}, layers=40))["engines"]["strata"]
        self.assertEqual(gate_codes(row, ok=False), ["model_geometry"])
        self.assertIn("qwen4exp.block_count = 40, expected 48", row["gates"][1]["message"])

    def test_missing_tensors(self):
        row = self.evaluate(self.strata(drop={"blk.3.ffn_up_exps.weight"}))["engines"]["strata"]
        self.assertEqual(gate_codes(row, ok=False), ["tensor_set"])

    def test_unsupported_expert_quant(self):
        row = self.evaluate(self.strata(down="IQ3_S"))["engines"]["strata"]
        self.assertEqual(gate_codes(row, ok=False), ["expert_quant"])
        self.assertIn("no GPU kernels", row["gates"][3]["message"])
        q6k = self.evaluate(self.strata(gate_up="Q6_K"))["engines"]["strata"]
        self.assertEqual(gate_codes(q6k, ok=False), ["expert_quant"])
        self.assertIn("Q6_K/", q6k["gates"][3]["message"])

    def test_kquant_experts_run_and_untested_shape_warns(self):
        row = self.evaluate(self.strata(gate_up="Q4_K", down="Q5_1"))["engines"]["strata"]
        self.assertTrue(row["runnable"])  # Unsloth's UD-Q4_K_XL formats: MMQ prompt kernels are in the build
        shape = self.evaluate(self.strata(metadata={"qwen4exp.expert_count": 384}))["engines"]["strata"]
        self.assertTrue(shape["eligible"])
        self.assertIn("untested_expert_shape", warning_codes(shape))

    def test_coder_shape_does_not_warn(self):
        row = self.evaluate(self.strata(metadata={"qwen4exp.expert_count": 256}))["engines"]["strata"]
        self.assertNotIn("untested_expert_shape", warning_codes(row))
        self.assertTrue(row["runnable"])


class InklingRowTest(MatrixTest):
    """strata-inkling: upstream Strata's engine for Inkling-2-Mini (docs/multi-engine.md, "strata-inkling")."""

    def inkling(self, **kwargs):
        return classify.classify(fixtures.inkling_gguf(self.dir, **kwargs))

    def row(self, descriptor=None, hardware=None, builds=ALL_BUILT, drafter=True, **options):
        """The strata-inkling row; `drafter` is whether dflash2.safetensors sits beside the model (the adapter looks)."""
        options.setdefault("inkling_drafter_file", os.path.join(self.dir, "dflash2.safetensors") if drafter else None)
        options.setdefault("inkling_drafting", "dflash2")  # the drafter configured on (the config default)
        return self.evaluate(descriptor or self.inkling(), hardware, builds, **options)["engines"]["strata-inkling"]

    def test_runnable_with_the_drafter(self):
        row = self.row()
        self.assertTrue(row["runnable"], row)
        self.assertEqual(gate_codes(row), ["architecture", "language_model", "memory"])
        self.assertEqual(row["config"], {"max_context": 262144, "drafter": "dflash2", "gpu": 0})
        self.assertEqual(warning_codes(row), [])
        self.assertEqual(row["estimate"]["decode_tok_s"], 107.6)  # measured on the RX 7900 XTX, 2026-11-29, quick suite, DFlash 2
        self.assertEqual(row["estimate"]["prefill_tok_s"], 2425.0)
        self.assertEqual(row["estimate"]["basis"], "estimate")
        self.assertEqual(row["estimate"]["memory"], {"vram_gib": 14.06, "ram_gib": 0.0})
        self.assertIsNone(row["measured"])

    def test_both_gguf_layouts_of_the_architecture(self):
        for arch in ("inkling2_loop", "inkling2"):
            row = self.row(self.inkling(arch=arch, name="%s.gguf" % arch))
            self.assertTrue(row["runnable"], arch)
            self.assertEqual(row["gates"][0]["params"], {"arch": arch})

    def test_other_architectures_are_refused(self):
        strata = self.strata()
        dense = self.dense()
        for descriptor in (strata, dense):
            row = self.row(descriptor)
            self.assertFalse(row["supported"])
            self.assertEqual(gate_codes(row), ["architecture"])  # later gates are skipped
            self.assertIn("'%s' is not supported" % descriptor["arch"], row["gates"][0]["message"])
            self.assertEqual((row["config"], row["estimate"], row["warnings"]), ({}, None, []))
        # and Inkling is not Strata's: its own row refuses the model
        self.assertEqual(gate_codes(self.evaluate(self.inkling())["engines"]["strata"], ok=False), ["architecture"])

    def test_chosen_over_llama_cpp_before_calibration(self):
        decision = self.evaluate(self.inkling(), builds=ALL_BUILT, inkling_drafter_file="dflash2.safetensors",
                                 llama_builds=fixtures.llama_builds(frozenset({"inkling2_loop"}), frozenset({"inkling2_loop"})))
        self.assertEqual((decision["choice"], decision["basis"]), ("strata-inkling", "estimate"))
        self.assertEqual(decision["calibration"]["pending"], ["strata-inkling", "llama-vulkan", "llama-hip"])
        # llama.cpp has no estimate: without the engine built, llama.cpp is what is runnable, and the choice follows it
        decision = self.evaluate(self.inkling(), builds={"llama-vulkan": True}, inkling_drafter_file="dflash2.safetensors")
        self.assertEqual(decision["choice"], "llama-vulkan")
        self.assertFalse(decision["engines"]["strata-inkling"]["runnable"])

    def test_not_built(self):
        row = self.row(builds={})
        self.assertTrue(row["eligible"])
        self.assertFalse(row["runnable"])
        warning = next(w for w in row["warnings"] if w["code"] == "engine_not_built")
        self.assertEqual(warning["params"], {"engine": "strata-inkling"})
        self.assertIn("scripts/build-strata.sh", warning["message"])

    def test_the_row_says_when_there_is_no_drafter(self):
        row = self.row(drafter=False)
        self.assertTrue(row["runnable"])  # a warning, not a gate
        self.assertEqual(warning_codes(row), ["no_drafter"])
        self.assertEqual(row["config"]["drafter"], "off")
        # a drafter that is off in the configuration is the user's choice: nothing is missing
        off = self.row(drafter=True, inkling_drafting="off")
        self.assertEqual((warning_codes(off), off["config"]["drafter"]), ([], "off"))
        off = self.row(drafter=False, inkling_drafting="off")
        self.assertEqual((warning_codes(off), off["config"]["drafter"]), ([], "off"))
        self.assertEqual(self.row(inkling_drafting="dflash2")["config"]["drafter"], "dflash2")

    def test_context_follows_the_model_and_the_constant(self):
        self.assertEqual(self.row()["config"]["max_context"], 262144)  # the model's 1048576 is above the cap
        self.assertEqual(self.row(self.inkling(**{"inkling2_loop.context_length": 131072}))["config"]["max_context"], 131072)
        unknown = {k: v for k, v in fixtures.INKLING_META.items() if not k.endswith(".context_length")}
        path = fixtures.write_gguf(os.path.join(self.dir, "unknown.gguf"), unknown,
                                   [("token_embd.weight", (2304, 2000), "Q8_0")])
        self.assertEqual(self.row(classify.classify(path))["config"]["max_context"], 262144)  # upstream's own default
        self.assertEqual(self.row(constants={"inkling_context_tokens": 524288})["config"]["max_context"], 524288)
        self.assertEqual(self.row(constants={"inkling_context_tokens": 2097152})["config"]["max_context"], 1048576)
        # not the cap of the other engines
        self.assertEqual(self.row(constants={"context_cap_tokens": 4096})["config"]["max_context"], 262144)

    def test_memory_gate(self):
        descriptor = self.inkling()  # 14.06 GiB of weights
        small = fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096)
        row = self.row(descriptor, small)
        self.assertEqual(gate_codes(row, ok=False), ["memory"])
        self.assertTrue(row["supported"])  # a fact about this machine, not about the file
        self.assertFalse(row["eligible"])
        # the experts that do not fit the VRAM stay in RAM: eligible, with the estimate's caveat
        hybrid = self.row(descriptor, fixtures.fake_hardware(vram_mib=8192, ram_available_mib=20 * 1024))
        self.assertTrue(hybrid["eligible"])
        self.assertIn("experts_in_ram", warning_codes(hybrid))
        self.assertGreater(hybrid["estimate"]["memory"]["ram_gib"], 7)
        self.assertEqual(hybrid["estimate"]["memory"]["vram_gib"], 6.29)  # 8192 - 512 - 1240 MiB
        # the system keeps inkling_ram_left_gib of the RAM: 14.1 GiB of weights, 6.3 usable VRAM, 20 - 6 GiB of RAM
        tight = self.row(descriptor, fixtures.fake_hardware(vram_mib=8192, ram_available_mib=12 * 1024))
        self.assertFalse(tight["eligible"])
        whole = self.row(descriptor, fixtures.fake_hardware(vram_mib=32624))
        self.assertNotIn("experts_in_ram", warning_codes(whole))

    def test_display_reserve(self):
        descriptor = self.inkling()
        plain = self.row(descriptor, fixtures.fake_hardware(vram_mib=16 * 1024))
        self.assertNotIn("display_on_gpu", warning_codes(plain))
        self.assertNotIn("experts_in_ram", warning_codes(plain))  # 16 GiB: 14.1 GiB of weights fit the 14.3 GiB usable
        shown = self.row(descriptor, fixtures.fake_hardware(vram_mib=16 * 1024, display=True))
        self.assertIn("display_on_gpu", warning_codes(shown))
        self.assertIn("experts_in_ram", warning_codes(shown))  # 3 GiB of the card stay with the desktop

    def test_the_reserve_is_what_the_card_holds_when_it_is_read(self):
        # 18 GiB less the runtime (512), upstream's 1240 and the 3072 of a connected display that cannot be read: 13.3 GiB, under the 14.06 of the
        # weights; with the desktop's 800 MiB read, 1184 are reserved and 15.1 GiB are usable
        descriptor = self.inkling()
        floor = self.row(descriptor, fixtures.fake_hardware(vram_mib=18 * 1024, display=True))
        read = self.row(descriptor, fixtures.fake_hardware(vram_mib=18 * 1024, display=True, vram_used_mib=800))
        self.assertIn("experts_in_ram", warning_codes(floor))
        self.assertNotIn("experts_in_ram", warning_codes(read))
        self.assertEqual(floor["gates"][-1]["params"]["vram_gib"], round((18 * 1024 - 512 - 1240 - 3072) / 1024, 2))
        self.assertEqual(read["gates"][-1]["params"]["vram_gib"], round((18 * 1024 - 512 - 1240 - 800 - 384) / 1024, 2))

    def test_unknown_hardware_is_not_a_failure(self):
        row = self.row(hardware=fixtures.fake_hardware(vram_mib=0))
        self.assertTrue(row["eligible"])
        self.assertIn("hardware_unknown", warning_codes(row))
        self.assertEqual(row["estimate"]["memory"]["ram_gib"], 0.0)

    def test_estimate_constants(self):
        row = self.row(constants={"inkling_decode_tok_s": 120.0, "inkling_prefill_tok_s": 3000.0})
        self.assertEqual((row["estimate"]["decode_tok_s"], row["estimate"]["prefill_tok_s"]), (120.0, 3000.0))
        for name in ("inkling_decode_tok_s", "inkling_prefill_tok_s", "inkling_context_tokens", "inkling_workspace_mib",
                     "inkling_ram_left_gib"):
            self.assertIn(name, matrix.COST_CONSTANTS)


class LlamaContextTest(MatrixTest):
    """What llama.cpp needs per context token, and the context the matrix suggests from it. The model has the shape
    of Qwen4-35B-A3B (qwen4exp on llama.cpp): 41 layers of which one in four is full attention (10 and the MTP layer, 11
    in all), 2 K/V heads of 256 values, an indexer of 4 heads and 128 values that pools 4 tokens into a key, an MTP
    head, and a small vocabulary, so that no MTP draft vocabulary list matches it."""

    Q4_0 = 18 / 32  # bytes per K/V element, as llama.cpp stores q4_0
    KV = {"llama_kv_bytes": {"llama-vulkan": Q4_0}}

    def qwen4(self, name="qwen4.gguf", output=True, **metadata):
        meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41, "qwen4exp.embedding_length": 2048,
                "qwen4exp.attention.head_count_kv": 2, "qwen4exp.attention.key_length": 256,
                "qwen4exp.full_attention_interval": 4, "qwen4exp.context_length": 1048576,
                "qwen4exp.nextn_predict_layers": 1, "qwen4exp.attention.indexer.head_count": 4,
                "qwen4exp.attention.indexer.key_length": 128, "qwen4exp.attention.indexer.top_k": 2048,
                "qwen4exp.attention.compress_ratios": ([0, 0, 0, 4] * 10 + [0]),
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
                "tokenizer.ggml.tokens": ["t%d" % i for i in range(1000)], **metadata}
        meta = {key: value for key, value in meta.items() if value is not None}
        tensors = [("token_embd.weight", (2048, 1000), "Q8_0"), ("per_layer_token_embd.weight", (7680, 1000), "I8"),
                   ("blk.0.attn_qkv.weight", (2048, 8192), "Q4_K")]
        if output:
            tensors.append(("output.weight", (2048, 1000), "Q8_0"))
        return classify.classify(fixtures.write_gguf(os.path.join(self.dir, name), meta, tensors))

    def costs(self, descriptor, kv_bytes=Q4_0, ubatch=None, flavour="llama-vulkan", **constants):
        return matrix._llama_bytes_per_token(descriptor, matrix.constants(constants), kv_bytes, flavour, ubatch)

    def test_bytes_per_token_of_a_model_with_an_indexer(self):
        d = self.qwen4()
        # K/V: 11 layers x 2 (K, V) x 2 heads x 256 values x 18/32 bytes = 6336; the indexer's cache: 11 layers x 2 x 128
        # values x 18/32 = 1584; the compute buffers of the target's context and of the MTP draft's: each
        # 512 (-ub) x 4 heads x 4 bytes / 4 tokens a key = 2048 for the scores, plus 300 = 2348, so 4696
        self.assertEqual(self.costs(d), 6336 + 1584 + 2 * (2048 + 300))
        self.assertEqual(self.costs(d), 12616)
        # -ub 256: 256 x 4 x 4 / 4 = 1024 + 300 = 1324 in each of the two contexts; -ub 128: 512 + 300 = 812; None is llama-server's 512
        self.assertEqual(self.costs(d, ubatch=512), 12616)
        self.assertEqual(self.costs(d, ubatch=256), 6336 + 1584 + 2 * 1324)
        self.assertEqual(self.costs(d, ubatch=128), 6336 + 1584 + 2 * 812)
        self.assertEqual(self.costs(d, ubatch=128), 9544)
        # without MTP drafts only the target's context exists, 2348 once, and llama.cpp loads no MTP block: 10 layers cache, not 11 (576 of K/V and 144 of index each)
        self.assertEqual(self.costs(d, llama_mtp_draft_tokens=0), 5760 + 1440 + 2348)
        self.assertEqual(self.costs(self.qwen4(name="nomtp.gguf", **{"qwen4exp.nextn_predict_layers": None})),
                         6336 + 1584 + 2348)  # a file with no head has 41 layers of its own
        # an f16 K/V cache: 11 x 2 x 2 x 256 x 2 = 22528, 11 x 2 x 128 x 2 = 5632
        self.assertEqual(self.costs(d, kv_bytes=2.0), 22528 + 5632 + 2 * (2048 + 300))

    def test_the_kv_rows_of_a_context_token(self):
        # what llama.cpp keeps where the layer is, on the card or on the host: the rows of the K/V type, an indexer's keys among them. The masks, the scores and the rest of the compute buffers
        # are the card's whichever layers are there, and so is llama-hip's growth
        def rows(descriptor, drafter="mtp", flavour="llama-vulkan", kv_bytes=self.Q4_0):
            return matrix._llama_kv_rows_bytes(descriptor, matrix.constants(), kv_bytes, flavour, drafter)

        dense = self.dense()  # every layer caches every token: 73,728 of the 74,752 bytes that a token costs
        self.assertEqual([rows(dense), rows(dense, kv_bytes=2.0), rows(dense, flavour="llama-hip")], [64 * 2 * 4 * 256 * size for size in (18 / 32, 2, 18 / 32)])
        hybrid = self.qwen4()  # one layer in four, and the MTP head's when it drafts
        self.assertEqual([rows(hybrid, drafter) for drafter in ("mtp", None)], [6336 + 1584, 5760 + 1440])
        self.assertEqual(rows(classify.classify(fixtures.deepseek41_gguf(self.dir))), 900)  # its four source layers
        nemochonk = classify.classify(fixtures.nemochonk_gguf(self.dir))
        self.assertEqual([rows(nemochonk, drafter, "llama-next-hip") for drafter in ("mtp", None)], [9 * 360, 8 * 360])  # its attention layers
        self.assertEqual(rows(classify.classify(fixtures.swa_gguf(self.dir))), 13 * 288)  # the layers of the full attention: the window's cache does not grow
        self.assertEqual(rows(classify.classify(fixtures.small_gguf(self.dir))), 0)  # a header that sizes no context token

    def test_a_model_without_an_indexer_costs_its_kv_rows_and_the_mask(self):
        # the mask of the K/V, 2 bytes for each of the 512 rows of a micro-batch, in the target's context and in the MTP head's: no scores and no compute term of the indexer's kind
        for name, metadata in (("none.gguf", {"qwen4exp.attention.indexer.head_count": None,
                                              "qwen4exp.attention.indexer.key_length": None,
                                              "qwen4exp.attention.compress_ratios": None}),
                               ("nopool.gguf", {"qwen4exp.attention.compress_ratios": [0] * 41}),
                               ("twopools.gguf", {"qwen4exp.attention.compress_ratios": [0, 4, 128] * 13 + [0, 0]})):
            self.assertEqual(self.costs(self.qwen4(name=name, **metadata)), 6336 + 2 * 1024, name)
        self.assertEqual(self.costs(classify.classify(fixtures.dense_gguf(self.dir)), kv_bytes=2.0),
                         64 * 2 * 4 * 256 * 2 + 1024)  # 64 layers, all with K/V: 64 x 2 x 4 heads x 256 values x 2 bytes; one context

    def test_llama_hip_takes_more_than_vulkan(self):
        d = self.qwen4()
        costs = matrix.constants()
        self.assertEqual(matrix._llama_backend_terms("llama-vulkan", costs), (0, 0))  # Vulkan's measurements are the baseline
        self.assertEqual(matrix._llama_backend_terms("llama-hip", costs),
                         (costs["llama_hip_workspace_mib"] << 20, costs["llama_hip_compute_bytes_per_token"]))
        self.assertEqual((costs["llama_hip_workspace_mib"], costs["llama_hip_compute_bytes_per_token"]), (965, 1900))
        # more in each of the two llama.cpp contexts, at every -ub (the term is not taken to shrink with it)
        self.assertEqual(self.costs(d, flavour="llama-hip"), 12616 + 2 * 1900)
        self.assertEqual(self.costs(d, ubatch=256, flavour="llama-hip"), 10568 + 2 * 1900)
        self.assertEqual(self.costs(d, ubatch=128, flavour="llama-hip"), 9544 + 2 * 1900)
        self.assertEqual(self.costs(d, ubatch=128, flavour="llama-hip"), 13344)
        self.assertEqual(self.costs(d, flavour="llama-hip", llama_mtp_draft_tokens=0), 5760 + 1440 + 2348 + 1900)  # one context, and the trunk's layers
        # a model without an indexer has no compute term of the indexer's kind: its K/V rows and their mask on Vulkan; but llama-hip's buffers grow faster
        # than Vulkan's whatever the model, in each context: huihui's Qwen3.5-4B (no indexer, one context) took 1429 MiB more on HIP than on
        # Vulkan at 262144 tokens, 965 + 1853 bytes x 262144 (1428 MiB), and Qwen3.5-4B with an MTP head (two contexts) 1539 to 1710 MiB at 131072
        plain = self.qwen4(name="plain.gguf", **{"qwen4exp.attention.indexer.head_count": None,
                                                 "qwen4exp.attention.indexer.key_length": None})
        self.assertEqual(self.costs(plain, flavour="llama-vulkan"), 6336 + 2 * 1024)
        self.assertEqual(self.costs(plain, flavour="llama-hip"), 6336 + 2 * (1024 + 1900))
        self.assertEqual(self.costs(plain, flavour="llama-hip", llama_mtp_draft_tokens=0), 5760 + 1024 + 1900)  # one context without drafts
        self.assertEqual(self.costs(classify.classify(fixtures.dense_gguf(self.dir)), kv_bytes=2.0, flavour="llama-hip"), 64 * 2 * 4 * 256 * 2 + 1024 + 1900)
        # the fixed part comes off the usable VRAM, for every model; a display's reserve and the desktop's are Vulkan's too
        hardware = fixtures.fake_hardware(vram_mib=24560)
        usable = {flavour: matrix._llama_memory(d, matrix.Context(hardware, {}, costs), flavour)["usable"]
                  for flavour in ("llama-vulkan", "llama-hip")}
        self.assertEqual(usable["llama-vulkan"] - usable["llama-hip"], 965 << 20)
        self.assertEqual(matrix._llama_memory(plain, matrix.Context(hardware, {}, costs), "llama-vulkan")["usable"], usable["llama-vulkan"])

    def test_the_other_clients_of_the_card_are_reserved_by_what_they_hold_and_not_by_a_connector(self):
        # 2026-12-13/14: the desktop held 728 to 817 MiB of the card with a display connected and without one, and the matrix kept 3072 for it when
        # the connector said so (five expert blocks of Qwen4 on the CPU, prompt reading halved) and nothing when it did not (the card ended 83 to
        # 275 MiB free). It reserves what the card holds for others, plus `display_margin_mib`, whatever a connector says; the 3072 is the floor of a
        # card whose use cannot be read
        d = self.qwen4()
        costs = matrix.constants()
        gpu_weights = d["bytes"]["weights"] - d["bytes"]["host_only"] - d["bytes"]["token_embd"]
        reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"]
        vram_mib = reserve + -(-(gpu_weights + 200000 * 12616) // (1 << 20)) + 4096  # room for 200000 tokens at -ub 512, and 4 GiB more
        constants = {"context_cap_tokens": 1 << 20}

        def context(used, display):
            hardware = fixtures.fake_hardware(vram_mib=vram_mib, vram_used_mib=used, display=display)
            return self.evaluate(d, hardware, constants=constants, **self.KV)["engines"]["llama-vulkan"]["config"]

        def expected(held):  # the context the room holds at -ub 128 (9544 bytes a token), floored to 1024, with `held` MiB beside the reserve
            return (((vram_mib - reserve - held) << 20) - gpu_weights) // 9544 // 1024 * 1024

        self.assertEqual(costs["display_margin_mib"], 384)
        self.assertEqual(context(None, False)["max_context"], expected(0))  # nothing read, no display: as before
        self.assertEqual(context(None, True)["max_context"], expected(3072))  # nothing read, a display: the floor
        for display in (False, True):  # 800 MiB read: 800 and the margin, the connector is not asked
            self.assertEqual(context(800, display)["max_context"], expected(800 + 384), display)
        self.assertEqual(context(0, False)["max_context"], expected(384))  # an idle card keeps the margin
        self.assertGreater(context(800, True)["max_context"], context(None, True)["max_context"])  # 3 GiB of guess became 1.2 GiB of reading
        self.assertLess(context(800, False)["max_context"], context(None, False)["max_context"])  # and the compositor of a flag that said no is counted
        self.assertEqual(context(800, True), context(800, False))  # the flag changes nothing in the row once the card is read
        # the constants are the user's
        hardware = fixtures.fake_hardware(vram_mib=vram_mib, vram_used_mib=800)
        row = self.evaluate(d, hardware, constants={**constants, "display_margin_mib": 0}, **self.KV)["engines"]["llama-vulkan"]
        self.assertEqual(row["config"]["max_context"], expected(800))
        # the reserve is the same in the media and strata-inkling rows
        ctx = matrix.Context(fixtures.fake_hardware(vram_used_mib=800, display=True), {}, costs)
        self.assertEqual((ctx.others_mib, ctx.desktop_reserve_mib()), (800, 800 + 384))
        for used, display, mib in ((None, True, 3072), (None, False, 0), (0, False, 384), (0, True, 384)):
            ctx = matrix.Context(fixtures.fake_hardware(vram_used_mib=used, display=display), {}, costs)
            self.assertEqual(ctx.desktop_reserve_mib(), mib, (used, display))

    def test_the_display_warning_says_what_is_reserved(self):
        d = self.qwen4()
        shown = self.evaluate(d, fixtures.fake_hardware(vram_mib=24560, vram_used_mib=800, display=True), **self.KV)["engines"]["llama-vulkan"]
        warning = next(w for w in shown["warnings"] if w["code"] == "display_on_gpu")
        self.assertEqual((warning["params"]["reserve_mib"], warning["params"]["held_mib"]), (1184, 800))
        self.assertIn("1184 MiB of VRAM stay reserved for the desktop", warning["message"])
        self.assertIn("800 MiB that the card holds now", warning["message"])
        floor = self.evaluate(d, fixtures.fake_hardware(vram_mib=24560, display=True), **self.KV)["engines"]["llama-vulkan"]
        warning = next(w for w in floor["warnings"] if w["code"] == "display_on_gpu")
        self.assertEqual((warning["params"]["reserve_mib"], warning["params"]["held_mib"]), (3072, None))
        self.assertIn("cannot be read, so the floor stands", warning["message"])

    def test_context_follows_the_cost_of_a_token(self):
        d = self.qwen4()
        costs = matrix.constants()
        gpu_weights = d["bytes"]["weights"] - d["bytes"]["host_only"] - d["bytes"]["token_embd"]
        reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"]
        vram_mib = reserve + -(-(gpu_weights + 200000 * 12616) // (1 << 20))  # room for 200000 tokens at -ub 512, and 83 more
        row = self.evaluate(d, fixtures.fake_hardware(vram_mib=vram_mib), constants={"context_cap_tokens": 1 << 20},
                            **self.KV)["engines"]["llama-vulkan"]
        # no -ub holds the cap whole: the smallest, 128, costs 9544 bytes a token, and the room divides by that, floored to 1024
        room = (vram_mib - reserve) * (1 << 20) - gpu_weights
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"]), (room // 9544 // 1024 * 1024, 128))
        self.assertEqual(row["config"]["max_context"], 264192)
        self.assertEqual(row["config"]["spec"], 1)
        # the same file without the indexer's terms would have been given what its K/V rows and their mask in two contexts allow:
        # 200000 x 12616 / 8384 = 300954 tokens, 293 x 1024, and no -ub to choose
        no_indexer = self.qwen4(name="plain.gguf", **{"qwen4exp.attention.indexer.head_count": None,
                                                      "qwen4exp.attention.indexer.key_length": None})
        row = self.evaluate(no_indexer, fixtures.fake_hardware(vram_mib=vram_mib),
                            constants={"context_cap_tokens": 1 << 20}, **self.KV)["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"]), (300032, None))  # 293 x 1024
        # the cap and the model's own context length still bound it, and then the default -ub holds it
        row = self.evaluate(d, fixtures.fake_hardware(vram_mib=vram_mib), **self.KV)["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"]), (65536, 512))

    def test_token_embd_stays_in_host_memory(self):
        d = self.qwen4()
        embd, tables = d["bytes"]["token_embd"], d["bytes"]["host_only"]
        self.assertEqual((embd, tables), (2048 // 32 * 34 * 1000, 7680 * 1000))  # Q8_0: 34 bytes a block of 32
        memory = matrix._llama_memory(d, matrix.Context(fixtures.fake_hardware(), {}, matrix.constants()), "llama-vulkan")
        self.assertEqual(memory["gpu_weights"], d["bytes"]["weights"] - tables - embd)
        # the host-weights gate and warning name the PLE table, not token_embd: one row of it is read a token
        place = matrix._llama_placement(d, memory)
        self.assertEqual((place["host"], place["fits"]), (tables, True))
        # no output.weight: token_embd is the LM head too and llama.cpp puts a copy of it on the GPU
        tied = self.qwen4(name="tied.gguf", output=False)
        self.assertTrue(tied["output_tied"])
        memory = matrix._llama_memory(tied, matrix.Context(fixtures.fake_hardware(), {}, matrix.constants()), "llama-vulkan")
        self.assertEqual(memory["gpu_weights"], tied["bytes"]["weights"] - tied["bytes"]["host_only"])

    def test_a_dense_model_fits_by_the_weights_that_go_to_the_gpu(self):
        d = classify.classify(fixtures.dense_gguf(self.dir))
        costs = matrix.constants()
        reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"]
        # token_embd (Q8_0, 5120 x 248320, 1.2 GB) is not on the GPU: a card that holds the rest holds the model
        gpu_weights = d["bytes"]["weights"] - d["bytes"]["token_embd"]
        self.assertGreater(d["bytes"]["token_embd"], 1 << 30)
        vram_mib = reserve + gpu_weights // (1 << 20) + 1
        row = self.evaluate(d, fixtures.fake_hardware(vram_mib=vram_mib), builds=ALL_BUILT)["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["gpu_layers"], row["gates"], row["warnings"]), (None, [], []))
        row = self.evaluate(d, fixtures.fake_hardware(vram_mib=vram_mib - 1300), builds=ALL_BUILT)["engines"]["llama-vulkan"]
        self.assertGreater(row["config"]["gpu_layers"], 0)  # 1300 MiB less than that: layers move to the CPU


class LlamaPlanTest(MatrixTest):
    """The -ub, the experts kept in RAM and the context llama.cpp is asked for (`_llama_plan`): a model of Qwen4-35B-A3B's shape,
    41 layers with 256 experts, an indexer and an MTP head, sized by its own header so that the numbers below are the formulas'."""

    Q4_0 = 18 / 32
    KV = {"llama_kv_bytes": {"llama-vulkan": Q4_0}}
    PER = {512: 12616, 256: 10568, 128: 9544}  # bytes a context token costs at each -ub (LlamaContextTest.test_bytes_per_token...)
    HIP_PER = {ubatch: per + 2 * 1900 for ubatch, per in PER.items()}  # llama-hip: 1900 bytes more in each of the two contexts
    CONTEXT = 131072

    def setUp(self):
        super().setUp()
        self.d = classify.classify(fixtures.qwen4_gguf(self.dir))
        costs = matrix.constants()
        self.reserve = costs["vram_runtime_reserve_mib"] + costs["llama_workspace_mib"]
        b = self.d["bytes"]
        self.weights = b["weights"] - b["host_only"] - b["token_embd"]  # what goes to the GPU: output.weight is there
        self.experts, self.layers = b["experts"], self.d["params"]["layers"]
        # a trunk layer's experts, the first of the real per-layer sizes: the MTP block's (blk.40, Q4_K throughout) are 1.19 times as many
        self.per_layer = b["experts_by_layer"][0]
        self.assertEqual(b["experts_by_layer"][:40], [self.per_layer] * 40)

    def row(self, vram_bytes, descriptor=None, flavour="llama-vulkan", **options):
        """The `flavour` row on a card whose usable VRAM is `vram_bytes` (the reserves are added to it, llama-hip's own too)."""
        reserve = self.reserve + (matrix.constants()["llama_hip_workspace_mib"] if flavour == "llama-hip" else 0)
        hardware = fixtures.fake_hardware(vram_mib=reserve + -(-int(vram_bytes) // (1 << 20)))
        constants = {"context_cap_tokens": self.CONTEXT, **options.pop("constants", {})}
        return self.evaluate(descriptor or self.d, hardware, constants=constants,
                             llama_kv_bytes={flavour: self.Q4_0}, **options)["engines"][flavour]

    def test_the_largest_ubatch_that_holds_the_context_whole(self):
        for ubatch in (512, 256, 128):
            row = self.row(self.weights + self.CONTEXT * self.PER[ubatch])
            self.assertEqual((row["config"]["ubatch"], row["config"]["max_context"], row["config"]["cpu_moe_layers"]),
                             (ubatch, self.CONTEXT, None), ubatch)
            self.assertEqual(row["config"]["gpu_layers"], None)
        row = self.row(self.weights + 10 * self.CONTEXT * self.PER[512])  # a card with room to spare keeps llama-server's default
        self.assertEqual(row["config"]["ubatch"], 512)

    def test_experts_move_to_ram_before_the_context_shrinks(self):
        # 4 MiB short of -ub 128's need: one layer's experts go to RAM, at -ub 128 (the smallest), the context kept
        short = self.weights + self.CONTEXT * self.PER[128] - (4 << 20)
        row = self.row(short)
        self.assertEqual((row["config"]["ubatch"], row["config"]["max_context"], row["config"]["cpu_moe_layers"]),
                         (128, self.CONTEXT, 1))
        self.assertIn("host_weights", warning_codes(row))
        self.assertTrue(row["eligible"])
        # 1.5 layers short: two layers
        row = self.row(self.weights + self.CONTEXT * self.PER[128] - 1.5 * self.per_layer)
        self.assertEqual(row["config"]["cpu_moe_layers"], 2)
        # the fewest layers: a few bytes over the room of one layer is still one
        row = self.row(self.weights + self.CONTEXT * self.PER[128] - self.per_layer + (4 << 20))
        self.assertEqual(row["config"]["cpu_moe_layers"], 1)
        row = self.row(self.weights + self.CONTEXT * self.PER[128] - self.per_layer - (4 << 20))
        self.assertEqual(row["config"]["cpu_moe_layers"], 2)

    def host_gate(self, row):
        return next(g for g in row["gates"] if g["code"] == "host_layers")

    def test_layers_that_a_start_asks_for_are_planned_as_asked_and_fewer_than_the_plan_needs_are_refused(self):
        """A start option `cpu_moe_layers` (--n-cpu-moe) is planned the way `ubatch` is: `--n-cpu-moe` is the fewest first layers whose real sizes make the weights and the
        context fit the card, so one layer fewer leaves more on it than the matrix computed to fit (the start fails at the load or, on HIP, at the first long prompt), and more
        layers are experts on the host that the RAM gate counts. `knobs.placement_problem` said this for the catalog's arms (`moe_less`); the matrix says it for every start."""
        short = self.weights + self.CONTEXT * self.PER[128] - 1.5 * self.per_layer  # two layers' experts leave, at -ub 128
        plan = self.row(short)
        self.assertEqual((plan["config"]["ubatch"], plan["config"]["cpu_moe_layers"]), (128, 2))
        self.assertNotIn("host_layers", gate_codes(plan))  # a start that asks for nothing is judged by the plan alone
        fewer = self.row(short, llama_cpu_moe_layers=1)
        self.assertEqual((fewer["eligible"], fewer["runnable"]), (False, False))
        refusal = self.host_gate(fewer)
        self.assertEqual((refusal["ok"], refusal["kind"], refusal["params"]["asked"], refusal["params"]["needed"]), (False, "resource", 1, 2))
        self.assertIn("--n-cpu-moe 1", refusal["message"])
        self.assertIn("at least 2", refusal["message"])
        self.assertIn("-ub 128", refusal["message"])
        self.assertEqual(self.row(short, llama_cpu_moe_layers=0)["eligible"], False)  # no layer on the host is fewer too
        same = self.row(short, llama_cpu_moe_layers=2)
        self.assertEqual((same["eligible"], self.host_gate(same)["ok"], same["config"]["cpu_moe_layers"]), (True, True, 2))
        self.assertEqual(same["gates"][0]["params"]["host_gib"], plan["gates"][0]["params"]["host_gib"])
        more = self.row(short, llama_cpu_moe_layers=5)
        self.assertEqual((more["eligible"], self.host_gate(more)["ok"], more["config"]["cpu_moe_layers"]), (True, True, 5))
        self.assertAlmostEqual(more["gates"][0]["params"]["host_gib"] - plan["gates"][0]["params"]["host_gib"], 3 * self.per_layer / (1 << 30), delta=0.02)  # the RAM counts the five

    def test_the_vram_of_a_start_with_fewer_layers_than_the_plan_is_the_start_s_and_not_the_plan_s(self):
        # the row keeps the plan's count in its config and refuses the start (`host_layers`), but `engine_vram` is of the start that was asked: the experts of the layers that
        # it leaves on the card are in it, so that it can be compared with what an arm that ran so held
        short = self.weights + self.CONTEXT * self.PER[128] - 1.5 * self.per_layer
        plan = self.row(short)
        self.assertEqual(plan["config"]["cpu_moe_layers"], 2)
        for asked, host, eligible in ((0, 2, False), (1, 2, False), (2, 2, True), (5, 5, True)):
            row = self.row(short, llama_cpu_moe_layers=asked)
            self.assertEqual((row["config"]["cpu_moe_layers"], row["eligible"]), (host, eligible), asked)
            self.assertEqual(row["engine_vram"]["fixed_bytes"] - plan["engine_vram"]["fixed_bytes"], (2 - asked) * self.per_layer, asked)
            self.assertEqual(row["engine_vram"]["context_bytes_per_token"], self.PER[128], asked)
            self.assertEqual(row["engine_vram"]["vram_bytes"], row["engine_vram"]["fixed_bytes"] + self.CONTEXT * self.PER[128], asked)

    def test_a_larger_ubatch_needs_more_layers_than_the_plan_and_the_row_for_the_pair_says_how_many(self):
        """`ub1024p2` of the catalog is `-ub 1024` and two layers more than the base's: the compute buffers of an indexer grow with -ub for every cached token, so the matrix's own
        count for -ub 1024 is what decides whether the layers the arm carries pay for it (the knob's estimate was a guess, and a short one failed at the start)."""
        short = self.weights + self.CONTEXT * self.PER[128] - 1.5 * self.per_layer
        base = self.row(short)["config"]["cpu_moe_layers"]
        needed = self.row(short, llama_ubatch=1024)["config"]["cpu_moe_layers"]  # the plan's own answer for -ub 1024 when the layers are not asked
        self.assertGreater(needed, base)  # the compute buffers of -ub 1024 take two layers' experts more than -ub 128's
        for asked, ok in ((base, False), (needed - 1, False), (needed, True), (needed + 3, True)):
            row = self.row(short, llama_ubatch=1024, llama_cpu_moe_layers=asked)
            self.assertEqual((row["eligible"], self.host_gate(row)["ok"]), (ok, ok), asked)
            self.assertEqual(row["config"]["ubatch"], 1024)
            if not ok:
                self.assertEqual((self.host_gate(row)["params"]["needed"], self.host_gate(row)["params"]["ubatch"]), (needed, 1024))
                self.assertIn("-ub 1024", self.host_gate(row)["message"])
        self.assertEqual(self.row(short, llama_ubatch=1024, llama_cpu_moe_layers=needed + 3)["config"]["cpu_moe_layers"], needed + 3)

    def test_layers_asked_on_a_card_that_holds_the_model_whole_keep_those_experts_on_the_host(self):
        whole = self.row(self.weights + 10 * self.CONTEXT * self.PER[512])
        self.assertIsNone(whole["config"]["cpu_moe_layers"])
        self.assertNotIn("host_layers", gate_codes(whole))
        asked = self.row(self.weights + 10 * self.CONTEXT * self.PER[512], llama_cpu_moe_layers=3)
        self.assertEqual((asked["config"]["cpu_moe_layers"], asked["eligible"], self.host_gate(asked)["ok"]), (3, True, True))
        self.assertIn("host_weights", warning_codes(asked))
        self.assertEqual(self.row(self.weights + 10 * self.CONTEXT * self.PER[512], llama_cpu_moe_layers=0)["config"]["cpu_moe_layers"], None)

    def test_asked_layers_mean_nothing_to_a_model_without_experts(self):
        dense = self.dense()
        base = self.evaluate(dense, llama_cpu_moe_layers=3)["engines"]["llama-vulkan"]
        self.assertNotIn("host_layers", gate_codes(base))
        self.assertEqual(base["config"]["cpu_moe_layers"], self.evaluate(dense)["engines"]["llama-vulkan"]["config"]["cpu_moe_layers"])

    def layers_for(self, short):
        """The layers of experts that go to RAM when the card is `short` bytes under what the context needs (row() rounds the card up by
        less than a MiB: the count must not depend on that)."""
        fewest, most = -(-(short - (1 << 20)) // int(self.per_layer)), -(-short // int(self.per_layer))
        self.assertEqual(fewest, most)
        return most

    def test_llama_hip_is_planned_with_its_own_terms(self):
        # the card that Vulkan fills at -ub 128 with the whole context (row() adds llama-hip's fixed VRAM to llama-hip's card): llama-hip
        # needs 1900 bytes a token more in each of the two contexts, and the experts of the layers that make it up go to RAM
        card = self.weights + self.CONTEXT * self.PER[128]
        vulkan, hip = self.row(card), self.row(card, flavour="llama-hip")
        self.assertEqual((vulkan["config"]["ubatch"], vulkan["config"]["cpu_moe_layers"]), (128, None))
        self.assertEqual((hip["config"]["ubatch"], hip["config"]["max_context"]), (128, self.CONTEXT))
        self.assertEqual(hip["config"]["cpu_moe_layers"], self.layers_for(self.CONTEXT * 2 * 1900))
        self.assertGreater(hip["config"]["cpu_moe_layers"], 0)
        self.assertIn("host_weights", warning_codes(hip))
        self.assertTrue(hip["eligible"])
        # the card that holds the context whole on llama-hip takes the -ub its own per-token cost allows; the same card on Vulkan
        # would take 512 for the two smaller ones (Vulkan's 12616 bytes a token fit under llama-hip's 13344 at -ub 128)
        for ubatch in (512, 256, 128):
            card = self.weights + self.CONTEXT * self.HIP_PER[ubatch]
            row = self.row(card, flavour="llama-hip")
            self.assertEqual((row["config"]["ubatch"], row["config"]["cpu_moe_layers"]), (ubatch, None), ubatch)
            self.assertEqual(self.row(card)["config"]["ubatch"], 512, ubatch)
        # the fixed part alone: a card with llama-hip's per-token room but without its 965 MiB leaves it that much short
        hardware = fixtures.fake_hardware(vram_mib=self.reserve + -(-(self.weights + self.CONTEXT * self.HIP_PER[128]) // (1 << 20)))
        row = self.evaluate(self.d, hardware, constants={"context_cap_tokens": self.CONTEXT},
                            llama_kv_bytes={"llama-hip": self.Q4_0})["engines"]["llama-hip"]
        self.assertEqual((row["config"]["ubatch"], row["config"]["cpu_moe_layers"]), (128, self.layers_for(965 << 20)))
        # an explicit context is planned for the same way, and a model without an indexer pays llama-hip's growth too, in each of its contexts
        # (the two of an MTP head): huihui's Qwen3.5-4B, which has no indexer, took 1429 MiB more on HIP than on Vulkan at 262144 tokens
        plain = classify.classify(fixtures.qwen4_gguf(self.dir, stem="plain", **{
            "qwen4exp.attention.indexer.head_count": None, "qwen4exp.attention.indexer.key_length": None,
            "qwen4exp.attention.compress_ratios": None}))
        contexts = 2 if plain["mtp"] else 1
        self.assertEqual(contexts, 2)
        vulkan = 6336 + contexts * 1024  # the K/V rows and their mask in each context
        card = self.weights + self.CONTEXT * (vulkan + contexts * 1900)
        for kwargs in ({}, {"max_context": self.CONTEXT}):
            self.assertEqual(self.row(card, descriptor=plain, flavour="llama-hip", **kwargs)["config"]["cpu_moe_layers"], None)
        short = self.row(self.weights + self.CONTEXT * vulkan, descriptor=plain, flavour="llama-hip", max_context=self.CONTEXT)["config"]
        self.assertEqual(short["cpu_moe_layers"], self.layers_for(self.CONTEXT * contexts * 1900))  # what Vulkan needs leaves it short
        self.assertIsNone(self.row(self.weights + self.CONTEXT * vulkan, descriptor=plain, max_context=self.CONTEXT)["config"]["cpu_moe_layers"])  # Vulkan holds it

    def test_weights_larger_than_the_card_still_get_the_context(self):
        # half of the experts do not fit: the context's bytes are in VRAM first, 20 layers of experts follow it
        room = self.weights - self.experts / 2 + self.CONTEXT * self.PER[128]
        row = self.row(room)
        self.assertEqual((row["config"]["ubatch"], row["config"]["max_context"]), (128, self.CONTEXT))
        self.assertEqual(row["config"]["cpu_moe_layers"], 21)  # half of the experts is 20.6 trunk layers: the MTP block's are larger
        self.assertEqual(row["config"]["gpu_layers"], None)

    def test_every_expert_in_ram_and_still_too_little_room_limits_the_context(self):
        dense = self.weights - self.experts
        row = self.row(dense + 100000 * self.PER[128])  # room for 100000 tokens beside the dense part
        self.assertEqual((row["config"]["max_context"], row["config"]["cpu_moe_layers"]), (99328, self.layers))  # 100000 tokens and a little, 97 x 1024
        self.assertIn("context_limited", warning_codes(row))
        self.assertTrue(row["eligible"])
        row = self.row(dense + 100 * self.PER[128])  # not even the smallest context: the weights do not fit
        self.assertEqual(gate_codes(row, ok=False), ["memory"])
        self.assertEqual(row["config"]["max_context"], matrix.constants()["min_context_tokens"])

    def test_a_context_asked_for_is_planned_for(self):
        card = self.weights + self.CONTEXT * self.PER[256]  # -ub 256 holds the default whole
        self.assertEqual(self.row(card)["config"]["ubatch"], 256)
        smaller = self.row(card, max_context=65536)  # a shorter one needs less of everything: the default -ub
        self.assertEqual((smaller["config"]["max_context"], smaller["config"]["ubatch"]), (65536, 512))
        longer = self.row(card, max_context=2 * self.CONTEXT)  # twice as long: past what any -ub holds whole
        self.assertEqual((longer["config"]["max_context"], longer["config"]["ubatch"]), (2 * self.CONTEXT, 128))
        self.assertGreater(longer["config"]["cpu_moe_layers"], 0)  # experts leave the card for it
        # a context that the card does not hold with every expert in RAM (more than 17 GB of K/V and index): the row has the most that it holds, and says so
        long = classify.classify(fixtures.qwen4_gguf(self.dir, stem="long", **{"qwen4exp.context_length": 4 << 20}))
        beyond = self.row(card, descriptor=long, max_context=2 << 20)
        self.assertEqual((beyond["config"]["cpu_moe_layers"], "context_limited" in warning_codes(beyond)), (self.layers, True))
        self.assertTrue(1500000 < beyond["config"]["max_context"] < 2 << 20, beyond["config"])

    def test_a_context_past_the_trained_length_is_limited_to_it(self):
        # llama-server gives a slot min(-c, n_ctx_train) tokens (`server_context_impl::n_ctx_slot` in both checkouts): what is asked for past the trained length is K/V that no request
        # can use, and a client that was told of it is refused by the server where it would have compacted its conversation
        trained = self.d["params"]["max_position_embeddings"]
        self.assertEqual(trained, 1048576)
        card = self.weights + 10 * trained * self.PER[512]
        at = self.row(card, max_context=trained)
        self.assertEqual((at["config"]["max_context"], "context_limited" in warning_codes(at)), (trained, False))
        for asked in (trained + 1, 2 * trained, 8 << 20):
            row = self.row(card, max_context=asked)
            self.assertEqual((row["config"], row["engine_vram"]), (at["config"], at["engine_vram"]), asked)  # the row of the trained length
            self.assertEqual(warning_params(row, "context_limited"), {"requested": asked, "limit": trained, "trained": trained}, asked)
            message = next(w["message"] for w in row["warnings"] if w["code"] == "context_limited")
            self.assertEqual(message, "%d tokens are wanted and 1048576 is the most llama-vulkan serves here: the model's trained length" % asked)
        with mock.patch.object(matrix.Context, "others_mib", 1058):  # who holds the card says nothing of a limit of the file
            self.assertNotIn("held_mib", warning_params(self.row(2 * card, max_context=2 * trained), "context_limited"))
        # a card that holds less than the trained length says what it holds, as for any context, and that no card makes it more than that length: the one is a fact about the memory left now,
        # the other about the file (`trained`, by which overgear refuses the arm before the memory is judged). At the trained length itself there is the first alone
        dense = self.weights - self.experts
        holds = "the context does not fit the card even with every expert in host RAM: 99328 tokens at most"
        for asked, params, said in ((2 * trained, {"trained": trained}, holds + " (on any card the most is the model's trained length, 1048576 tokens)"), (trained, {}, holds)):
            short = self.row(dense + 100000 * self.PER[128], max_context=asked)
            self.assertEqual(warning_params(short, "context_limited"), {"requested": asked, "limit": 99328, **params}, asked)
            self.assertEqual(next(w["message"] for w in short["warnings"] if w["code"] == "context_limited"), said)
        # a dense model's explicit context is taken as asked up to there and no further, and what the card is does not matter: one that is not read, and a header that sizes no context token
        dense = classify.classify(fixtures.dense_gguf(self.dir))
        for descriptor, hardware in ((dense, fixtures.fake_hardware(vram_mib=8192)), (dense, fixtures.fake_hardware(vram_mib=0)),
                                     (classify.classify(fixtures.small_gguf(self.dir, **{"llama.context_length": 8192})), fixtures.fake_hardware())):
            limit = descriptor["params"]["max_position_embeddings"]
            row = self.evaluate(descriptor, hardware, max_context=1 << 20, **self.KV)["engines"]["llama-vulkan"]
            self.assertEqual((row["config"]["max_context"], warning_params(row, "context_limited")["limit"]), (limit, limit))
        # a header that gives no trained length has nothing to be judged by
        untold = classify.classify(fixtures.small_gguf(self.dir, name="untold.gguf"))
        self.assertIsNone(untold["params"]["max_position_embeddings"])
        row = self.evaluate(untold, max_context=1 << 20, **self.KV)["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["max_context"], "context_limited" in warning_codes(row)), (1 << 20, False))

    def test_a_moe_model_without_an_indexer_has_no_ubatch_to_choose(self):
        plain = classify.classify(fixtures.qwen4_gguf(self.dir, stem="plain", **{
            "qwen4exp.attention.indexer.head_count": None, "qwen4exp.attention.indexer.key_length": None,
            "qwen4exp.attention.compress_ratios": None}))
        per = 6336 + 2 * 1024  # K/V rows at q4_0 and their mask at llama-server's 512, in the target's context and the head's
        row = self.row(self.weights + self.CONTEXT * per, descriptor=plain)
        self.assertEqual((row["config"]["ubatch"], row["config"]["max_context"], row["config"]["cpu_moe_layers"]),
                         (None, self.CONTEXT, None))
        row = self.row(self.weights + self.CONTEXT * per - (4 << 20), descriptor=plain)  # the context first, here too
        self.assertEqual((row["config"]["ubatch"], row["config"]["max_context"], row["config"]["cpu_moe_layers"]),
                         (None, self.CONTEXT, 1))

    def test_a_table_beyond_llama_cpp_s_lazy_threshold_changes_the_host_weights_and_not_the_plan(self):
        # The installed Qwen4 files of UD-Q3_K_XL and UD-Q8_K_XL carry a 20.27 GiB table (the fixture's own is 7.7 MB): llama.cpp reads it from the
        # file, so it is no host RAM here, and the experts are placed as they are with the small one
        b = self.d["bytes"]
        big = {**self.d, "bytes": {**b, "host_only": 21760487424, "weights": b["weights"] + 21760487424 - b["host_only"]}}
        self.assertEqual(big["bytes"]["weights"] - big["bytes"]["host_only"], b["weights"] - b["host_only"])
        short = self.weights + self.CONTEXT * self.PER[128] - (4 << 20)  # one layer of experts out, at -ub 128
        small_row, big_row = self.row(short, builds=ALL_BUILT), self.row(short, descriptor=big, builds=ALL_BUILT)
        self.assertEqual(big_row["config"], small_row["config"])
        self.assertEqual((big_row["config"]["cpu_moe_layers"], big_row["config"]["ubatch"]), (1, 128))

        def host_gib(row):
            warned = [w["params"]["host_gib"] for w in row["warnings"] if w["code"] == "host_weights"]
            self.assertEqual(warned, [row["gates"][0]["params"]["host_gib"]])
            return warned[0]

        self.assertEqual(host_gib(small_row), round((b["host_only"] + self.per_layer) / GIB, 2))  # a table that is loaded
        self.assertEqual(host_gib(big_row), round(self.per_layer / GIB, 2))  # the layer's experts alone
        self.assertNotIn("lazy_table", warning_codes(small_row))
        self.assertIn("lazy_table", warning_codes(big_row))
        # whole on the card: the small table is still host weights and its RAM gate, the big one is neither
        whole = self.weights + self.CONTEXT * self.PER[512]
        small_row, big_row = self.row(whole, builds=ALL_BUILT), self.row(whole, descriptor=big, builds=ALL_BUILT)
        self.assertEqual((big_row["config"]["cpu_moe_layers"], big_row["gates"]), (None, []))
        self.assertEqual((warning_codes(small_row).count("host_weights"), warning_codes(big_row).count("host_weights")), (1, 0))
        self.assertEqual(warning_params(big_row, "lazy_table"), {"table_gib": round(21760487424 / GIB, 2)})

    def test_a_dense_model_keeps_its_rule(self):
        dense = classify.classify(fixtures.dense_gguf(self.dir))
        row = self.evaluate(dense, fixtures.fake_hardware(vram_mib=32624), constants={"context_cap_tokens": 1 << 20},
                            **self.KV)["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["ubatch"], row["config"]["cpu_moe_layers"]), (None, None))
        # a dense model larger than the card offloads layers by its weights, with the 32768 base context, as before
        small = self.evaluate(dense, fixtures.fake_hardware(vram_mib=8192), **self.KV)["engines"]["llama-vulkan"]
        self.assertGreater(small["config"]["gpu_layers"], 0)
        self.assertEqual((small["config"]["max_context"], small["config"]["cpu_moe_layers"]), (32768, None))
        # an explicit context is taken as asked
        asked = self.evaluate(dense, fixtures.fake_hardware(vram_mib=8192), max_context=262144, **self.KV)["engines"]["llama-vulkan"]
        self.assertEqual(asked["config"]["max_context"], 262144)
        self.assertNotIn("context_limited", warning_codes(asked))

    def test_unknown_hardware_checks_nothing(self):
        row = self.evaluate(self.d, fixtures.fake_hardware(vram_mib=0), **self.KV)["engines"]["llama-vulkan"]
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"], row["config"]["cpu_moe_layers"]), (32768, None, None))
        self.assertIn("hardware_unknown", warning_codes(row))


class LlamaDeepseek41Test(MatrixTest):
    """DeepSeek-V4.1-Flash on llama.cpp (deepseek41): the K/V of its four source layers, the compute buffers measured at -ub 512, a
    per-layer table that llama.cpp reads from the disk a row at a time, and experts mapped from the file beyond the RAM. The fixture has
    the real file's header and 40 layers of 18.75 MiB of experts, 91 MiB of dense weights on the card, a 6.1 GiB table."""

    Q4_0 = 18 / 32
    PER = 900 + 5032  # bytes a context token costs at q4_0: 3 CSA layers x 640 / 2 + 1 HCA layer x 640 values, 0.5625 bytes each; 5032 of compute
    CONTEXT = 524288
    MIB = 1 << 20
    # no prompt cache, so that the RAM these tests count is the weights' (`test_the_prompt_cache_is_ram_beside_the_weights` counts llama-server's)
    CONSTANTS = {"context_cap_tokens": CONTEXT, "llama_ram_left_gib": 0, "llama_prompt_cache_mib": 0}

    def setUp(self):
        super().setUp()
        self.d = classify.classify(fixtures.deepseek41_gguf(self.dir))
        self.dense, self.experts, self.per_layer = self.split(self.d)

    @staticmethod
    def split(d):
        """The bytes that are on the card whatever the experts do (the dense weights), the experts, and one layer's share of them."""
        b = d["bytes"]
        return b["weights"] - b["host_only"] - b["token_embd"] - b["experts"], b["experts"], b["experts"] // 40

    def costs(self, descriptor=None, kv_bytes=Q4_0, flavour="llama-vulkan", ubatch=None, **constants):
        return matrix._llama_bytes_per_token(descriptor or self.d, matrix.constants(constants), kv_bytes, flavour, ubatch)

    def row(self, usable, ram_mib=120 * 1024, descriptor=None, flavour="llama-vulkan", constants=None, **options):
        """The `flavour` row on a card with `usable` bytes beyond the 2560 MiB the default constants reserve (512 of runtime, a 2048
        workspace; llama-hip's own 965 MiB added), and `ram_mib` of RAM beyond the 0 GiB the constants leave to the system."""
        reserve = 512 + 2048 + (965 if flavour == "llama-hip" else 0)
        hardware = fixtures.fake_hardware(vram_mib=reserve + -(-int(usable) // self.MIB), ram_available_mib=ram_mib)
        return self.evaluate(descriptor or self.d, hardware, builds=ALL_BUILT, constants={**self.CONSTANTS, **(constants or {})},
                             llama_kv_bytes={flavour: self.Q4_0}, **options)["engines"][flavour]

    def test_bytes_per_token_of_the_kv_source_layers(self):
        # layers 2, 8 and 14 have code 2 (a row every 2 tokens), layer 20 code 1 (a row a token): (3 x 640 / 2 + 640) values of 18/32 bytes
        # are the 900 bytes of the engine's log (270 + 180 MiB at 524288 tokens); the compute buffers grow by 5032 bytes a token on top
        self.assertEqual(self.costs(llama_dsv41_compute_bytes_per_token=0), 900)
        self.assertEqual(self.costs(), 900 + 5032)
        self.assertEqual(matrix.constants()["llama_dsv41_compute_bytes_per_token"], 5032)
        self.assertEqual(self.CONTEXT * 900 // self.MIB, 450)
        self.assertEqual(self.costs(kv_bytes=2.0, llama_dsv41_compute_bytes_per_token=0), 3200)  # f16
        self.assertEqual(self.costs(kv_bytes=34 / 32, llama_dsv41_compute_bytes_per_token=0), 1700)  # q8_0
        # one context (no MTP head), whatever -ub: the compute growth was measured at llama-server's default and no -ub is passed
        self.assertEqual(self.costs(ubatch=128), 900 + 5032)
        # llama-hip: the compute buffers of a model with an indexer grow by 1900 bytes a token more, once
        self.assertEqual(self.costs(flavour="llama-hip"), 900 + 5032 + 1900)
        # a source layer with code 0 owns no compressed row (window only); a code the arithmetic does not know sizes nothing
        codes = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
        for name, changed, per in (("window.gguf", {20: 0}, 3 * 320 * self.Q4_0 + 5032),
                                   ("swapped.gguf", {2: 1, 8: 1, 14: 1, 20: 2}, (3 * 640 + 320) * self.Q4_0 + 5032),
                                   ("ratio4.gguf", {8: 4}, 0)):
            ratios = [changed.get(index, code) for index, code in enumerate(codes)]
            d = classify.classify(fixtures.deepseek41_gguf(self.dir, stem=name, **{"deepseek41.attention.compress_ratios": ratios}))
            self.assertEqual(self.costs(d), per, name)
        short = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="short", **{"deepseek41.attention.compress_ratios": [0, 0, 2]}))
        self.assertEqual(self.costs(short), 0)  # a source layer without a code
        # a row is both key lengths (512 + 128): with one of them missing, or a source layer that is not a layer of the codes, nothing is sized
        for stem, meta in (("nokey", {"deepseek41.attention.key_length": None}),
                           ("noindexerkey", {"deepseek41.attention.indexer.key_length": None}),
                           ("negative", {"deepseek41.attention.kv_source_layers": [-1, 8, 14, 20]}),  # not the last code, 0, of Python's -1
                           ("beyond", {"deepseek41.attention.kv_source_layers": [2, 8, 14, 43]})):  # 43 codes: layers 0 to 42
            self.assertEqual(self.costs(classify.classify(fixtures.deepseek41_gguf(self.dir, stem=stem, **meta))), 0, stem)
        # a model without kv source layers keeps its own rule: the K/V rows of every layer (40 x 2 x 1 head x 512 values) and their mask, no other compute term
        plain = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="plain", **{"deepseek41.attention.kv_source_layers": None}))
        self.assertEqual(self.costs(plain), 40 * 2 * 512 * self.Q4_0 + 1024)

    def test_the_compute_buffers_fixed_part_is_a_floor_under_the_workspace(self):
        # 1653 MiB of compute buffers at no context (the line through 262144 and 524288 tokens) is more than the 768 MiB workspace of this
        # machine's configuration: the model's reserve is 512 + 1653 there, and the default workspace (2048) is above it and stays
        hardware = fixtures.fake_hardware(vram_mib=24560)
        usable = {}
        for workspace in (768, 2048, 4096):
            costs = matrix.constants({"llama_workspace_mib": workspace})
            usable[workspace] = matrix._llama_memory(self.d, matrix.Context(hardware, {}, costs), "llama-vulkan")["usable"]
        self.assertEqual(matrix.constants()["llama_dsv41_compute_fixed_mib"], 1653)
        self.assertEqual({k: (24560 << 20) - v for k, v in usable.items()}, {768: (512 + 1653) << 20, 2048: (512 + 2048) << 20,
                                                                              4096: (512 + 4096) << 20})
        # another model keeps the workspace it is given
        qwen = classify.classify(fixtures.qwen4_gguf(self.dir))
        costs = matrix.constants({"llama_workspace_mib": 768})
        self.assertEqual((24560 << 20) - matrix._llama_memory(qwen, matrix.Context(hardware, {}, costs), "llama-vulkan")["usable"],
                         (512 + 768) << 20)

    def test_a_table_above_llama_cpp_s_lazy_threshold_is_not_memory_the_start_needs(self):
        b = self.d["bytes"]
        self.assertGreater(b["host_only"], 4 << 30)
        self.assertEqual(matrix.constants()["llama_lazy_table_min_bytes"], 4 << 30)
        memory = matrix._llama_memory(self.d, matrix.Context(fixtures.fake_hardware(), {}, matrix.constants()), "llama-vulkan")
        # not on the GPU (the whole 6.1 GiB table stays out of its share), and not RAM either: llama.cpp reads its rows from the file
        self.assertEqual((memory["lazy_table"], memory["ram_tables"]), (b["host_only"], 0))
        self.assertEqual(memory["gpu_weights"], b["weights"] - b["host_only"] - b["token_embd"])
        # a card that holds the dense part, the experts and the context: nothing is in host RAM, whatever the RAM
        whole = self.dense + self.experts + self.CONTEXT * self.PER
        for ram_mib in (120 * 1024, 100):
            row = self.row(whole, ram_mib=ram_mib)
            self.assertTrue(row["eligible"])
            self.assertEqual(warning_codes(row), ["lazy_table"])
            self.assertEqual(row["gates"], [])
            self.assertEqual((row["config"]["max_context"], row["config"]["cpu_moe_layers"], row["config"]["ubatch"]),
                             (self.CONTEXT, None, None))
            self.assertNotIn("no_repack", row["config"])
            self.assertNotIn("expert_readahead", row["config"])
        warning = self.row(whole)["warnings"][0]
        self.assertEqual(warning["params"], {"table_gib": round(b["host_only"] / GIB, 2)})
        self.assertIn("6.1 GiB per-layer embedding table is read from the disk a row at a time (llama.cpp --lazy-mode auto)", warning["message"])
        # llama.cpp reads a tensor lazily when it is larger than the threshold: at the threshold it is a table in RAM
        at = self.row(whole, ram_mib=100, constants={"llama_lazy_table_min_bytes": b["host_only"]})
        self.assertNotIn("lazy_table", warning_codes(at))
        self.assertIn("host_weights", warning_codes(at))
        below = self.row(whole, constants={"llama_lazy_table_min_bytes": b["host_only"] - 1})
        self.assertIn("lazy_table", warning_codes(below))
        # a table under the threshold is memory the start holds, with the warning that says so
        small = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="small", ple=(1024, 1000)))
        self.assertEqual(small["bytes"]["host_only"], 1024000)
        row = self.row(self.dense + self.experts + self.CONTEXT * self.PER, descriptor=small)
        self.assertEqual(warning_codes(row), ["host_weights"])
        self.assertEqual(row["gates"][0]["params"]["host_gib"], round(1024000 / GIB, 2))
        self.assertNotIn("lazy_table", warning_codes(row))

    def test_the_experts_that_stay_on_the_host_are_the_ones_that_make_the_context_fit(self):
        # room for 3 layers of experts beside the dense part and 524288 tokens: the experts of the other 37 stay on the host; no -ub
        for flavour, extra in (("llama-vulkan", 0), ("llama-hip", 1900 * self.CONTEXT)):
            row = self.row(self.dense + self.CONTEXT * self.PER + extra + 3 * self.per_layer + (4 << 20), flavour=flavour)
            self.assertEqual((row["config"]["max_context"], row["config"]["cpu_moe_layers"], row["config"]["ubatch"]),
                             (self.CONTEXT, 37, None), flavour)
            self.assertEqual(warning_codes(row), ["host_weights", "lazy_table"], flavour)  # RAM for the 37 layers: not disk backed
            self.assertTrue(row["eligible"])
            self.assertNotIn("no_repack", row["config"])
            self.assertNotIn("expert_readahead", row["config"])  # the hint would only cost syscalls: the experts are in RAM
            self.assertEqual(row["gates"][0]["params"]["host_gib"], round(37 * self.per_layer / GIB, 2))
        # one layer fewer of room: one more on the host
        row = self.row(self.dense + self.CONTEXT * self.PER + 3 * self.per_layer - (4 << 20))
        self.assertEqual(row["config"]["cpu_moe_layers"], 38)

    # Layers of different sizes: the fixture's last four are IQ2_XXS, 1.32 times a light layer's bytes. llama.cpp's --n-cpu-moe N keeps the
    # experts of the first N blocks on the host, so the host share of N layers is the sum of those blocks and the card keeps the rest. An
    # equal share of the total (what the matrix assumed before) is more than a light layer and less than a heavy one.
    TAIL = {layer: "IQ2_XXS" for layer in range(36, 40)}

    def unequal(self, stem="unequal", types=None, **metadata):
        """A deepseek41 file whose layers are of two sizes, and the bytes of the experts of each."""
        d = classify.classify(fixtures.deepseek41_gguf(self.dir, stem=stem, expert_types=types or self.TAIL, **metadata))
        by_layer = d["bytes"]["experts_by_layer"]
        self.assertEqual((len(by_layer), sum(by_layer), len(set(by_layer))), (40, d["bytes"]["experts"], 2))
        return d, by_layer

    def plan(self, d, usable):
        """`_llama_plan` for a card with `usable` bytes beyond the reserves `row` adds: the exact bytes, which the row's gate rounds."""
        costs = matrix.constants({**self.CONSTANTS})
        hardware = fixtures.fake_hardware(vram_mib=512 + 2048 + -(-int(usable) // self.MIB))
        memory = matrix._llama_memory(d, matrix.Context(hardware, {}, costs), "llama-vulkan")
        return matrix._llama_plan(d, memory, costs, self.Q4_0, "llama-vulkan")

    def test_the_layers_that_leave_the_card_are_the_real_ones_not_an_equal_share_of_the_experts(self):
        d, by_layer = self.unequal()
        light, heavy, total = by_layer[0], by_layer[39], sum(by_layer)
        self.assertTrue(light < total / 40 < heavy)
        # room for the four heavy layers beside the dense part and the context: the 36 light ones go to the host. The equal share said 35
        # for it, which leaves the card holding a light layer and the four heavy ones: more than it has room for
        card = self.dense + self.CONTEXT * self.PER + 4 * heavy
        self.assertEqual(-(-(total - 4 * heavy - (4 << 20)) // (total // 40)), 35)
        for margin, layers_out in ((4 << 20, 36), (-(4 << 20), 37)):  # a few MiB short of the four heavy ones: another light layer leaves
            plan = self.plan(d, card + margin)
            self.assertEqual((plan["max_context"], plan["cpu_moe_layers"], plan["host"]),
                             (self.CONTEXT, layers_out, sum(by_layer[:layers_out])), margin)
            self.assertTrue(plan["dense_fits"])
            row = self.row(card + margin, descriptor=d)
            self.assertEqual((row["config"]["cpu_moe_layers"], row["gates"][0]["params"]["host_gib"]),
                             (layers_out, round(sum(by_layer[:layers_out]) / GIB, 2)), margin)
        # the first layers are the ones that leave: with the heavy layers at the front, room for the experts of the last 10 light layers means
        # the 4 heavy and 26 light layers out, 30 (the equal share said 31, and more host bytes than those 30 weigh)
        front, by_front = self.unequal("front", {layer: "IQ2_XXS" for layer in range(4)})
        card = self.dense + self.CONTEXT * self.PER + 10 * by_front[39] + (4 << 20)
        plan = self.plan(front, card)
        self.assertEqual((plan["cpu_moe_layers"], plan["host"]), (30, sum(by_front[:30])))
        self.assertEqual(sum(by_front[:30]), 4 * by_front[0] + 26 * by_front[39])
        self.assertEqual(-(-(sum(by_front) - 10 * by_front[39] - (4 << 20)) // (sum(by_front) // 40)), 31)

    # The experts of each layer of the real file (DeepSeek-V4.1-Flash-1214 UD-IQ1_S), 107.3 GiB
    REAL_LAYERS = [2654208000] * 20 + [2937323520] * 10 + [3503554560] * 5 + [2937323520] * 4 + [3503554560]

    def test_the_start_that_was_measured_with_36_layers_is_predicted_so_when_the_plan_wants_37(self):
        # overgear's campaign ds41-iq1s ran `--n-cpu-moe 36` at 524288 tokens (2026-12-16, twelve arms): 23,832,653,824 to 23,833,137,152 bytes. With 1000 MiB of the card
        # held by others the plan needs 37 layers, and the figure of the 36 that were asked was the plan's: 19.40 GiB for a start that held 22.20
        self.assertEqual(sum(self.REAL_LAYERS), 115228016640)
        real = {**self.d, "bytes": {**self.d["bytes"], "weights": 232973761824, "host_only": 110595290400, "token_embd": 542976000, "experts": sum(self.REAL_LAYERS),
                                    "experts_by_layer": self.REAL_LAYERS}}
        for others, needed in ((26, 36), (1000, 37)):
            hardware = fixtures.fake_hardware(vram_mib=24560, vram_used_mib=others, ram_available_mib=55000)
            row = self.evaluate(real, hardware, constants={"llama_workspace_mib": 768}, llama_kv_bytes={"llama-vulkan": self.Q4_0}, max_context=self.CONTEXT,
                                llama_cpu_moe_layers=36)["engines"]["llama-vulkan"]
            self.assertEqual((row["config"]["cpu_moe_layers"], "host_layers" in gate_codes(row, ok=False)), (needed, needed > 36), others)
            self.assertEqual(row["engine_vram"]["vram_bytes"], 23766376448, others)  # the same start, whatever the others hold: 64 MiB under what it held
            self.assertLess(23833137152 - row["engine_vram"]["vram_bytes"], 64 * self.MIB)

    def test_a_header_that_sizes_no_context_places_the_experts_by_the_real_layers_too(self):
        # no compress codes: no context is sized and `_llama_placement` alone puts the experts, by the weights that must leave the card
        d, by_layer = self.unequal(**{"deepseek41.attention.compress_ratios": None})
        heavy = by_layer[39]
        for margin, layers_out in ((4 << 20, 36), (-(4 << 20), 37)):
            plan = self.plan(d, self.dense + 4 * heavy + margin)
            self.assertEqual((plan["gpu_layers"], plan["cpu_moe_layers"], plan["host"], plan["dense_fits"], plan["ubatch"]),
                             (None, layers_out, sum(by_layer[:layers_out]), True, None), margin)
            row = self.row(self.dense + 4 * heavy + margin, descriptor=d)
            self.assertEqual((row["config"]["cpu_moe_layers"], row["gates"][0]["params"]["host_gib"]),
                             (layers_out, round(sum(by_layer[:layers_out]) / GIB, 2)), margin)
        # every layer out and the dense part alone left on the card: it fits, with a few MiB; a few short of it does not
        plan = self.plan(d, self.dense + (4 << 20))
        self.assertEqual((plan["cpu_moe_layers"], plan["host"], plan["dense_fits"]), (40, sum(by_layer), True))
        plan = self.plan(d, self.dense - (4 << 20))
        self.assertEqual((plan["cpu_moe_layers"], plan["host"], plan["dense_fits"]), (40, sum(by_layer), False))
        self.assertEqual(self.row(self.dense - (16 << 20), descriptor=d)["gates"][0]["message"],
                         "the weights beside the experts (0.09 GiB) do not fit the card even with every expert in host RAM: 0.07 GiB of VRAM are usable")

    def test_experts_beyond_the_layers_of_the_header_stay_on_the_card(self):
        # an MTP block past block_count has experts that --n-cpu-moe never reaches: they are in `bytes.experts`, not among the 40 layers
        d, by_layer = self.unequal()
        extra = 3 * by_layer[0]
        beyond = {**d, "bytes": {**d["bytes"], "experts": d["bytes"]["experts"] + extra, "weights": d["bytes"]["weights"] + extra,
                                 "experts_by_layer": by_layer + [extra]}}
        plan = self.plan(beyond, self.dense + extra + self.CONTEXT * self.PER + 4 * by_layer[39] + (4 << 20))
        self.assertEqual((plan["max_context"], plan["cpu_moe_layers"], plan["host"]), (self.CONTEXT, 36, sum(by_layer[:36])))
        # every layer out and the context limited: the host holds the 40 layers, and the card holds the extra block beside the context
        plan = self.plan(beyond, self.dense + extra + 103500 * self.PER)
        self.assertEqual((plan["max_context"], plan["cpu_moe_layers"], plan["host"], plan["limited"]),
                         (101 * 1024, 40, sum(by_layer), True))
        # the same card without the extra block's room: the context is what is left of it
        plan = self.plan(beyond, self.dense + 103500 * self.PER)
        self.assertEqual((plan["max_context"], plan["cpu_moe_layers"], plan["host"]), (91 * 1024, 40, sum(by_layer)))

    def test_host_experts_beyond_the_ram_are_mapped_from_the_file(self):
        card = self.dense + self.CONTEXT * self.PER + 3 * self.per_layer + (4 << 20)
        host = 37 * self.per_layer
        room = 300 << 20  # RAM beyond what llama_ram_left_gib (0 here) leaves the system
        row = self.row(card, ram_mib=300)
        self.assertTrue(row["eligible"])
        self.assertEqual(gate_codes(row, ok=False), [])
        self.assertEqual((row["config"]["max_context"], row["config"]["cpu_moe_layers"], row["config"]["no_repack"]), (self.CONTEXT, 37, True))
        self.assertIs(row["config"]["expert_readahead"], True)  # the kernel is asked to read the used experts ahead (patch 0037)
        self.assertEqual(warning_codes(row), ["host_weights", "disk_backed", "lazy_table"])
        disk = row["warnings"][1]
        self.assertEqual(disk["params"], {"beyond_gib": round((host - room) / GIB, 2), "ram_gib": round(room / GIB, 2)})
        self.assertIn("%.1f GiB" % ((host - room) / GIB), disk["message"])
        self.assertIn("--no-repack", disk["message"])
        self.assertIn("disk", row["gates"][0]["message"])
        self.assertEqual(row["gates"][0]["params"]["host_gib"], round(host / GIB, 2))
        # the RAM room bounds only the part that is not mapped: a MiB over and under the host weights
        for ram_mib, disk_backed in ((host // self.MIB + 1, False), (host // self.MIB - 1, True)):
            row = self.row(card, ram_mib=ram_mib)
            self.assertEqual(("disk_backed" in warning_codes(row), "no_repack" in row["config"], "expert_readahead" in row["config"]),
                             (disk_backed, disk_backed, disk_backed), ram_mib)
            self.assertTrue(row["eligible"])
        # RAM with nothing left for the system (the 8 GiB default beyond the RAM): the whole host share is beyond it
        row = self.row(card, ram_mib=4096, constants={"llama_ram_left_gib": 8})
        self.assertTrue(row["eligible"])
        self.assertEqual(row["warnings"][1]["params"], {"beyond_gib": round(host / GIB, 2), "ram_gib": 0.0})  # the room, clamped at 0 ...
        self.assertEqual(row["gates"][0]["params"]["ram_gib"], -4.0)  # ... and the gate's, signed: 4096 MiB of RAM less the 8 GiB
        # llama-hip: the same mapping, and its own start arguments
        hip = self.row(card + 1900 * self.CONTEXT, ram_mib=300, flavour="llama-hip")  # row() adds the 965 MiB
        self.assertEqual((hip["eligible"], hip["config"]["no_repack"], hip["config"]["cpu_moe_layers"]), (True, True, 37))
        self.assertIs(hip["config"]["expert_readahead"], True)
        # unknown RAM checks nothing, and says nothing
        hardware = fixtures.fake_hardware(vram_mib=2560 + -(-card // self.MIB))
        hardware["ram_available_mib"] = None
        row = self.evaluate(self.d, hardware, builds=ALL_BUILT, constants=self.CONSTANTS,
                            llama_kv_bytes={"llama-vulkan": self.Q4_0})["engines"]["llama-vulkan"]
        self.assertEqual((row["eligible"], "disk_backed" in warning_codes(row), "no_repack" in row["config"], "expert_readahead" in row["config"]),
                         (True, False, False, False))

    def test_the_prompt_cache_is_ram_beside_the_weights(self):
        # llama-server keeps up to 8192 MiB of the states of the conversations it has left in anonymous RAM (a `-cram` of its own), which the kernel
        # cannot give to the mapped experts: it is counted out of the room before the host weights are, and a flag is passed only for another size
        card = self.dense + self.CONTEXT * self.PER + 3 * self.per_layer + (4 << 20)
        host = 37 * self.per_layer
        for kwargs, prompt in (({}, 8192), ({"constants": {"llama_prompt_cache_mib": 1024}}, 1024), ({"llama_prompt_cache_mib": 256}, 256)):
            row = self.row(card, ram_mib=300 + prompt, **{**kwargs, "constants": {"llama_prompt_cache_mib": 8192, **kwargs.get("constants", {})}})
            gate = next(g for g in row["gates"] if g["code"] == "memory")
            disk = next(w for w in row["warnings"] if w["code"] == "disk_backed")
            self.assertEqual((gate["params"]["prompt_cache_mib"], disk["params"]["ram_gib"]), (prompt, round((300 << 20) / GIB, 2)), prompt)  # 300 MiB of room
            self.assertEqual(row["config"].get("prompt_cache_mib"), None if prompt == 8192 else prompt, prompt)
            self.assertIn("so is its prompt cache, up to %d MiB: -cram" % prompt, gate["message"])
        # the room is what the RAM holds beside it: with 128 MiB less of it the experts are 128 MiB less beyond the RAM
        full = self.row(card, ram_mib=300 + 256, constants={"llama_prompt_cache_mib": 256})
        less = self.row(card, ram_mib=300 + 256, constants={"llama_prompt_cache_mib": 256}, llama_prompt_cache_mib=128)
        beyond = lambda row: next(w for w in row["warnings"] if w["code"] == "disk_backed")["params"]["beyond_gib"]
        self.assertAlmostEqual(beyond(full) - beyond(less), 128 / 1024, delta=0.011)
        # no prompt cache: no sentence and the flag says so
        none = self.row(card, ram_mib=300, constants={"llama_prompt_cache_mib": 0})
        self.assertEqual(none["config"]["prompt_cache_mib"], 0)
        self.assertNotIn("prompt cache", next(g for g in none["gates"] if g["code"] == "memory")["message"])

    def pinned(self, layers, prompt_mib=0):
        """The bytes that a start with `-lm none` holds in RAM with the experts of `layers` layers on the host: those, token_embd.weight, the engine's own 1.1 GiB and the prompt cache.
        The 6.1 GiB table is in none of it: llama.cpp reads its rows from the file whatever the load mode."""
        return layers * self.per_layer + self.d["bytes"]["token_embd"] + int(1.1 * GIB) + prompt_mib * self.MIB

    def test_host_weights_that_a_start_reads_into_ram_are_not_judged_as_mapped(self):
        # `load_mode` none (-lm none) with no expert cache: llama.cpp reads the experts of the host into anonymous memory, which the kernel cannot drop. The row was the mapped file's whatever
        # was asked: with experts beyond the RAM the start was eligible, and it filled the RAM until the kernel killed it
        card = self.dense + self.CONTEXT * self.PER + 3 * self.per_layer + (4 << 20)  # the experts of 37 layers on the host
        least = -(-(self.pinned(37) + 5 * GIB) // self.MIB)  # what they hold and the 5 GiB that must stay free
        for flavour in ("llama-vulkan", "llama-hip"):
            usable = card + (1900 * self.CONTEXT if flavour == "llama-hip" else 0)
            for ram_mib, holds in ((300, False), (least - 1, False), (least, True)):
                row = self.row(usable, ram_mib=ram_mib, flavour=flavour, llama_load_mode="none")
                (gate,) = [g for g in row["gates"] if g["code"] == "memory"]
                self.assertEqual((row["eligible"], gate["ok"], gate["params"].get("load_mode")), (holds, holds, "none"), (flavour, ram_mib))
                self.assertEqual((gate["params"]["host_gib"], gate["params"]["held_gib"], gate["params"]["floor_gib"]),
                                 (round(37 * self.per_layer / GIB, 2), round(self.pinned(37) / GIB, 2), 5.0), (flavour, ram_mib))
                self.assertIn("load mode none (pinned, not evictable) holds", gate["message"])
                self.assertIn("asked for; %s the 5 GiB that must stay free" % ("at least" if holds else "under"), gate["message"])
                # nothing is mapped: no weights beyond the RAM to read from the disk, and none of the two options that go with them
                self.assertEqual(warning_codes(row), ["host_weights", "lazy_table"], (flavour, ram_mib))
                self.assertEqual((row["config"]["load_mode"], row["config"]["cpu_moe_layers"]), ("none", 37))
                self.assertFalse({"no_repack", "expert_readahead"} & set(row["config"]), (flavour, ram_mib))
        # the mapped mode asked for is the row that asks for none, and the experts beyond the RAM come from the disk
        self.assertEqual(self.row(card, ram_mib=300, llama_load_mode="mmap"), self.row(card, ram_mib=300))
        # with every weight on the card there is nothing to hold, whatever the mode and the RAM
        whole = self.dense + self.experts + self.CONTEXT * self.PER
        self.assertEqual(self.row(whole, ram_mib=100, llama_load_mode="none"), self.row(whole, ram_mib=100))
        # a dense part that the card does not hold is refused for that, as with the mapped file
        self.assertIn("do not fit", self.row(self.dense + 100 * self.PER, llama_load_mode="none")["gates"][0]["message"])

    def test_the_prompt_cache_of_host_weights_read_into_ram(self):
        # llama-server's prompt cache is anonymous too. In the pinned mode the row has the size that the expert cache's plan has (`llama_pinned_prompt_cache_mib`, or what leaves the floor),
        # and a size that was asked for is counted as it is
        card = self.dense + self.CONTEXT * self.PER + 3 * self.per_layer + (4 << 20)
        least = -(-(self.pinned(37) + 5 * GIB) // self.MIB)
        for more_mib, asked, prompt, holds in ((4096, None, 512, True), (200, None, 192, True), (0, None, 0, True), (4096, 4096, 4096, True), (4096, 4097, 4097, False), (0, 0, 0, True)):
            row = self.row(card, ram_mib=least + more_mib, constants={"llama_prompt_cache_mib": 8192}, llama_load_mode="none", llama_prompt_cache_mib=asked)
            self.assertEqual((row["config"].get("prompt_cache_mib"), row["eligible"]), (prompt, holds), (more_mib, asked))
            self.assertEqual(row["gates"][0]["params"]["held_gib"], round(self.pinned(37, prompt) / GIB, 2), (more_mib, asked))

    def test_a_dense_models_layers_and_a_table_read_into_ram(self):
        # the layers that `-ngl` leaves on the host, and their K/V, which llama.cpp allocates where the layer is before the server is ready: the pinned rule counts all that is held with them
        # and leaves 5 GiB, the mapped file's leaves 8 to the system and judges the weights alone (but for a model with sliding-window layers). Every layer of this model caches every token: at
        # its trained length the K/V is 18 GiB beside 14 of weights, and a start whose K/V was in no gate filled the RAM that must stay free
        dense = self.dense_model()
        weights, per_token = dense["bytes"]["weights"] - dense["bytes"]["token_embd"], 64 * 2 * 4 * 256 * self.Q4_0

        def row(ram_bytes, context, **options):
            hardware = fixtures.fake_hardware(vram_mib=8192, ram_available_mib=-(-ram_bytes // self.MIB))
            return self.evaluate(dense, hardware, builds=ALL_BUILT, constants={"llama_prompt_cache_mib": 0}, llama_kv_bytes={"llama-vulkan": self.Q4_0}, max_context=context,
                                 **options)["engines"]["llama-vulkan"]

        for context in (32768, 262144):
            on_host = 64 - row(120 * GIB, context)["config"]["gpu_layers"]
            layers, kv = weights * on_host // 64, int(context * per_token) * on_host // 64
            held = layers + kv + dense["bytes"]["token_embd"] + int(1.1 * GIB)
            for left, holds in ((5 * GIB, True), (5 * GIB - 2 * self.MIB, False)):
                pinned = row(held + left, context, llama_load_mode="none")
                gate = pinned["gates"][0]
                self.assertEqual((pinned["eligible"], pinned["config"].get("load_mode"), gate["params"].get("load_mode")), (holds, "none", "none"), (context, left))
                self.assertEqual((gate["params"]["host_gib"], gate["params"]["held_gib"]), (round((layers + kv) / GIB, 2), round(held / GIB, 2)), (context, left))
                self.assertIn("GiB of host layers with their K/V", gate["message"])
            for left, holds in ((8 * GIB, True), (8 * GIB - 2 * self.MIB, False)):
                mapped = row(layers + left, context)
                self.assertEqual((mapped["eligible"], mapped["gates"][0]["params"]["host_gib"]), (holds, round(layers / GIB, 2)), (context, left))
                self.assertNotIn("K/V", mapped["gates"][0]["message"])
        # a header that sizes no context token gives no K/V to count: the layers alone
        untold = classify.classify(fixtures.dense_gguf(self.dir, name="untold.gguf", **{"llama.attention.key_length": 0}))
        gate = self.evaluate(untold, fixtures.fake_hardware(vram_mib=8192), builds=ALL_BUILT, llama_load_mode="none")["engines"]["llama-vulkan"]["gates"][0]
        self.assertRegex(gate["message"], r"GiB of host layers, ")
        # a per-layer table under llama.cpp's lazy threshold, 1.5 GiB, is loaded: with every expert on the card it is the one thing on the host, and `-lm none` holds it
        loaded = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="loaded", ple=(16384, 100000)))
        whole = self.dense + self.experts + self.CONTEXT * self.PER
        held = 16384 * 100000 + loaded["bytes"]["token_embd"] + int(1.1 * GIB)
        for ram_mib, holds in ((-(-(held + 5 * GIB) // self.MIB), True), (-(-(held + 5 * GIB) // self.MIB) - 1, False)):
            row = self.row(whole, ram_mib=ram_mib, descriptor=loaded, llama_load_mode="none")
            self.assertEqual((row["config"]["cpu_moe_layers"], row["eligible"]), (None, holds), ram_mib)

    def test_the_dense_part_must_still_fit_the_card(self):
        # not even the smallest context beside the dense weights, with every expert on the host: the RAM is no help, nothing is mapped, and the refusal says so
        row = self.row(self.dense + 100 * self.PER, ram_mib=300)
        self.assertEqual(gate_codes(row, ok=False), ["memory"])
        self.assertEqual(row["gates"][0]["message"], "the weights beside the experts (0.09 GiB) and the least context (4096 tokens) do not fit the card even with every expert in host RAM: "
                         "0.09 GiB of VRAM are usable")
        self.assertFalse(row["eligible"])
        self.assertNotIn("disk_backed", warning_codes(row))
        self.assertNotIn("no_repack", row["config"])
        self.assertNotIn("expert_readahead", row["config"])
        # the context the card holds with every expert on the host (100000 tokens) and experts beyond the RAM: eligible, limited
        row = self.row(self.dense + 100000 * self.PER, ram_mib=300)
        self.assertEqual(gate_codes(row, ok=False), [])
        self.assertEqual((row["config"]["cpu_moe_layers"], row["config"]["max_context"], row["config"]["no_repack"]), (40, 97 * 1024, True))
        self.assertIs(row["config"]["expert_readahead"], True)
        self.assertEqual(warning_codes(row), ["host_weights", "disk_backed", "lazy_table", "context_limited"])

    def test_a_dense_model_that_offloads_layers_still_needs_the_ram(self):
        # every token reads every layer: weights beyond the RAM are not a way to run it (the model of SharedRowTest.test_no_eligible_engine)
        row = self.evaluate(self.dense_model(), fixtures.fake_hardware(vram_mib=8192, ram_available_mib=4096),
                            builds=ALL_BUILT)["engines"]["llama-vulkan"]
        self.assertEqual(gate_codes(row, ok=False), ["memory"])
        self.assertNotIn("no_repack", row["config"])
        self.assertNotIn("expert_readahead", row["config"])
        self.assertNotIn("disk_backed", warning_codes(row))

    def dense_model(self):
        return classify.classify(fixtures.dense_gguf(self.dir))

    def test_a_table_that_is_loaded_is_host_ram_beside_the_experts_wherever_they_are(self):
        # 1.5 GiB of I8 is under llama.cpp's lazy threshold: loaded, so it is host RAM in every shape the plan can take: whole on the card,
        # the experts of some layers out, every layer out with the context limited, and no context sized at all (`_llama_placement`)
        loaded = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="loaded", ple=(16384, 100000)))
        table = loaded["bytes"]["host_only"]
        self.assertEqual(table, 16384 * 100000)
        dense, experts, per_layer = self.split(loaded)
        self.assertEqual((dense, experts), (self.dense, self.experts))

        def host(card, descriptor=loaded):
            """The row on `card`, the host GiB its memory gate gives, and the host-weights warning's: one figure."""
            row = self.row(card, descriptor=descriptor)
            warned = [w["params"]["host_gib"] for w in row["warnings"] if w["code"] == "host_weights"]
            self.assertEqual(warned, [row["gates"][0]["params"]["host_gib"]])
            self.assertNotIn("lazy_table", warning_codes(row))
            return row, warned[0]

        row, gib = host(dense + experts + self.CONTEXT * self.PER)  # whole on the card: the table alone
        self.assertEqual((row["config"]["cpu_moe_layers"], gib), (None, round(table / GIB, 2)))
        row, gib = host(dense + self.CONTEXT * self.PER + 3 * per_layer + (4 << 20))  # room for 3 layers of experts: 37 out
        self.assertEqual((row["config"]["cpu_moe_layers"], gib), (37, round((table + 37 * per_layer) / GIB, 2)))
        row, gib = host(dense + 100000 * self.PER)  # not even the context: every layer out, the context what fits
        self.assertEqual((row["config"]["cpu_moe_layers"], gib), (40, round((table + experts) / GIB, 2)))
        self.assertIn("context_limited", warning_codes(row))
        # no compress codes: no cost per token and no context sized, the weights alone place the experts, 3 layers on the card
        nocodes = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="nocodes", ple=(16384, 100000),
                                                             **{"deepseek41.attention.compress_ratios": None}))
        row, gib = host(dense + 3 * per_layer + (4 << 20), descriptor=nocodes)
        self.assertEqual((row["config"]["cpu_moe_layers"], gib), (37, round((table + 37 * per_layer) / GIB, 2)))

    def test_a_header_that_sizes_no_context_gets_the_default_one(self):
        # compress_ratios missing: the codes of the source layers are not there, a context token costs nothing the matrix can say
        nocodes = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="nocodes", **{"deepseek41.attention.compress_ratios": None}))
        row = self.row(self.dense + self.experts, descriptor=nocodes)  # a card that holds the weights
        self.assertTrue(row["eligible"])
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"], row["config"]["cpu_moe_layers"]),
                         (matrix.constants()["llama_context_tokens"], None, None))
        # kv_source_layers missing: the rule of every other model, a K/V row in each of the 40 layers (2 x 512 values) and their mask, 1024 bytes at llama-server's 512
        plain = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="plain", **{"deepseek41.attention.kv_source_layers": None}))
        per = 40 * 2 * 512 * self.Q4_0 + 1024
        self.assertEqual(per, 23040 + 1024)
        row = self.row(self.dense + self.experts + self.CONTEXT * per, descriptor=plain)
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"], row["config"]["cpu_moe_layers"]), (self.CONTEXT, None, None))
        row = self.row(self.dense + self.experts + self.CONTEXT * per - (4 << 20), descriptor=plain)  # the context first: a layer out
        self.assertEqual((row["config"]["max_context"], row["config"]["cpu_moe_layers"]), (self.CONTEXT, 1))

    def test_the_lazy_threshold_is_llama_cpp_s_own(self):
        # ggml_nbytes <= 4 GiB is not lazy: a table of exactly 4 GiB is loaded, one a row more (256 KiB) is read from the file
        whole = self.dense + self.experts + self.CONTEXT * self.PER
        for ple, lazy in (((16384, 262144), False), ((16385, 262144), True)):
            d = classify.classify(fixtures.deepseek41_gguf(self.dir, stem="edge%d" % ple[0], ple=ple))
            self.assertEqual(d["bytes"]["host_only"], ple[0] * ple[1])  # I8: a byte each
            self.assertEqual(d["bytes"]["host_only"] > 4 << 30, lazy)
            self.assertEqual(warning_codes(self.row(whole, descriptor=d)), ["lazy_table" if lazy else "host_weights"], ple)

    def test_only_the_architectures_llama_cpp_marks_read_their_table_lazily(self):
        # llama.cpp marks per_layer_token_embd.weight TENSOR_READ_LAZY in these four (src/models/*.cpp); gemma3n creates it with no flags and
        # holds all of it, so the 6.1 GiB table of the fixture is host RAM there, with the gate and the warning that go with it
        table = self.d["bytes"]["host_only"]
        whole = self.dense + self.experts + self.CONTEXT * self.PER
        self.assertEqual(sorted(matrix.LLAMA_LAZY_TABLE_ARCHES), ["deepseek41", "gemma4", "hy_v4_flash", "qwen4exp"])
        for arch in ("deepseek41", "qwen4exp", "gemma4", "hy_v4_flash", "gemma3n"):
            row = self.row(whole, descriptor={**self.d, "arch": arch})
            if arch == "gemma3n":
                self.assertEqual(warning_codes(row), ["host_weights"])
                self.assertEqual(row["gates"][0]["params"]["host_gib"], round(table / GIB, 2))
            else:
                self.assertEqual((warning_codes(row), row["gates"]), (["lazy_table"], []), arch)

    def test_a_dense_model_that_offloads_layers_counts_a_table_it_loads(self):
        # -ngl N: the layers that stay on the host are read whole at every token, and so is a table llama.cpp loads. The first table is under the
        # threshold, the second above it, in an architecture (llama) that marks nothing lazy: both are RAM
        usable = (8192 - 512 - 2048) << 20
        for ple in ((16384, 100000), (16384, 300000)):
            d = classify.classify(fixtures.dense_gguf(self.dir, name="dense-%d.gguf" % ple[1], ple=ple))
            table, gpu = d["bytes"]["host_only"], d["bytes"]["weights"] - d["bytes"]["host_only"] - d["bytes"]["token_embd"]
            on_gpu = usable * 64 // gpu
            host = table + gpu * (64 - on_gpu) // 64
            row = self.evaluate(d, fixtures.fake_hardware(vram_mib=8192), builds=ALL_BUILT)["engines"]["llama-vulkan"]
            self.assertEqual(row["config"]["gpu_layers"], on_gpu, ple)
            self.assertEqual(row["gates"][0]["params"]["host_gib"], round(host / GIB, 2), ple)
            self.assertEqual([w["params"]["host_gib"] for w in row["warnings"] if w["code"] == "host_weights"], [round(host / GIB, 2)], ple)
            self.assertNotIn("lazy_table", warning_codes(row))


class LlamaDrafterTest(MatrixTest):
    """The drafts of a llama.cpp launch (`_llama_drafting`): the MTP head by default and, when the start option asks for it, a DFlash2
    drafter, whose tensors and own context take the place of the MTP block and of the draft vocabulary's copy of the LM head. The
    target has Qwen4-35B-A3B's shape (LlamaPlanTest) and a draft vocabulary list of 700 ids."""

    Q4_0 = 18 / 32
    CONTEXT = 524288
    LIST_IDS = 700
    ROW = 2048 // 32 * 34  # bytes of one row of the fixture's LM head: 2048 values of Q8_0

    def setUp(self):
        super().setUp()
        self.d = classify.classify(fixtures.qwen4_gguf(self.dir))
        self.drafter = dflash2.read(fixtures.dflash2_gguf(self.dir))
        lists = os.path.join(self.dir, "mtp_vocab")
        os.makedirs(lists)
        with open(os.path.join(lists, "gpt2-qwen4-1000.txt"), "w") as stream:
            stream.write("\n".join(str(i) for i in range(self.LIST_IDS)) + "\n")
        patch = mock.patch.object(matrix, "MTP_VOCAB_DIR", lists)
        patch.start()
        self.addCleanup(patch.stop)
        self.costs = matrix.constants()

    def options(self, drafter=None, **more):
        return {"llama_kv_bytes": {"llama-vulkan": self.Q4_0}, "llama_drafter": drafter,
                **({"llama_draft_model": self.drafter} if drafter == "dflash2" else {}), **more}

    def memory(self, descriptor=None, **options):
        context = matrix.Context(fixtures.fake_hardware(), BUILT, self.costs, 0, self.options(**options))
        return matrix._llama_memory(descriptor or self.d, context, "llama-vulkan")

    def row(self, vram_mib=None, descriptor=None, **options):
        hardware = fixtures.fake_hardware(vram_mib=vram_mib) if vram_mib else None
        return self.evaluate(descriptor or self.d, hardware, **self.options(**options))["engines"]["llama-vulkan"]

    def test_the_mtp_head_is_the_default_and_keeps_its_numbers(self):
        for asked in (None, "mtp"):
            row = self.row(drafter=asked, llama_draft_model=self.drafter)  # a drafter that fits is there, and not used
            self.assertEqual((row["config"]["drafter"], row["config"]["spec"], os.path.basename(row["config"]["draft_vocab"])),
                             ("mtp", 1, "gpt2-qwen4-1000.txt"), asked)
            self.assertNotIn("drafter_unavailable", warning_codes(row))
            # the whole file's weights, which include the MTP block, and the copy of the listed LM-head rows
            self.assertEqual(self.memory(drafter=asked)["weights"], self.d["bytes"]["weights"] + self.LIST_IDS * self.ROW)
        self.assertEqual(self.costs["llama_mtp_draft_tokens"], 1)
        self.assertEqual(matrix._llama_bytes_per_token(self.d, self.costs, self.Q4_0, "llama-vulkan", 256), 10568)  # two contexts

    def test_dflash2_takes_the_place_of_the_mtp_block_and_the_vocabulary_copy(self):
        d, drafter = self.d, self.drafter
        self.assertGreater(d["bytes"]["mtp"], 0)
        memory = self.memory(drafter="dflash2")
        # no blk.40.* (llama.cpp does not load it without MTP drafts), no list copy; the drafter's tensors and 353 MiB for its own
        # context and buffers (llama_dflash2_context_mib) instead
        self.assertEqual(memory["weights"], d["bytes"]["weights"] - d["bytes"]["mtp"] + drafter["bytes"] + 353 * (1 << 20))
        self.assertIsNone(memory["draft_vocab"])
        host, embd = d["bytes"]["host_only"], d["bytes"]["token_embd"]
        self.assertEqual(memory["gpu_weights"], memory["weights"] - host - embd)  # output.weight exists: token_embd stays on the host
        row = self.row(drafter="dflash2")
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_vocab"]), ("dflash2", 3, None))
        self.assertEqual(self.costs["llama_dflash2_draft_tokens"], 3)
        self.assertNotIn("drafter_unavailable", warning_codes(row))
        # a bigger drafter file weighs more, the BF16 one 250 MB over the Q8_0's in the lab
        bigger = {**drafter, "bytes": drafter["bytes"] + 250_000_000}
        self.assertEqual(self.memory(drafter="dflash2", llama_draft_model=bigger)["weights"] - memory["weights"], 250_000_000)

    def test_the_drafters_context_does_not_grow_with_the_target_s(self):
        # MTP: the target's context and the draft's, each with its compute buffers that grow with the context
        # (6336 K/V + 1584 indexer + 2 x (scores + 300)); DFlash2's window is fixed, so one context. With no drafts one context too, and the trunk's 10
        # layers (5760 + 1440), 720 bytes less than the 11 that the DFlash2 row still counts (`_llama_bytes_per_token` says why)
        for ubatch, mtp, flash in ((512, 12616, 10268), (256, 10568, 9244), (128, 9544, 8732)):
            self.assertEqual(matrix._llama_bytes_per_token(self.d, self.costs, self.Q4_0, "llama-vulkan", ubatch, "mtp"), mtp)
            self.assertEqual(matrix._llama_bytes_per_token(self.d, self.costs, self.Q4_0, "llama-vulkan", ubatch, "dflash2"), flash)
            self.assertEqual(matrix._llama_bytes_per_token(self.d, self.costs, self.Q4_0, "llama-vulkan", ubatch, None), flash - 720)
        self.assertEqual(matrix._llama_bytes_per_token(self.d, self.costs, self.Q4_0, "llama-hip", 256, "dflash2"), 9244 + 1900)
        self.assertEqual(matrix._llama_bytes_per_token(self.d, self.costs, self.Q4_0, "llama-hip", 256, "mtp"), 10568 + 2 * 1900)

    def test_the_context_a_card_holds_with_mtp_it_holds_with_dflash2(self):
        # a card that holds the whole 524288 tokens with the MTP head at -ub 256, and not at -ub 512
        usable = self.memory(drafter="mtp")["gpu_weights"] + self.CONTEXT * 10568
        reserve = self.costs["vram_runtime_reserve_mib"] + self.costs["llama_workspace_mib"]
        vram_mib = reserve + -(-usable // (1 << 20))
        mtp = self.row(vram_mib, drafter="mtp", max_context=self.CONTEXT)["config"]
        self.assertEqual((mtp["max_context"], mtp["ubatch"], mtp["cpu_moe_layers"]), (self.CONTEXT, 256, None))
        flash = self.row(vram_mib, drafter="dflash2", max_context=self.CONTEXT)
        # the drafter's weights and context (0.46 GB here) are about what the MTP block and the list copy that go take (0.47 GB), and
        # one context of compute buffers less grows with the context: the room that held 10568 bytes a token holds 10268, the -ub 512 cost
        self.assertEqual((flash["config"]["max_context"], flash["config"]["ubatch"], flash["config"]["cpu_moe_layers"]),
                         (self.CONTEXT, 512, None))
        self.assertNotIn("context_limited", warning_codes(flash))
        # the same card with only what -ub 256 costs for DFlash2 and the weights: the plan takes the smaller -ub
        gpu = self.memory(drafter="dflash2")["gpu_weights"]
        tight = reserve + -(-(gpu + self.CONTEXT * 9244) // (1 << 20))
        config = self.row(tight, drafter="dflash2", max_context=self.CONTEXT)["config"]
        self.assertEqual((config["max_context"], config["ubatch"], config["cpu_moe_layers"]), (self.CONTEXT, 256, None))

    def test_a_drafter_that_cannot_run_is_reported_and_the_default_stays(self):
        row = self.row(drafter="dflash2", llama_draft_model=None, llama_draft_model_problem="no DFlash2 drafter fits this model: none beside it")
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"]), ("mtp", 1))
        (warn,) = [w for w in row["warnings"] if w["code"] == "drafter_unavailable"]
        self.assertEqual(warn["params"], {"drafter": "dflash2"})
        self.assertIn("none beside it", warn["message"])
        self.assertTrue(row["eligible"])  # a warning: the model runs, App.start_engine refuses the start that asked for the drafter
        # with no reason given, one is made up
        self.assertIn("no DFlash2 drafter", self.row(drafter="dflash2", llama_draft_model=None)["warnings"][-1]["message"])
        # nothing asked for, nothing to report
        self.assertNotIn("drafter_unavailable", warning_codes(self.row(llama_draft_model=None)))

    def test_a_model_without_an_mtp_head_drafts_with_the_dflash2_drafter_that_fits_it(self):
        headless = classify.classify(fixtures.qwen4_gguf(self.dir, stem="headless", **{"qwen4exp.nextn_predict_layers": None}))
        self.assertEqual(headless["bytes"]["mtp"], 0)
        # no drafter fits it: no drafts, and nothing to report when none was asked for
        row = self.row(descriptor=headless)
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_vocab"]), (None, None, None))
        self.assertNotIn("drafter_unavailable", warning_codes(row))
        # one fits it: it is the default, asked for or not, with its draft length; its bytes are added, none taken away
        for asked in (None, "dflash2"):
            row = self.row(descriptor=headless, drafter=asked, llama_draft_model=self.drafter)
            self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_vocab"]), ("dflash2", 3, None), asked)
            self.assertNotIn("drafter_unavailable", warning_codes(row))
            self.assertEqual(self.memory(headless, drafter=asked, llama_draft_model=self.drafter)["weights"],
                             headless["bytes"]["weights"] + self.drafter["bytes"] + 353 * (1 << 20))
        # asked for what the file does not have: the row keeps its default (no drafts; App.decide looks for no drafter file when the head is asked for) and says why
        # (App.start_engine refuses the start)
        row = self.row(descriptor=headless, drafter="mtp", llama_draft_model=None)
        self.assertIsNone(row["config"]["drafter"])
        self.assertIn("MTP head", [w for w in row["warnings"] if w["code"] == "drafter_unavailable"][0]["message"])

    def test_several_drafters_that_fit_a_model_without_a_head_are_a_problem_and_not_no_drafts(self):
        headless = classify.classify(fixtures.qwen4_gguf(self.dir, stem="headless", **{"qwen4exp.nextn_predict_layers": None}))
        several = dflash2.Ambiguous("several DFlash2 drafters fit this model: keep one of /m/a.gguf, /m/b.gguf")
        # nothing was asked for and two fit: the row has no drafts, and says why instead of leaving a start that is half as fast and silent about it; the start is
        # refused by it (App.start_plan, overgear's check_arm), as one that asks for the drafter is
        row = self.row(descriptor=headless, llama_draft_model=None, llama_draft_model_problem=several)
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"]), (None, None))
        (warn,) = [w for w in row["warnings"] if w["code"] == "drafter_unavailable"]
        self.assertEqual(warn["params"], {"drafter": None})
        self.assertIn("the default drafter cannot run: several DFlash2 drafters fit this model", warn["message"])
        self.assertIn("/m/a.gguf", warn["message"])
        self.assertTrue(row["eligible"])
        # the same lookup that finds none is no problem: no drafts, nothing to say
        none = self.row(descriptor=headless, llama_draft_model=None, llama_draft_model_problem="no DFlash2 drafter fits this model: none beside it")
        self.assertNotIn("drafter_unavailable", warning_codes(none))
        # a model with an MTP head drafts with it, whatever the models directory holds
        self.assertNotIn("drafter_unavailable", warning_codes(self.row(llama_draft_model=None, llama_draft_model_problem=several)))
        # asked for, the problem is the one it always was
        asked = self.row(descriptor=headless, drafter="dflash2", llama_draft_model=None, llama_draft_model_problem=several)
        self.assertIn("drafter dflash2 cannot run: several", [w for w in asked["warnings"] if w["code"] == "drafter_unavailable"][0]["message"])

    def test_a_start_with_no_drafts_plans_neither_the_head_nor_a_drafter(self):
        # `spec` 0 (App.decide's `llama_spec`): llama.cpp loads no MTP block without MTP drafts, so its bytes, the list's copy, its layer of K/V and the draft's own context are not
        # on the card
        memory = self.memory(llama_spec=0)
        self.assertEqual(memory["weights"], self.d["bytes"]["weights"] - self.d["bytes"]["mtp"])
        self.assertEqual((memory["draft_vocab"], memory["drafter_gpu"], memory["drafting"]["drafter"]), (None, 0, None))
        row = self.row(llama_spec=0)
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_vocab"]), (None, None, None))
        self.assertEqual(row["engine_vram"]["context_bytes_per_token"], 5760 + 1440 + 2348)  # the trunk's 10 layers in one llama.cpp context at -ub 512: 9548, against 12616
        self.assertEqual(self.row()["engine_vram"]["context_bytes_per_token"], 12616)
        # a drafter file that fits is not planned either, and several that fit are no problem of a start that wants none
        headless = classify.classify(fixtures.qwen4_gguf(self.dir, stem="headless", **{"qwen4exp.nextn_predict_layers": None}))
        self.assertEqual(self.memory(headless, llama_draft_model=self.drafter, llama_spec=0)["weights"], headless["bytes"]["weights"])
        several = dflash2.Ambiguous("several DFlash2 drafters fit this model: keep one of /m/a.gguf, /m/b.gguf")
        self.assertNotIn("drafter_unavailable", warning_codes(self.row(descriptor=headless, llama_draft_model=None, llama_draft_model_problem=several, llama_spec=0)))
        # a draft length is not 0: the drafts are planned
        self.assertEqual(self.memory(llama_spec=2)["weights"], self.memory()["weights"])

    def test_the_draft_length_is_the_constant_cut_to_the_drafter_s_block(self):
        def spec(block_size=8, **constants):
            row = self.row(drafter="dflash2", llama_draft_model={**self.drafter, "most_drafts": block_size - 1}, constants=constants)
            return row["config"]["spec"]

        self.assertEqual(spec(), 3)
        self.assertEqual(spec(llama_dflash2_draft_tokens=2), 2)
        self.assertEqual(spec(llama_dflash2_draft_tokens=9), 7)  # a block of 8 yields 7 drafts at most
        self.assertEqual(spec(block_size=3), 2)
        self.assertEqual(spec(block_size=16, llama_dflash2_draft_tokens=9), 9)

    def spark(self, **changes):
        return {**dflash2.read(fixtures.dspark_gguf(self.dir)), **changes}

    def test_a_dspark_drafter_has_its_own_terms(self):
        headless = classify.classify(fixtures.qwen4_gguf(self.dir, stem="headless", **{"qwen4exp.nextn_predict_layers": None}))
        spark = self.spark()
        self.assertGreater(spark["experts"], 0)
        for asked in (None, "dspark"):  # it is the default of a model with no head, as a DFlash2 one is
            row = self.row(descriptor=headless, drafter=asked, llama_draft_model=spark)
            self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_cpu_moe"]), ("dspark", 5, False), asked)
        memory = self.memory(headless, llama_draft_model=spark)  # the whole model is on the card: so is the drafter
        self.assertEqual((memory["weights"], memory["drafter_host"]), (headless["bytes"]["weights"] + spark["bytes"] + 2097 * (1 << 20), 0))
        self.assertEqual(self.row(descriptor=headless, llama_draft_model=self.spark(most_drafts=4))["config"]["spec"], 4)
        self.assertEqual(self.row(descriptor=headless, llama_draft_model=spark, constants={"llama_dspark_draft_tokens": 3})["config"]["spec"], 3)
        self.assertNotIn("draft_cpu_moe", self.row(descriptor=headless, llama_draft_model=self.drafter)["config"])  # a drafter with no experts has no place for them

    def test_the_experts_of_a_drafter_are_on_the_host_beside_those_of_a_model_that_the_card_does_not_hold(self):
        spark = self.spark()
        whole = self.memory(drafter="dspark", llama_draft_model=spark)
        small = (whole["gpu_weights"] - whole["drafter_gpu"]) // (1 << 20) + self.costs["vram_runtime_reserve_mib"] + self.costs["llama_workspace_mib"] - 200
        row = self.row(small, drafter="dspark", llama_draft_model=spark, max_context=16384)
        self.assertTrue(row["config"]["draft_cpu_moe"])
        self.assertTrue(row["config"]["cpu_moe_layers"])
        context = matrix.Context(fixtures.fake_hardware(vram_mib=small), BUILT, self.costs, 0, self.options(drafter="dspark", llama_draft_model=spark))
        memory = matrix._llama_memory(self.d, context, "llama-vulkan")
        self.assertEqual((whole["gpu_weights"] - memory["gpu_weights"], memory["ram_tables"] - whole["ram_tables"]), (spark["experts"], spark["experts"]))  # what the card has not, the RAM has
        self.assertEqual(memory["weights"], whole["weights"])
        # and a start that says where they go is planned so
        for on_host in (True, False):
            context.options["llama_draft_cpu_moe"] = on_host
            self.assertEqual(matrix._llama_memory(self.d, context, "llama-vulkan")["drafter_host"], spark["experts"] if on_host else 0)

    def test_the_constants_are_listed_with_their_basis(self):
        names = {row["name"]: row for row in matrix.constants_table()}
        for name in ("llama_dflash2_draft_tokens", "llama_dflash2_context_mib"):
            self.assertIn("2026-12-05", names[name]["basis"])
        self.assertEqual((names["llama_dspark_draft_tokens"]["value"], names["llama_dspark_context_mib"]["value"]), (5, 2097))
        self.assertEqual((names["llama_dflash2_draft_tokens"]["value"], names["llama_dflash2_context_mib"]["value"]), (3, 353))


class LlamaSlidingWindowTest(MatrixTest):
    """A GGUF whose header says that most layers attend to a sliding window (`_llama_swa_layout`), on the byte counts of the real file and the measurements of
    2026-12-21 behind its terms: Muse-Glimmer-1.5-30B-Heretic Q4_K_M (muse-glimmer: 52 layers, one in four full attention, 2 K/V heads of 128 values, a window
    of 2048 tokens, trained to 1,048,576), llama.cpp 1579b025 on llama-vulkan, `-fa on -ctk q4_0 -ctv q4_0`, its 1.88 GB DFlash2 drafter, on the 24,560 MiB card with
    40 MiB held by others. The engine's own log at -lv 4 and the card's VRAM from sysfs are the rows of `MEASURED`."""

    Q4_0 = 18 / 32
    MIB = 1 << 20
    CARD, OTHERS = 24560, 40
    WEIGHTS, DRAFTER = 16922177792, 1883980192  # the file's tensors (token_embd.weight, 721.42 MiB, stays on the host) and the drafter's file
    TOKEN_EMBD = round(721.42 * MIB)
    # (-c, -ub, the card's VRAM when ready in GiB, its peak after a prompt or None, whether the start spilled into system memory)
    MEASURED = ((262144, 512, 18.960, 19.124, False), (1048576, 512, 22.452, 22.616, False), (524288, 1024, 21.255, 21.485, False),
                (262144, 2048, 22.224, 22.224, False), (1048576, 2048, 23.713, None, True), (524288, 2048, 23.885, None, True))

    def setUp(self):
        super().setUp()
        d = classify.classify(fixtures.swa_gguf(self.dir))
        d["bytes"] = {**d["bytes"], "weights": self.WEIGHTS, "token_embd": self.TOKEN_EMBD, "host_only": 0, "mtp": 0}
        self.d = d
        self.drafter = {"kind": "dflash2", "bytes": self.DRAFTER, "experts": 0, "most_drafts": 15}  # what `_llama_drafting` reads of dflash2.read(file)
        self.costs = matrix.constants()

    def options(self, ubatch=None, **more):
        return {"llama_kv_bytes": {"llama-vulkan": self.Q4_0, "llama-hip": self.Q4_0}, "llama_draft_model": self.drafter, "llama_ubatch": ubatch, **more}

    def context(self, ubatch=None, flavour="llama-vulkan", **options):
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=self.OTHERS)
        return matrix.Context(hardware, {flavour: True}, matrix.constants(options.pop("constants", None)), 0, self.options(ubatch, **options))

    def memory(self, ubatch=None, descriptor=None, flavour="llama-vulkan", **options):
        return matrix._llama_memory(descriptor or self.d, self.context(ubatch, flavour=flavour, **options), flavour)

    def per_token(self, ubatch=None, descriptor=None, flavour="llama-vulkan", drafter="dflash2", **constants):
        return matrix._llama_bytes_per_token(descriptor or self.d, matrix.constants(constants), self.Q4_0, flavour, ubatch, drafter)

    def predicted_mib(self, context, ubatch):
        """What the matrix counts of the card for a start at `context` and `ubatch`: the card less what `_llama_memory` leaves usable (the runtime reserve, the
        desktop's use and its margin, the window layers' cache and the compute buffers' fixed part), plus the weights on the card with the drafter, and the
        context's tokens."""
        ctx = self.context(ubatch)
        memory = matrix._llama_memory(self.d, ctx, "llama-vulkan")
        per = matrix._llama_bytes_per_token(self.d, ctx.costs, self.Q4_0, "llama-vulkan", ubatch, memory["drafting"]["drafter"])
        return (ctx.vram_bytes - memory["usable"] + memory["gpu_weights"] + context * per) / self.MIB

    def row(self, ubatch=None, **options):
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=self.OTHERS)
        return matrix.evaluate(self.d, hardware, {"llama-vulkan": True}, options={**self.options(ubatch), **options})["engines"]["llama-vulkan"]

    # ---------------------------------------------------------------- the header

    def test_the_header_gives_the_layers_that_cache_every_token(self):
        self.assertEqual(matrix._llama_swa_layout(self.d, self.costs, "dflash2"), {"window": 2048, "swa": 39, "full": 13})
        # llama.cpp's period form of the key is the same pattern: every 4th layer is full
        scalar = classify.classify(fixtures.swa_gguf(self.dir, name="period.gguf", **{"muse-glimmer.attention.sliding_window_pattern": 4}))
        self.assertEqual(matrix._llama_swa_layout(scalar, self.costs, None), {"window": 2048, "swa": 39, "full": 13})
        self.assertEqual(self.per_token(descriptor=scalar), self.per_token())
        # the layers of the trunk only: the multi-token block of a 53-block file is no layer of the window's, whichever flag its entry has
        mtp_block = classify.classify(fixtures.swa_gguf(self.dir, name="nextn.gguf", **{
            "muse-glimmer.block_count": 53, "muse-glimmer.nextn_predict_layers": 1,
            "muse-glimmer.attention.sliding_window_pattern": [True, True, True, False] * 13 + [True]}))
        self.assertEqual(matrix._llama_swa_layout(mtp_block, self.costs, "dflash2"), {"window": 2048, "swa": 39, "full": 13})

    def test_what_the_header_does_not_say_is_sized_as_before(self):
        key = "muse-glimmer.attention.sliding_window_pattern"
        old = 52 * 2 * 2 * 128 * self.Q4_0 + 1024  # every layer, K and V, and their mask at llama-server's 512
        self.assertEqual(old, 14976 + 1024)
        for name, metadata in (("nopattern.gguf", {key: None}), ("nowindow.gguf", {"muse-glimmer.attention.sliding_window": None}),
                               ("allwindow.gguf", {key: 0}), ("allfull.gguf", {key: [False] * 52}), ("short.gguf", {key: [True] * 3 + [False] * 3})):
            descriptor = classify.classify(fixtures.swa_gguf(self.dir, name=name, **metadata))
            descriptor["bytes"] = self.d["bytes"]
            if name == "short.gguf":  # a short array leaves the other layers full: 3 of 52 are on the window, which is a model with a window
                self.assertEqual(matrix._llama_swa_layout(descriptor, self.costs, None), {"window": 2048, "swa": 3, "full": 49}, name)
                continue
            self.assertIsNone(matrix._llama_swa_layout(descriptor, self.costs, "dflash2"), name)
            self.assertEqual(self.per_token(descriptor=descriptor), old, name)
            memory = self.memory(descriptor=descriptor)
            self.assertIsNone(memory["swa"])
            # the assumed workspace and the drafter's 353 MiB, as for any model
            self.assertEqual(self.context().vram_bytes - memory["usable"], (512 + self.costs["llama_workspace_mib"] + self.OTHERS + 384) * self.MIB, name)
            self.assertEqual(memory["weights"], self.WEIGHTS + self.DRAFTER + 353 * self.MIB, name)

    def test_the_kinds_that_have_a_path_of_their_own_keep_it(self):
        # an indexer (qwen4exp: its -ub is chosen), the K/V heads of each block (nemochonk) and kv source layers (deepseek41) are not sized from the window
        qwen4 = classify.classify(fixtures.qwen4_gguf(self.dir, **{"qwen4exp.attention.sliding_window": 1024,
                                                                   "qwen4exp.attention.sliding_window_pattern": [True, True, True, False] * 10 + [False]}))
        self.assertEqual(qwen4["params"]["sliding_window"], 1024)
        self.assertIsNone(matrix._llama_swa_layout(qwen4, self.costs, "dflash2"))
        self.assertEqual(self.per_token(descriptor=qwen4, ubatch=512, drafter="mtp"), 12616)
        nano = classify.classify(fixtures.nemochonk_gguf(self.dir, **{"nemochonk.attention.sliding_window": 1024,
                                                                      "nemochonk.attention.sliding_window_pattern": [True] * 40 + [False]}))
        self.assertIsNone(matrix._llama_swa_layout(nano, self.costs, None))
        deepseek = classify.classify(fixtures.deepseek41_gguf(self.dir, **{"deepseek41.attention.sliding_window": 128,
                                                                          "deepseek41.attention.sliding_window_pattern": [True] * 20 + [False] * 20}))
        self.assertIsNone(matrix._llama_swa_layout(deepseek, self.costs, None))
        self.assertEqual(self.per_token(descriptor=deepseek, drafter=None), matrix._llama_source_layers_bytes(deepseek, self.costs, self.Q4_0, "llama-vulkan"))

    def test_a_launch_with_the_mtp_heads_own_context_is_sized_as_before(self):
        # the head's context has its own cache and compute buffers, which nothing measured counts: the whole-model arithmetic stands (53 layers, the head's included)
        key = "muse-glimmer.attention.sliding_window_pattern"
        headed = classify.classify(fixtures.swa_gguf(self.dir, name="head.gguf", **{"muse-glimmer.block_count": 53, "muse-glimmer.nextn_predict_layers": 1,
                                                                                    key: [True, True, True, False] * 13 + [False]}))
        self.assertTrue(headed["mtp"])
        self.assertIsNone(matrix._llama_swa_layout(headed, self.costs, "mtp"))
        self.assertEqual(self.per_token(descriptor=headed, drafter="mtp"), 53 * 288 + 2 * 1024)  # and a mask in each of the two contexts
        # with a DFlash2 drafter or none the head is not loaded, and the window's terms count the 52 layers of the trunk
        for drafter in ("dflash2", None):
            self.assertEqual(self.per_token(descriptor=headed, drafter=drafter), 13 * 288 + 1024, drafter)

    # ---------------------------------------------------------------- the terms, on the engine's log

    def test_a_context_token_costs_the_rows_of_the_full_layers_and_the_mask(self):
        # 13 full-attention layers x K and V of 2 heads x 128 values at q4_0 (0.5625 bytes a value) = 13 x 288 = 3,744 bytes, the log's 936.00 MiB at 262144 tokens;
        # the F16 mask of their attention, 2 bytes for each row of the micro-batch: 1,024 at -ub 512 (llama-server's default, which a start with no -ub is)
        self.assertEqual(self.per_token(), 3744 + 1024)
        self.assertEqual(self.per_token(ubatch=512), 4768)
        self.assertEqual(self.per_token(ubatch=1024), 3744 + 2048)
        self.assertEqual(self.per_token(ubatch=2048), 3744 + 4096)
        self.assertEqual(self.per_token(ubatch=256), 3744 + 512)
        self.assertEqual(self.per_token(drafter=None), 4768)  # the window's terms do not depend on the drafter, one llama.cpp context
        self.assertEqual(matrix._llama_bytes_per_token(self.d, self.costs, 2.0, "llama-vulkan", 512, "dflash2"), 13 * 2 * 2 * 128 * 2 + 1024)  # an F16 cache
        # llama-hip's compute buffers grow faster, in each context: measured on another model, taken as it is
        self.assertEqual(self.per_token(flavour="llama-hip"), 4768 + 1900)
        # the whole-model arithmetic said 14,976 a token and no mask: 3.1 times what the engine takes
        self.assertEqual(52 * 288, 14976)

    def test_the_fixed_terms_are_the_engines_log(self):
        # the window layers' cache is n_swa + n_ubatch cells padded to 256 of 39 layers x 288 bytes: the log's 2560 cells and 27.42 MiB, 4096 and 43.88
        for ubatch, cells, cache_mib, compute_mib in ((512, 2560, 27.42, 171.52), (2048, 4096, 43.88, 692.09)):
            terms = self.memory(ubatch)["swa"]
            self.assertEqual((terms["cells"], terms["swa"], terms["row_bytes"], terms["full"]), (cells, 39, 288, 13), ubatch)
            self.assertAlmostEqual(terms["cache"] / self.MIB, cache_mib, delta=0.01, msg=ubatch)
            self.assertAlmostEqual(terms["compute"] / self.MIB, compute_mib, delta=0.01, msg=ubatch)  # the Vulkan0 compute buffer less the mask's 256 and 1024 MiB at 262144
            self.assertEqual(terms["fixed"], terms["cache"] + terms["compute"])
        # between the two points the line; under 512, where nothing was measured, the value of 512 (the line going down would take less of the compute buffers at -ub 128,
        # 41 MiB, than any start of llama.cpp was seen to take, and the cut comes out of the runtime reserve). Past 2048 there is no start: llama.cpp cuts -ub to its -b
        compute = lambda ubatch: self.memory(ubatch)["swa"]["compute"] / self.MIB  # noqa: E731
        self.assertAlmostEqual(compute(1024), 171.52 + (692.09 - 171.52) / 3, delta=0.01)
        for ubatch in (1, 128, 256, 511):
            self.assertAlmostEqual(compute(ubatch), 171.52, delta=0.01, msg=ubatch)
        self.assertEqual(self.memory(4096)["swa"], self.memory(2048)["swa"])
        self.assertEqual(self.memory()["swa"]["ubatch"], 512)  # no -ub: llama-server's default
        # a row of the micro-batch took 53.4 bytes for each of the 6,656 values of a hidden state: under the 64 that a model with no terms of its own is charged
        self.assertAlmostEqual((692.09 - 171.52) * self.MIB / 1536 / self.d["params"]["hidden_size"], 53.4, delta=0.05)
        # the cache's cells are padded to 256 whatever the window: 1000 + 512 = 1512 -> 1536
        odd = classify.classify(fixtures.swa_gguf(self.dir, name="odd.gguf", **{"muse-glimmer.attention.sliding_window": 1000}))
        odd["bytes"] = self.d["bytes"]
        self.assertEqual(self.memory(descriptor=odd)["swa"]["cells"], 1536)

    def test_the_compute_buffers_and_the_cache_add_up_to_the_logs_target_rows(self):
        # the target alone, MiB: the weights on the card + the full layers' K/V + the window layers' cache + the Vulkan0 compute buffer, which was 427.52, 1195.52
        # and 1716.09 (the breakdown printed 16811, 20387 and 18116 as the target's own, 3 MiB over the sum of its lines)
        gpu_model = (self.WEIGHTS - self.TOKEN_EMBD) / self.MIB
        self.assertAlmostEqual(gpu_model, 15416.82, delta=0.01)
        for context, ubatch, self_mib in ((262144, 512, 16811), (1048576, 512, 20387), (262144, 2048, 18116)):
            terms = self.memory(ubatch)["swa"]
            full = context * 13 * 288 / self.MIB
            mask = context * ubatch * 2 / self.MIB
            engine = gpu_model + full + (terms["cache"] + terms["compute"]) / self.MIB + mask
            self.assertAlmostEqual(engine, self_mib, delta=3.5, msg=(context, ubatch))
            self.assertLessEqual(engine, self_mib)  # the sum is a little under the engine's own figure, which the drafter's term and the runtime reserve cover
        self.assertAlmostEqual(262144 * 3744 / self.MIB, 936.00, delta=0.001)
        self.assertAlmostEqual(1048576 * 3744 / self.MIB, 3744.00, delta=0.001)

    def test_the_drafters_buffers_grow_with_ub(self):
        # 807 MiB beyond its file at -ub 512, 2844 at 2048 (807 and 2844 are the starts' own: they include the idle card's 36 MiB); the line between them is over the one start
        # in between (1,280 at -ub 1024); under 512 the value of 512; past 2048 no start is
        costs = self.costs
        self.assertEqual([matrix._llama_swa_drafter_mib(costs, ub) for ub in (128, 256, 512)], [807, 807, 807])
        self.assertEqual(matrix._llama_swa_drafter_mib(costs, 2048), 2844)
        self.assertAlmostEqual(matrix._llama_swa_drafter_mib(costs, 1024), 807 + (2844 - 807) / 3, delta=0.001)
        self.assertGreater(matrix._llama_swa_drafter_mib(costs, 1024), 1280)
        self.assertEqual(self.memory(4096)["weights"], self.memory(2048)["weights"])
        self.assertAlmostEqual(self.DRAFTER / self.MIB, 1796.7, delta=0.01)  # the drafter's file
        for ubatch in (512, 1024, 2048):
            memory = self.memory(ubatch)
            self.assertEqual(memory["weights"], self.WEIGHTS + self.DRAFTER + int(matrix._llama_swa_drafter_mib(costs, ubatch) * self.MIB))
            self.assertEqual(memory["gpu_weights"], memory["weights"] - self.TOKEN_EMBD)  # token_embd.weight is read on the CPU; output.weight is a tensor of its own
        # another model's drafter keeps the constant measured with it
        self.assertEqual(self.costs["llama_dflash2_context_mib"], 353)

    def test_the_assumed_workspace_gives_way_to_the_measured_terms(self):
        # llama_workspace_mib (2048 by default, this machine's configuration 768) stands for the compute buffers' fixed part of a model that has none measured;
        # this one's are measured, and are not added to it
        runtime, desktop = 512, self.OTHERS + 384
        for workspace in (2048, 768, 0):
            memory = self.memory(constants={"llama_workspace_mib": workspace})
            self.assertEqual(self.CARD * self.MIB - memory["usable"], (runtime + desktop) * self.MIB + memory["swa"]["fixed"], workspace)
        self.assertAlmostEqual((self.CARD * self.MIB - self.memory()["usable"]) / self.MIB, 512 + 424 + 27.42 + 171.52, delta=0.01)
        # llama-hip adds its 965 MiB, as for any model
        hip = self.memory(flavour="llama-hip")
        self.assertEqual(self.CARD * self.MIB - hip["usable"], (runtime + desktop + 965) * self.MIB + hip["swa"]["fixed"])

    # ---------------------------------------------------------------- the VRAM that the engine will hold (`engine_vram`)

    UNDER, OVER = 268435456, 1073741824  # how far a prediction may be under and over what a start held: 256 MiB and 1 GiB (overgear's clue `memory-prediction`)

    def engine_vram(self, ubatch=None, **options):
        """The row's `engine_vram`, with the sum that the key promises checked."""
        found = self.row(ubatch, **options)["engine_vram"]
        self.assertEqual((set(found), found["from"]), ({"vram_bytes", "fixed_bytes", "context_bytes_per_token", "context", "from", "peak_bytes"}, "formula"))
        self.assertEqual(found["vram_bytes"], found["fixed_bytes"] + round(found["context"] * found["context_bytes_per_token"]))
        return found

    def test_engine_vram_of_the_measured_starts(self):
        # what the card held when the engine was ready less what it held before the start: 18.924 and 22.416 GiB with the DFlash2 drafter, 16.430 with no drafts (2026-12-21)
        for context, options, measured, predicted in (
                (262144, {}, 20319125504, 20354403385),  # 16,165,714,094 of weights + 1,883,980,192 + 807 MiB of the drafter + 28,753,920 + 171.52 MiB fixed + 262144 x 4,768
                (1048576, {}, int(22.416 * GIB), 24104111161),
                (262144, {"llama_spec": 0}, 17642070016, 17624222361)):  # the same without the drafter's 2,730,181,024
            found = self.engine_vram(512, max_context=context, **options)
            self.assertEqual((found["vram_bytes"], found["context"], found["context_bytes_per_token"]), (predicted, context, 4768.0), (context, options))
            self.assertGreaterEqual(found["vram_bytes"], measured - self.UNDER, (context, options))
            self.assertLessEqual(found["vram_bytes"], measured + self.OVER, (context, options))
            self.assertEqual(self.engine_vram(max_context=context, **options), found)  # no -ub is llama-server's 512

    def test_engine_vram_is_what_the_plan_counts_less_the_two_margins(self):
        # one sum, not two: the card that the plan fills is the engine's VRAM, the runtime reserve (512 MiB) and the desktop's (40 held and 384 of margin)
        for context, ubatch in ((262144, 512), (524288, 1024), (262144, 2048)):
            found = self.engine_vram(ubatch, max_context=context)
            self.assertAlmostEqual(found["vram_bytes"] / self.MIB + 512 + self.OTHERS + 384, self.predicted_mib(context, ubatch), delta=0.001, msg=(context, ubatch))
        # so a context that is cut to what fits is one whose engine fits the card with them, and one step of 1024 tokens more does not
        limited = self.engine_vram(2048, max_context=1048576)
        self.assertEqual(limited["context"], 377856)
        room = (self.CARD - 512 - self.OTHERS - 384) * self.MIB
        self.assertLessEqual(limited["vram_bytes"], room)
        self.assertGreater(limited["vram_bytes"] + 1024 * limited["context_bytes_per_token"], room)
        # the card's other clients and its size are no part of what the engine holds
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=900)
        busy = matrix.evaluate(self.d, hardware, {"llama-vulkan": True}, options={**self.options(512), "max_context": 262144})["engines"]["llama-vulkan"]
        alone, held = self.engine_vram(512, max_context=262144), busy["engine_vram"]
        self.assertEqual({**held, "peak_bytes": alone["peak_bytes"]}, alone)
        self.assertLessEqual(held["peak_bytes"], alone["peak_bytes"])  # but the F16 copy takes only the room that they leave
        unread = matrix.evaluate(self.d, fixtures.fake_hardware(vram_mib=0), {"llama-vulkan": True}, options={**self.options(512), "max_context": 262144})["engines"]["llama-vulkan"]
        self.assertEqual({**unread["engine_vram"], "peak_bytes": alone["peak_bytes"]}, alone)  # a machine whose card is not read: the engine is the same one

    def test_spec_0_plans_no_drafter(self):
        # a start with no drafts loads no drafter file: the row counted its 2.5 GiB all the same, and capped the context by them
        default, none = self.row(512, max_context=262144), self.row(512, max_context=262144, llama_spec=0)
        self.assertEqual((default["config"]["drafter"], default["config"]["spec"]), ("dflash2", 3))
        self.assertEqual((none["config"]["drafter"], none["config"]["spec"], none["config"]["draft_vocab"]), (None, None, None))
        less = default["engine_vram"]["vram_bytes"] - none["engine_vram"]["vram_bytes"]
        self.assertGreaterEqual(less, self.DRAFTER)
        self.assertEqual(less, self.DRAFTER + 807 * self.MIB)
        # 1500 MiB of the card held by others: 867,328 tokens with the drafter, the trained 1,048,576 without it
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=1500)
        contexts = [matrix.evaluate(self.d, hardware, {"llama-vulkan": True}, options={**self.options(), "constants": {"context_cap_tokens": 1048576}, **spec})
                    ["engines"]["llama-vulkan"]["config"]["max_context"] for spec in ({}, {"llama_spec": 0}, {"llama_spec": 3})]
        self.assertEqual(contexts, [867328, 1048576, 867328])  # a `spec` above 0 is a draft length: the drafter is there

    def test_engine_vram_counts_the_workspace_of_a_model_without_a_window(self):
        # no sliding window in the header: the assumed `llama_workspace_mib` stands for the buffers' part that does not grow (2048 by default, 768 on this machine), and every
        # layer caches every token, with the mask of its 512 rows beside the K/V
        bare = classify.classify(fixtures.swa_gguf(self.dir, name="bare.gguf", **{"muse-glimmer.attention.sliding_window_pattern": None}))
        bare["bytes"] = self.d["bytes"]
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=self.OTHERS)
        for workspace in (2048, 768, 0):
            for flavour, backend, growth in (("llama-vulkan", 0, 0), ("llama-hip", 965, 1900)):
                found = matrix.evaluate(bare, hardware, {flavour: True}, options={**self.options(), "llama_spec": 0, "max_context": 65536,
                                                                                  "constants": {"llama_workspace_mib": workspace}})["engines"][flavour]["engine_vram"]
                self.assertEqual(found["fixed_bytes"], self.WEIGHTS - self.TOKEN_EMBD + (workspace + backend) * self.MIB, (workspace, flavour))
                self.assertEqual((found["context"], found["context_bytes_per_token"]), (65536, 14976 + 1024 + growth), (workspace, flavour))
                self.assertEqual(found["vram_bytes"], found["fixed_bytes"] + 65536 * (14976 + 1024 + growth), (workspace, flavour))

    def test_engine_vram_of_layers_on_the_host_leaves_their_weights_out(self):
        # a card that does not hold the 16.2 GB of weights: `-ngl N`, and what the engine holds is the drafter and N of the 52 layers
        hardware = fixtures.fake_hardware(vram_mib=12000, vram_used_mib=self.OTHERS)
        row = matrix.evaluate(self.d, hardware, {"llama-vulkan": True}, options=self.options(512))["engines"]["llama-vulkan"]
        layers = row["config"]["gpu_layers"]
        self.assertTrue(0 < layers < 52, layers)
        target, whole = self.WEIGHTS - self.TOKEN_EMBD, self.engine_vram(512, max_context=262144)["fixed_bytes"]
        self.assertAlmostEqual(whole - row["engine_vram"]["fixed_bytes"], target * (52 - layers) / 52, delta=1)
        self.assertAlmostEqual(row["engine_vram"]["context_bytes_per_token"], 1024 + 3744 * layers / 52)  # the mask, and the K/V of the layers on the card: the others keep theirs
        self.assertLessEqual(row["engine_vram"]["vram_bytes"], (12000 - 512 - self.OTHERS - 384) * self.MIB)

    def test_estimate_stays_none_for_llama(self):
        # `estimate` is a speed: the page, `firemine models` and the choice of an engine read it, and llama.cpp has none before it is measured
        for options in ({}, {"max_context": 262144}, {"llama_spec": 0}):
            row = self.row(512, **options)
            self.assertIsNone(row["estimate"], options)
            self.assertIsNotNone(row["engine_vram"], options)

    def test_a_row_that_sizes_nothing_has_no_engine_vram(self):
        # no K/V geometry in the header: no context token is sized, and there is nothing to predict
        small = classify.classify(fixtures.small_gguf(self.dir))
        rows = self.evaluate(small, builds=ALL_BUILT)["engines"]
        self.assertTrue(rows["llama-vulkan"]["runnable"])
        self.assertIsNone(rows["llama-vulkan"]["engine_vram"])
        # a model that the engine does not read
        refused = self.evaluate(self.d, builds=ALL_BUILT, llama_builds=fixtures.llama_builds())["engines"]["llama-vulkan"]
        self.assertEqual((refused["eligible"], refused["engine_vram"]), (False, None))
        # the other engines' rows have no such key
        self.assertEqual({name for name, row in rows.items() if "engine_vram" in row}, set(matrix.LLAMA_FLAVOURS))

    # ---------------------------------------------------------------- the cards that were measured

    def test_the_predicted_card_is_over_every_start_that_held_and_under_one_gib_over(self):
        for context, ubatch, ready, peak, spilled in self.MEASURED:
            predicted = self.predicted_mib(context, ubatch)
            if spilled:  # the card was full ("Failed to allocate pinned memory") and the prompt read 301 and 346 tok/s instead of 744: the matrix does not start them
                self.assertGreater(predicted, self.CARD, (context, ubatch))
                continue
            gib = predicted / 1024
            self.assertGreaterEqual(gib, ready, (context, ubatch))  # never under the card when ready
            self.assertGreaterEqual(gib, peak, (context, ubatch))  # nor under its peak after a prompt (the runtime reserve and the desktop's margin cover the 0.16 to 0.23 GiB)
            self.assertLessEqual(predicted, self.CARD, (context, ubatch))
            # 0.91 GiB at the three starts with a target's own breakdown (the 512 MiB runtime reserve, the 384 of the desktop's margin and 40 less the 36 MiB that
            # the card held before); at -ub 1024, where the drafter's line is above the one start, 1.12
            self.assertLessEqual(gib - ready, 1.0 if ubatch != 1024 else 1.2, (context, ubatch))

    def test_a_start_without_ub_holds_the_whole_trained_context_with_the_drafter(self):
        # -ub 512, llama-server's default, 1,048,576 tokens: the engine took 22.452 GiB ready and 22.616 after a 21,032-token prompt on the 23.98 GiB card.
        # The whole-model arithmetic (16,000 bytes a token and 2048 MiB of workspace) put the context far under. The plan's own context is `context_cap_tokens` bounded
        # by the trained length: 65536 by default and 524288 in this machine's configuration, so the 1M context is what a start with this cap (below) or an explicit
        # `max_context` gets, and the row accepts it
        row = self.row(constants={"context_cap_tokens": 1048576})
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"], row["config"]["drafter"], row["config"]["spec"]), (1048576, None, "dflash2", 3))
        self.assertEqual((row["gates"], warning_codes(row)), ([], []))
        self.assertTrue(row["runnable"])
        self.assertAlmostEqual(self.predicted_mib(1048576, 512) / 1024, 23.363, delta=0.001)  # 636 MiB under the card
        # the same with -ub 512 asked, and as an explicit context
        for options in ({"llama_ubatch": 512}, {"max_context": 1048576}):
            config = self.row(constants={"context_cap_tokens": 1048576}, **options)["config"]
            self.assertEqual(config["max_context"], 1048576, options)
        # without the sliding-window terms the same card holds far less: the whole-model arithmetic with the default workspace and the drafter's 353 MiB
        bare = classify.classify(fixtures.swa_gguf(self.dir, name="bare.gguf", **{"muse-glimmer.attention.sliding_window_pattern": None}))
        bare["bytes"] = self.d["bytes"]
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=self.OTHERS)
        old = matrix.evaluate(bare, hardware, {"llama-vulkan": True}, options={**self.options(), "constants": {"context_cap_tokens": 1048576}})["engines"]["llama-vulkan"]
        self.assertEqual(old["config"]["max_context"], 262144)  # 16,000 bytes a token and 2048 MiB of workspace: a quarter of the context that the engine holds

    def test_a_larger_ub_that_spills_is_capped(self):
        # -ub 2048 at 1,048,576 and at 524,288 tokens spilled (23.713 and 23.885 GiB ready on a 23.98 GiB card); at 262144 it held, with 22.224 GiB
        constants = {"context_cap_tokens": 1048576}
        capped = self.row(2048, constants=constants)["config"]
        self.assertEqual(capped["ubatch"], 2048)
        self.assertLess(capped["max_context"], 524288)
        self.assertGreater(capped["max_context"], 262144)
        self.assertEqual(capped["max_context"], 377856)  # (24,560 - 512 - 424 - 771.7 MiB fixed - 20,057.5 of weights and drafter) / 7,840 bytes a token, to 1024
        # -ub 1024: the one start between, at 524288 tokens: it holds, and the 1M context does not
        middle = self.row(1024, constants=constants)["config"]
        self.assertEqual(middle["ubatch"], 1024)
        self.assertGreaterEqual(middle["max_context"], 524288)
        self.assertLess(middle["max_context"], 1048576)
        # the plan's context is what holds at every -ub the start can ask: the predicted card at it is under the card's
        for ubatch in (512, 1024, 2048):
            config = self.row(ubatch, constants=constants)["config"]
            self.assertLessEqual(self.predicted_mib(config["max_context"], ubatch), self.CARD, ubatch)

    def test_an_explicit_context_that_spilled_is_not_taken_as_asked(self):
        # -ub 2048 at 1,048,576 and at 524,288 tokens spilled into system memory (28.876 and 25.048 GiB by the matrix's count on a 23.98 GiB card; the prompt read at 301 and
        # 346 tok/s instead of 744) and on HIP, which does not spill, such a start fails. The terms of this kind of model are measured, so an explicit context is judged against
        # the room as the plan's own is: the row says the most that fits (`context_limited`), and a start that asked for more is refused (App.start_plan, overgear's check_arm)
        for context in (1048576, 524288):
            self.assertGreater(self.predicted_mib(context, 2048), self.CARD, context)
            row = self.row(2048, max_context=context)
            self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"]), (377856, 2048), context)
            (limited,) = [w for w in row["warnings"] if w["code"] == "context_limited"]
            self.assertEqual(limited["params"], {"requested": context, "limit": 377856})
            self.assertIn("at -ub 2048: 377856 tokens at most", limited["message"])
            self.assertTrue(row["eligible"])  # the model runs: it is the context that is refused
            self.assertLessEqual(self.predicted_mib(row["config"]["max_context"], 2048), self.CARD)
        # the same on llama-hip, whose compute buffers grow faster: fewer tokens, and the start would fail
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=self.OTHERS)
        hip = matrix.evaluate(self.d, hardware, {"llama-hip": True}, options={**self.options(2048), "max_context": 1048576})["engines"]["llama-hip"]
        self.assertLess(hip["config"]["max_context"], 377856)
        self.assertEqual([w["params"]["requested"] for w in hip["warnings"] if w["code"] == "context_limited"], [1048576])
        # what held at the -ub it held at is no problem: every start of the series that was measured and did not spill
        for ubatch, context in ((512, 1048576), (512, 262144), (1024, 524288), (2048, 262144), (2048, 377856)):
            row = self.row(ubatch, max_context=context)
            self.assertEqual((row["config"]["max_context"], warning_codes(row)), (context, []), (ubatch, context))
        # the whole-model arithmetic of a header with no pattern keeps its rule for a dense model: an explicit context is taken as asked
        bare = classify.classify(fixtures.swa_gguf(self.dir, name="bare.gguf", **{"muse-glimmer.attention.sliding_window_pattern": None}))
        bare["bytes"] = self.d["bytes"]
        old = matrix.evaluate(bare, hardware, {"llama-vulkan": True}, options={**self.options(2048), "max_context": 1048576})["engines"]["llama-vulkan"]
        self.assertEqual((old["config"]["max_context"], "context_limited" in warning_codes(old)), (1048576, False))

    def test_the_drafter_stays_whole_on_the_card_when_the_layers_are_offloaded(self):
        # -ngld all keeps the drafter on the card whole, and -ngl N splits the target's layers by what is left: the matrix spread the drafter's bytes and its buffers over
        # the layers too, and put the share of them that it spread on the host on the card, over what the card holds
        hardware = fixtures.fake_hardware(vram_mib=12000, vram_used_mib=self.OTHERS)  # a card the 16.9 GB of weights do not fit
        ctx = matrix.Context(hardware, {"llama-vulkan": True}, self.costs, 0, self.options(512))
        memory = matrix._llama_memory(self.d, ctx, "llama-vulkan")
        place = matrix._llama_placement(self.d, memory)
        self.assertFalse(place["fits"])
        drafter = self.DRAFTER + int(matrix._llama_swa_drafter_mib(self.costs, 512) * self.MIB)
        target = memory["gpu_weights"] - drafter
        layers = 52
        on_card = lambda n: drafter + target * n / layers  # noqa: E731
        self.assertLessEqual(on_card(place["gpu_layers"]), memory["usable"])
        self.assertGreater(on_card(place["gpu_layers"] + 1), memory["usable"])  # the most layers that the card holds beside the drafter
        # what stays on the host is the target's layers: the drafter is not among them
        self.assertEqual(place["host"], memory["ram_tables"] + target * (layers - place["gpu_layers"]) // layers)

    # ---------------------------------------------------------------- weights larger than the card

    LARGER = 29600000000  # the tensors of the Q8_0 file of the same model, with the same drafter beside it: the card does not hold them whole

    def larger_row(self, context, flavour="llama-vulkan", ubatch=None, vram_mib=CARD, ram_mib=120 * 1024, **options):
        """The row of a start of that file at `context` tokens."""
        hardware = fixtures.fake_hardware(vram_mib=vram_mib, vram_used_mib=self.OTHERS, ram_available_mib=ram_mib)
        larger = {**self.d, "bytes": {**self.d["bytes"], "weights": self.LARGER}}
        return matrix.evaluate(larger, hardware, {flavour: True}, options={**self.options(ubatch), "max_context": context, **options})["engines"][flavour]

    def on_the_card(self, layers, context, flavour="llama-vulkan", ubatch=512):
        """The bytes that such a start holds of the card with `layers` of its 52 there: the drafter and its buffers, the window layers' cache and the compute buffers' fixed part, the
        mask of the context, and for each of the layers its share of the weights and of the K/V, which llama.cpp keeps where the layer is."""
        hip = flavour == "llama-hip"
        each = (self.LARGER - self.TOKEN_EMBD + context * 13 * 288) / 52
        return (self.DRAFTER + int(matrix._llama_swa_drafter_mib(self.costs, ubatch) * self.MIB) + self.memory(ubatch)["swa"]["fixed"] + (965 * self.MIB if hip else 0)
                + context * (2 * ubatch + (1900 if hip else 0)) + layers * each)

    def test_the_layers_that_stay_on_the_card_leave_room_for_the_context(self):
        # `-ngl` was what the weights alone leave beside the drafter, one count at any context, so nothing had room for the 2.8 GiB of K/V of those layers and the 1 GiB of mask of
        # 1,048,576 tokens: such a start spills into system memory on Vulkan, and on HIP, which does not spill, it fails
        room = (self.CARD - 512 - self.OTHERS - 384) * self.MIB
        for flavour, ubatch, expected in (("llama-vulkan", 512, (39, 35, 32)), ("llama-hip", 512, (37, 32, 28)), ("llama-vulkan", 2048, (34, 28, 23))):
            rows = {context: self.larger_row(context, flavour, ubatch) for context in (32768, 524288, 1048576)}
            self.assertEqual(tuple(row["config"]["gpu_layers"] for row in rows.values()), expected, (flavour, ubatch))
            for context, row in rows.items():
                layers, start = row["config"]["gpu_layers"], (flavour, ubatch, context)
                codes = [code for code in warning_codes(row) if code != "prompt_reading_slows"]  # test_the_copy_has_the_room_that_the_layers_on_the_host_leave
                self.assertEqual((row["eligible"], row["config"]["max_context"], codes), (True, context, ["host_weights"]), start)
                self.assertLessEqual(self.on_the_card(layers, context, flavour, ubatch), room, start)
                self.assertGreater(self.on_the_card(layers + 1, context, flavour, ubatch), room, start)  # the most layers that the card holds with the context
                self.assertAlmostEqual(row["engine_vram"]["vram_bytes"], self.on_the_card(layers, context, flavour, ubatch), delta=2, msg=start)  # one sum: what the row says it holds
        # with no context asked for the row has the base one, whose tokens are counted the same way
        plain = self.larger_row(None)
        self.assertEqual((plain["config"]["max_context"], plain["config"]["gpu_layers"]), (32768, 39))

    def test_the_kv_of_the_layers_on_the_host_is_ram_that_the_weights_cannot_take(self):
        layers = self.larger_row(1048576)["config"]["gpu_layers"]
        on_host = (self.LARGER - self.TOKEN_EMBD + 1048576 * 13 * 288) * (52 - layers) / 52  # their weights and their K/V
        kept = 8 * GIB + 8192 * self.MIB  # what the system keeps and llama-server's prompt cache
        for ram_mib, fits in ((int((on_host + kept) / self.MIB) + 1, True), (int((on_host + kept) / self.MIB) - 1, False)):
            row = self.larger_row(1048576, ram_mib=ram_mib)
            self.assertEqual((row["eligible"], gate_codes(row, ok=False)), (fits, [] if fits else ["memory"]), ram_mib)
            message = next(g["message"] for g in row["gates"] if g["code"] == "memory")
            self.assertIn("the K/V of the layers on the host, 1.41 GiB, is counted out of that RAM", message)
        # refused, it says the 4.7 GiB that the context takes beside the weights: the VRAM and the RAM that are usable are more than the weights alone
        self.assertRegex(message, r"^30\.1 GiB of weights and 4\.7 GiB of context do not fit: .* are usable ")
        # the pinned load mode holds the same layers and K/V beside token_embd.weight and the engine's own 1.1 GiB, and leaves 5 GiB
        held = on_host + self.TOKEN_EMBD + int(1.1 * GIB)
        for ram_mib, fits in ((int((held + 5 * GIB) / self.MIB) + 1, True), (int((held + 5 * GIB) / self.MIB) - 1, False)):
            row = self.larger_row(1048576, ram_mib=ram_mib, llama_load_mode="none", llama_prompt_cache_mib=0)
            self.assertEqual((row["eligible"], row["config"]["gpu_layers"], row["gates"][0]["params"]["host_gib"]), (fits, layers, round(on_host / GIB, 2)), ram_mib)

    def test_a_context_that_no_count_of_layers_holds_is_limited(self):
        # a card with 357 MiB beside the drafter: with every layer on the host, and its K/V, the 1 GiB of the mask of 1,048,576 tokens is on the card still
        room = (4096 - 512 - self.OTHERS - 384) * self.MIB
        row = self.larger_row(1048576, vram_mib=4096)
        limit = warning_params(row, "context_limited")["limit"]
        self.assertEqual((row["config"]["gpu_layers"], row["config"]["max_context"], row["eligible"]), (0, limit, True))
        self.assertLessEqual(self.on_the_card(0, limit), room)
        self.assertGreater(self.on_the_card(0, limit + 1024), room)
        self.assertIn("even with every layer in host RAM: %d tokens at most" % limit, next(w["message"] for w in row["warnings"] if w["code"] == "context_limited"))
        self.assertNotIn("context_limited", warning_codes(self.larger_row(limit, vram_mib=4096)))  # that one is taken
        # a card that does not hold the drafter and the least context: there is no such start, whatever the RAM is. The refusal named the weights, the RAM and 0.0 GiB of context, all of which
        # fit by its own figures, and not the drafter
        for ram_mib in (120 * 1024, 1024):
            row = self.larger_row(1048576, vram_mib=3700, ram_mib=ram_mib)
            self.assertEqual((row["eligible"], gate_codes(row, ok=False)), (False, ["memory"]), ram_mib)
            self.assertEqual(row["gates"][0]["message"], "the drafter (2.54 GiB with its buffers) and the least context (4096 tokens) do not fit the card even with every layer in host RAM: "
                             "2.50 GiB of VRAM are usable", ram_mib)
            self.assertEqual(next(w["message"] for w in row["warnings"] if w["code"] == "context_limited"),
                             "the context does not fit the card even with every layer in host RAM: not even 4096 tokens do", ram_mib)
        # with no drafter it is the context alone, here on a card whose reserves are more than it has
        row = self.larger_row(1048576, vram_mib=1000, llama_spec=0)
        self.assertEqual((row["eligible"], row["gates"][0]["message"]),
                         (False, "the least context (4096 tokens) does not fit the card even with every layer in host RAM: 0.00 GiB of VRAM are usable"))

    def test_the_constants_are_listed_with_their_measurement(self):
        names = {row["name"]: row for row in matrix.constants_table()}
        for name, value in (("llama_swa_mask_row_bytes", 2), ("llama_swa_compute_fixed_mib", 171.52), ("llama_swa_compute_fixed_2048_mib", 692.09),
                            ("llama_dflash2_swa_context_mib", 807), ("llama_dflash2_swa_context_2048_mib", 2844)):
            self.assertEqual(names[name]["value"], value, name)
            self.assertIn("2026-12-21", names[name]["basis"], name)
            self.assertIn("1579b025", names[name]["basis"], name)
        self.assertEqual(matrix.LLAMA_SWA_UBATCHES, (512, 2048))

    # ---------------------------------------------------------------- the F16 copy of the K/V that a prompt's attention reads (llama.cpp patches 0039 to 0041)

    def slows(self, context, others, flavour="llama-vulkan", **options):
        """The parameters of the row's `prompt_reading_slows`, or None, and the MiB that the engine, its peak, the other programs and the reserve of the copy leave of the card."""
        hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=others)
        row = matrix.evaluate(self.d, hardware, {flavour: True}, options={**self.options(), "max_context": context, **options})["engines"][flavour]
        self.assertEqual(row["config"]["max_context"], context)
        found = [w["params"] for w in row["warnings"] if w["code"] == "prompt_reading_slows"]
        left = self.CARD - others - row["engine_vram"]["vram_bytes"] / self.MIB - self.costs["llama_vulkan_peak_mib"] - self.costs["llama_fa_scratch_reserve_mib"]
        return (found[0] if found else None), left

    def test_the_row_says_from_which_token_prompts_are_read_slower(self):
        # 1,024 bytes a token (2 K/V heads of 128 + 128 values of 2 bytes). A tenth of the context or less is not worth a warning, and at 262,144 tokens the whole copy fits
        for context, others, said in ((1048576, 40, False), (1048576, 300, True), (1048576, 600, True), (262144, 600, False)):
            found, left = self.slows(context, others)
            self.assertEqual(left * 1024 < 0.9 * context, said, (context, others))
            self.assertEqual(found is not None, said, (context, others))
            if said:
                self.assertEqual((found["tokens"], found["scratch_mib"]), (int(left * 1024), int(left)), (context, others))

    def test_the_row_says_what_a_request_adds_to_what_the_engine_holds_when_it_is_ready(self):
        # overgear's series mvmost-on-steps, 2026-12-23: 23,305 MiB at the peak without the copy and 23,429 with one of 128 MiB, 167 of them held by others; the terms make 22,988
        for context, flavour, copy in ((1048576, "llama-vulkan", None), (262144, "llama-vulkan", 256), (262144, "llama-hip", None)):
            with self.subTest(context=context, engine=flavour):
                row = matrix.evaluate(self.d, fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=300), {flavour: True}, options={**self.options(), "max_context": context})["engines"][flavour]
                if flavour == "llama-hip":  # nothing was measured there
                    self.assertEqual(row["engine_vram"]["peak_bytes"], 0)
                    continue
                if copy is None:  # what is left of the card, which the warning says
                    copy = self.slows(context, 300)[0]["scratch_mib"]
                self.assertEqual(row["engine_vram"]["peak_bytes"], (self.costs["llama_vulkan_peak_mib"] + copy) * self.MIB)

    def test_the_copy_has_the_room_that_the_layers_on_the_host_leave(self):
        # the plan of a file larger than the card fills it with layers, so what is left for the copy is the reserve's part and less than a layer: more than nine tenths of 1,048,576 tokens
        for context in (32768, 1048576):
            row = self.larger_row(context)
            found = [w["params"] for w in row["warnings"] if w["code"] == "prompt_reading_slows"]
            left = (self.CARD - self.OTHERS - self.costs["llama_vulkan_peak_mib"] - self.costs["llama_fa_scratch_reserve_mib"]) * self.MIB - row["engine_vram"]["vram_bytes"]
            self.assertGreater(left, 0, context)
            self.assertEqual([p["tokens"] for p in found], [left // 1024] if left // 1024 < 0.9 * context else [], context)

    def test_only_the_engine_that_makes_the_copy_speaks_of_it(self):
        unpatched = fixtures.llama_builds(pinned=None)
        unpatched["llama-vulkan"]["patched"] = False
        self.assertIsNotNone(self.slows(1048576, 600, llama_builds=fixtures.llama_builds(pinned=None))[0])
        self.assertIsNone(self.slows(1048576, 600, llama_builds=unpatched)[0])
        self.assertIsNone(self.slows(262144, 600, flavour="llama-hip")[0])

    def test_the_copy_never_takes_the_desktops_margin(self):
        self.assertEqual(self.costs["llama_fa_scratch_reserve_mib"], self.costs["display_margin_mib"])
        self.assertLess(self.costs["llama_vulkan_peak_mib"], self.costs["vram_runtime_reserve_mib"])  # it comes out of that reserve


class LlamaMicroBatchTest(MatrixTest):
    """What the micro-batch costs a GGUF with no terms of its own (no sliding window, no indexer, no kv source layers, no K/V heads of each block): every row of each llama.cpp context has a mask
    of the K/V, which grows with the context (`_llama_rows`, `_llama_bytes_per_token`), and a row past llama-server's 512 its activations, which do not (`_llama_row_activations`);
    `llama_workspace_mib` is the rest. On the byte counts of the real files and what the card held in overgear's arms (llama.cpp 1579b025, `-fa on`, `llama_workspace_mib` 768 as this
    machine has it): Huihui-Qwen3.5-4B-abliterated Q8_0 (qwen35: 32 layers, one in four with K/V, 4 heads of 256 values, hidden size 2560, `output.weight` tied; 262,144 tokens, no
    drafts, 2026-12-17 to 12-21), Qwen3.5-4B Q8_0 with an MTP head (the same trunk and one block more; 131,072 tokens, 2026-12-08), and MiniCPM5-15B-A2.5B i1-IQ3_S (28 layers with
    2 heads of 128 values, hidden size 2048, 16 of 160 experts used; 131,072 tokens, 2026-12-09)."""

    MIB = 1 << 20
    CONTEXT, HALF = 262144, 131072
    WEIGHTS, MTP_BLOCK = 4471435264, 128176128
    VOCABULARY = 179089408  # the copy of the LM head's rows for the draft vocabulary: what the start without it held less
    KV = {"q4_0": 18 / 32, "q8_0": 34 / 32, "f16": 2.0}
    META = {"general.architecture": "qwen35", "qwen35.block_count": 32, "qwen35.embedding_length": 2560, "qwen35.attention.head_count": 16,
            "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256, "qwen35.attention.value_length": 256,
            "qwen35.full_attention_interval": 4, "qwen35.context_length": 262144}
    MOE_META = {"general.architecture": "minicpm5_moe", "minicpm5_moe.block_count": 28, "minicpm5_moe.embedding_length": 2048, "minicpm5_moe.attention.head_count": 32,
                "minicpm5_moe.attention.head_count_kv": 2, "minicpm5_moe.attention.key_length": 128, "minicpm5_moe.attention.value_length": 128,
                "minicpm5_moe.expert_count": 160, "minicpm5_moe.expert_used_count": 16, "minicpm5_moe.context_length": 524288}
    # -ub (None: no flag) -> the card's VRAM when ready less before the start, and its peak over a session of coding prompts less before (None: not recorded then), llama-vulkan at q4_0
    MEASURED = {None: (7306575872, 7373234176), 128: (7043100672, None), 256: (7130923008, None), 1024: (7657869312, 7731019776), 2048: (8360464384, 8444129280)}
    HEADED = {None: 6625288192, 128: 6329561088, 256: 6428131328, 1024: 7019589632}  # the same model with its MTP head's drafts and the vocabulary, ready less before
    MOE = {None: 7814033408, 128: 7609548800, 256: 7677710336, 1024: 8086679552}

    def setUp(self):
        super().setUp()
        self.d = self.model()
        self.costs = matrix.constants()

    def model(self, name="small.gguf", weights=WEIGHTS, mtp=0, meta=META, **metadata):
        d = classify.classify(fixtures.write_gguf(os.path.join(self.dir, name), {**meta, **metadata}, [("token_embd.weight", (64, 1000), "Q8_0")]))
        d["bytes"] = {**d["bytes"], "weights": weights, "token_embd": 675430400, "host_only": 0, "mtp": mtp}
        return d

    def headed(self, vocabulary=0):
        """The file with the MTP head: 33 blocks, the last one the head's."""
        return self.model("headed.gguf", self.WEIGHTS + self.MTP_BLOCK + vocabulary, self.MTP_BLOCK, **{"qwen35.block_count": 33, "qwen35.nextn_predict_layers": 1})

    def moe(self):
        d = self.model("moe.gguf", 6584828800, meta=self.MOE_META)
        layers = [0] + [216268800] * 27  # the first layer is dense
        return {**d, "output_tied": False, "bytes": {**d["bytes"], "token_embd": 114892800, "experts": sum(layers), "experts_by_layer": layers}}

    def row(self, ubatch=None, flavour="llama-vulkan", kv="q4_0", vram_mib=24560, descriptor=None, constants=None, **options):
        return self.evaluate(descriptor or self.d, fixtures.fake_hardware(vram_mib=vram_mib, vram_used_mib=27), {flavour: True}, llama_kv_bytes={flavour: self.KV[kv]},
                             llama_ubatch=ubatch, constants={"llama_workspace_mib": 768, **(constants or {})}, **options)["engines"][flavour]

    def per_token(self, ubatch=None, descriptor=None, drafter=None, draft_ubatch=None):
        return matrix._llama_bytes_per_token(descriptor or self.d, self.costs, self.KV["q4_0"], "llama-vulkan", ubatch, drafter, draft_ubatch)

    def assert_covers(self, row, ready, peak=None):
        """The row's `engine_vram` is over what the card held (the peak of a session included) and less than 1 GiB over what it held when ready. The bytes it is over by."""
        found = row["engine_vram"]["vram_bytes"]
        self.assertGreaterEqual(found, peak or ready, row["config"])
        self.assertLessEqual(found, ready + GIB, row["config"])
        return found - ready

    def test_the_measured_starts_are_covered(self):
        # 4,471,435,264 of weights (the tied embedding matrix is on the card) + 768 MiB + 262144 x 9,216 of K/V (8 layers x 2 x 4 x 256 x 0.5625) + the mask, 2 x 262144 for every row, and
        # 64 x 2560 for each row past 512. The start at -ub 2048 was planned as the one at 512, 0.62 GiB under what it held when ready
        predicted = {None: 7961096192, 128: 7759769600, 256: 7826878464, 1024: 8313417728, 2048: 9018060800}
        for ubatch, (ready, peak) in self.MEASURED.items():
            row = self.row(ubatch, max_context=self.CONTEXT)
            self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"], row["config"]["drafter"]), (self.CONTEXT, ubatch, None), ubatch)
            self.assertEqual(row["engine_vram"]["vram_bytes"], predicted[ubatch], ubatch)
            over = self.assert_covers(row, ready, peak)
            if ubatch in (None, 1024, 2048):  # the workspace is what is over, and it is the same at every -ub from 512 on: 768 MiB less the 143.8 that the buffers hold beside the mask
                self.assertAlmostEqual(over / self.MIB, 768 - 143.8, delta=3.1, msg=ubatch)

    def test_the_same_model_at_the_other_kv_types_and_on_hip(self):
        # the arms that changed nothing but the K/V type or the backend, at llama-server's own -ub: the K/V rows and the HIP terms are right beside the mask
        for flavour, kv, ready, predicted in (("llama-vulkan", "q8_0", 9454067712, 10108579840), ("llama-vulkan", "f16", 13478264832, 14135111680),
                                              ("llama-hip", "q4_0", 8805404672, 9471045632)):
            row = self.row(flavour=flavour, kv=kv, max_context=self.CONTEXT)
            self.assertEqual(row["engine_vram"]["vram_bytes"], predicted, (flavour, kv))
            self.assertAlmostEqual(self.assert_covers(row, ready) / self.MIB, 768 - 143.8, delta=11, msg=(flavour, kv))

    def test_the_mask_of_the_first_512_rows_grows_with_the_context(self):
        # Qwen3.5-4B with its head and `spec` 0 at 131,072 tokens held 5,964,390,400 bytes, and Huihui's file of the same trunk 7,306,575,872 at 262,144: a token more is 10,240 bytes, 9,216 of
        # K/V and 1,024 of mask. The workspace stood for the mask too, so what a row was over by shrank as the context grew: past about 639,000 tokens (286,000 with a head's
        # context) the plan of such a model was under what it held
        low, high = 5964390400, self.MEASURED[None][0]
        self.assertAlmostEqual((high - low) / (self.CONTEXT - self.HALF), 9216 + 1024, delta=0.1)
        self.assertEqual(self.per_token(), 9216 + 1024)
        over = [self.assert_covers(self.row(descriptor=self.headed(), max_context=self.HALF, llama_spec=0), low), self.assert_covers(self.row(max_context=self.CONTEXT), high)]
        self.assertLess(abs(over[0] - over[1]), 16384)  # one figure at both contexts
        # the same in the two contexts of the starts that draft with the head, whatever the -ub of each
        for ubatch, ready in self.HEADED.items():
            row = self.row(ubatch, descriptor=self.headed(self.VOCABULARY), max_context=self.HALF)
            self.assertEqual(row["config"]["drafter"], "mtp")
            self.assertAlmostEqual(self.assert_covers(row, ready) / self.MIB, 600, delta=50, msg=ubatch)
        self.assertAlmostEqual(self.assert_covers(self.row(descriptor=self.headed(self.VOCABULARY), max_context=self.HALF, llama_draft_ubatch=128), 6488436736) / self.MIB, 600, delta=50)

    def test_a_start_with_no_drafts_caches_the_layers_of_the_trunk(self):
        # `spec` 0 of the file with a head: 8 layers of K/V and the trunk's bytes, as the file without a head has. The row counted the head's ninth layer, 1,152 bytes a token
        spec0 = self.row(descriptor=self.headed(), max_context=self.HALF, llama_spec=0)["engine_vram"]
        self.assertEqual(spec0, self.row(max_context=self.HALF)["engine_vram"])
        self.assertEqual((spec0["vram_bytes"], spec0["context_bytes_per_token"]), (6618918912, 9216 + 1024))
        # drafting, the head's block, its layer of K/V and its context's mask are there: the start without the vocabulary held 6,446,198,784
        drafting = self.row(descriptor=self.headed(), max_context=self.HALF)
        self.assertEqual(drafting["engine_vram"]["context_bytes_per_token"], 9 * 1152 + 2 * 1024)
        self.assertEqual(drafting["engine_vram"]["fixed_bytes"] - spec0["fixed_bytes"], self.MTP_BLOCK)
        self.assert_covers(drafting, 6446198784)

    def test_a_row_of_the_micro_batch_costs_what_the_steps_measured(self):
        # the card grew by one figure a row on every step from 128 to 2048: the mask of the K/V, 2 bytes for each of the 262,144 cells, and 161,840 bytes, 63.2 for each of the
        # 2,560 values of a hidden state, counted as 64
        modelled = (self.per_token(1024) - self.per_token(512)) / 512 * self.CONTEXT + matrix._llama_row_activations(self.d, self.costs)
        self.assertEqual(modelled, 688128)
        ready = {ubatch or 512: held[0] for ubatch, held in self.MEASURED.items()}
        for low, high in ((128, 256), (256, 512), (512, 1024), (1024, 2048)):
            step = (ready[high] - ready[low]) / (high - low)
            self.assertAlmostEqual(step, 686128, delta=20, msg=(low, high))
            self.assertTrue(step <= modelled <= 1.005 * step, (low, high))
        # the head's own context took 356,384 bytes a row at 131,072 tokens (6,625,288,192 bytes, and 6,488,436,736 with its micro-batch at 128), its mask among them: charged the same
        draft = (self.HEADED[None] - 6488436736) / (512 - 128)
        self.assertEqual(draft, 356384)
        self.assertGreater(2 * self.HALF + matrix._llama_row_activations(self.headed(), self.costs), draft)

    def test_a_row_of_a_moe_model_costs_two_outputs_for_each_expert_used(self):
        # MiniCPM5 took 532,512 bytes a row on every step, 262,144 of mask and 270,368 = 2048 x 4 x (2 x 16 + 1) + 32; the dense model's 64 for each value of the hidden size would be 131,072
        d = self.moe()
        self.assertEqual((d["moe"], d["params"]["num_experts_per_tok"]), (True, 16))
        activations = matrix._llama_row_activations(d, self.costs)
        self.assertEqual(activations, 2048 * 4 * (2 * 16 + 2))
        ready = {ubatch or 512: held for ubatch, held in self.MOE.items()}
        for low, high in ((128, 256), (256, 512), (512, 1024)):
            step = (ready[high] - ready[low]) / (high - low)
            self.assertEqual(step, 532512, (low, high))
            self.assertTrue(step <= 2 * self.HALF + activations <= 1.02 * step, (low, high))
        for ubatch, held in self.MOE.items():
            row = self.row(ubatch, descriptor=d, max_context=self.HALF)
            self.assertEqual((row["config"]["ubatch"], row["config"]["cpu_moe_layers"]), (ubatch, None))
            self.assertGreater(self.assert_covers(row, held) / self.MIB, 768 - 145.8 - 1, ubatch)
        # gemma-4-26B-A4B (2816 wide, 8 used): 467,520 bytes a row from -ub 128 to 256, less the masks of its two caches (2 x 131,072 and 2 x 1,280) 202,816: 4 x (2 x 8 + 2) x 2816 + 64
        gemma = {**d, "params": {**d["params"], "hidden_size": 2816, "num_experts_per_tok": 8}}
        self.assertAlmostEqual((12248195072 - 12188352512) / 128 - 2 * 131072 - 2 * 1280, matrix._llama_row_activations(gemma, self.costs), delta=64)
        # few experts used: a dense layer's peak is the graph's, and the two do not add up
        few = {**d, "params": {**d["params"], "num_experts_per_tok": 4}}
        self.assertEqual(matrix._llama_row_activations(few, self.costs), 2048 * 64)

    def test_every_row_has_its_mask_and_the_rows_past_512_their_activations(self):
        memory = lambda ubatch: matrix._llama_memory(self.d, matrix.Context(fixtures.fake_hardware(), {}, self.costs, 0, {"llama_ubatch": ubatch}), "llama-vulkan")  # noqa: E731
        workspace = self.costs["llama_workspace_mib"] * self.MIB
        # the workspace is the buffers' fixed part at 512: a smaller -ub gives nothing of it back, and less mask
        for ubatch, mask, fixed_mib in ((None, 1024, 0), (1, 2, 0), (128, 256, 0), (256, 512, 0), (512, 1024, 0), (1024, 2048, 80), (2048, 4096, 240)):
            self.assertEqual((self.per_token(ubatch), memory(ubatch)["fixed"]), (9216 + mask, workspace + fixed_mib * self.MIB), ubatch)
            self.assertEqual(memory(None)["usable"] - memory(ubatch)["usable"], fixed_mib * self.MIB, ubatch)

    def test_no_start_has_a_micro_batch_past_llama_servers_batch(self):
        # llama.cpp cuts -ub to -b, 2048 unless a start says otherwise, and the launcher passes none: a start that asks for 4096 has 2048 rows, whatever the kind of model
        self.assertEqual(matrix.LLAMA_BATCH, 2048)
        self.assertEqual([matrix._llama_ubatch(asked) for asked in (None, 128, 512, 2048, 2049, 4096)], [512, 128, 512, 2048, 2048, 2048])
        swa, q4 = classify.classify(fixtures.swa_gguf(self.dir)), classify.classify(fixtures.qwen4_gguf(self.dir))
        nano = classify.classify(fixtures.nemochonk_gguf(self.dir))
        for descriptor, flavour in ((self.d, "llama-vulkan"), (self.headed(), "llama-vulkan"), (self.moe(), "llama-vulkan"), (swa, "llama-vulkan"), (q4, "llama-vulkan"), (nano, "llama-next-hip")):
            held = [self.row(ubatch, flavour, descriptor=descriptor, max_context=65536, llama_draft_ubatch=ubatch)["engine_vram"] for ubatch in (2048, 4096)]
            self.assertIsNotNone(held[0], descriptor["arch"])
            self.assertEqual(held[0], held[1], descriptor["arch"])

    def test_each_llama_cpp_context_has_its_own_rows(self):
        # the MTP head drafts in a context of its own, whose micro-batch is the target's unless `draft_ubatch` says. A DFlash2 drafter's buffers are its own constant's
        headed = self.headed()
        rows = lambda drafter, ubatch, draft=None: matrix._llama_rows(headed, self.costs, drafter, ubatch, draft)  # noqa: E731
        for asked, found in ((("mtp", None), (1024, 0)), (("mtp", 512), (1024, 0)), (("mtp", 1024), (2048, 1024)), (("mtp", 1024, 32), (1056, 512)), (("mtp", None, 1024), (1536, 512)),
                             (("mtp", 4096), (4096, 3072)), ((None, 1024), (1024, 512)), (("dflash2", 1024), (1024, 512)), ((None, 1024, 2048), (1024, 512))):  # no head loaded: no such context
            self.assertEqual(rows(*asked), found, asked)
        kv = 9 * 2 * 4 * 256 * 18 / 32  # ceil(33 / 4) layers, 8 when the head does not draft
        self.assertEqual([self.per_token(1024, headed, "mtp"), self.per_token(1024, headed, "mtp", 32), self.per_token(1024, headed)], [kv + 2 * 2048, kv + 2048 + 64, kv - 1152 + 2048])

    def test_the_kinds_with_terms_of_their_own_are_not_charged_twice(self):
        # their -ub is in their own terms (the window's mask and fixed part, the indexer's scores, nemochonk's rows), or was measured and is not planned for (deepseek41)
        for descriptor, drafter in ((classify.classify(fixtures.swa_gguf(self.dir)), None), (classify.classify(fixtures.qwen4_gguf(self.dir)), "mtp"),
                                    (classify.classify(fixtures.nemochonk_gguf(self.dir)), "mtp"), (classify.classify(fixtures.deepseek41_gguf(self.dir)), None)):
            self.assertEqual(matrix._llama_rows(descriptor, self.costs, drafter, 2048), (0, 0), descriptor["arch"])
        self.assertEqual(matrix._llama_rows(self.d, self.costs, None, 2048), (2048, 1536))

    def test_the_context_the_plan_chooses_leaves_room_for_the_rows(self):
        # a card of 8 GiB: (8,192 - 512 - 768 - 27 - 384 MiB - the weights) / 10,240 bytes a token at 512, less 240 MiB and / 13,312 at 2048, each to 1024
        contexts = {}
        for ubatch in (None, 2048):
            row = self.row(ubatch, vram_mib=8192, constants={"context_cap_tokens": self.CONTEXT})
            contexts[ubatch] = row["config"]["max_context"]
            self.assertLessEqual(row["engine_vram"]["vram_bytes"], (8192 - 512 - 27 - 384) * self.MIB, ubatch)
        self.assertEqual(contexts, {None: 228352, 2048: 156672})
        # on this machine's card the model keeps its whole trained context on both backends, at every -ub and K/V type, with the desktop's use at its largest (832 MiB)
        hardware = fixtures.fake_hardware(vram_mib=24560, vram_used_mib=832)
        for flavour, ubatch, kv in itertools.product(("llama-vulkan", "llama-hip"), (None, 2048), self.KV):
            row = self.evaluate(self.d, hardware, {flavour: True}, llama_kv_bytes={flavour: self.KV[kv]}, llama_ubatch=ubatch,
                                constants={"llama_workspace_mib": 768, "context_cap_tokens": 524288})["engines"][flavour]
            self.assertEqual((row["config"]["max_context"], row["config"]["gpu_layers"]), (self.CONTEXT, None), (flavour, ubatch, kv))
        # an explicit context of a dense model with no measured terms is still taken as asked
        asked = self.row(2048, vram_mib=8192, max_context=self.CONTEXT)
        self.assertEqual((asked["config"]["max_context"], "context_limited" in warning_codes(asked)), (self.CONTEXT, False))

    def test_a_moe_model_keeps_more_experts_on_the_host_for_a_larger_ubatch(self):
        plain = classify.classify(fixtures.qwen4_gguf(self.dir, stem="plain", **{
            "qwen4exp.attention.indexer.head_count": None, "qwen4exp.attention.indexer.key_length": None, "qwen4exp.attention.compress_ratios": None}))
        on_card = plain["bytes"]["weights"] - plain["bytes"]["host_only"] - plain["bytes"]["token_embd"]
        per = 6336 + 2 * 1024  # the K/V of a token and its mask in the two contexts at -ub 512
        vram_mib = 512 + 2048 + -(-(on_card + self.CONTEXT * per) // self.MIB)  # the card that holds the model and the context at -ub 512, to a MiB
        options = {"llama_kv_bytes": {"llama-vulkan": self.KV["q4_0"]}, "constants": {"context_cap_tokens": self.CONTEXT}}
        layers = {}
        for ubatch in (None, 2048):
            config = self.evaluate(plain, fixtures.fake_hardware(vram_mib=vram_mib), {"llama-vulkan": True}, llama_ubatch=ubatch, **options)["engines"]["llama-vulkan"]["config"]
            self.assertEqual((config["max_context"], config["ubatch"]), (self.CONTEXT, ubatch))
            layers[ubatch] = config["cpu_moe_layers"]
        # 1,536 rows more in each of two contexts: 2 bytes for 262,144 tokens and 4 x (2 x 8 + 2) x 2,048 bytes, 1,968 MiB, which the experts of six layers (364 MiB each) free
        self.assertEqual((2 * 1536 * (2 * self.CONTEXT + 72 * 2048)) // self.MIB, 1968)
        self.assertEqual(layers, {None: None, 2048: 6})

    def test_the_constants_are_listed_with_their_measurement(self):
        listed = {row["name"]: row for row in matrix.constants_table()}
        rows, workspace = listed["llama_ubatch_row_hidden_bytes"], listed["llama_workspace_mib"]
        self.assertEqual((rows["value"], rows["unit"]), (64, "bytes"))
        for said in ("1579b025", "2026-12-17", "8,360,464,384", "qwen35", "MiniCPM5-15B-A2.5B", "gemma-4-26B-A4B", "HIP past 512 was not measured"):
            self.assertIn(said, rows["basis"])
        for said in ("does not grow with the context", "143.8", "145.8"):
            self.assertIn(said, workspace["basis"])


class MeasuredStepsTest(MatrixTest):
    """The larger steps for a prompt that `overgear steps` measured (`options["llama_steps"]`, from the registry's `measured_steps`): what they are of, and which rows have them."""

    CONTEXT, KV = 131072, 18 / 32
    FIGURES = {"kv_bytes": KV, "ubatch": 512, "experts_on_host": True, "drafter": None, "context": CONTEXT, "steps": [[1024, 65536], [2048, 8192]], "reserved_mib": 900, "adds_mib": 0, "build": "sha", "at": "2026-12-29T09:00:00+01:00"}

    def row(self, descriptor, figures=None, context=CONTEXT, flavour="llama-vulkan", **options):
        options = {"llama_kv_bytes": {flavour: self.KV}, "llama_steps": {flavour: [figures]} if figures else {}, **options}
        return self.evaluate(descriptor, fixtures.fake_hardware(vram_mib=24560, vram_used_mib=40), {flavour: True}, max_context=context, **options)["engines"][flavour]["config"]

    def test_the_figures_are_of_one_kind_of_start_and_of_no_shorter_context(self):
        config = {"max_context": self.CONTEXT, "ubatch": None, "cpu_moe_layers": 4}
        self.assertEqual(matrix.llama_steps_with(self.KV, config), {key: self.FIGURES[key] for key in ("kv_bytes", "ubatch", "experts_on_host", "drafter")})
        self.assertEqual(matrix.llama_steps([self.FIGURES], self.KV, config), "1024:65536,2048:8192")
        self.assertEqual(matrix.llama_steps([self.FIGURES], self.KV, {**config, "max_context": 2 * self.CONTEXT}), "1024:65536,2048:8192")  # it reserves no less
        self.assertEqual(matrix.llama_steps([{**self.FIGURES, "steps": []}], self.KV, config), "")
        for kv, change in ((2.0, {}), (self.KV, {"ubatch": 256}), (self.KV, {"cpu_moe_layers": 0}), (self.KV, {"max_context": self.CONTEXT - 1024}), (self.KV, {"max_context": None}),
                           (self.KV, {"drafter": "dspark"})):  # the target's buffers hold what a drafter file reads of its layers
            with self.subTest(kv=kv, change=change):
                self.assertIsNone(matrix.llama_steps([self.FIGURES], kv, {**config, **change}))
        self.assertIsNone(matrix.llama_steps(None, self.KV, config))

    def test_a_start_has_the_steps_of_the_longest_context_that_is_no_longer_than_its_own(self):
        """The most cells of a step are never over the context that was measured: with the figures of half the context alone, a prompt past them would go back to steps of `-ub`."""
        config = {"max_context": self.CONTEXT, "ubatch": None, "cpu_moe_layers": 4}
        half = {**self.FIGURES, "context": self.CONTEXT // 2, "steps": [[1024, 8192]]}
        for measured in ([half, self.FIGURES], [self.FIGURES, half]):
            self.assertEqual(matrix.llama_steps(measured, self.KV, config), "1024:65536,2048:8192")
            self.assertEqual(matrix.llama_steps(measured, self.KV, {**config, "max_context": self.CONTEXT - 1024}), "1024:8192")
        other = {**self.FIGURES, "context": self.CONTEXT, "kv_bytes": 2.0, "steps": [[1024, 1024]]}  # of another start
        self.assertEqual(matrix.llama_steps([half, other], self.KV, config), "1024:8192")

    def test_a_row_with_experts_in_the_ram_has_them_and_no_other_row(self):
        large, small = (classify.classify(fixtures.hybrid_gguf(self.dir, name=name + ".gguf", experts=experts)) for name, experts in (("large", "F16"), ("small", "Q4_K")))
        self.assertTrue(self.row(large)["cpu_moe_layers"])
        self.assertNotIn("short_ubatch", self.row(large))  # nobody measured it
        self.assertEqual(self.row(large, self.FIGURES)["short_ubatch"], "1024:65536,2048:8192")
        unpatched = {"llama-vulkan": {"architectures": None, "patched": False, "defer_to": ()}}
        for what, config in (("another start", self.row(large, {**self.FIGURES, "ubatch": 256})), ("a shorter context", self.row(large, self.FIGURES, self.CONTEXT // 2)), ("none fits", self.row(large, {**self.FIGURES, "steps": []})),
                             ("a build without the patch", self.row(large, self.FIGURES, llama_builds=unpatched)), ("the figures of another engine", self.row(large, llama_steps={"llama-hip": [self.FIGURES]}))):
            with self.subTest(what):
                self.assertNotIn("short_ubatch", config)
        whole = self.row(small, {**self.FIGURES, "experts_on_host": False})
        self.assertFalse(whole["cpu_moe_layers"])
        self.assertNotIn("short_ubatch", whole)  # overgear tries them there


class MeasuredMemoryTest(MatrixTest):
    """The memory that real starts of a model measured (`options["llama_measured"]`, from the registry's `measured_memory`) in the place of the formula, on a hybrid model that the matrix has no
    terms for: its header sizes no context token, so without figures its context is taken as asked and its row predicts nothing."""

    CARD, CONTEXT, Q4_0, MIB = 24560, 1048576, 18 / 32, 1 << 20

    def setUp(self):
        super().setUp()
        self.d = classify.classify(fixtures.hybrid_gguf(self.dir))
        self.dense_model = classify.classify(fixtures.hybrid_gguf(self.dir, name="dense-Q4_K_M.gguf", experts=None))

    def figures(self, **changes):
        return {"kv_bytes": self.Q4_0, "ubatch": 512, "draft_ubatch": None, "drafter": None, "context_bytes_per_token": 8000.0, "beside_weights_bytes": GIB,
                "holds": {"context": 131072, "vram_bytes": 0}, "of": "hybrid", "build": "sha", "at": "2026-12-22T09:00:00+01:00", **changes}

    def row(self, figures=None, descriptor=None, others=40, flavour="llama-vulkan", vram_mib=CARD, **options):
        options = {"llama_kv_bytes": {flavour: self.Q4_0}, "llama_measured": {flavour: figures} if figures else {}, **options}
        hardware = fixtures.fake_hardware(vram_mib=vram_mib, vram_used_mib=others)
        return self.evaluate(descriptor or self.d, hardware, {flavour: True}, **options)["engines"][flavour]

    def on_card(self, descriptor):
        return descriptor["bytes"]["weights"] - descriptor["bytes"]["token_embd"]  # output.weight is in the file: token_embd stays on the host

    def test_measured_figures_take_the_place_of_the_formula(self):
        asked = self.row(max_context=self.CONTEXT)
        self.assertEqual((asked["engine_vram"], asked["config"]["max_context"], warning_codes(asked)), (None, self.CONTEXT, []))
        fixed = self.on_card(self.d) + GIB
        # what the matrix counts for a model that nobody measured (the workspace, the rows of a micro-batch, llama-hip's own buffers) is inside what was measured, and is not added to it
        for flavour, constants in itertools.product(("llama-vulkan", "llama-hip"), ({}, {"llama_workspace_mib": 4096, "llama_ubatch_row_hidden_bytes": 640})):
            row = self.row(self.figures(), max_context=self.CONTEXT, flavour=flavour, constants=constants)
            self.assertEqual(row["engine_vram"], {"vram_bytes": fixed + 8000 * self.CONTEXT, "fixed_bytes": fixed, "context_bytes_per_token": 8000.0, "context": self.CONTEXT, "from": "measured", "peak_bytes": 0})
            self.assertEqual((row["config"]["cpu_moe_layers"], row["runnable"], warning_codes(row)), (None, True, []))
        # an engine reads its own figures only; with no context asked for, the launcher's cap takes the place of the 32,768 tokens of a header that sizes nothing
        self.assertIsNone(self.row(flavour="llama-hip", llama_measured={"llama-vulkan": self.figures()})["engine_vram"])
        self.assertEqual([self.row(figures)["config"]["max_context"] for figures in (None, self.figures())], [32768, 65536])

    def test_the_layers_of_experts_in_ram_follow_the_measured_cost(self):
        d = classify.classify(fixtures.hybrid_gguf(self.dir, name="large.gguf", experts="F16"))
        by_layer, room = d["bytes"]["experts_by_layer"], (self.CARD - 512 - 40 - 384) * self.MIB - GIB
        layers = {}
        for per in (4000.0, 8000.0):
            row = self.row(self.figures(context_bytes_per_token=per), d, max_context=self.CONTEXT)
            layers[per] = row["config"]["cpu_moe_layers"]
            on_card = self.on_card(d) - sum(by_layer[:layers[per]])
            self.assertLessEqual(on_card + per * self.CONTEXT, room)
            self.assertGreater(on_card + by_layer[layers[per] - 1] + per * self.CONTEXT, room)  # one layer fewer does not fit
            self.assertEqual(row["engine_vram"]["fixed_bytes"], on_card + GIB)
        self.assertLess(layers[4000.0], layers[8000.0])

    def test_figures_of_another_kv_type_micro_batch_or_drafter_are_not_used(self):
        drafts = {"llama_draft_model": {"kind": "dflash2", "bytes": GIB, "experts": 0, "most_drafts": 15}}
        for what, figures, options, right in (
                ("K/V type", self.figures(kv_bytes=2.0), {}, self.figures()),
                ("micro-batch", self.figures(), {"llama_ubatch": 2048}, self.figures(ubatch=2048)),
                ("draft micro-batch", self.figures(drafter="dflash2", draft_ubatch=32), drafts, self.figures(drafter="dflash2", draft_ubatch=512)),
                ("drafter", self.figures(), drafts, self.figures(drafter="dflash2", draft_ubatch=512))):
            with self.subTest(what):
                self.assertEqual(self.row(figures, max_context=self.CONTEXT, **options), self.row(max_context=self.CONTEXT, **options))
                self.assertEqual(self.row(right, max_context=self.CONTEXT, **options)["engine_vram"]["from"], "measured")
        # the drafter's file is counted by its size, and what it takes beyond that, which was measured with the rest, not again: nor beside sliding-window layers, which have terms of their own for it
        for d in (self.d, classify.classify(fixtures.swa_gguf(self.dir))):
            found = self.row(self.figures(drafter="dflash2", draft_ubatch=512), d, max_context=self.CONTEXT, **drafts)["engine_vram"]
            self.assertEqual((found["from"], found["fixed_bytes"], found["context_bytes_per_token"]), ("measured", self.on_card(d) + GIB + GIB, 8000.0))
        # a start with no drafts has no draft context, whatever micro-batch it asks for it
        self.assertEqual(self.row(self.figures(), max_context=self.CONTEXT, llama_draft_ubatch=32, llama_spec=0, **drafts)["engine_vram"]["from"], "measured")

    def test_a_model_with_an_indexer_keeps_its_formula(self):
        d = classify.classify(fixtures.qwen4_gguf(self.dir))  # its buffers grow with the micro-batch, which the launcher chooses for the context
        for context in (None, 65536, self.CONTEXT):
            row = self.row(self.figures(drafter="mtp", draft_ubatch=512), d, max_context=context)
            self.assertEqual(row, self.row(None, d, max_context=context))
            self.assertEqual(row["engine_vram"]["from"], "formula")

    def test_an_explicit_context_of_a_dense_model_is_limited_once_it_is_measured(self):
        d, figures = self.dense_model, self.figures(context_bytes_per_token=20000.0)
        asked = self.row(None, d, max_context=self.CONTEXT)
        self.assertEqual((asked["config"]["max_context"], warning_codes(asked)), (self.CONTEXT, []))
        fits = ((self.CARD - 512 - 40 - 384) * self.MIB - self.on_card(d) - GIB) // 20000 // 1024 * 1024
        self.assertLess(fits, self.CONTEXT)
        for context, served, warned in ((self.CONTEXT, fits, ["context_limited"]), (fits + 1024, fits, ["context_limited"]), (fits, fits, []), (65536, 65536, [])):
            row = self.row(figures, d, max_context=context)
            self.assertEqual((row["config"]["max_context"], row["engine_vram"]["context"], row["config"]["gpu_layers"], warning_codes(row)), (served, served, None, warned), context)
        # the figures are of starts with every weight on the card: a model that leaves layers on the host keeps the formula
        row = self.row(figures, d, vram_mib=6144, max_context=65536)
        self.assertIsNotNone(row["config"]["gpu_layers"])
        self.assertEqual(row, self.row(None, d, vram_mib=6144, max_context=65536))

    def test_what_a_real_start_held_is_not_refused_while_the_card_has_it_free(self):
        d, held = self.dense_model, int(22.59 * GIB)  # 23,132.16 MiB: what the longest start of a real model held of this card, with 40 MiB held by others
        fixed = held - 8000 * self.CONTEXT
        figures = self.figures(beside_weights_bytes=fixed - self.on_card(d), holds={"context": self.CONTEXT, "vram_bytes": held})
        for others, served in ((40, True), (819, True), (1171, True), (1172, False), (1536, False)):  # 24,560 - 256 - 23,132.16 = 1,171.84 MiB
            row = self.row(figures, d, others=others, max_context=self.CONTEXT)
            self.assertEqual(warning_codes(row), [] if served else ["context_limited"], others)
            self.assertEqual(row["config"]["max_context"], self.CONTEXT if served else ((self.CARD - 256 - others) * self.MIB - fixed) // 8000 // 1024 * 1024, others)
        # the margins alone, the runtime's 512 MiB and the desktop's 384, would refuse it from 532 MiB on
        nobody = {**figures, "holds": {"context": self.CONTEXT, "vram_bytes": 0}}
        self.assertEqual([warning_codes(self.row(nobody, d, others=others, max_context=self.CONTEXT)) for others in (531, 532)], [[], ["context_limited"]])
        # they are all there is when the card's use is not read, and for a start that takes more than was ever held
        self.assertEqual([warning_codes(self.row(figures, d, others=others, vram_mib=23600, max_context=self.CONTEXT)) for others in (0, None)], [[], ["context_limited"]])
        more = {**figures, "beside_weights_bytes": figures["beside_weights_bytes"] + 1}
        self.assertEqual([warning_codes(self.row(more, d, others=others, max_context=self.CONTEXT)) for others in (531, 819)], [[], ["context_limited"]])

    def test_a_context_cut_for_what_other_programs_hold_of_the_card_says_who_they_are(self):
        """The desktop of the reference machine drew on this card from 2026-12-28 on, and a context that had fitted was refused with no word of it."""
        holders = [{"name": name, "vram_mib": mib} for name, mib in (("cosmic-comp", 900), ("code", 300), ("panel", 80), ("term", 9))]
        d, figures = self.dense_model, self.figures(context_bytes_per_token=20000.0)

        def limited(others, named=holders, asked=self.CONTEXT):
            hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=others)
            if named is not None:
                hardware["gpus"][0]["holders"] = named
            row = self.evaluate(d, hardware, {"llama-vulkan": True}, llama_kv_bytes={"llama-vulkan": self.Q4_0}, llama_measured={"llama-vulkan": figures}, max_context=asked)["engines"]["llama-vulkan"]
            return next(w for w in row["warnings"] if w["code"] == "context_limited")

        held = limited(1289)
        self.assertRegex(held["message"], r"tokens at most; other programs hold 1289 MiB of the card \(the most: cosmic-comp 900 MiB, code 300 MiB, panel 80 MiB\)$")
        self.assertEqual((held["params"]["held_mib"], held["params"]["holders"]), (1289, holders[:3]))
        self.assertRegex(limited(1289, None)["message"], r"; other programs hold 1289 MiB of the card$")  # nobody looked who
        self.assertRegex(limited(256)["message"], "; other programs hold 256 MiB")
        for others in (255, None):
            self.assertNotIn("other programs", limited(others)["message"])
            self.assertNotIn("held_mib", limited(others)["params"])

    def test_what_other_programs_do_not_use_is_moved_off_the_card_for_a_context_that_it_cuts(self):
        """The reference machine after a boot, 2026-12-29: the desktop held 1,058 MiB of the card, and a model that has the whole card for its context was refused at it."""
        holders = [{"name": "code", "vram_mib": 817}, {"name": "cosmic-comp", "vram_mib": 241}]
        d, figures = self.dense_model, self.figures()
        figures["context_bytes_per_token"] = float(((self.CARD - 512 - 384 - 300) * self.MIB - self.on_card(d) - GIB) // self.CONTEXT)  # all of the context with 300 MiB held by others, and no more

        def row(others, asked=self.CONTEXT, ram=None, **gpu):
            hardware = fixtures.fake_hardware(vram_mib=self.CARD, vram_used_mib=others)
            hardware["gpus"][0].update(holders=holders, **gpu)
            if ram:
                hardware["ram_available_mib"] = ram
            return self.evaluate(d, hardware, {"llama-vulkan": True}, llama_kv_bytes={"llama-vulkan": self.Q4_0}, llama_measured={"llama-vulkan": figures}, max_context=asked)["engines"]["llama-vulkan"]

        self.assertEqual(warning_codes(row(300, movable_mib=300)), [])  # it fits: nothing is moved for it
        cut = row(1058)
        self.assertEqual(warning_codes(cut), ["context_limited"])
        moved = row(1058, movable_mib=1058)
        self.assertEqual((moved["config"]["max_context"], warning_codes(moved), moved["runnable"]), (self.CONTEXT, ["makes_room"], True))
        said = moved["warnings"][0]
        self.assertIn("other programs hold 1058 MiB of the card (the most: code 817 MiB, cosmic-comp 241 MiB): the start first has what they do not use of it moved", said["message"])
        self.assertEqual(said["params"], {"held_mib": 1058, "holders": holders})
        self.assertEqual({**moved, "warnings": []}, row(0))  # the row of a card that is free
        # less of it may be moved: a longer context, and still not the whole. What cannot be moved is nobody's by name
        some = row(1058, movable_mib=400)
        self.assertEqual(warning_codes(some), ["context_limited", "makes_room"])
        self.assertTrue(cut["config"]["max_context"] < some["config"]["max_context"] < self.CONTEXT)
        self.assertNotIn("other programs", some["warnings"][0]["message"])
        # nothing may be moved, or it helps nobody: a model past its trained length
        self.assertEqual(row(1058, movable_mib=0), cut)
        self.assertEqual(warning_codes(row(300, asked=2 * d["params"]["max_position_embeddings"], movable_mib=300)), warning_codes(row(300, asked=2 * d["params"]["max_position_embeddings"])))
        # the second look of a start: what is left is in use, and the refusal says so
        for done, words in ((True, r"; other programs use 1058 MiB of the card \(the most: .*\), and what they did not use was moved to the PC's memory$"), (False, r"; other programs hold 1058 MiB of the card \(the most: [^)]*\)$")):
            again = row(1058, moved=done)
            self.assertEqual((warning_codes(again), again["config"]["max_context"]), (["context_limited"], cut["config"]["max_context"]))
            self.assertRegex(again["warnings"][0]["message"], words)

    def test_a_model_that_the_card_refuses_is_taken_once_there_is_room(self):
        """The memory that is moved goes to the RAM, and the RAM is judged without it."""
        d = classify.classify(fixtures.nemochonk_gguf(self.dir))

        def row(others, ram_mib=120 * 1024, movable=None):
            hardware = fixtures.fake_hardware(vram_mib=2560, vram_used_mib=others, ram_available_mib=ram_mib)
            hardware["gpus"][0].update(holders=[], movable_mib=movable)
            return self.evaluate(d, hardware, {"strata-nemochonk": True})["engines"]["strata-nemochonk"]
        self.assertTrue(row(0)["runnable"])
        self.assertFalse(row(1500)["runnable"])
        self.assertEqual((row(1500, movable=1500)["runnable"], warning_codes(row(1500, movable=1500))[-1]), (True, "makes_room"))
        least = next(ram for ram in range(1024, 120 * 1024, 256) if row(0, ram)["runnable"])
        self.assertFalse(row(1500, least, 1500)["runnable"])
        self.assertTrue(row(1500, least + 1500, 1500)["runnable"])

    def test_the_expert_cache_keeps_the_room_that_the_margins_leave(self):
        d, build = classify.classify(fixtures.hybrid_gguf(self.dir, name="large.gguf", experts="F16")), {"architectures": None, "patched": True, "defer_to": [], "moe_cache": True}
        # with 819 MiB held by others the margins leave 22,845 MiB of the card, and a start that held 23 GiB has all but the 256 beside it: 23,485
        rows = [self.row(self.figures(holds={"context": self.CONTEXT, "vram_bytes": held}), d, others=819, max_context=self.CONTEXT, llama_builds={"llama-vulkan": build}) for held in (0, 23 << 30)]
        self.assertGreater(rows[0]["config"]["moe_cache_mib"], 0)  # the cache takes what is left: it is not a context that would be refused
        self.assertEqual(rows[0], rows[1])


OLD_PAIR, NEXT_PAIR, WRITTEN_PAIR = fixtures.PINNED_LLAMA, fixtures.NEXT_LLAMA, fixtures.WRITTEN_LLAMA
BACKENDS = {"llama-vulkan": "vulkan", "llama-hip": "hip", "llama-next-vulkan": "vulkan", "llama-next-hip": "hip", "llama-fm-vulkan": "vulkan", "llama-fm-hip": "hip"}


class LlamaArchitectureGateTest(MatrixTest):
    """The architecture gate of the llama.cpp engines. Each build lists what it reads (`LlamaAdapter.architectures()`), and the launcher
    hands the matrix that list, whether the build carries firemine's patches and the engines it defers to (`llama_builds`): an engine
    refuses an architecture its list lacks, and one that defers refuses what an engine it defers to reads, so that the second llama.cpp
    runs only what the pinned one cannot. The third runs the architectures that overgear writes, whose names begin with `fm-`, and nothing
    else, and no other engine runs one of those."""

    PINNED = frozenset({"llama", "qwen35", "deepseek41"})
    NEXT = PINNED | {"nemochonk"}

    def model(self, arch):
        path = fixtures.write_gguf(os.path.join(self.dir, "%s.gguf" % arch),
                                   {"general.architecture": arch, "%s.block_count" % arch: 2}, [("token_embd.weight", (64, 1000), "Q8_0")])
        return classify.classify(path)

    def facts(self, pinned=PINNED, new=NEXT, **more):
        return fixtures.llama_builds(pinned, new, **more)

    def decide(self, arch, **facts):
        return self.evaluate(self.model(arch), builds=ALL_BUILT, llama_builds=self.facts(**facts))

    def test_a_model_both_builds_read_runs_on_the_pinned_pair_only(self):
        for arch in ("deepseek41", "qwen35"):
            decision = self.decide(arch)
            self.assertEqual((decision["choice"], decision["basis"]), ("llama-vulkan", "estimate"), arch)
            for name in OLD_PAIR:
                row = decision["engines"][name]
                self.assertTrue(row["runnable"], name)
                self.assertEqual([(g["code"], g["ok"]) for g in row["gates"]], [("architecture", True)], name)
            for name in NEXT_PAIR:
                row = decision["engines"][name]
                self.assertEqual((row["supported"], row["eligible"], row["runnable"]), (False, False, False), name)
                # its own code: the build does read the architecture, and the model goes to the pinned build for its patches (the page says so)
                self.assertEqual(gate_codes(row, ok=False), ["architecture_deferred"])
                gate = row["gates"][0]
                self.assertEqual(gate["message"], "%s runs on llama-vulkan and llama-hip, which this build defers to" % arch)
                self.assertEqual(gate["params"], {"arch": arch, "read_by": ["llama-vulkan", "llama-hip"]})
                self.assertEqual((row["config"], row["estimate"], row["warnings"]), ({}, None, []))  # nothing more is worked out for it
            # only what can be started is calibrated: the new pair is not started on a model the pinned pair runs
            self.assertEqual(decision["calibration"], {"needed": True, "pending": ["llama-vulkan", "llama-hip"]})

    def test_a_model_only_the_new_build_reads_runs_on_the_new_pair(self):
        decision = self.decide("nemochonk")
        self.assertEqual((decision["choice"], decision["basis"]), ("llama-next-vulkan", "estimate"))  # the first of a tie, until measured
        for name in OLD_PAIR:
            row = decision["engines"][name]
            self.assertEqual((row["supported"], row["eligible"], row["runnable"]), (False, False, False), name)
            self.assertEqual(gate_codes(row, ok=False), ["architecture"])
            gate = row["gates"][0]
            self.assertEqual(gate["message"], "GGUF architecture 'nemochonk' is not read by the llama.cpp build of %s (it lists 3 architectures): "
                                              "llama-next-vulkan and llama-next-hip read it" % name)
            self.assertEqual(gate["params"], {"arch": "nemochonk", "read_by": ["llama-next-vulkan", "llama-next-hip"]})
            self.assertEqual((row["config"], row["estimate"], row["warnings"]), ({}, None, []))
        for name in NEXT_PAIR:
            row = decision["engines"][name]
            self.assertTrue(row["runnable"], row)
            self.assertEqual([(g["code"], g["ok"]) for g in row["gates"]], [("architecture", True)])
            self.assertEqual(row["warnings"], [])
        self.assertEqual(decision["calibration"], {"needed": True, "pending": ["llama-next-vulkan", "llama-next-hip"]})
        # measured, the faster of the two wins as for any pair
        self.assertEqual(decision["reason"]["code"], "estimate_faster")

    def test_an_architecture_no_build_reads_has_no_engine(self):
        decision = self.decide("mystery")
        self.assertIsNone(decision["choice"])
        self.assertEqual(decision["reason"]["code"], "no_eligible_engine")
        for name in BACKENDS:
            gate = decision["engines"][name]["gates"][0]
            self.assertEqual((gate["code"], gate["ok"], gate["params"]), ("architecture", False, {"arch": "mystery", "read_by": []}), name)
            self.assertNotIn(" read it", gate["message"])
            self.assertIn("'mystery' is not read by the llama.cpp build of %s" % name, gate["message"])
        self.assertEqual({name: decision["reason"]["params"][name] for name in BACKENDS}, {name: "architecture" for name in BACKENDS})

    def test_a_written_model_is_offered_its_family_alone(self):
        decision = self.decide("fm-composed")
        self.assertEqual((decision["choice"], decision["calibration"]), ("llama-fm-vulkan", {"needed": True, "pending": list(WRITTEN_PAIR)}))
        self.assertEqual([name for name, row in decision["engines"].items() if row["supported"]], list(WRITTEN_PAIR))
        for name in WRITTEN_PAIR:
            self.assertEqual([(g["code"], g["ok"]) for g in decision["engines"][name]["gates"]], [("architecture", True)], name)
        for name, count in {**dict.fromkeys(OLD_PAIR, 3), **dict.fromkeys(NEXT_PAIR, 4)}.items():
            gate = decision["engines"][name]["gates"][0]
            self.assertEqual((gate["code"], gate["params"]), ("architecture", {"arch": "fm-composed", "read_by": list(WRITTEN_PAIR)}), name)
            self.assertEqual(gate["message"], "GGUF architecture 'fm-composed' is not read by the llama.cpp build of %s (it lists %d architectures): "
                                              "llama-fm-vulkan and llama-fm-hip read it" % (name, count))

    def test_a_build_with_no_list_is_not_taken_to_read_a_written_model(self):
        """A build made before the lists existed is assumed to read what it read, and that is no name that overgear gave."""
        for missing in ({"pinned": None}, {"new": None}, {"pinned": None, "new": None}):
            with self.subTest(missing=missing):
                decision = self.decide("fm-composed", **missing)
                self.assertEqual([name for name, row in decision["engines"].items() if row["supported"]], list(WRITTEN_PAIR))
                for name in (OLD_PAIR if "pinned" in missing else ()) + (NEXT_PAIR if "new" in missing else ()):
                    gate = decision["engines"][name]["gates"][0]
                    self.assertEqual((gate["code"], gate["params"]), ("architecture", {"arch": "fm-composed", "read_by": list(WRITTEN_PAIR)}), name)
                    self.assertEqual(gate["message"], "GGUF architecture 'fm-composed' is not read by the llama.cpp build of %s (overgear wrote it, and only its own build "
                                                      "reads what it writes): llama-fm-vulkan and llama-fm-hip read it" % name)

    def test_an_ordinary_model_is_never_offered_it(self):
        """Whether the build is there, is there with no list, or was never made: a model that no other engine reads has no engine, and waits for one."""
        readers = {"llama": OLD_PAIR + NEXT_PAIR, "nemochonk": NEXT_PAIR, "mystery": ()}
        for arch, read_by in readers.items():
            for written, why in ((frozenset({"fm-composed"}), "it lists 1 architecture"), (None, "it reads what overgear writes, fm-..., and nothing else")):
                for built in (True, False):
                    with self.subTest(arch=arch, written=written, built=built):
                        decision = self.evaluate(self.model(arch), builds={**ALL_BUILT, **dict.fromkeys(WRITTEN_PAIR, built)}, llama_builds=self.facts(written=written))
                        self.assertEqual(decision["choice"], read_by[0] if read_by else None)
                        for name in WRITTEN_PAIR:
                            row = decision["engines"][name]
                            self.assertEqual((row["supported"], row["eligible"], row["runnable"], row["config"], row["warnings"]), (False, False, False, {}, []), name)
                            self.assertEqual([(g["code"], g["ok"], g["params"]) for g in row["gates"]], [("architecture", False, {"arch": arch, "read_by": list(read_by)})], name)
                            self.assertIn("'%s' is not read by the llama.cpp build of %s (%s)" % (arch, name, why), row["gates"][0]["message"])

    def test_a_written_model_whose_family_is_not_built_is_told_which_script_builds_it(self):
        decision = self.evaluate(self.model("fm-composed"), builds={**ALL_BUILT, **dict.fromkeys(WRITTEN_PAIR, False)}, llama_builds=self.facts(written=None))
        self.assertEqual([name for name, row in decision["engines"].items() if row["supported"]], list(WRITTEN_PAIR))
        for name in WRITTEN_PAIR:
            row = decision["engines"][name]
            self.assertEqual((row["runnable"], row["gates"], warning_codes(row)), (False, [], ["engine_not_built", "architecture_unchecked"]), name)
            self.assertIn("scripts/build-llama-fm.sh", row["warnings"][0]["message"])

    def test_a_build_without_a_list_passes_with_a_warning_and_is_still_deferred_to(self):
        # the launcher's build before it was rebuilt: no architectures.txt beside it. Its engines run what they ran, the new pair defers
        # to them for everything, whatever they would say of it
        for arch in ("qwen35", "nemochonk"):
            decision = self.decide(arch, pinned=None)
            for name in OLD_PAIR:
                row = decision["engines"][name]
                self.assertTrue(row["runnable"], (arch, name))
                self.assertEqual(row["gates"], [], (arch, name))  # nothing was checked: no gate to show
                self.assertEqual(warning_codes(row), ["architecture_unchecked"])
                self.assertEqual(warning_params(row, "architecture_unchecked"), {"arch": arch})
                self.assertIn("lists no architectures", row["warnings"][0]["message"])
            for name in NEXT_PAIR:
                row = decision["engines"][name]
                self.assertFalse(row["eligible"], (arch, name))
                self.assertEqual(gate_codes(row), ["architecture_deferred"], (arch, name))
                self.assertEqual(row["gates"][0]["message"],
                                 "%s is assumed to run on llama-vulkan and llama-hip (their builds list no architectures), "
                                 "which this build defers to" % arch)
                self.assertEqual(row["gates"][0]["params"], {"arch": arch, "read_by": ["llama-vulkan", "llama-hip"]})
            self.assertEqual(decision["choice"], "llama-vulkan")
        # one of the two builds with a list, one without: the one without is assumed to read what it read
        facts = self.facts()
        facts["llama-hip"]["architectures"] = None
        decision = self.evaluate(self.model("nemochonk"), builds=ALL_BUILT, llama_builds=facts)
        self.assertEqual(decision["engines"]["llama-next-vulkan"]["gates"][0]["message"],
                         "nemochonk is assumed to run on llama-hip (its build lists no architectures), which this build defers to")
        self.assertEqual(decision["engines"]["llama-vulkan"]["gates"][0]["ok"], False)  # a known list that lacks it is a refusal
        # a new build with no list passes too, with the warning, once nothing it defers to reads the model
        decision = self.evaluate(self.model("nemochonk"), builds=ALL_BUILT, llama_builds=self.facts(pinned=self.PINNED, new=None))
        for name in NEXT_PAIR:
            row = decision["engines"][name]
            self.assertEqual((row["runnable"], row["gates"], warning_codes(row)), (True, [], ["architecture_unchecked"]), name)

    def test_an_engine_it_defers_to_that_does_not_exist_is_not_deferred_to(self):
        facts = {name: fact for name, fact in self.facts().items() if name in NEXT_PAIR}
        decision = self.evaluate(self.model("qwen35"), builds=ALL_BUILT, llama_builds=facts)
        for name in NEXT_PAIR:
            self.assertTrue(decision["engines"][name]["runnable"], name)

    def test_an_engine_it_defers_to_that_is_not_built_and_lists_nothing_is_said_not_to_be_built(self):
        # build-llama/ missing or failed: its engines are not runnable and have no list. The ruling stands (an unknown list counts as
        # reading), and the refusal says what is true of the engine: it is not built, and no list of it is missing
        built = {**ALL_BUILT, "llama-vulkan": False, "llama-hip": False}
        decision = self.evaluate(self.model("nemochonk"), builds=built, llama_builds=self.facts(pinned=None))
        for name in NEXT_PAIR:
            row = decision["engines"][name]
            self.assertEqual((row["eligible"], gate_codes(row)), (False, ["architecture_deferred"]), name)
            self.assertEqual(row["gates"][0]["message"],
                             "nemochonk is assumed to run on llama-vulkan and llama-hip (they are not built), which this build defers to")
            self.assertEqual(row["gates"][0]["params"], {"arch": "nemochonk", "read_by": ["llama-vulkan", "llama-hip"]})
            self.assertNotIn("lists no architectures", row["gates"][0]["message"])
        # one built with no list and one not built: each is named for what it is
        built = {**ALL_BUILT, "llama-vulkan": False}
        decision = self.evaluate(self.model("nemochonk"), builds=built, llama_builds=self.facts(pinned=None))
        self.assertEqual(decision["engines"]["llama-next-hip"]["gates"][0]["message"],
                         "nemochonk is assumed to run on llama-hip (its build lists no architectures) and llama-vulkan (it is not built), "
                         "which this build defers to")
        # a built engine with no list is the case of the ruling, and says its list is missing
        decision = self.evaluate(self.model("nemochonk"), builds=ALL_BUILT, llama_builds=self.facts(pinned=None))
        self.assertIn("(their builds list no architectures)", decision["engines"]["llama-next-hip"]["gates"][0]["message"])
        self.assertNotIn("not built", decision["engines"]["llama-next-hip"]["gates"][0]["message"])

    def test_without_the_facts_of_the_builds_nothing_is_checked(self):
        # a matrix made without adapters (the tests of the other engines, a script): no list, no deferral, every build as patched as ever
        decision = self.evaluate(self.model("llama"), builds=ALL_BUILT)
        for name in BACKENDS:
            row = decision["engines"][name]
            self.assertEqual((row["runnable"], row["gates"], row["warnings"]), (True, [], []), name)

    def test_a_missing_build_names_its_script(self):
        rows = self.evaluate(self.model("llama"), builds={})["engines"]
        for name in BACKENDS:
            warning = next(w for w in rows[name]["warnings"] if w["code"] == "engine_not_built")
            self.assertEqual(warning["params"], {"engine": name})
            script = "scripts/build-llama%s.sh" % ("-next" if name in NEXT_PAIR else "-fm" if name in WRITTEN_PAIR else "")
            self.assertEqual(warning["message"], "%s is not built: %s" % (name, script))
        self.assertFalse(any(rows[name]["runnable"] for name in BACKENDS))

    def test_a_media_model_is_refused_by_every_one_of_them_before_the_architecture(self):
        decision = self.evaluate(self.media_model(), builds=ALL_BUILT, llama_builds=self.facts())
        for name in BACKENDS:
            self.assertEqual(gate_codes(decision["engines"][name]), ["language_model"], name)

    def media_model(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "image.gguf"), {"general.architecture": "flux"}, [("token_embd.weight", (64, 1000), "Q8_0")])
        descriptor = classify.classify(path)
        return {**descriptor, "media": {"engine": "comfyui", "label": "an image model", "kind": "image", "family": "x", "files": {}, "problems": []}}

    def test_the_backend_of_the_engine_decides_the_hip_terms(self):
        costs = matrix.constants()
        hip = (costs["llama_hip_workspace_mib"] << 20, costs["llama_hip_compute_bytes_per_token"])
        for name, backend in BACKENDS.items():
            self.assertEqual(matrix._llama_backend_terms(name, costs), hip if backend == "hip" else (0, 0), name)
        # the fixed VRAM comes off the card for llama-next-hip as for llama-hip, and for no Vulkan build
        hardware = fixtures.fake_hardware(vram_mib=24560)
        usable = {name: matrix._llama_memory(self.model("llama"), matrix.Context(hardware, {}, costs), name)["usable"] for name in BACKENDS}
        self.assertEqual(usable["llama-next-vulkan"], usable["llama-vulkan"])
        self.assertEqual(usable["llama-next-hip"], usable["llama-hip"])
        self.assertEqual(usable["llama-next-vulkan"] - usable["llama-next-hip"], 965 << 20)
        # and each context token costs a HIP build more in the compute buffers of every context (a model with an indexer)
        qwen4 = classify.classify(fixtures.qwen4_gguf(self.dir))
        per = {name: matrix._llama_bytes_per_token(qwen4, costs, 18 / 32, name, 256) for name in BACKENDS}
        self.assertEqual((per["llama-next-vulkan"], per["llama-next-hip"]), (per["llama-vulkan"], per["llama-hip"]))
        self.assertEqual(per["llama-next-hip"] - per["llama-next-vulkan"], 2 * costs["llama_hip_compute_bytes_per_token"])
        # a row of the matrix: on a card of 5000 MiB the same model has less context on llama-next-hip than on llama-next-vulkan (57344
        # tokens and 65536, with the experts of 41 blocks in RAM and of 39), and each next engine has the config of its pinned counterpart
        decision = self.evaluate(qwen4, fixtures.fake_hardware(vram_mib=5000), builds=ALL_BUILT, llama_kv_bytes={name: 18 / 32 for name in BACKENDS})
        config = {name: decision["engines"][name]["config"] for name in BACKENDS}
        self.assertEqual(config["llama-next-vulkan"], config["llama-vulkan"])
        self.assertEqual(config["llama-next-hip"], config["llama-hip"])
        self.assertEqual((config["llama-next-hip"]["max_context"], config["llama-next-vulkan"]["max_context"]), (57344, 65536))
        self.assertGreater(config["llama-next-hip"]["cpu_moe_layers"], config["llama-next-vulkan"]["cpu_moe_layers"])

    def test_an_unpatched_build_gets_neither_the_draft_vocabulary_nor_the_expert_readahead(self):
        lists = os.path.join(self.dir, "mtp_vocab")
        os.makedirs(lists)
        with open(os.path.join(lists, "gpt2-qwen4-1000.txt"), "w") as stream:
            stream.write("\n".join(str(i) for i in range(700)) + "\n")
        qwen4 = classify.classify(fixtures.qwen4_gguf(self.dir))
        with mock.patch.object(matrix, "MTP_VOCAB_DIR", lists):
            for name in OLD_PAIR + NEXT_PAIR:
                for patched in (True, False):
                    facts = {name: {"architectures": None, "patched": patched, "defer_to": ()}}
                    context = matrix.Context(fixtures.fake_hardware(), ALL_BUILT, matrix.constants(), 0, {"llama_builds": facts})
                    memory = matrix._llama_memory(qwen4, context, name)
                    row = self.evaluate(qwen4, builds=ALL_BUILT, llama_builds=facts)["engines"][name]
                    # the list is the MTP head's draft vocabulary of a patch: with no patch there is no list, and no copy of the LM head's rows
                    self.assertEqual(row["config"]["draft_vocab"], os.path.join(lists, "gpt2-qwen4-1000.txt") if patched else None, (name, patched))
                    self.assertEqual(memory["weights"], qwen4["bytes"]["weights"] + (700 * 2176 if patched else 0), (name, patched))
                    self.assertEqual((row["config"]["drafter"], row["config"]["spec"]), ("mtp", 1))  # the drafts themselves stay
                # the patch loads the list for every model with a head, and only the graphs that were taught to draft among it: another architecture gets none
                for listed, reads in ((None, True), (frozenset({"qwen35", qwen4["arch"]}), True), (frozenset({"qwen35"}), False), (frozenset(), False)):
                    facts = {name: {"architectures": None, "patched": True, "draft_architectures": listed, "defer_to": ()}}
                    row = self.evaluate(qwen4, builds=ALL_BUILT, llama_builds=facts)["engines"][name]
                    self.assertEqual(row["config"]["draft_vocab"] is not None, reads, (name, listed))
                    self.assertEqual((row["config"]["drafter"], row["config"]["spec"]), ("mtp", 1))
        # a start with the experts mapped beyond the RAM asks the kernel to read them ahead, with the patch: without it the row asks for -nr only
        d = classify.classify(fixtures.deepseek41_gguf(self.dir))
        b = d["bytes"]
        dense, per_layer = b["weights"] - b["host_only"] - b["token_embd"] - b["experts"], b["experts"] // 40
        card = dense + 524288 * (900 + 5032) + 3 * per_layer + (4 << 20)
        hardware = fixtures.fake_hardware(vram_mib=512 + 2048 + -(-card // (1 << 20)), ram_available_mib=300)
        for patched in (True, False):
            facts = {"llama-vulkan": {"architectures": None, "patched": patched, "defer_to": ()}}
            row = self.evaluate(d, hardware, builds=ALL_BUILT, llama_builds=facts, llama_kv_bytes={"llama-vulkan": 18 / 32},
                                constants={"context_cap_tokens": 524288, "llama_ram_left_gib": 0})["engines"]["llama-vulkan"]
            self.assertIn("disk_backed", warning_codes(row), patched)
            self.assertIs(row["config"]["no_repack"], True)  # -nr is upstream's, whichever build it is
            self.assertEqual("expert_readahead" in row["config"], patched)


class LlamaNemochonkTest(MatrixTest):
    """Mistral 5 Nano (nemochonk) on llama.cpp's second build: its memory from the header. Only 8 of its 40 trunk blocks are attention
    layers (K/V and an indexer's key per token) and the MTP block is a ninth in a context of its own; the other 32 hold a recurrent state of
    a fixed size; the experts are on 28 trunk blocks and on the MTP block, counted by block index (`--n-cpu-moe N` is the first N blocks)."""

    MIB = 1 << 20
    F16, Q8_0, Q4_0 = 2.0, 34 / 32, 18 / 32
    STATE = 32 * (3 * (3072 + 3 * (3072 + 1536)) + 128 * 128 * 24) * 4  # bytes of the 32 layers' state: conv 50688 and state 393216 floats each
    NEW = "llama-next-vulkan"

    def setUp(self):
        super().setUp()
        self.d = classify.classify(fixtures.nemochonk_gguf(self.dir))
        self.size = 2 * fixtures.tensor_bytes((256, 128, 512), "MXFP4")  # the experts of one block: up and down

    def per(self, descriptor=None, kv_bytes=Q4_0, ubatch=None, flavour=NEW, drafter="mtp", **constants):
        return matrix._llama_bytes_per_token(descriptor or self.d, matrix.constants(constants), kv_bytes, flavour, ubatch, drafter)

    def memory(self, descriptor=None, flavour=NEW, vram_mib=24560, constants=None, **options):
        context = matrix.Context(fixtures.fake_hardware(vram_mib=vram_mib), {}, matrix.constants(constants), 0, options)
        return matrix._llama_memory(descriptor or self.d, context, flavour)

    def card(self, usable):
        """The hardware whose usable VRAM is `usable` bytes on llama-next-vulkan, the fixed reserves and the recurrent state added (the compute buffers'
        fixed part of this model is `llama_nemochonk_workspace_mib`, in place of the assumed `llama_workspace_mib`)."""
        reserve = (matrix.constants()["vram_runtime_reserve_mib"] + matrix.constants()["llama_nemochonk_workspace_mib"]) * self.MIB + self.STATE
        return fixtures.fake_hardware(vram_mib=-(-(int(usable) + reserve) // self.MIB))

    def row(self, hardware=None, descriptor=None, **options):
        options = {"llama_builds": fixtures.llama_builds(), "llama_kv_bytes": {self.NEW: self.Q4_0}, **options}
        # this class is about llama.cpp's rows: strata-nemochonk, which wins the decision by its estimate once it is built, is not built here
        return self.evaluate(descriptor or self.d, hardware or fixtures.fake_hardware(vram_mib=24560), builds={**ALL_BUILT, "strata-nemochonk": False}, **options)

    def test_the_kv_of_a_token_is_the_attention_layers_only(self):
        # per attention layer and token: K 256 values, V 256 and the indexer's key 128 (one head each): 640 values of the K/V type
        kv = matrix._llama_hybrid_kv_bytes
        for kv_bytes, trunk, with_mtp in ((self.F16, 11520 - 1280, 11520), (self.Q8_0, 6120 - 680, 6120), (self.Q4_0, 3240 - 360, 3240)):
            self.assertEqual((kv(self.d, kv_bytes, mtp=False), kv(self.d, kv_bytes, mtp=True)), (trunk, with_mtp), kv_bytes)
        self.assertEqual((kv(self.d, self.F16, mtp=False), kv(self.d, self.F16, mtp=True)), (8 * 1280, 9 * 1280))
        # at 1048576 tokens of q4_0: 3.16 GiB with the MTP block's cache, 2.81 without. Every one of the 41 blocks would cost 14.4 GiB
        self.assertAlmostEqual(kv(self.d, self.Q4_0, mtp=True) * 1048576 / GIB, 3.164, places=3)
        self.assertAlmostEqual(kv(self.d, self.Q4_0, mtp=False) * 1048576 / GIB, 2.8125, places=3)
        self.assertAlmostEqual(41 * 640 * self.Q4_0 * 1048576 / GIB, 14.4, places=1)
        # the trunk alone has no MTP block: nothing more to cache with `mtp`
        trunk = classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))
        self.assertEqual((kv(trunk, self.Q4_0, mtp=False), kv(trunk, self.Q4_0, mtp=True)), (2880, 2880))
        # a header that does not give what the sum needs sizes nothing
        for key in ("nemochonk.attention.key_length", "nemochonk.attention.value_length"):
            bare = classify.classify(fixtures.nemochonk_gguf(self.dir, name="bare.gguf", **{key: None}))
            self.assertEqual(kv(bare, self.Q4_0, mtp=True), 0, key)
            self.assertEqual(self.per(bare), 0, key)
        short = classify.classify(fixtures.nemochonk_gguf(self.dir, name="short.gguf", **{"nemochonk.attention.head_count_kv": [0, 1]}))
        self.assertEqual(kv(short, self.Q4_0, mtp=True), 0)  # two entries for 41 blocks
        # a K/V cache of several heads costs what they hold: K and V of each, the indexer's key once
        wide = classify.classify(fixtures.nemochonk_gguf(self.dir, name="wide.gguf", **{
            "nemochonk.attention.head_count_kv": [2 if block in fixtures.NEMOCHONK_ATTENTION else 0 for block in range(41)]}))
        self.assertEqual(kv(wide, self.F16, mtp=True), 9 * (2 * 512 + 128) * 2)

    def test_the_compute_buffers_follow_the_starts_that_were_measured_on_each_backend(self):
        # llama-next-hip (2026-12-18, 1048576 tokens, MTP 1): the target's context takes 6 bytes a micro-batch row and cached token (the indexer's F32
        # scores and the F16 mask of the top-k), the draft's 4, and each context 300 more (`llama_compute_bytes_per_token`, which `-ub 512` with the
        # draft's 512 and 32 and `-ub 1024` with 32 match to 87 MiB). The draft's micro-batch is 32 unless a request says (`llama_draft_ubatch`)
        c = matrix.constants()
        self.assertEqual((c["llama_nemochonk_hip_target_row_bytes"], c["llama_nemochonk_hip_draft_row_bytes"], c["llama_draft_ubatch"]), (6, 4, 32))
        hip = lambda ubatch=None, draft=None, **constants: self.per(flavour="llama-next-hip", ubatch=ubatch, **constants) if draft is None else \
            matrix._llama_bytes_per_token(self.d, matrix.constants(constants), self.Q4_0, "llama-next-hip", ubatch, "mtp", draft)
        self.assertEqual(hip(), 3240 + (512 * 6 + 300) + (32 * 4 + 300))
        self.assertEqual(hip(), 3240 + 3372 + 428)
        self.assertEqual(hip(draft=512), 3240 + (512 * 6 + 300) + (512 * 4 + 300))  # the draft's 512 of the starts before the flag
        self.assertEqual(hip(ubatch=1024), 3240 + (1024 * 6 + 300) + 428)  # -ub 1024: 3072 bytes a token, 3 GiB at 1048576 tokens, more
        # the measured VRAM: a start at -ub 512 and the draft's 512 took 1962 MiB more than the same with 32 (the cache 1200 MiB larger, 23718 and 24480)
        self.assertEqual((hip(draft=512) - hip()) * 1048576 / self.MIB, 480 * 4)
        self.assertEqual((hip(ubatch=1024) - hip()) * 1048576 / self.MIB, 512 * 6)  # and -ub 1024 3191 MiB (6.2 bytes): 3072 here, under the plan's margin
        # -ub 2048 is one buffer of 12 GiB at that context, which the card does not hold: the plan's whole context is over it
        self.assertGreater(2048 * 6 * 1048576 / GIB, 11.9)
        # llama-next-vulkan: the two starts that were measured did not grow with either micro-batch (3363 and 3300 MiB at 1048576 tokens), so the growth
        # is 1382 bytes in each context whatever -ub and the draft's micro-batch
        vulkan = lambda **kwargs: self.per(flavour=self.NEW, **kwargs)
        self.assertEqual(vulkan(), 3240 + 2 * 1382)
        self.assertEqual((vulkan(ubatch=128), vulkan(ubatch=1024)), (vulkan(), vulkan()))
        self.assertEqual(matrix._llama_bytes_per_token(self.d, c, self.Q4_0, self.NEW, None, "mtp", 512), vulkan())
        # no MTP drafts: one context, and the MTP block's cache is not allocated; a trunk-only file is the same model
        self.assertEqual((self.per(drafter="dflash2"), self.per(llama_mtp_draft_tokens=0)), (2880 + 1382, 2880 + 1382))
        self.assertEqual(self.per(classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))), 2880 + 1382)
        self.assertEqual(hip(llama_mtp_draft_tokens=0), 2880 + (512 * 6 + 300))
        # without an indexer there are no scores and no compute term of this kind: the K/V rows alone, 9 layers x 512 values
        plain = classify.classify(fixtures.nemochonk_gguf(self.dir, name="plain.gguf", **{
            "nemochonk.attention.indexer.head_count": None, "nemochonk.attention.indexer.key_length": None}))
        self.assertEqual(self.per(plain), 9 * 512 * self.Q4_0)
        # the other architectures keep their formulas: no per-layer array, so no hybrid branch (LlamaContextTest has their numbers)
        self.assertEqual(self.per(classify.classify(fixtures.dense_gguf(self.dir)), kv_bytes=self.F16), 64 * 2 * 4 * 256 * 2 + 1024)
        self.assertGreater(self.per(), 0)  # the model is not unsized any more: it had 0 a token and the plan the base context of 32768

    def test_the_plan_for_nano_leaves_every_measured_start_inside_the_card(self):
        # the VRAM the card showed after the prompts of the starts of 2026-12-18 (their own 27 MiB taken off) against what the matrix's terms add up to
        # (the weights on the card, the K/V and compute buffers of 1048576 tokens, the reserves of the row, the cache and its state): every start is
        # at or under the plan, by 63 to 185 MiB (0.3 to 0.8 %), where the plan had been 2.7 GiB over on Vulkan and 1.4 GiB over on HIP
        real = classify.classify(fixtures.nemochonk_gguf(self.dir, name="real.gguf"))  # only its arithmetic is used: the sizes below are the real file's
        costs = matrix.constants()
        recurrent = self.STATE
        on_card = {38: 6096 * self.MIB, 31: 14256 * self.MIB}  # the matrix's weights on the card with --n-cpu-moe 38 and 31 on the real file, MiB
        starts = [("llama-next-hip", 38, 8000, None, 512, 24480), ("llama-next-hip", 38, 9200, None, 32, 23718), ("llama-next-hip", 38, 6200, 1024, 32, 23909),
                  ("llama-next-vulkan", 31, 0, None, 512, 20763), ("llama-next-vulkan", 38, 7000, 1024, 32, 19523)]
        for flavour, cpu_moe, cache, ubatch, draft, measured in starts:
            per = matrix._llama_bytes_per_token(real, costs, self.Q4_0, flavour, ubatch, "mtp", draft)
            reserve = (costs["vram_runtime_reserve_mib"] + costs["llama_nemochonk_workspace_mib"]) * self.MIB + matrix._llama_backend_terms(flavour, costs)[0] + recurrent
            plan = (on_card[cpu_moe] + 1048576 * per + reserve) / self.MIB + cache + (36 if cache else 0)
            self.assertGreaterEqual(plan, measured, (flavour, cpu_moe, cache, ubatch, draft))
            self.assertLess(plan - measured, 190, (flavour, cpu_moe, cache, ubatch, draft))

    def test_only_the_named_architecture_is_sized_from_the_k_v_heads_of_each_block(self):
        # nemotron_h, granitehybrid and lfm2 write the same array, and keep what they cached before the array was read: nothing sized, so the
        # plan's base context and no recurrent state, whatever else of the header looks like nemochonk's
        self.assertEqual(sorted(matrix.LLAMA_HYBRID_KV_ARCHES), ["nemochonk"])
        for arch in ("nemotron_h", "granitehybrid", "lfm2"):
            like = {**self.d, "arch": arch}
            self.assertEqual(self.per(like), 0, arch)
            self.assertEqual(matrix._llama_recurrent_bytes(like), 0, arch)
            facts = fixtures.llama_builds(new=frozenset({arch}))
            row = self.row(descriptor=like, llama_builds=facts)["engines"][self.NEW]
            self.assertTrue(row["runnable"], arch)
            self.assertEqual(row["config"]["max_context"], matrix.constants()["llama_context_tokens"], arch)
        self.assertGreater(self.per(), 0)  # and nemochonk is

    def test_the_recurrent_state_is_a_fixed_reserve(self):
        # per recurrent layer, F32 whatever -ctk and -ctv: the conv state (4 - 1) x (3072 + 3 x (3072 + 1536)) = 50688 floats and the state
        # 128 x 128 x 24 = 393216: 1,775,616 bytes, and 32 layers, 54.19 MiB
        self.assertEqual(self.STATE, 56819712)
        self.assertEqual(matrix._llama_recurrent_bytes(self.d), self.STATE)
        # it belongs to the target's context: the trunk alone has the same 32 layers, and a context does not make it grow
        trunk = classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))
        self.assertEqual(matrix._llama_recurrent_bytes(trunk), self.STATE)
        stateless = classify.classify(fixtures.nemochonk_gguf(self.dir, name="stateless.gguf", **{"nemochonk.ssm.state_size": None}))
        self.assertEqual((matrix._llama_recurrent_bytes(stateless), self.per(stateless)), (0, self.per()))  # no term of it in a token's cost
        # it comes off the card beside the runtime's reserve (and llama-next-hip's 965 MiB), before any weight is placed
        for flavour, extra in ((self.NEW, 0), ("llama-next-hip", 965 * self.MIB)):
            memory = self.memory(flavour=flavour)
            self.assertEqual(memory["recurrent"], self.STATE)
            self.assertEqual(memory["usable"], (24560 - 512 - 0) * self.MIB - self.STATE - extra, flavour)  # no assumed 2048: the compute buffers are measured whole
        # a header that gives no state sizes none, and so do the architectures whose layers hold another kind of state
        for key in ("conv_kernel", "group_count", "state_size", "inner_size"):
            bare = classify.classify(fixtures.nemochonk_gguf(self.dir, name="bare.gguf", **{"nemochonk.ssm." + key: None}))
            self.assertEqual(matrix._llama_recurrent_bytes(bare), 0, key)
        self.assertEqual(matrix._llama_recurrent_bytes({**self.d, "arch": "qwen35"}), 0)
        self.assertEqual(matrix._llama_recurrent_bytes(classify.classify(fixtures.qwen4_gguf(self.dir))), 0)
        self.assertEqual(self.memory(classify.classify(fixtures.dense_gguf(self.dir)))["recurrent"], 0)

    def test_the_context_checkpoints_are_host_ram_that_the_weights_do_not_get(self):
        # llama-server (b13448, one slot, -ctxcp 32 by default) copies the slot's recurrent state into host memory for each context checkpoint, and
        # once more for the speculative step of a model that drafts: 33 copies of 54.19 MiB, 1.75 GiB. Nothing of K/V: the partial state of a
        # full-attention cache is empty (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
        self.assertEqual(matrix.constants()["llama_ctx_checkpoints"], 32)
        self.assertEqual(self.memory()["checkpoints"], 33 * self.STATE)
        self.assertAlmostEqual(33 * self.STATE / GIB, 1.746, places=3)
        self.assertEqual(self.memory(constants={"llama_mtp_draft_tokens": 0})["checkpoints"], 32 * self.STATE)  # no drafts, no speculative copy
        trunk = classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))
        self.assertEqual(self.memory(trunk)["checkpoints"], 32 * self.STATE)
        self.assertEqual(self.memory(constants={"llama_ctx_checkpoints": 0})["checkpoints"], self.STATE)
        # none for a model whose recurrent state the matrix does not size
        self.assertEqual(self.memory({**self.d, "arch": "qwen35"})["checkpoints"], 0)
        self.assertEqual(self.memory(classify.classify(fixtures.qwen4_gguf(self.dir)))["checkpoints"], 0)
        # the row: they come off the RAM that host weights are counted against, and the gate says so
        memory, context = self.memory(llama_builds=fixtures.llama_builds()), 262144
        hardware = self.card(memory["gpu_weights"] - 28 * self.size + context * self.per())  # the experts of 38 blocks in RAM, as above
        hardware["ram_available_mib"] = 64 * 1024
        gates = {}
        for count in (32, 0):
            row = self.row(hardware, max_context=context, constants={"llama_ctx_checkpoints": count})["engines"][self.NEW]
            self.assertEqual(row["config"]["cpu_moe_layers"], 38, count)
            gates[count] = next(g for g in row["gates"] if g["code"] == "memory")
        full, one = gates[32]["params"], gates[0]["params"]
        self.assertEqual((full["checkpoints_gib"], one["checkpoints_gib"]), (1.75, 0.05))  # 33 copies, and the speculative one alone
        self.assertAlmostEqual(one["ram_gib"] - full["ram_gib"], 32 * self.STATE / GIB, delta=0.011)
        # llama-server's prompt cache (8192 MiB of host RAM unless -cram says less) is counted out of the same RAM, beside the checkpoints
        self.assertEqual(full["ram_gib"], round((64 * 1024 * self.MIB - 8 * GIB - 33 * self.STATE - 8192 * self.MIB) / GIB, 2))
        self.assertEqual(full["prompt_cache_mib"], 8192)
        self.assertIn("llama-server's context checkpoints, 1.75 GiB of host RAM, are counted out of that RAM", gates[32]["message"])
        self.assertIn("so is its prompt cache, up to 8192 MiB: -cram", gates[32]["message"])
        # a model with no such state has neither the term nor the sentence
        plain = self.evaluate(classify.classify(fixtures.qwen4_gguf(self.dir)), fixtures.fake_hardware(vram_mib=5000), builds=ALL_BUILT,
                              llama_builds=fixtures.llama_builds(frozenset({"qwen4exp"}), frozenset({"qwen4exp"})),
                              llama_kv_bytes={"llama-vulkan": self.Q4_0})["engines"]["llama-vulkan"]
        memory_gate = next(g for g in plain["gates"] if g["code"] == "memory")
        self.assertNotIn("checkpoints_gib", memory_gate["params"])
        self.assertNotIn("checkpoints", memory_gate["message"])

    def test_the_mtp_block_is_loaded_and_cached_with_mtp_drafts_only(self):
        d = self.d
        self.assertGreater(d["bytes"]["mtp"], 0)
        facts = {"llama_builds": fixtures.llama_builds()}
        # with the head's drafts (the default): the whole file, blk.40 in it, and no draft vocabulary on a build without patches
        mtp = self.memory(**facts)
        self.assertEqual((mtp["weights"], mtp["drafting"]["drafter"], mtp["draft_vocab"]), (d["bytes"]["weights"], "mtp", None))
        # with another drafter llama.cpp does not load blk.40, and the drafter's tensors and its own context are in VRAM instead
        drafter = {"kind": "dflash2", "bytes": 123456789, "experts": 0, "most_drafts": 7}
        other = self.memory(**facts, llama_drafter="dflash2", llama_draft_model=drafter)
        self.assertEqual(other["drafting"]["drafter"], "dflash2")
        self.assertEqual(other["weights"], d["bytes"]["weights"] - d["bytes"]["mtp"] + 123456789 + 353 * self.MIB)
        # and its K/V and its second context are not there (test_the_compute_buffers...: 2880 + 1382)
        self.assertEqual(self.per(drafter="dflash2"), 4262)
        # a draft length of 0 (the constant `llama_mtp_draft_tokens`) asks for no drafts at all: llama.cpp loads no MTP block then, as it does
        # not for a drafter, and the context of the head is not made. The head is in the file and the drafter stays the default
        none = self.memory(constants={"llama_mtp_draft_tokens": 0}, **facts)
        self.assertEqual((none["drafting"]["drafter"], none["drafting"]["spec"]), ("mtp", 0))
        self.assertEqual(none["weights"], d["bytes"]["weights"] - d["bytes"]["mtp"])
        self.assertEqual(mtp["weights"] - none["weights"], d["bytes"]["mtp"])
        self.assertEqual(self.per(llama_mtp_draft_tokens=0), 4262)
        # a file with no head at all has nothing to leave out
        trunk = classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))
        self.assertEqual(trunk["bytes"]["mtp"], 0)
        self.assertEqual(self.memory(trunk, constants={"llama_mtp_draft_tokens": 0}, **facts)["weights"], trunk["bytes"]["weights"])

    def test_the_experts_leave_the_card_by_block_index(self):
        d, size = self.d, self.size
        prefix = self.memory(llama_builds=fixtures.llama_builds())["experts_prefix"]
        self.assertEqual(len(prefix), 42)  # block_count 41 blocks, the MTP block's the last
        # blocks 0 to 36 hold 27 of the 28 trunk blocks' experts, block 37 the last of them, the MTP block (40) one more
        self.assertEqual((prefix[4], prefix[6], prefix[37], prefix[38], prefix[40], prefix[41]), (size, 3 * size, 27 * size, 28 * size, 28 * size, 29 * size))
        leave = matrix._layers_that_must_leave
        self.assertEqual((leave(prefix, size), leave(prefix, 3 * size)), (4, 6))  # blocks 0 to 3 hold the first, 0 to 5 the third
        self.assertEqual((leave(prefix, 27 * size), leave(prefix, 27 * size + 1), leave(prefix, 28 * size)), (37, 38, 38))
        self.assertEqual((leave(prefix, 28 * size + 1), leave(prefix, 29 * size), leave(prefix, 29 * size + 1)), (41, 41, None))
        # a card with room for the dense part, the MTP block's experts and the context but for no trunk expert: --n-cpu-moe 38 (the
        # number of blocks with experts, 28, would leave blocks 28 to 37 on the card)
        memory, context = self.memory(llama_builds=fixtures.llama_builds()), 262144
        per, trunk = self.per(), 28 * size
        row = self.row(self.card(memory["gpu_weights"] - trunk + context * per), max_context=context)["engines"][self.NEW]
        self.assertEqual((row["config"]["cpu_moe_layers"], row["config"]["max_context"], row["config"]["ubatch"]), (38, context, None))
        self.assertEqual(gate_codes(row, ok=False), [])
        self.assertIn("host_weights", warning_codes(row))
        self.assertEqual(warning_params(row, "host_weights")["host_gib"], round((memory["ram_tables"] + prefix[38]) / GIB, 2))
        # with room for blk.37's experts too, one block fewer
        row = self.row(self.card(memory["gpu_weights"] - trunk + size + context * per), max_context=context)["engines"][self.NEW]
        self.assertEqual(row["config"]["cpu_moe_layers"], 37)
        # a card that holds the dense part and the context of 100000 tokens, for the file's own 1048576: every expert goes to RAM, the MTP
        # block's too (41), and the context is what is left
        dense = memory["gpu_weights"] - d["bytes"]["experts"]
        row = self.row(self.card(dense + 100000 * per), constants={"context_cap_tokens": 1 << 20})["engines"][self.NEW]
        self.assertEqual((row["config"]["cpu_moe_layers"], row["config"]["max_context"]), (41, 99328))  # 100000 tokens and a little, 97 x 1024
        self.assertIn("context_limited", warning_codes(row))
        # with no MTP drafts the MTP block is not loaded: its experts are no bytes that leaving the card would free. Every expert of the trunk
        # goes to RAM (40 blocks) and the context is what the same room holds, not the MTP block's experts more
        off = {"llama_mtp_draft_tokens": 0}
        memory, per = self.memory(constants=off, llama_builds=fixtures.llama_builds()), self.per(llama_mtp_draft_tokens=0)
        self.assertEqual((len(memory["experts_prefix"]), memory["experts_prefix"][-1]), (41, 28 * size))
        row = self.row(self.card(memory["gpu_weights"] - 28 * size + 100000 * per), constants={"context_cap_tokens": 1 << 20, **off})["engines"][self.NEW]
        self.assertEqual((row["config"]["cpu_moe_layers"], row["config"]["max_context"]), (40, 99328))

    def test_the_context_is_sized_by_the_model_s_own_header(self):
        decision = self.row()
        row = decision["engines"][self.NEW]
        # the new pair is the only one that reads nemochonk, and with the default cap the card holds the whole of it
        self.assertEqual((decision["choice"], decision["basis"]), (self.NEW, "estimate"))
        for old in fixtures.PINNED_LLAMA:
            self.assertEqual(gate_codes(decision["engines"][old], ok=False), ["architecture"], old)
        self.assertEqual((row["config"]["max_context"], row["config"]["ubatch"], row["config"]["cpu_moe_layers"]), (65536, None, None))
        self.assertEqual((row["config"]["drafter"], row["config"]["spec"], row["config"]["draft_vocab"]), ("mtp", 1, None))
        self.assertNotIn("expert_readahead", row["config"])
        # the user's cap of 524288 and the file's own 1048576: the K/V of 1048576 tokens is 3.16 GiB, and the compute buffers that Vulkan
        # measured (2 x 1382 bytes a token) 2.64 GiB more, 5.86 GiB in all (6004 bytes a token)
        for cap in (524288, 1 << 20):
            row = self.row(constants={"context_cap_tokens": cap})["engines"][self.NEW]
            self.assertEqual(row["config"]["max_context"], cap)
        # llama-next-hip on a card that holds the whole model and 262144 tokens on Vulkan with 1100 MiB to spare: its fixed 965 MiB and the 1036
        # bytes more a token that its compute buffers take beside Vulkan's (7040 against 6004: 6 bytes for each of -ub 512's rows of the target's
        # scores and mask, 4 for each of the draft's 32, and 300 in each context, where Vulkan's grow 1382 in each), 259 MiB at 262144 tokens, leave
        # it 124 MiB short, which the experts of the first blocks that make it up leave the card for (17 MiB each)
        hardware = self.card(self.memory()["gpu_weights"] + 262144 * self.per() + 1100 * self.MIB)
        vulkan = self.row(hardware, max_context=262144)["engines"][self.NEW]
        hip = self.row(hardware, max_context=262144, llama_kv_bytes={"llama-next-hip": self.Q4_0})["engines"]["llama-next-hip"]
        self.assertEqual((vulkan["config"]["cpu_moe_layers"], vulkan["config"]["max_context"]), (None, 262144))
        short = 262144 * (self.per(flavour="llama-next-hip") - self.per()) + 965 * self.MIB - 1100 * self.MIB
        self.assertEqual((self.per(flavour="llama-next-hip") - self.per(), round(short / self.MIB)), (1036, 124))
        prefix = self.memory(flavour="llama-next-hip", llama_builds=fixtures.llama_builds())["experts_prefix"]
        self.assertEqual((hip["config"]["cpu_moe_layers"], hip["config"]["max_context"]), (matrix._layers_that_must_leave(prefix, short), 262144))
        self.assertGreater(hip["config"]["cpu_moe_layers"], 0)

    # ------------------------------------------------------------ the expert cache (docs/multi-engine.md, "The expert cache")

    HIP = "llama-next-hip"
    CACHE = fixtures.llama_builds(cache=True)
    CONTEXT = 262144
    # The synthetic file's 28 blocks of trunk experts are 474 MiB, where the real file's are 44.6 GiB: with the default margin of 1024 MiB they
    # would fit the card beside it and no cache would be planned. The rows here use a margin of 64 MiB, and a card with less than 410 MiB of room.
    MARGIN = 64

    def constants_of(self, constants=None):
        return {"llama_cache_margin_mib": self.MARGIN, **(constants or {})}

    def cache_card(self, free_mib, flavour=NEW, context=CONTEXT, ram_available_mib=None, constants=None):
        """The hardware on which the plan for `flavour` at `context` tokens has `free_mib` MiB for the cache, from the terms of the plan counted one
        by one: the weights that stay on the card (every expert of the trunk in RAM), the context, the margin, the cache's state and its extra slots."""
        hip, constants = flavour == self.HIP, self.constants_of(constants)
        memory = self.memory(flavour=flavour, llama_builds=self.CACHE, constants=constants)
        n_zero = 10 if hip else 0  # the CPU share's zero slots (min(n_expert_used, 64)), planned with it on HIP only
        state = (2 if hip else 1) * 16 * 512 * 41
        extra = int((n_zero + 1) * self.size / 512)
        usable = ((memory["gpu_weights"] - 28 * self.size) + context * self.per(flavour=flavour, **constants)
                  + constants["llama_cache_margin_mib"] * self.MIB + state + extra + free_mib * self.MIB)
        reserve = (512 + 0) * self.MIB + self.STATE + (965 * self.MIB if hip else 0)  # the runtime's 512, the compute buffers' fixed part of this model (0), HIP's 965
        hardware = fixtures.fake_hardware(vram_mib=-(-(usable + reserve) // self.MIB))
        if ram_available_mib is not None:
            hardware["ram_available_mib"] = ram_available_mib
        return hardware

    def cache_row(self, free_mib, flavour=NEW, context=CONTEXT, ram_available_mib=None, constants=None, **options):
        hardware = self.cache_card(free_mib, flavour, context, ram_available_mib, constants)
        options = {"llama_builds": self.CACHE, "llama_kv_bytes": {self.NEW: self.Q4_0, self.HIP: self.Q4_0}, "max_context": context,
                   "constants": self.constants_of(constants), **options}
        return self.evaluate(self.d, hardware, builds=ALL_BUILT, **options)["engines"][flavour]

    def pinned_ram(self, left_gib_over_floor_mib):
        """MemAvailable (MiB) that leaves the pinned load mode's floor of 5 GiB and `left_gib_over_floor_mib` MiB more (negative: less)."""
        memory = self.memory(llama_builds=self.CACHE)
        held = 28 * self.size + memory["embd_on_host"] + memory["ram_tables"] + memory["checkpoints"] + int(1.1 * GIB)
        return -(-(held + 5 * GIB) // self.MIB) + left_gib_over_floor_mib

    def test_the_cache_takes_the_vram_that_is_left_and_every_trunk_expert_stays_in_ram(self):
        # the dense weights, the MTP block's experts (the draft context has no cache) and the context stay on the card, the 28 trunk blocks'
        # experts are in RAM (--n-cpu-moe 38: blocks 0 to 37) and the VRAM beside the margin, the cache's state and its extra slots is the
        # cache, rounded down to 64 MiB. 300 MiB of room is 4.7 steps: the cache is 256 MiB
        row = self.cache_row(300)
        self.assertEqual((row["eligible"], gate_codes(row, ok=False)), (True, []))
        config = row["config"]
        self.assertEqual((config["cpu_moe_layers"], config["moe_cache_mib"], config["load_mode"], config["max_context"]), (38, 256, "none", self.CONTEXT))
        self.assertNotIn("moe_cache_cpu_share", config)  # Vulkan has no lookup within the graph: nothing was measured with a share there
        self.assertNotIn("threads", config)
        self.assertIsNone(config["ubatch"])
        self.assertEqual(row["warnings"][0]["code"], "expert_cache")
        terms = warning_params(row, "expert_cache")
        self.assertEqual((terms["cache_mib"], terms["free_mib"], terms["cpu_moe_layers"], terms["load_mode"]), (256, 300, 38, "none"))
        self.assertEqual(terms["slots"], int(256 * self.MIB // (self.size / 512)))
        self.assertEqual(terms["margin_gib"], round(self.MARGIN / 1024, 2))
        self.assertEqual(terms["state_mib"], round(16 * 512 * 41 / self.MIB, 2))  # n_expert x n_layer x (4 + 4 + 8) bytes of one group (:2053-2056)
        # steps of 64 MiB, rounded down; the room that is exactly a step is one
        for free, mib in ((64, 64), (127, 64), (128, 128), (300, 256)):
            self.assertEqual(self.cache_row(free)["config"]["moe_cache_mib"], mib, free)
        # a card that holds the trunk experts beside everything else needs no cache: the model is whole on the card, and no --n-cpu-moe
        whole = self.cache_row(1000)
        self.assertEqual((whole["config"]["cpu_moe_layers"], "moe_cache_mib" in whole["config"]), (None, False))
        # the plan is for the context asked for: a card that is exact for 262144 tokens has less for twice that
        hardware = self.cache_card(300)
        twice = self.evaluate(self.d, hardware, builds=ALL_BUILT, llama_builds=self.CACHE, llama_kv_bytes={self.NEW: self.Q4_0},
                              max_context=2 * self.CONTEXT, constants=self.constants_of())["engines"][self.NEW]
        self.assertNotIn("moe_cache_mib", twice["config"])  # the dense part and the context leave nothing for a cache: the whole layers plan

    def test_llama_next_hip_plans_the_cpu_share_and_its_own_reserves(self):
        # the exploration that was measured: HIP, the experts pinned, 0.9 of the misses on the CPU, 14 threads. The cache's banks hold 11 more
        # slots (n_zero 10 and the one past the last expert), and a second group's state, the one that borrows the compute buffer
        row = self.cache_row(300, flavour=self.HIP)
        config = row["config"]
        self.assertEqual((config["cpu_moe_layers"], config["moe_cache_mib"], config["load_mode"]), (38, 256, "none"))
        self.assertEqual((config["moe_cache_cpu_share"], config["threads"]), (0.9, 14))
        terms = warning_params(row, "expert_cache")
        self.assertEqual(terms["extra_slots_mib"], round(11 * self.size / 512 / self.MIB, 1))
        self.assertEqual(terms["state_mib"], round(2 * 16 * 512 * 41 / self.MIB, 2))
        self.assertNotIn("expert_cache_not_measured", warning_codes(row))
        # Vulkan says what was not measured on it, with the failure that was
        vulkan = self.cache_row(300)
        self.assertIn("expert_cache_not_measured", warning_codes(vulkan))
        self.assertIn("9,000 MiB cache did not start", next(w["message"] for w in vulkan["warnings"] if w["code"] == "expert_cache_not_measured"))
        # the HIP reserve (965 MiB and the measured compute buffers) is what makes the same room a different card
        self.assertGreater(self.cache_card(300, self.HIP)["gpus"][0]["vram_total_mib"], self.cache_card(300)["gpus"][0]["vram_total_mib"])
        # the constants are the user's
        row = self.cache_row(300, flavour=self.HIP, constants={"llama_cache_cpu_share": 0.5, "llama_cache_threads": 10})
        self.assertEqual((row["config"]["moe_cache_cpu_share"], row["config"]["threads"]), (0.5, 10))
        # a margin of 128 MiB on the card that was built for 64: the plan finds 64 MiB less room (236 MiB, which is 3 steps of 64: 192)
        row = self.cache_row(300, flavour=self.HIP)
        card = self.cache_card(300, self.HIP)
        tighter = self.evaluate(self.d, card, builds=ALL_BUILT, llama_builds=self.CACHE, llama_kv_bytes={self.HIP: self.Q4_0}, max_context=self.CONTEXT,
                                constants=self.constants_of({"llama_cache_margin_mib": 128}))["engines"][self.HIP]
        self.assertEqual((row["config"]["moe_cache_mib"], tighter["config"]["moe_cache_mib"]), (256, 192))

    def test_the_pinned_mode_has_a_gate_of_its_own_and_the_mapped_mode_is_the_fallback(self):
        memory = self.memory(llama_builds=self.CACHE)
        # the RAM leaves the 5 GiB: the experts are pinned (anonymous, not evictable), and the gate says what is held and what is left
        row = self.cache_row(300, ram_available_mib=self.pinned_ram(1))
        gate = next(g for g in row["gates"] if g["code"] == "memory")
        self.assertEqual((row["config"]["load_mode"], gate["ok"]), ("none", True))
        self.assertEqual((gate["params"]["load_mode"], gate["params"]["floor_gib"]), ("none", 5.0))
        self.assertAlmostEqual(gate["params"]["held_gib"], (28 * self.size + memory["embd_on_host"] + memory["checkpoints"]) / GIB + 1.1, places=1)
        self.assertIn("load mode none (pinned, not evictable) holds", gate["message"])
        self.assertIn("at least the 5 GiB that must stay free", gate["message"])
        self.assertEqual(gate["params"]["checkpoints_gib"], 1.75)
        # a MiB under it: the plan is the mapped file, which the kernel can drop, and the row says so and why
        row = self.cache_row(300, ram_available_mib=self.pinned_ram(-1))
        self.assertEqual((row["config"]["load_mode"], row["config"]["cpu_moe_layers"], row["config"]["moe_cache_mib"]), ("mmap", 38, 256))
        self.assertNotIn("moe_cache_cpu_share", row["config"])  # the share was measured with the pinned mode only
        self.assertNotIn("threads", row["config"])
        self.assertIn("mapped (-lm mmap): pinned would hold", next(w["message"] for w in row["warnings"] if w["code"] == "expert_cache"))
        self.assertEqual(warning_params(row, "expert_cache")["load_mode"], "mmap")
        gate = next(g for g in row["gates"] if g["code"] == "memory")
        self.assertNotIn("load mode none", gate["message"])  # the mapped file's own gate: host weights against the RAM less llama_ram_left_gib
        # the user sets the floor: 2 GiB lets the same RAM be pinned
        row = self.cache_row(300, ram_available_mib=self.pinned_ram(-1), constants={"llama_cache_ram_left_gib": 2})
        self.assertEqual(row["config"]["load_mode"], "none")
        # HIP in the mapped mode: no share, nothing measured
        row = self.cache_row(300, flavour=self.HIP, ram_available_mib=self.pinned_ram(-1))
        self.assertEqual(row["config"]["load_mode"], "mmap")
        self.assertNotIn("moe_cache_cpu_share", row["config"])
        # a start option that asks for the pinned mode when it does not hold is refused by the gate: the row is not eligible
        row = self.cache_row(300, ram_available_mib=self.pinned_ram(-1), llama_load_mode="none")
        gate = next(g for g in row["gates"] if g["code"] == "memory")
        self.assertEqual((row["config"]["load_mode"], gate["ok"], row["eligible"]), ("none", False, False))
        self.assertIn("asked for; under the 5 GiB that must stay free", gate["message"])
        # and the mapped mode asked for is taken even when the pinned one would hold
        row = self.cache_row(300, llama_load_mode="mmap")
        self.assertEqual(row["config"]["load_mode"], "mmap")
        self.assertIn("as asked", next(w["message"] for w in row["warnings"] if w["code"] == "expert_cache"))

    def test_the_pinned_mode_without_a_cache_has_the_same_gate(self):
        # a cache of 0 is the whole layers plan, and with the load mode asked for the experts it leaves on the host are pinned as the cache's are: the row judged them as mapped pages
        plan = self.cache_row(300, llama_cache_mib=0, llama_load_mode="none")
        layers = plan["config"]["cpu_moe_layers"]
        host = sum(self.d["bytes"]["experts_by_layer"][:layers])
        self.assertTrue(0 < layers < 38, layers)
        least = self.pinned_ram(0) - (28 * self.size - host) // self.MIB  # `pinned_ram` counts the 28 blocks of the cache's plan
        for ram_mib, holds in ((least - 2, False), (least + 1, True)):
            row = self.cache_row(300, ram_available_mib=ram_mib, llama_cache_mib=0, llama_load_mode="none")
            (gate,) = [g for g in row["gates"] if g["code"] == "memory"]
            self.assertEqual((row["eligible"], row["config"].get("load_mode"), gate["params"].get("load_mode"), gate["params"]["host_gib"]),
                             (holds, "none", "none", round(host / GIB, 2)), ram_mib)
            self.assertEqual(gate["params"]["checkpoints_gib"], 1.75)
            self.assertNotIn("disk_backed", warning_codes(row))
        # a start that asks for more layers on the host holds theirs
        row = self.cache_row(300, ram_available_mib=least + 1, llama_cache_mib=0, llama_load_mode="none", llama_cpu_moe_layers=38)
        self.assertEqual((row["eligible"], gate_codes(row, ok=False)), (False, ["memory"]))

    def test_the_experts_of_the_mtp_block_that_a_start_keeps_on_the_host_are_held_too(self):
        # `--n-cpu-moe 41` puts the experts of blk.40, the MTP block's, in RAM beside those of the trunk that the cache serves. The gate counted the 38 blocks of the plan whatever was asked,
        # and said that the floor was kept by a start that went under it
        ram = self.pinned_ram(1)  # the trunk's experts and the 5 GiB, and a MiB
        plan = self.cache_row(300, ram_available_mib=ram)
        self.assertEqual((plan["eligible"], plan["config"]["load_mode"], plan["config"]["cpu_moe_layers"]), (True, "none", 38))
        more = self.cache_row(300, ram_available_mib=ram, llama_cpu_moe_layers=41, llama_load_mode="none")
        (gate,) = [g for g in more["gates"] if g["code"] == "memory"]
        self.assertEqual((more["eligible"], gate["ok"], gate["params"]["host_gib"]), (False, False, round(29 * self.size / GIB, 2)))
        self.assertAlmostEqual(gate["params"]["left_gib"], 5 - self.size / GIB, delta=0.011)
        # no mode asked: the plan's own, which is the mapped file when the RAM does not hold what is pinned
        self.assertEqual(self.cache_row(300, ram_available_mib=ram, llama_cpu_moe_layers=41)["config"]["load_mode"], "mmap")
        # RAM for the block too: the start is what was asked, with the plan's cache (the block's room on the card stays free)
        ram += -(-self.size // self.MIB)
        for asked in (41, 99):  # llama.cpp has no block past the 41
            row = self.cache_row(300, ram_available_mib=ram, llama_cpu_moe_layers=asked)
            self.assertEqual((row["eligible"], row["config"]), (True, {**plan["config"], "cpu_moe_layers": 41}), asked)
            self.assertEqual(warning_params(row, "host_weights")["host_gib"], round(29 * self.size / GIB, 2))
            self.assertEqual(warning_params(row, "expert_cache")["cpu_moe_layers"], 41)
            self.assertIn("(--n-cpu-moe 41, %.1f GiB with the MTP block's, whose room on the card stays free)" % (29 * self.size / GIB),
                          next(w["message"] for w in row["warnings"] if w["code"] == "expert_cache"))
        # blocks 38 and 39 are attention and recurrent layers with no experts, and a start with no drafts does not load the MTP block: nothing more is held
        for asked, free_mib, options in ((40, 300, {}), (41, -64, {"llama_spec": 0})):  # a smaller card for no drafts, which leave 450 MiB more: on the first the experts would all fit
            same = self.cache_row(free_mib, ram_available_mib=self.pinned_ram(1), llama_cpu_moe_layers=asked, **options)
            self.assertIn("the MTP block's stay on the card", next(w["message"] for w in same["warnings"] if w["code"] == "expert_cache"))
            self.assertEqual((same["config"]["load_mode"], warning_params(same, "host_weights")["host_gib"]), ("none", round(28 * self.size / GIB, 2)), asked)

    def test_without_a_cache_the_row_is_the_whole_layers_plan(self):
        # the first pair, and a build whose configuration says no: the experts leave the card in whole layers, as before the cache
        card = self.cache_card(300)
        row = self.evaluate(self.d, card, builds=ALL_BUILT, llama_builds=fixtures.llama_builds(), llama_kv_bytes={self.NEW: self.Q4_0},
                            max_context=self.CONTEXT, constants=self.constants_of())["engines"][self.NEW]
        for key in ("moe_cache_mib", "load_mode", "moe_cache_cpu_share", "threads"):
            self.assertNotIn(key, row["config"], key)
        self.assertNotIn("expert_cache", warning_codes(row))
        self.assertIsNotNone(row["config"]["cpu_moe_layers"])
        # a start option for a cache of 0 asks for none: the whole layers plan, on an engine that has the cache
        row = self.cache_row(300, llama_cache_mib=0)
        self.assertNotIn("moe_cache_mib", row["config"])
        self.assertNotIn("expert_cache", warning_codes(row))
        self.assertIsNotNone(row["config"]["cpu_moe_layers"])

    def test_a_card_with_too_little_room_for_a_cache_is_the_whole_layers_plan(self):
        # the lookup within the graph selects up to 8 tokens x 10 experts at once: a cache of fewer slots than that is of no use. The plan is
        # then the whole layers' (the plan counts in steps of 64 MiB, so 63 MiB of room is no cache and 64 is one)
        self.assertEqual(self.cache_row(64)["config"]["moe_cache_mib"], 64)
        for room in (63, 0):
            row = self.cache_row(room)
            self.assertNotIn("moe_cache_mib", row["config"], room)
            self.assertNotIn("expert_cache", warning_codes(row), room)
            self.assertIsNotNone(row["config"]["cpu_moe_layers"], room)

    def test_a_cache_that_was_asked_for_is_planned_and_warned_about(self):
        # the exploration's 8000 MiB, on a card that has room for less: the row keeps it and says that it leaves under the margin
        row = self.cache_row(300, llama_cache_mib=640)
        self.assertEqual(row["config"]["moe_cache_mib"], 640)
        self.assertIn("expert_cache_tight", warning_codes(row))
        self.assertIn("Vulkan places what does not fit", next(w["message"] for w in row["warnings"] if w["code"] == "expert_cache_tight"))
        self.assertIn("HIP does not spill into system memory", next(
            w["message"] for w in self.cache_row(300, flavour=self.HIP, llama_cache_mib=640)["warnings"] if w["code"] == "expert_cache_tight"))
        # a smaller one is the user's choice and nothing is said
        row = self.cache_row(300, llama_cache_mib=128)
        self.assertEqual(row["config"]["moe_cache_mib"], 128)
        self.assertNotIn("expert_cache_tight", warning_codes(row))

    def test_a_start_may_ask_for_a_cache_on_a_build_that_the_matrix_plans_none_for(self):
        # the early cache of the first pinned build: the row without a request is the whole layers', and one that asks for a cache is made with the cache's terms. The option used to be refused, because
        # the cache would have been laid on a card that the layers had filled already
        unplanned = {"llama_builds": fixtures.llama_builds()}
        for flavour in (self.NEW, self.HIP):
            whole = self.cache_row(300, flavour=flavour, **unplanned)
            self.assertNotIn("moe_cache_mib", whole["config"])
            row = self.cache_row(300, flavour=flavour, llama_cache_mib=whole["cache_room_mib"], **unplanned)
            self.assertEqual((row["config"]["cpu_moe_layers"], row["config"]["moe_cache_mib"]), (38, 256))  # every block of the trunk leaves the card, and the cache has the room
            self.assertNotIn("expert_cache_tight", warning_codes(row))
            # the host weights are loaded as they were without the cache, whatever RAM there is, and nothing of the second build's measured start comes with it: the cache is the one difference
            self.assertEqual(row["config"]["load_mode"], "mmap")
            self.assertEqual([key for key in ("moe_cache_cpu_share", "threads") if key in row["config"]], [])
            self.assertEqual(self.cache_row(300, flavour=flavour, llama_cache_mib=256, llama_load_mode="none", **unplanned)["config"]["load_mode"], "none")
            said = {w["code"]: w["message"] for w in row["warnings"]}
            self.assertIn("an early one, which the matrix never plans by itself", said["expert_cache_early"])
            self.assertIn("host weights mapped (-lm mmap)", said["expert_cache"])
            self.assertNotIn("compute buffers that only large ubatches use", said["expert_cache"])  # it borrows no buffer
            self.assertNotIn("expert_cache_early", warning_codes(self.cache_row(300, flavour=flavour)))
            self.assertIn("expert_cache_tight", warning_codes(self.cache_row(300, flavour=flavour, llama_cache_mib=640, **unplanned)))

    def test_the_row_says_how_large_a_cache_fits_in_the_place_of_its_layers(self):
        unplanned = {"llama_builds": fixtures.llama_builds()}
        row = self.cache_row(300, **unplanned)
        self.assertEqual(row["cache_room_mib"], 256)  # what the plan gives the cache of the second build on this card
        self.assertEqual(self.cache_row(300, llama_cache_mib=0)["cache_room_mib"], 256)  # a start that asked for none
        self.assertIsNone(self.cache_row(300)["cache_room_mib"])  # it has a cache
        self.assertIsNone(self.cache_row(1000, **unplanned)["cache_room_mib"])  # the model is whole on the card
        self.assertIsNone(self.cache_row(63, **unplanned)["cache_room_mib"])  # too little for a cache to be of use

    def test_the_draft_context_has_a_micro_batch_of_its_own(self):
        # --spec-draft-n-ubatch: on llama-next-hip the draft context's scores and mask are its micro-batch x 4 bytes for each cached token, where the
        # target's are -ub x 6. Planned at 32 (`llama_draft_ubatch`): 1962 MiB less of the card at 1048576 tokens than llama-server's default, the
        # target's 512, and nothing measurable in decode (50.8 tok/s with 8000 MiB of cache and the default, 51.1 with 9200 and 32) or in prompt
        # reading (403 and 407 tok/s)
        c = matrix.constants()
        self.assertEqual(c["llama_draft_ubatch"], 32)
        per = lambda draft, flavour=self.HIP: matrix._llama_bytes_per_token(self.d, c, self.Q4_0, flavour, None, "mtp", draft)
        self.assertEqual(per(None), self.per(flavour=self.HIP))
        self.assertEqual(per(32), self.per(flavour=self.HIP))
        self.assertEqual(per(512), 3240 + (512 * 6 + 300) + (512 * 4 + 300))
        self.assertEqual(per(128), 3240 + (512 * 6 + 300) + (128 * 4 + 300))
        self.assertEqual(per(512) - per(128), 4 * (512 - 128))  # the draft's rows only
        self.assertEqual((per(512) - per(32)) * 1048576 / self.MIB, 1920)  # 1962 MiB were measured between the starts with 512 and with 32
        # on Vulkan the two starts that were measured did not grow with it: no term
        self.assertEqual(per(512, self.NEW), per(32, self.NEW))
        # no drafts, no draft context: nothing of it in the cost (the one context's)
        self.assertEqual(matrix._llama_bytes_per_token(self.d, c, self.Q4_0, self.NEW, None, "dflash2", 128), self.per(drafter="dflash2"))
        # the row: a flag when the draft's micro-batch is not the target's (here 32 against 512), a different one with the request (and the
        # start option has the same name), and the card holds the context it saves: the draft's rows of the 65536 tokens, 96 MiB at 512 and 4 bytes
        context = 65536
        base = self.cache_row(300, flavour=self.HIP, context=context)
        self.assertEqual(base["config"]["draft_ubatch"], 32)
        asked = self.cache_row(300, flavour=self.HIP, context=context, llama_draft_ubatch=512)
        self.assertNotIn("draft_ubatch", asked["config"])  # the target's own: llama-server's default needs no flag
        self.assertEqual((base["config"]["moe_cache_mib"], asked["config"]["moe_cache_mib"]), (256, 128))  # the same card: 120 MiB of the draft's rows less room
        # the constant is the user's: the row follows it
        again = self.cache_row(300, flavour=self.HIP, context=context, constants={"llama_draft_ubatch": 256})
        self.assertEqual(again["config"]["draft_ubatch"], 256)
        # without a cache plan the row asks for it too, so that a start of the whole layers plan has the same
        plain = self.evaluate(self.d, fixtures.fake_hardware(vram_mib=24560), builds=ALL_BUILT, llama_builds=fixtures.llama_builds(),
                              llama_kv_bytes={self.NEW: self.Q4_0}, llama_draft_ubatch=128)["engines"][self.NEW]
        self.assertEqual(plain["config"]["draft_ubatch"], 128)

    def test_models_that_are_not_nano_keep_their_rows(self):
        # a mixture of experts of another architecture is not planned a cache on the first pair, nor on the second (which defers it), whatever the
        # second's configuration says: the plan needs the architecture gate to pass first
        qwen = classify.classify(fixtures.qwen4_gguf(self.dir))
        for cache in (False, True):
            facts = fixtures.llama_builds(frozenset({"qwen4exp"}), frozenset({"qwen4exp"}), cache=cache)
            decision = self.evaluate(qwen, fixtures.fake_hardware(vram_mib=5000), builds=ALL_BUILT, llama_builds=facts,
                                     llama_kv_bytes={"llama-vulkan": self.Q4_0})["engines"]
            for name in ("llama-vulkan", "llama-hip"):
                self.assertNotIn("moe_cache_mib", decision[name]["config"], name)
            for name in ("llama-next-vulkan", "llama-next-hip"):
                self.assertEqual(gate_codes(decision[name], ok=False), ["architecture_deferred"], name)

class Q4RowTest(MatrixTest):
    """strata-q4: upstream Strata v0.2.31 built for Qwen4-35B-A3B (docs/multi-engine.md, "strata-q4")."""

    MIB = 1 << 20
    CONTEXT = 65536  # the context of every row here but the ones that test the default: the helpers' arithmetic (vram_for_cache, resident_ram) is at it

    def setUp(self):
        super().setUp()
        self.d = classify.classify(fixtures.qwen4_gguf(self.dir))

    def evaluate(self, descriptor, hardware=None, builds=BUILT, **options):
        options["constants"] = {"strata_q4_context_tokens": self.CONTEXT, **options.get("constants", {})}
        return super().evaluate(descriptor, hardware, builds, **options)

    def hardware(self, vram_mib=24560, **kwargs):
        return fixtures.fake_hardware(vram_mib=vram_mib, ram_available_mib=kwargs.pop("ram_available_mib", 56 * 1024), **kwargs)

    @staticmethod
    def llama_builds():
        """Both llama.cpp builds read qwen4exp: the pinned pair runs it, and the second pair defers to it."""
        return fixtures.llama_builds(frozenset({"qwen4exp"}), frozenset({"qwen4exp"}))

    def row(self, descriptor=None, hardware=None, builds=ALL_BUILT, **options):
        return self.evaluate(descriptor or self.d, hardware or self.hardware(), builds, **options)["engines"]["strata-q4"]

    def vram_for_cache(self, cache_bytes, context=65536, display=False):
        """The VRAM (MiB) that leaves `cache_bytes` for the expert cache: the formulas of matrix._q4_cache_room, written out."""
        c = matrix.constants()
        b = self.d["bytes"]
        dense = b["weights"] - b["experts"] - b["host_only"]
        index = 10 * 129 + 266  # 10 attention layers, one pooled indexer key and page byte each, the rope table
        kv = index * context + 10 * 576 * 32768 if context > 32768 else (index + 10 * 576) * context  # q4_0 cells, streamed past 32768
        fixed = dense + (c["strata_q4_workspace_mib"] + (c["display_reserve_mib"] if display else c["strata_q4_vram_reserve_mib"])
                         + c["strata_q4_after_cache_mib"]) * self.MIB
        return -(-(fixed + kv + cache_bytes) // self.MIB) + 1

    def test_the_suggestion_when_everything_fits(self):
        decision = self.evaluate(self.d, self.hardware(), ALL_BUILT, llama_builds=self.llama_builds())
        self.assertEqual((decision["choice"], decision["basis"]), ("strata-q4", "estimate"))  # llama.cpp has no estimate
        self.assertEqual(decision["calibration"], {"needed": True, "pending": ["strata-q4", "llama-vulkan", "llama-hip"]})
        row = decision["engines"]["strata-q4"]
        self.assertTrue(row["runnable"], row)
        self.assertEqual(gate_codes(row), ["architecture", "q4_geometry", "tensor_set", "q4_expert_quant", "vram_fit"])
        self.assertEqual(row["config"], {"max_context": 65536, "kv": "q4_0", "kv_resident": 32768, "vram_reserve_mib": 512,
                                         "expert_cache": "auto", "prefill": "4096", "spec": 4, "gpu": 0, "drafter": "mtp",
                                         "resident_experts": None, "conversation_cache_mib": None})  # every expert is in VRAM: no resident mode
        estimate = row["estimate"]
        self.assertEqual((estimate["decode_tok_s"], estimate["prefill_tok_s"], estimate["basis"]), (160.0, None, "estimate"))
        self.assertEqual((estimate["cache_slots"], estimate["residency"]), ([10240, 10240], {"vram": 1.0, "ram": 0.0, "ssd": 0.0}))
        self.assertEqual(row["warnings"], [])

    def test_the_options_of_the_adapter_are_the_suggestion(self):
        row = self.row(strata_q4_kv="int8", strata_q4_kv_resident=0, strata_q4_spec=6)
        self.assertEqual((row["config"]["kv"], row["config"]["kv_resident"], row["config"]["spec"]), ("int8", None, 6))
        row = self.row(constants={"strata_q4_context_tokens": 524288}, strata_q4_kv_resident=65536)
        self.assertEqual((row["config"]["max_context"], row["config"]["kv_resident"]), (524288, 65536))
        row = self.row(constants={"strata_q4_context_tokens": 16384})  # a context of no more cells than kept is not streamed
        self.assertEqual((row["config"]["max_context"], row["config"]["kv_resident"]), (16384, None))

    def test_flash_next_and_qwen4_each_have_their_own_engine(self):
        flash = classify.classify(fixtures.qwen4exp_gguf(self.dir, name="Flash.gguf"))
        fixtures.make_pack(os.path.join(self.dir, "Flash.pack"), experts=512)
        flash = classify.classify(os.path.join(self.dir, "Flash.gguf"), data_dir=self.dir)
        decision = self.evaluate(flash, self.hardware(), ALL_BUILT)
        self.assertTrue(decision["engines"]["strata"]["runnable"])
        refused = decision["engines"]["strata-q4"]
        self.assertEqual((refused["supported"], refused["eligible"]), (False, False))
        self.assertEqual(gate_codes(refused, ok=False), ["q4_geometry"])
        self.assertIn("hidden_size = 2560, expected 2048", refused["gates"][1]["message"])
        self.assertIn("layers outside the MTP block = 48, expected 40", refused["gates"][1]["message"])
        decision = self.evaluate(self.d, self.hardware(), ALL_BUILT)
        refused = decision["engines"]["strata"]
        self.assertEqual((refused["supported"], refused["eligible"]), (False, False))
        self.assertIn("model_geometry", gate_codes(refused, ok=False))
        self.assertIn("qwen4exp.embedding_length = 2048, expected 2560", [g for g in refused["gates"]
                                                                          if g["code"] == "model_geometry"][0]["message"])
        self.assertNotIn(decision["choice"], ("strata",))

    def test_wrong_architecture_and_geometry(self):
        row = self.row(classify.classify(fixtures.dense_gguf(self.dir)))
        self.assertEqual(gate_codes(row, ok=False), ["architecture"])
        self.assertIn("'llama' is not supported", row["gates"][0]["message"])
        for metadata, text in (({"qwen4exp.expert_count": 128}, "num_experts = 128, expected 256"),
                               ({"qwen4exp.expert_used_count": 10}, "num_experts_per_tok = 10, expected 8"),
                               ({"qwen4exp.nextn_predict_layers": None}, "nextn_predict_layers is not in the file"),
                               ({"qwen4exp.block_count": 42}, "layers outside the MTP block = 41, expected 40")):
            row = self.row(classify.classify(fixtures.qwen4_gguf(self.dir, stem="g%d" % len(text), **metadata)))
            self.assertEqual(gate_codes(row, ok=False)[0], "q4_geometry", metadata)
            self.assertIn(text, row["gates"][1]["message"])
            self.assertFalse(row["eligible"])
            self.assertEqual(row["config"], {})

    def test_expert_types_the_compiled_kernels_read(self):
        row = self.row(classify.classify(fixtures.qwen4_gguf(self.dir, stem="iq4", gate_up="IQ4_XS", down="Q5_K",
                                                             last=("BF16", "BF16"))))
        self.assertTrue(row["runnable"], row)  # the MTP block's BF16 experts are converted by the prep tool: not the gate's
        self.assertIn("IQ4_XS", [g for g in row["gates"] if g["code"] == "q4_expert_quant"][0]["message"])
        row = self.row(classify.classify(fixtures.qwen4_gguf(self.dir, stem="down", down="IQ2_XXS")))
        self.assertEqual(gate_codes(row, ok=False), ["q4_expert_quant"])
        self.assertIn("layer 0's experts are IQ3_S/IQ2_XXS", row["gates"][3]["message"])
        row = self.row(classify.classify(fixtures.qwen4_gguf(self.dir, stem="bf16", gate_up="BF16", down="BF16")))
        self.assertEqual(gate_codes(row, ok=False), ["q4_expert_quant"])
        mixed = {**self.d, "experts_by_layer": [["IQ3_S/IQ4_XS", "Q4_K"]] + self.d["experts_by_layer"][1:]}
        row = self.row(mixed)
        self.assertIn("gate and up differ in type", row["gates"][3]["message"])

    def test_missing_tensors(self):
        d = {**self.d, "strata": {**self.d["strata"], "tensor_problems": ["blk.3.ffn_up_exps.weight is missing"]}}
        self.assertEqual(gate_codes(self.row(d), ok=False), ["tensor_set"])

    def test_files_that_are_not_prepared_block_running_only(self):
        row = self.row(strata_q4_problem="not prepared for strata-q4 (x is missing): run scripts/strata-q4-prep.sh y")
        self.assertEqual((row["eligible"], row["runnable"]), (True, False))
        self.assertIn("strata_q4_not_prepared", warning_codes(row))
        self.assertIn("scripts/strata-q4-prep.sh", [w for w in row["warnings"] if w["code"] == "strata_q4_not_prepared"][0]["message"])
        decision = self.evaluate(self.d, self.hardware(), ALL_BUILT, llama_builds=self.llama_builds(),
                                 strata_q4_problem="not prepared for strata-q4 (x is missing): run scripts/strata-q4-prep.sh y")
        self.assertEqual(decision["choice"], "llama-vulkan")  # the runnable ones decide
        self.assertEqual(decision["calibration"]["pending"], ["llama-vulkan", "llama-hip"])

    def test_not_built(self):
        row = self.row(builds={"llama-vulkan": True})
        self.assertEqual((row["eligible"], row["runnable"]), (True, False))
        warning_ = [w for w in row["warnings"] if w["code"] == "engine_not_built"][0]
        self.assertIn("scripts/build-strata-q4.sh", warning_["message"])

    def test_the_dense_part_must_fit(self):
        row = self.row(hardware=self.hardware(vram_mib=3000))
        self.assertEqual(gate_codes(row, ok=False), ["vram_fit"])
        self.assertTrue(row["supported"])  # a fact about this machine, not about the file
        self.assertFalse(row["eligible"])

    def test_unknown_hardware_is_not_a_failure(self):
        row = self.row(hardware=self.hardware(vram_mib=0))
        self.assertTrue(row["eligible"])
        self.assertIn("hardware_unknown", warning_codes(row))
        self.assertEqual(row["estimate"]["decode_tok_s"], 160.0)

    def test_the_expert_cache_is_what_the_card_leaves(self):
        # room for half of the experts: the line through the two measured files, 1 / (1 / 160 + 4.7 ms x half) = 116.3 tok/s
        slot = 1490944  # IQ3_S gate and up, Q4_K down: the engine's own blob_bytes of UD-Q3_K_XL, 40 layers x 256 experts
        self.assertEqual(matrix._q4_experts(self.d), (10240 * slot, 10240))  # blk.40's experts (the MTP layer's) are not in the cache
        row = self.row(hardware=self.hardware(vram_mib=self.vram_for_cache(5120 * slot + 4096)))
        estimate = row["estimate"]
        self.assertEqual(estimate["cache_slots"], [5120, 10240])
        self.assertEqual(estimate["decode_tok_s"], 116.3)
        self.assertEqual(estimate["residency"], {"vram": 0.5, "ram": 0.5, "ssd": 0.0})
        full = self.row(hardware=self.hardware(vram_mib=self.vram_for_cache(10240 * slot + 4096)))["estimate"]
        self.assertEqual((full["decode_tok_s"], full["cache_slots"]), (160.0, [10240, 10240]))
        less = self.row(hardware=self.hardware(vram_mib=self.vram_for_cache(1000 * slot)))["estimate"]
        self.assertLess(less["decode_tok_s"], estimate["decode_tok_s"])
        self.assertEqual(less["cache_slots"][0], 1000)

    def test_a_display_on_the_card_takes_its_share(self):
        plain = self.row(hardware=self.hardware(vram_mib=self.vram_for_cache(2000 * 1490944)))
        shown = self.row(hardware=self.hardware(vram_mib=self.vram_for_cache(2000 * 1490944), display=True))
        self.assertEqual((plain["config"]["vram_reserve_mib"], shown["config"]["vram_reserve_mib"]), (512, 3072))
        self.assertIn("display_on_gpu", warning_codes(shown))
        self.assertLess(shown["estimate"]["cache_slots"][0], plain["estimate"]["cache_slots"][0])

    def test_the_desktops_use_comes_off_the_card_and_the_flag_stays_the_engines_own(self):
        # 2026-12-14: --vram-reserve-mib 3072 (the display's) left 3,238 MiB free with everything loaded beside a desktop of 600 MiB, and 3,904 slots in the
        # cache instead of 4,718. The engine takes the free VRAM, so the flag is its own 512 and the desktop's reading comes off the card
        cache = self.vram_for_cache(2000 * 1490944)
        idle = self.row(hardware=self.hardware(vram_mib=cache, vram_used_mib=0))
        held = self.row(hardware=self.hardware(vram_mib=cache, vram_used_mib=600))
        shown = self.row(hardware=self.hardware(vram_mib=cache, vram_used_mib=600, display=True))
        for row in (idle, held, shown):
            self.assertEqual(row["config"]["vram_reserve_mib"], 512)
        self.assertEqual(shown["estimate"]["cache_slots"], held["estimate"]["cache_slots"])
        self.assertAlmostEqual(idle["estimate"]["cache_slots"][0] - held["estimate"]["cache_slots"][0], 600 * self.MIB / 1490944, delta=1.0)

    # ---------------------------------------------------------------- the resident RAM mode

    SLOT = 1490944  # IQ3_S gate and up, Q4_K down: the engine's own blob_bytes of UD-Q3_K_XL
    GIB = 1 << 30

    def q8_like(self):
        """The fixture with the PLE table at the size of UD-Q8_K_XL's (20.27 GiB in the Q8_0 shard), which the fixture's own is not."""
        b = self.d["bytes"]  # its weights grow with the table, so the dense part (weights less experts less table) stays what the helpers compute
        return {**self.d, "bytes": {**b, "host_only": 21760487424, "weights": b["weights"] + 21760487424 - b["host_only"]}}

    def resident_ram(self, cached, context=65536):
        """The anonymous RAM the resident mode holds when the cache holds `cached` experts, by what holds it: the formulas of
        matrix._q4_resident_ram written out (at q4_0 the K/V is 576 bytes a token and attention layer, 10 layers, pinned past 32768 cells)."""
        c = matrix.constants()
        return {"experts": min(10240, 10240 - cached + c["strata_q4_resident_lent_slots"]) * self.SLOT, "ple_table": 21760487424,
                "kv_pinned": 10 * 576 * context if context > 32768 else 0, "engine": c["strata_q4_resident_other_gib"] * self.GIB}

    def test_experts_the_cache_does_not_hold_are_held_in_ram_once_with_the_ple_table(self):
        hardware = self.hardware(vram_mib=self.vram_for_cache(5120 * self.SLOT + 4096), ram_available_mib=56 * 1024)
        row = self.row(self.q8_like(), hardware)
        self.assertTrue(row["runnable"], row)
        self.assertEqual((row["config"]["resident_experts"], row["config"]["conversation_cache_mib"], row["config"]["drafter"]),
                         (True, 2048, "mtp"))  # the conversation cache is counted, so it is given: the engine would size it from MemAvailable
        self.assertEqual(gate_codes(row), ["architecture", "q4_geometry", "tensor_set", "q4_expert_quant", "vram_fit", "q4_ram_fit"])
        total = sum(self.resident_ram(5120).values())
        self.assertEqual(row["estimate"]["memory"]["ram_gib"], round(total / self.GIB, 2))
        gate_ = [g for g in row["gates"] if g["code"] == "q4_ram_fit"][0]
        self.assertEqual((gate_["ok"], gate_["kind"], gate_["params"]["need_gib"]), (True, "resource", round(total / self.GIB, 2)))
        self.assertEqual(gate_["params"]["left_gib"], round((56 * 1024 * self.MIB - total) / self.GIB, 2))
        self.assertIn("PLE table", gate_["message"])
        self.assertIn("a full conversation cache of 2048 MiB takes that much of it", gate_["message"])  # beside what is held, not in it
        self.assertEqual(row["estimate"]["residency"], {"vram": 0.5, "ram": 0.5, "ssd": 0.0})
        self.assertEqual(row["warnings"], [])
        self.assertTrue(any("anonymous RAM" in line for line in row["estimate"]["assumptions"]))

    def test_the_pinned_k_v_follows_the_context_and_the_lent_slots_are_no_more_than_the_experts(self):
        hardware = self.hardware(vram_mib=self.vram_for_cache(5120 * self.SLOT + 4096, context=262144), ram_available_mib=56 * 1024)
        long = self.row(self.q8_like(), hardware, max_context=262144)
        self.assertEqual(long["estimate"]["cache_slots"], [5120, 10240])
        self.assertEqual(long["estimate"]["memory"]["ram_gib"], round(sum(self.resident_ram(5120, 262144).values()) / self.GIB, 2))
        self.assertGreater(sum(self.resident_ram(5120, 262144).values()), sum(self.resident_ram(5120, 65536).values()))
        small = self.row(self.q8_like(), self.hardware(vram_mib=self.vram_for_cache(100 * self.SLOT), ram_available_mib=120 * 1024))
        cached = small["estimate"]["cache_slots"][0]
        self.assertIn(cached, (100, 101))  # the card's MiB, rounded up, may hold one more
        self.assertEqual(small["estimate"]["memory"]["ram_gib"], round(sum(self.resident_ram(cached).values()) / self.GIB, 2))
        self.assertEqual(self.resident_ram(5120)["experts"], (10240 - 5120 + 660) * self.SLOT)  # the ones the cache lacks and the slots it lends
        self.assertEqual(self.resident_ram(100)["experts"], 10240 * self.SLOT)  # a cache of almost nothing: every expert, not more

    def test_the_ram_counted_is_what_the_engine_held_in_the_lab_s_and_the_launcher_s_starts(self):
        """The engine's RssAnon of UD-Q8_K_XL at ready, in MiB (not GiB: a table read as GiB over-counts 1.2 GiB): 50,429 at 1,048,576 tokens
        with 4718 experts in the VRAM cache (the lab's STEP2.md 9.1, MTP), 46,104 to 46,115 at 524288 with 4961 (the launcher's five starts).
        The real file: 10240 experts of 3,342,336 bytes (Q8_0 gate, up and down), a PLE table of 21,760,487,424 bytes, K/V q4_0 pinned at
        576 bytes a token and attention layer."""
        costs, mib = matrix.constants(), 1 << 20
        descriptor = {"bytes": {"host_only": 21760487424}}
        memory = {"slots": 10240, "slot_bytes": 3342336}

        def counted(context, cached):
            return matrix._q4_resident_ram(descriptor, costs, memory, 10 * 576 * context, cached)["total"] / mib

        self.assertAlmostEqual(counted(1048576, 4718), 50429, delta=256)  # the lab's own start: the fit
        self.assertGreaterEqual(counted(524288, 4961), 46115)  # never under what the engine held
        self.assertLess(counted(524288, 4961), 46115 + 1024)  # and not by a GiB over it: the lent slots are the whole difference
        self.assertEqual(costs["strata_q4_resident_other_gib"], 4.1)

    def test_a_model_whose_experts_all_fit_is_not_resident(self):
        row = self.row(self.q8_like(), self.hardware(vram_mib=self.vram_for_cache(10240 * self.SLOT + 4096), ram_available_mib=8 * 1024))
        self.assertTrue(row["runnable"], row)  # no RAM is needed beside the pinned K/V: the table is read through the file cache, as measured
        self.assertEqual((row["config"]["resident_experts"], row["config"]["conversation_cache_mib"]), (None, None))
        self.assertNotIn("q4_ram_fit", gate_codes(row))

    def test_ram_that_is_short_makes_the_row_not_eligible_instead_of_letting_the_start_swap(self):
        vram = self.vram_for_cache(5120 * self.SLOT + 4096)
        total = sum(self.resident_ram(5120).values())

        def left(gib):  # a machine whose RAM leaves `gib` GiB beyond what the engine holds
            return self.row(self.q8_like(), self.hardware(vram_mib=vram, ram_available_mib=round((total + gib * self.GIB) / self.MIB)))

        short = left(2.9)  # under the floor of 3 GiB: not a start the machine can hold
        self.assertEqual((short["eligible"], short["runnable"], short["supported"]), (False, False, True))  # a fact about this machine
        self.assertEqual(gate_codes(short, ok=False), ["q4_ram_fit"])
        message = [g for g in short["gates"] if g["code"] == "q4_ram_fit"][0]["message"]
        self.assertIn("leaving 2.9 GiB", message)
        self.assertIn("at least 3 GiB must be left", message)
        edge = left(3.1)
        self.assertTrue(edge["eligible"], edge)
        self.assertEqual([w["code"] for w in edge["warnings"]], ["strata_q4_ram_tight"])  # under the 6 GiB the lab runs needed
        self.assertEqual(edge["warnings"][0]["params"], {"left_gib": 3.1, "wanted_gib": 6})
        self.assertIn("burst into swap", edge["warnings"][0]["message"])
        self.assertEqual(left(5.9)["warnings"][0]["code"], "strata_q4_ram_tight")
        self.assertEqual(left(6.1)["warnings"], [])
        decision = self.evaluate(self.q8_like(), self.hardware(vram_mib=vram, ram_available_mib=round(total / self.MIB) + 2048), ALL_BUILT)
        self.assertFalse(decision["engines"]["strata-q4"]["runnable"])
        self.assertNotEqual(decision["choice"], "strata-q4")  # the engines that can run it decide

    def test_the_floor_and_the_warning_are_limits_to_the_byte(self):
        """A machine that leaves exactly 3 GiB is eligible and warns, one that leaves exactly 6 GiB does not warn: the thresholds are the lowest
        the lab's runs showed, not a margin over them. The engine's other memory is set so that the sum is a whole number of MiB."""
        vram = self.vram_for_cache(5120 * self.SLOT + 4096)
        fixed = sum(value for name, value in self.resident_ram(5120).items() if name != "engine")

        def left(gib):
            available = -(-int(fixed + (gib + 1) * self.GIB) // self.MIB)  # MiB: at least 1 GiB of other memory
            other = (available * self.MIB - gib * self.GIB - fixed) / self.GIB
            return self.row(self.q8_like(), self.hardware(vram_mib=vram, ram_available_mib=available),
                            constants={"strata_q4_resident_other_gib": other})

        edge = left(3)
        self.assertEqual(([g["params"]["left_gib"] for g in edge["gates"] if g["code"] == "q4_ram_fit"], edge["eligible"]), ([3.0], True))
        self.assertEqual([w["code"] for w in edge["warnings"]], ["strata_q4_ram_tight"])
        self.assertFalse(left(3 - 4 / 1024)["eligible"])  # four MiB under
        self.assertEqual(left(6)["warnings"], [])
        self.assertEqual([w["code"] for w in left(6 - 4 / 1024)["warnings"]], ["strata_q4_ram_tight"])

    def test_unknown_ram_is_not_a_failure(self):
        hardware = self.hardware(vram_mib=self.vram_for_cache(5120 * self.SLOT + 4096))
        hardware["ram_available_mib"] = None
        row = self.row(self.q8_like(), hardware)
        self.assertTrue(row["eligible"], row)
        self.assertEqual([g for g in row["gates"] if g["code"] == "q4_ram_fit"][0]["params"]["left_gib"], None)
        self.assertEqual(row["warnings"], [])

    def test_a_longer_context_pins_more_k_v_and_can_make_the_ram_short(self):
        total = sum(self.resident_ram(5120, 262144).values())
        hardware = self.hardware(vram_mib=self.vram_for_cache(5120 * self.SLOT + 4096, context=262144),
                                 ram_available_mib=round(total / self.MIB) + 2048)
        self.assertFalse(self.row(self.q8_like(), hardware, max_context=262144)["eligible"])
        self.assertTrue(self.row(self.q8_like(), hardware, max_context=65536)["eligible"])  # a shorter one pins less

    # ---------------------------------------------------------------- the drafter

    def test_the_drafter_is_mtp_unless_dflash2_is_asked_for_and_its_pack_is_made(self):
        hardware = self.hardware(vram_mib=self.vram_for_cache(5120 * self.SLOT + 4096), ram_available_mib=56 * 1024)
        mtp = self.row(self.q8_like(), hardware)
        self.assertEqual((mtp["config"]["drafter"], mtp["config"]["spec"]), ("mtp", 4))
        self.assertEqual(self.row(self.q8_like(), hardware, strata_q4_drafter="mtp"), mtp)
        code = self.row(self.q8_like(), hardware, strata_q4_drafter="dflash2", strata_q4_dflash2="/m/strata/dflash2.pack",
                        strata_q4_spec=4, strata_q4_dflash2_spec=8)
        self.assertEqual((code["config"]["drafter"], code["config"]["spec"], code["warnings"]), ("dflash2", 8, []))
        # DFlash2's weights are smaller than the MTP layer's: the same card holds more experts, and RAM less
        self.assertGreater(code["estimate"]["cache_slots"][0], mtp["estimate"]["cache_slots"][0])
        self.assertLess(code["estimate"]["memory"]["ram_gib"], mtp["estimate"]["memory"]["ram_gib"])
        costs = matrix.constants()
        self.assertEqual(costs["strata_q4_workspace_mib"] - costs["strata_q4_workspace_dflash2_mib"], 329)  # 103 slots of 3.19 MiB
        self.assertEqual(self.row(self.q8_like(), hardware, strata_q4_drafter="dflash2", strata_q4_dflash2="/p",
                                  strata_q4_dflash2_spec=6)["config"]["spec"], 6)

    def test_a_drafter_that_cannot_run_leaves_the_default_and_says_why(self):
        hardware = self.hardware(vram_mib=self.vram_for_cache(5120 * self.SLOT + 4096), ram_available_mib=56 * 1024)
        row = self.row(self.q8_like(), hardware, strata_q4_drafter="dflash2",
                       strata_q4_dflash2_problem="strata/dflash2.pack is missing: run scripts/strata-q4-prep.sh x")
        self.assertEqual(row["config"]["drafter"], "mtp")
        warned = [w for w in row["warnings"] if w["code"] == "drafter_unavailable"]
        self.assertEqual(len(warned), 1)
        self.assertIn("drafter dflash2 cannot run: strata/dflash2.pack is missing: run scripts/strata-q4-prep.sh x", warned[0]["message"])
        self.assertEqual(self.row(self.q8_like(), hardware, strata_q4_drafter="dflash2")["warnings"][0]["code"], "drafter_unavailable")

    def test_a_context_asked_for_is_planned_for(self):
        row = self.row(max_context=262144)
        self.assertEqual((row["config"]["max_context"], row["config"]["kv_resident"]), (262144, 32768))
        self.assertNotIn("context_limited", warning_codes(row))
        row = self.row(max_context=1048576)  # the trained length itself
        self.assertEqual(row["config"]["max_context"], 1048576)
        self.assertNotIn("context_limited", warning_codes(row))
        row = self.row(max_context=2097152)  # past it nothing is scaled: the engine serves the trained length
        self.assertEqual(row["config"]["max_context"], 1048576)
        limited = [w for w in row["warnings"] if w["code"] == "context_limited"][0]
        self.assertEqual((limited["params"], "trained length" in limited["message"]), ({"requested": 2097152, "limit": 1048576, "trained": 1048576}, True))

    def test_the_default_context_is_the_trained_length_whatever_the_cap_of_the_other_engines(self):
        """The user's config caps every engine at 524288 (`context_cap_tokens`): llama.cpp would take the Q3 to 1M with its experts in RAM at
        half the speed. strata-q4 has its own key, the model's trained length, which the Q8 was measured at (MemAvailable 5.99 GiB left)."""
        decision = MatrixTest.evaluate(self, self.d, self.hardware(), ALL_BUILT, constants={"context_cap_tokens": 524288})
        self.assertEqual(matrix.COST_CONSTANTS["strata_q4_context_tokens"][0], 1048576)
        row = decision["engines"]["strata-q4"]
        self.assertEqual((row["config"]["max_context"], row["config"]["kv_resident"]), (1048576, 32768))
        self.assertNotIn("context_limited", warning_codes(row))
        self.assertEqual(decision["engines"]["llama-vulkan"]["config"]["max_context"], 524288)  # the cap is the other engines' still
        self.assertEqual(decision["engines"]["llama-hip"]["config"]["max_context"], 524288)
        # a start option's context wins over both, up to the trained length
        asked = MatrixTest.evaluate(self, self.d, self.hardware(), ALL_BUILT, constants={"context_cap_tokens": 524288}, max_context=262144)
        self.assertEqual(asked["engines"]["strata-q4"]["config"]["max_context"], 262144)
        self.assertEqual(asked["engines"]["llama-vulkan"]["config"]["max_context"], 262144)
        # the key is the person's to change, and the model's trained length bounds it
        self.assertEqual(self.row(constants={"strata_q4_context_tokens": 262144})["config"]["max_context"], 262144)
        row = self.row(constants={"strata_q4_context_tokens": 2097152})
        self.assertEqual(row["config"]["max_context"], 1048576)
        limited = [w for w in row["warnings"] if w["code"] == "context_limited"][0]
        self.assertEqual((limited["params"], "trained length" in limited["message"]), ({"requested": 2097152, "limit": 1048576, "trained": 1048576}, True))
        # a file that does not say its trained length is planned at the key
        unknown = {**self.d, "params": {**self.d["params"], "max_position_embeddings": None}}
        self.assertEqual(self.row(unknown, constants={"strata_q4_context_tokens": 262144, "context_cap_tokens": 524288})["config"]["max_context"],
                         262144)

    def test_a_context_the_card_cannot_index_is_shortened(self):
        # 1M tokens of index rows (1,556 bytes a token) and the cells kept need 1.6 GiB beside the dense part and the engine
        tight = self.hardware(vram_mib=self.vram_for_cache(0, context=4096) + 200)
        row = self.row(hardware=tight, max_context=1048576)
        self.assertLess(row["config"]["max_context"], 1048576)
        self.assertGreaterEqual(row["config"]["max_context"], matrix.constants()["min_context_tokens"])
        limit = row["config"]["max_context"]
        self.assertEqual(warning_params(row, "context_limited"), {"requested": 1048576, "limit": limit})  # the card's doing: nothing of it is a fact about the file
        self.assertTrue(row["eligible"])
        # twice the trained length on the same card: what the card holds is still said, and that no card makes it more than the trained length
        row = self.row(hardware=tight, max_context=2097152)
        self.assertEqual(warning_params(row, "context_limited"), {"requested": 2097152, "limit": limit, "trained": 1048576})
        self.assertRegex(next(w["message"] for w in row["warnings"] if w["code"] == "context_limited"),
                         r"leave no VRAM for the dense part \(on any card the most is the model's trained length, 1048576 tokens\)$")

    def test_the_constants_name_their_basis(self):
        names = [name for name in matrix.COST_CONSTANTS if name.startswith("strata_q4_")]
        self.assertEqual(sorted(names), ["strata_q4_after_cache_mib", "strata_q4_context_tokens", "strata_q4_conversation_cache_mib",
                                         "strata_q4_decode_tok_s", "strata_q4_miss_ms", "strata_q4_ram_floor_gib", "strata_q4_ram_left_gib",
                                         "strata_q4_resident_lent_slots", "strata_q4_resident_other_gib", "strata_q4_vram_reserve_mib",
                                         "strata_q4_workspace_dflash2_mib", "strata_q4_workspace_mib"])
        for name in names:
            self.assertGreater(len(matrix.COST_CONSTANTS[name][2]), 40, name)
        self.assertNotIn("llama_ubatch_tokens", matrix.COST_CONSTANTS)  # the launcher chooses -ub itself now


def fake_engine(decode_tok_s, runnable=True):
    def evaluate(descriptor, ctx):
        estimate = {"decode_tok_s": decode_tok_s, "prefill_tok_s": None, "memory": {}, "basis": "estimate",
                    "assumptions": []}
        return {"eligible": True, "supported": True, "runnable": runnable, "gates": [], "warnings": [],
                "config": {}, "estimate": estimate, "measured": None}
    return evaluate


class StrataNemochonkRowTest(MatrixTest):
    """strata-nemochonk: Strata's native engine for Mistral 5 Nano (docs/multi-engine.md, "strata-nemochonk"). The numbers are those of the real header of
    NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE and of the engine's own logs of 2026-12-18 (`~/.cache/firemine/overgear/lab/strata-nemochonk/run-bench1`)."""

    MIB = 1 << 20
    EXPERTS = 1711276032  # the bytes of the 512 experts of one block, up and down in MXFP4
    DENSE = {"F16": 2304, "F32": 193004960, "Q8_0": 5343259392}  # the tensors that are not experts, and 855,638,016 of them are token_embd.weight

    def setUp(self):
        super().setUp()
        self.d = self.heretic()

    def heretic(self, **bytes_):
        """The fixture's header with the bytes of the real Heretic file: 28 trunk blocks and the MTP block with 1.7 GB of experts, a trunk of 4.28 GiB of dense tensors."""
        d = classify.classify(fixtures.nemochonk_gguf(self.dir))
        d["bytes"] = {**d["bytes"], "weights": 55163271584, "experts": 49627004928, "mtp": 1799990016, "token_embd": 855638016,
                      "experts_by_layer": [self.EXPERTS if block in fixtures.NEMOCHONK_EXPERTS else 0 for block in range(41)], **bytes_}
        d["quant"] = {**d["quant"], "formats": {**self.DENSE, "MXFP4": 49627004928}, "dense_formats": dict(self.DENSE)}
        return d

    def hardware(self, vram_mib=24560, ram_available_mib=56 * 1024, **kwargs):
        return fixtures.fake_hardware(vram_mib=vram_mib, ram_available_mib=ram_available_mib, **kwargs)

    def row(self, descriptor=None, hardware=None, builds=ALL_BUILT, **options):
        return self.evaluate(descriptor or self.d, hardware or self.hardware(), builds, **options)["engines"]["strata-nemochonk"]

    def started(self):
        """The card as the starts of 2026-12-18 had it: 27 MiB held by other clients (26.65 MiB in the launcher's start of 2026-12-19, on the same machine)."""
        return self.hardware(vram_used_mib=27)

    @staticmethod
    def before_0005(chunk: int = 1024) -> dict:
        """The options of a row of the starts of 2026-12-18: the engine before patch 0005, whose chunk buffers cost 437 KiB a token (the line of its starts at 256 and 4096),
        at the chunk it picked itself then, 1024, unless the start asked for another. The launcher passes 2048 and counts the buffers of the engine of 0005."""
        return {"strata_nemochonk_chunk": chunk, "constants": {"strata_nemochonk_chunk_kib_per_token": 437}}

    def test_what_the_other_clients_hold_is_counted_once(self):
        """The runtime's constant was fitted to starts whose card held 27 MiB for other clients, and the row counts what the card holds as well (review of the merged tree, M4): the
        constant is the runtime's own now (350 less those 27), so the fixed memory of the row follows the card's use one MiB for one MiB and a card that holds 27 is the starts' card."""
        def fixed(used):
            ctx = matrix.Context(self.hardware(vram_used_mib=used), ALL_BUILT, matrix.constants(), 0, {})
            return matrix._nc_memory(self.d, ctx)["fixed"]
        self.assertEqual(fixed(827) - fixed(27), 800 * self.MIB)
        self.assertEqual(fixed(27) - fixed(0), 27 * self.MIB)
        self.assertEqual(matrix.constants()["strata_nemochonk_runtime_mib"] + 27, 350)  # the fit of the three starts, which had the 27 in it
        at = lambda used: self.row(hardware=self.hardware(vram_used_mib=used), max_context=1048576, **self.before_0005())["estimate"]["cache_slots"][0]
        self.assertEqual(at(27), 4176)  # the engine's own count at 1,048,576 tokens with drafts, before patch 0005 and at its own chunk then
        self.assertLess(at(827), at(27))

    def draft_lists(self, ids: int = 100) -> str:
        """A directory of lists with the one of the fixture's tokenizer (gpt2-tekken-num3-1000: 1000 tokens), `ids` ids long, in place of firemine/mtp_vocab."""
        lists = os.path.join(self.dir, "mtp_vocab")
        os.makedirs(lists, exist_ok=True)
        with open(os.path.join(lists, "gpt2-tekken-num3-1000.txt"), "w", encoding="utf-8") as stream:
            stream.write("\n".join(str(number) for number in range(ids)) + "\n")
        patch = mock.patch.object(matrix, "MTP_VOCAB_DIR", lists)
        patch.start()
        self.addCleanup(patch.stop)
        return lists

    def memory(self, descriptor=None, **options):
        return matrix._nc_memory(descriptor or self.d, matrix.Context(self.hardware(), ALL_BUILT, matrix.constants(), 0, options))

    def test_a_draft_vocabulary_of_the_tokenizer_is_in_the_row_and_its_rows_of_the_head_are_in_the_vram(self):
        """The draft head multiplies by the listed rows of the output matrix, which the engine copies to the card (patch 0003, `--draft-vocab`): ids x the bytes of a row, as for llama.cpp.
        The fixture's output matrix is 256 values of BF16 a row, 512 bytes."""
        without = self.memory()
        lists = self.draft_lists(100)
        memory = self.memory()
        self.assertEqual(memory["fixed"] - without["fixed"], 100 * 512)
        self.assertEqual((memory["draft_vocab"]["ids"], memory["draft_vocab"]["bytes"], without["draft_vocab"]), (100, 100 * 512, None))
        row = self.row(max_context=1048576)
        self.assertEqual(row["config"]["draft_vocab"], os.path.join(lists, "gpt2-tekken-num3-1000.txt"))
        self.assertEqual(self.row(max_context=1048576)["config"], {"max_context": 1048576, "kv": "q4_0", "spec": 3, "chunk": 2048, "vram_reserve_mib": 384, "gpu": 0,
                                                                   "draft_vocab": os.path.join(lists, "gpt2-tekken-num3-1000.txt")})

    def test_no_list_for_the_tokenizer_no_drafts_and_no_mtp_block_leave_the_vocabulary_out(self):
        self.draft_lists(100)
        base = self.memory()["fixed"]
        none = fixtures.nemochonk_gguf(self.dir, name="other.gguf", **{"tokenizer.ggml.pre": "other"})  # another tokenizer: no list of its name
        other = classify.classify(none)
        self.assertEqual(other["vocab"]["pre"], "other")
        self.assertIsNone(self.memory(other)["draft_vocab"])
        off = self.memory(strata_nemochonk_spec=0)  # a start that asks for no drafts
        self.assertEqual((off["draft_vocab"], off["drafts"]), (None, False))
        self.assertEqual(off["fixed"], self.memory(self.d, strata_nemochonk_spec=0)["fixed"])
        self.assertLess(off["fixed"], base)
        self.assertIsNone(self.row(max_context=1048576, strata_nemochonk_spec=0)["config"]["draft_vocab"])
        trunk = classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))
        self.assertIsNone(self.memory(trunk)["draft_vocab"])

    def test_the_slots_of_the_five_starts_the_engine_logged(self):
        """The engine's log: 5740 of 14336 experts in VRAM (205 of 512 in each of 28 blocks) with bf16 K/V at 33,024 tokens, 4452 (159) with q4_0 at 1,048,576, both without
        drafts, and 4176 of 14848 (144 of 29 blocks) with q4_0 at 1,048,576 and the MTP block, 4292 (148) with a chunk of 256 and 3654 (126) with a chunk of 4096 (the starts of
        run-bench1 and run-night1, 2026-12-18). They were the engine before patch 0005 at the chunk it picked itself, 1024, unless they asked for another: the rows ask for that chunk
        and that engine's 437 KiB a chunk token, since the launcher passes 2048 and counts the engine of 0005 (`before_0005`). The memory of the row gives the same counts, the
        chunk of 4096 within two slots of a block."""
        for options, context, slots, total in (({"strata_nemochonk_kv": "bf16", "strata_nemochonk_spec": 0, **self.before_0005()}, 33024, 5740, 14336),
                                               ({"strata_nemochonk_spec": 0, **self.before_0005()}, 1048576, 4452, 14336), (self.before_0005(), 1048576, 4176, 14848),
                                               (self.before_0005(256), 1048576, 4292, 14848)):
            with self.subTest(options=options, context=context):
                row = self.row(hardware=self.started(), max_context=context, **options)
                self.assertEqual(row["estimate"]["cache_slots"], [slots, total])
                self.assertEqual(row["config"]["max_context"], context)
        row = self.row(hardware=self.started(), max_context=1048576, **self.before_0005(4096))
        self.assertLessEqual(abs(row["estimate"]["cache_slots"][0] - 3654), 2 * 29)
        self.assertEqual(row["estimate"]["cache_slots"][1], 14848)

    def test_the_buffers_of_a_chunk_are_the_line_of_the_engine_of_patch_0005(self):
        """The engine of patch 0005 logged kv+scratch 0.43 GiB and 196 expert slots a layer at --chunk 1024, 0.70 GiB and 192 at 2048 (2026-12-20/21, 1,048,576 tokens, q4_0,
        drafts, elastic at --kv-init 32768: lab/work/bench/f1024-12.log and f2048-12.log, and the arms ncpp1 and ncpp2 of the series read1). The row's buffers grow by what the
        log's did, within its two decimals, and a block loses as many slots, 4."""
        per_token = matrix.constants()["strata_nemochonk_chunk_kib_per_token"]
        self.assertLessEqual(abs((2048 - 1024) * per_token / (1 << 20) - (0.70 - 0.43)), 0.01)  # GiB
        slots = lambda chunk: self.row(hardware=self.started(), max_context=1048576, strata_nemochonk_chunk=chunk)["estimate"]["cache_slots"][0] // 29
        self.assertEqual(slots(1024) - slots(2048), 196 - 192)

    def test_the_row_a_start_through_the_launcher_has(self):
        decision = self.evaluate(self.d, self.hardware(), ALL_BUILT, llama_builds=fixtures.llama_builds())
        self.assertEqual((decision["choice"], decision["basis"]), ("strata-nemochonk", "estimate"))  # llama-next has no estimate
        row = decision["engines"]["strata-nemochonk"]
        self.assertTrue(row["runnable"], row)
        self.assertEqual(gate_codes(row), ["architecture", "nemochonk_geometry", "nemochonk_quant", "vram_fit", "expert_slots", "ram_fit"])
        self.assertEqual(row["config"], {"max_context": 1048576, "kv": "q4_0", "spec": 3, "chunk": 2048, "vram_reserve_mib": 384, "gpu": 0, "draft_vocab": None})  # no list for this tokenizer
        estimate = row["estimate"]
        self.assertEqual((estimate["decode_tok_s"], estimate["prefill_tok_s"], estimate["basis"]), (86.7, 677.0, "estimate"))
        self.assertEqual(estimate["residency"], {"vram": 0.277, "ram": 0.723, "ssd": 0.0})  # 142 of 512 a block at the chunk of 2048, 146 at 1024
        self.assertEqual(estimate["cache_slots"], [142 * 29, 14848])
        self.assertEqual(row["warnings"], [])
        # the context is the model's unless it is asked for less, and a longer one than it was trained for is not given
        self.assertEqual(self.row(max_context=262144)["config"]["max_context"], 262144)
        longer = self.row(max_context=2097152)
        self.assertEqual(longer["config"]["max_context"], 1048576)
        self.assertEqual(warning_params(longer, "context_limited"), {"requested": 2097152, "limit": 1048576, "trained": 1048576})

    def test_the_ram_it_holds_is_every_expert_whichever_are_in_the_card(self):
        for options, held in (({}, 49627004928), ({"strata_nemochonk_spec": 0}, 28 * self.EXPERTS)):
            row = self.row(**options)
            gate_ = next(g for g in row["gates"] if g["code"] == "ram_fit")
            expected = held + 855638016 + GIB // 2  # the experts, token_embd.weight (read into RAM) and the engine's own memory: 0.5 GiB
            self.assertEqual(gate_["params"]["need_gib"], round(expected / GIB, 2))
            self.assertEqual(row["estimate"]["memory"]["ram_gib"], round(expected / GIB, 2))
        self.assertAlmostEqual(28 * self.EXPERTS / GIB, 44.62, delta=0.01)  # the log's "Host RAM experts: 44.62 GiB" and 46.22 with the MTP block's
        self.assertAlmostEqual(29 * self.EXPERTS / GIB, 46.22, delta=0.01)
        # the start through the launcher of 2026-12-19 (drafts on, 1,048,576 tokens): the engine's RssAnon at ready was 47.5 GiB, which is the 46.22 of the
        # experts and the 0.80 of token_embd.weight and 0.48 more; the row says 47.52, and with the 56141 MiB that were available it leaves 7.5 GiB, where
        # MemAvailable fell to 7454 MiB (7.3 GiB). The 2 GiB that were assumed before that start said 49.0 and 5.9 left
        self.assertEqual(self.row()["estimate"]["memory"]["ram_gib"], 47.52)
        row = self.row(hardware=self.hardware(ram_available_mib=56141))
        left = next(g for g in row["gates"] if g["code"] == "ram_fit")["params"]["left_gib"]
        self.assertAlmostEqual(left, 7454 / 1024, delta=0.25)

    def test_less_ram_than_the_floor_is_refused_before_the_engine_is_started(self):
        held = 29 * self.EXPERTS + 855638016 + GIB // 2
        floor = matrix.COST_CONSTANTS["strata_nemochonk_ram_left_gib"][0]
        just_enough = -(-(held + floor * GIB) // self.MIB)
        row = self.row(hardware=self.hardware(ram_available_mib=just_enough))
        self.assertTrue(row["eligible"])
        row = self.row(hardware=self.hardware(ram_available_mib=just_enough - 1))
        self.assertEqual((row["eligible"], row["runnable"], row["supported"]), (False, False, True))  # a fact about this machine
        self.assertEqual(gate_codes(row, ok=False), ["ram_fit"])
        self.assertIn("at least %g GiB must be left" % floor, row["gates"][-1]["message"])
        # the user's floor is a cost constant of his own
        row = self.row(hardware=self.hardware(ram_available_mib=just_enough - 1), constants={"strata_nemochonk_ram_left_gib": floor - 1})
        self.assertTrue(row["eligible"])
        self.assertFalse(self.row(hardware=self.hardware(ram_available_mib=just_enough), constants={"strata_nemochonk_ram_left_gib": floor + 1})["eligible"])
        # an unknown amount of RAM is no failure
        unknown = self.hardware()
        unknown["ram_available_mib"] = None
        self.assertTrue(self.row(hardware=unknown)["eligible"])

    def test_a_card_that_leaves_too_few_slots_gets_a_shorter_context_or_none(self):
        small = self.row(hardware=self.hardware(vram_mib=12 * 1024))
        self.assertTrue(small["eligible"], small)
        self.assertLess(small["config"]["max_context"], 1048576)
        self.assertIn("context_limited", warning_codes(small))
        self.assertGreaterEqual(small["estimate"]["cache_slots"][0] // 29, matrix.COST_CONSTANTS["strata_nemochonk_min_slots"][0])
        tiny = self.row(hardware=self.hardware(vram_mib=6 * 1024))
        self.assertEqual((tiny["eligible"], gate_codes(tiny, ok=False)), (False, ["vram_fit", "expert_slots"]))
        self.assertTrue(tiny["supported"])

    def test_a_card_with_no_room_for_a_slot_gets_a_shorter_context_as_one_with_too_few_does(self):
        # with 13,000 MiB of the card held by another program a layer has 2 slots at 1,048,576 tokens and the context was cut until it had 32; with 13,200 and more it has none, which was
        # taken for a card that is not read: the row kept the whole context and was refused with "0 of 512 experts a layer", on a card that holds 32 of them at a shorter one
        wanted = matrix.COST_CONSTANTS["strata_nemochonk_min_slots"][0]
        whole = []
        for held in (13000, 13200, 13500, 14500):
            hardware = self.hardware(vram_used_mib=held)
            ctx = matrix.Context(hardware, ALL_BUILT, matrix.constants(), 0, {})
            memory = matrix._nc_memory(self.d, ctx)
            whole.append(matrix._nc_slots(memory, ctx, 1048576))
            row = self.row(hardware=hardware)
            context, most = row["config"]["max_context"], max(n for n in range(4096, 1048577, 1024) if matrix._nc_slots(memory, ctx, n) >= wanted)
            self.assertEqual((row["eligible"], gate_codes(row, ok=False), warning_codes(row)), (True, [], ["context_limited"]), held)
            self.assertTrue(0.9 * most - 1024 <= context <= most, (held, context, most))  # the steps of the search are a tenth of the context
        self.assertEqual(whole, [2, 0, 0, 0])
        # a context that was asked for is cut to what the card holds too, and the start is refused with that number (`App.start_plan`)
        asked = self.row(hardware=self.hardware(vram_used_mib=13500), max_context=1048576)
        self.assertEqual(warning_params(asked, "context_limited")["requested"], 1048576)
        self.assertLess(warning_params(asked, "context_limited")["limit"], 369664 + 1)
        # the length the model was trained for is among the parameters only when more than it was asked for: what the card holds is a matter of the memory left now, that length is not
        self.assertNotIn("trained", warning_params(asked, "context_limited"))
        past = self.row(hardware=self.hardware(vram_used_mib=13500), max_context=2097152)
        self.assertEqual(warning_params(past, "context_limited"), {**warning_params(asked, "context_limited"), "requested": 2097152, "trained": 1048576})
        # a card that is not read has no count of slots, which is not a count of 0: nothing is cut
        unread = self.row(hardware=self.hardware(vram_mib=0))
        self.assertEqual((unread["config"]["max_context"], unread["eligible"], unread["gates"][-2]["params"]["slots"]), (1048576, True, None))
        # and one whose room does not hold 32 slots at any context is refused at the shortest
        full = self.row(hardware=self.hardware(vram_used_mib=15500))
        self.assertEqual((full["eligible"], gate_codes(full, ok=False)), (False, ["expert_slots"]))
        self.assertEqual(full["config"]["max_context"], matrix.COST_CONSTANTS["min_context_tokens"][0])

    def test_a_display_on_the_card_takes_the_desktops_reserve(self):
        plain, shown = self.row(), self.row(hardware=self.hardware(display=True))
        self.assertEqual((plain["config"]["vram_reserve_mib"], shown["config"]["vram_reserve_mib"]), (384, 3072))
        self.assertIn("display_on_gpu", warning_codes(shown))
        self.assertLess(shown["estimate"]["cache_slots"][0], plain["estimate"]["cache_slots"][0])

    def test_the_desktops_use_comes_off_the_card_and_the_flag_stays_the_engines_own(self):
        # the engine sizes its slots from the VRAM that is free when it starts (the desktop's is already taken) less its own reserve (--vram-reserve-gb,
        # 384 MiB): with the card read, what the others hold comes off it in the row's arithmetic and the flag passed is not raised for a display.
        # The 12-14 starts of strata-q4 with 3072 passed left 3,238 MiB free beside a desktop of 600 MiB, and 17 % fewer slots (3,904 against 4,718)
        idle = self.row(hardware=self.hardware(vram_used_mib=0))
        held = self.row(hardware=self.hardware(vram_used_mib=800))
        shown = self.row(hardware=self.hardware(vram_used_mib=800, display=True))
        for row in (idle, held, shown):
            self.assertEqual(row["config"]["vram_reserve_mib"], 384)
        slot_set = 29 * self.EXPERTS / 512
        lost = (idle["estimate"]["cache_slots"][0] - held["estimate"]["cache_slots"][0]) / 29
        self.assertAlmostEqual(lost, 800 * self.MIB / slot_set, delta=1.0)  # 8.7 slots of each block: the desktop's 800 MiB
        self.assertEqual(shown["estimate"]["cache_slots"], held["estimate"]["cache_slots"])  # the connector is not asked
        self.assertIn("display_on_gpu", warning_codes(shown))
        self.assertNotIn("display_on_gpu", warning_codes(held))
        # the floor stands when the card cannot be read: test_a_display_on_the_card_takes_the_desktops_reserve

    def test_the_chunk_is_counted_into_the_buffers(self):
        base, big = self.row(), self.row(strata_nemochonk_chunk=4096)
        self.assertEqual((base["config"]["chunk"], big["config"]["chunk"]), (2048, 4096))
        self.assertLess(big["estimate"]["cache_slots"][0], base["estimate"]["cache_slots"][0])
        self.assertEqual(warning_codes(big), ["chunk_not_measured"])
        self.assertEqual(warning_codes(base), [])

    def test_a_chunk_whose_buffers_the_engine_of_patch_0005_did_not_log_is_said(self):
        """The engine of patch 0005 was started at 1024 and 2048 (its logs give its buffers: lab/work/bench/f1024-12.log and f2048-12.log): the row warns for any other chunk,
        whose buffers are counted on the line of those two."""
        self.assertEqual(warning_codes(self.row(strata_nemochonk_chunk=1024)), [])
        for chunk in (256, 4096):
            with self.subTest(chunk=chunk):
                row = self.row(strata_nemochonk_chunk=chunk)
                self.assertEqual(warning_params(row, "chunk_not_measured"), {"chunk": chunk, "measured": [1024, 2048]})
                self.assertIn("1024 and 2048", next(w["message"] for w in row["warnings"] if w["code"] == "chunk_not_measured"))

    def test_drafts_are_on_when_the_file_has_the_block_and_the_row_says_why_when_they_are_not(self):
        self.assertEqual(self.row()["config"]["spec"], 3)
        self.assertEqual(self.row(strata_nemochonk_spec=5)["config"]["spec"], 5)
        off = self.row(strata_nemochonk_spec=0)
        self.assertEqual((off["config"]["spec"], off["estimate"]["decode_tok_s"]), (0, 72.5))
        self.assertEqual(warning_codes(off), ["drafts_off"])
        trunk = classify.classify(fixtures.nemochonk_gguf(self.dir, name="trunk.gguf", mtp=False))
        trunk["bytes"] = {**trunk["bytes"], "weights": 55163271584 - 1799990016, "experts": 28 * self.EXPERTS, "token_embd": 855638016,
                          "experts_by_layer": [self.EXPERTS if block in fixtures.NEMOCHONK_EXPERTS and block < 40 else 0 for block in range(38)]}
        trunk["quant"] = {**trunk["quant"], "dense_formats": dict(self.DENSE)}
        no_block = self.row(trunk)
        self.assertEqual((no_block["config"]["spec"], no_block["estimate"]["decode_tok_s"]), (0, 72.5))
        self.assertEqual(warning_codes(no_block), ["no_mtp_block"])
        self.assertEqual(self.row(trunk, strata_nemochonk_spec=3)["config"]["spec"], 0)  # drafts are asked for and the file has no block for them

    def test_the_kv_type_changes_what_the_cache_costs(self):
        slots = {kv: self.row(strata_nemochonk_kv=kv, max_context=262144)["estimate"]["cache_slots"][0] for kv in ("bf16", "q8_0", "q4_0")}
        self.assertLess(slots["bf16"], slots["q8_0"])
        self.assertLess(slots["q8_0"], slots["q4_0"])
        # 9 attention layers (the MTP block's too) of K, V (kv_row) and the indexer's bf16 key (256 bytes), and the score rows (32 x 4 bytes)
        memory = matrix._nc_memory(self.d, matrix.Context(self.hardware(), {}, matrix.constants(), 0, {}))
        self.assertEqual(memory["kv_per_token"], 9 * (2 * 144 + 256) + 128)

    def test_the_dense_tensors_of_the_card_leave_out_token_embd_and_count_the_blocks_own_when_drafts_are_on(self):
        memory = matrix._nc_memory(self.d, matrix.Context(self.hardware(), {}, matrix.constants(), 0, {"strata_nemochonk_spec": 0}))
        self.assertEqual(memory["dense"], sum(self.DENSE.values()) - 855638016 - (1799990016 - self.EXPERTS))
        self.assertEqual(memory["mtp_dense"], 0)
        with_mtp = matrix._nc_memory(self.d, matrix.Context(self.hardware(), {}, matrix.constants(), 0, {}))
        self.assertEqual((with_mtp["dense"], with_mtp["mtp_dense"]), (memory["dense"], 1799990016 - self.EXPERTS))
        # an MXFP4 dense tensor is expanded to bf16 by the loader (nc_engine.cu:1620)
        expanded = self.heretic()
        expanded["quant"]["dense_formats"] = {**self.DENSE, "MXFP4": 17 * 1000}
        memory = matrix._nc_memory(expanded, matrix.Context(self.hardware(), {}, matrix.constants(), 0, {"strata_nemochonk_spec": 0}))
        self.assertEqual(memory["dense"], sum(self.DENSE.values()) + 17000 - 855638016 - (1799990016 - self.EXPERTS) + int(17000 * (64 / 17 - 1)))

    def test_the_models_the_engine_reads(self):
        for name, mutate, code in (
                ("a head_count_kv that is one number", lambda d: d["params"].update(kv_heads_by_layer=None), "nemochonk_geometry"),
                ("a convolution of another width", lambda d: d["params"].update(ssm_conv_kernel=3), "nemochonk_geometry"),
                ("two MTP blocks", lambda d: d["params"].update(nextn_predict_layers=2), "nemochonk_geometry"),
                ("a key length that is no multiple of 32", lambda d: d["params"].update(head_dim=250), "nemochonk_geometry"),
                ("no output matrix", lambda d: d.update(output_tied=True), "nemochonk_geometry"),
                ("a type the loader does not map", lambda d: d["quant"]["formats"].update(Q8_1=100), "nemochonk_quant"),
                ("experts in two families", lambda d: d.update(experts_by_layer=[["MXFP4", "Q4_K"] if pair[0] else pair for pair in d["experts_by_layer"]]), "nemochonk_quant")):
            with self.subTest(name):
                d = self.heretic()
                mutate(d)
                row = self.row(d)
                self.assertEqual((row["supported"], row["eligible"], gate_codes(row, ok=False)), (False, False, [code]))
                self.assertEqual((row["config"], row["estimate"]), ({}, None))
        # two k-quants are an expert pair the loader takes, and so are the engine's own MXFP4
        d = self.heretic()
        d["experts_by_layer"] = [["Q4_K", "Q6_K"] if pair[0] else pair for pair in d["experts_by_layer"]]
        d["quant"]["formats"] = {**self.DENSE, "Q4_K": 1, "Q6_K": 1}
        self.assertTrue(self.row(d)["supported"])

    def test_no_other_model_gets_a_row(self):
        """The architecture gate stands alone for every file that is not nemochonk, and they decide as they did without the engine."""
        qwen4 = classify.classify(fixtures.qwen4_gguf(self.dir))
        for descriptor in (classify.classify(fixtures.dense_gguf(self.dir)), qwen4):
            decision = self.evaluate(descriptor, self.hardware(), ALL_BUILT, llama_builds=fixtures.llama_builds(frozenset({"llama", "qwen4exp"}), frozenset({"llama", "qwen4exp", "nemochonk"})))
            row = decision["engines"]["strata-nemochonk"]
            self.assertEqual((gate_codes(row), row["supported"], row["eligible"], row["config"], row["estimate"]), (["architecture"], False, False, {}, None))
            others = {name: ev for name, ev in matrix.ENGINES.items() if name != "strata-nemochonk"}
            without = matrix.evaluate(descriptor, self.hardware(), ALL_BUILT, options={"llama_builds": fixtures.llama_builds(frozenset({"llama", "qwen4exp"}), frozenset({"llama", "qwen4exp", "nemochonk"}))},
                                      engines=others)
            self.assertEqual({k: v for k, v in decision["engines"].items() if k != "strata-nemochonk"}, without["engines"])
            self.assertEqual((decision["choice"], decision["basis"]), (without["choice"], without["basis"]))

    def test_the_old_pair_does_not_read_nemochonk_and_the_engine_is_chosen_over_the_second_pair(self):
        decision = self.evaluate(self.d, self.hardware(), ALL_BUILT, llama_builds=fixtures.llama_builds())
        self.assertEqual({name: decision["engines"][name]["eligible"] for name in ("llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip")},
                         {"llama-vulkan": False, "llama-hip": False, "llama-next-vulkan": True, "llama-next-hip": True})
        self.assertEqual(decision["choice"], "strata-nemochonk")
        self.assertEqual(decision["calibration"], {"needed": True, "pending": ["strata-nemochonk", "llama-next-vulkan", "llama-next-hip"]})
        # without a build of it the second pair is what runs; a start that fails when the launcher measured it is no choice
        decision = self.evaluate(self.d, self.hardware(), {**ALL_BUILT, "strata-nemochonk": False}, llama_builds=fixtures.llama_builds())
        self.assertIn("llama-next", decision["choice"])
        self.assertIn("engine_not_built", warning_codes(decision["engines"]["strata-nemochonk"]))
        self.assertIn("scripts/build-strata-nemochonk.sh", next(w["message"] for w in decision["engines"]["strata-nemochonk"]["warnings"] if w["code"] == "engine_not_built"))
        failed = self.evaluate(self.d, self.hardware(), ALL_BUILT, llama_builds=fixtures.llama_builds(), calibration_failures={"strata-nemochonk": "the card hung"})
        self.assertIn("llama-next", failed["choice"])

    def test_a_calibration_decides_between_the_two(self):
        db = benchdb.BenchDB(self.dir)
        key = hardware_key(self.hardware(), 0)
        for clock, (engine, median) in enumerate((("strata-nemochonk", 40.0), ("llama-next-hip", 55.0), ("llama-next-vulkan", 30.0)), 1):
            db.add({"id": engine, "created_at": clock, "model_id": self.d["id"], "engine": engine, "hardware_key": key, "suite": "quick",
                    "summary": {"decode_tok_s": {"median": median, "p10": median, "p90": median, "n": 3}}})
        decision = matrix.evaluate(self.d, self.hardware(), ALL_BUILT, db, options={"llama_builds": fixtures.llama_builds()})
        self.assertEqual((decision["choice"], decision["basis"]), ("llama-next-hip", "measured"))
        self.assertEqual(decision["calibration"], {"needed": False, "pending": []})


class NanoOnItsRealBytesTest(MatrixTest):
    """Mistral 5 Nano's llama.cpp rows on the byte counts of the real Heretic MXFP4 file (28 trunk blocks of 1,711,276,032 bytes of experts, two tensors of one size in
    each, the MTP block's one more, 512 experts) at 1,048,576 tokens on the 24,560 MiB card: the starts of 2026-12-18 are the measurements behind the terms."""

    MIB = 1 << 20
    EXPERTS = StrataNemochonkRowTest.EXPERTS
    DENSE = StrataNemochonkRowTest.DENSE
    NEW, HIP = "llama-next-vulkan", "llama-next-hip"
    Q4_0 = 18 / 32

    def setUp(self):
        super().setUp()
        d = classify.classify(fixtures.nemochonk_gguf(self.dir))
        d["bytes"] = {**d["bytes"], "weights": 55163271584, "experts": 49627004928, "mtp": 1799990016, "token_embd": 855638016,
                      "experts_by_layer": [self.EXPERTS if block in fixtures.NEMOCHONK_EXPERTS else 0 for block in range(41)],
                      "expert_largest_by_layer": [self.EXPERTS // 2 if block in fixtures.NEMOCHONK_EXPERTS else 0 for block in range(41)]}
        d["quant"] = {**d["quant"], "formats": {**self.DENSE, "MXFP4": 49627004928}, "dense_formats": dict(self.DENSE)}
        self.d = d

    def row(self, flavour=HIP, ram_available_mib=56 * 1024, used=None, **options):
        hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=ram_available_mib, vram_used_mib=used)
        options = {"llama_builds": fixtures.llama_builds(cache=True), "llama_kv_bytes": {self.NEW: self.Q4_0, self.HIP: self.Q4_0}, "max_context": 1048576, **options}
        return matrix.evaluate(self.d, hardware, {name: True for name in matrix.ENGINES}, options=options, engines={flavour: matrix.ENGINES[flavour]})["engines"][flavour]

    def cache_terms(self, row):
        return next(w for w in row["warnings"] if w["code"] == "expert_cache")["params"]

    # ---------------------------------------------------------------- the card

    def test_the_cache_the_plan_gives_is_under_what_the_starts_that_held_took(self):
        # llama-next-hip, 1M, MTP 1, the experts pinned: 9,200 MiB of cache held a 9,267-token prompt at 23,745 MiB of the card (815 MiB free) and 10,200
        # died on it. The plan keeps 1,024 MiB free beside the terms it counts (the HIP runtime's 965 and the recurrent state among them), so its cache
        # is the first of those starts' minus what it keeps: about 8.8 GiB at the draft's 32 rows, where it had been 5.6 GiB (the draft's 512 rows and
        # 2.0 GiB of terms that the engine did not take)
        row = self.row(self.HIP, used=27)
        terms = self.cache_terms(row)
        self.assertEqual((row["config"]["cpu_moe_layers"], row["config"]["draft_ubatch"], row["config"]["load_mode"]), (38, 32, "none"))
        self.assertEqual(terms["cache_mib"], 7616)  # with `llama_cache_desktop_mib` (1216) read off the card: the desktop's 27 MiB and the 384 of margin are 411, which the plan does not follow
        self.assertLess(terms["cache_mib"], 9200)  # a cache that the card held with 815 MiB free, beside the plan's 1024
        self.assertGreater(terms["cache_mib"], 7000)  # which the plan used to put at 5568; the start with 8000 held it at 53 MiB free and ran 50.8 tok/s, 51.1 with 9,200
        unread = self.row(self.HIP)
        self.assertEqual(self.cache_terms(unread)["cache_mib"], 8832)
        # the draft's own 512 rows, which the start at 8000 MiB had, leave 6.9 GiB: 1920 MiB of the draft's rows
        self.assertEqual(self.cache_terms(self.row(self.HIP, llama_draft_ubatch=512))["cache_mib"], 6912)

    def test_engine_vram_of_a_plan_with_an_expert_cache_is_none(self):
        # the cache takes the room that is left: the sum would be the card's size whatever the terms are, and predict nothing
        cached = self.row(self.HIP, used=27)
        self.assertGreater(cached["config"]["moe_cache_mib"], 0)
        self.assertIsNone(cached["engine_vram"])
        self.assertIsNone(self.row(self.HIP, used=27, llama_cache_mib=2048)["engine_vram"])  # nor for a size that was asked for
        # with no cache the experts of whole layers stay on the host, and what the engine holds is the rest: the fewest layers whose experts make it fit the card beside the
        # 512 MiB of the runtime reserve, so the experts of one layer more on the card do not
        whole = self.row(self.HIP, llama_cache_mib=0)
        self.assertNotIn("moe_cache_mib", whole["config"])
        self.assertNotIn("context_limited", warning_codes(whole))
        found, card = whole["engine_vram"], (24560 - 512) * self.MIB
        self.assertEqual((found["context"], found["context_bytes_per_token"]), (1048576, 7040.0))  # 9 x 360 of K/V, 512 x 6 + 300 of the target's buffers and 32 x 4 + 300 of the draft's
        self.assertLessEqual(found["vram_bytes"], card)
        self.assertGreater(found["vram_bytes"] + self.EXPERTS, card)

    def test_a_start_option_ubatch_is_planned_as_asked(self):
        # -ub 1024 read prompts 43 % faster (405 to 581 tok/s) with a 6,200 MiB cache, and takes 3 GiB more of the card at this context (6 bytes a
        # row of the target's scores and mask): the cache is that much smaller, and the row passes the -ub
        default = self.row(self.HIP)
        asked = self.row(self.HIP, llama_ubatch=1024)
        self.assertIsNone(default["config"]["ubatch"])
        self.assertEqual(asked["config"]["ubatch"], 1024)
        gap = default["config"]["moe_cache_mib"] - asked["config"]["moe_cache_mib"]
        self.assertAlmostEqual(gap, 512 * 6, delta=64)  # 512 more rows of 6 bytes for each of 1,048,576 tokens: 3072 MiB
        self.assertEqual(asked["config"]["moe_cache_mib"], 5760)  # the exploration held 6,200 here with 624 MiB free: the plan keeps 1,024
        self.assertEqual(asked["config"]["draft_ubatch"], 32)
        # a micro-batch of 2048 asks one buffer of 12 GiB, which the plan has no card for: the experts go to RAM whole and the context is what is left
        huge = self.row(self.HIP, llama_ubatch=2048)
        self.assertNotIn("moe_cache_mib", huge["config"])
        # the adapter's request carries it
        adapter = LlamaAdapter(self.HIP, "/bin/llama-server", moe_cache=True, patched=False)
        self.assertEqual(adapter.plan_request({"ubatch": 1024, "max_context": 4096}), {"ubatch": 1024})

    def test_the_pairs_of_the_ub_cache_knob_are_judged_by_the_plan_on_the_real_bytes(self):
        # overgear's knob `ub_cache` asks for -ub 1024 with 2048 MiB less cache and -ub 2048 with 6144 less, from the indexer's 4 bytes of scores for each cached token and row of
        # the batch. The terms fitted to the starts of 2026-12-18 are 6 bytes on HIP (scores and mask): -ub 1024 takes 3072 MiB at this context, -ub 2048 takes 9216. The matrix
        # decides it at plan time now, where `knobs.placement_problem` could only say the arm carried its own estimate and a start that is short fails: both pairs are short here
        cache = self.row(self.HIP, used=27)["config"]["moe_cache_mib"]
        self.assertEqual(cache, 7616)
        for ubatch, gives, over in ((1024, 2048, 1023), (2048, 6144, 3071)):
            row = self.row(self.HIP, used=27, llama_ubatch=ubatch, llama_cache_mib=cache - gives)
            tight = [w for w in row["warnings"] if w["code"] == "expert_cache_tight"]
            self.assertEqual(len(tight), 1, ubatch)
            self.assertIn("is %d MiB over what the plan leaves" % over, tight[0]["message"])
        paid = self.row(self.HIP, used=27, llama_ubatch=1024, llama_cache_mib=cache - 3072)  # what the larger batch takes: it passes, with the margin left
        self.assertNotIn("expert_cache_tight", warning_codes(paid))
        self.assertEqual((paid["config"]["ubatch"], paid["config"]["moe_cache_mib"]), (1024, 4544))

    def test_a_vulkan_buffer_holds_a_bank_of_the_cache_no_larger_than_its_limit(self):
        # llama-next-vulkan with --moe-cache-mib 9000 did not start: one bank for each of the block's two expert tensors, 4,500 MiB each, and the device's
        # buffers are 4 GiB at most ("Requested buffer size exceeds device buffer size limit", 4,717,707,264 bytes). The plan stays under it
        costs = matrix.constants()
        served = [self.EXPERTS] * 28
        self.assertEqual(matrix._llama_cache_buffer_cap(self.d, costs, served, 512, 0), 8188)  # 2,569 slots of 3,342,336 bytes: banks of 4,094 MiB
        vulkan = self.row(self.NEW)
        self.assertEqual(vulkan["config"]["moe_cache_mib"], 8128)  # the largest step of 64 MiB under it: banks of 4,064 MiB
        self.assertEqual(self.cache_terms(vulkan)["buffer_cap_mib"], 8188)
        free = self.cache_terms(vulkan)["free_mib"]
        self.assertGreater(free, 9000)  # the card had room for the 9,000 MiB that failed: the buffer's limit is what binds
        # the HIP build has no such limit
        self.assertIsNone(self.cache_terms(self.row(self.HIP))["buffer_cap_mib"])
        # asked for 9,000: the row keeps it and says that the start fails; 8,000 is fine
        asked = self.row(self.NEW, llama_cache_mib=9000)
        self.assertEqual(asked["config"]["moe_cache_mib"], 9000)
        message = next(w["message"] for w in asked["warnings"] if w["code"] == "expert_cache_tight")
        self.assertIn("over the 8188 MiB that a Vulkan buffer lets it take", message)
        self.assertIn("Requested buffer size exceeds device buffer size limit", message)
        self.assertNotIn("expert_cache_tight", warning_codes(self.row(self.NEW, llama_cache_mib=8000)))
        # the limit is a constant of the machine's: a larger one lifts the cap and the card's room is the bound
        lifted = self.row(self.NEW, constants={"llama_vulkan_max_buffer_mib": 8192})
        self.assertGreater(lifted["config"]["moe_cache_mib"], 9000)
        # a descriptor made before the largest tensor of a block was read counts the block as one tensor: the cautious reading, half the cache
        old = {**self.d, "bytes": {k: v for k, v in self.d["bytes"].items() if k != "expert_largest_by_layer"}}
        self.assertEqual(matrix._llama_cache_buffer_cap(old, costs, served, 512, 0), 4092)

    # ---------------------------------------------------------------- the RAM

    def pinned_gate(self, row):
        return next(g for g in row["gates"] if g["code"] == "memory")

    def test_the_prompt_cache_is_the_pinned_plans_own_size_unless_the_floor_leaves_less_and_it_is_counted(self):
        # llama-server's prompt cache is host RAM that no flag capped: 8192 MiB by default, the oldest entry going only when it is full (a Nano start
        # reached it after 72 requests). With the experts pinned and 6 GiB left, 36 entries pass the RAM: the launcher caps it with -cram, and the row counts it.
        # The cap is `llama_pinned_prompt_cache_mib` (512: three of Nano's 165 MiB entries) whenever the RAM leaves that much above `llama_cache_ram_left_gib`,
        # so that the plan is the same one while MemAvailable moves by what the machine's other programs move it; it is what the RAM leaves only when that is less
        base = 29 * self.EXPERTS - self.EXPERTS  # the 28 trunk blocks' experts that stay in RAM
        memory = matrix._llama_memory(self.d, matrix.Context(fixtures.fake_hardware(), {}, matrix.constants(), 0, {"llama_builds": fixtures.llama_builds(cache=True)}), self.HIP)
        held = base + memory["embd_on_host"] + memory["ram_tables"] + memory["checkpoints"] + int(1.1 * GIB)
        floor = 5 * GIB
        for spare_mib, prompt in ((10000, 512), (5000, 512), (1000, 512), (512, 512), (300, 256), (63, 0)):  # RAM above held + floor, in MiB; the cache is a multiple of 64
            available = -(-(held + floor) // self.MIB) + spare_mib
            row = self.row(self.HIP, ram_available_mib=available)
            gate = self.pinned_gate(row)
            self.assertEqual((row["config"]["load_mode"], gate["ok"], gate["params"]["prompt_cache_mib"]), ("none", True, prompt), spare_mib)
            self.assertGreaterEqual(gate["params"]["left_gib"], 5.0, spare_mib)  # with the prompt cache counted, the RAM left is at least the floor
            self.assertEqual(row["config"].get("prompt_cache_mib"), prompt, spare_mib)  # a flag: it is not llama-server's own 8192
            self.assertIn("-cram %d" % prompt, gate["message"])
        # the RAM that leaves the floor only without the cache is pinned all the same, with none: the cache is what gives
        row = self.row(self.HIP, ram_available_mib=-(-(held + floor) // self.MIB) + 1)
        self.assertEqual((row["config"]["load_mode"], row["config"]["prompt_cache_mib"]), ("none", 0))
        # a MiB under it the pinned mode does not hold: the mapped file, whose gate counts the prompt cache as the host weights' room (a flag-less 8192)
        row = self.row(self.HIP, ram_available_mib=-(-(held + floor) // self.MIB) - 1)
        self.assertEqual(row["config"]["load_mode"], "mmap")
        self.assertNotIn("prompt_cache_mib", row["config"])
        self.assertEqual(self.pinned_gate(row)["params"]["prompt_cache_mib"], 8192)

    def test_the_plan_of_a_start_is_one_plan_while_the_readings_move_by_what_a_desktop_moves_them(self):
        """Review of the merged tree, I4: the cache followed what the other clients of the card held at that moment and the prompt cache followed MemAvailable, so the two base arms
        of one series started with different caches (421 to 817 MiB of the compositor, 2026-12-08 to 12-14) and adopt refused on the difference. The plan reserves the larger of
        what the card holds now and `llama_cache_desktop_mib` for the cache (so a desktop's own movement does not move it) and sizes the pinned prompt cache to `llama_pinned_prompt_cache_mib`
        unless the RAM leaves less."""
        for flavour in (self.HIP, self.NEW):
            with self.subTest(flavour):
                plans = {used: self.row(flavour, used=used) for used in (27, 421, 600, 787, 832)}
                for used, row in plans.items():
                    self.assertEqual(row["config"], plans[27]["config"], used)  # the whole config: the cache, the share, the threads, the load mode, the prompt cache
                    self.assertEqual(row["eligible"], plans[27]["eligible"], used)
                rams = {ram: self.row(flavour, ram_available_mib=ram) for ram in (56800, 57344, 57900, 58500)}
                for ram, row in rams.items():
                    self.assertEqual(row["config"], rams[57344]["config"], ram)
                    self.assertEqual(row["config"]["prompt_cache_mib"], 512, ram)
        # a client that holds more than the allowance is a real change: the cache gives up the room
        quiet = self.row(self.HIP, used=27)["config"]["moe_cache_mib"]
        crowded = self.row(self.HIP, used=2000)["config"]["moe_cache_mib"]
        self.assertLess(crowded, quiet)
        self.assertGreaterEqual(quiet - crowded, 2000 - 832 - 64)  # the card's use beyond the 832 that the allowance holds, to a step of 64 MiB
        # what the readings do not cover is as it was: a card that cannot be read is not given the allowance
        self.assertEqual(self.cache_terms(self.row(self.HIP))["cache_mib"], 8832)

    def test_a_prompt_cache_that_is_asked_for_is_what_the_row_counts(self):
        base = 28 * self.EXPERTS
        memory = matrix._llama_memory(self.d, matrix.Context(fixtures.fake_hardware(), {}, matrix.constants(), 0, {"llama_builds": fixtures.llama_builds(cache=True)}), self.HIP)
        held = base + memory["embd_on_host"] + memory["ram_tables"] + memory["checkpoints"] + int(1.1 * GIB)
        available = -(-(held + 5 * GIB) // self.MIB) + 3000
        # none: overgear's runs of distinct prompts never hit the cache and ask for 0
        row = self.row(self.HIP, ram_available_mib=available, llama_prompt_cache_mib=0)
        self.assertEqual((row["config"]["prompt_cache_mib"], self.pinned_gate(row)["params"]["prompt_cache_mib"]), (0, 0))
        # more than the RAM allows: counted, so the pinned mode does not hold and the gate says it was not the floor's doing alone
        row = self.row(self.HIP, ram_available_mib=available, llama_prompt_cache_mib=8192, llama_load_mode="none")
        gate = self.pinned_gate(row)
        self.assertEqual((gate["ok"], gate["params"]["prompt_cache_mib"]), (False, 8192))
        self.assertFalse(row["eligible"])
        row = self.row(self.HIP, ram_available_mib=available, llama_prompt_cache_mib=8192)  # not forced: the mapped file
        self.assertEqual(row["config"]["load_mode"], "mmap")
        # with the RAM of 3 GiB over the floor, the plan's cache is the pinned size (512 MiB), and 2.9 GiB of cache is the most that the RAM leaves
        self.assertEqual(self.row(self.HIP, ram_available_mib=available)["config"]["prompt_cache_mib"], 512)
        self.assertEqual(self.row(self.HIP, ram_available_mib=available, constants={"llama_pinned_prompt_cache_mib": 4096})["config"]["prompt_cache_mib"], 2944)
        # the pinned size is the constant's, at most llama-server's own: the user may set both
        self.assertEqual(self.row(self.HIP, ram_available_mib=available, constants={"llama_pinned_prompt_cache_mib": 4096, "llama_prompt_cache_mib": 1024})["config"]["prompt_cache_mib"], 1024)


class ChoiceTest(MatrixTest):
    """The matrix is general: with several eligible engines, measurements decide, else estimates."""

    def setUp(self):
        super().setUp()
        self.descriptor = self.dense()
        self.hardware = fixtures.fake_hardware()
        self.db = benchdb.BenchDB(self.dir)

    def decide(self, engines):
        return matrix.evaluate(self.descriptor, self.hardware, BUILT, self.db, engines=engines)

    def record(self, engine, median, key=None):
        self.clock = getattr(self, "clock", 0) + 1  # each record newer than the previous one
        self.db.add({"id": engine + str(median), "created_at": self.clock, "model_id": self.descriptor["id"],
                     "engine": engine, "hardware_key": key or hardware_key(self.hardware, 0), "suite": "quick",
                     "summary": {"decode_tok_s": {"median": median, "p10": median, "p90": median, "n": 3}}})

    def test_estimate_decides_without_measurements(self):
        decision = self.decide({"a": fake_engine(10.0), "b": fake_engine(30.0)})
        self.assertEqual((decision["choice"], decision["basis"]), ("b", "estimate"))
        self.assertEqual(decision["reason"]["code"], "estimate_faster")

    def test_measured_overrides_estimate(self):
        self.record("a", 50.0)
        self.record("b", 20.0)
        decision = self.decide({"a": fake_engine(10.0), "b": fake_engine(30.0)})
        self.assertEqual((decision["choice"], decision["basis"]), ("a", "measured"))
        self.assertEqual(decision["engines"]["a"]["measured"]["decode_tok_s"]["median"], 50.0)

    def test_newest_record_is_used(self):
        self.record("a", 25.0)
        self.record("a", 15.0)  # measured again after a change: the earlier, faster record no longer counts
        self.record("b", 20.0)
        decision = self.decide({"a": fake_engine(10.0), "b": fake_engine(30.0)})
        self.assertEqual(decision["choice"], "b")
        self.assertEqual(decision["engines"]["a"]["measured"]["decode_tok_s"]["median"], 15.0)

    def test_partial_measurement_falls_back_to_estimates(self):
        self.record("a", 50.0)
        decision = self.decide({"a": fake_engine(10.0), "b": fake_engine(30.0)})
        self.assertEqual((decision["choice"], decision["basis"]), ("b", "estimate"))
        self.assertIsNotNone(decision["engines"]["a"]["measured"])

    def test_other_machine_does_not_count(self):
        self.record("a", 50.0, key="other|gfx1100|24560 MiB|64 GiB")
        self.record("b", 20.0, key="other|gfx1100|24560 MiB|64 GiB")
        decision = self.decide({"a": fake_engine(10.0), "b": fake_engine(30.0)})
        self.assertEqual(decision["basis"], "estimate")
        self.assertIsNone(decision["engines"]["a"]["measured"])

    def test_runnable_engines_are_preferred(self):
        decision = self.decide({"a": fake_engine(10.0), "b": fake_engine(30.0, runnable=False)})
        self.assertEqual(decision["choice"], "a")

    def test_real_engine_measured_record_is_attached(self):
        self.record("llama-vulkan", 42.0)
        self.record("llama-hip", 30.0)
        decision = matrix.evaluate(self.descriptor, self.hardware, ALL_BUILT, self.db,
                                   options={"llama_builds": fixtures.llama_builds()})  # the second pair defers to the first for `llama`
        self.assertEqual((decision["choice"], decision["basis"]), ("llama-vulkan", "measured"))
        self.assertEqual(decision["engines"]["llama-hip"]["measured"]["decode_tok_s"]["median"], 30.0)
        self.assertIsNone(decision["engines"]["strata"]["measured"])  # not eligible: nothing to attach

    def test_constants_table_documents_every_constant(self):
        table = matrix.constants_table()
        self.assertEqual({row["name"] for row in table}, set(matrix.COST_CONSTANTS))
        self.assertTrue(all(row["basis"] and row["unit"] for row in table))


if __name__ == "__main__":
    unittest.main()
