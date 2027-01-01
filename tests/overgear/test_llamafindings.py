"""Tests of `llamafindings`: the parts, the floors and the findings of a llama.cpp profile.

The profiles are real ones of December 2026, cut small (fixtures/vk-profiles.json: `overgear.profile.report` on copies of three campaigns, with the six largest entries of each decode graph): `dense`, a 4B
model in Q8_0 that the card holds whole and that has no drafter; `mtp`, the same architecture with its MTP head, one draft a step; `moe`, a model of 27 layers of 160 experts, 16 of them used, whole on the card.
The bytes of `dense` are the header's of the real file; the files of the other two are gone, so theirs are made from the byte counts that their intakes kept (the weights by type, the experts). The profile
of a model with experts in RAM is made from the real blocks of `test_profile.nano_log`, with the bytes of that model's header (nc-groups.json) and a start that the test writes. The machine's figures are
those of `test_findings` (the card's bandwidth and the RAM's are real ones, the matrix rate is made up).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

from firemine import matrix
from firemine.engines import llama
from overgear import changes, cookbook, counters, findings, flags as flags_module, fsio, knobs, llamafindings, machine, profile
from tests.launcher import fixtures

from .test_counters import FIVE, FOUR, LOGGER, MEASURED, THREE, TWO, measured, start_of
from .test_findings import GROUPS as NC_GROUPS, MACHINE, FindingsCampaignBase, fixture, fixture_json, ids, one
from .test_profile import DRAFTS, nano_log

REAL = fixture_json("vk-profiles.json")
# The profile of Muse Glimmer 1.5 30B Q4_K_M at 1,048,576 tokens (llama-vulkan, K/V in q4_0, a DFlash2 drafter with 5 drafts) of 2026-12-22, its graphs read again from the arm's log by the code of 2026-12-29, and what the machine measured then.
MUSE = fixture_json("vk-muse.json")
MUSE_MACHINE = {**MACHINE, "vram_read_gbps": 811.0, "matrix_tflops": 64.9}
ENGINE = "llama-vulkan"


def made(name: str, **llama) -> dict:
    """A copy of one of the real profiles, `{"profile", "intake", "groups"}`, with keys of its section replaced."""
    found = copy.deepcopy(REAL[name])
    found["profile"]["llama"].update(llama)
    return found


def split(cpu_layers: int = 20, **options) -> dict:
    """The profile of a model with the experts of its first `cpu_layers` layers in RAM: the steps of `nano_log` (24 graphs of the card each), whose wall time is the one of the engine's log."""
    blocks = profile.parse_vk_blocks(nano_log(DRAFTS))
    section = profile.vk_summary(blocks, [], profile.step_wall("llama-next-vulkan", fixture("nano-vk-server.log"), {}))
    section.update(graphs=None, start={"options": {"max_context": 1048576, "drafter": "mtp", "spec": 1, "cpu_moe_layers": cpu_layers, **options}, "flags": {"-ctk": "q4_0"}, "env": {}, "ubatch": 512, "threads": 16},
                   workloads={"u2": {"requests": 10, "steps": 1600, "tokens": 1.6, "drafts": 0.9, "accepted": 0.65}}, prompts={"u2": {"max": 90, "requests": 10}}, read=None,
                   memory={"vram_before": 0, "vram_ready": 20 << 30, "gtt_ready": 0, "mem_available_min": 8 << 30}, drafters={"mtp": True, "dflash2": None})
    return {"profile": {"arm": "base", "engine": "llama-next-vulkan", "llama": section, "speed_note": ""}, "groups": NC_GROUPS,
            "intake": {"slug": "split", "model": {"id": "split", "path": "/models/split.gguf", "arch": "a", "moe": True, "mtp": True, "layers": 41, "quant": {}}, "sizes": {"vram_bytes": 24 << 30}}}


def reader(found: dict, machine_facts: dict = MACHINE, flags: dict | None = None):
    return findings.reader(found["profile"], machine_facts, found["intake"], found["groups"], flags=flags)


def parts(found: dict, machine_facts: dict = MACHINE) -> dict:
    return {each["part"]: each for each in findings.parts(found["profile"], machine_facts, found["intake"], found["groups"])}


def ask(found: dict, machine_facts: dict = MACHINE, flags: dict | None = None, notes: list | None = None, drafting: dict | None = None, steps: str | None = None, cache_room: int | None = None) -> list:
    return findings.ask(found["profile"], machine_facts, found["intake"], found["groups"], flags, notes=notes, drafting=drafting, steps=steps, cache_room=cache_room)


def cures(found: dict) -> list:
    return [(cure["kind"], " ".join(changes.words(cure)) if cure["kind"] == "arm" else os.path.basename(cure["patch"])[:4] if cure["kind"] == "port" else cure.get("family") or cure.get("says")) for cure in found["cures"]]


class TableTest(unittest.TestCase):
    def test_the_vulkan_builds_have_one_table(self):
        first = findings.load_table("llama-vulkan")
        self.assertEqual(first["engine"], "llama-vulkan")
        for engine in ("llama-next-vulkan", "llama-fm-vulkan"):
            other = findings.load_table(engine)
            self.assertEqual((other["engine"], other["reader"]), (engine, "llama"))
            self.assertEqual(other["findings"], first["findings"])
        self.assertEqual(findings.load_table("llama-hip")["reader"], "plain")  # the HIP builds have no logger

    def test_every_arm_says_its_class_and_none_changes_an_answer_on_purpose_or_what_the_campaign_fixes(self):
        table = findings.load_table(ENGINE)
        self.assertEqual([each["id"] for each in table["findings"]], ["matrix-products", "product-entry", "expert-products", "deep-attention", "small-operations", "draft-head", "no-drafter", "few-accepted", "short-drafts", "off-the-card", "cpu-kernel", "empty-vram",
                                                                      "read-products", "read-attention", "read-trial", "unused-switch"])
        for entry in table["findings"]:
            for cure in entry["cures"]:
                with self.subTest(entry["id"], cure=cure.get("what")):
                    self.assertIn(cure["kind"], ("arm", "port", "patch", "upstream", "words"))
                    if cure["kind"] == "port":  # a patch of the launcher's llama.cpp that is there, once
                        self.assertEqual(len([name for name in os.listdir(os.path.join(findings.REPO, cure["patches"])) if cure["match"] in name]), 1)
                    if cure["kind"] == "patch":
                        self.assertTrue(cure["family"])  # the job of a family that exists, never a second way
        broken = copy.deepcopy(table)
        broken["findings"] = [{**table["findings"][0], "cures": [{"kind": "arm", "what": "a switch", "extra_args": ["--x", "1"]}]}]
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(findings, "FINDINGS_DIR", directory):
            with open(os.path.join(directory, "llama-vulkan.json"), "w", encoding="utf-8") as stream:
                json.dump(broken, stream)
            with self.assertRaisesRegex(findings.FindingsError, r"a switch\) that does not say its class"):
                findings.load_table(ENGINE)
            broken["findings"][0]["cures"] = [{"kind": "arm", "what": "more threads", "options": {"threads": 12}, "exact": "bitwise", "above": "ubatch"}]
            with open(os.path.join(directory, "llama-vulkan.json"), "w", encoding="utf-8") as stream:
                json.dump(broken, stream)
            with self.assertRaisesRegex(findings.FindingsError, r"more threads\) that is for a start below its value of ubatch, and does not set it"):
                findings.load_table(ENGINE)


class PartsTest(unittest.TestCase):
    def test_a_dense_model_that_the_card_holds_whole_has_its_products_at_the_bytes_of_its_weights(self):
        found = parts(made("dense"))
        self.assertEqual(sorted(found), ["attention", "matrix products", "small operations"])
        dense = found["matrix products"]
        self.assertAlmostEqual(dense["ms"], (0.8084 + 0.0057) * 6.92034, places=2)
        self.assertEqual(dense["bytes"], 3795994624 + 675430400)  # the trunk and the head, which this file ties to the embedding
        self.assertEqual((dense["by"], dense["view"]), ("vram", "graph"))
        self.assertTrue(dense["bound"])  # 793 GB/s of the logger's clock against the 771 of the machine's program: at the memory's speed, and no error of the figures
        self.assertIsNone(dense["error"])
        self.assertEqual((dense["room_ms"], dense["room_share"]), (0.0, 0.0))  # never less than nothing
        self.assertAlmostEqual(sum(each["ms"] for each in found.values()), 6.92, delta=0.02)
        self.assertEqual([found[name]["floor_ms"] for name in ("attention", "small operations")], [None, None])

    def test_the_drafters_graphs_are_a_part_with_the_bytes_that_a_draft_reads_at_least(self):
        found = parts(made("mtp"))
        drafts = found["drafts"]
        self.assertAlmostEqual(drafts["ms"], 0.985 * 0.44804 + 0.2434, places=3)
        self.assertEqual(drafts["bytes"], int(0.978 * 128176128))  # the list of rows is no file here: the block alone, the least
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as stream:
            stream.write("7\n" * 65536)
            stream.flush()
            listed = made("mtp")
            listed["profile"]["llama"]["start"]["options"]["draft_vocab"] = stream.name
            self.assertEqual(parts(listed)["drafts"]["bytes"], int(0.978 * (128176128 + 65536 * 2720)))
        whole = made("mtp")
        del whole["profile"]["llama"]["start"]["options"]["draft_vocab"]
        self.assertEqual(parts(whole)["drafts"]["bytes"], int(0.978 * (128176128 + 248320 * 2720)))

    def test_a_drafter_of_its_own_file_is_read_once_a_step_with_the_head_that_it_shares_with_the_model(self):
        blocks = [("blk.0.ffn_up.weight", (640, 1280), "Q8_0"), ("blk.1.ffn_up.weight", (640, 1280), "Q8_0"), ("selector_hidden.weight", (640, 64), "BF16")]
        with tempfile.TemporaryDirectory() as directory:
            def drafter(name: str, tensors: list) -> str:
                return fixtures.write_gguf(os.path.join(directory, name), {"general.architecture": "dflash", "dflash.block_count": 2, "dflash.block_size": 16}, tensors)
            path = drafter("drafter.gguf", blocks)
            found = made("mtp")
            found["profile"]["llama"]["start"].update(options={"max_context": 4096, "drafter": "dflash2", "spec": 3}, flags={"-md": path})
            layers = 2 * 640 * 1280 // 32 * 34
            self.assertEqual(parts(found)["drafts"]["bytes"], layers + found["groups"]["head_bytes"])
            found["profile"]["llama"]["start"]["flags"]["-md"] = drafter("own-head.gguf", blocks + [("output.weight", (640, 3200), "Q8_0")])
            self.assertEqual(parts(found)["drafts"]["bytes"], layers + 640 * 3200 // 32 * 34)
            with_experts = os.path.join(directory, "dspark.gguf")
            fixtures.write_gguf(with_experts, {"general.architecture": "dflash", "dflash.block_count": 2, "dflash.block_size": 5, "dflash.expert_count": 8, "dflash.expert_used_count": 2},
                                blocks[:2] + [("markov_w1.weight", (64, 3200), "Q8_0"), ("blk.1.ffn_up_exps.weight", (640, 1280, 8), "Q8_0")])
            found["profile"]["llama"]["start"]["options"]["drafter"] = "dspark"
            found["profile"]["llama"]["start"]["flags"]["-md"] = with_experts
            read = parts(found)["drafts"]["bytes"]
            self.assertGreaterEqual(read, layers + 2 * 640 * 1280 // 32 * 34 + found["groups"]["head_bytes"])  # two of the eight experts, not all
            self.assertLess(read, layers + 8 * 640 * 1280 // 32 * 34 + found["groups"]["head_bytes"])
            found["profile"]["llama"]["start"]["flags"]["-md"] = path + ".gone"
            self.assertIsNone(parts(found)["drafts"]["floor_ms"])

    def test_experts_on_the_card_are_the_used_ones_of_every_layer(self):
        experts = parts(made("moe"))["expert products"]
        self.assertEqual(experts["bytes"], 27 * 16 * 1351680)
        self.assertAlmostEqual(experts["floor_ms"], 27 * 16 * 1351680 / 771.3e9 * 1000, places=3)
        self.assertAlmostEqual(experts["ms"], 0.2899 * 4.16272, places=3)

    def test_the_experts_in_ram_are_off_the_card_with_the_rams_floor(self):
        found = split()
        off = found["profile"]["llama"]["off_gpu"]
        made_ = parts(found)
        self.assertEqual(made_["off the card"]["ms"], off["off_gpu_ms"])
        layers = [bytes_ for block, bytes_ in NC_GROUPS["expert_layers"] if block < 20]
        self.assertEqual(made_["off the card"]["bytes"], int(sum(layers) * 10 / 512))
        self.assertEqual(made_["off the card"]["by"], "ram")
        self.assertAlmostEqual(made_["off the card"]["floor_ms"], sum(layers) * 10 / 512 / 73.0e9 * 1000, places=2)
        self.assertNotIn("drafts", made_)  # its step holds the drafter's graphs: their time is in the operations', and so are their bytes
        own = sum(bytes_ for block, bytes_ in NC_GROUPS["expert_layers"] if block >= 20) * 10 / 512
        self.assertEqual(made_["expert products"]["bytes"], int(own + 0.9 * 10 * NC_GROUPS["expert_bytes"]))  # 0.9 drafts a step, each with the used experts of the MTP block
        self.assertEqual(made_["matrix products"]["bytes"], int(NC_GROUPS["fixed_bytes"] + NC_GROUPS["head_bytes"] + 0.9 * (NC_GROUPS["mtp_dense_bytes"] + NC_GROUPS["vocab"] * NC_GROUPS["head_row_bytes"])))
        silent = parts(split(spec=0))
        self.assertEqual((silent["expert products"]["bytes"], silent["matrix products"]["bytes"]), (int(own), NC_GROUPS["fixed_bytes"] + NC_GROUPS["head_bytes"]))
        self.assertEqual(parts(split(cpu_layers=41))["expert products"]["bytes"], None)  # every expert is in RAM, those of the MTP block too
        self.assertAlmostEqual(made_["off the card"]["room_share"], made_["off the card"]["room_ms"] / off["step_ms"], places=3)

    def test_with_an_expert_cache_nothing_says_which_side_read_the_experts(self):
        made_ = parts(split(cpu_layers=41, moe_cache_mib=4096))
        self.assertEqual((made_["off the card"]["floor_ms"], made_["expert products"]["floor_ms"]), (None, None))

    def test_layers_that_are_not_on_the_card_leave_its_products_without_a_floor(self):
        found = made("dense")
        found["profile"]["llama"]["start"]["options"]["gpu_layers"] = 20
        self.assertIsNone(parts(found)["matrix products"]["floor_ms"])

    def test_the_reading_is_a_micro_batch_with_the_floor_of_its_arithmetic(self):
        read = {"chunk": 512, "chunk_ms": 128.0, "tok_s": 4000.0, "tokens": 8192, "requests": 1, "workloads": {}, "spans": [[0, 8192]], "from": "s1/A1", "logger": False}
        found = parts(made("dense", read=read))["read prompt"]
        self.assertEqual((found["view"], found["ms"], found["by"], found["flops"]), ("read", 128.0, "matrix", 512 * 7138181120))
        self.assertAlmostEqual(found["floor_ms"], 512 * 7138181120 / 52.3e12 * 1000, places=2)
        whole = made("moe", read=read)
        self.assertEqual(parts(whole)["read prompt"]["flops"], 512 * (whole["groups"]["trunk_flops"] + 16 * 27 * whole["groups"]["expert_pair_flops"]))
        self.assertGreater(whole["groups"]["expert_pair_flops"], 0)
        halved = split()
        halved["profile"]["llama"]["read"] = read
        self.assertEqual(parts(halved)["read prompt"]["flops"], 512 * NC_GROUPS["trunk_flops"])  # nothing says which side multiplies an expert that is in RAM: the least is the trunk alone

    def test_a_profile_without_a_decode_has_a_note_and_one_of_before_the_start_was_kept_is_refused(self):
        ctx = reader(made("dense", decode=None, graphs=None))
        self.assertEqual(ctx.parts(), [])
        self.assertIn("no steady decode graph", ctx.notes[0])
        old = made("dense")
        del old["profile"]["llama"]["start"]
        with self.assertRaisesRegex(findings.FindingsError, r"no `start`.*profile-report"):
            reader(old)
        with self.assertRaisesRegex(findings.FindingsError, "does not say how its engine was started"):
            reader(made("dense", start=None))
        with self.assertRaisesRegex(findings.FindingsError, "the graph of a reading had its tokens.*profile-report"):
            reader(made("dense", read_graph={"nodes": 1196, "blocks": 5, "ms": 700.0, "by_op": {}, "top": []}))


class FindingsTest(unittest.TestCase):
    def test_a_dense_model_at_the_memorys_speed_has_no_finding_of_its_products(self):
        self.assertEqual(ids(ask(made("dense"))), [])

    def test_products_under_three_quarters_of_the_bandwidth_have_the_switches_of_their_path_and_then_the_familys_job(self):
        slow = made("dense")
        slow["profile"]["llama"]["decode"]["total_us"] = 12000.0
        slow["profile"]["llama"]["graphs"][0]["total_us"] = 12000.0
        found = one(ask(slow), "matrix-products")
        gbps = (3795994624 + 675430400) / (0.8141 * 12.0e-3) / 1e9
        self.assertAlmostEqual(found["value"], gbps / 771.3, places=3)
        self.assertEqual((found["part"], found["min"], found["direction"]), ("matrix products", 0.75, "under"))
        self.assertIn("%d GB/s" % round(gbps), found["says"])
        self.assertIn("by the logger's clock", found["says"])  # whose time it is
        self.assertIn("MUL_MAT_VEC q8_0 m=9216 n=1 k=2560", found["says"])
        self.assertEqual(cures(found), [("arm", "GGML_VK_FORCE_MMVQ=1"), ("arm", "GGML_VK_DISABLE_MMVQ=1"), ("patch", "vk-matvec")])
        self.assertEqual({cure["exact"] for cure in found["cures"] if cure["kind"] == "arm"}, {"rounding"})

    def test_matrix_products_with_room_over_their_floor_are_named_at_the_bandwidth_bound(self):
        """The clue unexplained-room-737968: 5.745 ms, a 4.863 ms floor, 0.882 ms and 12.73 % of a step."""
        found = made("dense")
        section = found["profile"]["llama"]
        step_ms = 0.882 / 0.1273
        section["decode"]["total_us"] = step_ms * 1000
        section["graphs"][0]["total_us"] = step_ms * 1000
        matrix_share = 5.745 / step_ms
        section["decode"]["by_op"]["MUL_MAT_VEC"] = matrix_share - section["decode"]["by_op"]["MUL_MAT"]
        section["decode"]["top"] = []
        facts = {**MACHINE, "vram_read_gbps": 919.5}
        part = parts(found, facts)["matrix products"]
        self.assertEqual((part["ms"], part["floor_ms"], part["room_ms"], part["room_share"]), (5.745, 4.863, 0.882, 0.1273))
        finding = one(ask(found, facts), "matrix-products")
        self.assertEqual((finding["part"], finding["value"], finding["min"], finding["direction"]), ("matrix products", 0.127, 0.10, "over"))
        self.assertIn("0.88 ms are over their floor (13 % of the step)", finding["says"])
        self.assertIn("vk-matvec", str(cures(finding)))

    def test_products_and_product_entry_share_one_kernel_cure(self):
        """A group over 75 % with room over 10 %, and one entry under 75 % with room over 3 %."""
        found = made("dense")
        section = found["profile"]["llama"]
        step_ms = 0.882 / 0.1273
        section["decode"]["total_us"] = step_ms * 1000
        section["graphs"][0]["total_us"] = step_ms * 1000
        matrix_share = 5.745 / step_ms
        section["decode"]["by_op"]["MUL_MAT_VEC"] = matrix_share - section["decode"]["by_op"]["MUL_MAT"]
        entry = section["decode"]["top"][0]
        entry["total_us"] = 4000.0
        section["decode"]["top"] = [entry]
        facts = {**MACHINE, "vram_read_gbps": 919.5}
        foundings = ask(found, facts)
        group = one(foundings, "matrix-products")
        single = one(foundings, "product-entry")
        self.assertEqual((group["value"], group["min"], group["direction"]), (0.127, 0.10, "over"))
        self.assertEqual((single["value"], single["min"], single["direction"], single["own_floor"]), (0.436, 0.75, "under", True))
        self.assertIn("2.26 ms are over their floor", single["says"])
        patches = [cure for finding in (group, single) for cure in finding["cures"] if cure["kind"] == "patch"]
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0]["family"], "vk-matvec")
        self.assertIn(patches[0], group["cures"])
        self.assertNotIn(("patch", "vk-matvec"), cures(single))

    def test_a_group_that_the_memory_binds_has_no_room_to_name_and_its_slow_entry_asks_for_the_kernel(self):
        """5.5 ms against a floor of 4.863 ms: 13 % over it, which is bound, though 0.637 ms are 11.6 % of a step of 5.5 ms. A kernel for all of them would gain nothing, and the one slow entry has its own floor."""
        found = made("dense")
        section = found["profile"]["llama"]
        section["decode"]["total_us"] = section["graphs"][0]["total_us"] = 5500.0
        section["decode"]["by_op"]["MUL_MAT_VEC"] = 1.0 - section["decode"]["by_op"]["MUL_MAT"]
        section["decode"]["top"] = [{**section["decode"]["top"][0], "total_us": 4000.0}]
        facts = {**MACHINE, "vram_read_gbps": 919.5}
        part = parts(found, facts)["matrix products"]
        self.assertTrue(part["bound"])
        self.assertGreater(part["room_share"], 0.10)
        asked = ask(found, facts)
        self.assertNotIn("matrix-products", ids(asked))
        self.assertIn(("patch", "vk-matvec"), cures(one(asked, "product-entry")))

    def test_a_switch_that_the_start_has_is_not_offered(self):
        slow = made("dense")
        slow["profile"]["llama"]["decode"]["total_us"] = 12000.0
        slow["profile"]["llama"]["start"]["env"]["GGML_VK_FORCE_MMVQ"] = "1"
        self.assertEqual(cures(one(ask(slow), "matrix-products"))[0], ("arm", "GGML_VK_DISABLE_MMVQ=1"))

    def test_the_moe_model_has_its_dense_products_and_its_experts_under_the_bandwidth(self):
        found = ask(made("moe"))
        self.assertEqual(ids(found), ["matrix-products", "product-entry", "expert-products"])
        self.assertEqual([kind for kind, _ in cures(one(found, "product-entry"))], ["arm", "arm"])  # the kernel is `matrix-products`' to ask for
        self.assertAlmostEqual(one(found, "expert-products")["value"], 27 * 16 * 1351680 / (0.2899 * 4.16272e-3) / 771.3e9, places=3)
        self.assertEqual(cures(one(found, "expert-products"))[-1], ("patch", "vk-moe-matmul"))

    def test_products_that_take_little_of_a_step_are_not_judged_whatever_their_share_of_the_graph(self):
        found = made("moe")
        section = found["profile"]["llama"]
        self.assertIn("expert-products", ids(ask(found)))  # 29 % of the graph, which is the step
        section["graphs"] = [*(section["graphs"] or []), {"nodes": 77, "total_us": 3 * section["decode"]["total_us"], "per_step": 1.0}]
        self.assertGreater(section["decode"]["by_op"]["MUL_MAT_ID_VEC"], 0.10)
        self.assertNotIn("expert-products", ids(ask(found)))  # and 7 % of a step whose other graph takes three times as long

    def test_the_experts_of_a_pass_that_verifies_drafts_are_not_judged_because_their_number_is_not_known(self):
        found, notes = made("moe"), []
        found["profile"]["llama"]["start"]["options"]["spec"] = 2
        self.assertNotIn("expert-products", ids(ask(found, notes=notes)))
        self.assertTrue(any("how many different experts" in note for note in notes), notes)

    def test_the_operations_of_a_step_in_splits_are_not_judged_because_the_cards_clock_holds_its_waits_for_the_cpu(self):
        notes: list = []
        found = ask(split(), notes=notes)
        self.assertEqual(ids(found), ["off-the-card", "empty-vram"])  # its products read 23 % of the bandwidth and its norms take 20 % by that clock, and neither is a rate of a kernel
        self.assertEqual(sum("holds the card's waits for the CPU's part" in note for note in notes), 1)

    def test_a_machine_without_the_cards_bandwidth_judges_no_product(self):
        found = ask(made("moe"), {**MACHINE, "vram_read_gbps": None, "gpu_note": "no hipcc"})
        self.assertFalse({"matrix-products", "expert-products"} & set(ids(found)))

    def test_small_operations_over_a_quarter_of_the_graph_have_the_family_that_exists(self):
        self.assertNotIn("small-operations", ids(ask(made("dense"))))
        small = made("dense")
        small["profile"]["llama"]["decode"]["by_op"].update(MUL_MAT_VEC=0.6, RMS_NORM=0.3)
        found = one(ask(small), "small-operations")
        self.assertEqual((found["min"], found["part"]), (0.25, "small operations"))
        for words in ("677 nodes", "444 barrier intervals", "RMS_NORM 30 %"):
            self.assertIn(words, found["says"])
        self.assertEqual(cures(found), [("arm", "GGML_VK_MAX_NODES_PER_SUBMIT=200"), ("port", "0006"), ("port", "0015"), ("port", "0020"), ("patch", "vk-fuse-small-ops")])  # the fusions of the launcher's
        # llama.cpp that b13448, the second one, does not have: for the engines of the first they are built in already, and `improve` says so
        self.assertEqual((found["cures"][0]["ladder"], found["cures"][0]["exact"]), ({"env": "GGML_VK_MAX_NODES_PER_SUBMIT", "values": ["200", "400"]}, "bitwise"))

    def test_drafts_that_are_nearly_all_taken_are_too_short_and_the_ladder_of_their_number_is_the_cure(self):
        found = ask(made("mtp"))
        self.assertEqual(ids(found), ["short-drafts"])
        self.assertEqual((found[0]["workload"], found[0]["value"]), ("w1", 0.874))
        self.assertEqual(cures(found[0]), [("arm", "spec=2")])
        self.assertEqual(found[0]["cures"][0]["ladder"], {"option": "spec", "values": [2, 3, 4, 5]})
        self.assertTrue(found[0]["cures"][0]["numerics"].startswith(knobs.DRAFTS_VERIFIED))

    def test_the_drafts_of_a_block_drafter_can_go_past_the_knob_to_its_block(self):
        found = made("mtp", drafters={"mtp": True, "dflash2": {"path": "/d.gguf", "block_size": 16}})
        options = found["profile"]["llama"]["start"]["options"]
        options.update(drafter="dflash2", spec=3)
        self.assertEqual(cures(one(ask(found), "short-drafts")), [("arm", "spec=4")])
        options["spec"] = 5
        self.assertEqual(one(ask(found), "short-drafts")["cures"][0]["ladder"], {"option": "spec", "values": [7, 11, 15]})

    def test_drafts_that_are_mostly_not_taken_are_made_fewer(self):
        found = made("mtp", drafters={"mtp": True, "dflash2": {"path": "/d.gguf", "block_size": 16}})
        found["profile"]["llama"]["workloads"] = {"u2": {"requests": 10, "steps": 900, "tokens": 1.6, "drafts": 2.8, "accepted": 0.21}, "u5": {"requests": 10, "steps": 900, "tokens": 2.7, "drafts": 2.8, "accepted": 0.65}}
        found["profile"]["llama"]["start"]["options"]["spec"] = 3
        self.assertEqual([(each["id"], each["workload"]) for each in ask(found)], [("few-accepted", "u2")])  # u5 is neither: no figure asks for more or for fewer
        few = ask(found)[0]
        self.assertEqual(cures(few), [("arm", "spec=2"), ("arm", "drafter=dflash2"), ("words", "another drafter")])
        self.assertEqual(few["cures"][0]["ladder"]["values"], [2, 1, 0])  # one draft before none
        self.assertIn("21 %", few["says"])

    def test_a_head_that_drafts_by_every_row_is_told_what_it_lacks(self):
        there = {"mtp": True, "dflash2": None, "arch": "newarch", "list": "/lists/l.txt", "patched": True, "reads_list": False}
        found = made("mtp", drafters=there)
        self.assertNotIn("draft-head", ids(ask(found)))  # it drafts among a list
        del found["profile"]["llama"]["start"]["options"]["draft_vocab"]
        head = one(ask(found), "draft-head")
        self.assertEqual((head["part"], head["value"]), ("drafts", round(248320 * 2720 / (248320 * 2720 + 128176128), 3)))
        self.assertEqual(cures(head), [("patch", "mtp-draft-list")])
        self.assertIn("675 MB of the 804 MB that it reads (84 %)", head["says"])
        self.assertTrue(head["says"].endswith("No patch of the build makes the head of newarch draft among a list of rows."), head["says"])
        for change, kinds, says in (({"list": None}, ["words"], "No patch of the build makes the head of newarch draft among a list of rows, and there is no list for the model's tokenizer."),
                                    ({"reads_list": True, "list": None}, ["words"], "The build drafts among a list of rows for newarch, and there is no list for the model's tokenizer."),
                                    ({"patched": False}, ["words"], "The build has none of firemine's patches, so it reads no list of rows.")):
            found["profile"]["llama"]["drafters"] = {**there, **change}
            other = one(ask(found), "draft-head")
            self.assertEqual([kind for kind, _ in cures(other)], kinds, change)
            self.assertTrue(other["says"].endswith(says), other["says"])
        self.assertIn("drafters-vocab", one(ask(made("mtp", drafters={**there, "reads_list": True, "list": None}, start={**found["profile"]["llama"]["start"]})), "draft-head")["cures"][0]["says"])
        for change in ({"reads_list": True}, {"reads_list": None}):  # its list was made since the profile; a build that does not say what it reads
            found["profile"]["llama"]["drafters"] = {**there, **change}
            self.assertNotIn("draft-head", ids(ask(found)))
        found["profile"]["llama"]["drafters"] = {"mtp": True, "dflash2": None}  # a profile from before the builds said it
        self.assertNotIn("draft-head", ids(ask(found)))
        found["profile"]["llama"].update(drafters=there, workloads={"u2": {"requests": 10, "steps": 900, "tokens": 1.6, "drafts": 0.05, "accepted": 0.7}})
        self.assertNotIn("draft-head", ids(ask(found)))  # so few drafts that the head is under 3 % of a step

    def test_a_model_that_could_draft_and_does_not_is_offered_what_it_has(self):
        self.assertNotIn("no-drafter", ids(ask(made("dense"))))  # it has nothing to draft with
        for drafters, wanted in (({"mtp": True, "dflash2": None}, [("arm", "drafter=mtp spec=1")]), ({"mtp": False, "dflash2": {"path": "/models/d.gguf", "block_size": 16}}, [("arm", "drafter=dflash2 spec=3")]),
                                 ({"mtp": True, "dflash2": {"path": "/models/d.gguf", "block_size": 16}}, [("arm", "drafter=mtp spec=1"), ("arm", "drafter=dflash2 spec=3")])):
            found = one(ask(made("dense", drafters=drafters)), "no-drafter")
            self.assertEqual(cures(found), wanted)
        self.assertIn("/models/d.gguf", found["says"])
        options = {"max_context": 4096, "spec": 0}  # the start of a model with an MTP head that drafts nothing: the launcher refuses a drafter beside it
        adapter = llama.LlamaAdapter(ENGINE, "/bin/llama-server")
        for cure in found["cures"]:
            started = adapter.check_options({**options, **cure["options"]})
            self.assertEqual(started["spec"], matrix.COST_CONSTANTS["llama_%s_draft_tokens" % cure["options"]["drafter"]][0])  # the launcher's own number for that drafter

    def test_time_off_the_card_has_the_place_of_the_experts_the_threads_and_the_read_ahead(self):
        self.assertNotIn("off-the-card", ids(ask(made("moe"))))
        found = one(ask(split(), cache_room=3072), "off-the-card")
        off = split()["profile"]["llama"]["off_gpu"]
        self.assertEqual((found["value"], found["part"]), (round(off["share"], 3), "off the card"))
        self.assertIn("not told apart", found["says"])  # the CPU's work, the copies and the logger's waits
        words = cures(found)
        self.assertEqual(words[:4], [("arm", "cpu_moe_layers=19"), ("arm", "moe_cache_mib=3072 moe_cache_cpu_share=0.9"), ("arm", "moe_cache_mib=3072"), ("arm", "threads=15")])
        self.assertNotIn(("arm", "expert_readahead=True"), words)  # a patch of the first build: the second one has none, and a note says so
        self.assertEqual(words[-1][0], "words")
        notes: list = []
        ask(split(), notes=notes)
        self.assertTrue(any("the knob readahead_on does not apply to this start (not for llama-next-vulkan" in note for note in notes), notes)
        self.assertTrue(any("the knob moe_cache does not apply to this start (needs cache_room)" in note for note in notes), notes)  # a start whose row has no room for one
        with_cache = [each for each in cures(one(ask(split(cpu_layers=41, moe_cache_mib=4096)), "off-the-card"))]
        self.assertEqual(with_cache[0], ("arm", "moe_cache_cpu_share=0.5"))
        self.assertFalse([each for _, each in with_cache if each.startswith("moe_cache_mib=")])

    # `vecdot` on the reference machine, 2026-12-30, 12 threads and the pinned build.
    KERNELS = {"threads": 12, "read": 75.0, "at": "2026-12-30T22:36:00+01:00", "why": {},
               "types": {"Q8_0": 75.5, "Q6_K": 75.2, "Q4_K": 75.0, "Q4_0": 75.0, "IQ4_NL": 75.1, "MXFP4": 74.7, "IQ3_S": 56.1, "IQ3_XXS": 61.4, "IQ2_S": 69.5}}

    def kernels(self, *types: str, **more) -> dict:
        return {**MACHINE, "cpu_kernels": {**self.KERNELS, "kinds": {name: {"columns": 4096, "bytes": 16_000_000_000} for name in types or self.KERNELS["types"]}, **more}}

    def test_a_kernel_of_the_processor_that_the_ram_waits_for_is_named(self):
        """The types whose groups of weights are looked up in a table, and none of the others: by what they read, and not by the registers that they are written for."""
        found = [each for each in ask(split(), self.kernels()) if each["id"] == "cpu-kernel"]
        self.assertEqual([re.search(r"kernel of (\S+) reads", each["says"]).group(1) for each in found], ["IQ3_S", "IQ3_XXS", "IQ2_S"])
        self.assertEqual((found[0]["value"], found[0]["part"], cures(found[0])[0][0]), (0.748, "off the card", "words"))
        used = 16_000_000_000 * NC_GROUPS["experts_used"] / NC_GROUPS["experts"]
        self.assertIn("reads 56.1 GB/s with 12 threads, and the RAM gives 75.0", found[0]["says"])
        self.assertIn("A token reads %d MB of them: %s ms at the kernel's speed, %s ms at the RAM's." % (round(used / 1e6), round(used / 56.1e6, 1), round(used / 75.0e6, 1)), found[0]["says"])
        cached = one(ask(split(cpu_layers=41, moe_cache_mib=4096), self.kernels("IQ3_S")), "cpu-kernel")
        self.assertNotIn("A token reads", cached["says"])  # nothing says which of them the cache holds

    def test_kernels_that_nobody_measured_are_a_note_and_no_finding(self):
        for machine_facts, said in ((MACHINE, "nobody measured them"), ({**MACHINE, "cpu_kernels": {"error": "cannot read CMakeCache.txt"}}, "cannot read CMakeCache.txt"),
                                    (self.kernels("Q8_0", types={"Q8_0": None}, why={"Q8_0": "this build has no processor kernel for it"}), "Q8_0 was not measured: this build has no")):
            with self.subTest(said):
                notes: list = []
                self.assertNotIn("cpu-kernel", ids(ask(split(), machine_facts, notes=notes)))
                self.assertTrue(any(said in note for note in notes), notes)
        notes = []
        ask(made("moe"), notes=notes)  # every expert is on the card: there is nothing to measure
        self.assertFalse(any("kernels" in note for note in notes), notes)

    def test_vram_that_stays_empty_with_experts_in_ram_is_a_finding_and_not_without(self):
        self.assertNotIn("empty-vram", ids(ask(made("moe"))))  # 16 GiB are empty and every expert is on the card
        found = one(ask(split(), cache_room=3072), "empty-vram")
        self.assertEqual(found["value"], 4.0)
        self.assertEqual(cures(found), [("arm", "cpu_moe_layers=19"), ("arm", "moe_cache_mib=3072")])
        self.assertEqual(cures(one(ask(split(cpu_layers=41, moe_cache_mib=4096)), "empty-vram")), [("arm", "moe_cache_mib=5120")])
        full = split()
        full["profile"]["llama"]["memory"]["vram_ready"] = (23 << 30) + (1 << 29)
        self.assertNotIn("empty-vram", ids(ask(full)))

    READ = {"chunk": 512, "chunk_ms": 128.0, "tok_s": 4000.0, "tokens": 8192, "requests": 1, "workloads": {}, "spans": [[0, 8192]], "from": "s1/A1", "logger": False}

    def test_the_reading_is_a_try_and_not_a_cause(self):
        self.assertNotIn("read-trial", ids(ask(made("dense"))))  # no prompt was read cold
        found = one(ask(made("dense", read=self.READ)), "read-trial")
        self.assertEqual((found["part"], found["value"], found["min"], found["direction"]), ("read prompt", 4000.0, None, "trial"))
        for words in ("4000 tok/s", "s1/A1", "512 tokens", "nothing in the profile says where the time of a reading goes", "a try"):
            self.assertIn(words, found["says"])
        self.assertEqual((cures(found), found["cures"][0]["ladder"]), ([("arm", "ubatch=1024")], {"option": "ubatch", "values": [1024, 2048]}))
        last = made("dense", read={**self.READ, "chunk": 2048})
        last["profile"]["llama"]["start"]["options"]["ubatch"] = 2048
        self.assertNotIn("read-trial", ids(ask(last)))  # nothing is left to try
        small = made("dense", read=self.READ)
        small["profile"]["llama"]["start"]["options"]["ubatch"] = 128
        self.assertEqual(one(ask(small), "read-trial")["cures"][0]["ladder"]["values"], [256, 1024, 2048])

    GRAPH = {"chunk": 512, "nodes": 1196, "blocks": 5, "ms": 700.0, "by_op": {}, "top": [{"name": "MUL_MAT %s n=512 %s" % shape, "count": 48, "ms": 1.0, "share": share} for shape, share in (
        (("q4_K m=19968", "k=6656"), 0.392), (("q4_K m=6656", "k=19968"), 0.118), (("q6_K m=6656", "k=19968"), 0.111), (("q4_K m=128", "k=6656"), 0.05))]}

    def test_the_reading_names_its_three_costliest_operations(self):
        found = made("dense", read=self.READ, read_graph=self.GRAPH)
        self.assertTrue(one(ask(found), "read-trial")["says"].endswith(
            "take 128.0 ms. By the logger's clock its costliest operations are MUL_MAT q4_K m=19968 n=512 k=6656 (39 %), MUL_MAT q4_K m=6656 n=512 k=19968 (12 %) and MUL_MAT q6_K m=6656 n=512 k=19968 (11 %): "
            "that is the place and no cause, so another micro-batch is a try."), one(ask(found), "read-trial")["says"])
        self.assertEqual(parts(found)["read prompt"]["top"], [{"name": each["name"], "share": each["share"]} for each in self.GRAPH["top"][:3]])
        self.assertEqual(llamafindings._rule_read_trial(reader(found), {})[0]["fields"]["ops"], "MUL_MAT")
        self.assertEqual(parts(made("dense", read=self.READ))["read prompt"]["top"], [])
        self.assertEqual(one(ask(found), "read-trial")["cures"][-1], {"kind": "upstream", "about": "MUL_MAT", "what": "measure the merged changes of the engine's source that name MUL_MAT"})
        self.assertNotIn("upstream", [cure["kind"] for cure in one(ask(made("dense", read=self.READ)), "read-trial")["cures"]])
        self.assertEqual(llamafindings._rule_read_trial(reader(made("dense", read=self.READ)), {})[0]["fields"]["ops"], "")

    def test_a_larger_micro_batch_with_experts_in_ram_gives_up_layers_of_the_card_for_its_buffers(self):
        found = split()
        found["profile"]["llama"]["read"] = self.READ
        self.assertEqual(cures(one(ask(found), "read-trial")), [("arm", "ubatch=1024"), ("arm", "ubatch=1024 cpu_moe_layers=22")])
        with_cache = split(cpu_layers=41, moe_cache_mib=8192)
        with_cache["profile"]["llama"]["read"] = self.READ
        self.assertIn(("arm", "ubatch=1024 moe_cache_mib=6144"), cures(one(ask(with_cache), "read-trial")))
        for start in (found, with_cache):  # at that width or over it nothing gets larger: two layers more in RAM, or less cache, would buy nothing
            start["profile"]["llama"]["start"]["options"]["ubatch"] = 1024
            self.assertEqual(cures(one(ask(start), "read-trial")), [("arm", "ubatch=2048")])
            start["profile"]["llama"]["start"]["options"]["ubatch"] = 2048
            self.assertNotIn("read-trial", ids(ask(start)))

    def test_a_switch_of_the_engines_help_is_a_cure_whose_numbers_are_checked(self):
        flags = {"unused": [{"flags": ["-xx", "--graph-reuse"], "argument": "N", "help": "reuse the graph (2 = recommended)", "words": []}, {"flags": ["--temp"], "argument": "N", "help": "1 = recommended", "words": []}]}
        found = one(ask(made("dense"), flags=flags), "unused-switch")
        self.assertEqual((cures(found), found["cures"][0]["exact"]), ([("arm", "--graph-reuse 2")], "rounding"))
        started = made("dense")
        started["profile"]["llama"]["start"]["flags"]["-xx"] = "2"
        self.assertNotIn("unused-switch", ids(ask(started, flags=flags)))

    # what llama-server prints for an option whose help has the word `recommended` and recommends no value of it (common/arg.cpp of both pins), as `flags.parse_help` reads it
    NUMA = """--numa TYPE                             attempt optimizations that help on some NUMA systems
                                        - distribute: spread execution evenly over all nodes
                                        - isolate: only spawn threads on CPUs on the node that execution started on
                                        - numactl: use the CPU map provided by numactl
                                        if run without this previously, it is recommended to drop the system page cache before using this
                                        see https://github.com/ggml-org/llama.cpp/issues/1437
"""

    def test_a_word_after_recommended_is_a_value_only_when_the_option_can_have_it(self):
        def offered(text: str) -> list:
            return [each for found in ask(made("dense"), flags={"unused": flags_module.parse_help(text)}) if found["id"] == "unused-switch" for each in cures(found)]
        self.assertEqual(offered(self.NUMA), [])  # `to` is no strategy: the engine would not start
        self.assertEqual(offered(self.NUMA.replace("it is recommended to drop", "recommended: isolate, after you drop")), [("arm", "--numa isolate")])  # one of the help's own list
        self.assertEqual(offered("--reuse [on|off|auto]  reuse the graph (recommended: on)"), [("arm", "--reuse on")])
        self.assertEqual(offered("--reuse [on|off|auto]  reuse the graph (recommended: 2)"), [])
        self.assertEqual(offered("--reuse             reuse the graph (recommended: on)"), [])  # a switch that takes no value
        self.assertEqual(offered("--alpha F           the rate; recommended ~10x (no momentum)"), [])
        self.assertEqual(offered("--alpha F           the rate, recommended for all models (0.5 = recommended)"), [("arm", "--alpha 0.5")])  # the first that can be one


class MuseTest(unittest.TestCase):
    """The three parts of one real profile that the clues of 2026-12-22 and 2026-12-28 asked about: what each is made of, and which finding speaks of it."""

    def setUp(self):
        self.found = copy.deepcopy(MUSE)
        self.parts = parts(self.found, MUSE_MACHINE)
        self.asked = ask(self.found, MUSE_MACHINE)

    def test_the_matrix_products_are_under_the_bound_of_their_rule(self):
        products = self.parts["matrix products"]
        self.assertAlmostEqual(products["bytes"] / 1e6 / products["ms"], 600, delta=1)  # GB/s: 74 % of the card's 811
        self.assertAlmostEqual(one(self.asked, "matrix-products")["value"], 0.740, delta=0.001)

    def test_the_products_of_one_shape_that_are_slow_are_named(self):
        entries = [each for each in self.asked if each["id"] == "product-entry"]
        self.assertTrue(entries)
        for each in entries:
            self.assertEqual((each["part"], each["min"], each["direction"], each["own_floor"]), ("matrix products", 0.75, "under", True))
            self.assertNotIn(("patch", "vk-matvec"), cures(each))  # `matrix-products` asks for the kernel already
        head = next(each for each in entries if "q6_K m=6656" in each["says"])
        self.assertEqual(cures(head), [("port", "0045"), ("arm", "GGML_VK_FORCE_MMVQ=1"), ("arm", "GGML_VK_DISABLE_MMVQ=1")])
        others = [each for each in entries if "q6_K" not in each["says"]]
        self.assertNotIn("0045", str([cures(each) for each in others]))

    def test_a_slow_shape_among_products_that_keep_the_bound_asks_for_its_kernel(self):
        self.found["profile"]["llama"]["start"]["options"]["gpu_layers"] = 40  # the bytes of all the products are then not known, those of an entry are
        entries = [each for each in ask(self.found, MUSE_MACHINE) if each["id"] == "product-entry"]
        self.assertTrue(entries)
        self.assertIn(("patch", "vk-matvec"), cures(entries[0]))

    def test_the_drafter_reads_the_models_head(self):
        with tempfile.TemporaryDirectory() as directory:  # the drafter's file is not here: one of as many bytes
            rows = MUSE["drafter_bytes"] // 34 // 32
            path = fixtures.write_gguf(os.path.join(directory, "d.gguf"), {"general.architecture": "dflash", "dflash.block_count": 1, "dflash.block_size": 16}, [("blk.0.ffn_up.weight", (1024, rows), "Q8_0")])
            self.found["profile"]["llama"]["start"]["flags"]["-md"] = path
            drafts = parts(self.found, MUSE_MACHINE)["drafts"]
        self.assertAlmostEqual(drafts["bytes"], MUSE["drafter_bytes"] + MUSE["groups"]["head_bytes"], delta=34 * 32)
        self.assertAlmostEqual(drafts["floor_ms"], 3.25, delta=0.01)
        self.assertLess(drafts["room_share"], 0.10)

    def test_the_reading_is_cut_in_what_takes_its_time(self):
        read, products, attention, small = (self.parts[name] for name in ("read prompt", "read matrix products", "read attention", "read small operations"))
        self.assertEqual(read["cut_by"], ["read matrix products", "read attention", "read small operations"])
        self.assertAlmostEqual(products["ms"] + attention["ms"] + small["ms"], MUSE["profile"]["llama"]["read_graph"]["ms"], delta=0.01)
        self.assertEqual((products["floor_ms"], products["by"]), (read["floor_ms"], "matrix"))
        self.assertAlmostEqual(products["tflops_max"], 45.8, delta=0.3)
        self.assertEqual((attention["floor_ms"], small["floor_ms"]), (None, None))
        self.found["profile"]["llama"]["read_graph"].update(chunk=2048, ms=4 * self.found["profile"]["llama"]["read_graph"]["ms"])  # read in larger steps, at the same speed
        larger = parts(self.found, MUSE_MACHINE)["read matrix products"]
        self.assertAlmostEqual(larger["floor_ms"], 4 * products["floor_ms"], delta=0.01)
        self.assertAlmostEqual(larger["tflops_max"], products["tflops_max"], delta=0.1)

    def test_the_products_and_the_attention_of_a_reading_have_their_cures(self):
        products, attention = one(self.asked, "read-products"), one(self.asked, "read-attention")
        self.assertAlmostEqual(products["value"], 0.706, delta=0.005)
        self.assertEqual(cures(products), [("port", "0043"), ("upstream", None)])
        self.assertAlmostEqual(attention["value"], 0.192, delta=0.005)
        self.assertEqual([kind for kind, _ in cures(attention)], ["port", "arm", "upstream"])
        self.found["profile"]["llama"]["start"]["flags"]["-ctk"] = "f16"
        self.assertEqual([kind for kind, _ in cures(one(ask(self.found, MUSE_MACHINE), "read-attention"))], ["arm", "upstream"])
        for entry in self.found["profile"]["llama"]["read_graph"]["top"]:  # a file of another type: the patch changes the products of the K-quants alone
            entry["name"] = re.sub(r"q\d_K(_\w)?", "bf16", entry["name"], flags=re.IGNORECASE)
        self.assertEqual(cures(one(ask(self.found, MUSE_MACHINE), "read-products")), [("upstream", None)])
        del self.found["profile"]["llama"]["read_graph"]
        self.assertFalse({"read-products", "read-attention"} & set(ids(ask(self.found, MUSE_MACHINE))))
        self.assertEqual(parts(self.found, MUSE_MACHINE)["read prompt"]["cut_by"], [])

    def test_the_attention_of_a_step_is_read_at_the_longest_text_too(self):
        """2.7 % of the step where the other parts are read, and 12.5 % of it with 33,792 cells: no clue spoke of it until 2026-12-30, and the patch 0054 halved it."""
        found = one(self.asked, "deep-attention")
        self.assertAlmostEqual(found["value"], (4.388 - 13 * 0.05117 - 39 * 0.00388) / 35.031, delta=0.0005)
        self.assertEqual((found["part"], found["min"], found["direction"], found["own_floor"]), ("attention", 0.05, "over", True))
        self.assertIn("With 33792 cells of the context in use the attention takes 4.39 of the 35.0 ms of a step by the logger's clock (13 %; 3 % at the length where the other parts are read), with K/V in q4_0", found["says"])
        self.assertEqual(cures(found), [("port", "0054"), ("patch", "vk-attention"), ("upstream", None)])
        self.found["profile"]["llama"]["start"]["flags"]["-ctk"] = "f16"  # the patch is for q4_0
        self.assertEqual(cures(one(ask(self.found, MUSE_MACHINE), "deep-attention")), [("patch", "vk-attention"), ("upstream", None)])

    def test_an_attention_near_its_floor_or_with_none_is_no_finding(self):
        section = self.found["profile"]["llama"]
        read = section["decode"]["attention"]
        quick = {**read, "us": 2000.0}
        for change in ({"attention": quick}, {"attention": None}, {"attention": {**read, "entries": [{**read["entries"][0], "name": "FLASH_ATTN_EXT of a later logger"}]}}):
            section["decode"].update(change)
            self.assertNotIn("deep-attention", ids(ask(self.found, MUSE_MACHINE)))
        section["decode"]["attention"] = read
        self.assertNotIn("deep-attention", ids(ask(self.found, {**MUSE_MACHINE, "matrix_tflops": None})))
        section["start"]["flags"]["-ctk"] = "a_type_of_tomorrow"
        self.assertNotIn("deep-attention", ids(ask(self.found, MUSE_MACHINE)))
        del section["decode"]["attention"]  # a profile of an earlier overgear
        self.assertNotIn("deep-attention", ids(ask(self.found, MUSE_MACHINE)))

    def test_the_floor_of_the_attention_is_the_larger_of_its_reads_and_its_products(self):
        name = "FLASH_ATTN_EXT dst(128,32,%d,1),  q(128,%d,32,1),  k(128,33792,2,1),  v(128,33792,2,1),  m(33792,%d,1,1)"
        self.assertAlmostEqual(llamafindings.attention_floor_ms(name % (6, 6, 6), "q4_0", 811.0, 64.9), 4 * 6 * 32 * 33792 * 128 / 64.9e9, places=6)  # K and V, a product and a sum for each
        self.assertAlmostEqual(llamafindings.attention_floor_ms(name % (1, 1, 1), "f16", 811.0, 64.9), 2 * 33792 * 2 * 128 * 2 / 811e6, places=6)  # one token: the bytes
        self.assertIsNone(llamafindings.attention_floor_ms("MUL_MAT_VEC q4_K m=19968 n=6 k=6656", "q4_0", 811.0, 64.9))

    def test_the_larger_steps_that_fit_in_the_buffers_are_the_first_arm_of_a_reading(self):
        """They take no memory, and the larger micro-batch, which no card of 24 GB holds beside this model at its whole context, comes after them."""
        steps, options = "1024:425984,2048:114688", self.found["profile"]["llama"]["start"]["options"]
        for name in ("read-attention", "read-trial"):
            arms = [cure for cure in one(ask(self.found, MUSE_MACHINE, steps=steps), name)["cures"] if cure["kind"] == "arm"]
            self.assertEqual([list(cure["options"].items())[0] for cure in arms][:2], [("short_ubatch", steps), ("ubatch", 1024)], name)
            self.assertEqual((arms[0]["exact"], arms[0]["numerics"], "ladder" in arms[0]), ("rounding", "kl", False))
        for more, known in (({}, ""), ({}, None), ({"short_ubatch": steps}, steps)):  # none fits, nobody measured them, the start has them
            self.found["profile"]["llama"]["start"]["options"] = {**options, **more}
            notes: list = []
            found = ask(self.found, MUSE_MACHINE, notes=notes, steps=known)
            self.assertNotIn("short_ubatch", str([cures(each) for each in found]))
            self.assertIn("in larger steps while few cells", " ".join(notes))
        self.found["profile"]["engine"] = "llama-next-vulkan"  # the table is one, and that build has no such steps
        self.assertNotIn("short_ubatch", str([cures(each) for each in ask(self.found, MUSE_MACHINE, steps=steps)]))


class DraftFloorTest(unittest.TestCase):
    """The floor on a draft's probability that `few-accepted` offers: what a draft costs on the arms of `test_counters.MEASURED`, for the profile of the start that they are of."""

    NOT_KNOWN = "the cost of a draft is not known: it takes two arms that differ in --spec-draft-n-max alone"

    def setUp(self):
        arms = measured(THREE, TWO, FOUR, FIVE)
        self.start = start_of(arms[0][1])
        self.cost = counters.draft_cost(arms, self.start)
        self.found = made("mtp", workloads=profile.decode_steps(arms[0][1]["requests"]), start=self.start, drafters={"mtp": False, "dflash2": {"path": "/models/d.gguf", "block_size": 16}})
        self.notes: list = []

    def few(self, drafting: dict | None) -> dict:
        return one(ask(self.found, notes=self.notes, drafting=drafting), "few-accepted")

    def test_few_accepted_offers_the_measured_cutoff_after_fewer_drafts(self):
        few = self.few(self.cost)
        self.assertEqual((few["workload"], few["value"]), ("u2", 0.44))
        self.assertEqual(cures(few), [("arm", "spec=2"), ("arm", "--spec-draft-p-min 0.14"), ("words", "another drafter")])  # and neither 0.5 nor 0.7
        cure = few["cures"][1]
        self.assertEqual((cure["ladder"], cure["exact"], cookbook.cure_key(cure)), ({"flag": "--spec-draft-p-min", "values": ["0.14", "0.28"]}, "rounding", "arm --spec-draft-p-min"))
        self.assertTrue(cure["numerics"].startswith(knobs.DRAFTS_VERIFIED))
        self.assertTrue(few["says"].endswith("are read and verified for nothing. A draft more takes 2.12 ms of a step and a token 14.85 ms on u2: a draft that is taken less than 0.14 of the times costs more than it "
                                             "gives."), few["says"])
        self.assertEqual(self.notes, [])

    def test_without_a_cost_there_is_a_note_and_no_cutoff(self):
        few = self.few(None)
        self.assertEqual(cures(few), [("arm", "spec=2"), ("words", "another drafter")])
        self.assertTrue(few["says"].endswith("are read and verified for nothing."), few["says"])
        self.assertEqual([note.startswith(self.NOT_KNOWN) for note in self.notes], [True])
        self.found["profile"]["llama"]["workloads"]["u5"]["accepted"] = 0.5
        self.notes.clear()
        self.assertEqual([each["workload"] for each in ask(self.found, notes=self.notes)][:2], ["u2", "u5"])
        self.assertEqual(len(self.notes), 1)  # one for the two workloads
        self.notes.clear()
        ask(made("mtp"), notes=self.notes)
        self.assertEqual(self.notes, [])  # and none where the drafts are taken

    def test_a_start_that_has_a_cutoff_is_offered_none(self):
        self.start["flags"]["--spec-draft-p-min"] = "0.14"
        for cost, words in ((self.cost, "costs more than it gives."), (None, "for nothing.")):
            with self.subTest(cost=cost is not None):
                self.notes.clear()
                few = self.few(cost)
                self.assertEqual(cures(few), [("arm", "spec=2"), ("words", "another drafter")])
                self.assertTrue(few["says"].endswith(words), few["says"])
                self.assertEqual(self.notes, ["no floor on the probability of a draft is offered: the start has one (--spec-draft-p-min 0.14)"])

    def test_a_cutoff_over_045_has_one_value(self):
        for cutoff, values in ((0.137, ["0.14", "0.28"]), (0.454, ["0.45", "0.90"]), (0.455001, ["0.46"]), (0.99, ["0.99"])):
            with self.subTest(cutoff):
                self.assertEqual(self.few({**self.cost, "cutoff": cutoff})["cures"][1]["ladder"], {"flag": "--spec-draft-p-min", "values": values})
        self.assertEqual(self.notes, [])

    def test_a_cutoff_that_is_the_engines_own_default_or_that_no_draft_passes_is_none(self):
        for cutoff, says in ((0.004, "0.00"), (0.996, "1.00"), (1.7, "1.70")):
            with self.subTest(cutoff):
                self.notes.clear()
                few = self.few({**self.cost, "cutoff": cutoff})
                self.assertEqual(cures(few), [("arm", "spec=2"), ("words", "another drafter")])
                self.assertIn("taken less than %s of the times" % says, few["says"])
                self.assertEqual([note.startswith("no floor on the probability of a draft is offered: ") for note in self.notes], [True])


class FastestProductTest(unittest.TestCase):
    """What the engine's own log says that the card's memory gives. The lines are of the profiles of three campaigns of December 2026."""

    HEAD = ("MUL_MAT_VEC q8_0 m=248320 n=1 k=2560: 1 x 763.12 us = 763.12 us (1665.73 GFLOPS/s)", "MUL_MAT_VEC q8_0 m=248320 n=1 k=2560: 1 x 759.52 us = 759.52 us (1673.62 GFLOPS/s)",
            "MUL_MAT_VEC q8_0 m=248320 n=1 k=2560: 1 x 756.12 us = 756.12 us (1681.15 GFLOPS/s)", "MUL_MAT_VEC q8_0 m=248320 n=1 k=2560: 1 x 757.88 us = 757.88 us (1677.24 GFLOPS/s)")
    ONE_ROW = "MUL_MAT_SCALE MUL_MAT_VEC q6_K m=202048 n=1 k=6656: 1 x 1273.4 us = 1273.4 us (2112.03 GFLOPS/s)"
    TWO_ROWS = "MUL_MAT_SCALE MUL_MAT_VEC q6_K m=202048 n=2 k=6656: 1 x 1229.88 us = 1229.88 us (4373.53 GFLOPS/s)"

    def fastest(self, *lines: str) -> dict | None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "engine.log")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("----------------\nVulkan Timings:\n" + "\n".join(lines) + "\nTotal time: 5634.1 us.\n")
            return llamafindings.fastest_product(path)

    def test_the_rate_is_the_mean_of_all_the_runs_of_one_product(self):
        self.assertEqual(self.fastest(*self.HEAD * 13), {"name": "MUL_MAT_VEC q8_0 m=248320 n=1 k=2560", "runs": 52, "bytes": 675430400, "gbps": 889.7})

    def test_a_product_that_ran_a_few_times_says_nothing(self):
        self.assertIsNone(self.fastest(*self.HEAD * 12, self.HEAD[0]))  # 49
        self.assertEqual(self.fastest(*[self.ONE_ROW] * 65, *[self.TWO_ROWS] * 11)["gbps"], 866.3)  # and not the 897 of the eleven

    def test_a_matrix_that_the_cards_cache_may_hold_says_nothing_of_its_memory(self):
        self.assertIsNone(self.fastest(*["MUL_MAT_VEC q4_K m=6656 n=2 k=33280: 1 x 147.5 us = 147.5 us (6006.7 GFLOPS/s)"] * 60))  # 124.6 MB, 845 GB/s
        head = ["MUL_MAT_VEC q8_0 m=65536 n=1 k=2560: 1 x 197.88 us = 197.88 us (1695.36 GFLOPS/s)"] * 60  # 178.3 MB
        self.assertEqual(self.fastest(*head, *self.HEAD * 13)["gbps"], 900.8)

    def test_what_is_no_product_of_a_whole_matrix_is_passed_over(self):
        self.assertIsNone(self.fastest(*["MUL_MAT_ID_MUL MUL_MAT_ID_VEC iq3_s m=2048 n=1 k=248320 n_as=160: 1 x 10 us = 10 us", "MUL_MAT_VEC of_tomorrow m=248320 n=1 k=2560: 1 x 10 us = 10 us",
                                         "0.00.045.204 I srv  MUL_MAT_VEC q8_0 m=248320 n=1 k=2560", "SCALE: 2 x 128.96 us = 257.92 us"] * 60))
        self.assertIsNone(llamafindings.fastest_product("/no/such/engine.log"))


class FilesTest(FindingsCampaignBase):
    """The command on a campaign of a dense model: the files, with the parts of the graph and what is only a try told as one."""

    def test_the_command_writes_the_findings_of_a_dense_model_from_its_own_header(self):
        path = fixtures.write_gguf(os.path.join(os.path.dirname(self.model), "dense.gguf"), {"general.architecture": "a", "a.block_count": 2, "a.vocab_size": 640},
                                   [("token_embd.weight", (640, 640), "Q8_0"), ("blk.0.ffn_up.weight", (640, 2560), "Q8_0"), ("blk.1.ffn_up.weight", (640, 2560), "Q8_0")])
        found = made("dense", read=FindingsTest.READ)
        self.write("intake.json", {**found["intake"], "model": {**found["intake"]["model"], "path": path}})
        self.write(os.path.join("profile", "PROFILE.json"), found["profile"])
        with mock.patch.object(machine, "facts", return_value=MACHINE):
            code, out, err = self.cli("findings", "t1")
        self.assertEqual((code, err), (0, ""))
        for words in ("# Findings for t1 (llama-vulkan)", "| matrix products | graph | 5.634 |", "matrix-products (matrix products)", "patch: make the products of", "(the job of the family `vk-matvec`)",
                      "read-trial (read prompt)", "The figure is 4000.0; it has no threshold: the cures are a try.", "arm: `ubatch=1024` (read the prompt in larger micro-batches), then 2048",
                      "no list of the engine's switches"):
            self.assertIn(words, out)
        with open(os.path.join(self.c.dir, "findings", "FINDINGS.json"), encoding="utf-8") as stream:
            doc = json.load(stream)
        self.assertEqual(next(each for each in doc["parts"] if each["part"] == "matrix products")["bytes"], (2 * 640 * 2560 + 640 * 640) // 32 * 34)

    def test_the_cost_of_a_draft_is_that_of_the_arms_that_the_campaign_ran_with_the_engine_of_the_profile(self):
        shutil.copytree(MEASURED, self.c.dir, dirs_exist_ok=True)
        (_, base), (_, companion) = measured(THREE, LOGGER)
        other = {**companion, "engine": "llama-next-vulkan", "binary_sha256": "1" * 64, "started": "2026-12-21T19:00:00+01:00"}  # the profile of the same start on the other build, later than all of them
        directory = os.path.join(self.c.dir, "series", "next-profile", "arms", "base-perf")
        os.makedirs(directory)
        fsio.write_json(os.path.join(directory, "arm.json"), other)
        self.write(os.path.join("profile", "PROFILE.json"), made("dense", workloads=profile.decode_steps(base["requests"]), start=start_of(base))["profile"])
        few = one(findings.make(self.c, MACHINE)["findings"], "few-accepted")
        self.assertEqual([cure["ladder"]["values"] for cure in few["cures"] if cure.get("ladder")], [[2, 1, 0], ["0.14", "0.28"]])


if __name__ == "__main__":
    unittest.main()
