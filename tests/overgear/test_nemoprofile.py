"""Tests of `nemoprofile`: where the time of a decode step of strata-nemochonk goes, and of a prompt chunk.

The fixtures are cut from the real files of 2026-12-19 (the lab's explorations of Mistral 5 Nano, read only): nc-times.engine.log is the log of the first build of the timers (its first words
count the waits of the prompts into the trunk's: 19 of its 37 windows hold one), nc-el.engine.log the first 24 windows of the build with the draft vocabulary, `--expert-heat` and `--elastic`,
nc-pin.engine.log the pinned build's start (the CPU's expert kernels are `avx2-fma`), nc-pin-requests.json twelve requests of the pin's arm of the series avx512p (the prompts and the reads of the
client), nc-params.json the model's parameters as `classify` reads them, and nc-kprof.records(.names) 730 records of the kernel recorder's file of the run `kp` (30 of the load, 700 of a decode:
23 of its 24 launches of the recurrence, one a recurrent layer, are in the window: about seven tenths of a pass; that build has not the fused launch of patch 0003).

nc-passes.records(.names) are three consecutive passes of the start that the loop of `improve` ended with on 2026-12-21, 1,742 records of the file of the campaign's improve-r3-profile (read only): the first and the
last verify drafts and the second verifies none, 32 launches of `k_gdp_step` each. It is cut between two launches of `k_embed_to_wide_streams`, one a pass, so that it also holds the drafts that follow each; the names
file is the whole file's:

    python3 -c 'from overgear import nemoprofile as n;f=open("base-kprof.records","rb");f.seek(5210577*24);r=n.read_records(f.read(30000*24));open("nc-passes.records","wb").write(b"".join(n.RECORD.pack(*x) for x in r if 40322036154504<=x[2]<40322087970298))'

nc-read.records(.names) are two chunks of 1,024 tokens of the reading of a prompt, 10,574 records of the file `pp.bin` of the lab's profile of the reading on 2026-12-19 (the engine before patch 0005:
35 chunks, 820 ms each). It was cut by anchors, at the middle of the gap before the 337th launch of the kernel that runs once a MoE layer of a chunk and the one before the 393rd (the chunks 12
and 13, 28 launches each), so that it holds what a chunk holds twice; the names file is the whole file's:

    python3 -c 'import collections as c;from overgear import nemoprofile as n;f="pp.bin";r=n.read_records(open(f,"rb").read());nm=n.read_names(open(f+".names").read());q=c.Counter(x[1] for x in r).most_common(1)[0][0];a=[x for x in r if x[1]==q and n.short_name(nm[x[0]])=="k_mxfp4_w2_accum_grouped"];t=lambda i:(a[i-1][3]+a[i][2])//2;k=[x for x in r if t(336)<=x[2]<t(392)];open("nc-read.records","wb").write(b"".join(n.RECORD.pack(*x) for x in k))'
    cp pp.bin.names nc-read.records.names
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

from overgear import logs, machine, nemoprofile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "fixtures")


def fixture(name: str) -> str:
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as stream:
        return stream.read()


def fixture_bytes(name: str) -> bytes:
    with open(os.path.join(FIXTURES, name), "rb") as stream:
        return stream.read()


def window(**fields) -> dict:
    """A window of the timers with nothing in it but what a test gives."""
    base = {"line": 1, "steps": 64, "lookups": 0, "ms": 20.0, "tokens": 2.0, "draft_ms": 2.0, "drafts": 2.0, "draft_router_wait": 0.1, "draft_cpu_wait": 0.1, "draft_routing": 0.0,
            "trunk_ms": 16.0, "router_wait": 8.0, "cpu_wait": 5.0, "routing": 0.2, "experts_card": 500.0, "experts_cpu": 100.0, "head_ms": 1.8, "end_ms": 0.2}
    return {**base, **fields}


class PromptWindowsTest(unittest.TestCase):
    def test_a_window_whose_waits_are_longer_than_the_trunk_holds_a_prompt(self):
        first = logs.nc_step_times(fixture("nc-times.engine.log"))[0]  # trunk 19.93 ms with a router wait of 48.05 and a CPU wait of 33.33
        self.assertTrue(nemoprofile.holds_prompt(first))

    def test_a_window_a_little_over_is_one_too(self):
        # line 15 of the first words: 6.33 + 15.31 + 0.18 = 21.82 ms of waits in a trunk of 20.91
        windows = {window["line"]: window for window in logs.nc_step_times(fixture("nc-times.engine.log"))}
        self.assertTrue(nemoprofile.holds_prompt(windows[15]))
        self.assertFalse(nemoprofile.holds_prompt(windows[13]))

    def test_the_numbers_of_the_real_log(self):
        windows = logs.nc_step_times(fixture("nc-times.engine.log"))
        self.assertEqual(sum(nemoprofile.holds_prompt(each) for each in windows), 19)
        self.assertFalse(any(nemoprofile.holds_prompt(each) for each in logs.nc_step_times(fixture("nc-el.engine.log"))))

    def test_the_rounding_of_the_engines_two_decimals_is_not_a_prompt(self):
        self.assertFalse(nemoprofile.holds_prompt(window(trunk_ms=15.0, router_wait=8.0, cpu_wait=6.99, routing=0.02)))
        self.assertTrue(nemoprofile.holds_prompt(window(trunk_ms=15.0, router_wait=8.0, cpu_wait=6.99, routing=0.05)))

    def test_the_drafts_waits_count_too(self):
        self.assertTrue(nemoprofile.holds_prompt(window(draft_ms=0.5, draft_router_wait=0.4, draft_cpu_wait=0.2)))


class StepSummaryTest(unittest.TestCase):
    def test_the_windows_of_the_first_words_that_hold_a_prompt_are_left_out_and_counted(self):
        warnings: list = []
        step = nemoprofile.step_summary(logs.nc_step_times(fixture("nc-times.engine.log")), warnings)
        self.assertEqual((step["windows"], step["steps"], step["left_out"]), (18, 18 * 64, {"prompt": 19, "stall": 0}))
        self.assertEqual((step["ms"], step["tokens"], step["drafts"]), (25.076, 2.827, 2.612))
        self.assertEqual(step["parts"], {"draft": 3.964, "router_wait": 7.035, "cpu_wait": 9.938, "routing": 0.148, "rest": 2.087, "head": 1.722, "end": 0.183})
        self.assertEqual((step["experts_card"], step["experts_cpu"]), (None, None))
        self.assertEqual(warnings, [])

    def test_the_parts_add_up_to_the_step(self):
        for name in ("nc-times.engine.log", "nc-el.engine.log"):
            step = nemoprofile.step_summary(logs.nc_step_times(fixture(name)))
            self.assertAlmostEqual(sum(step["parts"].values()), step["ms"], delta=0.01, msg=name)

    def test_the_later_words_give_the_experts_of_each_side(self):
        step = nemoprofile.step_summary(logs.nc_step_times(fixture("nc-el.engine.log")))
        self.assertEqual((step["windows"], step["left_out"]), (24, {"prompt": 0, "stall": 0}))
        self.assertEqual((step["ms"], step["tokens"], step["experts_card"], step["experts_cpu"]), (19.549, 2.351, 549.833, 102.375))
        self.assertEqual(step["parts"]["router_wait"], 9.425)
        self.assertEqual(step["parts"]["cpu_wait"], 5.652)

    def test_a_window_counts_its_steps(self):
        windows = [window(steps=64, ms=20.0), window(steps=192, ms=24.0)]
        self.assertEqual(nemoprofile.step_summary(windows)["ms"], 23.0)

    def test_a_log_that_is_all_prompt_has_no_step_and_says_so(self):
        windows = logs.nc_step_times(fixture("nc-times.engine.log"))[:7]
        warnings: list = []
        self.assertIsNone(nemoprofile.step_summary(windows, warnings))
        self.assertEqual(len(warnings), 1)
        self.assertIn("7 step-time windows", warnings[0])
        self.assertIn("cannot be trusted", warnings[0])

    def test_no_window_is_no_step_and_no_warning(self):
        warnings: list = []
        self.assertIsNone(nemoprofile.step_summary([], warnings))
        self.assertEqual(warnings, [])

    def test_a_window_with_a_stall_is_left_out(self):
        # the run with the recorder had windows of 80 and 118 ms in which the head's wait was 60 and 98 ms (the profiler's flush; the driver's pauses do it too)
        windows = logs.nc_step_times(fixture("nc-el.engine.log"))
        stalled = {**windows[3], "head_ms": 60.33, "ms": windows[3]["ms"] + 58.5}
        step = nemoprofile.step_summary(windows[:3] + [stalled] + windows[4:])
        self.assertEqual(step["left_out"], {"prompt": 0, "stall": 1})
        self.assertEqual(step["windows"], 23)
        self.assertLess(step["parts"]["head"], 2.0)

    def test_a_window_that_is_only_slower_is_not_a_stall(self):
        # more drafted tokens make a longer step: 29.3 ms against 17.7 in the first words' log
        step = nemoprofile.step_summary(logs.nc_step_times(fixture("nc-times.engine.log")))
        self.assertEqual(step["left_out"]["stall"], 0)

    def test_with_fewer_than_five_windows_the_median_says_nothing(self):
        windows = [window(), window(head_ms=60.0, ms=78.0), window()]
        self.assertEqual(nemoprofile.step_summary(windows)["left_out"]["stall"], 0)


class CombineTest(unittest.TestCase):
    def test_a_workload_counts_its_tokens(self):
        prose = nemoprofile.step_summary([window(ms=18.0, tokens=1.3, steps=64, trunk_ms=14.0, router_wait=7.0, cpu_wait=4.0)])
        code = nemoprofile.step_summary([window(ms=25.0, tokens=3.0, steps=64, trunk_ms=21.0, router_wait=10.0, cpu_wait=8.0)])
        step = nemoprofile.combine({"u2": prose, "u5": code})
        weights = (64 * 1.3, 64 * 3.0)
        self.assertAlmostEqual(step["ms"], (18.0 * weights[0] + 25.0 * weights[1]) / sum(weights), places=3)
        self.assertEqual((step["windows"], step["steps"]), (2, 128))
        self.assertAlmostEqual(sum(step["parts"].values()), step["ms"], delta=0.01)

    def test_a_workload_with_no_step_is_left_out(self):
        code = nemoprofile.step_summary([window()])
        self.assertEqual(nemoprofile.combine({"u2": None, "u5": code})["ms"], code["ms"])
        self.assertIsNone(nemoprofile.combine({"u2": None}))

    def test_the_counts_of_what_was_left_out_add_up(self):
        a = nemoprofile.step_summary([window(), window(trunk_ms=2.0)])
        b = nemoprofile.step_summary([window(), window(), window(trunk_ms=2.0)])
        self.assertEqual(nemoprofile.combine({"a": a, "b": b})["left_out"], {"prompt": 2, "stall": 0})


class RequestsTest(unittest.TestCase):
    def setUp(self):
        self.requests = json.loads(fixture("nc-pin-requests.json"))

    def test_the_reading_speed_is_the_tokens_over_the_seconds_of_the_requests_that_read(self):
        reads = [request["read"] for request in self.requests if request["read"]]
        read = nemoprofile.read_summary(self.requests, 1024)
        self.assertEqual(read["requests"], len(reads))
        self.assertEqual(read["tokens"], sum(each["tokens"] for each in reads))
        self.assertAlmostEqual(read["tok_s"], sum(each["tokens"] for each in reads) / sum(each["seconds"] for each in reads), places=1)
        self.assertAlmostEqual(read["chunk_ms"], 1024 / read["tok_s"] * 1000, delta=0.2)
        self.assertEqual(read["chunk"], 1024)
        self.assertTrue(540 < read["tok_s"] < 600, read["tok_s"])  # the pin's 564 tok/s of the series avx512p

    def test_a_chunk_that_is_not_known_has_no_time(self):
        read = nemoprofile.read_summary(self.requests, None)
        self.assertIsNone(read["chunk_ms"])
        self.assertIsNotNone(read["tok_s"])

    def test_no_read_is_none(self):
        self.assertIsNone(nemoprofile.read_summary([request for request in self.requests if not request["read"]], 1024))

    def test_the_longest_prompt_of_each_workload(self):
        found = nemoprofile.prompts(self.requests)
        self.assertEqual(set(found), {"u2", "u5", "ccn"})
        self.assertEqual(found["ccn"]["max"], max(request["usage"]["prompt_tokens"] for request in self.requests if request["workload"] == "ccn"))
        self.assertEqual(found["u2"]["requests"], 3)
        self.assertLess(found["u2"]["max"], 100)


class VramTest(unittest.TestCase):
    def setUp(self):
        self.params = json.loads(fixture("nc-params.json"))

    def test_a_token_of_context_costs_what_the_matrix_counts(self):
        # 8 attention layers and the MTP block's: 9 x (K and V rows of 144 bytes at q4_0 + the indexer's key row of 128 bf16 values twice) + the score buffer's 32 rows of 4 bytes
        self.assertEqual(nemoprofile.kv_bytes_per_token(self.params, "q4_0", 1024, True), 9 * (2 * 144 + 2 * 128) + 4 * 32)
        self.assertEqual(nemoprofile.kv_bytes_per_token(self.params, "q4_0", 1024, False), 8 * (2 * 144 + 2 * 128) + 4 * 32)
        self.assertEqual(nemoprofile.kv_bytes_per_token(self.params, "q8_0", 16, True), 9 * (2 * 272 + 2 * 128) + 4 * 16)

    def test_the_whole_context_is_reserved_without_elastic(self):
        vram = nemoprofile.vram_section(logs.nc_load(fixture("nc-times.engine.log")), self.params)
        self.assertEqual((vram["context_tokens"], vram["elastic"]), (1048576, False))
        self.assertEqual((vram["context"], vram["dense"], vram["scratch"], vram["experts"], vram["slots"], vram["slots_total"]), (4.91, 4.74, 0.57, 13.0, 144, 512))

    def test_with_elastic_only_the_first_tokens_are(self):
        vram = nemoprofile.vram_section(logs.nc_load(fixture("nc-el.engine.log")), self.params)
        self.assertEqual((vram["context_tokens"], vram["elastic"]), (32768, True))
        self.assertEqual((vram["context"], vram["dense"], vram["experts"], vram["slots"]), (0.15, 5.0, 17.51, 194))

    def test_the_two_logs_differ_by_the_context_as_the_formula_says(self):
        # the engine's line counts the K/V cache in `dense`: 9.65 GiB with all of it, 5.15 with 32768 tokens and a draft vocabulary of 102 MiB more
        first = nemoprofile.vram_section(logs.nc_load(fixture("nc-times.engine.log")), self.params)
        second = nemoprofile.vram_section(logs.nc_load(fixture("nc-el.engine.log")), self.params)
        engine = logs.nc_load(fixture("nc-times.engine.log"))["dense_gib"] - logs.nc_load(fixture("nc-el.engine.log"))["dense_gib"]
        self.assertAlmostEqual(first["context"] - second["context"] - 0.1, engine, delta=0.25)

    def test_without_the_models_header_the_context_is_not_known(self):
        vram = nemoprofile.vram_section(logs.nc_load(fixture("nc-times.engine.log")), None)
        self.assertIsNone(vram["context"])
        self.assertEqual(vram["dense"], 9.65)


class ShortNameTest(unittest.TestCase):
    def test_a_function_of_a_namespace_is_its_own_name(self):
        self.assertEqual(nemoprofile.short_name("_ZN6strata9nemochonk22k_mxfp4_w1_act_groupedEPK14__hip_bfloat16PKNS0_14GpuExpertGroupE"), "k_mxfp4_w1_act_grouped")
        self.assertEqual(nemoprofile.short_name("_ZN6strata9nemochonk23k_embed_to_wide_streamsEPK14__hip_bfloat16Pfiii"), "k_embed_to_wide_streams")

    def test_the_anonymous_namespace_and_the_template_arguments_are_left_out(self):
        self.assertEqual(nemoprofile.short_name("_ZN6strata9nemochonk12_GLOBAL__N_114k_dequant_q8_0I14__hip_bfloat16EEvPKhPT_l"), "k_dequant_q8_0")
        self.assertEqual(nemoprofile.short_name("_ZN6strata9nemochonk16k_mqa_attn_mqa16ILNS0_8NcKvTypeE2EEEvPK14__hip_bfloat16PKvS6_PKiiS3_"), "k_mqa_attn_mqa16")

    def test_the_runtimes_suffix_is_taken_off(self):
        self.assertEqual(nemoprofile.short_name("_ZN6strata9nemochonk15k_argmax_f32_p1EPKfiPfPi.kd"), "k_argmax_f32_p1")

    def test_a_tensile_kernel_is_its_name_up_to_the_tile(self):
        self.assertEqual(nemoprofile.short_name("Cijk_Alik_Bljk_BBS_BH_MT64x64x32_MI16x16x16x1_SN_1LDSB1_APM1_ABV0"), "Cijk_Alik_Bljk_BBS_BH_MT64x64x32")

    def test_a_copy_and_a_name_that_is_not_mangled_stay(self):
        self.assertEqual(nemoprofile.short_name("[CopyHostToDevice]"), "[CopyHostToDevice]")
        self.assertEqual(nemoprofile.short_name("some_kernel"), "some_kernel")

    def test_every_name_of_the_fixture_has_a_readable_one(self):
        names = nemoprofile.read_names(fixture("nc-kprof.records.names"))
        self.assertEqual(len(names), 24)
        self.assertTrue(all(not nemoprofile.short_name(name).startswith("_Z") for name in names))


class RecordsTest(unittest.TestCase):
    def setUp(self):
        self.records = nemoprofile.read_records(fixture_bytes("nc-kprof.records"))
        self.names = nemoprofile.read_names(fixture("nc-kprof.records.names"))

    def test_the_records_are_read_in_the_order_of_their_begin(self):
        self.assertEqual([record[2] for record in self.records], sorted(record[2] for record in self.records))
        self.assertEqual(len(self.records), 725)

    def test_a_record_that_ends_before_it_begins_is_dropped(self):
        # five of the fixture's 730 are asynchronous copies of the load that the runtime stamped backwards (90 of the real file's 2.3 million are): no kernel is one
        self.assertTrue(all(record[3] >= record[2] for record in self.records))
        self.assertEqual(len(nemoprofile.read_records(struct.pack("<IIQQ", 0, 0, 100, 50) + struct.pack("<IIQQ", 0, 0, 100, 150))), 1)

    def test_a_file_that_ends_inside_a_record_loses_that_record(self):
        self.assertEqual(len(nemoprofile.read_records(fixture_bytes("nc-kprof.records")[:-5])), len(self.records) - 1)

    def test_the_decode_is_the_slots_in_which_the_card_is_busy_with_many_kernels(self):
        selected, info = nemoprofile.decode_window(self.records, slot_s=0.002)
        self.assertEqual(info, {"queue": 0, "slots": 7, "slot_s": 0.002})
        self.assertEqual(len(selected), 689)  # the records of the load, a few every second, are not in a slot that holds a quarter of the busiest one's
        decode = self.records[-700:]
        self.assertTrue(all(record in decode for record in selected))
        self.assertGreaterEqual(len(selected), 0.95 * len(decode))

    def test_a_file_with_no_record_has_no_window(self):
        self.assertEqual(nemoprofile.decode_window([]), ([], {"queue": None, "slots": 0, "slot_s": nemoprofile.SLOT_S}))

    def test_a_slot_with_many_kernels_and_an_idle_card_is_not_decode(self):
        # a load makes tens of thousands of short kernels with the card idle (24,177 records and 4.5 % busy in the slot that the real file had)
        load = [(0, 0, 1_000 + 10_000 * index, 1_200 + 10_000 * index) for index in range(60)]
        decode = [(0, 0, 10_000_001_000 + 4_000 * index, 10_000_001_000 + 4_000 * index + 3_500) for index in range(200)]  # from the edge of a slot
        selected, info = nemoprofile.decode_window(load + decode, slot_s=0.001)
        self.assertEqual(info["slots"], 1)  # the load's slot has 60 records, more than a quarter of the decode's 200, and is busy for 1 % of it
        self.assertEqual(len(selected), 200)

    def test_the_busiest_queue_is_the_one_with_most_records(self):
        records = [(0, 1, 100 * index, 100 * index + 80) for index in range(10)] + [(0, 0, 100 * index, 100 * index + 80) for index in range(30)]
        self.assertEqual(nemoprofile.decode_window(sorted(records, key=lambda record: record[2]), slot_s=1e-6)[1]["queue"], 0)


class PassesTest(unittest.TestCase):
    """A step of the records is a pass of the trunk, whatever its tokens: three passes, the second of which verifies no draft."""

    def setUp(self):
        self.records = nemoprofile.read_records(fixture_bytes("nc-passes.records"))
        self.names = nemoprofile.read_names(fixture("nc-passes.records.names"))
        self.window = {"queue": 0, "slots": 1, "slot_s": 1.0}
        self.profile = nemoprofile.kernel_profile(self.records, self.names, 32, self.window)

    def launches(self, name: str) -> int:
        return sum(1 for kernel, queue, _, _ in self.records if queue == 0 and nemoprofile.short_name(self.names[kernel]) == name)

    def test_the_fixture_is_three_passes_and_one_of_them_drafted_nothing(self):
        self.assertEqual((len(self.records), self.launches("k_embed_to_wide_streams"), self.launches("k_gdp_step")), (1742, 3, 3 * 32))
        self.assertEqual(self.launches("k_mxfp4_w1_act_grouped"), 2 * 28)  # the experts of the passes that verify drafts
        self.assertEqual(self.launches("k_mxfp4_w1_act_batched"), 28 + 5)  # those of the pass of one token, and the MTP block's five

    def test_a_pass_that_verifies_no_draft_is_a_step_too(self):
        self.assertEqual(self.profile["steps"], 3.0)
        by_name = {each["name"]: each["launches"] for each in self.profile["kernels"]}
        self.assertEqual((by_name["k_gdp_step"], by_name["k_mxfp4_w1_act_grouped"], by_name["k_mxfp4_w1_act_batched"]), (32.0, 18.67, 11.0))

    def test_the_kernels_and_the_gaps_of_a_step_add_up_to_the_time_of_a_pass(self):
        on_queue = [record for record in self.records if record[1] == 0]
        span = (max(record[3] for record in on_queue) - on_queue[0][2]) / 1e6 / 3
        self.assertAlmostEqual(self.profile["kernel_ms"] + sum(each["ms"] for each in self.profile["gaps"].values()), span, places=2)
        self.assertAlmostEqual(span, 17.27, places=2)  # 20.0, 14.7 and 17.1 ms; over the launches of the grouped kernel alone they were two steps of 25.9

    def test_the_first_anchor_that_the_window_has_counts_and_a_model_with_no_recurrent_layer_has_no_step(self):
        one = nemoprofile.kernel_profile(self.records, self.names, 1, self.window, anchors=("k_not_there", "k_embed_to_wide_streams", "k_gdp_step"))
        self.assertEqual(one["steps"], 3.0)
        self.assertIsNone(nemoprofile.kernel_profile(self.records, self.names, 0, self.window))


class KernelProfileTest(unittest.TestCase):
    """The decode slice has 23 launches of the recurrence: with 23 recurrent layers it is one step, and what it adds up to is the step's figures."""

    def setUp(self):
        records = nemoprofile.read_records(fixture_bytes("nc-kprof.records"))
        self.names = nemoprofile.read_names(fixture("nc-kprof.records.names"))
        self.selected, self.window = nemoprofile.decode_window(records, slot_s=0.002)
        self.profile = nemoprofile.kernel_profile(self.selected, self.names, 23, self.window)

    def test_the_slice_is_one_step_with_23_recurrent_layers(self):
        self.assertEqual((self.profile["steps"], self.profile["slots"], self.profile["queue"], self.profile["window_s"]), (1.0, 7, 0, 0.01))

    def test_the_kernel_time_and_the_launches_are_the_sums_of_the_records_of_the_queue(self):
        on_queue = [record for record in self.selected if record[1] == 0]
        self.assertAlmostEqual(self.profile["kernel_ms"], sum(end - begin for _, _, begin, end in on_queue) / 1e6, places=3)
        self.assertEqual(self.profile["launches"], len(on_queue))

    def test_the_kernels_are_ranked_by_their_time_and_named_by_their_function(self):
        kernels = self.profile["kernels"]
        self.assertEqual(kernels[0]["name"], "k_kquant_gemv")
        self.assertEqual([each["ms"] for each in kernels], sorted((each["ms"] for each in kernels), reverse=True))
        grouped = next(each for each in kernels if each["name"] == "k_mxfp4_w2_accum_grouped")
        self.assertEqual(grouped["launches"], 23.0)
        self.assertEqual(next(each for each in kernels if each["name"] == "k_mxfp4_w1_act_grouped")["launches"], 23.0)

    def test_the_gaps_are_sorted_by_their_size_and_a_gap_is_the_time_between_two_kernels_of_the_queue(self):
        on_queue = sorted((record for record in self.selected if record[1] == 0), key=lambda record: record[2])
        gaps, end = [], on_queue[0][3]
        for record in on_queue[1:]:
            gaps.append(record[2] - end)
            end = max(end, record[3])
        small = [gap for gap in gaps if 0 < gap < 10_000]
        self.assertEqual(self.profile["gaps"]["under_10us"]["count"], len(small))
        self.assertAlmostEqual(self.profile["gaps"]["under_10us"]["ms"], sum(small) / 1e6, places=3)
        self.assertEqual(self.profile["gaps"]["10_to_50us"]["count"], sum(1 for gap in gaps if 10_000 <= gap < 50_000))
        self.assertEqual(self.profile["gaps"]["over_50us"]["count"], sum(1 for gap in gaps if gap >= 50_000))
        self.assertEqual(self.profile["idle_s"], 0.0)

    def test_the_steps_are_the_launches_of_the_anchor_over_the_layers(self):
        self.assertEqual(nemoprofile.kernel_profile(self.selected, self.names, 46, self.window)["steps"], 0.5)
        self.assertEqual(nemoprofile.kernel_profile(self.selected, self.names, 2, self.window)["launches"], round(self.profile["launches"] / 11.5, 1))

    def test_a_window_without_the_anchor_is_not_profiled(self):
        self.assertIsNone(nemoprofile.kernel_profile(self.selected, self.names, 23, self.window, anchors=("k_not_there",)))
        self.assertIsNone(nemoprofile.kernel_profile(self.selected, self.names, 0, self.window))

    def test_a_pause_between_two_requests_is_idle_and_not_a_gap(self):
        anchor = self.names.index(next(name for name in self.names if "k_gdp_recurrence_warp128x8" in name))
        records = [(anchor, 0, 0, 1_000), (anchor, 0, 1_500, 2_500), (anchor, 0, 500_000_000, 500_001_000)]
        profile = nemoprofile.kernel_profile(records, self.names, 1, {"queue": 0, "slots": 1, "slot_s": 1.0})
        self.assertAlmostEqual(profile["idle_s"], 0.5, places=2)
        self.assertEqual(profile["gaps"]["over_50us"]["count"], 0.0)
        self.assertEqual(profile["gaps"]["under_10us"]["count"], 0.3)  # a gap of 500 ns in 3 steps

    def test_a_kernel_of_another_queue_is_not_counted(self):
        anchor = self.names.index(next(name for name in self.names if "k_gdp_recurrence_warp128x8" in name))
        records = [(anchor, 0, 0, 1_000), (anchor, 1, 0, 9_000)]
        profile = nemoprofile.kernel_profile(records, self.names, 1, {"queue": 0, "slots": 1, "slot_s": 1.0})
        self.assertEqual((profile["steps"], profile["kernel_ms"]), (1.0, 0.001))


def timing_arm(name: str, requests: list | None = None) -> dict:
    windows = logs.nc_step_times(fixture(name))
    return {"windows": {"u5": windows[:12], "ccn": windows[12:]}, "requests": requests or json.loads(fixture("nc-pin-requests.json")), "load": logs.nc_load(fixture(name))}


class ProfileSectionTest(unittest.TestCase):
    def setUp(self):
        self.params = json.loads(fixture("nc-params.json"))
        self.records = (fixture_bytes("nc-kprof.records"), fixture("nc-kprof.records.names"))

    def section(self, **kwargs) -> tuple:
        warnings: list = []
        arguments = {"timing": timing_arm("nc-el.engine.log"), "kprof": None, "params": self.params, "warnings": warnings}
        arguments.update(kwargs)
        return nemoprofile.profile_section(**arguments), warnings

    def test_the_load_and_the_start_of_the_engine(self):
        section, warnings = self.section()
        self.assertEqual(section["isa"], {"mxfp4": "avx512-bf16", "sk": "avx2"})
        self.assertEqual((section["threads"], section["chunk"], section["kv"], section["mtp"], section["promote"], section["heat"]), (12, 1024, "q4_0", True, 8, 128))
        self.assertEqual(section["blocks"]["moe"], 28)
        self.assertEqual((section["start"]["ctx"], section["start"]["elastic"], section["start"]["kv_init"]), (1048576, True, 32768))
        self.assertEqual(section["start"]["draft_rows"], {"rows": 32768, "vocab": 262144, "mib": 102.0})
        self.assertEqual(warnings, [])

    def test_the_step_is_the_combination_of_the_workloads_and_each_has_its_own(self):
        section, _ = self.section()
        self.assertEqual(set(section["workloads"]), {"u5", "ccn"})
        self.assertEqual(section["step"], nemoprofile.combine(section["workloads"]))
        self.assertEqual(section["workloads"]["u5"]["windows"], 12)

    def test_the_reading_the_prompts_and_the_card_memory(self):
        section, _ = self.section()
        self.assertTrue(540 < section["read"]["tok_s"] < 600)
        self.assertEqual(section["prompts"]["ccn"]["max"], max(request["usage"]["prompt_tokens"] for request in json.loads(fixture("nc-pin-requests.json")) if request["workload"] == "ccn"))
        self.assertEqual((section["vram"]["context"], section["vram"]["context_tokens"]), (0.15, 32768))

    def test_without_the_recorder_the_card_is_not_split(self):
        section, _ = self.section()
        self.assertEqual((section["kernels"], section["gaps"], section["card"]), (None, None, None))

    def test_with_the_recorder_the_kernels_the_gaps_and_the_card_are_there(self):
        # the slice is a hundredth of a second, so it is cut in slots of two milliseconds, as the real file's 53 seconds were in quarters of one
        kprof = {"windows": {"u5": logs.nc_step_times(fixture("nc-el.engine.log"))}}
        section, warnings = self.section(kprof=kprof, kprof_records=self.records, slot_s=0.002)
        self.assertEqual(section["kernels"][0]["name"], "k_kquant_gemv")
        self.assertEqual(set(section["gaps"]), {"under_10us", "10_to_50us", "over_50us"})
        self.assertEqual((section["card"]["steps"], section["card"]["slots"], section["card"]["queue"]), (0.7, 7, 0))  # 23 launches of the recurrence in the 32 recurrent layers of the model
        self.assertEqual(section["card"]["timers_ms"], 19.549)
        self.assertAlmostEqual(section["card"]["step_ms"], section["card"]["kernel_ms"] + sum(each["ms"] for each in section["gaps"].values()), places=2)

    def test_records_and_timers_of_another_step_are_warned_of(self):
        own, other = ({"windows": {"u5": logs.nc_step_times(fixture(name))}} for name in ("nc-el.engine.log", "nc-times.engine.log"))
        self.assertEqual(self.section(kprof=own, kprof_records=self.records, slot_s=0.002)[1], [])  # a pass of the slice takes 18.4 ms and a step of that build 19.5
        _, warnings = self.section(kprof=other, kprof_records=self.records, slot_s=0.002)
        self.assertEqual(warnings, ["the card's records add up to 18.4 ms a step and the timers of the same run say 25.1: they do not describe the same step by more than 15 % "
                                    "(the records count every pass, the timers the steps that drafted)"])

    def test_a_file_with_no_decode_window_says_so(self):
        _, warnings = self.section(kprof={"windows": {}}, kprof_records=(b"", ""))
        self.assertEqual(warnings, ["the kernel records hold no decode window with a launch of k_gdp_step or k_gdp_recurrence_warp128x8 or k_gdp_recurrence_128x8: the card's kernels are not profiled"])


def shifted_reading(records: list, names: list, after_ns: int, name_offset: int) -> list:
    """The records of a reading moved to begin `after_ns` after the last record that they follow, with their names numbered from `name_offset`."""
    return [(name + name_offset, queue, begin + after_ns, end + after_ns) for name, queue, begin, end in records]


class ReadWindowTest(unittest.TestCase):
    """The reading of a prompt in the recorder's file: slots in which the card is busy with kernels that last."""

    def setUp(self):
        self.records = nemoprofile.read_records(fixture_bytes("nc-read.records"))
        self.names = nemoprofile.read_names(fixture("nc-read.records.names"))

    def test_the_fixture_is_two_chunks_of_28_moe_layers(self):
        anchors = [record for record in self.records if record[1] == 0 and nemoprofile.short_name(self.names[record[0]]) == "k_mxfp4_w2_accum_grouped"]
        self.assertEqual((len(self.records), len(anchors)), (10574, 56))
        self.assertEqual(sorted({record[1] for record in self.records}), [0, 1])

    def test_every_slot_of_a_reading_is_in_the_window_and_the_busiest_queue_is_its_queue(self):
        selected, info = nemoprofile.read_window(self.records)
        self.assertEqual((info["queue"], info["slots"], info["slot_s"]), (0, 7, 0.25))
        self.assertEqual(selected, self.records)

    def test_a_file_with_no_record_has_no_reading_window(self):
        self.assertEqual(nemoprofile.read_window([]), ([], {"queue": None, "slots": 0, "slot_s": nemoprofile.SLOT_S}))

    def test_the_load_and_the_decode_are_not_a_reading(self):
        decode = nemoprofile.read_records(fixture_bytes("nc-kprof.records"))
        self.assertEqual(nemoprofile.read_window(decode, slot_s=0.002), ([], {"queue": 0, "slots": 0, "slot_s": 0.002}))

    def test_a_decode_and_a_reading_are_told_apart_by_how_long_their_kernels_last_and_not_by_how_many_there_are(self):
        # a decode slot of a millisecond holds 52 kernels of 15 us (busy 78 %), a reading slot of the engine with the matrix units 14 kernels of 60 us: more than a quarter of the decode's records
        decode = [(0, 0, 1_000_000 * slot + 19_000 * index, 1_000_000 * slot + 19_000 * index + 15_000) for slot in range(5) for index in range(52)]
        reading = [(1, 0, 1_000_000 * (10 + slot) + 70_000 * index, 1_000_000 * (10 + slot) + 70_000 * index + 60_000) for slot in range(5) for index in range(14)]
        records = sorted(decode + reading, key=lambda record: record[2])
        picked, info = nemoprofile.decode_window(records, slot_s=0.001)
        self.assertEqual((info["slots"], {record[0] for record in picked}), (5, {0}))
        picked, info = nemoprofile.read_window(records, slot_s=0.001)
        self.assertEqual((info["slots"], {record[0] for record in picked}), (5, {1}))

    def test_a_slot_with_few_records_and_a_card_that_is_mostly_idle_is_not_a_reading(self):
        records = [(0, 0, 1_000_000 * slot, 1_000_000 * slot + 60_000) for slot in range(5)]  # a kernel of 60 us in a slot of a millisecond: 6 % busy
        self.assertEqual(nemoprofile.read_window(records, slot_s=0.001)[1]["slots"], 0)

    def test_the_busiest_queue_is_the_one_with_most_records(self):
        records = [(0, 1, 100_000 * index, 100_000 * index + 80_000) for index in range(10)] + [(0, 0, 100_000 * index, 100_000 * index + 80_000) for index in range(30)]
        self.assertEqual(nemoprofile.read_window(sorted(records, key=lambda record: record[2]), slot_s=0.001)[1]["queue"], 0)


class ReadProfileTest(unittest.TestCase):
    """What a chunk makes the card do, from the two chunks of the fixture: 28 launches of the kernel that runs once a MoE layer of a chunk, twice."""

    def setUp(self):
        self.records = nemoprofile.read_records(fixture_bytes("nc-read.records"))
        self.names = nemoprofile.read_names(fixture("nc-read.records.names"))
        self.selected, self.window = nemoprofile.read_window(self.records)
        self.profile = nemoprofile.read_profile(self.selected, self.names, 28, self.window)

    def total_of(self, name: str) -> tuple:
        """(the milliseconds a chunk, the launches a chunk) of the kernel `name` on the busy queue, summed by hand."""
        mine = [(end - begin) for kernel, queue, begin, end in self.records if queue == 0 and nemoprofile.short_name(self.names[kernel]) == name]
        return sum(mine) / 1e6 / 2, len(mine) / 2

    def test_two_chunks_are_the_launches_of_the_anchor_over_the_layers(self):
        self.assertEqual((self.profile["chunks"], self.profile["slots"], self.profile["queue"], self.profile["window_s"]), (2.0, 7, 0, 1.75))

    def test_the_largest_kernels_are_the_experts_the_attention_and_the_trunks_products_by_the_time_of_a_chunk(self):
        kernels = self.profile["kernels"]
        self.assertEqual([each["name"] for each in kernels[:4]], ["k_mxfp4_w2_accum_grouped", "k_mqa_attn_mqa16", "k_mxfp4_w1_act_grouped", "Cijk_Alik_Bljk_BBS_BH_MT128x128x16"])
        for each in kernels[:4]:
            ms, launches = self.total_of(each["name"])
            self.assertAlmostEqual(each["ms"], ms, places=2, msg=each["name"])
            self.assertAlmostEqual(each["launches"], launches, places=1, msg=each["name"])
        self.assertEqual([each["ms"] for each in kernels], sorted((each["ms"] for each in kernels), reverse=True))
        self.assertEqual(len(kernels), nemoprofile.KERNELS_SHOWN)

    def test_the_kernels_past_those_it_lists_are_summed_with_the_copies_of_the_host_among_them(self):
        # the review of 37307203: the kernels past the 30th were in `kernel_ms` and in no row, so the findings could not count those that no group names
        on_queue = {nemoprofile.short_name(self.names[kernel]) for kernel, queue, _, _ in self.records if queue == 0}
        rest = self.profile["rest"]
        self.assertEqual(rest["kernels"], len(on_queue) - nemoprofile.KERNELS_SHOWN)
        self.assertAlmostEqual(rest["ms"], self.profile["kernel_ms"] - sum(each["ms"] for each in self.profile["kernels"]), places=2)
        self.assertEqual(rest["host_ms"], 0.0)  # the two copies of the host are among the 30 that it lists
        with mock.patch.object(nemoprofile, "KERNELS_SHOWN", 4):
            fewer = nemoprofile.read_profile(self.selected, self.names, 28, self.window)
        host = self.total_of("[CopyHostToDevice]")[0] + self.total_of("[CopyDeviceToHost]")[0]
        self.assertTrue(7.0 < host < 8.0, host)  # 4.0 and 3.4 ms a chunk
        self.assertEqual(fewer["rest"]["kernels"], len(on_queue) - 4)
        self.assertAlmostEqual(fewer["rest"]["ms"], fewer["kernel_ms"] - sum(each["ms"] for each in fewer["kernels"]), places=2)
        self.assertAlmostEqual(fewer["rest"]["host_ms"], host, places=2)

    def test_the_kernels_and_the_gaps_add_up_to_the_time_the_chunks_took_on_the_queue(self):
        on_queue = [record for record in self.records if record[1] == 0]
        span = (max(record[3] for record in on_queue) - on_queue[0][2]) / 1e6 / 2
        self.assertAlmostEqual(self.profile["kernel_ms"] + sum(each["ms"] for each in self.profile["gaps"].values()), span, delta=0.5)
        self.assertAlmostEqual(self.profile["chunk_ms"], span, delta=0.5)
        self.assertAlmostEqual(self.profile["kernel_ms"], sum(end - begin for _, queue, begin, end in self.records if queue == 0) / 1e6 / 2, places=2)
        self.assertEqual(self.profile["launches"], len(on_queue) / 2)
        self.assertTrue(700 < self.profile["chunk_ms"] < 900, self.profile["chunk_ms"])  # the chunks of 820 ms of the whole file

    def test_the_gaps_are_sorted_by_their_size_and_a_wait_is_a_gap_of_a_millisecond_or_more(self):
        self.assertEqual(list(self.profile["gaps"]), ["under_10us", "10_to_50us", "50us_to_1ms", "over_1ms"])
        gaps, end = [], None
        for _, queue, begin, stop in self.records:
            if queue != 0:
                continue
            if end is not None and begin - end > 0:
                gaps.append(begin - end)
            end = stop if end is None else max(end, stop)
        for name, low, high in (("under_10us", 0, 10_000), ("10_to_50us", 10_000, 50_000), ("50us_to_1ms", 50_000, 1_000_000), ("over_1ms", 1_000_000, nemoprofile.READ_IDLE_NS + 1)):
            mine = [gap for gap in gaps if low <= gap < high and (gap > 0)]
            self.assertAlmostEqual(self.profile["gaps"][name]["ms"], sum(mine) / 1e6 / 2, places=2, msg=name)
            self.assertAlmostEqual(self.profile["gaps"][name]["count"], len(mine) / 2, places=1, msg=name)
        self.assertEqual(self.profile["idle_s"], 0.0)

    def test_the_chunks_are_those_of_the_anchors_that_last(self):
        # a kernel of the anchor's name that lasts 20 us is a decode step's or a short prompt's pass, not a chunk
        anchor = self.names.index(next(name for name in self.names if "k_mxfp4_w2_accum_grouped" in name))
        short = [(anchor, 0, 1_000_000 * index, 1_000_000 * index + 20_000) for index in range(28)]
        self.assertIsNone(nemoprofile.read_profile(short, self.names, 28, {"queue": 0, "slots": 1, "slot_s": 1.0}))

    def test_a_chunk_of_the_matrix_units_counts_by_the_two_launches_that_a_layer_makes_of_its_kernel(self):
        wmma = ["_ZN6strata9nemochonk20k_mxfp4_wmma_groupedILb1EEEvPK14__hip_bfloat16"]
        records = [(0, 0, 2_000_000 * index, 2_000_000 * index + 1_000_000) for index in range(56)]
        profile = nemoprofile.read_profile(records, wmma, 28, {"queue": 0, "slots": 1, "slot_s": 1.0})
        self.assertEqual(profile["chunks"], 1.0)
        self.assertEqual(profile["kernels"][0]["launches"], 56.0)

    def test_a_window_without_a_chunk_has_no_profile(self):
        self.assertIsNone(nemoprofile.read_profile(self.selected, self.names, 28, self.window, anchors=(("k_not_there", 1),)))
        self.assertIsNone(nemoprofile.read_profile(self.selected, self.names, 0, self.window))

    def test_a_wait_of_over_a_tenth_of_a_second_is_the_card_idle_between_two_requests_and_not_a_gap(self):
        anchor = self.names.index(next(name for name in self.names if "k_mxfp4_w2_accum_grouped" in name))
        records = [(anchor, 0, 0, 1_000_000), (anchor, 0, 31_000_000, 32_000_000), (anchor, 0, 600_000_000, 601_000_000)]
        profile = nemoprofile.read_profile(records, self.names, 1, {"queue": 0, "slots": 1, "slot_s": 1.0})
        self.assertEqual(profile["idle_s"], 0.57)  # 568 ms, in two decimals
        self.assertEqual((profile["gaps"]["over_1ms"]["count"], profile["gaps"]["over_1ms"]["ms"]), (round(1 / 3, 1), round(30 / 3, 3)))


class ReadSummaryTest(unittest.TestCase):
    """What the client says of the readings: per workload that read a prompt from nothing, and the stretch of positions each read covered."""

    def setUp(self):
        self.requests = json.loads(fixture("nc-pin-requests.json"))

    def test_the_workloads_that_read_a_prompt_cold_have_their_own_figures(self):
        read = nemoprofile.read_summary(self.requests, 1024)
        self.assertEqual(list(read["workloads"]), ["ccn"])
        ccn = read["workloads"]["ccn"]
        cold = [request["read"] for request in self.requests if request["read"]]
        self.assertEqual((ccn["requests"], ccn["tokens"]), (len(cold), sum(each["tokens"] for each in cold)))
        self.assertAlmostEqual(ccn["tok_s"], sum(each["tokens"] for each in cold) / sum(each["seconds"] for each in cold), places=1)
        self.assertEqual(ccn["longest"], max(request["usage"]["prompt_tokens"] for request in self.requests if request["read"]))

    def test_a_read_covers_the_positions_from_what_the_server_reused_to_the_end_of_the_prompt(self):
        read = nemoprofile.read_summary(self.requests, 1024)
        self.assertEqual(read["spans"], [[20335, 9198], [0, 15225], [15225, 7589], [22814, 10125], [0, 16769]])

    def test_two_workloads_that_read_cold_are_two_entries(self):
        more = [{"workload": "w4", "usage": {"prompt_tokens": 30000, "cached_tokens": 0}, "read": {"tokens": 30000, "seconds": 20.0, "tok_s": 1500.0, "source": "client"}}]
        read = nemoprofile.read_summary(self.requests + more, 1024)
        self.assertEqual(sorted(read["workloads"]), ["ccn", "w4"])
        self.assertEqual(read["workloads"]["w4"], {"requests": 1, "tokens": 30000, "tok_s": 1500.0, "longest": 30000})
        self.assertEqual(read["spans"][-1], [0, 30000])


def decode_and_reading() -> tuple:
    """(the bytes of a recorder's file, the text of its names): a decode (the slice of nc-kprof.records a hundred times, 1.2 s, so that it fills slots of the size that the recorder's file is read
    in), three seconds of nothing, and the two chunks of nc-read.records, with the reading's names after the decode's: a file of the kind that the recorder's companion makes."""
    decode_all = nemoprofile.read_records(fixture_bytes("nc-kprof.records"))
    decode_names = nemoprofile.read_names(fixture("nc-kprof.records.names"))
    step, _ = nemoprofile.decode_window(decode_all, slot_s=0.002)  # the 689 records of a decode, 10 ms
    reading = nemoprofile.read_records(fixture_bytes("nc-read.records"))
    reading_names = nemoprofile.read_names(fixture("nc-read.records.names"))
    decode = [(name, queue, begin + 12_000_000 * copy, end + 12_000_000 * copy) for copy in range(100) for name, queue, begin, end in step]
    later = max(record[3] for record in decode) + 3_000_000_000 - reading[0][2]
    records = decode + shifted_reading(reading, reading_names, later, len(decode_names))
    return b"".join(nemoprofile.RECORD.pack(*record) for record in records), "\n".join(decode_names + reading_names) + "\n"


class ReadSectionTest(unittest.TestCase):
    """The reading in PROFILE.json: the recorder's file of a run that decodes and reads."""

    def setUp(self):
        self.params = json.loads(fixture("nc-params.json"))
        self.records = decode_and_reading()
        self.decode_steps = round(100 * 23 / 32, 1)  # 23 launches of the recurrence in a slice, the model has 32 recurrent layers

    def requests(self, seconds_a_chunk: float) -> list:
        return [{"workload": "ccn", "usage": {"prompt_tokens": 2048, "cached_tokens": 0}, "read": {"tokens": 2048, "seconds": round(2 * seconds_a_chunk, 3), "tok_s": 1.0, "source": "client"}}]

    def section(self, requests: list | None = None, records=None, kprof: dict | None = None) -> tuple:
        """(the section, the warnings that are about the reading): the decode's own warning, which the timers of another run give, is not what these tests are about."""
        warnings: list = []
        kprof = {"windows": {"u5": logs.nc_step_times(fixture("nc-el.engine.log"))}, "requests": self.requests(0.79) if requests is None else requests} if kprof is None else kprof
        section = nemoprofile.profile_section(timing=timing_arm("nc-el.engine.log"), kprof=kprof, params=self.params, warnings=warnings, kprof_records=self.records if records is None else records)
        return section, [warning for warning in warnings if "chunk" in warning or "reading" in warning]

    def test_the_reading_of_the_file_is_the_two_chunks_and_the_decode_is_what_it_was(self):
        section, _ = self.section()
        self.assertEqual(section["read_card"]["chunks"], 2.0)
        self.assertEqual(section["read_card"]["kernels"][0]["name"], "k_mxfp4_w2_accum_grouped")
        self.assertEqual(section["card"]["steps"], self.decode_steps)  # the decode window of the file holds the decode alone: not one slot of the reading is in it
        self.assertEqual(section["kernels"][0]["name"], "k_kquant_gemv")

    def test_the_card_chunk_is_compared_with_the_clients_reading_speed_of_the_same_run(self):
        _, warnings = self.section()
        self.assertEqual(warnings, [])  # 2048 tokens in 1.58 s: a chunk of 1024 in 790 ms against the card's 801
        _, warnings = self.section(requests=self.requests(1.8))
        self.assertEqual(len(warnings), 1)
        self.assertRegex(warnings[0], r"the card's records add up to 8\d\d\.\d ms a chunk and the client's reading speed of the same run says 1800\.0: they do not describe the same chunk by more than 15 %")

    def test_without_a_request_that_read_cold_the_reading_is_not_asked_for_and_nothing_is_warned(self):
        section, warnings = self.section(requests=[])
        self.assertEqual(section["read_card"]["chunks"], 2.0)
        self.assertEqual(warnings, [])

    def test_a_file_of_a_decode_alone_has_no_reading_and_says_nothing_when_nothing_read_cold(self):
        decode = (fixture_bytes("nc-kprof.records"), fixture("nc-kprof.records.names"))
        section, warnings = self.section(records=decode, requests=[])
        self.assertIsNone(section["read_card"])
        self.assertEqual(warnings, [])

    def test_a_workload_that_read_cold_and_a_file_with_no_chunk_is_a_warning(self):
        decode = (fixture_bytes("nc-kprof.records"), fixture("nc-kprof.records.names"))
        section, warnings = self.section(records=decode)
        self.assertIsNone(section["read_card"])
        self.assertEqual(warnings, ["the kernel records hold no reading window with a launch of k_mxfp4_w2_accum_grouped or k_mxfp4_wmma_grouped that lasts: the card's kernels of the reading are not profiled"])

    def test_the_client_reading_has_a_workload_and_positions(self):
        section, _ = self.section()
        self.assertEqual(list(section["read"]["workloads"]), ["ccn"])
        self.assertEqual(len(section["read"]["spans"]), 5)

    def test_a_section_with_no_recorder_has_no_reading_card(self):
        warnings: list = []
        section = nemoprofile.profile_section(timing=timing_arm("nc-el.engine.log"), kprof=None, params=self.params, warnings=warnings)
        self.assertIsNone(section["read_card"])


class KprofLibraryTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.root, ignore_errors=True))
        self.rocm = os.path.join(self.root, "rocm")
        os.makedirs(os.path.join(self.rocm, "bin"))
        with open(os.path.join(self.rocm, "bin", "hipcc"), "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\n")
        self.lab = os.path.join(self.root, "lab")
        self.calls: list = []
        patch = mock.patch.object(machine, "_run", side_effect=self.fake_run)
        patch.start()
        self.addCleanup(patch.stop)
        self.notes: list = []

    def fake_run(self, argv, env=None, timeout=None):
        self.calls.append(list(argv))
        if "-o" in argv:
            with open(argv[argv.index("-o") + 1], "w", encoding="utf-8") as stream:
                stream.write("library")
        return 0, ""

    def test_it_is_built_with_hipcc_as_a_shared_library_that_links_roctracer(self):
        path = nemoprofile.kprof_library({"rocm_path": self.rocm}, self.lab, self.notes.append)
        self.assertTrue(os.path.exists(path))
        self.assertEqual(os.path.dirname(path), os.path.join(self.lab, "machine", "bin"))
        call = self.calls[0]
        self.assertEqual(call[0], os.path.join(self.rocm, "bin", "hipcc"))
        for word in ("-shared", "-fPIC", "-lroctracer64", "-I" + os.path.join(self.rocm, "include"), "-L" + os.path.join(self.rocm, "lib"), "-Wl,-rpath," + os.path.join(self.rocm, "lib")):
            self.assertIn(word, call)
        self.assertTrue(call[call.index("-o") - 1].endswith(os.path.join("native", "kprof.cpp")))
        self.assertLess(call.index("-Wl,--no-as-needed"), call.index("-lroctracer64"))

    def test_an_unchanged_source_is_not_built_again(self):
        first = nemoprofile.kprof_library({"rocm_path": self.rocm}, self.lab, self.notes.append)
        second = nemoprofile.kprof_library({"rocm_path": self.rocm}, self.lab, self.notes.append)
        self.assertEqual(first, second)
        self.assertEqual(len(self.calls), 1)

    def test_a_machine_without_hipcc_is_told_what_cannot_be_built(self):
        os.unlink(os.path.join(self.rocm, "bin", "hipcc"))
        with self.assertRaisesRegex(machine.MachineError, "no hipcc at .*kernel recorder"):
            nemoprofile.kprof_library({"rocm_path": self.rocm}, self.lab, self.notes.append)

    @unittest.skipUnless(os.path.exists("/opt/rocm/include/roctracer/roctracer.h"), "roctracer's headers are not on this machine")
    def test_the_source_compiles(self):
        done = subprocess.run(["nice", "-n", "19", "g++", "-std=c++17", "-fsyntax-only", "-D__HIP_PLATFORM_AMD__", "-I/opt/rocm/include", os.path.join(machine.NATIVE, "kprof.cpp")],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
